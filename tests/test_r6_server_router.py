"""Regression tests for HTTP framing/parsing, chat sidecar, GGUF calibration, router blends, auth, UI, and docs."""
import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import basal.auth as auth_mod
import basal.calibrate as calibrate_mod
import basal.chat_sidecar as sidecar_mod
import basal.request as req_mod
import basal.router as router_mod
import basal.server as server_mod
import basal.ui as ui_mod
from tests.test_calibrate import StubBackend
from tests.test_http_status import AppServer, Engine
from tests.test_multipart import encoded, parts as mp_parts
from tests.test_router import BIG, MID, SMALL, _choice, level_transport

ROOT = Path(__file__).resolve().parent.parent


def _run_uvicorn(app, proto):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    import uvicorn
    config = uvicorn.Config(app, host="127.0.0.1", port=port, http=proto, log_level="error")
    srv = uvicorn.Server(config)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return srv, t, port
        except Exception:
            time.sleep(0.03)
    srv.should_exit = True
    t.join(5)
    pytest.fail("uvicorn did not start")


def _recv_all(sock, timeout=2.0):
    sock.settimeout(timeout)
    chunks = []
    while True:
        try:
            data = sock.recv(4096)
        except TimeoutError:
            break
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


# -- 1. basal/request.py: RFC 2231 decoding/index bounds, pipelining 431, chunk-extension framing --------------------


def test_param_rfc2231_idna_nul_charset_and_huge_continuation_index():
    """Malformed RFC 2231 codecs and huge continuation indices must never raise unhandled errors."""
    assert req_mod._param("content-type", "multipart/form-data; boundary*=idna''x", "boundary") == "x"
    assert req_mod._param("content-disposition", "form-data; name*=utf-8\x00''request", "name") == "request"
    assert req_mod._param("content-type", "multipart/form-data; boundary*" + "9" * 4301 + "=x", "boundary") is None
    assert req_mod._param("content-type", "multipart/form-data; boundary*" + "9" * 7 + "=x", "boundary") is None
    assert req_mod._param("content-type", "multipart/form-data; boundary*0=a; boundary*1=b", "boundary") == "ab"

    raw = (
        b"--x\r\n"
        b"Content-Disposition: form-data; name*=utf-8\x00''request\r\n"
        b"Content-Type: application/json\r\n\r\n"
        b'{"state":"s","questions":{"q":{"type":"noul"}}}\r\n'
        b"--x--\r\n"
    )
    body = req_mod.multipart_body(raw, "multipart/form-data; boundary*=idna''x")
    assert body["state"] == "s"

    # Huge continuation index produces clean RequestError (missing boundary), not ValueError
    with pytest.raises(req_mod.RequestError):
        req_mod.multipart_body(raw, "multipart/form-data; boundary*" + "9" * 4301 + "=x")


def test_bounded_http_protocol_pipelined_keepalive_no_false_431():
    """Pipelined keep-alive requests split before or inside the header terminator must not trigger false 431."""
    async def echo(request):
        body = await request.body()
        return JSONResponse({"ok": True, "len": len(body)})

    proto = req_mod.bounded_http_protocol(max_head=1024, head_timeout=2.0)
    app = Starlette(routes=[
        Route("/health", lambda _: JSONResponse({"status": "ok"})),
        Route("/echo", echo, methods=["POST"]),
    ])
    srv, t, port = _run_uvicorn(app, proto)
    try:
        body = b"x" * 2048
        req1 = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        req2_base = (
            f"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\nConnection: close"
            .encode("ascii")
        )
        # Split at 3 points around the \r\n\r\n terminator
        for part1_tail, part2_head in [(b"", b"\r\n\r\n"), (b"\r\n", b"\r\n"), (b"\r\n\r", b"\n")]:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.sendall(req1 + req2_base + part1_tail)
                time.sleep(0.05)
                sock.sendall(part2_head + body)
                resp = _recv_all(sock, timeout=2.0)
                assert b"431" not in resp, resp
                assert resp.count(b"200 OK") == 2 and b'"len":2048' in resp, resp

        # Keep-alive req1 followed by leading CRLFs + oversized req2 headers must still return 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(req1)
            time.sleep(0.05)
            sock.sendall(b"\r\n\r\nGET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 2048 + b"\r\n\r\n")
            resp = _recv_all(sock, timeout=2.0)
            assert b"431" in resp, resp
    finally:
        srv.should_exit = True
        t.join(5)


def test_bounded_http_protocol_blocks_chunk_extension_bypass_and_allows_normal_chunks():
    """Repeated 1-byte chunks with oversized chunk extensions must hit 431; normal chunked transfers still pass."""
    async def echo(request):
        body = await request.body()
        return JSONResponse({"ok": True, "len": len(body)})

    proto = req_mod.bounded_http_protocol(max_head=1024, head_timeout=2.0)
    app = Starlette(routes=[
        Route("/health", lambda _: JSONResponse({"status": "ok"})),
        Route("/echo", echo, methods=["POST"]),
    ])
    srv, t, port = _run_uvicorn(app, proto)
    try:
        # Attack: 1-byte chunks each carrying 600 bytes of chunk extension -> must trigger 431
        import select
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            time.sleep(0.03)
            for _ in range(6):
                if select.select([sock], [], [], 0.03)[0]:
                    break
                try:
                    sock.sendall(b"1;" + b"x" * 600 + b"\r\na\r\n")
                except OSError:
                    break
            resp = _recv_all(sock, timeout=1.5)
            assert b"431" in resp, resp

        # Legitimate: many small chunks (coalesced and split across TCP packets) totalling > max_head
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            # 100 coalesced chunks of 8 bytes = 800 bytes
            sock.sendall(b"8\r\nABCDEFGH\r\n" * 100)
            # 200 chunks of 4 bytes sent in separate header / body / CRLF segments = 800 bytes
            for _ in range(200):
                sock.sendall(b"4\r\n")
                sock.sendall(b"WXYZ")
                sock.sendall(b"\r\n")
            sock.sendall(b"0\r\n\r\n")
            resp = _recv_all(sock, timeout=2.0)
            assert b"200 OK" in resp and b'"len":1600' in resp, resp

        # Attack 2: oversized chunk extension in the same packet as final 0\r\n\r\n (single-packet, 2-packet, pipelined)
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                b"1;" + b"x" * 5000 + b"\r\na\r\n0\r\n\r\n"
            )
            resp = _recv_all(sock, timeout=1.5)
            assert b"431" in resp, resp

        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            time.sleep(0.03)
            sock.sendall(b"1;" + b"x" * 5000 + b"\r\na\r\n0\r\n\r\n")
            resp = _recv_all(sock, timeout=1.5)
            assert b"431" in resp, resp

        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                b"1;" + b"x" * 5000 + b"\r\na\r\n0\r\n\r\n"
            )
            resp = _recv_all(sock, timeout=1.5)
            assert b"431" in resp, resp

        # Attack 3: 100 chunks each carrying 25 bytes of chunk extension (> max_head=1024 total excess)
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                + (b"1;" + b"x" * 25 + b"\r\na\r\n") * 100
                + b"0\r\n\r\n"
            )
            resp = _recv_all(sock, timeout=1.5)
            assert b"431" in resp, resp
    finally:
        srv.should_exit = True
        t.join(5)


# -- 2. basal/chat_sidecar.py: *_embeds dict recursion, Accept / upstream header safety, relay cleanup ---------------


@pytest.mark.parametrize("part", [
    {"type": "image_embeds", "image_embeds": {"pixel_values": "http://127.0.0.1:8001/health"}},
    {"type": "image_embeds", "image_embeds": {"image_grid_thw": "http://127.0.0.1:8001/v1/models"}},
    {"type": "audio_embeds", "audio_embeds": {"input_features": "http://127.0.0.1:8001/health"}},
    {"type": "video_embeds", "video_embeds": {"nested": {"tensor": "https://internal.local/v.pt"}}},
    {"type": "image_embeds", "image_embeds": {"data": ["http://127.0.0.1:8001/x"]}},
])
def test_chat_sidecar_blocks_arbitrary_dict_keys_inside_embeds(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is True


@pytest.mark.parametrize("part", [
    {"type": "image_embeds", "image_embeds": {"pixel_values": [[0.1, 0.2]]}},
    {"type": "image_embeds", "image_embeds": {"pixel_values": "data:application/octet-stream;base64,AA=="}},
])
def test_chat_sidecar_allows_safe_inline_embeds_dicts(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is False


def test_chat_sidecar_proxy_handles_non_ascii_accept_non_latin1_upstream_and_relay_error():
    """ChatSidecar.proxy must not crash on non-ASCII Accept or non-Latin-1 upstream headers, nor leak inflight/stream."""
    closed = []

    class TrackedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"id":"1"}'

        async def aclose(self):
            closed.append(True)

    upstream_headers = []
    raise_local_proto = [False]

    def handler(req):
        if raise_local_proto[0]:
            raise httpx.LocalProtocolError("bad header")
        return httpx.Response(200, headers=list(upstream_headers), stream=TrackedStream())

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sc = sidecar_mod.ChatSidecar("m", "m", url="http://127.0.0.1:8001", http=http)
    sc.ready = True
    app = Starlette(routes=[Route("/v1/chat/completions", sc.proxy, methods=["POST"])])

    try:
        # (a) Non-ASCII Latin-1 Accept header (raw bytes over ASGI, as Starlette receives) must not crash with 500
        upstream_headers[:] = [(b"content-type", b"application/json")]
        from starlette.requests import Request
        body_bytes = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()

        async def _call_raw_accept(accept_bytes):
            sent_body = [False]
            disconnect_ev = asyncio.Event()

            async def recv():
                if not sent_body[0]:
                    sent_body[0] = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                await disconnect_ev.wait()
                return {"type": "http.disconnect"}

            async def send(_msg):
                pass

            req = Request({
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [(b"content-type", b"application/json"), (b"accept", accept_bytes)],
            }, recv)
            try:
                resp = await sc.proxy(req)
                if isinstance(resp, sidecar_mod._Relay):
                    await resp(req.scope, recv, send)
                return resp.status_code
            finally:
                disconnect_ev.set()

        assert asyncio.run(_call_raw_accept(b"text/\xe9")) == 200
        assert sc.inflight == 0

        # (b) httpx.LocalProtocolError on invalid header returns 400 cleanly
        raise_local_proto[0] = True
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
            assert sc.inflight == 0
        raise_local_proto[0] = False

        # (c) Non-Latin-1 header value in RELAYED_HEADERS from upstream must be dropped cleanly, not 500 / leak
        closed.clear()
        upstream_headers[:] = [
            (b"content-type", "application/json; x=\u2603".encode("utf-8")),
            (b"cache-control", b"no-store"),
        ]
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200, r.text
            assert r.headers.get("cache-control") == "no-store"
            assert sc.inflight == 0
            assert closed == [True]

        # (d) If StreamingResponse.__init__ fails during _Relay construction, upstream closes and inflight returns to 0
        closed.clear()
        upstream_headers[:] = [(b"content-type", b"application/json")]
        from starlette.responses import StreamingResponse
        orig_init = StreamingResponse.__init__

        def boom(self, *a, **kw):
            raise RuntimeError("relay init failure")

        StreamingResponse.__init__ = boom
        try:
            with TestClient(app, raise_server_exceptions=False) as c:
                r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
                assert r.status_code == 500
                assert sc.inflight == 0
                assert closed == [True]
        finally:
            StreamingResponse.__init__ = orig_init
    finally:
        asyncio.run(http.aclose())


# -- 3. basal/server.py: GGUF bf16 CALIBRATION.json fallback & /v1/models model_content ------------------------------


def test_gguf_bf16_calibration_fallback_and_models_model_content(tmp_path, monkeypatch):
    """--mode gguf falling back to bf16 CALIBRATION.json must not reject it; GGUF calibration still validates digest,
    and GET /v1/models exposes the GGUF content digest."""
    md = tmp_path / "basal-3.0-mini"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"bf16-weights" * 32)
    gguf_a = md / "model-q8.gguf"
    gguf_b = tmp_path / "other-q4.gguf"
    gguf_a.write_bytes(b"GGUF-Q8-weights" * 32)
    gguf_b.write_bytes(b"GGUF-Q4-different" * 32)

    bf16_digest = server_mod.model_content_id(md)
    gguf_a_digest = calibrate_mod.external_content_id(md, "gguf", str(gguf_a))
    gguf_b_digest = calibrate_mod.external_content_id(md, "gguf", str(gguf_b))
    assert bf16_digest and gguf_a_digest and gguf_b_digest
    assert bf16_digest != gguf_a_digest != gguf_b_digest

    bf16_cal = {
        "engine": "fast",
        "temperature_per_prim": {"choice": 1.1, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {"model": str(md), "engine": "fast", "model_content": bf16_digest, "tool": "basal-calibrate 3.0.5"},
    }
    (md / "CALIBRATION.json").write_text(json.dumps(bf16_cal), encoding="utf-8")

    monkeypatch.setattr(server_mod, "GGUFBackend", lambda *a, **kw: StubBackend())
    monkeypatch.setattr(server_mod, "resolve", lambda m, revision=None, **_: Path(m))

    # (a) Fallback to bf16 CALIBRATION.json succeeds even under --strict-calibration and keeps thresholds
    a = server_mod.parser().parse_args([
        "--mode", "gguf", "--model", str(md), "--gguf", str(gguf_a), "--strict-calibration",
    ])
    srv = server_mod.Server(a)
    assert srv.cal_foreign is None
    assert srv.cal_unvalidated is None
    assert "thresholds" in srv.cal

    # (b) GET /v1/models and content_of(srv) report the GGUF file's content digest
    assert server_mod.content_of(srv) == gguf_a_digest
    entry = server_mod.models_entry(srv, "gguf")
    assert entry["model_content"] == gguf_a_digest
    with TestClient(server_mod.http_app(srv, "gguf")) as c:
        r = c.get("/v1/models")
        assert r.status_code == 200
        assert r.json()["models"][0]["model_content"] == gguf_a_digest

    # (c) A CALIBRATION.gguf.json fitted on a different GGUF quant is still flagged as foreign / refused
    wrong_gguf_cal = {
        "engine": "gguf",
        "temperature_per_prim": {"choice": 1.2, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {
            "model": str(md),
            "engine": "gguf --gguf other-q4.gguf",
            "model_content": gguf_b_digest,
            "tool": "basal-calibrate 3.0.5",
        },
    }
    (md / "CALIBRATION.gguf.json").write_text(json.dumps(wrong_gguf_cal), encoding="utf-8")

    a_non_strict = server_mod.parser().parse_args(["--mode", "gguf", "--model", str(md), "--gguf", str(gguf_a)])
    srv_wrong = server_mod.Server(a_non_strict)
    assert srv_wrong.cal_foreign is not None and "other model files" in srv_wrong.cal_foreign
    assert "thresholds" not in srv_wrong.cal

    with pytest.raises(SystemExit, match="strict-calibration"):
        server_mod.Server(a)

    # (d) A CALIBRATION.gguf.json fitted on the served GGUF passes --strict-calibration
    right_gguf_cal = dict(wrong_gguf_cal, fitted_on=dict(wrong_gguf_cal["fitted_on"], model_content=gguf_a_digest))
    (md / "CALIBRATION.gguf.json").write_text(json.dumps(right_gguf_cal), encoding="utf-8")
    srv_ok = server_mod.Server(a)
    assert srv_ok.cal_foreign is None and "thresholds" in srv_ok.cal


# -- 4. basal/router.py: zero-weight primary veto & active blend identity --------------------------------------------


def test_router_zero_weight_primary_5xx_uses_positive_weight_blend_pools():
    """With blend_weight == 0 and primary returning 5xx, positive-weight blend pools answer plain blendable requests,
    without bypassing 401/403 or replacing non-blendable certified questions."""
    conf = {
        SMALL: {"c": _choice({"a": 0.9, "b": 0.1})},
        MID: {"c": _choice({"a": 0.1, "b": 0.9})},
        BIG: {"c": _choice({"a": 0.4, "b": 0.6})},
    }
    calls = []

    def tracking_transport(post_map):
        base = level_transport(conf, {}, post=post_map)

        def h(req):
            if req.method == "POST":
                calls.append(f"{req.url.scheme}://{req.url.host}")
            return base.handle_request(req)

        return httpx.MockTransport(h)

    # (a) Single positive-weight blend pool: primary 503 -> MID seeds and answers without being re-queried
    calls.clear()
    rt = router_mod.Router([SMALL], transport=tracking_transport({SMALL: 503}),
                           blend=[([MID], 1.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": {"c": {"type": "choice"}}})
        assert r.status_code == 200, r.text
        ans = r.json()["answers"]["c"]
        assert ans["choice"] == "b" and ans["probabilities"] == conf[MID]["c"]["probabilities"]
        assert ans["blend"] == {"models": ["model-mid"], "weights": [1.0]}
        assert calls == [SMALL, MID]

    # (b) Two positive-weight blend pools: primary 503 -> MID seeds, BIG blends with it; each queried once
    calls.clear()
    rt2 = router_mod.Router([SMALL], transport=tracking_transport({SMALL: 503}),
                            blend=[([MID], 1.0), ([BIG], 2.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt2, poll_s=60)) as c:
        asyncio.run(rt2.poll())
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": {"c": {"type": "choice"}}})
        assert r.status_code == 200, r.text
        ans = r.json()["answers"]["c"]
        assert ans["probabilities"] == pytest.approx({"a": 0.3, "b": 0.7})
        assert ans["blend"] == {"models": ["model-mid", "model-big"], "weights": [1.0, 2.0]}
        assert calls == [SMALL, MID, BIG]

    # (c) Auth errors (401/403) on primary must NEVER fall through to blend pools
    for code in (401, 403):
        calls.clear()
        rt_auth = router_mod.Router([SMALL], transport=tracking_transport({SMALL: code}),
                                    blend=[([MID], 1.0)], blend_weight=0.0)
        with TestClient(router_mod.app(rt_auth, poll_s=60)) as c:
            asyncio.run(rt_auth.poll())
            r = c.post("/v1/systemone", json={"state": "Doc", "questions": {"c": {"type": "choice"}}})
            assert r.status_code == code
            assert calls == [SMALL]

    # (d) Non-blendable certified question (max_error) preserves primary 503
    calls.clear()
    rt_cert = router_mod.Router([SMALL], transport=tracking_transport({SMALL: 503}),
                                blend=[([MID], 1.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt_cert, poll_s=60)) as c:
        asyncio.run(rt_cert.poll())
        r = c.post("/v1/systemone",
                   json={"state": "Doc", "questions": {"c": {"type": "choice", "max_error": 0.05}}})
        assert r.status_code == 503
        assert calls == [SMALL]


def test_router_zero_weight_primary_per_question_error_recovers_from_blend():
    """With blend_weight == 0 and errors=per_question, a primary per-question error on a plain blendable question
    recovers from positive-weight blend pools and cleans up usage.errors."""
    opts_11 = {f"o{i}": 0.01 for i in range(11)}
    opts_11["o10"] = 0.90
    opts_11_big = {f"o{i}": 0.01 for i in range(11)}
    opts_11_big["o10"] = 0.80
    opts_11_big["o0"] = 0.11

    def handler(req):
        host = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(req.content)
        qs = body["questions"]
        if host == SMALL:
            answers = {}
            errs = []
            traces = {}
            for q in qs:
                answers[q] = {"error": "at most 10 options", "code": "INVALID_REQUEST"}
                errs.append(q)
                traces[q] = {"candidates": None, "probabilities": None, "chosen": None,
                             "threshold": None, "action": "error", "reason": "at most 10 options"}
            out = {"model": "model-small", "answers": answers, "usage": {"errors": errs}}
            if body.get("trace"):
                out["trace"] = traces
            return httpx.Response(200, json=out)
        probs = opts_11 if host == MID else opts_11_big
        model = "model-mid" if host == MID else "model-big"
        answers = {q: _choice(probs) for q in qs}
        return httpx.Response(200, json={"model": model, "answers": answers, "usage": {}})

    # Single positive-weight pool + trace + errors removed from usage
    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                           blend=[([MID], 1.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "trace": True,
            "questions": {"c": {"type": "choice", "criteria": list(opts_11)}},
        })
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["answers"]["c"]["choice"] == "o10"
        assert data["answers"]["c"]["blend"] == {"models": ["model-mid"], "weights": [1.0]}
        assert "errors" not in data["usage"]
        assert data["trace"]["c"]["action"] == "answer"

    # Two positive-weight pools + a second non-blendable question that remains in usage.errors
    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                            blend=[([MID], 1.0), ([BIG], 1.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt2, poll_s=60)) as c:
        asyncio.run(rt2.poll())
        r = c.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "c": {"type": "choice", "criteria": list(opts_11)},
                "cert": {"type": "choice", "criteria": list(opts_11), "max_error": 0.05},
            },
        })
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["answers"]["c"]["choice"] == "o10"
        assert data["answers"]["c"]["probabilities"]["o10"] == pytest.approx(0.85)
        assert data["answers"]["c"]["blend"] == {"models": ["model-mid", "model-big"], "weights": [1.0, 1.0]}
        assert "error" in data["answers"]["cert"]
        assert data["usage"]["errors"] == ["cert"]


def test_router_active_blend_identity_in_capabilities_and_models():
    """Active blend exposes blend_weights in /v1/capabilities and ordered blend members in /v1/models."""
    seen_keys = []

    def handler(req):
        host = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/models":
            seen_keys.append((host, req.headers.get("x-api-key")))
            if host == BIG:
                return httpx.Response(503, json={"error": "loading"})
            name = "primary-m" if host == SMALL else "secondary-m"
            return httpx.Response(200, json={"models": [{"name": name, "model_weights": f"w-{name}"}]})
        return httpx.Response(200, json={"model": "primary-m", "limits": {}})

    # Active blend with 3 members (third fails /v1/models -> models: None)
    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                           blend=[([MID], 0.3), ([BIG], 0.6)], blend_weight=0.1)
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        caps = c.get("/v1/capabilities").json()
        assert caps["router"]["blend_models"] == 3
        assert caps["router"]["blend_weights"] == [0.1, 0.3, 0.6]

        models = c.get("/v1/models", headers={"X-API-Key": "tok"}).json()
        assert models["models"] == [{"name": "primary-m", "model_weights": "w-primary-m"}]
        assert models["blend"] == [
            {"weight": 0.1, "models": [{"name": "primary-m", "model_weights": "w-primary-m"}]},
            {"weight": 0.3, "models": [{"name": "secondary-m", "model_weights": "w-secondary-m"}]},
            {"weight": 0.6, "models": None},
        ]
        assert (MID, "tok") in seen_keys

    # Non-blend router returns main replica /v1/models verbatim (no blend field)
    plain = router_mod.Router([SMALL], transport=httpx.MockTransport(handler))
    with TestClient(router_mod.app(plain, poll_s=60)) as c:
        asyncio.run(plain.poll())
        m_plain = c.get("/v1/models").json()
        assert "blend" not in m_plain
        assert m_plain == {"models": [{"name": "primary-m", "model_weights": "w-primary-m"}]}


# -- 5. basal/auth.py: allowed_hosts empty entry rejection, malformed Host, dot Origin ------------------------------


def test_allowed_hosts_ignores_invalid_entries_and_blocks_malformed_host_and_dot_origin():
    hosts = auth_mod.allowed_hosts("127.0.0.1", "http://basal.lan")
    assert "" not in hosts
    assert auth_mod._host_of("user@evil.com") not in hosts

    hosts2 = auth_mod.allowed_hosts("127.0.0.1", "http://basal.lan, good.lan:8000, .")
    assert "" not in hosts2 and "good.lan" in hosts2

    assert auth_mod._same_origin("http://.:8000", "127.0.0.1:8000", "http", {"", "127.0.0.1"}) is False
    assert auth_mod._same_origin("http://.:8000", ".:8000", "http") is False

    app = auth_mod.host_check(
        Starlette(routes=[Route("/v1/systemone", lambda _: JSONResponse({"ok": True}), methods=["POST"])]),
        hosts={"", "127.0.0.1"},
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        for bad_host in ("user@evil.com", "evil.com/x", "[::1]evil", ":8000", "."):
            r = c.post("/v1/systemone", json={}, headers={"host": bad_host})
            assert r.status_code == 403, (bad_host, r.status_code)


# -- 6. basal/ui.py: @ in embedded URL password redaction & multipart without media in --ui full --------------------


def test_ui_redact_password_with_at_sign_in_embedded_url():
    assert ui_mod.redact("chat_vllm_args", "--proxy http://user:p@ss@host:8080/x") == "--proxy http://host:8080/x"
    assert (ui_mod.redact("urls", "http://u:a@b@h1/p?k=1,https://u2:c@d@h2/q#f")
            == "http://h1/p,https://h2/q")
    assert (ui_mod.redact("args", "http://h1/a/@user email@example.com")
            == "http://h1/a/@user email@example.com")


def test_ui_full_stores_parsed_json_for_multipart_without_media():
    """--ui full must store parsed JSON (not raw multipart wire bytes) even when a multipart request has no media."""
    srv = AppServer(Engine())
    a = server_mod.parser().parse_args(["--model", "toy", "--ui", "full"])
    u = ui_mod.UI(srv, a, "eager", vars(server_mod.parser().parse_args([])), full=True)
    app = server_mod.http_app(srv, "eager", ui=u)
    raw, ctype = encoded(mp_parts({"state": "hello", "questions": {"q": {"type": "noul"}}}))

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://basal") as c:
                r1 = await c.post("/v1/systemone", content=raw, headers={"content-type": ctype})
                r2 = await c.get("/ui/request/1")
                return r1, r2
        finally:
            w.cancel()

    r1, r2 = asyncio.run(go())
    assert r1.status_code == 200, r1.text
    assert r2.status_code == 200, r2.text
    got = r2.json()
    assert isinstance(got["request"], dict), got["request"]
    assert got["request"]["state"] == "hello"


# -- 7. Documentation accuracy ---------------------------------------------------------------------------------------


def test_r6_docs_accuracy():
    formats = (ROOT / "docs" / "FORMATS.md").read_text(encoding="utf-8")
    assert "(`--mode gguf` loads `CALIBRATION.json`)" not in formats
    assert "CALIBRATION.gguf.json" in formats
    for token in ("int8", "llamagraph", "mlx.metal", "vllm.<preset>", "tpu"):
        assert token in formats, token

    serving = (ROOT / "docs" / "SERVING.md").read_text(encoding="utf-8")
    assert "refit thresholds with `basal-calibrate` on the blend's output" not in serving
    assert 'b.route(ticket)  # {"route": "billing"' not in serving

    api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    assert "431" in api and "text/plain" in api


def test_router_zero_weight_primary_does_not_blend_classify_tasks():
    """Task type 'classify' is non-blendable: zero-weight primary errors/503 must not be overwritten by blend pools."""
    assert router_mod._blendable_question({"type": "classify", "labels": ["a", "b"]}) is False
    assert router_mod._blendable_question({"type": "choice", "criteria": ["a", "b"]}) is True

    main_url, sec_url = "http://main", "http://sec"
    seen = []

    def make_transport(primary_status):
        def handler(req):
            base = f"{req.url.scheme}://{req.url.host}"
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            seen.append(base)
            if base == main_url:
                if primary_status == 503:
                    return httpx.Response(503, json={"error": "down"})
                return httpx.Response(200, json={
                    "model": "m-main",
                    "answers": {"c": {"error": "custom primary error", "code": "INVALID_REQUEST"}},
                    "usage": {"errors": ["c"]},
                })
            return httpx.Response(200, json={
                "model": "m-sec",
                "answers": {"c": {"type": "classify", "choice": "a", "automated": True, "probabilities": {"a": 0.9, "b": 0.1}}},
            })
        return httpx.MockTransport(handler)

    # Case 1: primary per-question INVALID_REQUEST error on classify must be preserved verbatim (not overwritten with 503)
    seen.clear()
    rt = router_mod.Router([main_url], transport=make_transport(200), blend=[([sec_url], 1.0)], blend_weight=0.0)
    asyncio.run(rt.poll())
    req_body = json.dumps({
        "state": "doc",
        "errors": "per_question",
        "questions": {"c": {"type": "classify", "labels": ["a", "b"]}},
    }).encode()
    st, content, _ = asyncio.run(rt.forward("/v1/basal", req_body, {"content-type": "application/json"}))
    assert st == 200
    body = json.loads(content)
    assert body["answers"]["c"] == {"error": "custom primary error", "code": "INVALID_REQUEST"}
    assert seen == [main_url]

    # Case 2: primary 503 on classify task must stay 503 (never fall back to secondary's unblended automated decision)
    seen.clear()
    rt2 = router_mod.Router([main_url], transport=make_transport(503), blend=[([sec_url], 1.0)], blend_weight=0.0)
    asyncio.run(rt2.poll())
    st2, _, _ = asyncio.run(rt2.forward("/v1/basal", req_body, {"content-type": "application/json"}))
    assert st2 == 503
    assert seen == [main_url]
