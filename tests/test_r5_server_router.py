"""Regression tests for HTTP bounds, request parsing, startup placeholder, chat sidecar, router, MCP, and docs."""
import asyncio
import hashlib
import json
import math
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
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
from tests.test_http_status import AppServer, Engine
from tests.test_multipart import MediaApp, encoded, image, parts as mp_parts
from tests.test_router import _choice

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


# -- BoundedHttpProtocol: split CRLF, leading CRLF bypass, chunked trailer DoS ---------------------------------------


def test_bounded_http_protocol_split_crlf_leading_crlf_and_chunked_trailer():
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
        # (a) Split \r\n\r\n across TCP chunks followed by body larger than max_head returns 200
        body = b"x" * 2048
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                f"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r"
                .encode("ascii")
            )
            time.sleep(0.05)
            sock.sendall(b"\n" + body)
            resp = _recv_all(sock)
            assert b"200 OK" in resp and b'"len":2048' in resp, resp

        # (b) Leading \r\n\r\n before oversized headers cannot bypass header cap (returns 431)
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"\r\n\r\nGET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 2048 + b"\r\n\r\n")
            resp = _recv_all(sock)
            assert b"431" in resp, resp

        # (b2) Leading \r\n\r\n in separate chunk before oversized headers also returns 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"\r\n\r\n")
            time.sleep(0.03)
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 2048 + b"\r\n\r\n")
            resp = _recv_all(sock)
            assert b"431" in resp, resp

        # (c) Chunked request with oversized unterminated trailer returns 431 and closes
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                b"0\r\nX-Trailer: " + b"T" * 2048
            )
            resp = _recv_all(sock, timeout=1.0)
            assert b"431" in resp, resp

        # (c2) Multi-packet unterminated chunked trailer on POST also returns 431 and closes
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n")
            time.sleep(0.03)
            sock.sendall(b"0\r\nX-Trailer: " + b"T" * 2048)
            resp = _recv_all(sock, timeout=1.0)
            assert b"431" in resp, resp
    finally:
        srv.should_exit = True
        t.join(5)


# -- Request parsing: linear STRING regex, linear _param, check_values on multipart & no-pool, multipart offload -----


def test_string_regex_is_linear_on_unterminated_escaped_quotes():
    payload = b'"' + b'\\"' * 40_000
    t0 = time.perf_counter()
    out = req_mod.STRING.sub(b'""', payload)
    dt = time.perf_counter() - t0
    assert out == b'""'
    assert dt < 0.2, f"STRING regex took {dt:.3f}s on 40k escaped quotes"


def test_param_parser_is_linear_on_many_semicolons():
    val = 'form-data; x="' + ";" * 60_000 + '"; filename="a;b\\"c.txt"; name="request"'
    t0 = time.perf_counter()
    got = req_mod._param("content-disposition", val, "name")
    dt = time.perf_counter() - t0
    assert got == "request"
    assert dt < 0.15, f"_param took {dt:.3f}s on 60k quoted semicolons"
    assert req_mod._param("content-type", 'multipart/form-data; boundary="XyZ"', "boundary") == "XyZ"
    assert req_mod._param("content-disposition", "form-data; name*=utf-8''req%201", "name") == "req 1"
    assert req_mod._param("content-disposition", 'form-data; name*0="req"; name*1="uest"', "name") == "request"


def test_multipart_body_and_request_json_check_values_before_json_loads(monkeypatch):
    monkeypatch.setattr(req_mod, "MAX_PARSED", 640)
    monkeypatch.setattr(req_mod, "PARSE_FACTOR", 1)
    bomb = b'{"x":[' + b"[]," * 100 + b"[]]}"

    called = []
    orig_loads = req_mod.json.loads

    def spy_loads(*a, **kw):
        called.append(True)
        return orig_loads(*a, **kw)

    monkeypatch.setattr(req_mod.json, "loads", spy_loads)

    # multipart_body must refuse container bomb before json.loads
    raw = (b'--b\r\nContent-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n'
           + bomb + b"\r\n--b--\r\n")
    with pytest.raises(req_mod.RequestError, match="JSON values"):
        req_mod.multipart_body(raw, "multipart/form-data; boundary=b")
    assert not called

    # request_json with pool=None must also run check_values when len(raw) > BIG_BODY
    monkeypatch.setattr(req_mod, "BIG_BODY", 100)

    async def recv():
        return {"type": "http.request", "body": bomb, "more_body": False}

    req = Request({"type": "http", "method": "POST", "path": "/v1/systemone", "headers": []}, recv)
    with pytest.raises(req_mod.RequestError, match="JSON values"):
        asyncio.run(req_mod.request_json(req, pool=None))
    assert not called


def test_server_multipart_offloads_large_body_to_read_pool(monkeypatch):
    monkeypatch.setattr(server_mod, "BIG_BODY", 100)
    srv = MediaApp()
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=1)
    srv.read_pool = lambda: pool

    tids = []
    orig_mp = server_mod.multipart_body

    def spy_mp(*a, **kw):
        tids.append(threading.current_thread().ident)
        return orig_mp(*a, **kw)

    monkeypatch.setattr(server_mod, "multipart_body", spy_mp)
    main_tid = threading.current_thread().ident
    raw, ctype = encoded(mp_parts({"state": "x" * 200, "questions": {"q": {"type": "noul"}}}, (image(), "image/png")))
    assert len(raw) > 100

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server_mod.http_app(srv, "eager")),
                                         base_url="http://basal") as c:
                return await c.post("/v1/systemone", content=raw, headers={"content-type": ctype})
        finally:
            w.cancel()

    try:
        r = asyncio.run(go())
        assert r.status_code == 200
        assert tids and tids[0] != main_tid
    finally:
        pool.shutdown(wait=True)


# -- Starting placeholder: total header size cap (431) and total monotonic header timeout (408) ----------------------


def test_starting_placeholder_enforces_max_head_bytes_and_total_deadline(monkeypatch):
    monkeypatch.setattr(server_mod, "MAX_HEAD_BYTES", 1024)
    monkeypatch.setattr(server_mod, "HEAD_TIMEOUT_S", 0.35)
    st = server_mod.Starting("127.0.0.1", 0)
    assert st.httpd is not None and st.port
    try:
        # Valid request gets normal 503 JSON
        r = httpx.get(f"http://127.0.0.1:{st.port}/health", timeout=2.0)
        assert r.status_code == 503 and r.json() == {"status": "starting"}

        # Multiple short headers exceeding MAX_HEAD_BYTES total -> 431 and closed
        with socket.create_connection(("127.0.0.1", st.port), timeout=2.0) as sock:
            req = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n" + (b"X-H: " + b"A" * 200 + b"\r\n") * 10 + b"\r\n"
            sock.sendall(req)
            resp = _recv_all(sock, timeout=1.5)
            assert b"431" in resp, resp

        # Slowloris sending 1 header line every 0.12s exceeds 0.35s total deadline -> 408 and closed before finishing
        import select
        with socket.create_connection(("127.0.0.1", st.port), timeout=2.0) as sock:
            t0 = time.monotonic()
            sock.sendall(b"GET /health HTTP/1.1\r\n")
            for i in range(6):
                if select.select([sock], [], [], 0.12)[0]:
                    break
                try:
                    sock.sendall(f"X-Slow-{i}: v\r\n".encode("ascii"))
                except OSError:
                    break
            resp = _recv_all(sock, timeout=1.5)
            elapsed = time.monotonic() - t0
            assert b"408" in resp, resp
            assert elapsed < 1.0, f"total deadline did not apply (elapsed={elapsed:.3f}s)"
    finally:
        st.stop()


# -- ChatSidecar._has_external_media_url extended SSRF shapes --------------------------------------------------------


@pytest.mark.parametrize("part", [
    {"type": "image", "image": "http://169.254.169.254/a.png"},
    {"type": "image", "source": {"type": "url", "url": "http://169.254.169.254/a.png"}},
    {"type": "image_embeds", "image_embeds": "http://169.254.169.254/t.pt"},
    {"type": "image_embeds", "image_embeds": ["http://169.254.169.254/t.pt"]},
    {"type": "video_url", "video_url": [{"url": "http://169.254.169.254/v.mp4"}]},
    {"type": "input_file", "input_file": {"file_url": "https://internal.local/doc.pdf"}},
    {"type": "file", "file": {"file_data": "http://169.254.169.254/doc.pdf"}},
    {"type": "custom_media", "url": "http://169.254.169.254/x"},
    {"type": "custom_media", "custom_url": "http://169.254.169.254/x"},
])
def test_chat_sidecar_blocks_extended_external_media_urls(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is True


@pytest.mark.parametrize("part", [
    {"type": "text", "text": "See https://example.com"},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
    {"type": "image_embeds", "image_embeds": [[0.1, 0.2]]},
    {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "a.pdf"}},
    {"type": "input_audio", "input_audio": {"data": "UklGRiQAAABXQVZF", "format": "wav"}},
])
def test_chat_sidecar_allows_safe_inline_media_shapes(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is False


# -- Router _question_keys & blend_answer for score numeric indices and empty criteria -------------------------------


def test_blend_score_uses_canonical_index_order_and_empty_criteria_fallback():
    rev = {"type": "score", "score": 1.7, "probabilities": {"2": 0.8, "1": 0.1, "0": 0.1}, "confidence": 0.8}

    # Standard score question with text levels: server returns "0", "1", "2" keys
    q1 = {"type": "score", "levels": ["low", "mid", "high"]}
    out1 = router_mod.blend_answer(rev, [(1.0, "m1", rev), (1.0, "m2", rev)], question=q1)
    assert list(out1["probabilities"]) == ["0", "1", "2"]
    assert out1["score"] == pytest.approx(0 * 0.1 + 1 * 0.1 + 2 * 0.8)

    # Empty criteria falls back to levels
    q2 = {"type": "score", "criteria": [], "levels": ["low", "mid", "high"]}
    out2 = router_mod.blend_answer(rev, [(1.0, "m1", rev), (1.0, "m2", rev)], question=q2)
    assert list(out2["probabilities"]) == ["0", "1", "2"]
    assert out2["score"] == pytest.approx(1.7)

    # Index-like level names in reversed order ["2", "1", "0"] still index by 0, 1, 2
    q3 = {"type": "score", "levels": ["2", "1", "0"]}
    out3 = router_mod.blend_answer(rev, [(1.0, "m1", rev), (1.0, "m2", rev)], question=q3)
    assert list(out3["probabilities"]) == ["0", "1", "2"]
    assert out3["score"] == pytest.approx(1.7)


# -- Router bounds, Relay header filtering/leak, subnormal weights, --port 0 -----------------------------------------


def test_router_key_and_script_functions_are_bounded_to_prefix_limit():
    limit = router_mod.BLOCK * router_mod.KEY_BLOCKS
    big_latin_then_cyrillic = "a" * limit + "я" * (limit * 2)
    assert router_mod.script_of(big_latin_then_cyrillic) == "latin"

    sk = router_mod.state_key({"state": big_latin_then_cyrillic})
    assert sk is not None and len(sk) <= limit

    ck = router_mod.chat_key({"messages": [{"role": "user", "content": big_latin_then_cyrillic}]})
    assert ck is not None and len(ck) <= limit

    stk = router_mod.structured_key({"state": [{"text": big_latin_then_cyrillic}]})
    assert stk is not None and len(stk) <= limit


def test_router_relay_filters_non_latin1_headers_and_releases_on_error():
    closed = []

    class FakeUpstream(router_mod.Upstream):
        def __init__(self):
            pass

        async def aiter_raw(self):
            yield b"data: ok\n\n"

        async def aclose(self):
            closed.append(True)

    rt = router_mod.Router(["http://r1"])

    async def fake_forward(path, body, headers, relayed=None):
        if relayed is not None:
            relayed["content-type"] = "text/event-stream"
            relayed["x-bad"] = "val-\u2603"
        return 200, FakeUpstream(), "text/event-stream"

    rt.forward = fake_forward
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
        assert "x-bad" not in r.headers
        assert rt.in_flight == 0
        assert closed == [True]

    # When StreamingResponse/Relay init raises, upstream must still close and place must be released
    closed.clear()
    orig_init = router_mod.StreamingResponse.__init__ if hasattr(router_mod, "StreamingResponse") else None
    from starlette.responses import StreamingResponse

    def boom_init(self, *a, **kw):
        raise RuntimeError("bad relay")

    orig_sr = StreamingResponse.__init__
    StreamingResponse.__init__ = boom_init
    try:
        with TestClient(router_mod.app(rt, poll_s=60), raise_server_exceptions=False) as c:
            r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 500
            assert rt.in_flight == 0
            assert closed == [True]
    finally:
        StreamingResponse.__init__ = orig_sr
        _ = orig_init


def test_blend_subnormal_weights_do_not_underflow():
    a1 = _choice({"a": 0.4, "b": 0.35, "c": 0.25})
    a2 = _choice({"a": 0.4, "b": 0.35, "c": 0.25})
    w = 5e-324
    out = router_mod.blend_answer(a1, [(w, "m1", a1), (w, "m2", a2)])
    assert out["probabilities"] == pytest.approx({"a": 0.4, "b": 0.35, "c": 0.25})
    assert math.isfinite(out["confidence"]) and out["confidence"] == pytest.approx(0.4)


def test_router_main_port_zero_binds_once_and_announces_actual_port(monkeypatch, capsys):
    import uvicorn

    captured = {}

    class DummyServer:
        def __init__(self, config):
            captured["config"] = config

        def run(self, sockets=None):
            captured["sockets"] = sockets
            assert sockets and len(sockets) == 1
            captured["sock_port"] = sockets[0].getsockname()[1]

    monkeypatch.setattr(uvicorn, "Server", DummyServer)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: pytest.fail("should use Server.run(sockets=[sock]) for port 0"))
    router_mod.main(["--replicas", "http://127.0.0.1:19999", "--port", "0", "--ui", "on"])
    out = capsys.readouterr().out
    port = captured["sock_port"]
    assert port > 0
    assert f"port {port}" in out and "port 0" not in out
    assert f"http://127.0.0.1:{port}/ui" in out
    # Socket must be closed in finally
    assert captured["sockets"][0].fileno() == -1


# -- GGUF calibration_mismatch, MCP API_KEY UI ownership, ask_gates None ---------------------------------------------


def test_gguf_calibration_mismatch_detects_replaced_gguf(tmp_path):
    md = tmp_path / "model"
    md.mkdir()
    g1 = tmp_path / "a.gguf"
    g2 = tmp_path / "b.gguf"
    g1.write_bytes(b"GGUF-v1-weights")
    g2.write_bytes(b"GGUF-v2-replaced")
    c1 = calibrate_mod.external_content_id(md, "gguf", str(g1))
    c2 = calibrate_mod.external_content_id(md, "gguf", str(g2))
    assert c1 and c2 and c1 != c2

    cal = {"temperature_per_prim": {"noul": 1.0}, "fitted_on": {"model": str(md), "model_content": c1}}
    assert server_mod.calibration_mismatch(cal, str(md), md, kind="gguf", content=c1) is None
    why = server_mod.calibration_mismatch(cal, str(md), md, kind="gguf", content=c2)
    assert why is not None and "other model files" in why

    # Even with a HF revision set on both sides, an explicit content digest detects a replaced GGUF
    snap = tmp_path / "models--Org--m" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    cal_hf = {"temperature_per_prim": {"noul": 1.0},
              "fitted_on": {"model": "Org/m", "revision": "a" * 40, "model_content": c1}}
    assert server_mod.calibration_mismatch(cal_hf, "Org/m", snap, kind="gguf", content=c1) is None
    why_hf = server_mod.calibration_mismatch(cal_hf, "Org/m", snap, kind="gguf", content=c2)
    assert why_hf is not None and "other model files" in why_hf


def test_mcp_tool_call_records_api_key_owner_in_ui(tmp_path):
    alice_key = "basal_alice_secret_key_12345"
    bob_key = "basal_bob_secret_key_67890"
    keys_path = tmp_path / "keys.json"
    keys_path.write_text(json.dumps({"keys": [
        {"name": "alice", "sha256": hashlib.sha256(alice_key.encode()).hexdigest()},
        {"name": "bob", "sha256": hashlib.sha256(bob_key.encode()).hexdigest()},
    ]}), encoding="utf-8")

    import basal.mcp_server as mcp_mod
    srv = AppServer(Engine())
    a = server_mod.parser().parse_args(["--model", "toy", "--ui", "on", "--mcp", "on", "--api-keys", str(keys_path)])
    u = ui_mod.UI(srv, a, "eager", vars(server_mod.parser().parse_args([])))
    starlette_app = server_mod.http_app(srv, "eager", ui=u, mcp=mcp_mod.http(srv, "127.0.0.1"))
    app = auth_mod.protect(starlette_app, auth_mod.ApiKeys(keys_path))

    mcp_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "decide",
            "arguments": {
                "state": "Refund requested within 14 days.",
                "question": "Approve?",
                "options": ["yes", "no"],
            },
        },
    }

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with starlette_app.router.lifespan_context(starlette_app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as c:
                    r = await c.post("/mcp", json=mcp_body, headers={
                        "Authorization": f"Bearer {alice_key}",
                        "Accept": "application/json, text/event-stream",
                    })
                    s_alice = await c.get("/ui/state", headers={"Authorization": f"Bearer {alice_key}"})
                    s_bob = await c.get("/ui/state", headers={"Authorization": f"Bearer {bob_key}"})
                    return r, s_alice, s_bob
        finally:
            w.cancel()

    r, s_alice, s_bob = asyncio.run(go())
    assert r.status_code == 200 and not r.json()["result"].get("isError"), r.text
    alice_recent = s_alice.json()["recent"]
    bob_recent = s_bob.json()["recent"]
    assert any(row[1] == "/mcp" and row[2] == 200 for row in alice_recent), alice_recent
    assert not any(row[1] == "/mcp" for row in bob_recent), bob_recent


def test_ask_gates_accepts_null_choice_value():
    questions = {
        "q1": {"type": "choice", "criteria": [None, "a"]},
        "q2": {"type": "noul", "ask_if": {"q1": [None]}},
    }
    qs = [
        {"name": "q1", "type": "choice", "keys": [None, "a"], "options": ["null", "a"]},
        {"name": "q2", "type": "noul", "keys": ["true", "false"], "options": ["yes", "no"]},
    ]
    gates = server_mod.ask_gates(questions, qs)
    assert gates == [("q2", {"q1": {None}})]

    ans_keep = {"q1": {"type": "choice", "choice": None, "probabilities": {"null": 0.9, "a": 0.1}},
                "q2": {"type": "noul", "noul": 0.8}}
    assert server_mod.skip_answers(ans_keep, gates, qs) == []
    assert ans_keep["q2"] is not None

    ans_skip = {"q1": {"type": "choice", "choice": "a", "probabilities": {"null": 0.1, "a": 0.9}},
                "q2": {"type": "noul", "noul": 0.8}}
    assert server_mod.skip_answers(ans_skip, gates, qs) == ["q2"]
    assert ans_skip["q2"] is None


# -- Documentation fixes ---------------------------------------------------------------------------------------------


def test_r5_docs_accuracy():
    gguf = (ROOT / "docs" / "GGUF.md").read_text(encoding="utf-8")
    assert "$HOME/basal-engine[gguf-export]" not in gguf
    assert "$HOME/basal[gguf-export]" in gguf

    serving = (ROOT / "docs" / "SERVING.md").read_text(encoding="utf-8")
    assert "basal-serve --model Remek/basal-3.0-max --mode fast --llama-graph on --graph-memory-gb" in serving
    assert "(images included)" not in serving
    assert "GPU's free memory" not in serving
    assert "Origin" in serving and "POST" in serving and "--allowed-hosts" in serving

    whats_new = (ROOT / "docs" / "WHATS_NEW.md").read_text(encoding="utf-8")
    assert "basal-serve's `--api-key` guards" not in whats_new
    assert "basal-serve's `--api-keys` guards" in whats_new
    assert "the design effect is the mean group size" not in whats_new
    assert "Kish design effect" in whats_new

    rel = (ROOT / "docs" / "RELEASE_NOTES_3_0_5.md").read_text(encoding="utf-8")
    assert "with its own `--api-key`." not in rel
    assert "with its own `--api-keys`." in rel


def test_starting_placeholder_stops_single_line_byte_trickle(monkeypatch):
    """Single-line byte trickle without newline must still hit HEAD_TIMEOUT_S total deadline -> 408."""
    import select
    monkeypatch.setattr(server_mod, "MAX_HEAD_BYTES", 1024)
    monkeypatch.setattr(server_mod, "HEAD_TIMEOUT_S", 0.30)
    st = server_mod.Starting("127.0.0.1", 0)
    try:
        with socket.create_connection(("127.0.0.1", st.port), timeout=2.0) as sock:
            t0 = time.monotonic()
            sock.sendall(b"GET /")
            for _ in range(8):
                if select.select([sock], [], [], 0.10)[0]:
                    break
                try:
                    sock.sendall(b"a")
                except OSError:
                    break
            resp = _recv_all(sock, timeout=1.5)
            elapsed = time.monotonic() - t0
            assert b"408" in resp, resp
            assert elapsed < 0.9, f"single-line trickle bypassed total deadline ({elapsed:.3f}s)"
    finally:
        st.stop()


def test_param_rfc2231_unknown_charset_unicode_digit_and_split_utf8():
    """Rewritten _param handles unknown charsets, Unicode superscript digits, and split multi-byte UTF-8 safely."""
    assert req_mod._param("content-disposition", "form-data; name*=bogus''request", "name") == "request"
    assert req_mod._param("content-disposition", "form-data; name*\u00b2=foo", "name") is None
    assert req_mod._param("content-disposition", "form-data; name*0*=utf-8''%E2; name*1*=%9C%93", "name") == "\u2713"


def test_chat_sidecar_blocks_uppercase_url_and_top_level_file_data():
    assert sidecar_mod._has_external_media_url(
        {"messages": [{"role": "user", "content": [{"type": "image", "URL": "http://169.254.169.254/x"}]}]}
    )
    assert sidecar_mod._has_external_media_url(
        {"messages": [{"role": "user", "content": [{"type": "input_file", "file_data": "http://10.0.0.1/secret"}]}]}
    )
