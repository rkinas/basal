"""Regression tests for wire-level HTTP/1.1 framing, router blend/gates/models, GGUF calibration, UI redact,
chat sidecar media URL validation, and Host/Origin checks."""
import asyncio
import json
import select
import socket
import sys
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
from tests.test_router import BIG, MID, SMALL, _choice


def _make_protocol(impl, max_head=512, head_timeout=2.0):
    if impl == "h11":
        orig = sys.modules.get("uvicorn.protocols.http.httptools_impl", ...)
        sys.modules["uvicorn.protocols.http.httptools_impl"] = None
        try:
            proto = req_mod.bounded_http_protocol(max_head=max_head, head_timeout=head_timeout)
        finally:
            if orig is ...:
                sys.modules.pop("uvicorn.protocols.http.httptools_impl", None)
            else:
                sys.modules["uvicorn.protocols.http.httptools_impl"] = orig
        from uvicorn.protocols.http.h11_impl import H11Protocol
        assert issubclass(proto, H11Protocol)
        return proto
    proto = req_mod.bounded_http_protocol(max_head=max_head, head_timeout=head_timeout)
    from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    assert issubclass(proto, HttpToolsProtocol)
    return proto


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
            data = sock.recv(8192)
        except (TimeoutError, OSError):
            break
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


def _send_chunks_and_recv(sock, payload, chunk_size=4096, timeout=2.0):
    """Send payload while draining incoming bytes so an early server 431 + close is captured before TCP RST."""
    sock.settimeout(0.05)
    got = []
    pos = 0
    while pos < len(payload):
        try:
            n = sock.send(payload[pos:pos + chunk_size])
            if n <= 0:
                break
            pos += n
        except OSError:
            break
        while select.select([sock], [], [], 0.0)[0]:
            try:
                d = sock.recv(8192)
            except OSError:
                d = b""
            if not d:
                return b"".join(got)
            got.append(d)
    got.append(_recv_all(sock, timeout=timeout))
    return b"".join(got)


def _echo_app():
    async def echo(request):
        body = await request.body()
        return JSONResponse({"ok": True, "len": len(body)})

    return Starlette(routes=[
        Route("/health", lambda _: JSONResponse({"status": "ok"})),
        Route("/echo", echo, methods=["POST"]),
    ])


# -- 1. basal/request.py: wire-level HTTP/1.1 framing validator (both httptools and h11) -----------------------------


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_wire_validator_blocks_pipelined_ows_and_leading_crlf(impl):
    """Pipelined 50 KB OWS header and 50 KB leading CRLFs must return 431 on both httptools and h11."""
    srv, t, port = _run_uvicorn(_echo_app(), _make_protocol(impl, max_head=512, head_timeout=2.0))
    try:
        req1 = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"

        # (a) Pipelined 50 KB OWS header in same packet
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                req1
                + b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: "
                + b" " * 50_000
                + b"\r\nConnection: close\r\n\r\n",
            )
            assert b"431" in resp, (impl, resp[:200])

        # (b) Pipelined 50 KB leading CRLFs
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                req1
                + b"\r\n" * 25_000
                + b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            assert b"431" in resp, (impl, resp[:200])
    finally:
        srv.should_exit = True
        t.join(5)


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_wire_validator_blocks_split_pipelined_chunk_extension(impl):
    """Pipelined chunked request with 50 KB chunk extension split across packets must return 431."""
    srv, t, port = _run_uvicorn(_echo_app(), _make_protocol(impl, max_head=512, head_timeout=2.0))
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                b"1;" + b"x" * 200
            )
            time.sleep(0.03)
            resp = _send_chunks_and_recv(sock, b"x" * 50_000 + b"\r\na\r\n0\r\n\r\n", chunk_size=2500)
            assert b"431" in resp, (impl, resp[:200])
    finally:
        srv.should_exit = True
        t.join(5)


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_wire_validator_prevents_credit_farming_and_blocks_ows_trailers(impl):
    """No credit farming via pipelined GETs or thousands of tiny chunks before oversized extension or OWS trailer."""
    srv, t, port = _run_uvicorn(_echo_app(), _make_protocol(impl, max_head=512, head_timeout=2.0))
    try:
        # (a) 700 pipelined GETs after a 10 KB chunk extension
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            payload = (
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                b"1;" + b"x" * 10_000 + b"\r\na\r\n0\r\n\r\n"
                + b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n" * 700
            )
            resp = _send_chunks_and_recv(sock, payload)
            assert b"431" in resp, (impl, resp[:200])

        # (b) 6,000 small chunks before a 1500 B chunk extension
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            payload = (
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                + b"1\r\na\r\n" * 6_000
                + b"1;" + b"e" * 1500 + b"\r\na\r\n0\r\n\r\n"
            )
            resp = _send_chunks_and_recv(sock, payload)
            assert b"431" in resp, (impl, resp[:200])

        # (c) 6,000 small chunks before a 50 KB OWS trailer
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            payload = (
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                + b"1\r\na\r\n" * 6_000
                + b"0\r\nX-Trailer: " + b" " * 50_000 + b"\r\n\r\n"
            )
            resp = _send_chunks_and_recv(sock, payload)
            assert b"431" in resp, (impl, resp[:200])
    finally:
        srv.should_exit = True
        t.join(5)


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_wire_validator_no_false_431_on_valid_pipelined_chunked_and_split_next_header(impl):
    """Valid pipelined chunked (framing=292 < 512) followed by valid next request (~340 B < 512) split mid-header -> 200."""
    srv, t, port = _run_uvicorn(_echo_app(), _make_protocol(impl, max_head=512, head_timeout=2.0))
    try:
        req1 = (
            b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"1;" + b"x" * 289 + b"\r\na\r\n0\r\n\r\n"
        )  # extension part ";xxx...\r\n" = 292 bytes < 512
        req2_part1 = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-A: " + b"a" * 150 + b"\r\n"
        req2_part2 = b"X-B: " + b"b" * 120 + b"\r\nConnection: close\r\n\r\n"
        assert 300 < len(req2_part1 + req2_part2) < 512

        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(req1 + req2_part1)
            time.sleep(0.05)
            sock.sendall(req2_part2)
            resp = _recv_all(sock, timeout=2.0)
            assert b"431" not in resp, (impl, resp)
            assert resp.count(b"200 OK") == 2 and b'"len":1' in resp, (impl, resp)

        # Multi-packet split: headers -> chunk with 292 B extension -> final 0\r\n\r\n + partial next req -> rest
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n")
            time.sleep(0.03)
            sock.sendall(b"1;" + b"x" * 289 + b"\r\na\r\n")
            time.sleep(0.03)
            sock.sendall(b"0\r\n\r\n" + req2_part1)
            time.sleep(0.03)
            sock.sendall(req2_part2)
            resp = _recv_all(sock, timeout=2.0)
            assert b"431" not in resp, (impl, resp)
            assert resp.count(b"200 OK") == 2 and b'"len":1' in resp, (impl, resp)
    finally:
        srv.should_exit = True
        t.join(5)


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_wire_validator_pipelined_get_plus_large_post_and_1byte_split_chunks(impl):
    """Valid pipelined GET + POST (1000 B body > max_head=512) -> both 200; 1-byte-split 300 chunks -> 200;
    bogus Upgrade cannot bypass pipelined 431."""
    srv, t, port = _run_uvicorn(_echo_app(), _make_protocol(impl, max_head=512, head_timeout=2.0))
    try:
        # (a) Valid pipelined GET + POST with 1000 B body (> max_head=512)
        body = b"z" * 1000
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                + f"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                .encode("ascii")
                + body
            )
            resp = _recv_all(sock, timeout=2.0)
            assert b"431" not in resp and b"500" not in resp, (impl, resp)
            assert resp.count(b"200 OK") == 2 and b'"len":1000' in resp, (impl, resp)

        # (b) 1-byte-at-a-time split of 300 normal chunks -> 200 OK
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            wire = b"1\r\na\r\n" * 300 + b"0\r\n\r\n"
            for i in range(len(wire)):
                sock.sendall(wire[i:i + 1])
            resp = _recv_all(sock, timeout=2.0)
            assert b"200 OK" in resp and b'"len":300' in resp, (impl, resp)

        # (c) Bogus Upgrade header cannot enter passthrough to bypass pipelined 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: bogus\r\n\r\n"
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 5000 + b"\r\nConnection: close\r\n\r\n"
            )
            resp = _recv_all(sock, timeout=2.0)
            assert b"431" in resp, (impl, resp[:200])

        # (d) Pipelined 5 KB chunk extension -> 431 on both httptools and h11
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                b"1;" + b"x" * 5000 + b"\r\na\r\n0\r\n\r\n",
            )
            assert b"431" in resp, (impl, resp[:200])

        # (e) h11 TE: chunked + CL: 4 pipelined with oversized header -> 431 (no passthrough bypass)
        if impl == "h11":
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                resp = _send_chunks_and_recv(
                    sock,
                    b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n"
                    b"0\r\n\r\n"
                    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 5000 + b"\r\nConnection: close\r\n\r\n",
                )
                assert b"431" in resp, (impl, resp[:200])
    finally:
        srv.should_exit = True
        t.join(5)


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_wire_validator_head_timeout_on_second_keepalive_request(impl):
    """Keep-alive idle after req1 must NOT 408; starting partial req2 and stalling MUST 408."""
    srv, t, port = _run_uvicorn(_echo_app(), _make_protocol(impl, max_head=512, head_timeout=0.3))
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            first = sock.recv(4096)
            assert b"200 OK" in first, (impl, first)
            # Idle longer than head_timeout: connection remains open
            time.sleep(0.45)
            # Now start a second request and stall mid-header -> must receive 408
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            t0 = time.monotonic()
            second = _recv_all(sock, timeout=2.0)
            assert time.monotonic() - t0 < 1.5
            assert b"408" in second, (impl, second)
    finally:
        srv.should_exit = True
        t.join(5)


# -- 2. basal/router.py: blend_weight==0 4xx seed, per-question recovery/preservation, _gates, /v1/models -----------


def test_router_zero_weight_forward_preserves_seed_4xx_instead_of_primary_503():
    """With blend_weight == 0 and primary 5xx, a seed pool's 4xx (422, 400, 413, 429, 401, 403) must not be dropped
    in favor of primary's 503."""
    for seed_status in (422, 400, 413, 429, 401, 403):
        calls = []

        def handler(req, st=seed_status):
            base = f"{req.url.scheme}://{req.url.host}"
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            calls.append(base)
            if base == SMALL:
                return httpx.Response(503, json={"error": "primary down"})
            hdrs = {"retry-after": "9"} if st == 429 else {}
            return httpx.Response(st, headers=hdrs, json={"error": f"seed says {st}"})

        rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                               blend=[([MID], 0.5), ([BIG], 0.5)], blend_weight=0.0)
        with TestClient(router_mod.app(rt, poll_s=60)) as c:
            asyncio.run(rt.poll())
            r = c.post("/v1/systemone", json={"state": "Doc", "questions": {"c": {"type": "choice"}}})
            assert r.status_code == seed_status, (seed_status, r.status_code, r.text)
            assert r.json() == {"error": f"seed says {seed_status}"}
            if seed_status == 429:
                assert r.headers.get("retry-after") == "9"
            if seed_status in (401, 403):
                assert calls == [SMALL, MID]  # auth error stops immediately without probing BIG


def test_router_blend_recovers_seed_per_question_error_and_preserves_positive_weight_errors():
    """(a) --blend-weights 0 0.5 0.5, main down, b2 fails q1, b3 answers q1 -> q1 recovers from b3;
    (b) when no positive-weight pool answers a per_question error, preserve positive-weight error dict instead of 503."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(req.content)
        qs = body["questions"]
        if base == SMALL:
            return httpx.Response(503, json={"error": "main down"})
        if base == MID:
            ans = {}
            errs = []
            tr = {}
            for q in qs:
                if q == "q1":
                    ans[q] = {"error": "mid cannot answer q1", "code": "INVALID_REQUEST"}
                    errs.append(q)
                    tr[q] = {"candidates": None, "probabilities": None, "chosen": None,
                             "threshold": None, "action": "error", "reason": "mid cannot answer q1"}
                elif q == "q_both_err":
                    ans[q] = {"error": "mid invalid q_both_err", "code": "INVALID_REQUEST"}
                    errs.append(q)
                    tr[q] = {"candidates": None, "probabilities": None, "chosen": None,
                             "threshold": None, "action": "error", "reason": "mid invalid q_both_err"}
                else:
                    ans[q] = _choice({"a": 0.2, "b": 0.8})
                    tr[q] = {"candidates": ["a", "b"], "probabilities": {"a": 0.2, "b": 0.8},
                             "chosen": "b", "threshold": None, "action": "answer", "reason": "mid"}
            usage = {"errors": errs} if errs else {}
            out = {"model": "model-mid", "answers": ans, "usage": usage}
            if body.get("trace"):
                out["trace"] = tr
            return httpx.Response(200, json=out)
        # BIG
        ans = {}
        errs = []
        for q in qs:
            if q == "q_both_err":
                ans[q] = {"error": "big invalid q_both_err", "code": "INVALID_REQUEST"}
                errs.append(q)
            else:
                ans[q] = _choice({"a": 0.8, "b": 0.2})
        usage = {"errors": errs} if errs else {}
        return httpx.Response(200, json={"model": "model-big", "answers": ans, "usage": usage})

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                           blend=[([MID], 0.5), ([BIG], 0.5)], blend_weight=0.0)
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "trace": True,
            "questions": {
                "q1": {"type": "choice", "criteria": ["a", "b"]},
                "q2": {"type": "choice", "criteria": ["a", "b"]},
                "q_both_err": {"type": "choice", "criteria": ["a", "b"]},
            },
        })
        assert r.status_code == 200, r.text
        data = r.json()
        # q1 recovered from BIG
        assert data["answers"]["q1"]["choice"] == "a"
        assert data["answers"]["q1"]["blend"] == {"models": ["model-big"], "weights": [0.5]}
        # q2 blended MID + BIG
        assert data["answers"]["q2"]["probabilities"] == pytest.approx({"a": 0.5, "b": 0.5})
        # q_both_err preserved INVALID_REQUEST (NOT overwritten with SERVICE_UNAVAILABLE)
        assert data["answers"]["q_both_err"]["code"] == "INVALID_REQUEST"
        assert data["usage"]["errors"] == ["q_both_err"]
        assert data["trace"]["q1"]["action"] == "answer"
        assert data["trace"]["q_both_err"]["action"] == "error"

    # Also test: blend_weight == 0, primary returns INVALID_REQUEST (or valid), positive-weight MID returns INVALID_REQUEST
    def handler2(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "q_prim_err": {"error": "primary err", "code": "INVALID_REQUEST"},
                    "q_prim_ok": _choice({"a": 0.9, "b": 0.1}),
                },
                "usage": {"errors": ["q_prim_err"]},
            })
        ans = {q: {"error": f"mid err {q}", "code": "INVALID_REQUEST"} for q in qs}
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": list(qs)}})

    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler2),
                            blend=[([MID], 1.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt2, poll_s=60)) as c:
        asyncio.run(rt2.poll())
        r2 = c.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "q_prim_err": {"type": "choice", "criteria": ["a", "b"]},
                "q_prim_ok": {"type": "choice", "criteria": ["a", "b"]},
            },
        })
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["answers"]["q_prim_err"] == {"error": "mid err q_prim_err", "code": "INVALID_REQUEST"}
        assert d2["answers"]["q_prim_ok"] == {"error": "mid err q_prim_ok", "code": "INVALID_REQUEST"}
        assert set(d2["usage"]["errors"]) == {"q_prim_err", "q_prim_ok"}


def test_router_gates_zero_weight_failover_and_usage_errors_merge():
    """(a) _gates() with blend_weight == 0 fails over when primary (or seed pool) returns 5xx on gated re-ask;
    (b) _gates() merges r2.usage.errors into resp.usage.errors cleanly without duplicates."""
    calls = []
    fail_small_on_child = [True]
    child_err_mode = [False]

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(req.content)
        qs = body["questions"]
        calls.append((base, sorted(qs)))
        if base == SMALL:
            if "p" in qs:
                # SMALL says p=a, skips c (which requires p=b)
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {"p": _choice({"a": 0.9, "b": 0.1}), "c": None},
                    "usage": {"skipped": ["c"]},
                })
            if fail_small_on_child[0]:
                return httpx.Response(503, json={"error": "small died"})
        if child_err_mode[0] and "c" in qs and "p" not in qs:
            return httpx.Response(200, json={
                "model": "model-" + req.url.host,
                "answers": {"c": {"error": "child invalid", "code": "INVALID_REQUEST"}},
                "usage": {"errors": ["c"]},
            })
        out = {}
        for q in qs:
            if q == "p":
                out[q] = _choice({"a": 0.1, "b": 0.9})
            else:
                out[q] = _choice({"x": 0.8, "y": 0.2} if base == MID else {"x": 0.4, "y": 0.6})
        return httpx.Response(200, json={"model": "model-" + req.url.host, "answers": out, "usage": {}})

    # Case 1: SMALL fails with 503 during _gates -> fails over to MID (seed) and blends with BIG (each queried once)
    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                           blend=[([MID], 1.0), ([BIG], 1.0)], blend_weight=0.0)
    req_json = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b"]},
            "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["b"]}},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json=req_json)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["answers"]["p"]["choice"] == "b"
        assert data["answers"]["c"]["probabilities"] == pytest.approx({"x": 0.6, "y": 0.4})
        assert data["answers"]["c"]["blend"] == {"models": ["model-mid", "model-big"], "weights": [1.0, 1.0]}
        assert "skipped" not in data["usage"]
        # Re-ask for c hit SMALL (503), then MID (seed) and BIG (blend) — MID not queried twice!
        c_calls = [b for b, qnames in calls if qnames == ["c"]]
        assert c_calls == [SMALL, MID, BIG]

        # Case 2: Re-ask for c returns per-question error -> merged into resp["usage"]["errors"]
        calls.clear()
        child_err_mode[0] = True
        r2 = c.post("/v1/systemone", json=req_json)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["answers"]["c"] == {"error": "child invalid", "code": "INVALID_REQUEST"}
        assert d2["usage"]["errors"] == ["c"]

    # Case 3: Initial request seeded by MID (SMALL down), then MID dies (503) during _gates -> skips MID, fails over to BIG
    seed_calls = []

    def handler_seed_dies(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        seed_calls.append((base, sorted(qs)))
        if base == SMALL:
            return httpx.Response(503, json={"error": "main down"})
        if base == MID:
            if "p" in qs:
                # MID says p=a (skips c), BIG says p=b -> blended p=b -> c becomes eligible!
                return httpx.Response(200, json={
                    "model": "model-mid",
                    "answers": {"p": _choice({"a": 0.6, "b": 0.4}), "c": None},
                    "usage": {"skipped": ["c"]},
                })
            return httpx.Response(503, json={"error": "mid died on gated child"})
        out = {q: _choice({"a": 0.1, "b": 0.9}) if q == "p" else _choice({"x": 0.9, "y": 0.1}) for q in qs}
        return httpx.Response(200, json={"model": "model-big", "answers": out, "usage": {}})

    rt_seed = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_seed_dies),
                                blend=[([MID], 0.5), ([BIG], 0.5)], blend_weight=0.0)
    with TestClient(router_mod.app(rt_seed, poll_s=60)) as c:
        asyncio.run(rt_seed.poll())
        r3 = c.post("/v1/systemone", json=req_json)
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["answers"]["p"]["choice"] == "b"
        assert d3["answers"]["c"]["choice"] == "x"
        assert d3["answers"]["c"]["blend"] == {"models": ["model-big"], "weights": [0.5]}
        assert [b for b, qnames in seed_calls if qnames == ["c"]] == [MID, BIG]


def test_router_models_blend_retries_invalid_json_and_zero_weight_main_down():
    """GET /v1/models with --blend:
    (a) retries next ready replica in a blend pool on 200 invalid/non-dict JSON;
    (b) with blend_weight == 0 and main_ready() empty, falls back to first ready positive-weight blend pool."""
    bad1, bad2, good = "http://bad1", "http://bad2", "http://good"

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(503 if base == SMALL else 200, json={"status": "ok"})
        if base == bad1:
            return httpx.Response(200, content=b"not-valid-json")
        if base == bad2:
            return httpx.Response(200, json=["not", "a", "dict"])
        if base == good:
            return httpx.Response(200, json={"models": [{"name": "good-m"}]})
        if base == BIG:
            return httpx.Response(200, json={"models": [{"name": "big-m"}]})
        return httpx.Response(503, json={"error": "down"})

    # (a) Main up, blend pool has bad1 (invalid JSON), bad2 (list JSON), good (valid dict)
    def handler_main_up(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if base == SMALL:
            return httpx.Response(200, json={"status": "ok"} if req.url.path == "/health"
                                  else {"models": [{"name": "main-m"}]})
        return handler(req)

    rt1 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_main_up),
                            blend=[([bad1, bad2, good], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt1, poll_s=60)) as c:
        asyncio.run(rt1.poll())
        r = c.get("/v1/models")
        assert r.status_code == 200, r.text
        assert r.json()["blend"] == [
            {"weight": 0.5, "models": [{"name": "main-m"}]},
            {"weight": 0.5, "models": [{"name": "good-m"}]},
        ]

    # (b) Main down, blend_weight == 0 -> falls back to first ready positive-weight blend pool
    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                            blend=[([bad1, bad2, good], 0.4), ([BIG], 0.6)], blend_weight=0.0)
    with TestClient(router_mod.app(rt2, poll_s=60)) as c:
        asyncio.run(rt2.poll())
        r = c.get("/v1/models")
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["models"] == [{"name": "good-m"}]
        assert data["blend"] == [
            {"weight": 0.0, "models": None},
            {"weight": 0.4, "models": [{"name": "good-m"}]},
            {"weight": 0.6, "models": [{"name": "big-m"}]},
        ]

    # (c) Main down, blend_weight > 0 -> still 503
    rt3 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                            blend=[([good], 1.0)], blend_weight=0.5)
    with TestClient(router_mod.app(rt3, poll_s=60)) as c:
        asyncio.run(rt3.poll())
        assert c.get("/v1/models").status_code == 503


# -- 3. basal/server.py: llamacpp/ollama model_content & --mode gguf --calibration <custom.json> ---------------------


@pytest.mark.parametrize("mode", ["llamacpp", "ollama"])
def test_remote_external_modes_never_hash_local_gguf(tmp_path, monkeypatch, mode):
    """llamacpp and ollama talk to remote HTTP servers and must NOT compute external_content_id from local .gguf files."""
    md = tmp_path / "basal-model"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    local_gguf = md / "decoy.gguf"
    local_gguf.write_bytes(b"DECOY-GGUF-BYTES" * 32)

    monkeypatch.setattr(server_mod, "LlamaCppBackend", lambda *a, **kw: StubBackend())
    monkeypatch.setattr(server_mod, "OllamaBackend", lambda *a, **kw: StubBackend())
    monkeypatch.setattr(server_mod, "resolve", lambda m, revision=None, **_: Path(m))

    argv = ["--mode", mode, "--model", str(md), "--no-calibration"]
    if mode == "ollama":
        argv += ["--ollama-model", "basal:q8_0"]
    a = server_mod.parser().parse_args(argv)
    srv = server_mod.Server(a)
    assert srv.model_content is None
    assert server_mod.content_of(srv) is None
    entry = server_mod.models_entry(srv, mode)
    assert entry["model_content"] is None


def test_gguf_custom_calibration_without_engine_still_verifies_model_content(tmp_path, monkeypatch):
    """--mode gguf --calibration <custom.json> with fitted_on.model_content and no engine field must still verify
    against the served GGUF's digest."""
    md = tmp_path / "basal-gguf-model"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    gguf_a = md / "model-q8.gguf"
    gguf_b = tmp_path / "other-q4.gguf"
    gguf_a.write_bytes(b"GGUF-A-WEIGHTS" * 32)
    gguf_b.write_bytes(b"GGUF-B-WEIGHTS" * 32)

    digest_a = calibrate_mod.external_content_id(md, "gguf", str(gguf_a))
    digest_b = calibrate_mod.external_content_id(md, "gguf", str(gguf_b))
    assert digest_a and digest_b and digest_a != digest_b

    custom_wrong = tmp_path / "custom_wrong.json"
    custom_wrong.write_text(json.dumps({
        "temperature_per_prim": {"choice": 1.1, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {"model": str(md), "model_content": digest_b, "tool": "basal-calibrate 3.0.5"},
    }), encoding="utf-8")

    custom_right = tmp_path / "custom_right.json"
    custom_right.write_text(json.dumps({
        "temperature_per_prim": {"choice": 1.1, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {"model": str(md), "model_content": digest_a, "tool": "basal-calibrate 3.0.5"},
    }), encoding="utf-8")

    monkeypatch.setattr(server_mod, "GGUFBackend", lambda *a, **kw: StubBackend())
    monkeypatch.setattr(server_mod, "resolve", lambda m, revision=None, **_: Path(m))

    # Wrong digest in custom file without "engine" -> cal_mismatch flagged & thresholds stripped
    a_wrong = server_mod.parser().parse_args([
        "--mode", "gguf", "--model", str(md), "--gguf", str(gguf_a), "--calibration", str(custom_wrong),
    ])
    srv_wrong = server_mod.Server(a_wrong)
    assert srv_wrong.cal_mismatch is not None and "other model files" in srv_wrong.cal_mismatch
    assert "thresholds" not in srv_wrong.cal

    # Strict mode refuses it
    a_strict = server_mod.parser().parse_args([
        "--mode", "gguf", "--model", str(md), "--gguf", str(gguf_a),
        "--calibration", str(custom_wrong), "--strict-calibration",
    ])
    with pytest.raises(SystemExit, match="strict-calibration"):
        server_mod.Server(a_strict)

    # Matching digest passes strict calibration
    a_ok = server_mod.parser().parse_args([
        "--mode", "gguf", "--model", str(md), "--gguf", str(gguf_a),
        "--calibration", str(custom_right), "--strict-calibration",
    ])
    srv_ok = server_mod.Server(a_ok)
    assert srv_ok.cal_mismatch is None and "thresholds" in srv_ok.cal

    # Explicit non-external fitted_on.engine ("bf16") does not compare against ext_content
    custom_bf16 = tmp_path / "custom_bf16.json"
    custom_bf16.write_text(json.dumps({
        "temperature_per_prim": {"choice": 1.1, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {"model": str(md), "engine": "bf16", "model_content": "deadbeef" * 8, "tool": "basal-calibrate 3.0.5"},
    }), encoding="utf-8")
    a_bf16 = server_mod.parser().parse_args([
        "--mode", "gguf", "--model", str(md), "--gguf", str(gguf_a), "--calibration", str(custom_bf16),
    ])
    srv_bf16 = server_mod.Server(a_bf16)
    assert srv_bf16.cal_mismatch is None


# -- 4. basal/ui.py: redact() with commas and semicolons inside URLs -------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    ("http://user:p,ass@host/x", "http://host/x"),
    ("http://user:p;ass@host/x", "http://host/x"),
    ("http://host/path?a=1,token=SECRET", "http://host/path"),
    ("http://host/path?a=1;token=SECRET", "http://host/path"),
    ("http://host/path#frag,token=SECRET", "http://host/path"),
    ("--proxy http://user:p,ass@host/x", "--proxy http://host/x"),
    ("--proxy http://user:p;ass@host/x", "--proxy http://host/x"),
    ("--url http://host/path?a=1,token=SECRET", "--url http://host/path"),
    ("--url http://host/path?a=1;token=SECRET", "--url http://host/path"),
    ("--url http://host/path#frag,token=SECRET", "--url http://host/path"),
    ("http://u1:p,1@h1/a?a=1,tok=S1,http://u2:p;2@h2/b?b=2;tok=S2", "http://h1/a,http://h2/b"),
    ("http://u:p,ass@host/x?next=http://other", "http://host/x"),
    ("a=http://u:p@h/x?token=t,b=https://g/y", "a=http://h/x,b=https://g/y"),
])
def test_ui_redact_handles_commas_and_semicolons_inside_urls(raw, expected):
    out = ui_mod.redact("upstream", raw)
    assert out == expected
    for secret in ("p,ass", "p;ass", "SECRET", "S1", "S2"):
        assert secret not in out


# -- 5. basal/chat_sidecar.py: nested data/file_data recursion & schemed non-data URIs without :// -------------------


@pytest.mark.parametrize("part", [
    {"type": "input_audio", "input_audio": "file:/etc/passwd"},
    {"type": "input_audio", "input_audio": {"data": "file:/etc/passwd", "format": "wav"}},
    {"type": "input_audio", "input_audio": {"data": ["http://127.0.0.1:8001/a.wav"], "format": "wav"}},
    {"type": "input_audio", "input_audio": {"data": {"url": "http://127.0.0.1:8001/a.wav"}, "format": "wav"}},
    {"type": "file", "file": {"file_data": "file:/etc/passwd"}},
    {"type": "file", "file": {"file_data": ["http://169.254.169.254/secret"]}},
    {"type": "file", "file": {"file_data": ["file:/etc/passwd"]}},
    {"type": "file", "file": {"file_data": {"url": "http://169.254.169.254/secret"}}},
    {"type": "file", "file": {"file_data": {"nested": "file:/etc/passwd"}}},
    {"type": "image", "source": {"type": "base64", "data": ["file:/etc/passwd"]}},
    {"type": "input_file", "file_data": "file:/etc/passwd"},
])
def test_chat_sidecar_blocks_nested_data_structures_and_schemed_uris_without_slashes(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is True


@pytest.mark.parametrize("part", [
    {"type": "input_audio", "input_audio": {"data": "UklGRiQAAABXQVZF", "format": "wav"}},
    {"type": "input_audio", "input_audio": {"data": "data:audio/wav;base64,UklGRg==", "format": "wav"}},
    {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "a.pdf"}},
    {"type": "file", "file": {"file_data": "JVBERi0xLjQK", "filename": "a.pdf"}},
])
def test_chat_sidecar_still_allows_valid_inline_base64_and_data_uris(part):
    body = {"messages": [{"role": "user", "content": [part]}]}
    assert sidecar_mod._has_external_media_url(body) is False


# -- 6. basal/auth.py: _host_of wildcard-dot & _same_origin strictness / symmetric FQDN ------------------------------


def test_auth_host_of_rejects_wildcard_with_trailing_dot():
    assert auth_mod._host_of("*") == "*"
    for bad in ("*.", "*.:8000", "*..", "localhost.."):
        assert auth_mod._host_of(bad) == "", bad
    for bad_allowed in ("*.", "*.:8000", "good.lan, *."):
        hosts = auth_mod.allowed_hosts("127.0.0.1", bad_allowed)
        assert hosts is not None and "*" not in hosts


def test_auth_same_origin_rejects_userinfo_path_query_fragment_double_dot_and_allows_symmetric_fqdn():
    # Rejects userinfo, path, query, fragment, multiple trailing dots
    for bad_origin in (
        "http://user:pass@basal.lan:8000",
        "http://user@basal.lan:8000",
        "http://basal.lan:8000/path",
        "http://basal.lan:8000/",
        "http://basal.lan:8000?a=1",
        "http://basal.lan:8000?",
        "http://basal.lan:8000#frag",
        "http://basal.lan:8000#",
        "http://basal.lan..:8000",
    ):
        assert auth_mod._same_origin(bad_origin, "basal.lan:8000", "http") is False, bad_origin

    assert auth_mod._same_origin("http://basal.lan:8000", "basal.lan..:8000", "http") is False

    # Symmetric single-trailing-dot FQDN matching when hosts is None (names=())
    assert auth_mod._same_origin("http://basal.lan.:8000", "basal.lan:8000", "http") is True
    assert auth_mod._same_origin("http://basal.lan:8000", "basal.lan.:8000", "http") is True
    assert auth_mod._same_origin("https://basal.lan.", "basal.lan", "https") is True
    assert auth_mod._same_origin("https://basal.lan", "basal.lan.", "https") is True


def test_bounded_http_protocol_blocks_multi_te_leading_zero_cl_and_h11_obs_fold_bypasses():
    """Multi-line Transfer-Encoding, leading-zero Content-Length, and h11 obs-fold must stay bounded (no passthrough)."""
    app = _echo_app()

    # 1. httptools: multiple Transfer-Encoding lines + leading-zero Content-Length
    proto_ht = _make_protocol("httptools", max_head=512)
    srv, t, port = _run_uvicorn(app, proto_ht)
    try:
        # Multiple TE lines + 50 KB chunk extension -> 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: gzip\r\nTransfer-Encoding: chunked\r\n\r\n"
                b"1;" + b"A" * 50000 + b"\r\na\r\n0\r\n\r\n",
            )
            assert b"431" in resp and b"200 OK" not in resp, resp

        # Multiple TE lines + pipelined 50 KB header -> 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding: identity\r\nTransfer-Encoding: chunked\r\n\r\n"
                b"0\r\n\r\n"
                b"GET /health HTTP/1.1\r\nHost: a\r\nX-Huge: " + b"Z" * 50000 + b"\r\n\r\n",
            )
            assert b"431" in resp, resp

        # Leading-zero Content-Length (>20 digits) + pipelined 50 KB header -> 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"POST /echo HTTP/1.1\r\nHost: a\r\nContent-Length: " + b"0" * 21 + b"\r\n\r\n"
                b"GET /health HTTP/1.1\r\nHost: a\r\nX-Huge: " + b"Z" * 50000 + b"\r\n\r\n",
            )
            assert b"431" in resp, resp

        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"POST /echo HTTP/1.1\r\nHost: a\r\nContent-Length: " + b"0" * 20 + b"5\r\n\r\nhello"
                b"GET /health HTTP/1.1\r\nHost: a\r\nX-Huge: " + b"Z" * 50000 + b"\r\n\r\n",
            )
            assert b"431" in resp, resp
    finally:
        srv.should_exit = True
        t.join(5)

    # 2. h11: obs-fold header continuation lines must unfold instead of dropping into passthrough
    proto_h11 = _make_protocol("h11", max_head=512)
    srv, t, port = _run_uvicorn(app, proto_h11)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"GET /health HTTP/1.1\r\nHost: a\r\nX-A: 1\r\n 2\r\n\r\n"
                b"GET /health HTTP/1.1\r\nHost: a\r\nX-Huge: " + b"Z" * 50000 + b"\r\n\r\n",
            )
            assert b"431" in resp, resp

        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"POST /echo HTTP/1.1\r\nHost: a\r\nTransfer-Encoding:\r\n chunked\r\n\r\n"
                b"1;" + b"A" * 50000 + b"\r\na\r\n0\r\n\r\n",
            )
            assert b"431" in resp and b"200 OK" not in resp, resp
    finally:
        srv.should_exit = True
        t.join(5)


def test_calibrate_external_content_id_only_hashes_gguf_mode(tmp_path):
    """calibrate.external_content_id returns None for llamacpp/ollama even when local .gguf files exist."""
    gguf = tmp_path / "local.gguf"
    gguf.write_bytes(b"GGUF-stub-content")
    assert calibrate_mod.external_content_id(tmp_path, "gguf", str(gguf)) is not None
    assert calibrate_mod.external_content_id(tmp_path, "llamacpp", str(gguf)) is None
    assert calibrate_mod.external_content_id(tmp_path, "ollama", str(gguf)) is None
