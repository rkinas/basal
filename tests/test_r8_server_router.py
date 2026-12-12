"""Regression tests for Round-8 server, router, request framing, UI, and MCP fixes."""
import asyncio
import json
import random
import select
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import basal.request as req_mod
import basal.router as router_mod
import basal.server as server_mod
import basal.ui as ui_mod
from tests.test_calibrate import StubBackend
from tests.test_router import MID, SMALL, _choice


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


def _test_app(slow_delay=0.5):
    async def echo(request):
        body = await request.body()
        return JSONResponse({"ok": True, "len": len(body)})

    async def slow(request):
        body = await request.body()
        await asyncio.sleep(slow_delay)
        return JSONResponse({"ok": True, "len": len(body)})

    return Starlette(routes=[
        Route("/health", lambda _: JSONResponse({"status": "ok"})),
        Route("/echo", echo, methods=["POST"]),
        Route("/slow", slow, methods=["POST"]),
    ])


# -- 1. basal/request.py: empty Transfer-Encoding DoS & trailing CRLF head timer -------------------------------------


def test_empty_transfer_encoding_stays_bounded_on_httptools():
    """Empty Transfer-Encoding headers on httptools must not drop into passthrough; empty TE + CL returns 200 and
    stays bounded; malformed TE (',') is still rejected with 400 and closed."""
    srv, t, port = _run_uvicorn(_test_app(), _make_protocol("httptools", max_head=512, head_timeout=0.35))
    try:
        # (a) Empty Transfer-Encoding followed by oversized pipelined header -> 431
        for te_line in (b"Transfer-Encoding:\r\n", b"Transfer-Encoding:   \r\n"):
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                resp = _send_chunks_and_recv(
                    sock,
                    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n" + te_line + b"\r\n"
                    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 5000 + b"\r\nConnection: close\r\n\r\n",
                )
                assert b"431" in resp, (te_line, resp[:250])

        # (b) Empty Transfer-Encoding followed by pipelined slowloris partial header -> 408
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding:\r\n\r\n"
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            )
            t0 = time.monotonic()
            resp = _recv_all(sock, timeout=2.0)
            assert time.monotonic() - t0 < 1.5
            assert b"408" in resp or b"400" in resp, resp[:250]

        # (c) Empty Transfer-Encoding followed by pipelined chunked request with oversized chunk-extension -> 431
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding:   \r\n\r\n"
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                b"1;" + b"x" * 5000 + b"\r\na\r\n0\r\n\r\n",
            )
            assert b"431" in resp, resp[:250]

        # (d) Empty Transfer-Encoding + Content-Length: 5 still returns 200 and stays bounded for next request
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            resp = _send_chunks_and_recv(
                sock,
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding:\r\nContent-Length: 5\r\n\r\nhello"
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"B" * 5000 + b"\r\nConnection: close\r\n\r\n",
            )
            assert b"431" in resp, resp[:250]

        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(
                b"POST /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding:\r\n"
                b"Content-Length: 5\r\nConnection: close\r\n\r\nhello"
            )
            resp = _recv_all(sock, timeout=2.0)
            assert (b"200 OK" in resp and b'"len":5' in resp) or b"400" in resp, resp

        # (e) Transfer-Encoding: , is still rejected with 400 and connection closed
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: ,\r\n\r\n")
            resp = _recv_all(sock, timeout=2.0)
            assert b"400" in resp, resp
    finally:
        srv.should_exit = True
        t.join(5)


@pytest.mark.parametrize("impl", ["httptools", "h11"])
def test_trailing_crlf_after_body_does_not_abort_slow_response(impl):
    """Trailing CRLF after a POST body must not trigger a premature 408 while the active response is still running."""
    srv, t, port = _run_uvicorn(_test_app(slow_delay=0.55), _make_protocol(impl, max_head=512, head_timeout=0.2))
    try:
        # (a) Slow POST with trailing CRLF and Connection: close -> finishes cleanly with 200 (not 408)
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.sendall(
                b"POST /slow HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Length: 2\r\nConnection: close\r\n\r\n{}\r\n"
            )
            resp = _recv_all(sock, timeout=3.0)
            assert b"408" not in resp, (impl, resp)
            assert b"200 OK" in resp and b'"len":2' in resp, (impl, resp)

        # (b) On httptools, keep-alive slow POST with trailing CRLF followed by req2 -> both 200
        if impl == "httptools":
            with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
                sock.sendall(
                    b"POST /slow HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Content-Length: 2\r\n\r\n{}\r\n"
                )
                first = sock.recv(4096)
                assert b"200 OK" in first and b'"len":2' in first and b"408" not in first, first
                sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                second = _recv_all(sock, timeout=2.0)
                assert b"200 OK" in second and b"408" not in second, second

        # (c) Fresh connection stalling on headers still gets 408 (bare CRLF on httptools; partial request line on both)
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"\r\n" if impl == "httptools" else b"GET /health HTTP/1.1\r\n")
            resp = _recv_all(sock, timeout=2.0)
            assert b"408" in resp, (impl, resp)
    finally:
        srv.should_exit = True
        t.join(5)


# -- 2. basal/router.py: linear gate_order, reopened ask_if blend, gated failed parent, capabilities router_models ---


def _ref_gate_order(questions):
    gates = {n: q["ask_if"] for n, q in questions.items() if isinstance(q, dict) and isinstance(q.get("ask_if"), dict)
             and q["ask_if"]}
    order, done = [], set()
    while len(order) < len(gates):
        ready = [n for n in gates if n not in done and all(x in done or x not in gates for x in gates[n])]
        if not ready:
            return []
        done.update(ready)
        order += [(n, gates[n]) for n in ready]
    return order


def test_gate_order_matches_reference_on_random_dags_and_cycles_and_is_linear():
    """Linear Kahn gate_order matches the quadratic reference identically on random DAGs/cycles and scales to 4,096."""
    rng = random.Random(42)
    # 50 random DAGs with mixed insertion order and ungated external parents
    for _ in range(50):
        n = rng.randint(1, 25)
        topo = [f"q{i}" for i in range(n)]
        rng.shuffle(topo)
        raw = {}
        for idx, name in enumerate(topo):
            if rng.random() < 0.25:
                raw[name] = {"type": "choice"}
            else:
                k = rng.randint(0, min(4, idx))
                parents = rng.sample(topo[:idx], k)
                if rng.random() < 0.3:
                    parents.append("ext_parent")
                raw[name] = {"type": "choice", "ask_if": {p: ["a"] for p in parents}}
        keys = list(raw)
        rng.shuffle(keys)
        qs = {k: raw[k] for k in keys}
        assert router_mod.gate_order(qs) == _ref_gate_order(qs)

    # 20 random cyclic graphs (including self-loops and partial cycles)
    for trial in range(20):
        n = rng.randint(2, 12)
        names = [f"c{i}" for i in range(n)]
        qs = {name: {"type": "choice", "ask_if": {names[(i + 1) % n]: ["a"]}} for i, name in enumerate(names)}
        if trial % 2 == 0:
            qs["ungated_child"] = {"type": "choice", "ask_if": {"ext": ["a"]}}
        if trial == 0:
            qs = {"self": {"type": "choice", "ask_if": {"self": ["a"]}}}
        assert router_mod.gate_order(qs) == _ref_gate_order(qs) == []

    # 4,096-question chain finishes in < 1 s (reversed insertion order is worst-case for quadratic scans; a quadratic
    # scan takes far longer, and a slow CI runner needed 0.36 s for the linear one)
    n = 4096
    chain = {"q0": {"type": "choice"}}
    for i in range(n - 1, 0, -1):
        chain[f"q{i}"] = {"type": "choice", "ask_if": {f"q{i - 1}": ["a"]}}
    t0 = time.perf_counter()
    got = router_mod.gate_order(chain)
    dt = time.perf_counter() - t0
    assert [name for name, _ in got] == [f"q{i}" for i in range(1, n)]
    assert dt < 1.0, f"gate_order took {dt:.3f}s on 4,096-question chain"


def test_reopened_ask_if_child_queries_all_healthy_blend_pools():
    """When zero-weight primary is down, pool A returned 503 on parent, pool B seeded parent, and blended parent
    opens an ask_if child, the reopened child queries ALL healthy positive-weight blend pools (including A)."""
    pool_a, pool_b, pool_c = "http://pool-a", "http://pool-b", "http://pool-c"
    calls = []
    a_parent_failed = [False]

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        calls.append((base, sorted(qs)))
        if base == SMALL:
            return httpx.Response(503, json={"error": "primary down"})
        if base == pool_a and "p" in qs and not a_parent_failed[0]:
            a_parent_failed[0] = True
            return httpx.Response(503, json={"error": "pool-a transient 503 on parent"})
        if base == pool_b and "p" in qs:
            # Pool B seeds parent with p=a (so c and g are skipped)
            return httpx.Response(200, json={
                "model": "model-b",
                "answers": {"p": _choice({"a": 0.6, "b": 0.4}), "c": None, "g": None},
                "usage": {"skipped": ["c", "g"]},
            })
        if base == pool_c and "p" in qs:
            # Pool C strongly prefers p=b -> blended p becomes b -> reopens c!
            return httpx.Response(200, json={
                "model": "model-c",
                "answers": {"p": _choice({"a": 0.05, "b": 0.95})},
                "usage": {},
            })
        # Reopened child c and grandchild g: all three pools A, B, C are healthy!
        probs_c = {
            pool_a: {"x": 0.9, "y": 0.1},
            pool_b: {"x": 0.6, "y": 0.4},
            pool_c: {"x": 0.3, "y": 0.7},
        }
        probs_g = {
            pool_a: {"u": 0.8, "v": 0.2},
            pool_b: {"u": 0.5, "v": 0.5},
            pool_c: {"u": 0.2, "v": 0.8},
        }
        ans = {}
        for q in qs:
            ans[q] = _choice(probs_c[base] if q == "c" else probs_g[base])
        return httpx.Response(200, json={"model": "model-" + base[-1], "answers": ans, "usage": {}})

    rt = router_mod.Router(
        [SMALL],
        transport=httpx.MockTransport(handler),
        blend=[([pool_a], 0.5), ([pool_b], 0.25), ([pool_c], 0.25)],
        blend_weight=0.0,
    )
    req_json = {
        "state": "Doc",
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b"]},
            "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["b"]}},
            "g": {"type": "choice", "criteria": ["u", "v"], "ask_if": {"c": ["x"]}},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json=req_json)
        assert r.status_code == 200, r.text
        data = r.json()

    # For c: expected weighted mean = 0.5*0.9 + 0.25*0.6 + 0.25*0.3 = 0.675
    assert data["answers"]["p"]["choice"] == "b"
    assert data["answers"]["c"]["probabilities"]["x"] == pytest.approx(0.675)
    assert data["answers"]["c"]["blend"] == {"models": ["model-a", "model-b", "model-c"], "weights": [0.5, 0.25, 0.25]}
    # For g: expected weighted mean = 0.5*0.8 + 0.25*0.5 + 0.25*0.2 = 0.575
    assert data["answers"]["g"]["probabilities"]["u"] == pytest.approx(0.575)
    assert data["answers"]["g"]["blend"] == {"models": ["model-a", "model-b", "model-c"], "weights": [0.5, 0.25, 0.25]}
    # Each reopened subrequest queried A, B, and C exactly once
    c_pools = [b for b, qnames in calls if qnames == ["c"]]
    g_pools = [b for b, qnames in calls if qnames == ["g"]]
    assert sorted(c_pools) == sorted([pool_a, pool_b, pool_c]) and len(c_pools) == 3
    assert sorted(g_pools) == sorted([pool_a, pool_b, pool_c]) and len(g_pools) == 3


def test_gated_child_of_failed_parent_under_blend_gets_error_not_skipped():
    """Under --blend + errors=per_question, a gated question whose parent is an error dict must receive the matching
    per-question error and appear in usage.errors (NOT null / usage.skipped)."""
    # Case A: both SMALL and MID fail parent p; MID answers ungated c -> _gates must restore per-question error on c
    def handler_both_fail(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "p": {"error": "small invalid p", "code": "INVALID_REQUEST"},
                    "c": {"error": "question 'c': depends on question 'p', which has an error", "code": "INVALID_REQUEST"},
                },
                "usage": {"errors": ["p", "c"]},
                "trace": {
                    "p": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                          "action": "error", "reason": "small invalid p"},
                    "c": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                          "action": "error", "reason": "question 'c': depends on question 'p', which has an error"},
                },
            })
        ans = {}
        errs = []
        for q in qs:
            if q == "p":
                ans[q] = {"error": "mid invalid p", "code": "INVALID_REQUEST"}
                errs.append(q)
            else:
                ans[q] = _choice({"x": 0.9, "y": 0.1})
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": errs}})

    rt1 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_both_fail),
                            blend=[([MID], 0.5)], blend_weight=0.5)
    req1 = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b"]},
            "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["a"]}},
        },
    }
    with TestClient(router_mod.app(rt1, poll_s=60)) as cl:
        asyncio.run(rt1.poll())
        r = cl.post("/v1/systemone", json=req1)
        assert r.status_code == 200, r.text
        d = r.json()
    assert d["answers"]["p"]["code"] == "INVALID_REQUEST"
    assert d["answers"]["c"] == {
        "error": "question 'c': depends on question 'p', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert set(d["usage"]["errors"]) == {"p", "c"}
    assert "skipped" not in d["usage"]
    assert d["trace"]["c"]["action"] == "error"
    assert d["trace"]["c"]["reason"] == "question 'c': depends on question 'p', which has an error"

    # Case B: zero-weight SMALL answers p=a, c=x, g=u; positive-weight MID fails p -> c and g both get dependency errors
    def handler_zero_weight_parent_fails(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "p": _choice({"a": 0.9, "b": 0.1}),
                    "c": _choice({"x": 0.9, "y": 0.1}),
                    "g": _choice({"u": 0.9, "v": 0.1}),
                },
                "usage": {},
            })
        ans = {}
        errs = []
        for q in qs:
            if q == "p":
                ans[q] = {"error": "mid prompt over context", "code": "INVALID_REQUEST"}
                errs.append(q)
            elif q == "c":
                ans[q] = _choice({"x": 0.8, "y": 0.2})
            else:
                ans[q] = _choice({"u": 0.8, "v": 0.2})
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": errs}})

    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_zero_weight_parent_fails),
                            blend=[([MID], 1.0)], blend_weight=0.0)
    req2 = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b"]},
            "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["a"]}},
            "g": {"type": "choice", "criteria": ["u", "v"], "ask_if": {"c": ["x"]}},
        },
    }
    with TestClient(router_mod.app(rt2, poll_s=60)) as cl:
        asyncio.run(rt2.poll())
        r2 = cl.post("/v1/systemone", json=req2)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
    assert d2["answers"]["p"] == {"error": "mid prompt over context", "code": "INVALID_REQUEST"}
    assert d2["answers"]["c"] == {
        "error": "question 'c': depends on question 'p', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert d2["answers"]["g"] == {
        "error": "question 'g': depends on question 'c', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert set(d2["usage"]["errors"]) == {"p", "c", "g"}
    assert "skipped" not in d2["usage"]


def test_capabilities_router_models_for_cascade_fallback_and_routes():
    """GET /v1/capabilities reports sibling top-level router_models for cascade/fallback/routes without changing
    caps['router'] or GET /v1/models, fails over past bad JSON replicas, and never leaks URLs."""
    bad_json, bad_list = "http://bad-json", "http://bad-list"
    esc1, esc2, ru, ar_down = "http://esc1", "http://esc2", "http://ru", "http://ar-down"
    seen_keys = []

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(503 if base == ar_down else 200, json={"status": "ok"})
        if req.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"model": "main-m", "limits": {"max_requests": 1024}})
        if req.url.path == "/v1/models":
            seen_keys.append((base, req.headers.get("x-api-key")))
            if base == bad_json:
                return httpx.Response(200, content=b"not-json")
            if base == bad_list:
                return httpx.Response(200, json=["not-a-dict"])
            return httpx.Response(200, json={"models": [{"name": "m-" + req.url.host, "weights": "w-" + req.url.host}]})
        return httpx.Response(200, json={"answers": {}})

    # (a) Plain router: no router_models key
    plain = router_mod.Router([SMALL], transport=httpx.MockTransport(handler))
    with TestClient(router_mod.app(plain, poll_s=60)) as c:
        asyncio.run(plain.poll())
        caps = c.get("/v1/capabilities").json()
        assert "router_models" not in caps and "router" in caps

    # (b) Cascade + fallback + script routes
    rt = router_mod.Router(
        [SMALL],
        transport=httpx.MockTransport(handler),
        levels=[([bad_json, bad_list, esc1], 0.8), ([esc2], 0.9)],
        fallback={"url": "http://secret-llm.internal:8100/v1", "model": "fb-llm", "below": 0.55},
        routes={"cyrillic": [bad_json, ru], "arabic": [ar_down]},
    )
    with TestClient(router_mod.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        caps = c.get("/v1/capabilities", headers={"X-API-Key": "k1"}).json()
        models = c.get("/v1/models", headers={"X-API-Key": "k1"}).json()

    # /v1/models unchanged for cascade/fallback/routes
    assert models == {"models": [{"name": "m-small", "weights": "w-small"}]}
    # caps["router"] has NO extra keys
    assert set(caps["router"]) == {
        "replicas", "ready", "homogeneous", "max_requests", "max_requests_per_key", "max_body_bytes",
        "api_keys", "replica_timeout_s", "load_factor", "prefix_affinity", "state_holders",
        "cascade_levels", "blend_models", "fallback", "routes",
    }
    # Sibling top-level router_models carries cascade, fallback, and routes
    assert caps["router_models"] == {
        "cascade": [
            {"below": 0.8, "models": [{"name": "m-esc1", "weights": "w-esc1"}]},
            {"below": 0.9, "models": [{"name": "m-esc2", "weights": "w-esc2"}]},
        ],
        "fallback": {"model": "fb-llm", "below": 0.55},
        "routes": {
            "arabic": None,
            "cyrillic": [{"name": "m-ru", "weights": "w-ru"}],
        },
    }
    assert "http://" not in json.dumps(caps)
    assert (esc1, "k1") in seen_keys and (ru, "k1") in seen_keys


# -- 3. basal/server.py: calibration_orders validation & Starting mixed terminators ----------------------------------


@pytest.mark.parametrize("bad", [
    True,
    False,
    1.5,
    0.5,
    float("inf"),
    float("-inf"),
    float("nan"),
    "2le",
    "2lex",
    "2le_bogus",
    "2le-1",
    "2le1.2.3",
    "2le.5",
    "2le0.5",
    "2le0",
    "2le1",
    "2le\u0661",
    0,
    -1,
    "0",
    "-1",
    "1_0",
    "1.5",
    "true",
    [1],
    {"orders": 1},
])
def test_calibration_orders_rejects_malformed_values(bad):
    """calibration_orders rejects bool, non-integral/non-finite float, invalid 2le strings, non-positive ints, and non-scalar values."""
    with pytest.raises(ValueError):
        server_mod.calibration_orders({"orders": bad})
    with pytest.raises(ValueError):
        server_mod.calibration_orders({"fitted_on": {"orders": bad}})
    with pytest.raises(ValueError):
        server_mod.calibration_orders({"orders": bad, "fitted_on": {"orders": 1}})


@pytest.mark.parametrize("raw,expected", [
    (None, None),
    (1, 1),
    (2, 2),
    (1.0, 1),
    (2.0, 2),
    ("1", 1),
    ("2", 2),
    ("auto", "auto"),
    ("2le2", "2le2"),
    ("2le3", "2le3"),
])
def test_calibration_orders_preserves_valid_values(raw, expected):
    assert server_mod.calibration_orders({"orders": raw}) == expected
    if raw is not None:
        assert server_mod.calibration_orders({"fitted_on": {"orders": raw}}) == expected


def test_read_calibration_and_strict_calibration_refuse_malformed_orders(tmp_path, monkeypatch):
    """Malformed orders (bool, non-integral float, overflow float 1e999, bad 2le) never crash with a traceback or
    activate thresholds under --strict-calibration."""
    base_cal = {
        "temperature_per_prim": {"choice": 1.0, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.8, "per_type": {"choice": {"confidence": 0.8}}}},
    }
    bad_payloads = [
        json.dumps({**base_cal, "orders": True}),
        json.dumps({**base_cal, "orders": False}),
        json.dumps({**base_cal, "orders": 1.5}),
        '{"temperature_per_prim": {"choice": 1.0}, "thresholds": {"0.05": {}}, "orders": 1e999}',
        '{"temperature_per_prim": {"choice": 1.0}, "thresholds": {"0.05": {}}, "orders": -1e999}',
        json.dumps({**base_cal, "orders": "2le_bad"}),
        json.dumps({**base_cal, "fitted_on": {"orders": True}}),
        '{"temperature_per_prim": {"choice": 1.0}, "fitted_on": {"orders": 1e999}}',
    ]
    md = tmp_path / "model"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    monkeypatch.setattr(server_mod, "EagerBackend", lambda *a, **kw: StubBackend())
    monkeypatch.setattr(server_mod, "resolve", lambda m, revision=None, **_: Path(m))

    for i, text in enumerate(bad_payloads):
        p = tmp_path / f"bad_{i}.json"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit, match="option orders"):
            server_mod.read_calibration(p)
        args = server_mod.parser().parse_args([
            "--mode", "eager", "--model", str(md), "--calibration", str(p), "--strict-calibration",
        ])
        with pytest.raises(SystemExit, match="option orders"):
            server_mod.Server(args)

    # unvalidated_reason on an in-memory malformed dict returns a non-None reason (no crash)
    assert server_mod.unvalidated_reason({"orders": True}, "C.json", 1) is not None
    assert server_mod.unvalidated_reason({"orders": float("inf")}, "C.json", 1) is not None

    # OverflowError raised by calibration_orders is also mapped cleanly to SystemExit in read_calibration
    ok_p = tmp_path / "ok.json"
    ok_p.write_text(json.dumps(base_cal), encoding="utf-8")

    def boom(_cal):
        raise OverflowError("overflow")

    monkeypatch.setattr(server_mod, "calibration_orders", boom)
    with pytest.raises(SystemExit, match="option orders"):
        server_mod.read_calibration(ok_p)


@pytest.mark.parametrize("raw_req", [
    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    b"GET /health HTTP/1.1\nHost: 127.0.0.1\n\n",
    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\n",
    b"GET /health HTTP/1.1\nHost: 127.0.0.1\n\r\n",
])
def test_starting_server_handles_mixed_header_terminators_immediately(raw_req):
    """Starting.handle_one_request must immediately return 503 for all four header terminator combinations."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    st = server_mod.Starting("127.0.0.1", port)
    try:
        t0 = time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(raw_req)
            resp = _recv_all(sock, timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, (raw_req, elapsed)
        assert b"503" in resp and b'"starting"' in resp, (raw_req, resp)
    finally:
        st.stop()


# -- 4. basal/ui.py: --ui full GET /ui/request/<id> with overflow float 1e999 ----------------------------------------


def test_ui_request_json_sanitizes_overflow_float_in_raw_bytes():
    """--ui full GET /ui/request/<id> must sanitize overflow floats like 1e999 in raw bytes instead of 500."""
    from types import SimpleNamespace
    srv = SimpleNamespace(name="m", mode="fast", fmt=1, max_options=10, orders=1, layout="canonical",
                          cal={}, cal_file=None, cal_mismatch=None, cal_unvalidated=None, backend=SimpleNamespace())
    ui = ui_mod.UI(srv, SimpleNamespace(no_calibration=False), "fast", full=True)

    async def route(request):
        await request.json()
        return JSONResponse({"error": "invalid"}, status_code=422)

    routes = ui.routes([Route("/v1/systemone", route, methods=["POST"])], {"ok": 0, "err": 0})
    app = Starlette(routes=routes)
    raw = b'{"state": "x", "val": 1e999, "neg": -1e999, "questions": {"q": {"type": "noul"}}}'
    with TestClient(app, raise_server_exceptions=False) as c:
        r_post = c.post("/v1/systemone", content=raw, headers={"content-type": "application/json"})
        assert r_post.status_code == 422
        r_get = c.get("/ui/request/1")
        assert r_get.status_code == 200, r_get.text
        parsed = json.loads(r_get.text)
        assert parsed["request"]["val"] == "inf"
        assert parsed["request"]["neg"] == "-inf"


# -- 5. basal/mcp_server.py: container-bomb check_values guard on /mcp -----------------------------------------------


def test_mcp_http_rejects_container_bomb_with_400_jsonrpc_parse_error():
    """POST /mcp runs check_values(body) before forwarding to MCP and returns HTTP 400 with JSON-RPC -32700."""
    pytest.importorskip("mcp")
    from basal import mcp_server
    from tests.test_mcp import Engine

    eng = Engine()
    routes, run = mcp_server.http(eng, "127.0.0.1")

    @asynccontextmanager
    async def lifespan(_app):
        async with run():
            yield

    app = Starlette(routes=routes, lifespan=lifespan)
    # ~1.8 MiB container bomb: 600,000 empty arrays -> 1,200,000+ counted container/comma tokens > 1,048,576 cap
    bomb = b"[" + b"[]," * 600_000 + b"[]]"
    head = {
        "accept": "application/json, text/event-stream",
        "content-type": "application/json",
        "mcp-protocol-version": "2025-06-18",
    }
    valid_msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "decide", "arguments": {"state": "s", "question": "q?", "type": "noul"}},
    }
    with TestClient(app) as c:
        r_bad = c.post("/mcp", content=bomb, headers=head)
        assert r_bad.status_code == 400, (r_bad.status_code, r_bad.text[:200])
        err = r_bad.json()
        assert err["jsonrpc"] == "2.0"
        assert err["id"] is None
        assert err["error"]["code"] == -32700
        assert "JSON values" in err["error"]["message"]

        # Valid call still succeeds
        r_ok = c.post("/mcp", json=valid_msg, headers=head)
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["result"]["structuredContent"]["type"] == "noul"
