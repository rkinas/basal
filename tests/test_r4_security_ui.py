"""Regression tests for security, HTTP bounds, auth, UI, request parsing, and chat sidecar fixes."""
import asyncio
import base64
import hashlib
import json
import signal
import socket
import subprocess
import sys
import threading
import time
import types

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import basal.auth as auth_mod
import basal.chat_sidecar as sidecar_mod
import basal.request as req_mod
import basal.router as router_mod
import basal.router_ui as router_ui_mod
import basal.server as server_mod
import basal.think as think_mod
import basal.ui as ui_mod
from tests.test_http_status import BODY, AppServer, Engine
from tests.test_ui import app_of, fresh, on


# -- UI full: inline media stripping, unvalidated raw cap, check_values, NaN, threadpool offload ---------------------


def test_ui_full_strips_inline_json_media_and_images():
    srv, u, app = app_of(full=True)
    big_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * 120_000).decode("ascii")
    media_body = {"state": "Look", "questions": {"q": {"type": "noul"}},
                  "media": [{"type": "image", "data": big_b64}]}
    images_body = {"state": "Look", "questions": {"q": {"type": "noul"}},
                   "images": [f"data:image/png;base64,{big_b64}",
                              {"content_type": "image/png", "base64": big_b64}]}

    async def go(c):
        r1 = await c.post("/v1/systemone", json=media_body)
        r2 = await c.post("/v1/systemone", json=images_body)
        v1 = await c.get("/ui/request/1")
        v2 = await c.get("/ui/request/2")
        return r1, r2, v1, v2

    r1, r2, v1, v2 = asyncio.run(on(srv, app, go))
    assert r1.status_code in (200, 422) and r2.status_code in (200, 422)
    assert v1.status_code == 200 and v2.status_code == 200
    assert big_b64 not in v1.text and big_b64 not in v2.text
    assert v1.json()["request"]["media"][0]["bytes"] == 8 + 120_000
    assert all(item["bytes"] == 8 + 120_000 for item in v2.json()["request"]["images"])
    assert u.kept_bytes < 50_000


def test_ui_full_caps_unparsed_raw_body_to_64kib_preview():
    srv, u, app = app_of(full=True)
    huge_bad = b"{" + b"a" * (300 * 1024)  # malformed JSON -> body is None

    async def go(c):
        r = await c.post("/v1/systemone", content=huge_bad, headers={"content-type": "application/json"})
        v = await c.get("/ui/request/1")
        return r, v

    r, v = asyncio.run(on(srv, app, go))
    assert r.status_code == 422 and v.status_code == 200
    assert u.kept_bytes < 80 * 1024
    req_val = v.json()["request"]
    assert isinstance(req_val, str) and len(req_val.encode("utf-8")) <= 64 * 1024


def test_ui_request_json_checks_values_sanitizes_nan_and_offloads_big_body(monkeypatch):
    srv, u, app = app_of(full=True)
    # Non-finite float in request body must emit valid RFC 8259 JSON (no bare NaN/Infinity)
    nan_raw = b'{"state": "s", "questions": {"q": {"type": "noul"}}, "extra": NaN, "inf": Infinity}'

    async def go(c):
        r = await c.post("/v1/systemone", content=nan_raw, headers={"content-type": "application/json"})
        v = await c.get("/ui/request/1")
        return r, v

    r, v = asyncio.run(on(srv, app, go))
    assert v.status_code == 200
    # Strict JSON parser (rejecting bare NaN/Infinity) must accept the response
    parsed = json.loads(v.content, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert "request" in parsed

    # check_values refusal falls back to decoded text preview instead of building millions of containers
    monkeypatch.setattr(req_mod, "MAX_PARSED", 640)
    monkeypatch.setattr(req_mod, "PARSE_FACTOR", 1)
    bomb = b"[" + b"[]," * 100 + b"[]]"
    u.bodies.append((99, bomb, b'{"error": "x"}', (time.perf_counter(), "/v1/systemone", 422, 0.01, None, None, 99, None),
                     None, len(bomb)))
    out = json.loads(u.request_json(99))
    assert isinstance(out["request"], str) and out["request"].startswith("[[],")

    # Offloading > BIG_BODY off the event loop via read_pool
    monkeypatch.setattr(req_mod, "MAX_PARSED", 64 * 2**20)
    monkeypatch.setattr(req_mod, "PARSE_FACTOR", 8)
    monkeypatch.setattr(req_mod, "BIG_BODY", 100)
    big_raw = json.dumps({"state": "x" * 200, "questions": {}}).encode()
    u.bodies.append((100, big_raw, b'{"answers": {}}',
                     (time.perf_counter(), "/v1/systemone", 200, 0.01, 0, 0, 100, None), None, len(big_raw)))
    called_threads = []
    orig_request_json = u.request_json

    def spy_request_json(rid, key=None, _kept=None):
        called_threads.append(threading.current_thread().ident)
        return orig_request_json(rid, key, _kept)

    monkeypatch.setattr(u, "request_json", spy_request_json)
    main_tid = threading.current_thread().ident

    async def fetch_big(c):
        return await c.get("/ui/request/100")

    resp = asyncio.run(on(srv, app, fetch_big))
    assert resp.status_code == 200
    assert called_threads and called_threads[0] != main_tid


# -- Bounded HTTP header size and header timeout (uvicorn protocol + Starting placeholder) ---------------------------


def test_bounded_http_protocol_rejects_oversized_headers_and_slow_headers():
    import uvicorn

    proto = req_mod.bounded_http_protocol(max_head=1024, head_timeout=0.35)
    app = Starlette(routes=[Route("/ok", lambda _: JSONResponse({"ok": True}))])

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, http=proto, log_level="error")
    srv = uvicorn.Server(config)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    try:
        # Wait until listening
        for _ in range(100):
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/ok", timeout=1.0)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.03)
        else:
            pytest.fail("uvicorn did not start")

        # 1. Oversized headers -> 431 and connection closed
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"GET /ok HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"A" * 2048 + b"\r\n\r\n")
            data = sock.recv(4096)
            assert b"431" in data, data

        # 2. Oversized unterminated header without CRLF -> 431 and closed immediately
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"GET /ok HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"B" * 2048)
            data = sock.recv(4096)
            assert b"431" in data, data

        # 3. Slow/incomplete header -> closed after head_timeout (408)
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.sendall(b"GET /ok HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            t0 = time.monotonic()
            data = sock.recv(4096)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.5
            assert b"408" in data or data == b""

        # 4. Normal request with body larger than max_head still succeeds
        r = httpx.post(f"http://127.0.0.1:{port}/ok", content=b"x" * 4096)
        assert r.status_code == 405  # reached Starlette routing, not 431
    finally:
        srv.should_exit = True
        t.join(5)


def test_starting_placeholder_sets_socket_timeout():
    st = server_mod.Starting("127.0.0.1", 0)
    try:
        assert st.httpd is not None
        handler_cls = st.httpd.RequestHandlerClass
        assert getattr(handler_cls, "timeout", None) is not None and handler_cls.timeout > 0
    finally:
        st.stop()


# -- parse_body and ChatSidecar.proxy check_values + offload > BIG_BODY ----------------------------------------------


def test_parse_body_runs_check_values_before_json_loads(monkeypatch):
    monkeypatch.setattr(req_mod, "MAX_PARSED", 640)
    monkeypatch.setattr(req_mod, "PARSE_FACTOR", 1)
    bomb = b'{"x":[' + b"[]," * 100 + b"[]]}"
    called = []
    orig_loads = req_mod.json.loads

    def spy_loads(*a, **kw):
        called.append(True)
        return orig_loads(*a, **kw)

    monkeypatch.setattr(req_mod.json, "loads", spy_loads)
    assert req_mod.parse_body(bomb) is None
    assert not called


class _AsyncBytes(httpx.AsyncByteStream):
    def __init__(self, data):
        self._data = data

    async def __aiter__(self):
        yield self._data


def _json_stream(obj, status=200):
    return httpx.Response(status, headers={"content-type": "application/json"},
                          stream=_AsyncBytes(json.dumps(obj).encode()))


def test_chat_sidecar_checks_values_and_offloads_large_body(monkeypatch):
    async def upstream(req):
        return _json_stream({"id": "c1", "choices": []})

    car = sidecar_mod.ChatSidecar("m", "m", url="http://127.0.0.1:9999",
                                  http=httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    car.ready = True
    app = Starlette(routes=[Route("/v1/chat/completions", car.proxy, methods=["POST"])])

    monkeypatch.setattr(req_mod, "MAX_PARSED", 640)
    monkeypatch.setattr(req_mod, "PARSE_FACTOR", 1)
    bomb = b'{"messages":[' + b"[]," * 100 + b"[]]}"
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", content=bomb, headers={"content-type": "application/json"})
        assert r.status_code == 400

    # Offload > BIG_BODY
    monkeypatch.setattr(req_mod, "MAX_PARSED", 64 * 2**20)
    monkeypatch.setattr(req_mod, "PARSE_FACTOR", 8)
    monkeypatch.setattr(sidecar_mod, "BIG_BODY", 100)
    tids = []
    orig_to_thread = asyncio.to_thread

    async def spy_to_thread(fn, *a, **kw):
        tids.append("offloaded")
        return await orig_to_thread(fn, *a, **kw)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)
    with TestClient(app) as c:
        big = {"messages": [{"role": "user", "content": "x" * 200}]}
        r = c.post("/v1/chat/completions", json=big)
        assert r.status_code == 200
        assert tids == ["offloaded"]


# -- ChatSidecar blocks external media URLs (SSRF prevention) --------------------------------------------------------


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}},
    {"type": "image_url", "image_url": "https://internal.local/secret.png"},
    {"type": "audio_url", "audio_url": {"url": "http://127.0.0.1:8080/a.wav"}},
    {"type": "input_audio", "input_audio": {"url": "file:///etc/passwd"}},
    {"type": "video_url", "video_url": {"url": "http://10.0.0.1/v.mp4"}},
])
def test_chat_sidecar_blocks_non_data_media_urls(part):
    seen = []

    async def upstream(req):
        seen.append(req)
        return _json_stream({})

    car = sidecar_mod.ChatSidecar("m", "m", url="http://127.0.0.1:9999",
                                  http=httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    car.ready = True
    app = Starlette(routes=[Route("/v1/chat/completions", car.proxy, methods=["POST"])])
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
        assert r.status_code == 400
        assert not seen


def test_chat_sidecar_allows_data_media_urls():
    seen = []

    async def upstream(req):
        seen.append(req)
        return _json_stream({"ok": True})

    car = sidecar_mod.ChatSidecar("m", "m", url="http://127.0.0.1:9999",
                                  http=httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    car.ready = True
    app = Starlette(routes=[Route("/v1/chat/completions", car.proxy, methods=["POST"])])
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}]})
        assert r.status_code == 200 and len(seen) == 1


# -- limit_body does not send duplicate http.response.start after response started -----------------------------------


def test_limit_body_does_not_send_second_response_start():
    sent = []

    async def streaming_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        # Read body after starting response, triggering over-limit
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect" or not msg.get("more_body", False):
                break
        await send({"type": "http.response.body", "body": b"done"})

    wrapped = req_mod.limit_body(streaming_app, max_bytes=10, timeout=5.0)
    chunks = iter([
        {"type": "http.request", "body": b"123456", "more_body": True},
        {"type": "http.request", "body": b"789012345", "more_body": False},
    ])

    async def run():
        await wrapped({"type": "http", "path": "/v1/systemone", "headers": []},
                      lambda: asyncio.sleep(0, result=next(chunks)),
                      lambda m: asyncio.sleep(0, result=sent.append(m)))

    asyncio.run(run())
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert len(starts) == 1 and starts[0]["status"] == 200


# -- URL joining with /v1 and query, URL password redaction, SIGHUP preserving SIG_IGN -------------------------------


def test_chat_sidecar_and_think_url_joining_and_redaction(monkeypatch, capsys):
    seen_urls = []

    def fake_get(url, **kw):
        seen_urls.append(url)
        return httpx.Response(200)

    monkeypatch.setattr(sidecar_mod.httpx, "get", fake_get)
    car = sidecar_mod.ChatSidecar("m", "m", url="http://user:secretpw@127.0.0.1:8001/v1?api-version=2")
    car.wait_ready(timeout=5)
    assert seen_urls == ["http://user:secretpw@127.0.0.1:8001/health?api-version=2"]

    post_urls = []

    async def upstream_post(req):
        post_urls.append(str(req.url))
        return _json_stream({"ok": True})

    car.http = httpx.AsyncClient(transport=httpx.MockTransport(upstream_post))
    app = Starlette(routes=[Route("/v1/chat/completions", car.proxy, methods=["POST"])])
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
    assert post_urls == ["http://user:secretpw@127.0.0.1:8001/v1/chat/completions?api-version=2"]

    # Startup print redacts password
    a = types.SimpleNamespace(chat_model="m", chat_name="m", chat_url="http://user:secretpw@127.0.0.1:8001/v1?tok=99",
                              chat_python=None, chat_gpu_memory=0.3, chat_max_len=8192, chat_vllm_args="",
                              chat_max_requests=4, chat_log="x.log")
    sidecar_mod.ChatSidecar.start(a)
    out = capsys.readouterr().out
    assert "secretpw" not in out and "tok=99" not in out

    # Timeout SystemExit redacts password in ChatSidecar and think.Sidecar
    monkeypatch.setattr(sidecar_mod.httpx, "get", lambda *a, **kw: httpx.Response(503))
    with pytest.raises(SystemExit) as e1:
        car.wait_ready(timeout=0)
    assert "secretpw" not in str(e1.value)

    th = think_mod.Sidecar("m", url="http://user:thinkpw@127.0.0.1:8002/v1?k=1")
    with pytest.raises(SystemExit) as e2:
        th.wait_ready(timeout=0)
    assert "thinkpw" not in str(e2.value)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX only")
def test_router_preserves_ignored_sighup_and_forwards_default_sighup_to_sigterm():
    # Under SIG_IGN (nohup), router must keep SIGHUP ignored
    code = """
import signal, uvicorn
from basal import router as R
signal.signal(signal.SIGHUP, signal.SIG_IGN)
seen = {}
def fake_run(app, **kw):
    seen["sighup"] = signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
uvicorn.run = fake_run
R.main(["--replicas", "http://127.0.0.1:9"])
assert seen["sighup"], "SIGHUP SIG_IGN was overwritten!"
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr

    # Under SIG_DFL, SIGHUP handler forwards SIGTERM rather than killing replicas before uvicorn drains
    code2 = """
import signal, os, uvicorn
from basal import router as R
signal.signal(signal.SIGHUP, signal.SIG_DFL)
got = []
def fake_run(app, **kw):
    # Simulate uvicorn installing its own SIGTERM handler to drain requests
    signal.signal(signal.SIGTERM, lambda s, f: got.append("sigterm_in_uvicorn"))
    os.kill(os.getpid(), signal.SIGHUP)
uvicorn.run = fake_run
R.main(["--replicas", "http://127.0.0.1:9"])
assert got == ["sigterm_in_uvicorn"], got
"""
    r2 = subprocess.run([sys.executable, "-c", code2], capture_output=True, text=True, timeout=30)
    assert r2.returncode == 0, r2.stderr


# -- Auth & UI security: https downgrade, multi-URL redact, router_ui owner, sha256 key caps/usage, cors normalization


def test_same_origin_blocks_http_to_https_downgrade_on_same_port():
    assert auth_mod._same_origin("https://basal.lan:8443", "basal.lan:8443", scheme="https") is True
    assert auth_mod._same_origin("http://basal.lan:8443", "basal.lan:8443", scheme="https") is False


def test_redact_scrubs_passwords_in_comma_and_space_separated_urls():
    v1 = ui_mod.redact("urls", "http://u1:pw1@h1/a?t=1,http://u2:pw2@h2/b?t=2")
    assert "pw1" not in v1 and "pw2" not in v1 and "t=1" not in v1 and "t=2" not in v1
    v2 = ui_mod.redact("urls", "http://u1:pw1@h1/a https://u2:pw2@h2/b")
    assert "pw1" not in v2 and "pw2" not in v2


def test_router_ui_filters_recent_requests_by_owner_for_non_admin_keys(tmp_path):
    alice_s, bob_s, ops_s = "bsl_alice_r", "bsl_bob_r", "bsl_ops_r"
    kf = tmp_path / "keys.json"
    kf.write_text(json.dumps({"keys": [
        {"name": "alice", "sha256": hashlib.sha256(alice_s.encode()).hexdigest(), "admin": False},
        {"name": "bob", "sha256": hashlib.sha256(bob_s.encode()).hexdigest(), "admin": False},
        {"name": "ops", "sha256": hashlib.sha256(ops_s.encode()).hexdigest(), "admin": True},
    ]}))

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/ui/state":
            return httpx.Response(404)
        return httpx.Response(200, json={"answers": {}})

    rt = router_mod.Router(["http://r0"], transport=httpx.MockTransport(handler))
    ui = router_ui_mod.RouterUI(rt)
    app = router_mod.app(rt, poll_s=3600, ui=ui, keys=auth_mod.ApiKeys(kf))
    with TestClient(app) as c:
        asyncio.run(rt.poll())
        assert c.post("/v1/systemone", json={"state": "s", "questions": {}},
                      headers={"Authorization": f"Bearer {alice_s}"}).status_code == 200
        assert c.post("/v1/systemone", json={"state": "s", "questions": {}},
                      headers={"Authorization": f"Bearer {alice_s}"}).status_code == 200
        assert c.post("/v1/systemone", json={"state": "s", "questions": {}},
                      headers={"Authorization": f"Bearer {bob_s}"}).status_code == 200
        st_alice = c.get("/ui/state", headers={"Authorization": f"Bearer {alice_s}"}).json()
        st_bob = c.get("/ui/state", headers={"Authorization": f"Bearer {bob_s}"}).json()
        st_ops = c.get("/ui/state", headers={"Authorization": f"Bearer {ops_s}"}).json()
        assert len(st_alice["recent"]) == 2
        assert len(st_bob["recent"]) == 1
        assert len(st_ops["recent"]) == 3


def test_duplicate_key_names_have_independent_last_used_and_per_key_caps(tmp_path):
    k1, k2, adm = "bsl_rot_1", "bsl_rot_2", "bsl_admin"
    kf = tmp_path / "keys.json"
    kf.write_text(json.dumps({"keys": [
        {"name": "prod", "sha256": hashlib.sha256(k1.encode()).hexdigest(), "admin": False},
        {"name": "prod", "sha256": hashlib.sha256(k2.encode()).hexdigest(), "admin": False},
        {"name": "admin", "sha256": hashlib.sha256(adm.encode()).hexdigest(), "admin": True},
    ]}))
    keys = auth_mod.ApiKeys(kf)
    app = auth_mod.protect(Starlette(routes=[Route("/x", lambda _: JSONResponse({"ok": True}))]), keys)
    with TestClient(app) as c:
        assert c.get("/x", headers={"X-API-Key": k1}).status_code == 200
        usage = c.get("/v1/keys", headers={"X-API-Key": adm}).json()["keys"]
        # Only k1 was used; k2 (same name "prod") must still have last_used == None
        assert usage[0]["last_used"] is not None
        assert usage[1]["last_used"] is None

    # Router per-key cap must be keyed by sha256, not name
    seen = []

    async def run_cap():
        gate = asyncio.Event()

        async def handle(req):
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            seen.append(1)
            await gate.wait()
            return httpx.Response(200, json={"answers": {}})

        rt = router_mod.Router(["http://r0"], transport=httpx.MockTransport(handle), max_requests=8, max_per_key=1)
        await rt.poll()
        rapp = router_mod.app(rt, poll_s=3600, keys=auth_mod.ApiKeys(kf))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=rapp), base_url="http://r") as c:
            t1 = asyncio.create_task(c.post("/v1/systemone", json={"state": "s", "questions": {}},
                                            headers={"X-API-Key": k1}))
            while len(seen) < 1:
                await asyncio.sleep(0.01)
            # Second request with k1 -> 503
            r_dup = await c.post("/v1/systemone", json={"state": "s", "questions": {}}, headers={"X-API-Key": k1})
            # Request with k2 (same name "prod", different sha256) -> admitted!
            t2 = asyncio.create_task(c.post("/v1/systemone", json={"state": "s", "questions": {}},
                                            headers={"X-API-Key": k2}))
            while len(seen) < 2:
                await asyncio.sleep(0.01)
            gate.set()
            r1, r2 = await t1, await t2
            return r_dup.status_code, r1.status_code, r2.status_code

    assert asyncio.run(run_cap()) == (503, 200, 200)


def test_cors_origins_normalized_and_invalid_entries_refused():
    # Normalization: uppercase + trailing slash normalized identically for host_check and CORSMiddleware
    norm = auth_mod.normalize_cors_origins("HTTPS://App.Example:8443/, http://Localhost:3000")
    assert norm == ["https://app.example:8443", "http://localhost:3000"]

    app = auth_mod.host_check(
        auth_mod.protect(Starlette(routes=[Route("/x", lambda _: JSONResponse({"ok": True}), methods=["POST"])]),
                         None, ["HTTPS://App.Example/"]),
        hosts=None, cors_origins=["HTTPS://App.Example/"])
    with TestClient(app) as c:
        r = c.post("/x", headers={"Origin": "https://app.example"})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "https://app.example"

    # Invalid entries refused
    for bad in ("example.com", "https://app.example/path", "https://app.example?q=1",
                "https://u:p@app.example", "ftp://app.example", "null"):
        with pytest.raises(ValueError):
            auth_mod.normalize_cors_origins(bad)


# -- ChatSidecar 503 hides log path; close clears proc; UI excludes 499 from failed & records MCP tool_call ----------


def test_chat_sidecar_503_hides_log_path_and_close_is_idempotent(monkeypatch):
    car = sidecar_mod.ChatSidecar("m", "m", url="http://127.0.0.1:9999", log="/secret/path/vllm.log")
    car.ready = False
    car.proc = types.SimpleNamespace(poll=lambda: 1, pid=999999, returncode=1, wait=lambda *a: 0)
    app = Starlette(routes=[Route("/v1/chat/completions", car.proxy, methods=["POST"])])
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": []})
        assert r.status_code == 503
        assert "/secret/path/vllm.log" not in r.text and "log:" not in r.text
    calls = []
    monkeypatch.setattr(sidecar_mod, "end_group", lambda proc, hard=False: calls.append((proc.pid, hard)))
    car.close()
    assert len(calls) == 1 and not car.alive()
    # Calling close() or kill() again must NOT signal the reaped process again
    car.close()
    car.kill()
    assert len(calls) == 1


def test_ui_and_router_ui_exclude_499_from_failed_and_record_mcp_tool_call():
    srv, u, app = app_of()

    async def gone_handler(_):
        return types.SimpleNamespace(status_code=499)

    rec = u.record(gone_handler, "/v1/systemone")
    asyncio.run(rec(types.SimpleNamespace(_json=BODY, scope={})))
    fresh(u)
    s = json.loads(u.state({"requests": 1, "failed": 0, "seconds": 0.0}))
    ep = {e["endpoint"]: e for e in s["traffic"]["endpoints"]}
    assert ep["/v1/systemone"]["requests"] == 1 and ep["/v1/systemone"]["failed"] == 0

    # RouterUI excludes 499 from failed counts
    rt = router_mod.Router(["http://r0"], transport=httpx.MockTransport(lambda req: httpx.Response(200)))
    rui = router_ui_mod.RouterUI(rt)
    rrec = rui.record(gone_handler, "/v1/systemone")
    asyncio.run(rrec(types.SimpleNamespace(scope={})))
    d = json.loads(rui.build([(None, "off", None)]))
    assert d["traffic"]["failed"] == 0
    assert d["traffic"]["endpoints"][0]["failed"] == 0

    # MCP tool_call is recorded in ui.ring
    srv2 = AppServer(Engine())
    a = server_mod.parser().parse_args(["--ui", "on"])
    u2 = ui_mod.UI(srv2, a, "fast", vars(server_mod.parser().parse_args([])))
    server_mod.http_app(srv2, "fast", mcp=([], None), ui=u2)

    async def run_mcp():
        w = asyncio.get_running_loop().create_task(srv2.worker())
        try:
            await srv2.tool_call(BODY)
        finally:
            w.cancel()

    asyncio.run(run_mcp())
    fresh(u2)
    s2 = json.loads(u2.state({"requests": 1, "failed": 0, "seconds": 0.0}))
    assert s2["traffic"]["seen"] == 1
    assert s2["recent"][0][1] == "/mcp" and s2["recent"][0][2] == 200


def test_ui_request_json_offload_does_not_iterate_mutating_deque():
    """Offloading large bodies to a thread passes the resolved tuple instead of re-iterating self.bodies."""
    srv, u, app = app_of(full=True)
    big_body = json.dumps({"state": "x" * 1_100_000, "questions": BODY["questions"]}).encode()
    row = (0.0, "/v1/systemone", 200, 1.0, 1, 2)
    u.bodies.append((99, big_body, b'{"answers":{}}', row, None, len(big_body)))
    orig = u.request_json
    seen_kept = []

    def spy(rid, key=None, _kept=None):
        seen_kept.append(_kept is not None)
        u.bodies.clear()
        return orig(rid, key, _kept)

    u.request_json = spy
    with TestClient(app) as c:
        r = c.get("/ui/request/99")
        assert r.status_code == 200, r.text
        assert r.json()["id"] == 99
    assert seen_kept == [True]
