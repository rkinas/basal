"""Acceptance tests of the first review round, NET-01 to NET-08 (basal-serve's Host / Origin protection, API key names,
/mcp, CancelOnDisconnect, proxies, and basal-router's cascade, chat streams, headers and ask_if), each written from
the reviewer's scenario through the public surface: basal-serve's main() (the model stubbed), the router's app and
main(), basal-viz's main(), the MCP bridge, and CancelOnDisconnect as an ASGI app."""
import asyncio
import contextlib
import gc
import hashlib
import io
import json
import queue
import signal
import socket
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from starlette.testclient import TestClient

import basal.think  # noqa: F401  (imported before serve_main replaces Server: ThinkServer subclasses it)
from basal import router as R
from basal import server as S
from tests.test_http_status import BODY, AppServer, Engine


# ---------------------------------------------------------------------------------------------------------- helpers
class Counting(Engine):
    """The stub engine of the HTTP tests, counting its calls (a refused request never reaches it)."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def run_shared(self, groups, policy=None):
        self.calls += 1
        return super().run_shared(groups, policy)


def serve_main(monkeypatch, argv, srv=None):
    """basal-serve's main() with these arguments, the model stubbed (AppServer over a counting engine), the port and
    uvicorn left out -> (the app main would serve, uvicorn's keyword arguments, the server)."""
    import uvicorn
    srv = srv or AppServer(Counting())
    srv.adapter, srv.cal_file = None, None  # (the ready line reads them)
    got = {}
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--mode", "eager", *argv])
    monkeypatch.setattr(S, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(S, "Starting", lambda *a, **k: types.SimpleNamespace(stop=lambda: None))
    monkeypatch.setattr(S, "Server", lambda a: srv)
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: got.update(app=app, kw=kw))
    S.main()
    return got["app"], got["kw"], srv


def through(app, srv, requests):
    """Each (method, path, headers, kwargs) of `requests` through the app with its batching worker -> the responses."""
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://127.0.0.1:8000") as c:
                return [await asyncio.wait_for(c.request(m, p, headers=h, **kw), 10) for m, p, h, kw in requests]
        finally:
            worker.cancel()
    return asyncio.run(go())


def raw_asgi(app, srv, headers, method="POST", path="/v1/systemone", body=b""):
    """One request as raw ASGI messages (the Host header can be empty or missing, as HTTP/1.0 allows) -> its status."""
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker()) if srv is not None else None
        sent, out = [False], []

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Event().wait()  # (the client stays: cancelled when the request ends)

        async def send(message):
            out.append(message)
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.0", "method": method, "path": path,
                 "raw_path": path.encode(), "query_string": b"", "headers": headers, "client": ("127.0.0.1", 50000),
                 "server": ("127.0.0.1", 8000), "scheme": "http", "root_path": ""}
        try:
            await asyncio.wait_for(app(scope, receive, send), 10)
        finally:
            if worker is not None:
                worker.cancel()
        return next(m["status"] for m in out if m["type"] == "http.response.start")
    return asyncio.run(go())


def multipart_form():
    """The body of an HTML <form enctype="multipart/form-data"> with one field "request" (the JSON request), which a
    page of any site can submit without a CORS preflight -> (content, content type)."""
    boundary = "----formboundary7MA4YWxkTrZu0gW"
    content = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{json.dumps(BODY)}\r\n"
               f"--{boundary}--\r\n").encode()
    return content, f"multipart/form-data; boundary={boundary}"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def uvicorn_thread(app):
    import uvicorn
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(500):
        if srv.started:
            break
        time.sleep(0.01)
    try:
        yield port
    finally:
        srv.should_exit = True
        t.join(10)


# ---------------------------------------------------------------------- NET-01: Host / Origin protection by default
def test_r1_net_01__default_server_refuses_a_cross_site_multipart_form(monkeypatch):
    """review B H6, review C BUG-23.1: basal-serve with its default --host and no --api-keys; a page of another site submits a
    multipart form (no CORS preflight) to the server on the operator's machine. It must be refused before the engine
    runs (or the server must refuse to start that way)."""
    try:
        app, _, srv = serve_main(monkeypatch, [])
    except SystemExit:
        return  # (refusing to start without keys on the network closes the scenario too)
    content, ctype = multipart_form()
    form = through(app, srv, [("POST", "/v1/systemone", {"host": "127.0.0.1:8000", "origin": "http://attacker.example",
                                                         "content-type": ctype}, {"content": content})])[0]
    assert form.status_code == 403 and srv.backend.calls == 0, (form.status_code, form.text)
    ok = through(app, srv, [("POST", "/v1/systemone", {"host": "127.0.0.1:8000"}, {"json": BODY})])[0]
    assert ok.status_code == 200  # (the server itself still answers a plain request)


def test_r1_net_01__default_server_refuses_a_rebound_host(monkeypatch):
    """review B H6, review C BUG-23.2: DNS rebinding against the default server: the page's own name now resolves to the server,
    so the request names attacker.example as Host and Origin. The default server must answer only its own names."""
    try:
        app, _, srv = serve_main(monkeypatch, [])
    except SystemExit:
        return
    r = through(app, srv, [("POST", "/v1/systemone", {"host": "attacker.example:8000",
                                                      "origin": "http://attacker.example:8000"}, {"json": BODY})])[0]
    assert r.status_code == 403 and srv.backend.calls == 0, (r.status_code, r.text)


def test_r1_net_01__network_bind_without_keys_warns_at_start(monkeypatch, capsys):
    """review B H6 ("at minimum print a start-up warning when bound non-loopback without keys"): a server bound to the
    network (--host 0.0.0.0; the default is now 127.0.0.1) with no --api-keys says so when it starts (or refuses to
    start)."""
    try:
        serve_main(monkeypatch, ["--host", "0.0.0.0"])
    except SystemExit:
        return
    err = capsys.readouterr().err
    assert "warning" in err.lower() and "--api-keys" in err, err


def test_r1_net_01__network_bind_without_keys_refuses_another_sites_form(monkeypatch):
    """review C BUG-23.1, review B H6 ("independently, always reject a request whose Origin is outside --cors-origins and the
    request's own host"): --host 0.0.0.0 as the container passes it, no keys; another site's multipart form names the
    server's LAN address as Host. Refused before the engine runs."""
    try:
        app, _, srv = serve_main(monkeypatch, ["--host", "0.0.0.0"])
    except SystemExit:
        return
    content, ctype = multipart_form()
    r = through(app, srv, [("POST", "/v1/systemone", {"host": "192.168.1.20:8000", "origin": "http://attacker.example",
                                                      "content-type": ctype}, {"content": content})])[0]
    assert r.status_code == 403 and srv.backend.calls == 0, (r.status_code, r.text)


@pytest.mark.parametrize("host", [[(b"host", b"")], []], ids=["empty-host", "no-host"])
def test_r1_net_01__empty_host_does_not_bypass_the_host_check(monkeypatch, host):
    """review C BUG-23.2: a loopback server without keys checks the Host; a request with an empty Host header (or none,
    HTTP/1.0) skipped the check. It must be refused like a foreign Host."""
    app, _, srv = serve_main(monkeypatch, ["--host", "127.0.0.1"])
    status = raw_asgi(app, srv, host + [(b"content-type", b"application/json")], body=json.dumps(BODY).encode())
    assert status == 403 and srv.backend.calls == 0, status


def viz_app(monkeypatch):
    """basal-viz's app as main() builds it, the model stubbed -> (app, the bodies explain received)."""
    import uvicorn

    from basal import viz
    seen, apps = [], []

    async def decide(body):
        return {"answers": {}}

    class Explainer:
        name, dev, info = "stub", "cpu", {}
        srv = types.SimpleNamespace(decide=decide)

        def __init__(self, _args):
            pass

        def explain(self, body):
            seen.append(body)
            return {"questions": []}

    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "stub-model", "--device", "cpu"])  # (--model is required)
    viz.main()
    return apps[0], seen


@pytest.mark.parametrize("headers", [{"host": "127.0.0.1:8080", "origin": "http://attacker.example"},
                                     {"host": "attacker.example:8080"}], ids=["cross-site-origin", "rebound-host"])
def test_r1_net_01__viz_refuses_other_sites_and_rebound_hosts(monkeypatch, headers):
    """review B minor, review C BUG-23.3: basal-viz (127.0.0.1, no key) ran a model forward for any page: POST /api/explain from
    another site's page (a no-cors fetch or a form) or through a rebound name must be refused before explain runs."""
    app, seen = viz_app(monkeypatch)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as c:
            return await c.post("/api/explain", content=json.dumps({"state": "s", "questions": {}}),
                                headers={**headers, "content-type": "text/plain"})
    r = asyncio.run(go())
    assert r.status_code == 403 and seen == [], (r.status_code, r.text)


def test_r1_net_01__viz_limits_the_body(monkeypatch):
    """review B minor: basal-viz had no body limit. A body declared far over any limit (1 TB) is refused (413) before explain
    runs, as basal-serve refuses one over --max-body-mb."""
    app, seen = viz_app(monkeypatch)
    status = raw_asgi(app, None, [(b"host", b"127.0.0.1:8080"), (b"content-type", b"application/json"),
                                  (b"content-length", str(10 ** 12).encode())], path="/api/explain",
                      body=json.dumps({"state": "s", "questions": {}}).encode())
    assert status == 413 and seen == [], status


# ------------------------------------------------------------------------------- NET-02: an API key is never a name
def test_r1_net_02__keys_sharing_a_prefix_are_never_named_by_their_secret(tmp_path):
    """review C BUG-23.4: two keys whose secrets share a prefix (sk-live-secret1, sk-live-secret2) must not be stored or
    shown under their raw value: GET /v1/keys (what --ui full and the decision log name) gives only names."""
    from basal.auth import ApiKeys, protect
    secrets = ["sk-live-secret1", "sk-live-secret2"]
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": n, "sha256": hashlib.sha256(s.encode()).hexdigest(), "admin": True}
                                         for n, s in zip(("alice", "bob"), secrets)]}), encoding="utf-8")
    keys = ApiKeys(path)

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": json.dumps(scope.get("basal.api_key")).encode()})
    c = TestClient(protect(inner, keys))
    seen = [c.post("/v1/systemone", headers={"Authorization": f"Bearer {s}"}).text for s in secrets]
    listed = c.get("/v1/keys", headers={"X-API-Key": secrets[0]}).text
    assert [json.loads(x)["name"] for x in seen] == ["alice", "bob"]
    assert all("sk-live" not in x for x in seen + [listed]), (seen, listed)


# ------------------------------------------------------------------------------------------------- NET-03: /mcp

MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def mcp_call(rid=1):
    return {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
            "params": {"name": "decide", "arguments": {"state": "Invoice 1240 PLN.", "question": "Approve?",
                                                       "options": ["approve", "hold"]}}}


def test_r1_net_03__mcp_cors_preflight_allows_delete(monkeypatch):
    """review C BUG-23.5: /mcp takes DELETE (a session's end), but CORS allowed only GET, POST and OPTIONS, so a browser MCP
    client of an allowed origin could not close its session: the preflight of DELETE must pass."""
    pytest.importorskip("mcp")
    app, _, srv = serve_main(monkeypatch, ["--host", "127.0.0.1", "--mcp", "on",
                                           "--cors-origins", "https://app.example"])
    r = through(app, srv, [("OPTIONS", "/mcp", {"host": "127.0.0.1:8000", "origin": "https://app.example",
                                                "access-control-request-method": "DELETE",
                                                "access-control-request-headers": "mcp-session-id"}, {})])[0]
    assert r.status_code == 200, (r.status_code, r.text)
    assert "DELETE" in r.headers.get("access-control-allow-methods", ""), dict(r.headers)


def test_r1_net_03__mcp_answers_an_allowed_host_behind_a_loopback_bind(monkeypatch):
    """review C BUG-34.1: basal-serve on 127.0.0.1 behind a reverse proxy with --allowed-hosts api.example.com: the Host
    check lets api.example.com through, but /mcp kept the MCP SDK's loopback-only check and answered 421."""
    pytest.importorskip("mcp")
    app, _, srv = serve_main(monkeypatch, ["--host", "127.0.0.1", "--allowed-hosts", "api.example.com",
                                           "--mcp", "on"])
    with TestClient(app, base_url="http://api.example.com") as c:
        r = c.post("/mcp", json=mcp_call(), headers=MCP_HEADERS)
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json()["result"]["structuredContent"]["choice"] in ("approve", "hold")


def test_r1_net_03__mcp_decision_log_carries_the_http_request_id(monkeypatch):
    """review C BUG-34.2: an MCP tool call's line in the decision log must carry the X-Request-Id of its HTTP request (the
    one the response echoes), not a fresh one."""
    pytest.importorskip("mcp")
    srv = AppServer(Counting())
    srv.log = io.StringIO()
    app, _, srv = serve_main(monkeypatch, ["--host", "127.0.0.1", "--mcp", "on"], srv)
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        r = c.post("/mcp", json=mcp_call(), headers={**MCP_HEADERS, "x-request-id": "mcp-call-7"})
    assert r.status_code == 200 and r.headers["x-request-id"] == "mcp-call-7", (r.status_code, r.text)
    lines = [json.loads(x) for x in srv.log.getvalue().splitlines()]
    assert [x["request_id"] for x in lines] == ["mcp-call-7"], lines


# ----------------------------------------------------------------------------------- NET-04: CancelOnDisconnect
def run_wrapped(inner, messages, timeout=5):
    """CancelOnDisconnect(inner) over a request whose client sends `messages` and then stays connected -> (what it
    sent, the exception it raised or None)."""
    from basal.disconnect import CancelOnDisconnect

    async def go():
        pending, out = list(messages), []

        async def receive():
            if pending:
                return pending.pop(0)
            await asyncio.Event().wait()

        async def send(message):
            out.append(message)
        scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": [], "query_string": b""}
        try:
            await asyncio.wait_for(CancelOnDisconnect(inner)(scope, receive, send), timeout)
        except BaseException as e:  # noqa: BLE001
            return out, e
        return out, None
    return asyncio.run(go())


def test_r1_net_04__cancel_on_disconnect_does_not_mask_a_shutdown_cancellation():
    """review C BUG-34.3: the wrapped app is cancelled at shutdown (its task group ends) while the client is still there.
    That is no client disconnect: no 499 may be sent, and the cancellation must reach the server."""
    async def inner(scope, receive, send):
        await receive()
        raise asyncio.CancelledError  # (as a cancelled task group raises it in the handler)
    out, err = run_wrapped(inner, [{"type": "http.request", "body": b"{}", "more_body": False}])
    statuses = [m["status"] for m in out if m["type"] == "http.response.start"]
    assert 499 not in statuses, statuses
    assert isinstance(err, asyncio.CancelledError), err


# --------------------------------------------------------------------------------------- NET-05: environment proxies
class Replica(BaseHTTPRequestHandler):
    """A replica on 127.0.0.1: GET /health and /v1/models, POST answers one choice."""
    def log_message(self, *a):
        pass

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._json({"status": "ok"} if self.path.startswith("/health") else {"models": [{"name": "replica-model"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        self._json({"model": "replica-model", "answers": {"q": {"type": "choice", "choice": "a",
                                                                "probabilities": {"a": 0.9, "b": 0.1}}}})


@contextlib.contextmanager
def replica_and_proxy(monkeypatch):
    """A replica on 127.0.0.1 and a proxy that records every connection; HTTP_PROXY / ALL_PROXY name the proxy and
    NO_PROXY is unset, as on a host whose shell exports a proxy -> (replica URL, the proxy's connections)."""
    rep = ThreadingHTTPServer(("127.0.0.1", 0), Replica)
    threading.Thread(target=rep.serve_forever, daemon=True).start()
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen(16)
    hits = []

    def accept():
        while True:
            try:
                conn, _ = proxy.accept()
            except OSError:
                return
            hits.append(conn.recv(4096))
            conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
            conn.close()
    threading.Thread(target=accept, daemon=True).start()
    url = f"http://127.0.0.1:{proxy.getsockname()[1]}"
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(k, url)
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    try:
        yield f"http://127.0.0.1:{rep.server_address[1]}", hits
    finally:
        rep.shutdown()
        proxy.close()


def test_r1_net_05__router_reaches_a_loopback_replica_without_the_environment_proxy(monkeypatch):
    """review B H7: with HTTP_PROXY / ALL_PROXY set and no NO_PROXY, the router sent health polls, client keys and documents
    to the proxy, which cannot reach a 127.0.0.1 replica: every replica showed "not ready"."""
    with replica_and_proxy(monkeypatch) as (url, hits):
        rt = R.Router([url])

        async def go():
            try:
                await rt.poll()
                return await rt.forward("/v1/systemone", json.dumps(BODY).encode(),
                                        {"content-type": "application/json", "authorization": "Bearer secret"})
            finally:
                await rt.client.aclose()
        status, content, _ = asyncio.run(go())
        assert hits == [] and url in rt.ready, hits
        assert status == 200 and json.loads(content)["model"] == "replica-model"


def test_r1_net_05__mcp_bridge_reaches_a_loopback_server_without_the_environment_proxy(monkeypatch):
    """review B H7 (also basal/mcp_server.py): basal-mcp's calls of a local basal-serve must not go to the environment's
    proxy either: the decide call and the model name."""
    pytest.importorskip("mcp")
    from basal import mcp_server
    with replica_and_proxy(monkeypatch) as (url, hits):
        out = asyncio.run(mcp_server.remote(url, timeout=5)({"state": "s", "questions": {}}))
        name = mcp_server.model_name(url, timeout=5)
        assert hits == [], hits
        assert out["model"] == "replica-model" and name == "replica-model"


# ------------------------------------------------------------------------------------------ NET-06: router cascade
LOW = {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}, "confidence": 0.6}
SURE_B = {"type": "choice", "choice": "b", "probabilities": {"a": 0.1, "b": 0.9}, "confidence": 0.9}
QERROR = {"error": "question q: the state is too long for this model", "code": "INVALID_REQUEST"}
CRIT = {"type": "choice", "instructions": "Which?", "criteria": {"a": "Alpha", "b": "Beta"}}


def two_levels(first, second):
    """A first replica (http://small) and an escalation replica (http://big) answering each question of a request
    from these tables, with HTTP 200 ("errors": "per_question": an error is one question's answer)."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(req.content)
        table = first if base == "http://small" else second
        return httpx.Response(200, json={"model": base, "answers": {q: table[q] for q in body["questions"]},
                                         "usage": {}})
    return httpx.MockTransport(handler)


def test_r1_net_06__an_escalation_error_keeps_the_first_answer():
    """review A H8: with "errors": "per_question" the escalation replica answers 200 with an error for the one question; the
    first level's valid answer must stay, and the counters must not read first = -1, escalated = 1."""
    rt = R.Router(["http://small"], transport=two_levels({"q": LOW}, {"q": QERROR}), escalate=["http://big"],
                  below=0.8)
    with TestClient(R.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "s", "errors": "per_question", "questions": {"q": CRIT}})
        metrics = c.get("/metrics").text
    a = r.json()["answers"]["q"]
    assert r.status_code == 200 and a.get("choice") == "a" and a.get("answered_by") == "first", a
    assert rt.answered == {"first": 1, "escalated": 0}, rt.answered
    assert 'basal_router_answers_total{answered_by="first"} 1' in metrics
    assert r.json()["cascade"]["escalated"] == []


def test_r1_net_06__mixed_escalations_replace_only_the_successful_ones():
    """review A H8: two low-confidence questions; the escalation answers one and fails the other: the first is replaced
    and counted escalated, the second keeps the first level's answer and counts as first."""
    rt = R.Router(["http://small"], transport=two_levels({"q1": LOW, "q2": LOW}, {"q1": SURE_B, "q2": QERROR}),
                  escalate=["http://big"], below=0.8)
    with TestClient(R.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "s", "errors": "per_question",
                                          "questions": {"q1": CRIT, "q2": CRIT}})
    a = r.json()["answers"]
    assert a["q1"]["choice"] == "b" and a["q1"]["answered_by"] == "escalated", a
    assert a["q2"].get("choice") == "a" and a["q2"].get("answered_by") == "first", a
    assert rt.answered == {"first": 1, "escalated": 1}, rt.answered
    assert r.json()["cascade"]["escalated"] == ["q1"]


# ------------------------------------------------------------------------- NET-07: chat streams, headers, options
def test_r1_net_07__router_relays_a_chat_stream_as_it_arrives():
    """review A M7, review B M33, review C BUG-21.2: the replica sends a chat stream's first event and waits before the second; the
    client must get the first event while the replica still waits (the router buffered the whole stream)."""
    release = threading.Event()

    async def events():
        yield b'data: {"n": 1}\n\n'
        for _ in range(1500):  # (at most 15 s)
            if release.is_set():
                break
            await asyncio.sleep(0.01)
        yield b'data: {"n": 2}\n\n'
        yield b"data: [DONE]\n\n"

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=events())
    rt = R.Router(["http://r0"], transport=httpx.MockTransport(handler))
    got, rest = queue.Queue(), []
    with uvicorn_thread(R.app(rt, poll_s=0.05)) as port:
        with httpx.Client(trust_env=False, timeout=30) as c:
            for _ in range(200):
                if c.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    break
                time.sleep(0.02)

        def read():
            with httpx.Client(trust_env=False, timeout=30) as c:
                with c.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                              json={"model": "chat", "stream": True,
                                    "messages": [{"role": "user", "content": "hi"}]}) as r:
                    for chunk in r.iter_bytes():
                        if got.empty():
                            got.put(chunk)
                        rest.append(chunk)
        t = threading.Thread(target=read, daemon=True)
        t.start()
        try:
            first = got.get(timeout=3)
        except queue.Empty:
            first = None
        finally:
            release.set()
        t.join(20)
    assert first is not None and b'"n": 1' in first, "the first event waited for the end of the stream"
    assert b'"n": 2' in b"".join(rest) and b"[DONE]" in b"".join(rest)


@pytest.mark.parametrize("status,header,value", [(503, "retry-after", "7"), (429, "retry-after", "3"),
                                                 (401, "www-authenticate", "Bearer"), (200, "x-basal-cache", "hit")])
def test_r1_net_07__router_keeps_the_replicas_response_headers(status, header, value):
    """review B M32, review C BUG-21.3: a replica's Retry-After (429, 503), WWW-Authenticate (401) and x-basal-cache reach the
    client through the router."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(status, headers={header: value}, json={"error": "busy"} if status != 200 else
                              {"model": "m", "answers": {}})
    rt = R.Router(["http://r0"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json=BODY)
    assert r.status_code == status and r.headers.get(header) == value, (r.status_code, dict(r.headers))


def test_r1_net_07__a_timeout_without_a_replica_deadline_answers_instead_of_crashing():
    """review C BUG-21.1: without --replica-timeout (no deadline: timeout None) an httpx timeout of a replica call
    formatted None with :g and raised TypeError; it must answer the client with a timeout error."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        raise httpx.ReadTimeout("the replica did not answer", request=req)
    rt = R.Router(["http://r0"], transport=httpx.MockTransport(handler))
    assert rt.timeout is None
    with TestClient(R.app(rt, poll_s=0.05), raise_server_exceptions=False) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json=BODY)
    assert r.status_code in (502, 504) and "error" in r.json(), (r.status_code, r.text)


@pytest.mark.parametrize("factor", ["nan", "0", "-1", "inf"])
def test_r1_net_07__load_factor_must_be_a_positive_finite_number(monkeypatch, factor):
    """review C BUG-21.4: --load-factor nan (nan <= 1.0 is False) or <= 0 was accepted at start-up and failed every request
    in math.ceil; it must be refused before the router starts."""
    import uvicorn

    class Started(Exception):
        pass

    def run(*a, **k):
        raise Started
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(signal, "signal", lambda *a: None)  # (main installs its handlers before it serves)
    with pytest.raises(SystemExit):
        R.main(["--replicas", "http://127.0.0.1:9", "--load-factor", factor])


# --------------------------------------------------------------------------------- NET-08: ask_if by the parsed body
def gated_transport():
    """Level 1 (http://small) answers parent "no" at 0.7 (under the cascade's 0.8) and applies the child's ask_if: child
    null; asked without its gate, it answers child "x". Level 2 (http://big) answers parent "yes"."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        out = {}
        for q, spec in qs.items():
            if q == "parent":
                out[q] = {"type": "choice", "choice": "no", "probabilities": {"yes": 0.3, "no": 0.7}} \
                    if base == "http://small" else {"type": "choice", "choice": "yes",
                                                    "probabilities": {"yes": 0.9, "no": 0.1}}
            else:
                out[q] = None if "ask_if" in spec else {"type": "choice", "choice": "x",
                                                        "probabilities": {"x": 0.95, "y": 0.05}}
        return httpx.Response(200, json={"model": base, "answers": out, "usage": {}})
    return httpx.MockTransport(handler)


def test_r1_net_08__an_escaped_ask_if_key_is_gated_like_the_plain_one():
    """review A M8, review B R11: the router re-applies ask_if after the cascade only when the raw body holds the bytes
    "ask_if"; the same request with the key written as a legal JSON escape ("\\u0061sk_if") left the child null although
    its parent's final answer now passes the gate. Both serializations must give the same answers."""
    req = {"state": "Invoice 1240 PLN.", "questions": {
        "parent": {"type": "choice", "instructions": "Pay?", "criteria": {"yes": "pay", "no": "hold"}},
        "child": {"type": "choice", "instructions": "Which account?", "criteria": {"x": "main", "y": "other"},
                  "ask_if": {"parent": ["yes"]}}}}
    plain = json.dumps(req).encode()
    escaped = plain.replace(b'"ask_if"', b'"\\u0061sk_if"')
    assert escaped != plain and json.loads(escaped) == req
    answers = []
    for body in (plain, escaped):
        rt = R.Router(["http://small"], transport=gated_transport(), escalate=["http://big"], below=0.8)
        with TestClient(R.app(rt, poll_s=0.05)) as c:
            asyncio.run(rt.poll())
            r = c.post("/v1/systemone", content=body, headers={"content-type": "application/json"})
        assert r.status_code == 200, r.text
        answers.append(r.json()["answers"])
    assert answers[0]["child"] is not None and answers[0]["child"]["choice"] == "x"  # (the plain key: re-gated)
    assert answers[1] == answers[0], answers
