"""DNS rebinding: a server bound to a loopback host without --api-keys answers only requests that name a loopback host
(or one of --allowed-hosts) and that no other site's page sent; 403 before the app reads them. A server bound to the
network, or with --api-keys, does not check the Host unless --allowed-hosts says so, but still refuses a page of another
site that sends it a request that acts (a cross-site form or fetch: no preflight for a multipart POST), and warns at
start without --api-keys."""
import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient
from test_http_status import BODY, AppServer, Engine

from basal import router as R
from basal.auth import LOOPBACK_NAMES, allowed_hosts, loopback
from basal.server import parser, served_app


def test_which_servers_are_checked():
    assert loopback("127.0.0.1") and loopback("127.0.0.2") and loopback("::1") and loopback("localhost")
    assert not loopback("0.0.0.0") and not loopback("192.168.0.10") and not loopback("example.com")
    assert allowed_hosts("127.0.0.1") == set(LOOPBACK_NAMES) and allowed_hosts("0.0.0.0") is None
    assert allowed_hosts("127.0.0.1", api_keys="keys.json") is None              # a page has no key
    assert allowed_hosts("0.0.0.0", "basal.example, B.example") == {"basal.example", "b.example", *LOOPBACK_NAMES}
    assert allowed_hosts("127.0.0.1", "*") is None
    assert parser().parse_args([]).allowed_hosts is None


def requests(args, calls):
    a = parser().parse_args(["--mode", "eager", *args])
    eng = Engine()
    real = eng.run_shared
    eng.run_shared = lambda groups, policy=None: calls.append(1) or real(groups, policy)
    srv = AppServer(eng)
    app = served_app(srv, a)

    async def go(headers):
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
                return (await c.post("/v1/systemone", json=BODY, headers=headers)).status_code, \
                    (await c.get("/health", headers=headers)).status_code
        finally:
            worker.cancel()
    return lambda headers: asyncio.run(go(headers))


@pytest.mark.parametrize("headers,status", [
    ({}, 200),
    ({"host": "localhost:8000"}, 200),
    ({"host": "[::1]:8000"}, 200),
    ({"host": "attacker.example"}, 403),                                     # a rebound name
    ({"host": "attacker.example:8000"}, 403),
    ({"origin": "http://attacker.example"}, 403),                            # another site's page
    ({"origin": "null"}, 403),
    ({"origin": "http://127.0.0.1:8000"}, 200),                              # its own page
    ({"origin": "http://localhost:8000"}, 200),                              # its own page, another loopback name
    ({"origin": "http://localhost:3000"}, 403),                              # a page of another local port
    ({"origin": "http://127.0.0.1:8888"}, 403),
])
def test_a_loopback_server_without_keys_answers_only_its_own_host(headers, status):
    calls = []
    post = requests(["--host", "127.0.0.1"], calls)
    got, health = post(headers)
    assert got == status and health == 200 and len(calls) == (1 if status == 200 else 0)


def test_a_probe_of_health_is_answered_whatever_host_it_names():
    """GET and HEAD of /health and /health/ stay open, as the API keys leave them (a load balancer or a proxy probes
    with a host of its own); every other route is still checked."""
    a = parser().parse_args(["--mode", "eager", "--host", "127.0.0.1"])
    srv = AppServer(Engine())
    app = served_app(srv, a)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
            h = {"host": "basal.internal"}
            return [(await c.request(m, p, headers=h)).status_code for m in ("GET", "HEAD") for p in ("/health",
                                                                                                    "/health/")], \
                (await c.get("/v1/models", headers=h)).status_code
    probes, other = asyncio.run(go())
    assert probes == [200, 200, 200, 200] and other == 403


def test_allowed_hosts_and_cors_origins_widen_it_and_a_network_bind_is_not_checked():
    calls = []
    assert requests(["--host", "127.0.0.1", "--allowed-hosts", "basal.lan"], calls)({"host": "basal.lan"})[0] == 200
    assert requests(["--host", "127.0.0.1", "--cors-origins", "http://app.example"], calls)(
        {"origin": "http://app.example"})[0] == 200
    assert requests(["--host", "0.0.0.0"], calls)({"host": "attacker.example"})[0] == 200
    assert requests(["--host", "127.0.0.1", "--allowed-hosts", "*"], calls)({"host": "attacker.example"})[0] == 200


def test_the_router_checks_the_host_too():
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"answers": {}})
    rt = R.Router(["http://main"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=0.05, hosts=allowed_hosts("127.0.0.1")), base_url="http://127.0.0.1:8000") as c:
        asyncio.run(rt.poll())
        ok = c.post("/v1/systemone", json=BODY)
        bad = c.post("/v1/systemone", json=BODY, headers={"host": "attacker.example"})
    assert ok.status_code == 200 and bad.status_code == 403 and "--allowed-hosts" in bad.json()["error"]


# -- every bind: a page of another site cannot make the server act (--host 0.0.0.0, the Docker image's, included) ----
@pytest.mark.parametrize("headers,status", [
    ({}, 200),                                                               # curl, an SDK, another server: no Origin
    ({"origin": "http://127.0.0.1:8000"}, 200),                              # a page of the server's own site
    ({"host": "basal.lan:8000", "origin": "http://basal.lan:8000"}, 200),
    ({"host": "basal.lan", "origin": "https://basal.lan"}, 200),             # (default ports left out)
    ({"origin": "http://attacker.example"}, 403),                            # another site's page: a CSRF POST
    ({"origin": "null"}, 403),                                               # (a sandboxed frame)
    ({"host": "basal.lan:8000", "origin": "http://basal.lan:9000"}, 403),    # (another port is another site)
])
def test_a_network_server_refuses_a_page_of_another_site(headers, status):
    calls = []
    got, health = requests(["--host", "0.0.0.0"], calls)(headers)
    assert got == status and health == 200 and len(calls) == (1 if status == 200 else 0)


def test_a_network_server_lets_its_cors_origins_and_any_reader_through():
    calls = []
    assert requests(["--host", "0.0.0.0", "--cors-origins", "http://app.example"], calls)(
        {"origin": "http://app.example"})[0] == 200
    assert requests(["--host", "0.0.0.0", "--cors-origins", "*"], calls)({"origin": "http://any.example"})[0] == 200
    assert len(calls) == 2
    a = parser().parse_args(["--mode", "eager", "--host", "0.0.0.0"])
    app = served_app(AppServer(Engine()), a)

    async def go():  # GET answers nothing a page of another site can read without CORS, and does not act
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
            return (await c.get("/v1/models", headers={"origin": "http://attacker.example"})).status_code
    assert asyncio.run(go()) == 200


def test_a_multipart_form_from_another_site_is_refused_before_it_is_read():
    """A form's multipart POST needs no CORS preflight: without the check a page of any site could submit decisions
    to a server without --api-keys."""
    calls = []
    a = parser().parse_args(["--mode", "eager", "--host", "0.0.0.0"])
    eng = Engine()
    real = eng.run_shared
    eng.run_shared = lambda groups, policy=None: calls.append(1) or real(groups, policy)
    srv = AppServer(eng)
    app = served_app(srv, a)

    async def go(headers):
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
                return (await c.post("/v1/systemone", files={"request": (None, json.dumps(BODY), "application/json")},
                                     headers=headers)).status_code
        finally:
            worker.cancel()
    assert asyncio.run(go({"origin": "http://attacker.example"})) == 403 and not calls
    assert asyncio.run(go({})) == 200 and calls


def asgi_status(app, headers, method="POST", path="/v1/systemone"):
    """The status an ASGI app answers a request with exactly these headers (none added: no Host either)."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.0", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 8000), "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_an_empty_host_is_refused_where_the_host_is_checked():
    a = parser().parse_args(["--mode", "eager", "--host", "127.0.0.1"])
    app = served_app(AppServer(Engine()), a)
    assert asgi_status(app, {"content-type": "application/json"}) == 403              # (HTTP/1.0 without Host)
    assert asgi_status(app, {"host": " ", "content-type": "application/json"}) == 403
    assert asgi_status(app, {}, "GET", "/health") == 200                               # (a probe stays open)


@pytest.mark.parametrize("args,warned", [
    (["--host", "0.0.0.0"], True), (["--host", "192.168.0.10", "--allowed-hosts", "basal.lan"], True),
    (["--host", "127.0.0.1"], False), (["--host", "0.0.0.0", "--api-keys", "keys.json"], False),
])
def test_a_network_bind_without_api_keys_warns_at_start(args, warned, capsys):
    served_app(AppServer(Engine()), parser().parse_args(["--mode", "eager", *args]))
    err = capsys.readouterr().err
    assert ("without --api-keys: anyone who can reach port 8000 can use this server" in err) == warned
    assert ("DNS rebinding" in err) == (warned and "--allowed-hosts" not in args)


def test_the_router_refuses_a_page_of_another_site_on_any_bind():
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"answers": {}})
    rt = R.Router(["http://main"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=0.05, hosts=allowed_hosts("0.0.0.0")), base_url="http://10.0.0.5:8000") as c:
        asyncio.run(rt.poll())
        ok = c.post("/v1/systemone", json=BODY, headers={"host": "attacker.example"})   # (a network bind: any name)
        own = c.post("/v1/systemone", json=BODY, headers={"origin": "http://10.0.0.5:8000"})
        bad = c.post("/v1/systemone", json=BODY, headers={"origin": "http://attacker.example"})
    assert (ok.status_code, own.status_code, bad.status_code) == (200, 200, 403)
    assert "another site" in bad.json()["error"]


def test_a_server_bound_to_another_loopback_address_answers_requests_to_it():
    """--host 127.0.0.2 (or a name under .localhost): the Host its own requests give was not on the list, and every
    request answered 403. The bind's own name is on it now; --allowed-hosts entries are read as a Host gives them."""
    assert "127.0.0.2" in allowed_hosts("127.0.0.2") and "basal.localhost" in allowed_hosts("basal.localhost")
    assert allowed_hosts("127.0.0.1", "basal.lan:8000, [::1], B.example") == {"basal.lan", "::1", "b.example",
                                                                             *LOOPBACK_NAMES}
    calls = []
    assert requests(["--host", "127.0.0.2"], calls)({"host": "127.0.0.2:8000"})[0] == 200
    assert requests(["--host", "127.0.0.1", "--allowed-hosts", "basal.lan:8000"], calls)({"host": "basal.lan"})[0] == 200


def test_a_loopback_name_with_its_trailing_dot_is_loopback_and_its_own_host():
    """SF-H-06: localhost. (RFC 6761) was not loopback: --host localhost. listened on 127.0.0.1 without the Host check
    and warned of a network bind, and a request naming localhost.:8000 answered 403. 0.0.0.0 stays a network bind."""
    assert loopback("localhost.") and loopback("api.localhost.") and not loopback("0.0.0.0") and not loopback("::")
    assert allowed_hosts("localhost.") == set(LOOPBACK_NAMES)
    calls = []
    assert requests(["--host", "127.0.0.1"], calls)({"host": "localhost.:8000"})[0] == 200
    assert requests(["--host", "localhost."], calls)({"host": "attacker.example"})[0] == 403
    assert requests(["--host", "127.0.0.1"], calls)({"host": ".:8000"})[0] == 403


@pytest.mark.parametrize("host", ["[::1]evil", "localhost:port", "localhost:", "user@localhost", "[::1"])
def test_a_host_that_is_no_host_and_port_is_refused(host):
    """"[::1]evil" was read as ::1 and "localhost:port" as localhost: a Host is a host and an optional port."""
    calls = []
    assert requests(["--host", "127.0.0.1"], calls)({"host": host})[0] == 403 and calls == []


def test_a_request_with_two_hosts_or_two_origins_is_refused():
    """The check read the last of two Host (or Origin) headers, the app the first: the request is refused (no
    browser sends either twice)."""
    a = parser().parse_args(["--mode", "eager", "--host", "127.0.0.1"])
    srv = AppServer(Engine())
    app = served_app(srv, a)

    async def go(headers):
        sent, body = [], [{"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}]

        async def receive():
            if body:
                return body.pop()
            await asyncio.get_running_loop().create_future()  # (the client stays connected)

        async def send(m):
            sent.append(m)
        scope = {"type": "http", "method": "POST", "path": "/v1/systemone", "raw_path": b"/v1/systemone",
                 "query_string": b"", "headers": headers, "http_version": "1.1", "scheme": "http",
                 "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 1), "root_path": ""}
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            await asyncio.wait_for(app(scope, receive, send), 10)
        finally:
            worker.cancel()
        return next(m["status"] for m in sent if m["type"] == "http.response.start")
    for headers in ([(b"host", b"attacker.example"), (b"host", b"127.0.0.1:8000")],
                    [(b"host", b"127.0.0.1:8000"), (b"origin", b"http://attacker.example"),
                     (b"origin", b"http://127.0.0.1:8000")]):
        assert asyncio.run(go([*headers, (b"content-type", b"application/json")])) == 403


def test_a_page_of_an_allowed_hosts_name_on_another_port_or_scheme_is_another_site():
    """--allowed-hosts basal.lan: a page of basal.lan on any port or scheme passed by its name alone (a sibling
    service's page could make the server act). Only the server's own site passes now: its port and scheme, on any of
    the names the Host check takes; a page of this machine on another port is another site too (SF-H-01.1)."""
    calls = []
    post = requests(["--host", "127.0.0.1", "--allowed-hosts", "basal.lan"], calls)
    assert post({"host": "basal.lan:8000", "origin": "http://basal.lan:8000"})[0] == 200
    assert post({"host": "basal.lan", "origin": "https://basal.lan"})[0] == 200
    assert post({"host": "basal.lan:8000", "origin": "http://basal.lan:9000"})[0] == 403
    assert post({"host": "basal.lan:8000", "origin": "http://localhost:3000"})[0] == 403
    assert post({"host": "basal.lan:8000", "origin": "http://localhost:8000"})[0] == 200  # (its port, another name)
    assert post({"host": "127.0.0.1:8000", "origin": "http://basal.lan:8000"})[0] == 200


def test_a_page_of_this_machine_on_another_port_passes_only_through_cors_origins():
    """SF-H-01.1: a loopback server without keys took a page of any local port for its own (a dev server's page on
    localhost:3000, or any other local web app, could make it act). Now the Origin passes when it is the server's own
    site (scheme, host and port, on any of the names the Host check takes) or when --cors-origins lists it, as
    SERVING.md says; the router checks the same way."""
    calls = []
    post = requests(["--host", "127.0.0.1"], calls)
    assert [post({"origin": o})[0] for o in ("http://localhost:3000", "http://127.0.0.1:8888", "http://[::1]:5173",
                                              "http://localhost.:3000")] == [403] * 4
    assert [post({"origin": o})[0] for o in ("http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000",
                                              "http://localhost.:8000")] == [200] * 4
    listed = requests(["--host", "127.0.0.1", "--cors-origins", "http://localhost:3000"], calls)
    assert listed({"origin": "http://localhost:3000"})[0] == 200 and listed({"origin": "http://localhost:3001"})[0] == 403
    assert len(calls) == 5

    def handler(req):
        return httpx.Response(200, json={"status": "ok"} if req.url.path == "/health" else {"answers": {}})
    rt = R.Router(["http://main"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=0.05, hosts=allowed_hosts("127.0.0.1")), base_url="http://127.0.0.1:8100") as c:
        asyncio.run(rt.poll())
        assert c.post("/v1/systemone", json=BODY, headers={"origin": "http://localhost:3000"}).status_code == 403
        assert c.post("/v1/systemone", json=BODY, headers={"origin": "http://localhost:8100"}).status_code == 200


def test_the_router_takes_cors_origins_as_basal_serve_does(tmp_path, monkeypatch):
    """SF-M-05.5: basal-router had no --cors-origins, so once the Origin check matched the port (SF-H-01.1) a browser
    page on another port could not call it at all. It takes the option as basal-serve does (auth's CORS and Origin
    check): a listed origin passes, its preflight is answered and its answers carry Access-Control-Allow-Origin; an
    origin not listed is still refused; with --api-keys the preflight needs no key and the request still does."""
    import hashlib
    import uvicorn
    monkeypatch.setattr(R.signal, "signal", lambda *a, **k: None)  # (main's handlers stay out of the test process)
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"keys": [{"name": "app", "sha256": hashlib.sha256(b"sk-app").hexdigest()}]}))

    def router_app(*more):
        seen = {}
        monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app))
        R.main(["--replicas", "http://127.0.0.1:1", "--host", "127.0.0.1", *more])
        return seen["app"]
    page, other = "http://localhost:3000", "http://localhost:3001"
    pre = {"origin": page, "access-control-request-method": "POST",
           "access-control-request-headers": "authorization,content-type"}

    async def go(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
            return (await c.options("/v1/systemone", headers=pre), await c.post("/v1/systemone", json=BODY, headers={
                "origin": page}), await c.post("/v1/systemone", json=BODY, headers={"origin": other}))
    for more, status in (((), 503), (("--api-keys", str(keys)), 401)):  # (no replica is up: 503; no key: 401)
        preflight, listed, unlisted = asyncio.run(go(router_app("--cors-origins", page, *more)))
        assert preflight.status_code == 200 and preflight.headers["access-control-allow-origin"] == page
        assert listed.status_code == status and listed.headers["access-control-allow-origin"] == page
        assert unlisted.status_code == 403 and "access-control-allow-origin" not in unlisted.headers
    preflight, listed, _ = asyncio.run(go(router_app()))
    assert listed.status_code == 403 and "access-control-allow-origin" not in preflight.headers


def test_a_plain_http_page_of_the_host_is_not_the_site_of_a_server_on_https():
    """SF-H-01.2: _same_origin took the Origin's scheme's default port for both sides, so a server on https took a page
    of http://its-host (port 80, plain http that anyone on the network can change) for its own. A request on https
    now needs an https page (never plain http even on the same port); an http request (a proxy that ends TLS) is read
    as before."""
    from basal.auth import _same_origin
    assert not _same_origin("http://basal.example", "basal.example", "https")
    assert _same_origin("https://basal.example", "basal.example", "https")
    assert not _same_origin("http://basal.example:8443", "basal.example:8443", "https")
    assert _same_origin("https://basal.example:8443", "basal.example:8443", "https")
    assert _same_origin("https://basal.example", "basal.example", "http")  # (behind a proxy that ends TLS)
    assert _same_origin("http://basal.example", "basal.example", "http")
    assert not _same_origin("ws://basal.example", "basal.example", "http")
    calls = []
    a = parser().parse_args(["--mode", "eager", "--host", "0.0.0.0"])
    eng = Engine()
    real = eng.run_shared
    eng.run_shared = lambda groups, policy=None: calls.append(1) or real(groups, policy)
    srv = AppServer(eng)
    app = served_app(srv, a)

    async def go(origin):
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://basal.example") as c:
                return (await c.post("/v1/systemone", json=BODY, headers={"origin": origin})).status_code
        finally:
            worker.cancel()
    assert [asyncio.run(go(o)) for o in ("http://basal.example", "https://basal.example")] == [403, 200]
    assert len(calls) == 1


# -- the default --host: 127.0.0.1 (3.0.5; it was 0.0.0.0, every interface) -------------------------------------------
def serve_main(monkeypatch, argv):
    """basal-serve's main() with these arguments, the engine stubbed and uvicorn left out -> (the app it would serve,
    uvicorn's keyword arguments, the server)."""
    import gc
    import sys
    import types

    import uvicorn

    from basal import server as S
    srv = AppServer(Engine())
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


def post(app, srv, headers):
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
                return (await c.post("/v1/systemone", json=BODY, headers=headers)).status_code
        finally:
            worker.cancel()
    return asyncio.run(go())


def test_basal_serve_listens_on_this_machine_only_by_default(monkeypatch, capsys):
    """Without --host, basal-serve listens on 127.0.0.1: no network-bind warning, and as a loopback bind without keys
    it answers only requests naming a loopback host (a DNS-rebound page's request is refused)."""
    assert parser().parse_args([]).host == "127.0.0.1"
    app, kw, srv = serve_main(monkeypatch, [])
    out, err = capsys.readouterr()
    assert kw["host"] == "127.0.0.1" and kw["port"] == 8000
    assert "warning" not in err and "requests must name" in out
    assert post(app, srv, {"host": "attacker.example:8000", "origin": "http://attacker.example:8000"}) == 403
    assert post(app, srv, {"host": "localhost:8000"}) == 200


@pytest.mark.parametrize("keys", [False, True])
def test_an_explicit_host_0_0_0_0_still_listens_on_every_interface_and_warns_without_keys(monkeypatch, capsys, tmp_path,
                                                                                         keys):
    argv = ["--host", "0.0.0.0"]
    if keys:
        (tmp_path / "keys.json").write_text(json.dumps({"keys": []}), encoding="utf-8")
        argv += ["--api-keys", str(tmp_path / "keys.json")]
    app, kw, srv = serve_main(monkeypatch, argv)
    err = capsys.readouterr().err
    assert kw["host"] == "0.0.0.0"
    assert ("warning: --host 0.0.0.0 without --api-keys: anyone who can reach port 8000 can use this server"
            in err) == (not keys)
    if not keys:  # (a network bind: reached by its LAN name or address, so no Host check)
        assert post(app, srv, {"host": "192.168.1.20:8000"}) == 200
