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
    ({"origin": "http://localhost:3000"}, 200),                              # a local page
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


# -- every bind: a page of another site cannot make the server act (--host 0.0.0.0, the default, included) ----------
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
