"""Acceptance tests for the Origin / Host checks and the loopback proxy rule (review findings H-01, H-06), written from the
reviewer's scenarios: each one fails on the reviewed code and passes once the finding is fixed."""
import asyncio

import httpx
import pytest

from basal.auth import allowed_hosts, host_check, loopback, proxied


async def _ok(scope, receive, send):
    """The app behind the checks: 200 for every request it gets."""
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": b"{}"})


def _status(app, headers, method="POST", scheme="http", path="/v1/systemone"):
    """The status an ASGI app answers to one request with exactly these raw headers (duplicates kept, in order)."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": scheme,
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": [(k.encode("latin1"), v.encode("latin1")) for k, v in headers],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000)}
    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


# -- H-01.1: another local port's page passes the Origin check of a loopback server -----------------------------------
@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:8888"])
def test_sf_h_01_1__page_on_another_local_port_is_refused(origin):
    """A loopback server without keys (hosts checked): a POST from a page on another local port must get 403."""
    app = host_check(_ok, allowed_hosts("127.0.0.1"))
    assert _status(app, [("host", "127.0.0.1:8000"), ("origin", origin)]) == 403


def test_sf_h_01_1__same_origin_page_still_passes():
    """Control for H-01.1: the server's own page (same host and port) still passes."""
    app = host_check(_ok, allowed_hosts("127.0.0.1"))
    assert _status(app, [("host", "127.0.0.1:8000"), ("origin", "http://127.0.0.1:8000")]) == 200


# -- H-01.2: an http:// page passes the Origin check of a server reached over https ----------------------------------
def test_sf_h_01_2__http_origin_refused_on_https_server():
    """A server behind HTTPS (scheme https, Host basal.example.com): a POST from http://basal.example.com must get 403."""
    app = host_check(_ok, allowed_hosts("0.0.0.0"))
    assert _status(app, [("host", "basal.example.com"), ("origin", "http://basal.example.com")], scheme="https") == 403


def test_sf_h_01_2__ws_origin_on_explicit_port_refused():
    """An Origin whose scheme is not http/https (ws://host:8000 for Host host:8000) must not count as same-origin."""
    app = host_check(_ok, allowed_hosts("0.0.0.0"))
    assert _status(app, [("host", "basal.example.com:8000"), ("origin", "ws://basal.example.com:8000")]) == 403


def test_sf_h_01_2__https_page_of_https_server_passes():
    """Control for H-01.2: the https server's own https page passes."""
    app = host_check(_ok, allowed_hosts("0.0.0.0"))
    assert _status(app, [("host", "basal.example.com"), ("origin", "https://basal.example.com")], scheme="https") == 200


# -- H-01.3: malformed Host values and duplicated Host / Origin headers ------------------------------------------------
@pytest.mark.parametrize("host", ["[::1]evil", "localhost:badport"])
def test_sf_h_01_3__malformed_host_is_refused(host):
    """A loopback server must refuse a malformed Host ("[::1]evil", "localhost:badport") instead of reading it as loopback."""
    app = host_check(_ok, allowed_hosts("127.0.0.1"))
    assert _status(app, [("host", host)]) in (400, 403)


def test_sf_h_01_3__duplicate_host_header_is_refused():
    """Two Host headers (another site's first, a loopback one last): the check must not pass what the app reads first."""
    app = host_check(_ok, allowed_hosts("127.0.0.1"))
    assert _status(app, [("host", "attacker.example"), ("host", "127.0.0.1:8000")]) in (400, 403)


def test_sf_h_01_3__duplicate_origin_header_is_refused():
    """Two Origin headers (another site's first, the server's own last): the request must be refused."""
    app = host_check(_ok, allowed_hosts("0.0.0.0"))
    headers = [("host", "basal.example.com"), ("origin", "http://attacker.example"),
               ("origin", "http://basal.example.com")]
    assert _status(app, headers) in (400, 403)


# -- H-01.4: a server refuses its own bind address / an --allowed-hosts entry with a port or brackets ---------------
@pytest.mark.parametrize("bind,host", [("127.0.0.2", "127.0.0.2:8000"), ("basal.localhost", "basal.localhost:8000")])
def test_sf_h_01_4__server_answers_its_own_loopback_bind(bind, host):
    """--host 127.0.0.2 (or a *.localhost name): a request naming the server's own bind address must not get 403."""
    app = host_check(_ok, allowed_hosts(bind))
    assert _status(app, [("host", host)]) == 200


def test_sf_h_01_4__served_app_on_127_0_0_2_answers_itself():
    """basal-serve --host 127.0.0.2: a request to its own address must be answered (not 403 for every request)."""
    from basal.server import parser, served_app
    from tests.test_http_status import BODY, AppServer, Engine
    srv = AppServer(Engine())
    app = served_app(srv, parser().parse_args(["--mode", "eager", "--host", "127.0.0.2"]))

    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.2:8000") as c:
                return (await c.post("/v1/systemone", json=BODY)).status_code
        finally:
            worker.cancel()
    assert asyncio.run(go()) == 200


@pytest.mark.parametrize("allowed,host", [("example.com:8000", "example.com:8000"),
                                          ("[2001:db8::1]", "[2001:db8::1]:8000")])
def test_sf_h_01_4__allowed_hosts_entry_with_port_or_brackets_matches(allowed, host):
    """--allowed-hosts example.com:8000 (or a bracketed IPv6 address) must let a request naming that host through."""
    app = host_check(_ok, allowed_hosts("127.0.0.1", allowed))
    assert _status(app, [("host", host)]) == 200


# -- H-06: a trailing-dot localhost. is loopback, never sent through HTTP_PROXY ----------------------------------------
@pytest.mark.parametrize("name", ["localhost.", "api.localhost."])
def test_sf_h_06__trailing_dot_localhost_is_not_proxied(name):
    """RFC 6761: localhost. and *.localhost. reach this machine; basal's proxied() must not send them to HTTP_PROXY."""
    assert not proxied(f"http://{name}:8000")


@pytest.mark.parametrize("name", ["localhost.", "api.localhost."])
def test_sf_h_06__trailing_dot_localhost_is_loopback(name):
    """RFC 6761: localhost. and *.localhost. are loopback; basal's loopback() must say so."""
    assert loopback(name)


def _uses_proxy(client, url):
    transport = client._transport_for_url(httpx.URL(url))
    return "proxy" in type(getattr(transport, "_pool", transport)).__name__.lower()


def test_sf_h_06__sdk_does_not_proxy_trailing_dot_localhost(monkeypatch):
    """With HTTP_PROXY set, basal_sdk.Basal("http://localhost.:8000") must reach the server directly, not via the proxy."""
    from basal_sdk import Basal
    for v in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("http_proxy", "http://proxy.example:3128")
    remote, plain, dotted = Basal("http://basal.example.com:8000"), Basal("http://localhost:8000"), \
        Basal("http://localhost.:8000")
    try:
        assert _uses_proxy(remote.http, "http://basal.example.com:8000/v1/models")  # (the check sees a proxy)
        assert not _uses_proxy(plain.http, "http://localhost:8000/v1/models")
        assert not _uses_proxy(dotted.http, "http://localhost.:8000/v1/models")
    finally:
        for b in (remote, plain, dotted):
            b.close()
