"""HTTP_PROXY / ALL_PROXY and the client's own http client: a server on this machine (the default url,
http://127.0.0.1:8000) is reached directly, never through the proxy, which would see the documents and the key (and
one that cannot reach 127.0.0.1 failed every call); a server on another host still goes through it, and an http client
of the caller's is used as it is. Real sockets: a stub server and a stub proxy on 127.0.0.1."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from basal_sdk.client import AsyncBasal, Basal, ServerError


def stub(answer):
    """A threaded HTTP server on 127.0.0.1 answering answer(path) -> (status, JSON) -> (server, URL, the paths asked)."""
    log = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            log.append(self.path)
            status, out = answer(self.path)
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", log


@pytest.fixture
def servers(monkeypatch):
    """(the server's URL, its log, the proxy's log); the proxy, set in HTTP_PROXY / ALL_PROXY, answers only for
    another host (it gets the absolute URL)."""
    ss, surl, slog = stub(lambda path: (200, {"status": "ok"}))
    ps, purl, plog = stub(lambda path: (200, {"status": "proxied"}) if path.startswith("http://basal.example")
                          else (502, {"error": "the proxy cannot reach " + path}))
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(k, purl)
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    yield surl, slog, plog
    ss.shutdown()
    ps.shutdown()
    ss.server_close()
    ps.server_close()


def test_a_server_on_this_machine_is_reached_directly(servers):
    surl, slog, plog = servers
    with Basal(surl) as c:
        assert c.health() == {"status": "ok"}

    async def go():
        async with AsyncBasal(surl) as c:
            return await c.health()
    assert asyncio.run(go()) == {"status": "ok"}
    assert slog == ["/health", "/health"] and plog == []


def test_a_server_on_another_host_still_goes_through_the_proxy(servers):
    surl, slog, plog = servers
    with Basal("http://basal.example:8000") as c:
        assert c.health() == {"status": "proxied"}
    assert plog == ["http://basal.example:8000/health"]


def test_an_http_client_of_the_callers_is_used_as_it_is(servers):
    """Its own proxy settings stay its own: this one reads the environment (httpx's default), so it asks the proxy."""
    surl, slog, plog = servers
    with httpx.Client() as http:
        with pytest.raises(ServerError):
            Basal(surl, http=http).health()
    assert plog == [surl + "/health"] and slog == []


@pytest.mark.parametrize("url,proxied", [
    ("http://127.0.0.1:8000", False), ("http://localhost:8000/", False), ("http://[::1]:8000", False),
    ("http://127.0.0.2:8000", False), ("http://basal.localhost", False), ("http://LOCALHOST", False),
    ("http://0.0.0.0:8000", False), ("http://localhost.:8000", False), ("http://127.1:8000", False),
    ("http://[::]:8000", False), ("http://[::ffff:127.0.0.1]:8000", False),
    ("http://10.0.0.5:8000", True), ("https://basal.example", True), ("http://[::1", True), ("http://10.1", True),
])
def test_the_rule_is_basals_own(url, proxied):
    from basal_sdk.client import _proxied
    assert _proxied(url) is proxied
