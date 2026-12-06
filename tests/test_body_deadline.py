"""A connection that sends its headers and never its body (or sends it slower than the deadline) held one of the
--max-requests places for as long as it stayed open, and GET /health kept answering ok: a client opening that many
such connections had every other request answered 503. Now the body must arrive within request.BODY_TIMEOUT_S: past
it the request answers 408 and gives its place back, and /health counts the requests whose body is being read.
basal-serve and basal-router over real sockets (uvicorn), each at --max-requests 1."""
import asyncio
import socket
import time

import httpx

from basal import request as Q
from basal import router as R
from basal import server
from basal.request import limit_body
from tests.test_disconnect import Uvicorn
from tests.test_http_status import BODY, AppServer, Engine
from tests.test_router_ui import NAMES, fleet


def hung(url, path="/v1/systemone"):
    """A connection that sends a POST's headers (Content-Length 100) and no body -> the socket."""
    host, port = url.removeprefix("http://").split(":")
    s = socket.create_connection((host, int(port)))
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
              "Content-Length: 100\r\n\r\n".encode())
    return s


def answer(s, seconds=5):
    """The status line the hung connection gets (b"" if none)."""
    s.settimeout(seconds)
    try:
        return s.recv(4096).split(b"\r\n", 1)[0]
    except OSError:
        return b""
    finally:
        s.close()


def test_a_body_that_never_comes_gives_basal_serves_place_back(monkeypatch):
    monkeypatch.setattr(Q, "BODY_TIMEOUT_S", 0.5, raising=False)
    srv = AppServer(Engine())
    srv.max_requests = 1
    with Uvicorn(limit_body(server.http_app(srv, "fast"), Q.MAX_BODY_BYTES)) as u:
        s = hung(u.url)
        time.sleep(0.2)
        assert httpx.get(u.url + "/health").json()["reading"] == 1  # (seen by a router or a load balancer)
        assert "basal_requests_reading 1" in httpx.get(u.url + "/metrics").text
        busy = httpx.post(u.url + "/v1/systemone", json=BODY)
        assert busy.status_code == 503 and busy.json()["code"] == "OVERLOADED"
        assert answer(s).startswith(b"HTTP/1.1 408")
        assert httpx.get(u.url + "/health").json()["reading"] == 0
        srv.overloaded()  # (its place is free again: no Overloaded)


def test_a_body_that_never_comes_gives_the_routers_place_back(monkeypatch):
    monkeypatch.setattr(Q, "BODY_TIMEOUT_S", 0.5, raising=False)
    rt = R.Router(NAMES, transport=fleet(set(NAMES), {}), max_requests=1)
    with Uvicorn(R.app(rt, poll_s=3600)) as u:
        asyncio.run(rt.poll())
        s = hung(u.url)
        time.sleep(0.2)
        busy = httpx.post(u.url + "/v1/systemone", json={"state": "x", "questions": {}})
        assert busy.status_code == 503  # (its one place is held by the hung upload)
        assert answer(s).startswith(b"HTTP/1.1 408")
        ok = httpx.post(u.url + "/v1/systemone", json={"state": "x", "questions": {}})
        assert ok.status_code == 200, ok.text
