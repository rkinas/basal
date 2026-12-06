"""A connection that sends its headers and never its body (or sends it slower than the deadline) held one of the
--max-requests places for as long as it stayed open, and GET /health kept answering ok: a client opening that many
such connections had every other request answered 503. Now the body must arrive within --body-timeout (60 s): past
it the request answers 408 and gives its place back, and /health counts the requests whose body is being read.
basal-serve and basal-router over real sockets (uvicorn), each at --max-requests 1."""
import asyncio
import socket
import time

import httpx

from basal import request as Q
from basal import router as R
from basal import server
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


def test_a_body_that_never_comes_gives_basal_serves_place_back():
    srv = AppServer(Engine())
    srv.max_requests, srv.body_timeout = 1, 0.5  # (--body-timeout 0.5)
    with Uvicorn(server.http_app(srv, "fast")) as u:
        s = hung(u.url)
        time.sleep(0.2)
        assert httpx.get(u.url + "/health").json()["reading"] == 1  # (seen by a router or a load balancer)
        assert "basal_requests_reading 1" in httpx.get(u.url + "/metrics").text
        busy = httpx.post(u.url + "/v1/systemone", json=BODY)
        assert busy.status_code == 503 and busy.json()["code"] == "OVERLOADED"
        assert answer(s).startswith(b"HTTP/1.1 408")
        assert httpx.get(u.url + "/health").json()["reading"] == 0
        srv.overloaded()  # (its place is free again: no Overloaded)


def test_a_body_that_never_comes_gives_the_routers_place_back():
    rt = R.Router(NAMES, transport=fleet(set(NAMES), {}), max_requests=1)
    with Uvicorn(R.app(rt, poll_s=3600, body_timeout=0.5)) as u:
        asyncio.run(rt.poll())
        s = hung(u.url)
        time.sleep(0.2)
        busy = httpx.post(u.url + "/v1/systemone", json={"state": "x", "questions": {}})
        assert busy.status_code == 503  # (its one place is held by the hung upload)
        assert answer(s).startswith(b"HTTP/1.1 408")
        ok = httpx.post(u.url + "/v1/systemone", json={"state": "x", "questions": {}})
        assert ok.status_code == 200, ok.text


def test_body_timeout_is_an_option_of_basal_serve_and_basal_router(monkeypatch):
    """The deadline was a constant (60 s): --body-timeout S sets it, on both, and refuses a value that is not a number
    of seconds above 0. The router's app, as main builds it, answers a hung upload 408 within its S."""
    import pytest
    import uvicorn
    assert server.parse_cli(["--body-timeout", "2.5"]).body_timeout == 2.5
    assert server.parse_cli([]).body_timeout == Q.BODY_TIMEOUT_S == 60
    for bad in ("0", "-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            server.parse_cli(["--body-timeout", bad])
        with pytest.raises(SystemExit, match="--body-timeout"):
            R.main(["--replicas", "http://127.0.0.1:1", "--body-timeout", bad])
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app))
    monkeypatch.setattr(R.signal, "signal", lambda *a, **k: None)  # (main's handlers stay out of the test process)
    R.main(["--replicas", "http://127.0.0.1:1", "--host", "127.0.0.1", "--body-timeout", "0.5"])
    with Uvicorn(seen["app"]) as u:
        t0 = time.monotonic()
        assert answer(hung(u.url)).startswith(b"HTTP/1.1 408")
        assert time.monotonic() - t0 < 4
