"""basal-router readiness: /health is 200 only while the pool of ordinary requests (--replicas / --gpus) has a ready
replica, and /v1/models describes that pool's model; the readiness of every pool is in the /health body."""
import asyncio

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R

MAIN, ESC, BLEND = "http://main", "http://esc", "http://blend"


def transport(ready):
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200 if base in ready else 503, json={"status": "ok"})
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"name": base}]})
        return httpx.Response(200, json={"answers": {}, "model": base})
    return httpx.MockTransport(handler)


def _get(rt):
    with TestClient(R.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        return c.get("/health"), c.get("/v1/models"), c.post("/v1/systemone", json={"state": "s", "questions": {}})


def test_only_an_escalation_replica_ready_is_not_ready():
    rt = R.Router([MAIN], transport=transport({ESC}), escalate=[ESC], below=0.8)
    h, m, r = _get(rt)
    assert r.status_code == 503                                          # an ordinary request cannot be served
    assert h.status_code == 503 and h.json()["status"] == "starting"
    assert h.json()["pools"] == {"main": 0, "level:2": 1}
    assert m.status_code == 503                                          # not the escalation model's metadata


def test_only_a_blend_replica_ready_is_not_ready():
    rt = R.Router([MAIN], transport=transport({BLEND}), blend=[([BLEND], 1.0)])
    h, m, _ = _get(rt)
    assert h.status_code == 503 and m.status_code == 503


def test_main_pool_ready_is_ready_and_models_comes_from_it():
    rt = R.Router([MAIN], transport=transport({MAIN, ESC}), escalate=[ESC], below=0.8)
    h, m, _ = _get(rt)
    assert h.status_code == 200 and h.json()["pools"] == {"main": 1, "level:2": 1} and h.json()["ready"] == 2
    assert m.json() == {"models": [{"name": MAIN}]}                     # ("http://esc" sorts first)


def test_escalation_down_keeps_the_router_ready():
    rt = R.Router([MAIN], transport=transport({MAIN}), escalate=[ESC], below=0.8)
    h, _, _ = _get(rt)
    assert h.status_code == 200 and h.json()["pools"] == {"main": 1, "level:2": 0}


@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError])
def test_a_connection_the_replica_closed_at_its_keep_alive_is_tried_once_more(error):
    """httpx and uvicorn both keep an idle connection 5 s: a request can take one the replica is closing. That one
    error answered 502 and took the replica out of rotation until its next poll (with one replica: 503 meanwhile)."""
    calls = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        calls.append(req.url.path)
        if len(calls) == 1:
            raise error("Server disconnected without sending a response.", request=req)
        return httpx.Response(200, json={"answers": {}})
    rt = R.Router(["http://r0"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "s", "questions": {}})
    assert r.status_code == 200 and calls == ["/v1/systemone"] * 2
    assert rt.ready == {"http://r0"} and rt.failed["http://r0"] == 0


def test_models_asks_the_next_ready_replica_after_a_5xx():
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.host == "r0":  # (ready at its last poll, stalled now)
            return httpx.Response(503, json={"error": "stalled"})
        return httpx.Response(200, json={"models": [{"name": "m"}]})
    rt = R.Router(["http://r0", "http://r1"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        ok = c.get("/v1/models")
        rt.ready.discard("http://r1")
        down = c.get("/v1/models")
    assert ok.status_code == 200 and ok.json() == {"models": [{"name": "m"}]}
    assert down.status_code == 503 and down.json() == {"error": "stalled"}  # (none answers: the last 5xx)


def test_a_replica_given_with_a_trailing_slash_becomes_ready():
    """--replicas http://host:8000/ was asked for its health at "//health" (404), and was never ready."""
    asked = []

    def handler(req):
        asked.append(req.url.path)
        return httpx.Response(200 if req.url.path == "/health" else 404, json={"status": "ok"})
    rt = R.Router(["http://r0:8000/"], transport=httpx.MockTransport(handler), escalate=["http://big/"], below=0.5,
                  routes={"cyrillic": ["http://ru/"]})
    asyncio.run(rt.poll())
    assert rt.ready == {"http://r0:8000", "http://big", "http://ru"} and set(asked) == {"/health"}


def test_replica_credentials_stay_out_of_metrics_and_error_bodies():
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        raise httpx.ReadTimeout("", request=req)
    url = "http://user:s3cret@r0:8000"
    rt = R.Router([url], transport=httpx.MockTransport(handler), timeout=1.0)
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "s", "questions": {"q": {}}})
        metrics = c.get("/metrics").text
    assert r.status_code == 504 and "s3cret" not in r.text and "user" not in r.text and "http://r0:8000" in r.text
    assert "s3cret" not in metrics and 'replica="http://r0:8000"' in metrics
