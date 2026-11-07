"""basal-router's admission: --max-requests decision requests in flight at the router (one beyond them answers 503
OVERLOADED with Retry-After before its body is read, as basal-serve does), --max-requests-per-key for one API key
(another key still gets in), and --api-keys of its own (401 before the request is read; the key still goes on to the
replicas). A request admitted keeps its place to its answer, whatever ends it."""
import asyncio
import hashlib
import json

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R
from basal.auth import ApiKeys

A, B = "http://a", "http://b"
BODY = {"state": "s", "questions": {"q": {"type": "choice", "criteria": ["x", "y"]}}}
USER, OTHER, ADMIN = "bsl_user-secret", "bsl_other-secret", "bsl_admin-secret"
SCOPE = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
         "path": "/v1/systemone", "raw_path": b"/v1/systemone", "query_string": b"", "root_path": "",
         "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json")], "client": ("127.0.0.1", 1),
         "server": ("127.0.0.1", 8000)}  # a raw ASGI POST, for what the router reads of it


def keyfile(tmp_path):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [
        {"name": "user", "sha256": hashlib.sha256(USER.encode()).hexdigest(), "admin": False},
        {"name": "other", "sha256": hashlib.sha256(OTHER.encode()).hexdigest(), "admin": False},
        {"name": "admin", "sha256": hashlib.sha256(ADMIN.encode()).hexdigest(), "admin": True}]}))
    return ApiKeys(path)


def replica(seen, gate=None):
    """A replica that records what it got (path, the key headers) and, with gate (an asyncio.Event), answers only once
    it is set."""
    async def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append((req.url.path, req.headers.get("authorization"), req.headers.get("x-api-key")))
        if gate is not None:
            await gate.wait()
        if req.url.path == "/v1/decisions":
            return httpx.Response(200, json={"output": []})
        qs = json.loads(req.content)["questions"]
        return httpx.Response(200, json={"answers": {q: {"type": "choice", "choice": "x",
                                                         "probabilities": {"x": 0.9, "y": 0.1}} for q in qs}})
    return httpx.MockTransport(handler)


async def until(cond, timeout=5.0):
    for _ in range(int(timeout / 0.005)):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timed out")


async def with_client(rt, fn, keys=None):
    app = R.app(rt, poll_s=60, keys=keys)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as c:
        await rt.poll()
        return await fn(c)


def test_a_request_beyond_max_requests_answers_503_overloaded_and_one_admitted_later_is_served():
    seen, gate = [], asyncio.Event()
    rt = R.Router([A], transport=replica(seen, gate), max_requests=2)

    async def go(c):
        held = [asyncio.ensure_future(c.post("/v1/systemone", json=BODY)) for _ in range(2)]
        await until(lambda: len(seen) == 2)
        over = await c.post("/v1/systemone", json=BODY)
        decisions = await c.post("/v1/decisions", json={"input": "s", "questions": []})
        gate.set()
        done = await asyncio.gather(*held)
        after = await c.post("/v1/basal", json=BODY)
        return over, decisions, done, after
    over, decisions, done, after = asyncio.run(with_client(rt, go))
    assert over.status_code == 503 and over.headers["retry-after"] == "1"
    assert over.json()["code"] == "OVERLOADED" and "--max-requests 2" in over.json()["error"]
    assert decisions.status_code == 503 and decisions.headers["retry-after"] == "1"  # OpenAI's error object there
    assert decisions.json()["error"]["type"] == "server_error" and "--max-requests 2" in decisions.json()["error"]["message"]
    assert [r.status_code for r in done] == [200, 200] and after.status_code == 200
    assert len(seen) == 3 and rt.in_flight == 0  # the refused requests never reached a replica
    m = rt.metrics()
    assert 'basal_router_overloaded_total{limit="max_requests"} 2' in m and "basal_router_requests_in_flight 0" in m


def test_a_refused_request_is_refused_before_its_body_is_read():
    """The 503 comes before the router reads anything of the request (a large upload costs it nothing)."""
    rt = R.Router([A], transport=replica([]), max_requests=1)
    rt.in_flight = 1  # (the one place taken)
    app = R.app(rt, poll_s=60)
    reads, sent = [], []

    async def receive():
        reads.append(1)
        return {"type": "http.request", "body": json.dumps(BODY).encode(), "more_body": False}

    async def send(message):
        sent.append(message)
    asyncio.run(app(SCOPE, receive, send))
    assert sent[0]["status"] == 503 and reads == []


def test_a_request_that_ends_in_an_error_gives_its_place_back():
    """A replica that is down (502), a body over --max-body-mb sent without a length (413), a client that leaves while
    sending: each frees its place."""
    def down(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        raise httpx.ConnectError("refused")
    rt = R.Router([A], transport=httpx.MockTransport(down), max_requests=1)

    async def chunks():
        yield b'{"state": "' + b"x" * 2048

    async def run():
        app = R.app(rt, poll_s=60, max_body=1024)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as c:
            await rt.poll()
            a = await c.post("/v1/systemone", json=BODY)
            await rt.poll()
            return a, await c.post("/v1/systemone", content=chunks())
    a, b = asyncio.run(run())
    assert a.status_code == 502 and b.status_code == 413 and rt.in_flight == 0

    app = R.app(rt, poll_s=60)
    messages = iter([{"type": "http.request", "body": b'{"st', "more_body": True}, {"type": "http.disconnect"}])

    async def receive():
        return next(messages)

    async def send(_):
        pass
    asyncio.run(app(SCOPE, receive, send))
    assert rt.in_flight == 0 and rt.by_key == {}


def test_one_key_cannot_take_every_place(tmp_path):
    """--max-requests-per-key 1: a key's second request answers 503 while its first is in flight; another key's
    request is still admitted, and every place is given back."""
    seen, gate = [], asyncio.Event()
    rt = R.Router([A], transport=replica(seen, gate), max_requests=8, max_per_key=1)

    async def go(c):
        first = asyncio.ensure_future(c.post("/v1/systemone", json=BODY, headers={"Authorization": f"Bearer {USER}"}))
        await until(lambda: len(seen) == 1)
        again = await c.post("/v1/systemone", json=BODY, headers={"X-API-Key": USER})
        other = asyncio.ensure_future(c.post("/v1/systemone", json=BODY, headers={"X-API-Key": OTHER}))
        await until(lambda: len(seen) == 2)
        busy = dict(rt.by_key)
        gate.set()
        return again, await first, await other, busy
    again, first, other, busy = asyncio.run(with_client(rt, go, keyfile(tmp_path)))
    assert again.status_code == 503 and again.headers["retry-after"] == "1" and again.json()["code"] == "OVERLOADED"
    assert "--max-requests-per-key 1" in again.json()["error"]
    assert first.status_code == 200 and other.status_code == 200 and busy == {"user": 1, "other": 1}
    assert rt.in_flight == 0 and rt.by_key == {}
    m = rt.metrics()
    assert 'basal_router_overloaded_total{limit="per_key"} 1' in m
    assert 'basal_router_overloaded_total{limit="max_requests"} 0' in m


def test_the_router_checks_keys_with_api_keys_and_passes_them_on(tmp_path):
    seen = []
    rt = R.Router([A], transport=replica(seen))
    with TestClient(R.app(rt, poll_s=60, keys=keyfile(tmp_path))) as c:
        asyncio.run(rt.poll())
        none = c.post("/v1/systemone", json=BODY)
        wrong = c.post("/v1/systemone", json=BODY, headers={"Authorization": "Bearer wrong"})
        dec = c.post("/v1/decisions", json={"input": "s", "questions": []})
        assert seen == []  # (nothing reached a replica)
        ok = c.post("/v1/systemone", json=BODY, headers={"Authorization": f"Bearer {USER}"})
        health = c.get("/health")
        metrics, metrics_key = c.get("/metrics"), c.get("/metrics", headers={"X-API-Key": USER})
        keys_user, keys_admin = c.get("/v1/keys", headers={"X-API-Key": USER}), c.get("/v1/keys",
                                                                                     headers={"X-API-Key": ADMIN})
    assert none.status_code == wrong.status_code == 401 and none.json()["code"] == "UNAUTHORIZED"
    assert none.headers["www-authenticate"] == "Bearer" and "x-request-id" in none.headers
    assert dec.status_code == 401 and dec.json()["error"]["code"] == "UNAUTHORIZED"
    assert ok.status_code == 200 and seen == [("/v1/systemone", f"Bearer {USER}", None)]  # the key goes on as it came
    assert health.status_code == 200 and metrics.status_code == 401 and metrics_key.status_code == 200
    assert keys_user.status_code == 403 and {k["name"] for k in keys_admin.json()["keys"]} == {"user", "other", "admin"}


def test_without_api_keys_the_router_checks_no_key():
    seen = []
    rt = R.Router([A], transport=replica(seen))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json=BODY, headers={"X-API-Key": "anything"})
        assert r.status_code == 200 and c.get("/metrics").status_code == 200 and c.get("/v1/keys").status_code == 404
    assert seen == [("/v1/systemone", None, "anything")]


def test_the_default_cap_is_basal_serves_per_replica():
    assert R.Router([A]).max_requests == 1024 and R.Router([A, B]).max_requests == 2048
    assert R.Router([A], escalate=["http://big"], below=0.8).max_requests == 1024  # (the main pool's replicas)
    assert R.Router([A], max_requests=5).max_requests == 5 and R.Router([A]).max_per_key is None


@pytest.mark.parametrize("argv,said", [
    (["--replicas", A, "--max-requests-per-key", "2"], "needs --api-keys"),
    (["--replicas", A, "--max-requests", "0"], "not a whole number"),
    (["--replicas", A, "--api-keys", "k.json", "--max-requests-per-key", "-1"], "not a whole number"),
])
def test_options_refused_at_start(argv, said, capsys):
    with pytest.raises(SystemExit) as e:
        R.main(argv)
    assert said in str(e.value) + capsys.readouterr().err


def test_the_router_page_shows_the_admission_options_and_hides_the_key_file():
    from basal.router_ui import shown
    assert shown("max_requests_per_key", 64) == 64 and shown("max_requests", 2048) == 2048
    assert shown("api_keys", "/etc/basal/keys.json") == "(set)"


def test_with_api_keys_the_router_page_needs_a_key_for_its_state(tmp_path):
    from basal.router_ui import RouterUI
    rt = R.Router([A], transport=replica([]))
    with TestClient(R.app(rt, poll_s=60, ui=RouterUI(rt), keys=keyfile(tmp_path))) as c:
        page, state = c.get("/ui"), c.get("/ui/state")
        keyed = c.get("/ui/state", headers={"Authorization": f"Bearer {USER}"})
    assert page.status_code == 200 and "The router asks for a key" in page.text  # (the page asks on a 401)
    assert state.status_code == 401 and keyed.status_code == 200 and keyed.json()["replicas"]
