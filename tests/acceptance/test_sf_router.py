"""Acceptance tests for basal-router (review findings H-05, H-14, M-05.4, M-05.5), written from the reviewer's
scenarios: each one fails on the reviewed code and passes once the finding is fixed."""
import asyncio
import json
import signal

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R
from basal.auth import allowed_hosts

A, B, L2 = "http://a", "http://b", "http://l2"
RULES = {"id": "rules-1", "sha256": "1" * 64, "experimental": True, "rules": {}}
OTHER_RULES = {"id": "rules-2", "sha256": "2" * 64, "experimental": True, "rules": {}}
SELECTS = {"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "Refund?", "decision_rule": "refund"}}}
KEY = {"Authorization": "Bearer bsl_client-key"}

XF_M05_4_READ = pytest.mark.xfail(strict=True, reason="SF-M-05.4: by design: a relayed stream waits as long as "
                                                      "--replica-timeout says, no deadline by default (SERVING.md); "
                                                      "a default gap timeout is for 3.1")


def _base(req):
    return f"{req.url.scheme}://{req.url.host}"


def _keyed_replicas(rules):
    """Replicas that require an API key (401 without one) and report rules[replica] at GET /v1/models."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.headers.get("authorization") != KEY["Authorization"]:
            return httpx.Response(401, json={"error": "missing or invalid API key", "code": "UNAUTHORIZED"},
                                  headers={"www-authenticate": "Bearer"})
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"name": "m", "decision_rules": rules[_base(req)]}]})
        body = json.loads(req.content)
        return httpx.Response(200, json={"model": "m", "usage": {}, "answers": {
            q: {"type": "noul", "probabilities": {"true": 0.3, "false": 0.7}, "confidence": 0.7,
                "decision": {"key": "false", "rule_id": "refund"}} for q in body["questions"]}})
    return httpx.MockTransport(handler)


def _posts(rt, calls, app_kw=None):
    with TestClient(R.app(rt, poll_s=60, **(app_kw or {}))) as c:
        asyncio.run(rt.poll())
        return [c.post("/v1/systemone", json=body, headers=headers) for body, headers in calls]


# -- H-05.1: without --api-keys, an unauthenticated caller gets the router's 422 instead of the replica's 401 ---------
def test_sf_h_05_1__unauthenticated_rule_request_through_a_cascade_gets_401():
    """--escalate in front of replicas with --api-keys: a decision_rule request without a key must get 401, not the
    router's 422 unsupported_routing (which answered before any key was checked)."""
    rt = R.Router([A], transport=_keyed_replicas({A: RULES, L2: RULES}), escalate=[L2], below=0.9)
    [r] = _posts(rt, [(SELECTS, {})])
    assert r.status_code == 401


def test_sf_h_05_1__cached_rules_do_not_answer_an_unauthenticated_caller():
    """Replicas with different rules: after a keyed request read (and cached) them, a request without a key must get
    401, not 422 rules_mismatch from the cache."""
    rt = R.Router([A, B], transport=_keyed_replicas({A: RULES, B: OTHER_RULES}))
    keyed, anonymous = _posts(rt, [(SELECTS, KEY), (SELECTS, {})])
    assert keyed.status_code == 422 and anonymous.status_code == 401


# -- H-05.2: --route pools are checked together for the same rules -----------------------------------------------------
def test_sf_h_05_2__each_route_pool_is_checked_on_its_own_rules():
    """--route cyrillic=B beside the main pool A, each with its own rules file: a Latin request that selects a rule goes
    to A, whose pool is consistent, and must not get 422 rules_mismatch."""
    rt = R.Router([A], transport=_keyed_replicas({A: RULES, B: OTHER_RULES}), routes={"cyrillic": [B]})
    [r] = _posts(rt, [(SELECTS, KEY)])
    assert r.status_code == 200, r.text


# -- H-14: the cascade and the fallback are done and counted for a question ask_if then skips --------------------------
def _choice(name, keys, p):
    return {"type": "choice", "choice": keys[0] if p >= 0.5 else keys[1],
            "probabilities": {keys[0]: p, keys[1]: round(1 - p, 6)}, "confidence": max(p, 1 - p), "model": name}


GATED = {"state": "Invoice 1240 PLN.", "questions": {
    "q1": {"type": "choice", "instructions": "Which first?", "criteria": ["a", "b"]},
    "q2": {"type": "choice", "instructions": "Which second?", "criteria": ["x", "y"], "ask_if": {"q1": ["a"]}}}}


def _gated_transport():
    """The first replica answers q1 "a" and q2 "x", both at 0.6; the level-2 replica answers q1 "b" and q2 "x" at 0.95;
    the fallback LLM answers q1 "b" (letter B) and q2 "x" (letter A)."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path.endswith("/chat/completions"):
            letter = "B" if "Which first?" in req.content.decode() else "A"
            return httpx.Response(200, json={"model": "llm", "choices": [
                {"message": {"content": json.dumps({"answer": letter})}}]})
        body = json.loads(req.content)
        first = _base(req) == A
        out = {}
        for q in body["questions"]:
            keys = ["a", "b"] if q == "q1" else ["x", "y"]
            p = 0.6 if first else (0.05 if q == "q1" else 0.95)
            out[q] = _choice("first" if first else "level2", keys, p)
        return httpx.Response(200, json={"model": "first" if first else "level2", "answers": out, "usage": {}})
    return httpx.MockTransport(handler)


def test_sf_h_14__cascade_does_not_list_or_count_a_question_ask_if_skips():
    """--escalate flips q1 so q2 (ask_if q1 = a) is skipped: q2 must not be listed as escalated nor counted in the
    answers / level metrics."""
    rt = R.Router([A], transport=_gated_transport(), escalate=[L2], below=0.9)
    [r] = _posts(rt, [(GATED, {})])
    resp = r.json()
    assert resp["answers"]["q1"]["choice"] == "b" and resp["answers"]["q2"] is None
    assert "q2" not in resp["cascade"]["escalated"]
    assert sum(rt.answered.values()) == 1 and sum(rt.by_level.values()) == 1


def test_sf_h_14__fallback_does_not_list_or_count_a_question_ask_if_skips():
    """--fallback flips q1 so q2 (ask_if q1 = a) is skipped: q2 must not be listed as asked / answered by the fallback
    nor counted in basal_router_fallback_total."""
    fb = {"url": "http://llm/v1", "model": "llm", "below": 0.9, "timeout": 10.0}
    rt = R.Router([A], transport=_gated_transport(), fallback=fb)
    [r] = _posts(rt, [(GATED, {})])
    resp = r.json()
    assert resp["answers"]["q1"]["choice"] == "b" and resp["answers"]["q2"] is None
    assert "q2" not in resp["fallback"]["asked"] and "q2" not in resp["fallback"]["answered"]
    assert sum(rt.fallback_counts.values()) == 1


# -- M-05.4: until_disconnect, the fallback deadline, the relay of a stream, the first poll ----------------------------
def test_sf_m_05_4__cancelled_handler_closes_a_finished_upstream():
    """until_disconnect cancelled from outside after its serve returned an Upstream: the Upstream must be closed (else
    the replica's load stays +1 forever)."""
    from basal.disconnect import until_disconnect

    class Up:
        closed = False

        async def aclose(self):
            Up.closed = True
    up, made = Up(), []

    async def serve():
        made.append(1)
        return up

    class Request:
        async def receive(self):
            await asyncio.get_running_loop().create_future()

    async def go():
        outer = asyncio.ensure_future(until_disconnect(Request(), serve()))
        while not made:
            await asyncio.sleep(0)
        outer.cancel()
        await asyncio.gather(outer, return_exceptions=True)
        return outer.cancelled()
    cancelled = asyncio.run(go())
    assert cancelled and Up.closed


def test_sf_m_05_4__fallback_with_no_time_left_is_a_timeout():
    """A fallback call whose deadline has passed (left <= 0) must count as a timeout and send nothing."""
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"answer": "A"})}}]})
    rt = R.Router([A], transport=httpx.MockTransport(handler),
                  fallback={"url": "http://llm/v1", "model": "m", "below": 0.9, "timeout": 1e-9})
    got = asyncio.run(rt._ask_fallback("Doc", {"type": "choice", "criteria": ["a", "b"]}, [("a", "A"), ("b", "B")]))
    assert got[2] == "timeout" and not calls


class _Stream(httpx.AsyncByteStream):
    """A chat completion's events: one chunk, then the replica's connection drops (or stays silent)."""

    def __init__(self, fail=True):
        self.fail = fail

    async def __aiter__(self):
        yield b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n'
        if self.fail:
            raise httpx.ReadError("connection reset by peer")

    async def aclose(self):
        pass


def _chat_transport(seen, fail=True):
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append(req)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(fail))
    return httpx.MockTransport(handler)


CHAT = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "Hi"}]}


@XF_M05_4_READ
def test_sf_m_05_4__relayed_stream_has_a_read_timeout():
    """Without --replica-timeout, a relayed chat stream must still have a read timeout (a replica that stops sending
    held the client and its place forever)."""
    seen = []
    rt = R.Router([A], transport=_chat_transport(seen, fail=False))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        c.post("/v1/chat/completions", json=CHAT)
    read = seen[0].extensions.get("timeout", {}).get("read")
    assert read is not None and read > 0


def test_sf_m_05_4__stream_that_breaks_midway_is_counted_as_failed():
    """A replica whose chat stream breaks after its first event: the router must count the failed call."""
    seen = []
    rt = R.Router([A], transport=_chat_transport(seen))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        try:
            c.post("/v1/chat/completions", json=CHAT)
        except Exception:  # noqa: BLE001  (the relay ends with the replica's error)
            pass
    assert seen and rt.failed[A] >= 1 and rt.load[A] == 0


def test_sf_m_05_4__router_polls_its_replicas_before_it_serves():
    """--replicas only: the first request right after start-up must find the replicas polled (not 503 "no basal replica
    is ready" while the first poll is still on its way)."""
    async def handler(req):
        if req.url.path == "/health":
            await asyncio.sleep(0.3)
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"model": "m", "answers": {}, "usage": {}})
    rt = R.Router([A], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=60)) as c:
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": {}})
    assert r.status_code == 200


# -- M-05.5: the router's UI page and its flags ----------------------------------------------------------------------
def _ok_transport():
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"model": "m", "answers": {}, "usage": {}, "choices": []})
    return httpx.MockTransport(handler)


def test_sf_m_05_5__router_ui_page_is_behind_the_host_check():
    """basal-router --ui on, loopback: GET /ui naming another host (DNS rebinding) must get 403 like every route."""
    from basal.router_ui import RouterUI
    rt = R.Router([A], transport=_ok_transport())
    app = R.app(rt, poll_s=60, ui=RouterUI(rt), hosts=allowed_hosts("127.0.0.1"))
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        assert c.get("/ui").status_code == 200
        r = c.get("/ui", headers={"host": "attacker.example"})
    assert r.status_code == 403


def test_sf_m_05_5__router_ui_counts_chat_completions():
    """basal-router --ui on: a POST /v1/chat/completions must be among the requests the page records."""
    from basal.router_ui import RouterUI
    rt = R.Router([A], transport=_ok_transport())
    ui = RouterUI(rt)
    with TestClient(R.app(rt, poll_s=60, ui=ui)) as c:
        asyncio.run(rt.poll())
        c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "Hi"}]})
        traffic = c.get("/ui/state").json()["traffic"]
    assert traffic["requests"] >= 1 and traffic["seen"] == traffic["requests"]


class _Started(Exception):
    """uvicorn.run was reached: every check of main passed."""


@pytest.fixture
def router_main(monkeypatch):
    """basal-router's main(argv) up to uvicorn.run (nothing listens, no signal handler stays): the app it serves."""
    import uvicorn
    box = {}

    def run(app, **kw):
        box.update(app=app, **kw)
        raise _Started
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(signal, "signal", lambda *a, **k: None)

    def main(*args):
        try:
            R.main(["--replicas", "http://127.0.0.1:9", *args])
        except _Started:
            return box["app"]
        raise AssertionError("main returned without serving")
    return main


@pytest.mark.parametrize("args", [
    ["--escalate", "http://127.0.0.1:10", "--escalate-below", "1.5"],
    ["--escalate", "http://127.0.0.1:10", "--escalate-below", "0"],
    ["--escalate", "http://127.0.0.1:10", "--escalate-below", "nan"],
    ["--escalate-below", "0.9"],                                     # (without --escalate)
    ["--fallback", "http://127.0.0.1:11/v1", "--fallback-model", "m", "--fallback-timeout", "inf"],
])
def test_sf_m_05_5__router_refuses_invalid_cascade_and_fallback_flags(router_main, args):
    """basal-router must refuse --escalate-below outside (0, 1] or without --escalate, and --fallback-timeout inf."""
    with pytest.raises(SystemExit):
        router_main(*args)


def test_sf_m_05_5__router_takes_cors_origins(router_main):
    """basal-router --cors-origins http://app.example: a page of that origin may call it (as basal-serve's flag)."""
    app = router_main("--cors-origins", "http://app.example")
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        r = c.post("/v1/systemone", json=SELECTS, headers={"origin": "http://app.example"})
    assert r.status_code != 403


def test_sf_m_05_5__router_on_the_network_without_keys_warns(router_main, capsys):
    """basal-router --host 0.0.0.0 without --api-keys must warn at start (as basal-serve does)."""
    router_main("--host", "0.0.0.0")
    err = capsys.readouterr().err
    assert "warning" in err.lower() and "--api-keys" in err
