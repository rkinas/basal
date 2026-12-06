"""basal-router and decision rules (experimental): a request whose questions select a rule passes through only when
every ready replica reports the same rules (GET /v1/models "decision_rules": the same file's id and sha256, or none),
and is refused (422, decision_rules_code) under --blend, --escalate and --fallback, which replace answers. A request
without a selector is routed as before; ask_if over the final answers reads decision.key."""
import asyncio
import hashlib
import json

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R

A, B, C = "http://a", "http://b", "http://c"
RULES = {"id": "rules-1", "sha256": "1" * 64, "experimental": True, "rules": {}}
SELECTS = {"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "Refund?", "decision_rule": "refund"}}}
PLAIN = {"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "Refund?"}}}


def replicas(entries, seen, health=None, fail=(), on_models=None):
    """Fake replicas: entries[replica] = its GET /v1/models "decision_rules" (a replica missing from entries has an
    entry without the field, as before 3.0; an exception: /v1/models fails); seen records every call (method, replica,
    path, whether its body selects a rule). fail: replicas whose POSTs fail to connect; on_models(replica): called as
    a replica's /v1/models is read. A multipart POST is answered MULTIPART_REPLY(the sha256 of the bytes received)."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        seen.append((req.method, base, req.url.path, b'"decision_rule"' in req.content))
        if req.url.path == "/health":
            return httpx.Response((health or {}).get(base, 200), json={"status": "ok"})
        if req.url.path == "/v1/models":
            if on_models is not None:
                on_models(base)
            if isinstance(entries.get(base), Exception):
                raise entries[base]
            entry = {"name": "m"} if base not in entries else {"name": "m", "decision_rules": entries[base]}
            return httpx.Response(200, json={"models": [entry]})
        if base in fail:
            raise httpx.ConnectError("refused")
        if req.headers.get("content-type", "").startswith("multipart/"):
            return httpx.Response(200, content=MULTIPART_REPLY(hashlib.sha256(req.content).hexdigest()),
                                  headers={"content-type": "application/json"})
        body = json.loads(req.content)
        ans = {q: {"type": "noul", "noul": 0.3, "probabilities": {"true": 0.3, "false": 0.7}, "confidence": 0.7,
                   "decision": {"key": "true", "rule_id": "refund"}} if "decision_rule" in v else
               {"type": "noul", "noul": 0.3, "probabilities": {"true": 0.3, "false": 0.7}, "confidence": 0.7}
               for q, v in body["questions"].items()}
        return httpx.Response(200, json={"model": "model-" + req.url.host, "answers": ans, "usage": {}})
    return httpx.MockTransport(handler)


def MULTIPART_REPLY(sha):
    return ('{"model":"m","answers":{"q":{"type":"noul","noul":0.4}},"usage":{},"received":"%s"}' % sha).encode()


def multipart(request_text):
    """A multipart/form-data body whose "request" part is request_text, and its Content-Type."""
    head = b'--b0undary\r\nContent-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n'
    return head + request_text.encode() + b"\r\n--b0undary--\r\n", "multipart/form-data; boundary=b0undary"


def run(rt, bodies):
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        return [c.post("/v1/systemone", json=b) for b in bodies]


def test_passes_through_when_every_replica_serves_the_same_rules():
    seen = []
    rt = R.Router([A, B], transport=replicas({A: RULES, B: dict(RULES)}, seen))
    r1, r2, r3 = run(rt, [SELECTS, SELECTS, PLAIN])
    assert r1.status_code == r2.status_code == r3.status_code == 200
    assert r1.json()["answers"]["n"]["decision"]["key"] == "true"
    models = [s for s in seen if s[2] == "/v1/models"]
    assert sorted(s[1] for s in models) == [A, B]  # (read once per replica while it stays ready)


def test_no_rules_anywhere_passes_the_builtin_through():
    rt = R.Router([A, B], transport=replicas({A: None, B: None}, []))
    assert run(rt, [SELECTS])[0].status_code == 200


def test_a_request_without_a_selector_reads_no_rules():
    seen = []
    rt = R.Router([A, B], transport=replicas({A: RULES, B: dict(RULES, sha256="2" * 64)}, seen))
    assert run(rt, [PLAIN, PLAIN])[0].status_code == 200
    assert not [s for s in seen if s[2] == "/v1/models"]


@pytest.mark.parametrize("entries", [
    {A: RULES, B: dict(RULES, sha256="2" * 64)},   # another file with the same id
    {A: RULES, B: dict(RULES, id="rules-2")},
    {A: RULES, B: None},                           # one replica without a file
    {A: RULES},                                    # one replica before 3.0 (no "decision_rules" in its entry)
    {A: RULES, B: httpx.ConnectError("down")},     # one whose /v1/models cannot be read
])
def test_refused_unless_every_ready_replica_agrees(entries):
    rt = R.Router([A, B], transport=replicas(entries, []))
    r = run(rt, [SELECTS])[0]
    assert r.status_code == 422
    assert r.json()["code"] == "INVALID_REQUEST" and r.json()["decision_rules_code"] == "rules_mismatch"


def test_a_replica_not_ready_does_not_count_and_is_read_again_when_back():
    seen, health = [], {B: 503}
    rt = R.Router([A, B], transport=replicas({A: RULES, B: dict(RULES, sha256="2" * 64)}, seen, health))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        assert c.post("/v1/systemone", json=SELECTS).status_code == 200
        health[B] = 200
        asyncio.run(rt.poll())
        assert c.post("/v1/systemone", json=SELECTS).json()["decision_rules_code"] == "rules_mismatch"
        health[A] = 503  # (A restarts: forgotten, read again when ready)
        asyncio.run(rt.poll())
        assert A not in rt.rules
        assert c.post("/v1/systemone", json=SELECTS).status_code == 200


@pytest.mark.parametrize("kw, flag", [({"levels": [([B], 0.9)]}, "--escalate"), ({"blend": [([B], 1.0)]}, "--blend"),
                                      ({"fallback": {"url": C, "model": "llm", "below": 0.5}}, "--fallback")])
def test_refused_under_blend_escalate_and_fallback(kw, flag):
    seen = []
    rt = R.Router([A], transport=replicas({A: RULES, B: RULES}, seen), **kw)
    r, plain = run(rt, [SELECTS, PLAIN])
    assert r.status_code == 422 and r.json()["decision_rules_code"] == "unsupported_routing"
    assert flag in r.json()["error"]
    assert plain.status_code == 200
    posts = [s for s in seen if s[0] == "POST"]
    assert posts and not any(s[3] for s in posts)  # (only the plain request reached a replica)


def test_multipart_request_with_a_selector_is_checked_too():
    rt = R.Router([A], transport=replicas({A: RULES}, []), blend=[([B], 1.0)])
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", files={"request": (None, json.dumps(SELECTS), "application/json")})
    assert r.status_code == 422 and r.json()["decision_rules_code"] == "unsupported_routing"


def test_ask_if_reads_the_decision_key():
    """answer_key (the router's ask_if over final answers) reads decision.key when the answer has one."""
    noul = {"type": "noul", "noul": 0.3, "probabilities": {"true": 0.3, "false": 0.7}}
    assert R.answer_key(noul) == "false"
    assert R.answer_key(dict(noul, decision={"key": "true"})) == "true"
    score = {"type": "score", "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5}, "legend": {"0": "a", "1": "b", "2": "c"}}
    assert R.answer_key(dict(score, decision={"key": "1"})) == "1"
    assert R.gates_pass({"s": dict(score, decision={"key": "1"})}, {"s": ["b"]})
    assert not R.gates_pass({"s": score}, {"s": ["b"]})


# -- the request's own questions decide, and the replicas checked are the ones it can reach ----------------------------
@pytest.mark.parametrize("as_multipart", [False, True])
def test_a_state_that_names_decision_rule_is_no_selector(as_multipart):
    """Under --blend a request whose state (not a question) holds "decision_rule" is routed as before: the replica gets
    its bytes as they were sent, and the client the replica's."""
    seen = []
    rt = R.Router([A], transport=replicas({A: RULES, B: RULES}, seen), blend=[([B], 1.0)])
    text = json.dumps({"state": {"decision_rule": "data"}, "questions": {"q": {"type": "noul"}}})
    body, ctype = multipart(text) if as_multipart else (text.encode(), "application/json")
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", content=body, headers={"content-type": ctype})
    if as_multipart:
        assert r.status_code == 422 and "decision_rules_code" not in r.json()
    else:
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("as_multipart", [False, True])
def test_an_escaped_selector_is_a_selector(as_multipart):
    rt = R.Router([A], transport=replicas({A: RULES, B: RULES}, []), blend=[([B], 1.0)])
    text = '{"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "?", "decision_\\u0072ule": "r"}}}'
    assert json.loads(text)["questions"]["n"]["decision_rule"] == "r"
    body, ctype = multipart(text) if as_multipart else (text.encode(), "application/json")
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", content=body, headers={"content-type": ctype})
    assert r.status_code == 422 and r.json()["decision_rules_code"] == "unsupported_routing"


def test_a_replica_whose_call_failed_is_read_again_when_back():
    """A replica dropped from ready by a failed call (a restart, perhaps with another rules file) is read again when
    it is back, not served from what it reported before."""
    entries, health, fail = {A: RULES, B: dict(RULES)}, {}, set()
    rt = R.Router([A, B], transport=replicas(entries, [], health, fail))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        assert c.post("/v1/systemone", json=SELECTS).status_code == 200
        health[A] = 503
        asyncio.run(rt.poll())  # (only B ready: the next call is B's)
        fail.add(B)
        assert c.post("/v1/systemone", json=PLAIN).status_code == 502 and B not in rt.ready
        entries[B], health[A] = dict(RULES, sha256="2" * 64), 200  # (B is back, with another file)
        fail.clear()
        asyncio.run(rt.poll())
        assert rt.ready == {A, B}
        r = c.post("/v1/systemone", json=SELECTS)
    assert r.status_code == 422 and r.json()["decision_rules_code"] == "rules_mismatch"


def test_a_replica_ready_during_the_check_is_not_chosen_unchecked():
    """A replica that becomes ready while the others' rules are read takes no part in that request: it goes to a
    replica whose rules were read (here A, though the load bound would pick B)."""
    seen, health = [], {B: 503}
    rt = R.Router([A, B], transport=replicas({A: RULES, B: dict(RULES, sha256="2" * 64)}, seen, health,
                                             on_models=lambda r: rt.ready.add(B) if r == A else None))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        assert rt.ready == {A}
        rt.load[A] = 1000
        r = c.post("/v1/systemone", json=SELECTS)
    assert r.status_code == 200 and r.json()["model"] == "model-a"
    assert not [s for s in seen if s[0] == "POST" and s[1] == B]


def test_a_replica_that_answered_503_is_read_again():
    """A replica that answers a request 503 (starting: a restart, perhaps with another rules file) and is ready again
    before the next poll sees it down is read again: its rules are not served from before. Ordinary routing is as
    before (the replica stays in rotation)."""
    entries, starting = {A: dict(RULES), B: dict(RULES)}, set()

    def handler(req):
        r = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"decision_rules": entries[r]}]})
        if r in starting:
            return httpx.Response(503, json={"status": "starting"}, headers={"retry-after": "5"})
        return httpx.Response(200, json={"model": "model-" + req.url.host, "answers": {}, "usage": {}})

    async def go():
        rt = R.Router([A, B], transport=httpx.MockTransport(handler))
        await rt.poll()
        key = next(f"Doc {i}" for i in range(1000) if rt.ring.pick(f"Doc {i}", rt.load, rt.ready, rt.factor) == A)
        h = {"content-type": "application/json"}
        first = await rt.forward("/v1/systemone", json.dumps(dict(SELECTS, state=key)).encode(), h)
        starting.add(A)
        during = await rt.forward("/v1/systemone", json.dumps(dict(PLAIN, state=key)).encode(), h)
        entries[A]["sha256"] = "2" * 64  # (A is back, with another file, before any poll saw it down)
        starting.clear()
        await rt.poll()
        after = await rt.forward("/v1/systemone", json.dumps(dict(SELECTS, state=key)).encode(), h)
        ready = set(rt.ready)
        await rt.client.aclose()
        return first, during, after, ready
    first, during, after, ready = asyncio.run(go())
    assert first[0] == 200 and during[0] == 503 and ready == {A, B}
    assert after[0] == 422 and json.loads(after[1])["decision_rules_code"] == "rules_mismatch"


def test_a_key_the_replicas_refuse_answers_their_401_not_rules_mismatch(tmp_path):
    """A router without --api-keys in front of replicas with them: reading the decision rules with a wrong key got the
    replica's 401, which the router read as a replica that does not report its rules (422 rules_mismatch)."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from test_router import KEY, Hosts

    from basal.auth import ApiKeys, protect

    def stub():
        path = tmp_path / "keys.json"
        path.write_text(json.dumps({"keys": [{"name": "c", "sha256": hashlib.sha256(KEY.encode()).hexdigest()}]}))

        async def health(_):
            return JSONResponse({"status": "ok"})

        async def models(_):
            return JSONResponse({"models": [{"name": "m", "decision_rules": RULES}]})

        async def decide(request):
            qs = (await request.json())["questions"]
            return JSONResponse({"model": "m", "answers": {q: {"type": "noul", "noul": 0.3} for q in qs}})
        return protect(Starlette(routes=[Route("/health", health), Route("/v1/models", models),
                                         Route("/v1/systemone", decide, methods=["POST"])]), ApiKeys(path))
    rt = R.Router([A], transport=Hosts({"a": stub()}))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        bad = c.post("/v1/systemone", json=SELECTS, headers={"X-API-Key": "bsl_wrong"})
        good = c.post("/v1/systemone", json=SELECTS, headers={"X-API-Key": KEY})
    assert bad.status_code == 401 and bad.json()["code"] == "UNAUTHORIZED"
    assert bad.headers["www-authenticate"] == "Bearer"
    assert good.status_code == 200


def test_the_routers_ask_if_reads_a_choice_key_given_as_a_number_or_null_as_basal_serve_does():
    """basal-serve names a choice key given as a number or null in a list of options by its JSON text (ask_if "1",
    1 or "null"). The router's own check over the final answers (with --escalate, --blend or --fallback) compared the
    answer's 1 with "1" and read a null choice as no answer, so it made such a question null though the replica asked
    it. It reads them as basal-serve does."""
    one = {"type": "choice", "choice": 1, "probabilities": {"1": 0.7, "2": 0.3}}
    none = {"type": "choice", "choice": None, "probabilities": {"null": 0.6, "b": 0.4}}
    assert R.gates_pass({"c": one}, {"c": ["1"]}) and R.gates_pass({"c": one}, {"c": [1]})
    assert not R.gates_pass({"c": one}, {"c": ["2"]})
    assert R.gates_pass({"c": none}, {"c": ["null"]}) and not R.gates_pass({"c": none}, {"c": ["b"]})
    assert R.gates_pass({"c": {"type": "choice", "choice": "b"}}, {"c": ["b"]})


def keyed_replica(tmp_path, name="c", rules=RULES):
    """A replica with --api-keys (test_router.KEY) that serves rules (RULES)."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from test_router import KEY

    from basal.auth import ApiKeys, protect
    path = tmp_path / f"keys-{name}.json"
    path.write_text(json.dumps({"keys": [{"name": name, "sha256": hashlib.sha256(KEY.encode()).hexdigest()}]}))

    async def health(_):
        return JSONResponse({"status": "ok"})

    async def models(_):
        return JSONResponse({"models": [{"name": "m", "decision_rules": rules}]})

    async def decide(request):
        qs = (await request.json())["questions"]
        return JSONResponse({"model": "m", "answers": {q: {"type": "noul", "noul": 0.3} for q in qs}})
    return protect(Starlette(routes=[Route("/health", health), Route("/v1/models", models),
                                     Route("/v1/systemone", decide, methods=["POST"])]), ApiKeys(path))


def test_rules_read_with_one_clients_key_are_not_answered_to_a_request_without_one(tmp_path):
    """SF-H-05.1: a router without --api-keys kept the rules it read with a valid key for each replica, so a later
    request with no key or a wrong one was answered from them: 422 rules_mismatch (the replicas' rules differ) instead
    of the replicas' 401. They are kept per key now; a request that matches passes the same with a valid key."""
    from test_router import KEY, Hosts
    other = {"id": "rules-2", "sha256": "2" * 64, "experimental": True, "rules": {}}
    rt = R.Router([A, B], transport=Hosts({"a": keyed_replica(tmp_path), "b": keyed_replica(tmp_path, "b", other)}))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        good = c.post("/v1/systemone", json=SELECTS, headers={"X-API-Key": KEY})
        none = c.post("/v1/systemone", json=SELECTS)
        wrong = c.post("/v1/systemone", json=SELECTS, headers={"Authorization": "Bearer bsl_wrong"})
        again = c.post("/v1/systemone", json=SELECTS, headers={"X-API-Key": KEY})
    assert good.status_code == again.status_code == 422 and good.json()["decision_rules_code"] == "rules_mismatch"
    assert none.status_code == wrong.status_code == 401 and none.json()["code"] == "UNAUTHORIZED"
    rt = R.Router([A], transport=Hosts({"a": keyed_replica(tmp_path)}))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        codes = [c.post("/v1/systemone", json=SELECTS, headers=h).status_code for h in ({"X-API-Key": KEY}, {})]
    assert codes == [200, 401]


@pytest.mark.parametrize("kw", [{"levels": [([B], 0.9)]}, {"blend": [([B], 1.0)]},
                                {"fallback": {"url": C, "model": "llm", "below": 0.5}}])
def test_a_request_without_a_key_learns_nothing_of_the_routers_setup(tmp_path, kw):
    """SF-H-05.1: under --escalate, --blend or --fallback a request that selects a rule was answered 422
    unsupported_routing (naming the router's flags) before any replica saw its key. Its key is checked first now."""
    from test_router import KEY, Hosts
    rt = R.Router([A], transport=Hosts({"a": keyed_replica(tmp_path), "b": keyed_replica(tmp_path, "b")}), **kw)
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        none = c.post("/v1/systemone", json=SELECTS)
        good = c.post("/v1/systemone", json=SELECTS, headers={"X-API-Key": KEY})
    assert none.status_code == 401 and "decision_rules_code" not in none.json()
    assert good.status_code == 422 and good.json()["decision_rules_code"] == "unsupported_routing"


def test_route_compares_the_rules_of_the_requests_own_pool_only():
    """SF-H-05.2: under --route the rules of every replica of every pool were compared, so two scripts' models, each
    with its own rules file, refused every request that selects a rule (rules_mismatch). The request's own pool is
    compared now; a pool whose replicas disagree is still refused."""
    D = "http://d"
    other = {"id": "rules-2", "sha256": "2" * 64, "experimental": True, "rules": {}}
    seen = []
    rt = R.Router([A], transport=replicas({A: RULES, B: other, C: other, D: RULES}, seen),
                  routes={"cyrillic": [B, C], "greek": [B, D]})
    latin, cyrillic, greek = run(rt, [SELECTS, dict(SELECTS, state="Документ"), dict(SELECTS, state="Έγγραφο")])
    assert latin.status_code == cyrillic.status_code == 200
    assert greek.status_code == 422 and greek.json()["decision_rules_code"] == "rules_mismatch"
    posts = [s[1] for s in seen if s[0] == "POST" and s[3]]
    assert len(posts) == 2 and posts[0] == A and posts[1] in (B, C)  # (the greek request reached no replica)
