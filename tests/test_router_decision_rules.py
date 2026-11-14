"""basal-router and decision rules (experimental): a request whose questions select a rule passes through only when
every ready replica reports the same rules (GET /v1/models "decision_rules": the same file's id and sha256, or none),
and is refused (422, decision_rules_code) under --blend, --escalate and --fallback, which replace answers. A request
without a selector is routed as before; ask_if over the final answers reads decision.key."""
import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R

A, B, C = "http://a", "http://b", "http://c"
RULES = {"id": "rules-1", "sha256": "1" * 64, "experimental": True, "rules": {}}
SELECTS = {"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "Refund?", "decision_rule": "refund"}}}
PLAIN = {"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "Refund?"}}}


def replicas(entries, seen, health=None):
    """Fake replicas: entries[replica] = its GET /v1/models "decision_rules" (a replica missing from entries has an
    entry without the field, as before 3.0; an exception: /v1/models fails); seen records every call (method, replica,
    path, whether its body selects a rule)."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        seen.append((req.method, base, req.url.path, b'"decision_rule"' in req.content))
        if req.url.path == "/health":
            return httpx.Response((health or {}).get(base, 200), json={"status": "ok"})
        if req.url.path == "/v1/models":
            if isinstance(entries.get(base), Exception):
                raise entries[base]
            entry = {"name": "m"} if base not in entries else {"name": "m", "decision_rules": entries[base]}
            return httpx.Response(200, json={"models": [entry]})
        body = json.loads(req.content)
        ans = {q: {"type": "noul", "noul": 0.3, "probabilities": {"true": 0.3, "false": 0.7}, "confidence": 0.7,
                   "decision": {"key": "true", "rule_id": "refund"}} if "decision_rule" in v else
               {"type": "noul", "noul": 0.3, "probabilities": {"true": 0.3, "false": 0.7}, "confidence": 0.7}
               for q, v in body["questions"].items()}
        return httpx.Response(200, json={"model": "model-" + req.url.host, "answers": ans, "usage": {}})
    return httpx.MockTransport(handler)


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
