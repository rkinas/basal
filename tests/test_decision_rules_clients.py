"""basal_sdk and decision rules (experimental): the typed Decision of an answer (decision_of, the answers of decide),
Basal.decision / AsyncBasal.decision, and the refusal's decision_rules_code on InvalidRequest and QuestionError. The
async client through basal-serve's app; the blocking one on the bytes that app sent."""
import asyncio
import json

import httpx
import pytest
from decision_rules_cases import NOUL, SCORE, STATE, post_all, server

from basal.server import http_app
from basal_sdk import (BUILTIN_RULE, AsyncBasal, Basal, Decision, InvalidRequest, QuestionError, ServerError,
                       decision_of, score, yes_no)


def on_app(srv, fn):
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with AsyncBasal("http://basal", http=httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=http_app(srv, "fast")), base_url="http://basal")) as b:
                return await fn(b)
        finally:
            worker.cancel()
    return asyncio.run(go())


def replay(status, content):
    """A blocking client whose server answers these bytes."""
    return Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, content=content, headers={"content-type": "application/json"}))))


NQ = yes_no(NOUL["instructions"])
SQ = score(SCORE["instructions"], SCORE["criteria"])


def test_async_client_round_trip():
    async def go(b):
        d = await b.decision(STATE, NQ)
        answers = await b.decide(STATE, {"n": dict(NQ, decision_rule=BUILTIN_RULE), "s": SQ})
        with pytest.raises(InvalidRequest) as e:
            await b.decision(STATE, SQ, "fitted-elsewhere")
        per_q = await b.decide(STATE, {"n": dict(NQ, decision_rule="fitted-elsewhere"), "s": SQ},
                               errors="per_question")
        return d, answers, e.value, per_q
    d, answers, err, per_q = on_app(server(2), go)
    assert isinstance(d, Decision) and d.rule_id == BUILTIN_RULE and d.certified
    assert d.key in ("true", "false") and d.probability == max(answers["n"]["probabilities"].values())
    assert isinstance(answers["n"]["decision"], Decision) and decision_of(answers["n"]) == d
    assert decision_of(answers["s"]) is None and decision_of(None) is None
    assert err.status == 422 and err.decision_rules_code == "no_rules"
    assert isinstance(per_q["n"], QuestionError) and per_q["n"].decision_rules_code == "no_rules"
    assert per_q["s"]["type"] == "score"


def test_blocking_client_on_the_servers_bytes():
    body = {"state": STATE, "questions": {"q": dict(SCORE, decision_rule=BUILTIN_RULE)}}
    content = post_all(server(2), [body])[0]
    sent = json.loads(content)["answers"]["q"]["decision"]
    d = replay(200, content).decision(STATE, SQ)
    assert d == sent and isinstance(d, Decision)
    assert (d.key, d.index, d.method, d.rules_id, d.rules_sha256, d.certification) == \
        (sent["key"], sent["index"], "argmax", None, None, "map")


def test_blocking_client_refusal_and_an_answer_without_decision():
    refusal = json.dumps({"error": "question 'q': decision_rule 'x' ...", "code": "INVALID_REQUEST",
                          "decision_rules_code": "unknown_rule", "detail": []}).encode()
    with pytest.raises(InvalidRequest) as e:
        replay(422, refusal).decision(STATE, NQ, "x")
    assert e.value.decision_rules_code == "unknown_rule"
    old = json.dumps({"model": "m", "answers": {"q": {"type": "noul", "noul": 0.4}}, "usage": {}}).encode()
    with pytest.raises(ServerError, match="no decision"):
        replay(200, old).decision(STATE, NQ)


@pytest.mark.parametrize("question, rule", [({"type": "choice", "instructions": "Which?", "criteria": ["a", "b"]},
                                             BUILTIN_RULE), (NQ, ""), (NQ, None)])
def test_decision_takes_a_yes_no_or_score_question_and_a_rule_id(question, rule):
    with pytest.raises(ValueError):
        replay(200, b"{}").decision(STATE, question, rule)


def test_a_per_question_refusal_raises_invalid_request():
    """decision() with errors="per_question": the refused question's error is raised as InvalidRequest with its code
    (not a ServerError for an answer without a decision)."""
    async def go(b):
        with pytest.raises(InvalidRequest) as e:
            await b.decision(STATE, NQ, "missing", errors="per_question")
        return e.value
    err = on_app(server(2), go)
    assert err.status == 422 and err.decision_rules_code == "no_rules" and "missing" in str(err)
    body = {"state": STATE, "errors": "per_question", "questions": {"q": dict(NOUL, decision_rule="missing")}}
    content = post_all(server(2), [body])[0]
    with pytest.raises(InvalidRequest) as e:
        replay(200, content).decision(STATE, NQ, "missing", errors="per_question")
    assert e.value.decision_rules_code == "no_rules"
