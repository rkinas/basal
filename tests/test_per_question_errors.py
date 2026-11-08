""""errors": "per_question": a question that would fail its request with a 422 is answered with that 422's message
and code, and the other questions are answered as the same request without it (HTTP 200, usage.errors); a valid
request is answered as without the field, and the request's own checks and limits still fail it. Through basal-serve's
app on the stub engine (the probabilities are the weights written in the options, "... ~0.7")."""
import asyncio
import json

import httpx
import pytest
from test_calibrate import StubBackend
from test_http_status import AppServer, on_app

from basal import router as R

CHOICE = {"type": "choice", "instructions": "Which team?", "criteria": {"a": "billing ~0.6", "b": "shipping ~0.3",
                                                                         "c": "other ~0.1"}}
NOUL = {"type": "noul", "instructions": "Is it urgent?", "criteria": {"true": "Yes ~0.8", "false": "No ~0.2"}}
SCORE = {"type": "score", "instructions": "How angry?", "criteria": ["calm ~0.2", "annoyed ~0.5", "furious ~0.3"]}
GOOD = {"team": CHOICE, "urgent": NOUL, "anger": SCORE}
STATE = "I was charged twice for order 1240 and nobody answers."

# a question that fails its request today (HTTP 422), each for another reason
BAD = {
    "unknown_type": {"type": "colour", "instructions": "Which?"},
    "too_many_options": {"type": "choice", "instructions": "Which?", "criteria": [f"o{i}" for i in range(11)]},
    "nan_option": {"type": "choice", "instructions": "Which?", "criteria": ["ok", float("nan")]},
    "not_an_object": "a question",
    "bad_task": {"type": "verify", "claims": []},
    "bad_rank": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": []},
    "ask_if_unknown": dict(NOUL, ask_if={"nowhere": ["yes"]}),
    "ask_if_bad_value": dict(NOUL, ask_if={"team": ["z"]}),
    "evidence": dict(NOUL, evidence=True),
    "lone_surrogate": {"type": "noul", "instructions": "Is it \udead?"},
}


def server(**kw):
    srv = AppServer(StubBackend())
    for k, v in kw.items():
        setattr(srv, k, v)
    return srv


def post(srv, body):
    async def go(c):
        # (allow_nan: a NaN among the options, as a client may send it)
        return await c.post("/v1/systemone", content=json.dumps(body, allow_nan=True).encode(),
                            headers={"content-type": "application/json"})
    return asyncio.run(on_app(srv, go))


def answers_of(r):
    assert r.status_code == 200, r.text
    return r.json()["answers"]


def test_a_valid_request_is_answered_as_without_the_field():
    srv = server()
    plain = post(srv, {"state": STATE, "questions": GOOD}).json()
    for mode in ("per_question", "request"):
        each = post(srv, {"state": STATE, "questions": GOOD, "errors": mode}).json()
        assert each["answers"] == plain["answers"] and "errors" not in each["usage"]
        assert {k: v for k, v in each["usage"].items() if k != "latency_ms"} == \
            {k: v for k, v in plain["usage"].items() if k != "latency_ms"}


@pytest.mark.parametrize("bad", list(BAD))
def test_a_bad_question_gets_its_422_and_the_others_their_answers(bad):
    srv = server()
    body = {"state": STATE, "questions": {"team": CHOICE, bad: BAD[bad], "urgent": NOUL, "anger": SCORE}}
    today = post(srv, body)
    assert today.status_code == 422  # (as before without the field)
    r = post(srv, dict(body, errors="per_question"))
    got = answers_of(r)
    assert list(got) == ["team", bad, "urgent", "anger"]  # (the request's order)
    assert got[bad] == {"error": today.json()["error"], "code": "INVALID_REQUEST"}
    without = answers_of(post(srv, {"state": STATE, "questions": GOOD}))
    assert {k: v for k, v in got.items() if k != bad} == without
    assert r.json()["usage"]["errors"] == [bad]


def test_several_bad_questions_and_one_gated_on_a_bad_one():
    srv = server()
    qs = {"team": CHOICE, "x": BAD["unknown_type"], "follow": dict(NOUL, ask_if={"x": ["a"]}),
          "urgent": NOUL, "y": BAD["too_many_options"], "anger": SCORE,
          "if_billing": dict(NOUL, instructions="Refund?", ask_if={"team": ["a"]})}
    got = answers_of(post(srv, {"state": STATE, "questions": qs, "errors": "per_question"}))
    assert got["follow"] == {"error": "question 'follow': depends on question 'x', which has an error",
                             "code": "INVALID_REQUEST"}
    assert got["x"]["code"] == got["y"]["code"] == "INVALID_REQUEST"
    left = {k: q for k, q in qs.items() if k not in ("x", "y", "follow")}  # (ask_if over a good question: as before)
    assert {k: got[k] for k in left} == answers_of(post(srv, {"state": STATE, "questions": left}))


def test_every_question_bad():
    r = post(server(), {"state": STATE, "questions": {"x": BAD["unknown_type"], "y": BAD["not_an_object"]},
                        "errors": "per_question"})
    assert r.status_code == 200 and r.json()["usage"]["errors"] == ["x", "y"]
    assert all(a["code"] == "INVALID_REQUEST" for a in r.json()["answers"].values())


def test_a_prompt_over_the_context_is_that_questions_error():
    srv = server(context=(400, "the model's context"))
    long = {"type": "choice", "instructions": "Which?", "criteria": {"a": "x" * 500 + " ~0.5", "b": "y ~0.5"}}
    body = {"state": STATE, "questions": {"team": CHOICE, "long": long, "urgent": NOUL}}
    today = post(srv, body)
    assert today.status_code == 422 and "question 'long': the prompt is" in today.json()["error"]
    got = answers_of(post(srv, dict(body, errors="per_question")))
    assert got["long"] == {"error": today.json()["error"], "code": "INVALID_REQUEST"}
    assert {k: got[k] for k in ("team", "urgent")} == \
        answers_of(post(srv, {"state": STATE, "questions": {"team": CHOICE, "urgent": NOUL}}))


@pytest.mark.parametrize("extra,said", [
    ({"lang": "de"}, "lang must be"),
    ({"facts": "maybe"}, "facts must be"),
    ({"early_exit": "0.99"}, "early_exit"),
    ({"media": [{"type": "image", "data": "AAAA"}]}, "does not take media"),
    ({"state": "\ud800"}, "lone surrogate"),
    ({"state": None, "drop": "state"}, "missing field 'state'"),
])
def test_the_requests_own_checks_still_fail_it(extra, said):
    srv = server()
    body = dict({"state": STATE, "questions": {"team": CHOICE, "x": BAD["unknown_type"]}, "errors": "per_question"},
                **extra)
    body.pop(body.pop("drop", "drop"), None)
    r = post(srv, body)
    assert r.status_code == 422 and said in r.json()["error"]


def test_limits_of_the_whole_request_still_fail_it():
    qs = {"team": CHOICE, "x": BAD["unknown_type"], "urgent": NOUL, "anger": SCORE}
    r = post(server(max_branches=2), {"state": STATE, "questions": qs, "errors": "per_question"})
    assert r.status_code == 422 and "--max-branches 2" in r.json()["error"]
    r = post(server(max_prompt=200), {"state": STATE * 4, "questions": qs, "errors": "per_question"})
    assert r.status_code == 422
    cycle = dict(qs, a=dict(NOUL, ask_if={"b": ["yes"]}), b=dict(NOUL, ask_if={"a": ["yes"]}))  # (between questions)
    r = post(server(), {"state": STATE, "questions": cycle, "errors": "per_question"})
    assert r.status_code == 422 and "cycle" in r.json()["error"]


def test_errors_takes_two_values():
    r = post(server(), {"state": STATE, "questions": GOOD, "errors": "ignore"})
    assert r.status_code == 422 and "errors must be" in r.json()["error"]
    r = post(server(), {"state": STATE, "questions": {"x": BAD["unknown_type"]}, "errors": "request"})
    assert r.status_code == 422 and "unknown type" in r.json()["error"]


def test_the_router_keeps_the_error_answers_through_its_cascade_and_gates():
    """basal-router --escalate: an error answer is not escalated, keeps its shape, and a question gated on another
    keeps its error (the router's ask_if pass does not turn it into a skipped null)."""
    err = {"error": "question 'x': unknown type 'colour'", "code": "INVALID_REQUEST"}
    gated = {"error": "question 'g': depends on question 'x', which has an error", "code": "INVALID_REQUEST"}

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        ans = {q: {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}, "confidence": 0.6}
               for q in qs if q not in ("x", "g")}
        if "x" in qs:
            ans["x"], ans["g"] = err, gated
        return httpx.Response(200, json={"model": "m", "answers": ans, "usage": {"errors": ["x", "g"]}})
    rt = R.Router(["http://a"], transport=httpx.MockTransport(handler), escalate=["http://big"], below=0.8)
    body = {"state": "s", "errors": "per_question",
            "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}, "x": {"type": "colour"},
                          "g": {"type": "noul", "ask_if": {"x": ["a"]}}}}

    async def go():
        app = R.app(rt, poll_s=60)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as c:
            await rt.poll()
            return await c.post("/v1/systemone", json=body)
    out = asyncio.run(go()).json()
    assert out["answers"]["x"] == err and out["answers"]["g"] == gated
    assert "skipped" not in out["usage"] and out["usage"]["errors"] == ["x", "g"]
