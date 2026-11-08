"""basal-router with "trace": true: a cascade level, a blend or the fallback that replaces an answer replaces its trace
too, and the gates applied again to the final answers give a question they now skip a "skip" trace and one they now
ask its own, so the trace explains the answer the response returns, never one it discarded. Without "trace" the
responses are as before."""
import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient
from test_router import FB, LLM, llm_reply

from basal import router as R
from basal import server as S
from basal.trace import trace as trace_of

SMALL, MID = "http://small", "http://mid"
AB = {"a": "A", "b": "B"}


def _choice(p_a):
    p = {"a": p_a, "b": round(1 - p_a, 6)}
    return {"type": "choice", "choice": max(p, key=p.get), "probabilities": p, "confidence": max(p.values())}


def replica(conf):
    """Replicas that check the gates, skip as basal-serve does and send basal-serve's trace with "trace": true:
    conf[replica][question] = P(a), or the answer itself (a dict); conf[replica] None: the replica answers 503."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if base == LLM.rsplit("/", 1)[0]:
            return httpx.Response(200, json=llm_reply("B"))
        if conf.get(base, {}) is None:
            return httpx.Response(503, json={"error": "out of memory", "code": "OUT_OF_MEMORY"})
        body = json.loads(req.content)
        qs = body["questions"]
        items = S.to_items(body["state"], qs)
        gates = S.ask_gates(qs, items)
        answers = {q: dict(conf[base][q]) if isinstance(conf[base][q], dict) else _choice(conf[base][q]) for q in qs}
        out = {"model": "model-" + req.url.host, "answers": answers, "usage": {"questions": len(qs)}}
        skipped = S.skip_answers(answers, gates, items)
        if skipped:
            out["usage"]["skipped"] = skipped
        if body.get("trace") is True:
            out["trace"] = trace_of(qs, answers, {})
        return httpx.Response(200, json=out)
    return httpx.MockTransport(handler)


def ask(rt, qs, **fields):
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": qs, **fields})
    assert r.status_code == 200, r.text
    return r.json()


def q(**kw):
    return {"type": "choice", "criteria": AB, **kw}


def explains(out):
    """Every non-null answer's trace names the option it gives, with its probabilities."""
    for name, a in out["answers"].items():
        t = out["trace"][name]
        if a is None:
            assert t["action"] == "skip", (name, t)
        else:
            assert t["chosen"] == a["choice"] and t["probabilities"] == a["probabilities"], (name, a, t)


def test_an_escalated_answer_has_the_escalation_levels_trace():
    rt = R.Router([SMALL], transport=replica({SMALL: {"x": 0.6, "y": 0.95}, MID: {"x": 0.1}}), escalate=[MID],
                  below=0.8)
    out = ask(rt, {"x": q(), "y": q()}, trace=True)
    assert out["answers"]["x"]["choice"] == "b" and out["answers"]["x"]["answered_by"] == "escalated"
    explains(out)
    assert out["trace"]["x"]["probabilities"] == {"a": 0.1, "b": 0.9}
    assert "escalated" in out["trace"]["x"]["reason"] and "0.6000" in out["trace"]["x"]["reason"]
    assert out["trace"]["y"]["chosen"] == "a" and "escalated" not in out["trace"]["y"]["reason"]  # (kept: level 1)


def test_a_blended_answer_has_a_trace_of_the_blend():
    rt = R.Router([SMALL], transport=replica({SMALL: {"x": 0.6}, MID: {"x": 0.0}}), blend=[([MID], 1.0)],
                  blend_weight=1.0)
    out = ask(rt, {"x": q()}, trace=True)
    assert out["answers"]["x"]["choice"] == "b"
    explains(out)
    t = out["trace"]["x"]
    assert t["threshold"] is None and t["action"] == "answer" and "blend" in t["reason"]


def test_a_blend_whose_other_models_are_down_keeps_the_first_replicas_trace():
    """The only member is the first replica's own answer, returned unchanged (calibrated, its certified fields kept):
    its trace stays, threshold included, with a note that it was the only model of the blend that answered."""
    first = trace_of({"x": q()}, {"x": _choice(0.6)}, {})["x"]

    def certified(handler):  # (the first replica's trace with a threshold, to see that the router keeps it)
        def h(req):
            r = handler(req)
            if req.url.host == "small" and req.url.path != "/health":
                out = json.loads(r.content)
                out["trace"]["x"]["threshold"] = 0.7
                return httpx.Response(200, json=out)
            return r
        return h
    transport = httpx.MockTransport(certified(replica({SMALL: {"x": 0.6}, MID: None}).handler))
    rt = R.Router([SMALL], transport=transport, blend=[([MID], 1.0)], blend_weight=1.0)
    out = ask(rt, {"x": q()}, trace=True)
    assert out["answers"]["x"]["choice"] == "a" and out["answers"]["x"].get("calibrated") is not False
    assert out["trace"]["x"] == dict(first, threshold=0.7,
                                     reason=first["reason"] + "; the only model of the blend that answered")


@pytest.mark.parametrize("confidence", ["missing", None])
def test_a_blend_member_without_a_confidence_is_answered(confidence):
    """The first replica has weight 0, so the other pool's answer is the only member; it has no confidence (or null):
    the trace reads its top probability, and says "not calibrated" only of an answer that says so."""
    other = {"type": "choice", "choice": "b", "probabilities": {"a": 0.25, "b": 0.75}}
    if confidence is None:
        other["confidence"] = None
    rt = R.Router([SMALL], transport=replica({SMALL: {"x": 0.6}, MID: {"x": other}}), blend=[([MID], 1.0)],
                  blend_weight=0.0)
    out = ask(rt, {"x": q()}, trace=True)
    assert out["answers"]["x"]["choice"] == "b"
    t = out["trace"]["x"]
    assert t["chosen"] == "b" and t["probabilities"] == {"a": 0.25, "b": 0.75} and t["threshold"] is None
    assert t["reason"] == "the answer of model-mid, the only model of the blend that answered: 'b' at 0.7500"


def test_a_fallback_answer_has_a_trace_of_the_fallback():
    rt = R.Router([SMALL], transport=replica({SMALL: {"x": 0.55}}), fallback=dict(FB, below=0.6))
    out = ask(rt, {"x": q()}, trace=True)
    assert out["answers"]["x"]["answered_by"] == "fallback" and out["answers"]["x"]["choice"] == "b"
    t = out["trace"]["x"]
    assert t["chosen"] == "b" and t["candidates"] == ["a", "b"] and t["threshold"] is None
    assert "fallback" in t["reason"] and "0.5500" in t["reason"] and "llm-x" in t["reason"]


def test_the_gates_give_a_now_skipped_question_a_skip_trace_and_a_now_asked_one_its_own():
    # p escalates from a to b: c (asked only when p is a) is now skipped, d (only when p is b) is now asked
    conf = {SMALL: {"p": 0.6, "c": 0.9, "d": 0.3}, MID: {"p": 0.1, "d": 0.2}}
    rt = R.Router([SMALL], transport=replica(conf), escalate=[MID], below=0.8)
    out = ask(rt, {"p": q(), "c": q(ask_if={"p": ["a"]}), "d": q(ask_if={"p": ["b"]})}, trace=True)
    assert out["answers"]["c"] is None and out["answers"]["d"]["choice"] == "b"
    explains(out)
    assert out["trace"]["c"]["action"] == "skip" and "ask_if" in out["trace"]["c"]["reason"]
    assert out["trace"]["d"]["action"] == "answer"


def test_without_trace_the_response_has_none():
    rt = R.Router([SMALL], transport=replica({SMALL: {"x": 0.6, "c": 0.9}, MID: {"x": 0.1}}), escalate=[MID], below=0.8)
    out = ask(rt, {"x": q(), "c": q(ask_if={"x": ["a"]})})
    assert "trace" not in out and out["answers"]["x"]["choice"] == "b" and out["answers"]["c"] is None
