""""trace": true: one object per question (candidates, probabilities, chosen, threshold, action, reason) beside the
answers, which stay the same bytes; every action: answer, abstain, defer, act, select, skip, error, and task answers.
Through basal-serve's app on the stub engine (the probabilities are the weights written in the options)."""
import asyncio
import json

import pytest
from test_calibrate import WEIGHT, StubBackend
from test_http_status import AppServer, on_app


class Backend(StubBackend):
    """The stub engine; a prompt whose options carry no weights (multi labels, task labels) reads them equally."""

    def run_shared(self, groups, policy=None):
        out = []
        for prompts, lids in groups:
            res = []
            for p, ids in zip(prompts, lids):
                w = [float(x) for x in WEIGHT.findall("".join(map(chr, p)))][: len(ids)]
                w = w if len(w) == len(ids) else [1.0] * len(ids)
                res.append([x / sum(w) for x in w])
            out.append(res)
        return out

CAL = {"prompt": 2, "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.5}, "noul": {"confidence": 0.95}}}}}
CHOICE = {"type": "choice", "instructions": "Which team?", "criteria": {"a": "billing ~0.6", "b": "shipping ~0.3",
                                                                       "c": "other ~0.1"}}
NOUL = {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "Yes ~0.8", "false": "No ~0.2"}}


def post(body, cal=CAL):
    srv = AppServer(Backend())
    srv.cal = cal

    async def go(c):
        return await c.post("/v1/systemone", json=body)
    return asyncio.run(on_app(srv, go))


def traced(questions, **extra):
    r = post({"state": "I was charged twice.", "questions": questions, "trace": True, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_the_answers_are_the_same_with_a_trace():
    qs = {"team": CHOICE, "urgent": NOUL}
    plain = post({"state": "I was charged twice.", "questions": qs}).json()
    out = traced(qs)
    assert json.dumps(out["answers"]) == json.dumps(plain["answers"]) and list(out["trace"]) == ["team", "urgent"]
    assert "trace" not in plain
    t = out["trace"]["team"]
    assert set(t) == {"candidates", "probabilities", "chosen", "threshold", "action", "reason"}
    assert t["candidates"] == ["a", "b", "c"] and t["probabilities"] == out["answers"]["team"]["probabilities"]
    assert t["chosen"] == "a" and t["action"] == "answer" and t["threshold"] is None and "no max_error" in t["reason"]


def test_max_error_answer_abstain_and_no_certificate():
    t = traced({"team": dict(CHOICE, max_error=0.05), "urgent": dict(NOUL, max_error=0.05),
                "other": dict(CHOICE, max_error=0.01)})["trace"]
    assert t["team"]["action"] == "answer" and t["team"]["threshold"] == 0.5 and "reaches" in t["team"]["reason"]
    assert t["urgent"]["action"] == "abstain" and t["urgent"]["threshold"] == 0.95 and "below" in t["urgent"]["reason"]
    assert t["other"]["action"] == "abstain" and t["other"]["threshold"] is None
    assert "no threshold is certified for choice questions at max_error 0.01" in t["other"]["reason"]


def test_multi_act_and_tool():
    qs = {"labels": {"type": "multi", "instructions": "Which apply?", "criteria": {"x": "refund", "y": "delay"}},
          "act": {"type": "act", "instructions": "Refund?", "criteria": {"yes": "refund ~0.4", "no": "keep ~0.6"},
                  "costs": {"refund": {"yes": 0, "no": 5}, "keep": {"yes": 3, "no": 0}, "human": {"yes": 1, "no": 1}},
                  "defer": "human", "max_error": 0.05},
          "tool": {"type": "tool", "instructions": "Next step?", "max_error": 0.05, "tools": [
              {"type": "function", "function": {"name": "refund", "description": "refund the order ~0.7"}},
              {"type": "function", "function": {"name": "escalate", "description": "pass to a person ~0.3"}}]}}
    out = traced(qs)
    t = out["trace"]
    assert t["labels"]["action"] == "select" and t["labels"]["chosen"] == out["answers"]["labels"]["selected"]
    assert t["labels"]["threshold"] == out["answers"]["labels"]["threshold"]
    a = out["answers"]["act"]
    assert t["act"]["candidates"] == list(a["expected_costs"]) and t["act"]["chosen"] == a["action"]
    assert t["act"]["action"] == ("defer" if a.get("deferred") else "act") and "expected cost" in t["act"]["reason"]
    assert t["tool"]["action"] in ("answer", "defer") and t["tool"]["threshold"] == 0.5


def test_act_tells_a_refused_action_from_a_cheapest_defer():
    costs = {"refund": {"yes": 0, "no": 5}, "keep": {"yes": 3, "no": 0}, "human": {"yes": 2, "no": 2}}
    act = {"type": "act", "instructions": "Refund?", "costs": costs, "defer": "human", "max_error": 0.05}
    t = traced({"sure": dict(act, criteria={"yes": "refund ~0.4", "no": "keep ~0.6"}),
                "unsure": dict(act, criteria={"yes": "refund ~0.45", "no": "keep ~0.55"})},
               )["trace"]
    assert t["sure"]["action"] == "act" and t["sure"]["chosen"] == "keep"  # 0.6 >= 0.5: keep (cost 1.2 < 2)
    cal = {"prompt": 2, "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.9}}}}}
    r = post({"state": "s", "questions": {"q": dict(act, criteria={"yes": "refund ~0.4", "no": "keep ~0.6"})},
              "trace": True}, cal).json()
    q = r["trace"]["q"]
    assert q["action"] == "defer" and "below the threshold 0.9000" in q["reason"] and "'keep'" in q["reason"]
    cheap = dict(act, costs={"refund": {"yes": 0, "no": 5}, "keep": {"yes": 3, "no": 0}, "human": {"yes": 1, "no": 1}},
                 criteria={"yes": "refund ~0.4", "no": "keep ~0.6"})
    c = traced({"q": cheap})["trace"]["q"]
    assert c["action"] == "defer" and c["reason"].endswith("the defer action") and "below" not in c["reason"]


def test_skip_and_error_and_a_task():
    qs = {"team": CHOICE, "billing": dict(NOUL, ask_if={"team": ["b"]}), "bad": {"type": "colour"},
          "kind": {"type": "classify", "labels": ["invoice", "complaint"]}}
    out = traced(qs, errors="per_question")
    t = out["trace"]
    assert out["answers"]["billing"] is None and t["billing"]["action"] == "skip" and "ask_if" in t["billing"]["reason"]
    assert t["bad"]["action"] == "error" and t["bad"]["reason"] == out["answers"]["bad"]["error"]
    assert t["kind"]["action"] == "answer" and "classify" in t["kind"]["reason"]


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_trace_is_true_or_false(value):
    r = post({"state": "s", "questions": {"team": CHOICE}, "trace": value})
    assert r.status_code == 422 and "trace must be true or false" in r.json()["error"]


def test_trace_false_is_as_without_it():
    plain = post({"state": "s", "questions": {"team": CHOICE}}).json()
    off = post({"state": "s", "questions": {"team": CHOICE}, "trace": False}).json()
    assert "trace" not in off and off["answers"] == plain["answers"]


def test_a_media_requests_trace_reads_the_media_readings_empty_calibration():
    """A request with media is read with no calibration (decide sets the reading's calibration to {}): its answers
    certify nothing. The trace took `{} or self.cal`, the server's text calibration, so it showed a certified
    threshold the answer was never held to, and a reason that contradicted the answer's abstain. It reads the media
    reading's {}."""
    from basal.server import READING_CAL
    srv = AppServer(Backend())
    srv.cal = CAL

    async def as_media(body, *a, **k):  # (decide of a request with media: the reading's calibration is {})
        READING_CAL.set({})
        return {"model": "m", "answers": {"team": {"type": "choice", "choice": "a", "confidence": 0.6,
                                                   "probabilities": {"a": 0.6, "b": 0.3, "c": 0.1}, "abstain": True,
                                                   "max_error": {"target": 0.05, "certified": False}}},
                "usage": {}}
    srv.decide = as_media
    out = asyncio.run(srv.respond({"state": "x", "questions": {"team": dict(CHOICE, max_error=0.05)}, "trace": True}))
    t = out["trace"]["team"]
    assert t["threshold"] is None and t["action"] == "abstain" and "no threshold is certified" in t["reason"]
