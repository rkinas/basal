"""Regression tests for Python SDK adapters, client multipart/request validation, 503 error mapping, choice list
criteria, and presets.route legend handling."""
import asyncio
import json

import httpx
import pytest

from basal_sdk import adapters, client as C, presets


def test_adapter_widens_questions_and_validates_parsed_json():
    seen = []

    class FakeClient:
        def decide(self, state, questions):
            seen.append((state, questions))
            return {"q": {"noul": 0.9}}

    fn = adapters.decide_fn(client=FakeClient())
    assert fn("s", json.dumps({"q": {"type": "noul", "instructions": "?"}})) == {"q": {"noul": 0.9}}
    assert seen == [("s", {"q": {"type": "noul", "instructions": "?"}})]
    for bad in ("[1, 2]", "null", "{}", '"text"', 123, ["a"]):
        with pytest.raises(ValueError, match="questions are needed"):
            fn("s", bad)
    # Type annotation allows dict | str | None
    assert "str" in str(fn.__annotations__["questions"])


def test_multipart_rejects_non_list_falsy_files():
    for bad in ("", {}, (), 0, False):
        with pytest.raises(TypeError, match="files must be a list"):
            C._multipart({"state": "s", "questions": {}}, bad)
    assert C._multipart({"state": "s", "questions": {}}, None) == {"json": {"state": "s", "questions": {}}}
    assert C._multipart({"state": "s", "questions": {}}, []) == {"json": {"state": "s", "questions": {}}}


@pytest.mark.parametrize("reply", [{}, {"answers": None}, {"answers": []},
                                   {"answers": {"q": {"type": "noul", "noul": "bad"}}}])
def test_request_validates_answers_and_completes_noul(reply):
    b = C.Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=reply))))
    with pytest.raises(C.ServerError) as e:
        b.request({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert e.value.status == 200

    async def go():
        async with C.AsyncBasal("http://basal", http=httpx.AsyncClient(transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json=reply)))) as a:
            return await a.request({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}})

    with pytest.raises(C.ServerError) as ae:
        asyncio.run(go())
    assert ae.value.status == 200

    # Valid noul-only answer gets completed in request() too
    ok = {"model": "m", "answers": {"q": {"type": "noul", "noul": 0.25}}}
    b_ok = C.Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=ok))))
    res = b_ok.request({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert res["answers"]["q"]["probabilities"] == {"true": 0.25, "false": 0.75}
    assert res["answers"]["q"]["confidence"] == 0.75


def test_503_error_mapping_for_health_and_unknown_or_openai_503():
    def call(body, method="yes_no"):
        b = C.Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(503, json=body))))
        return b.health() if method == "health" else b.yes_no("s", "Late?")

    with pytest.raises(C.EngineStalled):
        call({"status": "stalled", "running": 1, "queued": 0}, method="health")
    with pytest.raises(C.ServerError) as wf:
        call({"status": "worker_failed", "reason": "boom"}, method="health")
    assert type(wf.value) is C.ServerError and C.retryable(wf.value)
    with pytest.raises(C.ServerError) as unk:
        call({"error": "upstream unavailable"})
    assert type(unk.value) is C.ServerError and C.retryable(unk.value)
    with pytest.raises(C.ServerError) as oai_unk:
        call({"error": {"message": "upstream unavailable", "type": "server_error", "code": 503}})
    assert type(oai_unk.value) is C.ServerError and C.retryable(oai_unk.value)
    with pytest.raises(C.OutOfMemory) as oai_oom:
        call({"error": {"message": "CUDA out of memory", "type": "server_error", "code": 503}})
    assert type(oai_oom.value) is C.OutOfMemory and C.retryable(oai_oom.value)
    with pytest.raises(C.OutOfMemory) as oom:
        call({"error": "CUDA out of memory", "code": "OUT_OF_MEMORY"})
    assert type(oom.value) is C.OutOfMemory


def test_choice_sends_list_criteria_unchanged():
    q = C.choice("Which?", ["10", "2", "1"])
    assert q["criteria"] == ["10", "2", "1"]
    dup = C.choice("Which?", ["a", "a"])
    assert dup["criteria"] == ["a", "a"]


def test_route_ignores_non_dict_legend():
    for bad_legend in (["low", "high"], "low", 123, True):
        ans = {
            "intent": {"choice": "billing", "confidence": 0.9},
            "complexity": {"probabilities": {"0": 0.8, "1": 0.2}, "legend": bad_legend},
        }
        out = presets.route(ans)
        assert out == {"route": "billing", "complexity": None, "level": 0, "confidence": 0.9}
