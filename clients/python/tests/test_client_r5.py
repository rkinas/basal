"""Regression tests for Python SDK decide() answer completeness, eager fail_open validation,
non-ASCII score level keys, and module docstring accuracy."""
import asyncio

import httpx
import pytest

from basal_sdk import client as C, presets


def _transport(reply, calls=None):
    def handler(request):
        if calls is not None:
            calls.append(request)
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(handler)


def test_decide_missing_question_raises_server_error_and_triggers_fail_open():
    qs = {
        "a": C.yes_no("First?"),
        "b": C.yes_no("Second?"),
    }
    partial_reply = {"model": "m", "answers": {"a": {"type": "noul", "noul": 0.9}}}

    b = C.Basal("http://basal", http=httpx.Client(transport=_transport(partial_reply)))
    with pytest.raises(C.ServerError) as err:
        b.decide("s", qs)
    assert err.value.status == 200
    assert "b" in str(err.value)

    opened = []
    b_fo = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_transport(partial_reply)),
        fail_open=lambda e, q: (opened.append(e), {"a": None, "b": {"type": "noul", "noul": 0.5}})[1],
    )
    res = b_fo.decide("s", qs)
    assert len(opened) == 1 and isinstance(opened[0], C.ServerError) and opened[0].status == 200
    assert res["a"] is None
    assert res["b"]["probabilities"] == {"true": 0.5, "false": 0.5}

    async def go():
        async with C.AsyncBasal("http://basal", http=httpx.AsyncClient(transport=_transport(partial_reply))) as a:
            with pytest.raises(C.ServerError) as aerr:
                await a.decide("s", qs)
            assert aerr.value.status == 200
            assert "b" in str(aerr.value)

        aopened = []
        async with C.AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=_transport(partial_reply)),
            fail_open=lambda e, q: (aopened.append(e), {"b": None})[1],
        ) as a_fo:
            ares = await a_fo.decide("s", qs)
            assert len(aopened) == 1 and isinstance(aopened[0], C.ServerError)
            assert ares == {"a": None, "b": None}

    asyncio.run(go())


def test_single_question_methods_missing_answer_trigger_fail_open():
    empty_reply = {"model": "m", "answers": {}}

    b = C.Basal("http://basal", http=httpx.Client(transport=_transport(empty_reply)))
    for fn in (
        lambda: b.choice("s", "Pick?", ["x", "y"]),
        lambda: b.yes_no("s", "Ok?"),
        lambda: b.score("s", "Rate?", ["low", "high"]),
    ):
        with pytest.raises(C.ServerError) as err:
            fn()
        assert err.value.status == 200

    b_fo = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_transport(empty_reply)),
        fail_open=lambda e, q: {"q": None},
    )
    assert b_fo.choice("s", "Pick?", ["x", "y"]) is None
    assert b_fo.yes_no("s", "Ok?") is None
    assert b_fo.score("s", "Rate?", ["low", "high"]) is None

    async def go():
        async with C.AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=_transport(empty_reply)),
            fail_open=lambda e, q: {"q": None},
        ) as a_fo:
            assert await a_fo.choice("s", "Pick?", ["x", "y"]) is None
            assert await a_fo.yes_no("s", "Ok?") is None
            assert await a_fo.score("s", "Rate?", ["low", "high"]) is None

    asyncio.run(go())


def test_decide_allows_none_value_for_ask_if_skipped_question():
    reply = {"model": "m", "answers": {"q": None}}
    called = []
    b = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_transport(reply)),
        fail_open=lambda e, q: (called.append(e), {"q": {"type": "noul", "noul": 0.1}})[1],
    )
    assert b.decide("s", {"q": C.yes_no("Skipped?")}) == {"q": None}
    assert b.yes_no("s", "Skipped?") is None
    assert called == []

    async def go():
        async with C.AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=_transport(reply)),
            fail_open=lambda e, q: (called.append(e), {"q": {"type": "noul", "noul": 0.1}})[1],
        ) as a:
            assert await a.decide("s", {"q": C.yes_no("Skipped?")}) == {"q": None}
            assert await a.yes_no("s", "Skipped?") is None

    asyncio.run(go())
    assert called == []


def test_invalid_per_call_fail_open_raises_before_request_even_on_200():
    ok_reply = {"model": "m", "answers": {"q": {"type": "noul", "noul": 0.8}}}
    sync_calls = []
    b = C.Basal("http://basal", http=httpx.Client(transport=_transport(ok_reply, sync_calls)))
    for bad in ("nope", 123, True, {}):
        with pytest.raises(TypeError, match="fail_open"):
            b.decide("s", {"q": C.yes_no("Ok?")}, fail_open=bad)
    assert sync_calls == []

    async_calls = []

    async def go():
        async with C.AsyncBasal("http://basal", http=httpx.AsyncClient(transport=_transport(ok_reply, async_calls))) as a:
            for bad in ("nope", 123, True, {}):
                with pytest.raises(TypeError, match="fail_open"):
                    await a.decide("s", {"q": C.yes_no("Ok?")}, fail_open=bad)

    asyncio.run(go())
    assert async_calls == []


def test_presets_level_rejects_non_ascii_digits():
    assert presets._level({"probabilities": {"²": 1.0}}) is None
    assert presets._level({"probabilities": {"٣": 0.9, "0": 0.1}}) is None
    assert presets._level({"probabilities": {"0": 0.2, "1": 0.8}}) == 1

    g = presets.guard({"severity": {"probabilities": {"²": 1.0}}}, expect=["severity"])
    assert g["action"] == "review"
    assert g["checks"]["severity"]["why"] == "malformed answer"

    r = presets.route({
        "intent": {"choice": "billing", "confidence": 0.9},
        "complexity": {"probabilities": {"²": 1.0}},
    })
    assert r == {"route": "human", "why": "malformed answer"}


def test_client_docstring_matches_list_criteria_behavior():
    doc = C.__doc__ or ""
    assert "{key: null}" not in doc
    assert "unchanged as a list" in doc
