"""Regression tests for Python SDK fail_open wire-key normalization and Retry-After 4-digit year handling."""
import asyncio

import httpx

from basal_sdk import client as C


def _fail_transport(status=503):
    return httpx.MockTransport(lambda req: httpx.Response(status, json={"error": "down"}))


def test_fail_open_normalizes_non_string_question_keys_to_wire_keys():
    """fail_open on non-string question keys returns JSON wire keys without ghost raw keys."""
    qs = {1: C.yes_no("One?"), False: C.yes_no("False?"), None: C.yes_no("Null?")}

    # fail_open returning wire-keyed partial answers
    b = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_fail_transport()),
        fail_open=lambda e, q: {"1": {"type": "noul", "noul": 0.4}},
    )
    ans = b.decide("s", qs)
    assert set(ans.keys()) == {"1", "false", "null"}
    assert all(type(k) is str for k in ans)
    assert ans["1"]["noul"] == 0.4
    assert ans["1"]["probabilities"] == {"true": 0.4, "false": 0.6}
    assert ans["false"] is None
    assert ans["null"] is None

    # fail_open returning empty dict defaults all wire keys to None
    b_empty = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_fail_transport()),
        fail_open=lambda e, q: {},
    )
    empty_ans = b_empty.decide("s", qs)
    assert empty_ans == {"1": None, "false": None, "null": None}
    assert all(type(k) is str for k in empty_ans)

    # fail_open returning raw non-string keys from questions also normalizes cleanly without duplicates
    b_raw = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_fail_transport()),
        fail_open=lambda e, q: {1: {"type": "noul", "noul": 0.6}, False: None},
    )
    raw_ans = b_raw.decide("s", qs)
    assert set(raw_ans.keys()) == {"1", "false", "null"}
    assert all(type(k) is str for k in raw_ans)
    assert raw_ans["1"]["noul"] == 0.6
    assert raw_ans["false"] is None
    assert raw_ans["null"] is None

    # AsyncBasal parity
    async def go():
        async with C.AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=_fail_transport()),
            fail_open=lambda e, q: {"1": {"type": "noul", "noul": 0.25}},
        ) as a:
            aans = await a.decide("s", qs)
            assert set(aans.keys()) == {"1", "false", "null"}
            assert all(type(k) is str for k in aans)
            assert aans["1"]["noul"] == 0.25
            assert aans["false"] is None
            assert aans["null"] is None

    asyncio.run(go())


def test_retry_after_four_digit_years_below_100_are_past_not_2000s():
    """4-digit years < 100 (e.g. 0030) must be treated as year 30 AD (0.0), not remapped to 2030."""
    for past_hdr in (
        "06 Nov 0030 08:49:37 GMT",
        "Sun, 06 Nov 0030 08:49:37 GMT",
        "Sun, 06-Nov-0030 08:49:37 GMT",
        "Sun Nov  6 08:49:37 0030",
        "Sun, 06 Nov 0000 08:49:37 GMT",
        "Sun, 06 Nov 0099 08:49:37 GMT",
    ):
        val = C._retry_after(httpx.Response(503, headers={"Retry-After": past_hdr}))
        assert val == 0.0, (past_hdr, val)

    # Invalid dates with 4-digit year < 100 are still rejected (None)
    for bad_hdr in (
        "Sun, 31 Feb 0030 08:49:37 GMT",
        "Sun, 06 Foo 0030 08:49:37 GMT",
        "Sun, 06 Nov 0030 25:00:00 GMT",
        "Foo Nov  6 08:49:37 0030",
        "Sun, 06-Nov 2030 08:49:37 GMT",
        "Sun, 06 Nov-2030 08:49:37 GMT",
    ):
        val = C._retry_after(httpx.Response(503, headers={"Retry-After": bad_hdr}))
        assert val is None, (bad_hdr, val)

    # 2-digit RFC 850 year still resolves into 20xx (positive wait for year 50 -> 2050)
    future_rfc850 = C._retry_after(httpx.Response(503, headers={"Retry-After": "Sunday, 06-Nov-50 08:49:37 GMT"}))
    assert future_rfc850 is not None and future_rfc850 > 0.0


def test_api_key_rejects_all_c0_and_del_control_chars_without_echoing():
    """Python _auth matches TS apiKey by eagerly rejecting all C0 (0x00-0x1F) and DEL (0x7F) control characters."""
    import pytest

    secret = "sk-very-secret-token"
    for ch in ("\x01", "\x07", "\x08", "\t", "\x0b", "\x0c", "\x1b", "\x1f", "\x7f"):
        bad = f"{secret}{ch}tail"
        for cls in (C.Basal, C.AsyncBasal):
            with pytest.raises(ValueError) as exc:
                cls("http://basal", api_key=bad)
            assert secret not in str(exc.value)
