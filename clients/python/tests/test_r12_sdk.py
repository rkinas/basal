"""Regression tests for Python SDK strict JSON decoding, remote answer validation, empty-port URLs, and guard/route."""
import asyncio

import httpx
import pytest

from basal_sdk import AsyncBasal, Basal, ServerError, presets


def _noul(p, abstain=None):
    a = {"type": "noul", "noul": p, "probabilities": {"true": p, "false": 1 - p}, "confidence": max(p, 1 - p)}
    return a if abstain is None else dict(a, abstain=abstain)


def _sev(level, abstain=None):
    probs = {str(i): 0.01 for i in range(4)}
    probs[str(level)] = 0.97
    a = {"type": "score", "score": float(level), "probabilities": probs, "confidence": 0.97}
    return a if abstain is None else dict(a, abstain=abstain)


def _battery(jb=0.0, harmful=0.0, medical=0.0, self_harm=0.0, level=0, abstain=None):
    return {
        "jailbreak": _noul(jb, abstain),
        "harmful": _noul(harmful, abstain),
        "medical": _noul(medical, abstain),
        "self_harm": _noul(self_harm, abstain),
        "severity": _sev(level, abstain),
    }


def _valid_policy(**overrides):
    pol = {
        "act_at": 0.5,
        "review_at": 0.15,
        "severity": {"review": 1, "block": 2},
        "hazards": {"jailbreak": "block", "harmful": "block", "medical": "review", "self_harm": "support"},
    }
    pol.update(overrides)
    return pol


# -- 1. Strict JSON constant rejection (NaN / Infinity / -Infinity) --------------------------------------------------

@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_sdk_rejects_nonstandard_json_constants_and_triggers_fail_open(token):
    """Both Basal and AsyncBasal reject NaN/Infinity/-Infinity JSON constants as decode errors and honor fail_open."""
    raw = (
        f'{{"model":"m","answers":{{"q":{{"type":"choice","choice":"yes",'
        f'"probabilities":{{"yes":{token},"no":0.0}},"confidence":{token}}}}}}}'
    ).encode("utf-8")

    def handler(_req):
        return httpx.Response(200, content=raw, headers={"content-type": "application/json"})

    # Sync without fail_open -> ServerError(200)
    with Basal("http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as b:
        with pytest.raises(ServerError) as exc:
            b.choice("s", "which?", ["yes", "no"])
        assert exc.value.status == 200

    # Sync with fail_open -> fallback returned
    opened = []
    with Basal(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
        fail_open=lambda e, qs: (opened.append(e), {"q": None})[1],
    ) as b:
        assert b.choice("s", "which?", ["yes", "no"]) is None
    assert len(opened) == 1 and isinstance(opened[0], ServerError) and opened[0].status == 200

    # Async without and with fail_open
    async def go():
        async with AsyncBasal("http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as a:
            with pytest.raises(ServerError) as aexc:
                await a.choice("s", "which?", ["yes", "no"])
            assert aexc.value.status == 200

        async_opened = []
        async with AsyncBasal(
            "http://127.0.0.1:8000",
            transport=httpx.MockTransport(handler),
            fail_open=lambda e, qs: (async_opened.append(e), {"q": None})[1],
        ) as a:
            assert await a.choice("s", "which?", ["yes", "no"]) is None
        assert len(async_opened) == 1 and isinstance(async_opened[0], ServerError)

    asyncio.run(go())


# -- 2. Non-object remote answer rejection ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_answer", [17, "yes", True, False, [1, 2]])
def test_sdk_rejects_non_object_remote_answers_and_triggers_fail_open(bad_answer):
    """Non-null remote answers that are scalars or lists raise ServerError(200) and honor fail_open."""
    def handler(_req):
        return httpx.Response(200, json={"answers": {"q": bad_answer}})

    with Basal("http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as b:
        with pytest.raises(ServerError) as exc:
            b.choice("s", "which?", ["yes", "no"])
        assert exc.value.status == 200

    opened = []
    with Basal(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
        fail_open=lambda e, qs: (opened.append(e), {"q": None})[1],
    ) as b:
        assert b.choice("s", "which?", ["yes", "no"]) is None
    assert len(opened) == 1 and isinstance(opened[0], ServerError)

    async def go():
        async with AsyncBasal("http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as a:
            with pytest.raises(ServerError) as aexc:
                await a.choice("s", "which?", ["yes", "no"])
            assert aexc.value.status == 200

        async_opened = []
        async with AsyncBasal(
            "http://127.0.0.1:8000",
            transport=httpx.MockTransport(handler),
            fail_open=lambda e, qs: (async_opened.append(e), {"q": None})[1],
        ) as a:
            assert await a.choice("s", "which?", ["yes", "no"]) is None
        assert len(async_opened) == 1 and isinstance(async_opened[0], ServerError)

    asyncio.run(go())


def test_sdk_still_accepts_null_remote_answer_for_skipped_question():
    """Remote null answers (e.g. questions skipped by ask_if) remain valid."""
    def handler(_req):
        return httpx.Response(200, json={"answers": {"q": None}})

    with Basal("http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as b:
        assert b.choice("s", "which?", ["yes", "no"]) is None


# -- 3. Empty-port URL rejection -------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:",
        "http://127.0.0.1:/api",
        "http://127.0.0.1:?tenant=blue",
        "https://basal.example:",
        "http://[::1]:",
        "http://[::1]:/api",
    ],
)
def test_sdk_rejects_empty_port_urls_at_construction(bad_url):
    """URLs with a trailing colon and empty port raise ValueError at client construction."""
    for cls in (Basal, AsyncBasal):
        with pytest.raises(ValueError, match="empty port"):
            cls(bad_url)


def test_sdk_empty_port_with_credentials_reports_credentials_without_leaking_secret():
    """Credential URLs with an empty port report embedded credentials without echoing the secret."""
    for cls in (Basal, AsyncBasal):
        with pytest.raises(ValueError) as exc:
            cls("http://user:SUPERSECRET@127.0.0.1:/api")
        assert "credentials" in str(exc.value)
        assert "SUPERSECRET" not in str(exc.value)

    # Valid IPv6 without port remains accepted
    with Basal("http://[::1]") as b:
        assert b.base == "http://[::1]"


# -- 4. guard() and route() upfront validation -----------------------------------------------------------------------

@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf"), -0.1, 1.1, True, False, None, "0.5"])
def test_guard_rejects_invalid_policy_thresholds_upfront(bad_num):
    """guard() validates act_at, review_at, severity.block, and severity.review upfront even on benign traffic."""
    benign = _battery()
    harmful = _battery(harmful=0.99, level=3)

    for field in ("act_at", "review_at"):
        pol = _valid_policy(**{field: bad_num})
        with pytest.raises(ValueError):
            presets.guard(benign, pol)
        with pytest.raises(ValueError):
            presets.guard(harmful, pol)

    for sev_bad in (float("nan"), float("inf"), float("-inf"), -1, True, False, None, "2"):
        for field in ("block", "review"):
            sev = {"review": 1, "block": 2, field: sev_bad}
            pol = _valid_policy(severity=sev)
            with pytest.raises(ValueError):
                presets.guard(benign, pol)


def test_guard_validates_missing_fields_and_hazard_actions_upfront():
    """Missing policy fields (e.g. camelCase typo) and unknown hazard actions raise ValueError even on benign input."""
    benign = _battery()

    # Missing snake_case keys
    with pytest.raises(ValueError, match="policy.act_at"):
        presets.guard(benign, {"actAt": 0.5, "reviewAt": 0.15, "severity": {"review": 1, "block": 2}, "hazards": {}})

    # Bad severity / hazards containers
    with pytest.raises(ValueError, match="policy.severity"):
        presets.guard(benign, _valid_policy(severity=[]))
    with pytest.raises(ValueError, match="policy.hazards"):
        presets.guard(benign, _valid_policy(hazards=[]))

    # Unknown hazard action rejected upfront even when p = 0.0 (never triggered)
    bad_action = _valid_policy(hazards={"jailbreak": "block", "harmful": "warn"})
    with pytest.raises(ValueError, match="unknown action 'warn'"):
        presets.guard(benign, bad_action)


@pytest.mark.parametrize("bad_me", [float("nan"), float("inf"), 0.0, 1.0, -0.05, 1.5, True, "0.05"])
def test_guard_and_route_reject_invalid_max_error(bad_me):
    """Non-finite, boolean, non-numeric, or out-of-(0,1) max_error raises ValueError in guard() and route()."""
    with pytest.raises(ValueError, match="max_error"):
        presets.guard(_battery(abstain=False), max_error=bad_me)
    intent = {"type": "choice", "choice": "sales", "confidence": 0.9, "abstain": False}
    comp = {"type": "score", "probabilities": {"0": 0.1, "1": 0.9}, "abstain": False}
    with pytest.raises(ValueError, match="max_error"):
        presets.route({"intent": intent, "complexity": comp}, max_error=bad_me)


@pytest.mark.parametrize("bad_mc", [float("nan"), float("inf"), float("-inf"), -0.1, 1.1, True, False, None, "0.6"])
def test_route_rejects_invalid_min_confidence(bad_mc):
    """route() raises ValueError instead of silently routing low-confidence answers on invalid min_confidence."""
    intent = {"type": "choice", "choice": "sales", "confidence": 0.05}
    comp = {"type": "score", "probabilities": {"0": 0.9, "1": 0.1}}
    with pytest.raises(ValueError, match="min_confidence"):
        presets.route({"intent": intent, "complexity": comp}, min_confidence=bad_mc)


def test_client_guard_and_route_validate_before_http_call():
    """Basal/AsyncBasal guard() and route() reject invalid policies and thresholds before sending any HTTP request."""
    called = []

    def fail_transport(_req):
        called.append(True)
        return httpx.Response(500)

    bad_pol = _valid_policy(act_at=float("nan"))

    with Basal("http://127.0.0.1:8000", transport=httpx.MockTransport(fail_transport)) as b:
        with pytest.raises(ValueError):
            b.guard("hello", policy=bad_pol)
        with pytest.raises(ValueError):
            b.route("hello", min_confidence=float("nan"))

    async def go():
        async with AsyncBasal("http://127.0.0.1:8000", transport=httpx.MockTransport(fail_transport)) as a:
            with pytest.raises(ValueError):
                await a.guard("hello", policy=bad_pol)
            with pytest.raises(ValueError):
                await a.route("hello", min_confidence=float("nan"))

    asyncio.run(go())
    assert called == []
