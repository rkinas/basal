"""Regression tests for calibration order parsing, router gating/metrics, and prepared path handling."""
import asyncio
from fractions import Fraction
import json
import os
from pathlib import Path

import httpx
import numpy as np
import pytest
from starlette.testclient import TestClient

import basal.prepared as prepared_mod
import basal.router as router_mod
import basal.server as server_mod
from tests.test_router import BIG, FB, LLM, MID, SMALL, _choice, llm_reply


# -- 1. basal/server.py: _parse_order_value / calibration_orders -----------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    (np.int64(1), 1),
    (np.int32(2), 2),
    (np.uint8(3), 3),
    (np.float16(2.0), 2),
    (np.float32(1.0), 1),
    (np.float64(2.0), 2),
    (Fraction(2, 1), 2),
])
def test_parse_order_value_accepts_numeric_abc_and_returns_python_int(raw, expected):
    got_direct = server_mod._parse_order_value(raw)
    assert got_direct == expected and type(got_direct) is int
    got_top = server_mod.calibration_orders({"orders": raw})
    assert got_top == expected and type(got_top) is int
    got_fit = server_mod.calibration_orders({"fitted_on": {"orders": raw}})
    assert got_fit == expected and type(got_fit) is int


@pytest.mark.parametrize("bad", [
    np.bool_(True),
    np.bool_(False),
    True,
    False,
    np.int64(0),
    np.int32(-1),
    np.uint8(0),
    np.float32(0.0),
    np.float32(-1.0),
    np.float32(1.5),
    np.float32(float("inf")),
    np.float32(float("-inf")),
    np.float32(float("nan")),
    np.float64(1.5),
    np.float64(float("inf")),
    np.float64(float("nan")),
    Fraction(3, 2),
    Fraction(2**60 + 1, 2),
    Fraction(10**500, 1),
])
def test_parse_order_value_rejects_invalid_numeric_scalars(bad):
    with pytest.raises(ValueError):
        server_mod._parse_order_value(bad)
    with pytest.raises(ValueError):
        server_mod.calibration_orders({"orders": bad})


@pytest.mark.parametrize("raw,expected", [
    (" auto ", "auto"),
    ("\tauto\n", "auto"),
    (" 2le3 ", "2le3"),
    ("\n 2le10 \t", "2le10"),
    (" 2 ", 2),
])
def test_parse_order_value_strips_whitespace_before_matching(raw, expected):
    assert server_mod._parse_order_value(raw) == expected
    assert server_mod.calibration_orders({"orders": raw}) == expected
    assert server_mod.calibration_orders({"fitted_on": {"orders": raw}}) == expected


@pytest.mark.parametrize("bad", [
    "2le02",
    " 2le02 ",
    "2le00",
    "2le01",
    "2le010",
    " 2le1 ",
    " 2le0 ",
])
def test_parse_order_value_rejects_leading_zero_2le(bad):
    with pytest.raises(ValueError):
        server_mod._parse_order_value(bad)
    with pytest.raises(ValueError):
        server_mod.calibration_orders({"orders": bad})


def test_unvalidated_reason_whitespace_and_leading_zero_2le():
    assert server_mod.unvalidated_reason({"orders": " 2le3 "}, "C.json", "2le3") is None
    assert server_mod.unvalidated_reason({"orders": " auto "}, "C.json", "auto") is None
    assert server_mod.unvalidated_reason({"orders": "2le02"}, "C.json", "2le2") is not None


# -- 2. basal/router.py: depends_on gating, stale dep error rescue, metrics _count -----------------------------------


def test_depends_on_only_is_detected_by_gated_and_ordered_by_gate_order():
    req = {
        "state": "Doc",
        "questions": {
            "q1": {"type": "choice", "criteria": ["a", "b"]},
            "q2": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q1"]},
            "q3": {"type": "choice", "criteria": ["u", "v"], "depends_on": ["q2"]},
        },
    }
    assert router_mod.gated(req) is True
    assert router_mod.gate_order(req["questions"]) == [("q2", {}), ("q3", {})]

    # Mixed depends_on + ask_if in reverse insertion order: topological order puts q2 before q3
    mixed = {
        "q3": {"type": "choice", "criteria": ["u", "v"], "ask_if": {"q2": ["x"]}},
        "q2": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q1", "q1"]},
        "q1": {"type": "choice", "criteria": ["a", "b"]},
    }
    assert router_mod.gate_order(mixed) == [("q2", {}), ("q3", {"q2": ["x"]})]

    # Cycle via depends_on returns []
    cyclic = {
        "a": {"type": "choice", "depends_on": ["b"]},
        "b": {"type": "choice", "depends_on": ["a"]},
    }
    assert router_mod.gate_order(cyclic) == []


def test_depends_on_without_ask_if_propagates_error_under_blend():
    """Under --blend + errors=per_question, a depends_on-only child (no ask_if) must fail when its parent fails,
    including transitively, and preserve its answer when its parent succeeds."""
    # Case 1: both SMALL and MID fail q1; MID answers ungated q2 (depends_on q1) and q3 (depends_on q2)
    def handler_both_fail(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "q1": {"error": "small invalid q1", "code": "INVALID_REQUEST"},
                    "q2": {"error": "question 'q2': depends on question 'q1', which has an error", "code": "INVALID_REQUEST"},
                    "q3": {"error": "question 'q3': depends on question 'q2', which has an error", "code": "INVALID_REQUEST"},
                },
                "usage": {"errors": ["q1", "q2", "q3"]},
                "trace": {
                    "q1": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                           "action": "error", "reason": "small invalid q1"},
                    "q2": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                           "action": "error", "reason": "question 'q2': depends on question 'q1', which has an error"},
                    "q3": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                           "action": "error", "reason": "question 'q3': depends on question 'q2', which has an error"},
                },
            })
        ans, errs = {}, []
        for q in qs:
            if q == "q1":
                ans[q] = {"error": "mid invalid q1", "code": "INVALID_REQUEST"}
                errs.append(q)
            else:
                ans[q] = _choice({"x": 0.9, "y": 0.1})
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": errs}})

    rt1 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_both_fail),
                            blend=[([MID], 0.5)], blend_weight=0.5)
    body = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "q1": {"type": "choice", "criteria": ["a", "b"]},
            "q2": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q1"]},
            "q3": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q2"]},
        },
    }
    with TestClient(router_mod.app(rt1, poll_s=60)) as cl:
        asyncio.run(rt1.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        d = r.json()

    assert d["answers"]["q1"]["code"] == "INVALID_REQUEST"
    assert d["answers"]["q2"] == {
        "error": "question 'q2': depends on question 'q1', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert d["answers"]["q3"] == {
        "error": "question 'q3': depends on question 'q2', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert set(d["usage"]["errors"]) == {"q1", "q2", "q3"}
    assert "skipped" not in d["usage"]
    assert d["trace"]["q2"]["action"] == "error"
    assert d["trace"]["q2"]["reason"] == "question 'q2': depends on question 'q1', which has an error"
    assert d["trace"]["q3"]["action"] == "error"
    assert d["trace"]["q3"]["reason"] == "question 'q3': depends on question 'q2', which has an error"

    # Case 2: zero-weight SMALL answers q1 and q2; positive-weight MID fails q1 and answers q2 -> q2 fails
    def handler_zero_weight_fails(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {"q1": _choice({"a": 0.9, "b": 0.1}), "q2": _choice({"x": 0.9, "y": 0.1})},
                "usage": {},
                "trace": {
                    "q1": {"action": "answer", "chosen": "a"},
                    "q2": {"action": "answer", "chosen": "x"},
                },
            })
        ans, errs = {}, []
        for q in qs:
            if q == "q1":
                ans[q] = {"error": "mid prompt over context", "code": "INVALID_REQUEST"}
                errs.append(q)
            else:
                ans[q] = _choice({"x": 0.8, "y": 0.2})
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": errs}})

    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_zero_weight_fails),
                            blend=[([MID], 1.0)], blend_weight=0.0)
    body2 = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "q1": {"type": "choice", "criteria": ["a", "b"]},
            "q2": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q1"]},
        },
    }
    with TestClient(router_mod.app(rt2, poll_s=60)) as cl:
        asyncio.run(rt2.poll())
        r2 = cl.post("/v1/systemone", json=body2)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()

    assert d2["answers"]["q1"] == {"error": "mid prompt over context", "code": "INVALID_REQUEST"}
    assert d2["answers"]["q2"] == {
        "error": "question 'q2': depends on question 'q1', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert set(d2["usage"]["errors"]) == {"q1", "q2"}
    assert "skipped" not in d2["usage"]
    assert d2["trace"]["q2"]["action"] == "error"

    # Case 3: parent succeeds -> depends_on-only child preserves its blended answer cleanly
    def handler_ok(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        p_q1 = {"a": 0.9, "b": 0.1} if base == SMALL else {"a": 0.7, "b": 0.3}
        p_q2 = {"x": 0.8, "y": 0.2} if base == SMALL else {"x": 0.6, "y": 0.4}
        ans = {q: _choice(p_q1 if q == "q1" else p_q2) for q in qs}
        return httpx.Response(200, json={"model": "model-" + req.url.host, "answers": ans, "usage": {}})

    rt3 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_ok),
                            blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt3, poll_s=60)) as cl:
        asyncio.run(rt3.poll())
        r3 = cl.post("/v1/systemone", json=body2)
        assert r3.status_code == 200, r3.text
        d3 = r3.json()

    assert d3["answers"]["q1"]["choice"] == "a"
    assert d3["answers"]["q2"]["choice"] == "x"
    assert d3["answers"]["q2"]["probabilities"]["x"] == pytest.approx(0.7)
    assert "errors" not in d3["usage"]
    assert "skipped" not in d3["usage"]


def test_stale_dep_error_cleared_when_blend_rescues_parent_reask_and_skip():
    """When main fails q1 and writes a dependency error on non-blendable gated child q2, and --blend rescues q1:
    - if q2's gate passes, q2 is cleared from usage.errors and re-asked;
    - if q2's gate fails, q2 is cleared from usage.errors and skipped (null + usage.skipped)."""
    def make_handler(mid_q1_probs, calls):
        def handler(req):
            base = f"{req.url.scheme}://{req.url.host}"
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            qs = json.loads(req.content)["questions"]
            calls.append((base, sorted(qs)))
            if base == SMALL:
                if "q1" in qs:
                    return httpx.Response(200, json={
                        "model": "model-small",
                        "answers": {
                            "q1": {"error": "small prompt over context", "code": "INVALID_REQUEST"},
                            "q2": {"error": "question 'q2': depends on question 'q1', which has an error",
                                   "code": "INVALID_REQUEST"},
                        },
                        "usage": {"errors": ["q1", "q2"]},
                        "trace": {
                            "q1": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                                   "action": "error", "reason": "small prompt over context"},
                            "q2": {"candidates": None, "probabilities": None, "chosen": None, "threshold": None,
                                   "action": "error",
                                   "reason": "question 'q2': depends on question 'q1', which has an error"},
                        },
                    })
                # Re-ask of ungated non-blendable multi question q2
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {
                        "q2": {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}},
                    },
                    "usage": {},
                    "trace": {"q2": {"action": "answer", "chosen": ["L1"], "reason": "re-asked multi"}},
                })
            # MID rescues q1
            return httpx.Response(200, json={
                "model": "model-mid",
                "answers": {"q1": _choice(mid_q1_probs)},
                "usage": {},
            })
        return handler

    req_body = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "q1": {"type": "choice", "criteria": ["yes", "no"]},
            "q2": {"type": "multi", "criteria": {"L1": "Label 1", "L2": "Label 2"}, "ask_if": {"q1": ["yes"]}},
        },
    }

    # Subcase A: MID rescues q1 to "yes" -> gate passes -> q2 re-asked and answered!
    calls_pass = []
    rt_pass = router_mod.Router([SMALL], transport=httpx.MockTransport(make_handler({"yes": 0.9, "no": 0.1}, calls_pass)),
                                blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt_pass, poll_s=60)) as cl:
        asyncio.run(rt_pass.poll())
        r = cl.post("/v1/systemone", json=req_body)
        assert r.status_code == 200, r.text
        d = r.json()
    assert d["answers"]["q1"]["choice"] == "yes"
    assert d["answers"]["q2"] == {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}
    assert "errors" not in d["usage"]
    assert "skipped" not in d["usage"]
    assert d["trace"]["q2"]["action"] == "answer"
    assert (SMALL, ["q2"]) in calls_pass

    # Subcase B: MID rescues q1 to "no" -> gate fails -> q2 skipped (null + usage.skipped), NOT re-asked!
    calls_fail = []
    rt_fail = router_mod.Router([SMALL], transport=httpx.MockTransport(make_handler({"yes": 0.1, "no": 0.9}, calls_fail)),
                                blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt_fail, poll_s=60)) as cl:
        asyncio.run(rt_fail.poll())
        r2 = cl.post("/v1/systemone", json=req_body)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
    assert d2["answers"]["q1"]["choice"] == "no"
    assert d2["answers"]["q2"] is None
    assert "errors" not in d2["usage"]
    assert d2["usage"]["skipped"] == ["q2"]
    assert d2["trace"]["q2"]["action"] == "skip"
    assert (SMALL, ["q2"]) not in calls_fail


def test_stale_dep_error_depends_on_only_chained_own_error_and_partial_rescue():
    """Cover depends_on-only non-blendable rescue, chained grandchildren, preserving a child's own error,
    and multi-parent partial rescue."""
    # (a) depends_on-only non-blendable child rescued and re-asked
    def handler_dep_only(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            if "q1" in qs:
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {
                        "q1": {"error": "small failed q1", "code": "INVALID_REQUEST"},
                        "q2": {"error": "question 'q2': depends on question 'q1', which has an error",
                               "code": "INVALID_REQUEST"},
                    },
                    "usage": {"errors": ["q1", "q2"]},
                })
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {"q2": {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.85, "L2": 0.15}}},
                "usage": {},
            })
        return httpx.Response(200, json={"model": "model-mid", "answers": {"q1": _choice({"yes": 0.9, "no": 0.1})},
                                         "usage": {}})

    rt_a = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_dep_only),
                             blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt_a, poll_s=60)) as cl:
        asyncio.run(rt_a.poll())
        ra = cl.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "q1": {"type": "choice", "criteria": ["yes", "no"]},
                "q2": {"type": "multi", "criteria": {"L1": "Label 1", "L2": "Label 2"}, "depends_on": ["q1"]},
            },
        })
        assert ra.status_code == 200, ra.text
        da = ra.json()
    assert da["answers"]["q2"]["selected"] == ["L1"]
    assert "errors" not in da["usage"] and "skipped" not in da["usage"]

    # (b) Child's OWN error is preserved even when parent is rescued; partial multi-parent rescue keeps error naming
    # the still-failed parent
    def handler_own_and_partial(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "p1": {"error": "small failed p1", "code": "INVALID_REQUEST"},
                    "p2": {"error": "small failed p2", "code": "INVALID_REQUEST"},
                    "own_err": {"error": "question 'own_err': invalid labels", "code": "INVALID_REQUEST"},
                    "two_parents": {"error": "question 'two_parents': depends on question 'p1', which has an error",
                                    "code": "INVALID_REQUEST"},
                },
                "usage": {"errors": ["p1", "p2", "own_err", "two_parents"]},
            })
        # MID rescues p1, still fails p2
        ans, errs = {}, []
        for q in qs:
            if q == "p1":
                ans[q] = _choice({"yes": 0.9, "no": 0.1})
            elif q == "p2":
                ans[q] = {"error": "mid failed p2", "code": "INVALID_REQUEST"}
                errs.append(q)
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": errs}})

    rt_b = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_own_and_partial),
                             blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt_b, poll_s=60)) as cl:
        asyncio.run(rt_b.poll())
        rb = cl.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "p1": {"type": "choice", "criteria": ["yes", "no"]},
                "p2": {"type": "choice", "criteria": ["yes", "no"]},
                "own_err": {"type": "multi", "criteria": {"L1": "Label 1"}, "ask_if": {"p1": ["yes"]}},
                "two_parents": {"type": "multi", "criteria": {"L1": "Label 1"},
                                "ask_if": {"p1": ["yes"], "p2": ["yes"]}},
            },
        })
        assert rb.status_code == 200, rb.text
        db = rb.json()
    assert db["answers"]["p1"]["choice"] == "yes"
    assert db["answers"]["own_err"] == {"error": "question 'own_err': invalid labels", "code": "INVALID_REQUEST"}
    assert db["answers"]["two_parents"] == {
        "error": "question 'two_parents': depends on question 'p2', which has an error",
        "code": "INVALID_REQUEST",
    }
    assert set(db["usage"]["errors"]) == {"p2", "own_err", "two_parents"}

    # (c) Chained ask_if grandchildren both carrying stale dep errors are re-asked in order after parent rescue
    def handler_chained(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            if "q1" in qs:
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {
                        "q1": {"error": "small failed q1", "code": "INVALID_REQUEST"},
                        "q2": {"error": "question 'q2': depends on question 'q1', which has an error",
                               "code": "INVALID_REQUEST"},
                        "q3": {"error": "question 'q3': depends on question 'q2', which has an error",
                               "code": "INVALID_REQUEST"},
                    },
                    "usage": {"errors": ["q1", "q2", "q3"]},
                })
            if "q2" in qs:
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {"q2": _choice({"a": 0.9, "b": 0.1})},
                    "usage": {},
                })
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {"q3": {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}},
                "usage": {},
            })
        # MID rescues q1 to "yes", fails q2 with 503 on initial blend pass (or answers q2 if re-asked)
        ans, errs = {}, []
        for q in qs:
            if q == "q1":
                ans[q] = _choice({"yes": 0.9, "no": 0.1})
            elif q == "q2":
                ans[q] = {"error": "mid unavailable", "code": "SERVICE_UNAVAILABLE"}
                errs.append(q)
        return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {"errors": errs}})

    rt_c = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_chained),
                             blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt_c, poll_s=60)) as cl:
        asyncio.run(rt_c.poll())
        rc = cl.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "q1": {"type": "choice", "criteria": ["yes", "no"]},
                "q2": {"type": "choice", "criteria": ["a", "b"], "ask_if": {"q1": ["yes"]}},
                "q3": {"type": "multi", "criteria": {"L1": "Label 1", "L2": "Label 2"}, "ask_if": {"q2": ["a"]}},
            },
        })
        assert rc.status_code == 200, rc.text
        dc = rc.json()
    assert dc["answers"]["q1"]["choice"] == "yes"
    assert dc["answers"]["q2"]["choice"] == "a"
    assert dc["answers"]["q3"]["selected"] == ["L1"]
    assert "errors" not in dc["usage"] and "skipped" not in dc["usage"]


def test_count_excludes_ask_if_errored_questions_independently():
    """_count() excludes errored questions (usage.errors) from cascade and fallback metrics even without depends_on."""
    rt = router_mod.Router([SMALL], escalate=[MID], below=0.8, fallback=dict(FB, below=0.7))
    tally = {
        "cascade": {"p": ("escalated", 2), "c": ("escalated", 2), "d": ("first", 1), "u": ("escalated", 2)},
        "fallback": [("c", "answered"), ("u", "error")],
    }
    content = json.dumps({
        "answers": {
            "p": {"error": "p failed", "code": "INVALID_REQUEST"},
            "c": {"error": "question 'c': depends on question 'p', which has an error", "code": "INVALID_REQUEST"},
            "d": None,
            "u": _choice({"a": 0.9, "b": 0.1}),
        },
        "usage": {"errors": ["p", "c"], "skipped": ["d"]},
    }).encode()
    rt._count(tally, content)
    assert rt.answered == {"first": 0, "escalated": 1}
    assert rt.by_level == {1: 0, 2: 1}
    assert rt.fallback_counts["answered"] == 0
    assert rt.fallback_counts["error"] == 1


def test_count_excludes_errored_gated_questions_from_metrics():
    """Failed gated questions (in usage.errors) must be excluded from self.answered, self.by_level, and
    self.fallback_counts in _count(), matching resp['cascade'] and resp['fallback']."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if base == LLM.rsplit("/", 1)[0]:
            return httpx.Response(200, json=llm_reply("B"))
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "p": _choice({"a": 0.6, "b": 0.4}),
                    "c": _choice({"x": 0.55, "y": 0.45}),
                    "d": _choice({"x": 0.95, "y": 0.05}),
                    "u": _choice({"a": 0.55, "b": 0.45}),
                },
                "usage": {},
            })
        if base == MID:
            ans = {}
            for q in qs:
                if q == "p":
                    ans[q] = _choice({"a": 0.9, "b": 0.1})
                elif q == "c":
                    ans[q] = _choice({"x": 0.6, "y": 0.4})  # still below fallback 0.7 -> goes to fallback
                elif q == "u":
                    ans[q] = _choice({"a": 0.95, "b": 0.05})
            return httpx.Response(200, json={"model": "model-mid", "answers": ans, "usage": {}})
        # BIG (sole positive-weight blend pool) fails p, succeeds on c, d, u
        ans, errs = {}, []
        for q in qs:
            if q == "p":
                ans[q] = {"error": "big prompt over context", "code": "INVALID_REQUEST"}
                errs.append(q)
            elif q == "c":
                ans[q] = _choice({"x": 0.55, "y": 0.45})  # still below fallback 0.7 -> goes to fallback!
            elif q == "d":
                ans[q] = _choice({"x": 0.95, "y": 0.05})
            elif q == "u":
                ans[q] = _choice({"a": 0.95, "b": 0.05})
        return httpx.Response(200, json={"model": "model-big", "answers": ans, "usage": {"errors": errs}})

    rt = router_mod.Router(
        [SMALL],
        transport=httpx.MockTransport(handler),
        escalate=[MID],
        below=0.8,
        blend=[([BIG], 1.0)],
        blend_weight=0.0,
        fallback=dict(FB, below=0.7),
    )
    body = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b"]},
            "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["a"]}},
            "d": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["p"]},
            "u": {"type": "choice", "criteria": ["a", "b"]},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        data = r.json()
        metrics_text = cl.get("/metrics").text

    assert set(data["usage"]["errors"]) == {"p", "c", "d"}
    assert data["answers"]["u"]["choice"] == "a"
    assert data["cascade"]["escalated"] == ["u"]
    assert data["fallback"]["asked"] == [] and data["fallback"]["answered"] == []
    assert rt.answered == {"first": 0, "escalated": 1}
    assert rt.by_level == {1: 0, 2: 1}
    assert sum(rt.fallback_counts.values()) == 0
    assert 'basal_router_answers_total{answered_by="first"} 0' in metrics_text
    assert 'basal_router_answers_total{answered_by="escalated"} 1' in metrics_text
    assert 'basal_router_fallback_total{result="answered"} 0' in metrics_text


def test_is_dep_error_requires_exact_propagated_message_and_preserves_own_validation_error():
    """A question's own INVALID_REQUEST error whose text happens to mention 'depends on question ..., which has an
    error' must not be misclassified as a stale dependency-propagated error and cleared."""
    tricky_msg = "question 'q2': custom rule 'depends on question X, which has an error' is invalid"
    assert router_mod._is_dep_error(
        "q2", {"error": tricky_msg, "code": "INVALID_REQUEST"}, ["q1"]
    ) is False
    assert router_mod._is_dep_error(
        "q2", {"error": "question 'q2': depends on question 'other', which has an error", "code": "INVALID_REQUEST"},
        ["q1"],
    ) is False
    assert router_mod._is_dep_error(
        "q2", {"error": "question 'q2': depends on question 'q1', which has an error", "code": "INVALID_REQUEST"},
        ["q1"],
    ) is True

    calls = []

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        calls.append((base, sorted(qs)))
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {
                    "q1": _choice({"yes": 0.9, "no": 0.1}),
                    "q2": {"error": tricky_msg, "code": "INVALID_REQUEST"},
                },
                "usage": {"errors": ["q2"]},
            })
        return httpx.Response(200, json={
            "model": "model-mid",
            "answers": {"q1": _choice({"yes": 0.8, "no": 0.2})},
            "usage": {},
        })

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                           blend=[([MID], 0.5)], blend_weight=0.5)
    body = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "q1": {"type": "choice", "criteria": ["yes", "no"]},
            "q2": {"type": "multi", "criteria": {"L1": "a", "L2": "b"}, "ask_if": {"q1": ["yes"]}},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        d = r.json()

    assert d["answers"]["q2"] == {"error": tricky_msg, "code": "INVALID_REQUEST"}
    assert d["usage"]["errors"] == ["q2"]
    assert (SMALL, ["q2"]) not in calls


def test_gates_reopens_valid_gated_question_when_unrelated_cycle_failed_per_question():
    """Under errors=per_question, a failed self-dependent or cyclic question must not abort gate_order() and prevent
    unrelated ask_if questions from being reopened after a blend/cascade changes their parent."""
    calls = []

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        calls.append((base, sorted(qs)))
        if base == SMALL:
            if "q0" in qs:
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {
                        "q0": _choice({"yes": 0.2, "no": 0.8}),
                        "q1": None,
                        "q_self": {"error": "question 'q_self': ask_if / depends_on forms a cycle",
                                   "code": "INVALID_REQUEST"},
                        "q_a": {"error": "question 'q_a': ask_if / depends_on forms a cycle",
                                "code": "INVALID_REQUEST"},
                        "q_b": {"error": "question 'q_b': ask_if / depends_on forms a cycle",
                                "code": "INVALID_REQUEST"},
                    },
                    "usage": {"skipped": ["q1"], "errors": ["q_self", "q_a", "q_b"]},
                })
            # Re-ask of q1 after blend flips q0 -> yes
            return httpx.Response(200, json={
                "model": "model-small",
                "answers": {"q1": {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}},
                "usage": {},
            })
        # MID strongly flips q0 to "yes"
        return httpx.Response(200, json={
            "model": "model-mid",
            "answers": {
                "q0": _choice({"yes": 0.99, "no": 0.01}),
                "q_self": {"error": "question 'q_self': ask_if / depends_on forms a cycle", "code": "INVALID_REQUEST"},
                "q_a": {"error": "question 'q_a': ask_if / depends_on forms a cycle", "code": "INVALID_REQUEST"},
                "q_b": {"error": "question 'q_b': ask_if / depends_on forms a cycle", "code": "INVALID_REQUEST"},
            },
            "usage": {"errors": ["q_self", "q_a", "q_b"]},
        })

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                           blend=[([MID], 0.8)], blend_weight=0.2)
    body = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "q0": {"type": "choice", "criteria": ["yes", "no"]},
            "q1": {"type": "multi", "criteria": {"L1": "a", "L2": "b"}, "ask_if": {"q0": ["yes"]}},
            "q_self": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["q_self"]},
            "q_a": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["q_b"]},
            "q_b": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["q_a"]},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        d = r.json()

    assert d["answers"]["q0"]["choice"] == "yes"
    assert d["answers"]["q1"] == {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}
    assert set(d["usage"]["errors"]) == {"q_self", "q_a", "q_b"}
    assert "skipped" not in d["usage"]
    assert (SMALL, ["q1"]) in calls


def test_gates_reopens_valid_gate_when_dep_errored_nodes_form_cycle_or_self_loop():
    """When Server.decide_each propagates an upstream error onto cyclic/self-looping dependents (so _is_dep_error is
    True on those cycle nodes), Router._gates must still peel the failed cycle and reopen unrelated valid gates."""
    for variant, extra_qs, extra_ans, extra_errs in [
        (
            "dep_errored_cycle",
            {
                "q_a": {"type": "choice", "criteria": ["only_one"]},
                "q_b": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q_a", "q_c"]},
                "q_c": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q_b"]},
            },
            {
                "q_a": {"error": "question 'q_a': choice needs at least 2 criteria", "code": "INVALID_REQUEST"},
                "q_b": {"error": "question 'q_b': depends on question 'q_a', which has an error",
                        "code": "INVALID_REQUEST"},
                "q_c": {"error": "question 'q_c': depends on question 'q_b', which has an error",
                        "code": "INVALID_REQUEST"},
            },
            ["q_a", "q_b", "q_c"],
        ),
        (
            "dep_errored_self_loop",
            {
                "q_a": {"type": "choice", "criteria": ["only_one"]},
                "q_b": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q_a", "q_b"]},
            },
            {
                "q_a": {"error": "question 'q_a': choice needs at least 2 criteria", "code": "INVALID_REQUEST"},
                "q_b": {"error": "question 'q_b': depends on question 'q_a', which has an error",
                        "code": "INVALID_REQUEST"},
            },
            ["q_a", "q_b"],
        ),
    ]:
        calls = []

        def handler(req, _extra_ans=extra_ans, _extra_errs=extra_errs, _calls=calls):
            base = f"{req.url.scheme}://{req.url.host}"
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            qs = json.loads(req.content)["questions"]
            _calls.append((base, sorted(qs)))
            if base == SMALL:
                if "q0" in qs:
                    return httpx.Response(200, json={
                        "model": "model-small",
                        "answers": {"q0": _choice({"yes": 0.2, "no": 0.8}), "q1": None, **_extra_ans},
                        "usage": {"skipped": ["q1"], "errors": list(_extra_errs)},
                    })
                return httpx.Response(200, json={
                    "model": "model-small",
                    "answers": {"q1": {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}},
                    "usage": {},
                })
            return httpx.Response(200, json={
                "model": "model-mid",
                "answers": {"q0": _choice({"yes": 0.99, "no": 0.01}), **_extra_ans},
                "usage": {"errors": list(_extra_errs)},
            })

        rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler),
                               blend=[([MID], 0.8)], blend_weight=0.2)
        body = {
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "q0": {"type": "choice", "criteria": ["yes", "no"]},
                "q1": {"type": "multi", "criteria": {"L1": "a", "L2": "b"}, "ask_if": {"q0": ["yes"]}},
                **extra_qs,
            },
        }
        with TestClient(router_mod.app(rt, poll_s=60)) as cl:
            asyncio.run(rt.poll())
            r = cl.post("/v1/systemone", json=body)
            assert r.status_code == 200, (variant, r.text)
            d = r.json()

        assert d["answers"]["q0"]["choice"] == "yes", variant
        assert d["answers"]["q1"] == {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}, (
            variant, d
        )
        assert set(d["usage"]["errors"]) == set(extra_errs), variant
        assert "skipped" not in d["usage"], variant
        assert (SMALL, ["q1"]) in calls, variant


def test_gates_cycle_sink_peeling_scales_linearly_on_4096_node_chain():
    """Reverse-Kahn cycle-core peeling in Router._gates must run in O(V + E), not O(N^2), when a failed cycle feeds
    a 4,096-node downstream chain."""
    import time

    n_chain = 4096
    qs = {
        "q0": {"type": "choice", "criteria": ["yes", "no"]},
        "q1": {"type": "multi", "criteria": {"L1": "a", "L2": "b"}, "ask_if": {"q0": ["yes"]}},
        "q_a": {"type": "choice", "criteria": ["only_one"]},
        "c1": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q_a", "c2"]},
        "c2": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["c1"]},
    }
    answers = {
        "q0": _choice({"yes": 0.99, "no": 0.01}),
        "q1": None,
        "q_a": {"error": "question 'q_a': choice needs at least 2 criteria", "code": "INVALID_REQUEST"},
        "c1": {"error": "question 'c1': depends on question 'q_a', which has an error", "code": "INVALID_REQUEST"},
        "c2": {"error": "question 'c2': depends on question 'c1', which has an error", "code": "INVALID_REQUEST"},
    }
    errs = ["q_a", "c1", "c2"]
    prev = "c2"
    for i in range(n_chain):
        name = f"n{i}"
        qs[name] = {"type": "choice", "criteria": ["x", "y"], "depends_on": [prev]}
        answers[name] = {
            "error": f"question {name!r}: depends on question {prev!r}, which has an error",
            "code": "INVALID_REQUEST",
        }
        errs.append(name)
        prev = name

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={
            "model": "model-small",
            "answers": {"q1": {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}},
            "usage": {},
        })

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler))
    req = {"state": "Doc", "errors": "per_question", "questions": qs}
    content = json.dumps({
        "model": "model-small",
        "answers": answers,
        "usage": {"skipped": ["q1"], "errors": errs},
    }).encode()

    async def run_once():
        await rt.poll()
        t0 = time.perf_counter()
        st, out, _ = await rt._gates("main", "/v1/systemone", req, content, {}, None)
        return st, json.loads(out), time.perf_counter() - t0

    st, data, elapsed = asyncio.run(run_once())
    assert st == 200
    assert data["answers"]["q1"] == {"type": "multi", "selected": ["L1"], "probabilities": {"L1": 0.9, "L2": 0.1}}
    assert elapsed < 1.0, f"Router._gates cycle peeling took {elapsed:.3f}s on {n_chain}-node chain"


# -- 3. basal/prepared.py: NUL-byte handling in ships()/startup() and Path handling in _under() ----------------------


def _strict_exists_no_nul(monkeypatch):
    """Simulate Python < 3.12 Path.exists() raising ValueError on embedded NUL bytes."""
    real_exists = Path.exists

    def guarded(self, *args, **kwargs):
        if "\x00" in str(self):
            raise ValueError("embedded null byte")
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", guarded)


def test_prepared_ships_returns_false_on_null_bytes(tmp_path, monkeypatch):
    _strict_exists_no_nul(monkeypatch)
    fields = {"basal": "3.0.0", "mode": "fast"}
    assert prepared_mod.ships("other/model", f"{tmp_path}\x00bad", "main", fields) is False
    assert prepared_mod.ships("other/model", Path(f"{tmp_path}\x00bad"), "main", fields) is False
    assert prepared_mod.ships("other/bad\x00repo", tmp_path, "main", fields) is False


def test_prepared_startup_handles_null_byte_model_cleanly(tmp_path, monkeypatch):
    _strict_exists_no_nul(monkeypatch)
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
    monkeypatch.delenv("BASAL_PREPARED_LOCAL", raising=False)
    snap = tmp_path / "snap"
    snap.mkdir()
    fields = {"basal": "3.0.0", "mode": "fast"}

    assert prepared_mod.startup(snap, fields, spec="auto", model="/local/bad\x00model", revision=None) is None
    assert prepared_mod.startup(snap, fields, spec="auto", model=Path("/local/bad\x00model"), revision=None) is None
    assert prepared_mod.startup(snap, fields, spec="auto", model="Remek/bad\x00repo", revision=None) is None
    assert prepared_mod.startup(f"{snap}\x00bad", fields, spec="auto", model="other/repo", revision=None) is None


def test_prepared_under_handles_path_objects_and_null_bytes(tmp_path):
    root_real = os.path.realpath(tmp_path)

    # Path object outside root -> relocated to last two components under root
    out = prepared_mod._under(Path("/outside/cache_dir/kernel.py"), tmp_path)
    assert out == os.path.join(root_real, "cache_dir", "kernel.py")

    # Path object already under root -> normalized path under root
    inside = tmp_path / "sub" / "kernel.py"
    inside.parent.mkdir(parents=True, exist_ok=True)
    assert prepared_mod._under(inside, tmp_path) == os.path.realpath(inside)

    # Path object and str containing NUL byte -> root_real without TypeError or ValueError
    assert prepared_mod._under(Path("/outside/bad\x00/kernel.py"), tmp_path) == root_real
    assert prepared_mod._under("/outside/bad\x00/kernel.py", tmp_path) == root_real

    # Falsy inputs preserved
    assert prepared_mod._under("", tmp_path) == ""
    assert prepared_mod._under(None, tmp_path) is None
