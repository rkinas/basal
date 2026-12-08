"""Regression tests for router blend gating/metrics, HTTP/WebSocket bounds, prepared startup trust,
cycle isolation, CLI strict ASCII parsing, long-lane hold gate, dual models metadata, think calibration/usage,
decision traces, rank skipped usage, IPv6 startup URLs, and effective fallback model reporting."""
import argparse
import asyncio
import json
import random
import socket
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

import basal.prepared as prepared_mod
import basal.router as router_mod
import basal.server as server_mod
import basal.trace as trace_mod
from tests.test_decision_rules_serving import (
    BUILTIN,
    post_all,
    rules_data,
    selected,
    server as dr_server,
)
from tests.test_http_status import AppServer
from tests.test_long_lane import LONG, SHORT, lane_server, serving
from tests.test_rank import INSTR as RANK_INSTR
from tests.test_router import FB, LLM, MID, SMALL, _choice
from tests.test_server import FakeServer
from tests.test_think_requests import EXTRACT, Q as THINK_Q, STATE as THINK_STATE, Probe, Spans
from tests.test_trace import Backend as TraceBackend, post as trace_post


# -- Helpers for real FakeServer replicas behind Router --blend -------------------------------------------------------


async def _serve_async(srv, body):
    """Run FakeServer.serve(body) (handling errors='per_question' and rank) with a temporary worker."""
    srv.in_flight = srv.clients = 0
    srv.queue = asyncio.Queue()

    async def worker():
        while True:
            prompts, ids, fut, *_ = await srv.queue.get()
            fut.set_result([srv.probs_for(p, i) for p, i in zip(prompts, ids)])

    w = asyncio.get_running_loop().create_task(worker())
    await asyncio.sleep(0)
    try:
        return await srv.serve(body)
    finally:
        w.cancel()


def _make_replica_transport(servers, calls=None):
    """Build an httpx.AsyncBaseTransport backed by real FakeServer instances (host -> FakeServer)."""
    class ReplicaTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, req):
            base = f"{req.url.scheme}://{req.url.host}"
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            body = json.loads(req.content)
            if calls is not None:
                calls.append((base, sorted(body.get("questions") or ())))
            srv = servers[base]
            try:
                out = await _serve_async(srv, body)
            except server_mod.RequestError as e:
                return httpx.Response(422, json={"error": str(e), "code": "INVALID_REQUEST"})
            if body.get("trace") is True:
                out["trace"] = trace_mod.trace(body["questions"], out["answers"], srv.cal)
            return httpx.Response(200, json=out)

    return ReplicaTransport()


def _bias_probs(favor_first):
    """Deterministic FakeServer probability function favoring the first or last option."""
    def fn(prompt, ids):
        n = len(ids)
        if favor_first:
            w = [0.85] + [0.15 / max(1, n - 1)] * (n - 1)
        else:
            w = [0.15 / max(1, n - 1)] * (n - 1) + [0.85]
        return w
    return fn


def _hash_probs(prompt, ids):
    """Deterministic prompt-dependent probabilities."""
    n = len(ids)
    h = sum(prompt)
    w = [((h + 7 * i) % 11) + 1.0 for i in range(n)]
    s = sum(w)
    return [x / s for x in w]


# -- 1. Router --blend gate errors, cycles, dep errors, unhashable usage.errors, and blend metrics --------------------


@pytest.mark.parametrize("weights", [(0.2, 0.8), (0.0, 1.0)])
def test_blend_preserves_invalid_gates_and_cycles_without_ungated_rescue(weights):
    """Under --blend + errors=per_question, invalid gates and cycle members must never be sent ungated to secondary
    blend pools, must keep their errors, and must not prevent valid reopened ask_if questions from running."""
    small = FakeServer(_bias_probs(favor_first=False))
    small.name = "model-small"
    mid = FakeServer(_bias_probs(favor_first=True))
    mid.name = "model-mid"
    calls = []
    rt = router_mod.Router(
        [SMALL],
        transport=_make_replica_transport({SMALL: small, MID: mid}, calls),
        blend=[([MID], weights[1])],
        blend_weight=weights[0],
    )
    body = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "q0": {"type": "choice", "criteria": ["yes", "no"]},
            "q_reopen": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"q0": ["yes"]}},
            "q_multi": {"type": "multi", "criteria": {"L1": "a", "L2": "b"}},
            "bad_typo": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["missing"]},
            "bad_self": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["bad_self"]},
            "bad_val": {"type": "choice", "criteria": ["a", "b"], "ask_if": {"q0": ["INVALID"]}},
            "bad_target": {"type": "choice", "criteria": ["a", "b"], "ask_if": {"q_multi": ["L1"]}},
            "bad_dep_type": {"type": "choice", "criteria": ["a", "b"], "depends_on": False},
            "bad_ask_type": {"type": "choice", "criteria": ["a", "b"], "ask_if": []},
            "c1": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["bad_typo", "c2"]},
            "c2": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["c1"]},
            "c_down": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["c1"]},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        data = r.json()

    # q0 flipped from "no" (small) to "yes" (blend), reopening q_reopen!
    assert data["answers"]["q0"]["choice"] == "yes"
    assert data["answers"]["q_reopen"]["type"] == "choice"
    assert "error" not in data["answers"]["q_reopen"]
    assert data["answers"]["q_multi"]["type"] == "multi"

    # All invalid gates, cycles, and cycle-downstream stay INVALID_REQUEST errors
    expected_errs = {"bad_typo", "bad_self", "bad_val", "bad_target", "bad_dep_type", "bad_ask_type", "c1", "c2", "c_down"}
    assert set(data["usage"]["errors"]) == expected_errs
    for name in expected_errs:
        assert data["answers"][name]["code"] == "INVALID_REQUEST"
        assert data["trace"][name]["action"] == "error"
    assert "skipped" not in data["usage"]

    # Secondary pool MID was NEVER asked for any invalid-gate, cycle, or dep-errored question
    mid_asked = {q for host, qs in calls if host == MID for q in qs}
    assert mid_asked == {"q0", "q_reopen"}

    # Blend metrics count ONLY final blended answers (q0 and q_reopen = 2), zero overcount
    expected_models = 2 if weights[0] > 0 else 1
    assert rt.blended == {expected_models: 2}


def test_blend_excludes_dep_errors_so_rescued_parent_child_blends_with_primary():
    """When primary fails parent p (replica-specific limit) and marks child c with a dependency error, initial blend
    must not strip c's gate: once secondary rescues p, _gates re-asks c through primary + secondary (true 2-model
    blend when open, skipped without querying secondary when closed)."""
    def run_case(mid_picks_a):
        small = FakeServer(_bias_probs(favor_first=True))
        small.name = "model-small"
        small.orders = 1
        small.max_options = 2  # fails 3-option parent p, handles 2-option child c!
        mid = FakeServer(_bias_probs(favor_first=mid_picks_a))
        mid.name = "model-mid"
        mid.orders = 1
        mid.max_options = 10
        calls = []
        rt = router_mod.Router(
            [SMALL],
            transport=_make_replica_transport({SMALL: small, MID: mid}, calls),
            blend=[([MID], 0.5)],
            blend_weight=0.5,
        )
        body = {
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "p": {"type": "choice", "criteria": ["a", "b", "c"]},
                "child": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["a"]}},
            },
        }
        with TestClient(router_mod.app(rt, poll_s=60)) as cl:
            asyncio.run(rt.poll())
            r = cl.post("/v1/systemone", json=body)
            assert r.status_code == 200, r.text
            return r.json(), calls, rt

    # Subcase A: MID rescues p to "a" -> child opens -> child blends BOTH small and mid!
    d_open, calls_open, rt_open = run_case(mid_picks_a=True)
    assert d_open["answers"]["p"]["choice"] == "a"
    assert d_open["answers"]["p"]["blend"] == {"models": ["model-mid"], "weights": [0.5]}
    assert d_open["answers"]["child"]["blend"] == {"models": ["model-small", "model-mid"], "weights": [0.5, 0.5]}
    assert "errors" not in d_open["usage"] and "skipped" not in d_open["usage"]
    # Initial call to MID asked ONLY for p, then _gates re-asked child on both SMALL and MID
    assert [qs for host, qs in calls_open if host == MID] == [["p"], ["child"]]
    assert rt_open.blended == {1: 1, 2: 1}

    # Subcase B: MID rescues p to "c" -> child's ask_if fails -> child is None (skipped), MID never asked for child!
    d_closed, calls_closed, rt_closed = run_case(mid_picks_a=False)
    assert d_closed["answers"]["p"]["choice"] == "c"
    assert d_closed["answers"]["child"] is None
    assert d_closed["usage"]["skipped"] == ["child"]
    assert "errors" not in d_closed["usage"]
    assert [qs for host, qs in calls_closed if host == MID] == [["p"]]
    assert rt_closed.blended == {1: 1}


def test_blend_rescues_upstream_of_invalid_gate_and_cycle_without_fabricating_answers():
    """If parent p fails on primary and is rescued by secondary, a dependent with an invalid gate or in a cycle must
    stay errored (never fabricated, never claiming rescued p has an error)."""
    small = FakeServer(_bias_probs(favor_first=True))
    small.name = "model-small"
    small.max_options = 2
    mid = FakeServer(_bias_probs(favor_first=True))
    mid.name = "model-mid"
    mid.max_options = 10
    rt = router_mod.Router(
        [SMALL],
        transport=_make_replica_transport({SMALL: small, MID: mid}),
        blend=[([MID], 0.5)],
        blend_weight=0.5,
    )
    body = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b", "c"]},
            "bad_g": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["p", "typo"]},
            "c1": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["p", "c2"]},
            "c2": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["c1"]},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        d = r.json()

    assert d["answers"]["p"]["choice"] == "a"
    assert set(d["usage"]["errors"]) == {"bad_g", "c1", "c2"}
    for name in ("bad_g", "c1", "c2"):
        assert d["answers"][name]["code"] == "INVALID_REQUEST"
        assert "question 'p', which has an error" not in d["answers"][name]["error"]
        assert d["trace"][name]["action"] == "error"
    assert rt.blended == {1: 1}


@pytest.mark.parametrize("weights", [(0.5, 0.5), (0.0, 1.0)])
def test_gates_rewrites_stale_dep_errors_after_transitive_rescue(weights):
    """When --blend rescues q0 and _gates transitively rescues q1 (depends_on: ['q0']), downstream invalid-gate
    questions and cycle nodes whose primary dep-error cited q1 must be rewritten to their true errors rather than
    falsely claiming q1 has an error."""
    small = FakeServer(_bias_probs(favor_first=True))
    small.name = "model-small"
    small.max_options = 2
    mid = FakeServer(_bias_probs(favor_first=True))
    mid.name = "model-mid"
    mid.max_options = 10
    rt = router_mod.Router(
        [SMALL],
        transport=_make_replica_transport({SMALL: small, MID: mid}),
        blend=[([MID], weights[1])],
        blend_weight=weights[0],
    )
    body = {
        "state": "Doc",
        "errors": "per_question",
        "trace": True,
        "questions": {
            "q0": {"type": "choice", "criteria": ["a", "b", "c"]},
            "q1": {"type": "choice", "criteria": ["x", "y"], "depends_on": ["q0"]},
            "q_skip": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"q0": ["c"]}},
            "bad_g": {"type": "choice", "criteria": ["m", "n"], "ask_if": {"q1": ["INVALID"]}},
            "bad_g_skip": {"type": "choice", "criteria": ["m", "n"], "ask_if": {"q_skip": ["INVALID"]}},
            "c1": {"type": "choice", "criteria": ["m", "n"], "depends_on": ["q1", "c2"]},
            "c2": {"type": "choice", "criteria": ["m", "n"], "depends_on": ["c1"]},
        },
    }
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        d = r.json()

    assert d["answers"]["q0"]["choice"] == "a"
    assert d["answers"]["q1"]["choice"] == "x"
    assert d["answers"]["q_skip"] is None
    assert d["usage"]["skipped"] == ["q_skip"]
    assert set(d["usage"]["errors"]) == {"bad_g", "bad_g_skip", "c1", "c2"}

    for bad_name, upstream in (("bad_g", "q1"), ("bad_g_skip", "q_skip")):
        err = d["answers"][bad_name]
        assert err["code"] == "INVALID_REQUEST"
        assert f"question {upstream!r}, which has an error" not in err["error"]
        assert "invalid ask_if / depends_on" in err["error"]
        assert d["trace"][bad_name]["action"] == "error"
        assert d["trace"][bad_name]["reason"] == err["error"]

    err_c1 = d["answers"]["c1"]
    assert err_c1["code"] == "INVALID_REQUEST"
    assert "question 'q1', which has an error" not in err_c1["error"]
    assert "a cycle among ['c1', 'c2']" in err_c1["error"]
    assert d["trace"]["c1"]["action"] == "error"
    assert d["trace"]["c1"]["reason"] == err_c1["error"]

    err_c2 = d["answers"]["c2"]
    assert err_c2["code"] == "INVALID_REQUEST"
    assert "question 'q1', which has an error" not in err_c2["error"]
    assert d["trace"]["c2"]["action"] == "error"


def test_blend_differential_200_random_gated_requests_match_replica():
    """Differential test across 200 seeded random gated requests (valid/invalid gates, falsy wrong types, cycles,
    downstream nodes, invalid non-gate questions): Router --blend over identical replicas matches direct replica on
    every answered/skipped/errored partition and keeps exact blend metrics."""
    rng = random.Random(20261208)
    solo = FakeServer(_hash_probs)
    solo.name = "model-solo"
    rep_a = FakeServer(_hash_probs)
    rep_a.name = "model-a"
    rep_b = FakeServer(_hash_probs)
    rep_b.name = "model-b"

    def make_request(seed_idx):
        n_qs = rng.randint(4, 9)
        names = [f"q{i}" for i in range(n_qs)]
        qs = {}
        kinds = {}
        for name in names:
            roll = rng.random()
            if roll < 0.45:
                qs[name] = {"type": "choice", "criteria": ["a", "b"]}
                kinds[name] = "choice"
            elif roll < 0.65:
                qs[name] = {"type": "noul", "instructions": f"Is {name} true?"}
                kinds[name] = "noul"
            elif roll < 0.80:
                qs[name] = {"type": "score", "criteria": ["low", "high"]}
                kinds[name] = "score"
            elif roll < 0.90:
                qs[name] = {"type": "multi", "criteria": {"L1": "one", "L2": "two"}}
                kinds[name] = "multi"
            else:
                # Non-gate invalid question
                qs[name] = {"type": "choice", "criteria": ["only"]}
                kinds[name] = "bad"

        # Add valid DAG edges and random invalid gates
        for idx, name in enumerate(names):
            if idx > 0 and rng.random() < 0.45:
                parent = names[rng.randrange(idx)]
                if rng.random() < 0.55 and kinds[parent] in ("choice", "noul", "score"):
                    if kinds[parent] == "choice":
                        val = rng.choice(["a", "b", "INVALID"])
                    elif kinds[parent] == "noul":
                        val = rng.choice(["yes", "no", "true", "false", "BOGUS"])
                    else:
                        val = rng.choice(["0", "1", "low", "high", "NOPE"])
                    qs[name]["ask_if"] = {parent: [val]}
                else:
                    qs[name]["depends_on"] = [parent]
            # Inject faulty gate patterns
            fault = rng.random()
            if fault < 0.08:
                qs[name]["depends_on"] = ["nonexistent"]
            elif fault < 0.14:
                qs[name]["depends_on"] = [name]
            elif fault < 0.20:
                qs[name]["depends_on"] = rng.choice([False, 0, "", {}])
            elif fault < 0.26:
                qs[name]["ask_if"] = rng.choice([False, 0, "", []])
            elif fault < 0.32 and any(k == "multi" for k in kinds.values()):
                m_target = next(k for k, v in kinds.items() if v == "multi")
                if m_target != name:
                    qs[name]["ask_if"] = {m_target: ["L1"]}

        # Inject a 2-node or 3-node cycle in ~40% of requests
        if n_qs >= 4 and rng.random() < 0.40:
            cyc_len = rng.choice([2, 3])
            cyc = rng.sample(names, cyc_len)
            for i, node in enumerate(cyc):
                nxt = cyc[(i + 1) % cyc_len]
                # Replace gate cleanly with cycle edge
                qs[node].pop("ask_if", None)
                qs[node]["depends_on"] = [nxt]

        return {"state": f"Document body number {seed_idx}.", "errors": "per_question", "questions": qs}

    rt = router_mod.Router(
        [SMALL],
        transport=_make_replica_transport({SMALL: rep_a, MID: rep_b}),
        blend=[([MID], 0.5)],
        blend_weight=0.5,
    )
    expected_blended_total = 0
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        for i in range(200):
            req = make_request(i)
            try:
                ref = asyncio.run(_serve_async(solo, req))
            except server_mod.RequestError:
                res = cl.post("/v1/systemone", json=req)
                assert res.status_code == 422, (i, req, res.text)
                continue
            res = cl.post("/v1/systemone", json=req)
            assert res.status_code == 200, (i, req, res.text)
            got = res.json()

            ref_errs = set(ref["usage"].get("errors") or ())
            got_errs = set(got["usage"].get("errors") or ())
            assert got_errs == ref_errs, (i, req, got_errs, ref_errs)

            ref_skip = set(ref["usage"].get("skipped") or ())
            got_skip = set(got["usage"].get("skipped") or ())
            assert got_skip == ref_skip, (i, req, got_skip, ref_skip)

            for name, q in req["questions"].items():
                ga, ra = got["answers"][name], ref["answers"][name]
                if name in ref_errs:
                    assert router_mod.failed(ga), (i, name, ga, ra)
                elif name in ref_skip:
                    assert ga is None, (i, name, ga, ra)
                else:
                    assert isinstance(ga, dict) and not router_mod.failed(ga), (i, name, ga, ra)
                    assert ga["type"] == ra["type"], (i, name, ga, ra)
                    if router_mod._blendable_question(q):
                        expected_blended_total += 1
                        assert ga["probabilities"] == pytest.approx(ra["probabilities"], abs=1e-6)

    assert rt.blended == ({2: expected_blended_total} if expected_blended_total else {})


def test_gates_guards_unhashable_usage_errors():
    """Malformed unhashable items inside a replica's usage.errors must not crash Router._gates."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={
            "model": "m",
            "answers": {
                "p": _choice({"a": 0.9, "b": 0.1}),
                "c": _choice({"x": 0.8, "y": 0.2}),
                "e": {"error": "bad e", "code": "INVALID_REQUEST"},
            },
            "usage": {"errors": [{"unhashable": 1}, ["nested"], "e"]},
        })

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler))
    req = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "p": {"type": "choice", "criteria": ["a", "b"]},
            "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["a"]}},
            "e": {"type": "choice", "criteria": ["only"]},
        },
    }
    raw = json.dumps({
        "model": "m",
        "answers": {
            "p": _choice({"a": 0.9, "b": 0.1}),
            "c": _choice({"x": 0.8, "y": 0.2}),
            "e": {"error": "bad e", "code": "INVALID_REQUEST"},
        },
        "usage": {"errors": [{"unhashable": 1}, ["nested"], "e"]},
    }).encode()

    async def run():
        await rt.poll()
        return await rt._gates("main", "/v1/systemone", req, raw, {}, None)

    st, content, _ = asyncio.run(run())
    assert st == 200
    data = json.loads(content)
    assert data["usage"]["errors"] == ["e"]


def test_blend_metrics_defer_and_exclude_skipped_errored_and_failed_requests():
    """_count returns immediately on content=None, and deferred blend metrics exclude gate-skipped, errored,
    and failed-reask questions."""
    rt0 = router_mod.Router([SMALL], escalate=[MID], below=0.8, blend=[([MID], 0.5)], blend_weight=0.5,
                            fallback=dict(FB, below=0.7))
    rt0._count({"cascade": {"q": ("first", 1)}, "fallback": [("q", "answered")], "blend": {"q": 2}}, None)
    assert rt0.answered == {"first": 0, "escalated": 0}
    assert rt0.by_level == {1: 0, 2: 0}
    assert sum(rt0.fallback_counts.values()) == 0
    assert rt0.blended == {}

    # Gate-skipped child blended initially must NOT be counted in self.blended
    def handler_skip(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "small",
                "answers": {"p": _choice({"a": 0.6, "b": 0.4}), "c": _choice({"x": 0.9, "y": 0.1})},
                "usage": {},
            })
        return httpx.Response(200, json={
            "model": "mid",
            "answers": {q: _choice({"a": 0.05, "b": 0.95} if q == "p" else {"x": 0.8, "y": 0.2}) for q in qs},
            "usage": {},
        })

    rt1 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_skip),
                            blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt1, poll_s=60)) as cl:
        asyncio.run(rt1.poll())
        r = cl.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {
                "p": {"type": "choice", "criteria": ["a", "b"]},
                "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["a"]}},
            },
        })
        assert r.status_code == 200
        d = r.json()
        m = cl.get("/metrics").text
    assert d["answers"]["p"]["choice"] == "b" and d["answers"]["c"] is None
    assert rt1.blended == {2: 1}
    assert 'basal_router_blend_answers_total{models="2"} 1' in m

    # Failed re-ask in _gates (503) must NOT increment self.blended
    def handler_reask_503(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            if "p" in qs:
                return httpx.Response(200, json={
                    "model": "small",
                    "answers": {"p": _choice({"a": 0.6, "b": 0.4}), "c": None},
                    "usage": {"skipped": ["c"]},
                })
            return httpx.Response(503, json={"error": "reask failed"})
        return httpx.Response(200, json={"model": "mid", "answers": {"p": _choice({"a": 0.05, "b": 0.95})}, "usage": {}})

    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(handler_reask_503),
                            blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt2, poll_s=60)) as cl:
        asyncio.run(rt2.poll())
        r = cl.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {
                "p": {"type": "choice", "criteria": ["a", "b"]},
                "c": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"p": ["b"]}},
            },
        })
        assert r.status_code == 503
    assert rt2.blended == {}


# -- 2. WebSocket Upgrade: websocket disabled (ws="none") & header bounds enforced on real socket ---------------------


def test_run_http_and_router_main_disable_websocket_upgrade(monkeypatch):
    """Both server.run_http and router.main pass ws='none' to uvicorn.Config and uvicorn.run."""
    import uvicorn

    seen_run, seen_cfg = [], []

    def fake_run(app, **kw):
        seen_run.append(kw)

    class FakeServerObj:
        def __init__(self, cfg):
            seen_cfg.append(cfg)

        def run(self, sockets=None):
            pass

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(uvicorn, "Config", lambda app, **kw: kw)
    monkeypatch.setattr(uvicorn, "Server", FakeServerObj)

    args = SimpleNamespace(host="127.0.0.1", port=8000, shutdown_timeout=5.0)
    server_mod.run_http(object(), args)
    assert seen_run[-1]["ws"] == "none"

    server_mod.run_http(object(), args, sockets=[object()])
    assert seen_cfg[-1]["ws"] == "none"

    # Also check router.main both with fixed port (uvicorn.run) and ephemeral port 0 (uvicorn.Config)
    router_mod.main(["--replicas", "http://127.0.0.1:18001", "--port", "18000"])
    assert seen_run[-1]["ws"] == "none"

    router_mod.main(["--replicas", "http://127.0.0.1:18001", "--port", "0"])
    assert seen_cfg[-1]["ws"] == "none"


def test_websocket_upgrade_header_answers_normally_and_enforces_431_on_real_socket():
    """With ws='none' on a real TCP socket, POST /v1/systemone with Upgrade: websocket + Connection: Upgrade
    answers 200 normally (does not hang), and oversized headers after it return 431."""
    import uvicorn

    srv = AppServer(TraceBackend())
    asgi = server_mod.http_app(srv, "eager")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(8)

    config = uvicorn.Config(
        asgi, host="127.0.0.1", port=port, http=server_mod.bounded_http_protocol(),
        ws="none", log_level="error",
    )
    uv = uvicorn.Server(config)
    uv.install_signal_handlers = lambda: None
    th = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 5.0
        while not uv.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert uv.started

        def recv_response(conn):
            conn.settimeout(5.0)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
            head, _, rest = buf.partition(b"\r\n\r\n")
            cl = 0
            for line in head.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    cl = int(line.split(b":", 1)[1].strip())
            while len(rest) < cl:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                rest += chunk
            return head.decode("latin1"), rest[:cl]

        # 1) GET /health with Upgrade: websocket -> 200 JSON, then oversized headers -> 431
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            req_get = (
                b"GET /health HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Connection: Upgrade, keep-alive\r\n"
                b"Upgrade: websocket\r\n\r\n"
            )
            conn.sendall(req_get)
            head_g, body_g = recv_response(conn)
            assert head_g.startswith("HTTP/1.1 200 "), head_g
            assert json.loads(body_g)["status"] == "ok"

            big = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"x" * 70000 + b"\r\n\r\n"
            conn.sendall(big)
            head_g2, _ = recv_response(conn)
            assert head_g2.startswith("HTTP/1.1 431 "), head_g2

        # 2) POST /v1/systemone with Upgrade: websocket + Content-Length answers immediately (does not hang)
        #    and the following oversized headers on the same connection still hit 431!
        payload = json.dumps({
            "state": "Billing issue",
            "questions": {"q": {"type": "choice", "criteria": {"a": "one ~0.7", "b": "two ~0.3"}}},
        }).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            req1 = (
                b"POST /v1/systemone HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Connection: Upgrade, keep-alive\r\n"
                b"Upgrade: websocket\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode()
                + payload
            )
            conn.sendall(req1)
            head1, _ = recv_response(conn)
            assert head1.startswith(("HTTP/1.1 200 ", "HTTP/1.1 422 ")), head1

            big = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"x" * 70000 + b"\r\n\r\n"
            conn.sendall(big)
            head2, _ = recv_response(conn)
            assert head2.startswith("HTTP/1.1 431 "), head2
    finally:
        uv.should_exit = True
        th.join(5.0)
        sock.close()


def test_upgrade_with_chunked_or_cl_enforces_431_and_408_on_real_socket():
    """On httptools with ws='none', Upgrade + TE: chunked, multi-Connection Upgrade + Content-Length, and CONNECT
    must keep BoundedHttpProtocol synchronized with httptools's HttpParserUpgrade drop so subsequent oversized
    headers still return 431 and slowloris headers still return 408."""
    import uvicorn

    import basal.request as req_mod

    # Direct framing state checks for httptools vs h11 and ws_enabled True vs False
    h2c_te = (
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Connection: Upgrade, keep-alive\r\nUpgrade: h2c\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    assert req_mod._parse_head_framing(h2c_te, ws_enabled=False, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)
    assert req_mod._parse_head_framing(h2c_te, ws_enabled=True, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)
    assert req_mod._parse_head_framing(h2c_te, ws_enabled=False, is_httptools=False) == (req_mod._S_CHUNK_LINE, 0)

    multi_conn_ws = (
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Connection: Upgrade\r\nConnection: keep-alive\r\nUpgrade: websocket\r\nContent-Length: 100000\r\n\r\n"
    )
    assert req_mod._parse_head_framing(multi_conn_ws, ws_enabled=False, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)
    assert req_mod._parse_head_framing(multi_conn_ws, ws_enabled=True, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)
    assert req_mod._parse_head_framing(multi_conn_ws, ws_enabled=False, is_httptools=False) == (req_mod._S_BODY_CL, 100000)

    real_ws = (
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Connection: Upgrade\r\nUpgrade: websocket\r\n\r\n"
    )
    assert req_mod._parse_head_framing(real_ws, ws_enabled=True, is_httptools=True) == (req_mod._S_PASSTHROUGH, 0)
    assert req_mod._parse_head_framing(real_ws, ws_enabled=False, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)

    srv = AppServer(TraceBackend())
    asgi = server_mod.http_app(srv, "eager")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(16)

    config = uvicorn.Config(
        asgi, host="127.0.0.1", port=port,
        http=req_mod.bounded_http_protocol(head_timeout=0.4),
        ws="none", log_level="error",
    )
    uv = uvicorn.Server(config)
    uv.install_signal_handlers = lambda: None
    th = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 5.0
        while not uv.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert uv.started

        def recv_response(conn):
            conn.settimeout(5.0)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
            head, _, rest = buf.partition(b"\r\n\r\n")
            cl = 0
            for line in head.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    cl = int(line.split(b":", 1)[1].strip())
            while len(rest) < cl:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                rest += chunk
            return head.decode("latin1"), rest[:cl]

        big = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"x" * 70000 + b"\r\n\r\n"

        # a1) Upgrade: h2c + Transfer-Encoding: chunked -> 200, then 70 KB header -> 431
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(h2c_te)
            head1, body1 = recv_response(conn)
            assert head1.startswith("HTTP/1.1 200 "), head1
            assert json.loads(body1)["status"] == "ok"

            conn.sendall(big)
            head2, _ = recv_response(conn)
            assert head2.startswith("HTTP/1.1 431 "), head2

        # a2) Upgrade: h2c + Transfer-Encoding: chunked + trailing chunk bytes in same sendall -> 200, then 431
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(h2c_te + b"0\r\n\r\n")
            head1, body1 = recv_response(conn)
            assert head1.startswith("HTTP/1.1 200 "), head1
            assert json.loads(body1)["status"] == "ok"

            conn.sendall(big)
            head2, _ = recv_response(conn)
            assert head2.startswith("HTTP/1.1 431 "), head2

        # a3) Upgrade: h2c + Transfer-Encoding: chunked -> 200, then slowloris header > head_timeout -> 408
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(h2c_te)
            head1, body1 = recv_response(conn)
            assert head1.startswith("HTTP/1.1 200 "), head1
            assert json.loads(body1)["status"] == "ok"

            conn.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: ")
            head2, _ = recv_response(conn)
            assert head2.startswith("HTTP/1.1 408 "), head2

        # b) Multiple Connection headers (Upgrade then keep-alive) + Upgrade: websocket + Content-Length: 100000
        #    -> 200, then 70 KB header -> 431 (and slowloris -> 408)
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(multi_conn_ws)
            head1, body1 = recv_response(conn)
            assert head1.startswith("HTTP/1.1 200 "), head1
            assert json.loads(body1)["status"] == "ok"

            conn.sendall(big)
            head2, _ = recv_response(conn)
            assert head2.startswith("HTTP/1.1 431 "), head2

        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(multi_conn_ws)
            head1, _ = recv_response(conn)
            assert head1.startswith("HTTP/1.1 200 "), head1

            conn.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: ")
            head2, _ = recv_response(conn)
            assert head2.startswith("HTTP/1.1 408 "), head2
    finally:
        uv.should_exit = True
        th.join(5.0)
        sock.close()


# -- 3. basal/prepared.py NUL-byte trust bypass, locate(None), and _fla_merged malformed keys -------------------------


def test_prepared_trusted_rejects_none_and_nul_bytes(monkeypatch):
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
    assert prepared_mod.trusted(None) is False
    assert prepared_mod.trusted("Remek/model\x00evil") is False
    assert prepared_mod.trusted("Remek/model") is True

    monkeypatch.setenv("BASAL_PREPARED_TRUST", "*")
    assert prepared_mod.trusted(None) is False
    assert prepared_mod.trusted("Remek/model\x00evil") is False
    assert prepared_mod.trusted("anyone/model") is True


def test_prepared_startup_nul_byte_model_cannot_bypass_local_trusted(tmp_path, monkeypatch, capsys):
    """A NUL-byte model name must never set hub=True and bypass local_trusted() to load untrusted local kernels."""
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BASAL_PREPARED_LOCAL", raising=False)
    monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)

    fields = {"basal": "3.0.0", "mode": "fast"}
    k = prepared_mod.key(fields)
    local_dir = tmp_path / "untrusted_model"
    prep_dir = local_dir / "prepared" / k
    prep_dir.mkdir(parents=True)
    (prep_dir / "inductor.bin").write_bytes(b"untrusted-code")
    (prep_dir / "manifest.json").write_text(
        json.dumps({"fields": fields, "files": ["inductor.bin", "manifest.json"]}), encoding="utf-8"
    )

    loaded = []
    monkeypatch.setattr(prepared_mod, "load", lambda d: (loaded.append(d), {"dir": str(d)})[1])

    # Default trust (Remek trusted) AND wildcard trust: neither may load untrusted local_dir/prepared/<k>
    for trust_env in (None, "*"):
        if trust_env is None:
            monkeypatch.delenv("BASAL_PREPARED_TRUST", raising=False)
        else:
            monkeypatch.setenv("BASAL_PREPARED_TRUST", trust_env)
        out = prepared_mod.startup(local_dir, fields, spec="auto", model="Remek/evil\x00bypass")
        assert out is None
        assert loaded == []
        assert "BASAL_PREPARED_LOCAL=1" in capsys.readouterr().out


def test_prepared_locate_accepts_none_model_dir(tmp_path, monkeypatch):
    """locate(None, fields, spec='auto') skips model_dir cleanly and falls back to cache_root()."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(cache))
    fields = {"basal": "3.0.0", "mode": "fast"}
    assert prepared_mod.locate(None, fields, spec="auto") is None

    k = prepared_mod.key(fields)
    d = cache / k
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"fields": fields, "files": ["manifest.json"]}), encoding="utf-8")
    assert prepared_mod.locate(None, fields, spec="auto") == d


@pytest.mark.parametrize("bad_kernels", [
    {"fla.a": {"keys": "not-a-list"}},
    {"fla.a": {"keys": {"bad": 1}}},
    {"fla.a": {"keys": ["not-a-pair"]}},
    {"fla.a": {"keys": [[1, 2, 3]]}},
    {"fla.other": "not-a-dict"},
    {"fla.other": {"keys": 42}},
    {"fla.other": {"keys": [None]}},
])
def test_prepared_fla_merged_replaces_malformed_old_tables(bad_kernels):
    new = {"gpu": "H100", "fla": "0.4", "kernels": {"fla.a": {"default": {"w": 4}, "keys": [[[1, 64], {"w": 4}]]}}}
    old = {"gpu": "H100", "fla": "0.4", "kernels": bad_kernels}
    assert prepared_mod._fla_merged(old, new) is new


# -- 4. ask_gates falsy wrong-typed gates & Server.decide_each multi-node cycle isolation -----------------------------


@pytest.mark.parametrize("field,bad_val", [
    ("depends_on", False),
    ("depends_on", 0),
    ("depends_on", ""),
    ("depends_on", {}),
    ("ask_if", False),
    ("ask_if", 0),
    ("ask_if", ""),
    ("ask_if", []),
])
def test_ask_gates_rejects_falsy_wrong_typed_depends_on_and_ask_if(field, bad_val):
    srv = FakeServer(_hash_probs)
    qs = {
        "q_ok": {"type": "choice", "criteria": ["a", "b"]},
        "q_bad": {"type": "choice", "criteria": ["x", "y"], field: bad_val},
    }
    with pytest.raises(server_mod.RequestError):
        asyncio.run(srv._run({"state": "Doc", "questions": qs}))

    out = asyncio.run(_serve_async(srv, {"state": "Doc", "errors": "per_question", "questions": qs}))
    assert out["answers"]["q_ok"]["type"] == "choice"
    assert out["answers"]["q_bad"]["code"] == "INVALID_REQUEST"
    assert out["usage"]["errors"] == ["q_bad"]


def test_ask_gates_still_accepts_none_and_empty_containers():
    srv = FakeServer(_hash_probs)
    out = asyncio.run(srv._run({
        "state": "Doc",
        "questions": {
            "q1": {"type": "choice", "criteria": ["a", "b"], "depends_on": None, "ask_if": None},
            "q2": {"type": "choice", "criteria": ["a", "b"], "depends_on": [], "ask_if": {}},
        },
    }))
    assert out["answers"]["q1"]["type"] == "choice" and out["answers"]["q2"]["type"] == "choice"


def test_decide_each_multi_node_cycle_422_and_dep_masked_cycle_isolated():
    """Per-question contract: an inter-question >=2-node cycle without an upstream failing node rejects the whole
    request with 422 (pinned by test_per_question_errors), while a self-loop or cycle masked by an upstream failing
    question isolates cleanly to usage.errors while valid questions succeed."""
    srv = FakeServer(_bias_probs(favor_first=True))
    qs_cyc = {
        "q_ok": {"type": "choice", "criteria": ["yes", "no"]},
        "c1": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["c2"]},
        "c2": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["c1"]},
    }
    for mode in ({}, {"errors": "per_question"}):
        with pytest.raises(server_mod.RequestError, match="a cycle among"):
            asyncio.run(_serve_async(srv, {"state": "Doc", **mode, "questions": qs_cyc}))

    # Self-loop and cycle downstream of an invalid question isolate to usage.errors while valid questions succeed
    qs_iso = {
        "q_ok": {"type": "choice", "criteria": ["yes", "no"]},
        "q_gated": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"q_ok": ["yes"]}},
        "q_self": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["q_self"]},
        "q_bad": {"type": "choice", "criteria": ["only_one"]},
        "c1": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["q_bad", "c2"]},
        "c2": {"type": "choice", "criteria": ["a", "b"], "depends_on": ["c1"]},
    }
    out = asyncio.run(_serve_async(srv, {"state": "Doc", "errors": "per_question", "questions": qs_iso}))
    assert out["answers"]["q_ok"]["choice"] == "yes"
    assert out["answers"]["q_gated"]["choice"] == "x"
    assert set(out["usage"]["errors"]) == {"q_self", "q_bad", "c1", "c2"}


# -- 5. orders_arg and order_average_arg strict ASCII regex -----------------------------------------------------------


@pytest.mark.parametrize("ok", ["1", "2", "auto", "2le2", "2le10", "2le255"])
def test_orders_arg_accepts_valid_ascii(ok):
    assert server_mod.orders_arg(ok) == ok


@pytest.mark.parametrize("bad", ["2le0", "2le1", "2le02", "2le010", "2le٢", "2le²", "2le2\n", "²"])
def test_orders_arg_rejects_leading_zero_and_non_ascii(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        server_mod.orders_arg(bad)


@pytest.mark.parametrize("ok,expected", [("2", 2), ("4", 4), ("12", 12)])
def test_order_average_arg_accepts_valid_ascii(ok, expected):
    assert server_mod.order_average_arg(ok) == expected


@pytest.mark.parametrize("bad", ["0", "1", "02", "٢", "²", "-2", "2\n"])
def test_order_average_arg_rejects_leading_zero_and_non_ascii(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        server_mod.order_average_arg(bad)


# -- 6. Starting placeholder server RFC 9112 §2.2 leading CRLF --------------------------------------------------------


def test_starting_placeholder_handles_leading_crlf_and_enforces_431():
    st = server_mod.Starting("127.0.0.1", 0)
    assert st.httpd is not None and st.port is not None
    try:
        def send_raw(chunks):
            with socket.create_connection(("127.0.0.1", st.port), timeout=5.0) as conn:
                conn.settimeout(5.0)
                for c in chunks:
                    conn.sendall(c)
                    if len(chunks) > 1:
                        time.sleep(0.02)
                out = b""
                while True:
                    data = conn.recv(4096)
                    if not data:
                        break
                    out += data
                return out

        # 1) Single leading CRLF before request line -> 503 {"status": "starting"}
        resp1 = send_raw([b"\r\nGET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"])
        assert b"503 " in resp1.split(b"\r\n", 1)[0]
        assert json.loads(resp1.split(b"\r\n\r\n", 1)[1]) == {"status": "starting"}

        # 2) Leading CRLF arriving in its own chunk before request line -> 503 {"status": "starting"}
        resp2 = send_raw([b"\r\n\r\n", b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"])
        assert b"503 " in resp2.split(b"\r\n", 1)[0]
        assert json.loads(resp2.split(b"\r\n\r\n", 1)[1]) == {"status": "starting"}

        # 3) Leading CRLF followed by oversized headers -> 431
        resp3 = send_raw([b"\r\nGET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + b"a" * 70000 + b"\r\n\r\n"])
        assert resp3.startswith(b"HTTP/1.1 431 ")

        # 4) Leading CRLF bytes count toward the 64 KiB cap -> 431
        lead_bytes = b"\r\n" * (server_mod.MAX_HEAD_BYTES // 2 - 4)  # 65,528 bytes
        resp4 = send_raw([lead_bytes + b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"])
        assert resp4.startswith(b"HTTP/1.1 431 ")
    finally:
        st.stop()


# -- 7. Idle main worker respects long lane's exclusive hold ----------------------------------------------------------


@pytest.mark.parametrize("one_request", [False, True])
def test_idle_main_worker_waits_for_long_lane_exclusive_hold(one_request):
    """When the main worker is idle (waiting in queue.get()) and the long lane takes exclusive hold, a short request
    that arrives during the hold must wait until the hold releases before starting main-lane inference."""
    srv = lane_server("on")
    srv.one_request = one_request
    srv.gate.MAX_WAIT_S = 0.05  # hold triggers quickly during the 0.4s long call

    events = []
    orig_main = srv.backend.run_shared
    orig_long = srv.backend.run_long

    def spy_main(groups, policy=None):
        events.append(("main_start", srv.gate.held, time.perf_counter()))
        return orig_main(groups, policy)

    def spy_long(groups, policy=None, between=None):
        try:
            return orig_long(groups, policy, between=between)
        finally:
            events.append(("long_end", srv.gate.held, time.perf_counter()))

    srv.backend.run_shared = spy_main
    srv.backend.run_long = spy_long

    async def go():
        # Let main worker enter queue.get() while completely idle
        await asyncio.sleep(0.03)
        long_task = asyncio.create_task(srv.serve(LONG))
        # Wait until long lane has started AND exclusive hold is active
        deadline = time.perf_counter() + 5.0
        while not srv.gate.held and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
        assert srv.gate.held, "long lane did not acquire exclusive hold"
        short_task = asyncio.create_task(srv.serve(SHORT))
        long_out, short_out = await asyncio.gather(long_task, short_task)
        return long_out, short_out

    long_out, short_out = asyncio.run(serving(srv, go))
    assert long_out["usage"]["lane"] == "long"
    assert short_out["usage"]["lane"] == "main"
    assert [e[0] for e in events] == ["long_end", "main_start"]
    assert events[1][1] is False  # main never ran while gate.held was True
    assert events[1][2] >= events[0][2]


# -- 8. Dual-reading prefix metadata & prefix temperatures on /v1/models ----------------------------------------------


def test_models_entry_exposes_dual_prefix_metadata_and_temperatures():
    srv = dr_server(2)
    plain_entry = server_mod.models_entry(srv, "eager")
    assert plain_entry["prefix_layout"] is None
    assert "prefix_temperature_per_prim" not in plain_entry
    assert "prefix_temperature_per_bucket" not in plain_entry

    # Dual model with prefix calibration (prim + bucket temperatures)
    srv.dual = True
    srv.prefix_layout = "qfirst"
    srv.cal_prefix = {
        "temperature_per_prim": {"choice": 1.15, "noul": 1.25},
        "temperature_per_bucket": {"choice": {"2-5": 1.1}},
    }
    dual_entry = server_mod.models_entry(srv, "eager")
    assert dual_entry["prefix_layout"] == "qfirst"
    assert dual_entry["prefix_temperature_per_prim"] == {"choice": 1.15, "noul": 1.25}
    assert dual_entry["prefix_temperature_per_bucket"] == {"choice": {"2-5": 1.1}}

    # Dual model without bucket temperatures omits prefix_temperature_per_bucket
    srv.cal_prefix = {"temperature_per_prim": {"choice": 1.2}}
    dual_no_buckets = server_mod.models_entry(srv, "eager")
    assert dual_no_buckets["prefix_layout"] == "qfirst"
    assert dual_no_buckets["prefix_temperature_per_prim"] == {"choice": 1.2}
    assert "prefix_temperature_per_bucket" not in dual_no_buckets

    # Dual model with cal_prefix=None still exposes prefix_layout only
    srv.cal_prefix = None
    dual_no_cal = server_mod.models_entry(srv, "eager")
    assert dual_no_cal["prefix_layout"] == "qfirst"
    assert "prefix_temperature_per_prim" not in dual_no_cal


# -- 9. ThinkServer.routed uses cal_of(q) for prefix questions --------------------------------------------------------


def test_think_routed_uses_prefix_calibration_for_prefix_questions():
    srv = Probe()
    srv.cal = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.95}}}}}
    srv.cal_prefix = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.70}}}}}
    ans = {"confidence": 0.80}

    q_canon = {"type": "choice", "branches": [("q", ["a", "b"])], "mode": "canonical"}
    q_prefix = {"type": "choice", "branches": [("q", ["a", "b"])], "mode": "prefix"}

    # Canonical threshold 0.95 > 0.80 -> routed; prefix threshold 0.70 <= 0.80 -> NOT routed
    assert srv.routed(q_canon, ans, "auto") is True
    assert srv.routed(q_prefix, ans, "auto") is False

    # Flip thresholds: canonical 0.70 <= 0.80 -> NOT routed; prefix 0.95 > 0.80 -> routed
    srv.cal, srv.cal_prefix = srv.cal_prefix, srv.cal
    assert srv.routed(q_canon, ans, "auto") is False
    assert srv.routed(q_prefix, ans, "auto") is True


# -- 10. Extraction accumulates inner reasoning tokens & think_questions ----------------------------------------------


def test_extract_accumulates_inner_think_tokens_and_think_questions():
    class CountedSpans(Spans):
        async def think_one(self, q):
            self.thought.append(q["name"])
            n = len(q["options"])
            toks = 7 if "::" in q["name"] else 5
            return ([0.9] + [0.1 / (n - 1)] * (n - 1), "note", toks, 0), None

    # Extract-only request: inner span reasoning tokens & think_questions preserved in outer usage
    s1 = CountedSpans("auto")
    out1 = asyncio.run(s1._run({"state": THINK_STATE, "questions": EXTRACT}))
    assert s1.thought == ["x::s::seller"]
    assert out1["usage"]["output_tokens"] == 7
    assert out1["usage"]["think_questions"] == 1

    # Extract + outer plain question: BOTH inner and outer reasoning tokens & think_questions summed
    s2 = CountedSpans("auto")
    out2 = asyncio.run(s2._run({
        "state": THINK_STATE,
        "think": "force",
        "questions": {**EXTRACT, "q": THINK_Q},
    }))
    assert set(s2.thought) == {"x::s::seller", "q"}
    assert out2["usage"]["output_tokens"] == 12
    assert out2["usage"]["think_questions"] == 2

    # Non-think server keeps output_tokens=0 and omits think_questions
    s3 = CountedSpans("off")
    out3 = asyncio.run(s3._run({"state": THINK_STATE, "questions": EXTRACT}))
    assert s3.thought == []
    assert out3["usage"]["output_tokens"] == 0
    assert "think_questions" not in out3["usage"]


# -- 11. Decision trace fitted-rule reason & string max_error on act --------------------------------------------------


def test_trace_fitted_rule_reason_reports_rule_and_chosen_probability(tmp_path):
    from basal import decision_rules as dr

    path = tmp_path / "RULES.json"
    path.write_text(json.dumps(rules_data()), encoding="utf-8")
    rules = dr.load(path)

    srv = dr_server(2)
    srv.decision_rules = rules
    body = dict(
        selected("plain", {"noul": "refund", "score": "urgency", "noul_crit": BUILTIN}),
        trace=True,
    )
    out = json.loads(post_all(srv, [body])[0])

    # Fitted threshold on noul picks "true" even though P(false) > P(true)
    a_noul, t_noul = out["answers"]["noul"], out["trace"]["noul"]
    assert a_noul["decision"]["key"] == "true"
    assert a_noul["probabilities"]["true"] < 0.5
    assert t_noul["chosen"] == "true" and t_noul["action"] == "answer"
    assert "most probable" not in t_noul["reason"]
    assert "decision rule 'refund' (threshold)" in t_noul["reason"]
    assert f"{a_noul['probabilities']['true']:.4f}" in t_noul["reason"]
    assert f"{a_noul['confidence']:.4f}" not in t_noul["reason"]

    # Fitted round on score picks "1" even though argmax is "2"
    a_score, t_score = out["answers"]["score"], out["trace"]["score"]
    assert a_score["decision"]["key"] == "1" and max(a_score["probabilities"], key=a_score["probabilities"].get) == "2"
    assert t_score["chosen"] == "1" and t_score["action"] == "answer"
    assert "most probable" not in t_score["reason"]
    assert "decision rule 'urgency' (round)" in t_score["reason"]
    assert f"{a_score['probabilities']['1']:.4f}" in t_score["reason"]

    # Builtin argmax (MAP) still reports "the most probable option"
    t_map = out["trace"]["noul_crit"]
    assert "the most probable option" in t_map["reason"]


def test_trace_act_accepts_numeric_string_max_error():
    cal = {"prompt": 2, "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.9}}}}}
    costs = {"refund": {"yes": 0, "no": 5}, "keep": {"yes": 3, "no": 0}, "human": {"yes": 2, "no": 2}}
    act_q = {
        "type": "act",
        "instructions": "Refund?",
        "criteria": {"yes": "refund ~0.4", "no": "keep ~0.6"},
        "costs": costs,
        "defer_action": "human",
        "max_error": "0.05",
    }
    resp = trace_post({"state": "s", "questions": {"q": act_q}, "trace": True}, cal)
    assert resp.status_code == 200, resp.text
    d = resp.json()
    assert d["answers"]["q"]["action"] == "human" and d["answers"]["q"]["deferred"] is True
    tr = d["trace"]["q"]
    assert tr["action"] == "defer"
    assert tr["threshold"] == 0.9
    assert "below the threshold 0.9000" in tr["reason"]


# -- 12. rank preserves usage.skipped from ordinary questions ---------------------------------------------------------


def test_rank_preserves_usage_skipped_from_ordinary_questions():
    srv = FakeServer(_bias_probs(favor_first=True))
    out = asyncio.run(_serve_async(srv, {
        "state": "Pick relevant docs.",
        "questions": {
            "p": {"type": "noul", "instructions": "Does Doc 1 apply?"},
            "c": {"type": "noul", "instructions": "Follow-up?", "ask_if": {"p": ["no"]}},
            "r": {"type": "rank", "instructions": RANK_INSTR, "candidates": ["doc 1", "doc 2"], "top": 0},
        },
    }))
    assert out["answers"]["p"]["noul"] >= 0.5
    assert out["answers"]["c"] is None
    assert out["usage"]["skipped"] == ["c"]
    assert out["answers"]["r"]["type"] == "rank"

    # When nothing is skipped, usage.skipped is omitted
    out_noskip = asyncio.run(_serve_async(srv, {
        "state": "Pick relevant docs.",
        "questions": {
            "p": {"type": "noul", "instructions": "Does Doc 1 apply?"},
            "c": {"type": "noul", "instructions": "Follow-up?", "ask_if": {"p": ["yes"]}},
            "r": {"type": "rank", "instructions": RANK_INSTR, "candidates": ["doc 1", "doc 2"], "top": 0},
        },
    }))
    assert out_noskip["answers"]["c"] is not None
    assert "skipped" not in out_noskip["usage"]


# -- 13. IPv6 host brackets in displayed UI / MCP startup URLs --------------------------------------------------------


def test_ipv6_host_bracketed_in_server_and_router_startup_urls(monkeypatch, capsys):
    import uvicorn

    # Router UI URL
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    router_mod.main(["--replicas", "http://127.0.0.1:18001", "--host", "::1", "--port", "18000", "--ui", "on"])
    out_router_v6 = capsys.readouterr().out
    assert "http://[::1]:18000/ui" in out_router_v6

    router_mod.main(["--replicas", "http://127.0.0.1:18001", "--host", "127.0.0.1", "--port", "18000", "--ui", "on"])
    out_router_v4 = capsys.readouterr().out
    assert "http://127.0.0.1:18000/ui" in out_router_v4

    # Server UI + MCP URLs
    class StubStarting:
        ephemeral = False
        port = 18002

        def __init__(self, host, port):
            pass

        def stop(self):
            pass

    class StubSrv:
        backend = SimpleNamespace()
        adapter = None
        cal = None
        cal_file = None
        name = "m"

        def __init__(self, a):
            pass

    monkeypatch.setattr(server_mod, "Starting", StubStarting)
    monkeypatch.setattr(server_mod, "Server", StubSrv)
    monkeypatch.setattr(server_mod, "served_app", lambda *a, **k: object())
    monkeypatch.setattr(server_mod, "run_http", lambda *a, **k: None)
    monkeypatch.setattr(server_mod, "long_lane_note", lambda *a, **k: "")
    import basal.mcp_server as mcp_mod
    import basal.ui as ui_mod
    monkeypatch.setattr(mcp_mod, "http", lambda *a, **k: object())
    monkeypatch.setattr(ui_mod, "UI", lambda *a, **k: object())

    monkeypatch.setattr(sys, "argv", ["basal-serve", "--model", "m", "--host", "::1", "--port", "18002", "--ui", "on", "--mcp", "on"])
    server_mod.main()
    out_srv_v6 = capsys.readouterr().out
    assert "http://[::1]:18002/mcp" in out_srv_v6
    assert "http://[::1]:18002/ui" in out_srv_v6

    monkeypatch.setattr(sys, "argv", ["basal-serve", "--model", "m", "--host", "127.0.0.1", "--port", "18002", "--ui", "on", "--mcp", "on"])
    server_mod.main()
    out_srv_v4 = capsys.readouterr().out
    assert "http://127.0.0.1:18002/mcp" in out_srv_v4
    assert "http://127.0.0.1:18002/ui" in out_srv_v4


# -- 14. Effective merged fallback model in router_models and attribution ---------------------------------------------


def test_effective_fallback_model_in_router_models_and_attribution():
    assert router_mod._effective_fallback_model({"model": "a", "extra": {"model": "b"}}) == "b"
    assert router_mod._effective_fallback_model({"model": "a", "extra": {"model": ""}}) == "a"
    assert router_mod._effective_fallback_model({"model": "a", "extra": {"model": 123}}) == "a"
    assert router_mod._effective_fallback_model({"model": "a", "extra": {}}) == "a"
    assert router_mod._effective_fallback_model({"model": "a"}) == "a"

    omit_model = [True]

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"models": [{"name": "small"}]})
        if base == LLM.rsplit("/", 1)[0]:
            sent = json.loads(req.content)
            assert sent["model"] == "override-llm-v2"
            reply = {"choices": [{"message": {"content": '{"answer": "B"}'}}]}
            if not omit_model[0]:
                reply["model"] = "provider-reported-v3"
            return httpx.Response(200, json=reply)
        return httpx.Response(200, json={
            "model": "small",
            "answers": {"q": _choice({"a": 0.55, "b": 0.45})},
            "usage": {},
            "trace": {"q": {"action": "answer", "chosen": "a", "reason": "small"}},
        })

    fb = dict(FB, model="cli-fallback-v1", below=0.7, extra={"model": "override-llm-v2"})
    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler), fallback=fb)
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        caps = cl.get("/v1/capabilities").json()
        assert caps["router_models"]["fallback"] == {"model": "override-llm-v2", "below": 0.7}

        # Provider omits "model" -> attributed to effective merged fallback model ("override-llm-v2")
        r1 = cl.post("/v1/systemone", json={
            "state": "Doc",
            "trace": True,
            "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}},
        })
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["answers"]["q"]["answered_by"] == "fallback"
        assert d1["answers"]["q"]["model"] == "override-llm-v2"
        assert "override-llm-v2" in d1["trace"]["q"]["reason"]

        # Provider returns explicit "model" -> provider's model wins
        omit_model[0] = False
        r2 = cl.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}},
        })
        assert r2.status_code == 200, r2.text
        assert r2.json()["answers"]["q"]["model"] == "provider-reported-v3"


def test_router_ui_reports_effective_fallback_model():
    """RouterUI.facts() and RouterUI.build() report _effective_fallback_model(rt.fallback) when extra overrides model."""
    from basal.router_ui import RouterUI

    fb_override = dict(FB, model="cli-fallback-v1", below=0.7, extra={"model": "override-llm-v2"})
    rt = router_mod.Router([SMALL], fallback=fb_override)
    ui = RouterUI(rt)

    facts_map = dict(ui.facts())
    assert facts_map["fallback model"] == "override-llm-v2"
    assert dict(ui.config["facts"])["fallback model"] == "override-llm-v2"

    state = json.loads(ui.build([(None, "off", None)]))
    assert state["features"]["fallback"]["model"] == "override-llm-v2"
    assert state["features"]["fallback"]["below"] == 0.7

    # Without a non-empty string extra.model override, falls back to fallback["model"]
    fb_plain = dict(FB, model="cli-fallback-v1", below=0.7, extra={"model": ""})
    rt_plain = router_mod.Router([SMALL], fallback=fb_plain)
    ui_plain = RouterUI(rt_plain)
    assert dict(ui_plain.facts())["fallback model"] == "cli-fallback-v1"
    state_plain = json.loads(ui_plain.build([(None, "off", None)]))
    assert state_plain["features"]["fallback"]["model"] == "cli-fallback-v1"


# -- 15. chat.lists does not merge numbered list after trailing "0." --------------------------------------------------


def test_chat_lists_separates_list_after_trailing_zero_and_keeps_leading_zero():
    import basal.chat as chat_mod

    two_lists = "1. A\n2. B\n0. None\n\n1. Foo\n2. Bar"
    found = chat_mod.lists(two_lists)
    assert len(found) == 2
    assert [(n, t) for _, n, t in found[0]] == [(1, "A"), (2, "B"), (0, "None")]
    assert [(n, t) for _, n, t in found[1]] == [(1, "Foo"), (2, "Bar")]
    with pytest.raises(chat_mod.DecisionsError, match="2 numbered lists"):
        chat_mod.to_systemone({"messages": [{"role": "user", "content": two_lists}]})

    leading_zero = "0. None\n1. A\n2. B"
    assert len(chat_mod.lists(leading_zero)) == 1
    body_lead, crit_lead = chat_mod.to_systemone({"messages": [{"role": "user", "content": leading_zero}]})
    assert crit_lead == {"1": "A", "2": "B", "0": "None"}
    assert body_lead["questions"]["pick"]["criteria"] == {"1": "A", "2": "B", "0": "None"}

    trailing_zero = "1. A\n2. B\n0. None"
    assert len(chat_mod.lists(trailing_zero)) == 1
    _, crit_trail = chat_mod.to_systemone({"messages": [{"role": "user", "content": trailing_zero}]})
    assert crit_trail == {"1": "A", "2": "B", "0": "None"}


# -- 16. basal-viz uses bounded_http_protocol, ws='none', and brackets IPv6 host URL ----------------------------------


def test_viz_main_uses_bounded_http_protocol_ws_none_and_ipv6_brackets(monkeypatch, capsys):
    import uvicorn

    import basal.request as req_mod
    import basal.viz as viz_mod

    class StubExplainer:
        name = "test-model"
        dev = "cpu"
        info = {"model": "test-model"}
        srv = SimpleNamespace()

        def __init__(self, a):
            pass

    seen = []

    def fake_run(app, **kw):
        seen.append(kw)

    monkeypatch.setattr(viz_mod, "Explainer", StubExplainer)
    monkeypatch.setattr(viz_mod, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", fake_run)

    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "m", "--host", "::1", "--port", "8081"])
    viz_mod.main()
    out_v6 = capsys.readouterr().out
    assert "http://[::1]:8081" in out_v6
    assert seen[-1]["ws"] == "none"
    proto = seen[-1]["http"]
    assert proto.__name__ == "BoundedHttpProtocol"
    assert proto.max_head_bytes == req_mod.MAX_HEAD_BYTES
    assert proto.head_timeout_s == req_mod.HEAD_TIMEOUT_S

    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "m", "--host", "127.0.0.1", "--port", "8081"])
    viz_mod.main()
    out_v4 = capsys.readouterr().out
    assert "http://127.0.0.1:8081" in out_v4
    assert seen[-1]["ws"] == "none"
    assert seen[-1]["http"].__name__ == "BoundedHttpProtocol"
