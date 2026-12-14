"""Regression tests for server, router, think, trace, and request-validation fixes."""
import asyncio
import collections
import json
import math
import time
from pathlib import Path

import httpx
import pytest
import torch
from starlette.testclient import TestClient

import basal.router as router_mod
import basal.server as server_mod
import basal.think as think_mod
import basal.trace as trace_mod
from tests.test_http_status import AppServer, Engine, on_app
from tests.test_router import BIG, MID, SMALL, _choice, level_transport


# -- R4-SRV-08: Blend H5 (all positive-weight failed), M3 (typed scalar keys), M4 (order-independent), L2 (overflow) -


def test_blend_returns_503_when_all_positive_weight_replicas_fail():
    conf = {SMALL: {"c": _choice({"a": 0.8, "b": 0.2})},
            MID: {"c": _choice({"a": 0.1, "b": 0.9})},
            BIG: {"c": _choice({"a": 0.4, "b": 0.6})}}
    rt = router_mod.Router([SMALL], transport=level_transport(conf, {}, post={MID: 503, BIG: 503}),
                           blend=[([MID], 1.0), ([BIG], 1.0)], blend_weight=0.0)
    with TestClient(router_mod.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": {"c": {"type": "choice"}}})
        assert r.status_code == 503, (r.status_code, r.text)


def test_blend_and_fallback_preserve_typed_scalar_keys():
    # Choice with int/bool/null criteria keys (2, True, None are distinct in Python)
    crit = [2, True, None]
    a1 = {"type": "choice", "choice": 2, "probabilities": {"2": 0.8, "true": 0.1, "null": 0.1}, "confidence": 0.8}
    a2 = {"type": "choice", "choice": None, "probabilities": {"2": 0.1, "true": 0.1, "null": 0.8}, "confidence": 0.8}
    q = {"type": "choice", "criteria": crit}
    blended = router_mod.blend_answer(a1, [(1.0, "m1", a1), (3.0, "m2", a2)], question=q)
    assert blended["choice"] is None
    assert blended["probabilities"]["null"] == pytest.approx(0.625)

    # int winner
    blended2 = router_mod.blend_answer(a1, [(3.0, "m1", a1), (1.0, "m2", a2)], question=q)
    assert blended2["choice"] == 2 and type(blended2["choice"]) is int

    # bool winner
    a3 = {"type": "choice", "choice": True, "probabilities": {"2": 0.05, "true": 0.9, "null": 0.05}, "confidence": 0.9}
    blended3 = router_mod.blend_answer(a1, [(1.0, "m1", a1), (4.0, "m2", a3)], question=q)
    assert blended3["choice"] is True

    # Fallback with [2, True, None] criteria keys
    opts = router_mod.fallback_options(q, a1)
    assert opts is not None and len(opts) == 3

    def fb_handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if str(req.url).startswith("http://llm"):
            return httpx.Response(200, json={"model": "llm-x", "choices": [
                {"message": {"content": '{"answer": "C"}'}, "logprobs": None}]})
        return httpx.Response(200, json={"model": "m1", "answers": {
            "c": {"type": "choice", "choice": 2, "probabilities": {"2": 0.4, "true": 0.3, "null": 0.3},
                  "confidence": 0.4}}, "usage": {}})

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(fb_handler),
                           fallback={"url": "http://llm/v1", "model": "llm-x", "below": 0.5})
    with TestClient(router_mod.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": {"c": q}})
        assert r.status_code == 200
        ans = r.json()["answers"]["c"]
        assert ans["answered_by"] == "fallback" and ans["choice"] is None


def test_blend_order_independent_keys_and_score_level_order_from_request():
    # Replica 2 returns probabilities in reversed key order
    conf = {
        SMALL: {"s": {"type": "score", "score": 0.2, "probabilities": {"low": 0.8, "mid": 0.1, "high": 0.1},
                      "confidence": 0.8}},
        MID: {"s": {"type": "score", "score": 1.8, "probabilities": {"high": 0.8, "mid": 0.1, "low": 0.1},
                    "confidence": 0.8}},
    }
    rt = router_mod.Router([SMALL], transport=level_transport(conf, {}),
                           blend=[([MID], 1.0)], blend_weight=1.0)
    with TestClient(router_mod.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Doc", "questions": {
            "s": {"type": "score", "levels": ["low", "mid", "high"]}}})
        a = r.json()["answers"]["s"]
        assert len(a["blend"]["models"]) == 2
        assert a["probabilities"] == pytest.approx({"low": 0.45, "mid": 0.1, "high": 0.45})
        assert a["score"] == pytest.approx(0 * 0.45 + 1 * 0.1 + 2 * 0.45)

    # Even when members[0] has reversed order, score expectation uses request's level order
    rev = {"type": "score", "score": 0.2, "probabilities": {"high": 0.9, "low": 0.1}, "confidence": 0.9}
    blended = router_mod.blend_answer(rev, [(1.0, "m1", rev), (1.0, "m2", rev)],
                                      question={"type": "score", "levels": ["low", "high"]})
    assert list(blended["probabilities"]) == ["low", "high"]
    assert blended["score"] == pytest.approx(0.9)


def test_blend_large_finite_weights_do_not_overflow():
    a1 = _choice({"a": 0.8, "b": 0.2})
    a2 = _choice({"a": 0.2, "b": 0.8})
    out = router_mod.blend_answer(a1, [(1e308, "m1", a1), (1e308, "m2", a2)])
    assert out["probabilities"] == pytest.approx({"a": 0.5, "b": 0.5})
    assert out["blend"]["weights"] == [1e308, 1e308]
    assert math.isfinite(out["confidence"])


# -- R4-SRV-09: fallback trust_env + check_urls, _body_limit x-api-key, rules_of LRU + reread, spawn ports & atexit --


def test_router_fallback_trust_env_and_url_validation():
    rt = router_mod.Router([SMALL], fallback={"url": "http://0.0.0.0:8100/v1", "model": "m", "below": 0.5})
    assert rt.fallback_client._trust_env is False

    with pytest.raises(SystemExit):
        router_mod.main(["--replicas", "http://127.0.0.1:8001", "--fallback", "not-a-url", "--fallback-model", "m"])


def test_router_body_limit_forwards_x_api_key():
    seen_headers = []

    def handler(req):
        if req.url.path == "/v1/capabilities":
            seen_headers.append(dict(req.headers))
            return httpx.Response(200, json={"limits": {"max_body_bytes": 100}})
        return httpx.Response(200)

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler))
    limit = asyncio.run(rt._body_limit(SMALL, {"x-api-key": b"secret-k"}))
    assert limit == 100
    assert seen_headers and seen_headers[0].get("x-api-key") == "secret-k"


def test_router_rules_of_uses_lru_and_rereads_after_await(monkeypatch):
    monkeypatch.setattr(router_mod, "RULES_KEYS", 2)

    async def handler(req):
        await asyncio.sleep(0.02)
        return httpx.Response(200, json={"models": [{"decision_rules": {"id": req.headers.get("x-api-key")}}]})

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(handler))

    async def go():
        # Two concurrent reads with different keys must BOTH remain cached (reread after await)
        await asyncio.gather(
            rt.rules_of(SMALL, {"x-api-key": "k1"}),
            rt.rules_of(SMALL, {"x-api-key": "k2"}),
        )
        assert len(rt.rules[SMALL][1]) == 2
        assert isinstance(rt.rules[SMALL][1], collections.OrderedDict)
        # Touch k1 so k2 is LRU, then add k3 -> only k2 evicted (size stays 2, not wiped to 1)
        await rt.rules_of(SMALL, {"x-api-key": "k1"})
        await rt.rules_of(SMALL, {"x-api-key": "k3"})
        assert len(rt.rules[SMALL][1]) == 2

    asyncio.run(go())


def test_router_spawn_validates_ports_and_refuses_port_override(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(SystemExit):
        router_mod.spawn(["0", "1"], 65535, [])
    with pytest.raises(SystemExit):
        router_mod.spawn(["0"], 0, [])
    with pytest.raises(SystemExit):
        router_mod.spawn(["0"], 9000, ["--port", "9999"])
    with pytest.raises(SystemExit):
        router_mod.spawn(["0"], 9000, ["--port=9999"])


# -- R4-SRV-10: SRV-1 backlog reservation, SRV-2 uncacheable think fallback, SRV-3 --port 0, SRV-4 lane, L1 temper --


def test_scheduler_reserves_slot_for_backlog_under_steady_short_traffic():
    srv = AppServer(Engine())
    srv.max_batch = 2
    srv.wait = 0.0
    srv.window = 0.0
    srv.backlog = []
    srv.sched_tokens = 10
    srv.sched_rate = 1e-4
    batches_seen = []
    orig_forward = srv.forward

    async def spy_forward(batch, slots):
        batches_seen.append(list(batch))
        return await orig_forward(batch, slots)

    srv.forward = spy_forward

    async def run():
        loop = asyncio.get_running_loop()
        long_fut = loop.create_future()
        short_futs = [loop.create_future() for _ in range(4)]
        # Put a long entry into backlog and 4 short entries in queue
        srv.backlog.append((([[1] * 20], [[1, 2]], long_fut, None, None), time.perf_counter() - 1.0, 20))
        for f in short_futs:
            srv.queue.put_nowait(([[1] * 5], [[1, 2]], f, None, None))
        w = loop.create_task(srv.worker())
        try:
            await asyncio.wait_for(asyncio.gather(long_fut, *short_futs), 2.0)
            # First engine call MUST include long_fut (slot reserved for backlog despite full short queue)
            assert any(e[2] is long_fut for e in batches_seen[0])
        finally:
            w.cancel()

    asyncio.run(run())


def test_think_failed_second_readout_is_not_cached():
    from basal.response_cache import ResponseCache

    class StubThink(think_mod.ThinkServer, AppServer):
        def __init__(self):
            AppServer.__init__(self, Engine())
            self.think = "auto"
            self.think_cal = {}
            self.think_cal_name = "off"
            self.think_tokens = 16
            self.think_log = None
            self.response_cache = ResponseCache(1024 * 1024, 600, "test")

        async def think_one(self, q):
            raise RuntimeError("sidecar down")

    srv = StubThink()

    async def go(c):
        r1 = await c.post("/v1/systemone", json={"state": "Doc", "questions": {"q": {"type": "noul"}}, "think": "force"})
        r2 = await c.post("/v1/systemone", json={"state": "Doc", "questions": {"q": {"type": "noul"}}, "think": "force"})
        return r1, r2

    r1, r2 = asyncio.run(on_app(srv, go))
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["answers"]["q"]["think"] == {"skipped": "error"}
    assert r2.headers.get("x-basal-cache") != "hit"
    assert srv.response_cache.hits == 0


def test_starting_handoff_reports_actual_bound_port_for_port_zero():
    st = server_mod.Starting("127.0.0.1", 0)
    assert st.httpd is not None and st.port and st.port > 0
    sock = st.handoff()
    try:
        assert sock is not None and sock.getsockname()[1] == st.port
    finally:
        sock.close()


@pytest.mark.parametrize("long_auto", [False, True])
def test_long_oom_reports_main_lane_in_usage(long_auto):
    srv = AppServer(Engine())
    srv.long_tokens = 2
    srv.long_auto = long_auto
    srv.long_fits_main = False
    srv.long_failed = False
    srv.long_entries = []
    srv.long_rate = 1e-4
    srv.gate = server_mod.LaneGate(0.05, cuda=False)
    srv.clients = 2  # ensure lane_of picks "long"

    def oom_long(groups, pol=None, between=None):
        raise RuntimeError("CUDA out of memory")

    srv.backend.run_long = oom_long

    async def go():
        w1 = asyncio.get_running_loop().create_task(srv.worker())
        w2 = asyncio.get_running_loop().create_task(srv.long_worker())
        await asyncio.sleep(0)
        try:
            out = await srv.decide({"state": "A long enough state text", "questions": {"q": {"type": "noul"}}})
            return out
        finally:
            w1.cancel()
            w2.cancel()

    out = asyncio.run(go())
    if long_auto:
        assert "lane" not in out["usage"]
    else:
        assert out["usage"]["lane"] == "main"
    assert srv.long_ooms == 1 and srv.long_failed is False


def test_temper_stabilized_at_extreme_temperatures():
    p = torch.tensor([0.7, 0.3], dtype=torch.float32)
    for T in (1e-40, 1e-50, 1e-300):
        out = server_mod.temper(p, T)
        assert torch.isfinite(out).all(), (T, out)
        assert out.tolist() == pytest.approx([1.0, 0.0])

    tie = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32)
    for T in (1e-40, 1e-50, 1e-300):
        out = server_mod.temper(tie, T)
        assert torch.isfinite(out).all(), (T, out)
        assert out.tolist() == pytest.approx([0.5, 0.5, 0.0])

    # Ordinary temperatures remain exact
    normal = server_mod.temper(p, 1.5)
    expected = torch.softmax(torch.log(p.clamp_min(1e-12)) / 1.5, -1)
    assert torch.equal(normal, expected)


# -- R4-SRV-11: trace.py think_cal={}, act kind, decision_rule key; server.py tool multi excl before validate_set ----


def test_trace_think_cal_empty_dict_act_kind_and_decision_rule_key():
    cal = {"prompt": 2, "thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.5},
                                                             "noul": {"confidence": 0.9}}}}}
    # Empty think_cal ({}) must NOT fall back to readout-1 cal
    qs = {"q": {"type": "choice", "criteria": ["a", "b"], "max_error": 0.05}}
    ans = {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}, "confidence": 0.8,
                 "abstain": True, "think": {"tokens": 5}}}
    tr = trace_mod.trace(qs, ans, cal, think_cal={})
    assert tr["q"]["threshold"] is None

    # act with list criteria ["true", "false"] has base="choice", NOT "noul"
    act_q = {"type": "act", "criteria": ["true", "false"], "max_error": 0.05,
             "costs": {"go": {"true": 0, "false": 5}, "human": {"true": 1, "false": 1}}, "defer": "human"}
    act_a = {"type": "act", "action": "go", "probabilities": {"true": 0.8, "false": 0.2}, "confidence": 0.8,
             "expected_costs": {"go": 1.0, "human": 1.0}}
    tr_act = trace_mod.trace({"a": act_q}, {"a": act_a}, cal)
    assert tr_act["a"]["threshold"] == 0.5  # choice threshold, not 0.9 noul threshold

    # decision_rule decided: chosen must be a["decision"]["key"]
    dr_q = {"type": "noul", "decision_rule": "r1"}
    dr_a = {"type": "noul", "noul": 0.4, "probabilities": {"true": 0.4, "false": 0.6}, "confidence": 0.6,
            "decision": {"key": "true", "rule_id": "r1", "certification": "none"}}
    tr_dr = trace_mod.trace({"d": dr_q}, {"d": dr_a}, cal)
    assert tr_dr["d"]["chosen"] == "true"


def test_tool_multi_validates_min_with_extra_exclusive_options():
    q = {
        "type": "tool", "multi": True,
        "tools": [
            {"type": "function", "function": {"name": "t1", "description": "one"}},
            {"type": "function", "function": {"name": "t2", "description": "two"}},
        ],
        "extra": ["none"],
        "min": 3,
    }
    with pytest.raises(server_mod.RequestError, match="min 3"):
        server_mod.to_items("s", {"q": q})


# -- R4-SRV-12: LaneGate deadlock, multi-policy stall, /v1/models read_pool + clear, decide_each log, think rows -----


def test_start_worker_releases_lane_gate_on_main_crash():
    srv = AppServer(Engine())
    srv.gate = server_mod.LaneGate(0.05, cuda=False)
    srv.gate.hold(True)

    async def crash():
        raise RuntimeError("boom")

    async def run():
        t = server_mod.start_worker(srv, crash, "main")
        await t

    asyncio.run(run())
    assert srv.gate.main_stalled is True
    assert srv.gate.held is False


def test_multi_policy_batch_registers_all_live_futures_for_stall():
    srv = AppServer(Engine())
    registered = []
    orig_started = srv.engine_started

    def spy_started(tokens, futs, lane="main"):
        registered.append(list(futs))
        return orig_started(tokens, futs, lane)

    srv.engine_started = spy_started

    async def run():
        loop = asyncio.get_running_loop()
        f1, f2 = loop.create_future(), loop.create_future()
        batch = [
            ([[1, 2]], [[1, 2]], f1, "pol_a", None),
            ([[1, 2]], [[1, 2]], f2, "pol_b", None),
        ]
        slots = asyncio.Semaphore(1)
        await slots.acquire()
        await srv.forward(batch, slots)
        return f1, f2

    f1, f2 = asyncio.run(run())
    # First policy call must register BOTH f1 and f2
    assert set(registered[0]) == {f1, f2}


def test_models_identity_read_clears_failed_future_and_uses_read_pool(monkeypatch):
    srv = AppServer(Engine())
    srv.md = Path(".")
    used_pool = []
    orig_read_pool = srv.read_pool

    def spy_read_pool():
        p = orig_read_pool()
        used_pool.append(p)
        return p

    srv.read_pool = spy_read_pool
    calls = [0]

    def flaky_content(_srv):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("transient read failure")
        _srv._model_content = "abc"
        return "abc"

    monkeypatch.setattr(server_mod, "content_of", flaky_content)
    monkeypatch.setattr(server_mod, "weights_of", lambda _srv: setattr(_srv, "_model_weights", "w") or "w")
    app = server_mod.http_app(srv, "fast")
    with TestClient(app, raise_server_exceptions=False) as c:
        r1 = c.get("/v1/models")
        assert r1.status_code == 500
        assert getattr(srv, "_identity_read", None) is None
        r2 = c.get("/v1/models")
        assert r2.status_code == 200
        assert len(used_pool) >= 2


def test_models_identity_read_failed_before_the_await_is_cleared_before_the_500(monkeypatch):
    """A read that has already failed when models() awaits it (here an executor that runs it inline; in the server a
    worker thread that raises at once): the 500 goes out without the loop turning, so the failed read must be let go by
    then, not by its done-callback on the next turn. Only Python 3.13+ returns the done future from run_in_executor
    (its _chain_future sets the state at once); 3.10-3.12 set it on a later turn, and the test passes either way."""
    import concurrent.futures

    class Inline(concurrent.futures.Executor):
        def submit(self, fn, *args, **kwargs):
            f = concurrent.futures.Future()
            try:
                f.set_result(fn(*args, **kwargs))
            except Exception as e:
                f.set_exception(e)
            return f

    srv = AppServer(Engine())
    srv.md = Path(".")
    srv.read_pool = Inline
    calls = [0]

    def flaky_content(_srv):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("transient read failure")
        _srv._model_content = "abc"
        return "abc"

    monkeypatch.setattr(server_mod, "content_of", flaky_content)
    monkeypatch.setattr(server_mod, "weights_of", lambda _srv: setattr(_srv, "_model_weights", "w") or "w")
    with TestClient(server_mod.http_app(srv, "fast"), raise_server_exceptions=False) as c:
        assert c.get("/v1/models").status_code == 500
        assert getattr(srv, "_identity_read", None) is None
        assert c.get("/v1/models").status_code == 200


def test_decide_each_passes_full_request_to_log_and_logs_all_error(tmp_path):
    log_path = tmp_path / "decisions.jsonl"
    srv = AppServer(Engine())
    srv.log = open(log_path, "a", encoding="utf-8")
    srv.log_requests = True

    async def run():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            # 1. Partial error
            body1 = {"state": "Doc", "errors": "per_question",
                     "questions": {"good": {"type": "noul"}, "bad": {"type": "bogus"}}}
            out1 = await srv.decide_each(body1)
            assert "good" in out1["answers"] and "error" in out1["answers"]["bad"]
            # 2. All-error
            body2 = {"state": "Doc", "errors": "per_question",
                     "questions": {"bad1": {"type": "bogus"}}}
            out2 = await srv.decide_each(body2)
            assert "error" in out2["answers"]["bad1"]
        finally:
            w.cancel()
            srv.log.close()

    asyncio.run(run())
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert set(lines[0]["request"]["questions"]) == {"good", "bad"}
    assert set(lines[1]["request"]["questions"]) == {"bad1"}


def test_think_rows_main_handles_skipped_api_key_and_endpoint_url(tmp_path, monkeypatch):
    data_file = tmp_path / "data.jsonl"
    out_file = tmp_path / "rows.jsonl"
    data_file.write_text(json.dumps({
        "id": "r1", "state": "s",
        "questions": {
            "q1": {"type": "noul", "instructions": "Q1?", "gold": "false"},
            "q2": {"type": "noul", "instructions": "Q2?", "ask_if": {"q1": ["true"]}, "gold": "true"},
        },
    }) + "\n", encoding="utf-8")
    seen = {}

    async def fake_over_http(endpoint, bodies, concurrency, api_key=None):
        seen["endpoint"] = endpoint
        seen["api_key"] = api_key
        return [{"answers": {"q1": {"type": "noul", "noul": 0.2, "probabilities": {"true": 0.2, "false": 0.8}},
                             "q2": None},
                 "usage": {"latency_ms": 5.0}}]

    import basal.calibrate as cal_mod
    monkeypatch.setattr(cal_mod, "over_http", fake_over_http)
    s = think_mod.rows_main([str(data_file), "--url", "http://127.0.0.1:8000/v1/systemone",
                             "--out", str(out_file), "--api-key", "k-secret"])
    assert seen["endpoint"] == "http://127.0.0.1:8000/v1/basal"
    assert seen["api_key"] == "k-secret"
    assert s["n"] == 1


# -- REQ-3, REQ-4, REQ-5 ---------------------------------------------------------------------------------------------


def test_req3_ask_if_refuses_ambiguous_key_and_level_text():
    # Case 1: score levels ["1", "2", "3"] -> keys "0","1","2", texts "1","2","3" ("1" is key "1" AND text of level "0")
    qs1 = {
        "s": {"type": "score", "instructions": "Rate", "levels": ["1", "2", "3"]},
        "g": {"type": "noul", "instructions": "Followup?", "ask_if": {"s": ["1"]}},
    }
    items1 = server_mod.to_items("Doc", qs1)
    with pytest.raises((server_mod.RequestError, ValueError)):
        server_mod.ask_gates(qs1, items1)

    # Case 2: score dict criteria with option_keys="hide" where text of "a" equals key "b"
    qs2 = {
        "s": {"type": "score", "instructions": "Rate", "criteria": {"a": "b", "b": "c"}, "option_keys": "hide"},
        "g": {"type": "noul", "instructions": "Followup?", "ask_if": {"s": ["b"]}},
    }
    items2 = server_mod.to_items("Doc", qs2)
    with pytest.raises((server_mod.RequestError, ValueError)):
        server_mod.ask_gates(qs2, items2)

    # Router gates_pass must not match an ambiguous value either
    answers = {"s": {"type": "score", "probabilities": {"a": 0.9, "b": 0.1}, "legend": {"a": "b", "b": "c"}}}
    assert router_mod.gates_pass(answers, {"s": ["b"]}) is False


def test_req4_limits_refuses_max_error_on_multi():
    for val in (0.05, "x", True):
        with pytest.raises(server_mod.RequestError, match="max_error"):
            server_mod.to_items("Doc", {"m": {"type": "multi", "criteria": ["a", "b"], "max_error": val}})
