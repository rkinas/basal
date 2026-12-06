"""Acceptance tests for minor review findings on request handling: requests that answered 500 where the client's
request was at fault (422), and small server bugs (API keys, option texts, booleans as numbers, unretrieved engine
errors, the stall limit of per-prompt engines). Each test follows the scenario of its finding through the public
surface where there is one: the HTTP app over a stub engine, or the function the finding names."""
import asyncio
import gc
import hashlib
import json
import logging

import pytest
import torch
from starlette.testclient import TestClient

import basal.server as server_module
from basal.server import Server, check_body, http_app
from tests.test_server import FakeServer


class CheckedServer(FakeServer):
    """A server over the stub engine (fixed position probabilities) that checks the body as basal-serve does."""
    async def serve(self, body):
        check_body(body)
        return await self._run(body)


def post(body, probs=(0.5, 0.5), srv=None):
    srv = srv or CheckedServer(probs if callable(probs) else list(probs))
    c = TestClient(http_app(srv, "fast"), raise_server_exceptions=False)
    r = c.post("/v1/systemone", content=json.dumps(body, allow_nan=True).encode(),
               headers={"content-type": "application/json"})
    return r, srv


def not_fixed(fid, why):
    """A finding still open on the fixed branch: the test stays, and flips loudly (strict) once the fix lands."""
    return pytest.mark.xfail(strict=True, reason=f"MK-{fid}: not fixed: {why}")


# -- L1: an integer beyond float range in a task's max_error -------------------------------------------------------

@pytest.mark.parametrize("q", [
    {"type": "classify", "labels": {"a": "A", "b": "B"}, "max_error": 10**400},
    {"type": "verify", "claims": ["the sky is green"], "max_error": [10**400]},
], ids=["classify", "verify-list"])
def test_mk_l1__task_max_error_beyond_float_range_is_422_not_500(q):
    r, srv = post({"state": "The sky is blue.", "questions": {"q": q}})
    assert r.status_code == 422, (r.status_code, r.text)
    assert srv.entries == 0


# -- L2: an act question whose expected cost overflows ---------------------------------------------------------------

def test_mk_l2__act_expected_cost_that_overflows_is_not_a_500():
    """Every cost at the largest float: the probability-weighted sum of a row rounds past it (inf), and the answer
    could not be written as JSON (500 after the engine ran). A clean refusal (422) or a finite answer is fine."""
    big = 1.7976931348623157e308
    crit = {"a": "A", "b": "B", "c": "C"}
    q = {"type": "act", "instructions": "What?", "criteria": crit,
         "costs": {"go": {k: big for k in crit}, "stop": {k: 0 for k in crit}}}
    r, _ = post({"state": "s", "questions": {"q": q}}, probs=(0.22033112740060226, 0.4350809116950199,
                                                            0.3445879609043778))
    assert r.status_code in (200, 422), (r.status_code, r.text)
    if r.status_code == 200:
        costs = r.json()["answers"]["q"]["expected_costs"]
        assert all(abs(v) < float("inf") for v in costs.values())


# -- L3: ask_if on a choice whose list keys are not all strings ----------------------------------------------------

def _gated(values):
    return {"state": "s", "questions": {
        "q": {"type": "choice", "instructions": "Which?", "criteria": [1, "b", None]},
        "g": {"type": "noul", "instructions": "Is it so?", "ask_if": {"q": values}}}}


def test_mk_l3__ask_if_value_not_among_mixed_type_keys_is_422_not_500():
    r, _ = post(_gated(["zzz"]), probs=(0.2, 0.3, 0.5))
    assert r.status_code == 422, (r.status_code, r.text)


@pytest.mark.parametrize("named,asked", [("1", True), ("null", False)])
def test_mk_l3__ask_if_can_name_a_non_string_key_by_its_json_text(named, asked):
    """The answer writes the key 1 as "1" (and None as "null"): ask_if names them the same way. One option order,
    and the stub engine gives the first option (the key 1) the highest probability, so 1 is the answer."""
    srv = CheckedServer([0.6, 0.3, 0.1])
    srv.orders = 1
    r, _ = post(_gated([named]), srv=srv)
    assert r.status_code == 200, (r.status_code, r.text)
    a = r.json()["answers"]
    assert a["q"]["choice"] == 1, a
    assert (a["g"] is not None) == asked, a


# -- L4: a TimeoutError raised inside a request is not --request-timeout -------------------------------------------

class TimeoutServer(FakeServer):
    """The real Server.serve (with --request-timeout) over a decide that raises TimeoutError, or sleeps."""
    def __init__(self, sleep=None):
        super().__init__([0.5, 0.5])
        self.request_timeout, self.sleep = 30.0, sleep

    async def decide(self, body, **_):
        if self.sleep:
            await asyncio.sleep(self.sleep)
            return {}
        raise TimeoutError("reading the decision log timed out")


def test_mk_l4__timeout_error_inside_a_request_is_not_reported_as_request_timeout():
    srv = TimeoutServer()
    r, _ = post({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x?"}}}, srv=srv)
    assert r.status_code != 504, r.text
    assert "request-timeout" not in r.text
    srv = TimeoutServer(sleep=5)  # the real timeout still answers 504
    srv.request_timeout = 0.2
    r, _ = post({"state": "s", "questions": {"q": {"type": "noul", "instructions": "x?"}}}, srv=srv)
    assert r.status_code == 504 and "request-timeout" in r.text, r.text


# -- L5: basal-viz on a request where ask_if skips a question -------------------------------------------------------

def test_mk_l5__viz_compares_a_request_whose_ask_if_skipped_a_question():
    from basal.viz import compare_served
    res = {"questions": [
        {"qname": "q", "label_key": None, "keys": ["a", "b"], "calibrated": [0.7, 0.3]},
        {"qname": "g", "label_key": None, "keys": ["true", "false"], "calibrated": [0.6, 0.4]}]}
    served = {"answers": {"q": {"probabilities": {"a": 0.7, "b": 0.3}}, "g": None}}
    out = compare_served(res, served)
    assert out["questions"][0]["served_max_diff"] == pytest.approx(0.0)
    assert out["questions"][1]["served_max_diff"] is None


# -- L6: a state cached when a prompt ends exactly at the cut --------------------------------------------------------

def test_mk_l6__prompt_ending_at_the_cut_does_not_break_the_next_call():
    """The CUDA graph engine's long lane on the CPU (its real forwards, stubbed set-up, as the repository's tests of
    its paths): one prompt of the group is the state itself, so its readout lies inside the root. The first call
    cached that root; the second call read it from the cache and failed ("a readout inside a cached root")."""
    from basal.engine import StateCache
    from tests.test_graph_engine_paths import _llama_backend
    be, _ = _llama_backend()
    be.state_cache, be.state_cache_match = StateCache(1 << 26), "whole"
    be.encode = lambda prompts: [list(p) for p in prompts]
    be._readout = lambda h, lids: [h[i, : len(x)].tolist() for i, x in enumerate(lids)]
    root = torch.randint(3, 61, (9,), generator=torch.Generator().manual_seed(3)).tolist()
    groups = [([root, root + [50, 51], root + [60, 61, 62, 63]], [[1, 2]] * 3, len(root))]
    first = be.run_long(groups)
    second = be.run_long(groups)
    assert torch.allclose(torch.tensor(second[0]), torch.tensor(first[0]), atol=1e-5)


# -- L7: the shared-prefix eager looped forward with a Coda longer than the Core --------------------------------------

def test_mk_l7__coda_longer_than_core_is_refused_or_served_correctly(tmp_path):
    """A looped Gemma 4 layout of 2 prelude + 2 core + 3 coda layers (the third Coda layer full attention where the
    slot it shares with Core pass 3 is sliding) under early exit: the shared-prefix forward failed with a tensor size
    error. A refusal when the model is loaded, or the answers of the forward without prefix sharing, are both fine."""
    from safetensors.torch import save_file

    from basal.varloop import VARLOOP_CONFIG_FILE, VARLOOP_GATES_FILE, VarLoopForward
    from tests.test_varloop import _make_gate_state_dict, _TinyGemma4Model
    types = ["sliding_attention", "full_attention"] * 3 + ["full_attention"]
    model = _TinyGemma4Model(types, D=64, window=4, softcap=30.0, seed=17).eval()
    _, sd = _make_gate_state_dict(2, 64, 16, awaken=True, seed=18)
    md = tmp_path / "looped"
    md.mkdir()
    (md / VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": 2, "n_block2": 1, "n_block3": 1, "n_coda": 3, "gate_rank": 16, "default_passes": 2,
        "max_passes": 4, "rms_eps": 1e-6, "arch": "gemma4"}), encoding="utf-8")
    save_file(sd, str(md / VARLOOP_GATES_FILE))
    prefix = [3, 6, 9, 12, 15, 18]
    toks = [prefix + [30, 31, 32], prefix + [50, 51], prefix + [70, 71, 72, 73]]
    lids = [[4, 14, 24]] * len(toks)
    for T, tau in ((2, 0.5), (3, 0.0)):
        try:
            vf = VarLoopForward(model, md, num_passes=T, exit_tau=tau)
        except ValueError as e:  # refused at load, with a message
            assert "coda" in str(e).lower() or "core" in str(e).lower(), e
            continue
        _, p_full = vf.forward_batch(toks, lids, two_way=False)
        p_soam = vf._run_soam_group(toks, lids)
        for pf, ps in zip(p_full, p_soam):
            assert torch.allclose(torch.tensor(pf), torch.tensor(ps), atol=1e-5)


# -- L8: LlamaCppBackend.parse on a llama-server without n_probs ------------------------------------------------------

def test_mk_l8__llamacpp_reply_without_probabilities_has_a_message():
    from basal.engine import LlamaCppBackend
    with pytest.raises(Exception) as e:
        LlamaCppBackend.parse({"content": "A", "tokens": [65], "stop": True}, [65, 66])
    assert not isinstance(e.value, KeyError), repr(e.value)
    assert "probabilit" in str(e.value).lower() or "n_probs" in str(e.value), str(e.value)


# -- L9: API keys with non-ASCII characters -------------------------------------------------------------------------

@pytest.mark.parametrize("header", ["x-api-key", "authorization"])
def test_mk_l9__non_ascii_api_key_authenticates(tmp_path, header):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from basal.auth import ApiKeys, protect
    secret = "klucz-zażółć-gęślą-jaźń"
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "k", "sha256": hashlib.sha256(secret.encode()).hexdigest()}]}),
                    encoding="utf-8")
    app = protect(Starlette(routes=[Route("/x", lambda _: JSONResponse({"ok": True}))]), ApiKeys(path))
    c = TestClient(app)
    value = secret.encode() if header == "x-api-key" else b"Bearer " + secret.encode()
    assert c.get("/x", headers={header: value}).status_code == 200
    assert c.get("/x", headers={header: b"wrong"}).status_code == 401


# -- L10: non-string option keys given as a list are shown as JSON --------------------------------------------------

@pytest.mark.parametrize("t", ["choice", "multi"])
def test_mk_l10__non_string_list_keys_are_shown_to_the_model_as_json(t):
    seen = []

    def probs(prompt, ids):
        seen.append(prompt if isinstance(prompt, str) else "".join(map(chr, prompt)))  # (character tokens)
        return [1.0 / len(ids)] * len(ids)
    q = {"type": t, "instructions": "Which value?", "criteria": [None, True, "b"]}
    r, _ = post({"state": "s", "questions": {"q": q}}, probs=probs)
    assert r.status_code == 200, r.text
    keys = set(r.json()["answers"]["q"]["probabilities"]) if t == "choice" else None
    if keys is not None:
        assert keys == {"null", "true", "b"}
    text = "\n".join(seen)
    assert "null" in text and "true" in text
    assert "None" not in text and "True" not in text


# -- L11: "threshold": true on multi --------------------------------------------------------------------------------

def test_mk_l11__boolean_threshold_on_multi_is_refused():
    q = {"type": "multi", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}, "threshold": True}
    r, srv = post({"state": "s", "questions": {"q": q}})
    assert r.status_code == 422, (r.status_code, r.text)
    assert srv.entries == 0


# -- L12: a failed engine call with SOAM off ------------------------------------------------------------------------

class FailingServer(FakeServer):
    """SOAM off: one queue entry per branch. The stub engine takes every queued entry into one call and fails it
    as basal-serve's worker does (server._fail on every entry of the call)."""
    async def _run(self, body):
        self.queue = asyncio.Queue()

        async def worker():
            while True:
                batch = [await self.queue.get()]
                while not self.queue.empty():
                    batch.append(self.queue.get_nowait())
                self.entries += len(batch)
                server_module._fail([e[2] for e in batch], RuntimeError("CUDA out of memory (stub engine)"))
        w = asyncio.get_running_loop().create_task(worker())
        await asyncio.sleep(0)
        try:
            return await self.decide(body)
        finally:
            w.cancel()


def test_mk_l12__failed_engine_call_with_soam_off_logs_no_unretrieved_futures(caplog):
    srv = FailingServer([0.5, 0.5], soam=False)
    body = {"state": "s", "questions": {f"q{i}": {"type": "noul", "instructions": f"Question {i}?"}
                                        for i in range(8)}}
    check_body(body)
    caplog.set_level(logging.ERROR, logger="asyncio")
    with pytest.raises(RuntimeError, match="out of memory"):
        asyncio.run(srv._run(body))
    assert srv.entries >= 8
    gc.collect()
    never = [r for r in caplog.records if "never retrieved" in r.getMessage()]
    assert not never, f"{len(never)} 'Future exception was never retrieved' lines"


# -- L13: the main-lane stall limit of per-prompt engines -----------------------------------------------------------

def test_mk_l13__stall_limit_of_a_per_prompt_engine_counts_every_prompt():
    """An Ollama engine runs every prompt of a queue entry as its own forward. With the measured speed of 2.5 s per
    2,000-token prompt, an entry of 200 such prompts takes about 500 s; the limit the call gets (--stall-s auto) must
    not be below that, or the request fails as ENGINE_STALLED (and the server exits with --stall-exit on)."""
    from basal.engine import OllamaBackend
    srv = Server.__new__(Server)
    srv.stall_s, srv.kind, srv.lanes = "auto", "ollama", None
    rate = 1 / 800  # seconds per prompt token, measured by an earlier call of one prompt
    srv.call_rate, srv.call_measured = rate, True
    limits = []

    class Engine(OllamaBackend):
        def __init__(self):  # (no Ollama to reach)
            pass

        def run_shared(self, groups, policy=None):
            limits.extend(w[1] for w in (srv.watched or {}).values())
            return [[[0.5, 0.5] for _ in g[0]] for g in groups]
    srv.backend = Engine()
    n, length = 200, 2000
    prompts = [[7] * (length - 1) + [i % 50] for i in range(n)]

    class Slots:
        def release(self):
            pass

    async def call():
        fut = asyncio.get_running_loop().create_future()
        await srv.forward([(prompts, [[1, 2]] * n, fut, None, None)], Slots())
        return await fut
    out = asyncio.run(call())
    assert len(out) == n
    assert limits, "the call was not watched"
    expected = n * length * rate
    assert limits[0] >= expected, f"limit {limits[0]:.0f} s for a call expected to take {expected:.0f} s"
