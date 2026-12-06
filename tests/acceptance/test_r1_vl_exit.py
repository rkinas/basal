"""Acceptance tests for the round-1 VarLoop findings VL-11 .. VL-21 (exit decisions, WorkSet selection edges, runtime
flags, varloop.json validation, docstrings), written from the reviewers' descriptions of the reviewed code.

Every test builds tiny seeded CPU fixtures (the looped Llama and Gemma 4 helpers of tests/test_varloop.py and the
controller / gate writers of tests/test_varloop_cortex.py) and runs in a second or two. CUDA-graph-only parts are
skipped without CUDA."""
from __future__ import annotations

import copy
import json
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from basal import v6v7_ext as v67
from basal import varloop as vl
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from basal.varloop import VARLOOP_CONFIG_FILE, VARLOOP_GATES_FILE, VarLoopConfig, VarLoopForward
from basal.varloop_graph import VarLoopGemma4Graph, VarLoopLlamaGraph
from tests.test_varloop import (_make_gate_state_dict, _save_varloop_gemma4_files, _save_varloop_llama,
                                _TinyGemma4Model)
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_varloop_env(monkeypatch):
    """Every VARLOOP_* variable of the calling shell is cleared, so each test sees exactly the flags it sets."""
    for k in list(os.environ):
        if k.startswith("VARLOOP_"):
            monkeypatch.delenv(k, raising=False)


def _rows(seqs):
    S = max(map(len, seqs))
    ids = torch.tensor([list(s) + [0] * (S - len(s)) for s in seqs])
    ro = torch.tensor([[len(s) - 1] for s in seqs], dtype=torch.long)
    return ids, ro


LLAMA_SEQS = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19], [5, 12, 99, 100, 101, 7], [44, 12, 13]]
LLAMA_LIDS = [[10, 20, 30, 40]] * len(LLAMA_SEQS)
GEMMA_SEQS = [[3, 6, 9, 12, 15, 18, 30, 31, 32], [3, 6, 9, 12, 15, 18, 50, 51], [3, 6, 9, 12, 15, 18, 70, 71, 72, 73]]
GEMMA_LIDS = [[4, 14, 24]] * len(GEMMA_SEQS)


# ---------------------------------------------------------------------------------------------------------------------
# VL-11: searchsorted assumes every readout position made the working set
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["v2", "v1"])
def test_r1_vl_11__more_readouts_than_the_working_set_never_maps_a_readout_to_another_token(which):
    """With more readout positions than w_suffix + k_topk, the selection either keeps every readout (each new readout
    index points at its own token) or refuses clearly; it never returns another token's index for a readout."""
    torch.manual_seed(0)
    L, w_suffix, k_topk = 32, 2, 2
    ro = torch.tensor([[3, 8, 13, 18, 23, 28]])  # six readouts, a working set of four
    try:
        if which == "v2":
            w_idx, new_ro = v67.select_w_idx_from_sal(torch.randn(1, L), L, w_suffix, k_topk, ro=ro)
        else:
            q, k = torch.randn(1, 4, L, 8), torch.randn(1, 2, L, 8)
            w_idx, new_ro = vg._select_workset_indices(q, k, L, w_suffix, k_topk, ro=ro)
    except (ValueError, AssertionError, NotImplementedError):
        return
    assert bool((new_ro < w_idx.shape[1]).all()), (w_idx, new_ro)
    assert w_idx.gather(1, new_ro).tolist() == ro.tolist(), (w_idx, new_ro)


# ---------------------------------------------------------------------------------------------------------------------
# VL-12: phi(p >= 12) allocates a tensor at call time (CUDA-graph capture); the 1e30 sentinel overflows in fp16
# ---------------------------------------------------------------------------------------------------------------------
def _controller(tmp_path, device="cpu", D=32):
    md = tmp_path / "ctrl"
    md.mkdir(parents=True, exist_ok=True)
    _write_tiny_v6_controller(md, D=D)
    return v67.PackedV6V7Controller.from_dir(md, device)


@pytest.mark.xfail(strict=True, reason="VL-12: for 3.1: phi(p >= 12) still builds a tensor at call time "
                   "(performance; the fp16 part is fixed)")
def test_r1_vl_12__phi_beyond_eleven_passes_needs_no_new_tensor_at_call_time(tmp_path, monkeypatch):
    """phi(p) for p >= 12 is served without building a tensor at call time (which a CUDA graph capture cannot do), and
    its value is still phi_causal(p)."""
    ctrl = _controller(tmp_path)
    refs = {p: v67.phi_causal(p, torch.device("cpu")) for p in (12, 13, 40)}
    v1 = torch.randn(1, 3, ctrl.hidden)
    ref_anchor = v1 + (refs[12] @ ctrl.tau_anchor).to(v1.dtype)

    def no_alloc(*a, **k):
        raise AssertionError("a tensor was built at call time")

    monkeypatch.setattr(v67, "phi_causal", no_alloc)
    monkeypatch.setattr(torch, "tensor", no_alloc)
    got = {p: ctrl.phi(p) for p in refs}
    anchor = ctrl.mod_anchor(v1, 12)
    monkeypatch.undo()
    for p, ref in refs.items():
        assert torch.equal(got[p], ref), p
    assert torch.allclose(anchor, ref_anchor, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (CUDA graph capture)")
def test_r1_vl_12__phi_beyond_eleven_passes_inside_cuda_graph_capture(tmp_path):
    """A pass index of 12 inside a CUDA graph capture works and replays the right anchor shift."""
    ctrl = _controller(tmp_path, device="cuda")
    v1 = torch.randn(1, 4, ctrl.hidden, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ctrl.mod_anchor(v1, 1)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = ctrl.mod_anchor(v1, 12)
    g.replay()
    torch.cuda.synchronize()
    ref = v1.cpu() + v67.phi_causal(12, torch.device("cpu")) @ ctrl.tau_anchor.cpu()
    assert torch.allclose(out.cpu(), ref, atol=1e-5)


def test_r1_vl_12__fp16_salience_selects_like_fp32():
    """Salience in float16 (where 1e30 does not fit) selects the same working set and readout indices as the same
    values in float32, with no overflow error."""
    torch.manual_seed(3)
    L = 40
    sal16 = torch.randn(2, L).half()
    ro = torch.tensor([[30], [35]])
    twl = torch.tensor([33, 36])
    want = v67.select_w_idx_from_sal(sal16.float(), L, 4, 4, ro=ro, twl=twl)
    got = v67.select_w_idx_from_sal(sal16, L, 4, 4, ro=ro, twl=twl)
    assert got[0].tolist() == want[0].tolist()
    assert got[1].tolist() == want[1].tolist()


# ---------------------------------------------------------------------------------------------------------------------
# VL-13: _dump_exit_stats uses a fixed .tmp path (race between workers) and hides failures
# ---------------------------------------------------------------------------------------------------------------------
def _stats_obj(path):
    return SimpleNamespace(rt_cfg=SimpleNamespace(exit_stats_file=str(path)),
                           lm=SimpleNamespace(norm=SimpleNamespace(weight=torch.zeros(2))),
                           exit_totals={"exited": 3, "deep": 1, "calls": 2, "mode": "coda_lens"}, u1_a16_stats=None)


def test_r1_vl_13__exit_stats_write_does_not_use_a_shared_fixed_temp_path(tmp_path):
    """Another writer's temporary file at '<stats>.tmp' (here a directory occupying that name) does not stop this
    writer: each writer uses its own temporary name, so the stats file is still written."""
    sf = tmp_path / "exit_stats.json"
    (tmp_path / "exit_stats.json.tmp").mkdir()
    vg._dump_exit_stats(_stats_obj(sf))
    assert sf.is_file(), "the stats file was not written"
    data = json.loads(sf.read_text())
    assert data["exited"] == 3 and data["deep"] == 1 and data["calls"] == 2


def test_r1_vl_13__exit_stats_write_failure_is_reported(tmp_path, caplog, capsys, recwarn):
    """A stats file that cannot be written (its folder is missing) is reported (a warning, a log record or a line on
    stderr), not swallowed silently."""
    sf = tmp_path / "missing" / "exit_stats.json"
    caplog.set_level(logging.DEBUG)
    try:
        vg._dump_exit_stats(_stats_obj(sf))
    except OSError:
        return  # raised: not hidden
    err = capsys.readouterr()
    reported = bool(caplog.records) or len(recwarn) > 0 or bool(err.err.strip()) or bool(err.out.strip())
    assert reported, "the failed write was hidden"


# ---------------------------------------------------------------------------------------------------------------------
# VL-14: Llama forward_with_exit omits **self._cd_kw (re-reads the VARLOOP_CD_* environment per request)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gate", [False, True])
def test_r1_vl_14__llama_exit_path_keeps_the_start_up_contrast_settings(tmp_path, monkeypatch, gate):
    """VARLOOP_CD_* is read once at start-up: changing it after the graph is built does not change the answers of
    VarLoopLlamaGraph.forward_with_exit (Coda-Lens path and CoreGate path), as it does not change its signature."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    if gate:
        _write_tiny_core_gate(md, D=64, bias_logit=-3.0)  # p_gate ~0.05: every row goes deep
    g = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=0.5, contrast_omega=0.5, compile=False)
    ids, ro = _rows(LLAMA_SEQS)
    readout = CodeReadout(model.get_output_embeddings())
    _, p_ref, used = g.forward_with_exit(ids, ro, readout, LLAMA_LIDS, tau=1.0, compiled=False)
    assert used.tolist() == [3] * len(LLAMA_SEQS)
    sig = g.signature_options()
    monkeypatch.setenv("VARLOOP_CD_RMS_MATCH", "1")
    monkeypatch.setenv("VARLOOP_CD_REF", "prev")
    _, p_env, _ = g.forward_with_exit(ids, ro, readout, LLAMA_LIDS, tau=1.0, compiled=False)
    assert g.signature_options() == sig
    assert torch.allclose(p_env, p_ref, atol=1e-6, rtol=0), f"max diff {(p_env - p_ref).abs().max()}"


@pytest.mark.parametrize("gate", [False, True])
def test_r1_vl_14__invalid_cd_environment_after_start_up_does_not_fail_requests(tmp_path, monkeypatch, gate):
    """An invalid VARLOOP_CD_REF set after start-up is not re-parsed by a request on the Llama exit path."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    if gate:
        _write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    g = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=0.5, contrast_omega=0.5, compile=False)
    ids, ro = _rows(LLAMA_SEQS)
    readout = CodeReadout(model.get_output_embeddings())
    monkeypatch.setenv("VARLOOP_CD_REF", "bogus")
    _, p, used = g.forward_with_exit(ids, ro, readout, LLAMA_LIDS, tau=1.0, compiled=False)
    assert used.tolist() == [3] * len(LLAMA_SEQS) and bool(torch.isfinite(p).all())


# ---------------------------------------------------------------------------------------------------------------------
# VL-15: forward_with_exit(tau=None) returns pass-1 answers on a T-pass model
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_vl_15__llama_forward_with_exit_without_tau_runs_every_pass(tmp_path):
    """Without an exit threshold (none at start-up, none passed), VarLoopLlamaGraph.forward_with_exit answers with all
    T passes, as the eager reference at T passes, not with the pass-1 answers."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    vf = VarLoopForward(model, md, num_passes=3)
    _, p_t3 = vf.forward_batch(LLAMA_SEQS, LLAMA_LIDS, num_passes=3)
    _, p_t1 = vf.forward_batch(LLAMA_SEQS, LLAMA_LIDS, num_passes=1)
    assert (torch.tensor(p_t3) - torch.tensor(p_t1)).abs().max() > 1e-4  # pass 1 and pass 3 differ on this fixture
    g = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=None, compile=False)
    ids, ro = _rows(LLAMA_SEQS)
    readout = CodeReadout(model.get_output_embeddings())
    try:
        _, p, used = g.forward_with_exit(ids, ro, readout, LLAMA_LIDS, tau=None, compiled=False)
    except (ValueError, NotImplementedError):
        return  # a clear refusal is acceptable
    assert used.tolist() == [3] * len(LLAMA_SEQS)
    assert torch.allclose(p, torch.tensor(p_t3), atol=1e-5), f"max diff {(p - torch.tensor(p_t3)).abs().max()}"


def test_r1_vl_15__llama_flat_forward_with_exit_without_tau_runs_every_pass(tmp_path):
    """The flat (single-row SOAM) exit forward without a threshold also answers with all T passes."""
    from basal.engine import GraphBackend

    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    vf = VarLoopForward(model, md, num_passes=3)
    _, p_t3 = vf.forward_batch(LLAMA_SEQS, LLAMA_LIDS, num_passes=3)
    g = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=None, compile=False)
    readout = CodeReadout(model.get_output_embeddings())

    class _Pack(tuple):
        pass

    pk = _Pack(GraphBackend._pack([list(s) for s in LLAMA_SEQS]))
    pk.two_way = False
    try:
        _, p, used = g.forward_flat_with_exit([pk], [0], pad_id=0, readout=readout, lids=LLAMA_LIDS, tau=None,
                                              has_tw=False, compiled=False)
    except (ValueError, NotImplementedError):
        return
    assert used.tolist() == [3] * len(LLAMA_SEQS)
    assert torch.allclose(p, torch.tensor(p_t3), atol=1e-5), f"max diff {(p - torch.tensor(p_t3)).abs().max()}"


def test_r1_vl_15__gemma_forward_with_exit_without_tau_runs_every_pass(tmp_path):
    """VarLoopGemma4Graph.forward_with_exit without a threshold answers with all T passes."""
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    vf = VarLoopForward(model, md, num_passes=2)
    _, p_t2 = vf.forward_batch(GEMMA_SEQS, GEMMA_LIDS, num_passes=2)
    _, p_t1 = vf.forward_batch(GEMMA_SEQS, GEMMA_LIDS, num_passes=1)
    assert (torch.tensor(p_t2) - torch.tensor(p_t1)).abs().max() > 1e-4
    g = VarLoopGemma4Graph(model, md, num_passes=2, exit_tau=None)
    ids, ro = _rows(GEMMA_SEQS)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    try:
        _, p, used = g.forward_with_exit(ids, ro, readout, GEMMA_LIDS, tau=None)
    except (ValueError, NotImplementedError):
        return
    assert used.tolist() == [2] * len(GEMMA_SEQS)
    assert torch.allclose(p, torch.tensor(p_t2), atol=1e-5), f"max diff {(p - torch.tensor(p_t2)).abs().max()}"


# ---------------------------------------------------------------------------------------------------------------------
# VL-16: _trim_sliding assumes Coda-1 and Core pass-2 slots share a layer type
# ---------------------------------------------------------------------------------------------------------------------
def _save_gemma_odd_core(tmp_path, seed=41, D=64):
    """8 alternating sliding / full layers split 2 prelude + (1 + 2) core + 3 coda: with an odd core, Coda layer i and
    Core layer i have different types (core starts sliding, coda starts full)."""
    types = ["sliding_attention", "full_attention"] * 4
    model = _TinyGemma4Model(types, D=D, window=4, softcap=30.0, seed=seed).eval()
    cfg = VarLoopConfig(n_prelude=2, n_block2=1, n_block3=2, n_coda=3, gate_rank=16, default_passes=2, max_passes=4,
                        rms_eps=1e-6, arch="gemma4")
    _, sd = _make_gate_state_dict(cfg.n_core, D, 16, awaken=True, seed=seed + 1)
    md = tmp_path / f"vl_gemma4_oddcore_{seed}"
    md.mkdir(parents=True, exist_ok=True)
    (md / VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": 2, "n_block2": 1, "n_block3": 2, "n_coda": 3, "gate_rank": 16, "default_passes": 2,
        "max_passes": 4, "rms_eps": 1e-6, "arch": "gemma4",
    }), encoding="utf-8")
    save_file(sd, str(md / VARLOOP_GATES_FILE))
    return md, model


@pytest.mark.parametrize("tau", [0.0, 1.0])
def test_r1_vl_16__shared_prefix_reads_match_single_rows_when_coda_and_core_types_differ(tmp_path, tau):
    """On a looped Gemma whose Coda layer i is full attention where Core layer i is sliding, the shared-prefix (SOAM)
    exit path gives each prompt the answer it gets alone: every prompt exits at pass 1 (tau 0) or runs both passes
    (tau 1), over a prefix longer than the sliding window. Refusing the layout at load, clearly, is also acceptable."""
    md, model = _save_gemma_odd_core(tmp_path)
    prefix = [3, 6, 9, 12, 15, 18, 21, 24]  # 8 tokens > window 4
    toks = [prefix + [30, 31, 32], prefix + [50, 51], prefix + [70, 71, 72, 73]]
    lids = [[4, 14, 24]] * len(toks)
    try:
        vf = VarLoopForward(model, md, num_passes=2)
    except ValueError as e:  # a clear refusal at load (the eager forward does not serve this layout) is acceptable
        assert "Coda" in str(e) or "attention type" in str(e) or "sliding" in str(e), e
        return
    _, alone = vf.forward_batch(toks, lids, num_passes=1 if tau == 0.0 else 2)
    shared = vf._run_soam_group(toks, lids, num_passes=2, exit_tau=tau)
    diff = (torch.tensor(shared) - torch.tensor(alone)).abs().max().item()
    assert diff < 1e-5, f"shared-prefix answers differ from single rows by {diff}"


# ---------------------------------------------------------------------------------------------------------------------
# VL-17: the exit comparison differs between engines; a NaN gate exits at pass 1
# ---------------------------------------------------------------------------------------------------------------------
def _nan_gate(md, D=64):
    _write_tiny_core_gate(md, D=D, bias_logit=float("nan"))


def test_r1_vl_17__nan_core_gate_does_not_exit_at_pass_one_in_eager(tmp_path):
    """A CoreGate probability of NaN is not 'confident': the eager looped forward either refuses it or runs every
    pass (answers equal to the T-pass reference), never exits at pass 1."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    ref = VarLoopForward(model, md, num_passes=3)
    _, p_t3 = ref.forward_batch(LLAMA_SEQS, LLAMA_LIDS, num_passes=3)
    _nan_gate(md)
    vf = VarLoopForward(model, md, num_passes=3, exit_tau=0.5)
    try:
        _, p = vf.forward_batch(LLAMA_SEQS, LLAMA_LIDS)
    except (ValueError, RuntimeError, FloatingPointError):
        return
    assert vf.last_exit_stats["exited"] == 0, vf.last_exit_stats
    assert torch.allclose(torch.tensor(p), torch.tensor(p_t3), atol=1e-5)


def test_r1_vl_17__nan_core_gate_does_not_exit_at_pass_one_in_the_llama_graph(tmp_path):
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    _, p_t3 = VarLoopForward(model, md, num_passes=3).forward_batch(LLAMA_SEQS, LLAMA_LIDS, num_passes=3)
    _nan_gate(md)
    g = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=0.5, compile=False)
    ids, ro = _rows(LLAMA_SEQS)
    readout = CodeReadout(model.get_output_embeddings())
    try:
        _, p, used = g.forward_with_exit(ids, ro, readout, LLAMA_LIDS, compiled=False)
    except (ValueError, RuntimeError, FloatingPointError):
        return
    assert used.tolist() == [3] * len(LLAMA_SEQS)
    assert torch.allclose(p, torch.tensor(p_t3), atol=1e-5)


def test_r1_vl_17__nan_core_gate_does_not_exit_at_pass_one_in_the_gemma_graph(tmp_path):
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    _, p_t2 = VarLoopForward(model, md, num_passes=2).forward_batch(GEMMA_SEQS, GEMMA_LIDS, num_passes=2)
    _nan_gate(md)
    g = VarLoopGemma4Graph(model, md, num_passes=2, exit_tau=0.5)
    ids, ro = _rows(GEMMA_SEQS)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    try:
        _, p, used = g.forward_with_exit(ids, ro, readout, GEMMA_LIDS)
    except (ValueError, RuntimeError, FloatingPointError):
        return
    assert used.tolist() == [2] * len(GEMMA_SEQS)
    assert torch.allclose(p, torch.tensor(p_t2), atol=1e-5)


def test_r1_vl_17__eager_and_graph_take_the_same_exit_decision_at_the_threshold(tmp_path):
    """A gate probability within float32 rounding of the threshold (p = sigmoid(0.85) in float32, tau a quarter ulp
    above it) gives the same exit decision, and the same answers, in the eager forward and the Llama graph."""
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    _write_tiny_core_gate(md, D=64, bias_logit=0.85)  # fc1 = 0: p_gate = sigmoid(0.85) exactly, for every row
    p = float(torch.sigmoid(torch.tensor(0.85, dtype=torch.float32)))
    tau = p + 2.0 ** -26  # rounds to p in float32
    assert float(torch.tensor(tau, dtype=torch.float32)) == p
    vf = VarLoopForward(model, md, num_passes=3, exit_tau=tau)
    _, p_e = vf.forward_batch(LLAMA_SEQS, LLAMA_LIDS)
    eager_deep = vf.last_exit_stats["deep"]
    g = VarLoopLlamaGraph(model, md, num_passes=3, exit_tau=tau, compile=False)
    ids, ro = _rows(LLAMA_SEQS)
    _, p_g, used = g.forward_with_exit(ids, ro, CodeReadout(model.get_output_embeddings()), LLAMA_LIDS,
                                       compiled=False)
    graph_deep = int((used == 3).sum())
    assert eager_deep == graph_deep, f"eager sent {eager_deep} rows deep, the graph {graph_deep}"
    assert torch.allclose(p_g, torch.tensor(p_e), atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# VL-18: the exit decision uses only the first prompt's codes per unit
# ---------------------------------------------------------------------------------------------------------------------
def _cpu_graph_backend(model, g):
    from basal.engine import GraphBackend

    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=True)
    be.model = model
    be.varloop_graph = g
    be.llama = None
    be.gemma = None
    be.llama_flat = False
    be.pb = None
    be.stream = None
    be.softcap = g.softcap
    be.head = model.get_output_embeddings().weight.detach()
    be._v6v7_op = False
    be.shared = True
    be.prefix = False
    be.state_cache = None
    be.PLAIN_LENS = (32, 64)
    be.BATCHES = (1, 2, 4)
    be.TOKEN_BUDGET = 1024
    be.SHARE_SPLIT_ROOTS = False
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()
    return be


def _confident_and_unsure_codes(model, md, prompt):
    """Two code lists for one prompt: one the pass-1 readout is sure of (max p > 0.9), one it is not (max p < 0.6)."""
    vf = VarLoopForward(model, md, num_passes=2)
    _, p = vf.forward_batch([prompt], [list(range(2, 128))], num_passes=1)
    p = torch.tensor(p[0])
    codes = list(range(2, 128))
    order = p.argsort(descending=True).tolist()
    sure = [codes[order[0]], codes[order[-1]]]
    best, unsure = 1.0, None
    for a in range(len(order) - 1):
        i, j = order[a], order[a + 1]
        c = float(max(p[i], p[j]) / (p[i] + p[j]))
        if c < best:
            best, unsure = c, [codes[i], codes[j]]
    return sure, unsure


def _gemma_exit_backend(tmp_path, tau):
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True, seed=17)
    g = VarLoopGemma4Graph(model, md, num_passes=2, merge=True, exit_tau=tau)
    return md, model, _cpu_graph_backend(model, g)


def test_r1_vl_18__a_question_sharing_a_prompt_gets_its_own_exit_decision(tmp_path):
    """Two questions on the same prompt with different codes form one unit. The second question, whose own pass-1
    readout is unsure (so alone it runs both passes), gets the answer it gets alone, even when the first question's
    codes are confident."""
    prompt = [5, 12, 23, 7, 9, 14, 3, 21]
    md, model, be = _gemma_exit_backend(tmp_path, tau=0.75)
    sure, unsure = _confident_and_unsure_codes(model, md, prompt)
    alone = torch.tensor(be.run_shared([([prompt], [unsure])])[0][0])
    grouped = be.run_shared([([prompt, prompt], [sure, unsure])])[0]
    got = torch.tensor(grouped[1])
    assert torch.allclose(got, alone, atol=1e-5), f"grouped {got.tolist()} vs alone {alone.tolist()}"


def test_r1_vl_18__answers_on_a_shared_prompt_do_not_depend_on_question_order(tmp_path):
    """The same two questions on one prompt, listed in either order, get the same answers."""
    prompt = [5, 12, 23, 7, 9, 14, 3, 21]
    md, model, be = _gemma_exit_backend(tmp_path, tau=0.75)
    sure, unsure = _confident_and_unsure_codes(model, md, prompt)
    a = be.run_shared([([prompt, prompt], [sure, unsure])])[0]
    b = be.run_shared([([prompt, prompt], [unsure, sure])])[0]
    assert torch.allclose(torch.tensor(a[0]), torch.tensor(b[1]), atol=1e-5)
    assert torch.allclose(torch.tensor(a[1]), torch.tensor(b[0]), atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# VL-19: inert flags switch the serving policy and the signature
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("flag,value", [("VARLOOP_WORKSET", "1"), ("VARLOOP_POSTCODA_CLEAN_CD", "0.1"),
                                        ("VARLOOP_P1_CONF_GUARD", "0.9")])
def test_r1_vl_19__a_flag_with_no_effect_at_one_pass_changes_neither_policy_nor_signature(tmp_path, monkeypatch,
                                                                                           flag, value):
    """On a looped Gemma served at one pass, the WorkSet, post-Coda clean CD and pass-1 guard do nothing (the answers
    are unchanged); so they switch neither the V6 operating point (which turns prefix sharing and the state cache off)
    nor the decision signature."""
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True, seed=17)
    ids, ro = _rows(GEMMA_SEQS)
    g0 = VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=1, merge=True)
    h0 = g0.forward(ids, ro=ro)
    monkeypatch.setenv(flag, value)
    g1 = VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=1, merge=True)
    assert torch.equal(g1.forward(ids, ro=ro), h0)  # the flag is inert here
    assert bool(g1.uses_v6v7_operating_point) == bool(g0.uses_v6v7_operating_point)
    assert g1.signature_options() == g0.signature_options()


def test_r1_vl_19__workset_on_a_moe_model_changes_neither_policy_nor_signature(tmp_path, monkeypatch):
    """The WorkSet never runs on a MoE model; VARLOOP_WORKSET=1 there leaves the answers, the operating point and the
    signature as without it."""
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True, seed=17)
    ids, ro = _rows(GEMMA_SEQS)
    g0 = VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert g0._has_moe
    h0 = g0.forward(ids, ro=ro)
    monkeypatch.setenv("VARLOOP_WORKSET", "1")
    g1 = VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert torch.equal(g1.forward(ids, ro=ro), h0)
    assert bool(g1.uses_v6v7_operating_point) == bool(g0.uses_v6v7_operating_point)
    assert g1.signature_options() == g0.signature_options()


# ---------------------------------------------------------------------------------------------------------------------
# VL-20: varloop.json is barely validated
# ---------------------------------------------------------------------------------------------------------------------
_GOOD = {"n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1, "gate_rank": 16, "default_passes": 3,
         "max_passes": 5, "rms_eps": 1e-6, "arch": "llama"}


@pytest.mark.parametrize("bad", [
    {"n_prelude": -1, "n_block2": 3},
    {"n_coda": -2, "n_block3": 4},
    {"default_passes": 0},
    {"default_passes": 6, "max_passes": 5},
    {"gate_rank": 0},
    {"rms_eps": -1e-6},
    {"rms_eps": float("nan")},
], ids=["negative_prelude", "negative_coda", "zero_passes", "default_above_max", "zero_rank", "negative_eps",
        "nan_eps"])
def test_r1_vl_20__invalid_varloop_json_is_refused_at_load(tmp_path, bad):
    """A varloop.json with impossible values is refused when it is read, with a clear error."""
    (tmp_path / VARLOOP_CONFIG_FILE).write_text(json.dumps({**_GOOD, **bad}), encoding="utf-8")
    assert vl.load_varloop_config is not None
    with pytest.raises((ValueError, SystemExit)):
        vl.load_varloop_config(tmp_path)


def test_r1_vl_20__a_valid_varloop_json_still_loads(tmp_path):
    (tmp_path / VARLOOP_CONFIG_FILE).write_text(json.dumps(_GOOD), encoding="utf-8")
    c = vl.load_varloop_config(tmp_path)
    assert (c.n_prelude, c.n_core, c.n_coda, c.default_passes) == (1, 2, 1, 3)


# ---------------------------------------------------------------------------------------------------------------------
# VL-21: docstrings misstate which Coda layers stay bf16; dead constants / attributes
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_vl_21__rowfp8_docstring_matches_which_coda_layers_stay_unquantized(tmp_path):
    """VarLoopLlamaGraph._quant_rowfp8's docstring and its effect agree: where it says every Coda layer stays BF16, no
    Coda projection is row-FP8 after quantising an 8-layer model (2 Coda layers) with --fp8-bf16-layers 1."""
    from basal import varloop_kernels as vk

    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=8, hidden=128, inter=256, heads=4, kv_heads=2, rank=16,
                                          awaken=True, bias=False, seed=29)
    doc = VarLoopLlamaGraph._quant_rowfp8.__doc__ or ""
    claims_all_coda = bool(re.search(r"\ball\s+coda\b", doc, re.I))
    g = VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True, fp8="row", fp8_bf16_layers=1)
    coda = range(g.cfg_vl.n_prelude + g.cfg_vl.n_core, len(g.layers))
    quantized = [i for i in coda for m in (g.layers[i].self_attn, g.layers[i].mlp)
                 for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
                 if isinstance(getattr(m, name, None), vk.RowFP8Linear)]
    quantized += [i for i in coda for d in (g.qkv, g.gu) if i in d and isinstance(d[i][0], vk.RowFP8Linear)]
    assert not (claims_all_coda and quantized), f"docstring says every Coda layer stays BF16; quantized: {quantized}"


_DEAD = [
    ("basal/varloop_graph.py", r"\b_gemma4_rms\b"),       # a module function nothing calls
    ("basal/varloop_graph.py", r"\bgates_rank\b"),       # a parameter of _llama_gated_layer_step never read
    ("basal/varloop_graph.py", r"\blogical_types\b"),     # an attribute set and never read
    ("basal/varloop_graph.py", r"\b_fp8_mode\b"),         # an attribute set and never read
    ("basal/varloop.py", r"\bphys_of\b"),                 # a nested helper of _trim_sliding never called
    ("basal/varloop.py", r"\bCHUNK\b"),                   # a class constant never read
    ("basal/varloop.py", r"\bMAX_BATCH_TOKENS\b"),        # a class constant never read
    ("basal/varloop.py", r"\bself\.prefix\b"),            # an attribute set and never read
]


@pytest.mark.parametrize("path,pattern", _DEAD, ids=["_gemma4_rms", "gates_rank", "logical_types", "_fp8_mode",
                                                    "phys_of", "CHUNK", "MAX_BATCH_TOKENS", "self_prefix"])
def test_r1_vl_21__no_dead_constant_or_attribute_is_left(path, pattern):
    """Each name the review lists as dead is either gone or used: it never appears exactly once (defined, unread)."""
    text = (ROOT / path).read_text(encoding="utf-8")
    n = len(re.findall(pattern, text))
    assert n != 1, f"{pattern} in {path}: defined once, never read"

