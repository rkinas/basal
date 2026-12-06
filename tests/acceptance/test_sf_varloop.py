"""Acceptance tests for review findings on the looped (VarLoop) forwards: WorkSet v2 with the contrast step, the
z-score of a one-token row, readouts beyond the working set, Coda key / value slots of the eager forward when the
Coda has more layers than the Core, host syncs in the Riccati step and VARLOOP_CD_REF=prev on the Llama paths.

Each test was written from the review's description of the scenario; tiny random-weight models on the CPU."""
from __future__ import annotations

import copy
import json

import pytest
import torch
from safetensors.torch import save_file

from basal import v6v7_ext as v67
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from basal.varloop import VARLOOP_CONFIG_FILE, VARLOOP_GATES_FILE, VarLoopForward
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_v6_controller

S_, F_ = "sliding_attention", "full_attention"
LIDS = [20, 121]


# --- SF-H-09.1: WorkSet v2 + contrast step, forward_with_exit against forward ------------------------------------------

def _workset_model(tmp_path, monkeypatch):
    """A dense tiny looped Gemma 4 model with a V6 controller (WorkSet on by default), a small working set (4 + 4
    tokens) and no core gate: forward_with_exit sends every row deep under the pass-1 guard (exit tau off)."""
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "1.0")  # the guard path, but pass 1 is never kept (max p < 1)
    monkeypatch.setenv("VARLOOP_POSTCODA_CLEAN_CD", "0")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False  # (WorkSet runs on dense models only)
    _write_tiny_v6_controller(md, D=64)
    return md, model


def _rows_batch():
    g = torch.Generator().manual_seed(7)
    rows = [torch.randint(1, 100, (n,), generator=g).tolist() for n in (40, 33)]
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    last = torch.tensor([len(r) - 1 for r in rows])
    return ids, last[:, None], last


def test_sf_h_09_1__workset_v2_contrast_exit_path_equals_fixed_pass_forward(tmp_path, monkeypatch):
    """WorkSet v2, three passes, contrast_omega 0.5, with tokens the second pass selected but the third did not:
    forward_with_exit (every row deep) answers as forward. Only the reviewer's symptom is checked, that the two
    forwards disagree; it holds however the contrast step treats those tokens, if both forwards treat them alike."""
    md, model = _workset_model(tmp_path, monkeypatch)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=True, exit_tau="off", contrast_omega=0.5)
    assert g.rt_cfg.workset and g.rt_cfg.workset_v2 and g.core_gate is None and g.exit_tau is None
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    ids, ro, twl = _rows_batch()

    sel = []
    real = v67.select_w_idx_from_sal

    def spy(*a, **k):
        out = real(*a, **k)
        sel.append(out[0].clone())
        return out
    monkeypatch.setattr(v67, "select_w_idx_from_sal", spy)
    _, p_exit, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * 2, twl=twl)
    assert passes.tolist() == [3, 3]
    assert len(sel) == 2  # the working set of pass 2, then of pass 3
    stale = [set(sel[0][b].tolist()) - set(sel[1][b].tolist()) for b in range(2)]
    assert any(stale), "the scenario needs tokens selected in pass 2 but not in pass 3"

    h = g.forward(ids, ro=ro, twl=twl)[:, 0]
    rw, ci, pm = readout.rows([LIDS] * 2)
    p_fixed = CodeReadout.probs_of(readout.logits(h, rw), ci, pm)
    assert torch.allclose(p_exit, p_fixed, atol=1e-6, rtol=0), (p_exit - p_fixed).abs().max()


# --- SF-H-09.2: zscore_rows of a one-token row ----------------------------------------------------------------------

def test_sf_h_09_2__zscore_of_a_one_token_row_is_finite():
    """A padded row with one active token (act_hi 0) is normalised to 0, not NaN (std of one value); its padding stays
    -inf and the other row is normalised as before."""
    sal = torch.randn(2, 6, generator=torch.Generator().manual_seed(3))
    out = v67.zscore_rows(sal, torch.tensor([5, 0]))
    assert torch.isfinite(out[1, 0]) and float(out[1, 0]) == 0.0, out[1].tolist()
    assert torch.isinf(out[1, 1:]).all() and (out[1, 1:] < 0).all()
    want = (sal[0] - sal[0].mean()) / sal[0].std().clamp_min(1e-5)
    assert torch.allclose(out[0], want, atol=1e-6)


def test_sf_h_09_2__zscore_of_one_position_rows_is_finite():
    """Rows of length 1 (L == 1, no padding information) are normalised to 0, not NaN."""
    out = v67.zscore_rows(torch.randn(3, 1, generator=torch.Generator().manual_seed(4)))
    assert torch.isfinite(out).all() and torch.equal(out, torch.zeros_like(out)), out.tolist()


# --- SF-H-09.3: more readouts than the working set holds -------------------------------------------------------------

def test_sf_h_09_3__every_readout_stays_in_the_working_set():
    """Four readouts with w_suffix 1 + k_topk 1: each readout is selected and new_ro points at it inside w_idx (no
    index one past the end)."""
    sal = torch.randn(2, 10, generator=torch.Generator().manual_seed(5))
    ro = torch.tensor([[2, 4, 6, 8], [1, 3, 5, 9]])
    w_idx, new_ro = v67.select_w_idx_from_sal(sal, 10, 1, 1, ro=ro)
    assert int(new_ro.max()) < w_idx.shape[1], (w_idx.tolist(), new_ro.tolist())
    assert torch.equal(w_idx.gather(1, new_ro), ro)


# --- SF-H-10.1: eager looped Gemma 4, more Coda layers than Core layers -------------------------------------------------

def _coda_heavy(tmp_path, types=None):
    """2 prelude + 2 core (sliding, full) + 3 coda (sliding, full, full) layers: Coda and Core agree in type where both
    exist (the eager forward's check), the third Coda layer has no Core layer beside it."""
    types = types or [S_, F_, S_, F_, S_, F_, F_]
    model = tv._TinyGemma4Model(types, D=64, window=4, softcap=30.0, seed=17).eval()
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _, sd = tv._make_gate_state_dict(2, 64, 16, awaken=True, seed=18)
    md = tmp_path / "coda_heavy"
    md.mkdir()
    (md / VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": 2, "n_block2": 1, "n_block3": 1, "n_coda": 3, "gate_rank": 16, "default_passes": 2,
        "max_passes": 4, "rms_eps": 1e-6, "arch": "gemma4"}), encoding="utf-8")
    save_file(sd, str(md / VARLOOP_GATES_FILE))
    return md, model


def _shared_prefix_answers_as_alone(model, md, T):
    prefix = [3, 6, 9, 12, 15, 18, 21, 24]
    toks = [prefix + [30, 31, 32], prefix + [50, 51], prefix + [70, 71, 72, 73]]
    lids = [[4, 14, 24]] * 3
    _, want = VarLoopForward(model, md, num_passes=T).forward_batch(toks, lids)
    vf = VarLoopForward(model, md, num_passes=T, exit_tau=1.0)
    got = vf.run_groups([(toks, lids)])[0]
    assert vf.last_exit_stats["deep"] == 3
    for g, w in zip(got, want):
        assert torch.allclose(torch.tensor(g), torch.tensor(w), atol=1e-5), (g, w)


@pytest.mark.parametrize("T", [2, 3])
def test_sf_h_10_1__shared_prefix_with_more_coda_than_core_layers(tmp_path, T):
    """n_coda 3 > n_core 2, a shared prefix longer than the window and Coda-Lens early exit (every row deep): the
    shared-prefix run answers as the prompts alone, or the layout is refused at load naming the two layers whose
    attention types differ. It never fails at the first shared-prefix request."""
    md, model = _coda_heavy(tmp_path)
    try:
        VarLoopForward(model, md, num_passes=T)
    except ValueError as e:
        assert "differ in attention type" in str(e), str(e)
        return
    _shared_prefix_answers_as_alone(model, md, T)


@pytest.mark.parametrize("T", [2, 3, 4])
def test_sf_h_10_1__more_coda_than_core_layers_whose_shared_slots_agree_answer_as_alone(tmp_path, T):
    """The control of the test above: n_coda 3 > n_core 2 with the types of the shared slots agreeing (prelude S F,
    core S F, coda S F S) loads, and its shared-prefix run with Coda-Lens early exit answers as the prompts alone."""
    md, model = _coda_heavy(tmp_path, types=[S_, F_, S_, F_, S_, F_, S_])
    _shared_prefix_answers_as_alone(model, md, T)


# --- SF-H-10.2: the Riccati step's host sync ---------------------------------------------------------------------------

class _NoHostSync:
    """Fails any Python-level read of a tensor's value (item, tolist, bool, float, int) while active."""
    NAMES = ("item", "tolist", "__bool__", "__float__", "__int__")

    def __enter__(self):
        self.saved = {n: getattr(torch.Tensor, n) for n in self.NAMES}

        def make(n):
            def boom(*a, **k):
                raise AssertionError(f"host sync: Tensor.{n}")
            return boom
        for n in self.NAMES:
            setattr(torch.Tensor, n, make(n))
        return self

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(torch.Tensor, n, f)
        return False


def _riccati_reference(h_cand, h_prev, d_prev, eps, rho):
    df = h_cand.float() - h_prev.float()
    n_prev = d_prev.float().norm(dim=-1, keepdim=True)
    sc = torch.where(n_prev > 1e-6, (rho * n_prev / df.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1.0),
                     torch.ones_like(n_prev))
    mixed = h_prev.float() + df * sc
    r_ref = h_cand.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    r_mix = mixed.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return (mixed * (r_ref / r_mix)).to(h_cand.dtype)


def test_sf_h_10_2__riccati_step_reads_no_tensor_value_on_the_host():
    """_riccati_step with rho > 0 and a previous delta (pass 3 on): no host sync (it runs inside a captured CUDA
    graph), and the damped step is the reference formula for capped and uncapped rows."""
    g = torch.Generator().manual_seed(9)
    h_prev = torch.randn(2, 5, 16, generator=g)
    h_cand = h_prev + torch.randn(2, 5, 16, generator=g)
    d_prev = torch.randn(2, 5, 16, generator=g)
    d_prev[1] *= 100.0  # row 1: the cap is far above its step (uncapped); row 0 capped
    with _NoHostSync():
        out, d = vg._riccati_step(h_cand, h_prev, d_prev, eps=1e-6, rho=0.5)
    want = _riccati_reference(h_cand, h_prev, d_prev, 1e-6, 0.5)
    assert torch.allclose(out, want, atol=1e-5)
    assert torch.allclose(d, out.float() - h_prev.float(), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sf_h_10_2__riccati_step_is_capturable_in_a_cuda_graph():
    """The Riccati step captures into a CUDA graph (no .item() during capture) and its replay equals the eager step."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9)
    h_prev = torch.randn(2, 5, 64, device=dev, generator=g, dtype=torch.bfloat16)
    h_cand = (h_prev.float() + torch.randn(2, 5, 64, device=dev, generator=g)).to(torch.bfloat16)
    d_prev = torch.randn(2, 5, 64, device=dev, generator=g)
    eager, _ = vg._riccati_step(h_cand, h_prev, d_prev, eps=1e-6, rho=0.5)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm-up outside the capture
        vg._riccati_step(h_cand, h_prev, d_prev, eps=1e-6, rho=0.5)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, _ = vg._riccati_step(h_cand, h_prev, d_prev, eps=1e-6, rho=0.5)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


# --- SF-M-04.1: VARLOOP_CD_REF=prev on the Llama looped paths ----------------------------------------------------------

def test_sf_m_04_1__cd_ref_prev_is_applied_or_refused_never_ignored(tmp_path, monkeypatch):
    """VARLOOP_CD_REF=prev with a contrast step and three passes, on VarLoopLlamaGraph and the eager VarLoopForward:
    either refused at construction, or the answer differs from VARLOOP_CD_REF=first (never silently pass 1)."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]]
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    ro = torch.tensor([[len(s) - 1] for s in seqs])

    def graph_h():
        return vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True,
                                    contrast_omega=0.5).forward(ids, ro=ro, compiled=False)[:, 0]

    def eager_h():
        return VarLoopForward(model, md, num_passes=3, contrast_omega=0.5).forward_batch(seqs)[0]

    for run in (graph_h, eager_h):
        monkeypatch.setenv("VARLOOP_CD_REF", "first")
        first = run()
        monkeypatch.setenv("VARLOOP_CD_REF", "prev")
        try:
            prev = run()
        except ValueError as e:
            assert "VARLOOP_CD_REF" in str(e)
            continue
        assert not torch.allclose(prev, first, atol=1e-6), f"{run.__name__}: prev answered as first"
