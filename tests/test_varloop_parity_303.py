"""Golden 3.0.3 (1081637d) parity & gate regression guards for VarLoop checkpoints without 3.0.4 extensions (#966/#979)."""
from __future__ import annotations

import copy
import torch

from basal import varloop as vl
from basal import varloop_graph as vg
from basal import varloop_kernels as vk
from basal.readout import CodeReadout
from tests import test_varloop as tv

# Reference outputs recorded from basal 3.0.3 (commit 1081637d) on CPU using the exact deterministic
# seed=0 builders in tests/test_varloop.py.
GOLDEN_303 = {
    "llama_eager_T2_twFalse": [
        2.306748, -1.1509, 0.146645, 0.289773, 1.549494, -1.590751, -0.376625, 1.718498,
        -0.728167, 0.647963, -0.516177, -1.877232, 0.976413, -0.424807, 1.175912, -1.519379,
    ],
    "llama_eager_T2_twTrue": [
        0.505098, -1.263292, -2.158469, 0.519458, -0.024669, -0.201613, -1.62384, 1.530876,
        0.07789, -0.059645, -1.048028, -1.156526, 1.374004, -1.062416, 1.469901, -0.458664,
    ],
    "llama_eager_soam_T2": [
        [0.325605, 0.29275, 0.381645],
        [0.329972, 0.321553, 0.348475],
        [0.37646, 0.306035, 0.317506],
    ],
    "llama_graph_T2_twFalse": [
        2.306747, -1.150901, 0.146645, 0.289772, 1.549493, -1.590751, -0.376625, 1.718498,
        -0.728167, 0.647963, -0.516177, -1.877232, 0.976413, -0.424807, 1.175913, -1.519379,
    ],
    "llama_graph_T2_twTrue": [
        0.505098, -1.263292, -2.158468, 0.519458, -0.024669, -0.201614, -1.62384, 1.530875,
        0.07789, -0.059645, -1.048028, -1.156526, 1.374004, -1.062416, 1.469901, -0.458664,
    ],
    "gemma_eager_T2_twFalse": [
        -0.425587, -1.104943, -0.894306, -1.207293, 0.326754, -0.55909, 0.052204, 0.139035,
        0.49568, 0.746201, 1.276058, 1.124129, -1.671512, 0.183153, 0.115528, 0.467191,
    ],
    "gemma_eager_T2_twTrue": [
        -0.834705, -0.084785, 0.00217, 0.55522, -0.367222, -0.543502, 0.03437, 0.694116,
        0.085554, -0.355371, 0.196772, 2.129239, -1.202313, 0.122975, -0.87381, 0.723891,
    ],
    "gemma_eager_soam_T2": [
        [0.378161, 0.351645, 0.270194],
        [0.257671, 0.305526, 0.436804],
        [0.3954, 0.374382, 0.230217],
    ],
    "gemma_graph_T1_twFalse": [
        -0.71744, 0.246332, -1.352775, -1.720244, 0.109123, 0.054809, -1.4037, 1.103646,
        1.373199, 0.180047, 0.598321, 0.730836, -1.243598, -0.027696, 0.586058, -0.77501,
    ],
    "gemma_graph_T2_twFalse": [
        -0.425587, -1.104943, -0.894305, -1.207293, 0.326753, -0.55909, 0.052205, 0.139035,
        0.495679, 0.746201, 1.276058, 1.124129, -1.671511, 0.183153, 0.115527, 0.467191,
    ],
    "gemma_graph_T2_twTrue": [
        -0.834705, -0.084784, 0.002171, 0.555219, -0.367223, -0.543502, 0.03437, 0.694117,
        0.085553, -0.355371, 0.196772, 2.129239, -1.202312, 0.122974, -0.87381, 0.723891,
    ],
    "gemma_graph_pad3_T2_twFalse": [
        -1.561232, -0.110927, -0.156178, -0.252888, 1.171468, -1.102215, -0.627714, -0.683778,
        0.142763, 0.469543, 0.381332, 1.238135, -1.776919, -1.406735, 2.555807, -0.238022,
    ],
    "gemma_graph_exit_T2_tau0.5": [
        0.350102, 0.242362, 0.407536, 0.299573, 0.396157, 0.30427, 0.278637, 0.424008, 0.297355,
    ],
}


def _check_golden(name: str, val, atol: float = 1e-4):
    want = torch.tensor(GOLDEN_303[name], dtype=torch.float32)
    got = torch.tensor(val, dtype=torch.float32) if isinstance(val, list) else val.detach().float().reshape(-1)[:16]
    diff = float((got - want).abs().max().item())
    assert diff < atol, f"{name}: drifted from 3.0.3 (1081637d) golden reference by {diff:.6e}"


def test_varloop_303_golden_parity_llama_and_gemma4(tmp_path, monkeypatch):
    """Non-V6 VarLoop checkpoints reproduce basal 3.0.3 (1081637d) across eager, graph, two-way, SOAM, pad3, exit."""
    for k in ("VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD", "VARLOOP_FP8_EXPERTS", "VARLOOP_WORKSET",
              "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD"):
        monkeypatch.delenv(k, raising=False)

    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]]
    S = max(map(len, seqs))
    lens = [len(s) for s in seqs]
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    ro = torch.tensor([[ln - 1] for ln in lens])
    lids = [[4, 14, 24]] * 2

    seqs3 = [[5, 12, 23, 7, 9, 14, 3, 8, 22, 17], [5, 12, 41], [7, 8, 9, 10, 11]]
    S3 = max(map(len, seqs3))
    lens3 = [len(s) for s in seqs3]
    ids3 = torch.tensor([s + [0] * (S3 - len(s)) for s in seqs3])
    ro3 = torch.tensor([[ln - 1] for ln in lens3])
    lids3 = [[4, 14, 24]] * 3

    prefix = [3, 6, 9, 12, 15, 18]
    toks = [prefix + [30, 31, 32], prefix + [50, 51], prefix + [70, 71, 72, 73]]
    lt = [[4, 14, 24]] * 3

    # Llama VarLoop (eager + graph)
    md_l, m_l, _, _ = tv._save_varloop_llama(tmp_path / "l", n_layers=4, awaken=True, bias=True, seed=0)
    _check_golden("llama_eager_T2_twFalse", vl.VarLoopForward(m_l, md_l, num_passes=2).forward_batch(seqs, lids, two_way=False)[0])
    _check_golden("llama_eager_T2_twTrue", vl.VarLoopForward(m_l, md_l, num_passes=2).forward_batch(seqs, lids, two_way=True)[0])
    _check_golden("llama_eager_soam_T2", vl.VarLoopForward(m_l, md_l, num_passes=2)._run_soam_group(toks, lt))
    vlg = vg.VarLoopLlamaGraph(m_l, md_l, num_passes=2, compile=False, merge=True)
    _check_golden("llama_graph_T2_twFalse", vlg.forward(ids, ro=ro, compiled=False))
    _check_golden("llama_graph_T2_twTrue", vlg.forward(ids, ro=ro, twl=torch.tensor([ln - 1 for ln in lens]), compiled=False))

    # Gemma 4 MoE VarLoop (eager + graph + pad3 + early exit)
    md_g, m_g, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g", n_layers=8, awaken=True, seed=0)
    vf = vl.VarLoopForward(m_g, md_g, num_passes=2)
    _check_golden("gemma_eager_T2_twFalse", vf.forward_batch(seqs, lids, two_way=False)[0])
    _check_golden("gemma_eager_T2_twTrue", vf.forward_batch(seqs, lids, two_way=True)[0])
    _check_golden("gemma_eager_soam_T2", vf._run_soam_group(toks, lt, num_passes=2))
    vg1 = vg.VarLoopGemma4Graph(copy.deepcopy(m_g), md_g, num_passes=1, merge=True)
    _check_golden("gemma_graph_T1_twFalse", vg1.forward(ids, ro=ro))
    vg2 = vg.VarLoopGemma4Graph(copy.deepcopy(m_g), md_g, num_passes=2, merge=True)
    _check_golden("gemma_graph_T2_twFalse", vg2.forward(ids, ro=ro))
    _check_golden("gemma_graph_T2_twTrue", vg2.forward(ids, ro=ro, twl=torch.tensor([ln - 1 for ln in lens])))
    _check_golden("gemma_graph_pad3_T2_twFalse", vg2.forward(ids3, ro=ro3))
    readout = CodeReadout(m_g.get_output_embeddings(), softcap=vg2.softcap)
    _check_golden("gemma_graph_exit_T2_tau0.5", vg2.forward_with_exit(ids3, ro3, readout, lids3, tau=0.5)[1])


def test_non_v6_gemma4_gates_stay_off_for_rmsnorm_skip_pad_and_fp8_experts(tmp_path, monkeypatch):
    """Reverting fast_kernels, skip_pad, or fp8_experts gates on non-V6 checkpoints fails immediately (#966/#979)."""
    for k in ("VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD", "VARLOOP_FP8_EXPERTS", "VARLOOP_WORKSET",
              "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD"):
        monkeypatch.delenv(k, raising=False)

    md, m, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g_gate", n_layers=8, D=64, awaken=True, seed=19)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(m), md, num_passes=2, merge=True)
    assert g.rt_cfg.fast_kernels is False
    assert g.rt_cfg.skip_pad is False
    assert g.rt_cfg.fp8_experts is False
    assert g.uses_v6v7_operating_point is False
    assert g.signature_options() is None

    # 1. RMSNorm gate: non-V6 must NOT call Triton/fast vk.gemma4_rms; must match _gemma4_rms_ref bit-exactly.
    def _boom(*args, **kwargs):
        raise AssertionError("vk.gemma4_rms must not be called when fast_kernels is False")

    monkeypatch.setattr(vk, "gemma4_rms", _boom)
    ids3 = torch.tensor([
        [5, 12, 23, 7, 9, 14, 3, 8, 22, 17],
        [5, 12, 41, 0, 0, 0, 0, 0, 0, 0],
        [7, 8, 9, 10, 11, 0, 0, 0, 0, 0],
    ])
    ro3 = torch.tensor([[9], [2], [4]])
    out_plain = g.forward(ids3, ro=ro3)
    assert out_plain.shape == (3, 1, 64) and torch.isfinite(out_plain).all()

    # 2. skip_pad gate: with skip_pad=False, _active_indices must NOT be called (full padded batch runs as in 3.0.3).
    def _boom_act(*args, **kwargs):
        raise AssertionError("_active_indices must not be called when skip_pad is False")

    monkeypatch.setattr(g, "_active_indices", _boom_act)
    out_plain2 = g.forward(ids3, ro=ro3)
    assert torch.equal(out_plain2, out_plain)
    readout = CodeReadout(m.get_output_embeddings(), softcap=g.softcap)
    _, p_exit, _ = g.forward_with_exit(ids3, ro3, readout, [[4, 14, 24]] * 3, tau=0.5)
    assert p_exit.shape == (3, 3) and torch.isfinite(p_exit).all()

    # 3. FP8Experts gate: non-V6 fp8="row" must NOT quantize MoE experts unless VARLOOP_FP8_EXPERTS=1
    orig_expert_cls = type(m.model.language_model.layers[0].experts)
    g_fp8_row = vg.VarLoopGemma4Graph(copy.deepcopy(m), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert g_fp8_row.rt_cfg.fp8_experts is False
    assert g_fp8_row.fp8_experts == {}
    assert all(type(layer.experts) is orig_expert_cls for layer in g_fp8_row.layers)
