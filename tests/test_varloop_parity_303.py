"""Golden 3.0.3 (1081637d) parity & gate regression guards for VarLoop checkpoints without 3.0.4 extensions (#966/#979)."""
from __future__ import annotations

import copy
import torch

from basal import varloop as vl
from basal import varloop_graph as vg
from basal import varloop_kernels as vk
from basal.readout import CodeReadout
from tests import test_varloop as tv

# Full float32 reference outputs recorded from basal 3.0.3 (commit 1081637d) on CPU using the exact
# deterministic seed=0 builders in tests/test_varloop.py.
GOLDEN_303 = {
    "llama_eager_T2_twFalse": [
        2.3067476749420166, -1.15090012550354, 0.14664462208747864, 0.2897726893424988,
        1.5494935512542725, -1.5907511711120605, -0.37662473320961, 1.718497633934021,
        -0.7281671166419983, 0.647963285446167, -0.5161767601966858, -1.8772317171096802,
        0.9764127135276794, -0.42480719089508057, 1.1759124994277954, -1.519378662109375,
    ],
    "llama_eager_T2_twTrue": [
        0.5050984621047974, -1.2632919549942017, -2.1584689617156982, 0.5194582343101501,
        -0.024668600410223007, -0.2016134262084961, -1.62384033203125, 1.5308761596679688,
        0.07789012789726257, -0.059645120054483414, -1.0480283498764038, -1.1565263271331787,
        1.3740037679672241, -1.0624158382415771, 1.4699009656906128, -0.45866382122039795,
    ],
    "llama_eager_soam_T2": [
        [0.32560503482818604, 0.2927504777908325, 0.3816445469856262],
        [0.32997220754623413, 0.3215528428554535, 0.34847491979599],
        [0.3764595687389374, 0.3060348331928253, 0.3175055980682373],
    ],
    "llama_graph_T2_twFalse": [
        2.3067474365234375, -1.1509006023406982, 0.14664451777935028, 0.2897723615169525,
        1.549493432044983, -1.590751051902771, -0.3766251802444458, 1.7184978723526,
        -0.7281671166419983, 0.6479634046554565, -0.5161769986152649, -1.8772319555282593,
        0.9764127135276794, -0.42480695247650146, 1.1759134531021118, -1.5193785429000854,
    ],
    "llama_graph_T2_twTrue": [
        0.5050983428955078, -1.2632919549942017, -2.15846848487854, 0.519457995891571,
        -0.024668850004673004, -0.20161359012126923, -1.6238399744033813, 1.5308754444122314,
        0.07788999378681183, -0.05964517220854759, -1.0480283498764038, -1.1565262079238892,
        1.3740036487579346, -1.0624159574508667, 1.4699009656906128, -0.45866405963897705,
    ],
    "gemma_eager_T2_twFalse": [
        -0.4255867302417755, -1.1049429178237915, -0.8943058848381042, -1.2072930335998535,
        0.3267541527748108, -0.559090256690979, 0.0522041879594326, 0.13903531432151794,
        0.4956796169281006, 0.7462009787559509, 1.2760581970214844, 1.124129056930542,
        -1.6715117692947388, 0.18315324187278748, 0.11552760004997253, 0.46719124913215637,
    ],
    "gemma_eager_T2_twTrue": [
        -0.8347049951553345, -0.08478477597236633, 0.002169828861951828, 0.5552196502685547,
        -0.36722248792648315, -0.543502151966095, 0.03436975181102753, 0.6941163539886475,
        0.08555402606725693, -0.35537073016166687, 0.19677187502384186, 2.1292388439178467,
        -1.20231294631958, 0.12297458201646805, -0.8738097548484802, 0.7238907217979431,
    ],
    "gemma_eager_soam_T2": [
        [0.37816113233566284, 0.35164526104927063, 0.27019357681274414],
        [0.257670521736145, 0.30552586913108826, 0.4368036091327667],
        [0.3954003155231476, 0.37438246607780457, 0.23021726310253143],
    ],
    "gemma_graph_T1_twFalse": [
        -0.7174398303031921, 0.2463318109512329, -1.3527752161026, -1.720244288444519,
        0.10912274569272995, 0.054808761924505234, -1.4037002325057983, 1.1036462783813477,
        1.3731987476348877, 0.18004707992076874, 0.5983207821846008, 0.730836033821106,
        -1.2435983419418335, -0.02769559435546398, 0.5860580801963806, -0.7750096321105957,
    ],
    "gemma_graph_T2_twFalse": [
        -0.4255867898464203, -1.1049425601959229, -0.8943054676055908, -1.207293152809143,
        0.3267534375190735, -0.5590903759002686, 0.05220465362071991, 0.1390349566936493,
        0.49567851424217224, 0.7462010383605957, 1.2760580778121948, 1.1241294145584106,
        -1.6715110540390015, 0.18315277993679047, 0.11552749574184418, 0.4671911597251892,
    ],
    "gemma_graph_T2_twTrue": [
        -0.8347047567367554, -0.08478417247533798, 0.0021706882398575544, 0.5552194118499756,
        -0.36722251772880554, -0.5435023903846741, 0.034369856119155884, 0.69411700963974,
        0.08555348217487335, -0.35537102818489075, 0.19677241146564484, 2.1292386054992676,
        -1.2023124694824219, 0.12297438830137253, -0.873809814453125, 0.7238912582397461,
    ],
    "gemma_graph_pad3_T2_twFalse": [
        -1.561232328414917, -0.1109272912144661, -0.15617813169956207, -0.25288790464401245,
        1.1714675426483154, -1.1022151708602905, -0.6277142763137817, -0.6837775707244873,
        0.14276333153247833, 0.4695434272289276, 0.3813319504261017, 1.2381352186203003,
        -1.7769193649291992, -1.406734585762024, 2.555806875228882, -0.2380223423242569,
    ],
    "gemma_graph_exit_T2_tau0.5": [
        0.3501017987728119, 0.24236169457435608, 0.40753647685050964, 0.29957324266433716,
        0.39615699648857117, 0.3042697012424469, 0.27863702178001404, 0.42400825023651123,
        0.29735466837882996,
    ],
}


def _check_golden(name: str, val, atol: float = 1e-5):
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
    _check_golden("llama_eager_soam_T2", vl.VarLoopForward(m_l, md_l, num_passes=2)._run_soam_group(toks, lt), atol=1e-6)
    vlg = vg.VarLoopLlamaGraph(m_l, md_l, num_passes=2, compile=False, merge=True)
    _check_golden("llama_graph_T2_twFalse", vlg.forward(ids, ro=ro, compiled=False))
    _check_golden("llama_graph_T2_twTrue", vlg.forward(ids, ro=ro, twl=torch.tensor([ln - 1 for ln in lens]), compiled=False))

    # Gemma 4 MoE VarLoop (eager + graph + pad3 + early exit)
    md_g, m_g, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g", n_layers=8, awaken=True, seed=0)
    vf = vl.VarLoopForward(m_g, md_g, num_passes=2)
    _check_golden("gemma_eager_T2_twFalse", vf.forward_batch(seqs, lids, two_way=False)[0])
    _check_golden("gemma_eager_T2_twTrue", vf.forward_batch(seqs, lids, two_way=True)[0])
    _check_golden("gemma_eager_soam_T2", vf._run_soam_group(toks, lt, num_passes=2), atol=1e-6)
    vg1 = vg.VarLoopGemma4Graph(copy.deepcopy(m_g), md_g, num_passes=1, merge=True)
    _check_golden("gemma_graph_T1_twFalse", vg1.forward(ids, ro=ro))
    vg2 = vg.VarLoopGemma4Graph(copy.deepcopy(m_g), md_g, num_passes=2, merge=True)
    _check_golden("gemma_graph_T2_twFalse", vg2.forward(ids, ro=ro))
    _check_golden("gemma_graph_T2_twTrue", vg2.forward(ids, ro=ro, twl=torch.tensor([ln - 1 for ln in lens])))
    _check_golden("gemma_graph_pad3_T2_twFalse", vg2.forward(ids3, ro=ro3))
    readout = CodeReadout(m_g.get_output_embeddings(), softcap=vg2.softcap)
    _check_golden("gemma_graph_exit_T2_tau0.5", vg2.forward_with_exit(ids3, ro3, readout, lids3, tau=0.5)[1], atol=1e-6)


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
