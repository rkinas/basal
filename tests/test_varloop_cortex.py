"""Unit tests for VarLoop 3.0.4 extensions: Had.16.3 + A_16 W4A16 lattice packing,
V6/V7 recurrent loop controllers, WorkSet v2 salience selection, Post-Coda Clean-RMS LoopCD,
CoreGateProbe, PackedPass2LoRA, and V6/U1-A16 auto-defaults with env-var overrides."""
from __future__ import annotations

import json
import torch

from basal import u1_a16_triton as u1a
from basal import v6v7_ext as v67
from basal import varloop as vl
from basal import varloop_graph as vg


def test_had16_3_orthonormal_and_w4a16_roundtrip():
    torch.manual_seed(0)
    r_mat = u1a.get_had16_3_matrix("cpu", torch.float32)
    assert r_mat.shape == (16, 16)
    err = float((r_mat @ r_mat.t() - torch.eye(16)).abs().max().item())
    assert err < 1e-6

    w = torch.randn(64, 128, dtype=torch.float32) * 0.05
    q_u8, sc_fp16 = u1a.pack_u1_had16_a16(w, r_mat)
    assert q_u8.shape == (64, 64) and q_u8.dtype == torch.uint8
    assert sc_fp16.shape == (64, 4) and sc_fp16.dtype == torch.float16

    w_hat = u1a.dequant_u1_had16_a16_rows(q_u8, sc_fp16, r_mat, out_dtype=torch.float32)
    assert w_hat.shape == w.shape
    rel_err = float((w - w_hat).norm() / w.norm())
    assert rel_err < 0.15

    lin = u1a.PackedU1A16Linear(q_u8, sc_fp16, r_mat, bias=torch.ones(64) * 0.1)
    x = torch.randn(3, 5, 128, dtype=torch.bfloat16)
    y = lin(x)
    y_ref = torch.nn.functional.linear(x.float(), w_hat, lin.bias.float()).to(x.dtype)
    assert y.shape == (3, 5, 64)
    assert float((y - y_ref).abs().max().item()) < 1e-3

    emb = u1a.PackedU1A16Embedding(q_u8, sc_fp16, r_mat, embed_scale=2.0)
    ids = torch.tensor([[0, 5, 63]])
    e = emb(ids)
    assert e.shape == (1, 3, 128)
    assert float((e - (w_hat[ids] * 2.0).to(torch.bfloat16)).abs().max().item()) < 1e-2
    logits = emb.project_logits(x[:, :1, :])
    assert logits.shape == (3, 1, 64)


def test_v6_controller_t1_invariance_and_pass2_overlays():
    torch.manual_seed(7)
    D, R = 32, 4
    sd = {
        "tau_anchor": torch.randn(4, D),
        "coda_skip_norm.weight": torch.ones(D),
        "coda_skip_gate.weight": torch.randn(D, D) * 0.05,
        "coda_skip_gate.bias": torch.zeros(D),
        "coda_hist_query": torch.randn(D),
        "coda_hist_bias": torch.zeros(4),
        "coda_overlays.coda_36_self_attn_q_proj.lora_A": torch.randn(R, D) * 0.1,
        "coda_overlays.coda_36_self_attn_q_proj.lora_B": torch.randn(D, R) * 0.1,
        "coda_overlays.coda_36_self_attn_q_proj.tau_gate": torch.randn(4, R) * 0.1,
        "deep_overlays.core_12_self_attn_q_proj.lora_A": torch.randn(R, D) * 0.1,
        "deep_overlays.core_12_self_attn_q_proj.lora_B": torch.randn(D, R) * 0.1,
        "deep_overlays.core_12_self_attn_q_proj.tau_gate": torch.randn(4, R) * 0.1,
    }
    ctrl = v67.PackedV6V7Controller("v6", sd, device="cpu")
    x = torch.randn(2, 6, D)
    y = torch.randn(2, 6, D)

    # Bit-exact T=1 invariance (pass_idx == 0)
    assert torch.equal(ctrl.mod_anchor(x, 0), x)
    assert torch.equal(ctrl.apply_core(12, "q", 0, x, y), y)
    assert torch.equal(ctrl.apply_core(12, "q", 1, x, y), y)  # deep_overlays activate at p>=2
    assert torch.equal(ctrl.apply_coda(36, "q", 0, x, y), y)
    assert torch.equal(ctrl.format_for_coda(x, [y], 0), x)

    # Active on Pass >= 2 / Coda >= 1
    assert not torch.equal(ctrl.mod_anchor(x, 1), x)
    assert not torch.equal(ctrl.apply_core(12, "q", 2, x, y), y)
    assert not torch.equal(ctrl.apply_coda(36, "q", 1, x, y), y)
    fmt = ctrl.format_for_coda(x, [y, x * 0.9], 1)
    assert fmt.shape == x.shape and torch.isfinite(fmt).all()


def test_workset_v2_salience_and_selection():
    torch.manual_seed(3)
    B, Hq, Hkv, L, D = 2, 8, 2, 40, 16
    q = torch.randn(B, Hq, L, D)
    k = torch.randn(B, Hkv, L, D)
    ro = torch.tensor([[35], [39]])
    sal = v67.score_salience_v2(q, k, ro=ro, span_dilate=True)
    assert sal.shape == (B, L)
    w_idx, new_ro = v67.select_w_idx_from_sal(sal, L, w_suffix=8, k_topk=8, ro=ro)
    assert w_idx.shape == (B, 16)
    assert (w_idx[:, 1:] > w_idx[:, :-1]).all()  # strictly sorted unique indices
    # Readout positions MUST be retained in w_idx and mapped accurately
    for b in range(B):
        assert int(w_idx[b, new_ro[b, 0]].item()) == int(ro[b, 0].item())


def test_postcoda_clean_cd_preserves_outlier_channels():
    torch.manual_seed(11)
    h1 = torch.randn(2, 256)
    hd = h1 + 0.2 * torch.randn(2, 256)
    # Inject a massive outlier channel (> 8 * RMS: 500 / sqrt(256) * 8 = 250 < 500)
    hd[0, 5] = 500.0
    out = vg._postcoda_clean_cd(hd, h1, omega=0.10, thresh=8.0)
    assert float(out[0, 5].item()) == 500.0
    assert torch.isfinite(out).all()
    assert torch.equal(vg._postcoda_clean_cd(hd, h1, omega=0.0), hd)


def test_v6_auto_defaults_and_env_overrides(monkeypatch):
    for k in ("VARLOOP_WORKSET", "VARLOOP_WORKSET_SUFFIX", "VARLOOP_WORKSET_TOPK",
              "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD"):
        monkeypatch.delenv(k, raising=False)

    # Non-V6 legacy defaults stay strictly off (v3.0.3 compatible)
    assert vg._workset_cfg(default_v6=False)[:3] == (False, 192, 128)
    assert vg._postcoda_cd_cfg(default_v6=False) == (0.0, 0.0)

    # V6/V7 auto-defaults match sealed operating point (WorkSet 256/256, LoopCD 0.10, p1_guard 0.95)
    assert vg._workset_cfg(default_v6=True)[:4] == (True, 256, 256, False)
    assert vg._postcoda_cd_cfg(default_v6=True) == (0.10, 0.95)

    # Explicit env vars ALWAYS override V6 auto-defaults cleanly
    monkeypatch.setenv("VARLOOP_WORKSET", "0")
    monkeypatch.setenv("VARLOOP_POSTCODA_CLEAN_CD", "0")
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    assert vg._workset_cfg(default_v6=True)[0] is False
    assert vg._postcoda_cd_cfg(default_v6=True) == (0.0, 0.0)


def test_core_gate_probe_and_pass2_lora_from_dir(tmp_path):
    from safetensors.torch import save_file

    D, R = 16, 4
    # CoreGateProbe
    (tmp_path / vl.CORE_GATE_HEAD_CONFIG).write_text(json.dumps({"hidden_size": D, "bottleneck": 8, "eps": 1e-6}))
    save_file({
        "norm.weight": torch.ones(D),
        "fc1.weight": torch.zeros(8, D), "fc1.bias": torch.zeros(8),
        "fc2.weight": torch.zeros(1, 8), "fc2.bias": torch.tensor([2.0]),
    }, str(tmp_path / vl.CORE_GATE_HEAD_FILE))
    cg = vl.CoreGateProbe.from_dir(tmp_path, "cpu")
    assert cg is not None
    p = cg.prob(torch.randn(3, D))
    assert p.shape == (3,) and torch.allclose(p, torch.full((3,), torch.sigmoid(torch.tensor(2.0))))

    # PackedPass2LoRA
    (tmp_path / vl.PASS2_LORA_CONFIG).write_text(json.dumps({
        "rank": R, "alpha": 16.0, "rslora": True, "core_start": 2, "core_end": 4,
    }))
    save_file({
        "core.2.self_attn.q_proj.lora_A": torch.ones(R, D) * 0.1,
        "core.2.self_attn.q_proj.lora_B": torch.ones(D, R) * 0.1,
    }, str(tmp_path / vl.PASS2_LORA_FILE))
    p2 = vl.PackedPass2LoRA.from_dir(tmp_path, "cpu", torch.float32)
    assert p2 is not None and p2.has_layer(2) and not p2.has_layer(1)
    x = torch.ones(1, 3, D)
    y0 = torch.zeros(1, 3, D)
    y1 = p2.apply(2, "q", x, y0)
    assert float(y1.abs().max().item()) > 0.0
