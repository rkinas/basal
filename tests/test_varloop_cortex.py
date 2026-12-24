"""Unit tests for VarLoop 3.0.5 extensions: Had.16.3 + A_16 W4A16 lattice packing,
V6/V7 recurrent loop controllers, WorkSet v2 salience selection, Post-Coda Clean-RMS LoopCD,
CoreGateProbe, PackedPass2LoRA, and V6/U1-A16 auto-defaults with env-var overrides."""
from __future__ import annotations

import json
import os

import pytest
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


def _write_tiny_v6_controller(md, D: int, core_phys: int = 2, coda_phys: int = 6, seed: int = 19):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    R = 4
    sd = {
        "tau_anchor": torch.randn(4, D, generator=g) * 0.2,
        "coda_skip_norm.weight": torch.ones(D),
        "coda_skip_gate.weight": torch.randn(D, D, generator=g) * 0.1,
        "coda_skip_gate.bias": torch.randn(D, generator=g) * 0.05,
        "coda_hist_query": torch.randn(D, generator=g) * 0.2,
        "coda_hist_bias": torch.zeros(4),
        f"coda_overlays.coda_{coda_phys}_self_attn_q_proj.lora_A": torch.randn(R, D, generator=g) * 0.2,
        f"coda_overlays.coda_{coda_phys}_self_attn_q_proj.lora_B": torch.randn(D, R, generator=g) * 0.2,
        f"coda_overlays.coda_{coda_phys}_self_attn_q_proj.tau_gate": torch.randn(4, R, generator=g) * 0.2,
        f"deep_overlays.core_{core_phys}_self_attn_q_proj.lora_A": torch.randn(R, D, generator=g) * 0.2,
        f"deep_overlays.core_{core_phys}_self_attn_q_proj.lora_B": torch.randn(D, R, generator=g) * 0.2,
        f"deep_overlays.core_{core_phys}_self_attn_q_proj.tau_gate": torch.randn(4, R, generator=g) * 0.2,
    }
    save_file(sd, str(md / v67.V6_CTRL_FILE))


def _write_tiny_core_gate(md, D: int, bias_logit: float = -3.0, non_constant: bool = False, seed: int = 23):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    (md / vl.CORE_GATE_HEAD_CONFIG).write_text(json.dumps({"hidden_size": D, "bottleneck": 8, "eps": 1e-6}))
    fc1_w = torch.randn(8, D, generator=g) * 0.3 if non_constant else torch.zeros(8, D)
    fc2_w = torch.randn(1, 8, generator=g) * 0.5 if non_constant else torch.zeros(1, 8)
    save_file({
        "norm.weight": torch.ones(D),
        "fc1.weight": fc1_w, "fc1.bias": torch.zeros(8),
        "fc2.weight": fc2_w, "fc2.bias": torch.tensor([bias_logit]),
    }, str(md / vl.CORE_GATE_HEAD_FILE))


def test_u1_a16_never_writes_into_model_dir_and_preserves_calibration(tmp_path, monkeypatch):
    """#964 / #969 / #1008: auto W4A16 packing writes only into XDG_CACHE_HOME/basal/u1_a16, never mutating HF snapshot."""
    import os
    from safetensors import safe_open
    from tests import test_varloop as tv
    from basal.server import calibration_mismatch, model_content_id, model_files

    md_src, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "src", n_layers=8, D=64, awaken=True, seed=31)
    root = tmp_path / "hub" / "models--Remek--toy"
    blobs, snap = root / "blobs", root / "snapshots" / ("a" * 40)
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    cal = {"temperature_per_prim": {"noul": 1.0}, "thresholds": {"noul": 0.9}, "fitted_on": {"data": "x"}}
    extra_files = {
        "model.safetensors": b"\x08" + b"\0" * 7 + b"{}",
        "config.json": b"{}",
        "CALIBRATION.json": json.dumps(cal).encode(),
        "u1a16_gauge_meta.json": json.dumps({"u1_layers": [1]}).encode(),
        vl.VARLOOP_CONFIG_FILE: (md_src / vl.VARLOOP_CONFIG_FILE).read_bytes(),
        vl.VARLOOP_GATES_FILE: (md_src / vl.VARLOOP_GATES_FILE).read_bytes(),
    }
    for name, data in extra_files.items():
        b = blobs / (name + ".blob")
        b.write_bytes(data)
        os.symlink(os.path.relpath(b, snap), snap / name)

    xdg_cache = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    mf_before = model_files(snap)
    assert mf_before is not None
    cid_before = model_content_id(snap, "graph")
    assert calibration_mismatch(cal, "Remek/toy", snap, kind="graph") is None

    g = vg.VarLoopGemma4Graph(model, snap, num_passes=2, merge=True)
    assert g.u1_a16_stats is not None
    assert g.resolved_quant == "u1a16:1"
    assert model_files(snap) == mf_before
    assert model_content_id(snap, "graph") == cid_before
    assert calibration_mismatch(cal, "Remek/toy", snap, kind="graph") is None
    cache_files = list((xdg_cache / "basal" / "u1_a16").glob("u1_a16_1_emb0_*.safetensors"))
    assert len(cache_files) == 1
    um = os.umask(0)
    os.umask(um)
    assert (cache_files[0].stat().st_mode & 0o777) == 0o666 & ~um  # (0o644 under the usual umask 022)
    with safe_open(str(cache_files[0]), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        assert meta["weight_fingerprint"] == g.u1_a16_stats["weight_fingerprint"]
        assert meta["packer_version"] == u1a.U1A16_PACKER_VERSION
        assert meta["spec"] == "1"
        assert meta["pack_emb"] == "0"
    assert not any(snap.glob("u1_a16_cache_*.safetensors"))


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask,mode", [(0o077, 0o600), (0o022, 0o644), (0o002, 0o664)],
                         ids=["umask-077", "umask-022", "umask-002"])
def test_u1_a16_cache_file_takes_the_mode_the_umask_gives(tmp_path, monkeypatch, umask, mode):
    """VQ-16: the W4A16 cache was set to 0o644 whatever the umask, so under umask 077 other users could read the
    packed weights. It now gets the mode any new file gets (0o666 less the umask), as huggingface_hub gives the
    model files in its cache: 0o644 under the usual 022, as before; 0o600 under 077; group-writable under 002.
    No probe file is left in the cache folder."""
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=43)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    old = os.umask(umask)
    try:
        g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    finally:
        os.umask(old)
    cache = g.u1_a16_stats["cache_file"]
    assert cache.startswith(str(tmp_path / "xdg_cache")) and (os.stat(cache).st_mode & 0o777) == mode
    assert [p.name for p in (tmp_path / "xdg_cache" / "basal" / "u1_a16").iterdir()] == [os.path.basename(cache)]


def test_u1_a16_ignores_shipped_cache_when_adapter_merged(tmp_path, monkeypatch):
    """#964: with has_adapter=True, shipped u1_a16_cache is ignored and merged weights are repacked."""
    import copy
    from tests import test_varloop as tv

    md, model_base, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=41)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    xdg_cache = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))

    # Build a verified shipped cache from the unmodified base model
    model_ship = copy.deepcopy(model_base)
    g_ship = vg.VarLoopGemma4Graph(model_ship, md, num_passes=2, merge=True)
    built = list((xdg_cache / "basal" / "u1_a16").glob("u1_a16_1_emb0_*.safetensors"))
    assert len(built) == 1
    shipped_p = md / "u1_a16_cache_1_emb0.safetensors"
    shipped_p.write_bytes(built[0].read_bytes())

    # Reload unmodified model: verified shipped cache loads directly
    g_ship2 = vg.VarLoopGemma4Graph(copy.deepcopy(model_base), md, num_passes=2, merge=True)
    assert g_ship2.u1_a16_stats["cache_file"] == str(shipped_p)

    # Simulate an adapter merged into layer 1 weights
    model_adapted = copy.deepcopy(model_base)
    with torch.no_grad():
        model_adapted.model.language_model.layers[1].self_attn.q_proj.weight.add_(0.75)

    ids = torch.tensor([[5, 12, 23, 7, 9]])
    ro = torch.tensor([[4]])
    out_base = g_ship.forward(ids, ro=ro)

    g_adapted = vg.VarLoopGemma4Graph(
        model_adapted, md, num_passes=2, merge=True,
        has_adapter=True, weights_digest="adapter:demo:1.0",
    )
    out_adapted = g_adapted.forward(ids, ro=ro)
    assert g_adapted.u1_a16_stats["cache_file"] != str(shipped_p)
    assert float((out_adapted - out_base).abs().max().item()) > 1e-2


def test_u1_a16_cache_rejects_unverified_corrupt_and_handles_readonly_dir(tmp_path, monkeypatch, capsys):
    """#1003 / #1005: unverified/mismatched shipped cache, corrupt user cache, and read-only cache dir never crash."""
    import copy
    import os
    from safetensors.torch import load_file, save_file
    from tests import test_varloop as tv

    md, model_base, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m_err", n_layers=8, D=64, awaken=True, seed=43)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    xdg_cache = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))

    ids = torch.tensor([[5, 12, 23, 7, 9]])
    ro = torch.tensor([[4]])

    # 1. Produce reference outputs & verified cache
    g_ref = vg.VarLoopGemma4Graph(copy.deepcopy(model_base), md, num_passes=2, merge=True)
    out_ref = g_ref.forward(ids, ro=ro)
    u1_dir = xdg_cache / "basal" / "u1_a16"
    user_cache_p = list(u1_dir.glob("u1_a16_1_emb0_*.safetensors"))[0]

    # 2. Shipped cache WITHOUT metadata (legacy pre-#1005 or stray file) -> warned, ignored, falls back cleanly
    shipped_p = md / "u1_a16_cache_1_emb0.safetensors"
    tensors = load_file(str(user_cache_p), device="cpu")
    # Perturb tensor to prove it is NOT used when metadata is missing!
    bad_tensors = {k: torch.zeros_like(v) for k, v in tensors.items()}
    save_file(bad_tensors, str(shipped_p))  # no metadata!
    user_cache_p.unlink()
    capsys.readouterr()
    g_unver = vg.VarLoopGemma4Graph(copy.deepcopy(model_base), md, num_passes=2, merge=True)
    err = capsys.readouterr().err
    assert "ignoring stale or unverified W4A16 cache" in err
    assert g_unver.u1_a16_stats["cache_file"] == str(user_cache_p)
    assert torch.equal(g_unver.forward(ids, ro=ro), out_ref)

    # 3. Shipped cache WITH mismatched weight_fingerprint -> warned, ignored!
    save_file(bad_tensors, str(shipped_p), metadata={
        "weight_fingerprint": "0" * 24,
        "packer_version": u1a.U1A16_PACKER_VERSION,
        "spec": "1",
        "pack_emb": "0",
    })
    user_cache_p.unlink()
    capsys.readouterr()
    g_mismatch = vg.VarLoopGemma4Graph(copy.deepcopy(model_base), md, num_passes=2, merge=True)
    assert "ignoring stale or unverified W4A16 cache" in capsys.readouterr().err
    assert torch.equal(g_mismatch.forward(ids, ro=ro), out_ref)
    shipped_p.unlink()

    # 4. Corrupt / truncated user cache -> warned, repacked & overwritten cleanly
    user_cache_p.write_bytes(b"corrupt_not_safetensors")
    capsys.readouterr()
    g_corrupt = vg.VarLoopGemma4Graph(copy.deepcopy(model_base), md, num_passes=2, merge=True)
    assert "could not read W4A16 cache" in capsys.readouterr().err
    assert g_corrupt.u1_a16_stats["cache_file"] == str(user_cache_p)
    assert torch.equal(g_corrupt.forward(ids, ro=ro), out_ref)

    # 5. Read-only cache directory (0o555) -> warned, no leftover .tmp, still serves cleanly!
    user_cache_p.unlink()
    os.chmod(u1_dir, 0o555)
    try:
        capsys.readouterr()
        g_ro = vg.VarLoopGemma4Graph(copy.deepcopy(model_base), md, num_passes=2, merge=True)
        err = capsys.readouterr().err
        if os.geteuid() != 0:
            assert "could not write W4A16 cache" in err
            assert g_ro.u1_a16_stats["cache_file"] is None
            assert not list(u1_dir.glob("*.tmp"))
        assert torch.equal(g_ro.forward(ids, ro=ro), out_ref)
    finally:
        os.chmod(u1_dir, 0o755)


def test_moe_v6_never_drops_experts_in_workset_path(tmp_path, monkeypatch):
    """#965: Gemma 4 MoE V6 checkpoint at L > w_suf + k_top must NOT enter dense-only WorkSet."""
    import copy
    from basal.readout import CodeReadout
    from tests import test_varloop as tv

    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model_a, _, _ = tv._save_varloop_gemma4_files(tmp_path / "moe", n_layers=8, D=64, awaken=True, seed=51)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)

    model_b = copy.deepcopy(model_a)
    with torch.no_grad():
        for layer in model_b.model.language_model.layers:
            layer.experts.down_proj.zero_()

    ga = vg.VarLoopGemma4Graph(model_a, md, num_passes=2, merge=True)
    gb = vg.VarLoopGemma4Graph(model_b, md, num_passes=2, merge=True)
    assert ga._has_moe is True
    ids = torch.arange(1, 17).unsqueeze(0)  # L = 16 > 4 + 4
    ro = torch.tensor([[15]])
    lids = [[4, 14, 24]]

    fa = ga.forward(ids, ro=ro)
    fb = gb.forward(ids, ro=ro)
    assert float((fa - fb).abs().max().item()) > 1e-2

    ra = CodeReadout(model_a.get_output_embeddings(), softcap=ga.softcap)
    rb = CodeReadout(model_b.get_output_embeddings(), softcap=gb.softcap)
    ha, _, pa = ga.forward_with_exit(ids, ro, ra, lids)
    hb, _, pb = gb.forward_with_exit(ids, ro, rb, lids)
    assert int(pa[0].item()) == 2 and int(pb[0].item()) == 2
    assert ga.last_exit_stats["mode"] == "core_gate"
    assert float((ha - hb).abs().max().item()) > 1e-2


def test_non_v6_gemma4_moe_rowfp8_preserves_bf16_experts_and_303_defaults(tmp_path, monkeypatch):
    """#966: non-V6/V7 Gemma 4 MoE keeps BF16 experts & 3.0.3 defaults unless opted in."""
    import copy
    from tests import test_varloop as tv

    for k in ("VARLOOP_FP8_EXPERTS", "VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD"):
        monkeypatch.delenv(k, raising=False)
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m303", n_layers=8, D=64, awaken=True, seed=61)
    g303 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert g303.rt_cfg.fp8_experts is False
    assert g303.rt_cfg.fast_kernels is False
    assert g303.rt_cfg.skip_pad is False
    assert g303.fp8_experts == {}
    assert g303.signature_options() is None
    assert type(g303.layers[2].experts).__name__ == "_TinyGemma4Experts"

    monkeypatch.setenv("VARLOOP_FP8_EXPERTS", "1")
    g_opt = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert g_opt.rt_cfg.fp8_experts is True
    assert len(g_opt.fp8_experts) > 0
    assert g_opt.signature_options()["fp8_experts"] is True


def test_v6_controller_refused_in_eager_and_llama_and_wired_in_coda_lens_and_pass2_lora(tmp_path):
    """#967: V6 refused in eager/Llama, wired in Gemma Coda-Lens deep path, pass2_lora wired in Llama graph."""
    import copy
    import pytest
    from safetensors.torch import save_file
    from basal.readout import CodeReadout
    from tests import test_varloop as tv

    # 1. V6 refused in VarLoopForward & VarLoopLlamaGraph
    md_l, model_l, _, _ = tv._save_varloop_llama(tmp_path / "l_v6", n_layers=4, awaken=True, bias=True)
    _write_tiny_v6_controller(md_l, D=64, core_phys=1, coda_phys=3)
    with pytest.raises(ValueError, match="V6/V7"):
        vl.VarLoopForward(model_l, md_l, num_passes=2)
    with pytest.raises(ValueError, match="V6/V7"):
        vg.VarLoopLlamaGraph(model_l, md_l, num_passes=2, compile=False, merge=True)

    # 2. pass2_lora parity between VarLoopForward (eager) and VarLoopLlamaGraph
    md_p2, model_p2, _, _ = tv._save_varloop_llama(tmp_path / "l_p2", n_layers=4, awaken=True, bias=True, seed=71)
    D = model_p2.config.hidden_size
    I = model_p2.config.intermediate_size
    H = model_p2.config.num_attention_heads
    Hkv = model_p2.config.num_key_value_heads
    hd = D // H
    R = 4
    g_rng = torch.Generator().manual_seed(72)
    (md_p2 / vl.PASS2_LORA_CONFIG).write_text(json.dumps({
        "rank": R, "alpha": 16.0, "rslora": True, "core_start": 1, "core_end": 3,
    }))
    p2_sd = {}
    for li in (1, 2):
        for sub_n, p_n, in_d, out_d in (
            ("self_attn", "q_proj", D, H * hd), ("self_attn", "k_proj", D, Hkv * hd),
            ("self_attn", "v_proj", D, Hkv * hd), ("self_attn", "o_proj", H * hd, D),
            ("mlp", "gate_proj", D, I), ("mlp", "up_proj", D, I), ("mlp", "down_proj", I, D),
        ):
            p2_sd[f"core.{li}.{sub_n}.{p_n}.lora_A"] = torch.randn(R, in_d, generator=g_rng) * 0.1
            p2_sd[f"core.{li}.{sub_n}.{p_n}.lora_B"] = torch.randn(out_d, R, generator=g_rng) * 0.1
    save_file(p2_sd, str(md_p2 / vl.PASS2_LORA_FILE))

    vf = vl.VarLoopForward(copy.deepcopy(model_p2), md_p2, num_passes=2)
    vlg = vg.VarLoopLlamaGraph(copy.deepcopy(model_p2), md_p2, num_passes=2, compile=False, merge=True)
    seqs = [[5, 12, 23, 7, 9], [5, 12, 41, 8]]
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    ro = torch.tensor([[len(s) - 1] for s in seqs])
    h_eager, _ = vf.forward_batch(seqs)
    h_graph = vlg.forward(ids, ro=ro, compiled=False)[:, 0]
    assert torch.allclose(h_eager, h_graph, atol=1e-4, rtol=1e-4), f"max diff {(h_eager - h_graph).abs().max()}"

    # 3. Gemma 4 Coda-Lens deep path wires V6 controller when core_gate is absent
    md_g0, model_g, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g_no_v6", n_layers=8, D=64, awaken=True, seed=73)
    md_g1 = tmp_path / "g_with_v6"
    md_g1.mkdir()
    for f in (vl.VARLOOP_CONFIG_FILE, vl.VARLOOP_GATES_FILE):
        (md_g1 / f).write_bytes((md_g0 / f).read_bytes())
    _write_tiny_v6_controller(md_g1, D=64)

    g0 = vg.VarLoopGemma4Graph(copy.deepcopy(model_g), md_g0, num_passes=2, merge=True)
    g1 = vg.VarLoopGemma4Graph(copy.deepcopy(model_g), md_g1, num_passes=2, merge=True)
    ids_g = torch.tensor([[5, 12, 23, 7, 9, 14]])
    ro_g = torch.tensor([[5]])
    lids_g = [[4, 14, 24]]
    r0 = CodeReadout(g0.lm.embed_tokens if False else model_g.get_output_embeddings(), softcap=g0.softcap)
    h0, _, p0 = g0.forward_with_exit(ids_g, ro_g, r0, lids_g, tau=1.0)
    h1, _, p1 = g1.forward_with_exit(ids_g, ro_g, r0, lids_g, tau=1.0)
    assert int(p0[0].item()) == 2 and int(p1[0].item()) == 2
    assert float((h0 - h1).abs().max().item()) > 1e-3


def test_v6_serving_path_invariant_single_vs_multi_vs_state_cache(tmp_path):
    """#968: V6/V7 GraphBackend serves identical probabilities alone vs multi-question on same state."""
    from basal.engine import GraphBackend, StateCache
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g_srv", n_layers=8, D=64, awaken=True, seed=81)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)

    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert g.uses_v6v7_operating_point is True

    # Exercise real v6v7_serving_policy helper (#968 / #1004) — NOT manually bypassing it!
    from basal.engine import v6v7_serving_policy

    eff_shared, eff_prefix, used_gb, notices = v6v7_serving_policy(
        v6v7_op=g.uses_v6v7_operating_point, shared=True, two_way=False, has_pb=False,
        prefix=True, state_cache_gb=8, quant=None, fp8_scaling="row", state_cache_dir="/tmp/sc",
    )
    assert eff_shared is False and eff_prefix is False and used_gb == 0
    assert len(notices) == 1
    assert "prefix sharing" in notices[0] and "--prefix-cache" in notices[0]
    assert "--state-cache-gb" in notices[0] and "--state-cache-dir" in notices[0]
    assert "block scaling" not in notices[0]

    # Non-V6 block-FP8 still keeps its existing 3.0.3 state_cache_used / state_disk_unused behavior
    non_shared, non_prefix, non_used, non_notices = v6v7_serving_policy(
        v6v7_op=False, shared=True, two_way=False, has_pb=False,
        prefix=False, state_cache_gb=8, quant="fp8", fp8_scaling="block", state_cache_dir="/tmp/sc",
    )
    assert non_shared is True and non_prefix is False and non_used == 0
    assert any("block scaling" in n for n in non_notices)

    # Construct a minimal CPU GraphBackend wired from v6v7_serving_policy exercising _units + _run_shared
    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=eff_shared)
    be.model = model
    be.varloop_graph = g
    be.llama = None
    be.gemma = None
    be.llama_flat = False
    be.pb = None
    be.stream = None
    be.softcap = g.softcap
    be.head = model.get_output_embeddings().weight.detach()
    be._v6v7_op = g.uses_v6v7_operating_point
    be.shared = eff_shared
    be.prefix = eff_prefix
    be.state_cache = StateCache(used_gb * 2**30) if used_gb else None
    be.PLAIN_LENS = (32, 64)
    be.BATCHES = (1, 2, 4)
    be.TOKEN_BUDGET = 1024
    be.SHARE_SPLIT_ROOTS = False
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()

    p1 = [5, 12, 23, 7, 9, 14, 3, 21]
    p2 = [5, 12, 23, 7, 9, 31, 42, 11]  # shares prefix with p1!
    lids1, lids2 = [4, 14, 24], [8, 18, 28]

    assert be.shared is False and be.state_cache is None
    alone = torch.tensor(be.run_shared([([p1], [lids1])])[0][0])
    grouped = torch.tensor(be.run_shared([([p1, p2], [lids1, lids2])])[0][0])
    assert torch.allclose(alone, grouped, atol=1e-5, rtol=1e-5), f"max diff {(alone - grouped).abs().max()}"


def test_varloop_cli_and_env_validation_and_startup_freeze(tmp_path, monkeypatch):
    """#971: --varloop-exit-tau off, --varloop-auto off, bool/float env validation, and startup config freeze."""
    import copy
    import pytest
    from basal.readout import CodeReadout
    from basal.server import parser
    from tests import test_varloop as tv

    # CLI parsing
    a_off = parser().parse_args(["--model", "x", "--varloop-exit-tau", "off", "--varloop-auto", "off"])
    assert a_off.varloop_exit_tau == "off" and a_off.varloop_auto == "off"
    a_num = parser().parse_args(["--model", "x", "--varloop-exit-tau", "0.75"])
    assert a_num.varloop_exit_tau == 0.75
    for bad in ("nan", "inf", "-0.1", "1.5", "bogus"):
        with pytest.raises(SystemExit):
            parser().parse_args(["--model", "x", "--varloop-exit-tau", bad])

    # Boolean env var parsing accepts true/false/yes/no/on/off/1/0 and rejects garbage
    for val, want in (("true", True), ("YES", True), ("on", True), ("1", True),
                      ("false", False), ("No", False), ("OFF", False), ("0", False)):
        monkeypatch.setenv("VARLOOP_WORKSET", val)
        assert vg.parse_varloop_runtime_config(default_v6=False).workset is want
    monkeypatch.setenv("VARLOOP_WORKSET", "maybe")
    with pytest.raises(ValueError, match="VARLOOP_WORKSET"):
        vg.parse_varloop_runtime_config(default_v6=False)
    monkeypatch.delenv("VARLOOP_WORKSET")

    monkeypatch.setenv("VARLOOP_POSTCODA_CLEAN_CD", "nan")
    with pytest.raises(ValueError, match="VARLOOP_POSTCODA_CLEAN_CD"):
        vg.parse_varloop_runtime_config(default_v6=False)
    monkeypatch.delenv("VARLOOP_POSTCODA_CLEAN_CD")

    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "abc")
    with pytest.raises(ValueError, match="VARLOOP_WORKSET_SUFFIX"):
        vg.parse_varloop_runtime_config(default_v6=False)
    monkeypatch.delenv("VARLOOP_WORKSET_SUFFIX")

    # V6 checkpoint with u1a16_gauge_meta + core_gate_head: test exit_tau="off", auto_mode="off", and startup freeze
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "v6_cfg", n_layers=8, D=64, awaken=True, seed=91)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=2.0)  # high prob -> would exit under auto 0.88
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))

    g_tau_off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, exit_tau="off", merge=True)
    assert g_tau_off.exit_tau is None
    assert g_tau_off.needs_readout_for_guard is True
    ids = torch.tensor([[5, 12, 23, 7, 9]])
    ro = torch.tensor([[4]])
    lids = [[4, 14, 24]]
    r_off = CodeReadout(model.get_output_embeddings(), softcap=g_tau_off.softcap)
    h_before, _, passes = g_tau_off.forward_with_exit(ids, ro, r_off, lids)
    assert int(passes[0].item()) == 2  # did NOT exit early even though core_gate prob > 0.88!

    # Mutating env AFTER init must have ZERO effect on subsequent forwards
    monkeypatch.setenv("VARLOOP_POSTCODA_CLEAN_CD", "0")
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    h_after, _, _ = g_tau_off.forward_with_exit(ids, ro, r_off, lids)
    assert torch.equal(h_before, h_after)
    monkeypatch.delenv("VARLOOP_POSTCODA_CLEAN_CD")
    monkeypatch.delenv("VARLOOP_P1_CONF_GUARD")

    g_auto_off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, auto_mode="off", merge=True)
    assert g_auto_off.exit_tau is None
    assert g_auto_off.rt_cfg.workset is False
    assert g_auto_off.rt_cfg.postcoda_clean_cd == 0.0
    assert g_auto_off.rt_cfg.p1_conf_guard == 0.0
    assert g_auto_off.u1_a16_stats is None
    assert g_auto_off.resolved_quant is None


def test_loopcd_shared_prefix_and_duplicate_readouts_batch_invariant(tmp_path):
    """#973: contrast_omega > 0 with CoreGateHead is invariant to batch-mates on shared prefixes & duplicates."""
    import copy
    from basal.engine import GraphBackend
    from basal.readout import CodeReadout
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_llama(tmp_path / "l_cd", n_layers=4, awaken=True, bias=True, seed=101)
    _write_tiny_core_gate(md, D=model.config.hidden_size, bias_logit=-1.0, non_constant=True, seed=102)

    p1 = [5, 12, 23, 7, 9, 14]
    p2 = [5, 12, 23, 7, 41, 8, 19]  # shares prefix [5, 12, 23, 7] with p1
    lids1, lids2 = [4, 14, 24], [8, 18, 28]

    # 1. VarLoopForward (eager) SOAM shared prefix
    vf = vl.VarLoopForward(copy.deepcopy(model), md, num_passes=2, exit_tau=0.99, contrast_omega=0.5)
    p1_alone = torch.tensor(vf.run_groups([([p1], [lids1])])[0][0])
    p1_shared = torch.tensor(vf.run_groups([([p1, p2], [lids1, lids2])])[0][0])
    assert torch.allclose(p1_alone, p1_shared, atol=1e-5, rtol=1e-5), f"eager diff {(p1_alone - p1_shared).abs().max()}"

    # 2. VarLoopLlamaGraph forward_flat_with_exit (shared prefix AND duplicate readouts)
    vlg = vg.VarLoopLlamaGraph(
        copy.deepcopy(model), md, num_passes=2, exit_tau=0.99, compile=False, merge=True, contrast_omega=0.5
    )
    readout = CodeReadout(model.get_output_embeddings())
    pk_alone = GraphBackend._pack([p1])
    pk_shared = GraphBackend._pack([p1, p2])
    pk_dup = GraphBackend._pack([p1, p1])

    _, prob_alone, _ = vlg.forward_flat_with_exit([pk_alone], [0], 0, readout, [lids1])
    _, prob_shared, _ = vlg.forward_flat_with_exit([pk_shared], [0], 0, readout, [lids1, lids2])
    _, prob_dup, _ = vlg.forward_flat_with_exit([pk_dup], [0], 0, readout, [lids1, lids2])
    assert torch.allclose(prob_alone[0], prob_shared[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(prob_alone[0], prob_dup[0], atol=1e-5, rtol=1e-5)

    # 3. #1009: 1-block multi-readout pack (len(par_u)==1 with distinct readout positions) gets per-readout p_gate!
    p_short = p1[:4]
    pk_short = GraphBackend._pack([p_short])
    _, prob_short_alone, _ = vlg.forward_flat_with_exit([pk_short], [0], 0, readout, [lids2])

    class _OneBlockMulti(tuple):
        two_way = False
        bidir = 0

    pk_oneblk_multi = _OneBlockMulti((p1, list(range(len(p1))), [0] * len(p1), [len(p_short) - 1, len(p1) - 1], [-1]))
    _, prob_multi, _ = vlg.forward_flat_with_exit([pk_oneblk_multi], [0], 0, readout, [lids2, lids1])
    assert torch.allclose(prob_multi[0], prob_short_alone[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(prob_multi[1], prob_alone[0], atol=1e-5, rtol=1e-5)


def test_llama_graph_mixed_qkv_mlp_gate_ranks(tmp_path):
    """#974: VarLoopLlamaGraph handles mixed q/k/v vs mlp gate ranks cleanly."""
    import copy
    from safetensors.torch import save_file
    from tests import test_varloop as tv

    md, model, vl_cfg, _ = tv._save_varloop_llama(tmp_path / "l_mix", n_layers=4, awaken=True, bias=True, seed=111)
    D = model.config.hidden_size
    r_qkv, r_mlp = 8, 4
    g_rng = torch.Generator().manual_seed(112)
    sd = {}
    for j in range(vl_cfg.n_core):
        for name, r in (("q", r_qkv), ("k", r_qkv), ("v", r_qkv), ("mlp", r_mlp)):
            sd[f"{j}.{name}.reader"] = torch.randn(D, generator=g_rng) * 0.5
            sd[f"{j}.{name}.proj.weight"] = torch.randn(r, 2 * D, generator=g_rng) * 0.2
            sd[f"{j}.{name}.keep.weight"] = torch.randn(D, r, generator=g_rng) * 0.15
            sd[f"{j}.{name}.gain.weight"] = torch.randn(D, r, generator=g_rng) * 0.15
    save_file(sd, str(md / vl.VARLOOP_GATES_FILE))

    vf = vl.VarLoopForward(copy.deepcopy(model), md, num_passes=2)
    vlg = vg.VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=2, compile=False, merge=True)
    seqs = [[5, 12, 23, 7, 9], [5, 12, 41, 8]]
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    ro = torch.tensor([[len(s) - 1] for s in seqs])
    h_eager, _ = vf.forward_batch(seqs)
    h_graph = vlg.forward(ids, ro=ro, compiled=False)[:, 0]
    assert torch.allclose(h_eager, h_graph, atol=1e-4, rtol=1e-4), f"max diff {(h_eager - h_graph).abs().max()}"


def test_u1_a16_exact_bit_summary_order_independent_and_bit_sensitive():
    """#1012: exact integer bit checksum handles bf16/fp16/fp32/uint8, non-contiguous views, and 1-LSB flips."""
    torch.manual_seed(1012)
    for dt in (torch.bfloat16, torch.float16, torch.float32, torch.uint8):
        t = torch.randint(0, 255, (64, 128), dtype=torch.uint8) if dt == torch.uint8 else torch.randn(64, 128, dtype=dt)
        sums_a, samp_a = vg._tensor_exact_bit_summary(t)
        # Non-contiguous transpose copy matches contiguous tensor of same layout
        t_nc = t.t().contiguous().t()
        assert vg._tensor_exact_bit_summary(t_nc) == (sums_a, samp_a)
        # Flipping 1 LSB in a non-sampled interior element changes chunk_sums deterministically
        t_flip = t.clone()
        raw = t_flip.view(torch.uint8).reshape(-1)
        raw[13] = raw[13] ^ 1
        assert vg._tensor_exact_bit_summary(t_flip) != (sums_a, samp_a)
        # If CUDA is available, CPU and CUDA must be bit-identical
        if torch.cuda.is_available():
            assert vg._tensor_exact_bit_summary(t.cuda()) == (sums_a, samp_a)


def test_u1_a16_packed_embedding_keeps_the_model_dtype_and_starts_the_graph(tmp_path, monkeypatch):
    """VARLOOP_U1_A16_EMBED=1: the packed embedding has no .weight, so both dtype accessors (GraphBackend._dtype for the
    KV buffers, _dtype_fast_fa2) raised AttributeError, and its bf16 rows broke an fp32 forward. Its rows now come back
    in the replaced embedding's dtype, scaled as Gemma 4's scaled embedding scales them."""
    import copy
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextScaledWordEmbedding
    from tests import test_varloop as tv
    from basal.engine import GraphBackend

    # the packed embedding alone: its dtype, and the scale rounded to it (sqrt(3840) is not a bf16 number)
    r_mat = u1a.get_had16_3_matrix("cpu", torch.float32)
    q_u8, sc = u1a.pack_u1_had16_a16(torch.randn(32, 64) * 0.05, r_mat)
    ids = torch.tensor([[0, 5, 31, 5]])
    scale = 3840 ** 0.5
    for dt in (torch.float32, torch.bfloat16):
        e = u1a.PackedU1A16Embedding(q_u8, sc, r_mat, embed_scale=scale, out_dtype=dt)(ids)
        rows = u1a.dequant_u1_had16_a16_rows(q_u8[ids], sc[ids], r_mat.to(torch.bfloat16), out_dtype=dt)
        assert e.dtype == dt
        assert torch.equal(e, rows * torch.tensor(scale).to(dt))

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=47)
    lm = model.model.language_model
    emb = Gemma4TextScaledWordEmbedding(128, 64, 0, embed_scale=64 ** 0.5)
    emb.weight.data.copy_(lm.embed_tokens.weight.data)
    lm.embed_tokens = emb
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    dense = copy.deepcopy(model)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert isinstance(g.lm.embed_tokens, u1a.PackedU1A16Embedding)
    assert g.resolved_quant == "u1a16:1+emb"
    assert g.dtype == torch.float32 and g._dtype_fast_fa2() is False
    backend = object.__new__(GraphBackend)
    backend.gemma, backend.varloop_graph = None, g
    assert backend._dtype == torch.float32

    # the same graph with the packed rows in a dense embedding answers the same (fp32 end to end)
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "0")
    p = g.lm.embed_tokens
    w_deq = u1a.dequant_u1_had16_a16_rows(p.qweight, p.scales, p.r_mat, out_dtype=torch.float32)
    dense.model.language_model.embed_tokens.weight.data.copy_(w_deq)
    g_dense = vg.VarLoopGemma4Graph(dense, md, num_passes=2, merge=True)
    tok = torch.tensor([[5, 12, 23, 7, 9]])
    ro = torch.tensor([[4]])
    out, out_dense = g.forward(tok, ro=ro), g_dense.forward(tok, ro=ro)
    assert out.dtype == torch.float32
    assert torch.allclose(out, out_dense, atol=1e-5, rtol=1e-5), float((out - out_dense).abs().max())


def test_u1_a16_fingerprint_sees_a_same_sum_permutation(tmp_path, monkeypatch):
    """Two weights swapped inside one checksum chunk, away from the sampled words, kept every sum of the first
    fingerprint scheme, so the W4A16 cache served the packed layer of the other weights. The fingerprint now depends on
    the order of the words: the swapped model gets its own cache file, and its warm load equals a fresh pack."""
    import copy
    from tests import test_varloop as tv

    t = torch.randn(64, 128, dtype=torch.bfloat16)
    t2 = t.clone()
    t2.view(-1)[1], t2.view(-1)[2] = t.view(-1)[2], t.view(-1)[1]
    assert not torch.equal(t, t2)
    assert vg._tensor_exact_bit_summary(t) != vg._tensor_exact_bit_summary(t2)

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=41)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    swapped = copy.deepcopy(model)
    w = swapped.model.language_model.layers[1].self_attn.q_proj.weight.data.view(-1)
    j = 2 + int((w[2:16] - w[1]).abs().argmax())  # (words 1..15 are not sampled; the most different one moves most)
    w[1], w[j] = w[j].clone(), w[1].clone()

    g1 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    g2 = vg.VarLoopGemma4Graph(copy.deepcopy(swapped), md, num_passes=2, merge=True)
    assert g1.u1_a16_stats["weight_fingerprint"] != g2.u1_a16_stats["weight_fingerprint"]
    assert g2.u1_a16_stats["cache_file"] != g1.u1_a16_stats["cache_file"]
    warm = vg.VarLoopGemma4Graph(copy.deepcopy(swapped), md, num_passes=2, merge=True)
    assert warm.u1_a16_stats["cache_file"] == g2.u1_a16_stats["cache_file"]
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_empty"))
    cold = vg.VarLoopGemma4Graph(copy.deepcopy(swapped), md, num_passes=2, merge=True)

    def packed(g):
        q = g.layers[1].self_attn.q_proj
        return q.qweight, q.scales
    assert all(torch.equal(a, b) for a, b in zip(packed(warm), packed(cold)))
    assert not all(torch.equal(a, b) for a, b in zip(packed(warm), packed(g1)))


def test_u1_a16_layer_spec_out_of_range_and_cache_without_scales(tmp_path, monkeypatch):
    """VARLOOP_U1_A16_LAYERS=-1 packed the last layer (a Python index from the end), and an index past the last layer
    was skipped without a word; both are refused now, from the variable or the checkpoint's u1a16_gauge_meta.json. A
    verified cache file without a layer's scales raised KeyError; that layer is packed again."""
    import copy
    import pytest
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=53)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for spec in ("-1", "1,8", "99"):
        monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", spec)
        with pytest.raises(ValueError, match=r"VARLOOP_U1_A16_LAYERS: W4A16 layers \[.*\] are not layers of this model"):
            vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    monkeypatch.delenv("VARLOOP_U1_A16_LAYERS")
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1, -1]}))
    with pytest.raises(ValueError, match=r"u1a16_gauge_meta.json: W4A16 layers \[-1\] are not layers"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)

    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    ids, ro = torch.tensor([[5, 12, 23, 7, 9]]), torch.tensor([[4]])
    g_ref = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    out_ref = g_ref.forward(ids, ro=ro)
    cache_p = g_ref.u1_a16_stats["cache_file"]
    with safe_open(cache_p, framework="pt", device="cpu") as sf:
        meta, tensors = sf.metadata(), {k: sf.get_tensor(k) for k in sf.keys()}
    del tensors["L1.q_proj.s"]
    save_file(tensors, cache_p, metadata=meta)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert g.u1_a16_stats["cache_file"] == cache_p
    assert torch.equal(g.forward(ids, ro=ro), out_ref)


def test_merge_off_still_quantises_gate_and_up(tmp_path, monkeypatch):
    """--merge off: the looped Gemma 4 quantisers reached gate / up only through the merged projection, so W4A16 and
    row FP8 left both dense while the server reported the quantisation. Unmerged, they are quantised one by one, and
    answer as the merged ones do."""
    import copy
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=59)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    ids, ro = torch.tensor([[5, 12, 23, 7, 9]]), torch.tensor([[4]])
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    g_on = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    g_off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=False)
    mlp = g_off.layers[1].mlp
    assert isinstance(mlp.gate_proj, u1a.PackedU1A16Linear) and isinstance(mlp.up_proj, u1a.PackedU1A16Linear)
    assert g_off.u1_a16_stats["n_u1_modules"] == g_on.u1_a16_stats["n_u1_modules"] + 1  # (gate and up, not gu)
    assert g_off.u1_a16_stats["weight_fingerprint"] != g_on.u1_a16_stats["weight_fingerprint"]
    assert torch.allclose(g_off.forward(ids, ro=ro), g_on.forward(ids, ro=ro), atol=1e-5, rtol=1e-5)
    monkeypatch.delenv("VARLOOP_U1_A16_LAYERS")

    r_on = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    r_off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=False, fp8="row", fp8_bf16_layers=1)
    for i in range(1, 7):
        mlp = r_off.layers[i].mlp
        assert type(mlp.gate_proj).__name__ == type(mlp.up_proj).__name__ == "RowFP8Linear"
    assert type(r_off.layers[0].mlp.gate_proj) is torch.nn.Linear  # (the boundary layers stay bf16)
    assert r_off.fp8 == r_on.fp8 + 6
    for i in range(1, 7):
        for name in ("gate_proj", "up_proj"):
            a, b = getattr(r_off.layers[i].mlp, name), getattr(r_on.layers[i].mlp, name)
            assert torch.equal(a.weight, b.weight) and torch.equal(a.weight_scale, b.weight_scale)
    # (1e-3: a BLAS whose product of the merged shape rounds its last bit differently, Accelerate's, moves an activation
    # to the next FP8 value, ~1e-4 in the answer; the dense model's answer is ~1 away)
    assert torch.allclose(r_off.forward(ids, ro=ro), r_on.forward(ids, ro=ro), atol=1e-3, rtol=0)


def test_u1_a16_packed_embedding_reads_the_tied_head_from_the_same_rows(tmp_path, monkeypatch):
    """VARLOOP_U1_A16_EMBED=1 replaced the input embedding only: a tied output head kept the dense matrix beside the
    packed one, and the code readout read other weights than the input. A tied head now reads its rows from the same
    packed storage (unscaled, in the model's dtype), the dense matrix is released, and the code probabilities equal
    those of the dense model whose tied matrix holds the packed rows. An untied head is left as it is."""
    import copy
    import gc
    import weakref
    from basal.readout import CodeReadout
    from tests import test_varloop as tv

    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextScaledWordEmbedding

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=67)
    lm = model.model.language_model
    scaled = Gemma4TextScaledWordEmbedding(128, 64, 0, embed_scale=64 ** 0.5)  # (Gemma 4's scaled embedding)
    scaled.weight.data.copy_(lm.embed_tokens.weight.data)
    lm.embed_tokens = scaled
    del scaled
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    untied = copy.deepcopy(model)
    model.lm_head.weight = lm.embed_tokens.weight  # (tied, as Gemma 4's)
    dense = copy.deepcopy(model)
    dense_w = weakref.ref(model.lm_head.weight)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    emb = g.lm.embed_tokens
    assert isinstance(emb, u1a.PackedU1A16Embedding) and isinstance(model.lm_head, u1a.PackedU1A16Head)
    gc.collect()
    assert dense_w() is None  # (the dense tied matrix is gone)

    lids = [[3, 7, 11], [7, 50]]
    (W, b), _, _ = CodeReadout(model.lm_head, 30.0).rows(lids)  # (as GraphBackend._code_readout reads model.lm_head)
    sel = torch.tensor([3, 7, 11, 50])
    rows = u1a.dequant_u1_had16_a16_rows(emb.qweight[sel], emb.scales[sel], emb.r_mat, out_dtype=torch.float32)
    assert b is None and torch.equal(W, rows)
    assert torch.equal(emb(sel), rows * emb.scale_t)  # (the input reads the same rows, scaled)

    # the dense tied model holding the packed rows reads the same code probabilities
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "0")
    w_deq = u1a.dequant_u1_had16_a16_rows(emb.qweight, emb.scales, emb.r_mat, out_dtype=torch.float32)
    dense.model.language_model.embed_tokens.weight.data.copy_(w_deq)
    assert dense.lm_head.weight is dense.model.language_model.embed_tokens.weight
    g_dense = vg.VarLoopGemma4Graph(dense, md, num_passes=2, merge=True)
    tok, ro = torch.tensor([[5, 12, 23, 7, 9], [5, 12, 41, 8, 19]]), torch.tensor([[4], [4]])
    h, h_dense = g.forward(tok, ro=ro)[:, 0], g_dense.forward(tok, ro=ro)[:, 0]
    p = CodeReadout(model.lm_head, 30.0).probs(h, lids)
    p_dense = CodeReadout(dense.lm_head, 30.0).probs(h_dense, lids)
    assert all(abs(x - y) < 1e-5 for a, c in zip(p, p_dense) for x, y in zip(a, c)), (p, p_dense)

    # an untied head stays dense: it is its own matrix
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    head = untied.lm_head
    vg.VarLoopGemma4Graph(untied, md, num_passes=2, merge=True)
    assert untied.lm_head is head and isinstance(head, torch.nn.Linear)


def test_u1_a16_incomplete_cache_is_repaired_once(tmp_path, monkeypatch):
    """A W4A16 cache missing an entry (here one layer's scales) had that layer packed again at every start: finding any
    cache set to_save to None, so the repair was never written. The complete pack is now written to the user cache
    once and the next start packs nothing. An incomplete shipped cache (in the model folder) is repaired into the user
    cache the same way, and the model folder is not written."""
    import copy
    from pathlib import Path
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=61)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    calls, real = [], u1a.pack_u1_had16_a16
    monkeypatch.setattr(u1a, "pack_u1_had16_a16", lambda w, r: calls.append(1) or real(w, r))

    def start():
        calls.clear()
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
        return len(calls), g.u1_a16_stats["cache_file"]

    def cut(src, dst, drop):
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            meta, kept = sf.metadata(), {k: sf.get_tensor(k) for k in sf.keys() if k != drop}
        save_file(kept, str(dst), metadata=meta)

    n_cold, cache_p = start()
    assert n_cold == 5  # (q, k, o, down and the merged gate/up of layer 1, whose values are its keys)
    cut(cache_p, cache_p, "L1.q_proj.s")
    assert start() == (1, cache_p)  # the layer without its scales is packed again ...
    assert start() == (0, cache_p)  # ... and written: the next start packs nothing

    shipped = md / "u1_a16_cache_1_emb0.safetensors"
    cut(cache_p, shipped, "L1.o_proj.q")
    Path(cache_p).unlink()
    in_model_dir = sorted(p.name for p in md.iterdir())
    assert start() == (1, cache_p)
    assert start() == (0, cache_p)  # (the shipped cache is incomplete: the complete user cache is read)
    assert sorted(p.name for p in md.iterdir()) == in_model_dir


def test_u1_a16_stale_shipped_cache_beside_a_user_cache_is_not_reported_as_repacking(tmp_path, monkeypatch, capsys):
    """A stale shipped cache (an older fingerprint) beside a complete user cache: every start printed "ignoring stale or
    unverified W4A16 cache ... (repacking from live weights)" and then loaded the user cache, packing nothing. It now
    prints one line that names the cache used and the stale one; the repacking warning comes only when a start packs."""
    import copy
    from pathlib import Path
    from safetensors.torch import load_file, save_file
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=71)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    calls, real = [], u1a.pack_u1_had16_a16
    monkeypatch.setattr(u1a, "pack_u1_had16_a16", lambda w, r: calls.append(1) or real(w, r))

    def start():
        calls.clear()
        capsys.readouterr()
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
        return len(calls), g.u1_a16_stats["cache_file"], capsys.readouterr().err

    _, user_p, _ = start()  # (writes the user cache)
    shipped = md / "u1_a16_cache_1_emb0.safetensors"
    save_file(load_file(user_p), str(shipped), metadata={  # (a shipped cache stamped with another fingerprint)
        "weight_fingerprint": "0" * 24, "packer_version": u1a.U1A16_PACKER_VERSION, "spec": "1", "pack_emb": "0"})

    n, used, err = start()
    assert (n, used) == (0, user_p)
    assert "repacking" not in err and "warning" not in err
    assert err.count("basal: W4A16 cache") == 1 and f"{user_p} used" in err and f"{shipped} is stale" in err

    Path(user_p).unlink()  # (no user cache: this start packs, and says why)
    n, used, err = start()
    assert n == 5 and used == user_p
    assert err.count(f"ignoring stale or unverified W4A16 cache {shipped} (repacking from live weights)") == 1


def test_core_gate_head_not_read_under_adapter(tmp_path, capsys):
    """basal-serve --adapter: the core gate head was fitted on the base model's hidden states, as the evidence head
    (not read under --adapter) and the exit heads (--mode exit refuses --adapter). It was still read: on a V6/V7
    checkpoint it also turned on the default 0.88 exit. Under --adapter it is now not read, with one line on stderr;
    the answers are those of the same checkpoint with the exit off (--varloop-exit-tau off). Without --adapter
    nothing changes. Every looped forward: the Gemma 4 graph, the Llama graph and the eager forward."""
    import copy

    from basal.readout import CodeReadout
    from tests.test_varloop import _save_varloop_gemma4_files, _save_varloop_llama

    md, model, _, _ = _save_varloop_gemma4_files(tmp_path / "g", n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=3.0)  # P(pass 1 correct) = 0.95 >= 0.88: every row exits after pass 1
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert g.core_gate is not None and g.exit_tau == 0.88
    assert "--adapter" not in capsys.readouterr().err
    g_ad = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, has_adapter=True)
    err = capsys.readouterr().err
    assert g_ad.core_gate is None and g_ad.exit_tau is None
    assert err.count(f"--adapter: {vl.CORE_GATE_HEAD_FILE} is not read") == 1, err
    g_off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, exit_tau="off")
    gen = torch.Generator().manual_seed(4)
    rows = [torch.randint(1, 100, (n,), generator=gen).tolist() for n in (600, 540)]
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    last = torch.tensor([len(r) - 1 for r in rows])
    rd = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    lids = [[4, 14, 24]] * 2
    _, p, passes = g.forward_with_exit(ids, last[:, None], rd, lids, twl=last)
    assert passes.tolist() == [1, 1]
    _, p_ad, passes_ad = g_ad.forward_with_exit(ids, last[:, None], rd, lids, twl=last)
    _, p_off, _ = g_off.forward_with_exit(ids, last[:, None], rd, lids, twl=last)
    assert g_ad.last_exit_stats["mode"] == "workset_guard"
    assert torch.equal(p_ad, p_off) and not torch.equal(p_ad, p)

    ml, lmodel, _, _ = _save_varloop_llama(tmp_path / "l", n_layers=4, awaken=True)
    _write_tiny_core_gate(ml, D=64, bias_logit=3.0)
    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml, num_passes=2).core_gate is not None
    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml, num_passes=2, has_adapter=True).core_gate is None
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, num_passes=2).core_gate is not None
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, num_passes=2, has_adapter=True).core_gate is None
    assert capsys.readouterr().err.count("is not read") == 2


def test_eager_backend_passes_the_adapter_to_the_looped_forward(tmp_path):
    """basal-serve --adapter --mode eager on a looped model: EagerBackend tells the looped forward, which then does not
    read the core gate head (above)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from basal import adapter as adapter_module
    from basal.engine import EagerBackend
    from tests.test_adapter import deltas, write_adapter
    from tests.test_varloop import _save_varloop_llama

    md, _, _, _ = _save_varloop_llama(tmp_path / "m", n_layers=4, awaken=True)
    _write_tiny_core_gate(md, D=64, bias_logit=3.0)
    tk = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(128)}, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1").save_pretrained(md)
    assert EagerBackend(str(md), dtype="float32", device="cpu").varloop.core_gate is not None
    ad = adapter_module.read(write_adapter(tmp_path / "a", "peft", deltas()))
    be = EagerBackend(str(md), dtype="float32", device="cpu", adapter=ad)
    assert be.adapter_modules == 2 and be.varloop.core_gate is None


def test_varloop_default_exit_tau_from_varloop_json_without_v6_controller(tmp_path, monkeypatch):
    """A looped checkpoint with varloop.json default_exit_tau and core_gate_head (without a V6/V7 controller)
    activates its checkpoint-configured early exit by default, keeps V6/V7 runtime knobs off, and honors
    --varloop-passes 1, --varloop-exit-tau off, explicit --varloop-exit-tau, --varloop-auto off, and --adapter."""
    import copy
    import json
    from basal import varloop as vl
    from basal import varloop_graph as vg
    from tests.test_varloop import _save_varloop_gemma4_files, _save_varloop_llama

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    for k in ("VARLOOP_WORKSET", "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD",
              "VARLOOP_FP8_EXPERTS", "VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD"):
        monkeypatch.delenv(k, raising=False)

    # Validation of VarLoopConfig.default_exit_tau
    base = {"n_prelude": 2, "n_block2": 2, "n_block3": 2, "n_coda": 2, "default_passes": 2, "max_passes": 4}
    assert vl.VarLoopConfig.from_dict(base).default_exit_tau is None
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": None}).default_exit_tau is None
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": "off"}).default_exit_tau is None
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": " OFF "}).default_exit_tau is None
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": 0.8}).default_exit_tau == 0.8
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": 0}).default_exit_tau == 0.0
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": 1}).default_exit_tau == 1.0
    for bad_tau in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.8", []):
        with pytest.raises(ValueError, match="default_exit_tau"):
            vl.VarLoopConfig.from_dict({**base, "default_exit_tau": bad_tau})

    # Gemma 4 checkpoint with default_exit_tau=0.80 + core_gate_head, no V6/V7 controller
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path / "g4_tau", n_layers=8, D=64, awaken=True, seed=101)
    cfg_d = json.loads((md / "varloop.json").read_text(encoding="utf-8"))
    cfg_d["default_passes"] = 2
    cfg_d["default_exit_tau"] = 0.8
    (md / "varloop.json").write_text(json.dumps(cfg_d), encoding="utf-8")
    _write_tiny_core_gate(md, D=64, bias_logit=2.0)

    g_def = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True)
    assert g_def.v6v7 is None and g_def.core_gate is not None
    assert g_def.num_passes == 2 and g_def.exit_tau == 0.8
    assert (g_def.rt_cfg.workset, g_def.rt_cfg.postcoda_clean_cd, g_def.rt_cfg.p1_conf_guard,
            g_def.rt_cfg.fp8_experts, g_def.rt_cfg.fast_kernels, g_def.rt_cfg.skip_pad) == (
        False, 0.0, 0.0, False, False, False)
    assert g_def.signature_options() is None

    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=1, merge=True).exit_tau is None
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, exit_tau="off", merge=True).exit_tau is None
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, exit_tau=0.92, merge=True).exit_tau == 0.92
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, auto_mode="off", merge=True).exit_tau is None
    g_ad = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, has_adapter=True, merge=True)
    assert g_ad.core_gate is None and g_ad.exit_tau is None
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, exit_tau=0.8, has_adapter=True, merge=True).exit_tau == 0.8
    with pytest.raises(ValueError, match="varloop_exit_tau"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, exit_tau=True, merge=True)

    # Eager VarLoopForward and VarLoopLlamaGraph also honor default_exit_tau
    ml, lmodel, _, _ = _save_varloop_llama(tmp_path / "llama_tau", n_layers=4, awaken=True)
    lcfg = json.loads((ml / "varloop.json").read_text(encoding="utf-8"))
    lcfg["default_passes"] = 2
    lcfg["default_exit_tau"] = 0.85
    (ml / "varloop.json").write_text(json.dumps(lcfg), encoding="utf-8")
    _write_tiny_core_gate(ml, D=64, bias_logit=2.0)

    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml).exit_tau == 0.85
    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml, exit_tau="off").exit_tau is None
    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml, auto_mode="off").exit_tau is None
    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml, num_passes=1).exit_tau is None
    assert vl.VarLoopForward(copy.deepcopy(lmodel), ml, has_adapter=True).exit_tau is None
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml).exit_tau == 0.85
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, exit_tau="off").exit_tau is None
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, auto_mode="off").exit_tau is None
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, num_passes=1).exit_tau is None
    assert vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, has_adapter=True).exit_tau is None
    with pytest.raises(ValueError, match="varloop_exit_tau"):
        vl.VarLoopForward(copy.deepcopy(lmodel), ml, exit_tau=True)
    with pytest.raises(ValueError, match="varloop_exit_tau"):
        vg.VarLoopLlamaGraph(copy.deepcopy(lmodel), ml, exit_tau=True)

    # V6 checkpoint with explicit default_exit_tau uses it; without it keeps 0.88 fallback
    _write_tiny_v6_controller(md, D=64)
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True).exit_tau == 0.8
    del cfg_d["default_exit_tau"]
    (md / "varloop.json").write_text(json.dumps(cfg_d), encoding="utf-8")
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True).exit_tau == 0.88


def test_v7_controller_rejects_wrapup_bridge_missing_up_weight():
    """A partial V7 wrapup_bridge missing wrapup_bridge.up.weight must fail at load instead of silently disabling it."""
    import torch
    from basal import v6v7_ext as v67

    sd = {
        "tau_anchor": torch.zeros(4, 8),
        "coda_skip_norm.weight": torch.ones(8),
        "coda_skip_gate.weight": torch.zeros(1, 8),
        "coda_skip_gate.bias": torch.zeros(1),
        "coda_hist_query": torch.zeros(8),
        "coda_hist_bias": torch.zeros(2),
        "wrapup_bridge.norm.weight": torch.ones(8),
        "wrapup_bridge.down.weight": torch.zeros(4, 8),
        "wrapup_bridge.act_gate.weight": torch.zeros(4, 8),
        "wrapup_bridge.tau_mod": torch.zeros(4, 4),
    }
    with pytest.raises(ValueError, match="wrapup_bridge\\.up\\.weight"):
        v67.PackedV6V7Controller("v7", sd, "cpu", hidden_size=8)


def test_expert_edge_meta_auto_enables_fp8_experts_and_respects_overrides(tmp_path, monkeypatch):
    """u1a16_gauge_meta.json with fp8_experts=true auto-enables FP8 experts under --mode fp8 unless overridden."""
    import copy
    import json
    from tests import test_varloop as tv

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    for k in ("VARLOOP_FP8_EXPERTS", "VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD",
              "VARLOOP_U1_A16_LAYERS", "VARLOOP_U1_A16_EMBED"):
        monkeypatch.delenv(k, raising=False)

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "expert_edge", n_layers=8, D=64, awaken=True, seed=91)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({
        "name": "basal-cortex-1.0-expert-edge",
        "gauge_folded_groups": 0,
        "u1_layers": [1],
        "spec": "1",
        "fp8_experts": True,
    }), encoding="utf-8")

    # 1. Zero-env fp8="row" and fp8="block" both auto-enable fp8_experts and quantize MoE experts
    g_row = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert g_row.rt_cfg.fp8_experts is True
    assert len(g_row.fp8_experts) > 0
    assert g_row.signature_options()["fp8_experts"] is True
    assert g_row.signature_options()["u1_a16_layers"] == "1"
    assert g_row.resolved_quant == "fp8+u1a16:1"

    g_blk = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="block", fp8_bf16_layers=1)
    assert g_blk.rt_cfg.fp8_experts is True
    assert len(g_blk.fp8_experts) > 0
    assert g_blk.signature_options()["fp8_experts"] is True
    assert g_blk.resolved_quant == "fp8+u1a16:1"

    # Matches explicit VARLOOP_FP8_EXPERTS=1 signature identically
    monkeypatch.setenv("VARLOOP_FP8_EXPERTS", "1")
    g_expl1 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert g_expl1.signature_options() == g_row.signature_options()

    # 2. Explicit VARLOOP_FP8_EXPERTS=0 overrides checkpoint metadata
    monkeypatch.setenv("VARLOOP_FP8_EXPERTS", "0")
    g_expl0 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
    assert g_expl0.rt_cfg.fp8_experts is False
    assert g_expl0.fp8_experts == {}
    assert g_expl0.signature_options()["fp8_experts"] is False
    monkeypatch.delenv("VARLOOP_FP8_EXPERTS")

    # 3. auto_mode="off" disables automatic u1_layers and fp8_experts
    g_off = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1,
                                  auto_mode="off")
    assert g_off.rt_cfg.fp8_experts is False
    assert g_off.fp8_experts == {}
    assert g_off.u1_a16_stats is None
    assert g_off.signature_options() is None

    # 4. Non-FP8 modes (fast / bf16 and int8) do NOT enable fp8_experts
    g_fast = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8=None, fp8_bf16_layers=1)
    assert g_fast.rt_cfg.fp8_experts is False and g_fast.fp8_experts == {}
    assert g_fast.signature_options()["fp8_experts"] is False

    g_int8 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="int8", fp8_bf16_layers=1)
    assert g_int8.rt_cfg.fp8_experts is False and g_int8.fp8_experts == {}
    assert g_int8.signature_options()["fp8_experts"] is False

    # 5. False / non-boolean fp8_experts metadata stays False; non-object JSON is rejected cleanly
    for bad_val in (False, "true", 1):
        (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1], "fp8_experts": bad_val}),
                                                  encoding="utf-8")
        g_no = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)
        assert g_no.rt_cfg.fp8_experts is False and g_no.fp8_experts == {}

    (md / "u1a16_gauge_meta.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row", fp8_bf16_layers=1)


def test_expert_edge_calibration_fp8_omitting_varloop_options_validates(tmp_path, monkeypatch):
    """Shipped CALIBRATION.fp8.json omitting fitted_on.varloop_options validates cleanly on expert-edge, while
    operating-point changes or explicit mismatched varloop_options still fail."""
    import copy
    import json
    from basal import server as server_mod
    from tests import test_varloop as tv

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    for k in ("VARLOOP_FP8_EXPERTS", "VARLOOP_U1_A16_LAYERS", "VARLOOP_U1_A16_EMBED"):
        monkeypatch.delenv(k, raising=False)

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "expert_edge_cal", n_layers=8, D=64, awaken=True, seed=92)
    cfg_d = json.loads((md / "varloop.json").read_text(encoding="utf-8"))
    cfg_d["default_passes"] = 2
    cfg_d["default_exit_tau"] = 0.88
    (md / "varloop.json").write_text(json.dumps(cfg_d), encoding="utf-8")
    _write_tiny_core_gate(md, D=64, bias_logit=0.0)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({
        "name": "basal-cortex-1.0-expert-edge",
        "gauge_folded_groups": 0,
        "u1_layers": [1],
        "spec": "1",
        "fp8_experts": True,
    }), encoding="utf-8")

    cal_doc = {
        "prompt": 2,
        "orders": 1,
        "engine": "fp8",
        "temperature_per_prim": {"noul": 1.1, "choice": 1.05},
        "thresholds": {"0.05": {"confidence": 0.85, "per_type": {"noul": {"confidence": 0.85}}}},
        "fitted_on": {
            "model": "Remek/basal-cortex-1.0-expert-edge",
            "orders": 1,
            "varloop_passes": 2,
            "varloop_exit_tau": 0.88,
            "varloop_contrast_omega": None,
        },
    }
    (md / "CALIBRATION.fp8.json").write_text(json.dumps(cal_doc), encoding="utf-8")

    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True, fp8="block", fp8_bf16_layers=1)
    assert g.rt_cfg.fp8_experts is True and len(g.fp8_experts) > 0
    served_vl = {
        "varloop_passes": g.num_passes,
        "varloop_exit_tau": g.exit_tau,
        "varloop_contrast_omega": g.contrast_omega or None,
        "varloop_options": g.signature_options(),
    }
    assert served_vl["varloop_options"]["fp8_experts"] is True

    cal, cal_path, why = server_mod.load_calibration(md, "graph", None, "fp8", 1)
    assert cal_path == md / "CALIBRATION.fp8.json"
    assert why is None and "thresholds" in cal
    assert server_mod.engine_mismatch(cal, "graph", "fp8") is None
    assert server_mod.varloop_mismatch(cal, served_vl) is None
    assert server_mod.varloop_mismatch(cal, served_vl, require_recorded=True) is None

    # Operating-point mismatches (passes, exit_tau, contrast_omega) are still caught
    assert server_mod.varloop_mismatch(cal, dict(served_vl, varloop_passes=1)) is not None
    assert server_mod.varloop_mismatch(cal, dict(served_vl, varloop_exit_tau=None)) is not None
    assert server_mod.varloop_mismatch(cal, dict(served_vl, varloop_contrast_omega=0.1)) is not None

    # Explicit varloop_options (including null or differing dict) still enforces strict comparison
    cal_explicit_null = copy.deepcopy(cal_doc)
    cal_explicit_null["fitted_on"]["varloop_options"] = None
    assert server_mod.varloop_mismatch(cal_explicit_null, served_vl) is not None

    cal_explicit_false = copy.deepcopy(cal_doc)
    cal_explicit_false["fitted_on"]["varloop_options"] = dict(served_vl["varloop_options"], fp8_experts=False)
    assert server_mod.varloop_mismatch(cal_explicit_false, served_vl) is not None
