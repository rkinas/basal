"""Regression tests for Metal/MLX FP16+FP32 mixed-dtype promotion across layers,
MLXForward readout SDPA inside _uncut, prepared._under path confinement, and
concurrent DiskTier.close() synchronization."""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from basal import prepared, state_disk
from basal.engine import MLXBackend, StateCache


def _tiny_tok(path: Path):
    vocab = {f"t{i}": i for i in range(64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)


# ---------------------------------------------------------------------------
# 1. Metal/MLX FP16 embeddings + FP32 norms / residuals across Layers 0..N
# ---------------------------------------------------------------------------


def test_add_rmsnorm_fp16_with_fp32_inputs_matches_mlx_promotion():
    """mk.add_rmsnorm promotes to FP32 like MLX when FP16 h meets FP32 r, w, or bias, without overflowing FP16."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_kernels as mk

    D = 64
    eps = 1e-5
    h16 = mx.full((3, D), 2.0, dtype=mx.float16)
    r16 = mx.full((3, D), 1.5, dtype=mx.float16)
    w16 = mx.ones((D,), dtype=mx.float16)

    # Case (i): FP16 h + FP32 r > 65504, FP16 w -> both h_out and x_norm promote to FP32 and stay finite.
    r32_big = mx.full((3, D), 100000.0, dtype=mx.float32)
    h_out, x_norm = mk.add_rmsnorm(h16, r32_big, w16, eps)
    mx.eval(h_out, x_norm)
    assert h_out.dtype == mx.float32
    assert x_norm.dtype == mx.float32
    assert mx.all(mx.isfinite(h_out)).item()
    assert mx.all(mx.isfinite(x_norm)).item()
    ref_h = h16 + r32_big
    ref_x = mx.fast.rms_norm(ref_h, w16, eps)
    np.testing.assert_allclose(np.array(h_out), np.array(ref_h), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(x_norm), np.array(ref_x), rtol=1e-5, atol=1e-5)

    # Case (ii): FP16 h + FP16 r, FP32 w = 1e5 -> h_out stays FP16, x_norm promotes to FP32 and stays finite.
    w32_big = mx.full((D,), 100000.0, dtype=mx.float32)
    h_out2, x_norm2 = mk.add_rmsnorm(h16, r16, w32_big, eps)
    mx.eval(h_out2, x_norm2)
    assert h_out2.dtype == mx.float16
    assert x_norm2.dtype == mx.float32
    assert mx.all(mx.isfinite(h_out2.astype(mx.float32))).item()
    assert mx.all(mx.isfinite(x_norm2)).item()
    ref_h2 = h16 + r16
    ref_x2 = mx.fast.rms_norm(ref_h2, w32_big, eps)
    np.testing.assert_allclose(np.array(h_out2.astype(mx.float32)), np.array(ref_h2.astype(mx.float32)), atol=1e-5)
    np.testing.assert_allclose(np.array(x_norm2), np.array(ref_x2), rtol=1e-5, atol=1e-2)

    # Case (iii): FP16 h + FP16 r + FP32 bias = 1e5, FP16 w -> both promote to FP32 and stay finite.
    b32_big = mx.full((D,), 100000.0, dtype=mx.float32)
    h_out3, x_norm3 = mk.add_rmsnorm(h16, r16, w16, eps, bias=b32_big)
    mx.eval(h_out3, x_norm3)
    assert h_out3.dtype == mx.float32
    assert x_norm3.dtype == mx.float32
    assert mx.all(mx.isfinite(h_out3)).item()
    assert mx.all(mx.isfinite(x_norm3)).item()
    ref_h3 = h16 + (r16 + b32_big)
    ref_x3 = mx.fast.rms_norm(ref_h3, w16, eps)
    np.testing.assert_allclose(np.array(h_out3), np.array(ref_h3), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(x_norm3), np.array(ref_x3), rtol=1e-5, atol=1e-5)

    # Case (iv): 0-row input preserves exact promoted dtypes.
    h0 = mx.zeros((0, D), dtype=mx.float16)
    r0 = mx.zeros((0, D), dtype=mx.float32)
    h0_out, x0_out = mk.add_rmsnorm(h0, r0, w16, eps)
    assert h0_out.shape == (0, D) and h0_out.dtype == mx.float32
    assert x0_out.shape == (0, D) and x0_out.dtype == mx.float32

    # Control: pure FP16 stays FP16; BF16 residual with FP32 norm weight promotes x_norm to FP32 like MLX.
    h_p16, x_p16 = mk.add_rmsnorm(h16, r16, w16, eps)
    assert h_p16.dtype == mx.float16 and x_p16.dtype == mx.float16
    h_bf16 = mx.full((2, D), 1.0, dtype=mx.bfloat16)
    r_bf16 = mx.full((2, D), 0.5, dtype=mx.bfloat16)
    h_b, x_b = mk.add_rmsnorm(h_bf16, r_bf16, w32_big, eps)
    ref_x_b = mx.fast.rms_norm(h_bf16 + r_bf16, w32_big, eps)
    mx.eval(h_b, x_b, ref_x_b)
    assert h_b.dtype == mx.bfloat16 and x_b.dtype == mx.float32
    np.testing.assert_allclose(np.array(x_b), np.array(ref_x_b), rtol=1e-5, atol=1e-2)


def _build_fp16_mixed_llama(path: Path, case: str):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    tm = LlamaForCausalLM(cfg).eval().to(torch.float16)
    with torch.no_grad():
        ly0 = tm.model.layers[0]
        ly1 = tm.model.layers[1]
        if case == "layer0_unscaled_large_r":
            # Layer 0 input_layernorm is FP32 1e5 and v_proj/o_proj stay large so residual r > 65504.
            ly0.input_layernorm.weight = torch.nn.Parameter(torch.full((128,), 100000.0, dtype=torch.float32))
            ly0.self_attn.q_proj.weight.mul_(0.0001)
            ly0.self_attn.k_proj.weight.mul_(0.0001)
            ly0.self_attn.v_proj.weight.mul_(4.0)
            ly0.self_attn.o_proj.weight.mul_(4.0)
        elif case == "layer0_post_norm_fp32_1e5":
            ly0.post_attention_layernorm.weight = torch.nn.Parameter(torch.full((128,), 100000.0, dtype=torch.float32))
            ly0.mlp.gate_proj.weight.mul_(0.0001)
            ly0.mlp.up_proj.weight.mul_(0.0001)
        elif case == "layer1_input_norm_fp32_1e5":
            ly1.input_layernorm.weight = torch.nn.Parameter(torch.full((128,), 100000.0, dtype=torch.float32))
            ly1.self_attn.q_proj.weight.mul_(0.005)
            ly1.self_attn.k_proj.weight.mul_(0.005)
            ly1.self_attn.v_proj.weight.mul_(0.005)
        elif case == "final_norm_fp32_1e5":
            tm.model.norm.weight = torch.nn.Parameter(torch.full((128,), 100000.0, dtype=torch.float32))
            tm.lm_head.weight.mul_(0.0001)
        else:
            raise ValueError(case)
    tm.save_pretrained(path)
    _tiny_tok(path)


def _assert_close_scaled(got_arr, ref_arr, rel=5e-3, label=""):
    got_np = np.array(got_arr.astype(mx_mod().float32))
    ref_np = np.array(ref_arr.astype(mx_mod().float32))
    assert np.isfinite(got_np).all(), f"{label}: Metal output is non-finite"
    assert np.isfinite(ref_np).all(), f"{label}: reference output is non-finite"
    scale = max(1.0, float(np.max(np.abs(ref_np)))) if ref_np.size else 1.0
    np.testing.assert_allclose(got_np, ref_np, rtol=rel, atol=rel * scale, err_msg=label)


def mx_mod():
    import mlx.core as mx

    return mx


@pytest.mark.parametrize(
    "case",
    [
        "layer0_unscaled_large_r",
        "layer0_post_norm_fp32_1e5",
        "layer1_input_norm_fp32_1e5",
        "final_norm_fp32_1e5",
    ],
)
def test_metal_fp16_mixed_fp32_norms_all_cases_and_entry_points(tmp_path, case):
    """FP16 embeddings with FP32 norms/residuals stay finite and match MLXForward and mlx-lm on all 5 entry points."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_attn_kernels as ma
    from basal.mlx_metal import MLXMetalForward

    model_dir = tmp_path / case
    model_dir.mkdir()
    _build_fp16_mixed_llama(model_dir, case)

    be_mlxlm = MLXBackend(model_dir, forward="mlx-lm")
    be_basal = MLXBackend(model_dir, forward="basal")
    be_metal = MLXBackend(model_dir, forward="metal")
    assert be_metal._metal
    fwd_ref = be_basal.fwd
    fwd_mtl = be_metal.fwd
    assert isinstance(fwd_mtl, MLXMetalForward)

    # End-to-end run_shared comparison against both mlx-lm and MLXForward (basal).
    rows = [[1, 2, 3], [1, 2, 4]]
    lids = [[5, 6, 7], [5, 6, 7]]
    ref_mlxlm = be_mlxlm.run_shared([(rows, lids)])[0]
    ref_probs = be_basal.run_shared([(rows, lids)])[0]
    got_probs = be_metal.run_shared([(rows, lids)])[0]
    for r_lm, r, g in zip(ref_mlxlm, ref_probs, got_probs):
        assert all(math.isfinite(v) for v in g), f"{case}: non-finite probabilities {g} (ref={r})"
        assert max(abs(a - b) for a, b in zip(r, g)) < 5e-3, (case, r, g)
        assert max(abs(a - b) for a, b in zip(r_lm, g)) < 5e-3, (case, r_lm, g)

    # 1. prefix()
    pref_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    kv_ref = fwd_ref.prefix(pref_ids)
    kv_mtl = fwd_mtl.prefix(pref_ids)
    mx.eval(kv_ref, kv_mtl)
    for li, ((kr, vr), (km, vm)) in enumerate(zip(kv_ref, kv_mtl)):
        _assert_close_scaled(km, kr, label=f"{case}: prefix layer {li} k")
        _assert_close_scaled(vm, vr, label=f"{case}: prefix layer {li} v")

    # 2. _hidden_past_kv()
    suf_ids = mx.array([[4, 5], [6, 7]], dtype=mx.int32)
    ro_suf = mx.array([[1], [1]], dtype=mx.int32)
    out_past_ref = fwd_ref.hidden(suf_ids, ro_suf, past=kv_ref)
    out_past_mtl = fwd_mtl.hidden(suf_ids, ro_suf, past=kv_mtl)
    mx.eval(out_past_ref, out_past_mtl)
    _assert_close_scaled(out_past_mtl, out_past_ref, label=f"{case}: _hidden_past_kv")

    # 3. _hidden_batched_causal()
    batch_ids = mx.array([[1, 2, 3, 4], [1, 2, 3, 5]], dtype=mx.int32)
    ro_batch = mx.array([[3], [3]], dtype=mx.int32)
    out_causal_ref = fwd_ref.hidden(batch_ids, ro_batch)
    out_causal_mtl = fwd_mtl.hidden(batch_ids, ro_batch)
    mx.eval(out_causal_ref, out_causal_mtl)
    _assert_close_scaled(out_causal_mtl, out_causal_ref, label=f"{case}: _hidden_batched_causal")

    # 4. hidden_flat()
    ids_flat = mx.array([1, 2, 3, 4, 5], dtype=mx.int32)
    pos_flat = mx.array([0, 1, 2, 3, 3], dtype=mx.int32)
    grp = mx.zeros((5,), dtype=mx.int32)
    seg = mx.array([0, 0, 0, 1, 2], dtype=mx.int32)
    ro_flat = mx.array([3, 4], dtype=mx.int32)
    bb = ma.compute_block_bounds(grp.tolist(), seg.tolist())
    out_flat_mtl = fwd_mtl.hidden_flat(ids_flat, pos_flat, grp, seg, ro_flat, bb)
    mx.eval(out_flat_mtl)
    _assert_close_scaled(out_flat_mtl, out_causal_ref[:, 0, :], label=f"{case}: hidden_flat")

    # 5. hidden_two_way_single()
    tw_ids = mx.array([1, 2, 3, 4], dtype=mx.int32)
    tw_mask = mx.ones((1, 1, 4, 4), dtype=mx.bool_)
    tw_pos = mx.arange(4, dtype=mx.int32)[None, :]
    out_tw_ref = fwd_ref.hidden(tw_ids[None, :], mx.array([[3]], dtype=mx.int32), pos=tw_pos, mask=tw_mask)[:, 0, :]
    out_tw_mtl = fwd_mtl.hidden_two_way_single(tw_ids)
    mx.eval(out_tw_ref, out_tw_mtl)
    _assert_close_scaled(out_tw_mtl, out_tw_ref, label=f"{case}: hidden_two_way_single")


# ---------------------------------------------------------------------------
# 2. MLXForward._layer readout SDPA inside _uncut (head_dim=80 bf16 Llama)
# ---------------------------------------------------------------------------


def test_mlx_forward_readout_layer_runs_sdpa_padding_inside_uncut_head_dim_80(tmp_path, monkeypatch):
    """Inside _cut_single (_in_uncut=True), readout layers still run _sdpa (Q=1 -> 9 on D=80 bf16) with zero drift."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_forward
    from basal.mlx_forward import MLXForward

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=4 * 80,
        intermediate_size=2 * 4 * 80,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=80,
        rms_norm_eps=1e-5,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    tm = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for ly in tm.model.layers:
            ly.self_attn.q_proj.weight.mul_(6.0)
            ly.self_attn.k_proj.weight.mul_(6.0)
    tm.to(torch.bfloat16).save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    be = MLXBackend(tmp_path, forward="basal", packed=False)
    be.state_cache = StateCache(0.05 * 2**30)
    fwd = be.fwd
    assert isinstance(fwd, MLXForward)

    toks = [2 + (i % 60) for i in range(48)]
    lids = [10, 11, 12, 13]
    cut = 32

    # Reference: uncached full single-prompt forward.
    ref_probs = be.run_shared([([toks], [lids])])[0][0]
    ref_hidden = be._forward([toks])
    mx.eval(ref_hidden)

    # Spy on scaled_dot_product_attention during _cut_single to verify:
    # - layer 0 (rows is None) passes Q == L - m (unpadded by _sdpa so _uncut's hook sees Q == rows),
    # - layer 1 (readout layer, rows is not None) runs _sdpa and pads Q=1 -> Q=9 (never Q=1 at D=80!).
    seen_q = []
    unfused_readout = []
    orig_sdpa = mlx_forward.scaled_dot_product_attention

    def sdpa_spy(q, k, v, *a, mask=None, **kw):
        seen_q.append((q.shape[2], q.shape[3], mask if isinstance(mask, str) else type(mask).__name__))
        if q.dtype != mx.float32 and q.shape[2] == 1 and q.shape[3] == 80:
            unfused_readout.append(tuple(q.shape))
        return orig_sdpa(q, k, v, *a, mask=mask, **kw)

    monkeypatch.setattr(mlx_forward, "scaled_dot_product_attention", sdpa_spy)

    # Run _cut_single twice (cold miss + warm hit) and also capture the hidden state inside _cut_single's _uncut.
    got_probs_cold = be._cut_single(toks, lids, cut)
    assert unfused_readout == [], f"readout layer hit unfused bf16 D=80 SDPA inside _uncut: {unfused_readout}"
    assert any(qlen == 9 and hd == 80 for qlen, hd, _ in seen_q), f"readout layer did not pad Q=1->9: {seen_q}"

    # Verify hidden state directly inside _uncut matches uncached forward closely (no 0.015625 bf16 drift).
    L = len(toks)
    root = be._state(list(toks[:cut]), L)
    m = max(0, min(cut, L - be.MIN_CONTINUE))
    past = [(k[..., :m, :], v[..., :m, :]) for k, v in root] if m else None
    seen_q.clear()
    with be._uncut(L - m, L):
        got_hidden = be._forward([toks[m:]], past)
    mx.eval(got_hidden)

    assert unfused_readout == [], f"warm _uncut readout hit unfused SDPA: {unfused_readout}"
    assert any(qlen == L - m and mask_kind == "causal" for qlen, _, mask_kind in seen_q), (
        f"layer 0 did not preserve Q == rows for _uncut: {seen_q}"
    )
    assert any(qlen == 9 and hd == 80 for qlen, hd, _ in seen_q), f"readout layer did not pad Q=1->9: {seen_q}"

    hidden_drift = float(mx.max(mx.abs(got_hidden.astype(mx.float32) - ref_hidden.astype(mx.float32))).item())
    assert hidden_drift < 1e-3, f"cached _cut_single hidden state drifted from uncached forward: {hidden_drift}"
    prob_drift = max(abs(a - b) for a, b in zip(ref_probs, got_probs_cold))
    assert prob_drift < 1e-4, f"cached _cut_single probabilities drifted: {prob_drift} ({ref_probs} vs {got_probs_cold})"


# ---------------------------------------------------------------------------
# 3. prepared._under() path confinement (symlinks, normalization, Windows, relative)
# ---------------------------------------------------------------------------


def test_prepared_under_symlinks_normalization_windows_and_relative_paths(tmp_path, monkeypatch):
    """_under confines escaping symlinks, normalizes a/../b, handles symlinked roots, Windows and relative paths."""
    root = tmp_path / "cache_root"
    root.mkdir()
    root_real = os.path.realpath(root)

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("secret")

    # 1. Symlink directory inside root pointing outside root -> must never resolve outside root_real.
    esc_dir = root / "esc_dir"
    esc_dir.symlink_to(outside)
    got_esc_dir = prepared._under(str(esc_dir / "secret.py"), str(root))
    assert os.path.commonpath([root_real, os.path.realpath(got_esc_dir)]) == root_real

    # 2. Symlink file inside root pointing outside root -> must never resolve outside root_real.
    esc_file = root / "evil.py"
    esc_file.symlink_to(outside / "secret.py")
    got_esc_file = prepared._under(str(esc_file), str(root))
    assert os.path.commonpath([root_real, os.path.realpath(got_esc_file)]) == root_real

    # 3. Foreign path whose last two parts land on an existing escaping symlink inside root -> confined safely.
    got_collision = prepared._under("/builder/cache/esc_dir/secret.py", str(root))
    assert os.path.commonpath([root_real, os.path.realpath(got_collision)]) == root_real

    # 4. Internal normalization (a/../b) inside root returns normalized canonical path (no '..' left).
    got_norm = prepared._under(f"{root}/a/../b/cab.py", str(root))
    assert got_norm == os.path.join(root_real, "b", "cab.py")
    assert ".." not in Path(got_norm).parts

    # 5. Symlinked root (e.g. macOS /tmp -> /private/tmp or symlinked cache root).
    link_root = tmp_path / "link_root"
    link_root.symlink_to(root)
    assert prepared._under(f"{link_root}/ab/cab.py", str(link_root)) == os.path.join(root_real, "ab", "cab.py")
    assert prepared._under(f"{root_real}/ab/cab.py", str(link_root)) == os.path.join(root_real, "ab", "cab.py")
    assert prepared._under("/foreign/dir/ab/cab.py", str(link_root)) == os.path.join(root_real, "ab", "cab.py")

    # 6. Windows drive / UNC paths and relative paths ('.', '..') must NEVER leak os.getcwd() or drive tokens.
    cwd_dir = tmp_path / "unique_cwd_sentinel_dir" / "nested_cwd"
    cwd_dir.mkdir(parents=True)
    monkeypatch.chdir(cwd_dir)

    win_evil = prepared._under(r"C:\evil", str(root))
    assert win_evil == os.path.join(root_real, "evil")
    assert "unique_cwd_sentinel_dir" not in win_evil and "nested_cwd" not in win_evil

    win_cache = prepared._under(r"C:\builder\cache\ab\cd.py", str(root))
    assert win_cache == os.path.join(root_real, "ab", "cd.py")

    win_unc = prepared._under(r"\\server\share\ab\cd.py", str(root))
    assert win_unc == os.path.join(root_real, "ab", "cd.py")

    dot = prepared._under(".", str(root))
    assert dot == root_real
    assert "unique_cwd_sentinel_dir" not in dot and "nested_cwd" not in dot

    dotdot = prepared._under("..", str(root))
    assert dotdot == root_real
    assert "unique_cwd_sentinel_dir" not in dotdot and "nested_cwd" not in dotdot

    # 7. Root and depth-1 absolute POSIX paths (use a clean root without root/evil.py symlink).
    clean_root = tmp_path / "clean_root"
    clean_root.mkdir()
    clean_real = os.path.realpath(clean_root)
    assert prepared._under("/evil.py", str(clean_root)) == os.path.join(clean_real, "evil.py")
    assert prepared._under("/", str(clean_root)) == clean_real


# ---------------------------------------------------------------------------
# 4. Concurrent DiskTier.close() waits for shutdown completion
# ---------------------------------------------------------------------------


def test_disk_tier_concurrent_close_blocks_until_first_close_finishes(tmp_path, monkeypatch):
    """A second thread calling DiskTier.close() blocks until Thread 1 finishes waiting on _reads, closing FDs, and
    clearing arena/callbacks."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-concurrent-close",
        cache.key,
        cache._blocks,
        lambda n, x: None,
        torch.device("cpu"),
    )
    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 4.0))]
    assert tier.save(key, kv, toks)
    tier.flush()

    in_read = threading.Event()
    release_read = threading.Event()
    orig_read = tier._read

    def paused_read(k, own):
        in_read.set()
        release_read.wait(timeout=5.0)
        return orig_read(k, own)

    monkeypatch.setattr(tier, "_read", paused_read)

    t_load = threading.Thread(target=lambda: tier.load(key))
    t_close1 = threading.Thread(target=tier.close)
    close2_done = threading.Event()
    observed_after_close2 = {}

    def close2():
        tier.close()
        observed_after_close2["fds"] = list(tier.fds)
        observed_after_close2["arena"] = tier.arena
        observed_after_close2["keyfn"] = tier.keyfn
        observed_after_close2["blocksfn"] = tier.blocksfn
        observed_after_close2["check"] = tier.check
        close2_done.set()

    t_close2 = threading.Thread(target=close2)
    try:
        t_load.start()
        assert in_read.wait(timeout=5.0)

        # Thread 1 starts close(), joins writer thread, and blocks waiting for _reads == 0.
        t_close1.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if tier.closed and not tier.thread.is_alive():
                break
            time.sleep(0.01)
        assert tier.closed and not tier.thread.is_alive()
        assert tier.fds and tier.arena is not None

        # Thread 2 calls close() concurrently: it MUST block until Thread 1 finishes tearing down FDs and arena!
        t_close2.start()

        assert not close2_done.wait(timeout=0.15), (
            "second close() returned while first close() was still blocked on _reads"
        )
        assert tier.fds and tier.arena is not None

        # Release the reader; both close() calls must now finish cleanly with teardown complete.
        release_read.set()
        t_load.join(timeout=5.0)
        t_close1.join(timeout=5.0)
        t_close2.join(timeout=5.0)
    finally:
        release_read.set()
        for t in (t_load, t_close1, t_close2):
            if t.is_alive():
                t.join(timeout=5.0)

    assert not t_load.is_alive() and not t_close1.is_alive() and not t_close2.is_alive()
    assert close2_done.is_set()
    assert observed_after_close2 == {
        "fds": [],
        "arena": None,
        "keyfn": None,
        "blocksfn": None,
        "check": None,
    }


@pytest.mark.parametrize("fp32_side", ["q", "k"])
def test_metal_last_layer_mixed_q_kv_bias_dtypes_align_for_all_readout_paths(tmp_path, fp32_side):
    """Last-layer mixed FP32/FP16 bias between q_proj and k/v_proj must align dtypes across all 4 Metal readout paths."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal.mlx_metal import MLXMetalForward
    from basal.mlx_forward import MLXForward

    torch.manual_seed(3)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        attention_bias=True,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    tm = LlamaForCausalLM(cfg).eval().to(torch.float16)
    with torch.no_grad():
        ly = tm.model.layers[1].self_attn
        if fp32_side == "q":
            ly.q_proj.bias = torch.nn.Parameter(torch.full((128,), 0.25, dtype=torch.float32))
            ly.k_proj.bias = torch.nn.Parameter(torch.full((64,), 0.1, dtype=torch.float16))
            ly.v_proj.bias = torch.nn.Parameter(torch.full((64,), -0.1, dtype=torch.float16))
        else:
            ly.q_proj.bias = torch.nn.Parameter(torch.full((128,), 0.1, dtype=torch.float16))
            ly.k_proj.bias = torch.nn.Parameter(torch.full((64,), 0.25, dtype=torch.float32))
            ly.v_proj.bias = torch.nn.Parameter(torch.full((64,), -0.1, dtype=torch.float16))
    tm.save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    be_basal = MLXBackend(tmp_path, forward="basal", packed=False)
    be_metal = MLXBackend(tmp_path, forward="metal", packed=False)
    assert isinstance(be_basal.fwd, MLXForward)
    assert isinstance(be_metal.fwd, MLXMetalForward)

    ids = mx.array([[2, 3, 4, 5, 6, 7]], dtype=mx.int32)
    ro = mx.array([[5]], dtype=mx.int32)
    ref = be_basal.fwd.hidden(ids, ro, full=False)
    mx.eval(ref)

    # 1. hidden() causal
    got_causal = be_metal.fwd.hidden(ids, ro, full=False)
    # 2. hidden(past=kv)
    past = be_metal.fwd.prefix(ids[:, :3])
    got_past = be_metal.fwd.hidden(ids[:, 3:], mx.array([[2]], dtype=mx.int32), past=past, full=False)
    # 3. hidden_flat()
    T = 6
    got_flat = be_metal.fwd.hidden_flat(
        ids[0],
        mx.arange(T, dtype=mx.int32),
        mx.zeros((T,), dtype=mx.int32),
        mx.zeros((T,), dtype=mx.int32),
        mx.array([5], dtype=mx.int32),
        None,
        two_way=False,
    )
    # 4. hidden_two_way_single()
    got_2w = be_metal.fwd.hidden_two_way_single(ids[0])
    mx.eval(got_causal, got_past, got_flat, got_2w)

    for name, arr in (("causal", got_causal), ("past", got_past), ("flat", got_flat), ("two_way", got_2w)):
        assert bool(mx.all(mx.isfinite(arr)).item()), f"{fp32_side}/{name} non-finite"
    for name, arr in (("causal", got_causal), ("past", got_past), ("flat", got_flat[None, :, :])):
        diff = float(mx.max(mx.abs(arr.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff < 1e-2, f"{fp32_side}/{name} drifted from MLXForward: {diff}"
