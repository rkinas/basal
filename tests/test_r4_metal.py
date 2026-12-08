"""Regression tests for Metal / MLX kernels and forward engines on Apple Silicon."""
import re

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("needs an Apple GPU (Metal)", allow_module_level=True)

from mlx_lm.models import llama  # noqa: E402

from basal import mlx_attn_kernels as ma  # noqa: E402
from basal import mlx_kernels as mk  # noqa: E402
from basal import mlx_metal  # noqa: E402
from basal.mlx_forward import MLXForward, bits_equal  # noqa: E402
from basal.mlx_metal import MLXMetalForward  # noqa: E402


def _mlx_llama(H=8, Hkv=2, D=64, layers=2, qk_scale=1.0, dtype=mx.float32):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=H * D,
        num_hidden_layers=layers,
        intermediate_size=2 * H * D,
        num_attention_heads=H,
        rms_norm_eps=1e-5,
        vocab_size=64,
        head_dim=D,
        num_key_value_heads=Hkv,
        rope_theta=1e6,
        tie_word_embeddings=False,
    )
    mx.random.seed(0)
    m = llama.Model(args)
    if qk_scale != 1.0:
        for layer in m.model.layers:
            layer.self_attn.q_proj.weight = layer.self_attn.q_proj.weight * qk_scale
            layer.self_attn.k_proj.weight = layer.self_attn.k_proj.weight * qk_scale
    m.set_dtype(dtype)
    mx.eval(m.parameters())
    return m


# ---------------------------------------------------------------------------
# R4-MTL-01: Split-KV readout precision & overflow at n_splits >= 4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("score_scale", [1e4, 1e8, 1e18])
@pytest.mark.parametrize("T", [64, 128, 256])
def test_r4_mtl_01__readout_attn_splitk_large_finite_scores_and_ties(dtype, score_scale, T):
    """Split-KV readout_attn at T >= 64 (n_splits >= 4) preserves exact weights on large finite tied scores."""
    dt = getattr(mx, dtype)
    D, H, Hkv = 64, 4, 2
    rng = np.random.default_rng(42)
    q = np.zeros((1, H, D), dtype=np.float32)
    k = rng.normal(scale=0.01, size=(T, Hkv, D)).astype(np.float32)
    v = rng.normal(size=(T, Hkv, D)).astype(np.float32)

    # Plant 3 tied max-scoring keys in split 0 and 1 tied max-scoring key in the last split.
    # With lse_part = m_all + log(l_all), at score >= 1e8 float32 drops log(3) completely,
    # giving 1:1 weighting instead of 3:1!
    q[0, :, 0] = 1.0
    k[:, :, 0] = 0.0
    for idx in (0, 1, 2):
        k[idx, :, 0] = score_scale
        v[idx] = 2.0
    last_idx = T - 1
    k[last_idx, :, 0] = score_scale
    v[last_idx] = -2.0

    c = lambda x: mx.array(x).astype(dt)  # noqa: E731
    grp = mx.zeros((T,), dtype=mx.int32)
    seg = mx.zeros((T,), dtype=mx.int32)
    ro_idx = mx.array([T - 1], dtype=mx.int32)
    scale = D ** -0.5

    got = ma.readout_attn(c(q), c(k), c(v), ro_idx, grp, seg, scale)
    ref = mx.fast.scaled_dot_product_attention(
        c(q).transpose(1, 0, 2)[None],
        c(k).transpose(1, 0, 2)[None],
        c(v).transpose(1, 0, 2)[None],
        scale=scale,
    )[0].transpose(1, 0, 2)

    got_np = np.array(got.astype(mx.float32))
    ref_np = np.array(ref.astype(mx.float32))
    assert np.isfinite(got_np).all()
    assert np.isfinite(ref_np).all()
    # Expected value is (3 * 2.0 + 1 * (-2.0)) / 4 = 1.0 (not 0.0 from lost log(3))
    np.testing.assert_allclose(got_np, ref_np, atol=1e-5 if dtype == "float32" else 2e-2)
    np.testing.assert_allclose(got_np, 1.0, atol=1e-4 if dtype == "float32" else 2e-2)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("score_scale", [1e4, 1e8, 1e18])
@pytest.mark.parametrize("P", [64, 128, 256])
def test_r4_mtl_01__past_kv_readout_attn_splitk_large_finite_scores_and_ties(dtype, score_scale, P):
    """Split-KV past_kv_readout_attn at P >= 64 (n_splits >= 4) preserves exact weights on large tied scores."""
    dt = getattr(mx, dtype)
    D, H, Hkv, S = 64, 4, 2, 2
    rng = np.random.default_rng(7)
    q = np.zeros((1, H, D), dtype=np.float32)
    pk = rng.normal(scale=0.01, size=(1, Hkv, P, D)).astype(np.float32)
    pv = rng.normal(size=(1, Hkv, P, D)).astype(np.float32)
    kc = rng.normal(scale=0.01, size=(1, S, Hkv, D)).astype(np.float32)
    vc = rng.normal(size=(1, S, Hkv, D)).astype(np.float32)

    q[0, :, 0] = 1.0
    pk[:, :, :, 0] = 0.0
    kc[:, :, :, 0] = 0.0
    for idx in (0, 1, 2):
        pk[0, :, idx, 0] = score_scale
        pv[0, :, idx, :] = 2.0
    kc[0, S - 1, :, 0] = score_scale
    vc[0, S - 1, :, :] = -2.0

    K = np.concatenate([pk, kc.transpose(0, 2, 1, 3)], axis=2)
    V = np.concatenate([pv, vc.transpose(0, 2, 1, 3)], axis=2)
    c = lambda x: mx.array(x).astype(dt)  # noqa: E731
    scale = D ** -0.5

    got = ma.past_kv_readout_attn(c(q), c(kc), c(vc), c(pk), c(pv), mx.array([S - 1], dtype=mx.int32), scale)
    ref = mx.fast.scaled_dot_product_attention(c(q[:, :, None, :]), c(K), c(V), scale=scale)[:, :, 0, :]

    got_np = np.array(got.astype(mx.float32))
    ref_np = np.array(ref.astype(mx.float32))
    assert np.isfinite(got_np).all()
    assert np.isfinite(ref_np).all()
    np.testing.assert_allclose(got_np, ref_np, atol=1e-5 if dtype == "float32" else 2e-2)
    np.testing.assert_allclose(got_np, 1.0, atol=1e-4 if dtype == "float32" else 2e-2)


# ---------------------------------------------------------------------------
# R4-MTL-02: Input validation & Metal shader bounds
# ---------------------------------------------------------------------------


def test_r4_mtl_02__metal_hidden_validates_ro_shape_and_rejects_pos_mask_with_past(monkeypatch):
    """MLXMetalForward.hidden validates ro.shape == (B, 1) before launching layers and rejects pos/mask with past."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    fwd = MLXMetalForward.build(m)
    past = fwd.prefix(mx.array([[1, 2, 3, 4]]))
    ids = mx.array([[5, 6, 7, 8], [9, 10, 11, 12]])

    # Must refuse mismatched ro batch before executing any layer.
    def fail_if_called(*a, **kw):
        raise AssertionError("layer ran before ro validation")

    monkeypatch.setattr(fwd.layers[0], "proj_qkv", fail_if_called)
    with pytest.raises((ValueError, NotImplementedError)):
        fwd.hidden(ids, mx.array([[3], [3], [3]]))
    with pytest.raises((ValueError, NotImplementedError)):
        fwd.hidden(ids, mx.array([[3]]))

    # Must refuse explicit pos or mask even when past is provided.
    with pytest.raises(NotImplementedError):
        fwd.hidden(ids, mx.array([[3], [3]]), past=past, pos=mx.arange(4, 8)[None])
    with pytest.raises(NotImplementedError):
        fwd.hidden(ids, mx.array([[3], [3]]), past=past, mask=mx.ones((2, 1, 4, 8), dtype=mx.bool_))


def test_r4_mtl_02__attn_kernels_reject_mismatched_dtypes():
    """All attention kernel wrappers raise ValueError on mismatched q/k/v/past dtypes instead of JIT compile errors."""
    H, Hkv, D, T, B, S, P = 4, 2, 64, 16, 2, 4, 8
    grp, seg = mx.zeros((T,), dtype=mx.int32), mx.zeros((T,), dtype=mx.int32)
    bb = ma.compute_block_bounds([0] * T, [0] * T)

    with pytest.raises(ValueError):
        ma.flat_soam_attn(
            mx.zeros((T, H, D), dtype=mx.bfloat16),
            mx.zeros((T, Hkv, D), dtype=mx.float32),
            mx.zeros((T, Hkv, D), dtype=mx.float32),
            grp, seg, bb, D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.readout_attn(
            mx.zeros((1, H, D), dtype=mx.bfloat16),
            mx.zeros((T, Hkv, D), dtype=mx.float32),
            mx.zeros((T, Hkv, D), dtype=mx.float32),
            mx.array([T - 1], dtype=mx.int32), grp, seg, D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.suffix_soam_attn(
            mx.zeros((4, H, D), dtype=mx.bfloat16),
            mx.zeros((T, Hkv, D), dtype=mx.float32),
            mx.zeros((T, Hkv, D), dtype=mx.float32),
            mx.full((4,), 12, dtype=mx.int32), 12, D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.past_kv_attn(
            mx.zeros((B, S, H, D), dtype=mx.bfloat16),
            mx.zeros((B, S, Hkv, D), dtype=mx.bfloat16),
            mx.zeros((B, S, Hkv, D), dtype=mx.bfloat16),
            mx.zeros((1, Hkv, P, D), dtype=mx.float32),
            mx.zeros((1, Hkv, P, D), dtype=mx.float32),
            D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.past_kv_readout_attn(
            mx.zeros((B, H, D), dtype=mx.bfloat16),
            mx.zeros((B, S, Hkv, D), dtype=mx.bfloat16),
            mx.zeros((B, S, Hkv, D), dtype=mx.bfloat16),
            mx.zeros((1, Hkv, P, D), dtype=mx.float32),
            mx.zeros((1, Hkv, P, D), dtype=mx.float32),
            mx.array([S - 1, S - 1], dtype=mx.int32),
            D ** -0.5,
        )


def test_r4_mtl_02__attn_kernels_validate_lengths_and_metadata():
    """Attention wrappers validate length bounds and metadata buffer sizes before launching Metal."""
    H, Hkv, D = 4, 2, 64
    dt = mx.float32

    # suffix_soam_attn: k_all.shape[0] < p_len + S, or sfx_bstart too short
    with pytest.raises(ValueError):
        ma.suffix_soam_attn(
            mx.zeros((4, H, D), dtype=dt),
            mx.zeros((10, Hkv, D), dtype=dt),
            mx.zeros((10, Hkv, D), dtype=dt),
            mx.full((4,), 8, dtype=mx.int32),
            8,  # 8 + 4 = 12 > 10
            D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.suffix_soam_attn(
            mx.zeros((4, H, D), dtype=dt),
            mx.zeros((12, Hkv, D), dtype=dt),
            mx.zeros((12, Hkv, D), dtype=dt),
            mx.full((2,), 8, dtype=mx.int32),  # too short for S=4
            8,
            D ** -0.5,
        )

    # past_kv_readout_attn: batch mismatch between q_ro, k_cur, ro_pos
    with pytest.raises(ValueError):
        ma.past_kv_readout_attn(
            mx.zeros((2, H, D), dtype=dt),
            mx.zeros((3, 4, Hkv, D), dtype=dt),
            mx.zeros((3, 4, Hkv, D), dtype=dt),
            mx.zeros((1, Hkv, 8, D), dtype=dt),
            mx.zeros((1, Hkv, 8, D), dtype=dt),
            mx.array([3, 3], dtype=mx.int32),
            D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.past_kv_readout_attn(
            mx.zeros((2, H, D), dtype=dt),
            mx.zeros((2, 4, Hkv, D), dtype=dt),
            mx.zeros((2, 4, Hkv, D), dtype=dt),
            mx.zeros((1, Hkv, 8, D), dtype=dt),
            mx.zeros((1, Hkv, 8, D), dtype=dt),
            mx.array([3], dtype=mx.int32),  # only 1 for B=2
            D ** -0.5,
        )

    # readout_attn: ro_idx length mismatch or short grp/seg
    with pytest.raises(ValueError):
        ma.readout_attn(
            mx.zeros((2, H, D), dtype=dt),
            mx.zeros((16, Hkv, D), dtype=dt),
            mx.zeros((16, Hkv, D), dtype=dt),
            mx.array([15], dtype=mx.int32),
            mx.zeros((16,), dtype=mx.int32),
            mx.zeros((16,), dtype=mx.int32),
            D ** -0.5,
        )
    with pytest.raises(ValueError):
        ma.readout_attn(
            mx.zeros((1, H, D), dtype=dt),
            mx.zeros((16, Hkv, D), dtype=dt),
            mx.zeros((16, Hkv, D), dtype=dt),
            mx.array([15], dtype=mx.int32),
            mx.zeros((8,), dtype=mx.int32),
            mx.zeros((16,), dtype=mx.int32),
            D ** -0.5,
        )


def test_r4_mtl_02__readout_and_suffix_shaders_guard_oob_indices():
    """Shaders guard out-of-range readout indices and clamp suffix_soam_attn b_start to p_len."""
    H, Hkv, D = 4, 2, 64
    mx.random.seed(11)

    # readout_attn with negative and >= T ro_idx returns finite zeros without OOB read
    T = 16
    q = mx.random.normal((2, H, D))
    k = mx.random.normal((T, Hkv, D))
    v = mx.random.normal((T, Hkv, D))
    grp = mx.zeros((T,), dtype=mx.int32)
    seg = mx.zeros((T,), dtype=mx.int32)
    out = ma.readout_attn(q, k, v, mx.array([-1, T + 5], dtype=mx.int32), grp, seg, D ** -0.5)
    np.testing.assert_array_equal(np.array(out), np.zeros((2, H, D), dtype=np.float32))

    # past_kv_readout_attn with negative and >= S ro_pos returns finite zeros without OOB read
    B, S, P = 2, 4, 8
    q_ro = mx.random.normal((B, H, D))
    k_cur = mx.random.normal((B, S, Hkv, D))
    v_cur = mx.random.normal((B, S, Hkv, D))
    pk = mx.random.normal((1, Hkv, P, D))
    pv = mx.random.normal((1, Hkv, P, D))
    out_pk = ma.past_kv_readout_attn(q_ro, k_cur, v_cur, pk, pv, mx.array([-1, S + 2], dtype=mx.int32), D ** -0.5)
    np.testing.assert_array_equal(np.array(out_pk), np.zeros((B, H, D), dtype=np.float32))

    # suffix_soam_attn with sfx_bstart < p_len must clamp to p_len and NOT double-attend prefix tokens
    P, S = 8, 4
    T_all = P + S
    q_sfx = mx.random.normal((S, H, D))
    k_all = mx.random.normal((T_all, Hkv, D))
    v_all = mx.random.normal((T_all, Hkv, D))
    ref = ma.suffix_soam_attn(q_sfx, k_all, v_all, mx.full((S,), P, dtype=mx.int32), P, D ** -0.5)
    got = ma.suffix_soam_attn(q_sfx, k_all, v_all, mx.array([0, 2, -3, P - 1], dtype=mx.int32), P, D ** -0.5)
    np.testing.assert_allclose(np.array(got), np.array(ref), atol=1e-5)


def test_r4_mtl_02__layer_kernels_validate_shapes():
    """add_rmsnorm, swiglu, and swiglu_sep reject bad shapes cleanly with ValueError (no ZeroDivisionError)."""
    with pytest.raises(ValueError):
        mk.add_rmsnorm(mx.zeros((2, 64)), mx.zeros((3, 64)), mx.ones((64,)), 1e-5)
    with pytest.raises(ValueError):
        mk.add_rmsnorm(mx.zeros((2, 64)), mx.zeros((2, 64)), mx.ones((32,)), 1e-5)
    with pytest.raises(ValueError):
        mk.add_rmsnorm(mx.zeros((2, 64)), mx.zeros((2, 64)), mx.ones((64,)), 1e-5, bias=mx.zeros((32,)))

    # gu.shape[-1] == 1 previously raised ZeroDivisionError
    with pytest.raises(ValueError):
        mk.swiglu(mx.zeros((2, 1)))
    with pytest.raises(ValueError):
        mk.swiglu(mx.zeros((2, 3)))
    with pytest.raises(ValueError):
        mk.swiglu(mx.zeros((2, 16)), bias=mx.zeros((8,)))

    with pytest.raises(ValueError):
        mk.swiglu_sep(mx.zeros((2, 16)), mx.zeros((2, 32)))
    with pytest.raises(ValueError):
        mk.swiglu_sep(mx.zeros((2, 16)), mx.zeros((2, 16)), g_bias=mx.zeros((8,)))
    with pytest.raises(ValueError):
        mk.swiglu_sep(mx.zeros((2, 16)), mx.zeros((2, 16)), u_bias=mx.zeros((8,)))


# ---------------------------------------------------------------------------
# R4-MTL-03: Mixed-dtype RMSNorm, BF16 unfused SDPA, MLXForward edge cases
# ---------------------------------------------------------------------------


def test_r4_mtl_03__metal_mixed_dtype_rmsnorm_keeps_layer0_consistent():
    """bf16 embeddings + fp32 norm weights promote all layers and readout to fp32, matching mlx-lm and MLXForward."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.bfloat16)
    for layer in m.model.layers:
        layer.input_layernorm.weight = layer.input_layernorm.weight.astype(mx.float32)
        layer.post_attention_layernorm.weight = layer.post_attention_layernorm.weight.astype(mx.float32)
    m.model.norm.weight = m.model.norm.weight.astype(mx.float32)
    mx.eval(m.parameters())

    prefix_ids = mx.array([[1, 2, 3, 4, 5, 6]])
    sfx_ids = mx.array([[7, 8, 9, 10]])
    full_ids = mx.concatenate([prefix_ids, sfx_ids], axis=1)

    # Reference: mlx-lm and MLXForward both promote mixed bf16 + fp32 norm weights to float32 across all layers.
    ref_lm = m.model(full_ids)[:, -1:, :]
    ref_fwd = MLXForward(m, merge=False)
    ref_kv = ref_fwd.prefix(prefix_ids)
    ref_out = ref_fwd.hidden(sfx_ids, mx.array([[3]]), past=ref_kv)
    mx.eval(ref_lm, ref_kv, ref_out)
    assert ref_lm.dtype == mx.float32
    assert ref_kv[0][0].dtype == mx.float32
    assert ref_kv[1][0].dtype == mx.float32
    assert ref_out.dtype == mx.float32

    fwd = MLXMetalForward.build(m)
    kv = fwd.prefix(prefix_ids)
    mx.eval(kv)
    assert kv[0][0].dtype == mx.float32, f"Layer 0 KV dtype {kv[0][0].dtype} != float32"
    assert kv[1][0].dtype == mx.float32, f"Layer 1 KV dtype {kv[1][0].dtype} != float32"

    # Continuing from cached prefix must promote consistently and closely agree with MLXForward / mlx-lm.
    out = fwd.hidden(sfx_ids, mx.array([[3]]), past=kv)
    mx.eval(out)
    assert out.dtype == mx.float32
    assert mx.all(mx.isfinite(out)).item()
    np.testing.assert_allclose(np.array(kv[0][0]), np.array(ref_kv[0][0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(kv[1][0]), np.array(ref_kv[1][0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(out), np.array(ref_out), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(out), np.array(ref_lm), rtol=1e-4, atol=1e-4)


def test_r4_mtl_03__mlx_forward_merge_uses_promoted_dtype(monkeypatch):
    """MLXForward._merge self-checks projections using the promoted activation dtype, not raw norm weight dtype."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    for layer in m.model.layers:
        layer.input_layernorm.weight = layer.input_layernorm.weight.astype(mx.bfloat16)
        layer.post_attention_layernorm.weight = layer.post_attention_layernorm.weight.astype(mx.bfloat16)
    mx.eval(m.parameters())

    seen_dtypes = []
    orig_check = MLXForward._check

    def spy_check(self, mods, cat, cuts, dim, dtype):
        seen_dtypes.append(dtype)
        return orig_check(self, mods, cat, cuts, dim, dtype)

    monkeypatch.setattr(MLXForward, "_check", spy_check)
    fwd = MLXForward(m, merge=True)
    assert fwd is not None
    assert seen_dtypes and all(dt == mx.float32 for dt in seen_dtypes), seen_dtypes


def test_r4_mtl_03__metal_prefix_and_batched_causal_avoid_unfused_bf16_sdpa(monkeypatch):
    """5..8-token bf16 high-GQA calls in prefix(ids, past) and _hidden_batched_causal avoid unfused bf16 SDPA."""
    m = _mlx_llama(H=16, Hkv=2, D=128, layers=2, qk_scale=4.0, dtype=mx.bfloat16)
    fwd = MLXMetalForward.build(m)

    unfused_calls = []
    orig_sdpa = mlx_metal.scaled_dot_product_attention

    def sdpa_spy(q, k, v, *a, **kw):
        if q.dtype == mx.bfloat16 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] > 32 * k.shape[1]:
            unfused_calls.append(tuple(q.shape))
        return orig_sdpa(q, k, v, *a, **kw)

    monkeypatch.setattr(mlx_metal, "scaled_dot_product_attention", sdpa_spy)

    # 1. prefix(ids, past) with 6 new tokens over a 128-token past
    past = fwd.prefix(mx.random.randint(0, 64, (1, 128), key=mx.random.key(1)))
    unfused_calls.clear()
    kv2 = fwd.prefix(mx.random.randint(0, 64, (1, 6), key=mx.random.key(2)), past=past)
    mx.eval(kv2)
    assert unfused_calls == [], f"prefix(ids, past) hit unfused bf16 SDPA: {unfused_calls}"

    # 2. _hidden_batched_causal with B=2, S=6 and B=1, S=6
    for B in (1, 2):
        unfused_calls.clear()
        ids = mx.random.randint(0, 64, (B, 6), key=mx.random.key(3 + B))
        out = fwd.hidden(ids, mx.full((B, 1), 5, dtype=mx.int32))
        mx.eval(out)
        assert unfused_calls == [], f"_hidden_batched_causal B={B} hit unfused bf16 SDPA: {unfused_calls}"


def test_r4_mtl_03__metal_hidden_past_kv_checks_zerocopy_per_layer(monkeypatch):
    """_hidden_past_kv computes use_zerocopy per layer, not only from layers[0]."""
    m = _mlx_llama(H=16, Hkv=2, D=128, layers=3, dtype=mx.bfloat16)
    fwd = MLXMetalForward.build(m)
    # Simulate a heterogeneous model where layer 0 is GQA-4 (H=8, Hkv=2 -> S*H <= 32*Hkv at S=6)
    # while layer 1 is GQA-8 (H=16, Hkv=2 -> S*H > 32*Hkv at S=6).
    fwd.layers[0].H = 8
    fwd.layers[0].Hkv = 2

    # Spy on ma.past_kv_attn and SDPA; mock layer 0's qkv/o_proj only by checking routing on layer 1.
    # Instead, build a real heterogeneous 3-layer model where layer 0 has H=8,Hkv=2,D=128 and layers 1,2 have H=16,Hkv=2,D=128!
    m_het = _mlx_llama(H=16, Hkv=2, D=128, layers=3, dtype=mx.bfloat16)
    a0 = m_het.model.layers[0].self_attn
    a0.n_heads = 8
    a0.n_kv_heads = 2
    a0.q_proj = nn.Linear(16 * 128, 8 * 128, bias=False)
    a0.o_proj = nn.Linear(8 * 128, 16 * 128, bias=False)
    m_het.set_dtype(mx.bfloat16)
    mx.eval(m_het.parameters())

    fwd_het = MLXMetalForward.build(m_het)
    assert fwd_het is not None
    assert fwd_het.layers[0].H == 8 and fwd_het.layers[1].H == 16

    B, S, P = 16, 6, 32  # T = 96 > 64; layer 0: 6*8=48 <= 64 (not unfused); layer 1: 6*16=96 > 64 (unfused!)
    past = fwd_het.prefix(mx.random.randint(0, 64, (1, P), key=mx.random.key(1)))
    ids = mx.random.randint(0, 64, (B, S), key=mx.random.key(2))

    unfused = []
    zc_layers = []
    orig_sdpa = mlx_metal.scaled_dot_product_attention
    orig_pk = ma.past_kv_attn

    def sdpa_spy(q, k, v, *a, **kw):
        if q.dtype == mx.bfloat16 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] > 32 * k.shape[1]:
            unfused.append(tuple(q.shape))
        return orig_sdpa(q, k, v, *a, **kw)

    def pk_spy(q, *a, **kw):
        zc_layers.append(q.shape[2])
        return orig_pk(q, *a, **kw)

    monkeypatch.setattr(mlx_metal, "scaled_dot_product_attention", sdpa_spy)
    monkeypatch.setattr(ma, "past_kv_attn", pk_spy)
    mx.eval(fwd_het.hidden(ids, mx.full((B, 1), S - 1, dtype=mx.int32), past=past))
    assert unfused == [], f"layer 1 hit unfused bf16 SDPA: {unfused}"
    assert 16 in zc_layers


def test_r4_mtl_03__mlx_forward_gemma_all_shared_own_returns_none(tmp_path):
    """MLXForward.build returns None instead of ValueError when no Gemma 4 layer has has_kv=True."""
    from basal.engine import mlx_config_overrides
    from mlx_lm.utils import load_model
    from tests.test_mlx import tiny_gemma4
    import json

    tiny_gemma4(tmp_path)
    model, _ = load_model(tmp_path, model_config=mlx_config_overrides(json.loads((tmp_path / "config.json").read_text())))
    lm = getattr(model, "language_model", model)
    for layer in lm.model.layers:
        layer.self_attn.has_kv = False
    assert MLXForward.build(lm) is None


def test_r4_mtl_03__mlx_forward_negative_ro_matches_full():
    """MLXForward.hidden with negative ro indices matches full=True bit-for-bit (with and without past)."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    fwd = MLXForward(m, merge=False)
    ids = mx.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
    ro = mx.array([[-1], [-2]])

    want = fwd.hidden(ids, ro, full=True)
    got = fwd.hidden(ids, ro, full=False)
    assert bits_equal(got, want)

    past = fwd.prefix(mx.array([[13, 14, 15, 16]]))
    want_p = fwd.hidden(ids, ro, past=past, full=True)
    got_p = fwd.hidden(ids, ro, past=past, full=False)
    assert bits_equal(got_p, want_p)


@pytest.mark.parametrize("mask_shape", [(1, 1, 8, 8), (8, 8), (1, 8, 8)])
def test_r4_mtl_03__mlx_forward_broadcast_mask_matches_full(mask_shape):
    """MLXForward.hidden with broadcast mask (batch 1, 2D, or 3D) when B > 1 matches full=True."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    fwd = MLXForward(m, merge=False)
    B, L = 2, 8
    ids = mx.random.randint(0, 64, (B, L), key=mx.random.key(5))
    ro = mx.array([[3], [7]])
    mask = mx.tril(mx.ones((L, L), dtype=mx.bool_)).reshape(mask_shape)

    want = fwd.hidden(ids, ro, mask=mask, full=True)
    got = fwd.hidden(ids, ro, mask=mask, full=False)
    assert bits_equal(got, want)


def test_r4_mtl_03__mlx_forward_custom_pos_without_mask_uses_buffer_index():
    """MLXForward.hidden with pos != arange(L) and mask=None keeps causal buffer-index masking on the last layer."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    fwd = MLXForward(m, merge=False)
    B, L = 2, 8
    ids = mx.random.randint(0, 64, (B, L), key=mx.random.key(6))
    ro = mx.array([[3], [5]])
    pos = mx.broadcast_to(mx.arange(100, 100 + L, dtype=mx.int32)[None, :], (B, L))

    want = fwd.hidden(ids, ro, pos=pos, mask=None, full=True)
    got = fwd.hidden(ids, ro, pos=pos, mask=None, full=False)
    assert bits_equal(got, want)


# ---------------------------------------------------------------------------
# R4-MTL-04: RoPE 64-bit widening, PositionRoPE unwrap, empty bounds, prefix validation
# ---------------------------------------------------------------------------


def test_r4_mtl_04__rope_shaders_widen_before_multiply():
    """RoPE Metal shaders widen head/token index to ulong before multiplying by T_len/R_len/H/HKV."""
    for name in ("_QKV_ROPE_SRC", "_KV_ROPE_SRC", "_Q_ROPE_SRC"):
        src = getattr(mk, name)
        # Must NOT have `ulong(BHD ? (` which multiplies uint * uint before casting to ulong.
        assert not re.search(r"ulong\s*\(\s*BHD\s*\?", src), f"{name} narrows multiply before ulong cast"
        assert "ulong(" in src


def test_r4_mtl_04__build_unwraps_position_rope():
    """Both MLXMetalForward.build and MLXForward.build accept models whose RoPE is wrapped in PositionRoPE."""

    class PositionRoPE(nn.Module):
        def __init__(self, rope):
            super().__init__()
            self.rope = rope

        def __call__(self, x, offset=0):
            if getattr(offset, "ndim", 0) != 2:
                return self.rope(x, offset=offset)
            B, H, L, D = x.shape
            y = self.rope(x.transpose(0, 2, 1, 3).reshape(B * L, H, 1, D), offset=offset.reshape(-1))
            return y.reshape(B, L, H, D).transpose(0, 2, 1, 3)

    m1 = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    m2 = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    ro = mx.array([[5]])
    ref = m1.model(ids)[:, -1]

    for m in (m1, m2):
        for layer in m.model.layers:
            layer.self_attn.rope = PositionRoPE(layer.self_attn.rope)

    fwd_metal = MLXMetalForward.build(m1)
    assert fwd_metal is not None
    got_metal = fwd_metal.hidden(ids, ro)[:, 0]
    np.testing.assert_allclose(np.array(got_metal), np.array(ref), atol=1e-4)

    fwd_basal = MLXForward.build(m2, merge=False)
    assert fwd_basal is not None
    got_basal = fwd_basal.hidden(ids, ro)[:, 0]
    np.testing.assert_allclose(np.array(got_basal), np.array(ref), atol=1e-5)


def test_r4_mtl_04__compute_block_bounds_empty_returns_2d():
    """compute_block_bounds([], []) returns shape (0, 2) int32."""
    bb = ma.compute_block_bounds([], [])
    assert bb.shape == (0, 2)
    assert bb.dtype == mx.int32


def test_r4_mtl_04__metal_prefix_validates_ids_shape():
    """MLXMetalForward.prefix rejects non-[1, P] or empty ids with ValueError."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    fwd = MLXMetalForward.build(m)
    with pytest.raises(ValueError):
        fwd.prefix(mx.array([[1, 2, 3], [4, 5, 6]]))
    with pytest.raises(ValueError):
        fwd.prefix(mx.array([1, 2, 3]))
    with pytest.raises(ValueError):
        fwd.prefix(mx.zeros((1, 0), dtype=mx.int32))
