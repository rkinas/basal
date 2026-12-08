"""Checks of rejected Metal / MLX findings: each test pins the reason a finding was rejected (not a bug, by design,
cannot reproduce, unreachable from serving), or showed where it did not hold and now pins the fix. Tiny random
checkpoints, MLX on an Apple GPU; every test skips without MLX."""
import json
import random
from math import prod

import numpy as np
import pytest
import torch

from tests.test_mlx_metal import _hf_two_way_probs, _ref_probs, _stub, _tiny_llama


def _mlx():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs MLX with Metal (Apple silicon)")
    return mx


def _context(path, n):
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    (path / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": n}), encoding="utf-8")


def _group(rnd, prefix, sfx, n, lids=(10, 11, 12)):
    pre = [rnd.randrange(3, 64) for _ in range(prefix)]
    return [pre + [rnd.randrange(3, 64) for _ in range(sfx)] for _ in range(n)], [list(lids)] * n


def _worst(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


# ---------------------------------------------------------------------------------------------------------- adapters

def test_rej_mk_l35__an_adapter_with_an_unused_alpha_merges_as_the_pinned_mlx_lm_loads_it(tmp_path):
    """Rejected as "cannot reproduce": basal reads lora_parameters.scale alone, as the mlx-lm it pins loads an adapter
    (mlx-lm 0.15 and later). An adapter_config.json that also carries the alpha that mlx-lm 0.15-0.21 kept writing
    (16, with rank 2 and scale 10) merges to the weights mlx-lm's own load_adapters + fuse gives, which are far from the
    old scale * alpha / rank rule's."""
    mx = _mlx()
    from basal import adapter as adapter_module
    from tests.test_adapter import DOWN, Q, _mlx_fused, _module, deltas, write_adapter
    from tests.test_mlx import mlx_stub, tiny_llama

    tiny_llama(tmp_path / "model")
    ad_dir = write_adapter(tmp_path / "ad", "mlx", deltas(), scale=10.0)
    cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["lora_parameters"]["alpha"] = 16
    (ad_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    be = mlx_stub(tmp_path / "model")
    w0 = {key: np.array(_module(be.model, key).weight.astype(mx.float32)) for key in (Q, DOWN)}
    ad = adapter_module.read(ad_dir)
    assert ad.scale == 10.0
    adapter_module.merge_mlx(be.model, ad)
    ref = _mlx_fused(tmp_path / "model", ad_dir)
    for key in (Q, DOWN):
        mine = np.array(_module(be.model, key).weight.astype(mx.float32))
        theirs = np.array(_module(ref, key).weight.astype(mx.float32))
        np.testing.assert_allclose(mine, theirs, rtol=1e-5, atol=1e-6)
        old_rule = w0[key] + adapter_module.delta(ad, key).numpy() * (16 / 2)  # scale * alpha / rank
        assert np.abs(old_rule - theirs).max() > 100 * np.abs(mine - theirs).max() + 1e-3


# ------------------------------------------------------------------------------------------------- kernel launches

def test_rej_mtl_06__mlx_runs_exactly_the_grids_threads_when_the_threadgroup_does_not_divide_it():
    """Rejected ("head guards: not a bug"): the RoPE kernels have no upper bound check on the head index because MLX
    dispatches exactly the grid's threads, not whole threadgroups. Counted with an atomic: every launch runs
    prod(grid) threads, also when a threadgroup dimension does not divide the grid (as kv_rope's 2 * Hkv = 10 heads in
    threadgroups of 8)."""
    mx = _mlx()
    count = mx.fast.metal_kernel(
        name="rej_count_threads", input_names=["inp"], output_names=["out"],
        source="if (inp[0] == 0.0f) { atomic_fetch_add_explicit(&out[0], 1, memory_order_relaxed); }",
        atomic_outputs=True)
    for grid, tg in (((5, 3, 1), (4, 2, 1)), ((32, 10, 7), (32, 8, 1)), ((32, 12, 3), (32, 8, 1)),
                     ((64, 6, 5), (64, 4, 1))):
        (out,) = count(inputs=[mx.zeros((1,), mx.float32)], grid=grid, threadgroup=tg, output_shapes=[(1,)],
                       output_dtypes=[mx.int32], init_value=0)
        assert int(out[0]) == prod(grid), (grid, tg, int(out[0]))


@pytest.mark.parametrize("H, Hkv", [(12, 5), (10, 5), (6, 3)])
def test_rej_mtl_06__rope_kernels_with_head_counts_off_the_threadgroup_size_rotate_every_head(H, Hkv):
    """kv_rope / q_rope with head counts that leave the last threadgroup partly outside the grid (threadgroups of 8
    heads at head size 64) rotate every key and query head and copy every value head as a float64 reference does."""
    mx = _mlx()
    from basal import mlx_kernels as mk

    D, T, half = 64, 7, 32
    rng = np.random.default_rng(H)
    inv = (1.0 / (10000.0 ** (np.arange(0, D, 2) / D))).astype(np.float32)
    pos = np.arange(3, 3 + T)
    ang = pos[:, None, None] * inv[None, None, :]
    c, s = np.cos(ang), np.sin(ang)

    def rot(x):  # x [T, heads, D], non-traditional (rotate halves)
        x0, x1 = x[..., :half], x[..., half:]
        return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)

    kv = rng.normal(size=(T, 2 * Hkv * D)).astype(np.float32)
    k, v = mk.kv_rope(mx.array(kv), mx.array(pos), mx.array(inv), Hkv, D)
    ref = kv.astype(np.float64).reshape(T, 2 * Hkv, D)
    np.testing.assert_allclose(np.array(k), rot(ref[:, :Hkv]), atol=1e-5)
    np.testing.assert_allclose(np.array(v), ref[:, Hkv:], atol=0)
    q_in = rng.normal(size=(T, H * D)).astype(np.float32)
    (q,) = [mk.q_rope(mx.array(q_in), mx.array(pos), mx.array(inv), H, D)]
    np.testing.assert_allclose(np.array(q), rot(q_in.astype(np.float64).reshape(T, H, D)), atol=1e-5)


def test_rej_sf_h_12_3__no_metal_forward_runs_more_rows_than_the_token_budget_or_its_longest_prompt(tmp_path,
                                                                                                    monkeypatch):
    """Rejected ("add_rmsnorm: not reachable"): add_rmsnorm launches rows x 256 threads, which MLX binds as a 32-bit
    int, so it would fail (loudly) from 8,388,608 rows of one forward. Serving never builds such a forward: every
    Metal forward runs at most max(TOKEN_BUDGET, the longest prompt) rows, and the server refuses a prompt over the
    model's context. Here a group of 400 questions (12,000 suffix tokens), 300 unrelated prompts and one prompt of
    3,000 tokens in one request: no add_rmsnorm call sees more rows than that bound."""
    _mlx()
    from basal import mlx_kernels as mk

    _tiny_llama(tmp_path, H=2, Hkv=1, D=64, bias=True)
    _context(tmp_path, 4096)
    be = _stub(tmp_path, forward="metal")
    assert be._metal
    rows = []
    add = mk.add_rmsnorm
    monkeypatch.setattr(mk, "add_rmsnorm", lambda h, *a, **k: (rows.append(h.size // h.shape[-1]), add(h, *a, **k))[1])
    rnd = random.Random(0)
    many = _group(rnd, 300, 30, 400, lids=(10, 11))
    singles = [([[rnd.randrange(3, 64) for _ in range(40)]], [[10, 11]]) for _ in range(300)]
    long_one = ([[rnd.randrange(3, 64) for _ in range(3000)]], [[10, 11]])
    out = be.run_shared([many, *singles, long_one])
    assert len(out) == 302 and len(out[0]) == 400
    assert rows and max(rows) <= max(be.TOKEN_BUDGET, 3000), max(rows)


# ------------------------------------------------------------------------------------------------ attention kernels

def _readout_case(rng, key, dtype):
    """past_kv_readout_attn inputs: 1 readout query (2 heads, head size 64) over 8 past keys and 1 current key; with
    key set, that past key's score q.k overflows float32 to -inf (q 1e20 and k -1e20 in one dimension)."""
    D, H, P = 64, 2, 8
    q = rng.normal(size=(1, H, D)).astype(np.float32)
    pk, pv = (rng.normal(size=(1, 1, P, D)).astype(np.float32) for _ in range(2))
    kc, vc = (rng.normal(size=(1, 1, 1, D)).astype(np.float32) for _ in range(2))
    if key is not None:
        q[0, :, 0] = 1e20
        pk[0, 0, key] = 0.0
        pk[0, 0, key, 0] = -1e20
    K = np.concatenate([pk[0], kc[0].transpose(1, 0, 2)], axis=1)[None]
    V = np.concatenate([pv[0], vc[0].transpose(1, 0, 2)], axis=1)[None]
    return q, pk, pv, kc, vc, K, V


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("scale", [1.0, 1e4, 1e18])
def test_rej_sf_m_02_1__metal_readout_attention_follows_mlx_attention_on_large_finite_scores(dtype, scale):
    """Rejected ("-INFINITY guards: not a bug"), the part that holds: masked keys are skipped, never scored -inf, and
    any finite score, however large, gives what MLX's own attention gives."""
    mx = _mlx()
    from basal import mlx_attn_kernels as ma

    dt = getattr(mx, dtype)
    q, pk, pv, kc, vc, K, V = _readout_case(np.random.default_rng(0), None, dtype)
    q = q * scale
    c = lambda x: mx.array(x).astype(dt)  # noqa: E731
    got = ma.past_kv_readout_attn(c(q), c(kc), c(vc), c(pk), c(pv), mx.array([0], mx.int32), 64 ** -0.5)
    ref = mx.fast.scaled_dot_product_attention(c(q[:, :, None, :]), c(K), c(V), scale=64 ** -0.5)[:, :, 0, :]
    got, ref = np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32))
    assert not np.isnan(got).any() and not np.isnan(ref).any()
    np.testing.assert_allclose(got, ref, atol=1e-5 if dtype == "float32" else 2e-2)


@pytest.mark.parametrize("key", [0, 3])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_rej_sf_m_02_1__a_score_that_overflows_to_minus_infinity_gets_zero_weight_as_in_mlx_attention(dtype, key):
    """The rejection said an infinite q.k is NaN in MLX's own attention too. It is not, for -inf: MLX gives the key zero
    weight and answers from the others. The Metal kernel's online softmax started each simdgroup at m = -inf, so a
    first key scored -inf computed exp(-inf - (-inf)) = NaN, and the answer was NaN; it must answer as MLX does. (A
    score beyond float32 needs |q.k| > 3.4e38: activations no realistic checkpoint produces.)"""
    mx = _mlx()
    from basal import mlx_attn_kernels as ma

    dt = getattr(mx, dtype)
    q, pk, pv, kc, vc, K, V = _readout_case(np.random.default_rng(0), key, dtype)
    c = lambda x: mx.array(x).astype(dt)  # noqa: E731
    ref = mx.fast.scaled_dot_product_attention(c(q[:, :, None, :]), c(K), c(V), scale=64 ** -0.5)[:, :, 0, :]
    ref = np.array(ref.astype(mx.float32))
    assert not np.isnan(ref).any()  # MLX: the overflowing key gets zero weight
    got = ma.past_kv_readout_attn(c(q), c(kc), c(vc), c(pk), c(pv), mx.array([0], mx.int32), 64 ** -0.5)
    got = np.array(got.astype(mx.float32))
    assert not np.isnan(got).any(), "the Metal readout kernel answered NaN"
    np.testing.assert_allclose(got, ref, atol=1e-5 if dtype == "float32" else 2e-2)



def test_rej_sf_m_02_1__past_kv_attention_gives_an_overflowing_first_key_zero_weight_as_mlx_attention():
    """The same in past_kv_attn: two query rows over 8 past keys and their own; the first past key's score overflows to
    -inf (q 1e20 and k -1e20 in one dimension). MLX's attention answers from the other keys; the kernel answered NaN
    and must answer as MLX does."""
    mx = _mlx()
    from basal import mlx_attn_kernels as ma

    D, H, P, S = 64, 2, 8, 2
    rng = np.random.default_rng(0)
    q = rng.normal(size=(1, S, H, D)).astype(np.float32)
    kc, vc = (rng.normal(size=(1, S, 1, D)).astype(np.float32) for _ in range(2))
    pk, pv = (rng.normal(size=(1, 1, P, D)).astype(np.float32) for _ in range(2))
    q[..., 0] = 1e20
    pk[0, 0, 0] = 0.0
    pk[0, 0, 0, 0] = -1e20
    K = np.concatenate([pk, kc.transpose(0, 2, 1, 3)], axis=2)
    V = np.concatenate([pv, vc.transpose(0, 2, 1, 3)], axis=2)
    causal = np.ones((S, P + S), bool)
    causal[0, P + 1:] = False
    ref = mx.fast.scaled_dot_product_attention(mx.array(q.transpose(0, 2, 1, 3)), mx.array(K), mx.array(V),
                                               scale=D ** -0.5, mask=mx.array(causal))
    ref = np.array(ref).transpose(0, 2, 1, 3)
    assert not np.isnan(ref).any()
    got = np.array(ma.past_kv_attn(mx.array(q), mx.array(kc), mx.array(vc), mx.array(pk), mx.array(pv), D ** -0.5))
    assert not np.isnan(got).any(), "the Metal past-KV kernel answered NaN"
    np.testing.assert_allclose(got.reshape(ref.shape), ref, atol=1e-5)

# ------------------------------------------------------------------------------------------------- serving routes

@pytest.mark.parametrize("shared", [0, 2, 3])
def test_rej_mtl_09__gemma4_layers_with_their_own_keys_are_a_prefix_for_any_kv_sharing(tmp_path, shared):
    """Rejected ("own assertion: not a bug"): mlx-lm's Gemma 4 gives a layer its own keys when its index is below
    num_hidden_layers - num_kv_shared_layers, so the layers with their own keys are always the first ones, and
    MLXForward's own[: last + 1] is all True for every sharing count a config can set."""
    _mlx()
    from tests.test_mlx import mlx_stub, tiny_gemma4

    tiny_gemma4(tmp_path, num_kv_shared_layers=shared)
    be = mlx_stub(tmp_path, forward="basal")
    own, last = be.fwd.own, be.fwd.last
    assert last == 6 - shared - 1
    assert all(own[: last + 1]) and not any(own[last + 1:])


@pytest.mark.parametrize("forward", ["basal", "metal"])
def test_rej_mtl_09__serving_gives_no_explicit_mask_to_a_sliding_window_layer(tmp_path, monkeypatch, forward):
    """Rejected ("sliding window on an explicit mask: not a bug"): MLXForward ignores a layer's window when it is given
    an explicit mask, and serving never gives one to a sliding-window layer. Gemma 4 with packed rows asked for runs
    unpacked (packing needs a Llama without sliding windows), and every mask MLXForward builds for its sliding
    layers is its own windowed one; a llama.Model with sliding-window layers (swa_idx is not None) is refused by both
    MLXForward and MLXMetalForward, while loading an HF model_type="llama" checkpoint with layer_types/sliding_window
    normalizes it to full attention to match Transformers LlamaForCausalLM."""
    _mlx()
    from mlx_lm.models import llama
    from basal import mlx_forward, mlx_metal
    from tests.test_mlx import LIDS, TOKS, mlx_stub, tiny_gemma4, tiny_llama

    tiny_gemma4(tmp_path / "g4")
    be = mlx_stub(tmp_path / "g4", packed=True, forward=forward)
    assert be.fwd is not None and not be._metal and not be.packed
    seen = []
    for name in ("_mask", "_row_mask"):
        orig = getattr(mlx_forward.MLXForward, name)
        monkeypatch.setattr(mlx_forward.MLXForward, name, (lambda f: lambda self, t, *a: (
            seen.append((t, a[-2] if f.__name__ == "_row_mask" else a[-1])), f(self, t, *a))[1])(orig))
    be.run_shared([(TOKS, LIDS)])
    be.run([TOKS[0], TOKS[1][:30]], [LIDS[0], LIDS[1]])
    assert any(t == "sliding_attention" for t, _ in seen)
    assert all(mask is None for t, mask in seen if t == "sliding_attention"), "an explicit mask reached a window"

    swa_lm = llama.Model(llama.ModelArgs(
        model_type="llama",
        hidden_size=256,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        head_dim=64,
        num_key_value_heads=2,
        tie_word_embeddings=False,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=8,
    ))
    assert swa_lm.model.swa_idx is not None
    assert mlx_forward.MLXForward.build(swa_lm) is None
    assert mlx_metal.MLXMetalForward.build(swa_lm) is None

    tiny_llama(tmp_path / "swa")
    cfg = json.loads((tmp_path / "swa" / "config.json").read_text(encoding="utf-8"))
    cfg.update(layer_types=["sliding_attention", "full_attention"], sliding_window=8)
    (tmp_path / "swa" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    be = mlx_stub(tmp_path / "swa", packed=True, forward=forward)
    assert be.lm.model.swa_idx is None
    assert all(not ly.use_sliding for ly in be.lm.model.layers)


@pytest.mark.parametrize("dtype, quant, tol", [(torch.float32, None, 1e-5), (torch.bfloat16, "q8", 1.5e-2)])
def test_rej_mtl_10__a_metal_answer_moves_only_by_rounding_with_its_batch_partners(tmp_path, monkeypatch, dtype,
                                                                                 quant, tol):
    """Rejected ("batch thresholds: by design", documented in WHATS_NEW): with --mlx-forward metal a request's bits
    depend on the requests packed beside it, through the 48-row gate/up switch (8-bit), the 64-row zero-copy switch
    and the 1,024-token switch to flat_soam_attn, by rounding only. A group of 42 tokens read alone (MLX's attention,
    merged gate/up), then packed with three groups of 360 tokens (flat_soam_attn, separate gate/up on 8-bit weights)
    and beside a group too long to pack, in both orders: float32 within 1e-5 (and within 2e-4 of float32
    transformers), 8-bit bfloat16 within 1.5e-2."""
    _mlx()
    from basal import mlx_attn_kernels as ma
    from basal import mlx_kernels as mk

    m = _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    m.to(dtype).save_pretrained(tmp_path)
    _context(tmp_path, 2048)
    be = _stub(tmp_path, quant=quant, forward="metal")
    be.max_rows = 16
    calls = []
    for mod, name in ((ma, "flat_soam_attn"), (mk, "swiglu_sep")):
        f = getattr(mod, name)
        monkeypatch.setattr(mod, name, (lambda f, n: lambda *a, **k: (calls.append(n), f(*a, **k))[1])(f, name))
    rnd = random.Random(0)
    x = _group(rnd, 24, 6, 3)
    alone = be.run_shared([x])[0]
    assert "flat_soam_attn" not in calls and "swiglu_sep" not in calls
    if dtype == torch.float32:
        assert _worst(alone, _ref_probs(m.float(), *x)) < 2e-4
    for partners in ([_group(rnd, 300, 20, 3) for _ in range(3)], [_group(rnd, 1100, 10, 3)]):
        for first in (True, False):
            calls.clear()
            out = be.run_shared([x, *partners] if first else [*partners, x])
            assert _worst(alone, out[0] if first else out[-1]) < tol
            if len(partners) == 3:  # the thresholds were crossed
                assert "flat_soam_attn" in calls and (quant is None) != ("swiglu_sep" in calls), calls


def test_rej_mtl_11__serving_never_reads_two_way_prompts_with_block_bounds(tmp_path, monkeypatch):
    """Rejected ("two-way block bounds: unreachable from serving"): two-way prompts of up to 512 tokens are packed into
    chunks of at most 1,024 tokens, read with MLX's attention and a block mask, so the two-way block bounds (read
    only by flat_soam_attn above 1,024 tokens) are never computed. Six prompts of 300 tokens (1,800 together) and one
    of 600 in one request: no two-way block bounds, no flat_soam_attn, and every answer is the two-way reading of
    float32 transformers."""
    _mlx()
    from basal import mlx_attn_kernels as ma

    m = _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    _context(tmp_path, 1024)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}), encoding="utf-8")
    be = _stub(tmp_path, forward="metal")
    assert be._metal and be.two_way
    calls = []
    bounds, flat = ma.compute_block_bounds, ma.flat_soam_attn
    monkeypatch.setattr(ma, "compute_block_bounds",
                        lambda *a, **k: (calls.append(("bounds", k.get("two_way", a[2] if len(a) > 2 else False))),
                                         bounds(*a, **k))[1])
    monkeypatch.setattr(ma, "flat_soam_attn", lambda *a, **k: (calls.append(("flat", None)), flat(*a, **k))[1])
    rnd = random.Random(0)
    toks = [[rnd.randrange(3, 64) for _ in range(300)] for _ in range(6)] + [[rnd.randrange(3, 64) for _ in range(600)]]
    lids = [[10, 11, 12]] * len(toks)
    got = be.run_shared([(toks, lids)])[0]
    assert ("bounds", True) not in calls and ("flat", None) not in calls, calls
    assert _worst(got, _hf_two_way_probs(m, toks, lids, two_way=True)) < 2e-3
