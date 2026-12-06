"""Acceptance tests for the Metal / MLX findings of the first 3.0.5 review round (MTL-01 .. MTL-11).

Each test follows the reviewer's scenario on tiny random models (no download): the Metal kernels and the MLX backend
run on the Apple GPU, so the whole file is skipped without MLX / Metal.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs an Apple GPU (Metal)", allow_module_level=True)
pytest.importorskip("mlx_lm")

from basal.engine import MLXBackend  # noqa: E402


class _Tok:
    pad_token_id = 0


def _llama(path, H=12, Hkv=2, D=64, bias=True, layers=2, max_pos=256, seed=0, dtype=None):
    """A seeded tiny Llama (the layout of tests/test_mlx_metal.py: random biases, peaky attention)."""
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=H * D, intermediate_size=H * D * 2, num_hidden_layers=layers,
                      num_attention_heads=H, num_key_value_heads=Hkv, head_dim=D, max_position_embeddings=max_pos,
                      attention_bias=bias, mlp_bias=bias, tie_word_embeddings=False,
                      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.1)
            elif n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(4.0)
    if dtype is not None:
        m = m.to(dtype)
    m.save_pretrained(path)
    return m


def _backend(path, forward="metal", quant=None, max_rows=4):
    """MLXBackend on a directory without tokenizer files (token ids in, as the existing MLX tests do)."""
    be = MLXBackend.__new__(MLXBackend)
    be.pool, be.tok, be.max_rows = ThreadPoolExecutor(max_workers=1), _Tok(), max_rows
    be.prefix, be.state_cache = False, None
    be.pool.submit(be._load, path, quant, False, forward, "auto").result()
    return be


def _probs(m, toks, lids):
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            z = m(input_ids=torch.tensor([t])).logits[0, -1].float()
            out.append(torch.softmax(z[ids], -1).tolist())
    return out


def _bidir_probs(m, toks, lids, bidir_layers=None, two_way=True):
    from tests.test_llama_graph import hf_bidir_reference
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            tid = torch.tensor([t])
            twl = torch.tensor([len(t) - 1]) if two_way else None
            h = hf_bidir_reference(m, tid, twl=twl, bidir_layers=bidir_layers)
            out.append(torch.softmax(m.lm_head(h[0, -1]).float()[ids], -1).tolist())
    return out


def _gap(a, b):
    return max(abs(x - y) for r, g in zip(a, b) for x, y in zip(r, g))


def _decoder(path):
    from basal.engine import mlx_config_overrides
    from mlx_lm.utils import load_model
    model, _ = load_model(path, model_config=mlx_config_overrides(json.loads((path / "config.json").read_text())))
    return getattr(model, "language_model", model)


# ---- MTL-01: flat_soam_attn threadgroup race ------------------------------------------------------------------------

def _flat_layout(n_groups, state, sfx_lens):
    grp, seg = [], []
    for g in range(n_groups):
        grp += [g] * state
        seg += [0] * state
        for s, n in enumerate(sfx_lens, 1):
            grp += [g] * n
            seg += [s] * n
    return grp, seg


def _masked_reference(q, k, v, grp_l, seg_l, scale, two_way):
    T = len(grp_l)
    g, s = mx.array(grp_l), mx.array(seg_l)
    gi, gj, si, sj = g[:, None], g[None, :], s[:, None], s[None, :]
    vis = mx.tril(mx.ones((T, T), dtype=mx.bool_)) & ((sj == 0) | (sj == si))
    if two_way:
        vis = vis | ((si == 0) & (sj == 0))
    vis = vis & (gj == gi)

    def bhd(x):
        return x.astype(mx.float32).transpose(1, 0, 2)[None]

    o = mx.fast.scaled_dot_product_attention(bhd(q), bhd(k), bhd(v), scale=scale, mask=vis[None, None])
    return o[0].transpose(1, 0, 2)


# the reviewer's layouts (H12 / Hkv2 / D128): 2 groups of 500-token states and 4 suffixes (T=1580), 3 groups of
# 300-token states and 3 suffixes (T=1764)
LAYOUTS = {"2x500+4": (2, 500, [72, 72, 73, 73]), "3x300+3": (3, 300, [96, 96, 96])}


@pytest.mark.parametrize("two_way", [False, True])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_r1_mtl_01__flat_soam_attn_repeated_calls_match_masked_reference(layout, two_way):
    """Packs of 1025-2048 tokens with two or more groups: every one of 40 bf16 calls on the same inputs equals the
    float32 masked attention (the reviewer measured 35-62 wrong calls out of 100 in bf16)."""
    from basal import mlx_attn_kernels as ma
    H, Hkv, D = 12, 2, 128
    grp_l, seg_l = _flat_layout(*LAYOUTS[layout])
    T = len(grp_l)
    assert 1024 < T <= 2048
    mx.random.seed(0)
    q, k, v = (mx.random.normal((T, h, D)).astype(mx.bfloat16) for h in (H, Hkv, Hkv))
    ref = _masked_reference(q, k, v, grp_l, seg_l, D ** -0.5, two_way)
    bb = ma.compute_block_bounds(grp_l, seg_l, two_way=two_way)
    grp, seg = mx.array(grp_l, dtype=mx.int32), mx.array(seg_l, dtype=mx.int32)
    errs = []
    for _ in range(40):
        o = ma.flat_soam_attn(q, k, v, grp, seg, bb, D ** -0.5, two_way=two_way)
        errs.append(mx.max(mx.abs(o.astype(mx.float32) - ref)).item())
    wrong = sum(e > 0.05 for e in errs)
    assert wrong == 0, f"{wrong} of 40 calls wrong, worst abs error {max(errs):.3g}"


def test_r1_mtl_01__flat_soam_attn_float32_repeated_calls_match_masked_reference():
    """The same in float32 (the reviewer: 2 of 100 wrong): 50 calls on each of the two layouts, causal and two-way."""
    from basal import mlx_attn_kernels as ma
    H, Hkv, D = 12, 2, 128
    wrong = 0
    for layout in LAYOUTS.values():
        grp_l, seg_l = _flat_layout(*layout)
        T = len(grp_l)
        mx.random.seed(1)
        q, k, v = (mx.random.normal((T, h, D)) for h in (H, Hkv, Hkv))
        grp, seg = mx.array(grp_l, dtype=mx.int32), mx.array(seg_l, dtype=mx.int32)
        for two_way in (False, True):
            ref = _masked_reference(q, k, v, grp_l, seg_l, D ** -0.5, two_way)
            bb = ma.compute_block_bounds(grp_l, seg_l, two_way=two_way)
            for _ in range(50):
                o = ma.flat_soam_attn(q, k, v, grp, seg, bb, D ** -0.5, two_way=two_way)
                wrong += mx.max(mx.abs(o - ref)).item() > 1e-3
    assert wrong == 0, f"{wrong} of 200 float32 calls wrong"


def test_r1_mtl_01__packed_two_group_request_is_stable_and_matches_basal_forward(tmp_path):
    """Engine level: a request of two groups (about 800 tokens each, one flat pack of 1,600 tokens, which runs
    flat_soam_attn) gives the same probabilities on 20 repeats, within bf16 rounding of --mlx-forward basal."""
    _llama(tmp_path, H=12, Hkv=2, D=128, max_pos=1024, dtype=torch.bfloat16)
    metal, basal_fwd = _backend(tmp_path, "metal"), _backend(tmp_path, "basal")
    assert metal._metal
    g = torch.Generator().manual_seed(5)

    def group(state_len, n_sfx, sfx_len):
        state = torch.randint(3, 64, (state_len,), generator=g).tolist()
        return [state + torch.randint(3, 64, (sfx_len,), generator=g).tolist() for _ in range(n_sfx)]

    groups = [(group(500, 4, 72), [[10, 11, 12]] * 4), (group(480, 4, 80), [[13, 14]] * 4)]
    assert 1024 < (500 + 4 * 72) + (480 + 4 * 80) <= 2048  # one flat pack: each state once, then its suffixes
    want = basal_fwd.run_shared(groups)
    runs = [metal.run_shared(groups) for _ in range(20)]
    flat = [[p for gr in r for row in gr for p in row] for r in runs]
    assert all(f == flat[0] for f in flat), "the same request gave other probabilities on a repeat"
    # bf16 weights, two forwards with other kernels: rounding differs by up to about 0.02 here; a raced row is far off
    assert _gap([p for gr in runs[0] for p in gr], [p for gr in want for p in gr]) < 5e-2


# ---- MTL-02: per-layer bidir_layers -----------------------------------------------------------------------------------

def _refused_or(fn, *words):
    """Run fn; a clean refusal (SystemExit / ValueError / NotImplementedError naming one of words) returns None."""
    try:
        return fn()
    except (SystemExit, ValueError, NotImplementedError) as e:
        msg = str(e.code if isinstance(e, SystemExit) else e)
        assert any(w in msg for w in words), f"refused without naming {words}: {msg}"
        return None


def test_r1_mtl_02__metal_reads_bidir_layers_per_layer_short_prompt(tmp_path):
    """The reviewer's fixture: a two-layer Llama (4 query heads, 2 KV heads, head size 64) with bidir_layers=[1]; the
    12-token prompt with codes 34 and 5. The layer-aware reference picks 5; reading layer 0 two-way as well picks 34.
    Metal must give the layer-aware answer, or refuse the checkpoint at load."""
    m = _llama(tmp_path, H=4, Hkv=2, D=64)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True, "bidir_layers": [1]}))
    toks, lids = [[7, 12, 5, 4, 36, 23, 41, 12, 31, 9, 24, 7]], [[34, 5]]
    want = _bidir_probs(m, toks, lids, bidir_layers=[1])
    all_layers = _bidir_probs(m, toks, lids, bidir_layers=None)
    assert want[0][1] > 0.5 > all_layers[0][1]  # the fixture separates the two readings
    be = _refused_or(lambda: _backend(tmp_path, "metal"), "bidir_layers")
    if be is None:
        return
    got = be.run_shared([(toks, lids)])[0]
    assert _gap(got, want) < 1e-3, f"metal {got} vs layer-aware {want} (all layers two-way: {all_layers})"


def test_r1_mtl_02__metal_reads_bidir_layers_per_layer_long_prompt(tmp_path):
    """The long single-prompt forward (> 512 tokens, unmasked attention in every layer) with bidir_layers=[1]: the
    answer is the layer-aware reference's, not the all-layers one (or the checkpoint is refused at load)."""
    torch.manual_seed(7)
    cfg = LlamaConfig(vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=1024,
                      attention_bias=True, mlp_bias=True, tie_word_embeddings=False,
                      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.2)
            elif n.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")):
                p.mul_(5.0)
            elif n.endswith("lm_head.weight"):
                p.mul_(3.0)
    m.save_pretrained(tmp_path)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True, "bidir_layers": [1]}))
    toks = [[(i % 30) + 5 for i in range(520)] + [55, 56, 57, 58, 59, 60] * 4]
    lids = [[10, 11, 12]]
    want = _bidir_probs(m, toks, lids, bidir_layers=[1])
    all_layers = _bidir_probs(m, toks, lids, bidir_layers=None)
    assert _gap(want, all_layers) > 2e-2
    be = _refused_or(lambda: _backend(tmp_path, "metal"), "bidir_layers")
    if be is None:
        return
    got = be.run_shared([(toks, lids)])[0]
    assert _gap(got, want) < 2e-3, f"metal {got} vs layer-aware {want} (all layers two-way: {all_layers})"


# ---- MTL-03: RoPE with rope.dims < head_dim; shape checks on layer 0 only ---------------------------------------------

def _metal_vs_mlx_lm(path, patch_layers, dims):
    """MLXMetalForward on the decoder whose layers patch_layers rotate only `dims` of the head dimension: None when the
    Metal forward refuses to build, else the largest difference of its readout hidden state from mlx-lm's forward."""
    import mlx.nn as nn
    from basal.mlx_metal import MLXMetalForward
    lm = _decoder(path)
    for i in patch_layers:
        lm.model.layers[i].self_attn.rope = nn.RoPE(dims, traditional=False, base=1000000.0)
    ids = mx.array([[(7 * i) % 60 + 3 for i in range(40)]])
    ref = lm.model(ids)[0, -1]
    try:
        fwd = MLXMetalForward.build(lm)
    except (ValueError, NotImplementedError):
        return None
    if fwd is None:
        return None
    got = fwd.hidden(ids, mx.array([[39]]))[0, 0]
    return mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()


def test_r1_mtl_03__partial_rotary_model_is_refused_or_rotated_like_mlx_lm(tmp_path):
    """Every layer rotating 32 of 64 head dimensions: the Metal forward either does not build (falls back) or equals
    mlx-lm's forward; the reviewer measured a difference of 2.38 from out-of-bounds inv_freq reads."""
    _llama(tmp_path, H=4, Hkv=2, D=64)
    gap = _metal_vs_mlx_lm(tmp_path, [0, 1], 32)
    assert gap is None or gap < 1e-4, f"Metal forward differs from mlx-lm's by {gap}"


def test_r1_mtl_03__shape_checks_cover_every_layer_not_only_layer_0(tmp_path):
    """Only layer 1 rotates part of the head (layer 0 is the one build() inspects): still refused or correct."""
    _llama(tmp_path, H=4, Hkv=2, D=64)
    gap = _metal_vs_mlx_lm(tmp_path, [1], 32)
    assert gap is None or gap < 1e-4, f"Metal forward differs from mlx-lm's by {gap}"


def test_r1_mtl_03__full_rotary_model_still_builds(tmp_path):
    """Guard for the two tests above: an ordinary model keeps the Metal forward and equals mlx-lm's."""
    _llama(tmp_path, H=4, Hkv=2, D=64)
    gap = _metal_vs_mlx_lm(tmp_path, [], 64)
    assert gap is not None and gap < 1e-4


def test_r1_mtl_03__rope_kernels_refuse_or_handle_a_short_inv_freq():
    """The RoPE kernels given the inv_freq of a RoPE over 32 of 64 dimensions (rope_inv_freq gives dims/2 = 16 values):
    a clean error, or the rotation mlx-lm's RoPE makes (first 32 dimensions rotated, the rest unchanged)."""
    import mlx.nn as nn
    from basal import mlx_kernels as mk
    T, H, Hkv, D = 9, 4, 2, 64
    rope = nn.RoPE(32, traditional=False, base=10000.0)
    inv, trad = mk.rope_inv_freq(rope)
    assert inv.shape == (16,)
    mx.random.seed(3)
    qkv = mx.random.normal((T, (H + 2 * Hkv) * D))
    pos = mx.arange(T, dtype=mx.int32)
    try:
        q, k, _ = mk.qkv_rope(qkv, pos, inv, H, Hkv, D, trad)
        kk, _ = mk.kv_rope(qkv[:, H * D:], pos, inv, Hkv, D, trad)
        qq = mk.q_rope(qkv[:, : H * D], pos, inv, H, D, trad)
        mx.eval(q, k, kk, qq)
    except (ValueError, AssertionError, NotImplementedError):
        return
    q0 = qkv[:, : H * D].reshape(T, H, 1, D)
    k0 = qkv[:, H * D:(H + Hkv) * D].reshape(T, Hkv, 1, D)
    q_ref = rope(q0, offset=pos).reshape(T, H, D)
    k_ref = rope(k0, offset=pos).reshape(T, Hkv, D)
    for got, ref in ((q, q_ref), (k, k_ref), (kk, k_ref), (qq, q_ref)):
        assert mx.max(mx.abs(got - ref)).item() < 1e-4


# ---- MTL-04: swiglu_sep with a one-sided bias -------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["gate", "up"])
def test_r1_mtl_04__swiglu_sep_keeps_a_one_sided_bias(side):
    import mlx.nn as nn
    from basal import mlx_kernels as mk
    mx.random.seed(4)
    g, u = mx.random.normal((5, 96)), mx.random.normal((5, 96))
    b = mx.random.normal((96,))
    gb, ub = (b, None) if side == "gate" else (None, b)
    got = mk.swiglu_sep(g, u, gb, ub)
    ref = nn.silu(g + (gb if gb is not None else 0)) * (u + (ub if ub is not None else 0))
    assert mx.max(mx.abs(got - ref)).item() < 1e-5


# ---- MTL-05: MLXMetalForward.hidden with more than one readout per row ------------------------------------------------

def test_r1_mtl_05__metal_hidden_refuses_or_reads_every_readout_of_a_row(tmp_path):
    """ro [B, R] with R = 2: refused, or every readout row read (as MLXForward.hidden returns [B, R, D]); not the first
    readout alone."""
    from basal.mlx_forward import MLXForward
    from basal.mlx_metal import MLXMetalForward
    _llama(tmp_path, H=4, Hkv=2, D=64)
    lm = _decoder(tmp_path)
    ref_fwd = MLXForward(lm, merge=False)
    ids = mx.array([[(5 * i) % 60 + 3 for i in range(20)], [(3 * i) % 60 + 3 for i in range(20)]])
    ro = mx.array([[7, 19], [11, 15]])
    want = ref_fwd.hidden(ids, ro)
    fwd = MLXMetalForward.build(_decoder(tmp_path))
    try:
        got = fwd.hidden(ids, ro)
    except (ValueError, AssertionError, NotImplementedError):
        return
    assert got.shape == want.shape, f"{got.shape} for readouts {ro.shape}"
    assert mx.max(mx.abs(got - want)).item() < 1e-3


# ---- MTL-06: 32-bit offsets, head bound guards ------------------------------------------------------------------------

@pytest.mark.parametrize("H,Hkv", [(12, 6), (6, 3), (10, 5)])
def test_r1_mtl_06__rope_kernels_with_head_counts_off_the_threadgroup_size(H, Hkv):
    """KV / Q RoPE grids whose head axis is not a multiple of the threadgroup's (2*Hkv or H vs 8): every head is written
    once and correctly; no thread past the last head writes."""
    import mlx.nn as nn
    from basal import mlx_kernels as mk
    D, T = 64, 7
    rope = nn.RoPE(D, traditional=False, base=10000.0)
    inv, trad = mk.rope_inv_freq(rope)
    mx.random.seed(6)
    kv = mx.random.normal((T, 2 * Hkv * D))
    qi = mx.random.normal((T, H * D))
    pos = mx.arange(T, dtype=mx.int32)
    k, v = mk.kv_rope(kv, pos, inv, Hkv, D, trad)
    q = mk.q_rope(qi, pos, inv, H, D, trad)
    k_ref = rope(kv[:, : Hkv * D].reshape(T, Hkv, 1, D), offset=pos).reshape(T, Hkv, D)
    q_ref = rope(qi.reshape(T, H, 1, D), offset=pos).reshape(T, H, D)
    assert mx.max(mx.abs(k - k_ref)).item() < 1e-4
    assert mx.max(mx.abs(v - kv[:, Hkv * D:].reshape(T, Hkv, D))).item() == 0
    assert mx.max(mx.abs(q - q_ref)).item() < 1e-4


# ---- MTL-07: two-way model on the non-metal MLX forwards --------------------------------------------------------------

@pytest.mark.parametrize("forward", ["basal", "mlx-lm"])
def test_r1_mtl_07__two_way_model_is_not_read_one_way_without_metal(tmp_path, forward):
    """A two-way checkpoint loaded by library code or basal-bench with --mlx-forward basal / mlx-lm: refused, or read
    two-way; never silently read one-way."""
    m = _llama(tmp_path, H=12, Hkv=2, D=64)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))
    toks = [list(range(10, 40)) + [55, 56, 57, 58]]
    lids = [[10, 11, 12]]
    two_way, one_way = _bidir_probs(m, toks, lids), _bidir_probs(m, toks, lids, two_way=False)
    assert _gap(two_way, one_way) > 1e-2
    be = _refused_or(lambda: _backend(tmp_path, forward), "two-way", "two_way")
    if be is None:
        return
    got = be.run_shared([(toks, lids)])[0]
    assert _gap(got, two_way) < 1e-3, f"read one-way: {got} (two-way {two_way}, one-way {one_way})"


# ---- MTL-08: _group batches long suffixes by row count only -----------------------------------------------------------

def test_r1_mtl_08__group_splits_long_suffixes_by_token_budget():
    """16 suffixes of 600 tokens after a shared prefix (9,600 padded tokens): more than one forward, none over
    TOKEN_BUDGET padded tokens, and every answer still belongs to its own prompt."""
    be = MLXBackend.__new__(MLXBackend)
    be.max_rows, be.alone, be.state_cache = 16, False, None
    calls = []
    be._prefix = lambda toks, *a, **kw: ("prefix", len(toks))
    be._forward = lambda rows, prefix=None: (calls.append([len(r) for r in rows]) or [tuple(r[:2]) for r in rows])
    be._letters = lambda h, lids: [[h[j], lids[j][0]] for j in range(len(lids))]
    prefix = list(range(1, 31))
    toks = [prefix + [k + 2, k + 3] + [5] * (598 - 7 * (k % 3)) for k in range(16)]
    lids = [[100 + k] for k in range(16)]
    out = be._group(toks, lids)
    assert len(calls) > 1, f"one forward of {sum(calls[0])} tokens ({len(calls[0])} rows of up to {max(calls[0])})"
    for c in calls:
        assert len(c) * max(c) <= be.TOKEN_BUDGET, f"a forward of {len(c)} rows x {max(c)} tokens"
    assert [o[1] for o in out] == [x[0] for x in lids]
    assert [o[0] for o in out] == [tuple(t[30:32]) for t in toks]


# ---- MTL-09: MLXForward on an explicit mask; the own-key layout ------------------------------------------------------

def test_r1_mtl_09__explicit_mask_keeps_the_sliding_window(tmp_path):
    """Gemma 4 (sliding window 16) through MLXForward.hidden with an explicit causal mask over 40 tokens: the sliding
    layers still see their window only, so the readout equals the forward without the mask (or the call is refused)."""
    from basal.mlx_forward import MLXForward
    from tests.test_mlx import tiny_gemma4
    tiny_gemma4(tmp_path)
    lm = _decoder(tmp_path)
    fwd = MLXForward(lm, merge=False)
    L = 40
    ids = mx.array([[(11 * i) % 60 + 2 for i in range(L)]])
    ro = mx.array([[L - 1]])
    want = fwd.hidden(ids, ro)
    pos = mx.arange(L)[None]
    mask = mx.tril(mx.ones((L, L), dtype=mx.bool_))[None, None]
    try:
        got = fwd.hidden(ids, ro, pos=pos, mask=mask)
    except (ValueError, AssertionError, NotImplementedError):
        return
    assert mx.max(mx.abs(got - want)).item() < 1e-4


def test_r1_mtl_09__key_sharing_layer_before_the_last_own_key_layer_is_refused(tmp_path):
    """MLXForward assumes every layer up to the last one with its own keys has them (Gemma 4 shares keys in its last
    layers only). A layout with a key-sharing layer before that is refused when the forward is built, or read
    correctly; a prefix must not fail later."""
    from basal.mlx_forward import MLXForward
    from tests.test_mlx import tiny_gemma4
    tiny_gemma4(tmp_path)
    lm = _decoder(tmp_path)
    lm.model.layers[1].self_attn.has_kv = False  # layer 1 (sliding) reuses layer 0's keys, as the last layers do
    lm.model.previous_kvs[1] = 0
    try:
        fwd = MLXForward.build(lm)
    except (ValueError, AssertionError, NotImplementedError):
        return
    if fwd is None:
        return
    state = mx.array([[(13 * i) % 60 + 2 for i in range(24)]])
    kv = fwd.prefix(state)
    assert len(kv) == fwd.last + 1 and all(x is not None for x in kv)


# ---- MTL-10: Metal falls back without notice --------------------------------------------------------------------------

def test_r1_mtl_10__metal_fallback_is_announced(tmp_path, capsys, caplog):
    """--mlx-forward metal on a model the Metal kernels cannot run (head size 16): the backend falls back to basal's
    forward and says so at load."""
    import logging
    import warnings
    _llama(tmp_path, H=4, Hkv=2, D=16)
    with warnings.catch_warnings(record=True) as w, caplog.at_level(logging.INFO):
        warnings.simplefilter("always")
        be = _backend(tmp_path, "metal")
    assert not be._metal
    said = capsys.readouterr()
    text = " ".join([said.out, said.err, caplog.text] + [str(x.message) for x in w]).lower()
    assert "metal" in text, "the fallback from --mlx-forward metal was silent"


def test_r1_mtl_10__docs_say_metal_answers_depend_on_the_other_requests_to_rounding():
    """The second half of the finding: the Metal forward packs requests through fixed size thresholds, so an answer
    can change by rounding with the other requests of the same engine call. The public docs say so: one paragraph that
    names --mlx-forward metal, rounding, and the other requests (or the batch) together."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    files = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
    paras = [p for f in files if f.exists() for p in re.split(r"\n\s*\n|\n(?=\s*[-*] )", f.read_text("utf-8"))]
    hits = [p for p in paras if "mlx-forward metal" in p and re.search(r"(?i)\brounding\b", p)
            and re.search(r"(?i)other requests|batch(ed)? with|batch composition|same (engine )?call|same batch", p)]
    assert hits, "no doc paragraph says that a Metal answer can differ by rounding with the other requests it is packed with"


# ---- MTL-11: duplicated Metal constants -------------------------------------------------------------------------------

def test_r1_mtl_11__two_way_packing_follows_the_metal_forward_constants(tmp_path):
    """MLXBackend's two-way packing reads the Metal forward's own pack limit rather than a hard-coded 1,024: with the
    limits of the forward lowered to 256 tokens, no packed chunk of short two-way prompts exceeds 256 tokens."""
    _llama(tmp_path, H=4, Hkv=2, D=64)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))
    be = _backend(tmp_path, "metal")
    assert be._metal
    for name in ("FLAT_PACK_TOKENS", "STEEL_FLAT_TOKENS"):
        setattr(be.fwd, name, 256)
    sizes, real = [], be.fwd.hidden_flat

    def spy(ids, *a, **kw):
        sizes.append(int(ids.shape[0]))
        return real(ids, *a, **kw)

    be.fwd.hidden_flat = spy
    toks = [[(i * 7 + k) % 60 + 3 for i in range(100)] for k in range(6)]
    lids = [[10, 11]] * 6
    be._two_way_singles(toks, lids)
    assert sizes and max(sizes) <= 256, f"packed chunks of {sizes} tokens with a 256-token limit"
