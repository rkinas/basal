"""Regression tests for Metal biased add_rmsnorm/SwiGLU/RoPE rounding, FP16 -inf additive attention masks,
StateCache kv_dequant FP16 saturation, non-BF16 FP8 linear FP32 epilogue, biased W4A16 precision,
TPU SwiGLU intermediate rounding and config bias flags, MLX _kernel_rows stability, and DiskTier
close/replaces concurrency."""
from __future__ import annotations

import importlib.util
import inspect
import json
import math
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from basal import engine, gdn_graph, llama_graph, llama_kernels, state_disk, tpu, u1_a16_triton, varloop_kernels
from basal.engine import (
    FP8Linear,
    GraphBackend,
    MLXBackend,
    MPSBackend,
    StateCache,
    _attention_lse,
    _block_plan,
    _branch_attention,
    kv_dequant,
    kv_quant,
)
from basal import lean


def _tiny_tok(path: Path, vocab_size: int = 64):
    vocab = {f"t{i}": i for i in range(vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting is_cuda=True to exercise CUDA dispatch logic without a GPU."""

    @staticmethod
    def __new__(cls, data):
        with torch._C.DisableTorchFunctionSubclass():
            plain = data.as_subclass(torch.Tensor).detach()
        return torch.Tensor._make_subclass(cls, plain, require_grad=False)

    @property
    def is_cuda(self):
        return True

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch._scaled_mm:
            return func(*args, **kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            unwrap = lambda x: x.as_subclass(torch.Tensor) if isinstance(x, cls) else x  # noqa: E731
            u_args = tuple(unwrap(a) for a in args)
            u_kw = {k: unwrap(v) for k, v in kwargs.items()}
            out = func(*u_args, **u_kw)
        if isinstance(out, torch.Tensor):
            return cls(out)
        if isinstance(out, tuple):
            return tuple(cls(x) if isinstance(x, torch.Tensor) else x for x in out)
        return out


def _plain(t: torch.Tensor) -> torch.Tensor:
    return torch.Tensor._make_subclass(torch.Tensor, t) if isinstance(t, _FakeCudaTensor) else t


# ---------------------------------------------------------------------------
# 1. Metal fused residual FP16/BF16 biased projection rounding
# ---------------------------------------------------------------------------


def test_metal_add_rmsnorm_rounds_biased_projection_before_residual_add():
    """add_rmsnorm rounds (r + bias) in projection dtype before adding residual h, matching MLX."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_kernels as mk

    D = 64
    eps = 1e-12

    # FP16: (256 + 1/16) rounds to 256 in FP16, then (-256 + 256) == 0.0 (not 1/16).
    h16 = mx.full((2, D), -256.0, dtype=mx.float16)
    r16 = mx.full((2, D), 256.0, dtype=mx.float16)
    b16 = mx.full((D,), 1.0 / 16.0, dtype=mx.float16)
    w16 = mx.ones((D,), dtype=mx.float16)
    h_out, x_norm = mk.add_rmsnorm(h16, r16, w16, eps, bias=b16)
    mx.eval(h_out, x_norm)
    assert h_out.dtype == mx.float16 and x_norm.dtype == mx.float16
    np.testing.assert_array_equal(np.array(h_out.astype(mx.float32)), np.zeros((2, D), dtype=np.float32))

    # FP16 + FP32 bias promotion path stays untouched and promotes to FP32.
    b32 = mx.full((D,), 1.0 / 16.0, dtype=mx.float32)
    hp_out, xp_out = mk.add_rmsnorm(h16, r16, w16, eps, bias=b32)
    mx.eval(hp_out, xp_out)
    assert hp_out.dtype == mx.float32 and xp_out.dtype == mx.float32
    np.testing.assert_allclose(np.array(hp_out), np.full((2, D), 1.0 / 16.0, dtype=np.float32), atol=1e-6)


@pytest.mark.parametrize("proj", ["o_proj", "down_proj"])
@pytest.mark.parametrize("dtype, tiny_bias", [(torch.float16, 1.0 / 16.0), (torch.bfloat16, 1.0)])
def test_metal_fp16_biased_llama_matches_mlx_lm_and_basal(tmp_path, proj, dtype, tiny_bias):
    """On a biased FP16/BF16 Llama where r + bias rounds away tiny_bias before adding h=-256, Metal matches mlx-lm and basal."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        attention_bias=True,
        mlp_bias=True,
        rms_norm_eps=1e-12,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval().to(dtype)
    with torch.no_grad():
        for par in m.parameters():
            par.zero_()
        m.model.embed_tokens.weight[1, 0] = -256.0
        m.model.embed_tokens.weight[1, 1] = 1.0 / 32.0
        m.model.layers[0].input_layernorm.weight.fill_(1.0)
        m.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
        m.model.norm.weight.fill_(1.0)
        if proj == "o_proj":
            m.model.layers[0].self_attn.v_proj.bias.fill_(1.0)
            m.model.layers[0].self_attn.o_proj.weight[0, :].fill_(4.0)  # 64 * 4.0 = +256.0
            m.model.layers[0].self_attn.o_proj.bias[0] = tiny_bias
        else:
            m.model.layers[0].mlp.gate_proj.bias.fill_(16.0)  # silu(16) == 16.0 in fp16/bf16
            m.model.layers[0].mlp.up_proj.bias.fill_(1.0)
            m.model.layers[0].mlp.down_proj.weight[0, 0] = 16.0  # 16 * 16 = +256.0
            m.model.layers[0].mlp.down_proj.bias[0] = tiny_bias
        m.lm_head.weight[2, 1] = 1.0
        m.lm_head.weight[3, 0] = 1.0
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)

    be_mlxlm = MLXBackend(tmp_path, forward="mlx-lm", packed=False)
    be_basal = MLXBackend(tmp_path, forward="basal", packed=False)
    be_metal = MLXBackend(tmp_path, forward="metal", packed=False)
    assert be_metal._metal

    p_mlxlm = be_mlxlm.run([[1]], [[2, 3]])[0]
    p_basal = be_basal.run([[1]], [[2, 3]])[0]
    p_metal = be_metal.run([[1]], [[2, 3]])[0]

    assert p_metal[0] > 0.99, f"{proj}: Metal reversed winner ({p_metal} vs mlx-lm={p_mlxlm})"
    assert max(abs(a - b) for a, b in zip(p_mlxlm, p_metal)) < 1e-4, (proj, p_mlxlm, p_metal)
    assert max(abs(a - b) for a, b in zip(p_basal, p_metal)) < 1e-4, (proj, p_basal, p_metal)


# ---------------------------------------------------------------------------
# 2. FP16 packed/branch attention additive masks use -inf
# ---------------------------------------------------------------------------


def test_fp16_additive_masks_use_neg_inf_and_keep_visible_key_per_row():
    """_mask_from_seg and _tree_hidden pre masks fill disallowed positions with -inf, with every row seeing >= 1 key."""

    class Stub(GraphBackend):
        def __init__(self, dt):
            self.model = torch.nn.Linear(1, 1, dtype=dt)
            self.dev = torch.device("cpu")

    stub = Stub(torch.float16)
    seg = torch.tensor([[0, 0, 1, 2, -1, -1]], dtype=torch.long)
    parents = [[-1, 0, 0]]
    mask = stub._mask_from_seg(seg, parents)
    assert mask.dtype == torch.float16
    assert bool((mask[0, 0, 3, 2] == float("-inf")).item()), "sibling key must be masked with -inf"
    assert bool((mask == 0.0).any(dim=-1).all().item()), "every row (including padding) must see at least one key"
    assert not bool(torch.isnan(mask).any().item())
    # Ensure no finite mask floor remains in _attention_lse, _mask_from_seg, or _tree_hidden.
    for fn in (_attention_lse, GraphBackend._mask_from_seg, GraphBackend._tree_hidden):
        assert "finfo(" not in inspect.getsource(fn)


def test_fp16_branch_attention_isolates_huge_masked_sibling_score():
    """_branch_attention with FP16 Q/K/V uses -inf so a ~100k masked sibling dot product cannot leak across branches."""
    if not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention_for_cpu"):
        pytest.skip("CPU flash attention op unavailable")

    # Two sibling blocks below root: block 0 at token 0, block 1 at token 1 (parents [-1, -1]).
    # Include a padding query in a multi-token block batch so _block_plan exercises masked sibling/padding keys.
    seg = [0, 0, 1]
    parents = [-1, -1]
    plan = _block_plan(seg, parents)

    # Also test a direct two-row sibling mask in _attention_lse where row 1 must not see key 0 despite dot=160,000.
    q = torch.zeros(1, 2, 2, 16, dtype=torch.float16)
    k = torch.zeros(1, 2, 2, 16, dtype=torch.float16)
    v = torch.zeros(1, 2, 2, 16, dtype=torch.float16)
    q[0, :, 1, :] = 200.0
    k[0, :, 0, :] = 200.0  # masked sibling: 16 * 200 * 200 * 0.25 = 160,000 > 65504
    v[0, :, 0, :] = 10.0
    v[0, :, 1, :] = -10.0
    mask = torch.tensor([[[[True, False], [False, True]]]])
    o, lse = _attention_lse(q, k, v, 0.25, mask)
    assert torch.isfinite(o).all() and torch.isfinite(lse).all()
    assert torch.allclose(o[0, :, 1], torch.full((2, 16), -10.0, dtype=torch.float16), atol=1e-2)

    # Full _branch_attention call with a large future-key dot product inside block 0 (token 0 must not see token 1).
    qb = torch.zeros(1, 2, 3, 16, dtype=torch.float16)
    kb = torch.zeros(1, 2, 3, 16, dtype=torch.float16)
    vb = torch.zeros(1, 2, 3, 16, dtype=torch.float16)
    qb[0, :, 0, :] = 200.0
    kb[0, :, 1, :] = 200.0  # future key in same block (masked by causality): dot = 160,000 > 65504
    vb[0, :, 0, :] = -5.0
    vb[0, :, 1, :] = 5.0
    vb[0, :, 2, :] = 3.0
    ob, lb = _branch_attention(qb, kb, vb, 0.25, plan)
    assert torch.isfinite(ob).all() and torch.isfinite(lb).all()
    assert torch.allclose(ob[0, :, 0], torch.full((2, 16), -5.0, dtype=torch.float16), atol=1e-2)
    assert torch.allclose(ob[0, :, 2], torch.full((2, 16), 3.0, dtype=torch.float16), atol=1e-2)


def _huge_dot_llama(tmp_path):
    """A one-layer fp16 Llama saved to tmp_path whose token 4 queries token 3's key with a score of ~160,000 (at the
    same RoPE position; ~150,000 one position apart), over fp16's 65,504. Token 3 writes +4, token 4 -4, read out
    by tokens 5 (positive) and 6 (negative)."""
    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        attention_bias=True,
        mlp_bias=False,
        rms_norm_eps=1e-6,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval().to(torch.float16)
    with torch.no_grad():
        for par in m.parameters():
            par.zero_()
        # Shared root token 2, sibling A token 3, sibling B token 4 (both at RoPE pos 1).
        m.model.embed_tokens.weight[2, 0] = 1.0
        m.model.embed_tokens.weight[3, 1] = 1.0  # sibling A -> huge K, V = +4
        m.model.embed_tokens.weight[4, 2] = 1.0  # sibling B -> huge Q matching A's K, V = -4
        m.model.layers[0].input_layernorm.weight.fill_(1.0)
        # After rmsnorm on 1-hot vector of dim 16, active coordinate is 4.0.
        # q_proj maps coord 2 -> all 16 dims = 4 * 50 = 200; k_proj maps coord 1 -> all 16 dims = 4 * 50 = 200.
        # At identical RoPE pos 1, <RoPE(q_B), RoPE(k_A)> / sqrt(16) = 16 * 200 * 200 / 4 = 160,000 > 65504!
        m.model.layers[0].self_attn.q_proj.weight[:, 2].fill_(50.0)
        m.model.layers[0].self_attn.k_proj.weight[:, 1].fill_(50.0)
        m.model.layers[0].self_attn.v_proj.weight[0, 1] = 1.0   # sibling A -> +4
        m.model.layers[0].self_attn.v_proj.weight[0, 2] = -1.0  # sibling B -> -4
        m.model.layers[0].self_attn.o_proj.weight[3, 0] = 1.0
        m.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
        m.model.norm.weight.fill_(1.0)
        m.lm_head.weight[5, 3] = 1.0   # prefers positive (leaked sibling A!)
        m.lm_head.weight[6, 3] = -1.0  # prefers negative (true sibling B!)
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_mps_backend_fp16_run_shared_matches_run_with_huge_sibling_dot(tmp_path, device):
    """MPSBackend(dtype='float16') run_shared matches unshared run even when a masked sibling key has dot > 100,000."""
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS device unavailable")
    _huge_dot_llama(tmp_path)
    be = MPSBackend(tmp_path, dtype="float16", shared=True, device=device)

    p_a, p_b = "t2 t3", "t2 t4"
    lids = [5, 6]
    ref = be.run([p_a, p_b], [lids, lids])
    got = be.run_shared([([p_a, p_b], [lids, lids])])[0]

    for r, g in zip(ref, got):
        assert all(math.isfinite(v) for v in g), f"{device}: non-finite probabilities {g}"
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-3, f"{device}: sibling leaked ({g} vs ref {r})"
    # Specifically verify sibling B did not flip to sibling A's preferred token 5.
    assert got[1][1] > 0.9 and ref[1][1] > 0.9, (device, got[1], ref[1])


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_eager_backend_fp16_run_is_finite_with_a_huge_dot(tmp_path, device):
    """--mode eager, --dtype float16: an unmasked score past 65,504 (the last token's query over an earlier key) gives
    the probabilities it gives in fp32, also where the device's attention kernel keeps fp16 scores (there every
    row with such a score was NaN, with or without a mask)."""
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS device unavailable")
    _huge_dot_llama(tmp_path)
    got = engine.EagerBackend(tmp_path, "float16", device).run(["t2 t3 t4"], [[5, 6]])[0]
    assert all(math.isfinite(v) for v in got), f"{device}: non-finite probabilities {got}"
    assert got[0] > 0.9, (device, got)  # (token 4 attends to token 3 alone: +4, token 5)


def test_fp16_sdpa_overflows_is_measured_per_device():
    """The probe behind the fp32 attention: never on the CPU; on MPS it says what the same attention call gives."""
    assert engine.fp16_sdpa_overflows("cpu") is False
    if not torch.backends.mps.is_available():
        pytest.skip("MPS device unavailable")
    q = torch.full((1, 1, 2, 16), 200.0, dtype=torch.float16, device="mps")
    v = torch.tensor([[4.0] * 16, [-4.0] * 16], dtype=torch.float16, device="mps")[None, None]
    nan = bool(F.scaled_dot_product_attention(q, q, v).isnan().any())
    assert engine.fp16_sdpa_overflows("mps") is nan
    assert not F.scaled_dot_product_attention(q.float(), q.float(), v.float()).isnan().any()  # (what fp32_sdpa runs)


@pytest.mark.parametrize("mode", ["eager", "mps"])
@pytest.mark.parametrize("dtype, device, overflows, fp32", [
    ("float16", "mps", True, True),     # a kernel that keeps fp16 scores: attention in fp32
    ("float16", "mps", False, False),   # a kernel that computes them in fp32 by itself: left as it is
    ("bfloat16", "mps", True, False),   # bf16 scores do not overflow
    ("float16", "cpu", True, False),    # the CPU is never asked
])
def test_fp16_attention_runs_in_fp32_where_the_mps_kernel_overflows(tmp_path, monkeypatch, mode, dtype, device,
                                                                    overflows, fp32):
    """An fp16 model on an MPS device whose attention kernel keeps fp16 scores (fp16_sdpa_overflows, forced here both
    ways so that the test does not depend on the GPU): every attention of its forwards gets fp32 queries, keys, values
    and mask, and the model stays fp16. In --mode eager and --mode mps alike; elsewhere nothing changes."""
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS device unavailable")
    cfg = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, max_position_embeddings=32, tie_word_embeddings=False,
                      pad_token_id=0, eos_token_id=1)
    torch.manual_seed(3)
    LlamaForCausalLM(cfg).eval().to(getattr(torch, dtype)).save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)
    monkeypatch.setattr(engine, "fp16_sdpa_overflows", lambda dev: overflows)
    be = (MPSBackend(tmp_path, dtype=dtype, shared=True, device=device) if mode == "mps"
          else engine.EagerBackend(tmp_path, dtype, device))
    assert be.model.config._attn_implementation == ("basal_sdpa_fp32" if fp32 else "sdpa")
    seen, sdpa = [], F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        seen.append((q.dtype, k.dtype, v.dtype, None if attn_mask is None else attn_mask.dtype))
        return sdpa(q, k, v, attn_mask=attn_mask, **kw)
    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    prompts, lids = ["t2 t3 t5", "t2 t3 t6", "t2 t4"], [5, 6, 7]
    ref = be.run(prompts, [lids] * 3)
    got = be.run_shared([(prompts, [lids] * 3)])[0] if mode == "mps" else ref
    assert seen, "no attention went through torch SDPA"
    want = torch.float32 if fp32 else getattr(torch, dtype)
    for q, k, v, m in seen:
        assert q == k == v == want and m in (None, torch.bool, want), (seen, want)
    assert be.model.dtype == getattr(torch, dtype)
    for r, g in zip(ref, got):
        assert all(math.isfinite(x) for x in g) and max(abs(a - b) for a, b in zip(r, g)) < 2e-2, (ref, got)


# ---------------------------------------------------------------------------
# 3. 8-bit / 4-bit StateCache kv_dequant FP16 overflow clamp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("keys", [True, False])
def test_kv_dequant_fp16_extrema_stays_finite_and_sdpa_is_finite(bits, keys):
    """FP16 extrema [-65504, 65504] and [0, 65504] clamp to finite FP16 on kv_dequant so SDPA never yields NaN."""
    H, T, D = 2, 16, 64
    x = torch.zeros((H, T, D), dtype=torch.float16)
    # Same group has both -65504 and +65504 (for both key channel groups and value token groups).
    x[:, 0, 0] = -65504.0
    x[:, 1, 0] = 65504.0
    x[:, 0, 1] = 65504.0
    # Also test [0, 65504] where 255 * fp16(65504/255) = 255 * 257 = 65535 > 65504.
    x[:, 2, 2] = 0.0
    x[:, 3, 2] = 65504.0
    x[:, 2, 3] = 65504.0

    y = kv_dequant(kv_quant(x, bits, keys), bits, keys)
    assert y.dtype == torch.float16 and y.shape == x.shape
    assert torch.isfinite(y).all(), f"bits={bits} keys={keys}: non-finite values in dequantized FP16 tensor"
    assert float(y.abs().max().item()) <= 65504.0

    # End-to-end StateCache round-trip + FP16 SDPA must stay completely finite.
    cache = StateCache(1 << 24, bits=bits)
    k_in = x.clone()
    v_in = x.clone()
    cache.put(b"fp16-extrema", [(k_in, v_in)])
    [(k_out, v_out)] = cache.get(b"fp16-extrema")
    assert torch.isfinite(k_out).all() and torch.isfinite(v_out).all()

    q = torch.full((1, H, 1, D), 1e-4, dtype=torch.float16)
    attn_out = F.scaled_dot_product_attention(q, k_out[None], v_out[None])
    assert torch.isfinite(attn_out).all(), f"bits={bits}: SDPA produced NaN/inf on dequantized FP16 KV"


# ---------------------------------------------------------------------------
# 4. Non-BF16 FP8 merged/rowwise linear FP32 accumulation + bias before cast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("as_cuda", [False, True])
def test_non_bf16_fp8_merged_and_rowwise_linears_preserve_257_minus_256(monkeypatch, out_dtype, as_cuda):
    """_linear_mfp8_q, LosslessMergedFP8Linear.forward_quantized, and rowfp8_mm keep FP32 through bias for non-BF16."""
    scaled_mm_calls = []

    def fail_if_scaled_mm_non_bf16(a, b, *, scale_a, scale_b, bias=None, out_dtype=torch.bfloat16, use_fast_accum=False):
        scaled_mm_calls.append((out_dtype, bias is not None))
        if out_dtype != torch.bfloat16:
            raise RuntimeError(f"row-wise _scaled_mm only supports bfloat16, got {out_dtype}")
        with torch._C.DisableTorchFunctionSubclass():
            out = (a.as_subclass(torch.Tensor).float() * scale_a.as_subclass(torch.Tensor).float()) @ (
                b.as_subclass(torch.Tensor).float() * scale_b.as_subclass(torch.Tensor).float()
            )
            if bias is not None:
                out = out + bias.as_subclass(torch.Tensor).float()
            return _FakeCudaTensor(out.to(out_dtype))

    monkeypatch.setattr(torch, "_scaled_mm", fail_if_scaled_mm_non_bf16)

    M, N, K = 4, 16, 32
    # Exact FP8 dot = 16 * 16 + 1 * 1 = 257.0 (exact in FP16/FP32, rounds to 256.0 if cast to BF16!).
    q_cpu = torch.zeros((M, K), dtype=torch.float32)
    q_cpu[:, :16] = 16.0
    q_cpu[:, 16] = 1.0
    q_fp8 = q_cpu.to(torch.float8_e4m3fn)

    w_cpu = torch.zeros((N, K), dtype=torch.float32)
    w_cpu[:, :17] = 1.0
    w_fp8 = w_cpu.to(torch.float8_e4m3fn)

    xs_cpu = torch.tensor(1.0, dtype=torch.float32)
    ws_col_cpu = torch.ones((1, N), dtype=torch.float32)
    bias_cpu = torch.full((N,), -256.0, dtype=out_dtype)

    wrap = _FakeCudaTensor if as_cuda else (lambda t: t)
    q_in = wrap(q_fp8)
    w_in = wrap(w_fp8)
    xs_in = wrap(xs_cpu)
    ws_in = wrap(ws_col_cpu)
    b_in = wrap(bias_cpu)

    want_biased = torch.full((M, N), 1.0, dtype=out_dtype)
    want_unbiased = torch.full((M, N), 257.0, dtype=out_dtype)

    # Reference: unmerged lean.linear on CPU
    fp8_mod = FP8Linear(w_fp8, torch.tensor(1.0), xs_cpu, bias_cpu)
    ref_lean = lean.linear(q_cpu.to(out_dtype), lean._params(fp8_mod))
    assert torch.equal(ref_lean, want_biased)

    # 1. llama_graph._linear_mfp8_q
    y_lg = _plain(llama_graph._linear_mfp8_q(q_in, w_in, ws_in, xs_in, b_in, out_dtype, (M, K), False))
    assert y_lg.dtype == out_dtype and torch.equal(y_lg, want_biased), f"_linear_mfp8_q got {y_lg[0, 0].item()}"
    y_lg_nb = _plain(llama_graph._linear_mfp8_q(q_in, w_in, ws_in, xs_in, None, out_dtype, (M, K), False))
    assert y_lg_nb.dtype == out_dtype and torch.equal(y_lg_nb, want_unbiased)

    # 2. llama_kernels.LosslessMergedFP8Linear.forward_quantized
    merged = llama_kernels.LosslessMergedFP8Linear(w_fp8, ws_col_cpu, xs_cpu, bias=bias_cpu)
    if as_cuda:
        merged.weight = w_in
        merged.weight_scale_col = ws_in
        merged.input_scale = xs_in
        merged.bias = torch.nn.Parameter(b_in, requires_grad=False)
    y_lk = _plain(merged.forward_quantized(q_in, out_dtype))
    assert y_lk.dtype == out_dtype and torch.equal(y_lk, want_biased), f"forward_quantized got {y_lk[0, 0].item()}"

    # 3. varloop_kernels.rowfp8_mm (padded to multiple of 16 rows)
    q_pad = torch.zeros((16, K), dtype=torch.float8_e4m3fn)
    q_pad[:M] = q_fp8
    s_pad = torch.ones((16, 1), dtype=torch.float32)
    y_vk = _plain(varloop_kernels.rowfp8_mm(wrap(q_pad), wrap(s_pad), w_in, ws_in, b_in, out_dtype, M, (M, N)))
    assert y_vk.dtype == out_dtype and torch.equal(y_vk, want_biased), f"rowfp8_mm got {y_vk[0, 0].item()}"
    y_vk_nb = _plain(varloop_kernels.rowfp8_mm(wrap(q_pad), wrap(s_pad), w_in, ws_in, None, out_dtype, M, (M, N)))
    assert y_vk_nb.dtype == out_dtype and torch.equal(y_vk_nb, want_unbiased)

    # Non-BF16 must never invoke BF16-only row-wise _scaled_mm.
    assert scaled_mm_calls == []

    # Verify BF16 CUDA still takes the fast cuBLAS _scaled_mm path with fused bias.
    if as_cuda:
        b_bf16 = _FakeCudaTensor(torch.full((N,), -256.0, dtype=torch.bfloat16))
        y_bf = _plain(varloop_kernels.rowfp8_mm(wrap(q_pad), wrap(s_pad), w_in, ws_in, b_bf16, torch.bfloat16, M, (M, N)))
        assert y_bf.dtype == torch.bfloat16 and torch.equal(y_bf, torch.full((M, N), 1.0, dtype=torch.bfloat16))
        assert scaled_mm_calls == [(torch.bfloat16, True)]


# ---------------------------------------------------------------------------
# 5. Biased W4A16 PackedU1A16Linear and Triton kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_u1_a16_packed_linear_preserves_bias_dtype_and_precision_cpu(dtype):
    """PackedU1A16Linear preserves exact FP16/FP32 bias (257.0 is not narrowed to BF16 256.0)."""
    K, N = 32, 16
    r_mat = u1_a16_triton.get_had16_3_matrix("cpu", dtype=torch.float32)
    # Zero weights: u8 nibble value 8 corresponds to (8 - 8) = 0.
    q_zero = torch.full((N, K // 2), (8 << 4) | 8, dtype=torch.uint8)
    s_zero = torch.ones((N, K // 32), dtype=torch.float16)
    bias = torch.full((N,), 257.0, dtype=dtype)

    mod = u1_a16_triton.PackedU1A16Linear(q_zero, s_zero, r_mat, bias=bias)
    assert mod.bias is not None and mod.bias.dtype == dtype
    assert float(mod.bias[0].item()) == 257.0

    x = torch.zeros((2, K), dtype=dtype)
    y = mod(x)
    assert y.dtype == dtype and torch.equal(y, torch.full((2, N), 257.0, dtype=dtype))


def test_u1_a16_triton_kernel_source_and_cuda_dispatch_fp32_bias(monkeypatch):
    """Both Triton W4A16 kernels store in Out_ptr.dtype.element_ty and u1_had16_w4a16_linear adds bias in FP32."""
    src = Path(u1_a16_triton.__file__).read_text(encoding="utf-8")
    assert "acc.to(tl.bfloat16)" not in src
    assert src.count("acc.to(Out_ptr.dtype.element_ty)") == 2

    # Exercise CUDA Triton dispatch for both skinny (m <= 8) and GEMM (m > 8) paths with mocked Triton launcher.
    recorded = []

    class FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(x_lo, x_hi, qweight_u8, scales_fp16, out, m, n, kp, *rest, **kw):
                recorded.append((self.name, out.dtype, m, n))
                # Write exact FP32 dot = 257.0 into out (narrowed to out.dtype, just like acc.to(Out_ptr.dtype.element_ty)).
                with torch._C.DisableTorchFunctionSubclass():
                    _plain(out).fill_(257.0)

            return launch

    fake_triton = types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)
    monkeypatch.setattr(u1_a16_triton, "HAS_TRITON", True)
    monkeypatch.setattr(u1_a16_triton, "triton", fake_triton)
    monkeypatch.setattr(u1_a16_triton, "_u1_w4a16_skinny_kernel", FakeKernel("skinny"), raising=False)
    monkeypatch.setattr(u1_a16_triton, "_u1_w4a16_gemm_kernel", FakeKernel("gemm"), raising=False)

    K, N = 32, 16
    r_mat = _FakeCudaTensor(u1_a16_triton.get_had16_3_matrix("cpu", dtype=torch.bfloat16))
    q_u8 = _FakeCudaTensor(torch.full((N, K // 2), (8 << 4) | 8, dtype=torch.uint8))
    scales = _FakeCudaTensor(torch.ones((N, K // 32), dtype=torch.float16))
    bias_fp16 = _FakeCudaTensor(torch.full((N,), -256.0, dtype=torch.float16))

    # Avoid real CUDA empty allocation inside u1_had16_w4a16_linear by wrapping torch.empty for fake cuda devices.
    orig_empty = torch.empty

    def fake_empty(shape, *, device=None, dtype=None, **kw):
        return _FakeCudaTensor(orig_empty(shape, dtype=dtype, **kw))

    monkeypatch.setattr(torch, "empty", fake_empty)

    for m, expected_kernel in ((2, "skinny"), (16, "gemm")):
        x = _FakeCudaTensor(torch.ones((m, K), dtype=torch.float16))

        # Biased: kernel output buffer must be FP32 so 257.0 + (-256.0) == 1.0 in FP16!
        y_b = _plain(u1_a16_triton.u1_had16_w4a16_linear(x, q_u8, scales, r_mat, bias=bias_fp16))
        assert recorded[-1] == (expected_kernel, torch.float32, m, N)
        assert y_b.dtype == torch.float16 and torch.equal(y_b, torch.full((m, N), 1.0, dtype=torch.float16))

        # Unbiased: kernel output buffer uses x.dtype directly (preserving FP16 257.0 without BF16 cast).
        y_nb = _plain(u1_a16_triton.u1_had16_w4a16_linear(x, q_u8, scales, r_mat, bias=None))
        assert recorded[-1] == (expected_kernel, torch.float16, m, N)
        assert y_nb.dtype == torch.float16 and torch.equal(y_nb, torch.full((m, N), 257.0, dtype=torch.float16))


# ---------------------------------------------------------------------------
# 6. TPU SwiGLU intermediate dtype rounding
# ---------------------------------------------------------------------------


def test_tpu_swiglu_rounds_gate_up_and_silu_matching_transformers(monkeypatch):
    """tpu_kernels.swiglu rounds gate, up, and silu(gate) to x.dtype before multiplying, matching LlamaMLP."""

    class _Arr:
        def __init__(self, t: torch.Tensor):
            self.t = t

        @property
        def dtype(self):
            return self.t.dtype

        def astype(self, dt):
            return _Arr(self.t.to(dt))

        def __add__(self, other):
            o = other.t if isinstance(other, _Arr) else other
            return _Arr(self.t + o)

        def __mul__(self, other):
            o = other.t if isinstance(other, _Arr) else other
            return _Arr(self.t * o)

    fake_jnp = types.SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        dot=lambda a, b, preferred_element_type=None, precision=None: _Arr(
            a.t.to(preferred_element_type or torch.float32) @ b.t.to(preferred_element_type or torch.float32)
        ),
    )
    fake_jax = types.SimpleNamespace(
        numpy=fake_jnp,
        lax=types.SimpleNamespace(Precision=types.SimpleNamespace(HIGHEST="highest")),
        nn=types.SimpleNamespace(sigmoid=lambda a: _Arr(torch.sigmoid(a.t))),
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.delitem(sys.modules, "basal.tpu_kernels", raising=False)
    import basal.tpu_kernels as tk

    # Case A: gate = 512.0 + 1.9375 -> rounds to bf16 512.0; up = 1.5 -> 768.0 (unrounded fp32 would yield 772.0!).
    x = torch.zeros((1, 16), dtype=torch.bfloat16)
    x[0, 0] = 4.0
    wg = torch.zeros((16, 16), dtype=torch.bfloat16)
    wg[0, 0] = 128.0
    bg = torch.zeros((16,), dtype=torch.bfloat16)
    bg[0] = 1.9375
    wu = torch.zeros((16, 16), dtype=torch.bfloat16)
    wu[0, 0] = 0.375
    bu = torch.zeros((16,), dtype=torch.bfloat16)

    # Case B: silu(0.75) in fp32 (0.50938) vs bf16 (0.5078125) * u (100.0) -> 50.75 vs 51.0.
    wg[0, 1] = 0.1875  # 4 * 0.1875 = 0.75
    wu[0, 1] = 25.0    # 4 * 25.0 = 100.0

    got = tk.swiglu(_Arr(x), _Arr(wg), _Arr(bg), _Arr(wu), _Arr(bu)).t

    # Exact Transformers LlamaMLP formula
    g_ref = F.linear(x, wg.t(), bg)
    u_ref = F.linear(x, wu.t(), bu)
    ref = F.silu(g_ref) * u_ref

    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref), f"swiglu drifted from LlamaMLP: got={got[0, :2].tolist()} ref={ref[0, :2].tolist()}"
    assert got[0, 0].item() == 768.0


def test_tpu_backend_bf16_swiglu_16_hidden_matches_transformers(tmp_path, monkeypatch):
    """End-to-end TPUBackend(dtype='bfloat16', platform='cpu') matches Transformers BF16 Llama on 16-hidden SwiGLU."""
    pytest.importorskip("jax")

    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        attention_bias=False,
        mlp_bias=True,
        rms_norm_eps=1e-12,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.model.embed_tokens.weight[1, 0] = 1.0
        m.model.layers[0].input_layernorm.weight.fill_(1.0)
        m.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
        m.model.layers[0].mlp.gate_proj.weight[0, 0] = 128.0
        m.model.layers[0].mlp.gate_proj.bias[0] = 1.9375
        m.model.layers[0].mlp.up_proj.weight[0, 0] = 0.375
        m.model.layers[0].mlp.down_proj.weight[1, 0] = 1.0
        m.model.layers[0].mlp.down_proj.bias[1] = -768.0
        m.model.norm.weight.fill_(1.0)
        m.lm_head.weight[2, 0] = 1.0
        m.lm_head.weight[3, 1] = 1.0
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)

    with torch.no_grad():
        lg = m(input_ids=torch.tensor([[1]])).logits[0, -1].double()
    ref = torch.softmax(lg[[2, 3]], -1).numpy()

    be = tpu.TPUBackend(tmp_path, "bfloat16", warm=False, platform="cpu")
    got = be.run(["t1"], [[2, 3]])[0]
    assert got[0] > 0.95 and ref[0] > 0.95
    np.testing.assert_allclose(got, ref, atol=1e-4)


# ---------------------------------------------------------------------------
# 7. TPU stack_params respects attention_bias and mlp_bias config flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attn_bias, mlp_bias",
    [(False, False), (None, None), (True, False), (False, True), (True, True)],
)
def test_tpu_stack_params_ignores_disabled_projection_biases(tmp_path, monkeypatch, attn_bias, mlp_bias):
    """tpu.model_config and stack_params only load biases enabled by attention_bias / mlp_bias (matching Transformers)."""
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))

    cfg = {
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 16,
        "intermediate_size": 16,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "max_position_embeddings": 32,
        "tie_word_embeddings": False,
    }
    if attn_bias is not None:
        cfg["attention_bias"] = attn_bias
    if mlp_bias is not None:
        cfg["mlp_bias"] = mlp_bias
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    c = tpu.model_config(tmp_path)
    want_attn = bool(attn_bias) if attn_bias is not None else False
    want_mlp = bool(mlp_bias) if mlp_bias is not None else False
    assert c["attention_bias"] is want_attn
    assert c["mlp_bias"] is want_mlp

    H = 16
    w = {
        "model.embed_tokens.weight": np.zeros((16, H), dtype=np.float32),
        "model.norm.weight": np.ones((H,), dtype=np.float32),
        "lm_head.weight": np.zeros((16, H), dtype=np.float32),
        "model.layers.0.input_layernorm.weight": np.ones((H,), dtype=np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.ones((H,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": np.zeros((H, H), dtype=np.float32),
        "model.layers.0.self_attn.k_proj.weight": np.zeros((H, H), dtype=np.float32),
        "model.layers.0.self_attn.v_proj.weight": np.zeros((H, H), dtype=np.float32),
        "model.layers.0.self_attn.o_proj.weight": np.zeros((H, H), dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": np.zeros((H, H), dtype=np.float32),
        "model.layers.0.mlp.up_proj.weight": np.zeros((H, H), dtype=np.float32),
        "model.layers.0.mlp.down_proj.weight": np.zeros((H, H), dtype=np.float32),
        # Inject stray non-zero biases for EVERY projection!
        "model.layers.0.self_attn.q_proj.bias": np.full((H,), 2.0, dtype=np.float32),
        "model.layers.0.self_attn.k_proj.bias": np.full((H,), 3.0, dtype=np.float32),
        "model.layers.0.self_attn.v_proj.bias": np.full((H,), 4.0, dtype=np.float32),
        "model.layers.0.self_attn.o_proj.bias": np.full((H,), 10.0, dtype=np.float32),
        "model.layers.0.mlp.gate_proj.bias": np.full((H,), 5.0, dtype=np.float32),
        "model.layers.0.mlp.up_proj.bias": np.full((H,), 6.0, dtype=np.float32),
        "model.layers.0.mlp.down_proj.bias": np.full((H,), 7.0, dtype=np.float32),
    }
    params = tpu.stack_params(w, c, dtype="float32")
    lay = params["layers"]
    if want_attn:
        assert np.all(lay["bo"][0] == 10.0)
        assert np.all(lay["bqkv"][0, :H] == 2.0)
    else:
        assert np.all(lay["bo"] == 0.0), "stray o_proj.bias was loaded despite attention_bias=False"
        assert np.all(lay["bqkv"] == 0.0), "stray q/k/v bias was loaded despite attention_bias=False"
    if want_mlp:
        assert np.all(lay["bg"][0] == 5.0) and np.all(lay["bu"][0] == 6.0) and np.all(lay["bd"][0] == 7.0)
    else:
        assert np.all(lay["bg"] == 0.0) and np.all(lay["bu"] == 0.0) and np.all(lay["bd"] == 0.0)


def test_tpu_stray_o_proj_bias_matches_transformers_from_pretrained(tmp_path, monkeypatch):
    """With attention_bias=False and a stray o_proj.bias in safetensors, Transformers ignores it and so does TPU."""
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))

    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        attention_bias=False,
        mlp_bias=False,
        rms_norm_eps=1e-6,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.model.embed_tokens.weight[1, 0] = 1.0
        m.model.layers[0].input_layernorm.weight.fill_(1.0)
        m.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
        m.model.norm.weight.fill_(1.0)
        m.lm_head.weight[2, 0] = 1.0
        m.lm_head.weight[3, 1] = 1.0
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)

    # Inject a huge stray o_proj.bias into model.safetensors (would flip winner to token 3 if loaded).
    from safetensors.torch import load_file

    sd = load_file(str(tmp_path / "model.safetensors"))
    sd["model.layers.0.self_attn.o_proj.bias"] = torch.tensor([0.0, 100.0] + [0.0] * 14, dtype=torch.float32)
    save_file(sd, str(tmp_path / "model.safetensors"))

    reloaded = LlamaForCausalLM.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        lg = reloaded(input_ids=torch.tensor([[1]])).logits[0, -1].double()
    ref = torch.softmax(lg[[2, 3]], -1).numpy()
    assert ref[0] > 0.95  # Transformers ignored stray o_proj.bias

    # Host-side check (always runs even without JAX)
    c = tpu.model_config(tmp_path)
    params = tpu.stack_params(tpu.checkpoint_tensors(tmp_path), c, dtype="float32")
    assert np.all(params["layers"]["bo"] == 0.0)

    # Full TPUBackend CPU execution when JAX is available
    if importlib.util.find_spec("jax") is not None:
        be = tpu.TPUBackend(tmp_path, "float32", warm=False, platform="cpu")
        got = be.run(["t1"], [[2, 3]])[0]
        np.testing.assert_allclose(got, ref, atol=1e-5)


# ---------------------------------------------------------------------------
# 8. MLXBackend._kernel_rows row-boundary probing
# ---------------------------------------------------------------------------


def test_mlx_kernel_rows_requires_3_inputs_and_contiguous_window():
    """_kernel_rows tests 3 independent inputs and verifies every row count in [lo, min(n, lo + 64)]."""
    mx = pytest.importorskip("mlx.core")

    be = MLXBackend.__new__(MLXBackend)
    be.mx = mx
    be.PROBE_ROWS = 128

    # Case 1: differs on rows < 16 ONLY on input key 2 (key 0 happens to match for all rows) -> must return 16, not 1.
    w1 = mx.ones((8, 16), dtype=mx.bfloat16)
    x_key0 = mx.random.normal((128, 16), key=mx.random.key(0)).astype(mx.bfloat16)
    mx.eval(x_key0)

    def flaky_on_other_inputs(y):
        r = y.shape[0]
        out = y @ w1.T
        if r < 16 and not bool(mx.array_equal(y, x_key0[:r]).item()):
            return out + mx.ones_like(out)
        return out

    got1 = be._kernel_rows(flaky_on_other_inputs, mx.zeros((4, 16), dtype=mx.bfloat16), w1, {"case": 1})
    assert got1 == 16, f"expected 16, got {got1}"

    # Case 2: non-monotone gap at r == 13 (passes at 1..12, 14..128) -> window check catches 13 and returns None.
    w2 = mx.ones((8, 16), dtype=mx.bfloat16)

    def gap_at_13(y):
        out = y @ w2.T
        return out + mx.ones_like(out) if y.shape[0] == 13 else out

    got2 = be._kernel_rows(gap_at_13, mx.zeros((4, 16), dtype=mx.bfloat16), w2, {"case": 2})
    assert got2 is None, f"expected None for non-monotone gap at 13, got {got2}"

    # Case 3: differs for EVERY r < PROBE_ROWS (same(r) only holds tautologically at PROBE_ROWS) -> must return None.
    w3 = mx.ones((8, 16), dtype=mx.bfloat16)

    def matches_only_at_probe_rows(y):
        out = y @ w3.T
        return out if y.shape[0] == be.PROBE_ROWS else out + mx.ones_like(out)

    got3 = be._kernel_rows(matches_only_at_probe_rows, mx.zeros((4, 16), dtype=mx.bfloat16), w3, {"case": 3})
    assert got3 is None, f"expected None when same(r) only holds at PROBE_ROWS, got {got3}"
    assert be._qmm_rows[list(be._qmm_rows)[-1]] is None

    # Case 4: matches from PROBE_ROWS - 1 onward -> returns PROBE_ROWS - 1.
    w4 = mx.ones((8, 16), dtype=mx.bfloat16)

    def matches_from_n_minus_1(y):
        out = y @ w4.T
        return out if y.shape[0] >= be.PROBE_ROWS - 1 else out + mx.ones_like(out)

    got4 = be._kernel_rows(matches_from_n_minus_1, mx.zeros((4, 16), dtype=mx.bfloat16), w4, {"case": 4})
    assert got4 == be.PROBE_ROWS - 1, f"expected {be.PROBE_ROWS - 1}, got {got4}"


def test_mlx_kernel_rows_bf16_llama_mlx_lm_bit_exact_36_cases(tmp_path):
    """On bf16 Llama (H=12, Hkv=2, D=64) under --mlx-forward mlx-lm, cached cuts < 16 match uncached bit-for-bit (0/36 differ)."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    torch.manual_seed(2)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=12 * 64,
        intermediate_size=1536,
        num_hidden_layers=2,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=64)

    plain = MLXBackend(tmp_path, forward="mlx-lm", packed=False)
    cached = MLXBackend(tmp_path, forward="mlx-lm", packed=False)
    cached.state_cache = StateCache(0.1 * 2**30)

    diffs = 0
    total = 0
    for cut in (2, 4, 6, 8, 12, 15):
        for tail in (4, 8, 12, 16, 20, 24):
            toks = [2 + ((i * 7 + cut * 3 + tail) % 60) for i in range(cut + tail)]
            lids = [10, 11, 12, 13]
            cached.state_cache = StateCache(0.1 * 2**30)
            ref = plain.run_shared([([toks], [lids])])[0][0]
            got = cached.run_shared([([toks], [lids], cut)])[0][0]
            total += 1
            if got != ref:
                diffs += 1
    assert total == 36
    assert diffs == 0, f"{diffs}/{total} cached cuts differed from uncached forward"
    # (the cuts ran through probed row counts. What a count is depends on the GPU, so none is expected here: 16 for
    # the (1536, 768) product on an M3, 1 on the M1 of GitHub's macOS runner. Whether a count is an underestimate:
    # test_mlx_kernel_rows_is_no_underestimate_at_any_row_count)
    assert cached.__dict__.get("_qmm_rows"), "the cut forwards probed no row counts"


def test_mlx_kernel_rows_is_no_underestimate_at_any_row_count():
    """_kernel_rows for the dense bf16 products of the Llama above, checked against every row count: from the count
    it gives on, no row count's rows differ from those at PROBE_ROWS. The probe itself looks at a dozen counts (its
    bisection) and the 64 above its result; an underestimate anywhere else would let a cut forward run at a row count
    whose bits are not the uncached forward's."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")
    be = MLXBackend.__new__(MLXBackend)
    be.mx = mx
    # (1,024 rows of the 4,096 the backend probes at: every count up to 4,096 takes 14 s on an M3 Pro and over a
    # minute on GitHub's macOS runner. At 4,096 the probe's count was the true one for all four products on both, on
    # three inputs: 16, 673, 673, 769 on the M3 Pro; 1, 337, 337, 769 on the runner)
    n = be.PROBE_ROWS = 1024
    for out_dims, in_dims in ((768, 768), (128, 768), (1536, 768), (768, 1536)):
        lin = nn.Linear(in_dims, out_dims, bias=False)
        lin.set_dtype(mx.bfloat16)
        fewest = be._kernel_rows(lambda y, lin=lin: lin(y), mx.zeros((4, in_dims), dtype=mx.bfloat16), lin["weight"],
                                 {"bias": False})
        if fewest is None:  # (no such count found: a cut forward then runs at the uncached row count)
            continue
        x = mx.random.normal((n, in_dims), key=mx.random.key(1000 + out_dims)).astype(mx.bfloat16)  # (not a probe input)
        ref = lin(x)
        mx.eval(ref)
        differ = [r for r in range(fewest, n + 1) if not bool(mx.array_equal(lin(x[:r]), ref[:r]).item())]
        assert not differ, (f"_kernel_rows gave {fewest} for ({out_dims}, {in_dims}), but {len(differ)} row counts "
                            f"from it on differ from {n} rows: {differ[:8]} .. {differ[-1]}")


# ---------------------------------------------------------------------------
# 9. DiskTier.close() runs final _tidy() after active readers exit
# ---------------------------------------------------------------------------


def test_disk_tier_close_tidies_corrupt_file_trashed_by_active_reader(tmp_path, monkeypatch):
    """A reader that catches corruption and calls _forget() after the writer exits still has its trash unlinked before close() returns."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    disk_dir = tmp_path / "disk"
    tier = state_disk.DiskTier(
        disk_dir, 1 << 20, "sig-close-tidy", cache.key, cache._blocks, lambda n, kv: None, torch.device("cpu")
    )

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 2.0))]
    assert tier.save(key, kv, toks)
    tier.flush()

    state_files = list(disk_dir.rglob("*.state"))
    assert len(state_files) == 1
    corrupt_path = state_files[0]
    # Corrupt payload bytes so _read raises ValueError -> load() calls _forget(key) -> appends to tier.trash.
    raw = bytearray(corrupt_path.read_bytes())
    raw[-1] ^= 0xFF
    corrupt_path.write_bytes(bytes(raw))

    in_read = threading.Event()
    release_read = threading.Event()
    orig_read = tier._read

    def paused_read(k, own):
        in_read.set()
        release_read.wait(timeout=5.0)
        return orig_read(k, own)

    monkeypatch.setattr(tier, "_read", paused_read)

    read_res = []
    t_load = threading.Thread(target=lambda: read_res.append(tier.load(key)))
    t_close = threading.Thread(target=tier.close)
    try:
        t_load.start()
        assert in_read.wait(timeout=5.0)

        t_close.start()
        # Wait until close() has joined the writer thread and is blocked waiting for the active reader.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if tier.closed and not tier.thread.is_alive():
                break
            time.sleep(0.005)
        assert tier.closed and not tier.thread.is_alive()

        # Let reader fail verification, append key to tier.trash, and exit.
        release_read.set()
        t_load.join(timeout=5.0)
        t_close.join(timeout=5.0)
        assert not t_load.is_alive() and not t_close.is_alive()
    finally:
        release_read.set()
        for t in (t_load, t_close):
            if t.is_alive():
                t.join(timeout=5.0)

    assert read_res == [None]
    assert tier.trash == []
    assert not corrupt_path.exists(), "corrupt state file was left behind on disk after close()"
    assert list(disk_dir.rglob("*.state")) == []

    # Reopen a fresh DiskTier and verify the corrupt file is gone across restart.
    tier2 = state_disk.DiskTier(
        disk_dir, 1 << 20, "sig-close-tidy", cache.key, cache._blocks, lambda n, kv: None, torch.device("cpu")
    )
    try:
        assert not tier2.has(key)
        assert tier2.stats()["disk_entries"] == 0
    finally:
        tier2.close()


# ---------------------------------------------------------------------------
# 10. DiskTier.save() and _write_one() cancel pending superseded writes
# ---------------------------------------------------------------------------


def test_disk_tier_save_replaces_cancels_pending_superseded_write(tmp_path, monkeypatch):
    """When K2 is already indexed on disk, save(K2, ..., replaces=K1) cancels a queued pending write for K1."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    disk_dir = tmp_path / "disk"
    tier = state_disk.DiskTier(
        disk_dir, 1 << 20, "sig-save-replaces-pending", cache.key, cache._blocks, lambda n, kv: None, torch.device("cpu")
    )
    try:
        toks0 = [90, 91, 92, 93]
        toks1 = [1, 2, 3, 4]
        toks2 = [1, 2, 3, 4, 5, 6, 7, 8]
        k0, k1, k2 = cache.key(toks0), cache.key(toks1), cache.key(toks2)
        kv4 = [(torch.ones(2, 4, 4), torch.ones(2, 4, 4))]
        kv8 = [(torch.ones(2, 8, 4), torch.ones(2, 8, 4))]

        # Write K2 to disk first so K2 is in self.entries.
        assert tier.save(k2, kv8, toks2)
        tier.flush()
        assert tier.has(k2)

        # Pause the writer inside a blocker write for K0 so K1 stays queued in self.pending.
        in_block = threading.Event()
        release_block = threading.Event()
        orig_write = tier._write

        def gated_write(d, name, kv, tokens):
            if list(tokens) == toks0:
                in_block.set()
                release_block.wait(timeout=5.0)
            return orig_write(d, name, kv, tokens)

        monkeypatch.setattr(tier, "_write", gated_write)
        try:
            assert tier.save(k0, kv4, toks0)
            assert in_block.wait(timeout=5.0)

            assert tier.save(k1, kv4, toks1)
            assert k1 in tier.pending
            # K2 is already indexed on disk: save(K2, replaces=K1) must cancel pending K1!
            assert tier.save(k2, kv8, toks2, replaces=k1)
            assert k1 in tier.cancelled
        finally:
            release_block.set()

        tier.flush()
        assert tier.has(k2)
        assert not tier.has(k1), "superseded pending K1 was still indexed after save(K2, replaces=K1)"
        assert sorted(p.name for p in disk_dir.rglob("*.state")) == sorted([tier._name(k0), tier._name(k2)])
    finally:
        tier.close()


def test_disk_tier_write_one_replaces_cancels_pending_superseded_write(tmp_path, monkeypatch):
    """When K2 finishes writing while superseded K1 is still pending behind it in the queue, _write_one cancels K1."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    disk_dir = tmp_path / "disk"
    tier = state_disk.DiskTier(
        disk_dir, 1 << 20, "sig-write-replaces-pending", cache.key, cache._blocks, lambda n, kv: None, torch.device("cpu")
    )
    try:
        toks0 = [80, 81, 82, 83]
        toks1 = [1, 2, 3, 4]
        toks2 = [1, 2, 3, 4, 5, 6, 7, 8]
        k0, k1, k2 = cache.key(toks0), cache.key(toks1), cache.key(toks2)
        kv4 = [(torch.ones(2, 4, 4), torch.ones(2, 4, 4))]
        kv8 = [(torch.ones(2, 8, 4), torch.ones(2, 8, 4))]

        in_block = threading.Event()
        release_block = threading.Event()
        orig_write = tier._write

        def gated_write(d, name, kv, tokens):
            if list(tokens) == toks0:
                in_block.set()
                release_block.wait(timeout=5.0)
            return orig_write(d, name, kv, tokens)

        monkeypatch.setattr(tier, "_write", gated_write)
        try:
            # Pause writer on K0, enqueue K2 ahead of K1, and attach replaces=K1 onto pending K2.
            assert tier.save(k0, kv4, toks0)
            assert in_block.wait(timeout=5.0)

            assert tier.save(k2, kv8, toks2)
            assert tier.save(k1, kv4, toks1)
            assert tier.save(k2, kv8, toks2, replaces=k1)  # records k1 in self.also[k2] while both are pending
            assert k1 in tier.pending and k2 in tier.pending
        finally:
            release_block.set()

        tier.flush()
        assert tier.has(k2)
        assert not tier.has(k1), "superseded pending K1 behind K2 was still written and indexed permanently"
        assert sorted(p.name for p in disk_dir.rglob("*.state")) == sorted([tier._name(k0), tier._name(k2)])
    finally:
        tier.close()


# ---------------------------------------------------------------------------
# 11. gdn_graph._linr preserves exact non-BF16 dot products on CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_gdn_linr_non_bf16_cuda_preserves_exact_257(monkeypatch, out_dtype):
    """gdn_graph._linr uses exact FP32 matmul for non-BF16 CUDA inputs instead of truncating via BF16 _scaled_mm."""
    calls = []

    def fake_scaled_mm(a, b, *, scale_a, scale_b, bias=None, out_dtype=torch.bfloat16, use_fast_accum=False):
        calls.append(out_dtype)
        if out_dtype != torch.bfloat16:
            raise RuntimeError(f"row-wise _scaled_mm only supports bfloat16, got {out_dtype}")
        with torch._C.DisableTorchFunctionSubclass():
            out = (a.as_subclass(torch.Tensor).float() * scale_a.as_subclass(torch.Tensor).float()) @ (
                b.as_subclass(torch.Tensor).float() * scale_b.as_subclass(torch.Tensor).float()
            )
            return _FakeCudaTensor(out.to(out_dtype))

    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)

    M, N, K = 4, 16, 32
    # Anchor amax = 448.0 on disjoint zero-weight/zero-activation lanes so sx == 1.0 and sw == 1.0 exactly.
    # Active lanes: 16 * 16.0 + 1 * 1.0 = 257.0 (exact in FP16/FP32, rounds to 256.0 if passed through BF16).
    x_cpu = torch.zeros((M, K), dtype=out_dtype)
    x_cpu[:, 0] = 448.0
    x_cpu[:, 1:17] = 16.0
    x_cpu[:, 17] = 1.0

    w_cpu = torch.zeros((N, K), dtype=torch.float32)
    w_cpu[:, 1:18] = 1.0
    w_cpu[:, 18] = 448.0
    wq, sw = gdn_graph.row_quantize(w_cpu)
    w_cuda = (_FakeCudaTensor(wq), _FakeCudaTensor(sw))

    y_cpu = gdn_graph._linr(x_cpu, (wq, sw))
    y_cuda = _plain(gdn_graph._linr(_FakeCudaTensor(x_cpu), w_cuda))
    want = torch.full((M, N), 257.0, dtype=out_dtype)

    assert y_cpu.dtype == out_dtype and torch.equal(y_cpu, want)
    assert y_cuda.dtype == out_dtype and torch.equal(y_cuda, want), f"got {y_cuda[0, 0].item()}, want 257.0"
    assert calls == []

    # Control: BF16 CUDA still routes through torch._scaled_mm with out_dtype=torch.bfloat16.
    y_bf = _plain(gdn_graph._linr(_FakeCudaTensor(x_cpu.to(torch.bfloat16)), w_cuda))
    assert y_bf.dtype == torch.bfloat16 and torch.equal(y_bf, torch.full((M, N), 256.0, dtype=torch.bfloat16))
    assert calls == [torch.bfloat16]


# ---------------------------------------------------------------------------
# 12. Metal SwiGLU intermediate projection & SiLU rounding (direct + Llama)
# ---------------------------------------------------------------------------


def test_metal_swiglu_and_swiglu_sep_round_projection_and_silu_matching_mlx():
    """mk.swiglu and mk.swiglu_sep match mlx_lm.models.activations.swiglu bit-for-bit across BF16, FP16, and mixed dtypes."""
    mx = pytest.importorskip("mlx.core")
    act = pytest.importorskip("mlx_lm.models.activations")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_kernels as mk

    # 1. BF16 biased (512 + 1.9375 -> 512.0; 256 + 0.75 -> 256.0) and unbiased (silu(0.75) * 100 -> 50.75, not 51.0).
    g_bf = mx.array([[512.0, 16.0, 0.75, 1.109375]], dtype=mx.bfloat16)
    u_bf = mx.array([[1.5, 256.0, 100.0, 100.0]], dtype=mx.bfloat16)
    gb_bf = mx.array([1.9375, 0.0, 0.0, 0.0], dtype=mx.bfloat16)
    ub_bf = mx.array([0.0, 0.75, 0.0, 0.0], dtype=mx.bfloat16)
    gu_bf = mx.concatenate([g_bf, u_bf], axis=-1)
    b_bf = mx.concatenate([gb_bf, ub_bf], axis=-1)

    got_bf_b = mk.swiglu(gu_bf, bias=b_bf)
    got_bf_sep_b = mk.swiglu_sep(g_bf, u_bf, g_bias=gb_bf, u_bias=ub_bf)
    ref_bf_b = act.swiglu(g_bf + gb_bf, u_bf + ub_bf)
    mx.eval(got_bf_b, got_bf_sep_b, ref_bf_b)
    assert bool(mx.array_equal(got_bf_b, ref_bf_b).item()), (got_bf_b.tolist(), ref_bf_b.tolist())
    assert bool(mx.array_equal(got_bf_sep_b, ref_bf_b).item()), (got_bf_sep_b.tolist(), ref_bf_b.tolist())
    assert got_bf_b[0, 0].item() == 768.0
    assert got_bf_b[0, 1].item() == 4096.0
    assert got_bf_b[0, 2].item() == 50.75

    got_bf_nb = mk.swiglu(gu_bf)
    got_bf_sep_nb = mk.swiglu_sep(g_bf, u_bf)
    ref_bf_nb = act.swiglu(g_bf, u_bf)
    mx.eval(got_bf_nb, got_bf_sep_nb, ref_bf_nb)
    assert bool(mx.array_equal(got_bf_nb, ref_bf_nb).item())
    assert bool(mx.array_equal(got_bf_sep_nb, ref_bf_nb).item())

    # 2. FP16 biased (256 + 3/32 -> 256.0; * 1.5 -> 384.0, not 384.25).
    g_16 = mx.array([[256.0, 0.75]], dtype=mx.float16)
    u_16 = mx.array([[1.5, 100.0]], dtype=mx.float16)
    gb_16 = mx.array([3.0 / 32.0, 0.0], dtype=mx.float16)
    ub_16 = mx.array([0.0, 0.0], dtype=mx.float16)
    got_16 = mk.swiglu(mx.concatenate([g_16, u_16], axis=-1), bias=mx.concatenate([gb_16, ub_16], axis=-1))
    got_16_sep = mk.swiglu_sep(g_16, u_16, g_bias=gb_16, u_bias=ub_16)
    ref_16 = act.swiglu(g_16 + gb_16, u_16 + ub_16)
    mx.eval(got_16, got_16_sep, ref_16)
    assert bool(mx.array_equal(got_16, ref_16).item())
    assert bool(mx.array_equal(got_16_sep, ref_16).item())
    assert got_16[0, 0].item() == 384.0

    # 3. Mixed-dtype swiglu_sep: FP16 gate (+ FP16 bias) with FP32 up bias promotes output to FP32 while keeping G_T=FP16.
    ub_32 = mx.array([0.5, 0.0], dtype=mx.float32)
    got_mix = mk.swiglu_sep(g_16, mx.array([[1.0, 100.0]], dtype=mx.float16), g_bias=gb_16, u_bias=ub_32)
    ref_mix = act.swiglu(g_16 + gb_16, mx.array([[1.0, 100.0]], dtype=mx.float16) + ub_32)
    mx.eval(got_mix, ref_mix)
    assert got_mix.dtype == mx.float32 and bool(mx.array_equal(got_mix, ref_mix).item())
    assert got_mix[0, 0].item() == 384.0


@pytest.mark.parametrize("case", ["bf16_biased", "bf16_unbiased", "fp16_biased"])
def test_metal_one_layer_llama_swiglu_rounding_matches_mlx_lm_and_basal(tmp_path, case):
    """End-to-end 1-layer Llama SwiGLU (BF16 biased, BF16 unbiased, FP16 biased) matches mlx-lm and basal on Metal."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    dtype = torch.float16 if case == "fp16_biased" else torch.bfloat16
    mlp_bias = case != "bf16_unbiased"
    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        attention_bias=False,
        mlp_bias=mlp_bias,
        rms_norm_eps=1e-12,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval().to(dtype)
    with torch.no_grad():
        for par in m.parameters():
            par.zero_()
        # 1-hot embedding of dim 64 -> RMSNorm produces 8.0 at coordinate 0.
        m.model.embed_tokens.weight[1, 0] = 1.0
        m.model.layers[0].input_layernorm.weight.fill_(1.0)
        m.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
        m.model.norm.weight.fill_(1.0)
        mlp = m.model.layers[0].mlp
        if case == "bf16_biased":
            mlp.gate_proj.weight[0, 0] = 64.0      # 8 * 64 = 512.0
            mlp.gate_proj.bias[0] = 1.9375         # bf16(512 + 1.9375) == 512.0 (unrounded FP32 -> 772.0)
            mlp.up_proj.weight[0, 0] = 0.1875      # 8 * 0.1875 = 1.5 -> swiglu = 768.0
            mlp.down_proj.weight[1, 0] = 1.0
            mlp.down_proj.bias[1] = -768.0
        elif case == "bf16_unbiased":
            # Channel 0: silu_bf16(0.75) * 100.0 = 50.75 (unrounded FP32 silu -> 51.0).
            mlp.gate_proj.weight[0, 0] = 0.09375   # 8 * 0.09375 = 0.75
            mlp.up_proj.weight[0, 0] = 12.5        # 8 * 12.5 = 100.0
            # Channel 1 cancels -50.75 exactly in BF16 (203 = 0xCB fits in 8 mantissa bits).
            mlp.gate_proj.weight[1, 0] = 2.0       # 8 * 2.0 = 16.0 -> silu(16.0) == 16.0
            mlp.up_proj.weight[1, 0] = -0.396484375  # 8 * (-203/512) = -3.171875 -> 16 * (-3.171875) = -50.75
            mlp.down_proj.weight[1, 0] = 16.0
            mlp.down_proj.weight[1, 1] = 16.0      # 16 * (50.75 - 50.75) = 0.0 vs 16 * (51.0 - 50.75) = +4.0
        else:
            mlp.gate_proj.weight[0, 0] = 32.0      # 8 * 32 = 256.0
            mlp.gate_proj.bias[0] = 3.0 / 32.0     # fp16(256 + 3/32) == 256.0 (unrounded FP32 * 1.5 -> 384.25)
            mlp.up_proj.weight[0, 0] = 0.1875      # 8 * 0.1875 = 1.5 -> swiglu = 384.0
            mlp.down_proj.weight[1, 0] = 16.0
            mlp.down_proj.bias[1] = -6144.0        # 16 * 384.0 - 6144.0 = 0.0 vs 16 * 384.25 - 6144.0 = +4.0
        m.lm_head.weight[2, 0] = 1.0
        m.lm_head.weight[3, 1] = 1.0
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)

    be_mlxlm = MLXBackend(tmp_path, forward="mlx-lm", packed=False)
    be_basal = MLXBackend(tmp_path, forward="basal", packed=False)
    be_metal = MLXBackend(tmp_path, forward="metal", packed=False)
    assert be_metal._metal

    p_mlxlm = be_mlxlm.run([[1]], [[2, 3]])[0]
    p_basal = be_basal.run([[1]], [[2, 3]])[0]
    p_metal = be_metal.run([[1]], [[2, 3]])[0]

    assert p_metal[0] > 0.99, f"{case}: Metal drifted from SwiGLU reference ({p_metal} vs mlx-lm={p_mlxlm})"
    assert max(abs(a - b) for a, b in zip(p_mlxlm, p_metal)) < 1e-4, (case, p_mlxlm, p_metal)
    assert max(abs(a - b) for a, b in zip(p_basal, p_metal)) < 1e-4, (case, p_basal, p_metal)


# ---------------------------------------------------------------------------
# 13. Metal RoPE biased projection rounding before rotation (direct + Llama)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dt_name, sub_ulp_bias", [("bfloat16", 3.984375), ("float16", 3.0 / 32.0)])
@pytest.mark.parametrize("traditional", [False, True])
def test_metal_rope_kernels_round_biased_projections_before_rotation(dt_name, sub_ulp_bias, traditional):
    """q_rope, qkv_rope, and kv_rope round (proj + bias) in projection dtype before rotating, matching mx.fast.rope."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_kernels as mk

    dt = getattr(mx, dt_name)
    T, H, Hkv, D = 4, 2, 1, 64
    rope = nn.RoPE(D, traditional=traditional, base=1000000.0)
    inv_f, trad = mk.rope_inv_freq(rope)
    pos = mx.array([0, 1, 2, 5], dtype=mx.int32)

    # Plant cancelling pair where sub_ulp_bias rounds away in dt (1024 + 3.984375 in bf16; 256 + 3/32 in fp16)
    # and the unrounded FP32 sum would change sign/magnitude after cos(1)*x0 - sin(1)*x1!
    x0_base = 1024.0 if dt_name == "bfloat16" else 256.0
    x1_base = 660.0 if dt_name == "bfloat16" else 164.5
    d0 = 0
    d1 = 1 if traditional else D // 2

    qkv = mx.random.normal((T, (H + 2 * Hkv) * D), key=mx.random.key(0)).astype(dt)
    qb = mx.random.normal(((H + 2 * Hkv) * D,), key=mx.random.key(1)).astype(dt)
    qkv_np = np.array(qkv.astype(mx.float32))
    qb_np = np.array(qb.astype(mx.float32))
    for head_off in (0, H * D, (H + Hkv) * D):
        qkv_np[:, head_off + d0] = x0_base
        qkv_np[:, head_off + d1] = x1_base
        qb_np[head_off + d0] = sub_ulp_bias
        qb_np[head_off + d1] = 0.0
    qkv = mx.array(qkv_np).astype(dt)
    qb = mx.array(qb_np).astype(dt)

    q0, k0, v0 = mx.split(qkv + qb, [H * D, (H + Hkv) * D], axis=-1)
    q_ref = rope(q0.reshape(T, H, 1, D), offset=pos).reshape(T, H, D)
    k_ref = rope(k0.reshape(T, Hkv, 1, D), offset=pos).reshape(T, Hkv, D)
    v_ref = v0.reshape(T, Hkv, D)

    for bhd in (False, True):
        qr = q_ref.transpose(1, 0, 2)[None] if bhd else q_ref
        kr = k_ref.transpose(1, 0, 2)[None] if bhd else k_ref
        vr = v_ref.transpose(1, 0, 2)[None] if bhd else v_ref

        q_out, k_out, v_out = mk.qkv_rope(qkv, pos, inv_f, H, Hkv, D, trad, bias=qb, bhd=bhd)
        kv_k, kv_v = mk.kv_rope(qkv[:, H * D :], pos, inv_f, Hkv, D, trad, bias=qb[H * D :], bhd=bhd)
        q_only = mk.q_rope(qkv[:, : H * D], pos, inv_f, H, D, trad, bias=qb[: H * D], bhd=bhd)
        mx.eval(q_out, k_out, v_out, kv_k, kv_v, q_only, qr, kr, vr)

        assert bool(mx.array_equal(q_out, qr).item()), (dt_name, traditional, bhd, "qkv_rope Q")
        assert bool(mx.array_equal(k_out, kr).item()), (dt_name, traditional, bhd, "qkv_rope K")
        assert bool(mx.array_equal(v_out, vr).item()), (dt_name, traditional, bhd, "qkv_rope V")
        assert bool(mx.array_equal(kv_k, kr).item()), (dt_name, traditional, bhd, "kv_rope K")
        assert bool(mx.array_equal(kv_v, vr).item()), (dt_name, traditional, bhd, "kv_rope V")
        assert bool(mx.array_equal(q_only, qr).item()), (dt_name, traditional, bhd, "q_rope Q")

    # FP16 + FP32 bias must still promote to FP32 without narrowing away the bias before rotation.
    if dt_name == "float16":
        qb32 = qb.astype(mx.float32)
        q_p, k_p, v_p = mk.qkv_rope(qkv, pos, inv_f, H, Hkv, D, trad, bias=qb32, bhd=False)
        q0p, k0p, v0p = mx.split(qkv + qb32, [H * D, (H + Hkv) * D], axis=-1)
        qr_p = rope(q0p.reshape(T, H, 1, D), offset=pos).reshape(T, H, D)
        kr_p = rope(k0p.reshape(T, Hkv, 1, D), offset=pos).reshape(T, Hkv, D)
        vr_p = v0p.reshape(T, Hkv, D)
        mx.eval(q_p, k_p, v_p, qr_p, kr_p, vr_p)
        assert q_p.dtype == mx.float32 and k_p.dtype == mx.float32 and v_p.dtype == mx.float32
        np.testing.assert_allclose(np.array(q_p), np.array(qr_p), atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(np.array(k_p), np.array(kr_p), atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(np.array(v_p), np.array(vr_p), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_layers", [1, 2])
def test_metal_biased_bf16_llama_two_token_rope_matches_mlx_lm_and_basal(tmp_path, num_layers):
    """On a 1- or 2-layer biased BF16 Llama with a 2-token prompt, Metal RoPE rounding matches mlx-lm and basal."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    cfg = LlamaConfig(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        attention_bias=True,
        mlp_bias=False,
        rms_norm_eps=1e-12,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    with torch.no_grad():
        for par in m.parameters():
            par.zero_()
        # Token 1 (pos 0) activates coord 0 -> rmsnorm = 8.0; token 2 (pos 1) activates coord 1 -> rmsnorm = 8.0.
        m.model.embed_tokens.weight[1, 0] = 1.0
        m.model.embed_tokens.weight[2, 1] = 1.0
        for ly in m.model.layers:
            ly.input_layernorm.weight.fill_(1.0)
            ly.post_attention_layernorm.weight.fill_(1.0)
        m.model.norm.weight.fill_(1.0)

        # Put the biased RoPE cancellation on layer 0 (exercises q_rope/kv_rope when num_layers=1 and qkv_rope when 2).
        a0 = m.model.layers[0].self_attn
        a0.k_proj.weight[0, 0] = 8.0          # pos 0: K[0] = 64.0 (pos 1: K = 0)
        a0.v_proj.weight[0, 0] = 2.0          # pos 0: V[0] = +16.0
        a0.v_proj.weight[0, 1] = -2.0         # pos 1: V[0] = -16.0
        # pos 1 query: Q[0] = 1024.0 + 3.984375 -> bf16 1024.0; Q[32] = 660.0.
        # At pos 1 (angle=1 rad): 1024*cos(1) - 660*sin(1) = -2.10 < 0 (attends token 2 -> V=-16),
        # whereas unrounded 1027.984*cos(1) - 660*sin(1) = +0.05 > 0 (attends token 1 -> V=+16, flipping winner!).
        a0.q_proj.weight[0, 1] = 128.0        # 8 * 128 = 1024.0
        a0.q_proj.bias[0] = 3.984375          # rounds away in BF16 (ULP at 1024 is 8.0)
        a0.q_proj.weight[32, 1] = 82.5        # 8 * 82.5 = 660.0
        a0.o_proj.weight[2, 0] = 1.0          # writes attention output into residual coord 2
        m.lm_head.weight[3, 2] = 1.0          # prefers positive (unrounded bug!)
        m.lm_head.weight[4, 2] = -1.0         # prefers negative (true BF16 RoPE)
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)

    be_mlxlm = MLXBackend(tmp_path, forward="mlx-lm", packed=False)
    be_basal = MLXBackend(tmp_path, forward="basal", packed=False)
    be_metal = MLXBackend(tmp_path, forward="metal", packed=False)
    assert be_metal._metal

    p_mlxlm = be_mlxlm.run([[1, 2]], [[3, 4]])[0]
    p_basal = be_basal.run([[1, 2]], [[3, 4]])[0]
    p_metal = be_metal.run([[1, 2]], [[3, 4]])[0]

    assert p_metal[1] > 0.99, f"num_layers={num_layers}: Metal RoPE reversed winner ({p_metal} vs mlx-lm={p_mlxlm})"
    assert max(abs(a - b) for a, b in zip(p_mlxlm, p_metal)) < 1e-4, (num_layers, p_mlxlm, p_metal)
    assert max(abs(a - b) for a, b in zip(p_basal, p_metal)) < 1e-4, (num_layers, p_basal, p_metal)
