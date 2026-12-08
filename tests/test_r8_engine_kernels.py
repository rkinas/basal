"""Regression tests for quantized linear FP32 bias precision, Metal fused add_rmsnorm residual
preservation, GraphBackend/DiskTier close and flush concurrency, MLX _uncut short-prefix padding
and pad-zero key-count probing, TPU null num_key_value_heads handling, and prepared NUL guards."""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import queue
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from basal import blockquant, fp8block, int8block, lean, llama_graph, llama_kernels, nvfp4, prepared, state_disk, tpu
from basal.engine import FP8Linear, GraphBackend, MLXBackend, StateCache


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
        if func in (torch._scaled_mm, getattr(torch.nn.functional, "scaled_mm", None)):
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


def _bf16_cancel_problem():
    """Dot product = 128*2 + 128*(1/128) = 257; bias = -256 -> true affine = 1.0 (bf16(257) = 256 -> 0 if narrowed)."""
    x = torch.ones((1, 256), dtype=torch.bfloat16)
    lin = torch.nn.Linear(256, 128, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight[:, :128] = 2.0
        lin.weight[:, 128:] = 1.0 / 128.0
        lin.bias.fill_(-256.0)
    return x, lin, 1.0


def _fp16_overflow_problem():
    """Dot product = 128*256*2 = 65536 (overflows fp16 > 65504); bias = -32768 -> true affine = 32768.0."""
    x = torch.full((1, 128), 256.0, dtype=torch.float16)
    lin = torch.nn.Linear(128, 128, bias=True, dtype=torch.float16)
    with torch.no_grad():
        lin.weight.fill_(2.0)
        lin.bias.fill_(-32768.0)
    return x, lin, 32768.0


# ---------------------------------------------------------------------------
# 1. Quantized linear layers retain FP32 dot product through bias addition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["bf16_cancel", "fp16_overflow"])
def test_quantized_linears_retain_fp32_before_bias_cpu(case):
    """BlockFP8Linear, Int8BlockLinear, NVFP4Linear, lean.linear, and llama_graph._linear keep FP32 through bias."""
    x, lin, want = _bf16_cancel_problem() if case == "bf16_cancel" else _fp16_overflow_problem()
    amax = float(x.float().abs().amax())
    expected = torch.full((1, 128), want, dtype=x.dtype)

    bf8 = fp8block.BlockFP8Linear.of(lin)
    bi8 = int8block.Int8BlockLinear.of(lin)
    nf4 = nvfp4.NVFP4Linear.of(lin, amax)

    # Also build a per-tensor FP8Linear to verify lean.linear & llama_graph._linear across all quantized types.
    ws = (lin.weight.float().abs().amax() / 448.0).clamp(min=1e-12)
    xs = torch.tensor(max(amax / 448.0, 1e-12), dtype=torch.float32)
    fp8_mod = FP8Linear((lin.weight.float() / ws).to(torch.float8_e4m3fn), ws, xs, lin.bias.detach().clone())

    for mod in (bf8, bi8, nf4):
        out_mod = mod(x)
        assert out_mod.dtype == x.dtype
        assert torch.equal(out_mod, expected), f"{type(mod).__name__} ({case}): got {out_mod[0, 0].item()}, want {want}"

        out_lean = lean.linear(x, lean._params(mod))
        assert out_lean.dtype == x.dtype
        assert torch.equal(out_lean, expected), f"lean.linear/{type(mod).__name__} ({case}): got {out_lean[0, 0].item()}"

        out_lg = llama_graph._linear(x, llama_graph._params(mod))
        assert out_lg.dtype == x.dtype
        assert torch.equal(out_lg, expected), f"llama_graph/{type(mod).__name__} ({case}): got {out_lg[0, 0].item()}"

    # Per-tensor FP8Linear on CPU also preserves FP32 through bias (note e4m3 quant of 1/128 vs 2.0 on bf16)
    if case == "fp16_overflow":
        out_fp8 = lean.linear(x, lean._params(fp8_mod))
        assert out_fp8.dtype == x.dtype and torch.equal(out_fp8, expected)


@pytest.mark.parametrize("case", ["bf16_cancel", "fp16_overflow"])
def test_block_linears_cuda_dispatch_requests_fp32_only_when_biased(monkeypatch, case):
    """On CUDA, BlockFP8Linear (including Hopper SM90) and Int8BlockLinear request FP32 Triton output when biased,
    and keep zero-overhead activation-dtype output (and SM90 fast path) when unbiased."""
    x, lin, want = _bf16_cancel_problem() if case == "bf16_cancel" else _fp16_overflow_problem()
    expected = torch.full((1, 128), want, dtype=x.dtype)

    bf8 = fp8block.BlockFP8Linear.of(lin)
    bi8 = int8block.Int8BlockLinear.of(lin)

    calls = []
    sm90_calls = []

    def fake_triton_op(op_name):
        def _op(q, s, w, ws, dtype):
            calls.append((op_name, dtype))
            return _FakeCudaTensor(blockquant.reference(_plain(q), _plain(s), _plain(w), _plain(ws), dtype))

        return _op

    def fake_sm90_op(x2, w, ws):
        sm90_calls.append(x2.dtype)
        q, s = fp8block.FORMAT.act_quant_ops(_plain(x2))
        return _FakeCudaTensor(blockquant.reference(q, s, _plain(w), _plain(ws), x2.dtype))

    monkeypatch.setattr(fp8block.FORMAT, "build", lambda: None)
    monkeypatch.setattr(int8block.FORMAT, "build", lambda: None)
    monkeypatch.setattr(fp8block, "act_quant", fp8block.FORMAT.act_quant_ops)
    monkeypatch.setattr(fp8block.FORMAT, "act_quant", fp8block.FORMAT.act_quant_ops)
    monkeypatch.setattr(int8block, "act_quant", int8block.FORMAT.act_quant_ops)
    monkeypatch.setattr(int8block.FORMAT, "act_quant", int8block.FORMAT.act_quant_ops)
    monkeypatch.setattr(fp8block, "sm90", lambda: True)
    monkeypatch.setattr(torch.ops.basal, "fp8_block_gemm", fake_triton_op("fp8"), raising=False)
    monkeypatch.setattr(torch.ops.basal, "int8_block_gemm", fake_triton_op("int8"), raising=False)
    monkeypatch.setattr(torch.ops.basal, "fp8_block_linear_sm90", fake_sm90_op, raising=False)

    xc = _FakeCudaTensor(x)

    # 1. Biased FP8 block linear on SM90 -> bypasses SM90 BF16 kernel, runs Triton with torch.float32!
    y_fp8 = fp8block.linear(xc, _FakeCudaTensor(bf8.weight), _FakeCudaTensor(bf8.weight_scale), _FakeCudaTensor(bf8.bias))
    assert _plain(y_fp8).dtype == x.dtype
    assert torch.equal(_plain(y_fp8), expected)
    assert calls[-1] == ("fp8", torch.float32)
    assert sm90_calls == []

    # 2. Unbiased FP8 block linear on SM90 -> zero-overhead path (SM90 for BF16, activation dtype for FP16)
    y_fp8_nb = fp8block.linear(xc, _FakeCudaTensor(bf8.weight), _FakeCudaTensor(bf8.weight_scale), None)
    assert _plain(y_fp8_nb).dtype == x.dtype
    if x.dtype == torch.bfloat16:
        assert sm90_calls == [torch.bfloat16]
    else:
        assert calls[-1] == ("fp8", torch.float16)

    # 3. Biased INT8 block linear -> requests torch.float32
    y_int8 = int8block.linear(xc, _FakeCudaTensor(bi8.weight), _FakeCudaTensor(bi8.weight_scale), _FakeCudaTensor(bi8.bias))
    assert _plain(y_int8).dtype == x.dtype
    assert torch.equal(_plain(y_int8), expected)
    assert calls[-1] == ("int8", torch.float32)

    # 4. Unbiased INT8 block linear -> keeps activation dtype
    y_int8_nb = int8block.linear(xc, _FakeCudaTensor(bi8.weight), _FakeCudaTensor(bi8.weight_scale), None)
    assert _plain(y_int8_nb).dtype == x.dtype
    assert calls[-1] == ("int8", x.dtype)

    # 5. VarLoopLlamaGraph biased block-FP8 down projection retains FP32 through bias addition
    from basal import varloop_graph

    src_lines = inspect.getsource(varloop_graph._layer_step)
    assert "fp8block.gemm(mid_q.reshape(-1, mid_q.shape[-1]), mid_s, w, ws, torch.float32) + b.float()" in src_lines
    xq, xs = fp8block.FORMAT.act_quant_ops(x)
    y_vl = (fp8block.gemm(xq, xs, bf8.weight, bf8.weight_scale, torch.float32) + bf8.bias.float()).to(x.dtype)
    assert torch.equal(y_vl, expected)


@pytest.mark.parametrize("case", ["bf16_cancel", "fp16_overflow"])
@pytest.mark.parametrize("use_v2", [True, False])
def test_nvfp4_cuda_dispatch_preserves_fp32_before_bias(monkeypatch, case, use_v2):
    """NVFP4 CUDA path (both F.scaled_mm and torch._scaled_mm fallback) preserves FP32 through bias addition."""
    x, lin, want = _bf16_cancel_problem() if case == "bf16_cancel" else _fp16_overflow_problem()
    amax = float(x.float().abs().amax())
    nf = nvfp4.NVFP4Linear.of(lin, amax)
    expected = torch.full((1, 128), want, dtype=x.dtype)

    mm_dtypes = []

    def fake_act_quant(x_in, inv_g):
        xp = _plain(x_in)
        M, K = xp.shape
        Mp = (M + 127) // 128 * 128
        qc, sc = nvfp4._act_ops(xp, _plain(inv_g))
        q_pad = torch.zeros((Mp, K // 2), dtype=torch.uint8)
        q_pad[:M] = qc
        return _FakeCudaTensor(q_pad), _FakeCudaTensor(nvfp4.swizzle(sc).view(torch.uint8))

    def _nvfp4_dot_fp32(a_packed, b_packed_t, sa_swiz, sb_swiz):
        q_u8 = _plain(a_packed).view(torch.uint8)
        w_u8 = _plain(b_packed_t).t().contiguous().view(torch.uint8)
        Mp, half_k = q_u8.shape
        K = half_k * 2
        N = w_u8.shape[0]
        sa = nvfp4.unswizzle(_plain(sa_swiz), Mp, K // nvfp4.BLOCK).float()
        sb = nvfp4.unswizzle(_plain(sb_swiz), N, K // nvfp4.BLOCK).float()
        xd = (nvfp4._values(nvfp4.unpack(q_u8)).view(Mp, K // nvfp4.BLOCK, nvfp4.BLOCK) * sa[..., None]).view(Mp, K)
        wd = (nvfp4._values(nvfp4.unpack(w_u8)).view(N, K // nvfp4.BLOCK, nvfp4.BLOCK) * sb[..., None]).view(N, K)
        return xd @ wd.t()

    def fake_f_scaled_mm(a, b, sa_list, ra, sb_list, rb, swizzle_a=None, swizzle_b=None, output_dtype=None):
        mm_dtypes.append(("v2", output_dtype))
        dot = _nvfp4_dot_fp32(a, b, sa_list[0], sb_list[0])
        out = (dot * _plain(sa_list[1])).to(output_dtype)
        return _FakeCudaTensor(out)

    def fake_legacy_scaled_mm(a, b, sa, sb, out_dtype=None):
        mm_dtypes.append(("legacy", out_dtype))
        dot = _nvfp4_dot_fp32(a, b, sa, sb).to(out_dtype)
        return _FakeCudaTensor(dot)

    monkeypatch.setattr(nvfp4, "act_quant", fake_act_quant)
    if use_v2:
        monkeypatch.setattr(torch.nn.functional, "scaled_mm", fake_f_scaled_mm)
    else:
        monkeypatch.delattr(torch.nn.functional, "scaled_mm", raising=False)
        monkeypatch.setattr(torch, "_scaled_mm", fake_legacy_scaled_mm)
    # Route torch.ops.basal.nvfp4_linear straight to the Python custom op body so _FakeCudaTensor runs on CPU.
    monkeypatch.setattr(torch.ops.basal, "nvfp4_linear", nvfp4._linear_cuda._init_fn)

    xc = _FakeCudaTensor(x)
    wc = _FakeCudaTensor(nf.weight)
    wsc = _FakeCudaTensor(nf.weight_scale)
    ac = _FakeCudaTensor(nf.alpha)
    igc = _FakeCudaTensor(nf.inv_g)
    bc = _FakeCudaTensor(nf.bias)

    # Biased -> must request FP32 from GEMM and produce exact affine result
    y = nvfp4.linear(xc, wc, wsc, ac, igc, bc)
    assert _plain(y).dtype == x.dtype
    assert torch.equal(_plain(y), expected), f"nvfp4 CUDA ({case}, v2={use_v2}): got {_plain(y)[0, 0].item()}"
    assert mm_dtypes[-1] == ("v2" if use_v2 else "legacy", torch.float32)

    # Unbiased -> zero overhead (v2 requests activation dtype directly)
    y_nb = nvfp4.linear(xc, wc, wsc, ac, igc, None)
    assert _plain(y_nb).dtype == x.dtype
    if use_v2:
        assert mm_dtypes[-1] == ("v2", x.dtype)


@pytest.mark.parametrize("case", ["bf16_cancel", "fp16_overflow"])
def test_llama_graph_fused_swiglu_fp8_block_down_preserves_fp32_before_bias(monkeypatch, case):
    """LlamaGraph._layer_step fused swiglu_fp8_block + fp8block.gemm keeps FP32 before adding down_proj.bias."""
    x, lin, want = _bf16_cancel_problem() if case == "bf16_cancel" else _fp16_overflow_problem()
    dt = x.dtype
    D = 128
    I = x.shape[-1]  # 256 for bf16_cancel, 128 for fp16_overflow
    down = fp8block.BlockFP8Linear.of(lin)

    # Build minimal _layer_step inputs where attention contributes 0, h stays 0, and swiglu_fp8_block outputs act_quant(x).
    mid_q, mid_s = fp8block.act_quant(x)
    monkeypatch.setattr(llama_kernels, "swiglu_fp8_block", lambda gu: (mid_q.reshape(1, 1, I), mid_s))

    gemm_dtypes = []
    orig_gemm = fp8block.gemm

    def spy_gemm(q, s, w, ws, out_dt):
        gemm_dtypes.append(out_dt)
        return orig_gemm(q, s, w, ws, out_dt)

    monkeypatch.setattr(fp8block, "gemm", spy_gemm)

    z_w = torch.zeros((D, D), dtype=dt)
    z_qkv = torch.zeros((3 * D, D), dtype=dt)
    z_gu = torch.zeros((2 * I, D), dtype=dt)
    P = {
        "ln1": torch.ones(D, dtype=dt),
        "ln2": torch.ones(D, dtype=dt),
        "qkv": (z_qkv, None),
        "o": (z_w, None),
        "gu": (z_gu, None),
        "down": llama_graph._params(down),
    }
    C = llama_graph.LlamaLayerC(heads=2, kv_heads=2, d=64, eps=1e-5, scale=64**-0.5, bidir=False)
    h = torch.zeros((1, 1, D), dtype=dt)
    cos = torch.ones((1, 1, 64), dtype=dt)
    sin = torch.zeros((1, 1, 64), dtype=dt)

    _, mlp_out = llama_graph._layer_step(h, None, P, C, cos, sin, None, None, None, None, {})
    assert mlp_out.dtype == dt
    assert torch.equal(mlp_out, torch.full((1, 1, D), want, dtype=dt)), (
        f"_layer_step fused block-FP8 down ({case}): got {mlp_out[0, 0, 0].item()}, want {want}"
    )
    assert gemm_dtypes == [torch.float32]

    # Without bias, gemm must request activation dtype dt directly.
    gemm_dtypes.clear()
    P_nb = dict(P, down=(down.weight, down.weight_scale, None))
    _, mlp_nb = llama_graph._layer_step(h, None, P_nb, C, cos, sin, None, None, None, None, {})
    assert mlp_nb.dtype == dt
    assert gemm_dtypes == [dt]


# ---------------------------------------------------------------------------
# 2. Metal add_rmsnorm preserves small residual h when r + bias cancels to 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dt_name", ["float16", "bfloat16", "float32"])
def test_metal_add_rmsnorm_preserves_small_residual_when_r_plus_bias_cancels(dt_name):
    """mk.add_rmsnorm adds r + bias in projection dtype BEFORE adding h so h = 2^-18 is not lost when r + bias == 0."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_kernels as mk

    dt = getattr(mx, dt_name)
    D = 64
    eps = 1e-12
    h = mx.full((2, D), 2.0**-18, dtype=dt)
    r = mx.full((2, D), 256.0, dtype=dt)
    b = mx.full((D,), -256.0, dtype=dt)
    w = mx.ones((D,), dtype=dt)

    h_out, x_norm = mk.add_rmsnorm(h, r, w, eps, bias=b)
    mx.eval(h_out, x_norm)

    ref_h = h + (r + b)
    ref_x = mx.fast.rms_norm(ref_h, w, eps)
    mx.eval(ref_h, ref_x)

    got_h_np = np.array(h_out.astype(mx.float32))
    ref_h_np = np.array(ref_h.astype(mx.float32))
    got_x_np = np.array(x_norm.astype(mx.float32))
    ref_x_np = np.array(ref_x.astype(mx.float32))

    assert np.all(got_h_np > 0.0), f"{dt_name}: small residual h=2^-18 was wiped out to {got_h_np[0, 0]}"
    np.testing.assert_allclose(got_h_np, ref_h_np, rtol=1e-5, atol=0.0)
    np.testing.assert_allclose(got_x_np, ref_x_np, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_metal_one_layer_llama_cancelling_o_proj_bias_matches_mlx_lm_and_basal(tmp_path, dtype):
    """On live Apple Silicon Metal, a 1-layer FP16/FP32 Llama with h=2^-18, o_proj=+256, bias=-256 matches mlx-lm and basal."""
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
        m.model.embed_tokens.weight[1, 0] = 2.0**-18
        m.model.layers[0].input_layernorm.weight.fill_(1.0)
        m.model.layers[0].self_attn.v_proj.bias.fill_(1.0)
        m.model.layers[0].self_attn.o_proj.weight[0, :].fill_(4.0)  # 64 * 4.0 = +256.0
        m.model.layers[0].self_attn.o_proj.bias[0] = -256.0
        m.model.layers[0].post_attention_layernorm.weight.fill_(1.0)
        m.model.norm.weight.fill_(1.0)
        m.lm_head.weight[3, 0] = 1.0
        m.lm_head.weight[2, 0] = 0.0
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path, vocab_size=16)

    be_mlxlm = MLXBackend(tmp_path, forward="mlx-lm", packed=False)
    be_basal = MLXBackend(tmp_path, forward="basal", packed=False)
    be_metal = MLXBackend(tmp_path, forward="metal", packed=False)
    assert be_metal._metal

    p_mlxlm = be_mlxlm.run([[1]], [[2, 3]])[0]
    p_basal = be_basal.run([[1]], [[2, 3]])[0]
    p_metal = be_metal.run([[1]], [[2, 3]])[0]

    # Token 3 must win decisively (not flip to 0.5 / 0.5!) and match both mlx-lm and basal.
    assert p_metal[1] > 0.7, f"{dtype}: Metal lost residual h, got {p_metal} (mlx-lm={p_mlxlm})"
    assert max(abs(a - b) for a, b in zip(p_mlxlm, p_metal)) < 1e-4, (dtype, p_mlxlm, p_metal)
    assert max(abs(a - b) for a, b in zip(p_basal, p_metal)) < 1e-4, (dtype, p_basal, p_metal)


# ---------------------------------------------------------------------------
# 3. GraphBackend.close() keeps cache.disk visible while disk.close() runs
# ---------------------------------------------------------------------------


def test_graph_backend_close_keeps_disk_visible_until_disk_close_completes(tmp_path, monkeypatch):
    """Concurrent be.close() and cache.close() threads both block until disk.close() releases FDs/flock, and
    be.state_cache.disk is None after be.close() completes."""
    be = GraphBackend.__new__(GraphBackend)
    be.dev = torch.device("cpu")
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-gb-close-race",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    cache.disk = tier
    be.state_cache = cache

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 2.0))]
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
    t_close_be1 = threading.Thread(target=be.close)

    be2_done = threading.Event()
    cache_close_done = threading.Event()
    observed = {}

    def close_be2():
        be.close()
        observed["be2_fds"] = list(tier.fds)
        observed["be2_disk"] = cache.disk
        be2_done.set()

    def close_cache():
        cache.close()
        observed["cache_fds"] = list(tier.fds)
        cache_close_done.set()

    t_close_be2 = threading.Thread(target=close_be2)
    t_close_cache = threading.Thread(target=close_cache)

    try:
        t_load.start()
        assert in_read.wait(timeout=5.0)

        t_close_be1.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if tier.closed and not tier.thread.is_alive():
                break
            time.sleep(0.01)
        assert tier.closed and not tier.thread.is_alive()
        assert cache.disk is tier, "cache.disk must stay visible while disk.close() is still running"
        assert tier.fds, "FDs must still be open while reader is active"

        t_close_be2.start()
        t_close_cache.start()

        assert not be2_done.wait(timeout=0.15), "concurrent be.close() returned before disk.close() finished!"
        assert not cache_close_done.wait(timeout=0.05), "concurrent cache.close() returned before disk.close() finished!"

        release_read.set()
        for t in (t_load, t_close_be1, t_close_be2, t_close_cache):
            t.join(timeout=5.0)
            assert not t.is_alive()
    finally:
        release_read.set()
        for t in (t_load, t_close_be1, t_close_be2, t_close_cache):
            if t.is_alive():
                t.join(timeout=5.0)

    assert be2_done.is_set() and cache_close_done.is_set()
    assert observed["be2_fds"] == [] and observed["be2_disk"] is None
    assert observed["cache_fds"] == []
    assert be.state_cache.disk is None

    # Verify flock was actually released (a fresh DiskTier acquires the lock immediately).
    tier2 = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-gb-close-race",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    tier2.close()


# ---------------------------------------------------------------------------
# 4. DiskTier flush/close race, oversize non-contiguous tensors, leaked also/cancelled
# ---------------------------------------------------------------------------


def test_disk_tier_flush_waits_for_inflight_close(tmp_path, monkeypatch):
    """DiskTier.flush() blocks until an in-flight close() finishes draining queued writes and closing FDs."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-flush-close-wait",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    in_write = threading.Event()
    release_write = threading.Event()
    orig_write = tier._write

    def slow_write(d, name, kv, tokens):
        in_write.set()
        release_write.wait(timeout=5.0)
        return orig_write(d, name, kv, tokens)

    monkeypatch.setattr(tier, "_write", slow_write)

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 5.0))]
    assert tier.save(key, kv, toks)
    assert in_write.wait(timeout=5.0)

    t_close = threading.Thread(target=tier.close)
    flush_done = threading.Event()
    observed = {}

    def do_flush():
        tier.flush()
        observed["writes"] = tier.writes
        observed["fds"] = list(tier.fds)
        flush_done.set()

    t_flush = threading.Thread(target=do_flush)
    try:
        t_close.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not tier.closed:
            time.sleep(0.005)
        assert tier.closed and tier.writes == 0

        t_flush.start()
        assert not flush_done.wait(timeout=0.15), "flush() returned while close() was still draining queued write!"

        release_write.set()
        t_close.join(timeout=5.0)
        t_flush.join(timeout=5.0)
    finally:
        release_write.set()
        for t in (t_close, t_flush):
            if t.is_alive():
                t.join(timeout=5.0)

    assert flush_done.is_set()
    assert observed["writes"] == 1
    assert observed["fds"] == []


def test_disk_tier_many_concurrent_flushes_racing_with_close_never_deadlock(tmp_path, monkeypatch):
    """17+ (> QUEUE=16) concurrent flush() callers racing with close() all complete cleanly without deadlocking."""
    # Part A: Deterministic race where 20 (> QUEUE=16) flushers race right after checking self.closed while close()
    # runs and the writer exits (in unfixed code, threads 17..20 deadlock permanently in queue.put(self._FLUSH)).
    cache_a = StateCache(1 << 20)
    cache_a.BLOCK = 4
    tier_a = state_disk.DiskTier(
        tmp_path / "disk_a",
        1 << 20,
        "sig-many-flush-det",
        cache_a.key,
        cache_a._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    n_det = tier_a.QUEUE + 4  # 20 > 16
    reached_put = threading.Barrier(n_det + 1)
    writer_exited = threading.Event()
    orig_put = tier_a.queue.put

    def gated_put(item, *a, **kw):
        blocking = kw.get("block", a[0] if a else True)
        if item is tier_a._FLUSH and blocking:
            try:
                reached_put.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
            writer_exited.wait(timeout=2.0)
        return orig_put(item, *a, **kw)

    monkeypatch.setattr(tier_a.queue, "put", gated_put)
    det_errors = []

    def det_flusher():
        try:
            tier_a.flush()
        except Exception as e:
            det_errors.append(e)

    det_threads = [threading.Thread(target=det_flusher, daemon=True) for _ in range(n_det)]
    for t in det_threads:
        t.start()
    try:
        # If flush() calls queue.put(_FLUSH) (unfixed), all 20 hit the barrier; then close() exits the writer and
        # releasing them overflows the dead queue. If flush() checks closed atomically under lock, they finish right away.
        try:
            reached_put.wait(timeout=0.3)
        except threading.BrokenBarrierError:
            pass
        tier_a.close()
        writer_exited.set()
        for t in det_threads:
            t.join(timeout=1.0)
    finally:
        writer_exited.set()
        if not tier_a.closed:
            tier_a.close()
        for t in det_threads:
            if t.is_alive():
                t.join(timeout=0.05)

    assert det_errors == []
    det_alive = [i for i, t in enumerate(det_threads) if t.is_alive()]
    assert det_alive == [], f"flush() callers deadlocked in queue.put after writer exited: {det_alive}"

    # Part B: Live unmocked race with 40 concurrent flushers while writer is busy and close() runs.
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-many-flush-race",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    in_write = threading.Event()
    release_write = threading.Event()
    orig_write = tier._write

    def slow_write(d, name, kv, tokens):
        in_write.set()
        release_write.wait(timeout=5.0)
        return orig_write(d, name, kv, tokens)

    monkeypatch.setattr(tier, "_write", slow_write)

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    kv = [(torch.ones(2, 8, 4), torch.ones(2, 8, 4))]
    assert tier.save(cache.key(toks), kv, toks)
    assert in_write.wait(timeout=5.0)

    n_flushers = 2 * tier.QUEUE + 8  # 40: 16 fill queue + 24 (> 16) wait, overflowing dead queue if writer exits
    errors = []

    def flusher():
        try:
            tier.flush()
        except Exception as e:
            errors.append(e)

    flush_threads = [threading.Thread(target=flusher, daemon=True) for _ in range(n_flushers)]
    t_close = threading.Thread(target=tier.close, daemon=True)
    try:
        for t in flush_threads:
            t.start()
        # Wait until queue is full of _FLUSH markers and extra flushers are waiting.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not tier.queue.full():
            time.sleep(0.005)
        assert tier.queue.full()
        time.sleep(0.05)

        t_close.start()
        time.sleep(0.05)
        release_write.set()

        t_close.join(timeout=2.0)
        for t in flush_threads:
            t.join(timeout=2.0)
    finally:
        release_write.set()
        if t_close.is_alive():
            t_close.join(timeout=1.0)
        for t in flush_threads:
            if t.is_alive():
                t.join(timeout=0.05)

    assert errors == []
    assert not t_close.is_alive(), "close() deadlocked with concurrent flushers"
    alive = [i for i, t in enumerate(flush_threads) if t.is_alive()]
    assert alive == [], f"flush() callers deadlocked: {alive}"
    assert tier.writes == 1 and tier.fds == []


def test_disk_tier_oversize_noncontiguous_tensors_save_and_reload(tmp_path):
    """DiskTier.save() oversize path copies non-contiguous/transposed tensors cleanly via .contiguous()."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-oversize-noncontig",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    try:
        # Shrink arena so the save takes the oversize path (size > arena.numel()).
        tier.arena = torch.empty(64, dtype=torch.uint8)
        toks = [1, 2, 3, 4, 5, 6, 7, 8]
        key = cache.key(toks)
        k_nc = torch.arange(2 * 8 * 4, dtype=torch.float32).reshape(8, 2, 4).transpose(0, 1)
        v_nc = (torch.arange(2 * 8 * 4, dtype=torch.float32) + 100.0).reshape(8, 2, 4).transpose(0, 1)
        assert not k_nc.is_contiguous() and not v_nc.is_contiguous()

        assert tier.save(key, [(k_nc, v_nc)], toks) is True
        tier.flush()
        assert tier.errors == 0 and tier.writes == 1 and tier.has(key)

        loaded = tier.load(key)
        assert loaded is not None
        [(lk, lv)], ltoks = loaded
        assert torch.equal(lk, k_nc.contiguous())
        assert torch.equal(lv, v_nc.contiguous())
        assert list(ltoks) == toks
    finally:
        tier.close()


def test_disk_tier_save_error_cleans_up_cancelled_and_also(tmp_path, monkeypatch):
    """Failed/dropped saves in both normal and oversize paths clean up cancelled and also so live entries are never deleted later."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk",
        1 << 20,
        "sig-save-cleanup",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    try:
        kv_small = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 2.0))]
        toks_live = [10, 11, 12, 13, 14, 15, 16, 17]
        live_key = cache.key(toks_live)
        assert tier.save(live_key, kv_small, toks_live)
        tier.flush()
        assert tier.has(live_key)

        # Case 1: Oversize save drops (queue.Full) after concurrent save(replaces=live_key) populated also & delete populated cancelled.
        orig_arena = tier.arena
        tier.arena = torch.empty(64, dtype=torch.uint8)
        toks_over = [20, 21, 22, 23, 24, 25, 26, 27]
        key_over = cache.key(toks_over)
        kv_over = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 3.0))]

        orig_put_nowait = tier.queue.put_nowait

        def fail_once_oversize(item):
            # Simulate concurrent caller queueing replaces=live_key and delete(key_over) while oversize copied outside lock
            tier.also.setdefault(key_over, set()).add(live_key)
            tier.cancelled.add(key_over)
            raise queue.Full

        monkeypatch.setattr(tier.queue, "put_nowait", fail_once_oversize)
        assert tier.save(key_over, kv_over, toks_over) is False
        assert key_over not in tier.pending
        assert key_over not in tier.cancelled, "oversize except leaked cancelled"
        assert key_over not in tier.also, "oversize except leaked also"

        # Case 2: Normal arena save drops (queue.Full) -> also/cancelled must be cleaned up too.
        tier.arena = orig_arena
        toks_norm = [30, 31, 32, 33, 34, 35, 36, 37]
        key_norm = cache.key(toks_norm)

        def fail_once_norm(item):
            tier.also.setdefault(key_norm, set()).add(live_key)
            tier.cancelled.add(key_norm)
            raise queue.Full

        monkeypatch.setattr(tier.queue, "put_nowait", fail_once_norm)
        assert tier.save(key_norm, kv_small, toks_norm) is False
        assert key_norm not in tier.pending
        assert key_norm not in tier.cancelled, "normal except leaked cancelled"
        assert key_norm not in tier.also, "normal except leaked also"

        # Now restore put_nowait, save both keys cleanly without replaces, and verify neither is cancelled and live_key survives!
        monkeypatch.setattr(tier.queue, "put_nowait", orig_put_nowait)
        assert tier.save(key_over, kv_over, toks_over) is True
        assert tier.save(key_norm, kv_small, toks_norm) is True
        tier.flush()
        assert tier.has(key_over), "key_over was erroneously trashed by leaked cancelled"
        assert tier.has(key_norm), "key_norm was erroneously trashed by leaked cancelled"
        assert tier.has(live_key), "unrelated live_key was deleted by leaked also"
    finally:
        tier.close()


# ---------------------------------------------------------------------------
# 5. MLXBackend._uncut ref <= 8 padding & pad == 0 key-count probe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cut", [4, 6])
def test_mlx_uncut_pads_ref_le_8_to_9_matching_uncached_basal(tmp_path, cut):
    """Inside _uncut with ref <= 8 on BF16 H=16, Hkv=2, D=64, attention pads to 9 just like uncached MLXForward."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16 * 64,
        intermediate_size=2 * 16 * 64,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for ly in m.model.layers:
            ly.self_attn.q_proj.weight.mul_(4.0)
            ly.self_attn.k_proj.weight.mul_(4.0)
    m.to(torch.bfloat16).save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    plain = MLXBackend(tmp_path, forward="basal", packed=False)
    cached = MLXBackend(tmp_path, forward="basal", packed=False)
    cached.state_cache = StateCache(0.1 * 2**30)

    prefix = [2, 3, 4, 5, 6, 7]  # P = 6 <= 8
    toks = [prefix + [8, 9], prefix + [10, 11]]
    lids = [[12, 13, 14, 15], [12, 13, 14, 15]]

    ref_kv = plain._prefix(prefix)
    got_kv = cached._state(prefix[:cut], len(prefix))
    if cut < len(prefix):
        got_kv = cached._prefix(prefix, got_kv, len(prefix))

    kv_drift = max(
        max(
            float(mx.max(mx.abs(a[0].astype(mx.float32) - b[0].astype(mx.float32))).item()),
            float(mx.max(mx.abs(a[1].astype(mx.float32) - b[1].astype(mx.float32))).item()),
        )
        for a, b in zip(ref_kv, got_kv)
    )
    assert kv_drift == 0.0, f"cut={cut}: cached KV drifted from uncached MLXForward by {kv_drift}"

    ref_p = plain.run_shared([(toks, lids)])[0]
    cached.state_cache = StateCache(0.1 * 2**30)
    got_p = cached.run_shared([(toks, lids, cut)])[0]
    assert got_p == ref_p, f"cut={cut}: cached probabilities drifted from uncached ({got_p} vs {ref_p})"


def test_mlx_uncut_pad_zero_probes_attn_key_dependence_and_pad_negative_skips(monkeypatch):
    """When pad == 0 inside _uncut, attention still probes key-count dependence (Gemma 4 full-prefix cut); pad < 0 skips safely."""
    mx = pytest.importorskip("mlx.core")

    be = MLXBackend.__new__(MLXBackend)
    be.mx = mx
    seen = []

    def key_dependent_sdpa(q, k, v, **kw):
        seen.append((q.shape[2], k.shape[2]))
        # Deliberately depend on key count k.shape[2] (simulating Gemma 4 D=256/512 unfused attention).
        return mx.full(q.shape, float(k.shape[2]), dtype=q.dtype)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", key_dependent_sdpa)
    q = mx.zeros((1, 4, 40, 16), dtype=mx.float32)
    k = mx.zeros((1, 2, 40, 16), dtype=mx.float32)
    v = mx.zeros((1, 2, 40, 16), dtype=mx.float32)

    # pad == 0: ref == k.shape[2] == 40
    with be._uncut(40, 40):
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.25, mask="causal")
    assert out.shape == q.shape
    assert len(be._attn_keys) == 1
    assert list(be._attn_keys.values()) == [True], "pad == 0 failed to probe key-count dependence!"
    assert seen[0] == (40, 40)

    # pad < 0: k.shape[2] > ref must bypass padding cleanly without raising.
    seen.clear()
    k_long = mx.zeros((1, 2, 50, 16), dtype=mx.float32)
    v_long = mx.zeros((1, 2, 50, 16), dtype=mx.float32)
    with be._uncut(40, 40):
        out_neg = mx.fast.scaled_dot_product_attention(q, k_long, v_long, scale=0.25, mask="causal")
    assert out_neg.shape == q.shape
    assert seen == [(40, 50)]


# ---------------------------------------------------------------------------
# 6. basal/tpu.py null num_key_value_heads and head_dim
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_val", [None, "omit"])
@pytest.mark.parametrize("hd_val", [None, "omit"])
def test_tpu_model_config_and_stack_params_handle_null_kv_heads_and_head_dim(tmp_path, monkeypatch, kv_val, hd_val):
    """tpu.model_config resolves explicit null or omitted num_key_value_heads and head_dim, and stack_params succeeds."""
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))

    cfg = {
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "max_position_embeddings": 128,
        "rms_norm_eps": None,
        "rope_theta": None,
    }
    if kv_val is None:
        cfg["num_key_value_heads"] = None
    if hd_val is None:
        cfg["head_dim"] = None
    (tmp_path / "config.json").write_text(json.dumps(cfg))

    c = tpu.model_config(tmp_path)
    assert c["heads"] == 4
    assert c["kv_heads"] == 4
    assert c["head_dim"] == 8
    assert c["eps"] == 1e-6
    assert c["theta"] == 10000.0

    # Verify stack_params builds properly with resolved kv_heads and head_dim.
    L, H, F = c["layers"], c["hidden"], c["ffn"]
    Q = c["heads"] * c["head_dim"]
    KV = c["kv_heads"] * c["head_dim"]
    w = {
        "model.embed_tokens.weight": np.ones((16, H), dtype=np.float32),
        "lm_head.weight": np.ones((16, H), dtype=np.float32),
        "model.norm.weight": np.ones((H,), dtype=np.float32),
    }
    for i in range(L):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        w[f"{p}.post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        w[f"{p}.self_attn.q_proj.weight"] = np.ones((Q, H), dtype=np.float32)
        w[f"{p}.self_attn.k_proj.weight"] = np.ones((KV, H), dtype=np.float32)
        w[f"{p}.self_attn.v_proj.weight"] = np.ones((KV, H), dtype=np.float32)
        w[f"{p}.self_attn.o_proj.weight"] = np.ones((H, Q), dtype=np.float32)
        w[f"{p}.mlp.gate_proj.weight"] = np.ones((F, H), dtype=np.float32)
        w[f"{p}.mlp.up_proj.weight"] = np.ones((F, H), dtype=np.float32)
        w[f"{p}.mlp.down_proj.weight"] = np.ones((H, F), dtype=np.float32)

    params = tpu.stack_params(w, c, dtype="float32")
    assert params["layers"]["wqkv"].shape == (L, H, Q + 2 * KV)
    assert params["layers"]["wo"].shape == (L, Q, H)


# ---------------------------------------------------------------------------
# 7. basal/prepared.py embedded NUL byte guards
# ---------------------------------------------------------------------------


def test_prepared_manifest_files_and_under_reject_embedded_nul_bytes(tmp_path, monkeypatch):
    """Crafted NUL bytes in manifest['files'], locate() spec, and _under() never crash os.path.realpath or Path.exists."""
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128}))
    env = dict(basal="3.0.0", torch="2.13.0", cuda=None, python="3.13", triton=None, gpu=None, capability=None)
    fields = prepared.key_fields(model_dir, "fast", env=env)
    k = prepared.key(fields)

    # 1. Manifest with embedded NUL in "files" must be rejected cleanly by _manifest_files and skipped by locate().
    bad_man = {"fields": fields, "key": k, "files": ["manifest.json", "evil\x00.bin"]}
    assert prepared._manifest_files(bad_man) is None

    shipped = model_dir / "prepared" / k
    shipped.mkdir(parents=True)
    (shipped / "manifest.json").write_text(json.dumps(bad_man))
    assert prepared.locate(model_dir, fields) is None

    # Fallback valid cache candidate is still found when the first candidate has NUL in manifest['files'].
    good = tmp_path / "cache" / k
    good.mkdir(parents=True)
    (good / "manifest.json").write_text(json.dumps({"fields": fields, "key": k, "files": ["manifest.json"]}))
    assert prepared.locate(model_dir, fields) == good

    # 2. spec containing a NUL byte must return None cleanly rather than raising ValueError from Path.exists().
    assert prepared.locate(model_dir, fields, spec=str(tmp_path / "bad\x00spec")) is None

    # 3. _under() with NUL bytes in path must never crash os.path.realpath and must confine inside root_real.
    root = tmp_path / "inductor_root"
    root.mkdir()
    root_real = os.path.realpath(root)
    for bad_path in (
        f"{root}/ab/cd\x00.py",
        "/builder/cache/ab/cd\x00.py",
        "ab/cd\x00.py",
        r"C:\builder\ab\cd\x00.py".replace(r"\x00", "\x00"),
        "\x00",
    ):
        out = prepared._under(bad_path, str(root))
        assert "\x00" not in out
        assert os.path.commonpath([root_real, os.path.realpath(out)]) == root_real

    # _under() with NUL in root raises a clean ValueError.
    with pytest.raises(ValueError, match="NUL"):
        prepared._under("/builder/ab/cd.py", str(root) + "\x00bad")
