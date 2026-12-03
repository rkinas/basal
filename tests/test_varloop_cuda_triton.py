"""CUDA / Triton numerical parity tests for 3.0.4 VarLoop kernels (#975, #979):
  - gemma4_rms (weighted & unweighted)
  - attn512_twoway (causal & two-way bidirectional prefix, D=256 and D=512, GQA)
  - workset_gqa_attn (causal, sliding window, and two-way bidirectional prefix, GQA)
  - grouped_moe_forward_fp8 vs grouped_moe_forward
  - u1_had16_w4a16_linear Triton BF16 vs PyTorch FP32 fallback
Skipped cleanly on CPU-only machines; executed on CUDA GPUs."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from basal import u1_a16_triton as u1a
from basal import varloop_kernels as vk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _ref_gemma4_rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * w.float() if w is not None else y).to(x.dtype)


@pytest.mark.parametrize("D", [64, 256, 512, 3840])
@pytest.mark.parametrize("with_w", [True, False])
def test_triton_gemma4_rms_parity(D, with_w):
    torch.manual_seed(1)
    x = torch.randn(3, 19, D, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0) if with_w else None
    got = vk.gemma4_rms(x, w, 1e-6)
    ref = _ref_gemma4_rms(x, w, 1e-6)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert float((got.float() - ref.float()).abs().max().item()) < 2e-2


@pytest.mark.parametrize("D", [256, 512])
@pytest.mark.parametrize("use_twl", [False, True])
def test_triton_attn512_twoway_parity(D, use_twl):
    torch.manual_seed(2)
    B, Hq, Hkv, L = 2, 8, 2, 97
    q = torch.randn(B, Hq, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    scale = D ** -0.5
    twl = torch.tensor([31, 65], device="cuda", dtype=torch.long) if use_twl else None

    got = vk.attn512_twoway(q, k, v, scale, twl=twl)

    i = torch.arange(L, device="cuda")
    causal = (i[:, None] >= i[None, :])[None].expand(B, L, L)
    if twl is not None:
        in_tw = (i[None, :, None] <= twl[:, None, None]) & (i[None, None, :] <= twl[:, None, None])
        mask = (causal | in_tw)[:, None]
    else:
        mask = causal[:, None]
    k_rep = k.repeat_interleave(Hq // Hkv, dim=1)
    v_rep = v.repeat_interleave(Hq // Hkv, dim=1)
    ref = F.scaled_dot_product_attention(q.float(), k_rep.float(), v_rep.float(), attn_mask=mask, scale=scale).to(torch.bfloat16)
    assert float((got.float() - ref.float()).abs().max().item()) < 2.5e-2


@pytest.mark.parametrize("window,use_twl", [(0, False), (32, False), (0, True)])
def test_triton_workset_gqa_attn_parity(window, use_twl):
    torch.manual_seed(3)
    B, Hq, Hkv, L, Mq, D = 2, 8, 2, 128, 37, 256
    q = torch.randn(B, Hq, Mq, D, device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16) * 0.3
    qpos = torch.stack([torch.sort(torch.randperm(L, device="cuda")[:Mq]).values for _ in range(B)])
    twl = torch.tensor([40, 85], device="cuda", dtype=torch.long) if use_twl else None
    scale = D ** -0.5

    got = vk.workset_gqa_attn(q, k, v, qpos, scale, window=window, twl=twl)

    kpos = torch.arange(L, device="cuda")[None, None, :]
    d = qpos[:, :, None] - kpos
    mask = d >= 0
    if window > 0:
        mask = mask & (d < window)
    if twl is not None:
        in_tw = (qpos[:, :, None] <= twl[:, None, None]) & (kpos <= twl[:, None, None])
        mask = mask | in_tw
    k_rep = k.repeat_interleave(Hq // Hkv, dim=1)
    v_rep = v.repeat_interleave(Hq // Hkv, dim=1)
    ref = F.scaled_dot_product_attention(q.float(), k_rep.float(), v_rep.float(), attn_mask=mask[:, None], scale=scale).to(torch.bfloat16)
    assert float((got.float() - ref.float()).abs().max().item()) < 2.5e-2


def test_triton_grouped_moe_fp8_parity():
    torch.manual_seed(4)
    M, E, K, D, I = 24, 8, 2, 128, 128
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
    gu = torch.randn(E, 2 * I, D, device="cuda", dtype=torch.bfloat16) * 0.08
    dn = torch.randn(E, D, I, device="cuda", dtype=torch.bfloat16) * 0.08
    idx = torch.randint(0, E, (M, K), device="cuda")
    w = F.softmax(torch.randn(M, K, device="cuda", dtype=torch.float32), dim=-1)

    dummy_exp = type("Exp", (), {"gate_up_proj": gu, "down_proj": dn})()
    fp8_exp = vk.FP8Experts.of(dummy_exp)
    ref = vk.grouped_moe_forward(x, idx, w, gu, dn)
    got = vk.grouped_moe_forward_fp8(x, idx, w, fp8_exp)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    rel = float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6))
    assert rel < 0.08


def test_triton_u1_a16_linear_vs_fp32_fallback():
    """#975: Triton bf16 W4A16 GEMM agrees closely with the algebraically equivalent fp32 PyTorch fallback."""
    torch.manual_seed(5)
    O, I = 256, 512
    r_mat = u1a.get_had16_3_matrix("cuda", torch.float32)
    w = torch.randn(O, I, device="cuda", dtype=torch.bfloat16) * 0.05
    q_u8, sc_h = u1a.pack_u1_had16_a16(w, r_mat)
    bias = torch.randn(O, device="cuda", dtype=torch.bfloat16) * 0.05
    x = torch.randn(2, 17, I, device="cuda", dtype=torch.bfloat16) * 0.5

    y_triton = u1a.u1_had16_w4a16_linear(x, q_u8.cuda(), sc_h.cuda(), r_mat, bias=bias)
    w_deq = u1a.dequant_u1_had16_a16_rows(q_u8.cuda(), sc_h.cuda(), r_mat, out_dtype=torch.float32)
    y_ref = F.linear(x.float(), w_deq, bias.float()).to(x.dtype)
    assert y_triton.shape == y_ref.shape and y_triton.dtype == x.dtype
    rel = float((y_triton.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6))
    assert rel < 1.5e-2
    assert math.isfinite(float(y_triton.float().abs().max().item()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_u1_a16_weight_fingerprint_identical_cpu_and_cuda(tmp_path, monkeypatch):
    """#1012: exact integer bit checksum produces identical fingerprints on CPU and CUDA (including multi-chunk BF16)."""
    import copy
    import json
    from basal import varloop_graph as vg
    from tests import test_varloop as tv

    # 1. Multi-chunk BF16 tensor (>16M elements) + FP16 + FP32 + uint8: exact bit equality CPU vs CUDA
    torch.manual_seed(1012)
    for dt, shape in (
        (torch.bfloat16, (4096, 4200)),  # 17,203,200 elements (> 16M chunk boundary)
        (torch.float16, (1024, 1024)),
        (torch.float32, (512, 512)),
        (torch.uint8, (256, 256)),
    ):
        t_cpu = torch.randint(0, 255, shape, dtype=torch.uint8) if dt == torch.uint8 else torch.randn(shape, dtype=dt)
        t_gpu = t_cpu.cuda()
        assert vg._tensor_exact_bit_summary(t_cpu) == vg._tensor_exact_bit_summary(t_gpu)

    # 2. Full VarLoopGemma4Graph fingerprint matches bit-identically between CPU and CUDA
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    md, model_cpu, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m_fp", n_layers=8, D=64, awaken=True, seed=1012)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    model_cpu = model_cpu.to(torch.bfloat16)
    model_gpu = copy.deepcopy(model_cpu).cuda()

    g_cpu = vg.VarLoopGemma4Graph(model_cpu, md, num_passes=2, merge=True)
    g_gpu = vg.VarLoopGemma4Graph(model_gpu, md, num_passes=2, merge=True)
    assert g_cpu.u1_a16_stats["weight_fingerprint"] == g_gpu.u1_a16_stats["weight_fingerprint"]
