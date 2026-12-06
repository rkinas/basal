"""GPU parity of the fused Llama / Bielik layer kernels (basal/llama_kernels.py) against the PyTorch fallback each op
runs off CUDA: residual add + RMSNorm (bf16 and static FP8), split QKV / KV / Q + RoPE, SwiGLU (bf16, static FP8,
1 x 128 block FP8), LosslessMergedFP8Linear's GEMM and the row-chunked per-row FP8 GEMM. M = 1, 16 and 2048 rows at
Bielik shapes (hidden 4096 and 1536, intermediate 14336 and 8960). Skipped without a CUDA GPU."""
import pytest
import torch

from basal import llama_kernels as lk
from basal.engine import FP8Linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

DEV = "cuda"
BF16, E4M3 = torch.bfloat16, torch.float8_e4m3fn
ROWS = (1, 16, 2048)
HIDDEN = (4096, 1536)  # Bielik 11B; Bielik 1.5B (below its power-of-two tile: masked tail)
INTER = (14336, 8960)  # Bielik 11B, 1.5B: multiples of 128, the block-FP8 kernel's tiles
HEADS = [(32, 8, 128), (12, 2, 128)]  # (query heads, key / value heads, head size): Bielik 11B (GQA 4), 1.5B (GQA 6)
BATCH = {1: (1, 1), 16: (2, 8), 2048: (2, 1024)}  # M rows as [B, L]


def _codes(q):
    """e4m3 values -> ordered integers: neighbouring e4m3 values differ by 1 (+0 and -0 are both 0)."""
    b = q.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 127), b & 127)


def _assert_fp8_close(got, ref, frac=1e-3):
    """At most one e4m3 step apart everywhere, and apart at all in at most `frac` of the values."""
    d = (_codes(got.cpu()) - _codes(ref.cpu())).abs()
    assert int(d.max()) <= 1
    assert float((d > 0).float().mean()) <= frac


def _rms_inputs(M, D, res):
    torch.manual_seed(M + D)
    h = torch.randn(1, M, D, device=DEV, dtype=BF16) * 2
    r = torch.randn(1, M, D, device=DEV, dtype=BF16) if res else None
    w = (1 + 0.2 * torch.randn(D, device=DEV)).to(BF16)
    return h, r, w


def _cpu(t):
    return None if t is None else t.cpu()


@pytest.mark.parametrize("res", [True, False])
@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_add_rmsnorm(M, D, res):
    """Residual add + RMSNorm (and RMSNorm alone, res None): the residual sum bit-identical, the normalised rows
    within two bf16 ulps."""
    h, r, w = _rms_inputs(M, D, res)
    ho, x = lk.add_rmsnorm(h, r, w, 1e-5)
    ho_ref, x_ref = lk.add_rmsnorm(h.cpu(), _cpu(r), w.cpu(), 1e-5)
    assert x.shape == h.shape and x.dtype == BF16
    assert torch.equal(ho.cpu(), ho_ref)  # one fp32 add rounded once to bf16 on both sides
    # the fp32 sum of squares reduced in another order flips a rare normalised value by one bf16 ulp before the bf16
    # product with w: at most two ulps (2^-6 relative)
    torch.testing.assert_close(x.float().cpu(), x_ref.float(), rtol=2e-2, atol=1e-5)


@pytest.mark.parametrize("res", [True, False])
@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_add_rmsnorm_fp8(M, D, res):
    """Residual add + RMSNorm + static per-tensor FP8 (values past 3 saturate at 448)."""
    h, r, w = _rms_inputs(M, D, res)
    xs = torch.tensor(3.0 / 448, device=DEV)
    ho, q = lk.add_rmsnorm_fp8(h, r, w, 1e-5, xs)
    ho_ref, q_ref = lk.add_rmsnorm_fp8(h.cpu(), _cpu(r), w.cpu(), 1e-5, xs.cpu())
    assert q.shape == h.shape and q.dtype == E4M3
    assert torch.equal(ho.cpu(), ho_ref)
    # the same bf16 normalised values but for rare one-ulp flips (see test_add_rmsnorm), each moving its e4m3 value
    # by at most one step
    _assert_fp8_close(q, q_ref)


def _rope(B, L, D, seed):
    """cos / sin [B, L, D] in bf16 at random positions, as LlamaGraph builds them (fp32 tables, rope_theta 1e6)."""
    g = torch.Generator().manual_seed(seed)
    inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    f = torch.randint(0, 32768, (B, L), generator=g)[..., None].float() * inv
    e = torch.cat([f, f], -1)
    return e.cos().to(BF16).to(DEV), e.sin().to(BF16).to(DEV)


@pytest.mark.parametrize("H, Hkv, D", HEADS)
@pytest.mark.parametrize("M", ROWS)
def test_qkv_kv_and_q_rope(M, H, Hkv, D):
    """Split QKV + RoPE, split KV + RoPE and Q-only RoPE: q and k equal the fallback's rotation of the same bf16
    values in fp32 rounded once, v is copied."""
    B, L = BATCH[M]
    torch.manual_seed(M + H)
    qkv = torch.randn(B, L, (H + 2 * Hkv) * D, device=DEV, dtype=BF16)
    cos, sin = _rope(B, L, D, M)
    c32, s32 = cos.float().cpu(), sin.float().cpu()
    q, k, v = lk.qkv_rope(qkv, cos, sin, H, Hkv, D)
    q32, k32, v32 = lk.qkv_rope(qkv.float().cpu(), c32, s32, H, Hkv, D)
    assert q.shape == (B, L, H, D) and k.shape == v.shape == (B, L, Hkv, D)
    # the kernel rotates in fp32 and rounds once to bf16: half a bf16 ulp (2^-8 relative) from the fp32 fallback
    tol = dict(rtol=8e-3, atol=1e-5)
    torch.testing.assert_close(q.float().cpu(), q32, **tol)
    torch.testing.assert_close(k.float().cpu(), k32, **tol)
    assert torch.equal(v.cpu(), v32.to(BF16))
    kv = qkv[..., H * D:].contiguous()
    k2, v2 = lk.kv_rope(kv, cos, sin, Hkv, D)
    torch.testing.assert_close(k2.float().cpu(), lk.kv_rope(kv.float().cpu(), c32, s32, Hkv, D)[0], **tol)
    assert torch.equal(v2.cpu(), v.cpu())
    qq = qkv[..., : H * D].contiguous()
    torch.testing.assert_close(lk.q_rope(qq, cos, sin, H, D).float().cpu(),
                               lk.q_rope(qq.float().cpu(), c32, s32, H, D), **tol)


@pytest.mark.parametrize("I", INTER)
@pytest.mark.parametrize("M", ROWS)
def test_swiglu(M, I):
    """SiLU(gate) * up in bf16: the kernel rounds SiLU and the product to bf16 as the fallback does."""
    torch.manual_seed(M + I)
    gu = torch.randn(1, M, 2 * I, device=DEV, dtype=BF16)
    y = lk.swiglu(gu)
    assert y.shape == (1, M, I) and y.dtype == BF16
    # Triton's sigmoid and torch's SiLU differ by a few fp32 ulps: a rare SiLU value one bf16 ulp off, at most two
    # ulps after the product
    torch.testing.assert_close(y.float().cpu(), lk.swiglu(gu.cpu()).float(), rtol=2e-2, atol=1e-5)


@pytest.mark.parametrize("I", INTER)
@pytest.mark.parametrize("M", ROWS)
def test_swiglu_fp8(M, I):
    """SiLU(gate) * up + static per-tensor FP8 (values past 2 saturate)."""
    torch.manual_seed(M + I)
    gu = torch.randn(1, M, 2 * I, device=DEV, dtype=BF16)
    xs = torch.tensor(2.0 / 448, device=DEV)
    q = lk.swiglu_fp8(gu, xs)
    assert q.shape == (1, M, I) and q.dtype == E4M3
    # the kernel keeps SiLU(gate) * up in fp32, so the fallback runs on the same values in fp32 (exact: bf16 is a subset
    # of fp32); a few fp32 ulps of SiLU move a rare value one e4m3 step
    _assert_fp8_close(q, lk.swiglu_fp8(gu.float().cpu(), xs.cpu()))


@pytest.mark.parametrize("I", INTER)
@pytest.mark.parametrize("M", ROWS)
def test_swiglu_fp8_block(M, I):
    """SiLU(gate) * up + 1 x 128 block FP8 (each tile's own amax / 448 scale), against fp8block.act_quant's maths."""
    torch.manual_seed(M + I)
    gu = torch.randn(1, M, 2 * I, device=DEV, dtype=BF16)
    q, s = lk.swiglu_fp8_block(gu)
    q_ref, s_ref = lk.swiglu_fp8_block(gu.float().cpu())  # fp32 for the reason in test_swiglu_fp8
    assert q.shape == (1, M, I) and q.dtype == E4M3 and s.shape == (M, I // 128) and s.dtype == torch.float32
    # SiLU (a few fp32 ulps) and Triton's approximate division in amax / 448 (2 ulps): scales to 1e-5
    torch.testing.assert_close(s.cpu(), s_ref, rtol=1e-5, atol=0)
    _assert_fp8_close(q, q_ref)


@pytest.mark.parametrize("M", ROWS)
def test_lossless_merged_fp8_gemm(M):
    """LosslessMergedFP8Linear (Bielik 11B's q / k / v with three weight scales, a bias) on an FP8 input: cuBLAS's
    per-row x per-column scaled GEMM (rows padded to 16) against the fallback's fp32 product of the dequantised
    operands."""
    torch.manual_seed(7)
    xs = torch.tensor(0.02)
    mods = []
    for n, mult in ((4096, 0.02), (1024, 0.3), (1024, 0.005)):
        w = torch.randn(n, 4096) * mult
        ws = (w.abs().amax() / 448.0).clamp_min(1e-12)
        mods.append(FP8Linear((w / ws).clamp(-448.0, 448.0).to(E4M3), ws, xs, torch.randn(n) * 0.1))
    merged = lk.LosslessMergedFP8Linear.from_fp8_linears(mods)
    q = (torch.randn(1, M, 4096) * 2 / xs).clamp(-448.0, 448.0).to(E4M3)  # an input cast with the static scale
    ref = merged.forward_quantized(q, BF16).float()
    got = merged.to(DEV).forward_quantized(q.to(DEV), BF16)
    assert got.shape == (1, M, 6144) and got.dtype == BF16
    # cuBLAS's fast FP8 accumulation and the bf16 output against fp32 products (as test_fp8block's SM90 comparison)
    err = (got.float().cpu() - ref).abs().max()
    assert err <= 2e-2 * ref.abs().max()


def test_row_chunked_fp8_gemm_equals_one_gemm():
    """basal::llama_scaled_mm_rows (the per-row FP8 GEMM in L2-sized row chunks, installed on sm_12x only): the
    chunks give the product of one GEMM, bit-identical on sm_12x as its docstring says."""
    torch.manual_seed(3)
    M, K, N = 2048, 4096, 6144
    a = (torch.randn(M, K, device=DEV) * 64).clamp(-448.0, 448.0).to(E4M3)
    w = (torch.randn(N, K, device=DEV) * 64).clamp(-448.0, 448.0).to(E4M3)
    sa = torch.rand(M, 1, device=DEV) * 1e-3 + 1e-4
    sb = torch.rand(1, N, device=DEV) * 1e-3 + 1e-4
    bias = torch.randn(N, device=DEV, dtype=BF16)
    assert len(lk._fp8_row_split(M, 512)) == 4
    one = lk._llama_scaled_mm_rows(a, w.t(), sa, sb, bias, BF16, True, 0)
    chunked = lk._llama_scaled_mm_rows(a, w.t(), sa, sb, bias, BF16, True, 512)
    if torch.cuda.get_device_capability()[0] == 12:
        assert torch.equal(chunked, one)
    else:  # (other GPUs never take the chunks; cuBLAS may pick another kernel for fewer rows)
        assert (chunked.float() - one.float()).abs().max() <= 2e-2 * one.float().abs().max()


def test_fp8_quantisers_keep_a_nan_activation_nan():
    """A NaN activation: the fallbacks give a NaN code (their clamp keeps it; block FP8: the block's scale and codes are
    NaN, as fp8block.act_quant's amax gives), while the kernels' tl.maximum / tl.minimum turned it into -448, a finite
    code, and the answer stayed finite. Rows without a NaN keep their codes and scales."""
    torch.manual_seed(5)
    D, I = 1536, 8960
    h, _, w = _rms_inputs(4, D, False)
    h[0, 1, 7] = float("nan")
    xs = torch.tensor(4.0 / 448, device=DEV)
    _, q = lk.add_rmsnorm_fp8(h, None, w, 1e-5, xs)
    _, q_ref = lk.add_rmsnorm_fp8(h.cpu(), None, w.cpu(), 1e-5, xs.cpu())
    assert torch.isnan(q[0, 1].float()).all() and torch.isnan(q_ref[0, 1].float()).all()
    _assert_fp8_close(q[0, [0, 2, 3]], q_ref[0, [0, 2, 3]])
    gu = torch.randn(1, 4, 2 * I, device=DEV, dtype=BF16)
    gu[0, 2, 300] = float("nan")  # (the gate of feature 300: its block is 256..383)
    q = lk.swiglu_fp8(gu, torch.tensor(2.0 / 448, device=DEV))
    assert torch.isnan(q[0, 2, 300].float()) and int(torch.isnan(q.float()).sum()) == 1
    qb, sb = lk.swiglu_fp8_block(gu)
    qr, sr = lk.swiglu_fp8_block(gu.float().cpu())
    assert torch.isnan(sb[2, 2]) and torch.isnan(sr[2, 2]) and int(torch.isnan(sb).sum()) == 1
    assert torch.isnan(qb[0, 2, 256:384].float()).all() and int(torch.isnan(qb.float()).sum()) == 128
