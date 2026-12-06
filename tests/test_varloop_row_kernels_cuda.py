"""GPU parity of the VarLoop row kernels (basal/varloop_kernels.py) at serving shapes, against each op's PyTorch
fallback: x_hat / m_hat (_prep_qkv_k), the q / k / v and MLP cross-loop mix + RMSNorm (_mix_rmsnorm_qkv_k,
_mix_rmsnorm_mlp_k: Llama and Gemma norms, and Gemma 4's raw mix + two norms), and per-row FP8 quantisation alone
(_quant_rowfp8_k), after add + RMSNorm (_add_rms_rowfp8_k) and after SwiGLU (_swiglu_rowfp8_k). M = 1 (one row, padded
to 16 for the FP8 GEMM) and 2048; D = 3840 (dense Gemma 4 12B, basal-omni max) and 4096 (Llama / Bielik 11B); SwiGLU
at Bielik's intermediate sizes. tests/test_varloop.py runs the same ops at M = 37, D = 256 only, with looser FP8 bounds;
test_varloop_cuda_triton.py covers the attention, MoE and RMSNorm kernels. Skipped without a CUDA GPU."""
import pytest
import torch
import torch.nn.functional as F

from basal import varloop_kernels as vk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

DEV = "cuda"
BF16, E4M3 = torch.bfloat16, torch.float8_e4m3fn
ROWS = (1, 2048)
HIDDEN = (3840, 4096)
INTER = (14336, 8960)  # Bielik 11B; Bielik 1.5B (not a multiple of the kernel's 1024-wide chunks)
EPS = 1e-6
# The mix kernels round tanh(f), tanh(g), m and the mix to bf16 (as the bf16 fallback does), each within half an ulp of
# operands of a few units, before the norm; the fallback runs on the same values in fp32. 2e-2 absolute and relative,
# the bound test_varloop.py uses for these kernels
MIX = dict(atol=2e-2, rtol=2e-2)


def _codes(q):
    """e4m3 values -> ordered integers: neighbouring e4m3 values differ by 1 (+0 and -0 are both 0)."""
    b = q.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 127), b & 127)


def _assert_fp8_close(got, ref, frac=1e-3):
    """At most one e4m3 step apart everywhere, and apart at all in at most `frac` of the values."""
    d = (_codes(got.cpu()) - _codes(ref.cpu())).abs()
    assert int(d.max()) <= 1
    assert float((d > 0).float().mean()) <= frac


def _assert_padded(q, s, M):
    """Rows M..Mp of a per-row FP8 output: zero codes and finite scales (the FP8 GEMM multiplies them)."""
    assert q.shape[-2] == -(-M // 16) * 16 and s.shape[-2:] == (q.shape[-2], 1)
    assert not q[..., M:, :].view(torch.uint8).any() and torch.isfinite(s[..., M:, :]).all()


def _fp32(*ts):
    """The same bf16 values in fp32 on the CPU: a fallback then does the kernel's fp32 arithmetic (bf16 is a subset of
    fp32), without the bf16 roundings the kernel skips."""
    return [t.float().cpu() for t in ts]


def _inputs(M, D):
    """A residual row x, unit-RMS loop states v2 / v3, softmax reader weights, gate pre-activations, norm weights."""
    torch.manual_seed(M + D)
    bf = dict(device=DEV, dtype=BF16)
    return dict(
        x=torch.randn(M, D, **bf), v2=torch.randn(M, D, **bf), v3=torch.randn(M, D, **bf),
        beta_qkv=F.softmax(torch.randn(M, 3, 2, device=DEV), -1).to(BF16),
        beta_m=F.softmax(torch.randn(M, 2, device=DEV), -1).to(BF16),
        fg_qkv=(torch.randn(3, M, 2 * D, device=DEV) * 0.5).to(BF16),
        fg_m=(torch.randn(M, 2 * D, device=DEV) * 0.5).to(BF16),
        w1=(1 + 0.2 * torch.randn(D, device=DEV)).to(BF16), w2=(1 + 0.2 * torch.randn(D, device=DEV)).to(BF16))


@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_prep_qkv(M, D):
    """x_hat once and m_hat for the three channels."""
    t = _inputs(M, D)
    args = (t["x"], t["v2"], t["v3"], t["beta_qkv"])
    xh, mh = vk.varloop_prep_qkv(*args, EPS)
    xh_ref, mh_ref = vk.varloop_prep_qkv(*_fp32(*args), EPS)
    assert xh.shape == (M, D) and mh.shape == (3, M, D) and xh.dtype == mh.dtype == BF16
    # x_hat rounded once to bf16 (half an ulp, 2^-8 relative); m rounded to bf16 before its norm and m_hat after it
    # (two half ulps, 2^-7)
    torch.testing.assert_close(xh.float().cpu(), xh_ref, rtol=8e-3, atol=1e-5)
    torch.testing.assert_close(mh.float().cpu(), mh_ref, rtol=1e-2, atol=1e-5)


@pytest.mark.parametrize("gemma_norm", [False, True])
@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_mix_rmsnorm_qkv(M, D, gemma_norm):
    """The q / k / v cross-loop gate mix + input_layernorm, three channels."""
    t = _inputs(M, D)
    args = (t["x"], t["v2"], t["v3"], t["beta_qkv"], t["fg_qkv"], t["w1"])
    h = vk.varloop_mix_rmsnorm_qkv(*args, EPS, gemma_norm=gemma_norm)
    assert h.shape == (3, M, D) and h.dtype == BF16
    torch.testing.assert_close(h.float().cpu(), vk.varloop_mix_rmsnorm_qkv(*_fp32(*args), EPS, gemma_norm=gemma_norm),
                               **MIX)


@pytest.mark.parametrize("gemma_norm", [False, True])
@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_mix_rmsnorm_mlp(M, D, gemma_norm):
    """The MLP cross-loop gate mix + post_attention_layernorm."""
    t = _inputs(M, D)
    args = (t["x"], t["v2"], t["v3"], t["beta_m"], t["fg_m"], t["w1"])
    y = vk.varloop_mix_rmsnorm_mlp(*args, EPS, gemma_norm=gemma_norm)
    assert y.shape == (M, D) and y.dtype == BF16
    torch.testing.assert_close(y.float().cpu(), vk.varloop_mix_rmsnorm_mlp(*_fp32(*args), EPS, gemma_norm=gemma_norm),
                               **MIX)


@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_mix_gemma_ff(M, D):
    """_mix_rmsnorm_mlp_k's Gemma 4 MoE form: the raw mix and its two Gemma norms from one pass."""
    t = _inputs(M, D)
    args = (t["x"], t["v2"], t["v3"], t["beta_m"], t["fg_m"], t["w1"], t["w2"])
    got = vk.varloop_mix_gemma_ff(*args, EPS)
    for g, r in zip(got, vk.varloop_mix_gemma_ff(*_fp32(*args), EPS)):
        assert g.shape == (M, D) and g.dtype == BF16
        torch.testing.assert_close(g.float().cpu(), r, **MIX)


@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_quant_rowfp8(M, D):
    """Per-row FP8: scale = row amax / 448, rows padded to a multiple of 16."""
    x = _inputs(M, D)["x"]
    q, s = vk.quant_rowfp8(x)
    q_ref, s_ref = vk.quant_rowfp8(x.cpu())
    assert q.dtype == E4M3 and s.dtype == torch.float32
    _assert_padded(q, s, M)
    # the same fp32 values; Triton's amax / 448 is its approximate division (2 fp32 ulps), moving a rare value one
    # e4m3 step
    torch.testing.assert_close(s[:M].cpu(), s_ref[:M], rtol=1e-6, atol=0)
    _assert_fp8_close(q[:M], q_ref[:M])



def test_quant_rowfp8_on_the_widest_looped_row():
    """15,360: the MLP intermediate of basal-cortex-1.0-edge and -max, the widest row the looped models quantise (one
    BLOCK_D = 16,384 tile)."""
    test_quant_rowfp8(2048, 15360)


def test_quant_rowfp8_past_the_widest_tile_takes_the_reference():
    """VQ-13: a row wider than vk.MAX_ROW (which a model is refused at load) does not reach the one-tile kernel: the
    op answers with the torch reference, on the GPU, bit for bit as on the CPU."""
    x = torch.randn(16, 131_072, dtype=torch.bfloat16)
    q, s = vk.quant_rowfp8(x.cuda())
    q_ref, s_ref = vk.quant_rowfp8(x)
    assert torch.equal(s.cpu(), s_ref)
    assert torch.equal(q.cpu().view(torch.uint8), q_ref.view(torch.uint8))

@pytest.mark.parametrize("res", [True, False])
@pytest.mark.parametrize("D", HIDDEN)
@pytest.mark.parametrize("M", ROWS)
def test_add_rmsnorm_rowfp8(M, D, res):
    """Residual add + RMSNorm + per-row FP8 (and RMSNorm + FP8 alone, res None)."""
    t = _inputs(M, D)
    x, r = t["x"], (t["v2"] if res else None)
    ho, q, s = vk.add_rmsnorm_rowfp8(x, r, t["w1"], EPS)
    ho_ref, q_ref, s_ref = vk.add_rmsnorm_rowfp8(x.cpu(), None if r is None else r.cpu(), t["w1"].cpu(), EPS)
    assert torch.equal(ho.cpu(), ho_ref)  # one fp32 add rounded once to bf16 on both sides
    _assert_padded(q, s, M)
    # the normalised row in bf16 on both sides, but for rare one-ulp flips (fp32 sums in another order): its amax, so the
    # scale, within one bf16 ulp (2^-7), each code within one e4m3 step
    torch.testing.assert_close(s[:M].cpu(), s_ref[:M], rtol=1e-2, atol=0)
    _assert_fp8_close(q[:M], q_ref[:M])


@pytest.mark.parametrize("I", INTER)
@pytest.mark.parametrize("M", ROWS)
def test_swiglu_rowfp8(M, I):
    """SiLU(gate) * up + per-row FP8 (the VarLoop Llama MLP)."""
    torch.manual_seed(M + I)
    gu = torch.randn(M, 2 * I, device=DEV, dtype=BF16)
    q, s = vk.swiglu_rowfp8(gu)
    q_ref, s_ref = vk.swiglu_rowfp8(gu.float().cpu())  # the kernel keeps SiLU(gate) * up in fp32
    assert q.dtype == E4M3
    _assert_padded(q, s, M)
    # SiLU (a few fp32 ulps) and Triton's approximate amax / 448 (2 ulps): scales to 1e-5, a rare code one step off
    torch.testing.assert_close(s[:M].cpu(), s_ref[:M], rtol=1e-5, atol=0)
    _assert_fp8_close(q[:M], q_ref[:M])
