"""GPU parity of NVFP4 (basal/nvfp4.py) on Blackwell: the Triton activation quantiser (act_quant) bit-identical to its
torch maths (_act_ops) after the scale swizzle, at the e2m1 rounding cuts too (the cuts test_blockquant.py checks in the
kernel's source only), and the linear (act_quant + cuBLAS's block-scaled FP4 GEMM) against the dequantised fp32
product. Skipped without a CUDA GPU of compute capability 10.0 or newer."""
import pytest
import torch

from basal import nvfp4

_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
pytestmark = [
    pytest.mark.skipif(_CAP is None, reason="CUDA GPU required"),
    pytest.mark.skipif(_CAP is not None and _CAP < (10, 0),
                       reason=f"NVFP4 needs compute capability >= 10.0 (sm_100 / sm_120), this GPU has {_CAP}"),
]

DEV = "cuda"
BF16 = torch.bfloat16
CUTS = [t for t, _ in nvfp4.CUTS]  # 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0: midpoints of the e2m1 table


def _inv_g(x):
    """1 / the input global scale NVFP4Linear.of sets from a calibrated amax (here the input's own)."""
    amax = max(float(x.float().abs().amax()), 1e-6)
    return (1.0 / torch.tensor([amax * nvfp4.MARGIN / (nvfp4.FP4_MAX * nvfp4.E4M3_MAX)])).float()


def _quantise(x, inv_g):
    """act_quant on the GPU -> (codes [Mp, K / 2], unswizzled e4m3 scales [Mp, K / 16]) on the CPU."""
    M, K = x.shape
    q, s = nvfp4.act_quant(x.to(DEV), inv_g.to(DEV))
    Mp = -(-M // 128) * 128
    assert q.shape == (Mp, K // 2) and s.shape == (Mp * K // nvfp4.BLOCK,)
    return q.cpu(), nvfp4.unswizzle(s.cpu(), Mp, K // nvfp4.BLOCK)


def _assert_equals_the_maths(x, inv_g):
    """act_quant's rows equal _act_ops bit for bit; the rows past M (up to a multiple of 128) are zeros."""
    M = x.shape[0]
    q, s = _quantise(x, inv_g)
    codes, scales = nvfp4._act_ops(x, inv_g)
    assert torch.equal(q[:M], codes)
    assert torch.equal(s[:M].view(torch.uint8), scales.view(torch.uint8))
    assert not q[M:].any() and not s[M:].view(torch.uint8).any()
    return q[:M], s[:M]


@pytest.mark.parametrize("K", [64, 4096, 5376])
@pytest.mark.parametrize("M", [1, 127, 128, 300, 2048])
def test_act_quant_equals_its_torch_maths(M, K):
    """Random bf16 activations (K 5376: basal-omni ultra's hidden size): codes and block scales bit-identical. Both
    sides scale, divide (IEEE), round to e4m3 (nearest even) and cut the same fp32 values, so no tolerance."""
    torch.manual_seed(M * 7 + K)
    x = (torch.randn(M, K) * 2).to(BF16)
    _assert_equals_the_maths(x, _inv_g(x))


def _bf16_neighbours(t):
    """The bf16 values just below and just above t > 0."""
    b = torch.tensor([t], dtype=BF16).view(torch.int16)
    return float((b - 1).view(BF16)), float((b + 1).view(BF16))


def _blocks():
    """Blocks of 16 values (in units of the input global scale) -> (blocks [7, 16], their e4m3 scales [7], the e2m1
    values their codes must decode to [7, 16])."""
    below, above = zip(*map(_bf16_neighbours, CUTS))
    e2m1 = nvfp4.E2M1
    tie = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]  # each cut to its even neighbour
    rows = [  # (values, scale, decoded values)
        ([6.0, *CUTS, *(-t for t in CUTS), 0.0], 1.0, [6.0, *tie, *(-t for t in tie), 0.0]),  # at the cuts
        ([6.0, *below, *above, -6.0], 1.0, [6.0, *e2m1[:7], *e2m1[1:], -6.0]),  # one bf16 ulp either side
        ([10752.0, 2240.0, 1568.0, 112.0, 336.0, -10752.0] + [0.0] * 10, 448.0,  # amax / 6 past 448: scale 448
         [6.0, 4.0, 4.0, 0.0, 1.0, -6.0] + [0.0] * 10),
        ([6 * 2 ** -8, *(t * 2 ** -8 for t in CUTS), *(-t * 2 ** -8 for t in CUTS), 0.0], 2 ** -8,  # subnormal scale
         [6.0, *tie, *(-t for t in tie), 0.0]),
        ([15 * 2 ** -9, 2 ** -9, 3 * 2 ** -9, 5 * 2 ** -9, 7 * 2 ** -9, 9 * 2 ** -9] + [0.0] * 10, 2 ** -8,
         [6.0, 0.5, 1.5, 2.0, 4.0, 4.0] + [0.0] * 10),  # amax / 6 = 2.5 x 2^-9: the subnormal tie rounds to 2 x 2^-9
        ([0.0] * 16, 0.0, [0.0] * 16),  # an all-zero block: scale 0, codes 0
        ([-6.0, 3.0, -0.75, 0.25] + [0.0] * 12, 1.0, [-6.0, 3.0, -1.0, 0.0] + [0.0] * 12),  # the amax negative
    ]
    vals, scales, want = zip(*rows)
    return torch.tensor(vals), torch.tensor(scales), torch.tensor(want)


@pytest.mark.parametrize("inv_g", [1.0, 4.0])
def test_act_quant_rounds_at_the_e2m1_cuts(inv_g):
    """Values at each cut, one bf16 ulp either side of it, a saturated scale, subnormal e4m3 scales (one a tie), a zero
    block and a negative amax, every kind at each of the 4 block positions of a 64-feature group and in rows of three
    128-row scale tiles: the codes decode to the table's nearest value (ties to the even code) and the scales are the
    expected e4m3 values, on the kernel as in _act_ops."""
    blocks, scales, want = _blocks()
    M, K = 300, 128
    kind = (torch.arange(M)[:, None] + torch.arange(K // 16)[None]) % len(blocks)  # [M, 8] block kind per position
    x = (blocks[kind].view(M, K) / inv_g).to(BF16)
    assert torch.equal(x.float() * inv_g, blocks[kind].view(M, K))  # (all values exact in bf16)
    q, s = _assert_equals_the_maths(x, torch.tensor([inv_g]))
    assert torch.equal(s.float(), scales[kind])
    assert torch.equal(nvfp4._values(nvfp4.unpack(q)), want[kind].view(M, K))


@pytest.mark.parametrize("M", [1, 300])
def test_linear_equals_the_dequantised_product(M):
    """nvfp4.linear on the GPU (act_quant + cuBLAS's block-scaled FP4 GEMM, the global scales in its epilogue, a bias)
    against its CPU branch: both operands dequantised, fp32 products. Weight 512 x 5376 (ultra's hidden size)."""
    torch.manual_seed(M)
    lin = torch.nn.Linear(5376, 512)
    x = torch.randn(M, 5376).to(BF16)
    f = nvfp4.NVFP4Linear.of(lin, x.float().abs().amax())
    args = (f.weight.data, f.weight_scale.data, f.alpha.data, f.inv_g.data, lin.bias.detach().to(BF16))
    ref = nvfp4.linear(x, *args).float()
    got = nvfp4.linear(x.to(DEV), *(a.to(DEV) for a in args))
    assert got.shape == (M, 512) and got.dtype == BF16
    # the same codes and scales on both sides (test_act_quant_equals_its_torch_maths): exact products, fp32 sums in
    # another order, both rounded to bf16 (about one ulp, 2^-8 of the largest output)
    assert (got.float().cpu() - ref).abs().max() <= 1e-2 * ref.abs().max()


def test_act_quant_gives_a_block_with_inf_or_nan_a_nan_scale():
    """A block with an inf or a NaN gets e4m3's NaN as its scale in the kernel as in _act_ops (the scale was
    saturated, the inf became the largest finite code), so the GEMM's row is NaN as in bf16."""
    torch.manual_seed(2)
    x = (torch.randn(130, 256) * 2).to(BF16)
    inv_g = _inv_g(x)
    x[1, 7], x[129, 200], x[64, 33] = float("inf"), float("nan"), float("-inf")
    _, s = _assert_equals_the_maths(x, inv_g)
    assert torch.isnan(s.float()[1, 0]) and torch.isnan(s.float()[129, 12]) and torch.isnan(s.float()[64, 2])
    lin = torch.nn.Linear(256, 128, bias=False)
    f = nvfp4.NVFP4Linear.of(lin, 4.0).to(DEV)
    y = f(x.to(DEV)).cpu()
    assert torch.isnan(y[[1, 64, 129]]).all() and torch.isfinite(y[0]).all()


def test_a_linear_over_no_rows_gives_no_rows():
    """No rows (an empty selection): no quantiser launch and no block-scaled GEMM with M = 0, an empty [0, N] answer,
    and the rows around it unchanged."""
    torch.manual_seed(3)
    lin = torch.nn.Linear(512, 256, bias=False)
    f = nvfp4.NVFP4Linear.of(lin, 4.0).to(DEV)
    y = f(torch.empty(0, 512, device=DEV, dtype=BF16))
    assert y.shape == (0, 256) and y.dtype == BF16
    x = torch.randn(3, 512, device=DEV, dtype=BF16)
    assert torch.equal(f(x[1:2]), f(x)[1:2])
