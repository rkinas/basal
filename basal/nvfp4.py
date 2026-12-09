"""NVFP4 linears for the CUDA graph engine (--mode nvfp4; basal-omni, Gemma 4; Blackwell): e2m1 values, one e4m3
scale per 16 consecutive input features, one fp32 global scale per tensor; the GEMM is torch._scaled_mm on cuBLAS's
block-scaled FP4 kernel (sm_100 / sm_120), the scales in its 128 x 4 tile swizzle.

Weights: the global scale is amax / (6 * 448); each block of 16 takes the scale (of 8 candidates, amax / 6 times
1.00, 0.96, ..., 0.72, rounded to e4m3) with the smallest squared error. Activations: a fixed global scale per linear
(calibrated: 2 x the largest input |x| over calibration prompts in bf16, / (6 * 448)), the block scales per token
from the block's own amax, so a row's codes do not depend on the other rows. Values round to the nearest e2m1 (ties
to even).

  quantize(w)               weight [N, K] -> (codes [N, K / 2] uint8, swizzled e4m3 scales, global scale)
  act_quant(x, inv_g)       activations [M, K] -> (codes [Mp, K / 2], swizzled scales); Mp = M rounded up to 128
  linear(x, p)              x [..., K] -> [..., N] through (codes, scales, alpha, inv_g, bias)
  NVFP4Linear               a linear layer holding them; lean.linear runs its parameters in compiled layers
"""
import math
import numbers
from typing import Optional

import torch

BLOCK = 16
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # the e2m1 magnitude of each code 0-7 (code bit 3: the sign)
# rounding to the nearest e2m1 value: the midpoints between neighbouring codes, a value at a midpoint to the even code
# (ties to even): from code k to k + 1 above the midpoint (>) when k is even, at or above it (>=) when k is odd
CUTS = tuple(((a + b) / 2, k % 2 == 1) for k, (a, b) in enumerate(zip(E2M1, E2M1[1:])))
FP4_MAX, E4M3_MAX = E2M1[-1], 448.0
E4M3 = torch.float8_e4m3fn
MARGIN = 2.0   # activations: the global scale covers 2 x the calibrated amax (values past it are clipped)
MAX_AMAX = float(torch.finfo(torch.bfloat16).max)  # largest finite bf16 activation magnitude
CANDIDATES = tuple(1.0 - 0.04 * j for j in range(8))
_KERNEL = []


def validate_amax(val, name=None):
    """Validate a calibrated NVFP4 activation amax -> finite float in [0, MAX_AMAX] whose fp32 global scale
    xg = max(amax, 1e-6) * MARGIN / (FP4_MAX * E4M3_MAX) and inv_g = 1 / xg stay finite and strictly positive."""
    who = f"NVFP4 amax for {name!r}" if name is not None else "NVFP4 amax"
    if isinstance(val, bool):
        raise ValueError(f"{who} must be a real number, got bool {val!r}")
    if isinstance(val, torch.Tensor):
        if val.is_meta or val.dtype == torch.bool or val.is_complex() or val.numel() != 1:
            raise ValueError(f"{who} must be a scalar real number, got tensor({tuple(val.shape)}, {val.dtype})")
        v = float(val.item())
    elif isinstance(val, numbers.Real):
        try:
            v = float(val)
        except OverflowError:
            raise ValueError(f"{who} exceeds maximum representable activation magnitude ({MAX_AMAX:.6g}), got {val!r}") from None
    else:
        raise ValueError(f"{who} must be a real number, got {type(val).__name__} ({val!r})")
    if not math.isfinite(v):
        raise ValueError(f"{who} must be finite, got {v!r}")
    if v < 0.0:
        raise ValueError(f"{who} must be non-negative, got {v!r}")
    if v > MAX_AMAX:
        raise ValueError(f"{who} exceeds maximum representable activation magnitude ({MAX_AMAX:.6g}), got {v!r}")
    xg = max(v, 1e-6) * MARGIN / (FP4_MAX * E4M3_MAX)
    xg_f32 = float(torch.tensor(xg, dtype=torch.float32).item())
    if not math.isfinite(xg_f32) or xg_f32 <= 0.0:
        raise ValueError(f"{who} produces invalid FP32 global scale {xg_f32!r} from {v!r}")
    inv_g_f32 = float(torch.tensor(1.0 / xg_f32, dtype=torch.float32).item())
    if not math.isfinite(inv_g_f32) or inv_g_f32 <= 0.0:
        raise ValueError(f"{who} produces invalid FP32 inverse global scale {inv_g_f32!r} from {v!r}")
    return v


def fits(lin):
    """True for a weight this module can hold: K a multiple of 64 (four scale blocks), N a multiple of 16."""
    n, k = lin.weight.shape
    return k % 64 == 0 and n % 16 == 0


def _codes(u):
    """fp32 values in units of their block scale -> e2m1 codes (sign bit 8), round to nearest, ties to even (CUTS;
    the activation kernel in _build compares with the same cuts)."""
    a = u.abs()
    c = sum(((a >= t) if odd else (a > t)).int() for t, odd in CUTS)
    return (c | ((u < 0).int() << 3)).to(torch.uint8)


def _values(c):
    v = torch.tensor(E2M1, device=c.device)[(c & 7).long()]
    return torch.where(c >= 8, -v, v)


def swizzle(s):
    """[rows, K / 16] e4m3 scales -> cuBLAS's 128 x 4 tiles, flattened (rows padded to 128, columns to 4 with 0)."""
    r, c = s.shape
    R, C = -(-r // 128), -(-c // 4)
    p = torch.zeros(R * 128, C * 4, dtype=torch.uint8, device=s.device)
    p[:r, :c] = s.view(torch.uint8)
    b = p.view(R, 128, C, 4).permute(0, 2, 1, 3)
    return b.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).view(E4M3)


def unswizzle(f, rows, cols):
    """The inverse of swizzle -> [rows, cols] e4m3."""
    R, C = -(-rows // 128), -(-cols // 4)
    b = f.view(torch.uint8).view(R * C, 32, 4, 4).transpose(1, 2).reshape(R, C, 128, 4).permute(0, 2, 1, 3)
    return b.reshape(R * 128, C * 4)[:rows, :cols].contiguous().view(E4M3)


def pack(c):
    """[M, K] codes -> [M, K / 2] bytes (even feature in the low nibble)."""
    return c[:, 0::2] | (c[:, 1::2] << 4)


def unpack(p):
    return torch.stack([p & 15, p >> 4], -1).view(p.shape[0], -1)


@torch.no_grad()
def quantize(w, rows=4096):
    """[N, K] -> (codes [N, K / 2] uint8, swizzled e4m3 block scales, fp32 global scale [1]), in parts of rows."""
    N, K = w.shape
    g = (w.float().abs().amax() / (FP4_MAX * E4M3_MAX)).clamp(min=1e-12)
    codes, scales = [], []
    for o in range(0, N, rows):
        b = w[o: o + rows].float().view(-1, K // BLOCK, BLOCK) / g
        amax = b.abs().amax(-1, keepdim=True)
        best = err = None
        for f in CANDIDATES:
            s = (amax * f / FP4_MAX).clamp(max=E4M3_MAX).to(E4M3).float()
            u = torch.where(s > 0, b / s, torch.zeros_like(b))
            c = _codes(u)
            e = ((_values(c) * s - b) ** 2).sum(-1, keepdim=True)
            if best is None:
                best, err, sc = c, e, s
            else:
                m = e < err
                best, err, sc = torch.where(m, c, best), torch.where(m, e, err), torch.where(m, s, sc)
        codes.append(pack(best.view(best.shape[0], K)))
        scales.append(sc[..., 0].to(E4M3))
    return torch.cat(codes), swizzle(torch.cat(scales)), g.reshape(1)


def dequantize(codes, scales, g, N, K):
    """The weight's values as fp32 [N, K] (tests, the reference maths)."""
    s = unswizzle(scales, N, K // BLOCK).float()
    return (_values(unpack(codes)).view(N, K // BLOCK, BLOCK) * s[..., None]).view(N, K) * g


def _act_ops(x, inv_g):
    """act_quant's maths in torch ops (CPU, tests): -> (codes [M, K / 2], e4m3 scales [M, K / 16], unswizzled)."""
    M, K = x.shape
    b = x.float().view(M, K // BLOCK, BLOCK) * inv_g
    s = (b.abs().amax(-1, keepdim=True) / FP4_MAX).clamp(max=E4M3_MAX)
    # A block with an inf or a NaN gets a NaN scale, so the product is NaN as in bf16 (a saturated scale gave the
    # infinite value the largest finite code, and the answer stayed finite).
    s = torch.where(torch.isfinite(b).all(-1, keepdim=True), s, torch.nan).to(E4M3).float()
    u = torch.where(s > 0, b / s, torch.zeros_like(b))
    return pack(_codes(u).view(M, K)), s[..., 0].to(E4M3)


def _build():
    """The activation quantiser: one Triton program per 128 rows x 64 features writes the packed codes and the four
    block scales of each row straight into cuBLAS's swizzle."""
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["M"])
    def kernel(x, q, s, inv_g, M, K, C4, BM: tl.constexpr):
        pm, pk = tl.program_id(0), tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rk = pk * 64 + tl.arange(0, 64)
        v = tl.load(x + rm.to(tl.int64)[:, None] * K + rk[None, :], mask=(rm < M)[:, None], other=0.0).to(tl.float32)
        v = tl.reshape(v * tl.load(inv_g), (BM, 4, 16))  # IEEE division below (Triton's / is approximate)
        amax = tl.max(tl.abs(v), 2)
        # A block with an inf or a NaN: a NaN scale (e4m3's NaN), so the product is NaN as in bf16 (_act_ops)
        bad = tl.max(((v != v) | (tl.abs(v) > 3.4028234663852886e38)).to(tl.int32), 2)
        sc = tl.where(bad > 0, float("nan"), tl.minimum(tl.math.div_rn(amax, 6.0), 448.0)).to(tl.float8e4nv)
        scf = sc.to(tl.float32)
        u = tl.where(scf[:, :, None] > 0, tl.math.div_rn(v, tl.broadcast_to(scf[:, :, None], (BM, 4, 16))), 0.0)
        a = tl.abs(u)
        # (CUTS, written out: a Triton kernel cannot loop over a Python table; test_nvfp4 checks them against it)
        c = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
             + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
        c = c | ((u < 0).to(tl.int32) << 3)
        lo, hi = tl.split(tl.reshape(c, (BM, 32, 2)))
        byte = (lo | (hi << 4)).to(tl.uint8)
        tl.store(q + rm.to(tl.int64)[:, None] * (K // 2) + pk * 32 + tl.arange(0, 32)[None, :], byte)
        # scale (row r, block 4 pk + j): tile (r // 128, pk) of 512 bytes, at (r % 32) * 16 + (r % 128 // 32) * 4 + j
        r = rm % 128
        off = ((rm // 128).to(tl.int64) * C4 + pk) * 512 + (r % 32) * 16 + (r // 32) * 4
        tl.store(s + off[:, None] + tl.arange(0, 4)[None, :], sc.to(tl.uint8, bitcast=True))

    return kernel


def act_quant(x, inv_g):
    """[M, K] bf16 -> (codes [Mp, K / 2] uint8, swizzled scales uint8 [Mp * K / 16]), Mp = M rounded up to 128; rows
    past M are zeros."""
    x = x.contiguous()
    M, K = x.shape
    if K % 64 != 0:
        raise ValueError(f"NVFP4 act_quant: K={K} must be a multiple of 64")
    build()
    Mp = (M + 127) // 128 * 128
    q = torch.empty((Mp, K // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((Mp * (K // BLOCK),), dtype=torch.uint8, device=x.device)
    if M and K:
        _KERNEL[0][(Mp // 128, K // 64)](x, q, s, inv_g, M, K, K // 64, BM=128)
    return q, s


def build():
    """The Triton kernel, built once (before any layer is compiled)."""
    if torch.cuda.is_available() and not _KERNEL:
        _KERNEL.append(_build())


def _mm(q, s, w, ws, alpha, m, dtype):
    """cuBLAS's block-scaled FP4 GEMM, the global scales (alpha) applied in its fp32 epilogue (F.scaled_mm, torch 2.10+;
    the same bits as torch._scaled_mm in fp32 times alpha and 1.1-2.1x faster on sm_120, 24 Oct)."""
    a, b = q.view(torch.float4_e2m1fn_x2), w.view(torch.float4_e2m1fn_x2).t()
    F = torch.nn.functional
    if hasattr(F, "scaled_mm"):
        st, sw = F.ScalingType, F.SwizzleType
        y = F.scaled_mm(a, b, [s.view(E4M3), alpha], [st.BlockWise1x16, st.TensorWise],
                        [ws.view(E4M3), torch.ones_like(alpha)], [st.BlockWise1x16, st.TensorWise],
                        swizzle_a=[sw.SWIZZLE_32_4_4, sw.NO_SWIZZLE], swizzle_b=[sw.SWIZZLE_32_4_4, sw.NO_SWIZZLE],
                        output_dtype=dtype)
        return y[:m].clone() if m < y.shape[0] else y
    y = torch._scaled_mm(a, b, s.view(E4M3), ws.view(E4M3), out_dtype=torch.float32)
    return (y[:m] * alpha).to(dtype)


@torch.library.custom_op("basal::nvfp4_linear", mutates_args=())
def _linear_cuda(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, alpha: torch.Tensor,
                 inv_g: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """x [M, K] bf16 -> [M, N]: the quantiser and the GEMM as one opaque op (compiled layers keep it whole; a CUDA
    graph captures its two kernels). No rows: no GEMM (cuBLASLt's block-scaled GEMM with M = 0 is not a case its
    callers rely on)."""
    dt = x.dtype if out_dtype is None else out_dtype
    if not x.shape[0]:
        return x.new_empty((0, w.shape[0]), dtype=dt)
    q, s = act_quant(x, inv_g)
    return _mm(q, s, w, ws, alpha, x.shape[0], dt)


@_linear_cuda.register_fake
def _(x, w, ws, alpha, inv_g, out_dtype=None):
    return x.new_empty((x.shape[0], w.shape[0]), dtype=x.dtype if out_dtype is None else out_dtype)


def linear(x, w, ws, alpha, inv_g, bias=None):
    """x [..., K] (bf16) through an NVFP4 weight (codes w [N, K / 2], swizzled scales ws, alpha = the two global
    scales' product, inv_g = 1 / the input's global scale) -> [..., N] in x's dtype."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    N = w.shape[0]
    if not x2.shape[0]:  # no rows: no GEMM (the reference maths' views and the CUDA op take none)
        y = x2.new_zeros((0, N))
    elif x.is_cuda:
        if bias is not None:
            y = (torch.ops.basal.nvfp4_linear(x2.contiguous(), w, ws, alpha, inv_g, torch.float32)
                 + bias.float()).to(x.dtype)
        else:
            y = torch.ops.basal.nvfp4_linear(x2.contiguous(), w, ws, alpha, inv_g)
    else:  # the reference maths: both operands dequantised, fp32 products
        K = x2.shape[1]
        qc, sc = _act_ops(x2, inv_g)
        xd = (_values(unpack(qc)).view(-1, K // BLOCK, BLOCK) * sc.float()[..., None]).view(-1, K)
        wd = _values(unpack(w)).view(N, K // BLOCK, BLOCK) * unswizzle(ws, N, K // BLOCK).float()[..., None]
        y = (xd @ wd.view(N, K).t()) * alpha
        if bias is not None:
            y = y + bias.float()
        y = y.to(x.dtype)
    return y.reshape(*shape[:-1], N)


class NVFP4Linear(torch.nn.Module):
    """A linear layer with an NVFP4 weight (quantize) and a fixed input global scale; part(o, n) is a view of output
    rows o..o + n (multiples of 128: whole scale tiles), so the projections of a merged weight stay modules."""

    def __init__(self, weight, scale, wg, xg, bias=None, out_features=None):
        super().__init__()
        if (isinstance(wg, bool) or isinstance(xg, bool)
                or (hasattr(wg, "dtype") and str(wg.dtype) in ("bool", "torch.bool"))
                or (hasattr(xg, "dtype") and str(xg.dtype) in ("bool", "torch.bool"))):
            raise ValueError("NVFP4Linear: wg and xg must be finite positive numbers, not bool")
        wg_t = wg.detach().float() if isinstance(wg, torch.Tensor) else torch.tensor(wg, device=weight.device, dtype=torch.float32)
        xg_t = xg.detach().float() if isinstance(xg, torch.Tensor) else torch.tensor(xg, device=weight.device, dtype=torch.float32)
        alpha_t = (wg_t * xg_t).float().reshape(1)
        inv_g_t = (1.0 / xg_t).float().reshape(1)
        if not (wg_t.is_meta or xg_t.is_meta):
            if not (torch.isfinite(xg_t).all() and (xg_t > 0).all()):
                raise ValueError(f"NVFP4Linear: xg must be finite and positive, got {xg_t.tolist()}")
            if not (torch.isfinite(wg_t).all() and (wg_t > 0).all()):
                raise ValueError(f"NVFP4Linear: wg must be finite and positive, got {wg_t.tolist()}")
            if not (torch.isfinite(alpha_t).all() and (alpha_t > 0).all()):
                raise ValueError(f"NVFP4Linear: alpha = wg * xg must be finite and positive, got {alpha_t.tolist()}")
            if not (torch.isfinite(inv_g_t).all() and (inv_g_t > 0).all()):
                raise ValueError(f"NVFP4Linear: inv_g = 1 / xg must be finite and positive, got {inv_g_t.tolist()}")
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        self.alpha = torch.nn.Parameter(alpha_t, requires_grad=False)
        self.inv_g = torch.nn.Parameter(inv_g_t, requires_grad=False)
        self.register_buffer("wg", wg_t, persistent=False)
        self.register_buffer("xg", xg_t, persistent=False)
        self.register_buffer("bias", None if bias is None else bias.detach())
        self.out_features, self.in_features = weight.shape[0], weight.shape[1] * 2

    @classmethod
    def of(cls, lin, amax, name=None):
        """The NVFP4 version of a torch.nn.Linear whose inputs reached |x| <= amax in calibration (bf16 not kept)."""
        v = validate_amax(amax, name=name)
        q, s, wg = quantize(lin.weight.detach())
        xg = torch.tensor([max(v, 1e-6) * MARGIN / (FP4_MAX * E4M3_MAX)], device=q.device, dtype=torch.float32)
        try:
            return cls(q, s, wg, xg, None if lin.bias is None else lin.bias.detach())
        except ValueError as exc:
            if name is not None:
                raise ValueError(f"NVFP4 amax for {name!r} ({v!r}): {exc}") from exc
            raise

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                       missing_keys, unexpected_keys, error_msgs)
        inv_g = self.inv_g.detach().float()
        alpha = self.alpha.detach().float()
        self.register_buffer("xg", (1.0 / inv_g).reshape(self.xg.shape), persistent=False)
        self.register_buffer("wg", (alpha * inv_g).reshape(self.wg.shape), persistent=False)

    def part(self, o, n):
        if o % 128 != 0 or n % 128 != 0:
            raise ValueError(f"NVFP4Linear.part requires multiples of 128, got rows {o} .. {o + n}")
        if o < 0 or n <= 0 or o + n > self.out_features:
            raise ValueError(f"NVFP4Linear.part rows {o} .. {o + n} out of range for out_features={self.out_features}")
        cols = self.in_features // BLOCK
        C = -(-cols // 4) * 4
        inv_g = self.inv_g.detach()
        alpha = self.alpha.detach()
        xg = (1.0 / inv_g.float()).reshape(self.xg.shape)
        wg = (alpha.float() * inv_g.float()).reshape(self.wg.shape)
        sub = NVFP4Linear(self.weight[o: o + n], self.weight_scale[o * C: (o + n) * C], wg, xg,
                          None if self.bias is None else self.bias[o: o + n])
        sub.alpha = torch.nn.Parameter(alpha if alpha.is_meta else alpha.clone(), requires_grad=False)
        sub.inv_g = torch.nn.Parameter(inv_g if inv_g.is_meta else inv_g.clone(), requires_grad=False)
        return sub

    def forward(self, x):
        return linear(x, self.weight, self.weight_scale, self.alpha, self.inv_g, self.bias)
