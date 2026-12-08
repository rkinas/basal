"""Custom pure-Metal layer kernels for Apple Silicon MLX (basal 3.0.1, --mlx-forward metal).

Compiled on first use via `mx.fast.metal_kernel` (zero Xcode/C++ build step, cached per dtype/shape):
  - `add_rmsnorm(h, r, w, eps)` -> `(h_out, x_norm)`: fused residual add + RMSNorm in one pass.
  - `swiglu(gu)` -> `out`: fused split + activation * up on merged `[..., 2*I]` output.
  - `qkv_rope(qkv, pos, inv_freq, H, Hkv, D)` -> `(q, k, v)` in native NHD `[T, H, D]` layout.
  - `kv_rope(kv, pos, inv_freq, Hkv, D)` -> `(k, v)` in native NHD `[T, Hkv, D]` layout (last layer).
  - `q_rope(q_in, pos, inv_freq, H, D)` -> `q` in native NHD `[R, H, D]` layout (last-layer readouts).

All kernels preserve IEEE/fp32 intermediate precision (`compile_options={"math_mode": "safe"}`).
"""
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

# ---------------------------------------------------------------------------
# 1. Fused residual add + RMSNorm: (h, r, w) -> (h + r, rmsnorm(h + r, w, eps))
# ---------------------------------------------------------------------------

_ADD_RMSNORM_SRC = r"""
    constexpr uint TG = 256;
    // A (256, rows) grid, one threadgroup per row: MLX takes each grid size as a 32-bit int, so one dimension of
    // rows x 256 threads failed from 2^23 rows on.
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = thread_index_in_simdgroup;
    uint simd_id = simdgroup_index_in_threadgroup;
    uint D = h_shape[h_ndim - 1];
    float eps = eps_arr[0];

    ulong base = ulong(row) * D;  // 64-bit: the rows of a forward times D can pass 2^32 elements.
    float ss = 0.0f;

    // Cache up to 16 elements per thread in registers (covers D <= 4096 in a single DRAM read).
    float reg[16];
    uint n_reg = 0;
    for (uint col = tid; col < D; col += TG) {
        float rb = HAS_BIAS ? float(RB_T(float(r[base + col]) + float(bias[col]))) : float(r[base + col]);
        T hv = T(float(h[base + col]) + rb);
        h_out[base + col] = hv;
        float v = float(hv);
        ss += v * v;
        if (n_reg < 16) {
            reg[n_reg++] = v;
        }
    }

    // Two-level reduction: simd_sum (32 lanes) -> threadgroup shared (8 simdgroups).
    ss = simd_sum(ss);
    threadgroup float tg_buf[8];
    if (simd_lane == 0) {
        tg_buf[simd_id] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (simd_id == 0) {
        float val = (simd_lane < (TG / 32)) ? tg_buf[simd_lane] : 0.0f;
        total = simd_sum(val);
        if (simd_lane == 0) {
            tg_buf[0] = metal::rsqrt(total / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_buf[0];

    uint idx = 0;
    for (uint col = tid; col < D; col += TG) {
        float v = (idx < 16) ? reg[idx] : float(h_out[base + col]);
        idx++;
        x_norm[base + col] = T(v * inv_rms * float(w[col]));
    }
"""


@lru_cache(maxsize=8)
def _add_rmsnorm_kernel():
    return mx.fast.metal_kernel(
        name="basal_add_rmsnorm",
        input_names=["h", "r", "bias", "w", "eps_arr"],
        output_names=["h_out", "x_norm"],
        source=_ADD_RMSNORM_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=16)
def _eps_scalar(eps: float):
    a = mx.array([eps], dtype=mx.float32)
    mx.eval(a)
    return a


@lru_cache(maxsize=8)
def _dummy_bias(dt):
    a = mx.zeros((1,), dtype=dt)
    mx.eval(a)
    return a


def add_rmsnorm(h: mx.array, r: mx.array, w: mx.array, eps: float, bias: mx.array | None = None):
    """Fused residual add (+ optional linear bias) + RMSNorm -> (h_out, x_norm)."""
    if len(h.shape) < 1 or h.shape[-1] < 1:
        raise ValueError(f"add_rmsnorm: expected non-empty last dim, got h={tuple(h.shape)}")
    if r.shape != h.shape:
        raise ValueError(f"add_rmsnorm: r shape {tuple(r.shape)} does not match h shape {tuple(h.shape)}")
    shape = h.shape
    D = shape[-1]
    if w.size != D:
        raise ValueError(f"add_rmsnorm: weight size {w.size} does not match D={D}")
    if bias is not None and bias.size != D:
        raise ValueError(f"add_rmsnorm: bias size {bias.size} does not match D={D}")
    if h.dtype == mx.float16 and (
        r.dtype == mx.float32
        or w.dtype == mx.float32
        or (bias is not None and bias.dtype == mx.float32)
    ):
        # Preserve MLX's standard fp16+fp32 promotion so fp32 residuals, biases, or norm weights
        # do not narrow back to fp16 and overflow (> 65504 -> inf -> NaN).
        r_add = r + bias.reshape(D) if bias is not None else r
        h_out = h + r_add
        x_norm = mx.fast.rms_norm(h_out, w.reshape(D), float(eps))
        return h_out, x_norm
    rows = h.size // D
    if rows == 0:
        return mx.zeros(shape, dtype=h.dtype), mx.zeros(shape, dtype=h.dtype)
    h2 = h.reshape(rows, D)
    r2 = r.reshape(rows, D)
    has_bias = bias is not None
    b = bias if has_bias else _dummy_bias(h.dtype)
    rb_dt = mx.result_type(r.dtype, bias.dtype) if has_bias else mx.float32
    h_out, x_norm = _add_rmsnorm_kernel()(
        inputs=[h2, r2, b, w, _eps_scalar(float(eps))],
        template=[("T", h.dtype), ("RB_T", rb_dt), ("HAS_BIAS", int(has_bias))],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, D), (rows, D)],
        output_dtypes=[h.dtype, h.dtype],
    )
    return h_out.reshape(shape), x_norm.reshape(shape)


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU & GeGLU (+ optional linear bias) on merged [..., 2*I] gate_up output
# ---------------------------------------------------------------------------

_SWIGLU_SRC = r"""
    // A 2D grid (columns, rows): MLX takes each grid size as a 32-bit int, so one dimension of rows x I threads
    // failed from 2^31 elements on.
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint I = gu_shape[gu_ndim - 1] / 2;
    if (col >= I) return;
    ulong base = ulong(row) * (2 * I);  // 64-bit: the merged input holds twice the output's elements.
    RB_T g = HAS_BIAS ? RB_T(float(gu[base + col]) + float(bias[col])) : RB_T(gu[base + col]);
    RB_T u = HAS_BIAS ? RB_T(float(gu[base + I + col]) + float(bias[I + col])) : RB_T(gu[base + I + col]);
    auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
    RB_T sig = RB_T((g < RB_T(0)) ? y : 1 - y);
    RB_T s = g * sig;
    out[ulong(row) * I + col] = T(float(s) * float(u));
"""


@lru_cache(maxsize=4)
def _swiglu_kernel():
    return mx.fast.metal_kernel(
        name="basal_swiglu",
        input_names=["gu", "bias"],
        output_names=["out"],
        source=_SWIGLU_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def swiglu(gu: mx.array, bias: mx.array | None = None) -> mx.array:
    """Fused split (+ optional bias) + SiLU(gate) * up on merged [..., 2*I] -> [..., I]."""
    if len(gu.shape) < 1 or gu.shape[-1] < 2 or gu.shape[-1] % 2 != 0:
        raise ValueError(f"swiglu: last dim must be an even integer >= 2, got shape {tuple(gu.shape)}")
    shape = gu.shape
    I = shape[-1] // 2
    if bias is not None and bias.size != 2 * I:
        raise ValueError(f"swiglu: bias size {bias.size} does not match 2*I={2 * I}")
    rows = gu.size // (2 * I)
    out_dt = mx.float32 if gu.dtype == mx.float16 and bias is not None and bias.dtype == mx.float32 else gu.dtype
    if rows == 0:
        return mx.zeros((*shape[:-1], I), dtype=out_dt)
    tg = 256
    has_bias = bias is not None
    b = bias if has_bias else _dummy_bias(gu.dtype)
    rb_dt = mx.result_type(gu.dtype, bias.dtype) if has_bias else gu.dtype
    (out,) = _swiglu_kernel()(
        inputs=[gu.reshape(rows, 2 * I), b],
        template=[("T", out_dt), ("RB_T", rb_dt), ("HAS_BIAS", int(has_bias))],
        grid=(((I + tg - 1) // tg) * tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, I)],
        output_dtypes=[out_dt],
    )
    return out.reshape(*shape[:-1], I)


_SWIGLU_SEP_SRC = r"""
    // A 2D grid (columns, rows), as _SWIGLU_SRC.
    uint col = thread_position_in_grid.x;
    uint I = g_in_shape[g_in_ndim - 1];
    if (col >= I) return;
    ulong idx = ulong(thread_position_in_grid.y) * I + col;
    G_T g = HAS_G_BIAS ? G_T(float(g_in[idx]) + float(g_bias[col])) : G_T(g_in[idx]);
    U_T u = HAS_U_BIAS ? U_T(float(u_in[idx]) + float(u_bias[col])) : U_T(u_in[idx]);
    auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
    G_T sig = G_T((g < G_T(0)) ? y : 1 - y);
    G_T s = g * sig;
    out[idx] = T(float(s) * float(u));
"""


@lru_cache(maxsize=4)
def _swiglu_sep_kernel():
    return mx.fast.metal_kernel(
        name="basal_swiglu_sep",
        input_names=["g_in", "u_in", "g_bias", "u_bias"],
        output_names=["out"],
        source=_SWIGLU_SEP_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def swiglu_sep(g: mx.array, u: mx.array, g_bias: mx.array | None = None, u_bias: mx.array | None = None) -> mx.array:
    """Fused (+ optional biases) SiLU(g) * u for separate `[..., I]` gate/up outputs -> `[..., I]`."""
    if len(g.shape) < 1 or g.shape[-1] < 1:
        raise ValueError(f"swiglu_sep: expected non-empty last dim, got g={tuple(g.shape)}")
    if u.shape != g.shape:
        raise ValueError(f"swiglu_sep: u shape {tuple(u.shape)} does not match g shape {tuple(g.shape)}")
    shape = g.shape
    I = shape[-1]
    if g_bias is not None and g_bias.size != I:
        raise ValueError(f"swiglu_sep: g_bias size {g_bias.size} does not match I={I}")
    if u_bias is not None and u_bias.size != I:
        raise ValueError(f"swiglu_sep: u_bias size {u_bias.size} does not match I={I}")
    rows = g.size // I
    out_dt = (
        mx.float32
        if g.dtype == mx.float16
        and (
            u.dtype == mx.float32
            or (g_bias is not None and g_bias.dtype == mx.float32)
            or (u_bias is not None and u_bias.dtype == mx.float32)
        )
        else g.dtype
    )
    if rows == 0:
        return mx.zeros(shape, dtype=out_dt)
    tg = 256
    # Each bias is added on its own: a gate bias without an up bias (or the reverse) is not dropped.
    gb = g_bias if g_bias is not None else _dummy_bias(g.dtype)
    ub = u_bias if u_bias is not None else _dummy_bias(u.dtype)
    g_dt = mx.result_type(g.dtype, g_bias.dtype) if g_bias is not None else g.dtype
    u_dt = mx.result_type(u.dtype, u_bias.dtype) if u_bias is not None else u.dtype
    (out,) = _swiglu_sep_kernel()(
        inputs=[g.reshape(rows, I), u.reshape(rows, I), gb, ub],
        template=[
            ("T", out_dt),
            ("G_T", g_dt),
            ("U_T", u_dt),
            ("HAS_G_BIAS", int(g_bias is not None)),
            ("HAS_U_BIAS", int(u_bias is not None)),
        ],
        grid=(((I + tg - 1) // tg) * tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, I)],
        output_dtypes=[out_dt],
    )
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# 3. Fused QKV / KV / Q split + per-token RoPE -> native NHD [T, H, D] or BHD [1, H, T, D]
#    Computes metal::sincos ONCE per (t, d) and reuses (cos, sin) across all H + Hkv heads!
# ---------------------------------------------------------------------------

_QKV_ROPE_SRC = r"""
    uint d = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint half_d = D / 2;
    uint T_len = uint(qkv_shape[0]);
    if (d >= half_d || t >= T_len) return;

    uint stride_in = (H + 2 * HKV) * D;
    uint d0 = TRAD ? (2 * d) : d;
    uint d1 = TRAD ? (2 * d + 1) : (d + half_d);

    float angle = float(pos[t]) * inv_freq[d];
    float s, c;
    s = metal::sincos(angle, c);

    ulong row_base = ulong(t) * stride_in;  // 64-bit: the rows of a forward times its width can pass 2^32 elements.
    for (uint h = 0; h < H; ++h) {
        uint col0 = h * D + d0;
        uint col1 = h * D + d1;
        float x0 = HAS_BIAS ? float(RB_T(float(qkv[row_base + col0]) + float(bias[col0]))) : float(qkv[row_base + col0]);
        float x1 = HAS_BIAS ? float(RB_T(float(qkv[row_base + col1]) + float(bias[col1]))) : float(qkv[row_base + col1]);
        ulong o_base = (BHD ? (ulong(h) * T_len + t) : (ulong(t) * H + h)) * D;
        q_out[o_base + d0] = T(x0 * c - x1 * s);
        q_out[o_base + d1] = T(x0 * s + x1 * c);
    }
    for (uint hk = 0; hk < HKV; ++hk) {
        uint col0 = (H + hk) * D + d0;
        uint col1 = (H + hk) * D + d1;
        float x0 = HAS_BIAS ? float(RB_T(float(qkv[row_base + col0]) + float(bias[col0]))) : float(qkv[row_base + col0]);
        float x1 = HAS_BIAS ? float(RB_T(float(qkv[row_base + col1]) + float(bias[col1]))) : float(qkv[row_base + col1]);
        ulong o_base = (BHD ? (ulong(hk) * T_len + t) : (ulong(t) * HKV + hk)) * D;
        k_out[o_base + d0] = T(x0 * c - x1 * s);
        k_out[o_base + d1] = T(x0 * s + x1 * c);
    }
    for (uint hv = 0; hv < HKV; ++hv) {
        uint col0 = (H + HKV + hv) * D + d0;
        uint col1 = (H + HKV + hv) * D + d1;
        float x0 = HAS_BIAS ? float(RB_T(float(qkv[row_base + col0]) + float(bias[col0]))) : float(qkv[row_base + col0]);
        float x1 = HAS_BIAS ? float(RB_T(float(qkv[row_base + col1]) + float(bias[col1]))) : float(qkv[row_base + col1]);
        ulong o_base = (BHD ? (ulong(hv) * T_len + t) : (ulong(t) * HKV + hv)) * D;
        v_out[o_base + d0] = T(x0);
        v_out[o_base + d1] = T(x1);
    }
"""

_KV_ROPE_SRC = r"""
    uint d = thread_position_in_grid.x;
    uint h = thread_position_in_grid.y;
    uint t = thread_position_in_grid.z;
    uint half_d = D / 2;
    uint T_len = uint(kv_shape[0]);
    if (d >= half_d || t >= T_len) return;

    uint stride_in = (2 * HKV) * D;
    uint col0 = h * D + (TRAD ? (2 * d) : d);
    uint col1 = h * D + (TRAD ? (2 * d + 1) : (d + half_d));
    uint d0 = TRAD ? (2 * d) : d;
    uint d1 = TRAD ? (2 * d + 1) : (d + half_d);

    ulong row_base = ulong(t) * stride_in;  // Offsets are 64-bit, as in _QKV_ROPE_SRC.
    float x0 = HAS_BIAS ? float(RB_T(float(kv[row_base + col0]) + float(bias[col0]))) : float(kv[row_base + col0]);
    float x1 = HAS_BIAS ? float(RB_T(float(kv[row_base + col1]) + float(bias[col1]))) : float(kv[row_base + col1]);

    if (h < HKV) {
        float angle = float(pos[t]) * inv_freq[d];
        float s, c;
        s = metal::sincos(angle, c);
        ulong o_base = (BHD ? (ulong(h) * T_len + t) : (ulong(t) * HKV + h)) * D;
        k_out[o_base + d0] = T(x0 * c - x1 * s);
        k_out[o_base + d1] = T(x0 * s + x1 * c);
    } else {
        uint hv = h - HKV;
        ulong o_base = (BHD ? (ulong(hv) * T_len + t) : (ulong(t) * HKV + hv)) * D;
        v_out[o_base + d0] = T(x0);
        v_out[o_base + d1] = T(x1);
    }
"""

_Q_ROPE_SRC = r"""
    uint d = thread_position_in_grid.x;
    uint h = thread_position_in_grid.y;
    uint t = thread_position_in_grid.z;
    uint half_d = D / 2;
    uint R_len = uint(q_in_shape[0]);
    if (d >= half_d || t >= R_len) return;

    uint col0 = h * D + (TRAD ? (2 * d) : d);
    uint col1 = h * D + (TRAD ? (2 * d + 1) : (d + half_d));
    uint d0 = TRAD ? (2 * d) : d;
    uint d1 = TRAD ? (2 * d + 1) : (d + half_d);

    ulong row_base = ulong(t) * (H * D);  // Offsets are 64-bit, as in _QKV_ROPE_SRC.
    float x0 = HAS_BIAS ? float(RB_T(float(q_in[row_base + col0]) + float(bias[col0]))) : float(q_in[row_base + col0]);
    float x1 = HAS_BIAS ? float(RB_T(float(q_in[row_base + col1]) + float(bias[col1]))) : float(q_in[row_base + col1]);
    float angle = float(pos[t]) * inv_freq[d];
    float s, c;
    s = metal::sincos(angle, c);
    ulong o_base = (BHD ? (ulong(h) * R_len + t) : (ulong(t) * H + h)) * D;
    q_out[o_base + d0] = T(x0 * c - x1 * s);
    q_out[o_base + d1] = T(x0 * s + x1 * c);
"""


@lru_cache(maxsize=4)
def _qkv_rope_kernel():
    return mx.fast.metal_kernel(
        name="basal_qkv_rope",
        input_names=["qkv", "bias", "pos", "inv_freq"],
        output_names=["q_out", "k_out", "v_out"],
        source=_QKV_ROPE_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=4)
def _kv_rope_kernel():
    return mx.fast.metal_kernel(
        name="basal_kv_rope",
        input_names=["kv", "bias", "pos", "inv_freq"],
        output_names=["k_out", "v_out"],
        source=_KV_ROPE_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=4)
def _q_rope_kernel():
    return mx.fast.metal_kernel(
        name="basal_q_rope",
        input_names=["q_in", "bias", "pos", "inv_freq"],
        output_names=["q_out"],
        source=_Q_ROPE_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def rope_inv_freq(rope) -> tuple[mx.array, bool]:
    """Extract float32 `inv_freq` [D/2] and `traditional` bool from an mlx-lm RoPE module.

    Supports `nn.RoPE` (default/linear) and `Llama3RoPE` (which stores `_freqs` = periods).
    Returns `(inv_freq, traditional)` where `angle = pos * inv_freq[d]`.
    """
    from mlx_lm.models.rope_utils import Llama3RoPE

    if hasattr(rope, "rope"):  # unwrap PositionRoPE if wrapped
        rope = rope.rope
    trad = bool(getattr(rope, "traditional", False))
    if isinstance(rope, Llama3RoPE):
        # Llama3RoPE passes `freqs=self._freqs` to mx.fast.rope, where theta = pos / freqs[d].
        inv = (1.0 / rope._freqs.astype(mx.float32))
        mx.eval(inv)
        return inv, trad
    if isinstance(rope, nn.RoPE):
        dims = int(rope.dims)
        base = float(rope.base)
        scale = float(rope.scale)
        idx = mx.arange(0, dims, 2, dtype=mx.float32)
        inv = scale * (base ** (-idx / float(dims)))
        mx.eval(inv)
        return inv, trad
    raise TypeError(f"unsupported RoPE for Metal kernels: {type(rope).__name__}")


def _check_rope(fn, x, pos, inv_freq, heads, D, bias):
    """The RoPE kernels' preconditions, checked before a launch (a kernel would read out of bounds otherwise): an
    inv_freq of D / 2 values (the kernels pair d with d + D / 2 for every d < D / 2, so a RoPE over part of the head is
    not supported), rows of `heads` heads of size D (and a bias of one row), and a position for every row."""
    rows = x.shape[0]
    why = None
    if D % 2 or inv_freq.size != D // 2:
        why = (f"inv_freq of {inv_freq.size} values for heads of size {D}; the kernels rotate the whole head "
               f"({D // 2} values), not a part of it")
    elif x.size != rows * heads * D:
        why = f"input {tuple(x.shape)}, not {rows} rows of {heads} heads of size {D}"
    elif bias is not None and bias.size != heads * D:
        why = f"bias {tuple(bias.shape)}, not {heads} heads of size {D}"
    elif pos.size < rows:
        why = f"{pos.size} positions for {rows} rows"
    if why:
        raise ValueError(f"{fn}: {why}")


def qkv_rope(
    qkv: mx.array,
    pos: mx.array,
    inv_freq: mx.array,
    H: int,
    Hkv: int,
    D: int,
    traditional: bool = False,
    bias: mx.array | None = None,
    bhd: bool = False,
):
    """Split merged qkv `[T, (H + 2*Hkv)*D]` (+ optional bias) and apply RoPE (1 sincos per (t, d)).

    Returns NHD `(q[T,H,D], k[T,Hkv,D], v[T,Hkv,D])` or BHD `(q[1,H,T,D], k[1,Hkv,T,D], v[1,Hkv,T,D])`.
    """
    _check_rope("qkv_rope", qkv, pos, inv_freq, H + 2 * Hkv, D, bias)
    T = qkv.shape[0]
    half_d = D // 2
    tg_x = min(half_d, 64)
    tg_y = max(1, min(T, 256 // tg_x))
    has_bias = bias is not None
    b = bias if has_bias else _dummy_bias(qkv.dtype)
    rb_dt = mx.result_type(qkv.dtype, bias.dtype) if has_bias else qkv.dtype
    out_dt = mx.float32 if qkv.dtype == mx.float16 and has_bias and bias.dtype == mx.float32 else qkv.dtype
    shapes = [(1, H, T, D), (1, Hkv, T, D), (1, Hkv, T, D)] if bhd else [(T, H, D), (T, Hkv, D), (T, Hkv, D)]
    q, k, v = _qkv_rope_kernel()(
        inputs=[qkv, b, pos.astype(mx.int32), inv_freq],
        template=[
            ("T", out_dt),
            ("RB_T", rb_dt),
            ("H", H),
            ("HKV", Hkv),
            ("D", D),
            ("TRAD", int(traditional)),
            ("HAS_BIAS", int(has_bias)),
            ("BHD", int(bhd)),
        ],
        grid=(half_d, T, 1),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=shapes,
        output_dtypes=[out_dt, out_dt, out_dt],
    )
    return q, k, v


def kv_rope(
    kv: mx.array,
    pos: mx.array,
    inv_freq: mx.array,
    Hkv: int,
    D: int,
    traditional: bool = False,
    bias: mx.array | None = None,
    bhd: bool = False,
):
    """Split merged kv `[T, 2*Hkv*D]` (+ optional bias) and apply RoPE to K -> NHD or BHD `(k, v)`."""
    _check_rope("kv_rope", kv, pos, inv_freq, 2 * Hkv, D, bias)
    T = kv.shape[0]
    half_d = D // 2
    tot_h = 2 * Hkv
    tg_x = min(half_d, 64)
    tg_y = max(1, min(tot_h, 256 // tg_x))
    has_bias = bias is not None
    b = bias if has_bias else _dummy_bias(kv.dtype)
    rb_dt = mx.result_type(kv.dtype, bias.dtype) if has_bias else kv.dtype
    out_dt = mx.float32 if kv.dtype == mx.float16 and has_bias and bias.dtype == mx.float32 else kv.dtype
    shapes = [(1, Hkv, T, D), (1, Hkv, T, D)] if bhd else [(T, Hkv, D), (T, Hkv, D)]
    k, v = _kv_rope_kernel()(
        inputs=[kv, b, pos.astype(mx.int32), inv_freq],
        template=[
            ("T", out_dt),
            ("RB_T", rb_dt),
            ("HKV", Hkv),
            ("D", D),
            ("TRAD", int(traditional)),
            ("HAS_BIAS", int(has_bias)),
            ("BHD", int(bhd)),
        ],
        grid=(half_d, tot_h, T),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=shapes,
        output_dtypes=[out_dt, out_dt],
    )
    return k, v


def q_rope(
    q_in: mx.array,
    pos: mx.array,
    inv_freq: mx.array,
    H: int,
    D: int,
    traditional: bool = False,
    bias: mx.array | None = None,
    bhd: bool = False,
):
    """Reshape & apply RoPE (+ optional bias) to q_in `[R, H*D]` -> NHD `[R,H,D]` or BHD `[1,H,R,D]`."""
    _check_rope("q_rope", q_in, pos, inv_freq, H, D, bias)
    R = q_in.shape[0]
    half_d = D // 2
    tg_x = min(half_d, 64)
    tg_y = max(1, min(H, 256 // tg_x))
    has_bias = bias is not None
    b = bias if has_bias else _dummy_bias(q_in.dtype)
    rb_dt = mx.result_type(q_in.dtype, bias.dtype) if has_bias else q_in.dtype
    out_dt = mx.float32 if q_in.dtype == mx.float16 and has_bias and bias.dtype == mx.float32 else q_in.dtype
    shape = (1, H, R, D) if bhd else (R, H, D)
    (q,) = _q_rope_kernel()(
        inputs=[q_in.reshape(R, H * D), b, pos.astype(mx.int32), inv_freq],
        template=[
            ("T", out_dt),
            ("RB_T", rb_dt),
            ("H", H),
            ("D", D),
            ("TRAD", int(traditional)),
            ("HAS_BIAS", int(has_bias)),
            ("BHD", int(bhd)),
        ],
        grid=(half_d, H, R),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=[shape],
        output_dtypes=[out_dt],
    )
    return q
