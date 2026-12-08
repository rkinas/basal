"""Pure-Triton fused kernels for VarLoop looped transformers (basal-engine 3.0.5):

- varloop_rms_unit(x, eps)                        unit RMS normalization in fp32: x / sqrt(mean(x^2) + eps)
- varloop_delta_rms_unit(h, anchor, eps)          fused block delta + unit RMS: _rms_unit(h - anchor, eps)
- varloop_prep_qkv(x, v2, v3, beta_qkv, eps)      fused x_hat (shared across q/k/v) + 3-channel m_hat [3, M, D]
- varloop_mix_rmsnorm_qkv(x, v2, v3, beta, fg, w, eps, gemma_norm)
                                                  fuses m, (1 - tanh(f))*x + tanh(g)*m, and input_layernorm for q/k/v
- varloop_prep_mlp(x, v2, v3, beta_m, eps)        fused [x_hat, m_hat] [M, 2*D] for the mlp cross-loop channel
- varloop_mix_rmsnorm_mlp(x, v2, v3, beta_m, fg_m, w, eps, gemma_norm)
                                                  fuses m, (1 - tanh(f))*x + tanh(g)*m, and post_attention_layernorm
- varloop_mix_gemma_ff(x, v2, v3, beta_m, fg_m, w1, w2, eps)
                                                  fuses Gemma 4 mlp gate -> (x_ff, pre_ff_ln1(x_ff), pre_ff_ln2(x_ff))
- gemma_gelu_mul(gu)                              fused gelu_pytorch_tanh(gate) * up
- grouped_moe_forward(x, top_k_index, top_k_weights, gate_up_proj, down_proj)
                                                  zero-sync 128-expert MoE via torch._grouped_mm (CUDA) / exact fallback

Every Triton op is registered via torch.library.triton_op on CUDA (zero torch.compile graph breaks, CUDA-graph
capturable, deterministic fixed tiles) and has an exact PyTorch fallback on CPU / MPS.
"""
import threading

import torch
import torch.nn.functional as F

_OPS = []
_BUILD = threading.Lock()  # (prepare builds the ops once, in one thread)
_BUILD_ERROR = []  # (the first build's failure: a second build would only find its ops registered already)


def _rms_unit_ref(x, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _rmsnorm_ref(x, w, eps, gemma_norm=False):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is None:
        return y.to(x.dtype)
    if gemma_norm:
        return (y * w.float()).to(x.dtype)
    return w * y.to(x.dtype)


def _build():
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    # Note: tanh is inlined as (2.0 * tl.sigmoid(2.0 * x) - 1.0) inside each kernel because
    # TorchInductor's compile-worker subprocess serializes kernel ASTs without closure helpers.

    @triton.jit
    def _rms_unit_k(X_ptr, A_ptr, Y_ptr, M, D, eps, HAS_ANCHOR: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_ANCHOR:
            a = tl.load(A_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
            # Match reference (h - anchor) in x's dtype before fp32 unit-RMS
            x = (x - a).to(Y_ptr.dtype.element_ty).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        y = (x * inv).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * D + offs, y, mask=mask)

    @triton.jit
    def _prep_qkv_k(X_ptr, V2_ptr, V3_ptr, B_ptr, XH_ptr, MH_ptr, M, D, eps, BLOCK_D: tl.constexpr):
        """One program per token row: computes x_hat once and m_hat for all 3 channels (q, k, v)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * D + offs
        dt = XH_ptr.dtype.element_ty

        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x_var = tl.sum(x * x, axis=0) / D
        xh = (x * tl.math.rsqrt(x_var + eps)).to(dt)
        tl.store(XH_ptr + base, xh, mask=mask)

        v2 = tl.load(V2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(V3_ptr + base, mask=mask, other=0.0).to(tl.float32)

        # B_ptr layout: [M, 3, 2]
        for c in tl.static_range(3):
            b0 = tl.load(B_ptr + row * 6 + c * 2).to(tl.float32)
            b1 = tl.load(B_ptr + row * 6 + c * 2 + 1).to(tl.float32)
            m = (b0 * v2 + b1 * v3).to(dt).to(tl.float32)
            m_var = tl.sum(m * m, axis=0) / D
            mh = (m * tl.math.rsqrt(m_var + eps)).to(dt)
            tl.store(MH_ptr + (c * M + row) * D + offs, mh, mask=mask)

    @triton.jit
    def _mix_rmsnorm_qkv_k(X_ptr, V2_ptr, V3_ptr, B_ptr, FG_ptr, W_ptr, OUT_ptr, M, D, eps,
                           GEMMA_NORM: tl.constexpr, BLOCK_D: tl.constexpr):
        """One program per (token row, channel c in {0,1,2}): computes m, gated mix, and input_layernorm."""
        row = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * D + offs
        dt = OUT_ptr.dtype.element_ty

        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(V2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(V3_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + row * 6 + c * 2).to(tl.float32)
        b1 = tl.load(B_ptr + row * 6 + c * 2 + 1).to(tl.float32)
        m = (b0 * v2 + b1 * v3).to(dt).to(tl.float32)

        # FG_ptr layout: [3, M, 2*D]
        fg_base = (c * M + row) * (2 * D) + offs
        f = tl.load(FG_ptr + fg_base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(FG_ptr + fg_base + D, mask=mask, other=0.0).to(tl.float32)
        fz = (2.0 * tl.sigmoid(2.0 * f) - 1.0).to(dt).to(tl.float32)
        gz = (2.0 * tl.sigmoid(2.0 * g) - 1.0).to(dt).to(tl.float32)
        mixed = ((1.0 - fz) * x + gz * m).to(dt).to(tl.float32)

        var = tl.sum(mixed * mixed, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        if GEMMA_NORM:
            y = (mixed * inv * w.to(tl.float32)).to(dt)
        else:
            y = ((mixed * inv).to(dt) * w).to(dt)
        tl.store(OUT_ptr + (c * M + row) * D + offs, y, mask=mask)

    @triton.jit
    def _prep_mlp_k(X_ptr, V2_ptr, V3_ptr, B_ptr, XM_ptr, M, D, eps, BLOCK_D: tl.constexpr):
        """One program per token row: writes [x_hat, m_hat] into XM_ptr [M, 2*D]."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * D + offs
        dt = XM_ptr.dtype.element_ty

        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x_var = tl.sum(x * x, axis=0) / D
        xh = (x * tl.math.rsqrt(x_var + eps)).to(dt)

        v2 = tl.load(V2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(V3_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + row * 2).to(tl.float32)
        b1 = tl.load(B_ptr + row * 2 + 1).to(tl.float32)
        m = (b0 * v2 + b1 * v3).to(dt).to(tl.float32)
        m_var = tl.sum(m * m, axis=0) / D
        mh = (m * tl.math.rsqrt(m_var + eps)).to(dt)

        out_base = row * (2 * D) + offs
        tl.store(XM_ptr + out_base, xh, mask=mask)
        tl.store(XM_ptr + out_base + D, mh, mask=mask)

    @triton.jit
    def _mix_rmsnorm_mlp_k(X_ptr, V2_ptr, V3_ptr, B_ptr, FG_ptr, W1_ptr, W2_ptr,
                           RAW_ptr, Y1_ptr, Y2_ptr, M, D, eps,
                           GEMMA_NORM: tl.constexpr, WRITE_RAW: tl.constexpr, HAS_W2: tl.constexpr,
                           BLOCK_D: tl.constexpr):
        """Fused MLP cross-loop mix + RMSNorm (+ optional raw x_ff and 2nd RMSNorm for Gemma 4 MoE)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        base = row * D + offs
        dt = Y1_ptr.dtype.element_ty

        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(V2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(V3_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + row * 2).to(tl.float32)
        b1 = tl.load(B_ptr + row * 2 + 1).to(tl.float32)
        m = (b0 * v2 + b1 * v3).to(dt).to(tl.float32)

        fg_base = row * (2 * D) + offs
        f = tl.load(FG_ptr + fg_base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(FG_ptr + fg_base + D, mask=mask, other=0.0).to(tl.float32)
        fz = (2.0 * tl.sigmoid(2.0 * f) - 1.0).to(dt).to(tl.float32)
        gz = (2.0 * tl.sigmoid(2.0 * g) - 1.0).to(dt).to(tl.float32)
        mixed_dt = ((1.0 - fz) * x + gz * m).to(dt)
        if WRITE_RAW:
            tl.store(RAW_ptr + base, mixed_dt, mask=mask)
        mixed = mixed_dt.to(tl.float32)

        var = tl.sum(mixed * mixed, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        w1 = tl.load(W1_ptr + offs, mask=mask, other=0.0)
        if GEMMA_NORM:
            y1 = (mixed * inv * w1.to(tl.float32)).to(dt)
        else:
            y1 = ((mixed * inv).to(dt) * w1).to(dt)
        tl.store(Y1_ptr + base, y1, mask=mask)
        if HAS_W2:
            w2 = tl.load(W2_ptr + offs, mask=mask, other=0.0)
            y2 = (mixed * inv * w2.to(tl.float32)).to(dt)
            tl.store(Y2_ptr + base, y2, mask=mask)

    @triton.jit
    def _gemma_gelu_mul_k(GU_ptr, Y_ptr, M, I, BLOCK: tl.constexpr):
        """Fused gelu_pytorch_tanh(gate) * up from merged [M, 2*I] tensor."""
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < I
        g = tl.load(GU_ptr + row * (2 * I) + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + row * (2 * I) + I + offs, mask=mask, other=0.0).to(tl.float32)
        # gelu_pytorch_tanh: 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
        c = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        act = (0.5 * g * (1.0 + (2.0 * tl.sigmoid(2.0 * c) - 1.0))).to(Y_ptr.dtype.element_ty).to(tl.float32)
        y = (act * u).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * I + offs, y, mask=mask)

    @triton.jit
    def _quant_rowfp8_k(X_ptr, Q_ptr, S_ptr, M, D, BLOCK_D: tl.constexpr):
        """Single-pass per-row FP8 E4M3 quantization with zero-padding to M_pad (multiple of 16)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if row >= M:
            tl.store(Q_ptr + row * D + offs, tl.zeros([BLOCK_D], dtype=tl.float8e4nv), mask=mask)
            tl.store(S_ptr + row, 1.0)
            return
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
        bad = tl.max((x != x).to(tl.int32), axis=0)
        s = tl.where(bad > 0, float("nan"), tl.math.div_rn(amax, 448.0))
        v = tl.math.div_rn(x, s)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(Q_ptr + row * D + offs, q, mask=mask)
        tl.store(S_ptr + row, s)

    @triton.jit
    def _add_rms_rowfp8_k(H_ptr, R_ptr, W_ptr, HO_ptr, QO_ptr, SO_ptr, M, D, eps,
                          HAS_RES: tl.constexpr, BLOCK_D: tl.constexpr):
        """Fused residual add + RMSNorm + per-row FP8 E4M3 quant + M_pad padding in ONE kernel!"""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if row >= M:
            tl.store(QO_ptr + row * D + offs, tl.zeros([BLOCK_D], dtype=tl.float8e4nv), mask=mask)
            tl.store(SO_ptr + row, 1.0)
            return
        h = tl.load(H_ptr + row * D + offs, mask=mask, other=0.0)
        if HAS_RES:
            r = tl.load(R_ptr + row * D + offs, mask=mask, other=0.0)
            h = (h.to(tl.float32) + r.to(tl.float32)).to(HO_ptr.dtype.element_ty)
            tl.store(HO_ptr + row * D + offs, h, mask=mask)
        hf = h.to(tl.float32)
        var = tl.sum(hf * hf, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        y = ((hf * inv).to(H_ptr.dtype.element_ty) * w).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12)
        bad = tl.max((y != y).to(tl.int32), axis=0)
        s = tl.where(bad > 0, float("nan"), tl.math.div_rn(amax, 448.0))
        v = tl.math.div_rn(y, s)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(QO_ptr + row * D + offs, q, mask=mask)
        tl.store(SO_ptr + row, s)

    @triton.jit
    def _swiglu_rowfp8_k(GU_ptr, QO_ptr, SO_ptr, M, I, BLOCK: tl.constexpr):
        """Fused SiLU(gate)*up + per-row FP8 E4M3 quant + M_pad padding (loops over I in chunks of BLOCK)."""
        row = tl.program_id(0).to(tl.int64)
        if row >= M:
            tl.store(SO_ptr + row, 1.0)
            for start in tl.range(0, I, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                tl.store(QO_ptr + row * I + offs, tl.zeros([BLOCK], dtype=tl.float8e4nv), mask=offs < I)
            return
        amax = 1e-12
        bad = 0
        for start in tl.range(0, I, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < I
            g = tl.load(GU_ptr + row * (2 * I) + offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(GU_ptr + row * (2 * I) + I + offs, mask=mask, other=0.0).to(tl.float32)
            y = g * tl.sigmoid(g) * u
            amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
            bad = tl.maximum(bad, tl.max((y != y).to(tl.int32), axis=0))
        s = tl.where(bad > 0, float("nan"), tl.math.div_rn(amax, 448.0))
        tl.store(SO_ptr + row, s)
        for start in tl.range(0, I, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < I
            g = tl.load(GU_ptr + row * (2 * I) + offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(GU_ptr + row * (2 * I) + I + offs, mask=mask, other=0.0).to(tl.float32)
            y = g * tl.sigmoid(g) * u
            v = tl.math.div_rn(y, s)
            q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
            tl.store(QO_ptr + row * I + offs, q, mask=mask)

    @triton.jit
    def _mix_rmsnorm_qkv_rowfp8_k(X_ptr, V2_ptr, V3_ptr, B_ptr, FG_ptr, W_ptr, QO_ptr, SO_ptr,
                                  M, M_pad, D, eps, GEMMA_NORM: tl.constexpr, BLOCK_D: tl.constexpr):
        """Fused cross-loop mix + RMSNorm + per-row FP8 E4M3 quant for Q/K/V in ONE kernel!"""
        row = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        q_base = (c * M_pad + row) * D + offs
        s_idx = c * M_pad + row
        if row >= M:
            tl.store(QO_ptr + q_base, tl.zeros([BLOCK_D], dtype=tl.float8e4nv), mask=mask)
            tl.store(SO_ptr + s_idx, 1.0)
            return
        base = row * D + offs
        dt = X_ptr.dtype.element_ty
        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(V2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(V3_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + row * 6 + c * 2).to(tl.float32)
        b1 = tl.load(B_ptr + row * 6 + c * 2 + 1).to(tl.float32)
        m = (b0 * v2 + b1 * v3).to(dt).to(tl.float32)

        fg_base = (c * M + row) * (2 * D) + offs
        f = tl.load(FG_ptr + fg_base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(FG_ptr + fg_base + D, mask=mask, other=0.0).to(tl.float32)
        fz = (2.0 * tl.sigmoid(2.0 * f) - 1.0).to(dt).to(tl.float32)
        gz = (2.0 * tl.sigmoid(2.0 * g) - 1.0).to(dt).to(tl.float32)
        mixed = ((1.0 - fz) * x + gz * m).to(dt).to(tl.float32)

        var = tl.sum(mixed * mixed, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        if GEMMA_NORM:
            y = (mixed * inv * w.to(tl.float32)).to(dt).to(tl.float32)
        else:
            y = ((mixed * inv).to(dt) * w).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12)
        bad = tl.max((y != y).to(tl.int32), axis=0)
        s = tl.where(bad > 0, float("nan"), tl.math.div_rn(amax, 448.0))
        v = tl.math.div_rn(y, s)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(QO_ptr + q_base, q, mask=mask)
        tl.store(SO_ptr + s_idx, s)

    @triton.jit
    def _mix_rmsnorm_mlp_rowfp8_k(X_ptr, V2_ptr, V3_ptr, B_ptr, FG_ptr, W_ptr, QO_ptr, SO_ptr,
                                  M, D, eps, GEMMA_NORM: tl.constexpr, BLOCK_D: tl.constexpr):
        """Fused cross-loop MLP mix + RMSNorm + per-row FP8 E4M3 quant in ONE kernel!"""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if row >= M:
            tl.store(QO_ptr + row * D + offs, tl.zeros([BLOCK_D], dtype=tl.float8e4nv), mask=mask)
            tl.store(SO_ptr + row, 1.0)
            return
        base = row * D + offs
        dt = X_ptr.dtype.element_ty
        x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(V2_ptr + base, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(V3_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + row * 2).to(tl.float32)
        b1 = tl.load(B_ptr + row * 2 + 1).to(tl.float32)
        m = (b0 * v2 + b1 * v3).to(dt).to(tl.float32)

        fg_base = row * (2 * D) + offs
        f = tl.load(FG_ptr + fg_base, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(FG_ptr + fg_base + D, mask=mask, other=0.0).to(tl.float32)
        fz = (2.0 * tl.sigmoid(2.0 * f) - 1.0).to(dt).to(tl.float32)
        gz = (2.0 * tl.sigmoid(2.0 * g) - 1.0).to(dt).to(tl.float32)
        mixed = ((1.0 - fz) * x + gz * m).to(dt).to(tl.float32)

        var = tl.sum(mixed * mixed, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        if GEMMA_NORM:
            y = (mixed * inv * w.to(tl.float32)).to(dt).to(tl.float32)
        else:
            y = ((mixed * inv).to(dt) * w).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12)
        bad = tl.max((y != y).to(tl.int32), axis=0)
        s = tl.where(bad > 0, float("nan"), tl.math.div_rn(amax, 448.0))
        v = tl.math.div_rn(y, s)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(QO_ptr + base, q, mask=mask)
        tl.store(SO_ptr + row, s)

    @triton_op("basal::varloop_rms_unit", mutates_args=())
    def op_rms_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        M = x2.shape[0]
        y = torch.empty_like(x2)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_rms_unit_k)[(M,)](x2, x2, y, M, D, eps, HAS_ANCHOR=False, BLOCK_D=bd,
                                           num_warps=4 if bd <= 2048 else 8)
        return y.reshape(shape)

    @triton_op("basal::varloop_delta_rms_unit", mutates_args=())
    def op_delta_rms_unit(h: torch.Tensor, anchor: torch.Tensor, eps: float) -> torch.Tensor:
        shape = h.shape
        D = shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        a2 = anchor.reshape(-1, D).contiguous()
        M = h2.shape[0]
        y = torch.empty_like(h2)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_rms_unit_k)[(M,)](h2, a2, y, M, D, eps, HAS_ANCHOR=True, BLOCK_D=bd,
                                           num_warps=4 if bd <= 2048 else 8)
        return y.reshape(shape)

    @triton_op("basal::varloop_prep_qkv", mutates_args=())
    def op_prep_qkv(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_qkv: torch.Tensor,
                    eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        b2 = beta_qkv.reshape(M, 3, 2).contiguous()
        xh = torch.empty_like(x2)
        mh = torch.empty((3, M, D), dtype=x2.dtype, device=x2.device)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_prep_qkv_k)[(M,)](x2, v2_2, v3_2, b2, xh, mh, M, D, eps,
                                           BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return xh, mh

    @triton_op("basal::varloop_mix_rmsnorm_qkv", mutates_args=())
    def op_mix_rmsnorm_qkv(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_qkv: torch.Tensor,
                           fg_qkv: torch.Tensor, ln_w: torch.Tensor, eps: float, gemma_norm: bool) -> torch.Tensor:
        D = x.shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        b2 = beta_qkv.reshape(M, 3, 2).contiguous()
        fg2 = fg_qkv.reshape(3, M, 2 * D).contiguous()
        out = torch.empty((3, M, D), dtype=x2.dtype, device=x2.device)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_mix_rmsnorm_qkv_k)[(M, 3)](
                x2, v2_2, v3_2, b2, fg2, ln_w.contiguous(), out, M, D, eps,
                GEMMA_NORM=gemma_norm, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return out

    @triton_op("basal::varloop_prep_mlp", mutates_args=())
    def op_prep_mlp(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_m: torch.Tensor,
                    eps: float) -> torch.Tensor:
        D = x.shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        b2 = beta_m.reshape(M, 2).contiguous()
        xm = torch.empty((M, 2 * D), dtype=x2.dtype, device=x2.device)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_prep_mlp_k)[(M,)](x2, v2_2, v3_2, b2, xm, M, D, eps,
                                           BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return xm

    @triton_op("basal::varloop_mix_rmsnorm_mlp", mutates_args=())
    def op_mix_rmsnorm_mlp(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_m: torch.Tensor,
                           fg_m: torch.Tensor, ln_w: torch.Tensor, eps: float, gemma_norm: bool) -> torch.Tensor:
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        b2 = beta_m.reshape(M, 2).contiguous()
        fg2 = fg_m.reshape(M, 2 * D).contiguous()
        y1 = torch.empty_like(x2)
        if M:
            bd = triton.next_power_of_2(D)
            w = ln_w.contiguous()
            wrap_triton(_mix_rmsnorm_mlp_k)[(M,)](
                x2, v2_2, v3_2, b2, fg2, w, w, y1, y1, y1, M, D, eps,
                GEMMA_NORM=gemma_norm, WRITE_RAW=False, HAS_W2=False,
                BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return y1.reshape(shape)

    @triton_op("basal::varloop_mix_gemma_ff", mutates_args=())
    def op_mix_gemma_ff(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_m: torch.Tensor,
                        fg_m: torch.Tensor, ln1_w: torch.Tensor, ln2_w: torch.Tensor,
                        eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        b2 = beta_m.reshape(M, 2).contiguous()
        fg2 = fg_m.reshape(M, 2 * D).contiguous()
        raw = torch.empty_like(x2)
        y1 = torch.empty_like(x2)
        y2 = torch.empty_like(x2)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_mix_rmsnorm_mlp_k)[(M,)](
                x2, v2_2, v3_2, b2, fg2, ln1_w.contiguous(), ln2_w.contiguous(), raw, y1, y2, M, D, eps,
                GEMMA_NORM=True, WRITE_RAW=True, HAS_W2=True,
                BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return raw.reshape(shape), y1.reshape(shape), y2.reshape(shape)

    @triton_op("basal::gemma_gelu_mul", mutates_args=())
    def op_gemma_gelu_mul(gu: torch.Tensor) -> torch.Tensor:
        shape = gu.shape
        I = shape[-1] // 2
        g2 = gu.reshape(-1, 2 * I).contiguous()
        M = g2.shape[0]
        y = torch.empty((M, I), dtype=gu.dtype, device=gu.device)
        if M:
            blk = 256
            wrap_triton(_gemma_gelu_mul_k)[(M, triton.cdiv(I, blk))](g2, y, M, I, BLOCK=blk, num_warps=4)
        return y.reshape(*shape[:-1], I)

    @triton_op("basal::varloop_quant_rowfp8", mutates_args=())
    def op_quant_rowfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        M = x2.shape[0]
        Mp = ((M + 15) // 16) * 16
        qo = torch.empty((Mp, D), dtype=torch.float8_e4m3fn, device=x.device)
        so = torch.empty((Mp, 1), dtype=torch.float32, device=x.device)
        if Mp:
            bd = triton.next_power_of_2(D)
            wrap_triton(_quant_rowfp8_k)[(Mp,)](x2, qo, so, M, D, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return qo, so

    @triton_op("basal::varloop_rms_rowfp8", mutates_args=())
    def op_rms_rowfp8(h: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        D = h.shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        M = h2.shape[0]
        Mp = ((M + 15) // 16) * 16
        qo = torch.empty((Mp, D), dtype=torch.float8_e4m3fn, device=h.device)
        so = torch.empty((Mp, 1), dtype=torch.float32, device=h.device)
        if Mp:
            bd = triton.next_power_of_2(D)
            wrap_triton(_add_rms_rowfp8_k)[(Mp,)](
                h2, h2, w.contiguous(), h2, qo, so, M, D, eps, HAS_RES=False, BLOCK_D=bd,
                num_warps=4 if bd <= 2048 else 8)
        return qo, so

    @triton_op("basal::varloop_add_rms_rowfp8", mutates_args=())
    def op_add_rms_rowfp8(h: torch.Tensor, res: torch.Tensor, w: torch.Tensor,
                          eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = h.shape
        D = shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        r2 = res.reshape(-1, D).contiguous()
        M = h2.shape[0]
        Mp = ((M + 15) // 16) * 16
        ho = torch.empty_like(h2)
        qo = torch.empty((Mp, D), dtype=torch.float8_e4m3fn, device=h.device)
        so = torch.empty((Mp, 1), dtype=torch.float32, device=h.device)
        if Mp:
            bd = triton.next_power_of_2(D)
            wrap_triton(_add_rms_rowfp8_k)[(Mp,)](
                h2, r2, w.contiguous(), ho, qo, so, M, D, eps, HAS_RES=True, BLOCK_D=bd,
                num_warps=4 if bd <= 2048 else 8)
        return ho.reshape(shape), qo, so

    @triton_op("basal::varloop_swiglu_rowfp8", mutates_args=())
    def op_swiglu_rowfp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        I = gu.shape[-1] // 2
        g2 = gu.reshape(-1, 2 * I).contiguous()
        M = g2.shape[0]
        Mp = ((M + 15) // 16) * 16
        qo = torch.empty((Mp, I), dtype=torch.float8_e4m3fn, device=gu.device)
        so = torch.empty((Mp, 1), dtype=torch.float32, device=gu.device)
        if Mp:
            wrap_triton(_swiglu_rowfp8_k)[(Mp,)](g2, qo, so, M, I, BLOCK=1024, num_warps=8)
        return qo, so

    @triton_op("basal::varloop_mix_rmsnorm_qkv_rowfp8", mutates_args=())
    def op_mix_rmsnorm_qkv_rowfp8(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_qkv: torch.Tensor,
                                  fg_qkv: torch.Tensor, ln_w: torch.Tensor, eps: float,
                                  gemma_norm: bool) -> tuple[torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        Mp = ((M + 15) // 16) * 16
        b2 = beta_qkv.reshape(M, 3, 2).contiguous()
        fg2 = fg_qkv.reshape(3, M, 2 * D).contiguous()
        qo = torch.empty((3, Mp, D), dtype=torch.float8_e4m3fn, device=x.device)
        so = torch.empty((3, Mp, 1), dtype=torch.float32, device=x.device)
        if Mp:
            bd = triton.next_power_of_2(D)
            wrap_triton(_mix_rmsnorm_qkv_rowfp8_k)[(Mp, 3)](
                x2, v2_2, v3_2, b2, fg2, ln_w.contiguous(), qo, so, M, Mp, D, eps,
                GEMMA_NORM=gemma_norm, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return qo, so

    @triton_op("basal::varloop_mix_rmsnorm_mlp_rowfp8", mutates_args=())
    def op_mix_rmsnorm_mlp_rowfp8(x: torch.Tensor, v2: torch.Tensor, v3: torch.Tensor, beta_m: torch.Tensor,
                                  fg_m: torch.Tensor, ln_w: torch.Tensor, eps: float,
                                  gemma_norm: bool) -> tuple[torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        v2_2 = v2.reshape(-1, D).contiguous()
        v3_2 = v3.reshape(-1, D).contiguous()
        M = x2.shape[0]
        Mp = ((M + 15) // 16) * 16
        b2 = beta_m.reshape(M, 2).contiguous()
        fg2 = fg_m.reshape(M, 2 * D).contiguous()
        qo = torch.empty((Mp, D), dtype=torch.float8_e4m3fn, device=x.device)
        so = torch.empty((Mp, 1), dtype=torch.float32, device=x.device)
        if Mp:
            bd = triton.next_power_of_2(D)
            wrap_triton(_mix_rmsnorm_mlp_rowfp8_k)[(Mp,)](
                x2, v2_2, v3_2, b2, fg2, ln_w.contiguous(), qo, so, M, D, eps,
                GEMMA_NORM=gemma_norm, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return qo, so

    # --- Gemma 4 Fast Kernels: fused RMSNorm, FP8 MoE (gelu_mul_rowfp8 + grouped_fp8_mm), and 512D Two-Way FlashAttn ---
    @triton.jit
    def _gemma4_rms_k(X_ptr, W_ptr, Y_ptr, M, D, eps, HAS_W: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        y = x * inv
        if HAS_W:
            w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(Y_ptr + row * D + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gemma_gelu_mul_rowfp8_k(GU_ptr, Q_ptr, S_ptr, M, I, BLOCK: tl.constexpr):
        """Fused gelu_pytorch_tanh(gate) * up + per-row FP8 E4M3 quantization (no HBM round-trip!)."""
        row = tl.program_id(0).to(tl.int64)
        base = row * (2 * I)
        amax = 0.0
        bad = 0
        for off in range(0, I, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < I
            g = tl.load(GU_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(GU_ptr + base + I + idx, mask=mask, other=0.0).to(tl.float32)
            inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
            th = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            y = 0.5 * g * (1.0 + th) * u
            amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
            bad = tl.maximum(bad, tl.max((y != y).to(tl.int32), axis=0))
        scale = tl.where(bad > 0, float("nan"), tl.math.div_rn(tl.maximum(amax, 1e-12), 448.0))
        tl.store(S_ptr + row, scale)
        for off in range(0, I, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < I
            g = tl.load(GU_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(GU_ptr + base + I + idx, mask=mask, other=0.0).to(tl.float32)
            inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
            th = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
            y = 0.5 * g * (1.0 + th) * u
            v = tl.math.div_rn(y, scale)
            q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
            tl.store(Q_ptr + row * I + idx, q, mask=mask)

    @triton.jit
    def _grouped_fp8_mm_k(XQ_ptr, XS_ptr, WQ_ptr, WS_ptr, OFFS_ptr, TILE_OFFS_ptr, OUT_ptr,
                          E, N, nk, LOG2_E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          FAST: tl.constexpr):
        """Zero-sync FP8 E4M3 Tensor Core Grouped GEMM across E experts (Blackwell sm_120 / Hopper sm_90 / Ada sm_89).
        Uses K-major 16-byte aligned vectorized loads (no in-register transpose, no per-expert M%16 padding waste)."""
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        total_tiles = tl.load(TILE_OFFS_ptr + (E - 1))
        if pid_t >= total_tiles:
            return

        # Fixed-iteration binary search for expert e with tile_offs[e] > pid_t (handles empty experts cleanly!)
        lo = 0
        hi = E - 1
        for _ in tl.static_range(LOG2_E):
            mid = (lo + hi) >> 1
            t_mid = tl.load(TILE_OFFS_ptr + mid)
            go_left = pid_t < t_mid
            hi = tl.where(go_left, mid, hi)
            lo = tl.where(go_left, lo, mid + 1)
        e = lo

        prev_e = tl.maximum(e - 1, 0)
        tile_start = tl.where(e > 0, tl.load(TILE_OFFS_ptr + prev_e), 0)
        tok_start = tl.where(e > 0, tl.load(OFFS_ptr + prev_e), 0)
        tok_end = tl.load(OFFS_ptr + e)

        m_offs = tok_start + (pid_t - tile_start) * BM + tl.arange(0, BM)
        m_mask = m_offs < tok_end
        m_safe = tl.minimum(m_offs, tok_end - 1).to(tl.int64)
        n_offs = pid_n * BN + tl.arange(0, BN)
        n_mask = n_offs < N
        n_safe = tl.minimum(n_offs, N - 1).to(tl.int64)

        # Row stride as multiple of BK so Triton emits 16-byte vectorized LDG.128 instructions
        sk = (nk * BK).to(tl.int64)
        e64 = e.to(tl.int64)
        w_base = WQ_ptr + e64 * N * sk
        k_offs = tl.arange(0, BK)
        ap = XQ_ptr + m_safe[:, None] * sk + k_offs[None, :]
        # Load weight tile directly as [BK, BN] (K-major, native FP8 Tensor Core layout, zero transpose!)
        bp = w_base + n_safe[None, :] * sk + k_offs[:, None]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(nk):
            a = tl.load(ap)
            b = tl.load(bp)
            acc = tl.dot(a, b, acc=acc, max_num_imprecise_acc=None if FAST else BK)
            ap += BK
            bp += BK

        xs = tl.load(XS_ptr + m_safe)
        ws = tl.load(WS_ptr + e64 * N + n_safe)
        y = (acc * (xs[:, None] * ws[None, :])).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + m_offs[:, None].to(tl.int64) * N + n_offs[None, :], y,
                 mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _attn512_twoway_k(Q, K, V, TWL, O, sq_b, sq_h, sq_l, sk_b, sk_h, sk_l, sv_b, sv_h, sv_l,
                          so_b, so_h, so_l, L, qk_scale, HAS_TW: tl.constexpr, HQ: tl.constexpr,
                          GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                          D: tl.constexpr, DV: tl.constexpr):
        """Online-softmax FlashAttention for 512D (and 256D) Gemma 4 global heads supporting BOTH causal and
        exact Two-Way bidirectional masks via per-row `twl[b]` — fits sm_120 Blackwell (<64 KB smem, 0 O(L^2) HBM!)."""
        qk_scale = qk_scale.to(tl.float32)
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        part = tl.program_id(2)
        b = bh // HQ
        h = (bh % HQ).to(tl.int64)  # (h * sq_h passes 2^31 on long contiguous rows)
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        offs_v = part * DV + tl.arange(0, DV)
        rows = offs_m.to(tl.int64)

        q = tl.load(Q + b.to(tl.int64) * sq_b + h * sq_h + rows[:, None] * sq_l + offs_d[None, :],
                    mask=offs_m[:, None] < L, other=0.0)
        k_base = K + b.to(tl.int64) * sk_b + (h // GROUP) * sk_h
        v_base = V + b.to(tl.int64) * sv_b + (h // GROUP) * sv_h

        if HAS_TW:
            tw_b = tl.load(TWL + b).to(tl.int32)
            hi_causal = tl.minimum(m0 + BLOCK_M, L)
            hi_tw = tl.where(m0 <= tw_b, tl.minimum(tw_b + 1, L), 0)
            hi = tl.maximum(hi_causal, hi_tw)
        else:
            tw_b = -1
            hi = tl.minimum(m0 + BLOCK_M, L)

        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, DV], tl.float32)

        for start in tl.range(0, hi, BLOCK_N):
            offs_k = start + offs_n
            keys = offs_k.to(tl.int64)
            k = tl.load(k_base + keys[None, :] * sk_l + offs_d[:, None], mask=offs_k[None, :] < L, other=0.0)
            s = tl.dot(q, k) * qk_scale
            if HAS_TW:
                in_tw = (offs_m[:, None] <= tw_b) & (offs_k[None, :] <= tw_b)
                valid = (offs_k[None, :] < L) & ((offs_m[:, None] >= offs_k[None, :]) | in_tw)
            else:
                valid = (offs_k[None, :] < L) & (offs_m[:, None] >= offs_k[None, :])
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_use[:, None])
            alpha = tl.math.exp2(m_i - m_use)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + keys[:, None] * sv_l + offs_v[None, :], mask=offs_k[:, None] < L, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
        tl.store(O + b.to(tl.int64) * so_b + h * so_h + rows[:, None] * so_l + offs_v[None, :],
                 acc.to(O.dtype.element_ty), mask=offs_m[:, None] < L)


    @triton.jit
    def _workset_attn_k(Q, K, V, QPOS, TWL, O, sq_b, sq_h, sq_m, sk_b, sk_h, sk_l, sv_b, sv_h, sv_l,
                        so_b, so_h, so_m, M_q, Lk, qk_scale, WINDOW: tl.constexpr, HAS_TW: tl.constexpr,
                        HQ: tl.constexpr, GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        D: tl.constexpr, DV: tl.constexpr):
        """Working-Set Sparse-Query FlashAttention over Shared Full-Document KV (sm_120 Blackwell <64 KB smem).
        Skips out-of-window document keys in O(1) on sliding layers (20/24 Core layers) and preserves exact
        true-position causal + Two-Way (`twl`) masks on global layers (4/24 Core layers)!"""
        qk_scale = qk_scale.to(tl.float32)
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        part = tl.program_id(2)
        b = bh // HQ
        h = (bh % HQ).to(tl.int64)  # (h * sq_h passes 2^31 on long contiguous rows)
        m0 = pid_m * BLOCK_M
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        offs_v = part * DV + tl.arange(0, DV)
        valid_m = offs_m < M_q

        qpos = tl.load(QPOS + b.to(tl.int64) * M_q + offs_m, mask=valid_m, other=-1).to(tl.int32)
        q_max = tl.max(qpos, 0)
        q_min = tl.min(tl.where(valid_m, qpos, Lk), 0)

        rows = offs_m.to(tl.int64)
        q = tl.load(Q + b.to(tl.int64) * sq_b + h * sq_h + rows[:, None] * sq_m + offs_d[None, :],
                    mask=valid_m[:, None], other=0.0)
        k_base = K + b.to(tl.int64) * sk_b + (h // GROUP) * sk_h
        v_base = V + b.to(tl.int64) * sv_b + (h // GROUP) * sv_h

        if WINDOW > 0:
            tw_b = -1
            raw_lo = tl.maximum(0, q_min - WINDOW + 1)
            lo = (raw_lo // BLOCK_N) * BLOCK_N
            hi = tl.minimum(Lk, q_max + 1)
        elif HAS_TW:
            tw_b = tl.load(TWL + b).to(tl.int32)
            lo = 0
            hi_c = tl.minimum(Lk, q_max + 1)
            hi_tw = tl.where(q_min <= tw_b, tl.minimum(tw_b + 1, Lk), 0)
            hi = tl.maximum(hi_c, hi_tw)
        else:
            tw_b = -1
            lo = 0
            hi = tl.minimum(Lk, q_max + 1)

        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, DV], tl.float32)

        for start in tl.range(lo, hi, BLOCK_N):
            offs_k = start + offs_n
            keys = offs_k.to(tl.int64)
            k = tl.load(k_base + keys[None, :] * sk_l + offs_d[:, None], mask=offs_k[None, :] < Lk, other=0.0)
            s = tl.dot(q, k) * qk_scale
            if WINDOW > 0:
                diff = qpos[:, None] - offs_k[None, :]
                valid = valid_m[:, None] & (offs_k[None, :] < Lk) & (diff >= 0) & (diff < WINDOW)
            elif HAS_TW:
                in_tw = (qpos[:, None] <= tw_b) & (offs_k[None, :] <= tw_b)
                valid = valid_m[:, None] & (offs_k[None, :] < Lk) & ((qpos[:, None] >= offs_k[None, :]) | in_tw)
            else:
                valid = valid_m[:, None] & (offs_k[None, :] < Lk) & (qpos[:, None] >= offs_k[None, :])
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.math.exp2(s - m_safe[:, None])
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + keys[:, None] * sv_l + offs_v[None, :], mask=offs_k[:, None] < Lk, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / tl.maximum(l_i[:, None], 1e-12)
        tl.store(O + b.to(tl.int64) * so_b + h * so_h + rows[:, None] * so_m + offs_v[None, :],
                 acc.to(O.dtype.element_ty), mask=valid_m[:, None])

    @triton_op("basal::varloop_gemma4_rms", mutates_args=())
    def op_gemma4_rms(x: torch.Tensor, w: torch.Tensor, eps: float, has_w: bool) -> torch.Tensor:
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        M = x2.shape[0]
        y = torch.empty_like(x2)
        if M:
            bd = triton.next_power_of_2(D)
            wrap_triton(_gemma4_rms_k)[(M,)](
                x2, w.contiguous(), y, M, D, eps, HAS_W=has_w, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return y.reshape(shape)

    @triton_op("basal::varloop_gemma_gelu_mul_rowfp8", mutates_args=())
    def op_gemma_gelu_mul_rowfp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        I = gu.shape[-1] // 2
        g2 = gu.reshape(-1, 2 * I).contiguous()
        M = g2.shape[0]
        qo = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=gu.device)
        so = torch.empty((M,), dtype=torch.float32, device=gu.device)
        if M:
            blk = min(1024, triton.next_power_of_2(I))
            wrap_triton(_gemma_gelu_mul_rowfp8_k)[(M,)](g2, qo, so, M, I, BLOCK=blk, num_warps=4 if blk <= 512 else 8)
        return qo, so

    @triton_op("basal::varloop_grouped_fp8_mm", mutates_args=())
    def op_grouped_fp8_mm(xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor,
                          offs: torch.Tensor, tile_offs: torch.Tensor, bm: int,
                          out_bf16: bool, fast_accum: bool = True) -> torch.Tensor:
        T, K = xq.shape
        E, N, _ = wq.shape
        out_dt = torch.bfloat16 if out_bf16 else torch.float16
        out = torch.empty((T, N), dtype=out_dt, device=xq.device)
        if T == 0:
            return out
        bn = 128 if N >= 128 else 64
        bk = 64 if (K >= 64 and K % 64 == 0) else 32
        nk = K // bk
        log2_e = max(1, (E - 1).bit_length())
        max_tiles = (T + bm - 1) // bm + E
        grid = (max_tiles, triton.cdiv(N, bn))
        wrap_triton(_grouped_fp8_mm_k)[grid](
            xq, xs, wq, ws, offs, tile_offs, out, E, N, nk,
            LOG2_E=log2_e, BM=bm, BN=bn, BK=bk, FAST=fast_accum,
            num_warps=4, num_stages=2 if bk >= 64 else 1)
        return out

    @triton_op("basal::varloop_attn512_twoway", mutates_args=())
    def op_attn512_twoway(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, twl: torch.Tensor,
                          scale: float, has_tw: bool) -> torch.Tensor:
        _check_attn_qkv(q, k, v, name="basal::varloop_attn512_twoway", same_len=True)
        B, Hq, L, D = q.shape
        if has_tw:
            twl = _expand_twl(twl, B, q.device, "basal::varloop_attn512_twoway")
        same = v is k
        q = q if q.stride(-1) == 1 else q.contiguous()
        k = k if k.stride(-1) == 1 else k.contiguous()
        v = k if same else (v if v.stride(-1) == 1 else v.contiguous())
        o = torch.empty_like(q)
        if L == 0:
            return o
        # 32x32x2 tiles (~64 KB smem) fit Blackwell sm_120, Ada sm_89, Hopper sm_90, and Ampere sm_80!
        bm, bn = 32, 32
        dsplit = 2 if D >= 256 else 1
        n_m = (L + bm - 1) // bm
        wrap_triton(_attn512_twoway_k)[(n_m, B * Hq, dsplit)](
            q, k, v, twl, o,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            L, scale * 1.4426950408889634,
            HAS_TW=has_tw, HQ=Hq, GROUP=Hq // k.shape[1],
            BLOCK_M=bm, BLOCK_N=bn, D=D, DV=D // dsplit,
            num_warps=4, num_stages=1)
        return o


    @triton_op("basal::varloop_workset_attn", mutates_args=())
    def op_workset_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, qpos: torch.Tensor,
                        twl: torch.Tensor, scale: float, window: int, has_tw: bool) -> torch.Tensor:
        _check_attn_qkv(q, k, v, name="basal::varloop_workset_attn", same_len=False)
        B, Hq, M_q, D = q.shape
        qpos = _expand_qpos(qpos, B, M_q, q.device, "basal::varloop_workset_attn")
        if has_tw:
            twl = _expand_twl(twl, B, q.device, "basal::varloop_workset_attn")
        Lk = k.shape[2]
        same = v is k
        q = q if q.stride(-1) == 1 else q.contiguous()
        k = k if k.stride(-1) == 1 else k.contiguous()
        v = k if same else (v if v.stride(-1) == 1 else v.contiguous())
        o = torch.empty_like(q)
        if M_q == 0:
            return o
        bm, bn = 32, 32
        dsplit = 2 if D >= 256 else 1
        n_m = (M_q + bm - 1) // bm
        wrap_triton(_workset_attn_k)[(n_m, B * Hq, dsplit)](
            q, k, v, qpos, twl, o,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            M_q, Lk, scale * 1.4426950408889634,
            WINDOW=int(window), HAS_TW=has_tw, HQ=Hq, GROUP=Hq // k.shape[1],
            BLOCK_M=bm, BLOCK_N=bn, D=D, DV=D // dsplit,
            num_warps=4, num_stages=1)
        return o

    return (op_rms_unit, op_delta_rms_unit, op_prep_qkv, op_mix_rmsnorm_qkv,
            op_prep_mlp, op_mix_rmsnorm_mlp, op_mix_gemma_ff, op_gemma_gelu_mul,
            op_quant_rowfp8, op_rms_rowfp8, op_add_rms_rowfp8, op_swiglu_rowfp8,
            op_mix_rmsnorm_qkv_rowfp8, op_mix_rmsnorm_mlp_rowfp8,
            op_gemma4_rms, op_gemma_gelu_mul_rowfp8, op_grouped_fp8_mm, op_attn512_twoway, op_workset_attn)


def prepare():
    """Build the Triton ops on a CUDA machine; whether they are built. Without Triton (a CUDA build of torch that has
    none) it returns False, and the wrappers run their PyTorch reference instead of failing on the import."""
    if torch.cuda.is_available() and not _OPS:
        try:
            import triton  # noqa: F401
        except ImportError:
            return False
        with _BUILD:
            if _BUILD_ERROR:
                raise RuntimeError(f"the VarLoop Triton kernels failed to build: {_BUILD_ERROR[0]!r} (restart the "
                                   "server once the cause is fixed)") from _BUILD_ERROR[0]
            if not _OPS:
                try:
                    _OPS.extend(_build())
                except Exception as exc:
                    _BUILD_ERROR.append(exc)
                    raise
    return bool(_OPS)


def _same_rows(x, rows=(), vecs=()):
    """The CUDA row kernels read each operand in rows as x's [M, D] rows and each in vecs as D values, with no
    broadcasting (the PyTorch reference broadcasts): a smaller operand would be read past its end. Raises instead."""
    D = x.shape[-1]
    for t in rows:
        if t is not None and (t.ndim < 1 or t.shape[-1] != D or t.numel() != x.numel()):
            raise ValueError(f"VarLoop row kernel: an operand of shape {tuple(t.shape)} for rows of shape "
                             f"{tuple(x.shape)}; expand it to the rows' shape (the CUDA kernels do not broadcast)")
    for t in vecs:
        if t is not None and t.numel() != D:
            raise ValueError(f"VarLoop row kernel: a weight of shape {tuple(t.shape)} for rows of width {D}; pass "
                             f"{D} values")


def varloop_rms_unit(x, eps=1e-6):
    if x.is_cuda and prepare():
        return torch.ops.basal.varloop_rms_unit(x, float(eps))
    return _rms_unit_ref(x, eps)


def varloop_delta_rms_unit(h, anchor, eps=1e-6):
    if h.is_cuda and prepare():
        _same_rows(h, (anchor,))
        return torch.ops.basal.varloop_delta_rms_unit(h, anchor, float(eps))
    return _rms_unit_ref(h - anchor, eps)


def varloop_prep_qkv(x, v2_hat, v3_hat, beta_qkv, eps=1e-6):
    """Returns (x_hat [M, D], m_hat_qkv [3, M, D])."""
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat))
        return torch.ops.basal.varloop_prep_qkv(x, v2_hat, v3_hat, beta_qkv, float(eps))
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    v2 = v2_hat.reshape(-1, D)
    v3 = v3_hat.reshape(-1, D)
    b = beta_qkv.reshape(-1, 3, 2)
    xh = _rms_unit_ref(x2, eps)
    mhs = []
    for c in range(3):
        mc = b[:, c, 0:1] * v2 + b[:, c, 1:2] * v3
        mhs.append(_rms_unit_ref(mc, eps))
    return xh, torch.stack(mhs, dim=0)


def varloop_mix_rmsnorm_qkv(x, v2_hat, v3_hat, beta_qkv, fg_qkv, ln_w, eps=1e-6, gemma_norm=False):
    """Returns stacked [3, M, D] = (h_q, h_k, h_v) after cross-loop gate + input_layernorm."""
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat), (ln_w,))
        return torch.ops.basal.varloop_mix_rmsnorm_qkv(x, v2_hat, v3_hat, beta_qkv, fg_qkv, ln_w, float(eps),
                                                       bool(gemma_norm))
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    v2 = v2_hat.reshape(-1, D)
    v3 = v3_hat.reshape(-1, D)
    b = beta_qkv.reshape(-1, 3, 2)
    fg = fg_qkv.reshape(3, -1, 2 * D)
    outs = []
    for c in range(3):
        mc = b[:, c, 0:1] * v2 + b[:, c, 1:2] * v3
        fz = torch.tanh(fg[c, :, :D]).to(x.dtype)
        gz = torch.tanh(fg[c, :, D:]).to(x.dtype)
        mixed = (1.0 - fz) * x2 + gz * mc
        outs.append(_rmsnorm_ref(mixed, ln_w, eps, gemma_norm=gemma_norm))
    return torch.stack(outs, dim=0)


def varloop_prep_mlp(x, v2_hat, v3_hat, beta_m, eps=1e-6):
    """Returns cat([x_hat, m_hat], -1) [M, 2*D]."""
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat))
        return torch.ops.basal.varloop_prep_mlp(x, v2_hat, v3_hat, beta_m, float(eps))
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    v2 = v2_hat.reshape(-1, D)
    v3 = v3_hat.reshape(-1, D)
    b = beta_m.reshape(-1, 2)
    m = b[:, 0:1] * v2 + b[:, 1:2] * v3
    return torch.cat([_rms_unit_ref(x2, eps), _rms_unit_ref(m, eps)], dim=-1)


def varloop_mix_rmsnorm_mlp(x, v2_hat, v3_hat, beta_m, fg_m, ln_w, eps=1e-6, gemma_norm=False):
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat), (ln_w,))
        return torch.ops.basal.varloop_mix_rmsnorm_mlp(x, v2_hat, v3_hat, beta_m, fg_m, ln_w, float(eps),
                                                       bool(gemma_norm))
    shape, D = x.shape, x.shape[-1]
    x2 = x.reshape(-1, D)
    v2 = v2_hat.reshape(-1, D)
    v3 = v3_hat.reshape(-1, D)
    b = beta_m.reshape(-1, 2)
    fg = fg_m.reshape(-1, 2 * D)
    m = b[:, 0:1] * v2 + b[:, 1:2] * v3
    fz = torch.tanh(fg[:, :D]).to(x.dtype)
    gz = torch.tanh(fg[:, D:]).to(x.dtype)
    mixed = (1.0 - fz) * x2 + gz * m
    return _rmsnorm_ref(mixed, ln_w, eps, gemma_norm=gemma_norm).reshape(shape)


def varloop_mix_gemma_ff(x, v2_hat, v3_hat, beta_m, fg_m, ln1_w, ln2_w, eps=1e-6):
    """Gemma 4 MoE MLP gate -> (x_ff, pre_ff_ln1(x_ff), pre_ff_ln2(x_ff)) in one fused pass."""
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat), (ln1_w, ln2_w))
        return torch.ops.basal.varloop_mix_gemma_ff(x, v2_hat, v3_hat, beta_m, fg_m, ln1_w, ln2_w, float(eps))
    shape, D = x.shape, x.shape[-1]
    x2 = x.reshape(-1, D)
    v2 = v2_hat.reshape(-1, D)
    v3 = v3_hat.reshape(-1, D)
    b = beta_m.reshape(-1, 2)
    fg = fg_m.reshape(-1, 2 * D)
    m = b[:, 0:1] * v2 + b[:, 1:2] * v3
    fz = torch.tanh(fg[:, :D]).to(x.dtype)
    gz = torch.tanh(fg[:, D:]).to(x.dtype)
    raw = ((1.0 - fz) * x2 + gz * m).reshape(shape)
    return raw, _rmsnorm_ref(raw, ln1_w, eps, gemma_norm=True), _rmsnorm_ref(raw, ln2_w, eps, gemma_norm=True)


def gemma_gelu_mul(gu):
    if gu.is_cuda and prepare():
        return torch.ops.basal.gemma_gelu_mul(gu)
    g, u = gu.chunk(2, dim=-1)
    return F.gelu(g, approximate="tanh") * u


# ---------------------------------------------------------------------------
# Fast cuBLAS Rowwise-FP8 (per-row activation scale x per-channel weight scale)
# ~1.85x faster than BF16 on Blackwell/Hopper with zero external dependencies!
# ---------------------------------------------------------------------------
MAX_ROW = 65_536  # the widest row the one-tile row FP8 kernels take (_quant_rowfp8_k: BLOCK_D = next_power_of_2(D)
#                   holds the whole row); the basal models' widest row FP8 input is 21,504, an MLP intermediate


def check_row(width: int, what: str) -> None:
    """Refuses, at load, a row FP8 input wider than MAX_ROW: the one-tile kernel was neither built nor tested
    for one, so such a model is served in another mode instead of on an untried kernel."""
    if int(width) > MAX_ROW:
        raise ValueError(f"row FP8: {what} takes rows of {int(width)} values, wider than the row FP8 kernels take "
                         f"({MAX_ROW}; the basal models' widest is 21504): serve this model without row FP8 "
                         f"(--mode bf16, or --fp8-scaling block where the model takes it)")


class RowFP8Linear(torch.nn.Module):
    """Per-channel weight FP8 E4M3 linear with cuBLAS torch._scaled_mm rowwise activation scaling.
    Supports zero-copy `.part(offset, size)` views so Pass 1 uses merged qkv while Pass t>=2 uses q/k/v slices."""

    def __init__(self, weight_q: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        # weight_q: [N, K] float8_e4m3fn row-major -> weight_q.t() is [K, N] col-major (native _scaled_mm layout!)
        # weight_scale: [1, N] float32 contiguous
        self.register_buffer("weight", weight_q)
        self.register_buffer("weight_scale", weight_scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None
        self.out_features, self.in_features = int(weight_q.shape[0]), int(weight_q.shape[1])
        check_row(self.in_features, f"a linear with {self.in_features} inputs")

    @classmethod
    def fits(cls, mod: torch.nn.Module) -> bool:
        return (isinstance(mod, torch.nn.Linear)
                and mod.in_features % 16 == 0 and mod.out_features % 16 == 0)

    @classmethod
    @torch.no_grad()
    def of(cls, mod: torch.nn.Linear) -> "RowFP8Linear":
        w = mod.weight.detach()
        ws = (w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0)  # [N, 1]
        wq = (w.float() / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        ws_col = ws.t().contiguous()  # [1, N]
        b = None if mod.bias is None else mod.bias.detach().clone()
        return cls(wq, ws_col, b)

    def part(self, offset: int, size: int) -> "RowFP8Linear":
        """Zero-copy output-channel slice view preserving col-major _scaled_mm layout."""
        b = None if self.bias is None else self.bias[offset: offset + size]
        return RowFP8Linear(self.weight[offset: offset + size], self.weight_scale[:, offset: offset + size].contiguous(), b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, s = quant_rowfp8(x)
        return rowfp8_mm(q, s, self.weight, self.weight_scale, self.bias, x.dtype, x.numel() // self.in_features,
                         (*x.shape[:-1], self.out_features))


def quant_rowfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda and x.shape[-1] <= MAX_ROW and prepare():  # (wider: the torch reference below, on the GPU too)
        return torch.ops.basal.varloop_quant_rowfp8(x)
    D = x.shape[-1]
    x2 = x.reshape(-1, D).float()
    M = x2.shape[0]
    Mp = ((M + 15) // 16) * 16
    if Mp > M:
        x2 = F.pad(x2, (0, 0, 0, Mp - M))
    s = x2.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0
    q = (x2 / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, s


def add_rmsnorm_rowfp8(h: torch.Tensor, res: torch.Tensor | None, w: torch.Tensor, eps: float):
    """Fused residual add + RMSNorm + per-row FP8 quant -> (h_out, q [Mp, D], s [Mp, 1])."""
    if h.is_cuda and prepare():
        _same_rows(h, (res,), (w,))
        if res is None:
            q, s = torch.ops.basal.varloop_rms_rowfp8(h, w, float(eps))
            return h, q, s
        return torch.ops.basal.varloop_add_rms_rowfp8(h, res, w, float(eps))
    ho = h if res is None else (h + res)
    y = _rmsnorm_ref(ho, w, eps, gemma_norm=False)
    q, s = quant_rowfp8(y)
    return ho, q, s


def swiglu_rowfp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if gu.is_cuda and prepare():
        return torch.ops.basal.varloop_swiglu_rowfp8(gu)
    g, u = gu.chunk(2, dim=-1)
    y = F.silu(g) * u
    return quant_rowfp8(y)


def varloop_mix_rmsnorm_qkv_rowfp8(x, v2_hat, v3_hat, beta_qkv, fg_qkv, ln_w, eps=1e-6, gemma_norm=False):
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat), (ln_w,))
        return torch.ops.basal.varloop_mix_rmsnorm_qkv_rowfp8(
            x, v2_hat, v3_hat, beta_qkv, fg_qkv, ln_w, float(eps), bool(gemma_norm))
    h_qkv = varloop_mix_rmsnorm_qkv(x, v2_hat, v3_hat, beta_qkv, fg_qkv, ln_w, eps, gemma_norm=gemma_norm)
    qs, ss = [], []
    for c in range(3):
        qc, sc = quant_rowfp8(h_qkv[c])
        qs.append(qc)
        ss.append(sc)
    return torch.stack(qs, dim=0), torch.stack(ss, dim=0)


def varloop_mix_rmsnorm_mlp_rowfp8(x, v2_hat, v3_hat, beta_m, fg_m, ln_w, eps=1e-6, gemma_norm=False):
    if x.is_cuda and prepare():
        _same_rows(x, (v2_hat, v3_hat), (ln_w,))
        return torch.ops.basal.varloop_mix_rmsnorm_mlp_rowfp8(
            x, v2_hat, v3_hat, beta_m, fg_m, ln_w, float(eps), bool(gemma_norm))
    y = varloop_mix_rmsnorm_mlp(x, v2_hat, v3_hat, beta_m, fg_m, ln_w, eps, gemma_norm=gemma_norm)
    return quant_rowfp8(y)


def rowfp8_mm(q: torch.Tensor, s: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor,
              bias: torch.Tensor | None, out_dtype: torch.dtype, m_orig: int, out_shape) -> torch.Tensor:
    """Fast cuBLAS FP8 GEMM: q [Mp, K] e4m3, s [Mp, 1] fp32, w_q [N, K] e4m3, w_s [1, N] fp32 -> out_shape.
    Fast accumulation unless --fp8-accum full or --deterministic turned it off (engine.FP8_FAST_ACCUM), as in the
    other engines' FP8 GEMMs."""
    if m_orig == 0:
        return torch.empty(out_shape, dtype=out_dtype, device=q.device)
    if q.is_cuda and out_dtype == torch.bfloat16:
        from .engine import FP8_FAST_ACCUM
        y = torch._scaled_mm(
            q, w_q.t(), scale_a=s, scale_b=w_s,
            bias=None if bias is None else bias.to(out_dtype),
            out_dtype=out_dtype, use_fast_accum=FP8_FAST_ACCUM[0])[:m_orig]
        return y.reshape(out_shape)
    y = (q[:m_orig].float() * s[:m_orig]) @ (w_q.float() * w_s.t()).t()
    if bias is not None:
        y = y + bias.float()
    return y.to(out_dtype).reshape(out_shape)


def _can_grouped_mm(x, gate_up_proj):
    return (x.is_cuda
            and hasattr(torch, "_grouped_mm")
            and x.dtype in (torch.bfloat16, torch.float16)
            and gate_up_proj.dtype == x.dtype
            and x.shape[-1] % 8 == 0
            and gate_up_proj.shape[1] % 16 == 0
            and torch.cuda.get_device_capability(x.device) >= (9, 0))


def grouped_moe_forward(x, top_k_index, top_k_weights, gate_up_proj, down_proj):
    """Zero-sync grouped GEMM forward for Gemma 4 128-expert MoE (replaces transformers' 128-iter Python loop!).

    Args:
        x:              [M, D] normalized hidden states (output of pre_feedforward_layernorm_2)
        top_k_index:    [M, K] selected expert indices in 0..E-1
        top_k_weights:  [M, K] per-expert routing weights (already normalized & scaled by per_expert_scale)
        gate_up_proj:   [E, 2*I, D] stacked expert gate+up weights
        down_proj:      [E, D, I] stacked expert down weights
    Returns:
        out:            [M, D] in x.dtype (exact match to Gemma4TextExperts.forward up to bf16 rounding)
    """
    M, D = x.shape
    E = gate_up_proj.shape[0]
    if M == 0:
        return torch.zeros_like(x)
    if _can_grouped_mm(x, gate_up_proj):
        K = top_k_index.shape[1]
        flat_e = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1)
        # Sort token-expert pairs by expert id (zero CPU sync!)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e.index_select(0, order)
        tok_idx = torch.div(order, K, rounding_mode="floor")
        sorted_x = x.index_select(0, tok_idx)
        sorted_w = flat_w.index_select(0, order).to(x.dtype)
        # Cumulative token counts per expert: [E] int32 strictly on GPU (zero CPU sync, CUDA-graph capturable!)
        counts = torch.zeros(E, dtype=torch.int32, device=x.device)
        counts.scatter_add_(0, sorted_e, torch.ones(sorted_e.shape, dtype=torch.int32, device=x.device))
        offs = counts.cumsum(0, dtype=torch.int32)
        gu = torch._grouped_mm(sorted_x, gate_up_proj.transpose(1, 2), offs=offs)
        mid = gemma_gelu_mul(gu)
        y = torch._grouped_mm(mid, down_proj.transpose(1, 2), offs=offs)
        y = (y * sorted_w[:, None]).to(x.dtype)
        out_mk = torch.empty((M * K, D), device=x.device, dtype=x.dtype)
        out_mk.index_copy_(0, order, y)
        return out_mk.view(M, K, D).sum(dim=1)

    # Exact fallback (CPU / fp32 / pre-Hopper CUDA)
    out = torch.zeros_like(x)
    K = top_k_index.shape[1]
    flat_e = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1)
    tok_ids = torch.arange(M, device=x.device).repeat_interleave(K)
    for e in torch.unique(flat_e):
        ei = int(e.item())
        sel = flat_e == e
        t_idx = tok_ids[sel]
        w_sel = flat_w[sel]
        gu = F.linear(x.index_select(0, t_idx), gate_up_proj[ei])
        g, u = gu.chunk(2, dim=-1)
        mid = F.gelu(g, approximate="tanh") * u
        ye = F.linear(mid, down_proj[ei]) * w_sel[:, None]
        # (a token picks an expert once, so t_idx has no repeats: read, add and write back rounds as index_add_ does,
        # and runs under --deterministic on the Apple GPU, where index_add_ has no deterministic kernel)
        out.index_copy_(0, t_idx, out.index_select(0, t_idx) + ye.to(out.dtype))
    return out


# ---------------------------------------------------------------------------
# Fast Gemma 4 VarLoop Kernels: Fused RMSNorm, Rowwise-FP8 MoE Experts, & 512D Two-Way FlashAttn
# ---------------------------------------------------------------------------
def gemma4_rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Fused Gemma 4 RMSNorm (fp32 variance + optional fp32 weight) — replaces 6 eager ops per call."""
    if x.is_cuda and prepare():
        _same_rows(x, (), (w,))
        w_arg = w if w is not None else x.new_empty(1)
        return torch.ops.basal.varloop_gemma4_rms(x, w_arg, float(eps), w is not None)
    return _rmsnorm_ref(x, w, eps, gemma_norm=True)


def gemma_gelu_mul_rowfp8(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused gelu_pytorch_tanh(gate) * up + per-row FP8 E4M3 quantization -> (q [M, I], s [M])."""
    if gu.is_cuda and prepare():
        return torch.ops.basal.varloop_gemma_gelu_mul_rowfp8(gu)
    g, u = gu.chunk(2, dim=-1)
    y = (F.gelu(g.float(), approximate="tanh") * u.float()).reshape(-1, g.shape[-1])
    s = y.abs().amax(dim=1).clamp(min=1e-12) / 448.0
    q = (y / s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, s


class FP8Experts(torch.nn.Module):
    """Per-channel FP8 E4M3 quantized MoE experts (`gate_up_proj`, `down_proj`): cuts MoE HBM reads & VRAM by 2x!"""

    def __init__(self, gu_q: torch.Tensor, gu_s: torch.Tensor, down_q: torch.Tensor, down_s: torch.Tensor):
        super().__init__()
        self.register_buffer("gate_up_q", gu_q)      # [E, 2*I, D] float8_e4m3fn
        self.register_buffer("gate_up_s", gu_s)      # [E, 2*I]    float32
        self.register_buffer("down_q", down_q)       # [E, D, I]   float8_e4m3fn
        self.register_buffer("down_s", down_s)       # [E, D]      float32
        self.num_experts = int(gu_q.shape[0])
        check_row(gu_q.shape[2], f"an FP8 expert with {int(gu_q.shape[2])} inputs")

    @classmethod
    def fits(cls, experts) -> bool:
        gu = getattr(experts, "gate_up_proj", None)
        dn = getattr(experts, "down_proj", None)
        return (gu is not None and dn is not None
                and gu.ndim == 3 and dn.ndim == 3
                and gu.shape[2] % 32 == 0 and dn.shape[2] % 32 == 0
                and gu.shape[1] % 16 == 0 and dn.shape[1] % 16 == 0)

    @classmethod
    @torch.no_grad()
    def of(cls, experts) -> "FP8Experts":
        gu = experts.gate_up_proj.detach()
        dn = experts.down_proj.detach()
        gu_s = (gu.float().abs().amax(dim=-1).clamp(min=1e-12) / 448.0).contiguous()  # [E, 2*I]
        gu_q = (gu.float() / gu_s[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        dn_s = (dn.float().abs().amax(dim=-1).clamp(min=1e-12) / 448.0).contiguous()  # [E, D]
        dn_q = (dn.float() / dn_s[:, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return cls(gu_q, gu_s, dn_q, dn_s)


def _can_grouped_fp8_mm(x: torch.Tensor, fp8_experts: FP8Experts) -> bool:
    return (x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and fp8_experts.gate_up_q.shape[2] % 32 == 0
            and fp8_experts.down_q.shape[2] % 32 == 0
            and torch.cuda.get_device_capability(x.device) >= (8, 9))


def grouped_moe_forward_fp8(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
                            fp8_experts: FP8Experts) -> torch.Tensor:
    """Zero-sync FP8 Tensor Core 128-expert MoE forward (quantizes x ONCE before 8x gather -> 2x less HBM!)."""
    M, D = x.shape
    if M == 0:
        return torch.zeros_like(x)
    E = fp8_experts.num_experts
    K = top_k_index.shape[1]
    if _can_grouped_fp8_mm(x, fp8_experts) and prepare():
        # Quantize [M, D] ONCE before K=8 gather (8x fewer quant ops & 2x smaller gather bytes!)
        xq_m, xs_m = quant_rowfp8(x)
        xq_m = xq_m[:M]
        xs_m = xs_m[:M, 0].contiguous()

        flat_e = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e.index_select(0, order)
        tok_idx = torch.div(order, K, rounding_mode="floor")
        sorted_xq = xq_m.index_select(0, tok_idx).contiguous()
        sorted_xs = xs_m.index_select(0, tok_idx).contiguous()
        sorted_w = flat_w.index_select(0, order).to(x.dtype)

        counts = torch.zeros(E, dtype=torch.int32, device=x.device)
        counts.scatter_add_(0, sorted_e, torch.ones(sorted_e.shape, dtype=torch.int32, device=x.device))
        offs = counts.cumsum(0, dtype=torch.int32)
        bm = 32 if M * K < 8192 else 64
        tile_offs = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
        out_bf16 = x.dtype == torch.bfloat16

        from .engine import FP8_FAST_ACCUM
        fast_accum = bool(FP8_FAST_ACCUM[0])
        gu = torch.ops.basal.varloop_grouped_fp8_mm(
            sorted_xq, sorted_xs, fp8_experts.gate_up_q, fp8_experts.gate_up_s, offs, tile_offs, bm, out_bf16,
            fast_accum)
        mid_q, mid_s = gemma_gelu_mul_rowfp8(gu)
        y = torch.ops.basal.varloop_grouped_fp8_mm(
            mid_q, mid_s, fp8_experts.down_q, fp8_experts.down_s, offs, tile_offs, bm, out_bf16, fast_accum)
        y = (y * sorted_w[:, None]).to(x.dtype)
        out_mk = torch.empty((M * K, D), device=x.device, dtype=x.dtype)
        out_mk.index_copy_(0, order, y)
        return out_mk.view(M, K, D).sum(dim=1)

    # Exact dequantized FP8 reference fallback (CPU / fp32 / pre-Ada CUDA)
    xq_m, xs_m = quant_rowfp8(x)
    x_deq = (xq_m[:M].float() * xs_m[:M]).to(torch.float32)
    out_mk = torch.zeros((M * K, D), dtype=torch.float32, device=x.device)
    flat_e = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1).float()
    tok_ids = torch.arange(M, device=x.device).repeat_interleave(K)
    slot_ids = torch.arange(M * K, device=x.device)
    for e in torch.unique(flat_e):
        ei = int(e.item())
        sel = flat_e == e
        t_idx = tok_ids[sel]
        w_sel = flat_w[sel]
        w_gu = fp8_experts.gate_up_q[ei].float() * fp8_experts.gate_up_s[ei][:, None]
        gu = F.linear(x_deq.index_select(0, t_idx), w_gu)
        mid_q, mid_s = gemma_gelu_mul_rowfp8(gu)
        mid_deq = mid_q.float() * mid_s[:, None]
        w_dn = fp8_experts.down_q[ei].float() * fp8_experts.down_s[ei][:, None]
        ye = F.linear(mid_deq, w_dn) * w_sel[:, None]
        out_mk.index_copy_(0, slot_ids[sel], ye)
    return out_mk.view(M, K, D).sum(dim=1).to(x.dtype)


_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _check_attn_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, name: str, same_len: bool) -> None:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"{name}: expected 4D q/k/v tensors, got {q.ndim}D/{k.ndim}D/{v.ndim}D")
    if k.device != q.device or v.device != q.device or k.is_cuda != q.is_cuda or v.is_cuda != q.is_cuda:
        raise ValueError(f"{name}: q/k/v must be on the same device, got {q.device}/{k.device}/{v.device}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"{name}: q/k/v must have the same dtype, got {q.dtype}/{k.dtype}/{v.dtype}")
    B, Hq, L, D = q.shape
    Hkv = k.shape[1]
    if Hq <= 0 or Hkv <= 0 or Hq % Hkv != 0:
        raise ValueError(f"{name}: query heads ({Hq}) must be a positive multiple of key/value heads ({Hkv})")
    if k.shape[0] != B or k.shape[3] != D or (same_len and k.shape[2] != L):
        raise ValueError(f"{name}: k shape {tuple(k.shape)} incompatible with q shape {tuple(q.shape)}")
    if v.shape != k.shape:
        raise ValueError(f"{name}: v shape {tuple(v.shape)} does not match k shape {tuple(k.shape)}")


def _expand_twl(twl: torch.Tensor, B: int, device, name: str) -> torch.Tensor:
    if twl.dtype not in _INT_DTYPES:
        raise ValueError(f"{name}: twl must have an integer dtype, got {twl.dtype}")
    if twl.ndim != 1 or twl.shape[0] not in (1, B):
        raise ValueError(f"{name}: twl must have shape ({B},) or (1,), got {tuple(twl.shape)}")
    return twl.to(dtype=torch.int64, device=device).expand(B).contiguous()


def _expand_qpos(qpos: torch.Tensor, B: int, M_q: int, device, name: str) -> torch.Tensor:
    if qpos.dtype not in _INT_DTYPES:
        raise ValueError(f"{name}: qpos must have an integer dtype, got {qpos.dtype}")
    if qpos.ndim != 2 or qpos.shape[0] not in (1, B) or qpos.shape[1] != M_q:
        raise ValueError(f"{name}: qpos must have shape ({B}, {M_q}) or (1, {M_q}), got {tuple(qpos.shape)}")
    return qpos.to(dtype=torch.int64, device=device).expand(B, M_q).contiguous()


def attn512_twoway(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                   twl: torch.Tensor | None = None) -> torch.Tensor:
    """Fused Triton FlashAttention for 512D (and 256D) global Gemma 4 heads with native GQA & exact Two-Way `twl`.
    Eliminates O(L^2) HBM SDPBackend.MATH materialization on Blackwell sm_120, Hopper sm_90, Ada sm_89, Ampere sm_80!"""
    _check_attn_qkv(q, k, v, name="attn512_twoway", same_len=True)
    B, Hq, L, D = q.shape
    tw_exp = _expand_twl(twl, B, q.device, "attn512_twoway") if twl is not None else None
    if (q.is_cuda and k.is_cuda and v.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
            and k.dtype == q.dtype and v.dtype == q.dtype and k.device == q.device and v.device == q.device
            and D in (64, 128, 256, 512) and k.shape[2] == L and prepare()):
        same = v is k
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = k_c if same else (v if v.stride(-1) == 1 else v.contiguous())
        has_tw = tw_exp is not None
        tw_arg = tw_exp if has_tw else q.new_empty(1, dtype=torch.int64)
        return torch.ops.basal.varloop_attn512_twoway(q_c, k_c, v_c, tw_arg, float(scale), has_tw)
    # Exact PyTorch reference fallback (CPU / fp32)
    g = Hq // k.shape[1]
    k_e = k.repeat_interleave(g, dim=1) if g > 1 else k
    v_e = v.repeat_interleave(g, dim=1) if g > 1 else v
    i = torch.arange(L, device=q.device)
    causal = (i[:, None] >= i[None, :])[None]
    if tw_exp is not None:
        in_tw = (i[:, None] <= tw_exp[:, None, None]) & (i[None, :] <= tw_exp[:, None, None])
        mask = (causal | in_tw)[:, None]
    else:
        mask = causal[:, None].expand(B, 1, L, L)
    return F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=mask, scale=scale)


def workset_gqa_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, qpos: torch.Tensor,
                     scale: float, window: int = 0, twl: torch.Tensor | None = None) -> torch.Tensor:
    """Sparse Working-Set Query [B, Hq, M, D] attending to Full Shared KV [B, Hkv, L, D] at true positions `qpos`."""
    _check_attn_qkv(q, k, v, name="workset_gqa_attn", same_len=False)
    B, Hq, M_q, D = q.shape
    Lk = k.shape[2]
    qp_exp = _expand_qpos(qpos, B, M_q, q.device, "workset_gqa_attn")
    tw_exp = _expand_twl(twl, B, q.device, "workset_gqa_attn") if twl is not None else None
    if (q.is_cuda and k.is_cuda and v.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
            and k.dtype == q.dtype and v.dtype == q.dtype and k.device == q.device and v.device == q.device
            and D in (64, 128, 256, 512) and prepare()):
        same = v is k
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = k_c if same else (v if v.stride(-1) == 1 else v.contiguous())
        has_tw = (tw_exp is not None) and (window <= 0)
        tw_arg = tw_exp if has_tw else q.new_empty(1, dtype=torch.int64)
        return torch.ops.basal.varloop_workset_attn(q_c, k_c, v_c, qp_exp, tw_arg, float(scale), int(window), has_tw)
    # Exact PyTorch reference fallback
    g = Hq // k.shape[1]
    k_e = k.repeat_interleave(g, dim=1) if g > 1 else k
    v_e = v.repeat_interleave(g, dim=1) if g > 1 else v
    k_idx = torch.arange(Lk, device=q.device)[None, None, :]
    qp = qp_exp[:, :, None]
    if window > 0:
        mask = (qp >= k_idx) & ((qp - k_idx) < window)
    elif tw_exp is not None:
        in_tw = (qp <= tw_exp[:, None, None]) & (k_idx <= tw_exp[:, None, None])
        mask = (qp >= k_idx) | in_tw
    else:
        mask = qp >= k_idx
    return F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=mask[:, None], scale=scale)
