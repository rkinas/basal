"""Pure-Triton fused kernels for VarLoop (basal-cortex) looped transformers (basal-engine 3.0.3):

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
import torch
import torch.nn.functional as F

_OPS = []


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

    @triton.jit
    def _tanh(x):
        # Exact fp32 tanh without external libdevice symbols; bounded in [-1, 1] for all finite x.
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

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
        fz = _tanh(f).to(dt).to(tl.float32)
        gz = _tanh(g).to(dt).to(tl.float32)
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
        fz = _tanh(f).to(dt).to(tl.float32)
        gz = _tanh(g).to(dt).to(tl.float32)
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
        act = (0.5 * g * (1.0 + _tanh(c))).to(Y_ptr.dtype.element_ty).to(tl.float32)
        y = (act * u).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * I + offs, y, mask=mask)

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

    return (op_rms_unit, op_delta_rms_unit, op_prep_qkv, op_mix_rmsnorm_qkv,
            op_prep_mlp, op_mix_rmsnorm_mlp, op_mix_gemma_ff, op_gemma_gelu_mul)


def prepare():
    if torch.cuda.is_available() and not _OPS:
        _OPS.extend(_build())


def varloop_rms_unit(x, eps=1e-6):
    if x.is_cuda:
        prepare()
        return torch.ops.basal.varloop_rms_unit(x, float(eps))
    return _rms_unit_ref(x, eps)


def varloop_delta_rms_unit(h, anchor, eps=1e-6):
    if h.is_cuda:
        prepare()
        return torch.ops.basal.varloop_delta_rms_unit(h, anchor, float(eps))
    return _rms_unit_ref(h - anchor, eps)


def varloop_prep_qkv(x, v2_hat, v3_hat, beta_qkv, eps=1e-6):
    """Returns (x_hat [M, D], m_hat_qkv [3, M, D])."""
    if x.is_cuda:
        prepare()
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
    if x.is_cuda:
        prepare()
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
    if x.is_cuda:
        prepare()
        return torch.ops.basal.varloop_prep_mlp(x, v2_hat, v3_hat, beta_m, float(eps))
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    v2 = v2_hat.reshape(-1, D)
    v3 = v3_hat.reshape(-1, D)
    b = beta_m.reshape(-1, 2)
    m = b[:, 0:1] * v2 + b[:, 1:2] * v3
    return torch.cat([_rms_unit_ref(x2, eps), _rms_unit_ref(m, eps)], dim=-1)


def varloop_mix_rmsnorm_mlp(x, v2_hat, v3_hat, beta_m, fg_m, ln_w, eps=1e-6, gemma_norm=False):
    if x.is_cuda:
        prepare()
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
    if x.is_cuda:
        prepare()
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
    if gu.is_cuda:
        prepare()
        return torch.ops.basal.gemma_gelu_mul(gu)
    g, u = gu.chunk(2, dim=-1)
    return F.gelu(g, approximate="tanh") * u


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
        out = torch.zeros_like(x)
        out.index_add_(0, tok_idx, y)
        return out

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
        out.index_add_(0, t_idx, ye.to(out.dtype))
    return out
