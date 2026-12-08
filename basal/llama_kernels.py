"""Pure-Triton fused layer kernels for Llama / Bielik 3.0 (basal/llama_graph.py):
- add_rmsnorm(h, res, w, eps)              fused residual add + RMSNorm (exact LlamaRMSNorm fp32 variance)
- add_rmsnorm_fp8(h, res, w, eps, xs)      fused residual add + RMSNorm + static per-tensor FP8 quant
- qkv_rope(qkv, cos, sin, H, Hkv, D)       fused split-QKV + in-place fp32 RoPE in native NHD layout
- kv_rope(kv, cos, sin, Hkv, D)            fused split-KV + RoPE for last-layer readout slicing / Pass-1 early stop
- q_rope(q, cos, sin, H, D)                fused Q-only RoPE on readout rows
- swiglu(gu)                               fused SiLU(gate) * up from merged gate_up output
- swiglu_fp8(gu, xs)                       fused SiLU(gate) * up + static per-tensor FP8 quant
- swiglu_fp8_block(gu)                     fused SiLU(gate) * up + 1x128 block FP8 quant
  (both quantise the fp32 product: swiglu rounds SiLU(gate) and the product to the input dtype, so swiglu and a
  separate FP8 cast can give other codes at rounding boundaries)
- LosslessMergedFP8Linear                  merged ModelOpt FP8 weights with per-column weight_scale (zero re-quant!)

Every op is registered via torch.library.triton_op on CUDA (zero torch.compile graph breaks, CUDA-graph capturable,
deterministic fixed tiles) and has a PyTorch fallback on CPU / non-CUDA devices: the same maths, not the same bits
everywhere (the RoPE and fused FP8 SwiGLU kernels keep fp32 where the fallback computes in the input dtype).
"""
import threading

import torch
import torch.nn.functional as F

E4M3 = torch.float8_e4m3fn
FP8_MAX = 448.0
_OPS = []
_BUILD = threading.Lock()
_BUILD_ERROR = []


def _validate_rms(h, res, w, xs=None, name="add_rmsnorm"):
    if h.ndim < 1:
        raise ValueError(f"{name}: expected at least 1D tensor, got shape {tuple(h.shape)}")
    D = h.shape[-1]
    if w.numel() != D:
        raise ValueError(f"{name}: weight numel {w.numel()} does not match hidden size {D}")
    if res is not None and res.shape != h.shape:
        raise ValueError(f"{name}: residual shape {tuple(res.shape)} does not match input shape {tuple(h.shape)}")
    if xs is not None and xs.numel() != 1:
        raise ValueError(f"{name}: expected scalar input scale (numel == 1), got shape {tuple(xs.shape)}")


def _validate_rope(x, cos, sin, expected_width, D, name):
    if x.ndim != 3:
        raise ValueError(f"{name}: expected 3D tensor [B, L, {expected_width}], got shape {tuple(x.shape)}")
    if D < 2 or D % 2 != 0:
        raise ValueError(f"{name}: head_dim D must be even and >= 2, got {D}")
    if x.shape[2] != expected_width:
        raise ValueError(f"{name}: expected width {expected_width}, got {x.shape[2]}")
    if cos.shape[-1] != D or sin.shape[-1] != D:
        raise ValueError(f"{name}: expected cos/sin last dim {D}, got {cos.shape[-1]} and {sin.shape[-1]}")


def _validate_swiglu(gu, xs=None, name="swiglu"):
    if gu.ndim < 1 or gu.shape[-1] % 2 != 0:
        raise ValueError(f"{name}: expected even last dimension 2*I, got shape {tuple(gu.shape)}")
    if xs is not None and xs.numel() != 1:
        raise ValueError(f"{name}: expected scalar input scale (numel == 1), got shape {tuple(xs.shape)}")


def _rms_ref(x, w, eps):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _rot_ref(x, cos, sin):
    """x [..., H, D], cos / sin [..., 1, D] -> rotated x in x.dtype."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c1, c2 = cos[..., :half], cos[..., half:]
    s1, s2 = sin[..., :half], sin[..., half:]
    return torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), -1)


def _build():
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    @triton.jit
    def _add_rms_k(H_ptr, R_ptr, W_ptr, HO_ptr, XO_ptr, M, D, eps,
                   HAS_RES: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(H_ptr + row * D + offs, mask=mask, other=0.0)
        if HAS_RES:
            r = tl.load(R_ptr + row * D + offs, mask=mask, other=0.0)
            h = (h.to(tl.float32) + r.to(tl.float32)).to(HO_ptr.dtype.element_ty)
            tl.store(HO_ptr + row * D + offs, h, mask=mask)
        hf = h.to(tl.float32)
        var = tl.sum(hf * hf, axis=0) / D
        inv = tl.math.rsqrt(var + eps)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        y = (hf * inv).to(XO_ptr.dtype.element_ty) * w
        tl.store(XO_ptr + row * D + offs, y, mask=mask)

    @triton.jit
    def _add_rms_fp8_k(H_ptr, R_ptr, W_ptr, HO_ptr, QO_ptr, XS_ptr, M, D, eps,
                       HAS_RES: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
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
        xs = tl.load(XS_ptr).to(tl.float32)
        v = tl.math.div_rn(y, xs)  # (a NaN stays NaN, as the reference's clamp keeps it: tl.maximum returned -448)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(QO_ptr + row * D + offs, q, mask=mask)

    @triton.jit
    def _qkv_rope_k(QKV_ptr, COS_ptr, SIN_ptr, Q_ptr, K_ptr, V_ptr,
                    M, H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
                    HAS_Q: tl.constexpr):
        """One program per (token row, head_index in [0, H + 2*HKV) or [0, 2*HKV))."""
        row = tl.program_id(0).to(tl.int64)
        hi = tl.program_id(1)
        offs = tl.arange(0, HALF)
        tot_h = (H + 2 * HKV) if HAS_Q else (2 * HKV)
        base = row * tot_h * D + hi.to(tl.int64) * D
        if HAS_Q and hi < H:
            c1 = tl.load(COS_ptr + row * D + offs).to(tl.float32)
            c2 = tl.load(COS_ptr + row * D + HALF + offs).to(tl.float32)
            s1 = tl.load(SIN_ptr + row * D + offs).to(tl.float32)
            s2 = tl.load(SIN_ptr + row * D + HALF + offs).to(tl.float32)
            x1 = tl.load(QKV_ptr + base + offs).to(tl.float32)
            x2 = tl.load(QKV_ptr + base + HALF + offs).to(tl.float32)
            y1 = (x1 * c1 - x2 * s1).to(Q_ptr.dtype.element_ty)
            y2 = (x2 * c2 + x1 * s2).to(Q_ptr.dtype.element_ty)
            qbase = row * H * D + hi.to(tl.int64) * D
            tl.store(Q_ptr + qbase + offs, y1)
            tl.store(Q_ptr + qbase + HALF + offs, y2)
        else:
            kh = (hi - H) if HAS_Q else hi
            if kh < HKV:
                c1 = tl.load(COS_ptr + row * D + offs).to(tl.float32)
                c2 = tl.load(COS_ptr + row * D + HALF + offs).to(tl.float32)
                s1 = tl.load(SIN_ptr + row * D + offs).to(tl.float32)
                s2 = tl.load(SIN_ptr + row * D + HALF + offs).to(tl.float32)
                x1 = tl.load(QKV_ptr + base + offs).to(tl.float32)
                x2 = tl.load(QKV_ptr + base + HALF + offs).to(tl.float32)
                y1 = (x1 * c1 - x2 * s1).to(K_ptr.dtype.element_ty)
                y2 = (x2 * c2 + x1 * s2).to(K_ptr.dtype.element_ty)
                kbase = row * HKV * D + kh.to(tl.int64) * D
                tl.store(K_ptr + kbase + offs, y1)
                tl.store(K_ptr + kbase + HALF + offs, y2)
            else:
                vh = kh - HKV
                v1 = tl.load(QKV_ptr + base + offs)
                v2 = tl.load(QKV_ptr + base + HALF + offs)
                vbase = row * HKV * D + vh.to(tl.int64) * D
                tl.store(V_ptr + vbase + offs, v1)
                tl.store(V_ptr + vbase + HALF + offs, v2)

    @triton.jit
    def _q_rope_k(Q_ptr, COS_ptr, SIN_ptr, QO_ptr, M, H: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        hi = tl.program_id(1)
        offs = tl.arange(0, HALF)
        base = row * H * D + hi.to(tl.int64) * D
        c1 = tl.load(COS_ptr + row * D + offs).to(tl.float32)
        c2 = tl.load(COS_ptr + row * D + HALF + offs).to(tl.float32)
        s1 = tl.load(SIN_ptr + row * D + offs).to(tl.float32)
        s2 = tl.load(SIN_ptr + row * D + HALF + offs).to(tl.float32)
        x1 = tl.load(Q_ptr + base + offs).to(tl.float32)
        x2 = tl.load(Q_ptr + base + HALF + offs).to(tl.float32)
        tl.store(QO_ptr + base + offs, (x1 * c1 - x2 * s1).to(QO_ptr.dtype.element_ty))
        tl.store(QO_ptr + base + HALF + offs, (x2 * c2 + x1 * s2).to(QO_ptr.dtype.element_ty))

    @triton.jit
    def _swiglu_k(GU_ptr, Y_ptr, M, I, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < I
        g = tl.load(GU_ptr + row * (2 * I) + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + row * (2 * I) + I + offs, mask=mask, other=0.0).to(tl.float32)
        sg = (g * tl.sigmoid(g)).to(Y_ptr.dtype.element_ty).to(tl.float32)
        y = (sg * u).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * I + offs, y, mask=mask)

    @triton.jit
    def _swiglu_fp8_k(GU_ptr, QO_ptr, XS_ptr, M, I, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < I
        g = tl.load(GU_ptr + row * (2 * I) + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + row * (2 * I) + I + offs, mask=mask, other=0.0).to(tl.float32)
        y = g * tl.sigmoid(g) * u
        xs = tl.load(XS_ptr).to(tl.float32)
        v = tl.math.div_rn(y, xs)  # (a NaN stays NaN, as the reference's clamp keeps it: tl.maximum returned -448)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(QO_ptr + row * I + offs, q, mask=mask)

    @triton.jit
    def _swiglu_fp8_blk_k(GU_ptr, QO_ptr, SO_ptr, M, I, NB):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        offs = blk * 128 + tl.arange(0, 128)
        g = tl.load(GU_ptr + row * (2 * I) + offs).to(tl.float32)
        u = tl.load(GU_ptr + row * (2 * I) + I + offs).to(tl.float32)
        y = g * tl.sigmoid(g) * u
        amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12)
        # a block with a NaN: a NaN scale and codes, as fp8block.act_quant's amax gives (tl.max skipped the NaN)
        bad = tl.max((y != y).to(tl.int32), axis=0)
        s = tl.where(bad > 0, float("nan"), tl.math.div_rn(amax, 448.0))
        v = tl.math.div_rn(y, s)
        q = tl.where(v != v, v, tl.minimum(tl.maximum(v, -448.0), 448.0)).to(tl.float8e4nv)
        tl.store(SO_ptr + row * NB + blk, s)
        tl.store(QO_ptr + row * I + offs, q)

    @triton_op("basal::llama_rmsnorm", mutates_args=())
    def op_rms(h: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        _validate_rms(h, None, w, name="basal::llama_rmsnorm")
        if h.dtype != w.dtype:
            return _rms_ref(h, w, eps)
        shape = h.shape
        D = shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        M = h2.shape[0]
        xo = torch.empty_like(h2)
        if M and D:
            bd = triton.next_power_of_2(D)
            wrap_triton(_add_rms_k)[(M,)](h2, h2, w.contiguous(), h2, xo, M, D, eps,
                                          HAS_RES=False, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return xo.reshape(shape)

    @triton_op("basal::llama_add_rmsnorm", mutates_args=())
    def op_add_rms(h: torch.Tensor, res: torch.Tensor, w: torch.Tensor,
                   eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_rms(h, res, w, name="basal::llama_add_rmsnorm")
        if h.dtype != w.dtype or res.dtype != h.dtype:
            ho = h + res
            return ho, _rms_ref(ho, w, eps)
        shape = h.shape
        D = shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        M = h2.shape[0]
        r2 = res.reshape(-1, D).contiguous()
        ho = torch.empty_like(h2)
        xo = torch.empty_like(h2)
        if M and D:
            bd = triton.next_power_of_2(D)
            wrap_triton(_add_rms_k)[(M,)](h2, r2, w.contiguous(), ho, xo, M, D, eps,
                                          HAS_RES=True, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return ho.reshape(shape), xo.reshape(shape)

    @triton_op("basal::llama_rmsnorm_fp8", mutates_args=())
    def op_rms_fp8(h: torch.Tensor, w: torch.Tensor, eps: float, xs: torch.Tensor) -> torch.Tensor:
        _validate_rms(h, None, w, xs, name="basal::llama_rmsnorm_fp8")
        if h.dtype != w.dtype:
            x = _rms_ref(h, w, eps)
            return (x.float() / xs).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
        shape = h.shape
        D = shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        M = h2.shape[0]
        qo = torch.empty((M, D), dtype=E4M3, device=h.device)
        if M and D:
            bd = triton.next_power_of_2(D)
            wrap_triton(_add_rms_fp8_k)[(M,)](h2, h2, w.contiguous(), h2, qo, xs, M, D, eps,
                                              HAS_RES=False, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return qo.reshape(shape)

    @triton_op("basal::llama_add_rmsnorm_fp8", mutates_args=())
    def op_add_rms_fp8(h: torch.Tensor, res: torch.Tensor, w: torch.Tensor,
                       eps: float, xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_rms(h, res, w, xs, name="basal::llama_add_rmsnorm_fp8")
        if h.dtype != w.dtype or res.dtype != h.dtype:
            ho = h + res
            x = _rms_ref(ho, w, eps)
            return ho, (x.float() / xs).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
        shape = h.shape
        D = shape[-1]
        h2 = h.reshape(-1, D).contiguous()
        M = h2.shape[0]
        r2 = res.reshape(-1, D).contiguous()
        ho = torch.empty_like(h2)
        qo = torch.empty((M, D), dtype=E4M3, device=h.device)
        if M and D:
            bd = triton.next_power_of_2(D)
            wrap_triton(_add_rms_fp8_k)[(M,)](h2, r2, w.contiguous(), ho, qo, xs, M, D, eps,
                                              HAS_RES=True, BLOCK_D=bd, num_warps=4 if bd <= 2048 else 8)
        return ho.reshape(shape), qo.reshape(shape)

    @triton_op("basal::llama_qkv_rope", mutates_args=())
    def op_qkv_rope(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                    H: int, Hkv: int, D: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if D < 2 or (D & (D - 1)) != 0:
            raise ValueError(f"basal::llama_qkv_rope: D must be a power of two >= 2, got {D}")
        _validate_rope(qkv, cos, sin, (H + 2 * Hkv) * D, D, "basal::llama_qkv_rope")
        B, L, _ = qkv.shape
        M = B * L
        q = torch.empty((B, L, H, D), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((B, L, Hkv, D), dtype=qkv.dtype, device=qkv.device)
        v = torch.empty((B, L, Hkv, D), dtype=qkv.dtype, device=qkv.device)
        if M and (H + 2 * Hkv):
            wrap_triton(_qkv_rope_k)[(M, H + 2 * Hkv)](
                qkv.contiguous(), cos.contiguous(), sin.contiguous(), q, k, v,
                M, H=H, HKV=Hkv, D=D, HALF=D // 2, HAS_Q=True, num_warps=2)
        return q, k, v

    @triton_op("basal::llama_kv_rope", mutates_args=())
    def op_kv_rope(kv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                   Hkv: int, D: int) -> tuple[torch.Tensor, torch.Tensor]:
        if D < 2 or (D & (D - 1)) != 0:
            raise ValueError(f"basal::llama_kv_rope: D must be a power of two >= 2, got {D}")
        _validate_rope(kv, cos, sin, 2 * Hkv * D, D, "basal::llama_kv_rope")
        B, L, _ = kv.shape
        M = B * L
        k = torch.empty((B, L, Hkv, D), dtype=kv.dtype, device=kv.device)
        v = torch.empty((B, L, Hkv, D), dtype=kv.dtype, device=kv.device)
        if M and Hkv:
            wrap_triton(_qkv_rope_k)[(M, 2 * Hkv)](
                kv.contiguous(), cos.contiguous(), sin.contiguous(), k, k, v,
                M, H=0, HKV=Hkv, D=D, HALF=D // 2, HAS_Q=False, num_warps=2)
        return k, v

    @triton_op("basal::llama_q_rope", mutates_args=())
    def op_q_rope(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  H: int, D: int) -> torch.Tensor:
        if D < 2 or (D & (D - 1)) != 0:
            raise ValueError(f"basal::llama_q_rope: D must be a power of two >= 2, got {D}")
        _validate_rope(q, cos, sin, H * D, D, "basal::llama_q_rope")
        B, L, _ = q.shape
        M = B * L
        qo = torch.empty((B, L, H, D), dtype=q.dtype, device=q.device)
        if M and H:
            wrap_triton(_q_rope_k)[(M, H)](
                q.contiguous(), cos.contiguous(), sin.contiguous(), qo,
                M, H=H, D=D, HALF=D // 2, num_warps=2)
        return qo

    @triton_op("basal::llama_swiglu", mutates_args=())
    def op_swiglu(gu: torch.Tensor) -> torch.Tensor:
        _validate_swiglu(gu, name="basal::llama_swiglu")
        shape = gu.shape
        I = shape[-1] // 2
        g2 = gu.reshape(-1, 2 * I).contiguous()
        M = g2.shape[0]
        y = torch.empty((M, I), dtype=gu.dtype, device=gu.device)
        if M and I:
            blk = 256
            wrap_triton(_swiglu_k)[(M, triton.cdiv(I, blk))](g2, y, M, I, BLOCK=blk, num_warps=4)
        return y.reshape(*shape[:-1], I)

    @triton_op("basal::llama_swiglu_fp8", mutates_args=())
    def op_swiglu_fp8(gu: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        _validate_swiglu(gu, xs, name="basal::llama_swiglu_fp8")
        shape = gu.shape
        I = shape[-1] // 2
        g2 = gu.reshape(-1, 2 * I).contiguous()
        M = g2.shape[0]
        qo = torch.empty((M, I), dtype=E4M3, device=gu.device)
        if M and I:
            blk = 256
            wrap_triton(_swiglu_fp8_k)[(M, triton.cdiv(I, blk))](g2, qo, xs, M, I, BLOCK=blk, num_warps=4)
        return qo.reshape(*shape[:-1], I)

    @triton_op("basal::llama_swiglu_fp8_block", mutates_args=())
    def op_swiglu_fp8_blk(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_swiglu(gu, name="basal::llama_swiglu_fp8_block")
        shape = gu.shape
        I = shape[-1] // 2
        if I % 128 != 0:
            raise ValueError(f"basal::llama_swiglu_fp8_block: intermediate size {I} must be a multiple of 128")
        g2 = gu.reshape(-1, 2 * I).contiguous()
        M = g2.shape[0]
        nb = I // 128
        qo = torch.empty((M, I), dtype=E4M3, device=gu.device)
        so = torch.empty((M, nb), dtype=torch.float32, device=gu.device)
        if M and I:
            wrap_triton(_swiglu_fp8_blk_k)[(M, nb)](g2, qo, so, M, I, nb, num_warps=4)
        return qo.reshape(*shape[:-1], I), so

    return (op_rms, op_add_rms, op_rms_fp8, op_add_rms_fp8, op_qkv_rope, op_kv_rope, op_q_rope,
            op_swiglu, op_swiglu_fp8, op_swiglu_fp8_blk)


def prepare():
    if torch.cuda.is_available() and not _OPS:
        with _BUILD:
            if _BUILD_ERROR:
                raise RuntimeError(
                    f"the llama Triton kernels failed to build: {_BUILD_ERROR[0]!r} (restart the server once the "
                    "cause is fixed)") from _BUILD_ERROR[0]
            if not _OPS:
                try:
                    _OPS.extend(_build())
                except Exception as exc:
                    _BUILD_ERROR.append(exc)
                    raise


def add_rmsnorm(h, res, w, eps):
    """Fused residual add + RMSNorm -> (h_out, x_norm)."""
    _validate_rms(h, res, w, name="add_rmsnorm")
    uniform = h.dtype == w.dtype and (res is None or res.dtype == h.dtype)
    if h.is_cuda and uniform:
        prepare()
        if res is None:
            return h, torch.ops.basal.llama_rmsnorm(h, w, float(eps))
        return torch.ops.basal.llama_add_rmsnorm(h, res, w, float(eps))
    ho = h if res is None else (h + res)
    return ho, _rms_ref(ho, w, eps)


def add_rmsnorm_fp8(h, res, w, eps, xs):
    """Fused residual add + RMSNorm + static FP8 quantization -> (h_out, q_fp8)."""
    _validate_rms(h, res, w, xs, name="add_rmsnorm_fp8")
    uniform = h.dtype == w.dtype and (res is None or res.dtype == h.dtype)
    if h.is_cuda and uniform:
        prepare()
        if res is None:
            return h, torch.ops.basal.llama_rmsnorm_fp8(h, w, float(eps), xs)
        return torch.ops.basal.llama_add_rmsnorm_fp8(h, res, w, float(eps), xs)
    ho = h if res is None else (h + res)
    x = _rms_ref(ho, w, eps)
    q = (x.float() / xs).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
    return ho, q


def _rows(cos, sin, x):
    """cos / sin [B or 1, L, D] as one row per token of x [B, L, ...]: the kernels read row b * L + l, so a table shared
    by the rows ([1, L, D], which the reference broadcasts) is expanded (a no-op view when it has every row)."""
    B, L = x.shape[:2]
    return cos.expand(B, L, -1), sin.expand(B, L, -1)


def qkv_rope(qkv, cos, sin, H, Hkv, D):
    """Merged QKV [B, L, (H + 2*Hkv)*D] -> rotated (q [B,L,H,D], k [B,L,Hkv,D], v [B,L,Hkv,D]) in NHD layout."""
    _validate_rope(qkv, cos, sin, (H + 2 * Hkv) * D, D, "qkv_rope")
    if qkv.is_cuda and D >= 2 and (D & (D - 1)) == 0:
        prepare()
        return torch.ops.basal.llama_qkv_rope(qkv, *_rows(cos, sin, qkv), H, Hkv, D)
    B, L, _ = qkv.shape
    q, k, v = qkv.split([H * D, Hkv * D, Hkv * D], -1)
    q = _rot_ref(q.view(B, L, H, D), cos[:, :, None], sin[:, :, None])
    k = _rot_ref(k.view(B, L, Hkv, D), cos[:, :, None], sin[:, :, None])
    v = v.view(B, L, Hkv, D)
    return q, k, v


def kv_rope(kv, cos, sin, Hkv, D):
    """Merged KV [B, L, 2*Hkv*D] -> rotated (k [B,L,Hkv,D], v [B,L,Hkv,D]) in NHD layout."""
    _validate_rope(kv, cos, sin, 2 * Hkv * D, D, "kv_rope")
    if kv.is_cuda and D >= 2 and (D & (D - 1)) == 0:
        prepare()
        return torch.ops.basal.llama_kv_rope(kv, *_rows(cos, sin, kv), Hkv, D)
    B, L, _ = kv.shape
    k, v = kv.split([Hkv * D, Hkv * D], -1)
    k = _rot_ref(k.view(B, L, Hkv, D), cos[:, :, None], sin[:, :, None])
    v = v.view(B, L, Hkv, D)
    return k, v


def q_rope(q, cos, sin, H, D):
    """Q [B, L, H*D] -> rotated q [B, L, H, D] in NHD layout."""
    _validate_rope(q, cos, sin, H * D, D, "q_rope")
    if q.is_cuda and D >= 2 and (D & (D - 1)) == 0:
        prepare()
        return torch.ops.basal.llama_q_rope(q, *_rows(cos, sin, q), H, D)
    B, L, _ = q.shape
    return _rot_ref(q.view(B, L, H, D), cos[:, :, None], sin[:, :, None])


def swiglu(gu):
    """Merged gate_up [..., 2*I] -> silu(gate) * up [..., I]."""
    _validate_swiglu(gu, name="swiglu")
    if gu.is_cuda:
        prepare()
        return torch.ops.basal.llama_swiglu(gu)
    g, u = gu.chunk(2, -1)
    return F.silu(g) * u


def swiglu_fp8(gu, xs):
    """Merged gate_up [..., 2*I] -> static FP8 silu(gate) * up [..., I]."""
    _validate_swiglu(gu, xs, name="swiglu_fp8")
    if gu.is_cuda:
        prepare()
        return torch.ops.basal.llama_swiglu_fp8(gu, xs)
    g, u = gu.chunk(2, -1)
    y = F.silu(g) * u
    return (y.float() / xs).clamp(-FP8_MAX, FP8_MAX).to(E4M3)


def swiglu_fp8_block(gu):
    """Merged gate_up [..., 2*I] -> 1x128 block FP8 (q [..., I], scales [M, I/128])."""
    _validate_swiglu(gu, name="swiglu_fp8_block")
    if gu.is_cuda and (gu.shape[-1] // 2) % 128 == 0:
        prepare()
        return torch.ops.basal.llama_swiglu_fp8_block(gu)
    from . import fp8block
    g, u = gu.chunk(2, -1)
    y = F.silu(g) * u
    q, s = fp8block.act_quant(y.reshape(-1, y.shape[-1]))
    return q.reshape(y.shape), s


class LosslessMergedFP8Linear(torch.nn.Module):
    """Merges ModelOpt FP8Linear layers (q/k/v or gate/up) WITHOUT dequantizing or re-quantizing their weights.
    Each sub-projection keeps its exact original FP8 weight rows and exact original scalar weight_scale expanded to
    a per-column scale vector [1, N_total]. When all sub-projections share the same static input_scale (the standard
    ModelOpt calibration case on a shared post-RMSNorm input), one fp8_cast + one torch._scaled_mm runs all
    projections in a single GEMM with zero quantization loss. Preserves concatenated bias vectors (Bielik 1.5B/4.5B).
    """

    def __init__(self, weight, weight_scale_col, input_scale, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale_col", weight_scale_col.float().reshape(1, -1).contiguous())
        self.register_buffer("input_scale", input_scale.float().reshape(()))
        self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)

    @classmethod
    def from_fp8_linears(cls, mods):
        """Merge a list of FP8Linear modules losslessly -> LosslessMergedFP8Linear, or None if input_scales differ (or
        some have a bias and some not: the merged bias was the first one's kind, so the others' were dropped). The
        modules' own weights and biases become views of the merged ones (as blockquant.fuse does): they stay usable,
        and no second copy of the weights is kept."""
        from .engine import FP8Linear
        if not all(isinstance(m, FP8Linear) for m in mods) or len({m.bias is None for m in mods}) != 1:
            return None
        s0 = mods[0].input_scale
        if not all(torch.equal(m.input_scale, s0) for m in mods[1:]):
            return None
        w = torch.cat([m.weight.detach() for m in mods], dim=0)
        ws = torch.cat([m.weight_scale.float().reshape(1).expand(m.out_features) for m in mods], dim=0)
        bias = None if mods[0].bias is None else torch.cat([m.bias.detach() for m in mods], dim=0)
        out = cls(w, ws, s0.detach(), bias)
        o = 0
        for m in mods:
            n = m.out_features
            m.weight = out.weight[o: o + n]
            if bias is not None:
                m.bias = torch.nn.Parameter(out.bias[o: o + n], requires_grad=False)
            o += n
        return out

    def forward_quantized(self, q, out_dtype):
        """Run GEMM directly on already-quantized FP8 input q [..., K] (from fused add_rmsnorm_fp8 / swiglu_fp8)."""
        from .engine import FP8_FAST_ACCUM
        shape = q.shape
        q2 = q.reshape(-1, self.in_features)
        m = q2.shape[0]
        if m == 0:
            return q.new_empty((*shape[:-1], self.out_features), dtype=out_dtype)
        if q2.is_cuda and out_dtype == torch.bfloat16:
            if m % 16:
                q2 = F.pad(q2.view(torch.uint8), (0, 0, 0, -m % 16)).view(E4M3)
            sa = self.input_scale.reshape(1, 1).expand(q2.shape[0], 1).contiguous()
            y = torch._scaled_mm(q2, self.weight.t(), scale_a=sa, scale_b=self.weight_scale_col,
                                 bias=None if self.bias is None else self.bias.to(out_dtype), out_dtype=out_dtype,
                                 use_fast_accum=FP8_FAST_ACCUM[0])[:m]
        else:
            y = (q2.float() * self.input_scale) @ (self.weight.float() * self.weight_scale_col.t()).t()
            y = (y if self.bias is None else y + self.bias.float()).to(out_dtype)
        return y.reshape(*shape[:-1], self.out_features)

    def forward(self, x):
        from .engine import fp8_cast
        q = fp8_cast(x.reshape(-1, self.in_features), self.input_scale)
        return self.forward_quantized(q.reshape(x.shape), x.dtype)


class HostStaging:
    """Persistent pinned host staging buffers for GraphBackend static inputs: writes numpy arrays into reusable
    pinned host memory and copies directly to the destination GPU tensor (non_blocking=True), avoiding per-forward
    cudaHostAlloc / temporary GPU tensor / extra D2D copy overhead.

    A buffer is written again only after the copy that last read it has run (its CUDA event): the copy is queued
    behind the forwards before it, so when the host runs more than `slots` forwards ahead of the GPU, rewriting the
    buffer at once would hand an earlier queued forward the inputs of a later one (3.0.1 / 3.0.2: two-way
    multi-question requests under load read another forward's readout positions, a device-side assert in the readout
    gather; with equal shapes, another forward's inputs, silently)."""

    def __init__(self, device, slots=3):
        self.dev = device
        self.cuda = device.type == "cuda"
        self.slots = slots
        self._bufs = {}  # (name, dtype) -> list of pinned 1D tensors
        self._pos = {}
        self._read = {}  # (name, dtype, slot) -> CUDA event after the copy that last read that slot's buffer

    def copy_to(self, name, dst, arr):
        """Copy host numpy array or tensor `arr` into static GPU tensor `dst` asynchronously via pinned staging."""
        import numpy as np
        t = torch.from_numpy(arr) if isinstance(arr, np.ndarray) else arr
        if not self.cuda:
            return dst.copy_(t.to(dst.dtype))
        key = (name, dst.dtype)
        ring = self._bufs.setdefault(key, [None] * self.slots)
        idx = self._pos.get(key, 0) % self.slots
        self._pos[key] = idx + 1
        read = self._read.get((key, idx))
        if read is not None:
            read.synchronize()  # the queued copy that reads this buffer has run: it can be written again
        n = t.numel()
        buf = ring[idx]
        if buf is None or buf.numel() < n:
            buf = ring[idx] = torch.empty(max(n, 4096), dtype=dst.dtype, pin_memory=True)
        view = buf[:n].view(t.shape)
        view.copy_(t)
        out = dst.copy_(view, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dst.device))
        self._read[(key, idx)] = ev
        return out


# -- Self-contained sm_12x L2-chunked per-row FP8 GEMM ----------------------------------------------------------------
_FP8_ROWS_ORIG = []
_FP8_ROWS_L2 = [0]
_FP8_ROWS_CHUNK = 0.7
_FP8_ROWS_TILE = 128


def _fp8_rows_for(K, N, l2=None):
    l2 = _FP8_ROWS_L2[0] if l2 is None else l2
    budget = _FP8_ROWS_CHUNK * l2
    if not l2 or K * N <= budget:
        return 0
    return max(int(budget // K) // _FP8_ROWS_TILE * _FP8_ROWS_TILE, _FP8_ROWS_TILE)


def _fp8_row_split(M, rows):
    if not rows or M <= rows:
        return [(0, M)]
    n = -(-M // rows)
    step = -(-(-(-M // n)) // _FP8_ROWS_TILE) * _FP8_ROWS_TILE
    return [(i, min(i + step, M)) for i in range(0, M, step)]


@torch.library.custom_op("basal::llama_scaled_mm_rows", mutates_args=())
def _llama_scaled_mm_rows(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor,
                          bias: torch.Tensor | None, out_dtype: torch.dtype, use_fast_accum: bool,
                          rows: int) -> torch.Tensor:
    kw = dict(scale_b=scale_b, bias=bias, out_dtype=out_dtype, use_fast_accum=use_fast_accum)
    parts = _fp8_row_split(a.shape[0], rows)
    if len(parts) == 1:
        return torch._scaled_mm(a, b, scale_a=scale_a, **kw)
    out = a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)
    for i, j in parts:
        torch._scaled_mm(a[i:j], b, scale_a=scale_a[i:j], out=out[i:j], **kw)
    return out


@_llama_scaled_mm_rows.register_fake
def _(a, b, scale_a, scale_b, bias, out_dtype, use_fast_accum, rows):
    return a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)


def install_fp8_row_chunks(cc, l2, shapes):
    """Route torchao per-row FP8 GEMMs into L2-fitting row chunks on sm_12x (GB10: +1.50x on Bielik 4.5B,
    bit-identical)."""
    import os
    if os.environ.get("BASAL_FP8_ROWS", "1") == "0" or tuple(cc)[0] != 12 or not l2:
        return None
    chunked = sorted({(K, N, _fp8_rows_for(K, N, l2)) for K, N in shapes if _fp8_rows_for(K, N, l2)})
    if not chunked:
        return None
    try:
        from torchao.quantization.quantize_.workflows.float8 import float8_tensor
    except ImportError:
        return None
    if not _FP8_ROWS_ORIG:
        if not hasattr(float8_tensor, "addmm_float8_unwrapped_inference"):
            return None
        _FP8_ROWS_ORIG.append(float8_tensor.addmm_float8_unwrapped_inference)

        def _wrapped(a_data, a_scale, b_data, b_scale, output_dtype, output_scale=None, bias=None,
                     use_fast_accum=False):
            rows = _fp8_rows_for(*b_data.shape) if a_data.dim() == 2 and b_data.dim() == 2 else 0
            # (per-row scales only: one per row of a, one per column of b; a per-tensor scale stored as [1, 1] has
            # no row to cut it at, so it takes torchao's own GEMM)
            if (not rows or output_scale is not None or output_dtype != torch.bfloat16
                    or a_scale.dim() != 2 or a_scale.shape != (a_data.shape[0], 1)
                    or b_scale.dim() != 2 or b_scale.shape != (1, b_data.shape[1])):
                return _FP8_ROWS_ORIG[0](a_data, a_scale, b_data, b_scale, output_dtype, output_scale=output_scale,
                                         bias=bias, use_fast_accum=use_fast_accum)
            return _llama_scaled_mm_rows(a_data, b_data, a_scale, b_scale, bias, output_dtype, use_fast_accum, rows)

        float8_tensor.addmm_float8_unwrapped_inference = _wrapped
    _FP8_ROWS_L2[0] = int(l2)
    each = ", ".join(f"{K} -> {N}: {rows}" for K, N, rows in chunked)
    return f"per-row FP8 GEMMs in L2 row chunks ({l2 >> 20} MB L2: {each})"


def fp8_rows_cache_key():
    if not _FP8_ROWS_ORIG or not _FP8_ROWS_L2[0]:
        return None
    return f"basal.llama_fp8rows:1:{_FP8_ROWS_CHUNK}:{_FP8_ROWS_TILE}:{_FP8_ROWS_L2[0]}"
