"""Physical 4.50-bpw bit-packed lattice quantization (`Had.16.3 + A_16` root lattice)
with fused Triton W4A16 Tensor-Core GEMM and zero-copy tied embedding / lm-head.

Storage format per `[N, K]` matrix (`K % 32 == 0`):
  - `qweight`: `torch.uint8` `[N, K // 2]` (low nibble = `group_elem[0..15] + 8`, high nibble = `group_elem[16..31] + 8`)
  - `scales`:  `torch.float16` `[N, K // 32]` (`g = 32` group scale)
  - Total bits per weight: `4.0 + 16 / 32 = 4.50 bpw`.

Runtime identity:
  Since `R` (`Had.16.3 / 4`, `16x16`) is orthonormal (`R^T R = I_16`),
    `W_hat = dequant(qweight, scales) @ (I_{K/16} x R)`
    `x @ W_hat^T = (x @ (I_{K/16} x R^T)) @ dequant(qweight, scales)^T`.
  Hadamard rotation runs only on activations `x [M, K]`, and the Triton CUDA kernel unpacks `uint8` nibbles
  directly in SRAM into Tensor-Core `tl.dot` without materializing `W_hat` in HBM. On CPU or when Triton is
  unavailable, a PyTorch fallback runs the same maths in fp32 (algebraically equivalent, not bitwise identical to
  the bf16 Triton kernel).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

U1A16_PACKER_VERSION = "v1"

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False

_HAD16_EXACT = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)


def get_had16_3_matrix(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    rows = [[1.0 if ch == "+" else -1.0 for ch in s] for s in _HAD16_EXACT]
    r = torch.tensor(rows, device=device, dtype=torch.float32) * 0.25
    err = float((r @ r.t() - torch.eye(16, device=r.device, dtype=torch.float32)).abs().max().item())
    assert err < 1e-6, f"Had.16.3 matrix is not orthonormal: err={err}"
    return r.to(dtype=dtype).contiguous()


def _exact_a16_trellis_flips_gpu(fc: torch.Tensor, p0: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
    dev = fc.device
    dt = fc.dtype
    m_vals = torch.arange(16, device=dev, dtype=torch.int64)
    m_bits = ((m_vals.unsqueeze(1) >> torch.arange(4, device=dev, dtype=torch.int64)) & 1).to(dt)
    b0, b1, b2, b3 = [((m_vals >> k) & 1) for k in range(4)]
    c_idx = (b0 ^ b1 ^ b2 ^ b3) + 2 * (b1 ^ b3) + 4 * (b2 ^ b3)
    pair_masks = []
    for c in range(8):
        pair = m_vals[c_idx == c]
        pair_masks.append((int(pair[0].item()), int(pair[1].item())))

    q_costs, q_masks = [], []
    for q in range(4):
        all_c = fc[:, 4 * q : 4 * q + 4] @ m_bits.t()
        best_c, best_m = [], []
        for ma, mb in pair_masks:
            ca, cb = all_c[:, ma], all_c[:, mb]
            choose_a = ca <= cb
            best_c.append(torch.where(choose_a, ca, cb))
            best_m.append(torch.where(choose_a, torch.full_like(ca, ma, dtype=torch.int64), torch.full_like(cb, mb, dtype=torch.int64)))
        q_costs.append(torch.stack(best_c, dim=1))
        q_masks.append(torch.stack(best_m, dim=1))

    def _merge(cost_a, cost_b):
        h_costs, h_ca, h_cb = [], [], []
        for c_h in range(16):
            p0_h, s0_h, s1_h, p0_b = c_h & 1, (c_h >> 1) & 1, (c_h >> 2) & 1, (c_h >> 3) & 1
            p0_a = p0_h ^ p0_b
            cand_c, cand_a, cand_b = [], [], []
            for s01_b in range(4):
                s0_b, s1_b = s01_b & 1, (s01_b >> 1) & 1
                cb = p0_b + 2 * s0_b + 4 * s1_b
                ca = p0_a + 2 * (s0_h ^ s0_b) + 4 * (s1_h ^ s1_b)
                cand_c.append(cost_a[:, ca] + cost_b[:, cb])
                cand_a.append(ca)
                cand_b.append(cb)
            st = torch.stack(cand_c, dim=1)
            bi = torch.argmin(st, dim=1)
            h_costs.append(torch.gather(st, 1, bi.unsqueeze(1)).squeeze(1))
            h_ca.append(torch.tensor(cand_a, device=dev, dtype=torch.int64)[bi])
            h_cb.append(torch.tensor(cand_b, device=dev, dtype=torch.int64)[bi])
        return torch.stack(h_costs, dim=1), torch.stack(h_ca, dim=1), torch.stack(h_cb, dim=1)

    l_cost, l_c0, l_c1 = _merge(q_costs[0], q_costs[1])
    r_cost, r_c2, r_c3 = _merge(q_costs[2], q_costs[3])
    s0, s1, s2, s3 = syn & 1, (syn >> 1) & 1, (syn >> 2) & 1, (syn >> 3) & 1
    p0_r, p0_l = s3, p0 ^ s3
    u_grid = torch.arange(8, device=dev, dtype=torch.int64).unsqueeze(0)
    u_syn = s0 + 2 * s1 + 4 * s2
    c_l = p0_l.unsqueeze(1) + 2 * u_grid
    c_r = p0_r.unsqueeze(1) + 2 * (u_grid ^ u_syn.unsqueeze(1))
    tot = torch.gather(l_cost, 1, c_l) + torch.gather(r_cost, 1, c_r)
    best_u = torch.argmin(tot, dim=1)
    b_cl = torch.gather(c_l, 1, best_u.unsqueeze(1)).squeeze(1)
    b_cr = torch.gather(c_r, 1, best_u.unsqueeze(1)).squeeze(1)
    c0, c1 = torch.gather(l_c0, 1, b_cl.unsqueeze(1)).squeeze(1), torch.gather(l_c1, 1, b_cl.unsqueeze(1)).squeeze(1)
    c2, c3 = torch.gather(r_c2, 1, b_cr.unsqueeze(1)).squeeze(1), torch.gather(r_c3, 1, b_cr.unsqueeze(1)).squeeze(1)
    mask16 = (
        torch.gather(q_masks[0], 1, c0.unsqueeze(1)).squeeze(1)
        | (torch.gather(q_masks[1], 1, c1.unsqueeze(1)).squeeze(1) << 4)
        | (torch.gather(q_masks[2], 1, c2.unsqueeze(1)).squeeze(1) << 8)
        | (torch.gather(q_masks[3], 1, c3.unsqueeze(1)).squeeze(1) << 12)
    )
    bit_pos = torch.arange(16, device=dev, dtype=torch.int64).unsqueeze(0)
    return ((mask16.unsqueeze(1) >> bit_pos) & 1).to(torch.bool)


def quantize_a16_int_gpu(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    xf = x.reshape(-1, 16).float()
    e_val = 2 * torch.round(0.5 * xf).to(torch.int64)
    o_val = 2 * torch.floor(0.5 * xf).to(torch.int64) + 1
    de = (xf - e_val.float()).square()
    do = (xf - o_val.float()).square()
    is_odd = do < de
    out = torch.where(is_odd, o_val, e_val)
    alt = torch.where(is_odd, e_val, o_val)
    fc = torch.abs(de - do)
    bits = is_odd.to(torch.int64)
    p0 = bits.sum(dim=-1) & 1
    s0 = bits[:, 1::2].sum(dim=-1) & 1
    s1 = (bits[:, 2] ^ bits[:, 3] ^ bits[:, 6] ^ bits[:, 7] ^ bits[:, 10] ^ bits[:, 11] ^ bits[:, 14] ^ bits[:, 15]) & 1
    s2 = (bits[:, 4] ^ bits[:, 5] ^ bits[:, 6] ^ bits[:, 7] ^ bits[:, 12] ^ bits[:, 13] ^ bits[:, 14] ^ bits[:, 15]) & 1
    s3 = bits[:, 8:16].sum(dim=-1) & 1
    syn = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3)
    need_fix = (p0 != 0) | (syn != 0)
    if bool(need_fix.any().item()):
        idx = torch.nonzero(need_fix, as_tuple=False).squeeze(-1)
        chunk = 131072
        for off in range(0, idx.shape[0], chunk):
            sub = idx[off : off + chunk]
            flips = _exact_a16_trellis_flips_gpu(fc[sub], p0[sub], syn[sub])
            out[sub] = torch.where(flips, alt[sub], out[sub])
    return out.reshape(orig)


@torch.no_grad()
def pack_u1_had16_a16(w: torch.Tensor, r_mat: torch.Tensor, row_chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weight (`K % 32 == 0`) into physical `(qweight_u8 [N, K//2], scales_fp16 [N, K//32])`."""
    n, k = w.shape
    if k <= 0 or k % 32 != 0:
        raise ValueError(f"K={k} must be a positive multiple of 32")
    dev = r_mat.device
    rm = r_mat.float()
    q_chunks, s_chunks = [], []
    for r0 in range(0, n, row_chunk):
        wc = w[r0 : r0 + row_chunk].to(device=dev, dtype=torch.float32)
        nc = wc.shape[0]
        z = (wc.reshape(nc, k // 16, 16) @ rm.t()).reshape(nc, k // 32, 32)
        sc = (z.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 6.2).to(torch.float16)
        yq = quantize_a16_int_gpu(z / sc.float())
        for _ in range(4):
            oob = (yq.amin(dim=-1, keepdim=True) < -8) | (yq.amax(dim=-1, keepdim=True) > 7)
            if not bool(oob.any().item()):
                break
            sc = torch.where(oob, (sc.float() * 1.15).to(torch.float16), sc)
            flat_oob = oob.squeeze(-1).reshape(-1)
            z_f = z.reshape(-1, 32)
            sc_f = sc.reshape(-1, 1).float()
            yq_f = yq.reshape(-1, 32)
            yq_f[flat_oob] = quantize_a16_int_gpu(z_f[flat_oob] / sc_f[flat_oob])
            yq = yq_f.reshape(nc, k // 32, 32)
        yq = yq.clamp(-8, 7)
        u = (yq + 8).to(torch.uint8)  # [nc, K//32, 32] in [0..15]
        packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:] & 0x0F) << 4)  # [nc, K//32, 16]
        q_chunks.append(packed.reshape(nc, k // 2).cpu().contiguous())
        s_chunks.append(sc.squeeze(-1).cpu().contiguous())
    return torch.cat(q_chunks, dim=0).contiguous(), torch.cat(s_chunks, dim=0).contiguous()


@torch.no_grad()
def dequant_u1_had16_a16_rows(q_u8: torch.Tensor, scales_fp16: torch.Tensor, r_mat: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact dequantization + inverse `Had.16.3` for token-embedding lookup (`[..., K//2]` -> `[..., K]`)."""
    orig_prefix = q_u8.shape[:-1]
    kp = q_u8.shape[-1]
    k = kp * 2
    u8 = q_u8.reshape(-1, k // 32, 16)
    lo = (u8 & 0x0F).to(torch.float32) - 8.0
    hi = (u8 >> 4).to(torch.float32) - 8.0
    sc = scales_fp16.reshape(-1, k // 32, 1).float()
    z = torch.cat([lo * sc, hi * sc], dim=-1).reshape(-1, k // 16, 16)
    w = (z @ r_mat.float()).reshape(*orig_prefix, k)
    return w.to(out_dtype)


if HAS_TRITON:
    @triton.jit
    def _u1_w4a16_gemm_kernel(
        X_lo_ptr,
        X_hi_ptr,
        Q_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        KP,
        stride_xm,
        stride_xkp,
        stride_qn,
        stride_qkp,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KP: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kp = tl.arange(0, BLOCK_KP)

        mask_m = offs_m < M
        mask_n = offs_n < N
        rows = offs_m.to(tl.int64)  # (offsets in int64: rows * stride_om passes 2^31 on a wide output, e.g. a vocabulary)
        cols = offs_n.to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for kp0 in range(0, KP, BLOCK_KP):
            cur_kp = kp0 + offs_kp
            mask_kp = cur_kp < KP

            x_ptrs_off = rows[:, None] * stride_xm + cur_kp[None, :] * stride_xkp
            x_mask = mask_m[:, None] & mask_kp[None, :]
            x_lo = tl.load(X_lo_ptr + x_ptrs_off, mask=x_mask, other=0.0)
            x_hi = tl.load(X_hi_ptr + x_ptrs_off, mask=x_mask, other=0.0)

            q_ptrs = Q_ptr + cols[:, None] * stride_qn + cur_kp[None, :] * stride_qkp
            q_mask = mask_n[:, None] & mask_kp[None, :]
            b_u8 = tl.load(q_ptrs, mask=q_mask, other=8)

            cur_g = cur_kp // 16
            s_ptrs = S_ptr + cols[:, None] * stride_sn + cur_g[None, :] * stride_sg
            sc = tl.load(s_ptrs, mask=q_mask, other=0.0).to(tl.float32)

            w_lo_t = (((b_u8 & 0x0F).to(tl.float32) - 8.0) * sc).to(tl.bfloat16)
            w_hi_t = (((b_u8 >> 4).to(tl.float32) - 8.0) * sc).to(tl.bfloat16)

            acc += tl.dot(x_lo, tl.trans(w_lo_t))
            acc += tl.dot(x_hi, tl.trans(w_hi_t))

        out_ptrs = Out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _u1_w4a16_skinny_kernel(
        X_lo_ptr,
        X_hi_ptr,
        Q_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        KP,
        stride_xm,
        stride_xkp,
        stride_qn,
        stride_qkp,
        stride_sn,
        stride_sg,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCK_KP: tl.constexpr,
    ):
        """Bandwidth-optimal SIMD reduction kernel for skinny `M <= 8` (e.g. 1-token decision readout `lm_head`).
        Its weights are rounded to bf16 as the GEMM kernel's are for tl.dot, so a row's output does not depend on how
        many rows the call has (only the order of the fp32 sums differs)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kp = tl.arange(0, BLOCK_KP)
        mask_n = offs_n < N
        cols = offs_n.to(tl.int64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for kp0 in range(0, KP, BLOCK_KP):
            cur_kp = kp0 + offs_kp
            mask_kp = cur_kp < KP
            q_mask = mask_n[:, None] & mask_kp[None, :]

            x_lo = tl.load(X_lo_ptr + pid_m * stride_xm + cur_kp * stride_xkp, mask=mask_kp, other=0.0).to(tl.float32)
            x_hi = tl.load(X_hi_ptr + pid_m * stride_xm + cur_kp * stride_xkp, mask=mask_kp, other=0.0).to(tl.float32)

            b_u8 = tl.load(Q_ptr + cols[:, None] * stride_qn + cur_kp[None, :] * stride_qkp, mask=q_mask, other=8)
            sc = tl.load(S_ptr + cols[:, None] * stride_sn + (cur_kp // 16)[None, :] * stride_sg, mask=q_mask, other=0.0).to(tl.float32)

            w_lo = (((b_u8 & 0x0F).to(tl.float32) - 8.0) * sc).to(tl.bfloat16).to(tl.float32)
            w_hi = (((b_u8 >> 4).to(tl.float32) - 8.0) * sc).to(tl.bfloat16).to(tl.float32)
            acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)

        tl.store(Out_ptr + pid_m * stride_om + cols * stride_on, acc.to(Out_ptr.dtype.element_ty), mask=mask_n)


def u1_had16_w4a16_linear(
    x: torch.Tensor,
    qweight_u8: torch.Tensor,
    scales_fp16: torch.Tensor,
    r_mat: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute `x @ W_hat^T + bias` directly from packed 4.50-bpw `(qweight_u8, scales_fp16)`."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k <= 0 or k % 32 != 0:
        raise ValueError(f"K={k} must be a positive multiple of 32")
    m = x.numel() // k
    n, kp = qweight_u8.shape
    if kp * 2 != k:
        raise ValueError(f"packed weight width {kp} * 2 does not match input width {k}")

    if not (HAS_TRITON and x.is_cuda):
        w_hat = dequant_u1_had16_a16_rows(qweight_u8, scales_fp16, r_mat, out_dtype=torch.float32)
        out = F.linear(x.reshape(m, k).float(), w_hat, bias.float() if bias is not None else None)
        return out.to(x.dtype).reshape(*orig_shape[:-1], n)
    if m == 0:  # (no rows: no launch; a grid with a 0 dimension is not a valid CUDA launch)
        return x.new_empty((*orig_shape[:-1], n))

    # Rotate activation `x` in 16-channel blocks (`R` cached in BF16 on device)
    rm_t = r_mat.t() if r_mat.dtype == torch.bfloat16 else r_mat.to(torch.bfloat16).t()
    x_rot = (x.to(torch.bfloat16).reshape(m, k // 16, 16) @ rm_t).reshape(m, k // 32, 2, 16)
    x_lo = x_rot[:, :, 0, :].reshape(m, kp).contiguous()
    x_hi = x_rot[:, :, 1, :].reshape(m, kp).contiguous()

    out_dt = torch.float32 if bias is not None else x.dtype
    out = torch.empty((m, n), device=x.device, dtype=out_dt)

    if m <= 8:
        BLOCK_N = 128
        BLOCK_KP = 64
        grid = (triton.cdiv(n, BLOCK_N), m)
        _u1_w4a16_skinny_kernel[grid](
            x_lo, x_hi, qweight_u8, scales_fp16, out,
            m, n, kp,
            x_lo.stride(0), x_lo.stride(1),
            qweight_u8.stride(0), qweight_u8.stride(1),
            scales_fp16.stride(0), scales_fp16.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_N=BLOCK_N, BLOCK_KP=BLOCK_KP,
            num_warps=4,
        )
    else:
        BLOCK_M = 64 if m >= 64 else 32
        BLOCK_N = 128
        BLOCK_KP = 32
        grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
        _u1_w4a16_gemm_kernel[grid](
            x_lo, x_hi, qweight_u8, scales_fp16, out,
            m, n, kp,
            x_lo.stride(0), x_lo.stride(1),
            qweight_u8.stride(0), qweight_u8.stride(1),
            scales_fp16.stride(0), scales_fp16.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_KP=BLOCK_KP,
            num_warps=4, num_stages=3,
        )

    if bias is not None:
        out = (out + bias.float()).to(x.dtype)
    return out.reshape(*orig_shape[:-1], n)


class PackedU1A16Linear(nn.Module):
    """Drop-in `nn.Linear` replacement storing true 4.50-bpw `(qweight_u8, scales_fp16)`."""

    def __init__(self, qweight_u8: torch.Tensor, scales_fp16: torch.Tensor, r_mat: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.in_features = int(qweight_u8.shape[1] * 2)
        self.out_features = int(qweight_u8.shape[0])
        self.register_buffer("qweight", qweight_u8.contiguous())
        self.register_buffer("scales", scales_fp16.contiguous())
        self.register_buffer("r_mat", r_mat.to(torch.bfloat16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return u1_had16_w4a16_linear(x, self.qweight, self.scales, self.r_mat, self.bias)


class PackedU1A16Embedding(nn.Module):
    """Drop-in `nn.Embedding` + tied `lm_head` projection sharing one 4.50-bpw buffer. Its rows come back in `out_dtype`,
    the dtype of the embedding it replaces, and `embed_scale` is rounded to that dtype before it multiplies them, as
    Gemma 4's scaled embedding does (`embed_scale.to(weight.dtype)`)."""

    def __init__(self, qweight_u8: torch.Tensor, scales_fp16: torch.Tensor, r_mat: torch.Tensor, embed_scale: float = 1.0,
                 out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_embeddings = int(qweight_u8.shape[0])
        self.embedding_dim = int(qweight_u8.shape[1] * 2)
        self.embed_scale = float(embed_scale)
        self.out_dtype = out_dtype
        self.register_buffer("qweight", qweight_u8.contiguous())
        self.register_buffer("scales", scales_fp16.contiguous())
        self.register_buffer("r_mat", r_mat.to(torch.bfloat16).contiguous())
        self.register_buffer("scale_t", torch.tensor(self.embed_scale).to(out_dtype), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1)
        q_sel = self.qweight.index_select(0, flat)
        s_sel = self.scales.index_select(0, flat)
        emb = dequant_u1_had16_a16_rows(q_sel, s_sel, self.r_mat, out_dtype=self.out_dtype)
        if self.embed_scale != 1.0:
            emb = emb * self.scale_t
        return emb.reshape(*input_ids.shape, self.embedding_dim)

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        return u1_had16_w4a16_linear(h, self.qweight, self.scales, self.r_mat, None)


class _PackedRows:
    """A packed embedding's matrix as an output head's `weight` is read (readout.CodeReadout): device, dtype, shape,
    and index_select(0, ids), which dequantises those rows only, unscaled, in the embedding's dtype (the dense tied
    head's rows are the embedding's weight rows, without its scale)."""

    def __init__(self, emb: PackedU1A16Embedding):
        self.emb = emb

    @property
    def device(self):
        return self.emb.qweight.device

    @property
    def dtype(self):
        return self.emb.out_dtype

    @property
    def shape(self):
        return torch.Size((self.emb.num_embeddings, self.emb.embedding_dim))

    def index_select(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        if dim != 0:
            raise ValueError("a packed head's rows are selected along dim 0 (vocabulary rows)")
        e = self.emb
        return dequant_u1_had16_a16_rows(e.qweight.index_select(0, index), e.scales.index_select(0, index), e.r_mat,
                                         out_dtype=e.out_dtype)


class PackedU1A16Head(nn.Module):
    """The output head tied to a PackedU1A16Embedding: it reads the embedding's packed rows (`weight` dequantises the
    rows asked for), so the input and the output read the same weights and no dense copy of the matrix is kept."""

    bias = None

    def __init__(self, emb: PackedU1A16Embedding):
        super().__init__()
        object.__setattr__(self, "_emb", emb)  # (not a submodule: the embedding is registered once, where it is)

    @property
    def weight(self) -> _PackedRows:
        return _PackedRows(self._emb)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self._emb.project_logits(h)
