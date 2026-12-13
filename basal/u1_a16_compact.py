# The physical W4A16 compact checkpoints' copy of basal/u1_a16_triton.py (basal-cortex-1.0-ultra-compact): engine.py loads it only
# for a model whose u1a16_gauge_meta.json has "physical_compact": true, so every other model keeps basal/u1_a16_triton.py
# and its served answers. Merging the two back is a 3.0.6 task.
"""Physical 4.50-bpw bit-packed lattice quantization (`Had.16.3 + A_16` root lattice)
with v2 Turbo Hybrid Execution:
  - Fused 1-pass `Gemma4 RMSNorm + Had.16.3` Tensor-Core activation rotation (`u1_rms_had16_w4a16_linear`),
  - Single-accumulator `tl.dot(..., acc)` + `(64,64)` wave-balanced + `Split-K` Triton W4A16 GEMM (`M <= 96`),
  - Vectorized rotated-basis reusable-scratch (`<= 441 MiB` global cap) + cuBLAS Tensor-Core GEMM (`M > 96`),
  - Zero-copy `.part()` / `.fuse()` merged projections, and zero-copy tied embedding / sparse `PackedU1A16Head`.

Storage format per `[N, K]` matrix (`K % 32 == 0`):
  - `qweight`: `torch.uint8` `[N, K // 2]` (low nibble = `group_elem[0..15] + 8`, high nibble = `group_elem[16..31] + 8`)
  - `scales`:  `torch.float16` `[N, K // 32]` (`g = 32` group scale)
  - Total bits per weight: `4.0 + 16 / 32 = 4.50 bpw`.
"""
from __future__ import annotations

import os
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

_RMAT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_PARTIALS_BUF: dict[tuple, torch.Tensor] = {}
_W_SCRATCH: dict[tuple, torch.Tensor] = {}


def _buf_key(device: torch.device) -> tuple:
    """One scratch / partials buffer per device, as the checkpoint's memory figures were measured: calls on two
    streams at once would share it, so engine.py refuses --lanes N > 1 for a compact checkpoint."""
    return (device,)

# Maximum elements allowed in the shared rotated-basis BF16 scratch buffer (43008 * 5376 = 231.2M = 441.0 MiB).
# Keeps full-vocabulary embed_tokens (262144 * 5376 = 1.41B) strictly off the scratch buffer.
_MAX_SCRATCH_ELEMS = 250_000_000


def _on_input_device(fn):
    """Run fn under its first CUDA tensor argument's device. Triton launches on the current device, not the tensors':
    a model on cuda:1 (BASAL_DEVICE=cuda:1) called from a thread whose current device is cuda:0 (a server thread)
    failed ("cannot be accessed from Triton"). On the current device nothing is entered."""
    import functools

    @functools.wraps(fn)
    def run(*args, **kwargs):
        for a in args:
            if isinstance(a, torch.Tensor):
                if a.is_cuda and a.device.index != torch.cuda.current_device():
                    with torch.cuda.device(a.device):
                        return fn(*args, **kwargs)
                break
        return fn(*args, **kwargs)
    return run


def get_had16_3_matrix(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    dev = torch.device(device)
    key = (dev, dtype)
    cached = _RMAT_CACHE.get(key)
    if cached is not None:
        return cached
    rows = [[1.0 if ch == "+" else -1.0 for ch in s] for s in _HAD16_EXACT]
    r = torch.tensor(rows, device=dev, dtype=torch.float32) * 0.25
    err = float((r @ r.t() - torch.eye(16, device=r.device, dtype=torch.float32)).abs().max().item())
    assert err < 1e-6, f"Had.16.3 matrix is not orthonormal: err={err}"
    out = r.to(dtype=dtype).contiguous()
    _RMAT_CACHE[key] = out
    return out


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
        u = (yq + 8).to(torch.uint8)
        packed = (u[:, :, :16] & 0x0F) | ((u[:, :, 16:] & 0x0F) << 4)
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
    def _had16_rot_split_kernel(
        X_ptr,
        R_ptr,
        X_lo_ptr,
        X_hi_ptr,
        M,
        K,
        KP,
        stride_xm,
        stride_xk,
        GROUPS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """1-pass Tensor-Core Had.16.3 activation rotation + (x_lo, x_hi) split."""
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        ra = (offs_m % M).to(tl.int64)
        rm64 = offs_m.to(tl.int64)

        r_idx = tl.arange(0, 16)
        r_mat = tl.load(R_ptr + r_idx[:, None] * 16 + r_idx[None, :]).to(tl.bfloat16)
        r_t = tl.trans(r_mat)

        n_groups = K // 32
        for g in tl.static_range(GROUPS_PER_CTA):
            grp = pid_g * GROUPS_PER_CTA + g
            valid_g = grp < n_groups
            g_safe = tl.minimum(grp, n_groups - 1)
            col_even = g_safe * 32 + r_idx
            col_odd = col_even + 16

            x_even = tl.load(X_ptr + ra[:, None] * stride_xm + col_even[None, :] * stride_xk).to(tl.bfloat16)
            x_odd = tl.load(X_ptr + ra[:, None] * stride_xm + col_odd[None, :] * stride_xk).to(tl.bfloat16)

            y_lo = tl.dot(x_even, r_t).to(tl.bfloat16)
            y_hi = tl.dot(x_odd, r_t).to(tl.bfloat16)

            out_col = grp * 16 + r_idx
            st_mask = mask_m[:, None] & valid_g
            tl.store(X_lo_ptr + rm64[:, None] * KP + out_col[None, :], y_lo, mask=st_mask)
            tl.store(X_hi_ptr + rm64[:, None] * KP + out_col[None, :], y_hi, mask=st_mask)

    @triton.jit
    def _had16_rot_contig_kernel(
        X_ptr,
        R_ptr,
        Out_ptr,
        M,
        K,
        stride_xm,
        GROUPS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """1-pass Tensor-Core Had.16.3 activation rotation directly into `[M, K]` rotated basis."""
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        ra = (offs_m % M).to(tl.int64)
        rm64 = offs_m.to(tl.int64)

        r_idx = tl.arange(0, 16)
        r_mat = tl.load(R_ptr + r_idx[:, None] * 16 + r_idx[None, :]).to(tl.bfloat16)
        r_t = tl.trans(r_mat)

        n_groups = K // 32
        for g in tl.static_range(GROUPS_PER_CTA):
            grp = pid_g * GROUPS_PER_CTA + g
            valid_g = grp < n_groups
            g_safe = tl.minimum(grp, n_groups - 1)
            col_even = g_safe * 32 + r_idx
            col_odd = col_even + 16
            x_even = tl.load(X_ptr + ra[:, None] * stride_xm + col_even[None, :]).to(tl.bfloat16)
            x_odd = tl.load(X_ptr + ra[:, None] * stride_xm + col_odd[None, :]).to(tl.bfloat16)
            y_even = tl.dot(x_even, r_t).to(tl.bfloat16)
            y_odd = tl.dot(x_odd, r_t).to(tl.bfloat16)
            st_mask = mask_m[:, None] & valid_g
            out_even = grp * 32 + r_idx
            tl.store(Out_ptr + rm64[:, None] * K + out_even[None, :], y_even, mask=st_mask)
            tl.store(Out_ptr + rm64[:, None] * K + (out_even + 16)[None, :], y_odd, mask=st_mask)

    @triton.jit
    def _rms_had16_rot_kernel(
        X_ptr,
        W_ptr,
        R_ptr,
        Out_ptr,
        M,
        eps,
        stride_xm,
        D: tl.constexpr,
        BD: tl.constexpr,
        SPLIT_OUT: tl.constexpr,
    ):
        """Fused 1-pass Gemma4 RMSNorm + Had.16.3 rotation!
        - When `SPLIT_OUT=False`: writes `[M, D]` contiguous rotated activations for cuBLAS GEMM.
        - When `SPLIT_OUT=True`: writes `[2, M, D//2]` (`Out[0]=x_lo, Out[1]=x_hi`) for Triton W4A16 GEMM.
        """
        row = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BD)
        mask_d = d < D
        x = tl.load(X_ptr + row * stride_xm + d, mask=mask_d, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + d, mask=mask_d, other=0.0).to(tl.float32)
        rms_inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        z = (x * rms_inv * w).to(tl.bfloat16)

        r_idx = tl.arange(0, 16)
        r_mat = tl.load(R_ptr + r_idx[:, None] * 16 + r_idx[None, :]).to(tl.bfloat16)
        r_t = tl.trans(r_mat)

        y = tl.reshape(tl.dot(tl.reshape(z, (BD // 16, 16)), r_t).to(tl.bfloat16), (BD,))
        if SPLIT_OUT:
            half_d = D // 2
            is_hi = ((d // 16) & 1).to(tl.int64)
            col_half = ((d // 32) * 16 + (d & 15)).to(tl.int64)
            dst = (is_hi * M + row) * half_d + col_half
            tl.store(Out_ptr + dst, y, mask=mask_d)
        else:
            tl.store(Out_ptr + row * D + d, y, mask=mask_d)

    @triton.jit
    def _unpack_u1_rotated_bf16_kernel(
        Q_ptr,
        S_ptr,
        W_ptr,
        N_GROUPS_TOTAL,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        """Vectorized HBM-speed unpack of `(qweight_u8, scales_fp16)` into rotated `[N, K]` BF16 scratch."""
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA).to(tl.int64)
        mask_g = g_offs < N_GROUPS_TOTAL
        j = tl.arange(0, 16).to(tl.int64)

        b_u8 = tl.load(Q_ptr + g_offs[:, None] * 16 + j[None, :], mask=mask_g[:, None], other=8)
        sc = tl.load(S_ptr + g_offs, mask=mask_g, other=0.0).to(tl.float32)[:, None]

        w_lo = (((b_u8 & 0x0F).to(tl.float32) - 8.0) * sc).to(tl.bfloat16)
        w_hi = (((b_u8 >> 4).to(tl.float32) - 8.0) * sc).to(tl.bfloat16)

        tl.store(W_ptr + g_offs[:, None] * 32 + j[None, :], w_lo, mask=mask_g[:, None])
        tl.store(W_ptr + g_offs[:, None] * 32 + (j + 16)[None, :], w_hi, mask=mask_g[:, None])

    @triton.jit
    def _u1_w4a16_v2_gemm_kernel(
        X_lo_ptr,
        X_hi_ptr,
        Q_ptr,
        S_ptr,
        Out_ptr,
        M,
        N,
        KP,
        NG,
        stride_xm,
        stride_qn,
        stride_sn,
        stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KP: tl.constexpr,
        GROUP_M: tl.constexpr,
        SPLIT_K: tl.constexpr,
        ALIGNED: tl.constexpr,
    ):
        """v2 L2-swizzled, single-accumulator `tl.dot(..., acc)` + Split-K W4A16 Tensor-Core GEMM."""
        pid = tl.program_id(0)
        pid_sk = tl.program_id(1)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kp = tl.arange(0, BLOCK_KP)
        offs_g = tl.arange(0, BLOCK_KP // 16)

        mask_m = offs_m < M
        rows_valid = (offs_m % M).to(tl.int64)
        rows_out = offs_m.to(tl.int64)
        cols = offs_n.to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        bias_fp16 = tl.full((1,), 1032.0, dtype=tl.float16)

        if ALIGNED:
            n_steps = KP // BLOCK_KP
            step_a = (n_steps * pid_sk) // SPLIT_K
            step_b = (n_steps * (pid_sk + 1)) // SPLIT_K

            xlo_base = X_lo_ptr + rows_valid[:, None] * stride_xm + (step_a * BLOCK_KP + offs_kp)[None, :]
            xhi_base = X_hi_ptr + rows_valid[:, None] * stride_xm + (step_a * BLOCK_KP + offs_kp)[None, :]
            q_base = Q_ptr + cols[:, None] * stride_qn + (step_a * BLOCK_KP + offs_kp)[None, :]
            s_base = S_ptr + cols[:, None] * stride_sn + (step_a * (BLOCK_KP // 16) + offs_g)[None, :]

            for _ in range(step_a, step_b):
                x_lo = tl.load(xlo_base)
                b_u16 = tl.load(q_base).to(tl.uint16)
                sc_b = tl.load(s_base)[:, :, None]  # native float16 [BLOCK_N, 4, 1]

                lo_fp16 = ((b_u16 & 0x000F) | 0x6400).to(tl.float16, bitcast=True) - bias_fp16
                w_lo_t = tl.reshape((tl.reshape(lo_fp16, (BLOCK_N, BLOCK_KP // 16, 16)) * sc_b).to(tl.bfloat16), (BLOCK_N, BLOCK_KP))
                acc = tl.dot(x_lo, tl.trans(w_lo_t), acc)

                x_hi = tl.load(xhi_base)
                hi_fp16 = ((b_u16 >> 4) | 0x6400).to(tl.float16, bitcast=True) - bias_fp16
                w_hi_t = tl.reshape((tl.reshape(hi_fp16, (BLOCK_N, BLOCK_KP // 16, 16)) * sc_b).to(tl.bfloat16), (BLOCK_N, BLOCK_KP))
                acc = tl.dot(x_hi, tl.trans(w_hi_t), acc)

                xlo_base += BLOCK_KP
                xhi_base += BLOCK_KP
                q_base += BLOCK_KP
                s_base += BLOCK_KP // 16

            if SPLIT_K == 1:
                out_ptrs = Out_ptr + rows_out[:, None] * stride_om + cols[None, :]
                tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])
            else:
                dst = Out_ptr + pid_sk.to(tl.int64) * (M * N) + rows_out[:, None] * stride_om + cols[None, :]
                tl.store(dst, acc, mask=mask_m[:, None])
        else:
            mask_n = offs_n < N
            for kp0 in range(0, KP, BLOCK_KP):
                cur_kp = kp0 + offs_kp
                mask_kp = cur_kp < KP
                x_lo = tl.load(X_lo_ptr + rows_valid[:, None] * stride_xm + cur_kp[None, :], mask=mask_kp[None, :], other=0.0)
                q_mask = mask_n[:, None] & mask_kp[None, :]
                b_u8 = tl.load(Q_ptr + cols[:, None] * stride_qn + cur_kp[None, :], mask=q_mask, other=8)
                cur_g = (kp0 // 16) + offs_g
                g_mask = mask_n[:, None] & (cur_g < NG)[None, :]
                sc_g = tl.load(S_ptr + cols[:, None] * stride_sn + cur_g[None, :], mask=g_mask, other=0.0).to(tl.float32)

                b_g = tl.reshape(b_u8, (BLOCK_N, BLOCK_KP // 16, 16))
                sc_b = sc_g[:, :, None]
                w_lo_t = tl.reshape((((b_g & 0x0F).to(tl.float32) - 8.0) * sc_b).to(tl.bfloat16), (BLOCK_N, BLOCK_KP))
                acc = tl.dot(x_lo, tl.trans(w_lo_t), acc)

                x_hi = tl.load(X_hi_ptr + rows_valid[:, None] * stride_xm + cur_kp[None, :], mask=mask_kp[None, :], other=0.0)
                w_hi_t = tl.reshape((((b_g >> 4).to(tl.float32) - 8.0) * sc_b).to(tl.bfloat16), (BLOCK_N, BLOCK_KP))
                acc = tl.dot(x_hi, tl.trans(w_hi_t), acc)

            out_ptrs = Out_ptr + rows_out[:, None] * stride_om + cols[None, :]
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
        NG,
        stride_xm,
        stride_qn,
        stride_sn,
        stride_om,
        BLOCK_N: tl.constexpr,
        BLOCK_KP: tl.constexpr,
        ALIGNED: tl.constexpr,
    ):
        """Coalesced SIMD reduction kernel for `M == 1` on wide-N projections (`N >= 16384`)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kp = tl.arange(0, BLOCK_KP)
        offs_g = tl.arange(0, BLOCK_KP // 16)
        cols = offs_n.to(tl.int64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        if ALIGNED:
            xlo_p = X_lo_ptr + pid_m * stride_xm + offs_kp
            xhi_p = X_hi_ptr + pid_m * stride_xm + offs_kp
            q_p = Q_ptr + cols[:, None] * stride_qn + offs_kp[None, :]
            s_p = S_ptr + cols[:, None] * stride_sn + offs_g[None, :]
            for _ in range(KP // BLOCK_KP):
                x_lo = tl.load(xlo_p).to(tl.float32)
                x_hi = tl.load(xhi_p).to(tl.float32)
                b_u8 = tl.load(q_p)
                sc_g = tl.load(s_p).to(tl.float32)

                b_g = tl.reshape(b_u8, (BLOCK_N, BLOCK_KP // 16, 16))
                sc_b = sc_g[:, :, None]
                w_lo = tl.reshape((((b_g & 0x0F).to(tl.float32) - 8.0) * sc_b).to(tl.bfloat16).to(tl.float32), (BLOCK_N, BLOCK_KP))
                w_hi = tl.reshape((((b_g >> 4).to(tl.float32) - 8.0) * sc_b).to(tl.bfloat16).to(tl.float32), (BLOCK_N, BLOCK_KP))
                acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)

                xlo_p += BLOCK_KP
                xhi_p += BLOCK_KP
                q_p += BLOCK_KP
                s_p += BLOCK_KP // 16
            tl.store(Out_ptr + pid_m * stride_om + cols, acc.to(Out_ptr.dtype.element_ty))
        else:
            mask_n = offs_n < N
            for kp0 in range(0, KP, BLOCK_KP):
                cur_kp = kp0 + offs_kp
                mask_kp = cur_kp < KP
                q_mask = mask_n[:, None] & mask_kp[None, :]
                x_lo = tl.load(X_lo_ptr + pid_m * stride_xm + cur_kp, mask=mask_kp, other=0.0).to(tl.float32)
                x_hi = tl.load(X_hi_ptr + pid_m * stride_xm + cur_kp, mask=mask_kp, other=0.0).to(tl.float32)
                b_u8 = tl.load(Q_ptr + cols[:, None] * stride_qn + cur_kp[None, :], mask=q_mask, other=8)
                cur_g = (kp0 // 16) + offs_g
                sc_g = tl.load(S_ptr + cols[:, None] * stride_sn + cur_g[None, :], mask=mask_n[:, None] & (cur_g < NG)[None, :], other=0.0).to(tl.float32)
                b_g = tl.reshape(b_u8, (BLOCK_N, BLOCK_KP // 16, 16))
                sc_b = sc_g[:, :, None]
                w_lo = tl.reshape((((b_g & 0x0F).to(tl.float32) - 8.0) * sc_b).to(tl.bfloat16).to(tl.float32), (BLOCK_N, BLOCK_KP))
                w_hi = tl.reshape((((b_g >> 4).to(tl.float32) - 8.0) * sc_b).to(tl.bfloat16).to(tl.float32), (BLOCK_N, BLOCK_KP))
                acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)
            tl.store(Out_ptr + pid_m * stride_om + cols, acc.to(Out_ptr.dtype.element_ty), mask=mask_n)


@_on_input_device
def u1_had16_rotate_split(x_2d: torch.Tensor, r_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate `[M, K]` activations by `I_{K/16} x R^T` and split into contiguous `(x_lo [M, K//2], x_hi [M, K//2])`."""
    m, k = x_2d.shape
    kp = k // 2
    if not (HAS_TRITON and x_2d.is_cuda) or x_2d.stride(-1) != 1:
        rm_t = r_mat.t() if r_mat.dtype == torch.bfloat16 else r_mat.to(torch.bfloat16).t()
        x_rot = (x_2d.to(torch.bfloat16).reshape(m, k // 16, 16) @ rm_t).reshape(m, k // 32, 2, 16)
        return (
            x_rot[:, :, 0, :].reshape(m, kp).contiguous(),
            x_rot[:, :, 1, :].reshape(m, kp).contiguous(),
        )
    r_bf16 = r_mat if (r_mat.dtype == torch.bfloat16 and r_mat.is_contiguous()) else r_mat.to(torch.bfloat16).contiguous()
    x_lo = torch.empty((m, kp), device=x_2d.device, dtype=torch.bfloat16)
    x_hi = torch.empty((m, kp), device=x_2d.device, dtype=torch.bfloat16)
    BLOCK_M = 16 if m <= 16 else 32
    GROUPS_PER_CTA = 4
    n_groups = k // 32
    grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n_groups, GROUPS_PER_CTA))
    _had16_rot_split_kernel[grid](
        x_2d, r_bf16, x_lo, x_hi,
        m, k, kp,
        x_2d.stride(0), x_2d.stride(1),
        GROUPS_PER_CTA=GROUPS_PER_CTA,
        BLOCK_M=BLOCK_M,
        num_warps=4,
    )
    return x_lo, x_hi


@_on_input_device
def _unpack_to_rotated_scratch(qweight_u8: torch.Tensor, scales_fp16: torch.Tensor) -> torch.Tensor:
    n, kp = qweight_u8.shape
    k = kp * 2
    need = n * k
    key = _buf_key(qweight_u8.device)
    w_buf = _W_SCRATCH.get(key)
    if w_buf is None or w_buf.numel() < need:
        w_buf = torch.empty((max(need, 43008 * 5376),), device=qweight_u8.device, dtype=torch.bfloat16)
        _W_SCRATCH[key] = w_buf
    w_rot = w_buf[:need].view(n, k)
    n_groups_tot = n * (k // 32)
    GROUPS_UNPACK = 64
    _unpack_u1_rotated_bf16_kernel[(triton.cdiv(n_groups_tot, GROUPS_UNPACK),)](
        qweight_u8, scales_fp16, w_rot, n_groups_tot, GROUPS_PER_CTA=GROUPS_UNPACK, num_warps=8,
    )
    return w_rot


@_on_input_device
def u1_had16_w4a16_gemm_prerot(
    x_lo: torch.Tensor,
    x_hi: torch.Tensor,
    qweight_u8: torch.Tensor,
    scales_fp16: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute v2 W4A16 Triton GEMM (single-accumulator + Split-K) on already Had.16.3-rotated `(x_lo, x_hi)`."""
    m, kp = x_lo.shape
    n = qweight_u8.shape[0]
    ng = scales_fp16.shape[1]
    out_dt = torch.float32 if bias is not None else out_dtype

    if m == 1 and n >= 16384:
        out = torch.empty((m, n), device=x_lo.device, dtype=out_dt)
        BLOCK_N = 64
        BLOCK_KP = 128 if kp % 128 == 0 else 64
        aligned = (n % BLOCK_N == 0) and (kp % BLOCK_KP == 0) and qweight_u8.is_contiguous() and scales_fp16.is_contiguous()
        _u1_w4a16_skinny_kernel[(triton.cdiv(n, BLOCK_N), m)](
            x_lo, x_hi, qweight_u8, scales_fp16, out,
            m, n, kp, ng,
            x_lo.stride(0), qweight_u8.stride(0), scales_fp16.stride(0), out.stride(0),
            BLOCK_N=BLOCK_N, BLOCK_KP=BLOCK_KP, ALIGNED=aligned, num_warps=4,
        )
        if bias is not None:
            out = (out + bias.float()).to(out_dtype)
        return out

    if m <= 64:
        BM = 16 if m <= 16 else (32 if m <= 32 else 64)
        BN, BKP = 64, 64
        warps, stages = 4, 4
    else:
        # 64 x 128 at 4 warps = 32 FP32 accumulator regs/thread -> zero register spills & high SM occupancy!
        BM, BN, BKP = 64, 128, 64
        warps, stages = 4, 4

    aligned = (n % BN == 0) and (kp % BKP == 0) and qweight_u8.is_contiguous() and scales_fp16.is_contiguous()
    n_tiles = triton.cdiv(m, BM) * triton.cdiv(n, BN)
    n_ksteps = kp // BKP
    if aligned and n_tiles <= 96 and n_ksteps >= 8 and n_ksteps % 4 == 0:
        split_k = 4
    elif aligned and n_tiles < 168 and n_ksteps >= 4 and n_ksteps % 2 == 0:
        split_k = 2
    else:
        split_k = 1

    if split_k == 1:
        out = torch.empty((m, n), device=x_lo.device, dtype=out_dt)
        _u1_w4a16_v2_gemm_kernel[(n_tiles, 1)](
            x_lo, x_hi, qweight_u8, scales_fp16, out,
            m, n, kp, ng,
            x_lo.stride(0), qweight_u8.stride(0), scales_fp16.stride(0), out.stride(0),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_KP=BKP, GROUP_M=8, SPLIT_K=1, ALIGNED=aligned,
            num_warps=warps, num_stages=stages,
        )
        if bias is not None:
            out = (out + bias.float()).to(out_dtype)
        return out

    need = split_k * m * n
    key = _buf_key(x_lo.device)
    buf = _PARTIALS_BUF.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((max(need, 4 * 256 * 16384),), device=x_lo.device, dtype=torch.float32)
        _PARTIALS_BUF[key] = buf
    part = buf[:need].view(split_k, m, n)
    _u1_w4a16_v2_gemm_kernel[(n_tiles, split_k)](
        x_lo, x_hi, qweight_u8, scales_fp16, part,
        m, n, kp, ng,
        x_lo.stride(0), qweight_u8.stride(0), scales_fp16.stride(0), n,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_KP=BKP, GROUP_M=8, SPLIT_K=split_k, ALIGNED=True,
        num_warps=warps, num_stages=stages,
    )
    out_sum = part.sum(dim=0)
    if bias is not None:
        out_sum = out_sum + bias.float()
    return out_sum.to(out_dtype)


def _should_use_scratch_cublas(m: int, n: int, k: int, qw: torch.Tensor, sc: torch.Tensor) -> bool:
    mode = os.environ.get("VARLOOP_W4_ENGINE", "hybrid")
    if mode != "hybrid":
        return False
    return (
        m >= 512
        and (n * k) <= _MAX_SCRATCH_ELEMS
        and qw.is_contiguous()
        and sc.is_contiguous()
    )


@_on_input_device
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
    if m == 0:
        return x.new_empty((*orig_shape[:-1], n))

    x_2d = x.reshape(m, k)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()

    if _should_use_scratch_cublas(m, n, k, qweight_u8, scales_fp16):
        r_bf16 = r_mat if (r_mat.dtype == torch.bfloat16 and r_mat.is_contiguous()) else r_mat.to(torch.bfloat16).contiguous()
        w_rot = _unpack_to_rotated_scratch(qweight_u8, scales_fp16)
        x_rot = torch.empty((m, k), device=x_2d.device, dtype=torch.bfloat16)
        BM = 16 if m <= 16 else 32
        _had16_rot_contig_kernel[(triton.cdiv(m, BM), triton.cdiv(k // 32, 4))](
            x_2d, r_bf16, x_rot, m, k, x_2d.stride(0), GROUPS_PER_CTA=4, BLOCK_M=BM, num_warps=4,
        )
        b_bf16 = bias.to(torch.bfloat16) if (bias is not None and bias.dtype != torch.bfloat16) else bias
        out = F.linear(x_rot, w_rot, b_bf16)
        return out.to(x.dtype).reshape(*orig_shape[:-1], n)

    x_lo, x_hi = u1_had16_rotate_split(x_2d, r_mat)
    out = u1_had16_w4a16_gemm_prerot(x_lo, x_hi, qweight_u8, scales_fp16, x.dtype, bias)
    return out.reshape(*orig_shape[:-1], n)


@_on_input_device
def u1_rms_had16_w4a16_linear(
    x: torch.Tensor,
    w_ln: torch.Tensor,
    eps: float,
    qweight_u8: torch.Tensor,
    scales_fp16: torch.Tensor,
    r_mat: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 1-pass `Gemma4 RMSNorm(x, w_ln, eps) + Had.16.3 rotation + W4A16 GEMM`,
    eliminating intermediate `[M, K]` HBM roundtrip and kernel launch on every ungated QKV and GU layer."""
    orig_shape = x.shape
    k = orig_shape[-1]
    m = x.numel() // k
    n, kp = qweight_u8.shape
    if not (HAS_TRITON and x.is_cuda) or k > 8192 or k % 32 != 0:
        xf = x.float()
        x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w_ln.float()).to(x.dtype)
        return u1_had16_w4a16_linear(x_norm, qweight_u8, scales_fp16, r_mat, bias)
    if m == 0:
        return x.new_empty((*orig_shape[:-1], n))

    x_2d = x.reshape(m, k)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    r_bf16 = r_mat if (r_mat.dtype == torch.bfloat16 and r_mat.is_contiguous()) else r_mat.to(torch.bfloat16).contiguous()
    bd = triton.next_power_of_2(k)
    warps_rms = 8 if bd >= 4096 else 4

    if _should_use_scratch_cublas(m, n, k, qweight_u8, scales_fp16):
        w_rot = _unpack_to_rotated_scratch(qweight_u8, scales_fp16)
        x_rot = torch.empty((m, k), device=x_2d.device, dtype=torch.bfloat16)
        _rms_had16_rot_kernel[(m,)](
            x_2d, w_ln, r_bf16, x_rot, m, float(eps), x_2d.stride(0),
            D=k, BD=bd, SPLIT_OUT=False, num_warps=warps_rms, num_stages=1,
        )
        b_bf16 = bias.to(torch.bfloat16) if (bias is not None and bias.dtype != torch.bfloat16) else bias
        out = F.linear(x_rot, w_rot, b_bf16)
        return out.to(x.dtype).reshape(*orig_shape[:-1], n)

    y_pair = torch.empty((2, m, kp), device=x_2d.device, dtype=torch.bfloat16)
    _rms_had16_rot_kernel[(m,)](
        x_2d, w_ln, r_bf16, y_pair, m, float(eps), x_2d.stride(0),
        D=k, BD=bd, SPLIT_OUT=True, num_warps=warps_rms, num_stages=1,
    )
    out = u1_had16_w4a16_gemm_prerot(y_pair[0], y_pair[1], qweight_u8, scales_fp16, x.dtype, bias)
    return out.reshape(*orig_shape[:-1], n)


class PackedU1A16Linear(nn.Module):
    """Drop-in `nn.Linear` replacement storing true 4.50-bpw `(qweight_u8, scales_fp16)`."""

    def __init__(self, qweight_u8: torch.Tensor, scales_fp16: torch.Tensor, r_mat: torch.Tensor,
                 bias: torch.Tensor | None = None, *, _keep_views: bool = False):
        super().__init__()
        self.in_features = int(qweight_u8.shape[1] * 2)
        self.out_features = int(qweight_u8.shape[0])
        self.register_buffer("qweight", qweight_u8 if (_keep_views and qweight_u8.is_contiguous()) else qweight_u8.contiguous())
        self.register_buffer("scales", scales_fp16 if (_keep_views and scales_fp16.is_contiguous()) else scales_fp16.contiguous())
        self.register_buffer("r_mat", r_mat if (r_mat.dtype == torch.bfloat16 and r_mat.is_contiguous()) else r_mat.to(torch.bfloat16).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias if (_keep_views and bias.is_contiguous()) else bias.detach().contiguous())
        else:
            self.bias = None

    def part(self, offset: int, size: int) -> "PackedU1A16Linear":
        """Zero-copy output-channel slice view so Pass 1 runs merged qkv/gu while Pass t>=2 runs q/k/v slices."""
        b = None if self.bias is None else self.bias[offset : offset + size]
        return PackedU1A16Linear(
            self.qweight[offset : offset + size],
            self.scales[offset : offset + size],
            self.r_mat,
            b,
            _keep_views=True,
        )

    @staticmethod
    @torch.no_grad()
    def fuse(mods: list["PackedU1A16Linear"]) -> tuple["PackedU1A16Linear", list[int]]:
        """Concatenate several `PackedU1A16Linear` modules sharing an input into one contiguous packed module."""
        sizes = [m.out_features for m in mods]
        qw = torch.cat([m.qweight for m in mods], dim=0).contiguous()
        sc = torch.cat([m.scales for m in mods], dim=0).contiguous()
        if all(m.bias is None for m in mods):
            b = None
        elif any(m.bias is None for m in mods):
            raise ValueError("cannot fuse biased and unbiased PackedU1A16Linear modules")
        else:
            b = torch.cat([m.bias for m in mods], dim=0).contiguous()
        return PackedU1A16Linear(qw, sc, mods[0].r_mat, b, _keep_views=True), sizes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return u1_had16_w4a16_linear(x, self.qweight, self.scales, self.r_mat, self.bias)


class PackedU1A16Embedding(nn.Module):
    """Drop-in `nn.Embedding` + tied `lm_head` projection sharing one 4.50-bpw buffer."""

    def __init__(self, qweight_u8: torch.Tensor, scales_fp16: torch.Tensor, r_mat: torch.Tensor, embed_scale: float = 1.0,
                 out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_embeddings = int(qweight_u8.shape[0])
        self.embedding_dim = int(qweight_u8.shape[1] * 2)
        self.embed_scale = float(embed_scale)
        self.out_dtype = out_dtype
        self.register_buffer("qweight", qweight_u8.contiguous())
        self.register_buffer("scales", scales_fp16.contiguous())
        self.register_buffer("r_mat", r_mat if (r_mat.dtype == torch.bfloat16 and r_mat.is_contiguous()) else r_mat.to(torch.bfloat16).contiguous())
        self.register_buffer("scale_t", torch.tensor(self.embed_scale, device=qweight_u8.device).to(out_dtype), persistent=False)

    @_on_input_device
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1)
        q_sel = self.qweight.index_select(0, flat)
        s_sel = self.scales.index_select(0, flat)
        emb = dequant_u1_had16_a16_rows(q_sel, s_sel, self.r_mat, out_dtype=self.out_dtype)
        if self.embed_scale != 1.0:
            if self.scale_t.device != emb.device:
                self.scale_t = self.scale_t.to(emb.device)
            emb = emb * self.scale_t
        return emb.reshape(*input_ids.shape, self.embedding_dim)

    @property
    def weight(self) -> "_PackedRows":
        return _PackedRows(self)

    def project_logits(self, h: torch.Tensor) -> torch.Tensor:
        return u1_had16_w4a16_linear(h, self.qweight, self.scales, self.r_mat, None)


class _PackedRows:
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
    bias = None

    def __init__(self, emb: PackedU1A16Embedding):
        super().__init__()
        object.__setattr__(self, "_emb", emb)

    @property
    def weight(self) -> _PackedRows:
        return _PackedRows(self._emb)

    @_on_input_device
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self._emb.project_logits(h)
