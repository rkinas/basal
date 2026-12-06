"""Custom pure-Metal FlashAttention & Split-KV Readout kernels for Apple Silicon MLX (basal 3.0.1).

Designed for native NHD layout `[T, H, D]` (zero `[B, H, L, D]` transposes) and Single-Pass Flat SOAM
(zero `[T, T]` dense boolean masks):
  - `flat_soam_attn(q, k, v, grp, seg, blk_bounds, scale, two_way=False)`:
      Tiled `simdgroup_matrix` FlashAttention-2 (`BQ=32, BK=32, D=64/128`, 4 simdgroups = 128 threads)
      with O(1) block-sparse skipping of non-matching groups / sibling suffix branches and an unmasked
      fast-path for all-visible prefix/causal tiles. Supports causal, flat SOAM prefix-tree, and
      `two_way` / `prefix_bidir` attention.
  - `readout_attn(q, k, v, ro_idx, grp, seg, scale, two_way=False)`:
      Two-stage Split-KV FP32-accumulated readout attention for layer `N-1` (`R` readout queries over
      `T` keys). Saturates all Apple Silicon GPU cores even for `R=1..12` and avoids the bf16 precision
      loss of MLX's attention on a few queries with GQA-6/8 (its unfused fallback).

Every kernel computes its query, key, value, past and output offsets in 64 bits (ulong): in 32 bits,
(token x heads + head) x D wrapped from 2^32 elements on. Token indices themselves stay 32-bit.
"""
from functools import lru_cache

import mlx.core as mx

_METAL_HEADER = """#include <metal_simdgroup_matrix>
using namespace metal;
"""

# ---------------------------------------------------------------------------
# Probe whether this Apple GPU supports `simdgroup_matrix<bfloat, 8, 8>` (M3/M4/M5)
# vs needing float32 tiles fallback (M1/M2).
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _supports_sg_bfloat() -> bool:
    src = """
        simdgroup_matrix<bfloat, 8, 8> A;
        simdgroup_matrix<bfloat, 8, 8> B;
        simdgroup_matrix<float, 8, 8> C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_load(A, a, 8);
        simdgroup_load(B, b, 8);
        simdgroup_multiply_accumulate(C, A, B, C);
        simdgroup_store(C, out, 8);
    """
    try:
        k = mx.fast.metal_kernel(
            name="basal_probe_sg_bf16",
            input_names=["a", "b"],
            output_names=["out"],
            source=src,
            header=_METAL_HEADER,
        )
        a = mx.ones((8, 8), dtype=mx.bfloat16)
        b = mx.ones((8, 8), dtype=mx.bfloat16)
        (o,) = k(inputs=[a, b], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(8, 8)], output_dtypes=[mx.float32])
        mx.eval(o)
        return abs(float(o[0, 0].item()) - 8.0) < 1e-2
    except Exception:
        return False


def _mat_dtype(dt):
    if dt == mx.bfloat16:
        return mx.bfloat16 if _supports_sg_bfloat() else mx.float32
    if dt == mx.float16:
        return mx.float16
    return mx.float32


@lru_cache(maxsize=16)
def _scale_scalar(scale: float):
    return mx.array([scale], dtype=mx.float32)


# ---------------------------------------------------------------------------
# 1. Tiled simdgroup_matrix Flat SOAM FlashAttention (`BQ=32, BK=32`)
# ---------------------------------------------------------------------------

_FLAT_SOAM_ATTN_SRC = r"""
    constexpr uint BQ = 32;
    constexpr uint BK = 32;
    constexpr uint D_TILES = D / 8;

    uint qb = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;       // 0..3 (4 simdgroups)
    uint lane = thread_index_in_simdgroup;          // 0..31

    uint T_len = uint(q_shape[0]);
    uint q_base = qb * BQ;
    if (q_base >= T_len) return;

    uint hkv = hq / (H / HKV);
    float scale = scale_arr[0];

    // Shared memory: KV_smem [32, D] in MAT_T (reused for Q load, K, V, and O output staging),
    // S_smem [32, 32] float32, P_smem [32, 32] float32, plus tiny metadata arrays.
    // The probabilities P stay float32 for P @ V whatever MAT_T is: with bfloat tiles (M3 and later) they were
    // rounded to bfloat first, so the same model gave other last bits than on M1 / M2 (float tiles), and about a
    // fifth of the output elements were not the correctly rounded result. With float P @ V, bfloat tiles give the
    // bits of float tiles (what M1 / M2 run), for 1-2% more time per call on an M4 Pro.
    threadgroup MAT_T KV_smem[BQ * D];
    threadgroup float S_smem[BQ * BK];
    threadgroup float P_smem[BQ * BK];
    threadgroup float Diag_smem[4 * 64]; // 8x8 diagonal tile per simdgroup (1 KB total)
    threadgroup int tg_gq[BQ];
    threadgroup int tg_sq[BQ];
    threadgroup int tg_gk[BK];
    threadgroup int tg_sk[BK];

    // 1. Load Q metadata and Q tile [BQ, D] cooperatively.
    if (tid < BQ) {
        uint qi = q_base + tid;
        tg_gq[tid] = (qi < T_len) ? grp[qi] : -1;
        tg_sq[tid] = (qi < T_len) ? seg[qi] : -1;
    }
    for (uint idx = tid; idx < BQ * D; idx += 128) {
        uint r = idx / D;
        uint d = idx - r * D;
        uint qi = q_base + r;
        KV_smem[idx] = (qi < T_len) ? MAT_T(q[(ulong(qi) * H + hq) * D + d]) : MAT_T(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load each simdgroup's 8xD slice of Q into registers and zero O accumulators.
    simdgroup_matrix<MAT_T, 8, 8> Q_reg[D_TILES];
    simdgroup_matrix<float, 8, 8> O_reg[D_TILES];
    for (uint dt = 0; dt < D_TILES; ++dt) {
        simdgroup_load(Q_reg[dt], KV_smem + (sg * 8) * D + dt * 8, D);
        O_reg[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-row softmax state: within each simdgroup (32 lanes, 8 rows), 4 lanes own 1 row (8 cols each).
    uint r_in_sg = lane >> 2;       // 0..7
    uint col_grp = lane & 3;        // 0..3 -> handles keys col_grp*8 .. col_grp*8 + 7
    uint r_in_blk = sg * 8 + r_in_sg;
    uint qi_mine = q_base + r_in_blk;
    int gq_mine = tg_gq[r_in_blk];
    int sq_mine = tg_sq[r_in_blk];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    // The two elements of an 8x8 simdgroup matrix this lane holds: row v_fm, columns v_fn and v_fn + 1 (Apple's
    // layout, as MLX's steel BaseMMAFrag). V tiles are loaded through them into float matrices (step 6).
    const uint v_fm = ((lane / 4) & 4) + ((lane / 2) % 4);
    const uint v_fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;

    // Quick summary of Q block for O(1) K-block skip & all-visible checks.
    int q_grp0 = tg_gq[0];
    int q_seg0 = tg_sq[0];
    bool q_uniform_grp = (q_grp0 >= 0);
    bool q_uniform_seg = true;
    for (uint r = 1; r < BQ; ++r) {
        if (q_base + r < T_len) {
            if (tg_gq[r] != q_grp0) q_uniform_grp = false;
            if (tg_sq[r] != q_seg0) q_uniform_seg = false;
        }
    }

    uint kb_start = uint(blk_bounds[qb * 2 + 0]);
    uint kb_end   = uint(blk_bounds[qb * 2 + 1]);

    for (uint kb = kb_start; kb < kb_end; ++kb) {
        uint k_base = kb * BK;

        // Load K metadata first to test block-level sparsity before touching K/V DRAM.
        if (tid < BK) {
            uint kj = k_base + tid;
            tg_gk[tid] = (kj < T_len) ? grp[kj] : -1;
            tg_sk[tid] = (kj < T_len) ? seg[kj] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Block-level sparsity classification.
        int k_grp0 = tg_gk[0];
        int k_seg0 = tg_sk[0];
        bool k_uniform_grp = (k_grp0 >= 0);
        bool k_uniform_seg = true;
        bool k_full = (k_base + BK <= T_len);
        for (uint c = 1; c < BK; ++c) {
            if (k_base + c < T_len) {
                if (tg_gk[c] != k_grp0) k_uniform_grp = false;
                if (tg_sk[c] != k_seg0) k_uniform_seg = false;
            }
        }
        // Every simdgroup has read this block's metadata before any thread may skip it: a skipped block sends
        // simdgroup 0 straight to the next block's metadata writes, which would otherwise race with the other
        // simdgroups' reads above (their classification, and so their barriers, would diverge).
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast skip: uniform Q & K groups that don't match, OR sibling suffix branches.
        if (q_uniform_grp && k_uniform_grp) {
            if (q_grp0 != k_grp0) continue;
            if (q_uniform_seg && k_uniform_seg && k_seg0 > 0 && q_seg0 != k_seg0) {
                // Q is prefix (0) or another suffix branch (!= k_seg0); cannot see suffix k_seg0.
                continue;
            }
        }
        // Causal skip when !HAS_TW and k_base > q_base + BQ - 1.
        if (!HAS_TW && k_base >= q_base + BQ) break;

        bool all_visible = false;
        if (k_full && (q_base + BQ <= T_len) && q_uniform_grp && k_uniform_grp && (q_grp0 == k_grp0)
            && k_uniform_seg && (k_seg0 == 0)) {
            if (k_base + BK <= q_base) {
                all_visible = true; // Strictly past shared prefix tokens.
            } else if (HAS_TW && q_uniform_seg && (q_seg0 == 0)) {
                all_visible = true; // Bidirectional prefix-to-prefix tile.
            }
        }

        // 2. Load K tile [BK, D] into KV_smem.
        for (uint idx = tid; idx < BK * D; idx += 128) {
            uint r = idx / D;
            uint d = idx - r * D;
            uint kj = k_base + r;
            KV_smem[idx] = (kj < T_len) ? MAT_T(k[(ulong(kj) * HKV + hkv) * D + d]) : MAT_T(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Compute S[8, 32] = Q[8, D] @ K[32, D]^T per simdgroup via 4 tiles of 8x8.
        for (uint kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<float, 8, 8> S_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint dt = 0; dt < D_TILES; ++dt) {
                simdgroup_matrix<MAT_T, 8, 8> K_reg;
                // Load K[kt*8..+7, dt*8..+7] transposed -> 8(d) x 8(k).
                simdgroup_load(K_reg, KV_smem + (kt * 8) * D + dt * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc, Q_reg[dt], K_reg, S_acc);
            }
            simdgroup_store(S_acc, S_smem + (sg * 8) * BK + kt * 8, BK);
        }
        // Simdgroup-local visibility guaranteed because S_smem[sg*8..] is private to simdgroup sg,
        // wait: synchronize lanes within the simdgroup before reading S_smem!
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online softmax over S_smem[r_in_blk, 0..31] (4 lanes per row, 8 keys per lane).
        float s_vals[8];
        float row_max = -INFINITY;
        uint s_row_base = r_in_blk * BK + col_grp * 8;
        if (all_visible) {
            for (uint j = 0; j < 8; ++j) {
                float v = S_smem[s_row_base + j] * scale;
                s_vals[j] = v;
                row_max = metal::max(row_max, v);
            }
        } else {
            for (uint j = 0; j < 8; ++j) {
                uint kj = k_base + col_grp * 8 + j;
                int gk = tg_gk[col_grp * 8 + j];
                int sk = tg_sk[col_grp * 8 + j];
                bool vis = (qi_mine < T_len) && (kj < T_len) && (gq_mine >= 0) && (gk == gq_mine);
                if (vis) {
                    if (HAS_TW && sq_mine == 0 && sk == 0) {
                        vis = true;
                    } else {
                        vis = (kj <= qi_mine) && (sk == 0 || sk == sq_mine);
                    }
                }
                float v = vis ? (S_smem[s_row_base + j] * scale) : -INFINITY;
                s_vals[j] = v;
                row_max = metal::max(row_max, v);
            }
        }
        // Reduce row_max across the 4 lanes owning this row.
        row_max = metal::max(row_max, simd_shuffle_xor(row_max, 1));
        row_max = metal::max(row_max, simd_shuffle_xor(row_max, 2));

        float m_new = metal::max(m_i, row_max);
        float alpha = (m_new > -INFINITY && m_i > -INFINITY) ? metal::exp(m_i - m_new) : 0.0f;
        // If this block had zero visible keys for this row (row_max == -inf), keep alpha = 1.0!
        if (row_max == -INFINITY) {
            alpha = 1.0f;
            m_new = m_i;
        }

        float row_sum = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            float p = (s_vals[j] > -INFINITY) ? metal::exp(s_vals[j] - m_new) : 0.0f;
            P_smem[s_row_base + j] = p;
            row_sum += p;
        }
        row_sum += simd_shuffle_xor(row_sum, 1);
        row_sum += simd_shuffle_xor(row_sum, 2);

        // Check if any of the 8 rows in this simdgroup needs O rescaling (alpha != 1.0f).
        bool need_scale = simd_any(alpha != 1.0f);
        if (need_scale) {
            // Write 8x8 diagonal matrix for this simdgroup into Diag_smem[sg*64 .. +63].
            uint d_base = sg * 64;
            // Clear 64 floats with 32 lanes (2 per lane), then write 8 diagonal entries.
            Diag_smem[d_base + lane] = 0.0f;
            Diag_smem[d_base + lane + 32] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (col_grp == 0) {
                Diag_smem[d_base + r_in_sg * 8 + r_in_sg] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> Alpha_mat;
            simdgroup_load(Alpha_mat, Diag_smem + d_base, 8);
            for (uint dt = 0; dt < D_TILES; ++dt) {
                simdgroup_multiply(O_reg[dt], Alpha_mat, O_reg[dt]);
            }
        }
        l_i = l_i * alpha + row_sum;
        m_i = m_new;

        // 5. Load V tile [BK, D] into KV_smem (barrier ensures all simdgroups finished reading K).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BK * D; idx += 128) {
            uint r = idx / D;
            uint d = idx - r * D;
            uint kj = k_base + r;
            KV_smem[idx] = (kj < T_len) ? MAT_T(v[(ulong(kj) * HKV + hkv) * D + d]) : MAT_T(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Accumulate O[8, D] += P[8, 32] @ V[32, D] in float tiles (V converted exactly from MAT_T).
        for (uint kt = 0; kt < 4; ++kt) {
            simdgroup_matrix<float, 8, 8> P_reg;
            simdgroup_load(P_reg, P_smem + (sg * 8) * BK + kt * 8, BK);
            for (uint dt = 0; dt < D_TILES; ++dt) {
                simdgroup_matrix<float, 8, 8> V_reg;
                threadgroup const MAT_T* vp = KV_smem + (kt * 8 + v_fm) * D + dt * 8 + v_fn;
                V_reg.thread_elements()[0] = float(vp[0]);
                V_reg.thread_elements()[1] = float(vp[1]);
                simdgroup_multiply_accumulate(O_reg[dt], P_reg, V_reg, O_reg[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Normalize O by 1/l_i via 8x8 diagonal multiply and store to global memory via S_smem staging.
    {
        uint d_base = sg * 64;
        Diag_smem[d_base + lane] = 0.0f;
        Diag_smem[d_base + lane + 32] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (col_grp == 0) {
            Diag_smem[d_base + r_in_sg * 8 + r_in_sg] = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> InvL;
        simdgroup_load(InvL, Diag_smem + d_base, 8);
        for (uint dt = 0; dt < D_TILES; ++dt) {
            simdgroup_multiply(O_reg[dt], InvL, O_reg[dt]);
        }
    }

    // Stage O_reg [32, D] into S_smem in chunks of 32 columns (4 tiles of 8x8 = 32 cols -> 32x32 floats = S_smem!).
    for (uint d_chunk = 0; d_chunk < D; d_chunk += 32) {
        uint dt0 = d_chunk / 8;
        for (uint t4 = 0; t4 < 4; ++t4) {
            simdgroup_store(O_reg[dt0 + t4], S_smem + (sg * 8) * 32 + t4 * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BQ * 32; idx += 128) {
            uint r = idx / 32;
            uint c = idx - r * 32;
            uint qi = q_base + r;
            if (qi < T_len) {
                out[(ulong(qi) * H + hq) * D + d_chunk + c] = T(S_smem[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@lru_cache(maxsize=4)
def _flat_soam_kernel():
    return mx.fast.metal_kernel(
        name="basal_flat_soam_attn",
        input_names=["q", "k", "v", "grp", "seg", "blk_bounds", "scale_arr"],
        output_names=["out"],
        source=_FLAT_SOAM_ATTN_SRC,
        header=_METAL_HEADER,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def compute_block_bounds(grp_list: list[int], seg_list: list[int], two_way: bool = False) -> mx.array:
    """Precompute `[n_qblk, 2]` int32 K-block `[kb_start, kb_end)` bounds for each 32-token Q-block."""
    T = len(grp_list)
    if T == 0:
        return mx.zeros((0, 2), dtype=mx.int32)
    n_blk = (T + 31) // 32
    # Group spans in token indices.
    g_min, g_max = {}, {}
    for i, g in enumerate(grp_list):
        if g < 0:
            continue
        if g not in g_min:
            g_min[g] = i
        g_max[g] = i
    bounds = []
    for qb in range(n_blk):
        q0 = qb * 32
        q1 = min(T, q0 + 32)
        gs = [grp_list[i] for i in range(q0, q1) if grp_list[i] >= 0]
        if not gs:
            bounds.append([0, 0])
            continue
        k0 = min(g_min[g] for g in gs)
        if two_way and any(seg_list[i] == 0 for i in range(q0, q1) if grp_list[i] >= 0):
            k1 = max(g_max[g] for g in gs) + 1
        else:
            k1 = q1
        bounds.append([k0 // 32, (k1 + 31) // 32])
    return mx.array(bounds, dtype=mx.int32)


def _check(fn, q, k, v, past=None, rows=False):
    """The attention kernels' preconditions, checked before a launch (a kernel would read out of bounds or skip
    elements otherwise): a head size of 64 or 128 (D / 32 values per lane, D / 8 tiles), query heads a multiple of
    the KV heads (query head h reads KV head h / (H / Hkv)), keys and values of one shape with heads of size D (rows:
    with q's leading axes, as in flat_soam_attn and past_kv_attn), matching dtypes across all tensor inputs, and past
    keys and values of one shape [1, Hkv, P, D]. -> Hkv."""
    if q.ndim < 2 or k.ndim < 2 or v.ndim < 2:
        raise ValueError(f"{fn}: expected >=2D tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    H, D, Hkv = q.shape[-2], q.shape[-1], k.shape[-2]
    why = None
    if D not in (64, 128):
        why = f"head size {D}; the kernels take 64 or 128"
    elif Hkv < 1 or H % Hkv:
        why = f"{H} query heads over {Hkv} KV heads; the query heads must be a multiple of the KV heads"
    elif k.shape != v.shape or k.shape[-1] != D or (rows and tuple(k.shape[:-2]) != tuple(q.shape[:-2])):
        why = f"keys {tuple(k.shape)} and values {tuple(v.shape)} do not fit queries {tuple(q.shape)}"
    elif q.dtype != k.dtype or q.dtype != v.dtype:
        why = f"mismatched dtypes q={q.dtype}, k={k.dtype}, v={v.dtype}"
    elif past is not None and (past[0].shape != past[1].shape or past[0].ndim != 4
                               or (past[0].shape[0], past[0].shape[1], past[0].shape[3]) != (1, Hkv, D)):
        why = f"past keys {tuple(past[0].shape)} and values {tuple(past[1].shape)}, not [1, {Hkv}, P, {D}]"
    elif past is not None and (past[0].dtype != q.dtype or past[1].dtype != q.dtype):
        why = f"mismatched past dtypes past_k={past[0].dtype}, past_v={past[1].dtype}, q={q.dtype}"
    if why:
        raise ValueError(f"{fn}: {why}")
    return Hkv


def flat_soam_attn(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    grp: mx.array,
    seg: mx.array,
    blk_bounds: mx.array,
    scale: float,
    two_way: bool = False,
) -> mx.array:
    """Tiled `simdgroup_matrix` Flat SOAM FlashAttention in native NHD layout `[T, H, D]`."""
    if q.ndim != 3:
        raise ValueError(f"flat_soam_attn: expected 3D q [T, H, D], got {tuple(q.shape)}")
    T, H, D = q.shape
    Hkv = _check("flat_soam_attn", q, k, v, rows=True)
    n_qblk = (T + 31) // 32
    if grp.ndim != 1 or grp.shape[0] < T:
        raise ValueError(f"flat_soam_attn: grp shape {tuple(grp.shape)} too small for T={T}")
    if seg.ndim != 1 or seg.shape[0] < T:
        raise ValueError(f"flat_soam_attn: seg shape {tuple(seg.shape)} too small for T={T}")
    if blk_bounds.ndim != 2 or blk_bounds.shape[0] < n_qblk or blk_bounds.shape[1] != 2:
        raise ValueError(f"flat_soam_attn: blk_bounds shape {tuple(blk_bounds.shape)} invalid for {n_qblk} blocks")
    if T == 0:
        return mx.zeros((0, H, D), dtype=q.dtype)
    mat_t = _mat_dtype(q.dtype)
    (out,) = _flat_soam_kernel()(
        inputs=[q, k, v, grp.astype(mx.int32), seg.astype(mx.int32), blk_bounds.astype(mx.int32), _scale_scalar(scale)],
        template=[("T", q.dtype), ("MAT_T", mat_t), ("H", H), ("HKV", Hkv), ("D", D), ("HAS_TW", int(two_way))],
        grid=(128 * n_qblk, H, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(T, H, D)],
        output_dtypes=[q.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 2. Split-KV FP32-Accumulated Readout Attention for Layer N-1 (`R` queries over `T` keys)
# ---------------------------------------------------------------------------

_READOUT_SPLITK_SRC = r"""
    constexpr uint ELEMS = D / 32; // 4 for D=128, 2 for D=64
    uint split_id = threadgroup_position_in_grid.x;
    uint r = threadgroup_position_in_grid.y;
    uint hq = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup; // 0..3
    uint lane = thread_index_in_simdgroup;    // 0..31

    uint T_len = uint(k_shape[0]);
    uint n_splits = uint(o_part_shape_in[0]);
    uint hkv = hq / (H / HKV);
    float scale = scale_arr[0];

    int qi_raw = ro_idx[r];
    bool valid_qi = (qi_raw >= 0 && uint(qi_raw) < T_len);
    uint qi = valid_qi ? uint(qi_raw) : 0;
    int gq = valid_qi ? grp[qi] : -1;
    int sq = valid_qi ? seg[qi] : -1;

    // Key span assigned to this split.
    uint chunk = (T_len + n_splits - 1) / n_splits;
    uint k_start = split_id * chunk;
    uint k_end = valid_qi ? metal::min(T_len, k_start + chunk) : 0;
    if (valid_qi && (!HAS_TW || sq != 0)) {
        k_end = metal::min(k_end, qi + 1);
    }

    // Load Q[r, hq, d] into registers (ELEMS floats per lane).
    float q_reg[ELEMS];
    ulong q_base = (ulong(r) * H + hq) * D;
    for (uint e = 0; e < ELEMS; ++e) {
        q_reg[e] = float(q[q_base + lane * ELEMS + e]);
    }

    float m_s = -INFINITY;
    float l_s = 0.0f;
    float o_s[ELEMS];
    for (uint e = 0; e < ELEMS; ++e) o_s[e] = 0.0f;

    // Each of the 4 simdgroups strides keys by 4.
    for (uint kj = k_start + sg; kj < k_end; kj += 4) {
        int gk = grp[kj];
        if (gq < 0 || gk != gq) continue;
        int sk = seg[kj];
        if (!(HAS_TW && sq == 0 && sk == 0)) {
            if (kj > qi || (sk != 0 && sk != sq)) continue;
        }
        ulong kv_base = (ulong(kj) * HKV + hkv) * D + lane * ELEMS;
        float dot = 0.0f;
        for (uint e = 0; e < ELEMS; ++e) {
            dot += q_reg[e] * float(k[kv_base + e]);
        }
        dot = simd_sum(dot) * scale;
        // A score that overflows to -inf gets zero weight, as in MLX's attention (the online softmax below
        // would compute exp(-inf - -inf) = NaN while no finite key came before it). Finite scores: unchanged.
        if (dot == -INFINITY) continue;

        float m_new = metal::max(m_s, dot);
        float alpha = (m_s > -INFINITY) ? metal::exp(m_s - m_new) : 0.0f;
        float p = metal::exp(dot - m_new);
        for (uint e = 0; e < ELEMS; ++e) {
            o_s[e] = o_s[e] * alpha + p * float(v[kv_base + e]);
        }
        l_s = l_s * alpha + p;
        m_s = m_new;
    }

    // Merge the 4 simdgroups in threadgroup memory.
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * D];
    if (lane == 0) {
        tg_m[sg] = m_s;
        tg_l[sg] = l_s;
    }
    for (uint e = 0; e < ELEMS; ++e) {
        tg_o[sg * D + lane * ELEMS + e] = o_s[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m_all = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
        float l_all = 0.0f;
        float acc[ELEMS];
        for (uint e = 0; e < ELEMS; ++e) acc[e] = 0.0f;
        if (m_all > -INFINITY) {
            for (uint s = 0; s < 4; ++s) {
                if (tg_m[s] > -INFINITY) {
                    float w = metal::exp(tg_m[s] - m_all);
                    l_all += tg_l[s] * w;
                    for (uint e = 0; e < ELEMS; ++e) {
                        acc[e] += tg_o[s * D + lane * ELEMS + e] * w;
                    }
                }
            }
        }
        ulong out_idx = (ulong(r) * H + hq) * n_splits + split_id;
        if (lane == 0) {
            m_part[out_idx] = (l_all > 0.0f) ? m_all : -INFINITY;
            l_part[out_idx] = l_all;
        }
        float scale_o = (n_splits == 1) ? ((l_all > 0.0f) ? (1.0f / l_all) : 0.0f) : 1.0f;
        ulong o_base = out_idx * D + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) {
            o_part[o_base + e] = acc[e] * scale_o;
        }
    }
"""

_READOUT_REDUCE_SRC = r"""
    uint d = thread_position_in_grid.x;
    uint r = thread_position_in_grid.y;
    uint hq = thread_position_in_grid.z;
    if (d >= D) return;

    uint n_splits = uint(m_part_shape[2]);
    ulong base = (ulong(r) * H + hq) * n_splits;
    float m_global = -INFINITY;
    for (uint s = 0; s < n_splits; ++s) {
        m_global = metal::max(m_global, m_part[base + s]);
    }
    float denom = 0.0f;
    float acc = 0.0f;
    if (m_global > -INFINITY) {
        for (uint s = 0; s < n_splits; ++s) {
            float ms = m_part[base + s];
            if (ms > -INFINITY) {
                float w = metal::exp(ms - m_global);
                denom += l_part[base + s] * w;
                acc += o_part[(base + s) * D + d] * w;
            }
        }
    }
    out[(ulong(r) * H + hq) * D + d] = T((denom > 0.0f) ? (acc / denom) : 0.0f);
"""


@lru_cache(maxsize=4)
def _readout_splitk_kernel():
    return mx.fast.metal_kernel(
        name="basal_readout_splitk",
        input_names=["q", "k", "v", "ro_idx", "grp", "seg", "o_part_shape_in", "scale_arr"],
        output_names=["o_part", "m_part", "l_part"],
        source=_READOUT_SPLITK_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=4)
def _readout_reduce_kernel():
    return mx.fast.metal_kernel(
        name="basal_readout_reduce",
        input_names=["o_part", "m_part", "l_part"],
        output_names=["out"],
        source=_READOUT_REDUCE_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=16)
def _int_scalar(n: int):
    return mx.array([n], dtype=mx.int32)


def readout_attn(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    ro_idx: mx.array,
    grp: mx.array,
    seg: mx.array,
    scale: float,
    two_way: bool = False,
) -> mx.array:
    """Split-KV FP32-accumulated readout attention: `q[R, H, D]` over `k,v[T, Hkv, D]` -> `[R, H, D]`."""
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError(f"readout_attn: expected 3D q/k/v, got q={tuple(q.shape)}, k={tuple(k.shape)}")
    R, H, D = q.shape
    Hkv = _check("readout_attn", q, k, v)
    T = k.shape[0]
    if ro_idx.ndim != 1 or ro_idx.shape[0] != R:
        raise ValueError(f"readout_attn: ro_idx shape {tuple(ro_idx.shape)} does not match R={R}")
    if grp.ndim != 1 or grp.shape[0] < T:
        raise ValueError(f"readout_attn: grp shape {tuple(grp.shape)} too small for T={T}")
    if seg.ndim != 1 or seg.shape[0] < T:
        raise ValueError(f"readout_attn: seg shape {tuple(seg.shape)} too small for T={T}")
    if R == 0 or T == 0:
        return mx.zeros((R, H, D), dtype=q.dtype)
    # Choose splits so total threadgroups saturate Apple GPU cores without wasting reduction work.
    if T >= 1024:
        n_splits = 16
    elif T >= 256:
        n_splits = 8
    elif T >= 64:
        n_splits = 4
    else:
        n_splits = 1

    o_part, m_part, l_part = _readout_splitk_kernel()(
        inputs=[q, k, v, ro_idx.astype(mx.int32), grp.astype(mx.int32), seg.astype(mx.int32),
                _int_scalar(n_splits), _scale_scalar(scale)],
        template=[("H", H), ("HKV", Hkv), ("D", D), ("HAS_TW", int(two_way))],
        grid=(128 * n_splits, R, H),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, H, n_splits, D), (R, H, n_splits), (R, H, n_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    if n_splits == 1:
        return o_part[:, :, 0, :].astype(q.dtype)

    tg_x = min(D, 128)
    (out,) = _readout_reduce_kernel()(
        inputs=[o_part, m_part, l_part],
        template=[("T", q.dtype), ("H", H), ("D", D)],
        grid=(D, R, H),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(R, H, D)],
        output_dtypes=[q.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 3. Ultra-fast Single-Group Suffix-Tree Attention (`suffix_soam_attn`)
#    Pairs with Apple Steel FlashAttention on prefix [0..P) for hybrid Single-Pass Flat SOAM:
#    8 simdgroups (256 threads) = 8 suffix queries sharing K/V loads in threadgroup memory
#    over the unmasked prefix [0..P), then each simdgroup attends directly to its own short
#    suffix branch [b_start..qi] with ZERO sibling-branch work and ZERO dense [T, T] mask!
# ---------------------------------------------------------------------------

_SUFFIX_SOAM_SRC = r"""
    constexpr uint NSG = 8;        // 8 simdgroups = 256 threads -> 8 suffix queries share K/V
    constexpr uint BK = 16;        // 16 keys per shared tile (BK * D * 2 * 2 = 8 KB for D=128)
    constexpr uint ELEMS = D / 32; // 4 for D=128, 2 for D=64

    uint qb = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup; // 0..7
    uint lane = thread_index_in_simdgroup;    // 0..31

    uint S_len = uint(q_sfx_shape[0]);
    uint P_len = uint(p_len_arr[0]);
    uint hkv = hq / (H / HKV);
    float scale = scale_arr[0];

    uint s_idx = qb * NSG + sg;
    bool valid_q = (s_idx < S_len);

    // Load Q[s_idx, hq, d] into registers (only ELEMS floats per lane!).
    float q_reg[ELEMS];
    if (valid_q) {
        ulong q_base = (ulong(s_idx) * H + hq) * D + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) {
            q_reg[e] = float(q_sfx[q_base + e]);
        }
    } else {
        for (uint e = 0; e < ELEMS; ++e) q_reg[e] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_reg[ELEMS];
    for (uint e = 0; e < ELEMS; ++e) o_reg[e] = 0.0f;

    threadgroup T K_smem[BK * D];
    threadgroup T V_smem[BK * D];

    // Phase 1: Attend to ALL shared prefix tokens [0 .. P_len) — 100% unmasked, 8x K/V reuse!
    for (uint k_base = 0; k_base < P_len; k_base += BK) {
        uint k_lim = metal::min(BK, P_len - k_base);
        for (uint idx = tid; idx < BK * D; idx += 256) {
            uint r = idx / D;
            uint d = idx - r * D;
            if (r < k_lim) {
                ulong kv_off = (ulong(k_base + r) * HKV + hkv) * D + d;
                K_smem[idx] = k_all[kv_off];
                V_smem[idx] = v_all[kv_off];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint j = 0; j < k_lim; ++j) {
                uint sm_off = j * D + lane * ELEMS;
                float dot = 0.0f;
                for (uint e = 0; e < ELEMS; ++e) {
                    dot += q_reg[e] * float(K_smem[sm_off + e]);
                }
                dot = simd_sum(dot) * scale;
                if (dot == -INFINITY) continue;
                float m_new = metal::max(m_i, dot);
                float alpha = (m_i > -INFINITY) ? metal::exp(m_i - m_new) : 0.0f;
                float p = metal::exp(dot - m_new);
                for (uint e = 0; e < ELEMS; ++e) {
                    o_reg[e] = o_reg[e] * alpha + p * float(V_smem[sm_off + e]);
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Attend to OWN suffix branch tokens [b_start .. P_len + s_idx] — zero barriers, zero sibling reads!
    if (valid_q) {
        uint qi = P_len + s_idx;
        int b_raw = sfx_bstart[s_idx];
        uint b_start = uint(metal::max(b_raw, int(P_len)));
        for (uint kj = b_start; kj <= qi; ++kj) {
            ulong kv_off = (ulong(kj) * HKV + hkv) * D + lane * ELEMS;
            float dot = 0.0f;
            for (uint e = 0; e < ELEMS; ++e) {
                dot += q_reg[e] * float(k_all[kv_off + e]);
            }
            dot = simd_sum(dot) * scale;
            if (dot == -INFINITY) continue;
            float m_new = metal::max(m_i, dot);
            float alpha = (m_i > -INFINITY) ? metal::exp(m_i - m_new) : 0.0f;
            float p = metal::exp(dot - m_new);
            for (uint e = 0; e < ELEMS; ++e) {
                o_reg[e] = o_reg[e] * alpha + p * float(v_all[kv_off + e]);
            }
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        ulong out_base = (ulong(s_idx) * H + hq) * D + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) {
            out[out_base + e] = T(o_reg[e] * inv_l);
        }
    }
"""


@lru_cache(maxsize=4)
def _suffix_soam_kernel():
    return mx.fast.metal_kernel(
        name="basal_suffix_soam_attn",
        input_names=["q_sfx", "k_all", "v_all", "sfx_bstart", "p_len_arr", "scale_arr"],
        output_names=["out"],
        source=_SUFFIX_SOAM_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def suffix_soam_attn(
    q_sfx: mx.array,
    k_all: mx.array,
    v_all: mx.array,
    sfx_bstart: mx.array,
    p_len: int,
    scale: float,
) -> mx.array:
    """Single-group suffix attention over unmasked prefix `[0..p_len)` + own branch `[bstart..qi]` in NHD."""
    if q_sfx.ndim != 3 or k_all.ndim != 3:
        raise ValueError(f"suffix_soam_attn: expected 3D tensors, got q_sfx={tuple(q_sfx.shape)}, k_all={tuple(k_all.shape)}")
    S, H, D = q_sfx.shape
    Hkv = _check("suffix_soam_attn", q_sfx, k_all, v_all)
    p_len = int(p_len)
    if p_len < 0:
        raise ValueError(f"suffix_soam_attn: negative p_len={p_len}")
    if k_all.shape[0] < p_len + S:
        raise ValueError(f"suffix_soam_attn: k_all length {k_all.shape[0]} < p_len + S ({p_len + S})")
    if sfx_bstart.ndim != 1 or sfx_bstart.shape[0] < S:
        raise ValueError(f"suffix_soam_attn: sfx_bstart shape {tuple(sfx_bstart.shape)} too small for S={S}")
    if S == 0:
        return mx.zeros((0, H, D), dtype=q_sfx.dtype)
    n_qblk = (S + 7) // 8
    (out,) = _suffix_soam_kernel()(
        inputs=[q_sfx, k_all, v_all, sfx_bstart.astype(mx.int32), _int_scalar(p_len), _scale_scalar(scale)],
        template=[("T", q_sfx.dtype), ("H", H), ("HKV", Hkv), ("D", D)],
        grid=(256 * n_qblk, H, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S, H, D)],
        output_dtypes=[q_sfx.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 4. Zero-Copy Shared-Prefix Past-KV Attention (`past_kv_attn` & `past_kv_readout_attn`)
#    Reads shared `past_k, past_v` [1, Hkv, P, D] directly across ALL B suffix rows and GQA heads
#    with ZERO `mx.repeat` and ZERO `mx.concatenate`, plus causal local `cur_k, cur_v` [B, S, Hkv, D]!
#    Also runs in exact FP32 accumulation (avoiding the bf16 precision loss of MLX's unfused attention on a few
#    queries with GQA-6/8).
# ---------------------------------------------------------------------------

_PAST_KV_ATTN_SRC = r"""
    // Flatten all (b, s) queries across B suffix rows: Q_total = B * S_len.
    // 8 simdgroups (256 threads) = 8 queries sharing the exact same past_k/past_v[hkv] tiles in threadgroup mem!
    constexpr uint NSG = 8;
    constexpr uint BK = 16;
    constexpr uint ELEMS = D / 32;

    uint qb = threadgroup_position_in_grid.x;
    uint hq = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;

    uint B_sz = uint(q_cur_shape[0]);
    uint S_len = uint(q_cur_shape[1]);
    uint P_len = uint(past_k_shape[2]); // past_k is BHD [1, Hkv, P, D]
    uint hkv = hq / (H / HKV);
    float scale = scale_arr[0];

    uint flat_q = qb * NSG + sg;
    bool valid_q = (flat_q < B_sz * S_len);
    uint b_idx = valid_q ? (flat_q / S_len) : 0;
    uint s_idx = valid_q ? (flat_q - b_idx * S_len) : 0;

    float q_reg[ELEMS];
    if (valid_q) {
        ulong q_base = ((ulong(b_idx) * S_len + s_idx) * H + hq) * D + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) q_reg[e] = float(q_cur[q_base + e]);
    } else {
        for (uint e = 0; e < ELEMS; ++e) q_reg[e] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o_reg[ELEMS];
    for (uint e = 0; e < ELEMS; ++e) o_reg[e] = 0.0f;

    threadgroup T K_smem[BK * D];
    threadgroup T V_smem[BK * D];

    ulong pk_head_base = ulong(hkv) * P_len * D;
    // Phase 1: Shared past_k / past_v [0 .. P_len) — ZERO copy across B rows!
    for (uint k_base = 0; k_base < P_len; k_base += BK) {
        uint k_lim = metal::min(BK, P_len - k_base);
        for (uint idx = tid; idx < BK * D; idx += 256) {
            uint r = idx / D;
            uint d = idx - r * D;
            if (r < k_lim) {
                ulong off = pk_head_base + ulong(k_base + r) * D + d;
                K_smem[idx] = past_k[off];
                V_smem[idx] = past_v[off];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint j = 0; j < k_lim; ++j) {
                uint sm_off = j * D + lane * ELEMS;
                float dot = 0.0f;
                for (uint e = 0; e < ELEMS; ++e) dot += q_reg[e] * float(K_smem[sm_off + e]);
                dot = simd_sum(dot) * scale;
                if (dot == -INFINITY) continue;
                float m_new = metal::max(m_i, dot);
                float alpha = (m_i > -INFINITY) ? metal::exp(m_i - m_new) : 0.0f;
                float p = metal::exp(dot - m_new);
                for (uint e = 0; e < ELEMS; ++e) o_reg[e] = o_reg[e] * alpha + p * float(V_smem[sm_off + e]);
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Causal local cur_k / cur_v [b_idx, 0 .. s_idx] in NHD [B, S, Hkv, D].
    if (valid_q) {
        for (uint kj = 0; kj <= s_idx; ++kj) {
            ulong kv_off = ((ulong(b_idx) * S_len + kj) * HKV + hkv) * D + lane * ELEMS;
            float dot = 0.0f;
            for (uint e = 0; e < ELEMS; ++e) dot += q_reg[e] * float(k_cur[kv_off + e]);
            dot = simd_sum(dot) * scale;
            if (dot == -INFINITY) continue;
            float m_new = metal::max(m_i, dot);
            float alpha = (m_i > -INFINITY) ? metal::exp(m_i - m_new) : 0.0f;
            float p = metal::exp(dot - m_new);
            for (uint e = 0; e < ELEMS; ++e) o_reg[e] = o_reg[e] * alpha + p * float(v_cur[kv_off + e]);
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        ulong out_base = ((ulong(b_idx) * S_len + s_idx) * H + hq) * D + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) out[out_base + e] = T(o_reg[e] * inv_l);
    }
"""

_PAST_KV_READOUT_SPLITK_SRC = r"""
    // Split-KV FP32 readout attention over shared past_k/v [1, Hkv, P, D] + local cur_k/v [B, S, Hkv, D]
    // for R=B readout queries q_ro [B, H, D] at row positions ro_pos [B] (0 <= ro_pos[b] < S).
    constexpr uint ELEMS = D / 32;
    uint split_id = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint hq = threadgroup_position_in_grid.z;
    uint sg = simdgroup_index_in_threadgroup; // 0..3
    uint lane = thread_index_in_simdgroup;    // 0..31

    uint P_len = uint(past_k_shape[2]);
    uint S_len = uint(k_cur_shape[1]);
    uint n_splits = uint(n_splits_arr[0]);
    uint hkv = hq / (H / HKV);
    float scale = scale_arr[0];

    int ro_raw = ro_pos[b];
    bool valid_ro = (ro_raw >= 0 && uint(ro_raw) < S_len);
    uint total_k = valid_ro ? (P_len + uint(ro_raw) + 1) : 0;

    uint chunk = (total_k + n_splits - 1) / n_splits;
    uint k_start = split_id * chunk;
    uint k_end = metal::min(total_k, k_start + chunk);

    float q_reg[ELEMS];
    ulong q_base = (ulong(b) * H + hq) * D + lane * ELEMS;
    for (uint e = 0; e < ELEMS; ++e) q_reg[e] = float(q_ro[q_base + e]);

    float m_s = -INFINITY;
    float l_s = 0.0f;
    float o_s[ELEMS];
    for (uint e = 0; e < ELEMS; ++e) o_s[e] = 0.0f;

    ulong pk_head_base = ulong(hkv) * P_len * D + lane * ELEMS;
    for (uint kj = k_start + sg; kj < k_end; kj += 4) {
        float dot = 0.0f;
        if (kj < P_len) {
            ulong off = pk_head_base + ulong(kj) * D;
            for (uint e = 0; e < ELEMS; ++e) dot += q_reg[e] * float(past_k[off + e]);
            dot = simd_sum(dot) * scale;
            if (dot == -INFINITY) continue;
            float m_new = metal::max(m_s, dot);
            float alpha = (m_s > -INFINITY) ? metal::exp(m_s - m_new) : 0.0f;
            float p = metal::exp(dot - m_new);
            for (uint e = 0; e < ELEMS; ++e) o_s[e] = o_s[e] * alpha + p * float(past_v[off + e]);
            l_s = l_s * alpha + p;
            m_s = m_new;
        } else {
            uint sj = kj - P_len;
            ulong off = ((ulong(b) * S_len + sj) * HKV + hkv) * D + lane * ELEMS;
            for (uint e = 0; e < ELEMS; ++e) dot += q_reg[e] * float(k_cur[off + e]);
            dot = simd_sum(dot) * scale;
            if (dot == -INFINITY) continue;
            float m_new = metal::max(m_s, dot);
            float alpha = (m_s > -INFINITY) ? metal::exp(m_s - m_new) : 0.0f;
            float p = metal::exp(dot - m_new);
            for (uint e = 0; e < ELEMS; ++e) o_s[e] = o_s[e] * alpha + p * float(v_cur[off + e]);
            l_s = l_s * alpha + p;
            m_s = m_new;
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * D];
    if (lane == 0) {
        tg_m[sg] = m_s;
        tg_l[sg] = l_s;
    }
    for (uint e = 0; e < ELEMS; ++e) tg_o[sg * D + lane * ELEMS + e] = o_s[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m_all = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
        float l_all = 0.0f;
        float acc[ELEMS];
        for (uint e = 0; e < ELEMS; ++e) acc[e] = 0.0f;
        if (m_all > -INFINITY) {
            for (uint s = 0; s < 4; ++s) {
                if (tg_m[s] > -INFINITY) {
                    float w = metal::exp(tg_m[s] - m_all);
                    l_all += tg_l[s] * w;
                    for (uint e = 0; e < ELEMS; ++e) acc[e] += tg_o[s * D + lane * ELEMS + e] * w;
                }
            }
        }
        ulong out_idx = (ulong(b) * H + hq) * n_splits + split_id;
        if (lane == 0) {
            m_part[out_idx] = (l_all > 0.0f) ? m_all : -INFINITY;
            l_part[out_idx] = l_all;
        }
        float scale_o = (n_splits == 1) ? ((l_all > 0.0f) ? (1.0f / l_all) : 0.0f) : 1.0f;
        ulong o_base = out_idx * D + lane * ELEMS;
        for (uint e = 0; e < ELEMS; ++e) o_part[o_base + e] = acc[e] * scale_o;
    }
"""


@lru_cache(maxsize=4)
def _past_kv_attn_kernel():
    return mx.fast.metal_kernel(
        name="basal_past_kv_attn",
        input_names=["q_cur", "k_cur", "v_cur", "past_k", "past_v", "scale_arr"],
        output_names=["out"],
        source=_PAST_KV_ATTN_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=4)
def _past_kv_readout_splitk_kernel():
    return mx.fast.metal_kernel(
        name="basal_past_kv_readout_splitk",
        input_names=["q_ro", "k_cur", "v_cur", "past_k", "past_v", "ro_pos", "n_splits_arr", "scale_arr"],
        output_names=["o_part", "m_part", "l_part"],
        source=_PAST_KV_READOUT_SPLITK_SRC,
        ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def past_kv_attn(
    q_cur: mx.array,
    k_cur: mx.array,
    v_cur: mx.array,
    past_k: mx.array,
    past_v: mx.array,
    scale: float,
) -> mx.array:
    """Zero-copy shared-prefix attention: `q_cur[B,S,H,D]`, `k/v_cur[B,S,Hkv,D]`, `past_k/v[1,Hkv,P,D]` -> `[B,S,H,D]`."""
    if q_cur.ndim != 4 or k_cur.ndim != 4:
        raise ValueError(f"past_kv_attn: expected 4D q_cur/k_cur, got q={tuple(q_cur.shape)}, k={tuple(k_cur.shape)}")
    B, S, H, D = q_cur.shape
    Hkv = _check("past_kv_attn", q_cur, k_cur, v_cur, (past_k, past_v), rows=True)
    if B == 0 or S == 0:
        return mx.zeros((B, S, H, D), dtype=q_cur.dtype)
    n_qblk = (B * S + 7) // 8
    (out,) = _past_kv_attn_kernel()(
        inputs=[q_cur, k_cur, v_cur, past_k, past_v, _scale_scalar(scale)],
        template=[("T", q_cur.dtype), ("H", H), ("HKV", Hkv), ("D", D)],
        grid=(256 * n_qblk, H, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, S, H, D)],
        output_dtypes=[q_cur.dtype],
    )
    return out


def past_kv_readout_attn(
    q_ro: mx.array,
    k_cur: mx.array,
    v_cur: mx.array,
    past_k: mx.array,
    past_v: mx.array,
    ro_pos: mx.array,
    scale: float,
) -> mx.array:
    """Zero-copy Split-KV FP32 readout attention: `q_ro[B,H,D]` over `past_k/v[1,Hkv,P,D]` + `k/v_cur[B,S,Hkv,D]`."""
    if q_ro.ndim != 3 or k_cur.ndim != 4:
        raise ValueError(f"past_kv_readout_attn: expected 3D q_ro and 4D k_cur, got q={tuple(q_ro.shape)}, k={tuple(k_cur.shape)}")
    B, H, D = q_ro.shape
    Hkv = _check("past_kv_readout_attn", q_ro, k_cur, v_cur, (past_k, past_v))
    if k_cur.shape[0] != B:
        raise ValueError(f"past_kv_readout_attn: k_cur batch {k_cur.shape[0]} does not match q_ro batch {B}")
    if ro_pos.ndim != 1 or ro_pos.shape[0] != B:
        raise ValueError(f"past_kv_readout_attn: ro_pos shape {tuple(ro_pos.shape)} does not match batch {B}")
    P = past_k.shape[2]
    total_k = P + k_cur.shape[1]
    if B == 0 or total_k == 0:
        return mx.zeros((B, H, D), dtype=q_ro.dtype)
    if total_k >= 1024:
        n_splits = 16
    elif total_k >= 256:
        n_splits = 8
    elif total_k >= 64:
        n_splits = 4
    else:
        n_splits = 1

    o_part, m_part, l_part = _past_kv_readout_splitk_kernel()(
        inputs=[q_ro, k_cur, v_cur, past_k, past_v, ro_pos.astype(mx.int32),
                _int_scalar(n_splits), _scale_scalar(scale)],
        template=[("H", H), ("HKV", Hkv), ("D", D)],
        grid=(128 * n_splits, B, H),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, H, n_splits, D), (B, H, n_splits), (B, H, n_splits)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    if n_splits == 1:
        return o_part[:, :, 0, :].astype(q_ro.dtype)
    tg_x = min(D, 128)
    (out,) = _readout_reduce_kernel()(
        inputs=[o_part, m_part, l_part],
        template=[("T", q_ro.dtype), ("H", H), ("D", D)],
        grid=(D, B, H),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(B, H, D)],
        output_dtypes=[q_ro.dtype],
    )
    return out

