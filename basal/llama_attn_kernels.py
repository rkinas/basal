"""Self-contained pure-Triton attention kernels for Llama / Bielik 3.0 (basal/llama_attn.py), kept apart from the other
attention kernels.

Supports every Llama / Bielik full-attention row kind in one CUDA-graph-capturable kernel:
- Plain causal rows (single prompts, Pass-1 roots)
- Compact varlen rows (HAS_ST: prompt start index per token)
- Pass-2 prefix-trie rows over cached root KV (TREE: SB block id, ANC ancestor matrix, NR root keys)
- Single-pass Flat SOAM rows (FLAT: PR prefix end, SE subtree end)
- Native two-way, prefix-bidirectional, and dual reading (HAS_TW: TW [B] for plain, TW [Lk] for flat)
- Last-layer GQA-grouped readout rows (HAS_QI, HP = largest pow2 divisor of GQA group)
- Pure-Triton Split-KV readout attention (readout_splitk_kernel + readout_splitk_reduce) for long contexts with R << Lk
"""
try:
    import triton
    import triton.language as tl
except ImportError as _e:  # CUDA/ROCm only; imported lazily inside llama_attn._build()
    raise ImportError("triton is required for basal.llama_attn_kernels") from _e


@triton.jit
def _mm(a, b, IEEE: tl.constexpr):
    if IEEE:
        return tl.dot(a, b, input_precision="ieee")
    return tl.dot(a, b)


@triton.jit
def _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys, kin, vis, offs_d, qk_scale,
          MASKED: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
          IEEE: tl.constexpr):
    if MASKED:
        k = tl.load(kb + keys[None, :] * sk_l + offs_d[:, None], mask=kin[None, :], other=0.0)
    else:
        k = tl.load(kb + keys[None, :] * sk_l + offs_d[:, None])
    s = _mm(q, k, IEEE) * qk_scale
    if MASKED:
        s = tl.where(vis, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.math.exp2(s - m_use[:, None])
    alpha = tl.math.exp2(m_i - m_use)
    l_i = l_i * alpha + tl.sum(p, 1)
    if MASKED:
        v = tl.load(vb + keys[:, None] * sv_l + offs_d[None, :], mask=kin[:, None], other=0.0)
    else:
        v = tl.load(vb + keys[:, None] * sv_l + offs_d[None, :])
    acc = acc * alpha[:, None] + _mm(p.to(v.dtype), v, IEEE)
    return acc, m_new, l_i


@triton.jit(do_not_specialize=["Mq", "NR"])
def llama_attn_kernel(Q, K, V, O, QI, PR, ST, SB, ANC, SE, TW,
                      sq_b16, sq_h16, sq_l16, sk_b16, sk_h16, sk_l16, sv_b16, sv_h16, sv_l16,
                      so_b16, so_l16, so_h16, s_qi, s_sb, s_anc_b, s_anc_r,
                      Mq, NR,
                      H: tl.constexpr, GROUP: tl.constexpr, HP: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
                      HAS_QI: tl.constexpr, HAS_PR: tl.constexpr, HAS_ST: tl.constexpr,
                      TREE: tl.constexpr, FLAT: tl.constexpr, HAS_TW: tl.constexpr,
                      IEEE: tl.constexpr, QK_SCALE: tl.constexpr):
    qk_scale = QK_SCALE
    # (the strides / 16 arrive as int32 below 2^31: each offset is an int64 index times stride16, then times 16, so a
    # stride past 2^31 elements never wraps in int32; the factor 16 keeps the offsets' known alignment)
    sk_l, sv_l = sk_l16 * 16, sv_l16 * 16
    MQT: tl.constexpr = BLOCK_M // HP
    HG: tl.constexpr = H // HP
    pid_t = tl.num_programs(0) - 1 - tl.program_id(0)  # longest causal rows first
    bh = tl.program_id(1)
    b = (bh // HG).to(tl.int64)
    hg = bh % HG
    hk = (hg * HP) // GROUP
    m = tl.arange(0, BLOCK_M)
    h = hg * HP + m // MQT
    i = pid_t * MQT + m % MQT
    qv = i < Mq
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(Q + b * sq_b16 * 16 + h[:, None].to(tl.int64) * sq_h16 * 16 + i[:, None].to(tl.int64) * sq_l16 * 16
                + offs_d[None, :],
                mask=qv[:, None], other=0.0)
    qi = tl.load(QI + b * s_qi + i, mask=qv, other=0) if HAS_QI else i
    # Root / prefix key interval [lo, hi)
    if TREE:  # Pass 2: every branch token comes after the root and sees all pr[b] root keys
        if HAS_PR:
            hi = tl.minimum(tl.full([BLOCK_M], tl.load(PR + b), tl.int64), NR)
        else:
            hi = tl.full([BLOCK_M], NR, tl.int64)
    elif FLAT and not HAS_PR:
        hi = tl.minimum(tl.load(TW + qi, mask=qv, other=0), NR) if HAS_TW else tl.zeros_like(qi)
    else:
        hi = tl.minimum(qi + 1, NR)
        if HAS_TW:
            if FLAT:
                hi = tl.maximum(hi, tl.minimum(tl.load(TW + qi, mask=qv, other=0), NR))
            else:
                hi = tl.minimum(tl.maximum(qi + 1, tl.load(TW + b)), NR)
        if HAS_PR:
            if FLAT:
                hi = tl.minimum(hi, tl.load(PR + qi, mask=qv, other=0))
            else:
                hi = tl.minimum(hi, tl.load(PR + b))
    lo = tl.load(ST + qi, mask=qv, other=0) if HAS_ST else tl.zeros_like(qi)
    big = 2147483647
    empty = hi <= lo
    ulo = tl.min(tl.where(qv & ~empty, lo, big), 0)
    uhi = tl.max(tl.where(qv & ~empty, hi, 0), 0)
    has = ulo < uhi
    ulo = tl.where(has, ulo, 0)
    uhi = tl.where(has, uhi, 0)
    ilo = tl.max(tl.where(qv, lo, -big), 0)
    ihi = tl.min(tl.where(qv, hi, big), 0)
    a0 = ulo + (tl.maximum(ilo - ulo, 0) + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    a1 = a0 + tl.maximum(ihi - a0, 0) // BLOCK_N * BLOCK_N
    ok = has & (tl.max((qv & empty).to(tl.int32), 0) == 0) & (a1 > a0)
    a0 = tl.where(ok, a0, uhi)
    a1 = tl.where(ok, a1, uhi)
    kb = K + b * sk_b16 * 16 + hk.to(tl.int64) * sk_h16 * 16
    vb = V + b * sv_b16 * 16 + hk.to(tl.int64) * sv_h16 * 16
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for s0 in tl.range(ulo, a0, BLOCK_N):
        keys = s0 + offs_n
        vis = (keys[None, :] >= lo[:, None]) & (keys[None, :] < hi[:, None])
        acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys.to(tl.int64), keys < uhi, vis,
                              offs_d, qk_scale, True, D, BLOCK_M, BLOCK_N, IEEE)
    for s0 in tl.range(a0, a1, BLOCK_N):
        keys = s0 + offs_n
        acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys.to(tl.int64), keys < uhi, keys,
                              offs_d, qk_scale, False, D, BLOCK_M, BLOCK_N, IEEE)
    for s0 in tl.range(a1, uhi, BLOCK_N):
        keys = s0 + offs_n
        vis = (keys[None, :] >= lo[:, None]) & (keys[None, :] < hi[:, None])
        acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys.to(tl.int64), keys < uhi, vis,
                              offs_d, qk_scale, True, D, BLOCK_M, BLOCK_N, IEEE)
    if TREE:  # Pass-2 branch keys NR + j: own earlier block + ancestor blocks
        bq = tl.load(SB + b * s_sb + qi, mask=qv, other=0)
        jend = tl.max(tl.where(qv, qi, -1), 0) + 1
        for s0 in tl.range(0, jend, BLOCK_N):
            j = s0 + offs_n
            jin = j < jend
            bj = tl.load(SB + b * s_sb + j, mask=jin, other=0)
            an = tl.load(ANC + b * s_anc_b + bq[:, None].to(tl.int64) * s_anc_r + bj[None, :],
                         mask=qv[:, None] & jin[None, :], other=0)
            vis = (((an != 0) & (j[None, :] <= qi[:, None])) | (j[None, :] == qi[:, None])) & jin[None, :]
            acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, (NR + j).to(tl.int64), jin, vis,
                                  offs_d, qk_scale, True, D, BLOCK_M, BLOCK_N, IEEE)
    if FLAT:  # Flat SOAM branch keys past root prefix hi up to qi, filtered by subtree-end SE
        blo = tl.maximum(hi, lo)
        bhi = tl.minimum(qi + 1, NR)
        br = qv & (blo < bhi)
        f0 = tl.min(tl.where(br, blo, big), 0)
        f1 = tl.max(tl.where(br, bhi, 0), 0)
        for s0 in tl.range(f0, f1, BLOCK_N):
            keys = s0 + offs_n
            kin = keys < f1
            se = tl.load(SE + keys, mask=kin, other=0)
            vis = (keys[None, :] >= blo[:, None]) & (keys[None, :] < bhi[:, None]) & (qi[:, None] < se[None, :]) & kin[None, :]
            acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys.to(tl.int64), kin, vis,
                                  offs_d, qk_scale, True, D, BLOCK_M, BLOCK_N, IEEE)
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(O + b * so_b16 * 16 + i[:, None].to(tl.int64) * so_l16 * 16 + h[:, None].to(tl.int64) * so_h16 * 16
             + offs_d[None, :],
             out.to(O.dtype.element_ty), mask=qv[:, None])


@triton.jit(do_not_specialize=["Mq", "NR"])
def readout_splitk_kernel(Q, K, V, OP, MP, LP, QI, PR, ST, SE, TW,
                          sq_b16, sq_h16, sq_l16, sk_b16, sk_h16, sk_l16, sv_b16, sv_h16, sv_l16,
                          s_qi, Mq, NR,
                          H: tl.constexpr, GROUP: tl.constexpr, HP: tl.constexpr, BLOCK_M: tl.constexpr,
                          BLOCK_N: tl.constexpr, D: tl.constexpr, NSPLITS: tl.constexpr,
                          HAS_QI: tl.constexpr, HAS_PR: tl.constexpr, HAS_ST: tl.constexpr,
                          FLAT: tl.constexpr, HAS_TW: tl.constexpr, IEEE: tl.constexpr, QK_SCALE: tl.constexpr):
    qk_scale = QK_SCALE
    sk_l, sv_l = sk_l16 * 16, sv_l16 * 16  # (the other strides as in llama_attn_kernel)
    MQT: tl.constexpr = BLOCK_M // HP
    HG: tl.constexpr = H // HP
    pid_t = tl.program_id(0)
    bh = tl.program_id(1)
    sp = tl.program_id(2)
    b = (bh // HG).to(tl.int64)
    hg = bh % HG
    hk = (hg * HP) // GROUP
    m = tl.arange(0, BLOCK_M)
    h = hg * HP + m // MQT
    i = pid_t * MQT + m % MQT
    qv = i < Mq
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(Q + b * sq_b16 * 16 + h[:, None].to(tl.int64) * sq_h16 * 16 + i[:, None].to(tl.int64) * sq_l16 * 16
                + offs_d[None, :],
                mask=qv[:, None], other=0.0)
    qi = tl.load(QI + b * s_qi + i, mask=qv, other=0) if HAS_QI else i
    if FLAT and not HAS_PR:
        hi = tl.minimum(tl.load(TW + qi, mask=qv, other=0), NR) if HAS_TW else tl.zeros_like(qi)
    else:
        hi = tl.minimum(qi + 1, NR)
        if HAS_TW:
            if FLAT:
                hi = tl.maximum(hi, tl.minimum(tl.load(TW + qi, mask=qv, other=0), NR))
            else:
                hi = tl.minimum(tl.maximum(qi + 1, tl.load(TW + b)), NR)
        if HAS_PR:
            hi = tl.minimum(hi, tl.load(PR + qi, mask=qv, other=0) if FLAT else tl.load(PR + b))
    lo = tl.load(ST + qi, mask=qv, other=0) if HAS_ST else tl.zeros_like(qi)
    big = 2147483647
    empty = hi <= lo
    ulo = tl.min(tl.where(qv & ~empty, lo, big), 0)
    uhi = tl.max(tl.where(qv & ~empty, hi, 0), 0)
    has = ulo < uhi
    ulo = tl.where(has, ulo, 0)
    uhi = tl.where(has, uhi, 0)
    total_blks = tl.cdiv(uhi - ulo, BLOCK_N)
    per = tl.cdiv(total_blks, NSPLITS)
    k0 = ulo + sp * per * BLOCK_N
    k1 = tl.minimum(ulo + (sp + 1) * per * BLOCK_N, uhi)
    kb = K + b * sk_b16 * 16 + hk.to(tl.int64) * sk_h16 * 16
    vb = V + b * sv_b16 * 16 + hk.to(tl.int64) * sv_h16 * 16
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for s0 in tl.range(k0, k1, BLOCK_N):
        keys = s0 + offs_n
        vis = (keys[None, :] >= lo[:, None]) & (keys[None, :] < hi[:, None]) & (keys[None, :] < k1)
        acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys.to(tl.int64), keys < k1, vis,
                              offs_d, qk_scale, True, D, BLOCK_M, BLOCK_N, IEEE)
    if FLAT:
        if sp == NSPLITS - 1:
            blo = tl.maximum(hi, lo)
            bhi = tl.minimum(qi + 1, NR)
            br = qv & (blo < bhi)
            f0 = tl.min(tl.where(br, blo, big), 0)
            f1 = tl.max(tl.where(br, bhi, 0), 0)
            for s0 in tl.range(f0, f1, BLOCK_N):
                keys = s0 + offs_n
                kin = keys < f1
                se = tl.load(SE + keys, mask=kin, other=0)
                vis = (keys[None, :] >= blo[:, None]) & (keys[None, :] < bhi[:, None]) & (qi[:, None] < se[None, :]) & kin[None, :]
                acc, m_i, l_i = _step(acc, m_i, l_i, q, kb, vb, sk_l, sv_l, keys.to(tl.int64), kin, vis,
                                      offs_d, qk_scale, True, D, BLOCK_M, BLOCK_N, IEEE)
    has_l = l_i > 0
    m_part = tl.where(has_l, m_i, float("-inf"))
    l_part = tl.where(has_l, l_i, 0.0)
    out = tl.where(has_l[:, None], acc / tl.where(has_l, l_i, 1.0)[:, None], 0.0)
    base_l = ((b * Mq + i.to(tl.int64)) * H + h.to(tl.int64)) * NSPLITS + sp
    tl.store(MP + base_l, m_part, mask=qv)
    tl.store(LP + base_l, l_part, mask=qv)
    tl.store(OP + base_l[:, None] * D + offs_d[None, :], out, mask=qv[:, None])


@triton.jit
def readout_splitk_reduce(OP, MP, LP, O, so_b, so_l, so_h, Mq, H: tl.constexpr, D: tl.constexpr, NSPLITS: tl.constexpr):
    idx = tl.program_id(0)
    h = idx % H
    bi = idx // H
    i = bi % Mq
    b = (bi // Mq).to(tl.int64)
    offs_d = tl.arange(0, D)
    offs_s = tl.arange(0, NSPLITS)
    base = ((b * Mq + i) * H + h) * NSPLITS
    ms = tl.load(MP + base + offs_s)
    ls = tl.load(LP + base + offs_s)
    m_max = tl.max(ms, 0)
    m_use = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.where(ms > float("-inf"), ls * tl.math.exp2(ms - m_use), 0.0)
    denom = tl.sum(w, 0)
    w_norm = tl.where(denom > 0.0, w / tl.where(denom > 0.0, denom, 1.0), 0.0)
    acc = tl.zeros([D], tl.float32)
    for sp in tl.static_range(NSPLITS):
        ws = tl.sum(tl.where(offs_s == sp, w_norm, 0.0), 0)
        part = tl.load(OP + (base + sp) * D + offs_d)
        acc += part * ws
    tl.store(O + b * so_b + i * so_l + h * so_h + offs_d, acc.to(O.dtype.element_ty))
