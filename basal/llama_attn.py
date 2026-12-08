"""Self-contained pure-Triton metadata attention for Llama / Bielik 3.0 (basal/llama_graph.py), with no dependency on
another attention module.

Tile tuning targets:
- H100 / H200 (sm_90) and B200 / B300 (sm_100): 227 KB smem -> BM=128, BN=64 (D=128) / BN=128 (D=64), 8 warps, 3 stages
- RTX PRO 6000 / RTX 5090 / GB10 (sm_120 / sm_121): 99 KB smem -> BM=64, BN=64, 4 warps, 2 stages (zero spills)
- A100 (sm_80): 163 KB smem -> BM=64, BN=64, 4 warps, 3 stages
- Non-power-of-2 GQA (Bielik-1.5B: 12 Q / 2 KV = GQA 6): HP="group" resolves to largest pow2 divisor (`group & -group`)
  so MQT = BLOCK_M // HP is exact and every head in a tile shares one KV head.
"""
import threading

import torch

_KERNEL = []
_SPLITK = []
_BUILD = threading.Lock()
_BUILD_ERROR = []

CONFIGS = {
    "small": {  # ~99 KB: sm_120 / sm_121 (RTX PRO 6000 Blackwell, RTX 5090, GB10)
        ("rows", 64): dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, HP=1),
        ("rows", 128): dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, HP=1),
        ("readout", 64): dict(BLOCK_M=16, BLOCK_N=64, num_warps=4, num_stages=2, HP="group"),
        ("readout", 128): dict(BLOCK_M=16, BLOCK_N=64, num_warps=4, num_stages=2, HP="group"),
    },
    "small8": {  # ~99 KB: sm_86 / sm_89 (RTX 3090, RTX 4090, RTX 6000 Ada)
        ("rows", 64): dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, HP=1),
        ("rows", 128): dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, HP=1),
        ("readout", 64): dict(BLOCK_M=16, BLOCK_N=64, num_warps=4, num_stages=2, HP="group"),
        ("readout", 128): dict(BLOCK_M=16, BLOCK_N=64, num_warps=4, num_stages=2, HP="group"),
    },
    "mid": {  # ~163 KB: sm_80 (A100)
        ("rows", 64): dict(BLOCK_M=128, BLOCK_N=64, num_warps=4, num_stages=3, HP=1),
        ("rows", 128): dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=3, HP=1),
        ("readout", 64): dict(BLOCK_M=16, BLOCK_N=64, num_warps=4, num_stages=2, HP="group"),
        ("readout", 128): dict(BLOCK_M=16, BLOCK_N=64, num_warps=4, num_stages=2, HP="group"),
    },
    "big": {  # ~227 KB: sm_90 (H100 / H200) and sm_100 (B200 / B300)
        ("rows", 64): dict(BLOCK_M=128, BLOCK_N=128, num_warps=8, num_stages=3, HP=1),
        ("rows", 128): dict(BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3, HP=1),
        ("readout", 64): dict(BLOCK_M=16, BLOCK_N=128, num_warps=4, num_stages=3, HP="group"),
        ("readout", 128): dict(BLOCK_M=16, BLOCK_N=128, num_warps=4, num_stages=3, HP="group"),
    },
    "fp32": {
        ("rows", 64): dict(BLOCK_M=32, BLOCK_N=32, num_warps=4, num_stages=1, HP=1),
        ("rows", 128): dict(BLOCK_M=32, BLOCK_N=32, num_warps=4, num_stages=1, HP=1),
        ("readout", 64): dict(BLOCK_M=16, BLOCK_N=32, num_warps=4, num_stages=1, HP="group"),
        ("readout", 128): dict(BLOCK_M=16, BLOCK_N=32, num_warps=4, num_stages=1, HP="group"),
    },
}


def gpu_class(smem, major=12):
    if smem >= 200 * 1024:
        return "big"
    if smem >= 140 * 1024:
        return "mid"
    return "small" if major >= 12 else "small8"


def _pow2_divisor(n):
    return n & -n if n > 0 else 1


def config(kind, d, group, smem, fp32=False, major=12):
    d_key = 128 if d > 64 else 64
    cf = dict(CONFIGS["fp32" if fp32 else gpu_class(smem, major)][(kind, d_key)])
    if cf["HP"] == "group":
        cf["HP"] = min(_pow2_divisor(group), cf["BLOCK_M"])
    return cf


def visible(B, Mq, Lk, qi=None, pr=None, start=None, sb=None, anc=None, nr=None, se=None, tw=None, device="cpu"):
    """Boolean [B, Mq, Lk]: key j visible from query i of row b (exact reference for all Llama row kinds)."""
    nr = Lk if nr is None else nr
    i = torch.arange(Mq, device=device)[None].expand(B, Mq) if qi is None else qi
    if se is not None:
        j = torch.arange(Lk, device=device)
        lo = start[i] if start is not None else torch.zeros_like(i)
        bhi = torch.minimum(i + 1, torch.full_like(i, nr))
        se_vals = se[j.clamp(max=se.shape[0] - 1)][None, None]
        if pr is not None:
            hi = bhi
            if tw is not None:
                hi = torch.maximum(hi, torch.minimum(tw[i], torch.full_like(i, nr)))
            hi = torch.minimum(hi, pr[i])
            blo = torch.maximum(hi, lo)
            root = (j >= lo[..., None]) & (j < hi[..., None])
            branch = (j >= blo[..., None]) & (j < bhi[..., None]) & (i[..., None] < se_vals)
            return root | branch
        vis = (j >= lo[..., None]) & (j < bhi[..., None]) & (i[..., None] < se_vals)
        if tw is not None:
            vis = vis | ((j >= lo[..., None]) & (j < torch.minimum(tw[i], torch.full_like(i, nr))[..., None]))
        return vis
    r = torch.arange(nr, device=device)
    if sb is not None:  # Pass 2: every branch token comes after the root and sees all pr[b] root keys
        hi = pr[:, None].expand_as(i).clamp(max=nr) if pr is not None else torch.full_like(i, nr)
    else:
        hi = torch.minimum(i + 1, torch.full_like(i, nr))
        if tw is not None:
            hi = torch.minimum(torch.maximum(i + 1, tw[:, None]), torch.full_like(i, nr))
        if pr is not None:
            hi = torch.minimum(hi, pr[:, None])
    lo = start[i] if start is not None else torch.zeros_like(i)
    root = (r[None, None] >= lo[..., None]) & (r[None, None] < hi[..., None])
    if sb is None:
        return root if nr == Lk else torch.cat([root, root.new_zeros(B, Mq, Lk - nr)], -1)
    S = Lk - nr
    j = torch.arange(S, device=device)
    bq = sb.gather(1, i)
    a = anc.bool()[torch.arange(B, device=device)[:, None, None], bq[..., None], sb[:, None, :]]
    br = (a & (j[None, None] <= i[..., None])) | (j[None, None] == i[..., None])
    return torch.cat([root, br], -1)


def reference(q, k, v, scale=1.0, **meta):
    """Exact fp32/fp64 softmax attention reference on CPU/tests -> [B, Mq, H, D]."""
    B, H, Mq, _ = q.shape
    if k.shape[1] <= 0 or H % k.shape[1] != 0:
        raise ValueError(f"basal::llama_attn: query heads ({H}) must be a multiple of key/value heads ({k.shape[1]})")
    g, dt = H // k.shape[1], torch.promote_types(q.dtype, torch.float32)
    m = visible(B, Mq, k.shape[2], device=q.device, **meta)
    kk, vv = k.to(dt).repeat_interleave(g, 1), v.to(dt).repeat_interleave(g, 1)
    s = (q.to(dt) @ kk.transpose(-1, -2)) * scale
    has_vis = m.any(-1, keepdim=True)[:, None]
    s = s.masked_fill(~m[:, None], float("-inf"))
    p = torch.softmax(s.masked_fill(~has_vis, 0.0), -1)
    out = torch.where(has_vis, p @ vv, 0.0)
    return out.to(q.dtype).transpose(1, 2)


def _build():
    from .llama_attn_kernels import llama_attn_kernel
    from torch.library import triton_op, wrap_triton

    @triton_op("basal::llama_attn", mutates_args=())
    def op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, qi: torch.Tensor | None,
           pr: torch.Tensor | None, st: torch.Tensor | None, sb: torch.Tensor | None,
           anc: torch.Tensor | None, nr: int, scale: float,
           block_m: int, block_n: int, warps: int, stages: int, hp: int,
           se: torch.Tensor | None = None, tw: torch.Tensor | None = None) -> torch.Tensor:
        B, H, Mq, D = q.shape
        o = q.new_empty(B, Mq, H, D)
        if Mq and B:
            mqt = block_m // hp
            grid = ((Mq + mqt - 1) // mqt, B * (H // hp))
            wrap_triton(llama_attn_kernel)[grid](
                q, k, v, o,
                q if qi is None else qi, q if pr is None else pr, q if st is None else st,
                q if sb is None else sb, q if anc is None else anc, q if se is None else se,
                q if tw is None else tw,
                q.stride(0) // 16, q.stride(1) // 16, q.stride(2) // 16,
                k.stride(0) // 16, k.stride(1) // 16, k.stride(2) // 16,
                v.stride(0) // 16, v.stride(1) // 16, v.stride(2) // 16,
                o.stride(0) // 16, o.stride(1) // 16, o.stride(2) // 16,
                0 if qi is None else qi.stride(0), 0 if sb is None else sb.stride(0),
                0 if anc is None else anc.stride(0), 0 if anc is None else anc.stride(1),
                Mq, nr,
                H=H, GROUP=H // k.shape[1], HP=hp, BLOCK_M=block_m, BLOCK_N=block_n, D=D,
                HAS_QI=qi is not None, HAS_PR=pr is not None, HAS_ST=st is not None,
                TREE=sb is not None, FLAT=se is not None, HAS_TW=tw is not None,
                IEEE=q.dtype == torch.float32, QK_SCALE=scale * 1.4426950408889634,
                num_warps=warps, num_stages=stages)
        return o

    return op


def _build_splitk():
    from .llama_attn_kernels import readout_splitk_kernel, readout_splitk_reduce
    from torch.library import triton_op, wrap_triton

    @triton_op("basal::llama_attn_splitk", mutates_args=())
    def op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, qi: torch.Tensor | None,
           pr: torch.Tensor | None, st: torch.Tensor | None, se: torch.Tensor | None,
           tw: torch.Tensor | None, nr: int, scale: float,
           block_m: int, block_n: int, warps: int, stages: int, hp: int, nsplits: int) -> torch.Tensor:
        B, H, Mq, D = q.shape
        o = q.new_empty(B, Mq, H, D)
        if Mq and B:
            op_buf = torch.empty((B, Mq, H, nsplits, D), dtype=torch.float32, device=q.device)
            mp_buf = torch.empty((B, Mq, H, nsplits), dtype=torch.float32, device=q.device)
            lp_buf = torch.empty((B, Mq, H, nsplits), dtype=torch.float32, device=q.device)
            mqt = block_m // hp
            grid = ((Mq + mqt - 1) // mqt, B * (H // hp), nsplits)
            wrap_triton(readout_splitk_kernel)[grid](
                q, k, v, op_buf, mp_buf, lp_buf,
                q if qi is None else qi, q if pr is None else pr, q if st is None else st,
                q if se is None else se, q if tw is None else tw,
                q.stride(0) // 16, q.stride(1) // 16, q.stride(2) // 16,
                k.stride(0) // 16, k.stride(1) // 16, k.stride(2) // 16,
                v.stride(0) // 16, v.stride(1) // 16, v.stride(2) // 16,
                0 if qi is None else qi.stride(0), Mq, nr,
                H=H, GROUP=H // k.shape[1], HP=hp, BLOCK_M=block_m, BLOCK_N=block_n, D=D, NSPLITS=nsplits,
                HAS_QI=qi is not None, HAS_PR=pr is not None, HAS_ST=st is not None,
                FLAT=se is not None, HAS_TW=tw is not None, IEEE=q.dtype == torch.float32,
                QK_SCALE=scale * 1.4426950408889634, num_warps=warps, num_stages=stages)
            wrap_triton(readout_splitk_reduce)[(B * Mq * H,)](
                op_buf, mp_buf, lp_buf, o, o.stride(0), o.stride(1), o.stride(2), Mq,
                H=H, D=D, NSPLITS=nsplits, num_warps=4)
        return o

    return op


def prepare():
    if not _KERNEL or not _SPLITK:
        with _BUILD:
            if _BUILD_ERROR:
                raise RuntimeError(
                    f"the llama_attn Triton kernels failed to build: {_BUILD_ERROR[0]!r} (restart the server once "
                    "the cause is fixed)") from _BUILD_ERROR[0]
            try:
                if not _KERNEL:
                    _KERNEL.append(_build())
                if not _SPLITK:
                    _SPLITK.append(_build_splitk())
            except Exception as exc:
                _BUILD_ERROR.append(exc)
                raise


_GPU = {}


def device_properties(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _GPU:
        props = torch.cuda.get_device_properties(index)
        _GPU[index] = (props.shared_memory_per_block_optin, props.major)
    return _GPU[index]


def attention(q, k, v, scale=1.0, qi=None, pr=None, start=None, sb=None, anc=None, nr=None, se=None,
              tw=None, cfg=None, splitk=False):
    """q [B, H, Mq, d], k / v [B, Hkv, Lk, d] -> [B, Mq, H, d]. Zero-copy on 16-aligned NHD views."""
    if k.shape[1] <= 0 or q.shape[1] % k.shape[1] != 0:
        raise ValueError(
            f"basal::llama_attn: query heads ({q.shape[1]}) must be a multiple of key/value heads ({k.shape[1]})")
    nr = k.shape[2] if nr is None else nr
    if not q.is_cuda:
        meta = dict(qi=qi, pr=pr, start=start, se=se, nr=nr, tw=tw) if se is not None else dict(
            qi=qi, pr=pr, start=start, sb=sb, anc=anc, nr=nr, tw=tw)
        return reference(q, k, v, scale, **meta)
    prepare()
    D, group = q.shape[-1], q.shape[1] // k.shape[1]
    if D not in (16, 32, 64, 128):  # (tl.arange(0, D) in every kernel: a power of two)
        raise ValueError(f"basal::llama_attn: head_dim {D} (expected 16, 32, 64 or 128); serve the model with "
                         "--llama-graph off")
    if cfg is None:
        smem, major = device_properties(q.device)
        cfg = config("readout" if qi is not None else "rows", D, group, smem, q.dtype == torch.float32, major)
    q, k, v = (x if x.stride(-1) == 1 and all(s % 16 == 0 for s in x.stride()[:-1]) else x.contiguous()
               for x in (q, k, v))

    def as_long(x):
        return None if x is None else (x if x.dtype == torch.int64 else x.long()).contiguous()

    if (splitk and qi is not None and sb is None and q.shape[2] <= 32
            and not isinstance(nr, torch.SymInt) and nr >= 1024):
        nsplits = 8 if nr < 4096 else 16
        return torch.ops.basal.llama_attn_splitk(
            q, k, v, as_long(qi), as_long(pr), as_long(start), as_long(se), as_long(tw),
            int(nr), float(scale), cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["num_warps"], cfg["num_stages"],
            cfg["HP"], nsplits)

    return torch.ops.basal.llama_attn(
        q, k, v, as_long(qi), as_long(pr), as_long(start), as_long(sb),
        None if anc is None else (anc.to(torch.uint8) if anc.dtype == torch.bool else anc).contiguous(),  # (the
        # kernel reads its rows by stride, their entries one byte apart)
        int(nr) if not isinstance(nr, torch.SymInt) else nr, float(scale),
        cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["num_warps"], cfg["num_stages"], cfg["HP"],
        **({} if se is None else {"se": as_long(se)}),
        **({} if tw is None else {"tw": as_long(tw)}))
