"""Grouped Had.16.3 W4A16 experts for Gemma 4 Compact. The router stays in BF16."""
import torch
from torch import nn

from . import u1_a16_compact as u1
from . import varloop_kernels as vk

if u1.HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _grouped_w4(XLO, XHI, Q, S, ORDER, PROB, TILES, START, ENDS, Y,
                    E: tl.constexpr, N: tl.constexpr, KP: tl.constexpr, TOP: tl.constexpr,
                    DOWN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # TILES maps each row tile to one expert. Empty experts use no tiles.
        tile, col = tl.program_id(0), tl.program_id(1)
        expert = tl.load(TILES + tile)
        if expert >= E:
            return
        prev = tl.maximum(0, expert - 1)
        first_tile = tl.where(expert > 0, tl.load(START + prev), 0)
        first = tl.where(expert > 0, tl.load(ENDS + prev), 0)
        end = tl.load(ENDS + expert)
        rows = first + (tile - first_tile) * BM + tl.arange(0, BM)
        route = tl.load(ORDER + rows, mask=rows < end, other=0)
        # Gather once on entry, scatter back to the original top-k order on exit.
        if DOWN:
            src = tl.minimum(rows, end - 1)
            dest = route
            prob = tl.load(PROB + route).to(tl.bfloat16)
        else:
            src = route // TOP
            dest = rows
        cols = col * BN + tl.arange(0, BN)
        weights = expert * N + cols
        k = tl.arange(0, BK)
        g = tl.arange(0, BK // 16)
        acc = tl.zeros((BM, BN), tl.float32)
        # Each byte pairs the corresponding lanes of two consecutive 16-wide blocks.
        for j in range(KP // BK):
            x = src[:, None] * KP + j * BK + k[None, :]
            b = tl.load(Q + weights[:, None] * KP + j * BK + k[None, :]).to(tl.uint16)
            s = tl.load(S + weights[:, None] * (KP // 16) + j * (BK // 16) + g[None, :])
            # IEEE half encodes 1024 + nibble as 0x6400 | nibble.
            lo = ((b & 15) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
            hi = ((b >> 4) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
            wl = tl.reshape(tl.reshape(lo, (BN, BK // 16, 16)) * s[:, :, None], (BN, BK))
            wh = tl.reshape(tl.reshape(hi, (BN, BK // 16, 16)) * s[:, :, None], (BN, BK))
            acc = tl.dot(tl.load(XLO + x), tl.trans(wl.to(tl.bfloat16)), acc)
            acc = tl.dot(tl.load(XHI + x), tl.trans(wh.to(tl.bfloat16)), acc)
        result = acc.to(tl.bfloat16)
        if DOWN:
            result = result * prob[:, None]
        tl.store(Y + dest[:, None] * N + cols[None, :], result, mask=rows[:, None] < end)


class PackedExperts(nn.Module):
    """Two packed stacks, one rotation, no dense expert cache or host routing."""

    def __init__(self, gate_up, down, rotation):
        super().__init__()
        self.register_buffer("rotation", rotation, persistent=False)
        for name, pair in (("gu", gate_up), ("down", down)):
            q, s = pair
            self.register_buffer(name + "_q", q, persistent=False)
            self.register_buffer(name + "_s", s, persistent=False)

    @classmethod
    def from_checkpoint(cls, module, name, sd, rotation):
        def take(proj):
            shape = getattr(module, proj).shape
            prefix = f"{name}.{proj}"
            q, s = sd.pop(prefix + ".qweight", None), sd.pop(prefix + ".scales", None)
            e, n, k = shape
            if (q is None or s is None or q.shape != (e, n, k // 2) or s.shape != (e, n, k // 32)
                    or q.dtype != torch.uint8 or s.dtype != torch.float16 or k % 64 or n % 64
                    or not q.is_contiguous() or not s.is_contiguous()):
                raise ValueError(f"{prefix}: invalid or missing packed expert weights/scales for {shape}")
            return q, s
        return cls(take("gate_up_proj"), take("down_proj"), rotation)

    def forward(self, x, top_k_index, top_k_weights):
        if not x.numel():
            return torch.zeros_like(x)
        if not u1.HAS_TRITON or not x.is_cuda or x.dtype != torch.bfloat16:
            raise ValueError("Packed Gemma experts require CUDA, Triton and bfloat16 activations")
        if x.device != self.gu_q.device:
            raise ValueError(f"Packed Gemma experts are on {self.gu_q.device}, the activations on {x.device}")
        # Triton launches on the current device, not the tensors' one: a model on cuda:1 called from a thread whose
        # current device is cuda:0 would read cuda:1 memory from a cuda:0 kernel.
        with torch.cuda.device(x.device):
            # Bound the transient top-k expansion (eight wide in Gemma). No
            # expert capacity or cross-token normalization depends on the chunk.
            if len(x) > 4096:
                result = torch.empty_like(x)
                for start in range(0, len(x), 4096):
                    part = slice(start, start + 4096)
                    result[part] = self._grouped(x[part], top_k_index[part], top_k_weights[part])
                return result
            return self._grouped(x, top_k_index, top_k_weights)

    def _grouped(self, x, top_k_index, top_k_weights):
        m, d = x.shape
        e, top = self.gu_q.shape[0], top_k_index.shape[1]
        pairs = m * top
        ids = top_k_index.reshape(-1)
        order = torch.argsort(ids, stable=True).int()
        probs = top_k_weights.contiguous()
        counts = torch.zeros(e, device=x.device, dtype=torch.int32)
        counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        bm = 16 if pairs < e * 12 else 32 if pairs < e * 40 else 64
        ends = counts.cumsum(0, dtype=torch.int32)
        starts = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
        # Bound includes a partial tile per expert. Never synchronize for the actual count.
        slots = torch.arange(min(pairs, (pairs + bm - 1) // bm + e - 1), device=x.device, dtype=torch.int32)
        tiles = torch.searchsorted(starts, slots, right=True, out_int32=True)

        def project(inp, q, scales, down):
            lo, hi = u1.u1_had16_rotate_split(inp, self.rotation)
            _, n, kp = q.shape
            bn = 128 if n % 128 == 0 and bm >= 32 else 64
            bk = 64 if kp % 64 == 0 else 32
            out = x.new_empty((pairs, n))
            _grouped_w4[(tiles.numel(), n // bn)](
                lo, hi, q, scales, order, probs, tiles, starts, ends, out,
                e, n, kp, top, down, bm, bn, bk, num_warps=4, num_stages=3)
            return out

        mid = vk.gemma_gelu_mul(project(x, self.gu_q, self.gu_s, False))
        return project(mid, self.down_q, self.down_s, True).view(m, top, d).sum(dim=1)
