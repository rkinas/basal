"""Opt-in pure-Metal MLX decoder forward (`basal 3.0.1`, `--mlx-forward metal`).

Targets Apple Silicon (M1–M5) for Llama / Bielik 3.0 text decoders (1.5B GQA-6 biased, 4.5B GQA-8 biased,
11B GQA-4 unbiased). Keeps `--mlx-forward mlx-lm` and `--mlx-forward basal` 100% untouched.

Key optimizations over `basal/mlx_forward.py`:
  1. Unconditional merged QKV (layers 0..N-2), merged KV (layer N-1), and merged Gate/Up projections
     without the `bits_equal` veto (cuts GEMM launches from 7 -> 4 per layer).
  2. Bias-fused Metal kernels (`basal/mlx_kernels.py`): separates linear biases out of `QuantizedLinear` /
     `Linear` and fuses them directly into `qkv_rope`, `swiglu`, and `add_rmsnorm` — eliminating ~300 extra
     full-tensor DRAM bias passes and ~240 RoPE transposes on 60-layer Bielik 4.5B.
  3. Zero-copy shared-prefix attention (`basal/mlx_attn_kernels.py`: `past_kv_attn` & `past_kv_readout_attn`):
     all B suffix rows read the single `[1, Hkv, P, D]` prefix KV cache directly without `mx.repeat` or
     `mx.concatenate`, with FP32 accumulation (eliminating MLX's GQA-6/8 BF16 small-Q precision bug).
  4. Complete last-layer readout slicing with Split-KV FP32 readout attention (`readout_attn` /
     `past_kv_readout_attn`), executing layer N-1's Q projection, attention, O projection, MLP, and final
     norm strictly on the R readout tokens.
  5. Single-Pass Flat SOAM (`hidden_flat`): groups packed into one flat row without padding. A row of up to
     1,024 tokens runs MLX's Steel attention with a `[1, 1, T, T]` block mask; a longer row runs `flat_soam_attn`,
     which reads per-block bounds and builds no mask (in serving: packs of 1,025 to 2,048 tokens with two or more
     groups). The single-group hybrid path (Steel on the prefix, `suffix_soam_attn` on the suffixes) is for direct
     callers only: serving never sends one group of more than 1,024 tokens to `hidden_flat`.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import llama
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.rope_utils import Llama3RoPE

from . import mlx_attn_kernels as ma
from . import mlx_kernels as mk
from .mlx_forward import _stacked

STATIC_ROPES = (nn.RoPE, Llama3RoPE)


def _is_fp32_proj(raw: mx.array, bias: mx.array | None) -> bool:
    """Whether a projection + fused bias runs in float32 (including mixed-dtype promotion to float32)."""
    return raw.dtype == mx.float32 or (bias is not None and mx.result_type(raw.dtype, bias.dtype) == mx.float32)


def _align_qkv(*ts: mx.array):
    dt = ts[0].dtype
    if all(t.dtype == dt for t in ts[1:]):
        return ts
    out_dt = mx.result_type(*ts)
    return tuple(t if t.dtype == out_dt else t.astype(out_dt) for t in ts)


class _NoBiasLinear:
    """Fast linear call without adding bias (bias is extracted and fused into the next Metal kernel)."""

    def __init__(self, mod):
        self.bias = mod["bias"] if "bias" in mod else None
        self.is_q = isinstance(mod, nn.QuantizedLinear)
        if self.is_q:
            self.w = mod["weight"]
            self.s = mod["scales"]
            self.qb = mod["biases"] if "biases" in mod else None
            self.gs = mod.group_size
            self.bits = mod.bits
            self.mode = mod.mode
        else:
            self.w = mod["weight"]

    def __call__(self, x: mx.array) -> mx.array:
        if self.is_q:
            return mx.quantized_matmul(
                x, self.w, scales=self.s, biases=self.qb,
                transpose=True, group_size=self.gs, bits=self.bits, mode=self.mode,
            )
        return x @ self.w.T


class _MetalLayer:
    """Pre-packed weights and metadata for one Llama decoder layer."""

    def __init__(self, layer, is_last: bool):
        a = layer.self_attn
        mlp = layer.mlp
        self.H = int(a.n_heads)
        self.Hkv = int(a.n_kv_heads)
        self.D = int(a.q_proj["weight"].shape[0] // self.H)
        self.scale = float(a.scale)
        self.in_w = layer.input_layernorm.weight
        self.in_eps = float(layer.input_layernorm.eps)
        self.post_w = layer.post_attention_layernorm.weight
        self.post_eps = float(layer.post_attention_layernorm.eps)
        self.inv_freq, self.trad = mk.rope_inv_freq(a.rope)

        # Merge Q/K/V (or K/V on the last layer) and Gate/Up unconditionally when stackable.
        if is_last:
            self.q_proj = _NoBiasLinear(a.q_proj)
            kv_cat = _stacked([a.k_proj, a.v_proj])
            self.kv_proj = _NoBiasLinear(kv_cat) if kv_cat is not None else None
            self.k_sep = _NoBiasLinear(a.k_proj) if kv_cat is None else None
            self.v_sep = _NoBiasLinear(a.v_proj) if kv_cat is None else None
            self.qkv_proj = None
        else:
            qkv_cat = _stacked([a.q_proj, a.k_proj, a.v_proj])
            self.qkv_proj = _NoBiasLinear(qkv_cat) if qkv_cat is not None else None
            self.q_sep = _NoBiasLinear(a.q_proj) if qkv_cat is None else None
            self.k_sep = _NoBiasLinear(a.k_proj) if qkv_cat is None else None
            self.v_sep = _NoBiasLinear(a.v_proj) if qkv_cat is None else None
            self.kv_proj = None
            self.q_proj = None

        self.o_proj = _NoBiasLinear(a.o_proj)
        gu_cat = _stacked([mlp.gate_proj, mlp.up_proj])
        self.gu_proj = _NoBiasLinear(gu_cat) if gu_cat is not None else None
        self.gate_sep = _NoBiasLinear(mlp.gate_proj)
        self.up_sep = _NoBiasLinear(mlp.up_proj)
        self.down_proj = _NoBiasLinear(mlp.down_proj)

    def bind_gu_views(self, gate_mod, up_mod):
        """Point `gate_sep` / `up_sep` at zero-copy views inside merged `gu_proj` (zero extra RAM)."""
        self.gate_sep = _NoBiasLinear(gate_mod)
        self.up_sep = _NoBiasLinear(up_mod)

    def proj_qkv(self, x: mx.array):
        if self.qkv_proj is not None:
            return self.qkv_proj(x), self.qkv_proj.bias
        # Fallback if weights could not be stacked
        q = self.q_sep(x) + (self.q_sep.bias if self.q_sep.bias is not None else 0)
        k = self.k_sep(x) + (self.k_sep.bias if self.k_sep.bias is not None else 0)
        v = self.v_sep(x) + (self.v_sep.bias if self.v_sep.bias is not None else 0)
        return mx.concatenate([q, k, v], axis=-1), None

    def proj_kv(self, x: mx.array):
        if self.kv_proj is not None:
            return self.kv_proj(x), self.kv_proj.bias
        k = self.k_sep(x) + (self.k_sep.bias if self.k_sep.bias is not None else 0)
        v = self.v_sep(x) + (self.v_sep.bias if self.v_sep.bias is not None else 0)
        return mx.concatenate([k, v], axis=-1), None

    def mlp_step(self, x: mx.array) -> mx.array:
        # On Apple Silicon q8, merged gate/up is ~2x faster at small M (< 48) while separate
        # gate + up views give better L2 locality at large M (>= 48) with bias fused in swiglu_sep.
        if self.gu_proj is not None and (not self.gu_proj.is_q or x.shape[0] < 48):
            act = mk.swiglu(self.gu_proj(x), bias=self.gu_proj.bias)
        else:
            act = mk.swiglu_sep(self.gate_sep(x), self.up_sep(x), self.gate_sep.bias, self.up_sep.bias)
        return self.down_proj(act)


class MLXMetalForward:
    """Pure-Metal forward engine for mlx-lm Llama/Bielik decoders."""

    ASYNC_EVERY = 4
    # A group of up to this many tokens is packed into the flat row of hidden_flat; a longer one runs the 2-pass
    # prefix-KV path (MLXBackend._group).
    FLAT_PACK_TOKENS = 1024
    # a packed row up to this many tokens runs MLX's attention with a mask; above it, the mask-free Metal kernels
    # (flat_soam_attn, which reads the block bounds; suffix_soam_attn for one group, which reads sfx_bstart)
    STEEL_FLAT_TOKENS = 1024

    @classmethod
    def build(cls, lm):
        if not isinstance(lm, llama.Model) or lm.model.swa_idx is not None or not lm.model.layers:
            return None
        if not all(type(getattr(layer.self_attn.rope, "rope", layer.self_attn.rope)) in STATIC_ROPES
                   for layer in lm.model.layers):
            return None
        # Check head_dim supported by Metal attention kernels (64 or 128; divisible by 32) in every layer, and that
        # RoPE rotates the whole head: the RoPE kernels read inv_freq at every d < D/2 and pair d with d + D/2.
        for layer in lm.model.layers:
            a = layer.self_attn
            rope = getattr(a.rope, "rope", a.rope)
            D = int(a.q_proj["weight"].shape[0] // a.n_heads)
            if D not in (64, 128) or getattr(rope, "dims", None) != D:
                return None
            # the attention kernels map query head h to KV head h / (H / Hkv): with H not a multiple of Hkv they read
            # past the last KV head. MLX's own attention refuses such a model at its first request, on every forward
            if a.n_heads % a.n_kv_heads:
                return None
            # _NoBiasLinear computes a Linear or a QuantizedLinear only: a checkpoint whose config asks mlx-lm to
            # quantise the activations too ("quantize_activations", nn.QQLinear) would fail at its first request
            mlp = layer.mlp
            if not all(isinstance(m, (nn.Linear, nn.QuantizedLinear)) for m in (
                    a.q_proj, a.k_proj, a.v_proj, a.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)):
                return None
        return cls(lm)

    def __init__(self, lm):
        self.m = lm.model
        n = len(self.m.layers)
        self.last = n - 1
        # Each layer's merged projections are built, and its original modules pointed at views inside them, before the
        # next layer is built: start-up holds the original and the merged arrays of one layer at a time, not of every
        # layer (the merged arrays, and so the answers, are the same either way). The freed originals are returned to
        # the system at once instead of filling MLX's buffer cache, whose buffers the merged arrays cannot reuse.
        self.layers = []
        for i, layer in enumerate(self.m.layers):
            self.layers.append(_MetalLayer(layer, is_last=(i == self.last)))
            self._release_unmerged(layer, self.layers[-1])
            mx.clear_cache()
        self.norm_w = self.m.norm.weight
        self.norm_eps = float(self.m.norm.eps)
        self.D = self.layers[0].D

    def _release_unmerged(self, orig, ml):
        """Free the separate arrays of the original modules of one layer by pointing them at views inside its merged
        arrays (as mlx_forward.py does: once built, the merged arrays take no extra memory, and the lm.model attributes
        stay valid)."""
        if ml.qkv_proj is not None:
            a = orig.self_attn
            self._alias_views([a.q_proj, a.k_proj, a.v_proj], ml.qkv_proj)
        elif ml.kv_proj is not None:
            a = orig.self_attn
            self._alias_views([a.k_proj, a.v_proj], ml.kv_proj)
        if ml.gu_proj is not None:
            self._alias_views([orig.mlp.gate_proj, orig.mlp.up_proj], ml.gu_proj)
            ml.bind_gu_views(orig.mlp.gate_proj, orig.mlp.up_proj)

    @staticmethod
    def _alias_views(mods, merged: _NoBiasLinear):
        sizes = [m["weight"].shape[0] for m in mods]
        start = 0
        for m, sz in zip(mods, sizes):
            end = start + sz
            m["weight"] = merged.w[start:end]
            if merged.is_q:
                m["scales"] = merged.s[start:end]
                if merged.qb is not None:
                    m["biases"] = merged.qb[start:end]
            if merged.bias is not None and "bias" in m:
                m["bias"] = merged.bias[start:end]
            start = end
        mx.eval([m.parameters() for m in mods])

    def describe(self) -> str:
        qkv_ok = all(l.qkv_proj is not None for l in self.layers[:-1])
        kv_ok = self.layers[-1].kv_proj is not None
        gu_ok = all(l.gu_proj is not None for l in self.layers)
        return (f"metal pure-Metal kernels (readout layer {self.last + 1}/{len(self.layers)}; "
                f"qkv={'merged' if qkv_ok else 'sep'}, kv={'merged' if kv_ok else 'sep'}, "
                f"gate/up={'merged' if gu_ok else 'sep'})")

    def _first_norm(self, h: mx.array) -> mx.array:
        """Layer 0 input RMSNorm using MLX's standard dtype promotion (`mx.result_type(h.dtype, ly0.in_w.dtype)`),
        matching `mlx-lm`, `MLXForward`, and `mk.add_rmsnorm` on layers `1..N-1`."""
        ly0 = self.layers[0]
        return mx.fast.rms_norm(h, ly0.in_w, ly0.in_eps)

    # ---- Path 1: Prefix KV computation (for 2-pass SOAM & StateCache) -------------------------

    def prefix(self, ids: mx.array, past=None):
        """ids [1, P] -> per-layer `(k, v)` `[1, Hkv, P_total, D]` BHD; stops after last layer K/V."""
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError(f"MLXMetalForward.prefix expects ids of shape [1, P], got {tuple(ids.shape)}")
        P = int(ids.shape[1])
        if P < 1:
            raise ValueError(f"MLXMetalForward.prefix expects P >= 1, got shape {tuple(ids.shape)}")
        if past is not None and len(past) != len(self.layers):
            raise ValueError(f"MLXMetalForward.prefix: past has {len(past)} layers, expected {len(self.layers)}")
        off = int(past[0][0].shape[2]) if past is not None else 0
        pos = mx.arange(off, off + P, dtype=mx.int32)
        h = self.m.embed_tokens(ids).reshape(P, -1)
        x = self._first_norm(h)
        kv_out = []

        for i in range(self.last):
            ly = self.layers[i]
            qkv_raw, qkv_b = ly.proj_qkv(x)
            if not _is_fp32_proj(qkv_raw, qkv_b) and P <= 8 and P * ly.H > 32 * ly.Hkv:
                # Avoid MLX's unfused bf16/fp16 SDPA fallback on <=8 queries with >32 query rows per KV head.
                q, k, v = mk.qkv_rope(qkv_raw, pos, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
                k_bhd = k.transpose(1, 0, 2)[None]
                v_bhd = v.transpose(1, 0, 2)[None]
                if past is not None:
                    pk, pv = past[i]
                    k_all = mx.concatenate([pk, k_bhd], axis=2)
                    v_all = mx.concatenate([pv, v_bhd], axis=2)
                else:
                    pk = mx.zeros((1, ly.Hkv, 0, ly.D), dtype=q.dtype)
                    pv = pk
                    k_all, v_all = k_bhd, v_bhd
                kv_out.append((k_all, v_all))
                q_a, k_a, v_a, pk_a, pv_a = _align_qkv(q[None], k[None], v[None], pk, pv)
                o_2d = ma.past_kv_attn(q_a, k_a, v_a, pk_a, pv_a, ly.scale).reshape(P, ly.H * ly.D)
            else:
                # Write directly in BHD [1, H, P, D] for zero-transpose Steel FlashAttention!
                q, k, v = mk.qkv_rope(qkv_raw, pos, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=True)
                if past is not None:
                    pk, pv = past[i]
                    k_all = mx.concatenate([pk, k], axis=2)
                    v_all = mx.concatenate([pv, v], axis=2)
                else:
                    k_all, v_all = k, v
                kv_out.append((k_all, v_all))

                mask = "causal" if P > 1 else None
                o = scaled_dot_product_attention(q, k_all, v_all, cache=None, scale=ly.scale, mask=mask)
                o_2d = o[0].transpose(1, 0, 2).reshape(P, ly.H * ly.D)
            r = ly.o_proj(o_2d)
            h, x2 = mk.add_rmsnorm(h, r, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
            d_raw = ly.mlp_step(x2)
            nxt = self.layers[i + 1]
            h, x = mk.add_rmsnorm(h, d_raw, nxt.in_w, nxt.in_eps, bias=ly.down_proj.bias)
            if i == 0 or (i + 1) % self.ASYNC_EVERY == 0:
                mx.async_eval(h, x)

        # Last layer: K and V only, then stop!
        ly = self.layers[self.last]
        kv_raw, kv_b = ly.proj_kv(x)
        k, v = mk.kv_rope(kv_raw, pos, ly.inv_freq, ly.Hkv, ly.D, ly.trad, bias=kv_b, bhd=True)
        if past is not None:
            pk, pv = past[self.last]
            k, v = mx.concatenate([pk, k], axis=2), mx.concatenate([pv, v], axis=2)
        kv_out.append((k, v))
        return kv_out

    # ---- Path 2: Plain / Batched Causal or Zero-Copy Past-KV Suffix Forward -------------------

    def hidden(self, ids: mx.array, ro: mx.array, past=None, pos=None, mask=None, full=False):
        """Drop-in compatible with `MLXForward.hidden(ids, ro, past, pos, mask, full)`.

        - `past is not None`: runs Zero-Copy Shared-Prefix Metal attention (`past_kv_attn` +
          `past_kv_readout_attn`) across all B suffix rows with ZERO `mx.repeat` and ZERO `mx.concatenate`!
        - `past is None, pos is None`: runs Steel FlashAttention on B right-padded causal rows +
          last-layer readout slicing.
        - `full=True` (MLXForward's every-position hidden states, which no serving path asks of this forward): refused,
          since the last layer here reads the readout rows only.
        """
        if full:
            raise NotImplementedError("MLXMetalForward.hidden(full=True): the Metal forward reads its last layer at the "
                                      "readout rows only; use MLXForward (--mlx-forward basal)")
        if ids.ndim != 2 or ids.shape[0] < 1 or ids.shape[1] < 1:
            raise ValueError(f"MLXMetalForward.hidden expects 2D non-empty ids [B, S], got shape {tuple(ids.shape)}")
        if ro.ndim != 2 or ro.shape[1] != 1:
            raise NotImplementedError(f"MLXMetalForward.hidden reads one readout per row (ro [B, 1]), not ro of shape "
                                      f"{tuple(ro.shape)}; use hidden_flat() for several readouts per row")
        if ro.shape[0] != ids.shape[0]:
            raise ValueError(f"MLXMetalForward.hidden: ro has {ro.shape[0]} rows for {ids.shape[0]} prompt rows")
        if pos is not None or mask is not None:
            raise NotImplementedError("use hidden_flat() for packed/flat sequences")
        S = int(ids.shape[1])
        ro_1d = ro[:, 0].astype(mx.int32)  # [B] readout index within each row
        ro_1d = mx.where(ro_1d < 0, ro_1d + S, ro_1d)
        if int(mx.min(ro_1d).item()) < 0 or int(mx.max(ro_1d).item()) >= S:
            raise ValueError(f"MLXMetalForward.hidden: readout index out of range [0, {S})")
        if past is not None:
            if len(past) != len(self.layers):
                raise ValueError(f"MLXMetalForward.hidden: past has {len(past)} layers, expected {len(self.layers)}")
            return self._hidden_past_kv(ids, ro_1d, past)
        return self._hidden_batched_causal(ids, ro_1d)

    def _hidden_past_kv(self, ids: mx.array, ro_1d: mx.array, past):
        """B right-padded suffix rows [B, S] continuing shared `past` [1, Hkv, P, D].

        Uses Zero-Copy `past_kv_attn` for small query counts (`B * S <= 64`), where it skips the KV concat, and for
        rows of up to 8 tokens in any batch whose queries times query heads per KV head exceed 32 (GQA-6/8): MLX's
        fused attention reads those with unfused bf16 ops, which lose precision (MLXBackend.SDPA_VECTOR_DIMS). Other
        large batches use MLX's attention (Steel FlashAttention from 9 queries per row, where Apple's
        `simdgroup_matrix` hardware dominates; its vector kernel below). Layer N-1 always uses Zero-Copy Split-KV FP32
        `past_kv_readout_attn` on the B readout tokens only.
        """
        B, S = int(ids.shape[0]), int(ids.shape[1])
        P = int(past[0][0].shape[2])
        T = B * S
        # MLX picks its path by the queries per row, not by B * S: with B * S > 64 alone, 9-16 rows of up to 8 tokens
        # went to its unfused ops and lost precision (up to 0.2 in one layer's output against float64). Rows its vector
        # kernel reads (queries x query heads per KV head <= 32: every row of the 11B shape) keep it, and their bits.
        pos_1row = mx.arange(P, P + S, dtype=mx.int32)
        pos_flat = mx.broadcast_to(pos_1row[None, :], (B, S)).reshape(T)
        h = self.m.embed_tokens(ids).reshape(T, -1)
        x = self._first_norm(h)
        mask = "causal" if S > 1 else None

        for i in range(self.last):
            ly = self.layers[i]
            qkv_raw, qkv_b = ly.proj_qkv(x)
            q, k, v = mk.qkv_rope(qkv_raw, pos_flat, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
            pk, pv = past[i]
            use_zerocopy = T <= 64 or (S <= 8 and S * ly.H > 32 * ly.Hkv)
            if use_zerocopy:
                q_a, k_a, v_a, pk_a, pv_a = _align_qkv(
                    q.reshape(B, S, ly.H, ly.D),
                    k.reshape(B, S, ly.Hkv, ly.D),
                    v.reshape(B, S, ly.Hkv, ly.D),
                    pk, pv,
                )
                o = ma.past_kv_attn(q_a, k_a, v_a, pk_a, pv_a, ly.scale).reshape(T, ly.H * ly.D)
            else:
                q4 = q.reshape(B, S, ly.H, ly.D).transpose(0, 2, 1, 3)
                k4 = k.reshape(B, S, ly.Hkv, ly.D).transpose(0, 2, 1, 3)
                v4 = v.reshape(B, S, ly.Hkv, ly.D).transpose(0, 2, 1, 3)
                k_all = mx.concatenate([mx.repeat(pk, B, axis=0), k4], axis=2) if B > 1 else mx.concatenate([pk, k4], axis=2)
                v_all = mx.concatenate([mx.repeat(pv, B, axis=0), v4], axis=2) if B > 1 else mx.concatenate([pv, v4], axis=2)
                o4 = scaled_dot_product_attention(q4, k_all, v_all, cache=None, scale=ly.scale, mask=mask)
                o = o4.transpose(0, 2, 1, 3).reshape(T, ly.H * ly.D)
            r = ly.o_proj(o)
            h, x2 = mk.add_rmsnorm(h, r, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
            d_raw = ly.mlp_step(x2)
            nxt = self.layers[i + 1]
            h, x = mk.add_rmsnorm(h, d_raw, nxt.in_w, nxt.in_eps, bias=ly.down_proj.bias)
            if i == 0 or (i + 1) % self.ASYNC_EVERY == 0:
                mx.async_eval(h, x)

        # Last layer: K/V for all B*S suffix tokens, then Q / attention / O / MLP / final norm ONLY for B readouts!
        ly = self.layers[self.last]
        kv_raw, kv_b = ly.proj_kv(x)
        k, v = mk.kv_rope(kv_raw, pos_flat, ly.inv_freq, ly.Hkv, ly.D, ly.trad, bias=kv_b, bhd=False)
        ro_flat = mx.arange(B, dtype=mx.int32) * S + ro_1d
        h_ro = h[ro_flat]
        x_ro = x[ro_flat]
        ro_abs_pos = P + ro_1d
        q_raw = ly.q_proj(x_ro)
        q_ro = mk.q_rope(q_raw, ro_abs_pos, ly.inv_freq, ly.H, ly.D, ly.trad, bias=ly.q_proj.bias, bhd=False)
        pk, pv = past[self.last]
        q_ro, k, v, pk, pv = _align_qkv(q_ro, k, v, pk, pv)
        o_ro = ma.past_kv_readout_attn(
            q_ro,
            k.reshape(B, S, ly.Hkv, ly.D),
            v.reshape(B, S, ly.Hkv, ly.D),
            pk, pv, ro_1d, ly.scale,
        ).reshape(B, ly.H * ly.D)
        r_ro = ly.o_proj(o_ro)
        h_ro, x2_ro = mk.add_rmsnorm(h_ro, r_ro, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
        d_ro = ly.mlp_step(x2_ro)
        _, out_ro = mk.add_rmsnorm(h_ro, d_ro, self.norm_w, self.norm_eps, bias=ly.down_proj.bias)
        return out_ro[:, None, :]  # [B, 1, D] matching MLXForward.hidden

    def _hidden_batched_causal(self, ids: mx.array, ro_1d: mx.array):
        """B independent right-padded causal rows [B, S] -> final-norm hidden states [B, 1, D]."""
        B, S = int(ids.shape[0]), int(ids.shape[1])
        T = B * S
        pos_flat = mx.broadcast_to(mx.arange(S, dtype=mx.int32)[None, :], (B, S)).reshape(T)
        h = self.m.embed_tokens(ids).reshape(T, -1)
        x = self._first_norm(h)
        mask = "causal" if S > 1 else None

        for i in range(self.last):
            ly = self.layers[i]
            qkv_raw, qkv_b = ly.proj_qkv(x)
            if not _is_fp32_proj(qkv_raw, qkv_b) and S <= 8 and S * ly.H > 32 * ly.Hkv:
                q, k, v = mk.qkv_rope(qkv_raw, pos_flat, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
                empty_kv = mx.zeros((1, ly.Hkv, 0, ly.D), dtype=q.dtype)
                o_2d = ma.past_kv_attn(
                    q.reshape(B, S, ly.H, ly.D),
                    k.reshape(B, S, ly.Hkv, ly.D),
                    v.reshape(B, S, ly.Hkv, ly.D),
                    empty_kv, empty_kv, ly.scale,
                ).reshape(T, ly.H * ly.D)
            elif B == 1:
                q, k, v = mk.qkv_rope(qkv_raw, pos_flat, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=True)
                o = scaled_dot_product_attention(q, k, v, cache=None, scale=ly.scale, mask=mask)
                o_2d = o[0].transpose(1, 0, 2).reshape(T, ly.H * ly.D)
            else:
                q, k, v = mk.qkv_rope(qkv_raw, pos_flat, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
                q4 = q.reshape(B, S, ly.H, ly.D).transpose(0, 2, 1, 3)
                k4 = k.reshape(B, S, ly.Hkv, ly.D).transpose(0, 2, 1, 3)
                v4 = v.reshape(B, S, ly.Hkv, ly.D).transpose(0, 2, 1, 3)
                o4 = scaled_dot_product_attention(q4, k4, v4, cache=None, scale=ly.scale, mask=mask)
                o_2d = o4.transpose(0, 2, 1, 3).reshape(T, ly.H * ly.D)
            r = ly.o_proj(o_2d)
            h, x2 = mk.add_rmsnorm(h, r, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
            d_raw = ly.mlp_step(x2)
            nxt = self.layers[i + 1]
            h, x = mk.add_rmsnorm(h, d_raw, nxt.in_w, nxt.in_eps, bias=ly.down_proj.bias)
            if i == 0 or (i + 1) % self.ASYNC_EVERY == 0:
                mx.async_eval(h, x)

        # Last layer: K/V for all tokens, then Split-KV FP32 readout attention ONLY on B readout tokens!
        ly = self.layers[self.last]
        kv_raw, kv_b = ly.proj_kv(x)
        k, v = mk.kv_rope(kv_raw, pos_flat, ly.inv_freq, ly.Hkv, ly.D, ly.trad, bias=kv_b, bhd=False)
        ro_flat = mx.arange(B, dtype=mx.int32) * S + ro_1d
        h_ro = h[ro_flat]
        x_ro = x[ro_flat]
        q_raw = ly.q_proj(x_ro)
        q_ro = mk.q_rope(q_raw, ro_1d, ly.inv_freq, ly.H, ly.D, ly.trad, bias=ly.q_proj.bias, bhd=False)
        grp_flat = mx.broadcast_to(mx.arange(B, dtype=mx.int32)[:, None], (B, S)).reshape(T)
        seg_flat = mx.zeros((T,), dtype=mx.int32)
        q_ro, k, v = _align_qkv(q_ro, k, v)
        o_ro = ma.readout_attn(q_ro, k, v, ro_flat, grp_flat, seg_flat, ly.scale, two_way=False).reshape(B, ly.H * ly.D)
        r_ro = ly.o_proj(o_ro)
        h_ro, x2_ro = mk.add_rmsnorm(h_ro, r_ro, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
        d_ro = ly.mlp_step(x2_ro)
        _, out_ro = mk.add_rmsnorm(h_ro, d_ro, self.norm_w, self.norm_eps, bias=ly.down_proj.bias)
        return out_ro[:, None, :]

    # ---- Path 3: Single-Pass Flat SOAM / Multi-Group Packed Forward (block mask up to 1,024 tokens) --------

    def hidden_flat(
        self,
        ids: mx.array,
        pos: mx.array,
        grp: mx.array,
        seg: mx.array,
        ro_idx: mx.array,
        blk_bounds: mx.array,
        single_group_p: int | None = None,
        sfx_bstart: mx.array | None = None,
        two_way: bool = False,
    ) -> mx.array:
        """Flat 1D token sequence `[T]` -> final-norm hidden states `[R, D]` at `ro_idx`.

        - Short/medium packed rows (`T <= 1024`): writes BHD directly from `qkv_rope` into Apple's
          Steel `simdgroup_matrix` FlashAttention with a compact `[1, 1, T, T]` block mask.
        - Long flat rows (`T > 1024`): uses zero-mask Metal `flat_soam_attn` / hybrid Steel-prefix +
          Metal `suffix_soam_attn` (available for direct callers; `MLXBackend` routes `> 1024` SOAM
          groups through the 2-pass KV path and `> 512` two-way prompts through `hidden_two_way_single`).
        - Layer `N-1` always uses Split-KV FP32 `readout_attn` strictly on the `R` readout tokens.
        """
        if ids.ndim != 1 or ids.shape[0] < 1:
            raise ValueError(f"MLXMetalForward.hidden_flat expects non-empty 1D ids [T], got shape {tuple(ids.shape)}")
        if ro_idx.ndim != 1 or ro_idx.shape[0] < 1:
            raise ValueError(
                f"MLXMetalForward.hidden_flat expects non-empty 1D ro_idx [R], got shape {tuple(ro_idx.shape)}"
            )
        T = int(ids.shape[0])
        R = int(ro_idx.shape[0])
        if pos.ndim != 1 or pos.shape[0] < T or grp.ndim != 1 or grp.shape[0] < T or seg.ndim != 1 or seg.shape[0] < T:
            raise ValueError(f"MLXMetalForward.hidden_flat expects 1D pos/grp/seg of length >= {T}")
        ro_idx = ro_idx.astype(mx.int32)
        ro_idx = mx.where(ro_idx < 0, ro_idx + T, ro_idx)
        if int(mx.min(ro_idx).item()) < 0 or int(mx.max(ro_idx).item()) >= T:
            raise ValueError(f"MLXMetalForward.hidden_flat: readout index out of range [0, {T})")
        pos_t, grp_t, seg_t = pos[:T], grp[:T], seg[:T]
        h = self.m.embed_tokens(ids)  # [T, D_model]
        x = self._first_norm(h)

        use_steel_flat = (T <= self.STEEL_FLAT_TOKENS)
        flat_mask = None
        if use_steel_flat:
            gi, gj = grp_t[:, None], grp_t[None, :]
            si, sj = seg_t[:, None], seg_t[None, :]
            causal = mx.tril(mx.ones((T, T), dtype=mx.bool_)) & ((sj == 0) | (sj == si))
            if two_way:
                vis = (gi >= 0) & (gj == gi) & (((si == 0) & (sj == 0)) | causal)
            else:
                vis = (gi >= 0) & (gj == gi) & causal
            flat_mask = (vis | mx.eye(T, dtype=mx.bool_))[None, None]

        use_hybrid = (not use_steel_flat and single_group_p is not None and single_group_p > 0
                      and single_group_p < T and sfx_bstart is not None and not two_way)
        P = single_group_p or 0

        for i in range(self.last):
            ly = self.layers[i]
            qkv_raw, qkv_b = ly.proj_qkv(x)
            if use_steel_flat and not (not _is_fp32_proj(qkv_raw, qkv_b) and T <= 8 and T * ly.H > 32 * ly.Hkv):
                q, k, v = mk.qkv_rope(qkv_raw, pos_t, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=True)
                o = scaled_dot_product_attention(q, k, v, cache=None, scale=ly.scale, mask=flat_mask)
                o_2d = o[0].transpose(1, 0, 2).reshape(T, ly.H * ly.D)
            elif use_hybrid:
                q, k, v = mk.qkv_rope(qkv_raw, pos_t, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
                if not _is_fp32_proj(qkv_raw, qkv_b) and P <= 8 and P * ly.H > 32 * ly.Hkv:
                    empty = mx.zeros((1, ly.Hkv, 0, ly.D), dtype=q.dtype)
                    op = ma.past_kv_attn(q[:P][None], k[:P][None], v[:P][None], empty, empty, ly.scale)[0]
                else:
                    qp = q[:P].transpose(1, 0, 2)[None]
                    kp = k[:P].transpose(1, 0, 2)[None]
                    vp = v[:P].transpose(1, 0, 2)[None]
                    op = scaled_dot_product_attention(qp, kp, vp, cache=None, scale=ly.scale,
                                                      mask="causal" if P > 1 else None)[0].transpose(1, 0, 2)
                osfx = ma.suffix_soam_attn(q[P:], k, v, sfx_bstart, P, ly.scale)
                o_2d = mx.concatenate([op, osfx], axis=0).reshape(T, ly.H * ly.D)
            else:
                q, k, v = mk.qkv_rope(qkv_raw, pos_t, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
                bb = blk_bounds if blk_bounds is not None else mx.array([[0, 1]], dtype=mx.int32)
                o_2d = ma.flat_soam_attn(q, k, v, grp_t, seg_t, bb, ly.scale, two_way=two_way).reshape(T, ly.H * ly.D)
            r = ly.o_proj(o_2d)
            h, x2 = mk.add_rmsnorm(h, r, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
            d_raw = ly.mlp_step(x2)
            nxt = self.layers[i + 1]
            h, x = mk.add_rmsnorm(h, d_raw, nxt.in_w, nxt.in_eps, bias=ly.down_proj.bias)
            if i == 0 or (i + 1) % self.ASYNC_EVERY == 0:
                mx.async_eval(h, x)

        # Last layer: K/V for all T tokens, then Split-KV FP32 readout attention ONLY on R readout tokens!
        ly = self.layers[self.last]
        kv_raw, kv_b = ly.proj_kv(x)
        k, v = mk.kv_rope(kv_raw, pos_t, ly.inv_freq, ly.Hkv, ly.D, ly.trad, bias=kv_b, bhd=False)
        h_ro = h[ro_idx]
        x_ro = x[ro_idx]
        pos_ro = pos_t[ro_idx]
        q_raw = ly.q_proj(x_ro)
        q_ro = mk.q_rope(q_raw, pos_ro, ly.inv_freq, ly.H, ly.D, ly.trad, bias=ly.q_proj.bias, bhd=False)
        q_ro, k, v = _align_qkv(q_ro, k, v)
        o_ro = ma.readout_attn(q_ro, k, v, ro_idx, grp_t, seg_t, ly.scale, two_way=two_way).reshape(R, ly.H * ly.D)
        r_ro = ly.o_proj(o_ro)
        h_ro, x2_ro = mk.add_rmsnorm(h_ro, r_ro, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
        d_ro = ly.mlp_step(x2_ro)
        _, out_ro = mk.add_rmsnorm(h_ro, d_ro, self.norm_w, self.norm_eps, bias=ly.down_proj.bias)
        return out_ro

    def hidden_two_way_single(self, ids: mx.array) -> mx.array:
        """Single two-way prompt `[L]` -> final-norm hidden state `[1, D]` at token `L - 1`.

        Uses 100% unmasked Apple Steel FlashAttention (`mask=None`) across layers `0..N-2` (zero
        mask memory even at `L = 4096`) and Split-KV FP32 `readout_attn(..., two_way=True)` on
        layer `N-1` strictly for token `L - 1`.
        """
        if ids.ndim != 1 or ids.shape[0] < 1:
            raise ValueError(
                f"MLXMetalForward.hidden_two_way_single expects non-empty 1D ids [L], got shape {tuple(ids.shape)}"
            )
        L = int(ids.shape[0])
        pos = mx.arange(L, dtype=mx.int32)
        h = self.m.embed_tokens(ids)
        x = self._first_norm(h)

        for i in range(self.last):
            ly = self.layers[i]
            qkv_raw, qkv_b = ly.proj_qkv(x)
            if not _is_fp32_proj(qkv_raw, qkv_b) and L <= 8 and L * ly.H > 32 * ly.Hkv:
                q, k, v = mk.qkv_rope(qkv_raw, pos, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=False)
                zeros = mx.zeros((L,), dtype=mx.int32)
                bb = mx.array([[0, 1]], dtype=mx.int32)
                o_2d = ma.flat_soam_attn(q, k, v, zeros, zeros, bb, ly.scale, two_way=True).reshape(L, ly.H * ly.D)
            else:
                q, k, v = mk.qkv_rope(qkv_raw, pos, ly.inv_freq, ly.H, ly.Hkv, ly.D, ly.trad, bias=qkv_b, bhd=True)
                o = scaled_dot_product_attention(q, k, v, cache=None, scale=ly.scale, mask=None)
                o_2d = o[0].transpose(1, 0, 2).reshape(L, ly.H * ly.D)
            r = ly.o_proj(o_2d)
            h, x2 = mk.add_rmsnorm(h, r, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
            d_raw = ly.mlp_step(x2)
            nxt = self.layers[i + 1]
            h, x = mk.add_rmsnorm(h, d_raw, nxt.in_w, nxt.in_eps, bias=ly.down_proj.bias)
            if i == 0 or (i + 1) % self.ASYNC_EVERY == 0:
                mx.async_eval(h, x)

        ly = self.layers[self.last]
        kv_raw, kv_b = ly.proj_kv(x)
        k, v = mk.kv_rope(kv_raw, pos, ly.inv_freq, ly.Hkv, ly.D, ly.trad, bias=kv_b, bhd=False)
        ro_idx = mx.array([L - 1], dtype=mx.int32)
        h_ro = h[ro_idx]
        x_ro = x[ro_idx]
        q_raw = ly.q_proj(x_ro)
        q_ro = mk.q_rope(q_raw, ro_idx, ly.inv_freq, ly.H, ly.D, ly.trad, bias=ly.q_proj.bias, bhd=False)
        grp = mx.zeros((L,), dtype=mx.int32)
        seg = mx.zeros((L,), dtype=mx.int32)
        q_ro, k, v = _align_qkv(q_ro, k, v)
        o_ro = ma.readout_attn(q_ro, k, v, ro_idx, grp, seg, ly.scale, two_way=True).reshape(1, ly.H * ly.D)
        r_ro = ly.o_proj(o_ro)
        h_ro, x2_ro = mk.add_rmsnorm(h_ro, r_ro, ly.post_w, ly.post_eps, bias=ly.o_proj.bias)
        d_ro = ly.mlp_step(x2_ro)
        _, out_ro = mk.add_rmsnorm(h_ro, d_ro, self.norm_w, self.norm_eps, bias=ly.down_proj.bias)
        return out_ro
