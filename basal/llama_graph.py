"""Pure-Triton Llama / Bielik 3.0 forward for the CUDA graph engine (basal-engine 3.0.1).

Mirrors basal/gemma4_graph.py for LlamaForCausalLM models (Bielik-1.5B nano: 32L GQA-6 biased; Bielik-4.5B mini:
60L GQA-8 biased; Bielik-11B max: 50L GQA-4 unbiased) with zero external CUDA dependencies (pure Triton + PyTorch):

- Native NHD layout [B, L, H, D] for the activations; keys / values are written transposed into GraphBackend's
  [B, Hkv, L, D] buffers.
- Fused Triton layer ops (basal/llama_kernels.py): add_rmsnorm (+FP8), qkv_rope, kv_rope, q_rope, swiglu (+FP8).
- Unified pure-Triton metadata attention (basal/llama_attn.py): D=64/128 tiles for sm_90, sm_100, sm_120/sm_121 (GB10),
  safe non-pow2 GQA (GQA=6 -> HP=2), two_way / prefix_bidir / dual rows (HAS_TW + optional bidir_layers; served:
  basal.json "two_way" with --llama-graph on, 3.0.1 - prefix_bidir / dual are refused by engine.graph_prefix_refused),
  Single-Pass Flat SOAM (forward_flat), Pass-2 Tree (forward_suffix: the root's keys / values concatenated before the
  branches' in every layer, without repeat or a dense mask), and
  Split-KV readout attention on long states.
- Complete last-layer readout slicing: layer N-1 keeps q_proj separate from merged kv_proj (preserving biases on
  1.5B & 4.5B!). Pass 1 with kv_only=True stops immediately after layer N-1's K/V; Plain, Compact, Flat, and Pass 2
  with ro run layer N-1's q_proj, readout attention, o_proj, MLP, and final norm on the R readout rows ONLY.
- Quantization: lossless merged ModelOpt FP8 (LosslessMergedFP8Linear, per-column scale_b, zero weight re-quant),
  pure-Triton 128x128 Block-FP8 and Block-INT8 (all Bielik 3.0 projection dims are multiples of 128), and BF16.
"""
from collections import namedtuple

import torch
import torch.nn.functional as F

from . import blockquant, fp8block, int8block, llama_attn, llama_kernels
from .lean import TreeMask, linear as _lean_linear, _params as _lean_params

LlamaLayerC = namedtuple("LlamaLayerC", "heads kv_heads d eps scale bidir")


def bidir_layers_of(model_dir):
    """Optional `bidir_layers` list from basal.json (None = all layers bidirectional when two_way / prefix_bidir). An
    unreadable basal.json is a ValueError naming it: read as None it meant every layer two-way."""
    import json
    from pathlib import Path
    p = Path(model_dir) / "basal.json"
    if not p.exists():
        return None
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"{p} cannot be read ({type(e).__name__}: {e}): fix or remove it") from e
    if not isinstance(meta, dict):
        raise ValueError(f"{p} must hold a JSON object, not {type(meta).__name__}")
    bl = meta.get("bidir_layers")
    if bl is None and isinstance(meta.get("dual"), dict):
        bl = ((meta["dual"].get("modes") or {}).get("prefix_header") or {}).get("bidir_layers")
    if bl is None:
        return None
    if not isinstance(bl, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in bl):
        raise ValueError(f"{p}: \"bidir_layers\" must be a list of non-negative layer indices, not {bl!r}")
    return bl


def flat_plan(packs, idx, pad_id, T=None, R=None, has_tw=False, max_pos=None):
    """Build host numpy metadata for a single-pass Flat SOAM forward of units `idx`:
    Returns ([ids, pos, start, prq, se, ro] (+ [tw] if has_tw), slots).
    Packs arbitrary mixes of single causal prompts, multi-question SOAM tries, two_way prompts, and prefix_bidir
    units back-to-back in ONE [1, T] row! The padding up to T is one more prompt from position 0, its positions
    wrapped at max_pos (the RoPE table's rows: a model with a context shorter than the padding)."""
    import numpy as np
    A = sum(len(packs[k][0]) for k in idx)
    T = T or A
    ids = np.full((1, T), pad_id, dtype=np.int64)
    pos = np.zeros((1, T), dtype=np.int64)
    start = np.full(T, A, dtype=np.int64)
    prq = np.arange(1, T + 1, dtype=np.int64)
    se = np.full(T, T, dtype=np.int64)
    tw = np.zeros(T, dtype=np.int64) if has_tw else None
    ro, slot, slots, o = [], {}, [], 0
    for k in idx:
        pk = packs[k]
        t, pp, sg, last, par = pk
        m = len(t)
        ids[0, o: o + m] = t
        pos[0, o: o + m] = pp
        start[o: o + m] = o
        is_tw = bool(getattr(pk, "two_way", False))
        bidir = int(getattr(pk, "bidir", 0))
        if len(par) > 1:
            sg_a = np.asarray(sg)
            P = int(np.searchsorted(sg_a, 1))
            prq[o + P: o + m] = o + P
            if bidir > 0:
                bp = min(bidir, P)
                prq[o: o + bp] = o + bp
                if tw is not None:
                    tw[o: o + bp] = o + bp
            sub = np.searchsorted(sg_a, np.arange(len(par)), "right")
            for b in range(len(par) - 1, 0, -1):
                sub[par[b]] = max(sub[par[b]], sub[b])
            se[o: o + m] = o + sub[sg_a]
            for r in range(1, len(par)):
                if par[r] < 0:  # another root (prompts of the group that begin with another token): its tokens see
                    # none of the keys before it, which the kernel reads up to prq without checking se
                    s = int(np.searchsorted(sg_a, r))
                    start[o + s: o + sub[r]] = o + s
                    prq[o + s: o + sub[r]] = o + s
        else:
            se[o: o + m] = o + m
            if is_tw:
                prq[o: o + m] = o + m
                if tw is not None:
                    tw[o: o + m] = o + m
            elif bidir > 0:
                bp = min(bidir, m)
                prq[o: o + bp] = o + bp
                if tw is not None:
                    tw[o: o + bp] = o + bp
        for i in last:
            slots.append(slot.setdefault(o + i, len(ro)))
            if slots[-1] == len(ro):
                ro.append(o + i)
        o += m
    pos[0, A:] = np.arange(T - A) % max_pos if max_pos else np.arange(T - A)
    h_ro = np.zeros(R or len(ro), dtype=np.int64)
    h_ro[: len(ro)] = ro
    tensors = [ids, pos, start, prq, se, h_ro] + ([tw] if tw is not None else [])
    return tensors, slots


def is_llama(model):
    """True for a standard LlamaForCausalLM decoder with LlamaDecoderLayer / LlamaAttention / LlamaMLP / SiLU."""
    mm = getattr(model, "model", None)
    layers = getattr(mm, "layers", None)
    if not layers:
        return False
    uba = getattr(model.config, "use_bidirectional_attention", None)
    return (all(type(layer).__name__ == "LlamaDecoderLayer"
                and type(layer.self_attn).__name__ == "LlamaAttention"
                and type(layer.mlp).__name__ == "LlamaMLP" for layer in layers)
            and getattr(model.config, "hidden_act", "silu") == "silu"
            and not getattr(model.config, "sliding_window", None)
            and getattr(model.config, "is_causal", True) is not False
            and uba != "all" and uba is not True)


def _params(m):
    """Extract linear module tensors for functional execution in compiled layers."""
    if isinstance(m, llama_kernels.LosslessMergedFP8Linear):
        return ("mfp8", m.weight, m.weight_scale_col, m.input_scale, m.bias)
    return _lean_params(m)


def _linear(x, p):
    """Dispatch BF16 / FP32, ModelOpt FP8, LosslessMergedFP8, Block-FP8, Block-INT8, or NVFP4 linear."""
    if isinstance(p, tuple) and len(p) == 5 and p[0] == "mfp8":
        from .engine import FP8_FAST_ACCUM, fp8_cast
        _, w, ws_col, xs, b = p
        shape, dt = x.shape, x.dtype
        x2 = x.reshape(-1, shape[-1])
        q = fp8_cast(x2, xs)
        return _linear_mfp8_q(q, w, ws_col, xs, b, dt, shape, FP8_FAST_ACCUM[0])
    return _lean_linear(x, p)


def _linear_mfp8_q(q2, w, ws_col, xs, b, dt, shape, fast_accum):
    m = q2.shape[0]
    if m == 0:
        return q2.new_empty((*shape[:-1], w.shape[0]), dtype=dt)
    if q2.is_cuda and dt == torch.bfloat16:
        if m % 16:
            q2 = F.pad(q2.view(torch.uint8), (0, 0, 0, -m % 16)).view(torch.float8_e4m3fn)
        sa = xs.reshape(1, 1).expand(q2.shape[0], 1).contiguous()
        y = torch._scaled_mm(q2, w.t(), scale_a=sa, scale_b=ws_col,
                             bias=None if b is None else b.to(dt), out_dtype=dt,
                             use_fast_accum=fast_accum)[:m]
    else:
        y = (q2.float() * xs) @ (w.float() * ws_col.t()).t()
        y = (y if b is None else y + b.float()).to(dt)
    return y.reshape(*shape[:-1], w.shape[0])


def _linear_q_fp8(q_fp8, p, dt):
    """Run an already-quantized FP8 activation through FP8Linear or LosslessMergedFP8Linear."""
    from .engine import FP8_FAST_ACCUM
    shape = q_fp8.shape
    q2 = q_fp8.reshape(-1, shape[-1])
    if len(p) == 5 and p[0] == "mfp8":
        _, w, ws_col, xs, b = p
        return _linear_mfp8_q(q2, w, ws_col, xs, b, dt, shape, FP8_FAST_ACCUM[0])
    w, ws, xs, b = p
    m = q2.shape[0]
    if m == 0:
        return q2.new_empty((*shape[:-1], w.shape[0]), dtype=dt)
    if q2.is_cuda:
        if m % 16:
            q2 = F.pad(q2.view(torch.uint8), (0, 0, 0, -m % 16)).view(torch.float8_e4m3fn)
        if dt == torch.float32 and b is not None:
            y = torch._scaled_mm(q2, w.t(), scale_a=xs, scale_b=ws, out_dtype=torch.float32,
                                 use_fast_accum=FP8_FAST_ACCUM[0])[:m] + b.float()
        else:
            y = torch._scaled_mm(q2, w.t(), scale_a=xs, scale_b=ws,
                                 bias=None if b is None else b.to(dt), out_dtype=dt,
                                 use_fast_accum=FP8_FAST_ACCUM[0])[:m]
    else:
        y = (q2.float() * xs) @ (w.float() * ws).t()
        y = (y if b is None else y + b.float()).to(dt)
    return y.reshape(*shape[:-1], w.shape[0])


def _static_fp8_input_scale(p):
    """Return static FP8 input_scale tensor if `p` is FP8Linear or LosslessMergedFP8Linear, else None."""
    if isinstance(p, tuple):
        if len(p) == 5 and p[0] == "mfp8":
            return p[3]
        if len(p) == 4:
            return p[2]
    return None


def _attend_nhd(q, k, v, scale, meta):
    """Attention on NHD tensors q [B, Lq, H, D], k / v [B, Lk, Hkv, D] -> [B, Lq, H * D].
    Passes zero-copy transposed views [B, H, L, D] (16-aligned strides) directly to llama_attn."""
    B, Lq, H, D = q.shape
    o = llama_attn.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale, **meta)
    return o.reshape(B, Lq, H * D)


def _layer_step(h, res, P, C, cos, sin, kb, vb, pk, pv, meta):
    """Full decoder layer (layers 0 .. N - 2) in NHD layout with fused Triton ops."""
    dt = h.dtype
    qkv_p = P.get("qkv")
    xs1 = _static_fp8_input_scale(qkv_p) if qkv_p is not None else None
    if xs1 is not None:
        h, x_q = llama_kernels.add_rmsnorm_fp8(h, res, P["ln1"], C.eps, xs1)
        qkv = _linear_q_fp8(x_q, qkv_p, dt)
        q, k, v = llama_kernels.qkv_rope(qkv, cos, sin, C.heads, C.kv_heads, C.d)
    else:
        h, x = llama_kernels.add_rmsnorm(h, res, P["ln1"], C.eps)
        if qkv_p is not None:
            qkv = _linear(x, qkv_p)
            q, k, v = llama_kernels.qkv_rope(qkv, cos, sin, C.heads, C.kv_heads, C.d)
        else:
            q_raw, k_raw, v_raw = _linear(x, P["q"]), _linear(x, P["k"]), _linear(x, P["v"])
            q = llama_kernels.q_rope(q_raw, cos, sin, C.heads, C.d)
            k, v = llama_kernels.kv_rope(torch.cat([k_raw, v_raw], -1), cos, sin, C.kv_heads, C.d)
    if kb is not None:
        # kb / vb are [B, Hkv, L, D] (GraphBackend's KV layout); store transposed view
        kb.copy_(k.transpose(1, 2))
        vb.copy_(v.transpose(1, 2))
    if pk is not None:
        # Pass 2: prefix is [B, Hkv, P, D]; attend over prefix + own keys without dense mask!
        k_all = torch.cat([pk.transpose(1, 2), k], dim=1)
        v_all = torch.cat([pv.transpose(1, 2), v], dim=1)
        a = _attend_nhd(q, k_all, v_all, C.scale, meta)
    else:
        a = _attend_nhd(q, k, v, C.scale, meta)
    attn_out = _linear(a, P["o"])
    gu_p = P.get("gu")
    xs2 = _static_fp8_input_scale(gu_p) if gu_p is not None else None
    if xs2 is not None:
        h, x2_q = llama_kernels.add_rmsnorm_fp8(h, attn_out, P["ln2"], C.eps, xs2)
        gu = _linear_q_fp8(x2_q, gu_p, dt)
    else:
        h, x2 = llama_kernels.add_rmsnorm(h, attn_out, P["ln2"], C.eps)
        if gu_p is not None:
            gu = _linear(x2, gu_p)
        else:
            gu = torch.cat([_linear(x2, P["gate"]), _linear(x2, P["up"])], -1)
    down_p = P["down"]
    xs_d = _static_fp8_input_scale(down_p)
    if xs_d is not None:
        mid_q = llama_kernels.swiglu_fp8(gu, xs_d)
        mlp_out = _linear_q_fp8(mid_q, down_p, dt)
    elif isinstance(down_p, tuple) and len(down_p) == 3 and down_p[0].dtype == torch.float8_e4m3fn and (gu.shape[-1] // 2) % 128 == 0:
        # Pure-Triton fused SwiGLU + 1x128 block-FP8 activation quant -> block GEMM!
        mid_q, mid_s = llama_kernels.swiglu_fp8_block(gu)
        w, ws, b = down_p
        if b is not None:
            y = (fp8block.gemm(mid_q.reshape(-1, mid_q.shape[-1]), mid_s, w, ws, torch.float32) + b.float()).to(dt)
        else:
            y = fp8block.gemm(mid_q.reshape(-1, mid_q.shape[-1]), mid_s, w, ws, dt)
        mlp_out = y.reshape(*gu.shape[:-1], w.shape[0])
    else:
        mlp_out = _linear(llama_kernels.swiglu(gu), down_p)
    return h, mlp_out


def _last_layer_kv(h, res, P, C, cos, sin, kb, vb, pk, pv):
    """Last layer (N - 1) pre-attention: compute updated residual `h`, normalized `x`, and K/V for all tokens."""
    h, x = llama_kernels.add_rmsnorm(h, res, P["ln1"], C.eps)
    if "kv" in P:
        k, v = llama_kernels.kv_rope(_linear(x, P["kv"]), cos, sin, C.kv_heads, C.d)
    else:
        k, v = llama_kernels.kv_rope(torch.cat([_linear(x, P["k"]), _linear(x, P["v"])], -1), cos, sin, C.kv_heads, C.d)
    if kb is not None:
        kb.copy_(k.transpose(1, 2))
        vb.copy_(v.transpose(1, 2))
    if pk is not None:
        k = torch.cat([pk.transpose(1, 2), k], dim=1)
        v = torch.cat([pv.transpose(1, 2), v], dim=1)
    return h, x, k, v


def _last_layer_readout(h_ro, x_ro, k, v, P, C, cos_ro, sin_ro, meta, norm_w):
    """Last layer (N - 1) readout-only execution: Q_proj, RoPE(Q), readout attention, O_proj, MLP, and final norm
    on the R readout rows ONLY!"""
    dt = h_ro.dtype
    q = llama_kernels.q_rope(_linear(x_ro, P["q"]), cos_ro, sin_ro, C.heads, C.d)
    a = _attend_nhd(q, k, v, C.scale, meta)
    attn_out = _linear(a, P["o"])
    h_ro, x2 = llama_kernels.add_rmsnorm(h_ro, attn_out, P["ln2"], C.eps)
    if "gu" in P:
        gu = _linear(x2, P["gu"])
    else:
        gu = torch.cat([_linear(x2, P["gate"]), _linear(x2, P["up"])], -1)
    down_p = P["down"]
    xs_d = _static_fp8_input_scale(down_p)
    if xs_d is not None:
        mlp_out = _linear_q_fp8(llama_kernels.swiglu_fp8(gu, xs_d), down_p, dt)
    else:
        mlp_out = _linear(llama_kernels.swiglu(gu), down_p)
    _, out = llama_kernels.add_rmsnorm(h_ro, mlp_out, norm_w, C.eps)
    return out


class LlamaGraph:
    """Pure-Triton Llama / Bielik 3.0 execution engine for GraphBackend."""

    def __init__(self, model, compile=False, merge=True, fp8=None, fp8_bf16_layers=2, bidir_layers=None,
                 stream=None, deterministic=False):
        from .engine import noncausal_reason_cfg
        if why_nc := noncausal_reason_cfg(model.config):
            raise ValueError(f"LlamaGraph supports causal attention only ({why_nc} is unsupported; "
                             "serve this model with --mode eager)")
        if not is_llama(model):
            raise ValueError("LlamaGraph requires a standard LlamaForCausalLM decoder with SiLU MLP")
        self.lm = model.model
        self.cfg = cfg = model.config
        self.layers = list(self.lm.layers[: cfg.num_hidden_layers])
        n = len(self.layers)
        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.eps = cfg.rms_norm_eps
        self.scale = self.d ** -0.5
        self.kv_shapes = [(self.Hkv, self.d)] * n
        self.softcap = None
        self.last_idx = n - 1
        # Per-layer bidirectional flag (None = all layers participate when tw/twl is passed)
        if bidir_layers is None:
            self.bidir_layer = [True] * n
        else:
            bset = set(bidir_layers)
            self.bidir_layer = [i in bset for i in range(n)]
        # Precompute fp32 RoPE cos/sin tables up to max_position_embeddings
        dev = self.lm.embed_tokens.weight.device
        dt = self.lm.embed_tokens.weight.dtype
        rope = self.lm.rotary_emb
        max_pos = getattr(cfg, "max_position_embeddings", 32768)
        f = torch.outer(torch.arange(max_pos, device=dev, dtype=torch.float32), rope.inv_freq.float().to(dev))
        e = torch.cat([f, f], -1)
        s = getattr(rope, "attention_scaling", 1.0)
        self.cos = (e.cos() * s).to(dt)
        self.sin = (e.sin() * s).to(dt)
        self.qkv, self.kv_last, self.gu = {}, None, {}
        if stream is None:
            self.merged = self._merge() if merge else 0
            self.fp8 = self._quant_block(fp8_bf16_layers, int8=fp8 == "int8") if fp8 in ("block", "int8") else 0
        else:
            self.merged = self.fp8 = 0
            for i, layer in enumerate(self.layers):
                layer.to(stream)
                self.merged += self._merge([i]) if merge else 0
                if fp8 in ("block", "int8"):
                    self.fp8 += self._quant_block(fp8_bf16_layers, [i], int8=fp8 == "int8")
        self.args = self._layer_args()
        if dev.type == "cuda":
            llama_attn.prepare()
            llama_kernels.prepare()
        self.compiled = bool(compile)
        if self.compiled:
            from .engine import compile_llama
            fk = llama_kernels.fp8_rows_cache_key()
            self.step_fn = compile_llama(_layer_step, dynamic=True, deterministic=deterministic, extra_key=fk)
            self.last_kv_fn = compile_llama(_last_layer_kv, dynamic=True, deterministic=deterministic, extra_key=fk)
            self.last_ro_fn = compile_llama(_last_layer_readout, dynamic=True, deterministic=deterministic, extra_key=fk)
        else:
            self.step_fn = _layer_step
            self.last_kv_fn = _last_layer_kv
            self.last_ro_fn = _last_layer_readout

    @staticmethod
    def _fuse_plain(mods):
        """Merge plain nn.Linear modules preserving optional biases (Bielik 1.5B & 4.5B have bias=True)."""
        w, sizes = blockquant.fuse(mods)
        if all(m.bias is None for m in mods):
            b = None
        elif any(m.bias is None for m in mods):
            raise ValueError("cannot fuse biased and unbiased linear modules together")
        else:
            b = torch.cat([m.bias.detach() for m in mods])
            for m, part in zip(mods, b.split(sizes)):
                m.bias = torch.nn.Parameter(part, requires_grad=False)
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device="meta", dtype=w.dtype)
        lin.weight = torch.nn.Parameter(w, requires_grad=False)
        if b is not None:
            lin.bias = torch.nn.Parameter(b, requires_grad=False)
        return lin, sizes

    @torch.no_grad()
    def _merge(self, layers=None):
        """Merge projections per layer:
        - Layers 0 .. N-2: q/k/v -> qkv_proj, gate/up -> gate_up_proj
        - Last layer N-1: k/v -> kv_proj (q_proj stays separate for readout-only slicing!), gate/up -> gate_up_proj
        Supports plain BF16/FP32 linears (with or without biases) AND ModelOpt FP8Linear (lossless per-column merge)."""
        from .engine import FP8Linear

        def can_plain(mods):
            return (all(type(x) is torch.nn.Linear for x in mods)
                    and len({x.weight.dtype for x in mods}) == 1
                    and len({x.bias is None for x in mods}) == 1)

        def merge_group(mods):
            if can_plain(mods):
                return self._fuse_plain(mods)
            if all(isinstance(x, FP8Linear) for x in mods):
                m = llama_kernels.LosslessMergedFP8Linear.from_fp8_linears(mods)
                if m is not None:
                    return m, [x.out_features for x in mods]
            return None

        n = 0
        for i in (range(len(self.layers)) if layers is None else layers):
            layer = self.layers[i]
            a, m = layer.self_attn, layer.mlp
            did = False
            if i == self.last_idx:
                res = merge_group([a.k_proj, a.v_proj])
                if res is not None:
                    self.kv_last = res
                    did = True
            else:
                res = merge_group([a.q_proj, a.k_proj, a.v_proj])
                if res is not None:
                    self.qkv[i] = res
                    did = True
            res_gu = merge_group([m.gate_proj, m.up_proj])
            if res_gu is not None:
                self.gu[i] = res_gu
                did = True
            n += int(did)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n

    @torch.no_grad()
    def _quant_block(self, keep=2, layers=None, int8=False):
        """Pure-Triton 128x128 Block-FP8 (or Block-INT8) quantization for Llama layers (preserving biases on 1.5B/4.5B).
        Every Bielik 3.0 projection dimension (1536, 2048, 4096, 256, 1024, 8960, 11008, 14336) is a multiple of 128."""
        cls = int8block.Int8BlockLinear if int8 else fp8block.BlockFP8Linear
        idxs = range(len(self.layers)) if layers is None else layers
        dev = next((p.device for i in idxs for p in self.layers[i].parameters()), self.lm.embed_tokens.weight.device)
        if int8:
            int8block.build()
        else:
            fp8block.FORMAT.build()  # pure Triton (no FlashInfer dependency required)
            fp8block.sm90(dev)  # which GEMM the layers run (FlashInfer's on Hopper), decided before they are compiled
        n = 0

        def ok_merged(pair):
            return pair is not None and blockquant.fits(pair[0]) and all(k % blockquant.BLOCK == 0 for k in pair[1])

        def quant_merged(lin, sizes, mod, names):
            f, o = cls.of(lin), 0
            for name, k in zip(names, sizes):
                setattr(mod, name, f.part(o, k))
                o += k
            return f

        for i in idxs:
            if i < keep or i >= len(self.layers) - keep:
                continue
            layer = self.layers[i]
            a, m = layer.self_attn, layer.mlp
            if i == self.last_idx:
                if ok_merged(self.kv_last):
                    self.kv_last = (quant_merged(self.kv_last[0], self.kv_last[1], a, ["k_proj", "v_proj"]),
                                    self.kv_last[1])
                    n += 1
                elif self.kv_last is None:
                    for name in ("k_proj", "v_proj"):
                        if blockquant.fits(getattr(a, name)):
                            setattr(a, name, cls.of(getattr(a, name)))
                            n += 1
                if blockquant.fits(a.q_proj):
                    a.q_proj = cls.of(a.q_proj)
                    n += 1
            elif ok_merged(self.qkv.get(i)):
                self.qkv[i] = (quant_merged(self.qkv[i][0], self.qkv[i][1], a, ["q_proj", "k_proj", "v_proj"]),
                               self.qkv[i][1])
                n += 1
            elif i not in self.qkv:
                for name in ("q_proj", "k_proj", "v_proj"):
                    if blockquant.fits(getattr(a, name)):
                        setattr(a, name, cls.of(getattr(a, name)))
                        n += 1
            if ok_merged(self.gu.get(i)):
                self.gu[i] = (quant_merged(self.gu[i][0], self.gu[i][1], m, ["gate_proj", "up_proj"]), self.gu[i][1])
                n += 1
            elif i not in self.gu:
                for name in ("gate_proj", "up_proj"):
                    if blockquant.fits(getattr(m, name)):
                        setattr(m, name, cls.of(getattr(m, name)))
                        n += 1
            for mod, name in ((a, "o_proj"), (m, "down_proj")):
                if blockquant.fits(getattr(mod, name)):
                    setattr(mod, name, cls.of(getattr(mod, name)))
                    n += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return n

    def _layer_args(self):
        out = []
        for i, layer in enumerate(self.layers):
            a, m = layer.self_attn, layer.mlp
            P = dict(ln1=layer.input_layernorm.weight, ln2=layer.post_attention_layernorm.weight,
                     o=_params(a.o_proj), down=_params(m.down_proj))
            if i == self.last_idx:
                P["q"] = _params(a.q_proj)
                if self.kv_last is not None:
                    P["kv"] = _params(self.kv_last[0])
                else:
                    P["k"], P["v"] = _params(a.k_proj), _params(a.v_proj)
            elif i in self.qkv:
                P["qkv"] = _params(self.qkv[i][0])
            else:
                P["q"], P["k"], P["v"] = _params(a.q_proj), _params(a.k_proj), _params(a.v_proj)
            if i in self.gu:
                P["gu"] = _params(self.gu[i][0])
            else:
                P["gate"], P["up"] = _params(m.gate_proj), _params(m.up_proj)
            out.append((P, LlamaLayerC(self.H, self.Hkv, self.d, self.eps, self.scale, self.bidir_layer[i])))
        return out

    def _rope_for(self, pos):
        """pos [B, L] -> (cos [B, L, D], sin [B, L, D])."""
        return self.cos[pos], self.sin[pos]

    def _run_core(self, ids, pos, meta_all, meta_ro, kv=None, prefix=None, ro=None, between=None,
                  compiled=True, kv_only=False, tw=None):
        """Unified forward core for plain, flat, compact, and pass-2 suffix execution."""
        use_c = compiled and self.compiled and between is None
        step = self.step_fn if use_c else _layer_step
        last_kv = self.last_kv_fn if use_c else _last_layer_kv
        last_ro = self.last_ro_fn if use_c else _last_layer_readout
        h = self.lm.embed_tokens(ids)
        res = None
        cos, sin = self._rope_for(pos)
        for i in range(self.last_idx):
            if between is not None:
                between(i)
            P, C = self.args[i]
            kb, vb = kv[i] if kv is not None else (None, None)
            pk, pv = prefix[i] if prefix is not None else (None, None)
            m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
            h, res = step(h, res, P, C, cos, sin, kb, vb, pk, pv, m)
        # Last layer (N - 1): K/V on all tokens, then early-stop (Pass 1 kv_only) or readout-only slicing!
        if between is not None:
            between(self.last_idx)
        P, C = self.args[self.last_idx]
        kb, vb = kv[self.last_idx] if kv is not None else (None, None)
        pk, pv = prefix[self.last_idx] if prefix is not None else (None, None)
        h, x, k, v = last_kv(h, res, P, C, cos, sin, kb, vb, pk, pv)
        if kv_only:
            return None
        if ro is not None:
            g = ro[:, :, None]
            h_ro = h.gather(1, g.expand(-1, -1, h.shape[-1]))
            x_ro = x.gather(1, g.expand(-1, -1, x.shape[-1]))
            cos_ro = cos.gather(1, g.expand(-1, -1, cos.shape[-1]))
            sin_ro = sin.gather(1, g.expand(-1, -1, sin.shape[-1]))
            m_ro = dict(meta_ro, qi=ro, tw=tw) if (tw is not None and C.bidir) else dict(meta_ro, qi=ro)
            return last_ro(h_ro, x_ro, k, v, P, C, cos_ro, sin_ro, m_ro, self.lm.norm.weight)
        m_full = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
        return last_ro(h, x, k, v, P, C, cos, sin, m_full, self.lm.norm.weight)

    @torch.no_grad()
    def forward(self, ids, kv=None, ro=None, between=None, compiled=True, twl=None, kv_only=False):
        """Plain rows [B, L] from position 0: causal, two_way, or prefix_bidir (twl [B]: last bidir token, -1 = causal).
        kv_only=True (Pass 1 root): fills kv[0..N-1] and skips layer N-1 Q/Attn/O/MLP/norm!
        ro [B, R]: readout positions -> [B, R, D] (None -> [B, L, D])."""
        B, L = ids.shape
        if L > self.cos.shape[0]:
            raise ValueError(f"LlamaGraph.forward: sequence length {L} exceeds RoPE table size {self.cos.shape[0]}")
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        tw = (twl + 1).clamp(min=0) if twl is not None else None
        meta_all = {}
        meta_ro = {"splitk": True}
        return self._run_core(ids, pos, meta_all, meta_ro, kv=kv, ro=ro, between=between,
                              compiled=compiled, kv_only=kv_only, tw=tw)

    @torch.no_grad()
    def forward_flat(self, ids, pos, start, prq, se, ro, tw=None, between=None, compiled=True):
        """Single-Pass Flat SOAM: arbitrary single prompts, multi-question prefix tries, two_way, and prefix_bidir
        units packed back-to-back in ONE row [1, T] -> [R, D] at readout indices ro [R].
        Weights are read ONCE from HBM; zero KV copy; last-layer Q/Attn/O/MLP run on R readout rows ONLY!"""
        meta_all = dict(start=start, pr=prq, se=se)
        meta_ro = dict(start=start, pr=prq, se=se, splitk=True)
        out = self._run_core(ids, pos, meta_all, meta_ro, ro=ro[None], between=between, compiled=compiled, tw=tw)
        return out[0]

    @torch.no_grad()
    def forward_compact(self, ids, pos, cu, ro, compiled=True):
        """Compact single prompts packed back-to-back in [1, T] (cu: cumulative lengths) -> [R, D] at ro [R]."""
        T = ids.shape[1]
        doc = torch.bucketize(torch.arange(T, device=ids.device), cu[1:], right=True)
        start = cu[doc].long()
        meta_all = dict(start=start)
        meta_ro = dict(start=start, splitk=True)
        out = self._run_core(ids, pos, meta_all, meta_ro, ro=ro[None], compiled=compiled)
        return out[0]

    @torch.no_grad()
    def forward_suffix(self, ids, mask, pos, prefix, ro=None, compiled=True, kv=None):
        """Pass 2 over cached root KV: ids [B, S], mask = TreeMask(pr, s, anc), pos [B, S],
        prefix = per-layer (K, V) [B, Hkv, P, D] -> [B, R, D] at ro [B, R] (or [B, S, D] when ro is None)."""
        if not isinstance(mask, TreeMask):
            raise ValueError("LlamaGraph.forward_suffix expects a TreeMask (zero dense masks)")
        nr = prefix[0][0].shape[2]
        meta = dict(nr=nr, pr=mask.pr, sb=mask.s, anc=mask.anc)
        return self._run_core(ids, pos, meta, meta, kv=kv, prefix=prefix, ro=ro, compiled=compiled)
