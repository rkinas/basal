"""High-performance GPU Graph Engines for VarLoop (basal-cortex) looped transformers (basal-engine 3.0.3):

1. VarLoopLlamaGraph (Bielik-4.5B: 60L = 15 + (15 + 15) * T + 15, biased GQA-8):
   - Reuses basal/llama_attn.py (pure-Triton metadata attention: plain causal, two_way, Single-Pass Flat SOAM
     forward_flat, Pass-2 Tree forward_suffix, Split-KV readout) and basal/llama_kernels.py (fused add_rmsnorm,
     qkv_rope, kv_rope, q_rope, swiglu, lossless merged FP8, 128x128 Block-FP8 / Block-INT8).
   - Fused cross-loop gates (basal/varloop_kernels.py): 1-GEMM-per-pass FP32 reader scoring across all 4*n_core
     channels, batched bmm for q/k/v gates, fused mix+RMSNorm kernels, zero extra weight copies (Pass 1 uses merged
     qkv_proj; Pass t>=2 uses zero-copy q/k/v views of the same weight!).
   - Quantization safeguard: when body weights are quantized (Block-FP8 / Block-INT8), ALL Coda layers AND
     varloop_gates remain in BF16!
   - Complete last-layer Coda readout slicing + independent per-pass logical KV cache (L_pre + T * L_core + L_coda)
     + Coda-Lens adaptive early exit (exit_tau) with batch compaction!

2. VarLoopGemma4Graph (Gemma 4 26B-A4B-it: 30L = 6 + (9 + 9) * T + 6, 128-expert MoE):
   - Zero-sync 128-expert grouped GEMM (torch._grouped_mm via varloop_kernels.grouped_moe_forward) replacing
     transformers' 128-iteration Python loop!
   - Fast sliding_attention (window=1024 causal) + full_attention (two_way / causal) + final_logit_softcapping=30.0.
   - Fused cross-loop gates (1-GEMM-per-pass reader scoring, fused Gemma FF gate producing x_ff + pre_ff_ln1 +
     pre_ff_ln2 in one Triton pass!).
   - Quantization safeguard: optional 128x128 Block-FP8 / Block-INT8 on Prelude + Core dense projections keeping
     Coda layers (24..29) and varloop_gates in BF16!
   - Independent per-pass logical KV cache (30/48/66 slots) + last-layer Coda readout slicing + Coda-Lens early exit!
"""
from collections import namedtuple

import torch
import torch.nn.functional as F

from . import blockquant, fp8block, int8block, llama_attn, llama_kernels, varloop as vl, varloop_kernels as vk
from .lean import TreeMask
from .llama_graph import (LlamaLayerC, _attend_nhd, _last_layer_kv, _last_layer_readout, _layer_step, _linear,
                          _linear_q_fp8, _params, _static_fp8_input_scale, is_llama)
from .readout import CodeReadout


def _vl_params(m):
    if isinstance(m, vk.RowFP8Linear):
        return ("rfp8", m.weight, m.weight_scale, m.bias)
    return _params(m)


def _is_rfp8(p):
    return isinstance(p, tuple) and len(p) == 4 and p[0] == "rfp8"


def _vl_linear(x, p):
    if _is_rfp8(p):
        _, w_q, w_s, b = p
        q, s = vk.quant_rowfp8(x)
        return vk.rowfp8_mm(q, s, w_q, w_s, b, x.dtype, x.numel() // x.shape[-1], (*x.shape[:-1], w_q.shape[0]))
    return _linear(x, p)


def _llama_plain_step(h, res, P, C, cos, sin, kb, vb, pk, pv, meta):
    """Full Llama layer (Prelude / Pass 1 / Coda) with fused Triton + cuBLAS Rowwise-FP8 when quantized."""
    qkv_p = P.get("qkv")
    if not (_is_rfp8(qkv_p) or _is_rfp8(P.get("gu")) or _is_rfp8(P["o"]) or _is_rfp8(P["down"])):
        return _layer_step(h, res, P, C, cos, sin, kb, vb, pk, pv, meta)
    dt = h.dtype
    shape = h.shape
    M = h.numel() // shape[-1]
    if _is_rfp8(qkv_p):
        h, x_q, x_s = vk.add_rmsnorm_rowfp8(h, res, P["ln1"], C.eps)
        _, w_q, w_s, b = qkv_p
        qkv = vk.rowfp8_mm(x_q, x_s, w_q, w_s, b, dt, M, (*shape[:-1], w_q.shape[0]))
        q, k, v = llama_kernels.qkv_rope(qkv, cos, sin, C.heads, C.kv_heads, C.d)
    else:
        h, x = llama_kernels.add_rmsnorm(h, res, P["ln1"], C.eps)
        if qkv_p is not None:
            q, k, v = llama_kernels.qkv_rope(_vl_linear(x, qkv_p), cos, sin, C.heads, C.kv_heads, C.d)
        else:
            q = llama_kernels.q_rope(_vl_linear(x, P["q"]), cos, sin, C.heads, C.d)
            k = llama_kernels.q_rope(_vl_linear(x, P["k"]), cos, sin, C.kv_heads, C.d)
            v = _vl_linear(x, P["v"]).view(*shape[:2], C.kv_heads, C.d)
    if kb is not None:
        kb.copy_(k.transpose(1, 2))
        vb.copy_(v.transpose(1, 2))
    if pk is not None:
        k_all = torch.cat([pk.transpose(1, 2), k], dim=1)
        v_all = torch.cat([pv.transpose(1, 2), v], dim=1)
        a = _attend_nhd(q, k_all, v_all, C.scale, meta)
    else:
        a = _attend_nhd(q, k, v, C.scale, meta)
    attn_out = _vl_linear(a, P["o"])
    gu_p = P.get("gu")
    if _is_rfp8(gu_p):
        h, x2_q, x2_s = vk.add_rmsnorm_rowfp8(h, attn_out, P["ln2"], C.eps)
        _, w_q, w_s, b = gu_p
        gu = vk.rowfp8_mm(x2_q, x2_s, w_q, w_s, b, dt, M, (*shape[:-1], w_q.shape[0]))
    else:
        h, x2 = llama_kernels.add_rmsnorm(h, attn_out, P["ln2"], C.eps)
        gu = _vl_linear(x2, gu_p) if gu_p is not None else torch.cat([_vl_linear(x2, P["gate"]), _vl_linear(x2, P["up"])], -1)
    down_p = P["down"]
    if _is_rfp8(down_p):
        mid_q, mid_s = vk.swiglu_rowfp8(gu)
        _, w_q, w_s, b = down_p
        mlp_out = vk.rowfp8_mm(mid_q, mid_s, w_q, w_s, b, dt, M, (*shape[:-1], w_q.shape[0]))
    else:
        mlp_out = _vl_linear(llama_kernels.swiglu(gu), down_p)
    return h, mlp_out


def _llama_gated_layer_step(h, v2_hat, v3_hat, beta_layer, P, G, C, cos, sin, kb, vb, pk, pv, meta,
                            gates_rank, gate_eps):
    """Core Llama layer on Pass t >= 2: fused 4-channel cross-loop gates BEFORE LayerNorms + NHD Triton attention.
    Supports fused Rowwise-FP8 (cuBLAS _scaled_mm), Block-FP8/INT8, and BF16."""
    shape = h.shape
    B, L, D = shape
    M = B * L
    dt = h.dtype

    # 1. Cross-loop Q/K/V gates + input_layernorm (fused Triton + 2 batched GEMMs)
    beta_qkv = beta_layer[:, :3, :]
    xh, mh = vk.varloop_prep_qkv(h, v2_hat, v3_hat, beta_qkv, gate_eps)
    zx = F.linear(xh, G["w_px_qkv"]).view(M, 3, gates_rank).transpose(0, 1)
    z = zx + torch.bmm(mh, G["w_pm_qkv_t"])
    fg = torch.bmm(z, G["w_kg_qkv_t"])

    if _is_rfp8(P["q"]) and _is_rfp8(P["k"]) and _is_rfp8(P["v"]):
        q_qkv, s_qkv = vk.varloop_mix_rmsnorm_qkv_rowfp8(h, v2_hat, v3_hat, beta_qkv, fg, P["ln1"], C.eps, False)
        _, wq, wsq, bq = P["q"]
        _, wk, wsk, bk = P["k"]
        _, wv, wsv, bv = P["v"]
        q_raw = vk.rowfp8_mm(q_qkv[0], s_qkv[0], wq, wsq, bq, dt, M, (B, L, wq.shape[0]))
        k_raw = vk.rowfp8_mm(q_qkv[1], s_qkv[1], wk, wsk, bk, dt, M, (B, L, wk.shape[0]))
        v_raw = vk.rowfp8_mm(q_qkv[2], s_qkv[2], wv, wsv, bv, dt, M, (B, L, wv.shape[0]))
    else:
        h_qkv = vk.varloop_mix_rmsnorm_qkv(h, v2_hat, v3_hat, beta_qkv, fg, P["ln1"], C.eps, gemma_norm=False)
        q_raw = _vl_linear(h_qkv[0].reshape(shape), P["q"])
        k_raw = _vl_linear(h_qkv[1].reshape(shape), P["k"])
        v_raw = _vl_linear(h_qkv[2].reshape(shape), P["v"])

    # Fused RoPE on Q and K independently; zero-copy view for V (no cat([k, v]) copy!)
    q = llama_kernels.q_rope(q_raw, cos, sin, C.heads, C.d)
    k = llama_kernels.q_rope(k_raw, cos, sin, C.kv_heads, C.d)
    v = v_raw.view(B, L, C.kv_heads, C.d)

    if kb is not None:
        kb.copy_(k.transpose(1, 2))
        vb.copy_(v.transpose(1, 2))
    if pk is not None:
        k_all = torch.cat([pk.transpose(1, 2), k], dim=1)
        v_all = torch.cat([pv.transpose(1, 2), v], dim=1)
        a = _attend_nhd(q, k_all, v_all, C.scale, meta)
    else:
        a = _attend_nhd(q, k, v, C.scale, meta)
    h = h + _vl_linear(a, P["o"])

    # 2. Cross-loop MLP gate + post_attention_layernorm (fused Triton + optional RowFP8 quant)
    beta_m = beta_layer[:, 3, :]
    xm = vk.varloop_prep_mlp(h, v2_hat, v3_hat, beta_m, gate_eps)
    z_m = F.linear(xm, G["w_p_mlp"])
    fg_m = F.linear(z_m, G["w_kg_mlp"])
    gu_p = P.get("gu")
    if _is_rfp8(gu_p):
        h_mlp_q, h_mlp_s = vk.varloop_mix_rmsnorm_mlp_rowfp8(h, v2_hat, v3_hat, beta_m, fg_m, P["ln2"], C.eps, False)
        _, w_q, w_s, b = gu_p
        gu = vk.rowfp8_mm(h_mlp_q, h_mlp_s, w_q, w_s, b, dt, M, (B, L, w_q.shape[0]))
    else:
        h_mlp = vk.varloop_mix_rmsnorm_mlp(h, v2_hat, v3_hat, beta_m, fg_m, P["ln2"], C.eps, gemma_norm=False)
        if gu_p is not None:
            gu = _vl_linear(h_mlp, gu_p)
        else:
            gu = torch.cat([_vl_linear(h_mlp, P["gate"]), _vl_linear(h_mlp, P["up"])], dim=-1)
    down_p = P["down"]
    xs_d = _static_fp8_input_scale(down_p)
    if _is_rfp8(down_p):
        mid_q, mid_s = vk.swiglu_rowfp8(gu)
        _, w_q, w_s, b = down_p
        mlp_out = vk.rowfp8_mm(mid_q, mid_s, w_q, w_s, b, dt, M, (B, L, w_q.shape[0]))
    elif xs_d is not None:
        mlp_out = _linear_q_fp8(llama_kernels.swiglu_fp8(gu, xs_d), down_p, dt)
    elif (isinstance(down_p, tuple) and len(down_p) == 3 and down_p[0].dtype == torch.float8_e4m3fn
          and (gu.shape[-1] // 2) % 128 == 0):
        mid_q, mid_s = llama_kernels.swiglu_fp8_block(gu)
        w, ws, b = down_p
        y = fp8block.gemm(mid_q.reshape(-1, mid_q.shape[-1]), mid_s, w, ws, dt)
        if b is not None:
            y = y + b.to(dt)
        mlp_out = y.reshape(*gu.shape[:-1], w.shape[0])
    else:
        mlp_out = _vl_linear(llama_kernels.swiglu(gu), down_p)
    return h + mlp_out


class VarLoopLlamaGraph:
    """Pure-Triton VarLoop Llama / Bielik-4.5B GPU Graph Engine (basal-engine 3.0.3).

    Drop-in compatible with GraphBackend's LlamaGraph interface (`forward`, `forward_flat`, `forward_compact`,
    `forward_suffix`) plus Coda-Lens early exit (`forward_with_exit`, `forward_flat_with_exit`).
    """

    def __init__(self, model, model_dir, num_passes: int | None = None, exit_tau: float | None = None,
                 compile: bool = False, merge: bool = True, fp8=None, fp8_bf16_layers: int = 2,
                 bidir_layers=None, stream=None, deterministic: bool = False):
        if not is_llama(model):
            raise ValueError("VarLoopLlamaGraph requires a standard LlamaForCausalLM decoder with SiLU MLP")
        self.cfg_vl = vl.load_varloop_config(model_dir)
        self.lm = model.model
        self.cfg = cfg = model.config
        self.layers = list(self.lm.layers[: cfg.num_hidden_layers])
        n = len(self.layers)
        if self.cfg_vl.n_total != n:
            raise ValueError(f"varloop.json sums to {self.cfg_vl.n_total} layers, model has {n}")
        self.num_passes = self.cfg_vl.default_passes if num_passes is None else int(num_passes)
        if not 1 <= self.num_passes <= self.cfg_vl.max_passes:
            raise ValueError(f"varloop_passes {self.num_passes} out of range 1..{self.cfg_vl.max_passes}")
        self.exit_tau = None if exit_tau is None else float(exit_tau)
        if self.exit_tau is not None and not (0.0 <= self.exit_tau <= 1.0):
            raise ValueError(f"varloop_exit_tau must be in [0, 1], got {self.exit_tau}")

        self.H = cfg.num_attention_heads
        self.Hkv = cfg.num_key_value_heads
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.eps = cfg.rms_norm_eps
        self.scale = self.d ** -0.5
        self.softcap = None
        self.last_idx = n - 1
        # Independent per-pass logical KV slots: L_pre + T * L_core + L_coda (60/90/120 on 4.5B)
        self.kv_shapes = [(self.Hkv, self.d)] * self.cfg_vl.logical_layers(self.num_passes)

        if bidir_layers is None:
            self.bidir_layer = [True] * n
        else:
            bset = set(bidir_layers)
            self.bidir_layer = [i in bset for i in range(n)]

        dev = self.lm.embed_tokens.weight.device
        dt = self.lm.embed_tokens.weight.dtype
        rope = self.lm.rotary_emb
        max_pos = getattr(cfg, "max_position_embeddings", 32768)
        f = torch.outer(torch.arange(max_pos, device=dev, dtype=torch.float32), rope.inv_freq.float().to(dev))
        e = torch.cat([f, f], -1)
        s = getattr(rope, "attention_scaling", 1.0)
        self.cos = (e.cos() * s).to(dt)
        self.sin = (e.sin() * s).to(dt)

        # Load packed FP32-reader / BF16-projection cross-loop gates (NEVER quantized to INT8/NVFP4)
        self.gates = vl.PackedCoreGates.from_dir(model_dir, self.cfg_vl, cfg.hidden_size, dev, dt)

        # Quantization safeguard (req #4): keep Coda & varloop_gates in BF16/FP8 when quantizing body!
        # - INT8 / Block-FP8: ALL Coda layers (>= coda_start) & varloop_gates stay BF16.
        # - Rowwise-FP8: Coda stays BF16/FP8 (first & last `fp8_bf16_layers` + all varloop_gates stay BF16).
        coda_start = self.cfg_vl.n_prelude + self.cfg_vl.n_core
        row_end = n - fp8_bf16_layers if fp8_bf16_layers > 0 else n
        self.qkv, self.kv_last, self.gu = {}, None, {}
        if stream is None:
            self.merged = self._merge() if merge else 0
            if fp8 == "row":
                self.fp8 = self._quant_rowfp8(fp8_bf16_layers, row_end)
            elif fp8 in ("block", "int8"):
                self.fp8 = self._quant_block(fp8_bf16_layers, coda_start, int8=fp8 == "int8")
            else:
                self.fp8 = 0
        else:
            self.merged = self.fp8 = 0
            for i, layer in enumerate(self.layers):
                layer.to(stream)
                self.merged += self._merge([i]) if merge else 0
                if fp8 == "row":
                    self.fp8 += self._quant_rowfp8(fp8_bf16_layers, row_end, [i])
                elif fp8 in ("block", "int8"):
                    self.fp8 += self._quant_block(fp8_bf16_layers, coda_start, [i], int8=fp8 == "int8")

        self.args = self._layer_args()
        if dev.type == "cuda":
            llama_attn.prepare()
            llama_kernels.prepare()
            vk.prepare()

        self.compiled = bool(compile)
        if self.compiled:
            from .engine import compile_llama
            fk = llama_kernels.fp8_rows_cache_key()
            self.step_fn = compile_llama(_llama_plain_step, dynamic=True, deterministic=deterministic, extra_key=fk)
            self.gated_step_fn = compile_llama(_llama_gated_layer_step, dynamic=True,
                                               deterministic=deterministic, extra_key=fk)
            self.last_kv_fn = compile_llama(_last_layer_kv, dynamic=True, deterministic=deterministic, extra_key=fk)
            self.last_ro_fn = compile_llama(_last_layer_readout, dynamic=True, deterministic=deterministic, extra_key=fk)
        else:
            self.step_fn = _llama_plain_step
            self.gated_step_fn = _llama_gated_layer_step
            self.last_kv_fn = _last_layer_kv
            self.last_ro_fn = _last_layer_readout
        self.last_exit_stats = None

    @staticmethod
    def _fuse_plain(mods):
        """Merge plain nn.Linear modules into one contiguous tensor while keeping zero-copy slice views on `mods`."""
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
    def _quant_block(self, keep_start, coda_start, layers=None, int8=False):
        """Quantize Prelude (>= keep_start) and Core body layers ONLY; Coda (>= coda_start) stays BF16!"""
        cls = int8block.Int8BlockLinear if int8 else fp8block.BlockFP8Linear
        if int8:
            int8block.build()
        else:
            fp8block.FORMAT.build()
        n = 0

        def ok_merged(pair):
            return pair is not None and blockquant.fits(pair[0]) and all(k % blockquant.BLOCK == 0 for k in pair[1])

        def quant_merged(lin, sizes, mod, names):
            f, o = cls.of(lin), 0
            for name, k in zip(names, sizes):
                setattr(mod, name, f.part(o, k))
                o += k
            return f

        for i in (range(len(self.layers)) if layers is None else layers):
            if i < keep_start or i >= coda_start:
                continue  # Keep initial layers AND ALL Coda layers in BF16!
            layer = self.layers[i]
            a, m = layer.self_attn, layer.mlp
            if ok_merged(self.qkv.get(i)):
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

    @torch.no_grad()
    def _quant_rowfp8(self, keep_start, coda_start, layers=None):
        """Quantize Prelude (>= keep_start) and Core body layers to cuBLAS Rowwise-FP8 (~1.85x BF16 speed);
        keeps initial layers, ALL Coda layers (>= coda_start), and varloop_gates in BF16!"""
        cls = vk.RowFP8Linear
        n = 0

        def ok_merged(pair):
            return pair is not None and cls.fits(pair[0]) and all(k % 16 == 0 for k in pair[1])

        def quant_merged(lin, sizes, mod, names):
            f, o = cls.of(lin), 0
            for name, k in zip(names, sizes):
                setattr(mod, name, f.part(o, k))
                o += k
            return f

        for i in (range(len(self.layers)) if layers is None else layers):
            if i < keep_start or i >= coda_start:
                continue
            layer = self.layers[i]
            a, m = layer.self_attn, layer.mlp
            if ok_merged(self.qkv.get(i)):
                self.qkv[i] = (quant_merged(self.qkv[i][0], self.qkv[i][1], a, ["q_proj", "k_proj", "v_proj"]),
                               self.qkv[i][1])
                n += 1
            elif i not in self.qkv:
                for name in ("q_proj", "k_proj", "v_proj"):
                    if cls.fits(getattr(a, name)):
                        setattr(a, name, cls.of(getattr(a, name)))
                        n += 1
            if ok_merged(self.gu.get(i)):
                self.gu[i] = (quant_merged(self.gu[i][0], self.gu[i][1], m, ["gate_proj", "up_proj"]), self.gu[i][1])
                n += 1
            elif i not in self.gu:
                for name in ("gate_proj", "up_proj"):
                    if cls.fits(getattr(m, name)):
                        setattr(m, name, cls.of(getattr(m, name)))
                        n += 1
            for mod, name in ((a, "o_proj"), (m, "down_proj")):
                if cls.fits(getattr(mod, name)):
                    setattr(mod, name, cls.of(getattr(mod, name)))
                    n += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n

    def _layer_args(self):
        """Extract layer params: Core layers expose BOTH merged `qkv` (Pass 1) AND zero-copy `q`/`k`/`v` (Pass t>=2)."""
        lc = self.cfg_vl
        core_lo, core_hi = lc.n_prelude, lc.n_prelude + lc.n_core
        out = []
        for i, layer in enumerate(self.layers):
            a, m = layer.self_attn, layer.mlp
            P = dict(ln1=layer.input_layernorm.weight, ln2=layer.post_attention_layernorm.weight,
                     o=_vl_params(a.o_proj), down=_vl_params(m.down_proj))
            if i == self.last_idx:
                P["q"] = _vl_params(a.q_proj)
                if self.kv_last is not None:
                    P["kv"] = _vl_params(self.kv_last[0])
                else:
                    P["k"], P["v"] = _vl_params(a.k_proj), _vl_params(a.v_proj)
            else:
                if i in self.qkv:
                    P["qkv"] = _vl_params(self.qkv[i][0])
                if core_lo <= i < core_hi or i not in self.qkv:
                    # Core layers keep zero-copy views of q/k/v for Pass t >= 2 where h_q != h_k != h_v!
                    P["q"], P["k"], P["v"] = _vl_params(a.q_proj), _vl_params(a.k_proj), _vl_params(a.v_proj)
            if i in self.gu:
                P["gu"] = _vl_params(self.gu[i][0])
            else:
                P["gate"], P["up"] = _vl_params(m.gate_proj), _vl_params(m.up_proj)
            out.append((P, LlamaLayerC(self.H, self.Hkv, self.d, self.eps, self.scale, self.bidir_layer[i])))
        return out

    def _rope_for(self, pos):
        return self.cos[pos], self.sin[pos]

    def _run_prelude(self, h, cos, sin, meta_all, kv, prefix, tw, step, between):
        res = None
        for i in range(self.cfg_vl.n_prelude):
            if between is not None:
                between(i)
            P, C = self.args[i]
            kb, vb = kv[i] if kv is not None else (None, None)
            pk, pv = prefix[i] if prefix is not None else (None, None)
            m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
            h, res = step(h, res, P, C, cos, sin, kb, vb, pk, pv, m)
        return h if res is None else (h + res)

    def _run_core_pass(self, v1, prev_v2_hat, prev_v3_hat, pass_idx, cos, sin, meta_all,
                       kv, prefix, tw, step, gated_step, between):
        lc = self.cfg_vl
        use_gates = prev_v2_hat is not None and prev_v3_hat is not None
        if not use_gates:
            h, res = v1, None
            for j in range(lc.n_block2):
                phys = lc.n_prelude + j
                logical = lc.n_prelude + pass_idx * lc.n_core + j
                if between is not None:
                    between(logical)
                P, C = self.args[phys]
                kb, vb = kv[logical] if kv is not None else (None, None)
                pk, pv = prefix[logical] if prefix is not None else (None, None)
                m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
                h, res = step(h, res, P, C, cos, sin, kb, vb, pk, pv, m)
            h_b2 = h if res is None else (h + res)
            h, res = h_b2, None
            for j in range(lc.n_block3):
                core_j = lc.n_block2 + j
                phys = lc.n_prelude + core_j
                logical = lc.n_prelude + pass_idx * lc.n_core + core_j
                if between is not None:
                    between(logical)
                P, C = self.args[phys]
                kb, vb = kv[logical] if kv is not None else (None, None)
                pk, pv = prefix[logical] if prefix is not None else (None, None)
                m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
                h, res = step(h, res, P, C, cos, sin, kb, vb, pk, pv, m)
            h_b3 = h if res is None else (h + res)
            return h_b3, h_b2

        # Pass t >= 2: 1 batched FP32 GEMM for ALL n_core*4 reader scores, then fused gated layers!
        betas = self.gates.compute_betas(prev_v2_hat, prev_v3_hat)
        rank, geps = self.cfg_vl.gate_rank, self.cfg_vl.rms_eps
        h = v1
        for j in range(lc.n_block2):
            phys = lc.n_prelude + j
            logical = lc.n_prelude + pass_idx * lc.n_core + j
            if between is not None:
                between(logical)
            P, C = self.args[phys]
            kb, vb = kv[logical] if kv is not None else (None, None)
            pk, pv = prefix[logical] if prefix is not None else (None, None)
            m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
            h = gated_step(h, prev_v2_hat, prev_v3_hat, betas[:, j], P, self.gates.layers[j], C,
                           cos, sin, kb, vb, pk, pv, m, rank, geps)
        h_b2 = h
        for j in range(lc.n_block3):
            core_j = lc.n_block2 + j
            phys = lc.n_prelude + core_j
            logical = lc.n_prelude + pass_idx * lc.n_core + core_j
            if between is not None:
                between(logical)
            P, C = self.args[phys]
            kb, vb = kv[logical] if kv is not None else (None, None)
            pk, pv = prefix[logical] if prefix is not None else (None, None)
            m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
            h = gated_step(h, prev_v2_hat, prev_v3_hat, betas[:, core_j], P, self.gates.layers[core_j], C,
                           cos, sin, kb, vb, pk, pv, m, rank, geps)
        return h, h_b2

    def _run_coda(self, h, num_passes, cos, sin, meta_all, meta_ro, kv, prefix, ro, tw,
                  step, last_kv, last_ro, between, kv_only=False):
        lc = self.cfg_vl
        base_logical = lc.n_prelude + num_passes * lc.n_core
        res = None
        for i in range(lc.n_coda - 1):
            phys = lc.n_prelude + lc.n_core + i
            logical = base_logical + i
            if between is not None:
                between(logical)
            P, C = self.args[phys]
            kb, vb = kv[logical] if kv is not None else (None, None)
            pk, pv = prefix[logical] if prefix is not None else (None, None)
            m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
            h, res = step(h, res, P, C, cos, sin, kb, vb, pk, pv, m)

        # Last layer (n_total - 1): K/V on all tokens, then early-stop (kv_only) or readout-only slicing!
        logical_last = base_logical + lc.n_coda - 1
        if between is not None:
            between(logical_last)
        P, C = self.args[self.last_idx]
        kb, vb = kv[logical_last] if kv is not None else (None, None)
        pk, pv = prefix[logical_last] if prefix is not None else (None, None)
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

    def _run_core(self, ids, pos, meta_all, meta_ro, kv=None, prefix=None, ro=None, between=None,
                  compiled=True, kv_only=False, tw=None, num_passes=None):
        T = self.num_passes if num_passes is None else int(num_passes)
        use_c = compiled and self.compiled and between is None
        step = self.step_fn if use_c else _llama_plain_step
        gated_step = self.gated_step_fn if use_c else _llama_gated_layer_step
        last_kv = self.last_kv_fn if use_c else _last_layer_kv
        last_ro = self.last_ro_fn if use_c else _last_layer_readout

        h0 = self.lm.embed_tokens(ids)
        cos, sin = self._rope_for(pos)
        v1 = self._run_prelude(h0, cos, sin, meta_all, kv, prefix, tw, step, between)
        h_core, h_b2 = self._run_core_pass(v1, None, None, 0, cos, sin, meta_all, kv, prefix, tw,
                                           step, gated_step, between)
        for pass_idx in range(1, T):
            v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg_vl.rms_eps)
            v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg_vl.rms_eps)
            h_core, h_b2 = self._run_core_pass(v1, v2_hat, v3_hat, pass_idx, cos, sin, meta_all,
                                               kv, prefix, tw, step, gated_step, between)
        return self._run_coda(h_core, T, cos, sin, meta_all, meta_ro, kv, prefix, ro, tw,
                              step, last_kv, last_ro, between, kv_only=kv_only)

    @torch.no_grad()
    def forward(self, ids, kv=None, ro=None, between=None, compiled=True, twl=None, kv_only=False, num_passes=None):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        tw = (twl + 1).clamp(min=0) if twl is not None else None
        return self._run_core(ids, pos, {}, {"splitk": True}, kv=kv, ro=ro, between=between,
                              compiled=compiled, kv_only=kv_only, tw=tw, num_passes=num_passes)

    @torch.no_grad()
    def forward_flat(self, ids, pos, start, prq, se, ro, tw=None, between=None, compiled=True, num_passes=None):
        """Single-Pass Flat SOAM for VarLoop Llama: packs arbitrary single prompts, SOAM tries, and two_way units
        in ONE [1, T] row — weights read once per layer per pass, last-layer Coda readout slicing, CUDA-graphable!"""
        meta_all = dict(start=start, pr=prq, se=se)
        meta_ro = dict(start=start, pr=prq, se=se, splitk=True)
        out = self._run_core(ids, pos, meta_all, meta_ro, ro=ro[None], between=between,
                             compiled=compiled, tw=tw, num_passes=num_passes)
        return out[0]

    @torch.no_grad()
    def forward_compact(self, ids, pos, cu, ro, compiled=True, num_passes=None):
        T = ids.shape[1]
        doc = torch.bucketize(torch.arange(T, device=ids.device), cu[1:], right=True)
        start = cu[doc].long()
        out = self._run_core(ids, pos, dict(start=start), dict(start=start, splitk=True),
                             ro=ro[None], compiled=compiled, num_passes=num_passes)
        return out[0]

    @torch.no_grad()
    def forward_suffix(self, ids, mask, pos, prefix, ro=None, compiled=True, kv=None, num_passes=None):
        if not isinstance(mask, TreeMask):
            raise ValueError("VarLoopLlamaGraph.forward_suffix expects a TreeMask")
        nr = prefix[0][0].shape[2]
        meta = dict(nr=nr, pr=mask.pr, sb=mask.s, anc=mask.anc)
        return self._run_core(ids, pos, meta, meta, kv=kv, prefix=prefix, ro=ro,
                              compiled=compiled, num_passes=num_passes)

    @torch.no_grad()
    def forward_with_exit(self, ids, ro, readout: CodeReadout, lids: list[list[int]],
                          tau: float | None = None, twl=None, num_passes=None, compiled=True):
        """Coda-Lens adaptive early exit for batched rows [B, L] (plain causal or two-way).
        Runs Prelude + Pass 1 + Coda (sliced at ro [B, 1]); rows with max(p1) >= tau exit at T=1;
        only hard rows (max(p1) < tau) are compacted and run Passes 2..T + Coda!
        Returns (final_h [B, D], probs_tensor [B, K], passes_used [B])."""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if tau is None else float(tau)
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        tw = (twl + 1).clamp(min=0) if twl is not None else None
        use_c = compiled and self.compiled
        step = self.step_fn if use_c else _llama_plain_step
        gated_step = self.gated_step_fn if use_c else _llama_gated_layer_step
        last_kv = self.last_kv_fn if use_c else _last_layer_kv
        last_ro = self.last_ro_fn if use_c else _last_layer_readout

        h0 = self.lm.embed_tokens(ids)
        cos, sin = self._rope_for(pos)
        v1 = self._run_prelude(h0, cos, sin, {}, None, None, tw, step, None)
        h_core, h_b2 = self._run_core_pass(v1, None, None, 0, cos, sin, {}, None, None, tw, step, gated_step, None)
        h1 = self._run_coda(h_core, 1, cos, sin, {}, {"splitk": True}, None, None, ro, tw,
                            step, last_kv, last_ro, None)[:, 0]  # [B, D]

        rows_w, col_idx, pad_m = readout.rows(lids)
        p1 = CodeReadout.probs_of(readout.logits(h1, rows_w), col_idx, pad_m)
        passes_used = torch.ones(B, dtype=torch.long, device=ids.device)
        if tau is None or T <= 1:
            self.last_exit_stats = {"exited": B, "deep": 0, "mean_passes": 1.0}
            return h1, p1, passes_used

        conf1 = p1.max(dim=-1).values
        need_deep = conf1 < tau
        n_deep = int(need_deep.sum().item())
        self.last_exit_stats = {
            "exited": B - n_deep,
            "deep": n_deep,
            "mean_passes": ((B - n_deep) * 1 + n_deep * T) / max(1, B),
        }
        if n_deep == 0:
            return h1, p1, passes_used

        idx = need_deep.nonzero(as_tuple=False).squeeze(-1)
        sub_v1 = v1[idx]
        v2_hat = vk.varloop_delta_rms_unit(h_b2[idx], sub_v1, self.cfg_vl.rms_eps)
        v3_hat = vk.varloop_delta_rms_unit(h_core[idx], h_b2[idx], self.cfg_vl.rms_eps)
        sub_cos, sub_sin = cos[idx], sin[idx]
        sub_ro = ro[idx]
        sub_tw = tw[idx] if tw is not None else None
        sub_h = sub_v1
        for pass_idx in range(1, T):
            sub_h, sub_hb2 = self._run_core_pass(sub_v1, v2_hat, v3_hat, pass_idx, sub_cos, sub_sin, {},
                                                 None, None, sub_tw, step, gated_step, None)
            if pass_idx + 1 < T:
                v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, self.cfg_vl.rms_eps)
                v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, self.cfg_vl.rms_eps)
        h_deep = self._run_coda(sub_h, T, sub_cos, sub_sin, {}, {"splitk": True}, None, None, sub_ro, sub_tw,
                                step, last_kv, last_ro, None)[:, 0]
        p_deep = CodeReadout.probs_of(readout.logits(h_deep, rows_w), col_idx[idx], pad_m[idx])
        out_h = h1.clone()
        out_h[idx] = h_deep
        out_p = p1.clone()
        out_p[idx] = p_deep
        passes_used[idx] = T
        return out_h, out_p, passes_used

    @torch.no_grad()
    def forward_flat_with_exit(self, packs, idx, pad_id: int, readout: CodeReadout, lids: list[list[int]],
                               tau: float | None = None, has_tw: bool = False, num_passes: int | None = None,
                               compiled: bool = True):
        """Single-Pass Flat SOAM + Coda-Lens Adaptive Early Exit combined!
        Eliminates ALL right-padding waste for both multi-question SOAM tries AND variable-length two-way prompts:
        1. Runs Prelude + Pass 1 + Coda 1 on ONE flat row [1, T_all].
        2. Scores all prompts at T=1; prompts with max(p1) >= tau exit immediately at T=1!
        3. For remaining hard prompts, compacts the flat token buffer to ONLY the tokens belonging to hard prompts
           (shared prefix + hard branches for SOAM tries; hard prompts only for two-way!), slicing saved v1, h_b2,
           and h_core directly (ZERO recomputation of Prelude or Pass 1!), and runs Passes 2..T + Coda ONLY there!
        Returns (final_h [N_prompts, D], probs_tensor [N_prompts, K], passes_used [N_prompts])."""
        from .llama_graph import flat_plan

        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if tau is None else float(tau)
        dev = self.lm.embed_tokens.weight.device
        use_c = compiled and self.compiled
        step = self.step_fn if use_c else _llama_plain_step
        gated_step = self.gated_step_fn if use_c else _llama_gated_layer_step
        last_kv = self.last_kv_fn if use_c else _last_layer_kv
        last_ro = self.last_ro_fn if use_c else _last_layer_readout

        host, slots = flat_plan(packs, idx, pad_id=pad_id, has_tw=has_tw)
        ts = [torch.from_numpy(x).to(dev) for x in host]
        ids, pos, start, prq, se, ro = ts[:6]
        tw = ts[6] if has_tw else None
        meta_all = dict(start=start, pr=prq, se=se)
        meta_ro = dict(start=start, pr=prq, se=se, splitk=True)

        h0 = self.lm.embed_tokens(ids)
        cos, sin = self._rope_for(pos)
        v1 = self._run_prelude(h0, cos, sin, meta_all, None, None, tw, step, None)
        h_core, h_b2 = self._run_core_pass(v1, None, None, 0, cos, sin, meta_all, None, None, tw,
                                           step, gated_step, None)
        h1_ro = self._run_coda(h_core, 1, cos, sin, meta_all, meta_ro, None, None, ro[None], tw,
                               step, last_kv, last_ro, None)[0]  # [R, D]
        slots_t = torch.tensor(slots, dtype=torch.long, device=dev)
        h1 = h1_ro[slots_t]  # [N_prompts, D]

        rows_w, col_idx, pad_m = readout.rows(lids)
        p1 = CodeReadout.probs_of(readout.logits(h1, rows_w), col_idx, pad_m)
        N = len(lids)
        passes_used = torch.ones(N, dtype=torch.long, device=dev)
        if tau is None or T <= 1:
            self.last_exit_stats = {"exited": N, "deep": 0, "mean_passes": 1.0}
            return h1, p1, passes_used

        conf1 = p1.max(dim=-1).values
        need_deep = (conf1 < tau).tolist()
        n_deep = sum(need_deep)
        self.last_exit_stats = {
            "exited": N - n_deep,
            "deep": n_deep,
            "mean_passes": ((N - n_deep) * 1 + n_deep * T) / max(1, N),
        }
        if n_deep == 0:
            return h1, p1, passes_used

        # Compact flat tokens to ONLY blocks needed by hard prompts (exact ancestor closure per unit!)
        keep_tok = []       # indices into original flat row [0..T_all-1]
        sub_packs = []      # compacted packs with exact remapped block ids / parents / last
        deep_p_indices = []  # original prompt indices in 0..N-1 that run deep passes
        tok_off = 0
        p_off = 0

        class _SubPack(tuple):
            pass

        for k in idx:
            pk = packs[k]
            t_u, pp_u, sg_u, last_u, par_u = pk
            m_u = len(t_u)
            n_u = len(last_u)
            hard_local = [j for j in range(n_u) if need_deep[p_off + j]]
            if hard_local:
                if len(par_u) == 1:
                    # Single prompt unit: keep whole unit verbatim
                    keep_tok.extend(range(tok_off, tok_off + m_u))
                    sub_pk = _SubPack((t_u, pp_u, sg_u, [last_u[j] for j in hard_local], par_u))
                else:
                    # Multi-branch SOAM trie unit: keep ONLY blocks on ancestor paths of hard_local readouts!
                    keep_blks = set()
                    for j in hard_local:
                        b = sg_u[last_u[j]]
                        while b >= 0 and b not in keep_blks:
                            keep_blks.add(b)
                            b = par_u[b]
                    blk_list = sorted(keep_blks)
                    blk_map = {old_b: new_b for new_b, old_b in enumerate(blk_list)}
                    new_par = [-1 if par_u[b] < 0 else blk_map[par_u[b]] for b in blk_list]
                    local_keep = [i for i, b in enumerate(sg_u) if b in keep_blks]
                    old_to_new = {old_i: new_i for new_i, old_i in enumerate(local_keep)}
                    keep_tok.extend(tok_off + i for i in local_keep)
                    sub_pk = _SubPack((
                        [t_u[i] for i in local_keep],
                        [pp_u[i] for i in local_keep],
                        [blk_map[sg_u[i]] for i in local_keep],
                        [old_to_new[last_u[j]] for j in hard_local],
                        new_par,
                    ))
                sub_pk.two_way = bool(getattr(pk, "two_way", False))
                sub_pk.bidir = int(getattr(pk, "bidir", 0))
                sub_packs.append(sub_pk)
                deep_p_indices.extend(p_off + j for j in hard_local)
            tok_off += m_u
            p_off += n_u

        keep_t = torch.tensor(keep_tok, dtype=torch.long, device=dev)
        sub_host, sub_slots = flat_plan(sub_packs, list(range(len(sub_packs))), pad_id=pad_id, has_tw=has_tw)
        sub_ts = [torch.from_numpy(x).to(dev) for x in sub_host]
        _, sub_pos, sub_start, sub_prq, sub_se, sub_ro = sub_ts[:6]
        sub_tw = sub_ts[6] if has_tw else None
        sub_meta_all = dict(start=sub_start, pr=sub_prq, se=sub_se)
        sub_meta_ro = dict(start=sub_start, pr=sub_prq, se=sub_se, splitk=True)
        sub_cos, sub_sin = self._rope_for(sub_pos)

        sub_v1 = v1[:, keep_t]
        v2_hat = vk.varloop_delta_rms_unit(h_b2[:, keep_t], sub_v1, self.cfg_vl.rms_eps)
        v3_hat = vk.varloop_delta_rms_unit(h_core[:, keep_t], h_b2[:, keep_t], self.cfg_vl.rms_eps)
        sub_h = sub_v1
        for pass_idx in range(1, T):
            sub_h, sub_hb2 = self._run_core_pass(sub_v1, v2_hat, v3_hat, pass_idx, sub_cos, sub_sin, sub_meta_all,
                                                 None, None, sub_tw, step, gated_step, None)
            if pass_idx + 1 < T:
                v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, self.cfg_vl.rms_eps)
                v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, self.cfg_vl.rms_eps)
        h_deep_ro = self._run_coda(sub_h, T, sub_cos, sub_sin, sub_meta_all, sub_meta_ro, None, None,
                                   sub_ro[None], sub_tw, step, last_kv, last_ro, None)[0]
        h_deep = h_deep_ro[torch.tensor(sub_slots, dtype=torch.long, device=dev)]

        deep_idx_t = torch.tensor(deep_p_indices, dtype=torch.long, device=dev)
        p_deep = CodeReadout.probs_of(readout.logits(h_deep, rows_w), col_idx[deep_idx_t], pad_m[deep_idx_t])
        out_h = h1.clone()
        out_h[deep_idx_t] = h_deep
        out_p = p1.clone()
        out_p[deep_idx_t] = p_deep
        passes_used[deep_idx_t] = T
        return out_h, out_p, passes_used


Gemma4VLConst = namedtuple("Gemma4VLConst", "heads kv_heads d eps scale sliding window bidir has_moe")


def _gemma4_rms(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float() if w is not None else y).to(x.dtype)


def _gemma4_rot(x, cos, sin):
    c, s = cos[:, :, None], sin[:, :, None]
    half = x.shape[-1] // 2
    return (x * c + torch.cat((-x[..., half:], x[..., :half]), -1) * s).transpose(1, 2)


class VarLoopGemma4Graph:
    """High-performance GPU Engine for VarLoop Gemma 4 26B-A4B-it (30L = 6 + (9 + 9) * T + 6, 128-expert MoE).

    Features:
    - Zero-sync 128-expert grouped GEMM (`torch._grouped_mm` via `varloop_kernels.grouped_moe_forward`)!
    - Fused Triton cross-loop gates (1-GEMM-per-pass FP32 reader scoring, batched bmm for q/k/v gates, fused
      Gemma 4 FF gate producing `(x_ff, pre_ff_ln1(x_ff), pre_ff_ln2(x_ff))` in one pass!).
    - Two-way bidirectional on `full_attention` layers (5, 11, 17, 23, 29), causal `sliding_window=1024` on sliding.
    - Complete last-layer Coda readout slicing + `final_logit_softcapping=30.0`.
    - Independent per-pass logical KV cache (`30/48/66` slots) for SOAM.
    - Optional 128x128 Block-FP8 / Block-INT8 quantization of Prelude+Core dense linears keeping Coda (24..29) &
      varloop_gates in BF16!
    - Coda-Lens adaptive early exit (`forward_with_exit`) with batch compaction!
    """

    def __init__(self, model, model_dir, num_passes: int | None = None, exit_tau: float | None = None,
                 merge: bool = True, fp8=None, fp8_bf16_layers: int = 2, bidir_layers=None):
        if not vl.is_gemma4_varloop(model):
            raise ValueError("VarLoopGemma4Graph requires a Gemma 4 model")
        self.cfg_vl = vl.load_varloop_config(model_dir)
        self.lm = vl.text_model(model)
        self.cfg = cfg = self.lm.config
        self.layers = list(self.lm.layers[: cfg.num_hidden_layers])
        n = len(self.layers)
        if self.cfg_vl.n_total != n:
            raise ValueError(f"varloop.json sums to {self.cfg_vl.n_total} layers, model has {n}")
        if getattr(cfg, "num_kv_shared_layers", 0) or getattr(cfg, "hidden_size_per_layer_input", 0):
            raise ValueError("VarLoopGemma4Graph requires num_kv_shared_layers == 0 and no PLE (26B-A4B)")

        self.num_passes = self.cfg_vl.default_passes if num_passes is None else int(num_passes)
        if not 1 <= self.num_passes <= self.cfg_vl.max_passes:
            raise ValueError(f"varloop_passes {self.num_passes} out of range 1..{self.cfg_vl.max_passes}")
        self.exit_tau = None if exit_tau is None else float(exit_tau)
        if self.exit_tau is not None and not (0.0 <= self.exit_tau <= 1.0):
            raise ValueError(f"varloop_exit_tau must be in [0, 1], got {self.exit_tau}")

        self.types = list(cfg.layer_types[:n])
        self.window = int(cfg.sliding_window)
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        self.last_idx = n - 1
        if bidir_layers is not None:
            bset = set(bidir_layers)
            self.bidir_layer = [i in bset for i in range(n)]
        else:
            self.bidir_layer = [t != "sliding_attention" for t in self.types]

        # Logical KV shapes across Prelude + T * Core + Coda (30/48/66 slots on 26B-A4B; handles heterogeneous KV heads!)
        lc = self.cfg_vl
        self._phys_heads = [layer.self_attn.q_proj.out_features // layer.self_attn.head_dim for layer in self.layers]
        self._phys_kv_heads = [layer.self_attn.k_proj.out_features // layer.self_attn.head_dim for layer in self.layers]
        phys_kv = [(hkv, layer.self_attn.head_dim) for hkv, layer in zip(self._phys_kv_heads, self.layers)]
        self.kv_shapes = (phys_kv[: lc.n_prelude]
                          + phys_kv[lc.n_prelude: lc.n_prelude + lc.n_core] * self.num_passes
                          + phys_kv[lc.n_prelude + lc.n_core:])
        self.logical_types = (self.types[: lc.n_prelude]
                              + self.types[lc.n_prelude: lc.n_prelude + lc.n_core] * self.num_passes
                              + self.types[lc.n_prelude + lc.n_core:])

        dev = self.lm.embed_tokens.weight.device
        dt = self.lm.embed_tokens.weight.dtype
        self.gates = vl.PackedCoreGates.from_dir(model_dir, self.cfg_vl, cfg.hidden_size, dev, dt)

        # Merge dense gate/up projections and optionally quantize dense linears (Coda & gates stay BF16/FP8!)
        coda_start = lc.n_prelude + lc.n_core
        row_end = n - fp8_bf16_layers if fp8_bf16_layers > 0 else n
        self.gu = {}
        self.merged = self._merge() if merge else 0
        if fp8 == "row":
            self.fp8 = self._quant_rowfp8(fp8_bf16_layers, row_end)
        elif fp8 in ("block", "int8"):
            self.fp8 = self._quant_block(fp8_bf16_layers, coda_start, int8=fp8 == "int8")
        else:
            self.fp8 = 0
        self.args = self._layer_args()
        if dev.type == "cuda":
            vk.prepare()
        self.last_exit_stats = None

    @torch.no_grad()
    def _merge(self):
        n = 0
        for i, layer in enumerate(self.layers):
            m = layer.mlp
            mods = [m.gate_proj, m.up_proj]
            if all(type(x) is torch.nn.Linear and x.bias is None for x in mods):
                w, sizes = blockquant.fuse(mods)
                lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta", dtype=w.dtype)
                lin.weight = torch.nn.Parameter(w, requires_grad=False)
                self.gu[i] = (lin, sizes)
                n += 1
        return n

    @torch.no_grad()
    def _quant_rowfp8(self, keep_start, end_layer):
        """Quantize dense linears in [keep_start, end_layer) to cuBLAS Rowwise-FP8; keeps boundary layers & gates BF16."""
        cls = vk.RowFP8Linear
        n = 0
        for i, layer in enumerate(self.layers):
            if i < keep_start or i >= end_layer:
                continue
            a, m = layer.self_attn, layer.mlp
            for mod, name in ((a, "q_proj"), (a, "k_proj"), (a, "v_proj"), (a, "o_proj"), (m, "down_proj")):
                sub = getattr(mod, name, None)
                if sub is not None and cls.fits(sub):
                    setattr(mod, name, cls.of(sub))
                    n += 1
            if i in self.gu and cls.fits(self.gu[i][0]) and all(k % 16 == 0 for k in self.gu[i][1]):
                f = cls.of(self.gu[i][0])
                o = 0
                for name, k in zip(("gate_proj", "up_proj"), self.gu[i][1]):
                    setattr(m, name, f.part(o, k))
                    o += k
                self.gu[i] = (f, self.gu[i][1])
                n += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n

    @torch.no_grad()
    def _quant_block(self, keep_start, coda_start, int8=False):
        """Quantize dense Prelude (>= keep_start) & Core linears ONLY; ALL Coda layers & varloop_gates stay BF16!"""
        cls = int8block.Int8BlockLinear if int8 else fp8block.BlockFP8Linear
        if int8:
            int8block.build()
        else:
            fp8block.FORMAT.build()
        n = 0
        for i, layer in enumerate(self.layers):
            if i < keep_start or i >= coda_start:
                continue
            a, m = layer.self_attn, layer.mlp
            for mod, name in ((a, "q_proj"), (a, "k_proj"), (a, "v_proj"), (a, "o_proj"), (m, "down_proj")):
                sub = getattr(mod, name, None)
                if sub is not None and blockquant.fits(sub):
                    setattr(mod, name, cls.of(sub))
                    n += 1
            if i in self.gu and blockquant.fits(self.gu[i][0]) and all(k % blockquant.BLOCK == 0 for k in self.gu[i][1]):
                f = cls.of(self.gu[i][0])
                o = 0
                for name, k in zip(("gate_proj", "up_proj"), self.gu[i][1]):
                    setattr(m, name, f.part(o, k))
                    o += k
                self.gu[i] = (f, self.gu[i][1])
                n += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n

    def _layer_args(self):
        out = []
        for i, layer in enumerate(self.layers):
            a, m = layer.self_attn, layer.mlp
            has_moe = bool(getattr(layer, "enable_moe_block", False))
            P = dict(
                ln_in=layer.input_layernorm.weight,
                ln_attn=layer.post_attention_layernorm.weight,
                ln_pre=layer.pre_feedforward_layernorm.weight,
                ln_ff=layer.post_feedforward_layernorm.weight,
                q=_vl_params(a.q_proj),
                k=_vl_params(a.k_proj),
                v=_vl_params(a.v_proj) if a.v_proj is not None else None,
                o=_vl_params(a.o_proj),
                q_norm=a.q_norm.weight,
                k_norm=a.k_norm.weight,
                down=_vl_params(m.down_proj),
                scalar=layer.layer_scalar,
            )
            if i in self.gu:
                P["gu"] = _vl_params(self.gu[i][0])
            else:
                P["gate"], P["up"] = _vl_params(m.gate_proj), _vl_params(m.up_proj)
            if has_moe:
                P["ln_pre2"] = layer.pre_feedforward_layernorm_2.weight
                P["ln_ff1"] = layer.post_feedforward_layernorm_1.weight
                P["ln_ff2"] = layer.post_feedforward_layernorm_2.weight
                P["router"] = layer.router
                P["experts_gu"] = layer.experts.gate_up_proj
                P["experts_down"] = layer.experts.down_proj
            sliding = self.types[i] == "sliding_attention"
            C = Gemma4VLConst(
                heads=self._phys_heads[i],
                kv_heads=self._phys_kv_heads[i],
                d=a.head_dim,
                eps=layer.input_layernorm.eps,
                scale=a.scaling,
                sliding=sliding,
                window=self.window if sliding else None,
                bidir=self.bidir_layer[i],
                has_moe=has_moe,
            )
            out.append((P, C))
        return out

    def _attend(self, q, k, v, mask, scale, is_causal_plain=False, sliding_window=None):
        """Fast, numerically exact Gemma 4 attention avoiding PyTorch <2.14.1 mem-efficient SDPA bug (#191937).
        Uses native FlashAttention-2 (with sliding_window support when L > window) on CUDA for sliding/causal layers."""
        if q.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            B, H, Sq, D = q.shape
            if mask is None and is_causal_plain:
                # Native FlashAttention-2 with exact sliding window + native GQA (zero repeat_interleave, CUDA-graphable!)
                if (D <= 256 and q.dtype in (torch.bfloat16, torch.float16)
                        and hasattr(torch.ops.aten, "_flash_attention_forward")):
                    Lk = k.shape[2]
                    cu_q = torch.arange(0, (B + 1) * Sq, Sq, dtype=torch.int32, device=q.device)
                    cu_k = cu_q if Lk == Sq else torch.arange(0, (B + 1) * Lk, Lk, dtype=torch.int32, device=q.device)
                    w_left = int(sliding_window) - 1 if sliding_window is not None else -1
                    o = torch.ops.aten._flash_attention_forward(
                        q.transpose(1, 2).reshape(B * Sq, H, D).contiguous(),
                        k.transpose(1, 2).reshape(B * Lk, k.shape[1], D).contiguous(),
                        v.transpose(1, 2).reshape(B * Lk, v.shape[1], D).contiguous(),
                        cu_q, cu_k, Sq, Lk, 0.0, True, False, scale=scale,
                        window_size_left=w_left, window_size_right=0)[0]
                    return o.view(B, Sq, H, D).transpose(1, 2)
                g = H // k.shape[1]
                if g > 1:
                    k = k.repeat_interleave(g, dim=1)
                    v = v.repeat_interleave(g, dim=1)
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
            g = H // k.shape[1]
            if g > 1:
                k = k.repeat_interleave(g, dim=1)
                v = v.repeat_interleave(g, dim=1)
            with sdpa_kernel([SDPBackend.MATH]):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        if mask is None and is_causal_plain and sliding_window is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=True)

    def _layer_step(self, phys_idx, logical_idx, h, rope_ctx, masks, kv, prefix, core_j=None,
                    v2_hat=None, v3_hat=None, beta_layer=None, ro=None, kv_only=False):
        P, C = self.args[phys_idx]
        B, S, D = h.shape
        t = self.types[phys_idx]
        cos, sin = rope_ctx[t]
        m = masks["full_bidir"] if (C.bidir and "full_bidir" in masks) else masks[t]
        gated = core_j is not None and v2_hat is not None and v3_hat is not None

        if gated:
            h_q, h_k, h_v = self.gates.apply_qkv_rmsnorm(
                h, v2_hat, v3_hat, beta_layer[:, :3, :], core_j, P["ln_in"], C.eps, gemma_norm=True)
        else:
            h_q = h_k = h_v = _gemma4_rms(h, P["ln_in"], C.eps)

        k_raw = _vl_linear(h_k, P["k"]).view(B, S, C.kv_heads, C.d)
        v_raw = _vl_linear(h_v, P["v"]).view(B, S, C.kv_heads, C.d) if P["v"] is not None else k_raw
        k = _gemma4_rot(_gemma4_rms(k_raw, P["k_norm"], C.eps), cos, sin)
        v = _gemma4_rms(v_raw, None, C.eps).transpose(1, 2)

        if kv is not None:
            kb, vb = kv[logical_idx]
            kb.copy_(k)
            vb.copy_(v)
        if kv_only:
            return None
        if prefix is not None:
            pk, pv = prefix[logical_idx]
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)

        if ro is not None:
            g = ro[:, :, None]
            h = h.gather(1, g.expand(-1, -1, D))
            h_q = h_q.gather(1, g.expand(-1, -1, D))
            cos = cos.gather(1, g.expand(-1, -1, cos.shape[-1]))
            sin = sin.gather(1, g.expand(-1, -1, sin.shape[-1]))
            if m is not None:
                m = m.gather(2, ro[:, None, :, None].expand(-1, m.shape[1], -1, m.shape[-1]))
            else:
                j_idx = torch.arange(k.shape[2], device=h.device)
                m = j_idx[None, None, None, :] <= ro[:, None, :, None]
                if C.sliding and C.window:
                    m = m & ((ro[:, None, :, None] - j_idx[None, None, None, :]) < C.window)
            Sq = ro.shape[1]
        else:
            Sq = S

        q_raw = _vl_linear(h_q, P["q"]).view(B, Sq, C.heads, C.d)
        q = _gemma4_rot(_gemma4_rms(q_raw, P["q_norm"], C.eps), cos, sin)
        o = self._attend(q, k, v, m, C.scale, is_causal_plain=(m is None), sliding_window=C.window)
        o = _vl_linear(o.transpose(1, 2).reshape(B, Sq, C.heads * C.d), P["o"])
        h = h + _gemma4_rms(o, P["ln_attn"], C.eps)

        residual = h
        if gated:
            x_ff, h_ff1, h_ff2 = self.gates.apply_gemma_ff(
                h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j,
                P["ln_pre"], P["ln_pre2"] if C.has_moe else None, C.eps)
            gu = _vl_linear(h_ff1, P["gu"]) if "gu" in P else torch.cat([_vl_linear(h_ff1, P["gate"]), _vl_linear(h_ff1, P["up"])], -1)
            ff_out = _vl_linear(vk.gemma_gelu_mul(gu), P["down"])
            if C.has_moe:
                h1 = _gemma4_rms(ff_out, P["ln_ff1"], C.eps)
                _, top_k_weights, top_k_index = P["router"](x_ff.reshape(-1, D))
                h2 = vk.grouped_moe_forward(h_ff2.reshape(-1, D), top_k_index, top_k_weights,
                                            P["experts_gu"], P["experts_down"]).reshape_as(x_ff)
                ff_out = h1 + _gemma4_rms(h2, P["ln_ff2"], C.eps)
        else:
            h_ff1 = _gemma4_rms(h, P["ln_pre"], C.eps)
            gu = _vl_linear(h_ff1, P["gu"]) if "gu" in P else torch.cat([_vl_linear(h_ff1, P["gate"]), _vl_linear(h_ff1, P["up"])], -1)
            ff_out = _vl_linear(vk.gemma_gelu_mul(gu), P["down"])
            if C.has_moe:
                h1 = _gemma4_rms(ff_out, P["ln_ff1"], C.eps)
                x_flat = h.reshape(-1, D)
                _, top_k_weights, top_k_index = P["router"](x_flat)
                h_ff2 = _gemma4_rms(x_flat, P["ln_pre2"], C.eps)
                h2 = vk.grouped_moe_forward(h_ff2, top_k_index, top_k_weights,
                                            P["experts_gu"], P["experts_down"]).reshape_as(h)
                ff_out = h1 + _gemma4_rms(h2, P["ln_ff2"], C.eps)

        return ((residual + _gemma4_rms(ff_out, P["ln_ff"], C.eps)) * P["scalar"]).to(h.dtype)

    def _plain_masks(self, B, L, dev, twl=None):
        i = torch.arange(L, device=dev)
        d = i[:, None] - i[None, :]
        causal = d >= 0
        # On CUDA, sliding_attention uses unmasked causal FlashAttention-2 (when L <= window or FA2 sliding window)!
        if dev.type == "cuda" and self._dtype_fast_fa2():
            masks = {"sliding_attention": None}
        else:
            masks = {"sliding_attention": (causal & (d < self.window))[None, None].expand(B, 1, L, L)}
        if twl is None:
            masks["full_attention"] = None  # unmasked causal SDPA!
        else:
            # twl[b] >= 0: tokens 0..twl[b] attend bidirectionally to each other!
            j = i[None, :]
            in_tw = (i[:, None] <= twl[:, None, None]) & (j[None, :, :] <= twl[:, None, None])
            m_full = (causal[None] | in_tw)[:, None]
            masks["full_attention"] = causal[None, None].expand(B, 1, L, L)
            masks["full_bidir"] = m_full
        return masks

    def _dtype_fast_fa2(self):
        return self.lm.embed_tokens.weight.dtype in (torch.bfloat16, torch.float16)

    def _suffix_masks(self, pos, mask_4d, nr):
        """Build full & sliding boolean masks for Pass-2 suffix over prefix of length nr."""
        B, S = pos.shape
        dev = pos.device
        if mask_4d.dtype != torch.bool:
            base = mask_4d == 0
        else:
            base = mask_4d
        kpos = torch.cat([torch.arange(nr, device=dev)[None].expand(B, nr), pos], dim=1)  # [B, nr + S]
        d = (pos[:, :, None] - kpos[:, None, :])[:, None]  # [B, 1, S, nr + S]
        m_slide = base & (d >= 0) & (d < self.window)
        return {"full_attention": base, "sliding_attention": m_slide}

    def _run_passes(self, h0, pos, masks, kv=None, prefix=None, ro=None, kv_only=False, num_passes=None):
        T = self.num_passes if num_passes is None else int(num_passes)
        lc = self.cfg_vl
        rope_ctx = {t: self.lm.rotary_emb(h0, pos, t) for t in set(self.types)}

        h = h0
        for i in range(lc.n_prelude):
            h = self._layer_step(i, i, h, rope_ctx, masks, kv, prefix)
        v1 = h

        # Pass 1
        h = v1
        for j in range(lc.n_block2):
            h = self._layer_step(lc.n_prelude + j, lc.n_prelude + j, h, rope_ctx, masks, kv, prefix)
        h_b2 = h
        for j in range(lc.n_block3):
            cj = lc.n_block2 + j
            h = self._layer_step(lc.n_prelude + cj, lc.n_prelude + cj, h, rope_ctx, masks, kv, prefix)
        h_core = h

        # Passes 2..T
        for pass_idx in range(1, T):
            v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, lc.rms_eps)
            v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, lc.rms_eps)
            betas = self.gates.compute_betas(v2_hat, v3_hat)
            h = v1
            for j in range(lc.n_block2):
                phys = lc.n_prelude + j
                logical = lc.n_prelude + pass_idx * lc.n_core + j
                h = self._layer_step(phys, logical, h, rope_ctx, masks, kv, prefix,
                                     core_j=j, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, j])
            h_b2 = h
            for j in range(lc.n_block3):
                cj = lc.n_block2 + j
                phys = lc.n_prelude + cj
                logical = lc.n_prelude + pass_idx * lc.n_core + cj
                h = self._layer_step(phys, logical, h, rope_ctx, masks, kv, prefix,
                                     core_j=cj, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, cj])
            h_core = h

        # Coda
        base_logical = lc.n_prelude + T * lc.n_core
        h = h_core
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h = self._layer_step(phys, base_logical + i, h, rope_ctx, masks, kv, prefix,
                                 ro=ro if is_last else None, kv_only=kv_only and is_last)
            if kv_only and is_last:
                return None
        return _gemma4_rms(h, self.lm.norm.weight, self.lm.norm.eps)

    @torch.no_grad()
    def forward(self, ids, kv=None, ro=None, between=None, compiled=True, twl=None, kv_only=False, num_passes=None):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        h0 = self.lm.embed_tokens(ids)
        masks = self._plain_masks(B, L, ids.device, twl=twl)
        return self._run_passes(h0, pos, masks, kv=kv, ro=ro, kv_only=kv_only, num_passes=num_passes)

    @torch.no_grad()
    def forward_suffix(self, ids, mask, pos, prefix, ro=None, compiled=True, kv=None, num_passes=None):
        nr = prefix[0][0].shape[2]
        h0 = self.lm.embed_tokens(ids)
        masks = self._suffix_masks(pos, mask, nr)
        return self._run_passes(h0, pos, masks, kv=kv, prefix=prefix, ro=ro, num_passes=num_passes)

    @torch.no_grad()
    def forward_with_exit(self, ids, ro, readout: CodeReadout, lids: list[list[int]],
                          tau: float | None = None, twl=None, num_passes=None):
        """Coda-Lens adaptive early exit for Gemma 4 26B-A4B MoE batched rows [B, L]."""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if tau is None else float(tau)
        lc = self.cfg_vl
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        h0 = self.lm.embed_tokens(ids)
        masks = self._plain_masks(B, L, ids.device, twl=twl)
        rope_ctx = {t: self.lm.rotary_emb(h0, pos, t) for t in set(self.types)}

        # Prelude + Pass 1 + Coda 1
        h = h0
        for i in range(lc.n_prelude):
            h = self._layer_step(i, i, h, rope_ctx, masks, None, None)
        v1 = h
        for j in range(lc.n_block2):
            h = self._layer_step(lc.n_prelude + j, lc.n_prelude + j, h, rope_ctx, masks, None, None)
        h_b2 = h
        for j in range(lc.n_block3):
            cj = lc.n_block2 + j
            h = self._layer_step(lc.n_prelude + cj, lc.n_prelude + cj, h, rope_ctx, masks, None, None)
        h_core = h

        h_c1 = h_core
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h_c1 = self._layer_step(phys, lc.n_prelude + lc.n_core + i, h_c1, rope_ctx, masks, None, None,
                                    ro=ro if is_last else None)
        h1 = _gemma4_rms(h_c1, self.lm.norm.weight, self.lm.norm.eps)[:, 0]

        rows_w, col_idx, pad_m = readout.rows(lids)
        p1 = CodeReadout.probs_of(readout.logits(h1, rows_w), col_idx, pad_m)
        passes_used = torch.ones(B, dtype=torch.long, device=ids.device)
        if tau is None or T <= 1:
            self.last_exit_stats = {"exited": B, "deep": 0, "mean_passes": 1.0}
            return h1, p1, passes_used

        conf1 = p1.max(dim=-1).values
        need_deep = conf1 < tau
        n_deep = int(need_deep.sum().item())
        self.last_exit_stats = {
            "exited": B - n_deep,
            "deep": n_deep,
            "mean_passes": ((B - n_deep) * 1 + n_deep * T) / max(1, B),
        }
        if n_deep == 0:
            return h1, p1, passes_used

        idx = need_deep.nonzero(as_tuple=False).squeeze(-1)
        sub_v1 = v1[idx]
        v2_hat = vk.varloop_delta_rms_unit(h_b2[idx], sub_v1, lc.rms_eps)
        v3_hat = vk.varloop_delta_rms_unit(h_core[idx], h_b2[idx], lc.rms_eps)
        sub_rope = {t: (c[idx], s[idx]) for t, (c, s) in rope_ctx.items()}
        sub_masks = {k: (None if v is None else v[idx]) for k, v in masks.items()}
        sub_ro = ro[idx]
        sub_h = sub_v1
        for pass_idx in range(1, T):
            betas = self.gates.compute_betas(v2_hat, v3_hat)
            h = sub_v1
            for j in range(lc.n_block2):
                phys = lc.n_prelude + j
                logical = lc.n_prelude + pass_idx * lc.n_core + j
                h = self._layer_step(phys, logical, h, sub_rope, sub_masks, None, None,
                                     core_j=j, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, j])
            sub_hb2 = h
            for j in range(lc.n_block3):
                cj = lc.n_block2 + j
                phys = lc.n_prelude + cj
                logical = lc.n_prelude + pass_idx * lc.n_core + cj
                h = self._layer_step(phys, logical, h, sub_rope, sub_masks, None, None,
                                     core_j=cj, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, cj])
            sub_h = h
            if pass_idx + 1 < T:
                v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, lc.rms_eps)
                v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, lc.rms_eps)

        base_logical = lc.n_prelude + T * lc.n_core
        h_cd = sub_h
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h_cd = self._layer_step(phys, base_logical + i, h_cd, sub_rope, sub_masks, None, None,
                                    ro=sub_ro if is_last else None)
        h_deep = _gemma4_rms(h_cd, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
        p_deep = CodeReadout.probs_of(readout.logits(h_deep, rows_w), col_idx[idx], pad_m[idx])
        out_h = h1.clone()
        out_h[idx] = h_deep
        out_p = p1.clone()
        out_p[idx] = p_deep
        passes_used[idx] = T
        return out_h, out_p, passes_used
