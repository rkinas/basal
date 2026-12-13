# The physical W4A16 compact checkpoints' copy of basal/varloop_graph.py (basal-cortex-1.0-ultra-compact): engine.py loads it only
# for a model whose u1a16_gauge_meta.json has "physical_compact": true, so every other model keeps basal/varloop_graph.py
# and its served answers. Merging the two back is a 3.0.6 task.
"""High-performance GPU Graph Engines for VarLoop looped transformers (basal-engine 3.0.5):

1. VarLoopLlamaGraph (Llama, e.g. 60L = 15 + (15 + 15) * T + 15, biased GQA-8):
   - Reuses basal/llama_attn.py (pure-Triton metadata attention: plain causal, two_way, Single-Pass Flat SOAM
     forward_flat, Pass-2 Tree forward_suffix, Split-KV readout) and basal/llama_kernels.py (fused add_rmsnorm,
     qkv_rope, kv_rope, q_rope, swiglu, lossless merged FP8, 128x128 Block-FP8 / Block-INT8).
   - Fused cross-loop gates (basal/varloop_kernels.py): 1-GEMM-per-pass FP32 reader scoring across all 4*n_core
     channels, batched bmm for q/k/v gates, fused mix+RMSNorm kernels, zero extra weight copies.
   - Quantization safeguard: when body weights are quantized (Block-FP8 / Block-INT8), ALL Coda layers AND
     varloop_gates remain in BF16.
   - Complete last-layer Coda readout slicing + independent per-pass logical KV cache (L_pre + T * L_core + L_coda)
     + adaptive early exit (exit_tau) with batch compaction.

2. VarLoopGemma4Graph (Gemma 4 dense & MoE, e.g. 48L = 12 + (12 + 12) * T + 12, 30L = 6 + (9 + 9) * T + 6,
   or 60L = 15 + (15 + 15) * T + 15):
   - Zero-sync grouped MoE GEMM (torch._grouped_mm via varloop_kernels.grouped_moe_forward) when MoE is enabled.
   - Fast sliding_attention (window=1024 causal) + full_attention (two_way / causal) + final_logit_softcapping=30.0.
   - Fused cross-loop gates + Pass2LoRA + V6/V7 recurrent controllers + Pre-Coda CoreGateHead early exit.
   - Active-Token Working-Set v2 attention + Post-Coda Clean-RMS LoopCD + physical 4.50-bpw Had.16.3 + A_16 W4A16
     and Rowwise-FP8 quantization.
"""
import gc as _gc
import hashlib as _hashlib
import json as _json
import math as _math
import os as _os
import sys as _sys
import threading as _threading
from collections import namedtuple
from dataclasses import dataclass as _dataclass, replace as _dc_replace
from pathlib import Path as _Path

from safetensors import safe_open as _st_open
from safetensors.torch import save_file as _st_save

from . import agree, u1_a16_compact as u1a
from . import v6v7_ext as v67

import torch
import torch.nn.functional as F

from . import blockquant, fp8block, int8block, llama_attn, llama_kernels, varloop as vl, varloop_kernels as vk
from .lean import TreeMask
from .llama_graph import (LlamaLayerC, _attend_nhd, _last_layer_kv, _last_layer_readout, _layer_step, _linear,
                          _linear_q_fp8, _params, _static_fp8_input_scale, is_llama)
from .readout import CodeReadout


def _new_file_mode(folder):
    """The mode a new file gets in this folder: 0o666 less the umask (0o644 under the usual 022, 0o600 under 077), read
    from a probe file as huggingface_hub does for the model files in its cache (reading os.umask means setting it, which
    is not thread-safe). The W4A16 cache follows the same rule as the weights it is packed from."""
    probe = _Path(folder) / f".mode-probe-{_os.getpid()}-{_threading.get_ident()}.tmp"
    try:
        probe.touch(mode=0o666)
        return probe.stat().st_mode & 0o777
    finally:
        probe.unlink(missing_ok=True)


def _vl_params(m):
    if isinstance(m, u1a.PackedU1A16Linear):
        return ("u1_a16", m.qweight, m.scales, m.r_mat, m.bias)
    if isinstance(m, vk.RowFP8Linear):
        return ("rfp8", m.weight, m.weight_scale, m.bias)
    return _params(m)


def _is_rfp8(p):
    return isinstance(p, tuple) and len(p) == 4 and p[0] == "rfp8"


def _is_u1_a16(p):
    return isinstance(p, tuple) and len(p) == 5 and p[0] == "u1_a16"


def _vl_linear(x, p):
    if _is_u1_a16(p):
        _, q_u8, sc_h, r_mat, b = p
        return u1a.u1_had16_w4a16_linear(x, q_u8, sc_h, r_mat, b)
    if _is_rfp8(p):
        _, w_q, w_s, b = p
        q, s = vk.quant_rowfp8(x)
        return vk.rowfp8_mm(q, s, w_q, w_s, b, x.dtype, x.numel() // x.shape[-1], (*x.shape[:-1], w_q.shape[0]))
    return _linear(x, p)


def _vl_rms_linear(x, w_ln, eps, p, rms_fn):
    if _is_u1_a16(p) and w_ln is not None:
        _, q_u8, sc_h, r_mat, b = p
        return u1a.u1_rms_had16_w4a16_linear(x, w_ln, eps, q_u8, sc_h, r_mat, b)
    return _vl_linear(rms_fn(x, w_ln, eps), p)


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
                            gate_eps, pass2_lora=None, phys_idx: int = -1):
    """Core Llama layer on Pass t >= 2: fused 4-channel cross-loop gates BEFORE LayerNorms + NHD Triton attention.
    Supports fused Rowwise-FP8 (cuBLAS _scaled_mm), Block-FP8/INT8, BF16, and optional Pass2LoRA overlays."""
    shape = h.shape
    B, L, D = shape
    M = B * L
    dt = h.dtype
    p2 = pass2_lora if (pass2_lora is not None and phys_idx >= 0 and pass2_lora.has_layer(phys_idx)) else None

    # 1. Cross-loop Q/K/V gates + input_layernorm (fused Triton + 2 batched GEMMs)
    beta_qkv = beta_layer[:, :3, :]
    xh, mh = vk.varloop_prep_qkv(h, v2_hat, v3_hat, beta_qkv, gate_eps)
    r_qkv = G["r_qkv"]
    zx = F.linear(xh, G["w_px_qkv"]).view(M, 3, r_qkv).transpose(0, 1)
    z = zx + torch.bmm(mh, G["w_pm_qkv_t"])
    fg = torch.bmm(z, G["w_kg_qkv_t"])

    if _is_rfp8(P["q"]) and _is_rfp8(P["k"]) and _is_rfp8(P["v"]) and p2 is None:
        q_qkv, s_qkv = vk.varloop_mix_rmsnorm_qkv_rowfp8(h, v2_hat, v3_hat, beta_qkv, fg, P["ln1"], C.eps, False)
        _, wq, wsq, bq = P["q"]
        _, wk, wsk, bk = P["k"]
        _, wv, wsv, bv = P["v"]
        q_raw = vk.rowfp8_mm(q_qkv[0], s_qkv[0], wq, wsq, bq, dt, M, (B, L, wq.shape[0]))
        k_raw = vk.rowfp8_mm(q_qkv[1], s_qkv[1], wk, wsk, bk, dt, M, (B, L, wk.shape[0]))
        v_raw = vk.rowfp8_mm(q_qkv[2], s_qkv[2], wv, wsv, bv, dt, M, (B, L, wv.shape[0]))
    else:
        h_qkv = vk.varloop_mix_rmsnorm_qkv(h, v2_hat, v3_hat, beta_qkv, fg, P["ln1"], C.eps, gemma_norm=False)
        h_q_in = h_qkv[0].reshape(shape)
        h_k_in = h_qkv[1].reshape(shape)
        h_v_in = h_qkv[2].reshape(shape)
        q_raw = _vl_linear(h_q_in, P["q"])
        k_raw = _vl_linear(h_k_in, P["k"])
        v_raw = _vl_linear(h_v_in, P["v"])
        if p2 is not None:
            q_raw = p2.apply(phys_idx, "q", h_q_in, q_raw)
            k_raw = p2.apply(phys_idx, "k", h_k_in, k_raw)
            v_raw = p2.apply(phys_idx, "v", h_v_in, v_raw)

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
    o_out = _vl_linear(a, P["o"])
    if p2 is not None:
        o_out = p2.apply(phys_idx, "o", a, o_out)
    h = h + o_out

    # 2. Cross-loop MLP gate + post_attention_layernorm (fused Triton + optional RowFP8 quant)
    beta_m = beta_layer[:, 3, :]
    xm = vk.varloop_prep_mlp(h, v2_hat, v3_hat, beta_m, gate_eps)
    z_m = F.linear(xm, G["w_p_mlp"])
    fg_m = F.linear(z_m, G["w_kg_mlp"])
    gu_p = P.get("gu")
    if _is_rfp8(gu_p) and p2 is None:
        h_mlp_q, h_mlp_s = vk.varloop_mix_rmsnorm_mlp_rowfp8(h, v2_hat, v3_hat, beta_m, fg_m, P["ln2"], C.eps, False)
        _, w_q, w_s, b = gu_p
        gu = vk.rowfp8_mm(h_mlp_q, h_mlp_s, w_q, w_s, b, dt, M, (B, L, w_q.shape[0]))
    else:
        h_mlp = vk.varloop_mix_rmsnorm_mlp(h, v2_hat, v3_hat, beta_m, fg_m, P["ln2"], C.eps, gemma_norm=False)
        if gu_p is not None:
            gu = _vl_linear(h_mlp, gu_p)
        else:
            gu = torch.cat([_vl_linear(h_mlp, P["gate"]), _vl_linear(h_mlp, P["up"])], dim=-1)
        if p2 is not None:
            gu = p2.apply_gu(phys_idx, h_mlp, gu)
    down_p = P["down"]
    xs_d = _static_fp8_input_scale(down_p)
    if _is_rfp8(down_p) and p2 is None:
        mid_q, mid_s = vk.swiglu_rowfp8(gu)
        _, w_q, w_s, b = down_p
        mlp_out = vk.rowfp8_mm(mid_q, mid_s, w_q, w_s, b, dt, M, (B, L, w_q.shape[0]))
    elif xs_d is not None and p2 is None:
        mlp_out = _linear_q_fp8(llama_kernels.swiglu_fp8(gu, xs_d), down_p, dt)
    elif (p2 is None and isinstance(down_p, tuple) and len(down_p) == 3 and down_p[0].dtype == torch.float8_e4m3fn
          and (gu.shape[-1] // 2) % 128 == 0):
        mid_q, mid_s = llama_kernels.swiglu_fp8_block(gu)
        w, ws, b = down_p
        if b is not None:
            y = (fp8block.gemm(mid_q.reshape(-1, mid_q.shape[-1]), mid_s, w, ws, torch.float32) + b.float()).to(dt)
        else:
            y = fp8block.gemm(mid_q.reshape(-1, mid_q.shape[-1]), mid_s, w, ws, dt)
        mlp_out = y.reshape(*gu.shape[:-1], w.shape[0])
    else:
        act = llama_kernels.swiglu(gu)
        mlp_out = _vl_linear(act, down_p)
        if p2 is not None:
            mlp_out = p2.apply(phys_idx, "down", act, mlp_out)
    return h + mlp_out


class VarLoopLlamaGraph:
    """Pure-Triton VarLoop Llama GPU Graph Engine (basal-engine 3.0.5).

    Drop-in compatible with GraphBackend's LlamaGraph interface (`forward`, `forward_flat`, `forward_compact`,
    `forward_suffix`) plus Coda-Lens early exit (`forward_with_exit`, `forward_flat_with_exit`).
    """

    def __init__(self, model, model_dir, num_passes: int | None = None, exit_tau: float | str | None = None,
                 compile: bool = False, merge: bool = True, fp8=None, fp8_bf16_layers: int = 2,
                 bidir_layers=None, stream=None, deterministic: bool = False,
                 contrast_omega: float | None = None, auto_mode: str = "auto", has_adapter: bool = False):
        from .engine import noncausal_reason_cfg
        if why_nc := noncausal_reason_cfg(model.config):
            raise ValueError(f"VarLoopLlamaGraph supports causal attention only ({why_nc} is unsupported)")
        if not is_llama(model):
            raise ValueError("VarLoopLlamaGraph requires a standard LlamaForCausalLM decoder with SiLU MLP")
        if v67.has_v6v7_controller(model_dir):
            raise ValueError(
                f"{model_dir}: V6/V7 controllers ({v67.V6_CTRL_FILE} / {v67.V7_CTRL_FILE}) "
                "are supported only on Gemma 4 VarLoop checkpoints, not Llama"
            )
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
        self.auto_mode = "off" if str(auto_mode).lower() == "off" else "auto"
        exit_tau_off = isinstance(exit_tau, str) and exit_tau.strip().lower() == "off"
        if exit_tau is None or exit_tau_off:
            self.exit_tau = None
        elif isinstance(exit_tau, bool):
            raise ValueError(f"varloop_exit_tau must be in [0, 1] or 'off', got {exit_tau!r}")
        else:
            self.exit_tau = float(exit_tau)
            if not (_math.isfinite(self.exit_tau) and 0.0 <= self.exit_tau <= 1.0):
                raise ValueError(f"varloop_exit_tau must be in [0, 1] or 'off', got {exit_tau!r}")
        self.contrast_omega = 0.0 if contrast_omega is None else float(contrast_omega)
        if not _math.isfinite(self.contrast_omega) or self.contrast_omega < 0.0:
            raise ValueError(f"varloop_contrast_omega must be finite and >= 0, got {contrast_omega!r}")
        self._cd_kw = vl.parse_cd_env()
        if self._cd_kw["cd_ref"] == "prev":
            raise ValueError("VARLOOP_CD_REF=prev is applied by the Gemma 4 looped graph forward only; a Llama looped "
                             "model contrasts with pass 1: unset VARLOOP_CD_REF (or set it to first)")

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
        dt = self.dtype = self.lm.embed_tokens.weight.dtype  # (GraphBackend._dtype reads it)
        rope = self.lm.rotary_emb
        max_pos = getattr(cfg, "max_position_embeddings", 32768)
        f = torch.outer(torch.arange(max_pos, device=dev, dtype=torch.float32), rope.inv_freq.float().to(dev))
        e = torch.cat([f, f], -1)
        s = getattr(rope, "attention_scaling", 1.0)
        self.cos = (e.cos() * s).to(dt)
        self.sin = (e.sin() * s).to(dt)

        # Load packed FP32-reader / BF16-projection cross-loop gates (NEVER quantized to INT8/NVFP4)
        self.gates = vl.PackedCoreGates.from_dir(model_dir, self.cfg_vl, cfg.hidden_size, dev, dt)
        self.core_gate = vl.CoreGateProbe.from_dir(model_dir, dev, hidden_size=cfg.hidden_size,
                                                   has_adapter=has_adapter)  # (not read under --adapter)
        self.pass2_lora = vl.PackedPass2LoRA.from_dir(model_dir, dev, dt, layers=self.layers, cfg_vl=self.cfg_vl)
        if (self.exit_tau is None and not exit_tau_off and self.auto_mode != "off"
                and not has_adapter and self.num_passes > 1 and self.cfg_vl.default_exit_tau is not None):
            self.exit_tau = self.cfg_vl.default_exit_tau
        self.v6v7 = None
        self.uses_v6v7_operating_point = False
        self.resolved_quant = None
        self.exit_stats_file = _os.environ.get("VARLOOP_EXIT_STATS_FILE", "").strip()

        # What stays bf16 when the body is quantised (the varloop_gates always do):
        # - INT8 / Block-FP8: the first `fp8_bf16_layers` layers and every Coda layer (>= coda_start).
        # - Rowwise-FP8: the first and the last `fp8_bf16_layers` layers; the Coda layers before those are quantised.
        coda_start = self.cfg_vl.n_prelude + self.cfg_vl.n_core
        # (the last layer stays bf16 in Rowwise-FP8 even with --fp8-bf16-layers 0: its readout functions, shared with
        # LlamaGraph, read bf16, static FP8 and block weights, and failed on row FP8 ones)
        row_end = min(n - fp8_bf16_layers if fp8_bf16_layers > 0 else n, self.last_idx)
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
        self.exit_totals = {
            "exited": 0, "deep": 0, "calls": 0,
            "mode": "core_gate" if self.core_gate is not None else "coda_lens",
        }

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
        idxs = range(len(self.layers)) if layers is None else layers
        dev = next((p.device for i in idxs for p in self.layers[i].parameters()), self.lm.embed_tokens.weight.device)
        if int8:
            int8block.build()
        else:
            fp8block.FORMAT.build()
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
        """Quantize layers keep_start .. coda_start - 1 to cuBLAS Rowwise-FP8 (~1.85x BF16 speed); the first keep_start
        layers, the layers from coda_start on, and varloop_gates stay BF16. The caller passes the row end as
        coda_start (n - fp8_bf16_layers, at most the last layer), so Coda layers before it are row FP8, as in
        VarLoopGemma4Graph."""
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
        geps = self.cfg_vl.rms_eps
        h = self.gates.pass_anchor(v1, pass_idx)
        p2 = self.pass2_lora
        for j in range(lc.n_block2):
            phys = lc.n_prelude + j
            logical = lc.n_prelude + pass_idx * lc.n_core + j
            if between is not None:
                between(logical)
            P, C = self.args[phys]
            kb, vb = kv[logical] if kv is not None else (None, None)
            pk, pv = prefix[logical] if prefix is not None else (None, None)
            m = dict(meta_all, tw=tw) if (tw is not None and C.bidir) else meta_all
            if p2 is not None and p2.has_layer(phys):
                h = _llama_gated_layer_step(h, prev_v2_hat, prev_v3_hat, betas[:, j], P, self.gates.layers[j], C,
                                            cos, sin, kb, vb, pk, pv, m, geps, pass2_lora=p2, phys_idx=phys)
            else:
                h = gated_step(h, prev_v2_hat, prev_v3_hat, betas[:, j], P, self.gates.layers[j], C,
                               cos, sin, kb, vb, pk, pv, m, geps)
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
            if p2 is not None and p2.has_layer(phys):
                h = _llama_gated_layer_step(h, prev_v2_hat, prev_v3_hat, betas[:, core_j], P, self.gates.layers[core_j], C,
                                            cos, sin, kb, vb, pk, pv, m, geps, pass2_lora=p2, phys_idx=phys)
            else:
                h = gated_step(h, prev_v2_hat, prev_v3_hat, betas[:, core_j], P, self.gates.layers[core_j], C,
                               cos, sin, kb, vb, pk, pv, m, geps)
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
        h_core_1 = h_core
        for pass_idx in range(1, T):
            v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg_vl.rms_eps)
            v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg_vl.rms_eps)
            h_core, h_b2 = self._run_core_pass(v1, v2_hat, v3_hat, pass_idx, cos, sin, meta_all,
                                               kv, prefix, tw, step, gated_step, between)
        if T > 1 and self.contrast_omega > 0.0:
            h_core = vl.apply_loopcd_hidden(h_core, h_core_1, self.contrast_omega, **self._cd_kw)
        return self._run_coda(h_core, T, cos, sin, meta_all, meta_ro, kv, prefix, ro, tw,
                              step, last_kv, last_ro, between, kv_only=kv_only)

    def signature_options(self) -> dict | None:
        if self.contrast_omega <= 0.0 or self.num_passes <= 1:
            return None
        opts = {}
        if self._cd_kw["cd_ref"] != "first":
            opts["cd_ref"] = self._cd_kw["cd_ref"]
        if self._cd_kw["outlier_thresh"] > 0.0:
            opts["cd_outlier_thresh"] = self._cd_kw["outlier_thresh"]
        if self._cd_kw["rms_match"]:
            opts["cd_rms_match"] = True
        return opts or None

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
        Runs Prelude + Pass 1 + Coda (sliced at ro [B, 1]); rows with max(p1) >= tau exit at T=1 (no tau: none);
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
        h_core_1 = h_core
        passes_used = torch.ones(B, dtype=torch.long, device=ids.device)

        if self.core_gate is not None and tau is not None and T > 1:
            # Zero-Waste Pre-Coda CoreGateHead: decide BEFORE Coda, run Coda strictly ONCE!
            h_dec = h_core[torch.arange(B, device=ids.device), ro[:, 0]]
            p_gate = self.core_gate.prob(h_dec)
            need_deep = vl.needs_deep(p_gate, tau)
            n_deep = int(need_deep.sum().item())
            n_exit = B - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
                "mode": "core_gate",
            }
            _count_exits(self.exit_totals, n_exit, n_deep)
            if n_deep == 0:
                h_final_core, coda_passes = h_core, 1
            elif n_deep == B:
                for pass_idx in range(1, T):
                    v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg_vl.rms_eps)
                    v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg_vl.rms_eps)
                    h_core, h_b2 = self._run_core_pass(v1, v2_hat, v3_hat, pass_idx, cos, sin, {},
                                                       None, None, tw, step, gated_step, None)
                h_final_core = vl.apply_loopcd_hidden(h_core, h_core_1, self.contrast_omega, p_gate=p_gate, **self._cd_kw)
                coda_passes = T
                passes_used.fill_(T)
            else:
                idx = need_deep.nonzero(as_tuple=False).squeeze(-1)
                sub_v1 = v1[idx]
                v2_hat = vk.varloop_delta_rms_unit(h_b2[idx], sub_v1, self.cfg_vl.rms_eps)
                v3_hat = vk.varloop_delta_rms_unit(h_core[idx], h_b2[idx], self.cfg_vl.rms_eps)
                sub_cos, sub_sin = cos[idx], sin[idx]
                sub_tw = tw[idx] if tw is not None else None
                sub_h = sub_v1
                for pass_idx in range(1, T):
                    sub_h, sub_hb2 = self._run_core_pass(sub_v1, v2_hat, v3_hat, pass_idx, sub_cos, sub_sin, {},
                                                         None, None, sub_tw, step, gated_step, None)
                    if pass_idx + 1 < T:
                        v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, self.cfg_vl.rms_eps)
                        v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, self.cfg_vl.rms_eps)
                sub_h = vl.apply_loopcd_hidden(sub_h, h_core_1[idx], self.contrast_omega, p_gate=p_gate[idx], **self._cd_kw)
                h_final_core = h_core.clone()
                h_final_core[idx] = sub_h
                coda_passes = T
                passes_used[idx] = T
            h_out = self._run_coda(h_final_core, coda_passes, cos, sin, {}, {"splitk": True}, None, None, ro, tw,
                                   step, last_kv, last_ro, None)[:, 0]
            rows_w, col_idx, pad_m = readout.rows(lids)
            p_out = CodeReadout.probs_of(readout.logits(h_out, rows_w), col_idx, pad_m)
            _dump_exit_stats(self)
            return h_out, p_out, passes_used

        h1 = self._run_coda(h_core, 1, cos, sin, {}, {"splitk": True}, None, None, ro, tw,
                            step, last_kv, last_ro, None)[:, 0]  # [B, D]

        rows_w, col_idx, pad_m = readout.rows(lids)
        p1 = CodeReadout.probs_of(readout.logits(h1, rows_w), col_idx, pad_m)
        if T <= 1:
            self.last_exit_stats = {"exited": B, "deep": 0, "mean_passes": 1.0, "mode": "coda_lens"}
            _count_exits(self.exit_totals, B, 0)
            _dump_exit_stats(self)
            return h1, p1, passes_used

        conf1 = p1.max(dim=-1).values
        # (no tau: every row takes every pass, as forward does)
        need_deep = vl.needs_deep(conf1, tau) if tau is not None else torch.ones_like(conf1, dtype=torch.bool)
        n_deep = int(need_deep.sum().item())
        self.last_exit_stats = {
            "exited": B - n_deep,
            "deep": n_deep,
            "mean_passes": ((B - n_deep) * 1 + n_deep * T) / max(1, B),
            "mode": "coda_lens",
        }
        _count_exits(self.exit_totals, B - n_deep, n_deep)
        if n_deep == 0:
            _dump_exit_stats(self)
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
        sub_h = vl.apply_loopcd_hidden(sub_h, h_core_1[idx], self.contrast_omega, **self._cd_kw)
        h_deep = self._run_coda(sub_h, T, sub_cos, sub_sin, {}, {"splitk": True}, None, None, sub_ro, sub_tw,
                                step, last_kv, last_ro, None)[:, 0]
        p_deep = CodeReadout.probs_of(readout.logits(h_deep, rows_w), col_idx[idx], pad_m[idx])
        out_h = h1.clone()
        out_h[idx] = h_deep
        out_p = p1.clone()
        out_p[idx] = p_deep
        passes_used[idx] = T
        _dump_exit_stats(self)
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
        h_core_1 = h_core
        slots_t = torch.tensor(slots, dtype=torch.long, device=dev)
        N = len(lids)
        passes_used = torch.ones(N, dtype=torch.long, device=dev)
        rows_w, col_idx, pad_m = readout.rows(lids)

        if self.core_gate is not None and tau is not None and T > 1:
            # Zero-Waste Pre-Coda CoreGateHead on flat SOAM / two-way row [1, T_all]
            p_gate = self.core_gate.prob(h_core[0, ro[slots_t]])
            need_deep = vl.needs_deep(p_gate, tau).tolist()
            n_deep = sum(need_deep)
            n_exit = N - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, N),
                "mode": "core_gate",
            }
            _count_exits(self.exit_totals, n_exit, n_deep)
            if n_deep == 0:
                h_ro = self._run_coda(h_core, 1, cos, sin, meta_all, meta_ro, None, None, ro[None], tw,
                                      step, last_kv, last_ro, None)[0]
                h_out = h_ro[slots_t]
                p_out = CodeReadout.probs_of(readout.logits(h_out, rows_w), col_idx, pad_m)
                _dump_exit_stats(self)
                return h_out, p_out, passes_used
            all_disjoint = all(len(packs[k][4]) == 1 and len(set(packs[k][3])) == 1 for k in idx)
            if n_deep == N and (self.contrast_omega <= 0.0 or all_disjoint):
                for pass_idx in range(1, T):
                    v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg_vl.rms_eps)
                    v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg_vl.rms_eps)
                    h_core, h_b2 = self._run_core_pass(v1, v2_hat, v3_hat, pass_idx, cos, sin, meta_all,
                                                       None, None, tw, step, gated_step, None)
                if self.contrast_omega > 0.0:
                    pg_tok = torch.empty((1, h_core.shape[1]), dtype=p_gate.dtype, device=dev)
                    tok_off_w = p_off_w = 0
                    for k in idx:
                        m_u = len(packs[k][0])
                        pg_tok[0, tok_off_w:tok_off_w + m_u] = p_gate[p_off_w]
                        tok_off_w += m_u
                        p_off_w += len(packs[k][3])
                    h_core = vl.apply_loopcd_hidden(h_core, h_core_1, self.contrast_omega, p_gate=pg_tok, **self._cd_kw)
                h_ro = self._run_coda(h_core, T, cos, sin, meta_all, meta_ro, None, None, ro[None], tw,
                                      step, last_kv, last_ro, None)[0]
                h_out = h_ro[slots_t]
                p_out = CodeReadout.probs_of(readout.logits(h_out, rows_w), col_idx, pad_m)
                passes_used.fill_(T)
                _dump_exit_stats(self)
                return h_out, p_out, passes_used
            # Mixed flat batch (or shared-prefix SOAM with LoopCD omega > 0): compact hard units/branches for Passes 2..T!
            # When contrast_omega > 0 on shared-prefix units, split each hard branch into its own independent
            # single-block pack so each prompt gets its own p_gate with zero batch-mate dependence.
            split_for_cd = self.contrast_omega > 0.0 and not all_disjoint
            keep_tok, sub_packs, deep_p_indices, deep_pack_gates = [], [], [], []
            tok_off = p_off = 0

            class _SubPackCG(tuple):
                pass

            for k in idx:
                pk = packs[k]
                t_u, pp_u, sg_u, last_u, par_u = pk
                m_u, n_u = len(t_u), len(last_u)
                hard_local = [j for j in range(n_u) if need_deep[p_off + j]]
                if hard_local:
                    if len(par_u) == 1 and not (split_for_cd and len({last_u[j] for j in hard_local}) > 1):
                        keep_tok.extend(range(tok_off, tok_off + m_u))
                        sub_pk = _SubPackCG((t_u, pp_u, sg_u, [last_u[j] for j in hard_local], par_u))
                        sub_pk.two_way = bool(getattr(pk, "two_way", False))
                        sub_pk.bidir = int(getattr(pk, "bidir", 0))
                        sub_packs.append(sub_pk)
                        deep_pack_gates.append(p_gate[p_off + hard_local[0]])
                        deep_p_indices.extend(p_off + j for j in hard_local)
                    elif split_for_cd:
                        for j in hard_local:
                            keep_blks = set()
                            b = sg_u[last_u[j]]
                            while b >= 0:
                                keep_blks.add(b)
                                b = par_u[b]
                            local_keep = [i for i, bb in enumerate(sg_u) if bb in keep_blks]
                            old_to_new = {old_i: new_i for new_i, old_i in enumerate(local_keep)}
                            keep_tok.extend(tok_off + i for i in local_keep)
                            sub_pk = _SubPackCG((
                                [t_u[i] for i in local_keep], [pp_u[i] for i in local_keep],
                                [0] * len(local_keep), [old_to_new[last_u[j]]], [-1],
                            ))
                            sub_pk.two_way = False if len(par_u) > 1 else bool(getattr(pk, "two_way", False))
                            sub_pk.bidir = int(getattr(pk, "bidir", 0))
                            sub_packs.append(sub_pk)
                            deep_pack_gates.append(p_gate[p_off + j])
                            deep_p_indices.append(p_off + j)
                    else:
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
                        sub_pk = _SubPackCG((
                            [t_u[i] for i in local_keep], [pp_u[i] for i in local_keep],
                            [blk_map[sg_u[i]] for i in local_keep],
                            [old_to_new[last_u[j]] for j in hard_local], new_par,
                        ))
                        sub_pk.two_way = bool(getattr(pk, "two_way", False))
                        sub_pk.bidir = int(getattr(pk, "bidir", 0))
                        sub_packs.append(sub_pk)
                        deep_pack_gates.append(p_gate[p_off + hard_local[0]])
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
            deep_idx_t = torch.tensor(deep_p_indices, dtype=torch.long, device=dev)
            passes_used[deep_idx_t] = T
            if self.contrast_omega > 0.0:
                pg_sub = torch.empty((1, sub_h.shape[1]), dtype=p_gate.dtype, device=dev)
                tok_o = 0
                for spk, g_val in zip(sub_packs, deep_pack_gates):
                    m_u = len(spk[0])
                    pg_sub[0, tok_o:tok_o + m_u] = g_val
                    tok_o += m_u
                sub_h = vl.apply_loopcd_hidden(sub_h, h_core_1[:, keep_t], self.contrast_omega,
                                               p_gate=pg_sub, **self._cd_kw)
            if all_disjoint:
                # Independent units: splice Pass-T hidden states into h_core and run Coda STRICTLY ONCE!
                h_final = h_core.clone()
                h_final[:, keep_t] = sub_h
                h_ro = self._run_coda(h_final, T, cos, sin, meta_all, meta_ro, None, None, ro[None], tw,
                                      step, last_kv, last_ro, None)[0]
                h_out = h_ro[slots_t]
                p_out = CodeReadout.probs_of(readout.logits(h_out, rows_w), col_idx, pad_m)
                _dump_exit_stats(self)
                return h_out, p_out, passes_used
            # Mixed SOAM trie (easy + hard branches share a prefix): run Coda 1 for easy (if any) & Coda T for hard!
            h_deep_ro = self._run_coda(sub_h, T, sub_cos, sub_sin, sub_meta_all, sub_meta_ro, None, None,
                                       sub_ro[None], sub_tw, step, last_kv, last_ro, None)[0]
            h_deep_out = h_deep_ro[torch.tensor(sub_slots, dtype=torch.long, device=dev)]
            if n_deep == N:
                out_h = torch.empty((N, h_deep_out.shape[-1]), dtype=h_deep_out.dtype, device=dev)
                out_h[deep_idx_t] = h_deep_out
            else:
                h1_ro = self._run_coda(h_core, 1, cos, sin, meta_all, meta_ro, None, None, ro[None], tw,
                                       step, last_kv, last_ro, None)[0]
                out_h = h1_ro[slots_t].clone()
                out_h[deep_idx_t] = h_deep_out
            out_p = CodeReadout.probs_of(readout.logits(out_h, rows_w), col_idx, pad_m)
            _dump_exit_stats(self)
            return out_h, out_p, passes_used

        h1_ro = self._run_coda(h_core, 1, cos, sin, meta_all, meta_ro, None, None, ro[None], tw,
                               step, last_kv, last_ro, None)[0]  # [R, D]
        h1 = h1_ro[slots_t]  # [N_prompts, D]

        p1 = CodeReadout.probs_of(readout.logits(h1, rows_w), col_idx, pad_m)
        if T <= 1:
            self.last_exit_stats = {"exited": N, "deep": 0, "mean_passes": 1.0, "mode": "coda_lens"}
            _count_exits(self.exit_totals, N, 0)
            _dump_exit_stats(self)
            return h1, p1, passes_used

        conf1 = p1.max(dim=-1).values
        # (no tau: every prompt takes every pass, as forward_flat does)
        need_deep = (vl.needs_deep(conf1, tau) if tau is not None else torch.ones_like(conf1, dtype=torch.bool)).tolist()
        n_deep = sum(need_deep)
        self.last_exit_stats = {
            "exited": N - n_deep,
            "deep": n_deep,
            "mean_passes": ((N - n_deep) * 1 + n_deep * T) / max(1, N),
            "mode": "coda_lens",
        }
        _count_exits(self.exit_totals, N - n_deep, n_deep)
        if n_deep == 0:
            _dump_exit_stats(self)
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
        if self.contrast_omega > 0.0:
            sub_h = vl.apply_loopcd_hidden(sub_h, h_core_1[:, keep_t], self.contrast_omega, **self._cd_kw)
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
        _dump_exit_stats(self)
        return out_h, out_p, passes_used



@_dataclass(frozen=True)
class VarLoopRuntimeConfig:
    """Validated VarLoop runtime settings parsed ONCE at start-up (no per-request os.environ reads)."""
    auto_mode: str = "auto"
    workset: bool = False
    workset_v2: bool = True
    workset_suffix: int = 192
    workset_topk: int = 128
    workset_min_len: int = 0
    workset_coda: bool = False
    taps: bool = False
    taps_eta3: float = 0.45
    taps_eta4: float = 0.30
    riccati_rho: float = 0.0
    postcoda_clean_cd: float = 0.0
    p1_conf_guard: float = 0.0
    max_passes_override: int | None = None
    u1_a16_layers: str | None = None
    u1_a16_embed: bool = False
    fp8_experts: bool = False
    fast_kernels: bool = False
    skip_pad: bool = False
    cd_ref: str = "first"
    cd_outlier_thresh: float = 0.0
    cd_rms_match: bool = False
    exit_stats_file: str = ""


def parse_varloop_runtime_config(default_v6: bool = False, auto_mode: str = "auto") -> VarLoopRuntimeConfig:
    """Parse and validate all VARLOOP_* environment variables once at start-up."""
    am = "off" if str(auto_mode).strip().lower() == "off" else "auto"
    v6_eff = bool(default_v6) and am != "off"
    workset = vl.parse_bool_env("VARLOOP_WORKSET", v6_eff)
    workset_v2 = vl.parse_bool_env("VARLOOP_WORKSET_V2", True)
    workset_suffix = vl.parse_int_env("VARLOOP_WORKSET_SUFFIX", 256 if v6_eff else 192, lo=1)
    workset_topk = vl.parse_int_env("VARLOOP_WORKSET_TOPK", 256 if v6_eff else 128, lo=1)
    workset_min_len = vl.parse_int_env("VARLOOP_WORKSET_MIN_LEN", 0, lo=0)
    workset_coda = vl.parse_bool_env("VARLOOP_WORKSET_CODA", False)
    if workset_coda:
        # (the fixed-pass forward ran the Coda over the working set only, the early-exit forward over every token: the
        # two answered differently)
        raise ValueError("VARLOOP_WORKSET_CODA=1 is not supported: the early-exit forward always runs the Coda over "
                         "every token; unset VARLOOP_WORKSET_CODA")
    taps = vl.parse_bool_env("VARLOOP_TAPS", False)
    if taps:
        # (its damping ran in the working-set passes only, which a batch takes when its longest prompt is longer than
        # the working set: from the third pass, a short prompt answered differently beside a long one than alone)
        raise ValueError("VARLOOP_TAPS=1 is not supported: its damping ran only in the working-set passes, which a "
                         "batch takes by its longest prompt, so a short prompt's answer depended on the prompts beside "
                         "it; unset VARLOOP_TAPS")
    taps_eta3 = vl.parse_float_env("VARLOOP_TAPS_ETA3", 0.45, lo=0.0, hi=1.0)
    taps_eta4 = vl.parse_float_env("VARLOOP_TAPS_ETA4", 0.30, lo=0.0, hi=1.0)
    riccati_rho = vl.parse_float_env("VARLOOP_RICCATI_RHO", 0.0, lo=0.0)
    postcoda_clean_cd = vl.parse_float_env("VARLOOP_POSTCODA_CLEAN_CD", 0.10 if v6_eff else 0.0, lo=0.0)
    p1_conf_guard = vl.parse_float_env("VARLOOP_P1_CONF_GUARD", 0.95 if v6_eff else 0.0, lo=0.0, hi=1.0)
    raw_mp = _os.environ.get("VARLOOP_MAX_PASSES_OVERRIDE")
    max_passes_override = vl.parse_int_env("VARLOOP_MAX_PASSES_OVERRIDE", 0, lo=1) if raw_mp is not None and raw_mp.strip() else None
    raw_u1 = _os.environ.get("VARLOOP_U1_A16_LAYERS")
    u1_a16_layers = raw_u1.strip() if raw_u1 is not None else None
    u1_a16_embed = vl.parse_bool_env("VARLOOP_U1_A16_EMBED", False)
    fp8_experts = vl.parse_bool_env("VARLOOP_FP8_EXPERTS", v6_eff)
    fast_kernels = vl.parse_bool_env("VARLOOP_FAST_KERNELS", v6_eff)
    skip_pad = vl.parse_bool_env("VARLOOP_SKIP_PAD", v6_eff)
    cd = vl.parse_cd_env()
    exit_stats_file = _os.environ.get("VARLOOP_EXIT_STATS_FILE", "").strip()
    return VarLoopRuntimeConfig(
        auto_mode=am, workset=workset, workset_v2=workset_v2,
        workset_suffix=workset_suffix, workset_topk=workset_topk, workset_min_len=workset_min_len, workset_coda=workset_coda,
        taps=taps, taps_eta3=taps_eta3, taps_eta4=taps_eta4,
        riccati_rho=riccati_rho, postcoda_clean_cd=postcoda_clean_cd, p1_conf_guard=p1_conf_guard,
        max_passes_override=max_passes_override, u1_a16_layers=u1_a16_layers, u1_a16_embed=u1_a16_embed,
        fp8_experts=fp8_experts, fast_kernels=fast_kernels, skip_pad=skip_pad,
        cd_ref=cd["cd_ref"], cd_outlier_thresh=cd["outlier_thresh"], cd_rms_match=cd["rms_match"],
        exit_stats_file=exit_stats_file,
    )


def _workset_cfg(default_v6: bool = False):
    c = parse_varloop_runtime_config(default_v6=default_v6)
    return c.workset, c.workset_suffix, c.workset_topk, c.workset_coda, c.taps


def _postcoda_cd_cfg(default_v6: bool = False):
    c = parse_varloop_runtime_config(default_v6=default_v6)
    return c.postcoda_clean_cd, c.p1_conf_guard


def _postcoda_clean_cd(h_deep, h_p1, omega: float, thresh: float = 8.0):
    if omega <= 0.0:
        return h_deep
    hd = h_deep.float()
    h1 = h_p1.float()
    rms_h = hd.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    keep = hd.abs() <= (float(thresh) * rms_h)
    delta = torch.where(keep, hd - h1, torch.zeros_like(hd))
    cand = hd + float(omega) * delta
    km = keep.float()
    cnt = km.sum(dim=-1, keepdim=True).clamp_min(1.0)
    r_ref = ((hd * km).pow(2).sum(dim=-1, keepdim=True) / cnt).add(1e-6).sqrt()
    r_cand = ((cand * km).pow(2).sum(dim=-1, keepdim=True) / cnt).add(1e-6).sqrt()
    out = torch.where(keep, cand * (r_ref / r_cand), hd)
    return out.to(h_deep.dtype)


_EXITS = _threading.Lock()
_EXIT_STATS_WRITE = _threading.Lock()


def _count_exits(totals, exited, deep):
    """exit_totals += one call's exits, under one lock: the lanes of --lanes share their backend's looped graph and
    count from their own threads, where `totals[k] += n` lost counts (VARLOOP_EXIT_STATS_FILE)."""
    with _EXITS:
        totals["exited"] += exited
        totals["deep"] += deep
        totals["calls"] += 1


def _dump_exit_stats(graph_obj):
    sf = getattr(graph_obj, "exit_stats_file", "") or getattr(getattr(graph_obj, "rt_cfg", None), "exit_stats_file", "")
    if not sf:
        return
    try:
        dev = graph_obj.lm.norm.weight.device
        with _EXIT_STATS_WRITE:
            with _EXITS:
                payload = dict(graph_obj.exit_totals)
            payload["u1_a16_stats"] = getattr(graph_obj, "u1_a16_stats", None)
            if dev.type == "cuda":
                payload["gpu_alloc_bytes"] = int(torch.cuda.memory_allocated(dev))
                payload["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated(dev))
            # (a temporary file of this process and thread: two writers never replace each other's half-written file)
            tmp = f"{sf}.{_os.getpid()}.{_threading.get_ident()}.tmp"
            _Path(tmp).write_text(_json.dumps(payload, indent=2))
            _os.replace(tmp, sf)
    except Exception as exc:
        if not getattr(graph_obj, "_exit_stats_warned", False):
            graph_obj._exit_stats_warned = True
            print(f"basal: warning: could not write VARLOOP_EXIT_STATS_FILE {sf}: {exc} (answers are not affected; "
                  "set it to a writable path, or unset it)", file=_sys.stderr, flush=True)


def _riccati_step(h_cand, h_prev, d_prev, eps=1e-6, rho: float = 0.0):
    if rho <= 0.0 or d_prev is None:
        return h_cand, None if rho <= 0.0 else (h_cand.float() - h_prev.float())
    df = h_cand.float() - h_prev.float()
    n_prev = d_prev.float().norm(dim=-1, keepdim=True)
    n_cur = df.norm(dim=-1, keepdim=True)
    cap = rho * n_prev
    sc = torch.where(n_prev > 1e-6, (cap / n_cur.clamp_min(1e-6)).clamp(max=1.0), torch.ones_like(n_cur))
    # (token by token: a token within its cap keeps its candidate, whatever the other tokens and rows of the batch do;
    # no host read, so a captured CUDA graph can run it)
    keep = sc >= 0.999999
    mixed = h_prev.float() + df * sc
    r_ref = h_cand.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    r_mix = mixed.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    out = torch.where(keep, h_cand.float(), mixed * (r_ref / r_mix)).to(h_cand.dtype)
    return out, torch.where(keep, df, out.float() - h_prev.float())


def _taps_ws_damp(h_c_new, h_b2_new, h_c_prev, h_b2_prev, d_prev, pass_idx, eta3: float = 0.45, eta4: float = 0.30):
    dn = h_c_new.float() - h_c_prev.float()
    dp = d_prev.float()
    cos = (dn * dp).sum(dim=-1, keepdim=True) / (
        dn.norm(dim=-1, keepdim=True) * dp.norm(dim=-1, keepdim=True) + 1e-6
    )
    eta_base = eta3 if pass_idx == 2 else eta4
    alpha = 0.25 if pass_idx == 2 else 0.20
    eta_min, eta_max = (0.15, 0.85) if pass_idx == 2 else (0.10, 0.65)
    eta_pos = (eta_base + alpha * cos).clamp(eta_min, eta_max)
    eta_neg = eta_min * torch.sigmoid(8.0 * (cos + 0.05))
    eta = torch.where(cos < -0.05, eta_neg, eta_pos)

    def _rm(hn, hp):
        hpf = hp.float()
        mx = hpf + eta * (hn.float() - hpf)
        rr = hpf.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        rm = mx.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (mx * (rr / rm)).to(hn.dtype)

    hc_o = _rm(h_c_new, h_c_prev)
    hb2_o = _rm(h_b2_new, h_b2_prev)
    return hc_o, hb2_o, (hc_o.float() - h_c_prev.float())


def _causal_window_mask(Sq, Lk, window, dev):
    """[1, 1, Sq, Lk] causal attention within the last `window` keys, the queries at the last Sq of the Lk positions
    (as FlashAttention-2's causal window aligns them)."""
    d = torch.arange(Lk - Sq, Lk, device=dev)[:, None] - torch.arange(Lk, device=dev)[None, :]
    return ((d >= 0) & (d < window))[None, None]


def _select_workset_indices(
    q_last: torch.Tensor,
    k_last: torch.Tensor,
    L: int,
    w_suffix: int,
    k_topk: int,
    ro: torch.Tensor | None = None,
    twl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Select sorted Working-Set token indices W_idx [B, M] (M = w_suffix + k_topk < L, or more to hold every readout)
    using Pass-1's last global-attention Core layer Q-K dot-product salience (< 0.04 ms!).
    Guarantees every readout index in `ro` + `w_suffix` context around `ro` is preserved verbatim!"""
    B, Hq, _, D = q_last.shape
    Hkv = k_last.shape[1]
    grp = Hq // Hkv
    dev = q_last.device

    if ro is not None:
        ro_q = ro.clamp(0, L - 1)  # [B, R]
    else:
        ro_q = torch.full((B, 1), L - 1, dtype=torch.long, device=dev)
    # (room for every readout: with more readouts than w_suffix + k_topk, a smaller set left some out, and searchsorted
    # then gave a readout another token's index, or one past the set; as select_w_idx_from_sal)
    M_target = min(L, max(w_suffix + k_topk, ro_q.shape[1]))

    # Extract readout queries [B, Hkv, grp, R, D]
    q_ro = q_last.gather(2, ro_q[:, None, :, None].expand(B, Hq, ro_q.shape[1], D))
    q_grp = q_ro.view(B, Hkv, grp, ro_q.shape[1], D).float()
    # Salience of every token l in 0..L-1 wrt readout queries: max over heads & readout slots -> [B, L]
    sal = torch.einsum("bhgrd,bhld->bhgrl", q_grp, k_last.float()).amax(dim=(1, 2, 3))

    # Build per-row mandatory suffix mask around readout / active end so W_idx has exact uniform size M_target
    pos_all = torch.arange(L, device=dev)[None].expand(B, L)
    r_max = ro_q.amax(dim=1, keepdim=True)  # [B, 1]
    suf_lo = (r_max - w_suffix + 1).clamp(min=0)
    # Boost mandatory suffix + exact readout positions to +inf so topk ALWAYS includes them, then sort!
    sal_boost = sal.clone()
    # Mask out right-padding beyond max(r_max, twl)
    act_hi = r_max
    if twl is not None:
        act_hi = torch.maximum(act_hi, twl[:, None].clamp(max=L - 1))
    sal_boost = sal_boost.masked_fill(pos_all > act_hi, -1e30)
    in_suf = (pos_all >= suf_lo) & (pos_all <= r_max)
    sal_boost = sal_boost.masked_fill(in_suf, 1e30)
    sal_boost.scatter_(1, ro_q, 1e31)

    # [B, M_target]; equal scores go to the lower position, so a row selects the same tokens whatever its padding
    w_idx = v67.top_positions(sal_boost, M_target)
    new_ro = torch.searchsorted(w_idx, ro_q) if ro is not None else None
    return w_idx, new_ro


Gemma4VLConst = namedtuple("Gemma4VLConst", "heads kv_heads d eps scale sliding window bidir has_moe")


def _gemma4_rms_ref(x, w, eps):
    """Exact 3.0.3 PyTorch Gemma 4 RMSNorm reference."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float() if w is not None else y).to(x.dtype)


def _gemma4_rot(x, cos, sin):
    c, s = cos[:, :, None], sin[:, :, None]
    half = x.shape[-1] // 2
    return (x * c + torch.cat((-x[..., half:], x[..., :half]), -1) * s).transpose(1, 2)


# The W4A16 cache fingerprint's scheme, hashed into it. Version 2 adds the position-weighted sums: the first scheme
# summed the words only, so two swapped weights gave the same fingerprint and loaded the packed layers of other weights.
U1A16_FINGERPRINT_VERSION = "2"
_BIT_SUM_CHUNK = 1 << 22  # words per checksum chunk: |word| < 2^15 and weights < 2^15 keep every sum below 2^52
_BIT_SUM_W = []  # (_bit_sum_weights, built once)


def _bit_sum_weights() -> torch.Tensor:
    """Four 15-bit weights per position of a checksum chunk ([4, _BIT_SUM_CHUNK] int16, on the CPU): splitmix64 of the
    position in numpy's wrapping uint64 arithmetic, so every machine and torch version gets the same numbers."""
    if not _BIT_SUM_W:
        import numpy as np
        z = (np.arange(_BIT_SUM_CHUNK, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        w = np.stack([(z >> np.uint64(16 * j)) & np.uint64(0x7FFF) for j in range(4)]).astype(np.int16)
        _BIT_SUM_W.append(torch.from_numpy(w))
    return _BIT_SUM_W[0]


def _tensor_exact_bit_summary(t: torch.Tensor, weights: torch.Tensor | None = None) -> tuple[list[int], bytes]:
    """Exact integer bit checksum of a tensor's words + strided raw-bit samples. Per chunk of 16-bit words (bytes for a
    one-byte dtype): their sum and four sums weighted by pseudo-random position weights, so the checksum depends on
    the order of the words, not only on their values. `weights`: _bit_sum_weights() already on t's device.

    Produces identical outputs across CPU, MPS, and any CUDA GPU / PyTorch version because integer addition
    is exact and these sums cannot overflow int64 (zero float reduction variance).
    """
    flat = t.detach().contiguous().reshape(-1)
    n_el = int(flat.numel())
    if not n_el:
        return [], b""
    es = t.element_size()
    bits = flat.view(torch.int16) if es % 2 == 0 else flat.view(torch.uint8)
    n_words = int(bits.numel())
    chunk = _BIT_SUM_CHUNK
    w_all = _bit_sum_weights().to(bits.device) if weights is None else weights
    chunk_sums = []
    for off in range(0, n_words, chunk):
        b = bits[off:off + chunk].to(torch.int32)
        weighted = (b[None] * w_all[:, : b.numel()].to(torch.int32)).sum(dim=1, dtype=torch.int64)
        chunk_sums += [int(b.sum(dtype=torch.int64).item())] + [int(v) for v in weighted.tolist()]
    k = min(64, n_words)
    step = max(1, (n_words - 1) // max(1, k - 1)) if k > 1 else 1
    idx = (torch.arange(k, device=bits.device, dtype=torch.long) * step).clamp_(0, n_words - 1)
    samp = bits.index_select(0, idx).to(torch.int32).cpu().numpy().astype("<i4").tobytes()
    return chunk_sums, samp


def _read_u1a16_meta(model_dir) -> dict | None:
    meta_p = _Path(model_dir) / "u1a16_gauge_meta.json"
    if not meta_p.exists():
        return None
    meta = _json.loads(meta_p.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_p}: expected a JSON object")
    return meta


class VarLoopGemma4Graph:
    """CUDA graph engine for VarLoop Gemma 4 text models: dense Gemma 4 12B (48 layers = 12 + 24 * T + 12),
    26B-A4B MoE (30 layers = 6 + (9 + 9) * T + 6, 128 experts), and 31B (60 layers = 15 + 30 * T + 15).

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

    def __init__(self, model, model_dir, num_passes: int | None = None, exit_tau: float | str | None = None,
                 merge: bool = True, fp8=None, fp8_bf16_layers: int = 2, bidir_layers=None,
                 contrast_omega: float | None = None, auto_mode: str = "auto",
                 weights_digest: str | None = None, has_adapter: bool = False):
        if not vl.is_gemma4_varloop(model):
            raise ValueError("VarLoopGemma4Graph requires a Gemma 4 model")
        self.lm = vl.text_model(model)
        self.cfg = cfg = self.lm.config
        from .engine import noncausal_reason_cfg
        why_nc = noncausal_reason_cfg(model.config) or noncausal_reason_cfg(cfg)
        if why_nc is not None:
            raise ValueError(f"VarLoopGemma4Graph supports causal text attention only ({why_nc} is unsupported)")
        self.cfg_vl = vl.load_varloop_config(model_dir)
        self.layers = list(self.lm.layers[: cfg.num_hidden_layers])
        n = len(self.layers)
        if self.cfg_vl.n_total != n:
            raise ValueError(f"varloop.json sums to {self.cfg_vl.n_total} layers, model has {n}")
        if getattr(cfg, "num_kv_shared_layers", 0) or getattr(cfg, "hidden_size_per_layer_input", 0):
            raise ValueError("VarLoopGemma4Graph requires num_kv_shared_layers == 0 and no PLE (Gemma 4 12B, 26B-A4B, or 31B, not E2B or E4B)")
        act = getattr(cfg, "hidden_activation", "gelu_pytorch_tanh")
        if act != "gelu_pytorch_tanh":
            raise ValueError(
                f"VarLoopGemma4Graph requires hidden_activation 'gelu_pytorch_tanh', got {act!r}; use --mode eager"
            )

        _emb_m = self.lm.embed_tokens
        dev = _emb_m.qweight.device if isinstance(_emb_m, u1a.PackedU1A16Embedding) else _emb_m.weight.device
        dt = _emb_m.out_dtype if isinstance(_emb_m, u1a.PackedU1A16Embedding) else _emb_m.weight.dtype
        self.dev = dev
        self.dtype = dt  # the activations' dtype, kept here: VARLOOP_U1_A16_EMBED replaces the embedding's weight
        self.v6v7 = v67.PackedV6V7Controller.from_dir(model_dir, dev, rms_eps=self.cfg_vl.rms_eps,
                                                      hidden_size=cfg.hidden_size, layers=self.layers, cfg_vl=self.cfg_vl)
        self.rt_cfg = parse_varloop_runtime_config(default_v6=(self.v6v7 is not None), auto_mode=auto_mode)
        self.chunk_long = False
        if self.rt_cfg.auto_mode != "off":
            _m_rt = _read_u1a16_meta(model_dir)
            if _m_rt is not None:
                self.chunk_long = _m_rt.get("quantizer") == "had16_mse_int4_g32_v1"
                _rt_upd = {}
                if "fast_kernels" in _m_rt and "VARLOOP_FAST_KERNELS" not in _os.environ:
                    _rt_upd["fast_kernels"] = bool(_m_rt["fast_kernels"])
                if "skip_pad" in _m_rt and "VARLOOP_SKIP_PAD" not in _os.environ:
                    _rt_upd["skip_pad"] = bool(_m_rt["skip_pad"])
                if "workset" in _m_rt and "VARLOOP_WORKSET" not in _os.environ:
                    _rt_upd["workset"] = bool(_m_rt["workset"])
                if "workset_min_len" in _m_rt and "VARLOOP_WORKSET_MIN_LEN" not in _os.environ:
                    _rt_upd["workset_min_len"] = int(_m_rt["workset_min_len"])
                if "u1_embed" in _m_rt and "VARLOOP_U1_A16_EMBED" not in _os.environ:
                    _rt_upd["u1_a16_embed"] = bool(_m_rt["u1_embed"])
                if "p1_conf_guard" in _m_rt and "VARLOOP_P1_CONF_GUARD" not in _os.environ:
                    _rt_upd["p1_conf_guard"] = float(_m_rt["p1_conf_guard"])
                if "postcoda_clean_cd" in _m_rt and "VARLOOP_POSTCODA_CLEAN_CD" not in _os.environ:
                    _rt_upd["postcoda_clean_cd"] = float(_m_rt["postcoda_clean_cd"])
                if _rt_upd:
                    self.rt_cfg = _dc_replace(self.rt_cfg, **_rt_upd)
        self.auto_mode = self.rt_cfg.auto_mode
        self._cd_kw = {
            "cd_ref": self.rt_cfg.cd_ref,
            "outlier_thresh": self.rt_cfg.cd_outlier_thresh,
            "rms_match": self.rt_cfg.cd_rms_match,
        }
        if self.rt_cfg.max_passes_override is not None:
            self.cfg_vl.max_passes = max(self.cfg_vl.max_passes, self.rt_cfg.max_passes_override)

        self.num_passes = self.cfg_vl.default_passes if num_passes is None else int(num_passes)
        if not 1 <= self.num_passes <= self.cfg_vl.max_passes:
            raise ValueError(f"varloop_passes {self.num_passes} out of range 1..{self.cfg_vl.max_passes}")
        exit_tau_off = isinstance(exit_tau, str) and exit_tau.strip().lower() == "off"
        if exit_tau is None or exit_tau_off:
            self.exit_tau = None
        elif isinstance(exit_tau, bool):
            raise ValueError(f"varloop_exit_tau must be in [0, 1] or 'off', got {exit_tau!r}")
        else:
            self.exit_tau = float(exit_tau)
            if not (_math.isfinite(self.exit_tau) and 0.0 <= self.exit_tau <= 1.0):
                raise ValueError(f"varloop_exit_tau must be in [0, 1] or 'off', got {exit_tau!r}")
        self.contrast_omega = 0.0 if contrast_omega is None else float(contrast_omega)
        if not _math.isfinite(self.contrast_omega) or self.contrast_omega < 0.0:
            raise ValueError(f"varloop_contrast_omega must be finite and >= 0, got {contrast_omega!r}")

        self.types = list(cfg.layer_types[:n])
        self.window = int(cfg.sliding_window)
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        self.last_idx = n - 1
        if bidir_layers is not None:
            bset = set(bidir_layers)
            self.bidir_layer = [i in bset for i in range(n)]
            vl.refuse_sliding_bidir(model_dir, self.types, self.bidir_layer)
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

        self.gates = vl.PackedCoreGates.from_dir(model_dir, self.cfg_vl, cfg.hidden_size, dev, dt)
        self.core_gate = vl.CoreGateProbe.from_dir(model_dir, dev, hidden_size=cfg.hidden_size,
                                                   has_adapter=has_adapter)  # (not read under --adapter)
        self.pass2_lora = vl.PackedPass2LoRA.from_dir(model_dir, dev, dt, layers=self.layers, cfg_vl=self.cfg_vl)
        if (self.exit_tau is None and not exit_tau_off and self.auto_mode != "off"
                and not has_adapter and self.num_passes > 1):
            if self.cfg_vl.default_exit_tau is not None:
                self.exit_tau = self.cfg_vl.default_exit_tau
            elif not self.cfg_vl.default_exit_tau_off and self.core_gate is not None and self.v6v7 is not None:
                self.exit_tau = 0.88

        # Merge dense gate/up projections and optionally quantize dense linears + MoE experts (Coda/boundary stay BF16!)
        coda_start = lc.n_prelude + lc.n_core
        row_end = n - fp8_bf16_layers if fp8_bf16_layers > 0 else n
        self.qkv = {}
        self.gu = {}
        self.fp8_experts = {}
        self.merged = self._merge() if merge else 0
        self.u1_a16_stats = self._quant_u1_a16(model_dir, weights_digest=weights_digest, has_adapter=has_adapter,
                                               model=model)
        if (not self.rt_cfg.fp8_experts and self.rt_cfg.auto_mode != "off"
                and fp8 in ("row", "block") and "VARLOOP_FP8_EXPERTS" not in _os.environ):
            meta = _read_u1a16_meta(model_dir)
            if meta is not None and meta.get("fp8_experts") is True:
                self.rt_cfg = _dc_replace(self.rt_cfg, fp8_experts=True)
        if fp8 == "row":
            self.fp8 = self._quant_rowfp8(fp8_bf16_layers, row_end)
        elif fp8 in ("block", "int8"):
            self.fp8 = self._quant_block(fp8_bf16_layers, coda_start, int8=fp8 == "int8")
        else:
            self.fp8 = 0
        if merge:
            self.merged += self._fuse_qkv()
        self.args = self._layer_args()
        self._has_moe = any(c.has_moe for _, c in self.args)
        # packed 4-bit experts (expert_format had16_int4_g32_v1, basal-cortex-1.0-expert-compact)
        self._packed_experts = any("experts_w4" in p for p, _ in self.args)
        # the mask-free fast path (fast_kernels) reads two-way in attn512_twoway, which takes these head sizes; a global
        # layer of another size would fall back to causal attention there and lose its two-way reading, so such a
        # model keeps the dense masks (every Gemma 4 global layer is 512 wide)
        self._fast_global_ok = all(c.d in (64, 128, 256, 512) for _, c in self.args if not c.sliding)
        # torch's FlashAttention-2 op runs here (an sm80+ GPU, and a torch built with it: not a native Windows wheel);
        # the op's name is there in every build, so _attend asks this, and takes SDPA where it is False
        from .engine import torch_varlen_available
        self._fa2_ok = torch_varlen_available(torch.bfloat16) is None
        # (WorkSet, PostCoda Clean CD and the pass-1 guard act from pass 2 on; WorkSet only on dense models when
        # either exit_tau is None or core_gate is present: set where they do nothing, they turn neither policy nor sig)
        self._workset_live = bool(
            self.rt_cfg.workset and not self._has_moe and self.num_passes > 1
            and (self.exit_tau is None or self.core_gate is not None)
        )
        self.uses_v6v7_operating_point = bool(
            self.v6v7 is not None or self._workset_live or self.num_passes > 1 and (
                self.rt_cfg.postcoda_clean_cd > 0.0 or self.rt_cfg.p1_conf_guard > 0.0)
        )
        self.needs_readout_for_guard = bool(self.rt_cfg.p1_conf_guard > 0.0 and self.num_passes > 1)
        if self.u1_a16_stats is not None:
            u1_tag = f"u1a16:{self.u1_a16_stats['spec']}" + ("+emb" if self.u1_a16_stats["pack_emb"] else "")
            base_q = "fp8" if fp8 in ("row", "block") else ("int8" if fp8 == "int8" else None)
            self.resolved_quant = f"{base_q}+{u1_tag}" if base_q else u1_tag
        else:
            self.resolved_quant = None
        if dev.type == "cuda":
            vk.prepare()
        self.last_exit_stats = None
        self.exit_totals = {
            "exited": 0, "deep": 0, "guarded": 0, "calls": 0,
            "mode": "core_gate" if self.core_gate is not None else "coda_lens",
        }

    def _rms(self, x, w, eps):
        if self.rt_cfg.fast_kernels:
            return vk.gemma4_rms(x, w, eps)
        return _gemma4_rms_ref(x, w, eps)

    def _count_guarded(self, passes, rows, keep, T, st):
        """Rows of `rows` the pass-1 guard kept (`keep`) answer with pass 1's output: they report 1 pass and count as
        exited, not deep (they still ran the deep passes; "guarded" counts them), in this call's stats `st` and, under
        the lock of _count_exits, in exit_totals (lanes share the graph). -> whether any row was kept, with one host
        sync, as before."""
        kept = int(keep.sum().item())
        if kept:
            passes[rows[keep]] = 1
            st["exited"] += kept
            st["deep"] -= kept
            st["guarded"] = st.get("guarded", 0) + kept
            st["mean_passes"] = (st["exited"] + st["deep"] * T) / max(1, st["exited"] + st["deep"])
            with _EXITS:
                self.exit_totals["exited"] += kept
                self.exit_totals["deep"] -= kept
                self.exit_totals["guarded"] += kept
        return kept > 0

    def capture_blocker(self) -> str | None:
        """Why the fixed-pass forwards (forward, forward_suffix: GraphBackend captures them on first use when prefix
        sharing is on) read values on the host, which a CUDA graph capture cannot do, or None. GraphBackend runs them
        without a graph then."""
        if not self._has_moe:
            return None
        x = torch.empty((1, self.cfg.hidden_size), dtype=self.dtype, device=self.dev)
        for P, C in self.args:
            if not C.has_moe:
                continue
            if "experts_w4" in P:
                continue
            fe = P.get("experts_fp8")
            if not (vk._can_grouped_fp8_mm(x, fe) and vk.prepare() if fe is not None
                    else vk._can_grouped_mm(x, P["experts_gu"])):
                return ("its MoE layers run the per-expert fallback here (the grouped kernels need "
                        + ("an sm89+ GPU for FP8 experts" if fe is not None else "an sm90+ GPU and torch._grouped_mm")
                        + "), which picks the experts on the host")
        return None

    def signature_options(self) -> dict | None:
        """Canonical sorted dict of active effective VarLoop settings for decision_rules signature, else None."""
        c = self.rt_cfg
        ws_live = self._workset_live
        post_cd_live = self.num_passes > 1 and c.postcoda_clean_cd > 0.0
        p1_guard_live = self.num_passes > 1 and c.p1_conf_guard > 0.0
        riccati_live = self.num_passes >= 3 and c.riccati_rho > 0.0
        cd_live = self.contrast_omega > 0.0 and self.num_passes > 1
        skip_pad_live = bool(c.skip_pad and self._has_moe)
        fp8_exp_live = bool(c.fp8_experts and self.fp8_experts)
        active = (
            self.uses_v6v7_operating_point
            or self.u1_a16_stats is not None
            or c.taps
            or riccati_live
            or c.max_passes_override is not None
            or fp8_exp_live
            or c.fast_kernels
            or skip_pad_live
            or self._packed_experts
            or (cd_live and (c.cd_ref != "first" or c.cd_outlier_thresh > 0.0 or c.cd_rms_match))
        )
        if not active:
            return None
        opts = {
            "workset": ws_live,
            "postcoda_clean_cd": c.postcoda_clean_cd if post_cd_live else 0.0,
            "p1_conf_guard": c.p1_conf_guard if p1_guard_live else 0.0,
            "u1_a16_layers": self.u1_a16_stats["spec"] if self.u1_a16_stats else None,
            "u1_a16_embed": bool(self.u1_a16_stats["pack_emb"]) if self.u1_a16_stats else False,
            "fp8_experts": fp8_exp_live,
            "fast_kernels": c.fast_kernels,
            "skip_pad": skip_pad_live,
        }
        if self._packed_experts:
            opts["expert_format"] = "had16_int4_g32_v1"
        if ws_live:
            opts["workset_v2"] = c.workset_v2
            opts["workset_suffix"] = c.workset_suffix
            opts["workset_topk"] = c.workset_topk
            opts["workset_coda"] = c.workset_coda
        if c.taps:
            opts["taps"] = True
            opts["taps_eta3"] = c.taps_eta3
            opts["taps_eta4"] = c.taps_eta4
        if riccati_live:
            opts["riccati_rho"] = c.riccati_rho
        if c.max_passes_override is not None:
            opts["max_passes_override"] = c.max_passes_override
        if cd_live:
            if c.cd_ref != "first":
                opts["cd_ref"] = c.cd_ref
            if c.cd_outlier_thresh > 0.0:
                opts["cd_outlier_thresh"] = c.cd_outlier_thresh
            if c.cd_rms_match:
                opts["cd_rms_match"] = True
        return opts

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
            elif all(isinstance(x, u1a.PackedU1A16Linear) and x.bias is None for x in mods):
                fused, sizes = u1a.PackedU1A16Linear.fuse(mods)
                self.gu[i] = (fused, sizes)
                m.gate_proj = None
                m.up_proj = None
                n += 1
            elif all(isinstance(x, vk.RowFP8Linear) and x.bias is None for x in mods):
                sizes = [x.out_features for x in mods]
                wq = torch.cat([x.weight for x in mods], dim=0).contiguous()
                ws = torch.cat([x.weight_scale for x in mods], dim=1).contiguous()
                f = vk.RowFP8Linear(wq, ws, None)
                o = 0
                for name, k in zip(("gate_proj", "up_proj"), sizes):
                    setattr(m, name, f.part(o, k))
                    o += k
                self.gu[i] = (f, sizes)
                n += 1
        return n

    @torch.no_grad()
    def _fuse_qkv(self):
        n = 0
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            names = ("q_proj", "k_proj") if a.v_proj is None else ("q_proj", "k_proj", "v_proj")
            mods = [getattr(a, nm) for nm in names]
            if any(x is None for x in mods):
                continue
            if all(isinstance(x, u1a.PackedU1A16Linear) for x in mods) and len({x.bias is None for x in mods}) == 1:
                fused, sizes = u1a.PackedU1A16Linear.fuse(mods)
                off = 0
                for nm, sz in zip(names, sizes):
                    setattr(a, nm, fused.part(off, sz))
                    off += sz
                self.qkv[i] = (fused, sizes)
                n += 1
            elif all(isinstance(x, vk.RowFP8Linear) for x in mods) and len({x.bias is None for x in mods}) == 1:
                sizes = [x.out_features for x in mods]
                wq = torch.cat([x.weight for x in mods], dim=0).contiguous()
                ws = torch.cat([x.weight_scale for x in mods], dim=1).contiguous()
                b = None if mods[0].bias is None else torch.cat([x.bias for x in mods], dim=0).contiguous()
                fused = vk.RowFP8Linear(wq, ws, b)
                off = 0
                for nm, sz in zip(names, sizes):
                    setattr(a, nm, fused.part(off, sz))
                    off += sz
                self.qkv[i] = (fused, sizes)
                n += 1
            elif all(type(x) is torch.nn.Linear and x.bias is None for x in mods):
                w, sizes = blockquant.fuse(mods)
                lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta", dtype=w.dtype)
                lin.weight = torch.nn.Parameter(w, requires_grad=False)
                self.qkv[i] = (lin, sizes)
                n += 1
            elif (all(isinstance(x, blockquant.BlockLinear) and x.bias is None for x in mods)
                  and len({type(x) for x in mods}) == 1
                  and all(x.out_features % blockquant.BLOCK == 0 for x in mods)):
                sizes = [x.out_features for x in mods]
                wq = torch.cat([x.weight for x in mods], dim=0).contiguous()
                ws = torch.cat([x.weight_scale for x in mods], dim=0).contiguous()
                fused = type(mods[0])(wq, ws, None)
                off = 0
                for nm, sz in zip(names, sizes):
                    setattr(a, nm, fused.part(off, sz))
                    off += sz
                self.qkv[i] = (fused, sizes)
                n += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n

    def _dense_projections(self, i):
        """The (module, name) pairs of layer i's dense linears that the quantisers convert one by one: attention, down,
        and gate / up where they are not merged into self.gu (--merge off), which the quantisers convert merged."""
        a, m = self.layers[i].self_attn, self.layers[i].mlp
        pairs = [(a, "q_proj"), (a, "k_proj"), (a, "v_proj"), (a, "o_proj"), (m, "down_proj")]
        return pairs + ([] if i in self.gu else [(m, "gate_proj"), (m, "up_proj")])

    def _u1_a16_weight_fingerprint(self, u1_set, pack_emb: bool, weights_digest: str | None) -> str:
        """Deterministic digest of live target weights + packer version so cache keys never collide across
        --adapter merges, derived weights, or modified tensors."""
        h = _hashlib.sha256()
        h.update(f"packer={u1a.U1A16_PACKER_VERSION};fp={U1A16_FINGERPRINT_VERSION};wd={weights_digest or ''};"
                 f"emb={int(pack_emb)}".encode())

        w_dev = {}  # the position weights, moved to each device once

        def _feed(tag: str, t: torch.Tensor):
            if t.device not in w_dev:
                w_dev[t.device] = _bit_sum_weights().to(t.device)
            chunk_sums, samp = _tensor_exact_bit_summary(t, w_dev[t.device])
            sums_s = ",".join(str(v) for v in chunk_sums)
            h.update(f"|{tag}:{tuple(t.shape)}:{t.dtype}:{sums_s}:".encode())
            h.update(samp)

        for i in sorted(u1_set):
            if i >= len(self.layers):
                continue
            for holder, name in self._dense_projections(i):
                sub = getattr(holder, name, None)
                if sub is not None and isinstance(sub, torch.nn.Linear):
                    _feed(f"L{i}.{name}", sub.weight)
            if i in self.gu and isinstance(self.gu[i][0], torch.nn.Linear):
                _feed(f"L{i}.gu", self.gu[i][0].weight)
        if pack_emb:
            _feed("embed", self.lm.embed_tokens.weight)
        return h.hexdigest()[:24]

    @torch.no_grad()
    def _quant_u1_a16(self, model_dir, weights_digest: str | None = None, has_adapter: bool = False, model=None):
        _OUTER17 = {1, 2, 3, 4, 6, 7, 8, 9, 10, 37, 38, 39, 40, 42, 43, 44, 45}
        _SLIDING37 = {1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 37, 38, 39, 40, 42, 43, 44, 45}
        mdir = _Path(model_dir)
        env_spec = self.rt_cfg.u1_a16_layers
        if env_spec is not None:
            env_spec = env_spec.strip()
        pack_emb = self.rt_cfg.u1_a16_embed
        meta = _read_u1a16_meta(mdir)
        if (not pack_emb and self.rt_cfg.auto_mode != "off"
                and "VARLOOP_U1_A16_EMBED" not in _os.environ
                and meta is not None and meta.get("u1_embed") is True):
            pack_emb = True
        spec = None
        if env_spec is not None:
            if env_spec and env_spec.lower() not in ("off", "none", "false"):
                spec = env_spec
        else:
            if self.rt_cfg.auto_mode != "off":
                if meta is not None:
                    raw_u1 = meta.get("u1_layers")
                    if raw_u1 is not None:
                        if not isinstance(raw_u1, list) or not all(
                            isinstance(x, int) and not isinstance(x, bool) for x in raw_u1
                        ):
                            raise ValueError(
                                f"{mdir / 'u1a16_gauge_meta.json'}: u1_layers must be a list of integers, "
                                f"got {raw_u1!r}"
                            )
                        u1_from_meta = set(raw_u1)
                    else:
                        u1_from_meta = set()
                    if u1_from_meta:
                        spec = ",".join(str(x) for x in sorted(u1_from_meta))
        if spec is None:
            if not pack_emb:
                return None
            u1_set = set()
        elif spec.lower() == "outer17":
            u1_set = set(_OUTER17)
        elif spec.lower() == "sliding37":
            u1_set = set(_SLIDING37)
        else:
            try:
                u1_set = {int(x) for x in spec.split(",") if x.strip()}
            except ValueError:
                raise ValueError(f"VARLOOP_U1_A16_LAYERS: invalid layer spec {spec!r}") from None
        bad = sorted(i for i in u1_set if not 0 <= i < len(self.layers))
        if bad:  # (a negative index packed a layer counted from the end, one past the last was skipped silently)
            where = "VARLOOP_U1_A16_LAYERS" if env_spec is not None else str(mdir / "u1a16_gauge_meta.json")
            raise ValueError(f"{where}: W4A16 layers {bad} are not layers of this model (0..{len(self.layers) - 1}); "
                             "name layers it has, or set VARLOOP_U1_A16_LAYERS=off to serve them unpacked")
        if not u1_set:
            if not pack_emb:
                return None
            spec = "none"
        elif u1_set == _OUTER17:
            spec = "outer17"
        elif u1_set == _SLIDING37:
            spec = "sliding37"
        else:
            spec = ",".join(str(x) for x in sorted(u1_set))
        if meta is not None and meta.get("physical_compact") is True:
            n_prepacked = 0
            for i in sorted(u1_set):
                if i < len(self.layers):
                    for holder, name in self._dense_projections(i):
                        if isinstance(getattr(holder, name, None), u1a.PackedU1A16Linear):
                            n_prepacked += 1
                    if i in self.gu and isinstance(self.gu[i][0], u1a.PackedU1A16Linear):
                        n_prepacked += 1
            return {
                "spec": spec,
                "n_u1_layers": len(u1_set),
                "n_u1_modules": n_prepacked,
                "pack_emb": isinstance(self.lm.embed_tokens, u1a.PackedU1A16Embedding),
                "cache_file": "physical_compact",
                "weight_fingerprint": str(meta.get("weight_fingerprint", "physical_compact")),
            }
        dev = self.lm.norm.weight.device
        r_mat = u1a.get_had16_3_matrix(dev, torch.float32)

        # 1. Shipped read-only cache inside model_dir: ONLY valid when no adapter was merged AND its safetensors
        #    metadata matches live weights_fingerprint + packer_version + spec + pack_emb.
        # 2. Otherwise use basal's XDG cache directory keyed by live weights digest + spec + packer version;
        #    NEVER write into model_dir / HF snapshot (preserves model_content_id & --strict-calibration).
        shipped_p = mdir / f"u1_a16_cache_{spec}_emb{int(pack_emb)}.safetensors"
        fp = self._u1_a16_weight_fingerprint(u1_set, pack_emb, weights_digest)
        expected_meta = {
            "weight_fingerprint": fp,
            "packer_version": str(u1a.U1A16_PACKER_VERSION),
            "spec": str(spec),
            "pack_emb": str(int(pack_emb)),
        }
        safe_spec = spec.replace(",", "-")
        cache_root = agree.cache_home() / "basal" / "u1_a16"
        user_cache_p = cache_root / f"u1_a16_{safe_spec}_emb{int(pack_emb)}_{u1a.U1A16_PACKER_VERSION}_{fp}.safetensors"

        # caches found but not used, reported once it is known whether this start packs: a stale shipped cache beside
        # a complete user cache was reported as "repacking" at every start, though nothing was packed
        rejected = []

        def _load_verified_cache(path: _Path):
            try:
                with _st_open(str(path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                    if any(meta.get(k) != v for k, v in expected_meta.items()):
                        rejected.append((f"ignoring stale or unverified W4A16 cache {path}", f"{path} is stale or unverified"))
                        return None
                    return {k: sf.get_tensor(k) for k in sf.keys()}
            except Exception as exc:
                rejected.append((f"could not read W4A16 cache {path}: {exc}", f"{path} could not be read ({exc})"))
                return None

        def _entry(c, key, n_out, k_in):
            """The (qweight, scales) of `key` in cache c when both are there in this weight's shapes and the packer's
            dtypes, else None: it is packed again (a cache cut short, or written for other shapes)."""
            q, sc = (None, None) if c is None else (c.get(f"{key}.q"), c.get(f"{key}.s"))
            if (q is None or sc is None or tuple(q.shape) != (n_out, k_in // 2) or tuple(sc.shape) != (n_out, k_in // 32)
                    or q.dtype != torch.uint8 or sc.dtype != torch.float16):
                return None
            return q, sc

        # every entry a complete pack holds (key -> the packed weight's [out, in]), so an incomplete cache is known
        # before it is used: the shipped one gives way to a complete user cache, and a repaired pack is written
        wanted = {}
        for i in sorted(u1_set):
            for holder, name in self._dense_projections(i):
                if isinstance(getattr(holder, name, None), torch.nn.Linear):
                    wanted[f"L{i}.{name}"] = tuple(getattr(holder, name).weight.shape)
            if i in self.gu and isinstance(self.gu[i][0], torch.nn.Linear):
                wanted[f"L{i}.gu"] = tuple(self.gu[i][0].weight.shape)
        if pack_emb:
            wanted["embed"] = tuple(self.lm.embed_tokens.weight.shape)

        def _complete(c):
            return all(_entry(c, key, *shape) is not None for key, shape in wanted.items())

        cached = None
        cache_source = None
        for path in ([] if has_adapter else [shipped_p]) + [user_cache_p]:
            found = _load_verified_cache(path) if path.exists() else None
            if found is not None and (cached is None or _complete(found)):
                cached, cache_source = found, str(path)
            if found is not None and _complete(found):
                break

        def _cached(key, n_out, k_in):
            return _entry(cached, key, n_out, k_in)

        to_save = {}  # the complete pack, written to the user cache when anything had to be packed
        repacked = False
        n_mod = 0
        for i in sorted(u1_set):
            if i >= len(self.layers):
                continue
            m = self.layers[i].mlp
            for holder, name in self._dense_projections(i):
                sub = getattr(holder, name, None)
                if sub is None or not isinstance(sub, torch.nn.Linear):
                    continue
                bias = sub.bias.detach().clone() if sub.bias is not None else None
                kp = f"L{i}.{name}"
                hit = _cached(kp, *sub.weight.shape)
                if hit is not None:
                    q_u8, sc_h = hit
                else:
                    q_u8, sc_h = u1a.pack_u1_had16_a16(sub.weight.detach(), r_mat)
                    repacked = True
                to_save[f"{kp}.q"], to_save[f"{kp}.s"] = q_u8, sc_h
                setattr(holder, name, u1a.PackedU1A16Linear(q_u8.to(dev), sc_h.to(dev), r_mat, bias).to(dev))
                del sub
                n_mod += 1
            if i in self.gu and isinstance(self.gu[i][0], torch.nn.Linear):
                gu_lin, sizes = self.gu[i]
                kp = f"L{i}.gu"
                hit = _cached(kp, *gu_lin.weight.shape)
                if hit is not None:
                    q_u8, sc_h = hit
                else:
                    q_u8, sc_h = u1a.pack_u1_had16_a16(gu_lin.weight.detach(), r_mat)
                    repacked = True
                to_save[f"{kp}.q"], to_save[f"{kp}.s"] = q_u8, sc_h
                self.gu[i] = (u1a.PackedU1A16Linear(q_u8.to(dev), sc_h.to(dev), r_mat, None).to(dev), sizes)
                m.gate_proj = None
                m.up_proj = None
                del gu_lin
                n_mod += 1
        if pack_emb:
            old_emb = self.lm.embed_tokens
            emb_scale = float(getattr(old_emb, "scalar_embed_scale", getattr(old_emb, "embed_scale", _math.sqrt(float(self.cfg.hidden_size)))))
            # a head tied to the embedding (Gemma 4's) shares its matrix: it reads the same packed rows below, and the
            # dense matrix is released (kept, it doubled the memory and the readout read other weights than the input)
            head = getattr(model, "lm_head", None)
            tied = isinstance(getattr(head, "weight", None), torch.Tensor) and head.weight.data_ptr() == old_emb.weight.data_ptr()
            hit = _cached("embed", *old_emb.weight.shape)
            if hit is not None:
                q_e, s_e = hit
            else:
                q_e, s_e = u1a.pack_u1_had16_a16(old_emb.weight.detach(), r_mat)
                repacked = True
            to_save["embed.q"], to_save["embed.s"] = q_e, s_e
            self.lm.embed_tokens = u1a.PackedU1A16Embedding(q_e.to(dev), s_e.to(dev), r_mat, embed_scale=emb_scale,
                                                            out_dtype=old_emb.weight.dtype).to(dev)
            if tied:
                model.lm_head = u1a.PackedU1A16Head(self.lm.embed_tokens)
            del old_emb, head
        if n_mod == 0 and not pack_emb:
            return None
        if repacked:
            for warning, _ in rejected:
                print(f"basal: warning: {warning} (repacking from live weights)", file=_sys.stderr, flush=True)
        elif rejected:
            print(f"basal: W4A16 cache {cache_source} used; " + "; ".join(why for _, why in rejected),
                  file=_sys.stderr, flush=True)
        if repacked and len(to_save) > 0:
            tmp_p = None
            try:
                cache_root.mkdir(parents=True, exist_ok=True)
                tmp_p = user_cache_p.with_name(f".{user_cache_p.name}.{_os.getpid()}.{_threading.get_ident()}.tmp")
                _st_save(to_save, str(tmp_p), metadata=expected_meta)
                _os.chmod(tmp_p, _new_file_mode(cache_root))  # (safetensors writes 0o600)
                _os.replace(tmp_p, user_cache_p)
                cache_source = str(user_cache_p)
            except Exception as exc:
                if tmp_p is not None:
                    try:
                        tmp_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                print(
                    f"basal: warning: could not write W4A16 cache {user_cache_p}: {exc} (serving without cache)",
                    file=_sys.stderr, flush=True,
                )
            del to_save
        _gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "spec": spec,
            "n_u1_layers": len(u1_set),
            "n_u1_modules": n_mod,
            "pack_emb": pack_emb,
            "cache_file": cache_source,
            "weight_fingerprint": fp,
        }

    @torch.no_grad()
    def _quant_rowfp8(self, keep_start, end_layer):
        """Quantize dense linears in [keep_start, end_layer) to cuBLAS Rowwise-FP8; keeps boundary layers & gates BF16."""
        cls = vk.RowFP8Linear
        n = 0
        for i, layer in enumerate(self.layers):
            if i < keep_start or i >= end_layer:
                continue
            m = layer.mlp
            for mod, name in self._dense_projections(i):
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
            if (self.rt_cfg.fp8_experts and bool(getattr(layer, "enable_moe_block", False))
                    and vk.FP8Experts.fits(getattr(layer, "experts", None))):
                self.fp8_experts[i] = vk.FP8Experts.of(layer.experts)
                layer.experts = self.fp8_experts[i]
                n += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return n

    @torch.no_grad()
    def _quant_block(self, keep_start, coda_start, int8=False):
        """Quantize dense Prelude (>= keep_start) & Core linears (+ opt-in/V6 FP8 MoE experts); ALL Coda & gates stay BF16!"""
        cls = int8block.Int8BlockLinear if int8 else fp8block.BlockFP8Linear
        dev = next((p.device for layer in self.layers for p in layer.parameters()), self.dev)
        if int8:
            int8block.build()
        else:
            fp8block.FORMAT.build()
            fp8block.sm90(dev)  # which GEMM the layers run (FlashInfer's on Hopper), decided before they are compiled
        n = 0
        for i, layer in enumerate(self.layers):
            if i < keep_start or i >= coda_start:
                continue
            m = layer.mlp
            for mod, name in self._dense_projections(i):
                sub = getattr(mod, name, None)
                if sub is not None and isinstance(sub, torch.nn.Linear) and blockquant.fits(sub):
                    setattr(mod, name, cls.of(sub))
                    n += 1
            if i in self.gu and isinstance(self.gu[i][0], torch.nn.Linear) and blockquant.fits(self.gu[i][0]) and all(k % blockquant.BLOCK == 0 for k in self.gu[i][1]):
                f = cls.of(self.gu[i][0])
                o = 0
                for name, k in zip(("gate_proj", "up_proj"), self.gu[i][1]):
                    setattr(m, name, f.part(o, k))
                    o += k
                self.gu[i] = (f, self.gu[i][1])
                n += 1
            if (not int8 and self.rt_cfg.fp8_experts and bool(getattr(layer, "enable_moe_block", False))
                    and vk.FP8Experts.fits(getattr(layer, "experts", None))):
                self.fp8_experts[i] = vk.FP8Experts.of(layer.experts)
                layer.experts = self.fp8_experts[i]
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
            if i in self.qkv:
                P["qkv"] = _vl_params(self.qkv[i][0])
                P["qkv_sizes"] = self.qkv[i][1]
            if i in self.gu:
                P["gu"] = _vl_params(self.gu[i][0])
            else:
                P["gate"], P["up"] = _vl_params(m.gate_proj), _vl_params(m.up_proj)
            if has_moe:
                P["ln_pre2"] = layer.pre_feedforward_layernorm_2.weight
                P["ln_ff1"] = layer.post_feedforward_layernorm_1.weight
                P["ln_ff2"] = layer.post_feedforward_layernorm_2.weight
                P["router"] = layer.router
                from .compact_experts import PackedExperts
                if isinstance(layer.experts, PackedExperts):
                    P["experts_w4"] = layer.experts
                elif i in self.fp8_experts:
                    P["experts_fp8"] = self.fp8_experts[i]
                else:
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
                if D <= 256 and q.dtype in (torch.bfloat16, torch.float16) and self._fa2_ok:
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
                if sliding_window is not None and k.shape[2] > sliding_window:
                    # (no FlashAttention-2 here: the window as a mask, on the masked kernel below)
                    mask = _causal_window_mask(Sq, k.shape[2], int(sliding_window), q.device)
                else:
                    g = H // k.shape[1]
                    if g > 1:
                        k = k.repeat_interleave(g, dim=1)
                        v = v.repeat_interleave(g, dim=1)
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
            g = H // k.shape[1]
            # Readout: one query per head, one mask shared by every head.
            # Group the queries instead of materializing g copies of all K/V.
            # Only the compact models read this way: every other model keeps the
            # path its calibration and published numbers were measured on.
            group_readout = self._packed_experts or (self.chunk_long and k.shape[2] > 4096)
            if group_readout and g > 1 and Sq == 1 and (mask is None or mask.shape[1] == 1):
                with sdpa_kernel([SDPBackend.MATH]):
                    grouped = q.reshape(B, k.shape[1], g, D)
                    return F.scaled_dot_product_attention(grouped, k, v, attn_mask=mask,
                                                          scale=scale).reshape_as(q)
            if g > 1:
                k = k.repeat_interleave(g, dim=1)
                v = v.repeat_interleave(g, dim=1)
            with sdpa_kernel([SDPBackend.MATH]):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        if mask is None and is_causal_plain and sliding_window is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
        if mask is None and is_causal_plain:
            mask = _causal_window_mask(q.shape[2], k.shape[2], int(sliding_window), q.device)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=True)

    @staticmethod
    def _moe_run(h_ff2_flat, top_k_index, top_k_weights, P):
        if "experts_w4" in P:
            return P["experts_w4"](h_ff2_flat, top_k_index, top_k_weights)
        if "experts_fp8" in P:
            return vk.grouped_moe_forward_fp8(h_ff2_flat, top_k_index, top_k_weights, P["experts_fp8"])
        return vk.grouped_moe_forward(h_ff2_flat, top_k_index, top_k_weights, P["experts_gu"], P["experts_down"])

    @staticmethod
    def _active_indices(B: int, L: int, ro: torch.Tensor | None, twl: torch.Tensor | None = None):
        """Return 1D flat indices of non-padding tokens when B > 1 has right-padding, else None. Only MoE layers read them (the
        callers ask only when the model has one): on a dense model they would cost two host syncs for nothing."""
        if B <= 1 or ro is None:
            return None
        max_pos = ro.amax(dim=1)
        if twl is not None:
            max_pos = torch.maximum(max_pos, twl)
        if int(max_pos.amin().item()) >= L - 1:
            return None
        pos = torch.arange(L, device=ro.device)[None].expand(B, L)
        return (pos <= max_pos[:, None]).reshape(-1).nonzero(as_tuple=False).squeeze(-1)

    def _rotate_q(self, raw, weight, eps, cos, sin):
        # A long global query has 8192 channels. Bound intermediate tensors
        # while retaining the same norm, arithmetic and token positions.
        if not self.chunk_long or raw.shape[1] <= 4096:
            return _gemma4_rot(self._rms(raw, weight, eps), cos, sin)
        # K/V are already normalized and the raw query projection is dead.
        # Store only in the query slice of a fused QKV projection.
        out = raw.transpose(1, 2)
        for start in range(0, raw.shape[1], 1024):
            part = slice(start, start + 1024)
            x = self._rms(raw[:, part], weight, eps)
            out[:, :, part] = _gemma4_rot(x, cos[:, part], sin[:, part])
        return out

    def _dense_ff_chunks(self, h, P, C):
        """Bound long prefill gate/up, GELU and rotated down activations independently of KV length."""
        rows = h.flatten(0, 1)
        result = torch.empty_like(rows)
        for start in range(0, len(rows), 2048):
            x = rows[start:start + 2048]
            gu = _vl_rms_linear(x, P["ln_pre"], C.eps, P["gu"], self._rms)
            act = vk.gemma_gelu_mul(gu)
            del gu
            down = _vl_linear(act, P["down"])
            result[start:start + len(x)] = (x + self._rms(down, P["ln_ff"], C.eps)) * P["scalar"]
        return result.view_as(h)

    def _layer_step(self, phys_idx, logical_idx, h, rope_ctx, masks, kv, prefix, core_j=None,
                    v2_hat=None, v3_hat=None, beta_layer=None, ro=None, kv_only=False, active_idx=None,
                    pass_idx=None, coda_p_idx=0):
        P, C = self.args[phys_idx]
        B, S, D = h.shape
        t = self.types[phys_idx]
        cos, sin = rope_ctx[t]
        m = masks["full_bidir"] if (C.bidir and "full_bidir" in masks) else masks[t]
        gated = core_j is not None and v2_hat is not None and v3_hat is not None
        ctrl = self.v6v7

        p2 = self.pass2_lora if (gated and self.pass2_lora is not None and self.pass2_lora.has_layer(phys_idx)) else None
        qkv_parts = v_lin = q_prefused = None
        if not gated and ro is None and not kv_only and ctrl is None and "qkv" in P:
            h_q = h_k = h_v = None
            qkv_parts = _vl_rms_linear(h, P["ln_in"], C.eps, P["qkv"], self._rms).split(P["qkv_sizes"], dim=-1)
            q_prefused, k_lin = qkv_parts[0], qkv_parts[1]
            v_lin_pre = qkv_parts[2] if P["v"] is not None else None
        else:
            if gated:
                h_q, h_k, h_v = self.gates.apply_qkv_rmsnorm(
                    h, v2_hat, v3_hat, beta_layer[:, :3, :], core_j, P["ln_in"], C.eps, gemma_norm=True)
            else:
                h_q = h_k = h_v = self._rms(h, P["ln_in"], C.eps)
            if not gated and ro is None and not kv_only and "qkv" in P:
                qkv_parts = _vl_linear(h_q, P["qkv"]).split(P["qkv_sizes"], dim=-1)
                q_prefused, k_lin = qkv_parts[0], qkv_parts[1]
                v_lin_pre = qkv_parts[2] if P["v"] is not None else None
            else:
                k_lin = _vl_linear(h_k, P["k"])
                v_lin_pre = None
        if p2 is not None:
            k_lin = p2.apply(phys_idx, "k", h_k, k_lin)
        if ctrl is not None:
            k_lin = ctrl.apply_core(phys_idx, "k", pass_idx, h_k, k_lin) if gated else ctrl.apply_coda(phys_idx, "k", coda_p_idx, h_k, k_lin)
        k_raw = k_lin.view(B, S, C.kv_heads, C.d)
        if P["v"] is not None:
            v_lin = v_lin_pre if v_lin_pre is not None else _vl_linear(h_v, P["v"])
            if p2 is not None:
                v_lin = p2.apply(phys_idx, "v", h_v, v_lin)
            if ctrl is not None:
                v_lin = ctrl.apply_core(phys_idx, "v", pass_idx, h_v, v_lin) if gated else ctrl.apply_coda(phys_idx, "v", coda_p_idx, h_v, v_lin)
            v_raw = v_lin.view(B, S, C.kv_heads, C.d)
        else:
            v_raw = k_raw
        k = _gemma4_rot(self._rms(k_raw, P["k_norm"], C.eps), cos, sin)
        v = self._rms(v_raw, None, C.eps).transpose(1, 2)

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
                elif C.bidir and masks.get("twl") is not None:
                    tw_r = masks["twl"][:, None, None, None]
                    m = m | ((ro[:, None, :, None] <= tw_r) & (j_idx[None, None, None, :] <= tw_r))
            Sq = ro.shape[1]
        else:
            Sq = S

        q_lin = q_prefused if q_prefused is not None else _vl_linear(h_q, P["q"])
        if p2 is not None:
            q_lin = p2.apply(phys_idx, "q", h_q, q_lin)
        if ctrl is not None:
            q_lin = ctrl.apply_core(phys_idx, "q", pass_idx, h_q, q_lin) if gated else ctrl.apply_coda(phys_idx, "q", coda_p_idx, h_q, q_lin)
        q_raw = q_lin.view(B, Sq, C.heads, C.d)
        q = self._rotate_q(q_raw, P["q_norm"], C.eps, cos, sin)
        del qkv_parts, q_prefused, q_lin, q_raw, k_lin, k_raw, v_lin, v_lin_pre, v_raw, h_q, h_k, h_v
        if (ro is None and prefix is None and not C.sliding and m is None
                and masks.get("fast_global") and C.d in (64, 128, 256, 512)):
            o = vk.attn512_twoway(q, k, v, C.scale, twl=masks.get("twl") if C.bidir else None)
        else:
            o = self._attend(q, k, v, m, C.scale, is_causal_plain=(m is None), sliding_window=C.window)
        del q, k, v
        o_in = o.transpose(1, 2).reshape(B, Sq, C.heads * C.d)
        o = _vl_linear(o_in, P["o"])
        if p2 is not None:
            o = p2.apply(phys_idx, "o", o_in, o)
        if ctrl is not None:
            o = ctrl.apply_core(phys_idx, "o", pass_idx, o_in, o) if gated else ctrl.apply_coda(phys_idx, "o", coda_p_idx, o_in, o)
        h = h + self._rms(o, P["ln_attn"], C.eps)

        del o, o_in
        if self.chunk_long and not gated and not C.has_moe and ctrl is None and B * Sq > 4096 and "gu" in P:
            return self._dense_ff_chunks(h, P, C)
        residual = h
        skip_pad = C.has_moe and ro is None and active_idx is not None
        if gated:
            x_ff, h_ff1, h_ff2 = self.gates.apply_gemma_ff(
                h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j,
                P["ln_pre"], P["ln_pre2"] if C.has_moe else None, C.eps)
            gu = _vl_linear(h_ff1, P["gu"]) if "gu" in P else torch.cat([_vl_linear(h_ff1, P["gate"]), _vl_linear(h_ff1, P["up"])], -1)
            if p2 is not None:
                gu = p2.apply_gu(phys_idx, h_ff1, gu)
            if ctrl is not None:
                gu = ctrl.apply_core_gu(phys_idx, pass_idx, h_ff1, gu)
            act = vk.gemma_gelu_mul(gu)
            del gu, h_ff1
            ff_out = _vl_linear(act, P["down"])
            if p2 is not None:
                ff_out = p2.apply(phys_idx, "down", act, ff_out)
            if ctrl is not None:
                ff_out = ctrl.apply_core(phys_idx, "down", pass_idx, act, ff_out)
            if C.has_moe:
                h1 = self._rms(ff_out, P["ln_ff1"], C.eps)
                del ff_out, act
                x_flat = x_ff.reshape(-1, D)
                h_ff2_flat = h_ff2.reshape(-1, D)
                if skip_pad:
                    _, top_k_weights, top_k_index = P["router"](x_flat.index_select(0, active_idx))
                    h2_act = self._moe_run(h_ff2_flat.index_select(0, active_idx), top_k_index, top_k_weights, P)
                    h2_full = torch.zeros_like(x_flat)
                    h2_full.index_copy_(0, active_idx, h2_act)
                    ff_out = h1 + self._rms(h2_full.reshape_as(x_ff), P["ln_ff2"], C.eps)
                else:
                    _, top_k_weights, top_k_index = P["router"](x_flat)
                    h2 = self._moe_run(h_ff2_flat, top_k_index, top_k_weights, P).reshape_as(x_ff)
                    ff_out = h1 + self._rms(h2, P["ln_ff2"], C.eps)
        else:
            if not (ctrl is not None and coda_p_idx > 0) and "gu" in P:
                gu = _vl_rms_linear(h, P["ln_pre"], C.eps, P["gu"], self._rms)
            else:
                h_ff1 = self._rms(h, P["ln_pre"], C.eps)
                gu = _vl_linear(h_ff1, P["gu"]) if "gu" in P else torch.cat([_vl_linear(h_ff1, P["gate"]), _vl_linear(h_ff1, P["up"])], -1)
                if ctrl is not None and coda_p_idx > 0:
                    gu = ctrl.apply_coda_gu(phys_idx, coda_p_idx, h_ff1, gu)
            act_u = vk.gemma_gelu_mul(gu)
            del gu
            ff_out = _vl_linear(act_u, P["down"])
            if ctrl is not None and coda_p_idx > 0:
                ff_out = ctrl.apply_coda(phys_idx, "down", coda_p_idx, act_u, ff_out)
            if C.has_moe:
                h1 = self._rms(ff_out, P["ln_ff1"], C.eps)
                del ff_out, act_u
                x_flat = h.reshape(-1, D)
                if skip_pad:
                    x_act = x_flat.index_select(0, active_idx)
                    _, top_k_weights, top_k_index = P["router"](x_act)
                    h_ff2_act = self._rms(x_act, P["ln_pre2"], C.eps)
                    h2_act = self._moe_run(h_ff2_act, top_k_index, top_k_weights, P)
                    h2_full = torch.zeros_like(x_flat)
                    h2_full.index_copy_(0, active_idx, h2_act)
                    ff_out = h1 + self._rms(h2_full.reshape_as(h), P["ln_ff2"], C.eps)
                else:
                    _, top_k_weights, top_k_index = P["router"](x_flat)
                    h_ff2 = self._rms(x_flat, P["ln_pre2"], C.eps)
                    h2 = self._moe_run(h_ff2, top_k_index, top_k_weights, P).reshape_as(h)
                    ff_out = h1 + self._rms(h2, P["ln_ff2"], C.eps)

        return ((residual + self._rms(ff_out, P["ln_ff"], C.eps)) * P["scalar"]).to(h.dtype)

    def _plain_masks(self, B, L, dev, twl=None):
        # On CUDA BF16/FP16 when fast_kernels is enabled (V6/V7 or opt-in): sliding layers use FA2 sliding_window,
        # and global layers (256D/512D) use Triton attn512_twoway (causal & Two-Way) — ZERO [B, 1, L, L] masks in HBM!
        if self.rt_cfg.fast_kernels and self._fast_global_ok and dev.type == "cuda" and self._dtype_fast_fa2():
            return {
                "sliding_attention": None,
                "full_attention": None,
                "full_bidir": None,
                "twl": twl,
                "fast_global": True,
            }
        if twl is None and dev.type == "cuda" and self._dtype_fast_fa2():
            # (FlashAttention-2's causal window and causal global layers: no [L, L] tensor to build)
            return {"sliding_attention": None, "twl": None, "full_attention": None}
        i = torch.arange(L, device=dev)
        d = i[:, None] - i[None, :]
        causal = d >= 0
        if dev.type == "cuda" and self._dtype_fast_fa2():
            masks = {"sliding_attention": None, "twl": twl}
        else:
            masks = {"sliding_attention": (causal & (d < self.window))[None, None].expand(B, 1, L, L), "twl": twl}
        if twl is None:
            masks["full_attention"] = None
        else:
            j = i[None, :]
            in_tw = (i[:, None] <= twl[:, None, None]) & (j[None, :, :] <= twl[:, None, None])
            m_full = (causal[None] | in_tw)[:, None]
            masks["full_attention"] = causal[None, None].expand(B, 1, L, L)
            masks["full_bidir"] = m_full
        return masks

    def _dtype_fast_fa2(self):
        return self.dtype in (torch.bfloat16, torch.float16)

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

    def _layer_step_pass1_cache(self, phys_idx, h, rope_ctx, masks, core_kv_slot, capture_qk=False, active_idx=None, query_rows=None):
        """Pass-1 Core layer step that caches full-document (K_1, V_1) into `core_kv_slot` and, with capture_qk,
        returns `(h_out, q, k)`: WorkSet's salience reads them on the last global Core layer, in either block."""
        P, C = self.args[phys_idx]
        B, S, D = h.shape
        t = self.types[phys_idx]
        cos, sin = rope_ctx[t]
        m = masks["full_bidir"] if (C.bidir and "full_bidir" in masks) else masks[t]

        qkv_parts = h_in = None
        if "qkv" in P:
            qkv_parts = _vl_rms_linear(h, P["ln_in"], C.eps, P["qkv"], self._rms).split(P["qkv_sizes"], dim=-1)
            q_raw = qkv_parts[0].view(B, S, C.heads, C.d)
            k_raw = qkv_parts[1].view(B, S, C.kv_heads, C.d)
            v_raw = qkv_parts[2].view(B, S, C.kv_heads, C.d) if P["v"] is not None else k_raw
        else:
            h_in = self._rms(h, P["ln_in"], C.eps)
            k_raw = _vl_linear(h_in, P["k"]).view(B, S, C.kv_heads, C.d)
            v_raw = _vl_linear(h_in, P["v"]).view(B, S, C.kv_heads, C.d) if P["v"] is not None else k_raw
            q_raw = _vl_linear(h_in, P["q"]).view(B, S, C.heads, C.d)
        k = _gemma4_rot(self._rms(k_raw, P["k_norm"], C.eps), cos, sin)
        v = self._rms(v_raw, None, C.eps).transpose(1, 2)
        core_kv_slot[0] = k
        core_kv_slot[1] = v
        q = self._rotate_q(q_raw, P["q_norm"], C.eps, cos, sin)
        del qkv_parts, h_in, q_raw, k_raw, v_raw
        if not C.sliding and m is None and masks.get("fast_global") and C.d in (64, 128, 256, 512):
            o = vk.attn512_twoway(q, k, v, C.scale, twl=masks.get("twl") if C.bidir else None)
        else:
            o = self._attend(q, k, v, m, C.scale, is_causal_plain=(m is None), sliding_window=C.window)
        # Salience v2 only consumes the decision rows. Drop the full QKV
        # storage before the output projection, even on the capture layer.
        if not capture_qk:
            q = None
        elif query_rows is not None:
            # (clamped as score_salience_v2 clamps the readout rows it reads)
            rows = query_rows.clamp(0, S - 1)
            q = q.gather(2, rows[:, None, :, None].expand(-1, q.shape[1], -1, q.shape[3]))
        o_in = o.transpose(1, 2).reshape(B, S, C.heads * C.d)
        h = h + self._rms(_vl_linear(o_in, P["o"]), P["ln_attn"], C.eps)
        del o, o_in
        if self.chunk_long and B * S > 4096 and "gu" in P:
            h_out = self._dense_ff_chunks(h, P, C)
            return (h_out, q, k) if capture_qk else h_out
        residual = h
        if "gu" in P:
            gu = _vl_rms_linear(h, P["ln_pre"], C.eps, P["gu"], self._rms)
        else:
            h_ff1 = self._rms(h, P["ln_pre"], C.eps)
            gu = torch.cat([_vl_linear(h_ff1, P["gate"]), _vl_linear(h_ff1, P["up"])], -1)
        act_p1 = vk.gemma_gelu_mul(gu)
        del gu
        ff_out = _vl_linear(act_p1, P["down"])
        h_out = ((residual + self._rms(ff_out, P["ln_ff"], C.eps)) * P["scalar"]).to(h.dtype)
        if capture_qk:
            return h_out, q, k
        return h_out

    def _layer_step_workset(self, phys_idx, sub_h, sub_rope, sub_pos, twl, core_kv_slot, w_idx,
                            core_j, v2_hat, v3_hat, beta_layer, pass_idx=1, capture_q=False):
        """Sparse Working-Set Core layer step (Passes 2..T) with V6 DeepCoreLoRA / V7 MoLE & WorkSet v2 support!"""
        P, C = self.args[phys_idx]
        B, M_q, D = sub_h.shape
        t = self.types[phys_idx]
        cos, sin = sub_rope[t]
        ctrl = self.v6v7

        h_q, h_k, h_v = self.gates.apply_qkv_rmsnorm(
            sub_h, v2_hat, v3_hat, beta_layer[:, :3, :], core_j, P["ln_in"], C.eps, gemma_norm=True
        )
        p2 = self.pass2_lora if (self.pass2_lora is not None and self.pass2_lora.has_layer(phys_idx)) else None

        k_lin = _vl_linear(h_k, P["k"])
        if p2 is not None:
            k_lin = p2.apply(phys_idx, "k", h_k, k_lin)
        if ctrl is not None:
            k_lin = ctrl.apply_core(phys_idx, "k", pass_idx, h_k, k_lin)
        k_raw = k_lin.view(B, M_q, C.kv_heads, C.d)
        if P["v"] is not None:
            v_lin = _vl_linear(h_v, P["v"])
            if p2 is not None:
                v_lin = p2.apply(phys_idx, "v", h_v, v_lin)
            if ctrl is not None:
                v_lin = ctrl.apply_core(phys_idx, "v", pass_idx, h_v, v_lin)
            v_raw = v_lin.view(B, M_q, C.kv_heads, C.d)
        else:
            v_raw = k_raw
        k_sub = _gemma4_rot(self._rms(k_raw, P["k_norm"], C.eps), cos, sin)
        v_sub = self._rms(v_raw, None, C.eps).transpose(1, 2)

        kb, vb = core_kv_slot
        w_kv_idx = w_idx[:, None, :, None].expand(B, C.kv_heads, M_q, C.d)
        kb.scatter_(2, w_kv_idx, k_sub)
        vb.scatter_(2, w_kv_idx, v_sub)

        q_lin = _vl_linear(h_q, P["q"])
        if p2 is not None:
            q_lin = p2.apply(phys_idx, "q", h_q, q_lin)
        if ctrl is not None:
            q_lin = ctrl.apply_core(phys_idx, "q", pass_idx, h_q, q_lin)
        q_raw = q_lin.view(B, M_q, C.heads, C.d)
        q_sub = _gemma4_rot(self._rms(q_raw, P["q_norm"], C.eps), cos, sin)

        win = int(C.window) if C.sliding else 0
        tw_use = twl if (C.bidir and not C.sliding) else None
        o = vk.workset_gqa_attn(q_sub, kb, vb, sub_pos, C.scale, window=win, twl=tw_use)
        o_in = o.transpose(1, 2).reshape(B, M_q, C.heads * C.d)
        o_proj = _vl_linear(o_in, P["o"])
        if p2 is not None:
            o_proj = p2.apply(phys_idx, "o", o_in, o_proj)
        if ctrl is not None:
            o_proj = ctrl.apply_core(phys_idx, "o", pass_idx, o_in, o_proj)
        h = sub_h + self._rms(o_proj, P["ln_attn"], C.eps)

        residual = h
        _, h_ff1, _ = self.gates.apply_gemma_ff(h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j, P["ln_pre"], None, C.eps)
        gu = _vl_linear(h_ff1, P["gu"]) if "gu" in P else torch.cat([_vl_linear(h_ff1, P["gate"]), _vl_linear(h_ff1, P["up"])], -1)
        if p2 is not None:
            gu = p2.apply_gu(phys_idx, h_ff1, gu)
        if ctrl is not None:
            gu = ctrl.apply_core_gu(phys_idx, pass_idx, h_ff1, gu)
        act = vk.gemma_gelu_mul(gu)
        ff_out = _vl_linear(act, P["down"])
        if p2 is not None:
            ff_out = p2.apply(phys_idx, "down", act, ff_out)
        if ctrl is not None:
            ff_out = ctrl.apply_core(phys_idx, "down", pass_idx, act, ff_out)
        h_out = ((residual + self._rms(ff_out, P["ln_ff"], C.eps)) * P["scalar"]).to(sub_h.dtype)
        if capture_q:
            return h_out, q_sub
        return h_out

    def _run_workset_passes(self, h0, pos, masks, ro=None, num_passes=None, active_idx=None):
        """End-to-end Working-Set Sparse-Token Looping + Pass-1 Document KV Sharing for B>=1, T>=2!"""
        T = self.num_passes if num_passes is None else int(num_passes)
        lc = self.cfg_vl
        rc = self.rt_cfg
        w_suf, k_top, use_taps, ws_v2 = rc.workset_suffix, rc.workset_topk, rc.taps, rc.workset_v2
        rho = rc.riccati_rho
        B, L, D = h0.shape
        twl = masks.get("twl")
        rope_ctx = {t: self.lm.rotary_emb(h0, pos, t) for t in set(self.types)}

        # 1. Prelude on all L tokens
        h = h0
        for i in range(lc.n_prelude):
            h = self._layer_step(i, i, h, rope_ctx, masks, None, None, active_idx=active_idx)
        v1 = h

        # 2. Pass 1 Core on all L tokens, caching K_1, V_1 in 24 shared slots + capturing last global QK!
        core_kv = [[None, None] for _ in range(lc.n_core)]
        h = v1
        q_sal = k_sal = None
        # (the last global Core layer, in whichever block holds it; the last Core layer when all of them slide)
        last_global_cj = max((cj for cj in range(lc.n_core) if not self.args[lc.n_prelude + cj][1].sliding), default=lc.n_core - 1)
        for j in range(lc.n_block2):
            if j == last_global_cj:
                h, q_sal, k_sal = self._layer_step_pass1_cache(
                    lc.n_prelude + j, h, rope_ctx, masks, core_kv[j], capture_qk=True, active_idx=active_idx
                )
            else:
                h = self._layer_step_pass1_cache(lc.n_prelude + j, h, rope_ctx, masks, core_kv[j], active_idx=active_idx)
        h_b2 = h
        for j in range(lc.n_block3):
            cj = lc.n_block2 + j
            if cj == last_global_cj:
                h, q_sal, k_sal = self._layer_step_pass1_cache(
                    lc.n_prelude + cj, h, rope_ctx, masks, core_kv[cj], capture_qk=True, active_idx=active_idx
                )
            else:
                h = self._layer_step_pass1_cache(
                    lc.n_prelude + cj, h, rope_ctx, masks, core_kv[cj], active_idx=active_idx
                )
        h_core_1 = h

        # 3. Select Working Set W_idx [B, M] (each row among its own positions: the padding after them is left out)
        act_hi = v67.active_end(L, ro, twl)
        if ws_v2:
            sal_1 = v67.score_salience_v2(q_sal, k_sal, ro=ro, span_dilate=True, act_hi=act_hi)
            w_idx, sub_ro = v67.select_w_idx_from_sal(sal_1, L, w_suf, k_top, ro=ro, twl=twl)
        else:
            sal_1 = None
            w_idx, sub_ro = _select_workset_indices(q_sal, k_sal, L, w_suf, k_top, ro=ro, twl=twl)
        M_q = w_idx.shape[1]

        full_hb2 = h_b2.clone()
        full_hcore = h_core_1.clone()
        need_d_buf = use_taps or rho > 0.0
        full_d_prev = torch.zeros_like(full_hcore, dtype=torch.float32) if need_d_buf else None
        full_v1_ref = v1
        hist_full = [v1, h_core_1]
        coda_p = T - 1

        for pass_idx in range(1, T):
            w_exp = w_idx[:, :, None].expand(B, M_q, D)
            sub_pos = pos.gather(1, w_idx)
            sub_v1_raw = v1.gather(1, w_exp)
            sub_v1_prev = full_v1_ref.gather(1, w_exp)
            sub_hb2 = full_hb2.gather(1, w_exp)
            sub_hcore = full_hcore.gather(1, w_exp)
            sub_d_prev = full_d_prev.gather(1, w_exp) if full_d_prev is not None else None
            sub_hc_prev = sub_hcore
            sub_hb2_prev = sub_hb2
            sub_rope = {t: self.lm.rotary_emb(sub_v1_raw, sub_pos, t) for t in set(self.types)}

            v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1_prev, lc.rms_eps)
            v3_hat = vk.varloop_delta_rms_unit(sub_hcore, sub_hb2, lc.rms_eps)
            betas = self.gates.compute_betas(v2_hat, v3_hat)
            sub_v1_mod = self.v6v7.mod_anchor(sub_v1_raw, pass_idx) if self.v6v7 is not None else sub_v1_raw
            sh = self.gates.pass_anchor(sub_v1_mod, pass_idx)
            q_sub_last = None
            for j in range(lc.n_block2):
                if ws_v2 and (j == last_global_cj) and (pass_idx < T - 1):
                    sh, q_sub_last = self._layer_step_workset(
                        lc.n_prelude + j, sh, sub_rope, sub_pos, twl, core_kv[j], w_idx,
                        j, v2_hat, v3_hat, betas[:, j], pass_idx=pass_idx, capture_q=True
                    )
                else:
                    sh = self._layer_step_workset(
                        lc.n_prelude + j, sh, sub_rope, sub_pos, twl, core_kv[j], w_idx,
                        j, v2_hat, v3_hat, betas[:, j], pass_idx=pass_idx
                    )
            sh_b2 = sh
            for j in range(lc.n_block3):
                cj = lc.n_block2 + j
                cap_q = ws_v2 and (cj == last_global_cj) and (pass_idx < T - 1)
                if cap_q:
                    sh, q_sub_last = self._layer_step_workset(
                        lc.n_prelude + cj, sh, sub_rope, sub_pos, twl, core_kv[cj], w_idx,
                        cj, v2_hat, v3_hat, betas[:, cj], pass_idx=pass_idx, capture_q=True
                    )
                else:
                    sh = self._layer_step_workset(
                        lc.n_prelude + cj, sh, sub_rope, sub_pos, twl, core_kv[cj], w_idx,
                        cj, v2_hat, v3_hat, betas[:, cj], pass_idx=pass_idx
                    )
            sh_core = sh
            if use_taps and pass_idx >= 2:
                sub_hcore, sub_hb2, sub_d_cur = _taps_ws_damp(
                    sh_core, sh_b2, sub_hc_prev, sub_hb2_prev, sub_d_prev, pass_idx,
                    eta3=rc.taps_eta3, eta4=rc.taps_eta4,
                )
            elif rho > 0.0 and pass_idx >= 2:
                sub_hcore, sub_d_cur = _riccati_step(sh_core, sub_hc_prev, sub_d_prev, eps=lc.rms_eps, rho=rho)
                sub_hb2 = sh_b2
            else:
                sub_hcore, sub_hb2 = sh_core, sh_b2
                sub_d_cur = (sub_hcore.float() - sub_hc_prev.float()) if need_d_buf else None

            full_hb2.scatter_(1, w_exp, sub_hb2)
            full_hcore.scatter_(1, w_exp, sub_hcore)
            if full_d_prev is not None and sub_d_cur is not None:
                full_d_prev.scatter_(1, w_exp, sub_d_cur)
            full_v1_ref = self.v6v7.mod_anchor(v1, pass_idx) if self.v6v7 is not None else v1
            if pass_idx < T - 1:
                hist_full.append(full_hcore.clone())
                if ws_v2 and q_sub_last is not None and sal_1 is not None:
                    sal_p = v67.score_salience_v2(q_sub_last, core_kv[last_global_cj][0], ro=sub_ro, span_dilate=True,
                                                  act_hi=act_hi)
                    s1_n = v67.zscore_rows(sal_1, act_hi)
                    sp_n = v67.zscore_rows(sal_p, act_hi)
                    w_idx, sub_ro = v67.select_w_idx_from_sal(0.45 * s1_n + 0.55 * sp_n, L, w_suf, k_top, ro=ro, twl=twl)

        if self.contrast_omega > 0.0:
            # (over every token, as the early-exit forward and the every-token passes: from the third pass, a token of
            # an earlier working set that left the last one has moved from pass 1 too; a token never selected has not,
            # and the step leaves it as it is)
            full_hcore = vl.apply_loopcd_hidden(full_hcore, h_core_1, self.contrast_omega, h_prev=hist_full[-1],
                                                **self._cd_kw)

        hc = self.v6v7.format_for_coda(full_hcore, hist_full, coda_p) if self.v6v7 is not None else full_hcore
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            isl = i == lc.n_coda - 1
            hc = self._layer_step(phys, 0, hc, rope_ctx, masks, None, None,
                                  ro=ro if isl else None, active_idx=None if isl else active_idx, coda_p_idx=coda_p)
        h_ws_out = self._rms(hc, self.lm.norm.weight, self.lm.norm.eps)
        post_cd_w = rc.postcoda_clean_cd
        if T > 1 and post_cd_w > 0.0:
            hc_1 = h_core_1
            for i in range(lc.n_coda):
                phys = lc.n_prelude + lc.n_core + i
                isl = i == lc.n_coda - 1
                hc_1 = self._layer_step(phys, 0, hc_1, rope_ctx, masks, None, None,
                                        ro=ro if isl else None, active_idx=None if isl else active_idx, coda_p_idx=0)
            h_ws_1 = self._rms(hc_1, self.lm.norm.weight, self.lm.norm.eps)
            h_ws_out = _postcoda_clean_cd(h_ws_out, h_ws_1, post_cd_w)
        return h_ws_out

    def _run_passes(self, h0, pos, masks, kv=None, prefix=None, ro=None, kv_only=False, num_passes=None,
                    active_idx=None):
        T = self.num_passes if num_passes is None else int(num_passes)
        rc = self.rt_cfg
        if rc.workset and T > 1 and kv is None and prefix is None and not kv_only and not self._has_moe:
            if h0.shape[1] > (rc.workset_suffix + rc.workset_topk):
                return self._run_workset_passes(h0, pos, masks, ro=ro, num_passes=T, active_idx=active_idx)
        lc = self.cfg_vl
        rho = rc.riccati_rho
        rope_ctx = {t: self.lm.rotary_emb(h0, pos, t) for t in set(self.types)}

        h = h0
        for i in range(lc.n_prelude):
            h = self._layer_step(i, i, h, rope_ctx, masks, kv, prefix, active_idx=active_idx)
        v1 = h

        # Pass 1
        h = v1
        for j in range(lc.n_block2):
            h = self._layer_step(lc.n_prelude + j, lc.n_prelude + j, h, rope_ctx, masks, kv, prefix,
                                 active_idx=active_idx)
        h_b2 = h
        for j in range(lc.n_block3):
            cj = lc.n_block2 + j
            h = self._layer_step(lc.n_prelude + cj, lc.n_prelude + cj, h, rope_ctx, masks, kv, prefix,
                                 active_idx=active_idx)
        h_core = h
        h_core_1 = h_core

        # Passes 2..T
        h_core_prev = h_core_1
        v1_ref = v1
        d_prev = None
        hist_states = [v1, h_core_1]
        for pass_idx in range(1, T):
            h_core_prev = h_core
            v2_hat = vk.varloop_delta_rms_unit(h_b2, v1_ref, lc.rms_eps)
            v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, lc.rms_eps)
            betas = self.gates.compute_betas(v2_hat, v3_hat)
            v1_mod = self.v6v7.mod_anchor(v1, pass_idx) if self.v6v7 is not None else v1
            v1_ref = v1_mod
            h = self.gates.pass_anchor(v1_mod, pass_idx)
            for j in range(lc.n_block2):
                phys = lc.n_prelude + j
                logical = lc.n_prelude + pass_idx * lc.n_core + j
                h = self._layer_step(phys, logical, h, rope_ctx, masks, kv, prefix,
                                     core_j=j, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, j],
                                     active_idx=active_idx, pass_idx=pass_idx)
            h_b2 = h
            for j in range(lc.n_block3):
                cj = lc.n_block2 + j
                phys = lc.n_prelude + cj
                logical = lc.n_prelude + pass_idx * lc.n_core + cj
                h = self._layer_step(phys, logical, h, rope_ctx, masks, kv, prefix,
                                     core_j=cj, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, cj],
                                     active_idx=active_idx, pass_idx=pass_idx)
            if rho > 0.0:
                h_core, d_prev = _riccati_step(h, h_core_prev, d_prev, eps=lc.rms_eps, rho=rho) if pass_idx >= 2 else (h, h.float() - h_core_prev.float())
            else:
                h_core = h
            if pass_idx < T - 1:
                hist_states.append(h_core)

        if T > 1 and self.contrast_omega > 0.0:
            h_core = vl.apply_loopcd_hidden(h_core, h_core_1, self.contrast_omega, h_prev=h_core_prev, **self._cd_kw)

        # Coda
        base_logical = lc.n_prelude + T * lc.n_core
        coda_p = T - 1
        h = self.v6v7.format_for_coda(h_core, hist_states, coda_p) if (T > 1 and self.v6v7 is not None) else h_core
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h = self._layer_step(phys, base_logical + i, h, rope_ctx, masks, kv, prefix,
                                 ro=ro if is_last else None, kv_only=kv_only and is_last,
                                 active_idx=None if is_last else active_idx, coda_p_idx=coda_p)
            if kv_only and is_last:
                return None
        h_f_out = self._rms(h, self.lm.norm.weight, self.lm.norm.eps)
        post_cd_w = rc.postcoda_clean_cd
        if T > 1 and kv is None and prefix is None and post_cd_w > 0.0:
            hc_1 = h_core_1
            for i in range(lc.n_coda):
                phys = lc.n_prelude + lc.n_core + i
                is_last = i == lc.n_coda - 1
                hc_1 = self._layer_step(phys, lc.n_prelude + lc.n_core + i, hc_1, rope_ctx, masks, None, None,
                                        ro=ro if is_last else None, kv_only=False,
                                        active_idx=None if is_last else active_idx, coda_p_idx=0)
            h_f_1 = self._rms(hc_1, self.lm.norm.weight, self.lm.norm.eps)
            h_f_out = _postcoda_clean_cd(h_f_out, h_f_1, post_cd_w)
        return h_f_out

    @torch.no_grad()
    def forward(self, ids, kv=None, ro=None, between=None, compiled=True, twl=None, kv_only=False, num_passes=None):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        h0 = self.lm.embed_tokens(ids)
        masks = self._plain_masks(B, L, ids.device, twl=twl)
        # (the non-padding rows: only MoE layers read them; on dense models such as basal-cortex 1.0 max/ultra, they
        # cost two host syncs per call for nothing)
        active_idx = (self._active_indices(B, L, ro, twl=twl)
                      if (self._has_moe and self.rt_cfg.skip_pad and kv is None and not kv_only) else None)
        return self._run_passes(h0, pos, masks, kv=kv, ro=ro, kv_only=kv_only, num_passes=num_passes,
                                active_idx=active_idx)

    @torch.no_grad()
    def forward_suffix(self, ids, mask, pos, prefix, ro=None, compiled=True, kv=None, num_passes=None):
        nr = prefix[0][0].shape[2]
        h0 = self.lm.embed_tokens(ids)
        masks = self._suffix_masks(pos, mask, nr)
        return self._run_passes(h0, pos, masks, kv=kv, prefix=prefix, ro=ro, num_passes=num_passes)

    @torch.no_grad()
    def forward_with_exit(self, ids, ro, readout: CodeReadout, lids: list[list[int]],
                          tau: float | None = None, twl=None, num_passes=None):
        """Adaptive early exit for Gemma 4 batched rows `[B, L]`."""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if tau is None else float(tau)
        lc = self.cfg_vl
        rc = self.rt_cfg
        ws_en, w_suf, k_top, use_taps, ws_v2 = (
            rc.workset, rc.workset_suffix, rc.workset_topk, rc.taps, rc.workset_v2,
        )
        rho = rc.riccati_rho
        post_cd_w = rc.postcoda_clean_cd
        p1_guard = rc.p1_conf_guard
        ws_use_gate = self.core_gate is not None and tau is not None
        ws_guard_all = tau is None and p1_guard > 0.0
        if ws_en and T > 1 and not self._has_moe and (ws_use_gate or ws_guard_all) and ids.shape[1] > max(w_suf + k_top, rc.workset_min_len - 1):
            B_ws, L_ws = ids.shape
            pos_ws = torch.arange(L_ws, device=ids.device)[None].expand(B_ws, L_ws)
            h0_ws = self.lm.embed_tokens(ids)
            masks_ws = self._plain_masks(B_ws, L_ws, ids.device, twl=twl)
            act_ws = None  # (WorkSet runs on dense models only, whose layers do not read the non-padding rows)
            rope_ws = {t: self.lm.rotary_emb(h0_ws, pos_ws, t) for t in set(self.types)}
            hh = h0_ws
            del h0_ws
            for ii in range(lc.n_prelude):
                hh = self._layer_step(ii, ii, hh, rope_ws, masks_ws, None, None, active_idx=act_ws)
            v1_ws = hh
            ckv = [[None, None] for _ in range(lc.n_core)]
            q_sal = k_sal = None
            compact_q = self.chunk_long and ws_v2 and L_ws > 4096
            # (the last global Core layer, in whichever block holds it; the last Core layer when all of them slide)
            last_g = max((cj for cj in range(lc.n_core) if not self.args[lc.n_prelude + cj][1].sliding), default=lc.n_core - 1)
            for jj in range(lc.n_block2):
                if jj == last_g:
                    hh, q_sal, k_sal = self._layer_step_pass1_cache(lc.n_prelude + jj, hh, rope_ws, masks_ws, ckv[jj], capture_qk=True, active_idx=act_ws, query_rows=ro if compact_q else None)
                else:
                    hh = self._layer_step_pass1_cache(lc.n_prelude + jj, hh, rope_ws, masks_ws, ckv[jj], active_idx=act_ws)
            hb2_ws = hh
            for jj in range(lc.n_block3):
                cjj = lc.n_block2 + jj
                if cjj == last_g:
                    hh, q_sal, k_sal = self._layer_step_pass1_cache(lc.n_prelude + cjj, hh, rope_ws, masks_ws, ckv[cjj], capture_qk=True, active_idx=act_ws, query_rows=ro if compact_q else None)
                else:
                    hh = self._layer_step_pass1_cache(lc.n_prelude + cjj, hh, rope_ws, masks_ws, ckv[cjj], active_idx=act_ws)
            hc1_ws = hh
            h_dec = hc1_ws[torch.arange(B_ws, device=ids.device), ro[:, 0]]
            pg = self.core_gate.prob(h_dec) if self.core_gate is not None else None
            need_d = vl.needs_deep(pg, tau) if ws_use_gate else torch.ones(B_ws, dtype=torch.bool, device=ids.device)
            n_d = int(need_d.sum().item())
            p_used = torch.ones(B_ws, dtype=torch.long, device=ids.device)
            self.last_exit_stats = st_call = {"exited": B_ws - n_d, "deep": n_d, "mean_passes": ((B_ws - n_d) + n_d * T) / max(1, B_ws), "mode": "core_gate_workset" if ws_use_gate else "workset_guard"}
            _count_exits(self.exit_totals, B_ws - n_d, n_d)
            rows_w, col_idx, pad_m = readout.rows(lids)
            h_ro_p1_all = None
            p1_all = None
            if n_d == 0 or post_cd_w > 0.0 or p1_guard > 0.0:
                if n_d == 0:
                    ckv.clear()
                    q_sal = k_sal = None
                hc_p1_all = hc1_ws
                for ii in range(lc.n_coda):
                    ph = lc.n_prelude + lc.n_core + ii
                    isl = ii == lc.n_coda - 1
                    hc_p1_all = self._layer_step(ph, 0, hc_p1_all, rope_ws, masks_ws, None, None,
                                                 ro=ro if isl else None, active_idx=None if isl else act_ws, coda_p_idx=0)
                h_ro_p1_all = self._rms(hc_p1_all, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
                del hc_p1_all
                if n_d == 0 or p1_guard > 0.0:
                    p1_all = CodeReadout.probs_of(readout.logits(h_ro_p1_all, rows_w), col_idx, pad_m)
                if n_d > 0 and p1_guard > 0.0:
                    idx_d_raw = need_d.nonzero(as_tuple=False).squeeze(-1)
                    keep_p1 = p1_all[idx_d_raw].max(dim=-1).values >= p1_guard
                    if self._count_guarded(p_used, idx_d_raw, keep_p1, T, st_call):
                        need_d = need_d.clone()
                        need_d[idx_d_raw[keep_p1]] = False
                        n_d = int(need_d.sum().item())
            if n_d == 0:
                ckv.clear()
                q_sal = k_sal = None
                _dump_exit_stats(self)
                return h_ro_p1_all, p1_all, p_used
            else:
                idx_d = need_d.nonzero(as_tuple=False).squeeze(-1)
                tw_d = twl[idx_d] if twl is not None else None
                hi_d = v67.active_end(L_ws, ro[idx_d], tw_d)
                if ws_v2:
                    sal_ro = ro[idx_d]
                    if compact_q:
                        sal_ro = torch.arange(ro.shape[1], device=ro.device)[None].expand(n_d, -1)
                    sal_1d = v67.score_salience_v2(q_sal[idx_d], k_sal[idx_d], ro=sal_ro, span_dilate=True,
                                                   act_hi=hi_d)
                    w_idx, s_ro = v67.select_w_idx_from_sal(sal_1d, L_ws, w_suf, k_top, ro=ro[idx_d], twl=tw_d)
                else:
                    sal_1d = None
                    w_idx, s_ro = _select_workset_indices(q_sal[idx_d], k_sal[idx_d], L_ws, w_suf, k_top, ro=ro[idx_d], twl=tw_d)
                q_sal = k_sal = None
                Mq = w_idx.shape[1]
                D_ws = hc1_ws.shape[-1]
                if n_d == B_ws:
                    ckv_d = ckv
                else:
                    ckv_d = []
                    for c in range(lc.n_core):
                        k_c, v_c = ckv[c]
                        ckv[c] = [None, None]
                        ckv_d.append([k_c[idx_d], v_c[idx_d]])
                        del k_c, v_c
                f_hb2 = hb2_ws[idx_d]
                f_hc = hc1_ws[idx_d]
                need_d_buf = use_taps or rho > 0.0
                f_d_prev = torch.zeros_like(f_hc, dtype=torch.float32) if need_d_buf else None
                f_v1_ref = v1_ws[idx_d]
                hist_d = [v1_ws[idx_d], hc1_ws[idx_d]]
                for p_i in range(1, T):
                    w_exp = w_idx[:, :, None].expand(n_d, Mq, D_ws)
                    s_pos = pos_ws[idx_d].gather(1, w_idx)
                    s_v1_raw = v1_ws[idx_d].gather(1, w_exp)
                    s_v1_prev = f_v1_ref.gather(1, w_exp)
                    s_hb2 = f_hb2.gather(1, w_exp)
                    s_hc = f_hc.gather(1, w_exp)
                    s_d_prev = f_d_prev.gather(1, w_exp) if f_d_prev is not None else None
                    s_hc_p, s_hb2_p = s_hc, s_hb2
                    s_rope = {t: self.lm.rotary_emb(s_v1_raw, s_pos, t) for t in set(self.types)}
                    v2h = vk.varloop_delta_rms_unit(s_hb2, s_v1_prev, lc.rms_eps)
                    v3h = vk.varloop_delta_rms_unit(s_hc, s_hb2, lc.rms_eps)
                    bts = self.gates.compute_betas(v2h, v3h)
                    s_v1_mod = self.v6v7.mod_anchor(s_v1_raw, p_i) if self.v6v7 is not None else s_v1_raw
                    sh = self.gates.pass_anchor(s_v1_mod, p_i)
                    q_sl = None
                    for jj in range(lc.n_block2):
                        if ws_v2 and (jj == last_g) and (p_i < T - 1):
                            sh, q_sl = self._layer_step_workset(lc.n_prelude + jj, sh, s_rope, s_pos, tw_d, ckv_d[jj], w_idx, jj, v2h, v3h, bts[:, jj], pass_idx=p_i, capture_q=True)
                        else:
                            sh = self._layer_step_workset(lc.n_prelude + jj, sh, s_rope, s_pos, tw_d, ckv_d[jj], w_idx, jj, v2h, v3h, bts[:, jj], pass_idx=p_i)
                    sh_b2 = sh
                    for jj in range(lc.n_block3):
                        cjj = lc.n_block2 + jj
                        if ws_v2 and (cjj == last_g) and (p_i < T - 1):
                            sh, q_sl = self._layer_step_workset(lc.n_prelude + cjj, sh, s_rope, s_pos, tw_d, ckv_d[cjj], w_idx, cjj, v2h, v3h, bts[:, cjj], pass_idx=p_i, capture_q=True)
                        else:
                            sh = self._layer_step_workset(lc.n_prelude + cjj, sh, s_rope, s_pos, tw_d, ckv_d[cjj], w_idx, cjj, v2h, v3h, bts[:, cjj], pass_idx=p_i)
                    if use_taps and p_i >= 2:
                        s_hc, s_hb2, s_d_cur = _taps_ws_damp(
                            sh, sh_b2, s_hc_p, s_hb2_p, s_d_prev, p_i,
                            eta3=rc.taps_eta3, eta4=rc.taps_eta4,
                        )
                    elif rho > 0.0 and p_i >= 2:
                        s_hc, s_d_cur = _riccati_step(sh, s_hc_p, s_d_prev, eps=lc.rms_eps, rho=rho)
                        s_hb2 = sh_b2
                    else:
                        s_hc, s_hb2 = sh, sh_b2
                        s_d_cur = (s_hc.float() - s_hc_p.float()) if need_d_buf else None
                    f_hb2.scatter_(1, w_exp, s_hb2)
                    f_hc.scatter_(1, w_exp, s_hc)
                    if f_d_prev is not None and s_d_cur is not None:
                        f_d_prev.scatter_(1, w_exp, s_d_cur)
                    f_v1_ref = self.v6v7.mod_anchor(v1_ws[idx_d], p_i) if self.v6v7 is not None else v1_ws[idx_d]
                    if p_i < T - 1:
                        hist_d.append(f_hc.clone())
                        if ws_v2 and q_sl is not None and sal_1d is not None:
                            sp = v67.score_salience_v2(q_sl, ckv_d[last_g][0], ro=s_ro, span_dilate=True, act_hi=hi_d)
                            s1n = v67.zscore_rows(sal_1d, hi_d)
                            spn = v67.zscore_rows(sp, hi_d)
                            w_idx, s_ro = v67.select_w_idx_from_sal(0.45 * s1n + 0.55 * spn, L_ws, w_suf, k_top, ro=ro[idx_d], twl=tw_d)
                # (the gate's probability scales the step only where the gate decides who exits, as
                # --varloop-contrast-omega says: with --varloop-exit-tau off, as in the fixed-pass forward)
                if self.contrast_omega > 0.0:
                    f_hc = vl.apply_loopcd_hidden(
                        f_hc, hc1_ws[idx_d], self.contrast_omega,
                        p_gate=(pg[idx_d] if ws_use_gate else None), h_prev=hist_d[-1], **self._cd_kw,
                    )
                # No coda operation reads the core KV buffers.
                ckv_d.clear()
                ckv.clear()
                p_used[idx_d] = T
                d_rope = {t: (c[idx_d], s[idx_d]) for t, (c, s) in rope_ws.items()}
                d_masks = {k: (v[idx_d] if isinstance(v, torch.Tensor) else v) for k, v in masks_ws.items()}
                d_act = self._active_indices(n_d, L_ws, ro[idx_d], tw_d) if rc.skip_pad and self._has_moe else None
                hc_d = self.v6v7.format_for_coda(f_hc, hist_d, T - 1) if self.v6v7 is not None else f_hc
                for ii in range(lc.n_coda):
                    ph = lc.n_prelude + lc.n_core + ii
                    isl = ii == lc.n_coda - 1
                    hc_d = self._layer_step(ph, 0, hc_d, d_rope, d_masks, None, None,
                                            ro=ro[idx_d] if isl else None, active_idx=None if isl else d_act, coda_p_idx=T - 1)
                h_ro_d = self._rms(hc_d, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
                if post_cd_w > 0.0:
                    h_ro_d = _postcoda_clean_cd(h_ro_d, h_ro_p1_all[idx_d], post_cd_w)
                if n_d == B_ws:
                    h_ro = h_ro_d
                elif h_ro_p1_all is not None:
                    h_ro = h_ro_p1_all.clone()
                    h_ro[idx_d] = h_ro_d
                else:
                    idx_e = (~need_d).nonzero(as_tuple=False).squeeze(-1)
                    e_rope = {t: (c[idx_e], s[idx_e]) for t, (c, s) in rope_ws.items()}
                    e_masks = {k: (v[idx_e] if isinstance(v, torch.Tensor) else v) for k, v in masks_ws.items()}
                    e_act = self._active_indices(int(idx_e.shape[0]), L_ws, ro[idx_e], twl[idx_e] if twl is not None else None) if rc.skip_pad and self._has_moe else None
                    hc_e = hc1_ws[idx_e]
                    for ii in range(lc.n_coda):
                        ph = lc.n_prelude + lc.n_core + ii
                        isl = ii == lc.n_coda - 1
                        hc_e = self._layer_step(ph, 0, hc_e, e_rope, e_masks, None, None,
                                                ro=ro[idx_e] if isl else None, active_idx=None if isl else e_act, coda_p_idx=0)
                    h_ro_e = self._rms(hc_e, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
                    h_ro = torch.empty((B_ws, h_ro_d.shape[-1]), dtype=h_ro_d.dtype, device=h_ro_d.device)
                    h_ro[idx_d] = h_ro_d
                    h_ro[idx_e] = h_ro_e
            _dump_exit_stats(self)
            p_ro = CodeReadout.probs_of(readout.logits(h_ro, rows_w), col_idx, pad_m)
            return h_ro, p_ro, p_used
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None].expand(B, L)
        h0 = self.lm.embed_tokens(ids)
        masks = self._plain_masks(B, L, ids.device, twl=twl)
        active_idx = self._active_indices(B, L, ro, twl=twl) if rc.skip_pad and self._has_moe else None
        rope_ctx = {t: self.lm.rotary_emb(h0, pos, t) for t in set(self.types)}

        # Prelude + Pass 1
        h = h0
        del h0
        for i in range(lc.n_prelude):
            h = self._layer_step(i, i, h, rope_ctx, masks, None, None, active_idx=active_idx)
        v1 = h
        for j in range(lc.n_block2):
            h = self._layer_step(lc.n_prelude + j, lc.n_prelude + j, h, rope_ctx, masks, None, None,
                                 active_idx=active_idx)
        h_b2 = h
        for j in range(lc.n_block3):
            cj = lc.n_block2 + j
            h = self._layer_step(lc.n_prelude + cj, lc.n_prelude + cj, h, rope_ctx, masks, None, None,
                                 active_idx=active_idx)
        h_core = h
        h_core_1 = h_core
        passes_used = torch.ones(B, dtype=torch.long, device=ids.device)

        if T > 1 and (ws_use_gate or ws_guard_all):
            # Zero-Waste Pre-Coda CoreGateHead (or full-T with p1_conf_guard when tau is off)
            h_dec = h_core[torch.arange(B, device=ids.device), ro[:, 0]]
            p_gate = self.core_gate.prob(h_dec) if self.core_gate is not None else None
            need_deep = vl.needs_deep(p_gate, tau) if ws_use_gate else torch.ones(B, dtype=torch.bool, device=ids.device)
            n_deep = int(need_deep.sum().item())
            n_exit = B - n_deep
            self.last_exit_stats = st_call = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
                "mode": "core_gate" if ws_use_gate else "full_guard",
            }
            _count_exits(self.exit_totals, n_exit, n_deep)
            rows_w, col_idx, pad_m = readout.rows(lids)
            h_out_p1_all = None
            p1_all = None
            if n_deep == 0 or post_cd_w > 0.0 or p1_guard > 0.0:
                h_cd_p1 = h_core
                for i in range(lc.n_coda):
                    phys = lc.n_prelude + lc.n_core + i
                    is_last = i == lc.n_coda - 1
                    h_cd_p1 = self._layer_step(phys, lc.n_prelude + lc.n_core + i, h_cd_p1, rope_ctx, masks, None, None,
                                               ro=ro if is_last else None, active_idx=None if is_last else active_idx, coda_p_idx=0)
                h_out_p1_all = self._rms(h_cd_p1, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
                del h_cd_p1
                if n_deep == 0 or p1_guard > 0.0:
                    p1_all = CodeReadout.probs_of(readout.logits(h_out_p1_all, rows_w), col_idx, pad_m)
                if n_deep > 0 and p1_guard > 0.0:
                    idx_raw = need_deep.nonzero(as_tuple=False).squeeze(-1)
                    keep_p1 = p1_all[idx_raw].max(dim=-1).values >= p1_guard
                    if self._count_guarded(passes_used, idx_raw, keep_p1, T, st_call):
                        need_deep = need_deep.clone()
                        need_deep[idx_raw[keep_p1]] = False
                        n_deep = int(need_deep.sum().item())
            if n_deep == 0:
                _dump_exit_stats(self)
                return h_out_p1_all, p1_all, passes_used
            else:
                idx = need_deep.nonzero(as_tuple=False).squeeze(-1)
                # No gather or three document-sized copies if every row continues.
                sub_v1 = v1 if n_deep == B else v1[idx]
                sub_v1_ref = sub_v1
                sub_hb2 = h_b2 if n_deep == B else h_b2[idx]
                sub_h = h_core if n_deep == B else h_core[idx]
                hist_sub = [sub_v1, sub_h]
                d_prev = None
                sub_rope = {t: (c[idx], s[idx]) for t, (c, s) in rope_ctx.items()}
                sub_masks = {k: (v[idx] if isinstance(v, torch.Tensor) else v) for k, v in masks.items()}
                sub_active = self._active_indices(int(idx.shape[0]), L, ro[idx], twl[idx] if twl is not None else None) if rc.skip_pad and self._has_moe else None
                for pass_idx in range(1, T):
                    sub_h_prev = sub_h
                    v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1_ref, lc.rms_eps)
                    v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, lc.rms_eps)
                    betas = self.gates.compute_betas(v2_hat, v3_hat)
                    sub_v1_mod = self.v6v7.mod_anchor(sub_v1, pass_idx) if self.v6v7 is not None else sub_v1
                    sub_v1_ref = sub_v1_mod
                    h = self.gates.pass_anchor(sub_v1_mod, pass_idx)
                    for j in range(lc.n_block2):
                        phys = lc.n_prelude + j
                        logical = lc.n_prelude + pass_idx * lc.n_core + j
                        h = self._layer_step(phys, logical, h, sub_rope, sub_masks, None, None,
                                             core_j=j, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, j],
                                             active_idx=sub_active, pass_idx=pass_idx)
                    sub_hb2 = h
                    for j in range(lc.n_block3):
                        cj = lc.n_block2 + j
                        phys = lc.n_prelude + cj
                        logical = lc.n_prelude + pass_idx * lc.n_core + cj
                        h = self._layer_step(phys, logical, h, sub_rope, sub_masks, None, None,
                                             core_j=cj, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, cj],
                                             active_idx=sub_active, pass_idx=pass_idx)
                    if rho > 0.0:
                        sub_h, d_prev = _riccati_step(h, sub_h_prev, d_prev, eps=lc.rms_eps, rho=rho) if pass_idx >= 2 else (h, h.float() - sub_h_prev.float())
                    else:
                        sub_h = h
                    if pass_idx < T - 1:
                        hist_sub.append(sub_h)
                if self.contrast_omega > 0.0:
                    sub_h = vl.apply_loopcd_hidden(
                        sub_h, h_core_1[idx], self.contrast_omega,
                        p_gate=(p_gate[idx] if ws_use_gate else None), h_prev=hist_sub[-1], **self._cd_kw,
                    )
                if T > 1:
                    del v2_hat, v3_hat, betas
                passes_used[idx] = T
                h_cd_d = self.v6v7.format_for_coda(sub_h, hist_sub, T - 1) if self.v6v7 is not None else sub_h
                base_logical = lc.n_prelude + T * lc.n_core
                for i in range(lc.n_coda):
                    phys = lc.n_prelude + lc.n_core + i
                    is_last = i == lc.n_coda - 1
                    h_cd_d = self._layer_step(phys, base_logical + i, h_cd_d, sub_rope, sub_masks, None, None,
                                              ro=ro[idx] if is_last else None, active_idx=None if is_last else sub_active, coda_p_idx=T - 1)
                h_out_d = self._rms(h_cd_d, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
                if post_cd_w > 0.0:
                    h_out_d = _postcoda_clean_cd(h_out_d, h_out_p1_all[idx], post_cd_w)
                if n_deep == B:
                    h_out = h_out_d
                elif h_out_p1_all is not None:
                    h_out = h_out_p1_all.clone()
                    h_out[idx] = h_out_d
                else:
                    idx_e = (~need_deep).nonzero(as_tuple=False).squeeze(-1)
                    e_rope = {t: (c[idx_e], s[idx_e]) for t, (c, s) in rope_ctx.items()}
                    e_masks = {k: (v[idx_e] if isinstance(v, torch.Tensor) else v) for k, v in masks.items()}
                    e_act = self._active_indices(int(idx_e.shape[0]), L, ro[idx_e], twl[idx_e] if twl is not None else None) if rc.skip_pad and self._has_moe else None
                    h_cd_e = h_core[idx_e]
                    for i in range(lc.n_coda):
                        phys = lc.n_prelude + lc.n_core + i
                        is_last = i == lc.n_coda - 1
                        h_cd_e = self._layer_step(phys, lc.n_prelude + lc.n_core + i, h_cd_e, e_rope, e_masks, None, None,
                                                  ro=ro[idx_e] if is_last else None, active_idx=None if is_last else e_act, coda_p_idx=0)
                    h_out_e = self._rms(h_cd_e, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
                    h_out = torch.empty((B, h_out_d.shape[-1]), dtype=h_out_d.dtype, device=h_out_d.device)
                    h_out[idx] = h_out_d
                    h_out[idx_e] = h_out_e
            _dump_exit_stats(self)
            p_out = CodeReadout.probs_of(readout.logits(h_out, rows_w), col_idx, pad_m)
            return h_out, p_out, passes_used

        h_c1 = h_core
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h_c1 = self._layer_step(phys, lc.n_prelude + lc.n_core + i, h_c1, rope_ctx, masks, None, None,
                                    ro=ro if is_last else None, active_idx=None if is_last else active_idx, coda_p_idx=0)
        h1 = self._rms(h_c1, self.lm.norm.weight, self.lm.norm.eps)[:, 0]

        rows_w, col_idx, pad_m = readout.rows(lids)
        p1 = CodeReadout.probs_of(readout.logits(h1, rows_w), col_idx, pad_m)
        if T <= 1:
            self.last_exit_stats = {"exited": B, "deep": 0, "mean_passes": 1.0, "mode": "coda_lens"}
            _count_exits(self.exit_totals, B, 0)
            _dump_exit_stats(self)
            return h1, p1, passes_used

        conf1 = p1.max(dim=-1).values
        # (no tau: every row takes every pass, as forward does)
        need_deep = vl.needs_deep(conf1, tau) if tau is not None else torch.ones_like(conf1, dtype=torch.bool)
        n_deep = int(need_deep.sum().item())
        self.last_exit_stats = st_call = {
            "exited": B - n_deep,
            "deep": n_deep,
            "mean_passes": ((B - n_deep) * 1 + n_deep * T) / max(1, B),
            "mode": "coda_lens",
        }
        _count_exits(self.exit_totals, B - n_deep, n_deep)
        if n_deep == 0:
            _dump_exit_stats(self)
            return h1, p1, passes_used

        idx = need_deep.nonzero(as_tuple=False).squeeze(-1)
        sub_v1 = v1[idx]
        sub_v1_ref = sub_v1
        sub_hb2 = h_b2[idx]
        sub_h = h_core[idx]
        hist_sub = [sub_v1, sub_h]
        d_prev = None
        sub_rope = {t: (c[idx], s[idx]) for t, (c, s) in rope_ctx.items()}
        sub_masks = {k: (v[idx] if isinstance(v, torch.Tensor) else v) for k, v in masks.items()}
        sub_ro = ro[idx]
        sub_active = self._active_indices(int(idx.shape[0]), L, sub_ro, twl[idx] if twl is not None else None) if rc.skip_pad and self._has_moe else None
        for pass_idx in range(1, T):
            sub_h_prev = sub_h
            v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1_ref, lc.rms_eps)
            v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, lc.rms_eps)
            betas = self.gates.compute_betas(v2_hat, v3_hat)
            sub_v1_mod = self.v6v7.mod_anchor(sub_v1, pass_idx) if self.v6v7 is not None else sub_v1
            sub_v1_ref = sub_v1_mod
            h = self.gates.pass_anchor(sub_v1_mod, pass_idx)
            for j in range(lc.n_block2):
                phys = lc.n_prelude + j
                logical = lc.n_prelude + pass_idx * lc.n_core + j
                h = self._layer_step(phys, logical, h, sub_rope, sub_masks, None, None,
                                     core_j=j, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, j],
                                     active_idx=sub_active, pass_idx=pass_idx)
            sub_hb2 = h
            for j in range(lc.n_block3):
                cj = lc.n_block2 + j
                phys = lc.n_prelude + cj
                logical = lc.n_prelude + pass_idx * lc.n_core + cj
                h = self._layer_step(phys, logical, h, sub_rope, sub_masks, None, None,
                                     core_j=cj, v2_hat=v2_hat, v3_hat=v3_hat, beta_layer=betas[:, cj],
                                     active_idx=sub_active, pass_idx=pass_idx)
            if rho > 0.0:
                sub_h, d_prev = _riccati_step(h, sub_h_prev, d_prev, eps=lc.rms_eps, rho=rho) if pass_idx >= 2 else (h, h.float() - sub_h_prev.float())
            else:
                sub_h = h
            if pass_idx < T - 1:
                hist_sub.append(sub_h)

        base_logical = lc.n_prelude + T * lc.n_core
        if self.contrast_omega > 0.0:
            sub_h = vl.apply_loopcd_hidden(sub_h, h_core_1[idx], self.contrast_omega, h_prev=hist_sub[-1], **self._cd_kw)
        h_cd = self.v6v7.format_for_coda(sub_h, hist_sub, T - 1) if self.v6v7 is not None else sub_h
        for i in range(lc.n_coda):
            phys = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h_cd = self._layer_step(phys, base_logical + i, h_cd, sub_rope, sub_masks, None, None,
                                    ro=sub_ro if is_last else None, active_idx=None if is_last else sub_active, coda_p_idx=T - 1)
        h_deep = self._rms(h_cd, self.lm.norm.weight, self.lm.norm.eps)[:, 0]
        if post_cd_w > 0.0:
            h_deep = _postcoda_clean_cd(h_deep, h1[idx], post_cd_w)
        passes_used[idx] = T
        if p1_guard > 0.0:
            keep_p1 = conf1[idx] >= p1_guard
            if self._count_guarded(passes_used, idx, keep_p1, T, st_call):
                h_deep = torch.where(keep_p1[:, None], h1[idx], h_deep)
        p_deep = CodeReadout.probs_of(readout.logits(h_deep, rows_w), col_idx[idx], pad_m[idx])
        out_h = h1.clone()
        out_h[idx] = h_deep
        out_p = p1.clone()
        out_p[idx] = p_deep
        _dump_exit_stats(self)  # (after the pass-1 guard has moved its rows to exited, as the other branches)
        return out_h, out_p, passes_used
