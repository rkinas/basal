"""Variable-Depth Looped Transformer (VarLoop / basal-cortex) core support (basal-engine 3.0.3).

Supports both target VarLoop architectures using the exact on-disk checkpoint format:
  - Standard HF weights (config.json, model*.safetensors, tokenizer)
  - varloop.json: {n_prelude, n_block2, n_block3, n_coda, gate_rank, default_passes, max_passes, rms_eps, arch}
  - varloop_gates.safetensors: FP32 cross-loop gate weights ({0..n_core-1}.{q,k,v,mlp}.{reader,proj,keep,gain})

Supported architectures:
  1. Bielik-4.5B (arch="llama", 60L = 15 + (15 + 15) * T + 15, biased GQA-8)
  2. Gemma 4 26B-A4B-it (arch="gemma4", 30L = 6 + (9 + 9) * T + 6, 128-expert MoE, 5:1 sliding/full, softcap=30.0)

Key semantics (exact parity with the reference VarLoopModel):
  - Prelude anchor (v1) & block deltas: Pass t >= 2 re-enters Core at v1 (NOT h(B3)), feeding unit-RMS-normalized
    v2_hat = _rms_unit(h(B2) - v1) and v3_hat = _rms_unit(h(B3) - h(B2)) into 4 channels (q, k, v, mlp) BEFORE
    each sublayer's LayerNorm.
  - Independent per-pass KV cache (SOAM-compatible): logical layer index L_pre + pass_idx * L_core + j
    (60/90/120 KV slots on 4.5B; 30/48/66 on 26B).
  - Two-way bidirectional attention on full_attention layers (all layers on Llama; layers 5, 11, 17, 23, 29 on Gemma 4;
    causal sliding_window=1024 on Gemma 4 sliding layers) + final_logit_softcapping=30.0 on Gemma 4.
  - Coda-Lens adaptive early exit (exit_tau): optional Pass-1 Coda check (max(softmax(logits_codes)) >= tau exits at
    T=1, skipping Passes 2..T with per-item batch compaction for remaining hard items).
"""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from . import varloop_kernels as vk
from .readout import CodeReadout


VARLOOP_CONFIG_FILE = "varloop.json"
VARLOOP_GATES_FILE = "varloop_gates.safetensors"


@dataclass
class VarLoopConfig:
    n_prelude: int
    n_block2: int
    n_block3: int
    n_coda: int
    gate_rank: int = 64
    default_passes: int = 3
    max_passes: int = 5
    rms_eps: float = 1e-6
    arch: str = "llama"
    base: str = ""

    @property
    def n_core(self) -> int:
        return self.n_block2 + self.n_block3

    @property
    def n_total(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda

    def logical_layers(self, num_passes: int) -> int:
        return self.n_prelude + int(num_passes) * self.n_core + self.n_coda

    @classmethod
    def from_dict(cls, d: dict) -> "VarLoopConfig":
        fields = {
            "n_prelude": int(d["n_prelude"]),
            "n_block2": int(d["n_block2"]),
            "n_block3": int(d["n_block3"]),
            "n_coda": int(d["n_coda"]),
            "gate_rank": int(d.get("gate_rank", 64)),
            "default_passes": int(d.get("default_passes", 3)),
            "max_passes": int(d.get("max_passes", 5)),
            "rms_eps": float(d.get("rms_eps", 1e-6)),
            "arch": str(d.get("arch", "llama")),
            "base": str(d.get("base", "")),
        }
        return cls(**fields)


def is_varloop_dir(model_dir, strict=False) -> bool:
    """True when model_dir contains varloop.json (a VarLoop looped checkpoint)."""
    if model_dir is None:
        return False
    p = Path(model_dir) / VARLOOP_CONFIG_FILE
    if not p.exists():
        return False
    if strict:
        json.loads(p.read_text(encoding="utf-8"))
    return True


def load_varloop_config(model_dir) -> VarLoopConfig:
    p = Path(model_dir) / VARLOOP_CONFIG_FILE
    if not p.exists():
        raise FileNotFoundError(f"{model_dir}: missing {VARLOOP_CONFIG_FILE}")
    return VarLoopConfig.from_dict(json.loads(p.read_text(encoding="utf-8")))


def text_model(model):
    """Return the underlying text decoder (LlamaModel or Gemma4TextModel)."""
    return getattr(model.model, "language_model", model.model)


def text_config(model):
    cfg = model.config
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def is_gemma4_varloop(model) -> bool:
    return str(getattr(model.config, "model_type", "")).startswith("gemma4")


class PackedCoreGates:
    """Packed, GPU-optimized cross-loop gate weights for all `n_core` layers.

    - `U_all` [n_core * 4, D] kept in FP32 so reader scoring across all 4*n_core channels runs in ONE single GEMM/pass
      with exact fp32 softmax parity!
    - Gate projections (`W_px_qkv`, `W_pm_qkv_t`, `W_kg_qkv_t`, `W_p_mlp`, `W_kg_mlp`) kept in model compute dtype
      (BF16 on GPU, FP32 in fp32 tests) — never quantized to INT8/NVFP4 even when body weights are quantized.
    """

    def __init__(self, cfg: VarLoopConfig, hidden_size: int, state_dict: dict[str, torch.Tensor],
                 device, dtype: torch.dtype):
        self.cfg = cfg
        self.n_core = cfg.n_core
        self.hidden_size = hidden_size
        self.rank = cfg.gate_rank
        self.eps = cfg.rms_eps
        self.scale = 1.0 / math.sqrt(hidden_size)
        self.dtype = dtype
        self.device = torch.device(device)

        readers = []
        self.layers = []
        for j in range(cfg.n_core):
            w_px_qkv, w_pm_qkv_t, w_kg_qkv_t = [], [], []
            for ch in ("q", "k", "v"):
                pref = f"{j}.{ch}"
                readers.append(state_dict[f"{pref}.reader"].to(device=self.device, dtype=torch.float32))
                wp = state_dict[f"{pref}.proj.weight"].to(device=self.device, dtype=dtype)  # [R, 2*D]
                wk = state_dict[f"{pref}.keep.weight"].to(device=self.device, dtype=dtype)  # [D, R]
                wg = state_dict[f"{pref}.gain.weight"].to(device=self.device, dtype=dtype)  # [D, R]
                w_px_qkv.append(wp[:, :hidden_size])
                w_pm_qkv_t.append(wp[:, hidden_size:].t().contiguous())                     # [D, R]
                w_kg_qkv_t.append(torch.cat([wk, wg], dim=0).t().contiguous())              # [R, 2*D]

            pref = f"{j}.mlp"
            readers.append(state_dict[f"{pref}.reader"].to(device=self.device, dtype=torch.float32))
            wp_m = state_dict[f"{pref}.proj.weight"].to(device=self.device, dtype=dtype).contiguous()
            wk_m = state_dict[f"{pref}.keep.weight"].to(device=self.device, dtype=dtype)
            wg_m = state_dict[f"{pref}.gain.weight"].to(device=self.device, dtype=dtype)
            w_kg_m = torch.cat([wk_m, wg_m], dim=0).contiguous()                            # [2*D, R]

            self.layers.append({
                "w_px_qkv": torch.cat(w_px_qkv, dim=0).contiguous(),                        # [3*R, D]
                "w_pm_qkv_t": torch.stack(w_pm_qkv_t, dim=0).contiguous(),                  # [3, D, R]
                "w_kg_qkv_t": torch.stack(w_kg_qkv_t, dim=0).contiguous(),                  # [3, R, 2*D]
                "w_p_mlp": wp_m,                                                            # [R, 2*D]
                "w_kg_mlp": w_kg_m,                                                         # [2*D, R]
            })

        # [n_core * 4, D] in fp32 for 1-GEMM-per-pass reader scoring
        self.U_all = torch.stack(readers, dim=0).contiguous()

    @classmethod
    def from_dir(cls, model_dir, cfg: VarLoopConfig, hidden_size: int, device, dtype: torch.dtype) -> "PackedCoreGates":
        from safetensors.torch import load_file
        p = Path(model_dir) / VARLOOP_GATES_FILE
        if not p.exists():
            raise FileNotFoundError(f"{model_dir}: missing {VARLOOP_GATES_FILE}")
        sd = load_file(str(p), device="cpu")
        return cls(cfg, hidden_size, sd, device, dtype)

    def compute_betas(self, v2_hat: torch.Tensor, v3_hat: torch.Tensor) -> torch.Tensor:
        """Compute softmax reader weights for ALL n_core * 4 channels in ONE batched FP32 GEMM.
        Returns beta_all: [M, n_core, 4, 2] in self.dtype."""
        D = self.hidden_size
        v2_f = v2_hat.reshape(-1, D).float()
        v3_f = v3_hat.reshape(-1, D).float()
        M = v2_f.shape[0]
        Ut = self.U_all.t()
        s2 = (v2_f @ Ut) * self.scale  # [M, n_core * 4]
        s3 = (v3_f @ Ut) * self.scale  # [M, n_core * 4]
        beta = torch.softmax(torch.stack([s2, s3], dim=-1), dim=-1).to(v2_hat.dtype)
        return beta.view(M, self.n_core, 4, 2)

    def apply_qkv_rmsnorm(self, x: torch.Tensor, v2_hat: torch.Tensor, v3_hat: torch.Tensor,
                          beta_qkv: torch.Tensor, core_j: int, ln_w: torch.Tensor, ln_eps: float,
                          gemma_norm: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused 3-channel cross-loop gate + input_layernorm -> (h_q, h_k, h_v) in x.shape."""
        shape = x.shape
        D = shape[-1]
        M = x.numel() // D
        G = self.layers[core_j]
        xh, mh = vk.varloop_prep_qkv(x, v2_hat, v3_hat, beta_qkv, self.eps)  # [M, D], [3, M, D]
        zx = F.linear(xh, G["w_px_qkv"]).view(M, 3, self.rank).transpose(0, 1)  # [3, M, R]
        z = zx + torch.bmm(mh, G["w_pm_qkv_t"])  # [3, M, R]
        fg = torch.bmm(z, G["w_kg_qkv_t"])  # [3, M, 2*D]
        h_qkv = vk.varloop_mix_rmsnorm_qkv(x, v2_hat, v3_hat, beta_qkv, fg, ln_w, ln_eps, gemma_norm=gemma_norm)
        return h_qkv[0].reshape(shape), h_qkv[1].reshape(shape), h_qkv[2].reshape(shape)

    def apply_mlp_rmsnorm(self, x: torch.Tensor, v2_hat: torch.Tensor, v3_hat: torch.Tensor,
                          beta_m: torch.Tensor, core_j: int, ln_w: torch.Tensor, ln_eps: float,
                          gemma_norm: bool = False) -> torch.Tensor:
        """Fused MLP cross-loop gate + post_attention_layernorm -> h_mlp in x.shape."""
        G = self.layers[core_j]
        xm = vk.varloop_prep_mlp(x, v2_hat, v3_hat, beta_m, self.eps)  # [M, 2*D]
        z = F.linear(xm, G["w_p_mlp"])                                 # [M, R]
        fg = F.linear(z, G["w_kg_mlp"])                                # [M, 2*D]
        return vk.varloop_mix_rmsnorm_mlp(x, v2_hat, v3_hat, beta_m, fg, ln_w, ln_eps, gemma_norm=gemma_norm)

    def apply_gemma_ff(self, x: torch.Tensor, v2_hat: torch.Tensor, v3_hat: torch.Tensor,
                       beta_m: torch.Tensor, core_j: int, ln1_w: torch.Tensor, ln2_w: torch.Tensor | None,
                       ln_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Fused Gemma 4 MLP cross-loop gate -> (x_ff, pre_ff_ln1(x_ff), pre_ff_ln2(x_ff) or None)."""
        G = self.layers[core_j]
        xm = vk.varloop_prep_mlp(x, v2_hat, v3_hat, beta_m, self.eps)
        z = F.linear(xm, G["w_p_mlp"])
        fg = F.linear(z, G["w_kg_mlp"])
        if ln2_w is not None:
            return vk.varloop_mix_gemma_ff(x, v2_hat, v3_hat, beta_m, fg, ln1_w, ln2_w, ln_eps)
        # Dense Gemma 4 layer without MoE: only pre_ff_ln1 needed
        y1 = vk.varloop_mix_rmsnorm_mlp(x, v2_hat, v3_hat, beta_m, fg, ln1_w, ln_eps, gemma_norm=True)
        return None, y1, None


def _apply_rotary_llama(q, k, cos, sin):
    """q: [B, H, L, D], k: [B, Hkv, L, D], cos/sin: [B, L, D] -> rotated (q, k)."""
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return q * c + q_rot * s, k * c + k_rot * s


def _apply_rotary_gemma(x, cos, sin):
    """x: [B, L, H, D], cos/sin: [B, L, D] -> [B, H, L, D]."""
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    half = x.shape[-1] // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * c + x_rot * s).transpose(1, 2)


class VarLoopForward:
    """Reference + SOAM + Two-Way + Coda-Lens VarLoop execution engine for EagerBackend (CPU / MPS / CUDA).

    Handles both Llama (Bielik-4.5B) and Gemma 4 26B-A4B MoE with:
    - Exact Prelude anchor (v1) & block deltas (v2_hat, v3_hat)
    - Independent per-pass KV cache (logical index L_pre + pass_idx * L_core + j)
    - SOAM shared-prefix execution (with lazy Passes 2..T prefix KV under Coda-Lens early exit!)
    - Two-way bidirectional attention (full layers on Llama; full_attention layers 5,11,17,23,29 on Gemma 4)
    - Last-layer Coda readout slicing (layer N-1 runs Q/Attn/O/MLP/MoE/norm at answer rows ONLY)
    - Coda-Lens early exit (`exit_tau`) with batch compaction on hard items
    """

    CHUNK = 2048
    MAX_BATCH_TOKENS = 16384

    def __init__(self, model, model_dir, num_passes: int | None = None, exit_tau: float | None = None,
                 two_way: dict | None = None, prefix: dict | None = None, bidir_layers: list[int] | None = None):
        self.model = model
        self.cfg = load_varloop_config(model_dir)
        self.lm = text_model(model)
        self.tcfg = text_config(model)
        self.is_gemma4 = is_gemma4_varloop(model)
        self.layers = list(self.lm.layers[: self.tcfg.num_hidden_layers])
        if self.cfg.n_total != len(self.layers):
            raise ValueError(f"varloop.json sums to {self.cfg.n_total} layers, model has {len(self.layers)}")
        if self.is_gemma4:
            if getattr(self.tcfg, "num_kv_shared_layers", 0):
                raise ValueError("VarLoop does not support Gemma 4 cross-layer KV sharing (num_kv_shared_layers > 0)")
            if getattr(self.tcfg, "hidden_size_per_layer_input", 0):
                raise ValueError("VarLoop does not support Gemma 4 per-layer embeddings")

        self.num_passes = self.cfg.default_passes if num_passes is None else int(num_passes)
        if not 1 <= self.num_passes <= self.cfg.max_passes:
            raise ValueError(f"varloop_passes {self.num_passes} out of range 1..{self.cfg.max_passes}")
        self.exit_tau = None if exit_tau is None else float(exit_tau)
        if self.exit_tau is not None and not (0.0 <= self.exit_tau <= 1.0):
            raise ValueError(f"varloop_exit_tau must be in [0, 1], got {self.exit_tau}")
        self.two_way = dict(two_way) if two_way else None
        self.prefix = dict(prefix) if prefix else None
        self.types = (list(self.tcfg.layer_types[: len(self.layers)]) if self.is_gemma4
                      else ["full_attention"] * len(self.layers))
        self.window = getattr(self.tcfg, "sliding_window", None) if self.is_gemma4 else None
        if bidir_layers is not None:
            bset = set(bidir_layers)
            self.bidir_layer = [i in bset for i in range(len(self.layers))]
        else:
            self.bidir_layer = [t != "sliding_attention" for t in self.types]
        self.softcap = getattr(self.tcfg, "final_logit_softcapping", None)
        self.pad = getattr(self.tcfg, "pad_token_id", None)
        if self.pad is None:
            self.pad = getattr(self.tcfg, "eos_token_id", 0)
            if isinstance(self.pad, list):
                self.pad = self.pad[0]

        emb = self.lm.embed_tokens.weight
        self.dev, self.dtype = emb.device, emb.dtype
        self.gates = PackedCoreGates.from_dir(model_dir, self.cfg, self.tcfg.hidden_size, self.dev, self.dtype)
        self.head = model.get_output_embeddings()
        self._wrows = {}
        self.last_exit_stats = None  # updated on each exit-enabled call: {"exited": int, "deep": int, "mean_passes": float}

    def _code_readout(self):
        return CodeReadout(self.head, self.softcap, self._wrows)

    def _mask(self, layer_idx: int, qpos: torch.Tensor, kc: torch.Tensor | None, pos: torch.Tensor,
              valid: torch.Tensor, two_way: bool = False) -> torch.Tensor:
        """Boolean attention mask [B, 1, Sq, Lc + S]."""
        sliding = self.types[layer_idx] == "sliding_attention"
        d = qpos[:, :, None] - pos[:, None, :]
        m = (d >= 0) & (valid[:, None, :] | (d == 0))
        if sliding and self.window:
            m = m & (d < self.window)
        if two_way and self.bidir_layer[layer_idx] and not sliding:
            m = valid[:, None, :] | (d == 0)
        if kc is not None:
            kq = kc[:, None, :]
            mc = (kq >= 0) & (kq <= qpos[:, :, None])
            if sliding and self.window:
                mc = mc & (qpos[:, :, None] - kq < self.window)
            m = torch.cat([mc, m], dim=-1)
        return m[:, None]

    def _sdpa(self, q, k, v, mask, scale):
        """Exact GQA SDPA (avoids PyTorch <2.14.1 mem-efficient SDPA bug #191937 on Gemma 4 CUDA)."""
        if q.is_cuda and self.is_gemma4:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            g = q.shape[1] // k.shape[1]
            if g > 1:
                k = k.repeat_interleave(g, dim=1)
                v = v.repeat_interleave(g, dim=1)
            with sdpa_kernel([SDPBackend.MATH]):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=True)

    def _run_layer(self, phys_idx: int, logical_idx: int, h: torch.Tensor, rope_ctx, masks: dict,
                   kv_in: dict | None, grp: torch.Tensor | None, kv_out: dict | None,
                   core_j: int | None = None, v2_hat: torch.Tensor | None = None,
                   v3_hat: torch.Tensor | None = None, beta_layer: torch.Tensor | None = None,
                   read: torch.Tensor | None = None, kv_only: bool = False) -> torch.Tensor | None:
        layer = self.layers[phys_idx]
        attn = layer.self_attn
        B, S, D = h.shape
        gated = core_j is not None and v2_hat is not None and v3_hat is not None

        if self.is_gemma4:
            t = self.types[phys_idx]
            cos, sin = rope_ctx[t]
            m = masks[t] if not self.bidir_layer[phys_idx] else masks.get("full_bidir", masks[t])
            ln_eps = layer.input_layernorm.eps
            if gated:
                h_q, h_k, h_v = self.gates.apply_qkv_rmsnorm(
                    h, v2_hat, v3_hat, beta_layer[:, :3, :], core_j,
                    layer.input_layernorm.weight, ln_eps, gemma_norm=True)
            else:
                h_q = h_k = h_v = layer.input_layernorm(h)

            raw_k = attn.k_proj(h_k).view(B, S, -1, attn.head_dim)
            raw_v = attn.v_proj(h_v).view(B, S, -1, attn.head_dim) if attn.v_proj is not None else raw_k
            k = _apply_rotary_gemma(attn.k_norm(raw_k), cos, sin)
            v = attn.v_norm(raw_v).transpose(1, 2)
            if kv_out is not None:
                kv_out[logical_idx] = (k, v)
            if kv_only:
                return None
            if kv_in is not None and logical_idx in kv_in:
                K, V = kv_in[logical_idx]
                K = K.expand(B, -1, -1, -1) if K.shape[0] == 1 else K.index_select(0, grp)
                V = V.expand(B, -1, -1, -1) if V.shape[0] == 1 else V.index_select(0, grp)
                k, v = torch.cat([K, k], dim=2), torch.cat([V, v], dim=2)

            if read is not None:
                rows = (torch.arange(B, device=h.device), read)
                h = h[rows][:, None]
                h_q = h_q[rows][:, None]
                cos = cos[rows][:, None]
                sin = sin[rows][:, None]
                m = m[rows[0], :, rows[1]][:, :, None]
                Sq = 1
            else:
                Sq = S

            q = _apply_rotary_gemma(attn.q_norm(attn.q_proj(h_q).view(B, Sq, -1, attn.head_dim)), cos, sin)
            o = self._sdpa(q, k, v, m, attn.scaling)
            o = attn.o_proj(o.transpose(1, 2).reshape(B, Sq, -1))
            h = h + layer.post_attention_layernorm(o)

            residual = h
            has_moe = bool(getattr(layer, "enable_moe_block", False))
            if gated:
                x_ff, h_ff1, h_ff2 = self.gates.apply_gemma_ff(
                    h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j,
                    layer.pre_feedforward_layernorm.weight,
                    layer.pre_feedforward_layernorm_2.weight if has_moe else None,
                    layer.pre_feedforward_layernorm.eps)
                ff_out = layer.mlp(h_ff1)
                if has_moe:
                    h1 = layer.post_feedforward_layernorm_1(ff_out)
                    _, top_k_weights, top_k_index = layer.router(x_ff.reshape(-1, D))
                    h2 = vk.grouped_moe_forward(
                        h_ff2.reshape(-1, D), top_k_index, top_k_weights,
                        layer.experts.gate_up_proj, layer.experts.down_proj)
                    ff_out = h1 + layer.post_feedforward_layernorm_2(h2.reshape_as(x_ff))
            else:
                ff_out = layer.mlp(layer.pre_feedforward_layernorm(h))
                if has_moe:
                    h1 = layer.post_feedforward_layernorm_1(ff_out)
                    x_flat = h.reshape(-1, D)
                    _, top_k_weights, top_k_index = layer.router(x_flat)
                    h2 = vk.grouped_moe_forward(
                        layer.pre_feedforward_layernorm_2(x_flat), top_k_index, top_k_weights,
                        layer.experts.gate_up_proj, layer.experts.down_proj)
                    ff_out = h1 + layer.post_feedforward_layernorm_2(h2.reshape_as(h))

            h = (residual + layer.post_feedforward_layernorm(ff_out)) * layer.layer_scalar
            return h

        # Llama layer
        cos, sin = rope_ctx
        m = masks["full_bidir"] if self.bidir_layer[phys_idx] else masks["full_causal"]
        ln_eps = layer.input_layernorm.variance_epsilon
        if gated:
            h_q, h_k, h_v = self.gates.apply_qkv_rmsnorm(
                h, v2_hat, v3_hat, beta_layer[:, :3, :], core_j,
                layer.input_layernorm.weight, ln_eps, gemma_norm=False)
        else:
            h_q = h_k = h_v = layer.input_layernorm(h)

        k = attn.k_proj(h_k).view(B, S, -1, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h_v).view(B, S, -1, attn.head_dim).transpose(1, 2)
        _, k = _apply_rotary_llama(k[:, :1], k, cos, sin)  # rotate k only (exact match)
        if kv_out is not None:
            kv_out[logical_idx] = (k, v)
        if kv_only:
            return None
        if kv_in is not None and logical_idx in kv_in:
            K, V = kv_in[logical_idx]
            K = K.expand(B, -1, -1, -1) if K.shape[0] == 1 else K.index_select(0, grp)
            V = V.expand(B, -1, -1, -1) if V.shape[0] == 1 else V.index_select(0, grp)
            k, v = torch.cat([K, k], dim=2), torch.cat([V, v], dim=2)

        if read is not None:
            rows = (torch.arange(B, device=h.device), read)
            h = h[rows][:, None]
            h_q = h_q[rows][:, None]
            cos = cos[rows][:, None]
            sin = sin[rows][:, None]
            m = m[rows[0], :, rows[1]][:, :, None]
            Sq = 1
        else:
            Sq = S

        q = attn.q_proj(h_q).view(B, Sq, -1, attn.head_dim).transpose(1, 2)
        q, _ = _apply_rotary_llama(q, q[:, :1], cos, sin)
        o = self._sdpa(q, k, v, m, attn.scaling)
        o = attn.o_proj(o.transpose(1, 2).reshape(B, Sq, -1))
        h = h + o

        residual = h
        if gated:
            h_mlp = self.gates.apply_mlp_rmsnorm(
                h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j,
                layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon,
                gemma_norm=False)
        else:
            h_mlp = layer.post_attention_layernorm(h)
        return residual + layer.mlp(h_mlp)

    def _build_rope_masks(self, h, pos, valid, kpos=None, grp=None, two_way=False):
        if self.is_gemma4:
            types = set(self.types)
            rope_ctx = {t: self.lm.rotary_emb(h, pos, t) for t in types}
            masks = {}
            for t in types:
                idx0 = self.types.index(t)
                kc = kpos[t][grp] if (kpos is not None and t in kpos) else None
                masks[t] = self._mask(idx0, pos, kc, pos, valid, two_way=False)
            if two_way:
                kc_f = kpos["full_attention"][grp] if (kpos is not None and "full_attention" in kpos) else None
                full_idx = next((i for i, t in enumerate(self.types) if t != "sliding_attention"), 0)
                masks["full_bidir"] = self._mask(full_idx, pos, kc_f, pos, valid, two_way=True)
            return rope_ctx, masks

        rope_ctx = self.lm.rotary_emb(h, position_ids=pos)
        kc = kpos["full_attention"][grp] if (kpos is not None and "full_attention" in kpos) else None
        m_causal = self._mask(0, pos, kc, pos, valid, two_way=False)
        masks = {"full_causal": m_causal}
        if two_way:
            masks["full_bidir"] = self._mask(0, pos, kc, pos, valid, two_way=True)
        else:
            masks["full_bidir"] = m_causal
        return rope_ctx, masks

    def _run_prelude(self, h, rope_ctx, masks, kv_in, grp, kv_out):
        for i in range(self.cfg.n_prelude):
            h = self._run_layer(i, i, h, rope_ctx, masks, kv_in, grp, kv_out)
        return h

    def _run_core_pass(self, v1, prev_v2_hat, prev_v3_hat, pass_idx, rope_ctx, masks, kv_in, grp, kv_out):
        lc = self.cfg
        h = v1
        use_gates = prev_v2_hat is not None and prev_v3_hat is not None
        betas = self.gates.compute_betas(prev_v2_hat, prev_v3_hat) if use_gates else None

        for j in range(lc.n_block2):
            phys_idx = lc.n_prelude + j
            logical_idx = lc.n_prelude + pass_idx * lc.n_core + j
            bl = betas[:, j] if use_gates else None
            h = self._run_layer(phys_idx, logical_idx, h, rope_ctx, masks, kv_in, grp, kv_out,
                                core_j=j if use_gates else None,
                                v2_hat=prev_v2_hat, v3_hat=prev_v3_hat, beta_layer=bl)
        h_b2 = h
        for j in range(lc.n_block3):
            core_j = lc.n_block2 + j
            phys_idx = lc.n_prelude + core_j
            logical_idx = lc.n_prelude + pass_idx * lc.n_core + core_j
            bl = betas[:, core_j] if use_gates else None
            h = self._run_layer(phys_idx, logical_idx, h, rope_ctx, masks, kv_in, grp, kv_out,
                                core_j=core_j if use_gates else None,
                                v2_hat=prev_v2_hat, v3_hat=prev_v3_hat, beta_layer=bl)
        return h, h_b2

    def _run_coda(self, h, num_passes, rope_ctx, masks, kv_in, grp, kv_out, read=None, kv_only=False):
        lc = self.cfg
        base_logical = lc.n_prelude + num_passes * lc.n_core
        for i in range(lc.n_coda):
            phys_idx = lc.n_prelude + lc.n_core + i
            is_last = i == lc.n_coda - 1
            h = self._run_layer(phys_idx, base_logical + i, h, rope_ctx, masks, kv_in, grp, kv_out,
                                read=read if is_last else None,
                                kv_only=kv_only and is_last)
            if kv_only and is_last:
                return None
        if read is not None:
            return self.lm.norm(h[:, 0])
        return self.lm.norm(h)

    def _slice_rope_masks(self, rope_ctx, masks, idx):
        if self.is_gemma4:
            r = {t: (c[idx], s[idx]) for t, (c, s) in rope_ctx.items()}
        else:
            r = (rope_ctx[0][idx], rope_ctx[1][idx])
        m = {k: v[idx] for k, v in masks.items()}
        return r, m

    @torch.no_grad()
    def forward_batch(self, seqs: list[list[int]], ids_list: list[list[int]] | None = None,
                      two_way: bool = False, num_passes: int | None = None,
                      exit_tau: float | None = None) -> tuple[torch.Tensor, list[list[float]] | None]:
        """Run a batch of right-padded whole sequences -> (final_hidden [B, D], probs or None).
        When exit_tau is set (and ids_list given, num_passes > 1), executes Coda-Lens Pass-1 check with batch
        compaction for hard items only!"""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if exit_tau is None else exit_tau
        B = len(seqs)
        S = max(map(len, seqs))
        ids = torch.tensor([list(s) + [self.pad] * (S - len(s)) for s in seqs], device=self.dev)
        lens = torch.tensor([len(s) for s in seqs], device=self.dev)
        ar = torch.arange(S, device=self.dev)
        valid = ar[None] < lens[:, None]
        pos = ar[None].expand(B, S)
        read = lens - 1

        h0 = self.lm.embed_tokens(ids)
        rope_ctx, masks = self._build_rope_masks(h0, pos, valid, two_way=two_way)
        v1 = self._run_prelude(h0, rope_ctx, masks, None, None, None)

        # Pass 1 (always runs)
        h_core, h_b2 = self._run_core_pass(v1, None, None, 0, rope_ctx, masks, None, None, None)

        if tau is not None and T > 1 and ids_list is not None:
            # Coda-Lens adaptive early exit after Pass 1
            h1 = self._run_coda(h_core, 1, rope_ctx, masks, None, None, None, read=read)
            probs1 = self._code_readout().probs_each(h1.float(), ids_list)
            need_deep = [b for b, p in enumerate(probs1) if max(p) < tau]
            n_deep = len(need_deep)
            n_exit = B - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
            }
            if not need_deep:
                return h1, probs1
            idx = torch.tensor(need_deep, dtype=torch.long, device=self.dev)
            sub_v1 = v1[idx]
            prev_v2_hat = vk.varloop_delta_rms_unit(h_b2[idx], sub_v1, self.cfg.rms_eps)
            prev_v3_hat = vk.varloop_delta_rms_unit(h_core[idx], h_b2[idx], self.cfg.rms_eps)
            sub_rope, sub_masks = self._slice_rope_masks(rope_ctx, masks, idx)
            sub_read = read[idx]
            sub_h = sub_v1
            for pass_idx in range(1, T):
                sub_h, sub_hb2 = self._run_core_pass(
                    sub_v1, prev_v2_hat, prev_v3_hat, pass_idx, sub_rope, sub_masks, None, None, None)
                if pass_idx + 1 < T:
                    prev_v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, self.cfg.rms_eps)
                    prev_v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, self.cfg.rms_eps)
            h_deep = self._run_coda(sub_h, T, sub_rope, sub_masks, None, None, None, read=sub_read)
            probs_deep = self._code_readout().probs_each(h_deep.float(), [ids_list[b] for b in need_deep])
            out_h = h1.clone()
            out_h[idx] = h_deep
            out_p = list(probs1)
            for b, p in zip(need_deep, probs_deep):
                out_p[b] = p
            return out_h, out_p

        # Fixed-depth Pure Inkling: Prelude -> Core x T -> Coda (once)
        prev_v2_hat = prev_v3_hat = None
        for pass_idx in range(1, T):
            prev_v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg.rms_eps)
            prev_v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg.rms_eps)
            h_core, h_b2 = self._run_core_pass(v1, prev_v2_hat, prev_v3_hat, pass_idx, rope_ctx, masks, None, None, None)
        final_h = self._run_coda(h_core, T, rope_ctx, masks, None, None, None, read=read)
        probs = self._code_readout().probs_each(final_h.float(), ids_list) if ids_list is not None else None
        return final_h, probs

    def _trim_sliding(self, kv: dict, kpos: dict):
        if not self.is_gemma4 or not self.window:
            return kv, kpos
        t, keep = "sliding_attention", self.window - 1
        if t not in kpos or kpos[t].shape[1] <= keep:
            return kv, kpos
        lc = self.cfg
        n = (kpos[t] >= 0).sum(1)
        idx = (n - keep).clamp_min(0)[:, None] + torch.arange(keep, device=n.device)
        ok = idx < n[:, None]
        idx = idx.clamp_max(kpos[t].shape[1] - 1)
        kpos = dict(kpos, **{t: torch.where(ok, kpos[t].gather(1, idx), -1)})

        def phys_of(logical_idx: int) -> int:
            if logical_idx < lc.n_prelude:
                return logical_idx
            rem = logical_idx - lc.n_prelude
            # Coda logical indices start at n_prelude + pass_count * n_core; check if sliding
            return lc.n_prelude + (rem % lc.n_core)

        # Map each logical layer index explicitly via stored layer_type metadata
        out = {}
        for lid, (K, V) in kv.items():
            if lid in self._logical_sliding:
                g = idx[:, None, :, None].expand(-1, K.shape[1], -1, K.shape[3])
                K, V = K.gather(2, g), V.gather(2, g)
            out[lid] = (K, V)
        return out, kpos

    @torch.no_grad()
    def _run_soam_group(self, toks: list[list[int]], ids_list: list[list[int]],
                        num_passes: int | None = None, exit_tau: float | None = None) -> list[list[float]]:
        """Exact SOAM execution for a group of prompts sharing a prefix P > 0 with independent per-pass KV cache!
        Under Coda-Lens early exit (`tau`), Passes 2..T of BOTH the shared prefix AND suffixes are computed lazily
        ONLY when at least one prompt in the group has conf1 < tau!"""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if exit_tau is None else exit_tau
        P = min(len(os.path.commonprefix(toks)), min(map(len, toks)) - 1)
        if P <= 0:
            _, probs = self.forward_batch(toks, ids_list, two_way=False, num_passes=T, exit_tau=tau)
            return probs

        lc = self.cfg
        # Precompute which logical indices are sliding layers (for Gemma 4 window trim)
        self._logical_sliding = set()
        if self.is_gemma4:
            for i in range(lc.n_prelude):
                if self.types[i] == "sliding_attention":
                    self._logical_sliding.add(i)
            for p in range(T):
                for j in range(lc.n_core):
                    if self.types[lc.n_prelude + j] == "sliding_attention":
                        self._logical_sliding.add(lc.n_prelude + p * lc.n_core + j)
            for p_count in (1, T):
                base = lc.n_prelude + p_count * lc.n_core
                for i in range(lc.n_coda):
                    if self.types[lc.n_prelude + lc.n_core + i] == "sliding_attention":
                        self._logical_sliding.add(base + i)

        # 1. Prefix forward: Prelude + Core Pass 1 (+ Coda Pass 1 if exit_tau else Core Passes 2..T + Coda T)
        p_ids = torch.tensor([list(toks[0][:P])], device=self.dev)
        p_pos = torch.arange(P, device=self.dev)[None]
        p_valid = torch.ones((1, P), dtype=torch.bool, device=self.dev)
        p_h0 = self.lm.embed_tokens(p_ids)
        p_rope, p_masks = self._build_rope_masks(p_h0, p_pos, p_valid, two_way=False)

        kv_pre = {}
        p_v1 = self._run_prelude(p_h0, p_rope, p_masks, None, None, kv_pre)
        p_hcore, p_hb2 = self._run_core_pass(p_v1, None, None, 0, p_rope, p_masks, None, None, kv_pre)

        kpos_full = {t: p_pos for t in (set(self.types) if self.is_gemma4 else {"full_attention"})}

        # Prepare suffixes [B, S]
        B = len(toks)
        sfxs = [t[P:] for t in toks]
        S = max(map(len, sfxs))
        s_ids = torch.tensor([list(s) + [self.pad] * (S - len(s)) for s in sfxs], device=self.dev)
        s_lens = torch.tensor([len(s) for s in sfxs], device=self.dev)
        ar = torch.arange(S, device=self.dev)
        s_valid = ar[None] < s_lens[:, None]
        s_pos = P + ar[None].expand(B, S)
        s_read = s_lens - 1
        grp = torch.zeros(B, dtype=torch.long, device=self.dev)

        s_h0 = self.lm.embed_tokens(s_ids)

        if tau is not None and T > 1:
            # Lazy Coda-Lens SOAM: finish Pass-1 Coda prefix KV first, test all suffixes at T=1!
            self._run_coda(p_hcore, 1, p_rope, p_masks, None, None, kv_pre, kv_only=True)
            kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full)
            s_rope, s_masks = self._build_rope_masks(s_h0, s_pos, s_valid, kpos=kpos_use, grp=grp, two_way=False)
            s_v1 = self._run_prelude(s_h0, s_rope, s_masks, kv_use, grp, None)
            s_hcore, s_hb2 = self._run_core_pass(s_v1, None, None, 0, s_rope, s_masks, kv_use, grp, None)
            h1 = self._run_coda(s_hcore, 1, s_rope, s_masks, kv_use, grp, None, read=s_read)
            probs1 = self._code_readout().probs_each(h1.float(), ids_list)
            need_deep = [b for b, p in enumerate(probs1) if max(p) < tau]
            n_deep = len(need_deep)
            n_exit = B - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
            }
            if not need_deep:
                return probs1
            # Lazily compute Passes 2..T + Coda T prefix KV (starting directly from saved p_v1, p_hb2, p_hcore!)
            p_v2h = vk.varloop_delta_rms_unit(p_hb2, p_v1, self.cfg.rms_eps)
            p_v3h = vk.varloop_delta_rms_unit(p_hcore, p_hb2, self.cfg.rms_eps)
            for pass_idx in range(1, T):
                p_hcore, p_hb2 = self._run_core_pass(p_v1, p_v2h, p_v3h, pass_idx, p_rope, p_masks, None, None, kv_pre)
                if pass_idx + 1 < T:
                    p_v2h = vk.varloop_delta_rms_unit(p_hb2, p_v1, self.cfg.rms_eps)
                    p_v3h = vk.varloop_delta_rms_unit(p_hcore, p_hb2, self.cfg.rms_eps)
            self._run_coda(p_hcore, T, p_rope, p_masks, None, None, kv_pre, kv_only=True)
            kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full)

            # Compact suffixes to hard items only
            idx = torch.tensor(need_deep, dtype=torch.long, device=self.dev)
            sub_v1 = s_v1[idx]
            sub_v2h = vk.varloop_delta_rms_unit(s_hb2[idx], sub_v1, self.cfg.rms_eps)
            sub_v3h = vk.varloop_delta_rms_unit(s_hcore[idx], s_hb2[idx], self.cfg.rms_eps)
            sub_rope, sub_masks = self._slice_rope_masks(s_rope, s_masks, idx)
            sub_grp = grp[idx]
            sub_read = s_read[idx]
            sub_h = sub_v1
            for pass_idx in range(1, T):
                sub_h, sub_hb2 = self._run_core_pass(
                    sub_v1, sub_v2h, sub_v3h, pass_idx, sub_rope, sub_masks, kv_use, sub_grp, None)
                if pass_idx + 1 < T:
                    sub_v2h = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, self.cfg.rms_eps)
                    sub_v3h = vk.varloop_delta_rms_unit(sub_h, sub_hb2, self.cfg.rms_eps)
            h_deep = self._run_coda(sub_h, T, sub_rope, sub_masks, kv_use, sub_grp, None, read=sub_read)
            probs_deep = self._code_readout().probs_each(h_deep.float(), [ids_list[b] for b in need_deep])
            out_p = list(probs1)
            for b, p in zip(need_deep, probs_deep):
                out_p[b] = p
            return out_p

        # Fixed-depth SOAM: complete prefix Passes 2..T + Coda T KV, then run all suffixes over kv_pre
        for pass_idx in range(1, T):
            p_v2h = vk.varloop_delta_rms_unit(p_hb2, p_v1, self.cfg.rms_eps)
            p_v3h = vk.varloop_delta_rms_unit(p_hcore, p_hb2, self.cfg.rms_eps)
            p_hcore, p_hb2 = self._run_core_pass(p_v1, p_v2h, p_v3h, pass_idx, p_rope, p_masks, None, None, kv_pre)
        self._run_coda(p_hcore, T, p_rope, p_masks, None, None, kv_pre, kv_only=True)
        kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full)

        s_rope, s_masks = self._build_rope_masks(s_h0, s_pos, s_valid, kpos=kpos_use, grp=grp, two_way=False)
        s_v1 = self._run_prelude(s_h0, s_rope, s_masks, kv_use, grp, None)
        s_hcore, s_hb2 = self._run_core_pass(s_v1, None, None, 0, s_rope, s_masks, kv_use, grp, None)
        for pass_idx in range(1, T):
            s_v2h = vk.varloop_delta_rms_unit(s_hb2, s_v1, self.cfg.rms_eps)
            s_v3h = vk.varloop_delta_rms_unit(s_hcore, s_hb2, self.cfg.rms_eps)
            s_hcore, s_hb2 = self._run_core_pass(s_v1, s_v2h, s_v3h, pass_idx, s_rope, s_masks, kv_use, grp, None)
        final_h = self._run_coda(s_hcore, T, s_rope, s_masks, kv_use, grp, None, read=s_read)
        return self._code_readout().probs_each(final_h.float(), ids_list)

    def two_way_rows(self, toks: list[list[int]]) -> list[bool]:
        if not self.two_way:
            return [False] * len(toks)
        P = len(os.path.commonprefix(toks))
        record = P + sum(len(t) - P for t in toks)
        return [record <= self.two_way["max_record"] and len(t) <= self.two_way["max_prompt"] for t in toks]

    @torch.no_grad()
    def run_groups(self, groups: list[tuple[list[list[int]], list[list[int]]]]) -> list[list[list[float]]]:
        """Run [(toks_list, ids_list), ...] -> [[probs per prompt], ...]."""
        out = []
        for toks, ids_list in groups:
            if self.two_way:
                ok = self.two_way_rows(toks)
                if all(ok):
                    _, probs = self.forward_batch(toks, ids_list, two_way=True)
                    out.append(probs)
                    continue
                if any(ok):
                    res = [None] * len(toks)
                    tw_idx = [i for i, f in enumerate(ok) if f]
                    cw_idx = [i for i, f in enumerate(ok) if not f]
                    _, tw_p = self.forward_batch([toks[i] for i in tw_idx], [ids_list[i] for i in tw_idx], two_way=True)
                    for i, p in zip(tw_idx, tw_p):
                        res[i] = p
                    cw_p = self._run_soam_group([toks[i] for i in cw_idx], [ids_list[i] for i in cw_idx])
                    for i, p in zip(cw_idx, cw_p):
                        res[i] = p
                    out.append(res)
                    continue
            if len(toks) > 1:
                out.append(self._run_soam_group(toks, ids_list))
            else:
                _, probs = self.forward_batch(toks, ids_list, two_way=False)
                out.append(probs)
        return out
