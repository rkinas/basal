"""Variable-Depth Looped Transformer (VarLoop) core support (basal-engine 3.0.5).

Supports both target VarLoop architectures using the exact on-disk checkpoint format:
  - Standard HF weights (config.json, model*.safetensors, tokenizer)
  - varloop.json: {n_prelude, n_block2, n_block3, n_coda, gate_rank, default_passes, max_passes, rms_eps, arch,
    default_exit_tau}
  - varloop_gates.safetensors: FP32 cross-loop gate weights ({0..n_core-1}.{q,k,v,mlp}.{reader,proj,keep,gain})
  - Optional recurrent adapters: pass2_lora.safetensors, core_gate_head.safetensors, v6_controller.safetensors

Supported architectures:
  1. Llama (arch="llama", e.g. 60L = 15 + (15 + 15) * T + 15, biased GQA-8)
  2. Gemma 4 dense & MoE (arch="gemma4", e.g. 48L = 12 + (12 + 12) * T + 12 or 30L = 6 + (9 + 9) * T + 6,
     5:1 sliding/full, softcap=30.0)

Key semantics (exact parity with the reference VarLoopModel):
  - Prelude anchor (v1) & block deltas: Pass t >= 2 re-enters Core at v1 (NOT h(B3)), feeding unit-RMS-normalized
    v2_hat = _rms_unit(h(B2) - v1) and v3_hat = _rms_unit(h(B3) - h(B2)) into 4 channels (q, k, v, mlp) BEFORE
    each sublayer's LayerNorm.
  - Independent per-pass KV cache (SOAM-compatible): logical layer index L_pre + pass_idx * L_core + j
    (60/90/120 KV slots with 60 layers; 30/48/66 with 30).
  - Two-way bidirectional attention on full_attention layers (all layers on Llama; global layers on Gemma 4;
    causal sliding_window=1024 on Gemma 4 sliding layers) + final_logit_softcapping=30.0 on Gemma 4.
  - Pre-Coda CoreGateHead and Coda-Lens adaptive early exit (exit_tau): optional Pass-1 exit check skipping Passes 2..T
    with per-item batch compaction for remaining hard items.
"""
from dataclasses import dataclass
import json
import math
import os
import threading
from pathlib import Path

import torch
import torch.nn.functional as F

from . import varloop_kernels as vk
from .readout import CodeReadout


VARLOOP_CONFIG_FILE = "varloop.json"
VARLOOP_GATES_FILE = "varloop_gates.safetensors"
CORE_GATE_HEAD_FILE = "core_gate_head.safetensors"
CORE_GATE_HEAD_CONFIG = "core_gate_head.json"
PASS2_LORA_FILE = "pass2_lora.safetensors"
PASS2_LORA_CONFIG = "pass2_lora.json"


class PackedPass2LoRA:
    """Pass-2+ Core rsLoRA (`pass2_lora.safetensors` + `pass2_lora.json`).
    Strictly OFF on Pass 1 (T=1 bit-exact zero drift); active in BF16 on Passes 2..T even under RowFP8!"""

    _MAP = (
        ("self_attn", "q_proj", "q"),
        ("self_attn", "k_proj", "k"),
        ("self_attn", "v_proj", "v"),
        ("self_attn", "o_proj", "o"),
        ("mlp", "gate_proj", "gate"),
        ("mlp", "up_proj", "up"),
        ("mlp", "down_proj", "down"),
    )

    def __init__(self, meta: dict, sd: dict, device, dtype: torch.dtype, layers=None, cfg_vl=None):
        if not isinstance(meta, dict):
            raise ValueError(f"{PASS2_LORA_CONFIG}: expected a JSON object")
        for req_k in ("rank", "alpha", "core_start", "core_end"):
            if req_k not in meta:
                raise ValueError(f"{PASS2_LORA_CONFIG}: missing required key {req_k!r}")
        self.meta = dict(meta)
        self.rank = int(meta["rank"])
        if self.rank < 1:
            raise ValueError(f"{PASS2_LORA_CONFIG}: rank must be >= 1, got {self.rank}")
        self.alpha = float(meta["alpha"])
        if not math.isfinite(self.alpha):
            raise ValueError(f"{PASS2_LORA_CONFIG}: alpha must be finite, got {self.alpha!r}")
        self.rslora = bool(meta.get("rslora", True))
        self.scale = self.alpha / math.sqrt(float(self.rank)) if self.rslora else (self.alpha / float(self.rank))
        dev = torch.device(device)
        c_start = int(meta["core_start"])
        c_end = int(meta["core_end"])
        if c_start < 0 or c_end <= c_start:
            raise ValueError(f"{PASS2_LORA_CONFIG}: invalid core range {c_start}..{c_end}")
        if cfg_vl is not None:
            core_lo, core_hi = cfg_vl.n_prelude, cfg_vl.n_prelude + cfg_vl.n_core
            if c_start < core_lo or c_end > core_hi:
                raise ValueError(f"{PASS2_LORA_CONFIG}: core_start..core_end ({c_start}..{c_end}) outside model "
                                 f"Core range {core_lo}..{core_hi}")
        if layers is not None and c_end > len(layers):
            raise ValueError(f"{PASS2_LORA_CONFIG}: core_end {c_end} exceeds model layer count {len(layers)}")
        self.layers: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        used = set()
        for phys_idx in range(c_start, c_end):
            d_layer: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for sub_name, proj_name, short in self._MAP:
                ka = f"core.{phys_idx}.{sub_name}.{proj_name}.lora_A"
                kb = f"core.{phys_idx}.{sub_name}.{proj_name}.lora_B"
                if (ka in sd) != (kb in sd):
                    raise ValueError(f"{PASS2_LORA_FILE}: {ka if ka in sd else kb} has no "
                                     f"{'lora_B' if ka in sd else 'lora_A'}; re-export the pass-2 LoRA")
                if ka in sd and kb in sd:
                    la = sd[ka]
                    lb = sd[kb]
                    if la.ndim != 2 or lb.ndim != 2 or la.shape[0] != self.rank or lb.shape[1] != self.rank:
                        raise ValueError(f"{PASS2_LORA_FILE}: {ka}/{kb} shapes {tuple(la.shape)}, {tuple(lb.shape)} "
                                         f"do not match rank {self.rank}")
                    if layers is not None:
                        sub = getattr(layers[phys_idx], sub_name, None)
                        proj = getattr(sub, proj_name, None)
                        if proj is None:
                            raise ValueError(f"{PASS2_LORA_FILE}: layer {phys_idx}.{sub_name}.{proj_name} is None")
                        if hasattr(proj, "in_features") and int(la.shape[1]) != int(proj.in_features):
                            raise ValueError(f"{PASS2_LORA_FILE}: {ka} in_features {la.shape[1]} != {proj.in_features}")
                        if hasattr(proj, "out_features") and int(lb.shape[0]) != int(proj.out_features):
                            raise ValueError(f"{PASS2_LORA_FILE}: {kb} out_features {lb.shape[0]} != {proj.out_features}")
                    d_layer[short] = (
                        la.to(device=dev, dtype=dtype).contiguous(),
                        lb.to(device=dev, dtype=dtype).contiguous(),
                    )
                    used.update((ka, kb))
            if d_layer:
                self.layers[phys_idx] = d_layer
        # (a LoRA tensor no Core projection reads would be dropped: a file for another model or layer range)
        left = sorted(k for k in sd if k.endswith((".lora_A", ".lora_B")) and k not in used)
        if left or not self.layers:
            what = f"{len(left)} LoRA tensors match no Core projection ({', '.join(left[:3])}" + (
                ", ...)" if len(left) > 3 else ")") if left else "no LoRA tensor matches a Core projection"
            raise ValueError(f"{PASS2_LORA_FILE}: {what} of layers {c_start}..{c_end - 1}; the pass-2 LoRA does not "
                             f"fit this model: re-export it, or remove {PASS2_LORA_FILE} and {PASS2_LORA_CONFIG}")

    @classmethod
    def from_dir(cls, model_dir, device, dtype: torch.dtype, layers=None, cfg_vl=None) -> "PackedPass2LoRA | None":
        if model_dir is None:
            return None
        p_st = Path(model_dir) / PASS2_LORA_FILE
        p_cf = Path(model_dir) / PASS2_LORA_CONFIG
        if p_st.exists() != p_cf.exists():
            have, miss = (p_st, p_cf) if p_st.exists() else (p_cf, p_st)
            raise ValueError(f"{model_dir}: {have.name} without {miss.name}: the pass-2 LoRA needs both files; add "
                             f"{miss.name}, or remove {have.name}")
        if not p_st.exists():
            return None
        from safetensors.torch import load_file
        meta = json.loads(p_cf.read_text(encoding="utf-8"))
        sd = load_file(str(p_st), device="cpu")
        return cls(meta, sd, device, dtype, layers=layers, cfg_vl=cfg_vl)

    def has_layer(self, phys_idx: int) -> bool:
        return phys_idx in self.layers

    def apply(self, phys_idx: int, short: str, x: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        d_layer = self.layers.get(phys_idx)
        if not d_layer or short not in d_layer:
            return base_out
        a, b = d_layer[short]
        xd = x if x.dtype == a.dtype else x.to(a.dtype)
        delta = F.linear(F.linear(xd, a), b) * self.scale
        return base_out + (delta if delta.dtype == base_out.dtype else delta.to(base_out.dtype))

    def apply_gu(self, phys_idx: int, x: torch.Tensor, gu_out: torch.Tensor) -> torch.Tensor:
        d_layer = self.layers.get(phys_idx)
        if not d_layer or ("gate" not in d_layer and "up" not in d_layer):
            return gu_out
        if "gate" not in d_layer or "up" not in d_layer:  # one of the two: [gate | up] halves, as apply reads them
            half = gu_out.shape[-1] // 2
            g_out = self.apply(phys_idx, "gate", x, gu_out[..., :half])
            u_out = self.apply(phys_idx, "up", x, gu_out[..., half:])
            return torch.cat([g_out, u_out], dim=-1)
        ga, gb = d_layer["gate"]
        ua, ub = d_layer["up"]
        xd = x if x.dtype == ga.dtype else x.to(ga.dtype)
        dg = F.linear(F.linear(xd, ga), gb) * self.scale
        du = F.linear(F.linear(xd, ua), ub) * self.scale
        dgu = torch.cat([dg, du], dim=-1)
        return gu_out + (dgu if dgu.dtype == gu_out.dtype else dgu.to(gu_out.dtype))


def _shape_error(path, key, got, want) -> ValueError:
    return ValueError(f"{path}: {key} has shape {tuple(got)}, expected {want}; the file does not match this model "
                      "(replace it with the one trained for this checkpoint)")


def _check_core_gate(path, sd: dict, hidden_size: int | None) -> None:
    """The core gate head's tensors, checked when it loads: a file for another model failed at the first request that
    reached pass 2, so with early exit only the hard items of a request failed."""
    for key in ("norm.weight", "fc1.weight", "fc2.weight", "fc2.bias"):
        if key not in sd:
            raise ValueError(f"{path}: no {key}; the core gate head needs norm.weight, fc1.weight, fc2.weight and "
                             "fc2.bias")
    D = int(hidden_size) if hidden_size is not None else int(sd["norm.weight"].shape[-1])
    R = int(sd["fc1.weight"].shape[0])
    for key, want in (("norm.weight", (D,)), ("fc1.weight", (R, D)), ("fc2.weight", (1, R)), ("fc2.bias", (1,))):
        if tuple(sd[key].shape) != want:
            raise _shape_error(path, key, sd[key].shape, want)
    b1 = sd.get("fc1.bias")
    if b1 is not None and bool((b1 != 0).any()):
        # (the probe has no first-layer bias: it would be left out)
        raise ValueError(f"{path}: fc1.bias is not zero, and the core gate head adds no bias to its first layer; "
                         "remove it, or retrain the head without it")


class CoreGateProbe:
    """Zero-waste pre-Coda early-exit probe (`core_gate_head.safetensors` + `core_gate_head.json`).

    Reads the post-Core-Pass-1 decision-token hidden state `h_core [..., D]` BEFORE the Coda layers run
    and predicts `P(Pass 1 correct)` in FP32 (~0.05 ms), allowing hard items to skip Coda Pass 1
    completely (0% Coda Tax; every item executes Coda strictly once).
    """

    def __init__(self, norm_w: torch.Tensor, fc1_w: torch.Tensor, fc2_w: torch.Tensor,
                 fc2_b: torch.Tensor, eps: float = 1e-6, meta: dict | None = None):
        self.norm_w = norm_w.float().contiguous()
        self.fc1_w = fc1_w.float().contiguous()
        self.fc2_w = fc2_w.float().contiguous()
        self.fc2_b = fc2_b.float().contiguous()
        self.eps = float(eps)
        self.meta = dict(meta or {})

    @classmethod
    def from_dir(cls, model_dir, device, hidden_size: int | None = None,
                 has_adapter: bool = False) -> "CoreGateProbe | None":
        """The probe of model_dir, or None without one. Under --adapter (`has_adapter`) it is not read, with one line
        on stderr: it was fitted on the base model's hidden states, as the evidence head (not read under --adapter)
        and the exit heads (--mode exit refuses --adapter). The early exit it drives is then off, and with it the
        default exit of a V6/V7 checkpoint and the gate-scaled LoopCD step."""
        if model_dir is None:
            return None
        p = Path(model_dir) / CORE_GATE_HEAD_FILE
        if not p.exists():
            return None
        if has_adapter:
            import sys
            print(f"basal: --adapter: {CORE_GATE_HEAD_FILE} is not read (it was fitted on the base model's hidden "
                  "states): no early exit after pass 1 by the core gate, every question takes every pass unless "
                  "--varloop-exit-tau is set", file=sys.stderr, flush=True)
            return None
        from safetensors.torch import load_file
        meta = {}
        cfg_p = Path(model_dir) / CORE_GATE_HEAD_CONFIG
        if cfg_p.exists():
            meta = json.loads(cfg_p.read_text(encoding="utf-8"))
        sd = load_file(str(p), device="cpu")
        _check_core_gate(p, sd, hidden_size)
        dev = torch.device(device)
        return cls(
            norm_w=sd["norm.weight"].to(dev),
            fc1_w=sd["fc1.weight"].to(dev),
            fc2_w=sd["fc2.weight"].to(dev),
            fc2_b=sd["fc2.bias"].to(dev),
            eps=float(meta.get("eps", 1e-6)),
            meta=meta,
        )

    def prob(self, h_dec: torch.Tensor) -> torch.Tensor:
        """Return P(Pass 1 correct) in [0, 1] (FP32) for decision-token hidden states [..., D]."""
        xf = h_dec.float()
        xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_w
        z = F.silu(F.linear(xn, self.fc1_w))
        logits = F.linear(z, self.fc2_w, self.fc2_b).squeeze(-1)
        return torch.sigmoid(logits)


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
    default_exit_tau: float | None = None
    default_exit_tau_off: bool = False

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
        """varloop.json -> config: the layer counts whole numbers (a Core block and the Coda at least one layer each,
        the readout runs in the last Coda layer), 1 <= default_passes <= max_passes, rms_eps finite and > 0; other keys
        are kept as metadata."""
        def whole(k, default=None, lo=0):
            if k not in d and default is None:
                raise ValueError(f"{VARLOOP_CONFIG_FILE}: {k} is missing; the checkpoint's varloop.json is incomplete")
            v = d.get(k, default)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"{VARLOOP_CONFIG_FILE}: {k} must be a whole number >= {lo}, got {v!r}")
            return v
        fields = {
            "n_prelude": whole("n_prelude"),
            "n_block2": whole("n_block2", lo=1),
            "n_block3": whole("n_block3", lo=1),
            "n_coda": whole("n_coda", lo=1),
            "gate_rank": whole("gate_rank", 64, lo=1),
            "default_passes": whole("default_passes", 3, lo=1),
            "max_passes": whole("max_passes", 5, lo=1),
            "rms_eps": d.get("rms_eps", 1e-6),
            "arch": str(d.get("arch", "llama")),
            "base": str(d.get("base", "")),
        }
        if fields["default_passes"] > fields["max_passes"]:
            raise ValueError(f"{VARLOOP_CONFIG_FILE}: default_passes {fields['default_passes']} is above max_passes "
                             f"{fields['max_passes']}")
        eps = fields["rms_eps"]
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not (math.isfinite(eps) and eps > 0):
            raise ValueError(f"{VARLOOP_CONFIG_FILE}: rms_eps must be a finite number > 0, got {eps!r}")
        fields["rms_eps"] = float(eps)
        raw_tau = d.get("default_exit_tau")
        tau_off = isinstance(raw_tau, str) and raw_tau.strip().lower() == "off"
        fields["default_exit_tau_off"] = tau_off
        if raw_tau is None or tau_off:
            fields["default_exit_tau"] = None
        elif (isinstance(raw_tau, bool) or not isinstance(raw_tau, (int, float))
              or not (math.isfinite(raw_tau) and 0.0 <= raw_tau <= 1.0)):
            raise ValueError(f"{VARLOOP_CONFIG_FILE}: default_exit_tau must be in [0, 1], 'off', or null, got {raw_tau!r}")
        else:
            fields["default_exit_tau"] = float(raw_tau)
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


def _check_core_gates(sd: dict, n_core: int, hidden_size: int) -> None:
    """The cross-loop gates' tensors (varloop_gates.safetensors), checked when they load: a file for another model, or
    for more Core layers, failed only from pass 2 on (with early exit, on the hard items of a request), or was partly
    left out."""
    path, D = VARLOOP_GATES_FILE, int(hidden_size)
    layers = {int(k.split(".", 1)[0]) for k in sd if k.split(".", 1)[0].isdigit()}
    extra = sorted(j for j in layers if j >= n_core)
    if extra:
        raise ValueError(f"{path}: gates for Core layer {extra[0]}, and varloop.json has {n_core} Core layers "
                         f"(n_block2 + n_block3); the file does not match this model")
    for j in range(n_core):
        for ch in ("q", "k", "v", "mlp"):
            pref = f"{j}.{ch}"
            for name in ("reader", "proj.weight", "keep.weight", "gain.weight"):
                if f"{pref}.{name}" not in sd:
                    raise ValueError(f"{path}: no {pref}.{name}; the file does not match this model "
                                     f"({n_core} Core layers)")
            R = int(sd[f"{pref}.proj.weight"].shape[0])
            for name, want in (("reader", (D,)), ("proj.weight", (R, 2 * D)), ("keep.weight", (D, R)),
                               ("gain.weight", (D, R))):
                t = sd[f"{pref}.{name}"]
                if tuple(t.shape) != want:
                    raise _shape_error(path, f"{pref}.{name}", t.shape, want)
    pe = sd.get("pass_embed")
    if pe is not None and (pe.dim() != 2 or int(pe.shape[1]) != D or int(pe.shape[0]) < 1):
        raise _shape_error(path, "pass_embed", pe.shape, f"(passes, {D})")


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

        _check_core_gates(state_dict, cfg.n_core, hidden_size)
        readers = []
        self.layers = []
        for j in range(cfg.n_core):
            r_qkv_max = max(int(state_dict[f"{j}.{ch}.proj.weight"].shape[0]) for ch in ("q", "k", "v"))
            w_px_qkv, w_pm_qkv_t, w_kg_qkv_t = [], [], []
            for ch in ("q", "k", "v"):
                pref = f"{j}.{ch}"
                readers.append(state_dict[f"{pref}.reader"].to(device=self.device, dtype=torch.float32))
                wp = state_dict[f"{pref}.proj.weight"].to(device=self.device, dtype=dtype)  # [R_c, 2*D]
                wk = state_dict[f"{pref}.keep.weight"].to(device=self.device, dtype=dtype)  # [D, R_c]
                wg = state_dict[f"{pref}.gain.weight"].to(device=self.device, dtype=dtype)  # [D, R_c]
                rc = int(wp.shape[0])
                if rc < r_qkv_max:
                    pad_r = r_qkv_max - rc
                    wp = F.pad(wp, (0, 0, 0, pad_r))
                    wk = F.pad(wk, (0, pad_r, 0, 0))
                    wg = F.pad(wg, (0, pad_r, 0, 0))
                w_px_qkv.append(wp[:, :hidden_size])
                w_pm_qkv_t.append(wp[:, hidden_size:].t().contiguous())                     # [D, r_qkv_max]
                w_kg_qkv_t.append(torch.cat([wk, wg], dim=0).t().contiguous())              # [r_qkv_max, 2*D]

            pref = f"{j}.mlp"
            readers.append(state_dict[f"{pref}.reader"].to(device=self.device, dtype=torch.float32))
            wp_m = state_dict[f"{pref}.proj.weight"].to(device=self.device, dtype=dtype).contiguous()
            wk_m = state_dict[f"{pref}.keep.weight"].to(device=self.device, dtype=dtype)
            wg_m = state_dict[f"{pref}.gain.weight"].to(device=self.device, dtype=dtype)
            w_kg_m = torch.cat([wk_m, wg_m], dim=0).contiguous()                            # [2*D, R_m]

            self.layers.append({
                "r_qkv": r_qkv_max,
                "w_px_qkv": torch.cat(w_px_qkv, dim=0).contiguous(),                        # [3*r_qkv_max, D]
                "w_pm_qkv_t": torch.stack(w_pm_qkv_t, dim=0).contiguous(),                  # [3, D, r_qkv_max]
                "w_kg_qkv_t": torch.stack(w_kg_qkv_t, dim=0).contiguous(),                  # [3, r_qkv_max, 2*D]
                "w_p_mlp": wp_m,                                                            # [R_m, 2*D]
                "w_kg_mlp": w_kg_m,                                                         # [2*D, R_m]
            })

        # [n_core * 4, D] in fp32 for 1-GEMM-per-pass reader scoring
        self.U_all = torch.stack(readers, dim=0).contiguous()
        # Optional zero-init per-pass embedding e_pass[t] (passes t >= 2; pass 0 is strictly v1)
        pe = state_dict.get("pass_embed")
        self.pass_embed = (
            pe.to(device=self.device, dtype=dtype).contiguous() if pe is not None else None
        )

    def pass_anchor(self, v1: torch.Tensor, pass_idx: int) -> torch.Tensor:
        """Return pass-conditioned anchor state for Core pass `pass_idx` (bit-exact `v1` on pass 0 or when absent)."""
        if pass_idx > 0 and self.pass_embed is not None:
            idx = min(int(pass_idx), self.pass_embed.shape[0] - 1)
            return v1 + self.pass_embed[idx].to(dtype=v1.dtype)
        return v1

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
        zx = F.linear(xh, G["w_px_qkv"]).view(M, 3, G["r_qkv"]).transpose(0, 1)  # [3, M, R]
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


def parse_bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable strictly at start-up (accepts 1/0/true/false/yes/no/on/off)."""
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}: invalid boolean {raw!r} (expected 1/0/true/false/yes/no/on/off)")


def parse_float_env(name: str, default: float, *, lo: float | None = None, hi: float | None = None) -> float:
    """Parse a finite float environment variable strictly at start-up."""
    raw = os.environ.get(name)
    if raw is None:
        return float(default)
    try:
        v = float(raw.strip())
    except ValueError:
        raise ValueError(f"{name}: invalid float {raw!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name}: must be finite, got {raw!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{name}: must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise ValueError(f"{name}: must be <= {hi}, got {v}")
    return v


def parse_int_env(name: str, default: int, *, lo: int | None = None) -> int:
    """Parse an integer environment variable strictly at start-up."""
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        v = int(raw.strip())
    except ValueError:
        raise ValueError(f"{name}: invalid integer {raw!r}") from None
    if lo is not None and v < lo:
        raise ValueError(f"{name}: must be >= {lo}, got {v}")
    return v


def needs_deep(p, tau: float) -> torch.Tensor:
    """The rows to run past pass 1 [B] bool: p (the gate's P(pass 1 correct), or pass 1's top code probability) below
    tau, compared in float32 in every engine; a NaN (no decision) runs every pass."""
    return ~(torch.as_tensor(p, dtype=torch.float32) >= tau)


_EXITS = threading.Lock()


def _count_exits(totals, exited, deep):
    """exit_totals += one call's exits, under one lock (as varloop_graph._count_exits for the graphs): two threads
    running the eager forward of one model, a library caller's, lost counts with `totals[k] += n`."""
    with _EXITS:
        totals["exited"] += exited
        totals["deep"] += deep
        totals["calls"] += 1


def parse_cd_env() -> dict:
    """Parse and validate VARLOOP_CD_* env vars once at start-up."""
    raw_ref = os.environ.get("VARLOOP_CD_REF", "first").strip().lower()
    if raw_ref not in ("first", "prev"):
        raise ValueError(f"VARLOOP_CD_REF: expected 'first' or 'prev', got {raw_ref!r}")
    return {
        "cd_ref": raw_ref,
        "outlier_thresh": parse_float_env("VARLOOP_CD_OUTLIER_THRESH", 0.0, lo=0.0),
        "rms_match": parse_bool_env("VARLOOP_CD_RMS_MATCH", False),
    }


def apply_loopcd_hidden(h_deep: torch.Tensor, h_pass1: torch.Tensor, omega: float,
                        p_gate: torch.Tensor | None = None,
                        h_prev: torch.Tensor | None = None,
                        *, cd_ref: str | None = None,
                        outlier_thresh: float | None = None,
                        rms_match: bool | None = None) -> torch.Tensor:
    """Zero-Coda-Tax LoopCD-Hidden pre-Coda extrapolation (Liu et al., arXiv:2610.02185 Eq. 2).
    Supports VARLOOP_CD_REF=prev (uses h_prev = h_{T-1} when T>=3) and VARLOOP_CD_RMS_MATCH=1 (FP32 RMS match)."""
    if not omega or omega <= 0.0:
        return h_deep
    if cd_ref is None or outlier_thresh is None or rms_match is None:
        env_cd = parse_cd_env()
        cd_ref = env_cd["cd_ref"] if cd_ref is None else cd_ref
        outlier_thresh = env_cd["outlier_thresh"] if outlier_thresh is None else float(outlier_thresh)
        rms_match = env_cd["rms_match"] if rms_match is None else bool(rms_match)
    ref = h_prev if (h_prev is not None and cd_ref == "prev") else h_pass1
    if p_gate is not None:
        w = (float(omega) * (1.0 - p_gate.float())).to(h_deep.dtype)
        while w.ndim < h_deep.ndim:
            w = w.unsqueeze(-1)
        out = h_deep + w * (h_deep - ref)
    else:
        out = h_deep + float(omega) * (h_deep - ref)
    if outlier_thresh > 0.0:
        hd_f = h_deep.float()
        rf_f = ref.float()
        rms_h = hd_f.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        keep = hd_f.abs() <= (outlier_thresh * rms_h)
        delta_m = torch.where(keep, hd_f - rf_f, torch.zeros_like(hd_f))
        if p_gate is not None:
            wf = float(omega) * (1.0 - p_gate.float())
            while wf.ndim < hd_f.ndim:
                wf = wf.unsqueeze(-1)
            cand = hd_f + wf * delta_m
        else:
            cand = hd_f + float(omega) * delta_m
        if rms_match:
            km = keep.float()
            cnt = km.sum(dim=-1, keepdim=True).clamp_min(1.0)
            r_src = ((cand * km).pow(2).sum(dim=-1, keepdim=True) / cnt).add(1e-6).sqrt()
            r_ref = ((hd_f * km).pow(2).sum(dim=-1, keepdim=True) / cnt).add(1e-6).sqrt()
            cand = torch.where(keep, cand * (r_ref / r_src), hd_f)
        return cand.to(h_deep.dtype)
    if rms_match:
        rt = h_deep.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        ro = out.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        out = (out.float() * (rt / ro)).to(h_deep.dtype)
    return out


def refuse_sliding_bidir(model_dir, types: list[str], bidir_layer: list[bool]) -> None:
    """Refuses a sliding-window layer listed in basal.json "bidir_layers": the looped forwards read such a layer
    three ways (both ways over the whole prompt with dense masks, one way within its window with the mask-free kernels
    and the working set)."""
    slid = [i for i, (t, b) in enumerate(zip(types, bidir_layer)) if b and t == "sliding_attention"]
    if slid:
        raise ValueError(f"{model_dir}: basal.json \"bidir_layers\" lists layer {slid[0]}, a sliding-window layer, "
                         "which the looped forwards do not read both ways; list full-attention layers only")


class VarLoopForward:
    """Reference + SOAM + Two-Way + Coda-Lens VarLoop execution engine for EagerBackend (CPU / MPS / CUDA).

    Handles both Llama and Gemma 4 (dense and MoE) models with:
    - Exact Prelude anchor (v1) & block deltas (v2_hat, v3_hat)
    - Independent per-pass KV cache (logical index L_pre + pass_idx * L_core + j)
    - SOAM shared-prefix execution (with lazy Passes 2..T prefix KV under Coda-Lens early exit!)
    - Two-way bidirectional attention (full layers on Llama; full_attention layers 5,11,17,23,29 on Gemma 4)
    - Last-layer Coda readout slicing (layer N-1 runs Q/Attn/O/MLP/MoE/norm at answer rows ONLY)
    - Coda-Lens early exit (`exit_tau`) with batch compaction on hard items
    """

    # memory bounds of the whole-row forwards, as EagerBackend's (the attention scores are B x heads x L x L): prompts
    # longer than CHUNK run alone, shorter ones in batches of up to MAX_BATCH_TOKENS padded tokens (_whole_rows)
    CHUNK = 2048
    MAX_BATCH_TOKENS = 16384

    def __init__(self, model, model_dir, num_passes: int | None = None, exit_tau: float | str | None = None,
                 two_way: dict | None = None, prefix: dict | None = None, bidir_layers: list[int] | None = None,
                 contrast_omega: float | None = None, auto_mode: str = "auto", has_adapter: bool = False):
        from . import v6v7_ext as v67
        if v67.has_v6v7_controller(model_dir):
            raise ValueError(
                f"{model_dir}: V6/V7 VarLoop controllers ({v67.V6_CTRL_FILE} / {v67.V7_CTRL_FILE}) "
                "require the Gemma 4 CUDA graph backend (--mode fast or --mode fp8); eager mode does not apply them"
            )
        self.model = model
        self.lm = text_model(model)
        self.tcfg = text_config(model)
        from .engine import noncausal_reason_cfg
        why_nc = noncausal_reason_cfg(model.config) or noncausal_reason_cfg(self.tcfg)
        if why_nc is not None:
            raise ValueError(f"VarLoopForward supports causal text attention only ({why_nc} is unsupported)")
        self.cfg = load_varloop_config(model_dir)
        self.is_gemma4 = is_gemma4_varloop(model)
        self.layers = list(self.lm.layers[: self.tcfg.num_hidden_layers])
        if self.cfg.n_total != len(self.layers):
            raise ValueError(f"varloop.json sums to {self.cfg.n_total} layers, model has {len(self.layers)}")
        if self.is_gemma4:
            if getattr(self.tcfg, "num_kv_shared_layers", 0):
                raise ValueError("VarLoop does not support Gemma 4 cross-layer KV sharing (num_kv_shared_layers > 0)")
            if getattr(self.tcfg, "hidden_size_per_layer_input", 0):
                raise ValueError("VarLoop does not support Gemma 4 per-layer embeddings")
        self._gemma4_tanh_gelu = (
            not self.is_gemma4
            or getattr(self.tcfg, "hidden_activation", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
        )

        self.num_passes = self.cfg.default_passes if num_passes is None else int(num_passes)
        if not 1 <= self.num_passes <= self.cfg.max_passes:
            raise ValueError(f"varloop_passes {self.num_passes} out of range 1..{self.cfg.max_passes}")
        self.auto_mode = "off" if str(auto_mode).lower() == "off" else "auto"
        exit_tau_off = isinstance(exit_tau, str) and exit_tau.strip().lower() == "off"
        if exit_tau is None or exit_tau_off:
            self.exit_tau = None
        elif isinstance(exit_tau, bool):
            raise ValueError(f"varloop_exit_tau must be in [0, 1] or 'off', got {exit_tau!r}")
        else:
            self.exit_tau = float(exit_tau)
            if not (math.isfinite(self.exit_tau) and 0.0 <= self.exit_tau <= 1.0):
                raise ValueError(f"varloop_exit_tau must be in [0, 1] or 'off', got {exit_tau!r}")
        self.contrast_omega = 0.0 if contrast_omega is None else float(contrast_omega)
        if not math.isfinite(self.contrast_omega) or self.contrast_omega < 0.0:
            raise ValueError(f"varloop_contrast_omega must be finite and >= 0, got {contrast_omega!r}")
        self._cd_kw = parse_cd_env()
        if self._cd_kw["cd_ref"] == "prev":
            raise ValueError("VARLOOP_CD_REF=prev is applied by the Gemma 4 looped graph forward only (--mode fast); the "
                             "eager looped forward contrasts with pass 1: unset VARLOOP_CD_REF (or set it to first)")
        if prefix:
            raise ValueError(f"{model_dir}: the eager looped forward does not read a state prefix both ways (basal.json "
                             "\"prefix_bidir\"); serve the model with --mode fast on a CUDA GPU")
        self.two_way = dict(two_way) if two_way else None
        self.types = (list(self.tcfg.layer_types[: len(self.layers)]) if self.is_gemma4
                      else ["full_attention"] * len(self.layers))
        lc = self.cfg
        # (shared prefixes keep Coda pass 1's keys in the logical slots that follow Core pass 1: Core pass 2's, and,
        # for a Coda longer than the Core, those of later passes or of the last Coda, by the request's pass count;
        # _trim_sliding cuts a slot by one attention type)
        odd = None
        for t_ in range(2, lc.max_passes + 1):
            for i in range(lc.n_coda):
                s_ = lc.n_core + i
                owner = (lc.n_prelude + s_ % lc.n_core if s_ < t_ * lc.n_core
                         else lc.n_prelude + lc.n_core + s_ - t_ * lc.n_core)
                if odd is None and self.types[owner] != self.types[lc.n_prelude + lc.n_core + i]:
                    odd = (lc.n_prelude + lc.n_core + i, owner)
        if odd is not None:
            kind = "Core" if odd[1] < lc.n_prelude + lc.n_core else "Coda"
            raise ValueError(f"{model_dir}: Coda layer {odd[0]} and {kind} layer {odd[1]} differ in attention type "
                             "(sliding / full), which the eager looped forward does not serve; serve the model with the "
                             "CUDA graph engine (--mode fast)")
        self.window = getattr(self.tcfg, "sliding_window", None) if self.is_gemma4 else None
        if bidir_layers is not None:
            bset = set(bidir_layers)
            self.bidir_layer = [i in bset for i in range(len(self.layers))]
            refuse_sliding_bidir(model_dir, self.types, self.bidir_layer)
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
        self.core_gate = CoreGateProbe.from_dir(model_dir, self.dev, hidden_size=self.tcfg.hidden_size,
                                                has_adapter=has_adapter)  # (not read under --adapter)
        self.pass2_lora = PackedPass2LoRA.from_dir(model_dir, self.dev, self.dtype, layers=self.layers, cfg_vl=self.cfg)
        if (self.exit_tau is None and not exit_tau_off and self.auto_mode != "off"
                and not has_adapter and self.num_passes > 1 and self.cfg.default_exit_tau is not None):
            self.exit_tau = self.cfg.default_exit_tau
        self.head = model.get_output_embeddings()
        self._wrows = {}
        self._sliding_by_passes = {}  # pass count -> _sliding_lids
        self.last_exit_stats = None  # updated on each exit-enabled call
        self.exit_totals = {
            "exited": 0, "deep": 0, "calls": 0,
            "mode": "core_gate" if self.core_gate is not None else "coda_lens",
        }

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
        # (the two-way mask, built once for every layer _run_layer reads both ways: not gated on the flag of the layer
        # that builds it)
        if two_way and not sliding:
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

    def _moe_forward(self, layer, x_in: torch.Tensor, top_k_index: torch.Tensor,
                     top_k_weights: torch.Tensor) -> torch.Tensor:
        if self._gemma4_tanh_gelu:
            return vk.grouped_moe_forward(
                x_in, top_k_index, top_k_weights,
                layer.experts.gate_up_proj, layer.experts.down_proj)
        act_fn = layer.experts.act_fn
        M = x_in.shape[0]
        if M == 0:
            return torch.zeros_like(x_in)
        out = torch.zeros_like(x_in)
        K = top_k_index.shape[1]
        flat_e = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1)
        tok_ids = torch.arange(M, device=x_in.device).repeat_interleave(K)
        for e in torch.unique(flat_e):
            ei = int(e.item())
            sel = flat_e == e
            t_idx = tok_ids[sel]
            w_sel = flat_w[sel]
            gu = F.linear(x_in.index_select(0, t_idx), layer.experts.gate_up_proj[ei])
            g, u = gu.chunk(2, dim=-1)
            mid = act_fn(g) * u
            ye = F.linear(mid, layer.experts.down_proj[ei]) * w_sel[:, None]
            out.index_copy_(0, t_idx, out.index_select(0, t_idx) + ye.to(out.dtype))
        return out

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

            p2 = self.pass2_lora if (gated and self.pass2_lora is not None and self.pass2_lora.has_layer(phys_idx)) else None
            k_lin = attn.k_proj(h_k)
            if p2 is not None:
                k_lin = p2.apply(phys_idx, "k", h_k, k_lin)
            raw_k = k_lin.view(B, S, -1, attn.head_dim)
            if attn.v_proj is not None:
                v_lin = attn.v_proj(h_v)
                if p2 is not None:
                    v_lin = p2.apply(phys_idx, "v", h_v, v_lin)
                raw_v = v_lin.view(B, S, -1, attn.head_dim)
            else:
                raw_v = raw_k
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

            q_lin = attn.q_proj(h_q)
            if p2 is not None:
                q_lin = p2.apply(phys_idx, "q", h_q, q_lin)
            q = _apply_rotary_gemma(attn.q_norm(q_lin.view(B, Sq, -1, attn.head_dim)), cos, sin)
            o = self._sdpa(q, k, v, m, attn.scaling)
            o_in = o.transpose(1, 2).reshape(B, Sq, -1)
            o = attn.o_proj(o_in)
            if p2 is not None:
                o = p2.apply(phys_idx, "o", o_in, o)
            h = h + layer.post_attention_layernorm(o)

            residual = h
            has_moe = bool(getattr(layer, "enable_moe_block", False))
            if gated:
                x_ff, h_ff1, h_ff2 = self.gates.apply_gemma_ff(
                    h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j,
                    layer.pre_feedforward_layernorm.weight,
                    layer.pre_feedforward_layernorm_2.weight if has_moe else None,
                    layer.pre_feedforward_layernorm.eps)
                if p2 is not None:
                    g_lin = p2.apply(phys_idx, "gate", h_ff1, layer.mlp.gate_proj(h_ff1))
                    u_lin = p2.apply(phys_idx, "up", h_ff1, layer.mlp.up_proj(h_ff1))
                    act = layer.mlp.act_fn(g_lin) * u_lin
                    ff_out = p2.apply(phys_idx, "down", act, layer.mlp.down_proj(act))
                else:
                    ff_out = layer.mlp(h_ff1)
                if has_moe:
                    h1 = layer.post_feedforward_layernorm_1(ff_out)
                    _, top_k_weights, top_k_index = layer.router(x_ff.reshape(-1, D))
                    h2 = self._moe_forward(layer, h_ff2.reshape(-1, D), top_k_index, top_k_weights)
                    ff_out = h1 + layer.post_feedforward_layernorm_2(h2.reshape_as(x_ff))
            else:
                ff_out = layer.mlp(layer.pre_feedforward_layernorm(h))
                if has_moe:
                    h1 = layer.post_feedforward_layernorm_1(ff_out)
                    x_flat = h.reshape(-1, D)
                    _, top_k_weights, top_k_index = layer.router(x_flat)
                    h2 = self._moe_forward(layer, layer.pre_feedforward_layernorm_2(x_flat), top_k_index, top_k_weights)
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

        p2 = self.pass2_lora if (gated and self.pass2_lora is not None and self.pass2_lora.has_layer(phys_idx)) else None
        k_lin = attn.k_proj(h_k)
        v_lin = attn.v_proj(h_v)
        if p2 is not None:
            k_lin = p2.apply(phys_idx, "k", h_k, k_lin)
            v_lin = p2.apply(phys_idx, "v", h_v, v_lin)
        k = k_lin.view(B, S, -1, attn.head_dim).transpose(1, 2)
        v = v_lin.view(B, S, -1, attn.head_dim).transpose(1, 2)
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

        q_lin = attn.q_proj(h_q)
        if p2 is not None:
            q_lin = p2.apply(phys_idx, "q", h_q, q_lin)
        q = q_lin.view(B, Sq, -1, attn.head_dim).transpose(1, 2)
        q, _ = _apply_rotary_llama(q, q[:, :1], cos, sin)
        o = self._sdpa(q, k, v, m, attn.scaling)
        o_in = o.transpose(1, 2).reshape(B, Sq, -1)
        o = attn.o_proj(o_in)
        if p2 is not None:
            o = p2.apply(phys_idx, "o", o_in, o)
        h = h + o

        residual = h
        if gated:
            h_mlp = self.gates.apply_mlp_rmsnorm(
                h, v2_hat, v3_hat, beta_layer[:, 3, :], core_j,
                layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon,
                gemma_norm=False)
        else:
            h_mlp = layer.post_attention_layernorm(h)
        if p2 is not None:
            g_lin = p2.apply(phys_idx, "gate", h_mlp, layer.mlp.gate_proj(h_mlp))
            u_lin = p2.apply(phys_idx, "up", h_mlp, layer.mlp.up_proj(h_mlp))
            act = layer.mlp.act_fn(g_lin) * u_lin
            mlp_out = p2.apply(phys_idx, "down", act, layer.mlp.down_proj(act))
            return residual + mlp_out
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
        h = self.gates.pass_anchor(v1, pass_idx)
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
                      exit_tau: float | None = None,
                      contrast_omega: float | None = None) -> tuple[torch.Tensor, list[list[float]] | None]:
        """Run a batch of right-padded whole sequences -> (final_hidden [B, D], probs or None).
        When exit_tau is set (and ids_list given, num_passes > 1), executes Coda-Lens Pass-1 check with batch
        compaction for hard items only!"""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if exit_tau is None else exit_tau
        omega = self.contrast_omega if contrast_omega is None else float(contrast_omega)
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
        h_core_1 = h_core

        if tau is not None and T > 1 and self.core_gate is not None:
            # Zero-Waste Pre-Coda CoreGateHead early exit: decide BEFORE Coda, run Coda strictly ONCE!
            h_dec = h_core[torch.arange(B, device=self.dev), read]
            p_gate = self.core_gate.prob(h_dec)
            need_deep = needs_deep(p_gate, tau).nonzero().flatten().tolist()
            n_deep = len(need_deep)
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
                    prev_v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg.rms_eps)
                    prev_v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg.rms_eps)
                    h_core, h_b2 = self._run_core_pass(
                        v1, prev_v2_hat, prev_v3_hat, pass_idx, rope_ctx, masks, None, None, None)
                h_final_core = apply_loopcd_hidden(h_core, h_core_1, omega, p_gate=p_gate, **self._cd_kw)
                coda_passes = T
            else:
                idx = torch.tensor(need_deep, dtype=torch.long, device=self.dev)
                sub_v1 = v1[idx]
                prev_v2_hat = vk.varloop_delta_rms_unit(h_b2[idx], sub_v1, self.cfg.rms_eps)
                prev_v3_hat = vk.varloop_delta_rms_unit(h_core[idx], h_b2[idx], self.cfg.rms_eps)
                sub_rope, sub_masks = self._slice_rope_masks(rope_ctx, masks, idx)
                sub_h = sub_v1
                for pass_idx in range(1, T):
                    sub_h, sub_hb2 = self._run_core_pass(
                        sub_v1, prev_v2_hat, prev_v3_hat, pass_idx, sub_rope, sub_masks, None, None, None)
                    if pass_idx + 1 < T:
                        prev_v2_hat = vk.varloop_delta_rms_unit(sub_hb2, sub_v1, self.cfg.rms_eps)
                        prev_v3_hat = vk.varloop_delta_rms_unit(sub_h, sub_hb2, self.cfg.rms_eps)
                sub_h = apply_loopcd_hidden(sub_h, h_core_1[idx], omega, p_gate=p_gate[idx], **self._cd_kw)
                h_final_core = h_core.clone()
                h_final_core[idx] = sub_h
                coda_passes = T
            final_h = self._run_coda(h_final_core, coda_passes, rope_ctx, masks, None, None, None, read=read)
            probs = self._code_readout().probs_each(final_h.float(), ids_list) if ids_list is not None else None
            return final_h, probs

        if tau is not None and T > 1 and ids_list is not None:
            # Coda-Lens adaptive early exit after Pass 1
            h1 = self._run_coda(h_core, 1, rope_ctx, masks, None, None, None, read=read)
            probs1 = self._code_readout().probs_each(h1.float(), ids_list)
            need_deep = needs_deep([max(p) for p in probs1], tau).nonzero().flatten().tolist()
            n_deep = len(need_deep)
            n_exit = B - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
                "mode": "coda_lens",
            }
            _count_exits(self.exit_totals, n_exit, n_deep)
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
            sub_h = apply_loopcd_hidden(sub_h, h_core_1[idx], omega, **self._cd_kw)
            h_deep = self._run_coda(sub_h, T, sub_rope, sub_masks, None, None, None, read=sub_read)
            probs_deep = self._code_readout().probs_each(h_deep.float(), [ids_list[b] for b in need_deep])
            out_h = h1.clone()
            out_h[idx] = h_deep
            out_p = list(probs1)
            for b, p in zip(need_deep, probs_deep):
                out_p[b] = p
            return out_h, out_p

        # Fixed-depth Pure Inkling: Prelude -> Core x T -> [LoopCD-Hidden] -> Coda (once)
        prev_v2_hat = prev_v3_hat = None
        for pass_idx in range(1, T):
            prev_v2_hat = vk.varloop_delta_rms_unit(h_b2, v1, self.cfg.rms_eps)
            prev_v3_hat = vk.varloop_delta_rms_unit(h_core, h_b2, self.cfg.rms_eps)
            h_core, h_b2 = self._run_core_pass(v1, prev_v2_hat, prev_v3_hat, pass_idx, rope_ctx, masks, None, None, None)
        if T > 1:
            h_core = apply_loopcd_hidden(h_core, h_core_1, omega, **self._cd_kw)
        final_h = self._run_coda(h_core, T, rope_ctx, masks, None, None, None, read=read)
        probs = self._code_readout().probs_each(final_h.float(), ids_list) if ids_list is not None else None
        return final_h, probs

    def _sliding_lids(self, T: int) -> frozenset:
        """The logical layers of sliding layers in a T-pass shared-prefix forward (Gemma 4 window trim, _trim_sliding):
        the Prelude's, every Core pass's, and the Coda's after pass 1 and after pass T. Made once per pass count and
        never changed, so calls running at once from two threads each read their own pass count's set (one set on
        self, rebuilt by every call, let a call trim with another's set, or with a half-built one)."""
        got = self._sliding_by_passes.get(T)
        if got is not None:
            return got
        lc, s = self.cfg, set()
        if self.is_gemma4:
            for i in range(lc.n_prelude):
                if self.types[i] == "sliding_attention":
                    s.add(i)
            for p in range(T):
                for j in range(lc.n_core):
                    if self.types[lc.n_prelude + j] == "sliding_attention":
                        s.add(lc.n_prelude + p * lc.n_core + j)
            for p_count in (1, T):
                base = lc.n_prelude + p_count * lc.n_core
                for i in range(lc.n_coda):
                    if self.types[lc.n_prelude + lc.n_core + i] == "sliding_attention":
                        s.add(base + i)
        return self._sliding_by_passes.setdefault(T, frozenset(s))

    def _trim_sliding(self, kv: dict, kpos: dict, sliding: frozenset):
        """Cut the sliding layers' keys / values (`sliding`: their logical layers, _sliding_lids) to the window."""
        if not self.is_gemma4 or not self.window:
            return kv, kpos
        t, keep = "sliding_attention", self.window - 1
        if t not in kpos or kpos[t].shape[1] <= keep:
            return kv, kpos
        n = (kpos[t] >= 0).sum(1)
        idx = (n - keep).clamp_min(0)[:, None] + torch.arange(keep, device=n.device)
        ok = idx < n[:, None]
        idx = idx.clamp_max(kpos[t].shape[1] - 1)
        kpos = dict(kpos, **{t: torch.where(ok, kpos[t].gather(1, idx), -1)})
        # (the logical layers of sliding layers, _sliding_lids; Coda pass 1 shares Core pass 2's slots, and their
        # types agree: __init__)
        out = {}
        for lid, (K, V) in kv.items():
            if lid in sliding:
                g = idx[:, None, :, None].expand(-1, K.shape[1], -1, K.shape[3])
                K, V = K.gather(2, g), V.gather(2, g)
            out[lid] = (K, V)
        return out, kpos

    @torch.no_grad()
    def _run_soam_group(self, toks: list[list[int]], ids_list: list[list[int]],
                        num_passes: int | None = None, exit_tau: float | None = None,
                        contrast_omega: float | None = None) -> list[list[float]]:
        """Exact SOAM execution for a group of prompts sharing a prefix P > 0 with independent per-pass KV cache!
        Under Coda-Lens early exit (`tau`), Passes 2..T of BOTH the shared prefix AND suffixes are computed lazily
        ONLY when at least one prompt in the group has conf1 < tau!"""
        T = self.num_passes if num_passes is None else int(num_passes)
        tau = self.exit_tau if exit_tau is None else exit_tau
        omega = self.contrast_omega if contrast_omega is None else float(contrast_omega)
        P = min(len(os.path.commonprefix(toks)), min(map(len, toks)) - 1)
        if P <= 0:
            return self._whole_rows(toks, ids_list, False, num_passes=T, exit_tau=tau, contrast_omega=omega)

        sliding = self._sliding_lids(T)  # (the logical layers of sliding layers, for the Gemma 4 window trim)

        # 1. Prefix forward: Prelude + Core Pass 1 (+ Coda Pass 1 if exit_tau else Core Passes 2..T + Coda T)
        p_ids = torch.tensor([list(toks[0][:P])], device=self.dev)
        p_pos = torch.arange(P, device=self.dev)[None]
        p_valid = torch.ones((1, P), dtype=torch.bool, device=self.dev)
        p_h0 = self.lm.embed_tokens(p_ids)
        p_rope, p_masks = self._build_rope_masks(p_h0, p_pos, p_valid, two_way=False)

        kv_pre = {}
        p_v1 = self._run_prelude(p_h0, p_rope, p_masks, None, None, kv_pre)
        p_hcore, p_hb2 = self._run_core_pass(p_v1, None, None, 0, p_rope, p_masks, None, None, kv_pre)
        p_hcore_1 = p_hcore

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

        if tau is not None and T > 1 and self.core_gate is not None:
            # Zero-Waste Pre-Coda CoreGateHead SOAM: run suffixes through Prelude + Core Pass 1 FIRST (NO Coda 1!),
            # gate on s_hcore[b, s_read[b]], and execute Coda strictly ONCE per suffix!
            kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full, sliding)
            s_rope, s_masks = self._build_rope_masks(s_h0, s_pos, s_valid, kpos=kpos_use, grp=grp, two_way=False)
            s_v1 = self._run_prelude(s_h0, s_rope, s_masks, kv_use, grp, None)
            s_hcore, s_hb2 = self._run_core_pass(s_v1, None, None, 0, s_rope, s_masks, kv_use, grp, None)
            p_gate = self.core_gate.prob(s_hcore[torch.arange(B, device=self.dev), s_read])
            need_deep = needs_deep(p_gate, tau).nonzero().flatten().tolist()
            easy_list = [b for b in range(B) if b not in set(need_deep)]
            n_deep = len(need_deep)
            n_exit = B - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
                "mode": "core_gate",
            }
            _count_exits(self.exit_totals, n_exit, n_deep)
            if n_deep == 0:
                self._run_coda(p_hcore, 1, p_rope, p_masks, None, None, kv_pre, kv_only=True)
                kv_use, _ = self._trim_sliding(kv_pre, kpos_full, sliding)
                h1 = self._run_coda(s_hcore, 1, s_rope, s_masks, kv_use, grp, None, read=s_read)
                return self._code_readout().probs_each(h1.float(), ids_list)
            out_p: list[list[float] | None] = [None] * B
            if easy_list:
                self._run_coda(p_hcore, 1, p_rope, p_masks, None, None, kv_pre, kv_only=True)
                kv_use, _ = self._trim_sliding(kv_pre, kpos_full, sliding)
                e_idx = torch.tensor(easy_list, dtype=torch.long, device=self.dev)
                e_rope, e_masks = self._slice_rope_masks(s_rope, s_masks, e_idx)
                h_easy = self._run_coda(s_hcore[e_idx], 1, e_rope, e_masks, kv_use, grp[e_idx], None, read=s_read[e_idx])
                probs_easy = self._code_readout().probs_each(h_easy.float(), [ids_list[b] for b in easy_list])
                for b, p in zip(easy_list, probs_easy):
                    out_p[b] = p
            # Lazily compute Passes 2..T + Coda T prefix KV (Coda 1 prefix KV skipped completely when n_deep == B!)
            p_v2h = vk.varloop_delta_rms_unit(p_hb2, p_v1, self.cfg.rms_eps)
            p_v3h = vk.varloop_delta_rms_unit(p_hcore, p_hb2, self.cfg.rms_eps)
            for pass_idx in range(1, T):
                p_hcore, p_hb2 = self._run_core_pass(p_v1, p_v2h, p_v3h, pass_idx, p_rope, p_masks, None, None, kv_pre)
                if pass_idx + 1 < T:
                    p_v2h = vk.varloop_delta_rms_unit(p_hb2, p_v1, self.cfg.rms_eps)
                    p_v3h = vk.varloop_delta_rms_unit(p_hcore, p_hb2, self.cfg.rms_eps)
            idx = torch.tensor(need_deep, dtype=torch.long, device=self.dev)
            kv_use, _ = self._trim_sliding(kv_pre, kpos_full, sliding)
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
            sub_h = apply_loopcd_hidden(sub_h, s_hcore[idx], omega, p_gate=p_gate[idx], **self._cd_kw)
            if omega > 0.0 and n_deep > 1:
                # Per-item prefix Coda LoopCD so each item uses its own p_gate (no batch-mate dependence).
                z_d = torch.zeros(n_deep, dtype=torch.long, device=self.dev)
                p_rope_d, p_masks_d = self._slice_rope_masks(p_rope, p_masks, z_d)
                p_hcore_c = apply_loopcd_hidden(
                    p_hcore.expand(n_deep, -1, -1), p_hcore_1.expand(n_deep, -1, -1),
                    omega, p_gate=p_gate[idx], **self._cd_kw)
                kv_coda = {}
                self._run_coda(p_hcore_c, T, p_rope_d, p_masks_d, None, None, kv_coda, kv_only=True)
                kpos_d = {t: kpos_full[t].expand(n_deep, -1) for t in kpos_full}
                kv_coda_use, _ = self._trim_sliding(kv_coda, kpos_d, sliding)
                coda_grp = torch.arange(n_deep, device=self.dev)
            else:
                p_hcore_c = (apply_loopcd_hidden(p_hcore, p_hcore_1, omega, p_gate=p_gate[idx], **self._cd_kw)
                             if omega > 0.0 else p_hcore)
                self._run_coda(p_hcore_c, T, p_rope, p_masks, None, None, kv_pre, kv_only=True)
                kv_coda_use, _ = self._trim_sliding(kv_pre, kpos_full, sliding)
                coda_grp = sub_grp
            h_deep = self._run_coda(sub_h, T, sub_rope, sub_masks, kv_coda_use, coda_grp, None, read=sub_read)
            probs_deep = self._code_readout().probs_each(h_deep.float(), [ids_list[b] for b in need_deep])
            for b, p in zip(need_deep, probs_deep):
                out_p[b] = p
            return out_p

        if tau is not None and T > 1:
            # Lazy Coda-Lens SOAM: finish Pass-1 Coda prefix KV first, test all suffixes at T=1!
            self._run_coda(p_hcore, 1, p_rope, p_masks, None, None, kv_pre, kv_only=True)
            kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full, sliding)
            s_rope, s_masks = self._build_rope_masks(s_h0, s_pos, s_valid, kpos=kpos_use, grp=grp, two_way=False)
            s_v1 = self._run_prelude(s_h0, s_rope, s_masks, kv_use, grp, None)
            s_hcore, s_hb2 = self._run_core_pass(s_v1, None, None, 0, s_rope, s_masks, kv_use, grp, None)
            h1 = self._run_coda(s_hcore, 1, s_rope, s_masks, kv_use, grp, None, read=s_read)
            probs1 = self._code_readout().probs_each(h1.float(), ids_list)
            need_deep = needs_deep([max(p) for p in probs1], tau).nonzero().flatten().tolist()
            n_deep = len(need_deep)
            n_exit = B - n_deep
            self.last_exit_stats = {
                "exited": n_exit,
                "deep": n_deep,
                "mean_passes": (n_exit * 1 + n_deep * T) / max(1, B),
                "mode": "coda_lens",
            }
            _count_exits(self.exit_totals, n_exit, n_deep)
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
            p_hcore = apply_loopcd_hidden(p_hcore, p_hcore_1, omega, **self._cd_kw)
            self._run_coda(p_hcore, T, p_rope, p_masks, None, None, kv_pre, kv_only=True)
            kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full, sliding)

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
            sub_h = apply_loopcd_hidden(sub_h, s_hcore[idx], omega, **self._cd_kw)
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
        if T > 1:
            p_hcore = apply_loopcd_hidden(p_hcore, p_hcore_1, omega, **self._cd_kw)
        self._run_coda(p_hcore, T, p_rope, p_masks, None, None, kv_pre, kv_only=True)
        kv_use, kpos_use = self._trim_sliding(kv_pre, kpos_full, sliding)

        s_rope, s_masks = self._build_rope_masks(s_h0, s_pos, s_valid, kpos=kpos_use, grp=grp, two_way=False)
        s_v1 = self._run_prelude(s_h0, s_rope, s_masks, kv_use, grp, None)
        s_hcore, s_hb2 = self._run_core_pass(s_v1, None, None, 0, s_rope, s_masks, kv_use, grp, None)
        s_hcore_1 = s_hcore
        for pass_idx in range(1, T):
            s_v2h = vk.varloop_delta_rms_unit(s_hb2, s_v1, self.cfg.rms_eps)
            s_v3h = vk.varloop_delta_rms_unit(s_hcore, s_hb2, self.cfg.rms_eps)
            s_hcore, s_hb2 = self._run_core_pass(s_v1, s_v2h, s_v3h, pass_idx, s_rope, s_masks, kv_use, grp, None)
        if T > 1:
            s_hcore = apply_loopcd_hidden(s_hcore, s_hcore_1, omega, **self._cd_kw)
        final_h = self._run_coda(s_hcore, T, s_rope, s_masks, kv_use, grp, None, read=s_read)
        return self._code_readout().probs_each(final_h.float(), ids_list)

    def signature_options(self) -> dict | None:
        """Canonical dict of active non-default VarLoop runtime options for decision_rules signature, else None."""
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

    def two_way_rows(self, toks: list[list[int]]) -> list[bool]:
        if not self.two_way:
            return [False] * len(toks)
        P = len(os.path.commonprefix(toks))
        record = P + sum(len(t) - P for t in toks)
        return [record <= self.two_way["max_record"] and len(t) <= self.two_way["max_prompt"] for t in toks]

    @torch.no_grad()
    def _whole_rows(self, toks, ids_list, two_way, **kw):
        """forward_batch's probabilities, in batches within CHUNK and MAX_BATCH_TOKENS (by length, as EagerBackend._run
        batches): prompts that fit run in one batch, as before."""
        if len(toks) == 1 or (max(map(len, toks)) <= self.CHUNK
                              and len(toks) * max(map(len, toks)) <= self.MAX_BATCH_TOKENS):
            return self.forward_batch(toks, ids_list, two_way=two_way, **kw)[1]
        out, cur = [None] * len(toks), []

        def run(rows):
            for j, p in zip(rows, self.forward_batch([toks[j] for j in rows], [ids_list[j] for j in rows],
                                                     two_way=two_way, **kw)[1]):
                out[j] = p
        for k in sorted(range(len(toks)), key=lambda k: len(toks[k])):
            if len(toks[k]) > self.CHUNK:
                run([k])
                continue
            if cur and (len(cur) + 1) * len(toks[k]) > self.MAX_BATCH_TOKENS:
                run(cur)
                cur = []
            cur.append(k)
        if cur:
            run(cur)
        return out

    @torch.no_grad()
    def run_groups(self, groups: list[tuple[list[list[int]], list[list[int]]]]) -> list[list[list[float]]]:
        """Run [(toks_list, ids_list), ...] -> [[probs per prompt], ...]."""
        out = []
        for toks, ids_list in groups:
            if self.two_way:
                ok = self.two_way_rows(toks)
                if all(ok):
                    out.append(self._whole_rows(toks, ids_list, True))
                    continue
                if any(ok):
                    res = [None] * len(toks)
                    tw_idx = [i for i, f in enumerate(ok) if f]
                    cw_idx = [i for i, f in enumerate(ok) if not f]
                    tw_p = self._whole_rows([toks[i] for i in tw_idx], [ids_list[i] for i in tw_idx], True)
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
