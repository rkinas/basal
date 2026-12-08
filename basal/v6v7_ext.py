"""V6 (`v6_controller.safetensors`) and V7 (`v7_controller.safetensors`: MoLE + Side-Branch
WrapUpExitBridge + CodaEntryLoRA) recurrent loop controllers and WorkSet v2 salience selection
for VarLoop checkpoints (basal-engine 3.0.5)."""
from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn.functional as F

V6_CTRL_FILE = "v6_controller.safetensors"
V7_CTRL_FILE = "v7_controller.safetensors"


def has_v6v7_controller(model_dir) -> bool:
    """True when `model_dir` contains a V6 or V7 recurrent loop controller file."""
    mdir = Path(model_dir)
    return (mdir / V7_CTRL_FILE).exists() or (mdir / V6_CTRL_FILE).exists()

_PROJ_MAP = (
    ("self_attn", "q_proj", "q"),
    ("self_attn", "k_proj", "k"),
    ("self_attn", "v_proj", "v"),
    ("self_attn", "o_proj", "o"),
    ("mlp", "gate_proj", "gate"),
    ("mlp", "up_proj", "up"),
    ("mlp", "down_proj", "down"),
)


def phi_causal(p_idx: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    tau = max(0.0, min(1.0, float(p_idx - 1) / 2.0))
    return torch.tensor([1.0, tau, 1.0 - tau, 4.0 * tau * (1.0 - tau)], device=device, dtype=dtype)


class PackedV6V7Controller:
    """Unified GPU/CPU controller executing either V6 (`DeepCoreLoRA` p>=2 + `CodaEntryLoRA` p>=1 + `tau_anchor` +
    `AnchoredSkip`) or V7 (`MoLE` K=4 top-2 + 8% floor on p>=1 + Side-Branch `WrapUpExitBridge` + `CodaEntryLoRA` +
    `AnchoredSkip`). Strictly inactive on T=1 (bit-exact 0.000000 drift)."""

    def __init__(self, kind: str, sd: dict[str, torch.Tensor], device, rms_eps: float = 1e-6,
                 hidden_size: int | None = None, layers=None, cfg_vl=None):
        self.kind = kind  # "v6" or "v7"
        self.dev = torch.device(device)
        self.rms_eps = float(rms_eps)

        req = ("tau_anchor", "coda_skip_norm.weight", "coda_skip_gate.weight",
               "coda_skip_gate.bias", "coda_hist_query", "coda_hist_bias")
        for key in req:
            if key not in sd:
                raise ValueError(f"V6/V7 controller missing required tensor {key!r}")
        ta = sd["tau_anchor"]
        if ta.ndim != 2 or ta.shape[0] != 4 or ta.shape[1] < 1:
            raise ValueError(f"V6/V7 controller tau_anchor has shape {tuple(ta.shape)}, expected (4, D)")
        D = int(ta.shape[-1])
        if hidden_size is not None and D != int(hidden_size):
            raise ValueError(f"V6/V7 controller tau_anchor hidden size {D} != model hidden_size {hidden_size}")
        self.tau_anchor = ta.to(device=self.dev, dtype=torch.float32).contiguous()
        self.hidden = D
        if tuple(sd["coda_skip_norm.weight"].shape) != (D,):
            raise ValueError(f"V6/V7 controller coda_skip_norm.weight has shape {tuple(sd['coda_skip_norm.weight'].shape)}, expected ({D},)")
        sg_w = sd["coda_skip_gate.weight"]
        sg_b = sd["coda_skip_gate.bias"]
        if sg_w.ndim != 2 or sg_w.shape[1] != D or sg_w.shape[0] not in (1, D):
            raise ValueError(f"V6/V7 controller coda_skip_gate.weight has shape {tuple(sg_w.shape)}, expected (1|{D}, {D})")
        if tuple(sg_b.shape) != (sg_w.shape[0],):
            raise ValueError(f"V6/V7 controller coda_skip_gate.bias has shape {tuple(sg_b.shape)}, expected ({sg_w.shape[0]},)")
        if tuple(sd["coda_hist_query"].shape) != (D,):
            raise ValueError(f"V6/V7 controller coda_hist_query has shape {tuple(sd['coda_hist_query'].shape)}, expected ({D},)")
        if sd["coda_hist_bias"].ndim != 1 or sd["coda_hist_bias"].numel() < 1:
            raise ValueError(f"V6/V7 controller coda_hist_bias has shape {tuple(sd['coda_hist_bias'].shape)}, expected non-empty 1D")
        self.coda_skip_norm_w = sd["coda_skip_norm.weight"].to(device=self.dev, dtype=torch.float32).contiguous()
        self.coda_skip_gate_w = sg_w.to(device=self.dev, dtype=torch.float32).contiguous()
        self.coda_skip_gate_b = sg_b.to(device=self.dev, dtype=torch.float32).contiguous()
        self.coda_hist_query = sd["coda_hist_query"].to(device=self.dev, dtype=torch.float32).contiguous()
        self.coda_hist_bias = sd["coda_hist_bias"].to(device=self.dev, dtype=torch.float32).contiguous()
        self.has_skip = bool(
            float(self.coda_skip_gate_w.abs().max().item()) > 0.0
            or float(self.coda_skip_gate_b.abs().max().item()) > 0.0
        )

        # V7 WrapUpExitBridge
        self.wrapup = None
        if kind == "v7" and any(k.startswith("wrapup_bridge.") for k in sd):
            for wk in ("wrapup_bridge.norm.weight", "wrapup_bridge.down.weight",
                       "wrapup_bridge.act_gate.weight", "wrapup_bridge.tau_mod", "wrapup_bridge.up.weight"):
                if wk not in sd:
                    raise ValueError(f"V7 controller missing wrapup tensor {wk!r}")
            wn = sd["wrapup_bridge.norm.weight"]
            wd = sd["wrapup_bridge.down.weight"]
            wg = sd["wrapup_bridge.act_gate.weight"]
            wt = sd["wrapup_bridge.tau_mod"]
            wu = sd["wrapup_bridge.up.weight"]
            if tuple(wn.shape) != (D,) or wd.ndim != 2 or wd.shape[1] != D or wd.shape[0] < 1:
                raise ValueError("V7 controller wrapup_bridge norm/down shape mismatch")
            R_w = int(wd.shape[0])
            if tuple(wg.shape) != (R_w, D) or tuple(wt.shape) != (4, R_w) or tuple(wu.shape) != (D, R_w):
                raise ValueError("V7 controller wrapup_bridge act_gate/tau_mod/up shape mismatch")
            self.wrapup = {
                "norm_w": wn.to(device=self.dev, dtype=torch.float32).contiguous(),
                "down_w": wd.to(device=self.dev, dtype=torch.float32).contiguous(),
                "gate_w": wg.to(device=self.dev, dtype=torch.float32).contiguous(),
                "tau_mod": wt.to(device=self.dev, dtype=torch.float32).contiguous(),
                "up_w": wu.to(device=self.dev, dtype=torch.float32).contiguous(),
            }

        def _check_proj(phys: int, sub_n: str, proj_n: str, in_d: int, out_d: int, tag: str, kind_range: str) -> None:
            if layers is not None:
                if not 0 <= phys < len(layers):
                    raise ValueError(f"V6/V7 controller {tag}: layer index {phys} out of range 0..{len(layers) - 1}")
                if cfg_vl is not None:
                    coda_s = cfg_vl.n_prelude + cfg_vl.n_core
                    if kind_range == "core" and not (cfg_vl.n_prelude <= phys < coda_s):
                        raise ValueError(f"V6/V7 controller {tag}: layer {phys} outside Core range {cfg_vl.n_prelude}..{coda_s - 1}")
                    if kind_range == "coda" and not (coda_s <= phys < cfg_vl.n_total):
                        raise ValueError(f"V6/V7 controller {tag}: layer {phys} outside Coda range {coda_s}..{cfg_vl.n_total - 1}")
                sub = getattr(layers[phys], sub_n, None)
                proj = getattr(sub, proj_n, None)
                if proj is None:
                    raise ValueError(f"V6/V7 controller {tag}: layer {phys}.{sub_n}.{proj_n} is None")
                if hasattr(proj, "in_features") and in_d != int(proj.in_features):
                    raise ValueError(f"V6/V7 controller {tag}: lora_A in_features {in_d} != {proj.in_features}")
                if hasattr(proj, "out_features") and out_d != int(proj.out_features):
                    raise ValueError(f"V6/V7 controller {tag}: lora_B out_features {out_d} != {proj.out_features}")

        # Collect all physical layer indices referenced in overlay keys (not capped at 128)
        import re as _re
        ref_phys = set()
        for k in sd:
            m = _re.match(r"^(?:coda_overlays\.coda|deep_overlays\.core|mole_overlays\.mole)_(-?\d+)_", k)
            if m:
                idx_p = int(m.group(1))
                if idx_p < 0 or (layers is not None and idx_p >= len(layers)):
                    raise ValueError(f"V6/V7 controller {k}: layer index {idx_p} out of range")
                ref_phys.add(idx_p)
        scan_phys = sorted(ref_phys)

        # Pack CodaEntryLoRA (shared by V6 & V7, alpha = 16.0)
        self.coda_layers: dict[int, dict[str, dict[str, torch.Tensor | float]]] = {}
        for phys in scan_phys:
            dl: dict[str, dict] = {}
            for sub_n, proj_n, short in _PROJ_MAP:
                pref = f"coda_overlays.coda_{phys}_{sub_n}_{proj_n}"
                if any(f"{pref}.{s}" in sd for s in ("lora_A", "lora_B", "tau_gate")):
                    for s in ("lora_A", "lora_B", "tau_gate"):
                        if f"{pref}.{s}" not in sd:
                            raise ValueError(f"V6/V7 controller {pref}: missing {s}")
                    la = sd[f"{pref}.lora_A"].to(device=self.dev, dtype=torch.float32).contiguous()
                    lb = sd[f"{pref}.lora_B"].to(device=self.dev, dtype=torch.float32).contiguous()
                    tg = sd[f"{pref}.tau_gate"].to(device=self.dev, dtype=torch.float32).contiguous()
                    if la.ndim != 2 or lb.ndim != 2 or la.shape[0] < 1 or lb.shape[1] != la.shape[0]:
                        raise ValueError(f"V6/V7 controller {pref}: invalid LoRA shapes {tuple(la.shape)}, {tuple(lb.shape)}")
                    if tuple(tg.shape) != (4, la.shape[0]):
                        raise ValueError(f"V6/V7 controller {pref}: tau_gate shape {tuple(tg.shape)}, expected (4, {la.shape[0]})")
                    _check_proj(phys, sub_n, proj_n, int(la.shape[1]), int(lb.shape[0]), pref, "coda")
                    dl[short] = {"A": la, "B": lb, "tg": tg, "scale": 16.0 / math.sqrt(float(la.shape[0]))}
            if dl:
                self.coda_layers[phys] = dl

        # Pack Core Overlays: supports V6 `deep_overlays` (p_idx >= 2), V7 `mole_overlays` (p_idx >= 1), or both
        self.deep_layers: dict[int, dict[str, dict]] = {}
        self.mole_layers: dict[int, dict[str, dict]] = {}
        for phys in scan_phys:
            dl_deep = {}
            dl_mole = {}
            for sub_n, proj_n, short in _PROJ_MAP:
                pref_d = f"deep_overlays.core_{phys}_{sub_n}_{proj_n}"
                if any(f"{pref_d}.{s}" in sd for s in ("lora_A", "lora_B", "tau_gate")):
                    for s in ("lora_A", "lora_B", "tau_gate"):
                        if f"{pref_d}.{s}" not in sd:
                            raise ValueError(f"V6/V7 controller {pref_d}: missing {s}")
                    la = sd[f"{pref_d}.lora_A"].to(device=self.dev, dtype=torch.float32).contiguous()
                    lb = sd[f"{pref_d}.lora_B"].to(device=self.dev, dtype=torch.float32).contiguous()
                    tg = sd[f"{pref_d}.tau_gate"].to(device=self.dev, dtype=torch.float32).contiguous()
                    if la.ndim != 2 or lb.ndim != 2 or la.shape[0] < 1 or lb.shape[1] != la.shape[0]:
                        raise ValueError(f"V6/V7 controller {pref_d}: invalid LoRA shapes {tuple(la.shape)}, {tuple(lb.shape)}")
                    if tuple(tg.shape) != (4, la.shape[0]):
                        raise ValueError(f"V6/V7 controller {pref_d}: tau_gate shape {tuple(tg.shape)}, expected (4, {la.shape[0]})")
                    _check_proj(phys, sub_n, proj_n, int(la.shape[1]), int(lb.shape[0]), pref_d, "core")
                    dl_deep[short] = {"A": la, "B": lb, "tg": tg, "scale": 16.0 / math.sqrt(float(la.shape[0]))}
                pref_m = f"mole_overlays.mole_{phys}_{sub_n}_{proj_n}"
                if any(f"{pref_m}.{s}" in sd for s in ("lora_A", "lora_B", "router_w", "router_phi")):
                    for s in ("lora_A", "lora_B", "router_w", "router_phi"):
                        if f"{pref_m}.{s}" not in sd:
                            raise ValueError(f"V7 controller {pref_m}: missing {s}")
                    la = sd[f"{pref_m}.lora_A"].to(device=self.dev, dtype=torch.float32).contiguous()
                    lb = sd[f"{pref_m}.lora_B"].to(device=self.dev, dtype=torch.float32).contiguous()
                    rw = sd[f"{pref_m}.router_w"].to(device=self.dev, dtype=torch.float32).contiguous()
                    rp = sd[f"{pref_m}.router_phi"].to(device=self.dev, dtype=torch.float32).contiguous()
                    if la.ndim != 3 or lb.ndim != 3 or la.shape[0] < 1 or la.shape[1] < 1:
                        raise ValueError(f"V7 controller {pref_m}: invalid MoLE shapes {tuple(la.shape)}, {tuple(lb.shape)}")
                    K_m, rk, in_m = int(la.shape[0]), int(la.shape[1]), int(la.shape[2])
                    if lb.shape[0] != K_m or lb.shape[2] != rk or tuple(rw.shape) != (K_m, in_m) or tuple(rp.shape) != (4, K_m):
                        raise ValueError(f"V7 controller {pref_m}: MoLE shape mismatch")
                    _check_proj(phys, sub_n, proj_n, in_m, int(lb.shape[1]), pref_m, "core")
                    dl_mole[short] = {
                        "A": la, "B": lb, "rw": rw, "rp": rp,
                        "top_k": min(2, K_m),
                        "scale": 12.0 / math.sqrt(float(rk)),
                    }
            if dl_deep:
                self.deep_layers[phys] = dl_deep
            if dl_mole:
                self.mole_layers[phys] = dl_mole

        self._phi_cache: dict[int, torch.Tensor] = {
            p: phi_causal(p, self.dev, torch.float32) for p in (1, 2, 3)
        }

    def phi(self, p_idx: int) -> torch.Tensor:
        return self._phi_cache[min(max(int(p_idx), 1), 3)]

    @classmethod
    def from_dir(cls, model_dir, device, rms_eps: float = 1e-6,
                 hidden_size: int | None = None, layers=None, cfg_vl=None) -> "PackedV6V7Controller | None":
        if model_dir is None:
            return None
        from safetensors.torch import load_file
        p7 = Path(model_dir) / V7_CTRL_FILE
        if p7.exists():
            return cls("v7", load_file(str(p7), device="cpu"), device, rms_eps=rms_eps,
                       hidden_size=hidden_size, layers=layers, cfg_vl=cfg_vl)
        p6 = Path(model_dir) / V6_CTRL_FILE
        if p6.exists():
            return cls("v6", load_file(str(p6), device="cpu"), device, rms_eps=rms_eps,
                       hidden_size=hidden_size, layers=layers, cfg_vl=cfg_vl)
        return None

    def mod_anchor(self, v1: torch.Tensor, pass_idx: int) -> torch.Tensor:
        if pass_idx <= 0:
            return v1
        shift = (self.phi(pass_idx) @ self.tau_anchor).to(dtype=v1.dtype)
        return v1 + shift

    @staticmethod
    def _eval_tau_lora(spec: dict, x: torch.Tensor, phi_p: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        h = F.linear(xf, spec["A"])
        g = 1.0 + (phi_p @ spec["tg"])
        return F.linear(h * g, spec["B"]) * float(spec["scale"])

    @staticmethod
    def _eval_mole(spec: dict, x: torch.Tensor, phi_p: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x_hat = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        r_logits = F.linear(x_hat, spec["rw"]) + (phi_p @ spec["rp"])
        r_probs = torch.softmax(r_logits, dim=-1)
        top_v, top_i = torch.topk(r_probs, k=int(spec["top_k"]), dim=-1)
        top_w = top_v / top_v.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        sparse_g = torch.zeros_like(r_probs).scatter_(-1, top_i, top_w)
        gate_k = 0.92 * sparse_g + 0.08 * r_probs
        h_exp = torch.einsum("...d,krd->...kr", xf, spec["A"]) * gate_k.unsqueeze(-1)
        return torch.einsum("...kr,kor->...o", h_exp, spec["B"]) * float(spec["scale"])

    def apply_core(self, phys_idx: int, short: str, pass_idx: int | None, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if pass_idx is None or pass_idx <= 0:
            return y
        out = y
        if pass_idx >= 2:
            dl_d = self.deep_layers.get(phys_idx)
            if dl_d and short in dl_d:
                out = out + self._eval_tau_lora(dl_d[short], x, self.phi(pass_idx)).to(out.dtype)
        dl_m = self.mole_layers.get(phys_idx)
        if dl_m and short in dl_m:
            out = out + self._eval_mole(dl_m[short], x, self.phi(pass_idx)).to(out.dtype)
        return out

    def apply_core_gu(self, phys_idx: int, pass_idx: int | None, x: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
        if pass_idx is None or pass_idx <= 0:
            return gu
        out = gu
        phi_p = self.phi(pass_idx)
        if pass_idx >= 2:
            dl_d = self.deep_layers.get(phys_idx)
            if dl_d:
                out = self._add_gu(out, dl_d, self._eval_tau_lora, x, phi_p)
        dl_m = self.mole_layers.get(phys_idx)
        if dl_m:
            out = self._add_gu(out, dl_m, self._eval_mole, x, phi_p)
        return out

    @staticmethod
    def _add_gu(gu: torch.Tensor, dl: dict, ev, x: torch.Tensor, phi_p: torch.Tensor) -> torch.Tensor:
        """`gu` (the fused `[gate | up]` output) plus the layer's gate and up updates, each on its own half, as
        apply_core and apply_coda add them to the separate projections. A layer may carry one of the two."""
        g, u = dl.get("gate"), dl.get("up")
        if g is not None and u is not None:
            return gu + torch.cat([ev(g, x, phi_p), ev(u, x, phi_p)], dim=-1).to(gu.dtype)
        if g is None and u is None:
            return gu
        half = gu.shape[-1] // 2
        g_out, u_out = gu[..., :half], gu[..., half:]
        if g is not None:
            g_out = g_out + ev(g, x, phi_p).to(gu.dtype)
        else:
            u_out = u_out + ev(u, x, phi_p).to(gu.dtype)
        return torch.cat([g_out, u_out], dim=-1)

    def apply_coda(self, phys_idx: int, short: str, coda_p_idx: int, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if coda_p_idx <= 0:
            return y
        dl = self.coda_layers.get(phys_idx)
        if not dl or short not in dl:
            return y
        delta = self._eval_tau_lora(dl[short], x, self.phi(coda_p_idx))
        return y + delta.to(y.dtype)

    def apply_coda_gu(self, phys_idx: int, coda_p_idx: int, x: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
        if coda_p_idx <= 0:
            return gu
        dl = self.coda_layers.get(phys_idx)
        if not dl or ("gate" not in dl and "up" not in dl):
            return gu
        return self._add_gu(gu, dl, self._eval_tau_lora, x, self.phi(coda_p_idx))

    def format_for_coda(self, h_core_p: torch.Tensor, prev_states: list[torch.Tensor] | None, coda_p_idx: int) -> torch.Tensor:
        if coda_p_idx <= 0:
            return h_core_p
        h_cur = h_core_p
        if self.wrapup is not None:
            hf = h_cur.float()
            hn = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * self.wrapup["norm_w"]
            z = F.silu(F.linear(hn, self.wrapup["gate_w"])) * F.linear(hn, self.wrapup["down_w"])
            g_tau = 1.0 + (self.phi(coda_p_idx) @ self.wrapup["tau_mod"])
            h_cur = (hf + F.linear(z * g_tau, self.wrapup["up_w"])).to(h_core_p.dtype)
        if not prev_states or not self.has_skip:
            return h_cur
        hf = h_cur.float()
        r_ref = hf.pow(2).mean(dim=-1, keepdim=True).add(self.rms_eps).sqrt()
        normed_prev, scores = [], []
        q = self.coda_hist_query / math.sqrt(float(self.hidden))
        for idx_s, st in enumerate(prev_states):
            sf = st.float()
            rs = sf.pow(2).mean(dim=-1, keepdim=True).add(self.rms_eps).sqrt()
            s_m = sf * (r_ref / rs)
            normed_prev.append(s_m)
            b_s = self.coda_hist_bias[min(idx_s, self.coda_hist_bias.numel() - 1)]
            scores.append((s_m * q).sum(dim=-1, keepdim=True) + b_s)
        alpha = torch.softmax(torch.stack(scores, dim=0), dim=0)
        hist_mix = (alpha * torch.stack(normed_prev, dim=0)).sum(dim=0)
        hn_s = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * self.coda_skip_norm_w
        beta = 0.40 * torch.tanh(F.linear(hn_s, self.coda_skip_gate_w, self.coda_skip_gate_b))
        mixed = hf + beta * (hist_mix - hf)
        r_mix = mixed.pow(2).mean(dim=-1, keepdim=True).add(self.rms_eps).sqrt()
        return (mixed * (r_ref / r_mix)).to(h_core_p.dtype)


def active_end(L: int, ro: torch.Tensor | None, twl: torch.Tensor | None = None) -> torch.Tensor | None:
    """Each row's last real position `[B]`: its last readout, or its two-way limit when that is later. The engine pads
    rows on the right to the batch's longest, so the positions after it are padding. None without readouts (every
    position counts)."""
    if ro is None:
        return None
    hi = ro.clamp(0, L - 1).amax(dim=1)
    if twl is not None:
        hi = torch.maximum(hi, twl.clamp(max=L - 1))
    return hi


def top_positions(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The `k` highest-scoring positions of each row of `scores [B, L]`, in ascending order. Equal scores are settled by
    position, the lower first: every score above the k-th value, then the first positions holding the k-th value. This
    is the set CUDA's topk returns (its gather kernel takes the k-th value's copies in index order), so on CUDA it
    selects what topk selected before; CPU topk settles such ties arbitrarily, differently as the row's length
    changes."""
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    return order[:, :k].sort(dim=-1).values


def zscore_rows(sal: torch.Tensor, act_hi: torch.Tensor | None = None) -> torch.Tensor:
    """(sal - mean) / std of each row, over the row's own positions 0..act_hi: the padding after them is left out of
    the mean and the standard deviation (and set to -inf). A batch without padding is normalised as before, bit for
    bit; a padded row is normalised exactly as its unpadded slice alone (one host sync for the lengths)."""
    L = sal.shape[-1]
    hi = None if act_hi is None else act_hi.tolist()
    if hi is None or all(h >= L - 1 for h in hi):
        if L == 1:  # (one position: no spread, its score is 0, not the 0 / 0 of the sample deviation)
            return torch.zeros_like(sal)
        return (sal - sal.mean(dim=-1, keepdim=True)) / sal.std(dim=-1, keepdim=True).clamp_min(1e-5)
    out = torch.full_like(sal, float("-inf"))
    for b, h in enumerate(hi):
        if h == 0:
            out[b, 0] = 0.0
            continue
        x = sal[b, : h + 1].clone()[None]  # (a fresh tensor: the reduction runs as on the row alone)
        out[b, : h + 1] = ((x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True).clamp_min(1e-5))[0]
    return out


def score_salience_v2(
    q_last: torch.Tensor,
    k_last: torch.Tensor,
    ro: torch.Tensor | None = None,
    span_dilate: bool = True,
    act_hi: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `[B, L]` salience wrt readout queries `ro` with optional 3-token span max-pooling. With `act_hi`
    (active_end) the padding after each row's last real position scores -inf before the pooling, so a row's last real
    token is pooled over its real neighbours only, as when the row is alone (unpadded rows are unchanged)."""
    B, Hq, Lq, D = q_last.shape
    Hkv = k_last.shape[1]
    grp = Hq // Hkv
    if ro is not None:
        ro_q = ro.clamp(0, Lq - 1)
        q_ro = q_last.gather(2, ro_q[:, None, :, None].expand(B, Hq, ro_q.shape[1], D))
    else:
        q_ro = q_last[:, :, -1:, :]
    q_grp = q_ro.view(B, Hkv, grp, q_ro.shape[2], D).float()
    sal = torch.einsum("bhgrd,bhld->bhgrl", q_grp, k_last.float()).amax(dim=(1, 2, 3))
    if act_hi is not None:
        pos = torch.arange(sal.shape[1], device=sal.device)[None]
        sal = sal.masked_fill(pos > act_hi[:, None], float("-inf"))
    if span_dilate and sal.shape[1] >= 3:
        sal = F.max_pool1d(sal[:, None, :], kernel_size=3, stride=1, padding=1)[:, 0, :]
    return sal


def select_w_idx_from_sal(
    sal: torch.Tensor,
    L: int,
    w_suffix: int,
    k_topk: int,
    ro: torch.Tensor | None = None,
    twl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The working set of each row: its readouts, the `w_suffix` tokens up to them and the `k_topk` most salient of
    the rest, among the row's own positions (active_end); equal scores go to the lower position (top_positions), so a
    row selects the same tokens alone, right-padded or beside longer rows. A row shorter than the working set takes
    all its tokens and, after them, padding that no real token attends to."""
    B = sal.shape[0]
    dev = sal.device
    ro_q = ro.clamp(0, L - 1) if ro is not None else torch.full((B, 1), L - 1, dtype=torch.long, device=dev)
    # (room for every readout: with more readouts than w_suffix + k_topk, the set would drop some, and their
    # searchsorted index would point past it or at another token)
    M_target = min(L, max(w_suffix + k_topk, ro_q.shape[1]))
    pos_all = torch.arange(L, device=dev)[None].expand(B, L)
    r_max = ro_q.amax(dim=1, keepdim=True)
    suf_lo = (r_max - w_suffix + 1).clamp(min=0)
    # (in float32: the -1e30 / 1e30 / 1e31 marks do not fit in float16. Every caller passes float32 salience, whatever
    # the model's dtype, so this changes nothing for them)
    sal_boost = sal.float().clone()
    act_hi = r_max
    if twl is not None:
        act_hi = torch.maximum(act_hi, twl[:, None].clamp(max=L - 1))
    sal_boost = sal_boost.masked_fill(pos_all > act_hi, -1e30)
    sal_boost = sal_boost.masked_fill((pos_all >= suf_lo) & (pos_all <= r_max), 1e30)
    sal_boost.scatter_(1, ro_q, 1e31)
    w_idx = top_positions(sal_boost, M_target)
    new_ro = torch.searchsorted(w_idx, ro_q) if ro is not None else None
    return w_idx, new_ro
