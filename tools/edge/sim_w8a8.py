#!/usr/bin/env python3
"""Simulate oneDNN W8A8 (per-output-channel weight, per-token dynamic activation) & variants on Gemma 4 two-way.

Evaluates on the full 2,052-decision parity set for nano and/or mini using exact int8 x int8 -> int32
accumulation (via CUDA torch._int_mm on H100/Ampere+, or exact int64/fp64 fallback) inside EagerBackend's
two-way Gemma4Forward, reporting against BOTH fp32 and bf16 references:
  - hidden cosine (mean, min, p01)
  - same top option (all, margin >= 0.20)
  - mean & max |dp|
  - per-slice gold accuracy with paired 95% bootstrap CI vs bf16

Variants evaluated:
  1. w8a8_sym_all          : symmetric s8 weight (per-out-ch) + symmetric s8 act (per-token) on all block linears
  2. w8a8_sym_bf16_attn    : W8A8 on MLP + PLE projs, attention q/k/v/o in bf16
  3. w8a8_sym_bf16_ple     : W8A8 on attn + MLP, PLE projs (inp_gate/proj) in bf16
  4. w8a8_sym_bf16_down    : W8A8 everywhere except ffn_down in bf16
  5. w8a8_sym_bf16_fl2     : W8A8 everywhere except first 2 + last 2 layers in bf16
  6. w8a8_asym_u8s8_all    : asymmetric u8 act [0..255] (per-token) + symmetric s8 weight (per-out-ch) on all blocks
  7. w8a8_asym_u8s8_bf16_attn : asymmetric u8s8 on MLP + PLE projs, attention in bf16
  8. int8_block128_all     : 128x128 block-scaled int8 weight + 1x128 tile int8 act (basal/int8block.py)
  9. fp8_block128_all      : 128x128 block-scaled fp8 weight + 1x128 tile fp8 act (basal/fp8block.py)
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basal.engine import EagerBackend, resolve  # noqa: E402
from basal.gemma4 import text_model  # noqa: E402
from tools.edge.compare import compare_dumps, load_dump  # noqa: E402
from tools.edge.parity_ref import load_prompt_manifest, run_gemma4_backend  # noqa: E402


def _exact_int8_mm(x_i8, w_i8_t):
    """Exact int8 [M, K] @ int8 [K, N] -> int32 [M, N]. Uses torch._int_mm on CUDA (padded to >=32 & mult of 8)."""
    M, K = x_i8.shape
    if x_i8.is_cuda and K % 8 == 0 and w_i8_t.shape[1] % 8 == 0:
        M_pad = max(32, ((M + 7) // 8) * 8)
        if M_pad != M:
            xp = torch.zeros((M_pad, K), dtype=torch.int8, device=x_i8.device)
            xp[:M] = x_i8
            return torch._int_mm(xp, w_i8_t)[:M]
        return torch._int_mm(x_i8.contiguous(), w_i8_t)
    # Exact CPU / fallback via float64 (exact integers up to 2^53)
    return (x_i8.to(torch.float64) @ w_i8_t.to(torch.float64)).to(torch.int32)


class SimW8A8Linear(nn.Module):
    """Exact simulation of oneDNN W8A8 matmul (per-output-channel symmetric s8 weight, per-token dynamic s8/u8 act)."""

    def __init__(self, weight_bf16, asym_act=False):
        super().__init__()
        self.asym_act = asym_act
        wf = weight_bf16.detach().float()
        w_scale = wf.abs().amax(dim=1).clamp(min=1e-12) / 127.0  # [N]
        w_q = (wf / w_scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        # Store transposed contiguous [K, N] for fast torch._int_mm
        self.register_buffer("w_q_t", w_q.t().contiguous())
        self.register_buffer("w_scale", w_scale.contiguous())
        if asym_act:
            # For u8s8: (u - zp) @ W^T = (u_shifted @ W^T) + (128 - zp) * sum_k W_{n,k}
            # where u_shifted = (u - 128) in int8 [-128, 127].
            self.register_buffer("w_col_sum", w_q.to(torch.int32).sum(dim=1))  # [N]

    def forward(self, x):
        orig_shape = x.shape
        orig_dtype = x.dtype
        xf = x.reshape(-1, orig_shape[-1]).float()
        if not self.asym_act:
            x_scale = xf.abs().amax(dim=-1).clamp(min=1e-12) / 127.0  # [M]
            x_q = (xf / x_scale[:, None]).round().clamp(-127, 127).to(torch.int8)
            acc = _exact_int8_mm(x_q, self.w_q_t).float()
            y = acc * (x_scale[:, None] * self.w_scale[None, :])
        else:
            x_min = xf.amin(dim=-1)
            x_max = xf.amax(dim=-1)
            x_scale = (x_max - x_min).clamp(min=1e-12) / 255.0  # [M]
            zp = (-x_min / x_scale).round().clamp(0, 255)  # [M] in [0, 255]
            u = (xf / x_scale[:, None] + zp[:, None]).round().clamp(0, 255)  # [M, K]
            # Shift u into signed int8 [-128, 127]: u_s = u - 128, exact int32 correction = (128 - zp) * w_col_sum
            u_s = (u - 128.0).to(torch.int8)
            acc = _exact_int8_mm(u_s, self.w_q_t).float()
            corr = (128.0 - zp)[:, None] * self.w_col_sum[None, :].float()
            y = (acc + corr) * (x_scale[:, None] * self.w_scale[None, :])
        return y.to(orig_dtype).reshape(*orig_shape[:-1], self.w_scale.shape[0])


def _snapshot_linears(model):
    """Save original bf16 nn.Linear modules of every Gemma 4 layer so we can swap variants cleanly."""
    lm = text_model(model)
    orig = []
    for i, layer in enumerate(lm.layers):
        a, m = layer.self_attn, layer.mlp
        slots = [
            (a, "q_proj", "attn"),
            (a, "k_proj", "attn"),
            (a, "v_proj", "attn"),
            (a, "o_proj", "attn"),
            (m, "gate_proj", "mlp_gu"),
            (m, "up_proj", "mlp_gu"),
            (m, "down_proj", "mlp_down"),
            (layer, "per_layer_input_gate", "ple_proj"),
            (layer, "per_layer_projection", "ple_proj"),
        ]
        for parent, attr, cls_tag in slots:
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear):
                orig.append((i, parent, attr, cls_tag, mod))
    return orig, len(lm.layers)


def _apply_variant(orig_slots, n_layers, variant, dev):
    """Replace selected nn.Linear slots with simulated W8A8 / block-int8 / block-fp8 modules."""
    from basal.fp8block import BlockFP8Linear, fits as fp8_fits, sm90
    from basal.int8block import Int8BlockLinear, build as int8_build, fits as int8_fits

    if variant == "int8_block128_all":
        int8_build()
    elif variant == "fp8_block128_all":
        sm90(dev)

    replaced = 0
    for i, parent, attr, cls_tag, orig_lin in orig_slots:
        keep_bf16 = False
        if variant == "bf16_baseline":
            keep_bf16 = True
        elif variant in ("w8a8_sym_bf16_attn", "w8a8_asym_u8s8_bf16_attn") and cls_tag == "attn":
            keep_bf16 = True
        elif variant == "w8a8_sym_bf16_ple" and cls_tag == "ple_proj":
            keep_bf16 = True
        elif variant == "w8a8_sym_bf16_down" and cls_tag == "mlp_down":
            keep_bf16 = True
        elif variant == "w8a8_sym_bf16_fl2" and (i < 2 or i >= n_layers - 2):
            keep_bf16 = True
        elif variant == "w8a8_sym_bf16_attn_down" and cls_tag in ("attn", "mlp_down"):
            keep_bf16 = True
        elif variant in ("int8_block128_all", "fp8_block128_all") and cls_tag == "ple_proj":
            # Match Gemma4Graph._fp8_block: PLE projs stay bf16 (~110 MB)
            keep_bf16 = True

        if keep_bf16:
            setattr(parent, attr, orig_lin)
            continue

        if variant == "int8_block128_all" and int8_fits(orig_lin):
            setattr(parent, attr, Int8BlockLinear.of(orig_lin))
            replaced += 1
        elif variant == "fp8_block128_all" and fp8_fits(orig_lin):
            setattr(parent, attr, BlockFP8Linear.of(orig_lin))
            replaced += 1
        elif variant.startswith("w8a8_"):
            asym = "asym_u8s8" in variant
            setattr(parent, attr, SimW8A8Linear(orig_lin.weight, asym_act=asym).to(dev))
            replaced += 1
        else:
            setattr(parent, attr, orig_lin)
    return replaced


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-fp32", required=True)
    ap.add_argument("--ref-bf16", required=True)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16",
                    help="activation dtype outside int8 matmuls (bfloat16 or float32)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--variants", default="w8a8_sym_all,w8a8_sym_bf16_attn,w8a8_sym_bf16_ple,w8a8_sym_bf16_down,w8a8_sym_bf16_fl2,w8a8_asym_u8s8_all,w8a8_asym_u8s8_bf16_attn,int8_block128_all,fp8_block128_all")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if args.dtype == "float32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    ref_fp32 = load_dump(args.ref_fp32)
    ref_bf16 = load_dump(args.ref_bf16)
    items = load_prompt_manifest(args.ref_fp32)
    md = resolve(args.model)
    print(f"Loading {md} dtype={args.dtype} on cuda for W8A8 simulation ({len(items)} decisions)...", flush=True)
    backend = EagerBackend(md, dtype=args.dtype, device="cuda", attn="math")
    orig_slots, n_layers = _snapshot_linears(backend.model)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["token_ids"]))
    sorted_items = [items[i] for i in order]
    inv = np.empty(len(items), dtype=np.int64)
    for pos, orig_idx in enumerate(order):
        inv[orig_idx] = pos

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    hdr = (
        f"{'variant':28s} {'rep':>3s} | {'top_bf':>7s} {'m02_bf':>7s} {'dp_bf':>7s} {'max_bf':>7s} | "
        f"{'top_32':>7s} {'m02_32':>7s} {'dp_32':>7s} {'cos_32':>8s} | {'acc_bf (delta [CI])'}"
    )
    print("\n" + hdr)
    print("-" * len(hdr), flush=True)

    results = []
    for var in variants:
        n_rep = _apply_variant(orig_slots, n_layers, var, backend.dev)
        t0 = time.time()
        h_s, z_s, p_s, tw_s = run_gemma4_backend(backend, sorted_items, batch_size=args.batch_size, progress_every=0)
        dt = time.time() - t0
        hidden = h_s[inv]
        probs_all = [p_s[pos] for pos in inv]
        tw_flags = [tw_s[pos] for pos in inv]

        cand = {
            "meta": {"variant": var, "dtype": args.dtype},
            "rows": [
                {
                    "idx": idx, "id": it["id"], "group": it.get("group", it["id"]),
                    "slice": it["slice"], "question_type": it.get("question_type", "choice"),
                    "two_way": bool(tw), "gold": it["gold"], "probs": [float(x) for x in p],
                }
                for idx, (it, p, tw) in enumerate(zip(items, probs_all, tw_flags))
            ],
            "probs": [np.asarray(p, dtype=np.float64) for p in probs_all],
            "hidden": np.asarray(hidden, dtype=np.float64),
            "path": var,
        }
        rep_bf = compare_dumps(ref_bf16, cand, n_boot=2000, seed=0)
        rep_32 = compare_dumps(ref_fp32, cand, n_boot=2000, seed=0)
        ob, o3 = rep_bf["overall"], rep_32["overall"]
        ab = ob["accuracy"]
        # Check whether every gold slice's 95% CI vs bf16 includes 0
        slice_ci_ok = True
        worst_slice = None
        for sl, sdata in rep_bf["slices"].items():
            sa = sdata["accuracy"]
            if sa is not None:
                if sa["ci_high"] < 0.0:
                    slice_ci_ok = False
                if worst_slice is None or sa["delta"] < worst_slice[1]:
                    worst_slice = (sl, sa["delta"], sa["ci_low"], sa["ci_high"])

        print(
            f"{var:28s} {n_rep:3d} | {100*ob['same_top_all']:6.2f}% {100*ob['same_top_margin']:6.2f}% "
            f"{ob['mean_dp']:7.5f} {ob['max_dp']:7.4f} | "
            f"{100*o3['same_top_all']:6.2f}% {100*o3['same_top_margin']:6.2f}% "
            f"{o3['mean_dp']:7.5f} {o3['hidden_cosine']['mean']:8.6f} | "
            f"{100*ab['acc_cand']:5.2f}% ({100*ab['delta']:+5.2f} [{100*ab['ci_low']:+5.2f},{100*ab['ci_high']:+5.2f}]) "
            f"ci_ok={slice_ci_ok} ({dt:.1f}s)",
            flush=True,
        )
        results.append({
            "variant": var,
            "dtype": args.dtype,
            "replaced": n_rep,
            "elapsed_s": round(dt, 2),
            "slice_ci_includes_zero": slice_ci_ok,
            "worst_slice_vs_bf16": worst_slice,
            "vs_bf16": rep_bf,
            "vs_fp32": rep_32,
        })
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Restore originals before next variant to free GPU buffers immediately
        _apply_variant(orig_slots, n_layers, "bf16_baseline", backend.dev)
        torch.cuda.empty_cache()

    del backend
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
