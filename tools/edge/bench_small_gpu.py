#!/usr/bin/env python3
"""Benchmark & verify the 6-8 GB NVIDIA GPU CUDA path (P3) on a memory-capped GPU.

Caps process VRAM via `torch.cuda.set_per_process_memory_fraction(cap_gb / total_gb)` before loading
weights, then runs one configuration (`eager` or `fast` / `fast-nocompile`, bf16 / fp8 / int8, with
`table_offload="on"`) over our full 2,052-decision parity set (including 4k two-way prompts) and
reports:
  - Peak GPU allocated & reserved memory (GiB) — proving it fits inside the 6 GB or 8 GB cap
  - Graph grid & captured graph count (for --mode fast)
  - Quality parity against both fp32 and bf16 two-way references (same top all / margin>=0.2, |dp|, per-slice acc)
  - Single-decision latency (p50 ms) and batched throughput (dec/s)

Run one config per fresh process so set_per_process_memory_fraction and peak memory stats are exact.
"""
import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basal.engine import EagerBackend, GraphBackend, effective_vram_bytes, resolve  # noqa: E402
from tools.edge.compare import compare_dumps, format_report, load_dump  # noqa: E402
from tools.edge.parity_ref import load_prompt_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-fp32", required=True)
    ap.add_argument("--ref-bf16", required=True)
    ap.add_argument("--mode", choices=["eager", "fast", "fast-nocompile"], required=True)
    ap.add_argument("--quant", choices=["none", "fp8", "int8", "int8_w8a16"], default="none")
    ap.add_argument("--cap-gb", type=float, default=6.0, help="VRAM cap in GiB (e.g. 6.0 or 8.0; 0 = uncapped)")
    ap.add_argument("--warm", choices=["on", "off"], default="on", help="capture CUDA graphs for fast modes")
    ap.add_argument("--gemma-attn", default="math", help="math, flex, auto")
    ap.add_argument("--fp8-bf16-layers", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-items", type=int, default=0, help="0 = all 2,052 parity decisions")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required for small-GPU benchmark"
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    total_gib = total_bytes / (1 << 30)
    if args.cap_gb > 0:
        frac = min(1.0, args.cap_gb / total_gib)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    eff_gib = effective_vram_bytes(0) / (1 << 30)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} (total {total_gib:.1f} GiB, cap {eff_gib:.2f} GiB)", flush=True)

    torch.cuda.reset_peak_memory_stats(0)
    quant = None if args.quant == "none" else args.quant
    md = resolve(args.model)
    t_load0 = time.time()
    if args.mode == "eager":
        be = EagerBackend(md, dtype="bfloat16", device="cuda", attn="math", table_offload="on", quant=quant)
    else:
        be = GraphBackend(
            md,
            dtype="bfloat16",
            quant=quant,
            compile=(args.mode == "fast"),
            shared=False,
            warm=(args.warm == "on"),
            gemma_attn=args.gemma_attn,
            fp8_scaling="block" if quant == "fp8" else "auto",
            fp8_bf16_layers=args.fp8_bf16_layers,
            quant_load="cpu" if quant else "gpu",
            table_offload="on",
        )
    t_load = time.time() - t_load0
    alloc_after_load = torch.cuda.memory_allocated(0) / (1 << 30)
    peak_after_load = torch.cuda.max_memory_allocated(0) / (1 << 30)
    res_after_load = torch.cuda.max_memory_reserved(0) / (1 << 30)
    n_graphs = len(getattr(be, "graphs", {}))
    grid_info = {
        "plain_lens": list(getattr(be, "PLAIN_LENS", [])),
        "batches": list(getattr(be, "BATCHES", [])),
        "token_budget": getattr(be, "TOKEN_BUDGET", None),
        "n_graphs": n_graphs,
    }
    print(
        f"Loaded {args.mode} quant={args.quant} in {t_load:.1f}s | "
        f"alloc={alloc_after_load:.2f} GiB peak_alloc={peak_after_load:.2f} GiB "
        f"peak_res={res_after_load:.2f} GiB | graphs={n_graphs}",
        flush=True,
    )

    items = load_prompt_manifest(args.ref_fp32)
    if args.max_items > 0:
        items = items[: args.max_items]
    ref_fp32 = load_dump(args.ref_fp32)
    ref_bf16 = load_dump(args.ref_bf16)
    if args.max_items > 0:
        ref_fp32["rows"] = ref_fp32["rows"][: args.max_items]
        ref_fp32["probs"] = ref_fp32["probs"][: args.max_items]
        ref_fp32["hidden"] = ref_fp32["hidden"][: args.max_items]
        ref_bf16["rows"] = ref_bf16["rows"][: args.max_items]
        ref_bf16["probs"] = ref_bf16["probs"][: args.max_items]
        ref_bf16["hidden"] = ref_bf16["hidden"][: args.max_items]

    # Measure single-decision latency (p50 ms) on 30 bundled items after 5 warmups.
    lat_ms = []
    for i, it in enumerate(items[:35]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        be.run_shared([([it["token_ids"]], [it["code_ids"]])])
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= 5:
            lat_ms.append(dt)
    p50_ms = statistics.median(lat_ms)

    # Full parity evaluation over all items (including 1k, 2k, 4k two-way prompts and >4k boundary!).
    probs_out = []
    t_run0 = time.time()
    bs = args.batch_size
    for s in range(0, len(items), bs):
        batch = items[s: s + bs]
        groups = [([it["token_ids"]], [it["code_ids"]]) for it in batch]
        res = be.run_shared(groups)
        for r in res:
            probs_out.append(r[0])
    torch.cuda.synchronize()
    t_run = time.time() - t_run0
    dec_s = len(items) / max(t_run, 1e-6)

    peak_alloc_gib = torch.cuda.max_memory_allocated(0) / (1 << 30)
    peak_res_gib = torch.cuda.max_memory_reserved(0) / (1 << 30)

    cand = {
        "meta": {"mode": args.mode, "quant": args.quant, "cap_gb": args.cap_gb},
        "rows": [
            {
                "idx": idx, "id": it["id"], "group": it.get("group", it["id"]),
                "slice": it["slice"], "question_type": it.get("question_type", "choice"),
                "two_way": True, "gold": it["gold"], "probs": [float(x) for x in p],
            }
            for idx, (it, p) in enumerate(zip(items, probs_out))
        ],
        "probs": [np.asarray(p, dtype=np.float64) for p in probs_out],
        "hidden": None,
        "path": f"{args.mode}:{args.quant}",
    }
    rep_bf16 = compare_dumps(ref_bf16, cand, n_boot=1000, seed=0)
    rep_fp32 = compare_dumps(ref_fp32, cand, n_boot=1000, seed=0)

    print(
        f"\nPeak alloc: {peak_alloc_gib:.2f} GiB | Peak reserved: {peak_res_gib:.2f} GiB (cap {eff_gib:.2f} GiB)\n"
        f"Latency p50 (bs=1): {p50_ms:.1f} ms | Throughput (bs={bs}): {dec_s:.1f} dec/s ({t_run:.1f}s for {len(items)})\n"
    )
    print("=== vs BF16 reference ===")
    print(format_report(rep_bf16))

    summary = {
        "model": args.model,
        "gpu": gpu_name,
        "cap_gib": round(eff_gib, 3),
        "mode": args.mode,
        "quant": args.quant,
        "warm": args.warm == "on",
        "gemma_attn": args.gemma_attn,
        "fp8_bf16_layers": args.fp8_bf16_layers,
        "load_s": round(t_load, 2),
        "alloc_after_load_gib": round(alloc_after_load, 3),
        "peak_alloc_gib": round(peak_alloc_gib, 3),
        "peak_reserved_gib": round(peak_res_gib, 3),
        "fits_cap": bool(peak_res_gib <= eff_gib + 0.05),
        "grid": grid_info,
        "latency_p50_ms": round(p50_ms, 2),
        "throughput_dec_s": round(dec_s, 2),
        "n_items": len(items),
        "vs_bf16": rep_bf16,
        "vs_fp32": rep_fp32,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    del be
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
