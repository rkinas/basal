#!/usr/bin/env python3
"""Evaluate quantized GGUF tiers via stock one-way llama.cpp vs two-way reading on 200 stratified gold decisions.

Selects a deterministic 200-decision stratified slice from the 2,052-decision parity set:
  - all 44 bundled examples
  - 39 decisions from each of the 4 LocalLLaMA/typed-decisions test workflows (44 + 4*39 = 200 gold decisions)

Runs stock one-way llama.cpp (`llama_oneway_eval`, compiled against libllama.so) on each GGUF and compares against:
  1. Two-way fp32 parity reference on the same 200 decisions
  2. Two-way bf16 parity reference on the same 200 decisions
  3. (Optional) Two-way same-tier GGUF probabilities on the same 200 decisions, isolating the exact two-way gain
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.edge.compare import compare_dumps, format_report, load_dump  # noqa: E402
from tools.edge.parity_ref import load_prompt_manifest  # noqa: E402


TD_SLICES = (
    "td_agent_trace_observability",
    "td_customer_service",
    "td_invoice_processing",
    "td_security_incidents",
)


def select_200_indices(rows: list[dict]) -> list[int]:
    """Deterministic stratified 200 gold decisions: all 44 bundled + 39 from each of the 4 typed-decisions slices."""
    by_slice = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("gold") is not None:
            by_slice[r["slice"]].append(i)
    picked = list(by_slice["bundled"])  # 44
    for sl in TD_SLICES:
        picked.extend(by_slice[sl][:39])
    assert len(picked) == 200, f"expected 200 decisions, got {len(picked)}"
    return picked


def slice_dump(dump: dict, idxs: list[int]) -> dict:
    return {
        "meta": dump["meta"],
        "rows": [dump["rows"][i] for i in idxs],
        "probs": [dump["probs"][i] for i in idxs],
        "hidden": dump["hidden"][idxs] if dump.get("hidden") is not None else None,
        "path": dump["path"],
    }


def run_llama_oneway(binary: str, gguf: str, items: list[dict], idxs: list[int], threads: int, n_ctx: int = 4096) -> tuple[list[np.ndarray], float]:
    with tempfile.TemporaryDirectory(prefix="llama_ow_") as td:
        in_p = Path(td) / "prompts.txt"
        out_p = Path(td) / "probs.txt"
        with in_p.open("w", encoding="utf-8") as f:
            for k, i in enumerate(idxs):
                it = items[i]
                toks = it["token_ids"]
                codes = it["code_ids"]
                f.write(f"{k} {len(toks)} " + " ".join(map(str, toks)) + f" {len(codes)} " + " ".join(map(str, codes)) + "\n")
        t0 = time.time()
        subprocess.run(
            [binary, "--model", gguf, "--in", str(in_p), "--out", str(out_p),
             "--threads", str(threads), "--n-ctx", str(n_ctx), "--n-batch", "2048"],
            check=True,
        )
        dt = time.time() - t0
        probs = [None] * len(idxs)
        for line in out_p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            k = int(parts[0])
            probs[k] = np.asarray([float(x) for x in parts[1:]], dtype=np.float64)
        assert all(p is not None for p in probs), "missing probability rows from llama_oneway_eval"
        return probs, dt


def make_cand(ref_sub: dict, probs: list[np.ndarray], label: str) -> dict:
    rows = []
    for r, p in zip(ref_sub["rows"], probs):
        nr = dict(r)
        nr["probs"] = [float(x) for x in p]
        rows.append(nr)
    return {"meta": {"label": label}, "rows": rows, "probs": probs, "hidden": None, "path": label}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--binary", required=True, help="Compiled llama_oneway_eval binary")
    ap.add_argument("--ref-fp32", required=True)
    ap.add_argument("--ref-bf16", required=True)
    ap.add_argument("--ggufs", nargs="+", required=True, help="name=path pairs, e.g. nano-tier1=/path/to/nano-tier1.gguf")
    ap.add_argument("--twoway-probs-dir", default=None, help="Optional dir with <name>.twoway.npz for exact same-GGUF two-way comparison")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ref_fp32 = load_dump(args.ref_fp32)
    ref_bf16 = load_dump(args.ref_bf16)
    items = load_prompt_manifest(args.ref_fp32)
    idxs = select_200_indices(ref_fp32["rows"])

    ref32_200 = slice_dump(ref_fp32, idxs)
    ref16_200 = slice_dump(ref_bf16, idxs)

    summary = []
    print(f"Evaluating {len(args.ggufs)} GGUFs on {len(idxs)} stratified gold decisions (44 bundled + 4x39 typed-decisions)...", flush=True)
    for spec in args.ggufs:
        name, _, gpath = spec.partition("=")
        print(f"\n=== {name} ({gpath}) ===", flush=True)
        probs_ow, dt = run_llama_oneway(args.binary, gpath, items, idxs, threads=args.threads)
        cand_ow = make_cand(ref32_200, probs_ow, f"{name}:oneway-llamacpp")

        vs_fp32 = compare_dumps(ref32_200, cand_ow, n_boot=2000, seed=0)
        vs_bf16 = compare_dumps(ref16_200, cand_ow, n_boot=2000, seed=0)
        entry = {
            "name": name,
            "gguf": gpath,
            "n_decisions": len(idxs),
            "elapsed_s": round(dt, 2),
            "ms_per_decision": round(1000.0 * dt / len(idxs), 1),
            "oneway_vs_twoway_fp32": vs_fp32,
            "oneway_vs_twoway_bf16": vs_bf16,
            "probs": [[float(x) for x in p] for p in probs_ow],
        }
        print(f"Finished {name} in {dt:.1f}s ({entry['ms_per_decision']:.1f} ms/dec)", flush=True)
        print("--- One-way llama.cpp vs Two-way BF16 (200 dec) ---")
        print(format_report(vs_bf16))

        if args.twoway_probs_dir:
            tw_p = Path(args.twoway_probs_dir) / f"{name}.twoway.json"
            if tw_p.exists():
                tw_raw = json.loads(tw_p.read_text(encoding="utf-8"))
                tw_probs = [np.asarray(p, dtype=np.float64) for p in tw_raw["probs"]]
                cand_tw = make_cand(ref32_200, tw_probs, f"{name}:twoway")
                # Reference = one-way, Candidate = two-way -> delta > 0 means two-way adds accuracy over one-way!
                tw_over_ow = compare_dumps(cand_ow, cand_tw, n_boot=2000, seed=0)
                entry["twoway_gain_over_oneway_same_gguf"] = tw_over_ow
                print("--- Exact Two-way gain over One-way llama.cpp on SAME GGUF (200 dec) ---")
                print(format_report(tw_over_ow))

        summary.append(entry)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
