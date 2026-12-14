#!/usr/bin/env python3
"""Compare a candidate edge readout dump against a parity reference dump.

Usage:
    python tools/edge/compare.py <ref> <candidate> [--json out.json] [--boot 2000] [--seed 0]
                                 [--gate none|runtime|quant]

<ref> and <candidate> may be either:
  - a directory containing manifest.jsonl and (optionally) tensors.npz / meta.json
  - a .jsonl manifest file (with paired tensors.npz or <stem>.npz if present)

Prints:
  - hidden-state cosine similarity (mean, min, p01) when both dumps provide hidden states
  - same top option (all decisions, and where reference margin = p1 - p2 >= 0.2)
  - mean and max |dp| (per decision: max_k |p_cand[k] - p_ref[k]|)
  - accuracy per slice (and overall) with paired 95% bootstrap confidence interval over groups
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def _resolve_dump(path_str):
    p = Path(path_str)
    if p.is_dir():
        manifest = p / "manifest.jsonl"
        npz = p / "tensors.npz"
        meta = p / "meta.json"
    else:
        manifest = p
        cand_npz = p.with_suffix(".npz")
        npz = cand_npz if cand_npz.exists() else p.parent / "tensors.npz"
        meta = p.parent / "meta.json"
    if not manifest.exists():
        raise FileNotFoundError(f"manifest not found: {manifest}")
    return manifest, npz if npz.exists() else None, meta if meta.exists() else None


def load_dump(path_str):
    manifest_path, npz_path, meta_path = _resolve_dump(path_str)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path else {}
    rows = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    hidden = None
    npz_probs = None
    npz_num_opts = None
    if npz_path is not None:
        z = np.load(npz_path)
        if "hidden" in z:
            hidden = np.asarray(z["hidden"], dtype=np.float64)
        if "probs" in z:
            npz_probs = np.asarray(z["probs"], dtype=np.float64)
        if "num_options" in z:
            npz_num_opts = np.asarray(z["num_options"], dtype=np.int32)
    probs = []
    for i, r in enumerate(rows):
        if "probs" in r and r["probs"] is not None:
            probs.append(np.asarray(r["probs"], dtype=np.float64))
        elif npz_probs is not None:
            k = int(npz_num_opts[i]) if npz_num_opts is not None else len(r["code_ids"])
            probs.append(npz_probs[i, :k])
        else:
            raise ValueError(f"{manifest_path}: row {i} ({r.get('id')}) has no probs")
    return {"meta": meta, "rows": rows, "probs": probs, "hidden": hidden, "path": str(path_str)}


def _margin(p):
    if len(p) < 2:
        return 1.0
    s = np.sort(p)
    return float(s[-1] - s[-2])


def paired_bootstrap_acc(ref_hits, cand_hits, groups, n_boot=2000, seed=0):
    """Paired bootstrap CI for (acc_cand - acc_ref) resampled over groups (e.g. cases / requests)."""
    n = len(ref_hits)
    if n == 0:
        return None
    acc_ref = float(np.mean(ref_hits))
    acc_cand = float(np.mean(cand_hits))
    delta = acc_cand - acc_ref

    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    g_keys = sorted(by_g)
    G = len(g_keys)
    g_cnt = np.array([len(by_g[g]) for g in g_keys], dtype=np.float64)
    g_diff = np.array([sum(cand_hits[i] - ref_hits[i] for i in by_g[g]) for g in g_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    boot_deltas = g_diff[idx].sum(axis=1) / g_cnt[idx].sum(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n": n,
        "groups": G,
        "acc_ref": acc_ref,
        "acc_cand": acc_cand,
        "delta": delta,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def _cosine_stats(h_ref, h_cand, indices):
    if h_ref is None or h_cand is None or not indices:
        return None
    a = h_ref[indices]
    b = h_cand[indices]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = na * nb
    bad = ~np.isfinite(denom) | (denom == 0)
    cos = np.where(bad, np.nan, np.sum(a * b, axis=1) / np.where(bad, 1.0, denom))
    cos = np.clip(cos, -1.0, 1.0)
    if np.any(np.isnan(cos)):
        return {
            "mean": float("nan"),
            "min": float("nan"),
            "p01": float("nan"),
            "n_nan": int(np.sum(np.isnan(cos))),
        }
    return {
        "mean": float(np.mean(cos)),
        "min": float(np.min(cos)),
        "p01": float(np.percentile(cos, 1)),
        "n_nan": 0,
    }


def compare_dumps(ref, cand, margin_thresh=0.2, n_boot=2000, seed=0):
    """Compute full parity metrics comparing cand against ref."""
    cand_by_id = {r["id"]: i for i, r in enumerate(cand["rows"])}
    pairs = []
    missing = []
    for ri, rrow in enumerate(ref["rows"]):
        cid = cand_by_id.get(rrow["id"])
        if cid is None:
            missing.append(rrow["id"])
            continue
        pairs.append((ri, cid))
    if missing:
        raise ValueError(f"candidate missing {len(missing)} reference decisions (first: {missing[:3]})")
    if not pairs:
        raise ValueError("no decisions to compare")

    # Align arrays by reference order.
    r_idx = [ri for ri, _ in pairs]
    c_idx = [ci for _, ci in pairs]
    h_ref = ref["hidden"][r_idx] if ref["hidden"] is not None else None
    h_cand = cand["hidden"][c_idx] if cand["hidden"] is not None else None

    agree_all = []
    margin_mask = []
    dps = []
    ref_hits = []
    cand_hits = []
    golds = []
    slices = []
    groups = []
    two_ways = []
    worst_items = []

    for pos, (ri, ci) in enumerate(pairs):
        rrow = ref["rows"][ri]
        pr = ref["probs"][ri]
        pc = cand["probs"][ci]
        if len(pr) != len(pc):
            raise ValueError(f"{rrow['id']}: option count mismatch ({len(pr)} vs {len(pc)})")
        finite = bool(np.all(np.isfinite(pr)) and np.all(np.isfinite(pc)))
        if not finite:
            dp = 1.0
            same = False
            m = _margin(pr) if np.all(np.isfinite(pr)) else 0.0
            top_r = int(np.argmax(pr)) if np.all(np.isfinite(pr)) else -1
            top_c = -1
        else:
            dp = float(np.max(np.abs(pc - pr)))
            top_r = int(np.argmax(pr))
            top_c = int(np.argmax(pc))
            same = top_r == top_c
            m = _margin(pr)
        agree_all.append(same)
        margin_mask.append(m >= margin_thresh)
        dps.append(dp)
        gold = rrow.get("gold")
        golds.append(gold)
        ref_hits.append(int(top_r == gold) if gold is not None else None)
        cand_hits.append(int(top_c == gold) if gold is not None else None)
        slices.append(rrow["slice"])
        groups.append(rrow.get("group", rrow["id"]))
        two_ways.append(bool(rrow.get("two_way", True)))
        worst_items.append((dp, rrow["id"], rrow["slice"], m, same))

    def _summarize(idxs):
        n = len(idxs)
        ag = [agree_all[i] for i in idxs]
        ag_m = [agree_all[i] for i in idxs if margin_mask[i]]
        dp_s = [dps[i] for i in idxs]
        cos = _cosine_stats(h_ref, h_cand, idxs)

        g_idxs = [i for i in idxs if golds[i] is not None]
        acc = paired_bootstrap_acc(
            [ref_hits[i] for i in g_idxs],
            [cand_hits[i] for i in g_idxs],
            [groups[i] for i in g_idxs],
            n_boot=n_boot,
            seed=seed,
        )
        return {
            "n": n,
            "same_top_all": float(np.mean(ag)) if n else float("nan"),
            "same_top_all_count": f"{sum(ag)}/{n}",
            "same_top_margin": float(np.mean(ag_m)) if ag_m else float("nan"),
            "same_top_margin_count": f"{sum(ag_m)}/{len(ag_m)}",
            "n_margin": len(ag_m),
            "mean_dp": float(np.mean(dp_s)) if n else float("nan"),
            "p99_dp": float(np.percentile(dp_s, 99)) if n else float("nan"),
            "max_dp": float(np.max(dp_s)) if n else float("nan"),
            "hidden_cosine": cos,
            "accuracy": acc,
        }

    all_idxs = list(range(len(pairs)))
    by_slice = defaultdict(list)
    for i, sl in enumerate(slices):
        by_slice[sl].append(i)

    worst_items.sort(key=lambda x: x[0], reverse=True)
    return {
        "ref": ref["path"],
        "candidate": cand["path"],
        "ref_meta": ref["meta"],
        "cand_meta": cand["meta"],
        "margin_threshold": margin_thresh,
        "overall": _summarize(all_idxs),
        "two_way_only": _summarize([i for i in all_idxs if two_ways[i]]),
        "one_way_only": _summarize([i for i in all_idxs if not two_ways[i]]) if any(not x for x in two_ways) else None,
        "slices": {sl: _summarize(by_slice[sl]) for sl in sorted(by_slice)},
        "worst_dp": [
            {"id": wid, "slice": wsl, "dp": wdp, "ref_margin": wm, "same_top": ws}
            for wdp, wid, wsl, wm, ws in worst_items[:5]
        ],
    }


def format_report(rep):
    lines = []
    ov = rep["overall"]
    mt = rep["margin_threshold"]
    lines.append(f"Reference: {rep['ref']}")
    lines.append(f"Candidate: {rep['candidate']}")
    lines.append(f"Decisions: {ov['n']} (margin >= {mt:.2f}: {ov['n_margin']})")
    lines.append("")
    if ov["hidden_cosine"] is not None:
        c = ov["hidden_cosine"]
        lines.append(
            f"Hidden-state cosine : mean={c['mean']:.6f}  min={c['min']:.6f}  p01={c['p01']:.6f}"
            + (f"  (nan={c['n_nan']})" if c["n_nan"] else "")
        )
    else:
        lines.append("Hidden-state cosine : n/a (not present in both dumps)")
    lines.append(
        f"Same top option     : all={100.0 * ov['same_top_all']:.2f}% ({ov['same_top_all_count']})  "
        f"margin>={mt:.2f}={100.0 * ov['same_top_margin']:.2f}% ({ov['same_top_margin_count']})"
    )
    lines.append(
        f"|dp| (max per dec)  : mean={ov['mean_dp']:.5f}  p99={ov['p99_dp']:.5f}  max={ov['max_dp']:.5f}"
    )
    if ov["accuracy"] is not None:
        a = ov["accuracy"]
        lines.append(
            f"Accuracy (all gold) : ref={100.0 * a['acc_ref']:.2f}%  cand={100.0 * a['acc_cand']:.2f}%  "
            f"delta={100.0 * a['delta']:+.2f} pt  95% CI [{100.0 * a['ci_low']:+.2f}, {100.0 * a['ci_high']:+.2f}] pt "
            f"(n={a['n']}, groups={a['groups']})"
        )
    lines.append("")
    header = (
        f"{'slice':30s} {'n':>5s} {'cos_mean':>9s} {'cos_min':>9s} {'top_all':>8s} "
        f"{'top_m02':>8s} {'mean_dp':>8s} {'max_dp':>8s} {'acc_ref':>8s} {'acc_cnd':>8s} {'delta [95% CI]':>22s}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for sl, s in rep["slices"].items():
        cos = s["hidden_cosine"]
        cm = f"{cos['mean']:.6f}" if cos else "   n/a   "
        cn = f"{cos['min']:.6f}" if cos else "   n/a   "
        tm = f"{100.0 * s['same_top_margin']:7.2f}%" if not math.isnan(s["same_top_margin"]) else "   n/a  "
        acc = s["accuracy"]
        if acc is not None:
            ar = f"{100.0 * acc['acc_ref']:7.2f}%"
            ac = f"{100.0 * acc['acc_cand']:7.2f}%"
            ad = f"{100.0 * acc['delta']:+5.2f} [{100.0 * acc['ci_low']:+5.2f},{100.0 * acc['ci_high']:+5.2f}]"
        else:
            ar = ac = "   n/a  "
            ad = "         n/a          "
        lines.append(
            f"{sl:30s} {s['n']:5d} {cm:>9s} {cn:>9s} {100.0 * s['same_top_all']:7.2f}% "
            f"{tm:>8s} {s['mean_dp']:8.5f} {s['max_dp']:8.5f} {ar:>8s} {ac:>8s} {ad:>22s}"
        )
    if rep["one_way_only"] is not None:
        ow = rep["one_way_only"]
        lines.append("")
        lines.append(
            f"One-way boundary rows (n={ow['n']}): top_all={100.0 * ow['same_top_all']:.2f}% "
            f"mean_dp={ow['mean_dp']:.5f} max_dp={ow['max_dp']:.5f}"
            + (f" cos_min={ow['hidden_cosine']['min']:.6f}" if ow["hidden_cosine"] else "")
        )
    return "\n".join(lines)


def check_gate(rep, gate):
    """Evaluate runtime or pre-calibration quantization gate. Returns (ok, list_of_failures)."""
    ov = rep["overall"]
    fails = []
    if gate == "runtime":
        # Tracking issue #1305: hidden cosine >= 0.9999, same top >= 99.8%, mean |dp| <= 0.005
        if ov["hidden_cosine"] is not None and ov["hidden_cosine"]["mean"] < 0.9999:
            fails.append(f"hidden cosine mean {ov['hidden_cosine']['mean']:.6f} < 0.9999")
        if ov["same_top_all"] < 0.998:
            fails.append(f"same_top_all {ov['same_top_all']:.4f} < 0.998")
        if ov["mean_dp"] > 0.005:
            fails.append(f"mean_dp {ov['mean_dp']:.5f} > 0.005")
    elif gate == "quant":
        # Pre-calibration bar (#1301): >= 99% same top answer and >= 99.9% at margin >= 0.2
        if ov["same_top_all"] < 0.99:
            fails.append(f"same_top_all {ov['same_top_all']:.4f} < 0.99")
        if ov["same_top_margin"] < 0.999:
            fails.append(f"same_top_margin {ov['same_top_margin']:.4f} < 0.999")
    return len(fails) == 0, fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", help="reference dump dir or manifest.jsonl")
    ap.add_argument("candidate", help="candidate dump dir or manifest.jsonl")
    ap.add_argument("--margin", type=float, default=0.2, help="margin threshold (default: 0.2)")
    ap.add_argument("--boot", type=int, default=2000, help="paired bootstrap resamples (default: 2000)")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed (default: 0)")
    ap.add_argument("--json", help="write full JSON report to this path")
    ap.add_argument("--gate", choices=["none", "runtime", "quant"], default="none")
    args = ap.parse_args()

    ref = load_dump(args.ref)
    cand = load_dump(args.candidate)
    rep = compare_dumps(ref, cand, margin_thresh=args.margin, n_boot=args.boot, seed=args.seed)
    print(format_report(rep))

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.gate != "none":
        ok, fails = check_gate(rep, args.gate)
        if ok:
            print(f"\nGATE ({args.gate}): PASS")
            return 0
        print(f"\nGATE ({args.gate}): FAIL — " + "; ".join(fails))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
