#!/usr/bin/env python3
"""Apply the shipped bf16 calibration file's threshold-bound withdrawals reproducibly to an edge or quantized
calibration file.

For every target error `tg` and decision type `ty` where the input file has a non-null per-type threshold that is
absent or null in `--reference` (the shipped bf16 file for the same model and orders), withdraw `(tg, ty)` using the
exact release bound-withdrawal transform:
  - remove `thresholds[tg]["per_type"][ty]` (so `basal-serve` defers that type at `tg`);
  - remove the now-stale `gates["automated_at"][tg]` and `gates["automated_error"][tg]` entries.

When `--internal` is given, records a provenance entry in the internal file (never in the shipped output).
"""
import argparse
import json
import sys
from pathlib import Path


def apply_shipped_bound(cal, ref):
    """Return `(updated_cal, withdrawn)` where `withdrawn` is a list of `(target, prim, old_confidence)`."""
    out = json.loads(json.dumps(cal))
    withdrawn = []
    ref_thr = ref.get("thresholds") or {}
    for tg, entry in sorted((out.get("thresholds") or {}).items(), key=lambda kv: float(kv[0])):
        per = entry.get("per_type") or {}
        ref_per = (ref_thr.get(tg) or {}).get("per_type") or {}
        for ty in sorted(list(per)):
            conf = (per.get(ty) or {}).get("confidence")
            if conf is None:
                continue
            ref_conf = (ref_per.get(ty) or {}).get("confidence")
            if ref_conf is None:
                withdrawn.append((tg, ty, conf))
                del per[ty]
                gates = out.get("gates") or {}
                for gk in ("automated_at", "automated_error"):
                    if isinstance(gates.get(gk), dict) and tg in gates[gk]:
                        del gates[gk][tg]
    return out, withdrawn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="Shipped bf16 CALIBRATION[.o2].json for the same model/orders")
    ap.add_argument("--in", dest="inp", required=True, help="Input slimmed calibration JSON")
    ap.add_argument("--out", required=True, help="Output slimmed calibration JSON")
    ap.add_argument("--internal", default=None, help="Optional .internal.json file to record withdrawal provenance")
    ap.add_argument("--note", default=None, help="Provenance note to record in --internal when entries are withdrawn")
    a = ap.parse_args(argv)

    cal = json.loads(Path(a.inp).read_text(encoding="utf-8"))
    ref = json.loads(Path(a.reference).read_text(encoding="utf-8"))
    updated, withdrawn = apply_shipped_bound(cal, ref)
    Path(a.out).write_text(json.dumps(updated, indent=1) + "\n", encoding="utf-8")

    for tg, ty, conf in withdrawn:
        print(f"WITHDRAW {tg} {ty} {conf:.4f} (absent/null in reference {Path(a.reference).name})")
    kept = sum(
        1
        for entry in (updated.get("thresholds") or {}).values()
        for v in (entry.get("per_type") or {}).values()
        if (v or {}).get("confidence") is not None
    )
    print(f"SHIPPED_BOUND {kept} kept, {len(withdrawn)} withdrawn -> {a.out}")

    if a.internal:
        ip = Path(a.internal)
        idata = json.loads(ip.read_text(encoding="utf-8"))
        idata["shipped_bound_carryover"] = {
            "reference": Path(a.reference).name,
            "withdrawn": [{"target": tg, "type": ty, "confidence": conf} for tg, ty, conf in withdrawn],
            "note": a.note or "Carried over shipped bf16 release-step bound withdrawals.",
        }
        ip.write_text(json.dumps(idata, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
