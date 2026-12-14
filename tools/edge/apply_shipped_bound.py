#!/usr/bin/env python3
"""Apply the shipped bf16 calibration file's threshold-bound withdrawals and public metadata hygiene
reproducibly to an edge or quantized calibration file.

For every target error `tg` and decision type `ty` where the input file has a non-null per-type threshold that is
absent or null in `--reference` (the shipped bf16 file for the same model and orders), withdraw `(tg, ty)` using the
exact release bound-withdrawal transform:
  - remove `thresholds[tg]["per_type"][ty]` (so `basal-serve` defers that type at `tg`);
  - remove the now-stale `gates["automated_at"][tg]` and `gates["automated_error"][tg]` entries.

Always normalizes `certified_on` in the shipped output to `CANONICAL_CERTIFIED_ON` (matching the shipped 2.0
`CALIBRATION.json` and omitting internal split row counts) and verifies the shipped JSON with `check_ship_cal`.

When `--internal` is given, records a provenance entry in the internal file (preserving full row counts there, never
in the shipped output).

Also supports standalone verification:
    python3 tools/edge/apply_shipped_bound.py --check FILE_OR_DIR [...]
"""
import argparse
import json
import re
import sys
from pathlib import Path

CANONICAL_CERTIFIED_ON = "CERT split of fitted_on.data (30% by group)"

_SCAN_SKIP_PATHS = frozenset({
    "fitted_on.model_content",
    "fitted_on.model_weights",
    "fitted_on.date",
    "fitted_on.tool",
})
_DIGIT_RUN_RE = re.compile(r"\d{3,}")
_FORBIDDEN_WORD_RE = re.compile(r"rows|split|jsonl|path", re.IGNORECASE)


def _walk_strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            yield from _walk_strings(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def check_ship_cal(cal, label="<cal>"):
    """Return a list of hygiene problems in a shippable calibration dict ([] = clean)."""
    problems = []
    cert = cal.get("certified_on")
    if cert != CANONICAL_CERTIFIED_ON:
        problems.append(
            f"{label}: certified_on={cert!r} != expected {CANONICAL_CERTIFIED_ON!r}"
        )
    for path, val in _walk_strings(cal):
        if path in _SCAN_SKIP_PATHS:
            continue
        if _DIGIT_RUN_RE.search(val):
            problems.append(
                f"{label}: {path} contains 3+ consecutive digits: {val!r}"
            )
        if path == "certified_on" and val == CANONICAL_CERTIFIED_ON:
            continue
        if _FORBIDDEN_WORD_RE.search(val):
            problems.append(
                f"{label}: {path} contains forbidden token (rows/split/jsonl/path): {val!r}"
            )
    return problems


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
    out["certified_on"] = CANONICAL_CERTIFIED_ON
    return out, withdrawn


def _check_paths(paths):
    problems = []
    for raw in paths:
        p = Path(raw)
        files = sorted(p.glob("CALIBRATION*.json")) if p.is_dir() else [p]
        for f in files:
            if ".internal." in f.name:
                problems.append(f"{f}: internal calibration file must not be in ship directory")
                continue
            cal = json.loads(f.read_text(encoding="utf-8"))
            problems.extend(check_ship_cal(cal, str(f)))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", nargs="+", default=None, help="Verify shipped calibration JSON file(s) or dir(s)")
    ap.add_argument("--reference", default=None, help="Shipped bf16 CALIBRATION[.o2].json for the same model/orders")
    ap.add_argument("--in", dest="inp", default=None, help="Input slimmed calibration JSON")
    ap.add_argument("--out", default=None, help="Output slimmed calibration JSON")
    ap.add_argument("--internal", default=None, help="Optional .internal.json file to record withdrawal provenance")
    ap.add_argument("--note", default=None, help="Provenance note to record in --internal when entries are withdrawn")
    a = ap.parse_args(argv)

    if a.check is not None:
        problems = _check_paths(a.check)
        for prob in problems:
            print(prob, file=sys.stderr)
        print(f"ship_guard: {len(problems)} problem(s)")
        return 1 if problems else 0

    if not (a.reference and a.inp and a.out):
        ap.error("--reference, --in, and --out are required unless --check is used")

    cal = json.loads(Path(a.inp).read_text(encoding="utf-8"))
    ref = json.loads(Path(a.reference).read_text(encoding="utf-8"))
    updated, withdrawn = apply_shipped_bound(cal, ref)
    problems = check_ship_cal(updated, a.out)
    if problems:
        for prob in problems:
            print(prob, file=sys.stderr)
        return 1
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
