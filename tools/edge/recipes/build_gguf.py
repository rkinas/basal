#!/usr/bin/env python3
"""Rebuild any edge GGUF tier reproducibly from its JSON recipe, F16 GGUF, and two-way imatrix."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def build_command(recipe: dict, llama_quantize: str, f16_gguf: str, imatrix: str, out_gguf: str, threads: int) -> list[str]:
    cmd = [llama_quantize, "--imatrix", imatrix]
    for pattern, qtype in recipe["tensor_types"]:
        cmd.extend(["--tensor-type", f"{pattern}={qtype}"])
    cmd.extend([f16_gguf, out_gguf, recipe["default_type"], str(threads)])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", required=True, help="Path to tools/edge/recipes/<tier>.json")
    ap.add_argument("--llama-quantize", default="llama-quantize")
    ap.add_argument("--f16-gguf", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    cmd = build_command(recipe, args.llama_quantize, args.f16_gguf, args.imatrix, args.out, args.threads)
    print(" ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
