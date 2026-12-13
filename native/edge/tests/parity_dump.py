#!/usr/bin/env python3
"""Replay a public parity_ref.py manifest through the native Gemma 4 runtime.

    python native/edge/tests/parity_dump.py ref nano.gguf --lib build/libbasal_edge.so --out candidate
    python tools/edge/compare.py ref candidate --gate runtime

Requires NumPy. Each forward uses the exact tokens and reading direction of one
decision. The output contains uncalibrated logits and probabilities in the
manifest and fp32 readouts in tensors.npz, in the original order.
"""
import argparse
import ctypes as C
import json
import os
import time
from pathlib import Path

import numpy as np

from test_forward import Params, bind


def read_prompts(ref):
    meta = json.loads((ref / "meta.json").read_text(encoding="utf-8"))
    rows = []
    with (ref / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["slice"] not in ("bundled", "synth_long") and not row["slice"].startswith("td_"):
                raise ValueError(f"expected a public parity_ref.py slice, got {row['slice']!r}")
            length = len(row["token_ids"])
            if (not isinstance(row["two_way"], bool) or not row["code_ids"] or
                    not 1 <= length <= (4096 if row["two_way"] else 8192) or row["readout_index"] != length - 1):
                raise ValueError(f"invalid Gemma 4 prompt or readout for {row['id']}")
            rows.append(row)
    if not rows or len(rows) != meta["num_decisions"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected a complete reference with unique decision IDs")
    return meta, rows


def replay(args, meta, rows):
    longest = max(len(row["token_ids"]) for row in rows)
    capacity = args.max_batch_tokens or max(4096, longest)
    if capacity < longest:
        raise ValueError(f"longest prompt has {longest} tokens, exceeding --max-batch-tokens {capacity}")
    cap = float(meta["softcap"])
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("expected a positive logit softcap")
    lib = bind(args.lib)
    err, desc = C.create_string_buffer(1024), C.create_string_buffer(1024)
    params = Params(args.device.encode(), args.threads, args.gpu_budget_mb, 1, capacity)
    model = lib.basal_edge_load(os.fsencode(args.model), C.byref(params), err, len(err))
    if not model:
        raise RuntimeError(err.value.decode())
    try:
        width, vocab = C.c_int(), C.c_int()
        if lib.basal_edge_info(model, C.byref(width), None, C.byref(vocab), desc, len(desc)):
            raise RuntimeError("basal_edge_info failed")
        if width.value != meta["hidden_size"]:
            raise ValueError(f"GGUF hidden size {width.value} differs from reference {meta['hidden_size']}")
        print(desc.value.decode(), flush=True)
        for row in rows:
            for ids in (row["token_ids"], row["code_ids"]):
                if any(type(t) is not int or not 0 <= t < vocab.value for t in ids):
                    raise ValueError(f"invalid token or code ID in {row['id']}")
        codes = np.array(sorted({t for row in rows for t in row["code_ids"]}), dtype=np.int32)
        head = np.empty((len(codes), width.value), np.float32)
        if lib.basal_edge_head_rows(model, codes, len(codes), head):
            raise RuntimeError("basal_edge_head_rows failed")
        hidden = np.empty((len(rows), width.value), np.float32)
        start = time.perf_counter()
        for i, row in enumerate(rows):
            tokens = np.array(row["token_ids"], np.int32)
            length = np.array([tokens.size], np.int32)
            direction = np.array([row["two_way"]], np.uint8)
            if lib.basal_edge_forward(model, tokens, length, direction, 1, hidden[i], err, len(err)):
                raise RuntimeError(f"{row['id']}: {err.value.decode()}")
            weights = head[np.searchsorted(codes, row["code_ids"])]
            raw = np.einsum("i,ji->j", hidden[i], weights)
            if not np.isfinite(hidden[i]).all() or not np.isfinite(raw).all():
                raise ValueError(f"non-finite output for {row['id']}")
            logits = cap * np.tanh(raw / cap)
            exp = np.exp(logits - logits.max())
            row.update(probs=(exp / exp.sum()).tolist(), logits=logits.tolist())
            if (i + 1) % 100 == 0 or i + 1 == len(rows):
                print(f"[{i + 1}/{len(rows)}] {time.perf_counter() - start:.1f}s", flush=True)
        details = dict(model=args.model.name, device=args.device, backend=desc.value.decode(), threads=args.threads,
                       gpu_budget_mb=args.gpu_budget_mb, max_batch_tokens=capacity, softcap=cap,
                       num_decisions=len(rows), hidden_size=width.value, elapsed_s=time.perf_counter() - start)
        return hidden, details
    finally:
        lib.basal_edge_free(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ref", type=Path, help="directory produced by tools/edge/parity_ref.py")
    parser.add_argument("model", type=Path, help="nano or mini GGUF")
    parser.add_argument("--lib", required=True, type=Path, help="basal_edge shared library")
    parser.add_argument("--out", required=True, type=Path, help="new candidate dump directory")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "metal", "vulkan", "cuda"])
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, 0 selects physical cores")
    parser.add_argument("--gpu-budget-mb", type=int, default=0, help="GPU memory cap in MiB")
    parser.add_argument("--max-batch-tokens", type=int, help="defaults to 4096 or the longest causal prompt if larger")
    args = parser.parse_args()
    if args.threads < 0 or args.gpu_budget_mb < 0 or (args.max_batch_tokens is not None and args.max_batch_tokens < 1):
        parser.error("threads and GPU budget must be nonnegative and token capacity must be positive")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    meta, rows = read_prompts(args.ref)
    hidden, details = replay(args, meta, rows)
    args.out.mkdir(parents=True)
    np.savez(args.out / "tensors.npz", hidden=hidden)
    with (args.out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for row in rows:
            manifest.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (args.out / "meta.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
