#!/usr/bin/env python3
"""Collect a two-way importance matrix (llama.cpp legacy .dat format) for Gemma 4 edge models.

Runs the engine's own two-way eager forward (basal.gemma4.Gemma4Forward) with forward pre-hooks on
every linear projection over rendered calibration prompts drawn ONLY from non-test public sources:
  - LocalLLaMA/typed-decisions TRAIN split (all/train-00000-of-00001.parquet)
  - basal/examples/labelled_tickets.jsonl (not in the parity test set)
  - synthetic Polish & English decision prompts (distinct seeds from parity synth_long)

Never reads any test split or hidden benchmark.

Output: llama.cpp legacy imatrix binary (.dat) directly usable with `llama-quantize --imatrix`.
"""
import argparse
import gc
import json
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from basal.engine import EagerBackend, resolve
from basal.gemma4 import text_model
from basal.prompt import letter_ids, model_format, model_layout, render
from basal.server import to_items

_CAL_PL = (
    "Raport operacyjny z realizacji zamówienia publicznego i obsługi reklamacji klientów. "
    "Dział rozliczeń zweryfikował faktury korygujące, terminy płatności, noty odsetkowe oraz "
    "korespondencję z przewoźnikiem dotyczącą opóźnień w doręczeniu przesyłek paletowych. "
    "Prawnik spółki przeanalizował zapisy umowy ramowej pod kątem kar umownych i siły wyższej."
)
_CAL_EN = (
    "Quarterly compliance dossier covering vendor onboarding, access control audits, and "
    "incident response drills across regional clusters. Finance reconciled purchase orders, "
    "credit memos, and SLA breach credits while legal reviewed indemnification clauses."
)


def build_calibration_prompts(tok, fmt, n_td_train=320, n_tickets=100, n_synth=40, seed=42, layout="canonical"):
    """Build non-test two-way calibration prompts (token id lists)."""
    rng = np.random.default_rng(seed)
    prompts = []

    # 1. LocalLLaMA/typed-decisions TRAIN split (never test!)
    if n_td_train > 0:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq

        p_train = hf_hub_download(
            "LocalLLaMA/typed-decisions",
            "all/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        tbl = pq.read_table(p_train)
        by_wf = defaultdict(list)
        for i in range(tbl.num_rows):
            by_wf[tbl["workflow"][i].as_py()].append(i)
        per_wf = max(1, n_td_train // max(1, len(by_wf)))
        picked = 0
        for wf in sorted(by_wf):
            rows = list(by_wf[wf])
            rng.shuffle(rows)
            wf_got = 0
            for idx in rows:
                if wf_got >= per_wf:
                    break
                state = json.loads(tbl["state"][idx].as_py())
                qs = json.loads(tbl["questions"][idx].as_py())
                for it in to_items(state, qs, max_opts=255):
                    q_text, opts = it["branches"][0]
                    p = render(tok, it["state"], q_text, opts, lang=it["lang"], fmt=fmt, layout=layout)
                    ids = tok(p, add_special_tokens=False).input_ids
                    if len(ids) <= 4096:
                        prompts.append(ids)
                        wf_got += 1
                        picked += 1
                        if wf_got >= per_wf or picked >= n_td_train:
                            break
                if picked >= n_td_train:
                    break

    # 2. basal/examples/labelled_tickets.jsonl (not part of DEFAULT_QUESTIONS parity set)
    if n_tickets > 0:
        from basal.bench import EXAMPLES
        from basal.jsonl import records

        tpath = EXAMPLES / "labelled_tickets.jsonl"
        rows = [q for _, q in records(tpath) if isinstance(q, dict) and "questions" in q]
        rng.shuffle(rows)
        got = 0
        for r in rows:
            if got >= n_tickets:
                break
            for it in to_items(r["state"], r["questions"], max_opts=255):
                q_text, opts = it["branches"][0]
                p = render(tok, it["state"], q_text, opts, lang=it["lang"], fmt=fmt, layout=layout)
                ids = tok(p, add_special_tokens=False).input_ids
                if len(ids) <= 4096:
                    prompts.append(ids)
                    got += 1
                    if got >= n_tickets:
                        break

    # 3. Synthetic Polish and English calibration prompts across varied lengths (150..2200 tokens)
    if n_synth > 0:
        pl_opts = [
            ["Reklamacje", "Rozliczenia", "Logistyka", "Dział prawny"],
            ["Tak, wymaga interwencji", "Nie, sprawa zamknięta"],
            ["niski priorytet", "średni priorytet", "wysoki priorytet", "krytyczny"],
        ]
        en_opts = [
            ["Approve", "Request revision", "Escalate to legal", "Reject"],
            ["Yes", "No"],
            ["Low risk", "Moderate risk", "High risk", "Critical risk"],
        ]
        for k in range(n_synth):
            is_pl = (k % 2 == 0)
            reps = int(rng.integers(2, 32))
            base = _CAL_PL if is_pl else _CAL_EN
            state = "\n".join(f"Wpis {j + 1}: {base}" if is_pl else f"Entry {j + 1}: {base}" for j in range(reps))
            if is_pl:
                q = "Jaką klasyfikację należy przypisać temu zgłoszeniu?"
                opts = pl_opts[k % len(pl_opts)]
                lang = "pl"
            else:
                q = "Which disposition applies to this dossier?"
                opts = en_opts[k % len(en_opts)]
                lang = "en"
            p = render(tok, state, q, opts, lang=lang, fmt=fmt, layout=layout)
            ids = tok(p, add_special_tokens=False).input_ids
            if len(ids) <= 4096:
                prompts.append(ids)

    return prompts


def gemma4_linear_map(model):
    """Map GGUF tensor name -> nn.Linear module for Gemma 4 text decoder."""
    lm = text_model(model)
    mapping = {}
    if hasattr(lm, "per_layer_model_projection") and lm.per_layer_model_projection is not None:
        mapping["per_layer_model_proj.weight"] = lm.per_layer_model_projection
    for i, layer in enumerate(lm.layers):
        attn = layer.self_attn
        mapping[f"blk.{i}.attn_q.weight"] = attn.q_proj
        if not getattr(attn, "is_kv_shared_layer", False):
            if getattr(attn, "k_proj", None) is not None:
                mapping[f"blk.{i}.attn_k.weight"] = attn.k_proj
            if getattr(attn, "v_proj", None) is not None:
                mapping[f"blk.{i}.attn_v.weight"] = attn.v_proj
        mapping[f"blk.{i}.attn_output.weight"] = attn.o_proj
        mapping[f"blk.{i}.ffn_gate.weight"] = layer.mlp.gate_proj
        mapping[f"blk.{i}.ffn_up.weight"] = layer.mlp.up_proj
        mapping[f"blk.{i}.ffn_down.weight"] = layer.mlp.down_proj
        if getattr(layer, "per_layer_input_gate", None) is not None:
            mapping[f"blk.{i}.inp_gate.weight"] = layer.per_layer_input_gate
        if getattr(layer, "per_layer_projection", None) is not None:
            mapping[f"blk.{i}.proj.weight"] = layer.per_layer_projection
    return mapping


def write_imatrix_legacy(path, stats, n_chunks, dataset_label="basal_twoway_cal"):
    """Write llama.cpp legacy binary imatrix (.dat), matching tools/imatrix/imatrix.cpp save_imatrix_legacy."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(stats.keys())
    ncall = max(1, int(n_chunks))
    with out_path.open("wb") as f:
        f.write(struct.pack("<i", len(names)))
        for name in names:
            sum_sq, count = stats[name]
            arr = np.asarray(sum_sq, dtype=np.float64)
            # llama-quantize legacy loader divides stored values by ncall -> mean(x^2) per input column.
            if count > 0:
                vals = ((arr / float(count)) * float(ncall)).astype(np.float32)
            else:
                vals = np.ones_like(arr, dtype=np.float32) * float(ncall)
            # Guard against exact zeros or non-finite values.
            vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, 1e-8).astype(np.float32)
            name_b = name.encode("utf-8")
            f.write(struct.pack("<i", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<i", ncall))
            f.write(struct.pack("<i", len(vals)))
            f.write(vals.tobytes())
        f.write(struct.pack("<i", ncall))
        ds_b = dataset_label.encode("utf-8")
        f.write(struct.pack("<i", len(ds_b)))
        f.write(ds_b)
    return out_path


@torch.no_grad()
def collect_imatrix(backend, prompts, progress_every=50):
    """Run Gemma4Forward two-way over calibration prompts and accumulate per-column sum(x^2)."""
    lin_map = gemma4_linear_map(backend.model)
    sum_sq = {}
    counts = defaultdict(int)
    handles = []

    def _make_hook(gguf_name):
        def _hook(module, inputs):
            x = inputs[0]
            if x is None or x.numel() == 0:
                return
            flat = x.detach().reshape(-1, x.shape[-1]).float()
            s = flat.pow(2).sum(dim=0, dtype=torch.float64)
            if gguf_name not in sum_sq:
                sum_sq[gguf_name] = s
            else:
                sum_sq[gguf_name] += s
            counts[gguf_name] += int(flat.shape[0])
        return _hook

    for gname, mod in lin_map.items():
        handles.append(mod.register_forward_pre_hook(_make_hook(gname)))

    # Also track final normed hidden state for tied token_embd.weight / output.weight readout.
    head_sum_sq = None
    head_count = 0
    t0 = time.time()
    try:
        for i, ids in enumerate(prompts):
            h = backend.g4.hidden([[ids]])[0][0].detach().float()
            s = h.pow(2).to(torch.float64)
            head_sum_sq = s if head_sum_sq is None else head_sum_sq + s
            head_count += 1
            if progress_every and ((i + 1) % progress_every == 0 or (i + 1) == len(prompts)):
                dt = time.time() - t0
                print(f"  imatrix [{i + 1}/{len(prompts)}] {dt:.1f}s ({(i + 1) / max(dt, 1e-6):.1f} prompts/s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    stats = {k: (v.cpu().numpy(), counts[k]) for k, v in sum_sq.items()}
    if head_sum_sq is not None:
        stats["token_embd.weight"] = (head_sum_sq.cpu().numpy(), head_count)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF repo id or local model directory")
    ap.add_argument("--out", required=True, help="output legacy imatrix .dat path")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-td-train", type=int, default=320)
    ap.add_argument("--n-tickets", type=int, default=100)
    ap.add_argument("--n-synth", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = None if args.device == "auto" else args.device
    md = resolve(args.model)
    fmt = model_format(md)
    layout = model_layout(md)
    print(f"Loading {args.model} ({md}) dtype={args.dtype} for two-way imatrix collection...", flush=True)
    backend = EagerBackend(md, dtype=args.dtype, device=device, attn="math")
    prompts = build_calibration_prompts(
        backend.tok, fmt, n_td_train=args.n_td_train, n_tickets=args.n_tickets,
        n_synth=args.n_synth, seed=args.seed, layout=layout,
    )
    print(f"Built {len(prompts)} non-test calibration prompts (tokens: min={min(map(len, prompts))}, "
          f"median={int(np.median([len(p) for p in prompts]))}, max={max(map(len, prompts))})", flush=True)
    stats = collect_imatrix(backend, prompts)
    out = write_imatrix_legacy(args.out, stats, n_chunks=len(prompts))
    print(f"Wrote two-way imatrix ({len(stats)} tensors, {out.stat().st_size / 1e6:.2f} MB) to {out}", flush=True)

    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
