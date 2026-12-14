#!/usr/bin/env python3
"""Generate two-way parity reference dumps (NPZ + JSONL manifest) for basal-omni edge models.

Runs the engine's own two-way eager forward (basal.engine.EagerBackend + basal.gemma4.Gemma4Forward
with --eager-attn math) on public / non-hidden prompts only:
  - bundled examples (basal/examples/{questions,choice,noul,score}.jsonl; 44 decisions with gold)
  - LocalLLaMA/typed-decisions test split (all/test-00000-of-00001.parquet; 2,000 decisions with gold)
  - synthetic long prompts (~1k, ~2k, ~4k tokens in PL & EN, plus one >4k one-way boundary & one 30-option prompt)

Never reads any hidden benchmark (e.g. Werdykt).

Output directory layout (<out>/):
  meta.json       run metadata (model, revision, dtype, device, two_way limits, softcap, counts)
  manifest.jsonl  one JSON object per decision (idx, id, group, slice, question_type, token_ids,
                  two_way, readout_index, code_ids, probs, logits, gold)
  tensors.npz     numpy arrays aligned by row idx:
                    token_ids_packed  int32   [sum(lens)] concatenated prompt token ids
                    token_offsets     int32   [N + 1] CSR offsets into token_ids_packed
                    token_lens        int32   [N] token count per decision
                    code_ids_packed   int32   [sum(num_options)] concatenated option-code token ids
                    code_offsets      int32   [N + 1] CSR offsets into code_ids_packed
                    hidden            float32 [N, D]  final normed hidden state before lm_head
                    probs             float32 [N, Kmax] (NaN-padded) code probabilities (softcap, uncalibrated)
                    logits            float32 [N, Kmax] (NaN-padded) softcapped fp32 code logits
                    num_options       int32   [N]
                    gold              int32   [N] (-1 when absent)
                    two_way           bool    [N]
                    readout_index     int32   [N]
"""
import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from basal.bench import DEFAULT_QUESTIONS, numbered_questions
from basal.engine import EagerBackend, resolve
from basal.prompt import letter_ids, model_format, model_layout, model_two_way, render
from basal.readout import CodeReadout
from basal.request import text_of
from basal.server import to_items

# Deterministic synthetic prose for long-prompt parity checks (no private data).
_SYNTH_PL = (
    "Protokół przeglądu technicznego instalacji przemysłowej w zakładzie produkcyjnym. "
    "Zespół utrzymania ruchu sprawdził stan zaworów regulacyjnych, pomp obiegowych, "
    "czujników ciśnienia oraz układów zasilania awaryjnego w hali głównej i magazynie. "
    "Wszystkie pomiary zapisano w dzienniku eksploatacji wraz z numerami seryjnymi "
    "urządzeń, datą kalibracji oraz uwagami operatorów zmiany dziennej i nocnej. "
    "W sekcji chłodzenia odnotowano stabilną temperaturę roboczą, natomiast w węźle "
    "cieplnym zaplanowano okresową wymianę uszczelek podczas najbliższego postoju."
)
_SYNTH_EN = (
    "Operational review log for the regional distribution facility and telemetry cluster. "
    "The site reliability team inspected power distribution units, backup generators, "
    "network switches, cooling loops, and sensor calibration records across all racks. "
    "All readings were archived in the maintenance ledger with serial numbers, timestamps, "
    "shift handoff notes, and verification signatures from the on-call engineers. "
    "Throughput remained nominal throughout the window, while scheduled gasket replacement "
    "on secondary heat exchangers was queued for the next planned maintenance slot."
)


def _pad_to_tokens(tok, base_sentence, target_tokens, tail_text, fmt, lang, question, options):
    """Build a synthetic state string so the rendered prompt lands near target_tokens."""
    def _len_for(reps):
        state = "\n".join(f"[{k:03d}] {base_sentence}" for k in range(reps)) + f"\n{tail_text}"
        p = render(tok, state, question, options, lang=lang, fmt=fmt)
        return len(tok(p, add_special_tokens=False).input_ids), state, p

    lo, hi = 1, max(4, target_tokens // 15)
    while _len_for(hi)[0] < target_tokens:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if _len_for(mid)[0] < target_tokens:
            lo = mid + 1
        else:
            hi = mid
    # Pick closer of lo-1 and lo (staying under 4096 when target < 4096).
    best = _len_for(lo)
    if lo > 1:
        cand = _len_for(lo - 1)
        if target_tokens < 4096 and best[0] > 4096:
            best = cand
        elif abs(cand[0] - target_tokens) < abs(best[0] - target_tokens):
            best = cand
    return best[1], best[2]


def build_synthetic_items(tok, fmt):
    """Deterministic synthetic prompts at ~1k, ~2k, ~4k tokens (PL/EN), one >4k one-way boundary, and one 30-option check."""
    specs = [
        ("synth-pl-1k", "pl", 1000, _SYNTH_PL,
         "Kluczowa uwaga końcowa: wykryto nieszczelność zaworu bezpieczeństwa V-14 wymagającą natychmiastowego wstrzymania pracy.",
         "Jaki jest priorytet zgłoszenia na podstawie protokołu?",
         ["niski — rutynowy przegląd", "średni — zaplanować w tygodniu", "wysoki — dziś", "krytyczny — natychmiastowe wstrzymanie"],
         "score"),
        ("synth-en-1k", "en", 1000, _SYNTH_EN,
         "Closing note: all primary and secondary checks passed with zero alerts and no pending remediation.",
         "What operational status does this maintenance log indicate?",
         ["normal operations", "degraded performance", "partial outage", "critical incident"],
         "choice"),
        ("synth-pl-2k", "pl", 2000, _SYNTH_PL,
         "Decyzja kierownika zmiany: zalecana jest wymiana filtra w trakcie planowanego postoju w przyszły wtorek.",
         "Czy instalacja wymaga natychmiastowego wyłączenia awaryjnego?",
         ["Tak", "Nie"],
         "noul"),
        ("synth-en-2k", "en", 2000, _SYNTH_EN,
         "Incident addendum: backup generator B-2 failed its automatic transfer test and must be repaired before Friday.",
         "Does this report require follow-up maintenance action?",
         ["Yes", "No"],
         "noul"),
        ("synth-pl-4k", "pl", 3950, _SYNTH_PL,
         "Podsumowanie audytu: dokumentacja jest kompletna, lecz brakuje podpisu inspektora nadzoru pod załącznikiem nr 3.",
         "Jaką decyzję powinien podjąć dział jakości?",
         ["Zatwierdzić bez uwag", "Zwrócić do uzupełnienia podpisu", "Odrzucić trwale", "Przekazać do działu prawnego"],
         "choice"),
        ("synth-en-4k", "en", 3950, _SYNTH_EN,
         "Final summary: billing reconciliation shows duplicate invoice INV-8842 for $4,200 already paid on May 3.",
         "Which action should accounts payable take?",
         ["Approve payment", "Reject as duplicate invoice", "Escalate to security", "Request shipping manifest"],
         "choice"),
        ("synth-pl-over4k", "pl", 4300, _SYNTH_PL,
         "Uwaga zamykająca: wszystkie pomiary mieszczą się w dopuszczalnych granicach normy ISO.",
         "Czy wynik przeglądu jest pozytywny?",
         ["Tak", "Nie"],
         "noul"),
    ]
    out = []
    for item_id, lang, target, base, tail, q, opts, qtype in specs:
        _, prompt = _pad_to_tokens(tok, base, target, tail, fmt, lang, q, opts)
        tids = tok(prompt, add_special_tokens=False).input_ids
        cids = letter_ids(tok, prompt, len(opts), fmt=fmt)
        assert cids is not None, f"{item_id}: option codes not single tokens"
        out.append({
            "id": item_id,
            "group": item_id,
            "slice": "synth_long",
            "question_type": qtype,
            "token_ids": tids,
            "code_ids": cids,
            "gold": None,
        })

    # Add one 30-option prompt to exercise two-character option codes (AA..AD) alongside A..Z.
    opts30 = [f"Category {i + 1:02d}: routing queue {i + 1:02d}" for i in range(30)]
    opts30[27] = "Category 28: payroll tax withholding correction"
    p30 = render(
        tok,
        "Employee ticket: my W-2 shows the wrong state payroll tax withholding for Q4.",
        "Which routing queue should receive this ticket?",
        opts30,
        lang="en",
        fmt=fmt,
    )
    tids30 = tok(p30, add_special_tokens=False).input_ids
    cids30 = letter_ids(tok, p30, len(opts30), fmt=fmt)
    assert cids30 is not None, "synth-codes-30: option codes not single tokens"
    out.append({
        "id": "synth-codes-30",
        "group": "synth-codes-30",
        "slice": "synth_long",
        "question_type": "choice",
        "token_ids": tids30,
        "code_ids": cids30,
        "gold": 27,
    })
    return out


def build_bundled_items(tok, fmt, layout="canonical"):
    """Load the 44 bundled example questions in deterministic file order (all have gold)."""
    out = []
    for p in DEFAULT_QUESTIONS:
        stem = Path(p).stem
        for where, q in numbered_questions([p], 10_000, seed=0):
            # Re-read in original order by sorting on line number below; numbered_questions shuffles.
            pass
    # Read in exact file & line order via basal.jsonl.records so IDs and order are deterministic.
    from basal.jsonl import records
    for p in DEFAULT_QUESTIONS:
        stem = Path(p).stem
        for line_no, q in records(p):
            if not isinstance(q, dict) or "options" not in q:
                continue
            opts = [text_of(o) for o in q["options"]]
            prompt = render(tok, text_of(q["state"]), text_of(q["question"]), opts, fmt=fmt, layout=layout)
            tids = tok(prompt, add_special_tokens=False).input_ids
            cids = letter_ids(tok, prompt, len(opts), fmt=fmt)
            assert cids is not None, f"bundled:{stem}:{line_no}: option codes not single tokens"
            item_id = f"bundled:{stem}:{line_no}"
            qtype = q.get("type") or ("noul" if len(opts) == 2 else "choice")
            gold = q.get("gold")
            out.append({
                "id": item_id,
                "group": item_id,
                "slice": "bundled",
                "question_type": qtype,
                "token_ids": tids,
                "code_ids": cids,
                "gold": int(gold) if gold is not None else None,
            })
    return out


def build_typed_decisions_items(tok, fmt, split="test", max_items=0, layout="canonical"):
    """Load LocalLLaMA/typed-decisions (`all/<split>-00000-of-00001.parquet`) rendered identically to basal-serve."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    parquet_path = hf_hub_download(
        "LocalLLaMA/typed-decisions",
        f"all/{split}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tbl = pq.read_table(parquet_path)
    out = []
    for i in range(tbl.num_rows):
        case_id = tbl["id"][i].as_py()
        workflow = tbl["workflow"][i].as_py()
        state = json.loads(tbl["state"][i].as_py())
        questions = json.loads(tbl["questions"][i].as_py())
        gold_map = json.loads(tbl["gold"][i].as_py())
        items = to_items(state, questions, max_opts=255)
        for it in items:
            qname = it["name"]
            q_text, opts = it["branches"][0]
            prompt = render(tok, it["state"], q_text, opts, lang=it["lang"], fmt=fmt, layout=layout)
            tids = tok(prompt, add_special_tokens=False).input_ids
            cids = letter_ids(tok, prompt, len(opts), fmt=fmt)
            assert cids is not None, f"{case_id}:{qname}: option codes not single tokens"
            g_entry = gold_map.get(qname)
            gold_idx = None
            if g_entry is not None and g_entry.get("label") is not None:
                lbl = str(g_entry["label"])
                str_keys = [str(k) for k in it["keys"]]
                if lbl not in str_keys:
                    raise ValueError(f"{case_id}:{qname}: gold label {lbl!r} not in keys {str_keys}")
                gold_idx = str_keys.index(lbl)
            out.append({
                "id": f"td:{case_id}:{qname}",
                "group": f"td:{case_id}",
                "slice": f"td_{workflow}",
                "question_type": it["type"],
                "token_ids": tids,
                "code_ids": cids,
                "gold": gold_idx,
            })
            if max_items > 0 and len(out) >= max_items:
                return out
    return out


def load_prompt_manifest(path):
    """Load items (id, group, slice, question_type, token_ids, code_ids, gold) from an existing manifest.jsonl."""
    p = Path(path)
    if p.is_dir():
        p = p / "manifest.jsonl"
    items = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items.append({
                "id": row["id"],
                "group": row.get("group", row["id"]),
                "slice": row["slice"],
                "question_type": row.get("question_type", "choice"),
                "token_ids": row["token_ids"],
                "code_ids": row["code_ids"],
                "gold": row.get("gold"),
            })
    return items


def build_parity_items(tok, fmt, slices=("bundled", "td", "synth"), max_td=0, layout="canonical"):
    items = []
    if "bundled" in slices:
        items.extend(build_bundled_items(tok, fmt, layout=layout))
    if "td" in slices:
        items.extend(build_typed_decisions_items(tok, fmt, split="test", max_items=max_td, layout=layout))
    if "synth" in slices:
        items.extend(build_synthetic_items(tok, fmt))
    return items


@torch.no_grad()
def run_gemma4_backend(backend, items, batch_size=1, progress_every=100):
    """Run Gemma4Forward + CodeReadout on items -> (hidden [N, D] fp32, logits list, probs list, two_way flags)."""
    assert backend.g4 is not None, "Expected Gemma4Forward on EagerBackend"
    readout = backend._code_readout()
    g4 = backend.g4
    N = len(items)
    hiddens = []
    logits_all = []
    probs_all = []
    tw_flags = []
    t0 = time.time()

    for start in range(0, N, batch_size):
        batch = items[start: start + batch_size]
        # Each item is evaluated as its own single-prompt group so two_way_rows([ids]) checks len(ids) <= max_prompt
        # and (with batch_size=1) there is zero cross-prompt padding drift.
        groups = [[it["token_ids"]] for it in batch]
        flags = [g4.two_way_rows([it["token_ids"]])[0] for it in batch]
        tw_flags.extend(flags)
        hid_groups = g4.hidden(groups)
        h_batch = torch.stack([hg[0] for hg in hid_groups]).float()  # [B, D] fp32

        for b, it in enumerate(batch):
            h_row = h_batch[b]
            cids = it["code_ids"]
            key = tuple(cids)
            sel = readout.to_dev(torch.tensor(key))
            w_rows = readout.head.weight.index_select(0, sel).float()
            bias = (readout.head.bias.index_select(0, sel).float()
                    if getattr(readout.head, "bias", None) is not None else None)
            z = readout.logits(h_row, (w_rows, bias))
            p = torch.softmax(z, -1)
            hiddens.append(h_row.cpu().numpy().astype(np.float32))
            logits_all.append(z.cpu().numpy().astype(np.float32))
            probs_all.append(p.cpu().numpy().astype(np.float32))

        done = min(start + batch_size, N)
        if progress_every and (done % progress_every == 0 or done == N):
            dt = time.time() - t0
            rate = done / max(dt, 1e-6)
            print(f"  [{done}/{N}] {dt:.1f}s ({rate:.1f} dec/s)", flush=True)

    return np.stack(hiddens, axis=0), logits_all, probs_all, tw_flags


def save_dump(out_dir, meta, items, hidden, logits_all, probs_all, tw_flags):
    """Write meta.json, manifest.jsonl, and tensors.npz to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    N = len(items)
    max_k = max(len(it["code_ids"]) for it in items)
    probs_arr = np.full((N, max_k), np.nan, dtype=np.float32)
    logits_arr = np.full((N, max_k), np.nan, dtype=np.float32)
    num_options = np.empty(N, dtype=np.int32)
    gold_arr = np.full(N, -1, dtype=np.int32)
    tw_arr = np.array(tw_flags, dtype=np.bool_)
    readout_idx = np.empty(N, dtype=np.int32)

    manifest_path = out / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        for idx, (it, z, p, tw) in enumerate(zip(items, logits_all, probs_all, tw_flags)):
            k = len(it["code_ids"])
            num_options[idx] = k
            probs_arr[idx, :k] = p
            logits_arr[idx, :k] = z
            if it["gold"] is not None:
                gold_arr[idx] = int(it["gold"])
            ridx = len(it["token_ids"]) - 1
            readout_idx[idx] = ridx
            rec = {
                "idx": idx,
                "id": it["id"],
                "group": it.get("group", it["id"]),
                "slice": it["slice"],
                "question_type": it.get("question_type", "choice"),
                "token_ids": it["token_ids"],
                "two_way": bool(tw),
                "readout_index": ridx,
                "code_ids": it["code_ids"],
                "probs": [float(x) for x in p],
                "logits": [float(x) for x in z],
                "gold": it["gold"],
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    npz_path = out / "tensors.npz"
    tok_lens = np.array([len(it["token_ids"]) for it in items], dtype=np.int32)
    tok_offsets = np.zeros(N + 1, dtype=np.int32)
    np.cumsum(tok_lens, out=tok_offsets[1:])
    tok_packed = np.concatenate([np.asarray(it["token_ids"], dtype=np.int32) for it in items])
    code_offsets = np.zeros(N + 1, dtype=np.int32)
    np.cumsum(num_options, out=code_offsets[1:])
    code_packed = np.concatenate([np.asarray(it["code_ids"], dtype=np.int32) for it in items])
    arrays = {
        "token_ids_packed": tok_packed,
        "token_offsets": tok_offsets,
        "token_lens": tok_lens,
        "code_ids_packed": code_packed,
        "code_offsets": code_offsets,
        "probs": probs_arr,
        "logits": logits_arr,
        "num_options": num_options,
        "gold": gold_arr,
        "two_way": tw_arr,
        "readout_index": readout_idx,
    }
    if hidden is not None:
        arrays["hidden"] = np.asarray(hidden, dtype=np.float32)
    np.savez(npz_path, **arrays)

    meta_full = dict(meta)
    meta_full["schema_version"] = 1
    meta_full["num_decisions"] = N
    meta_full["hidden_size"] = int(hidden.shape[1]) if hidden is not None else None
    meta_full["slices"] = dict(Counter(it["slice"] for it in items))
    (out / "meta.json").write_text(json.dumps(meta_full, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _device_label(dev):
    d = torch.device(dev)
    if d.type == "cuda":
        return torch.cuda.get_device_name(d.index or 0)
    if d.type == "mps":
        return "Apple MPS"
    import platform
    return platform.processor() or platform.machine() or "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF repo id or local model directory")
    ap.add_argument("--out", required=True, help="output directory for meta.json, manifest.jsonl, tensors.npz")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, mps")
    ap.add_argument("--slices", default="bundled,td,synth", help="comma-separated subset of bundled,td,synth")
    ap.add_argument("--max-td", type=int, default=0, help="cap typed-decisions count (0 = all 2000)")
    ap.add_argument("--prompt-file", help="reuse exact tokenized prompts from an existing manifest.jsonl or dump dir")
    ap.add_argument("--batch-size", type=int, default=1, help="prompts per Gemma4Forward call (1 = zero padding drift)")
    ap.add_argument("--progress-every", type=int, default=100)
    args = ap.parse_args()

    if args.dtype == "float32":
        # Strict IEEE-754 fp32 on Ampere/Hopper GPUs so CUDA fp32 matches CPU fp32.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    device = None if args.device == "auto" else args.device
    md = resolve(args.model)
    fmt = model_format(md)
    layout = model_layout(md)
    two_way = model_two_way(md)
    print(f"Loading {args.model} ({md}) dtype={args.dtype} device={args.device} fmt={fmt} two_way={two_way}", flush=True)
    t_load = time.time()
    backend = EagerBackend(md, dtype=args.dtype, device=device, attn="math")
    print(f"Loaded in {time.time() - t_load:.1f}s on {backend.dev} ({_device_label(backend.dev)})", flush=True)

    if args.prompt_file:
        items = load_prompt_manifest(args.prompt_file)
        print(f"Loaded {len(items)} prompts from {args.prompt_file}", flush=True)
    else:
        slices = tuple(s.strip() for s in args.slices.split(",") if s.strip())
        items = build_parity_items(backend.tok, fmt, slices=slices, max_td=args.max_td, layout=layout)
        print(f"Built {len(items)} parity prompts: {dict(Counter(it['slice'] for it in items))}", flush=True)

    t_run = time.time()
    hidden, logits_all, probs_all, tw_flags = run_gemma4_backend(
        backend, items, batch_size=args.batch_size, progress_every=args.progress_every
    )
    elapsed = time.time() - t_run
    print(f"Finished {len(items)} decisions in {elapsed:.1f}s ({len(items) / max(elapsed, 1e-6):.1f} dec/s)", flush=True)

    import basal
    import transformers
    meta = {
        "model": args.model,
        "model_dir": str(md),
        "dtype": args.dtype,
        "device": str(backend.dev),
        "device_name": _device_label(backend.dev),
        "two_way": two_way,
        "softcap": backend.softcap,
        "batch_size": args.batch_size,
        "elapsed_s": round(elapsed, 2),
        "basal_version": basal.__version__,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    out = save_dump(args.out, meta, items, hidden, logits_all, probs_all, tw_flags)
    print(f"Wrote parity dump to {out}", flush=True)

    # Quick self-summary on gold-labeled slices.
    gold_hits = Counter()
    gold_tot = Counter()
    for it, p in zip(items, probs_all):
        if it["gold"] is not None:
            gold_tot[it["slice"]] += 1
            gold_hits[it["slice"]] += int(int(np.argmax(p)) == int(it["gold"]))
    if gold_tot:
        print("Gold accuracy summary:")
        tot_h, tot_n = 0, 0
        for sl in sorted(gold_tot):
            h, n = gold_hits[sl], gold_tot[sl]
            tot_h += h
            tot_n += n
            print(f"  {sl:32s}  {h:4d}/{n:4d}  ({100.0 * h / n:.2f}%)")
        print(f"  {'ALL GOLD':32s}  {tot_h:4d}/{tot_n:4d}  ({100.0 * tot_h / tot_n:.2f}%)")

    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
