#!/usr/bin/env python3
"""GPU end-to-end check of two-way reading (basal.json "two_way") of a Llama / Bielik model in the CUDA graph engine
with --llama-graph on (basal-engine 3.0.1), against an fp32 transformers reference with the explicit two-way mask
(tests/test_llama_graph.py hf_bidir_reference: allow(i, j) = j <= i or (i <= t and j <= t), t = the prompt's last
token, every layer, positions 0..L-1).

    python tools/check_llama_two_way.py --model DIR [--engine-model DIR] [--quant fp8] [--compile on] [--out x.json]

DIR is a bf16 Llama folder (config.json, tokenizer, weights); its basal.json is not read: the check writes folders of
symlinks beside it with basal.json {"two_way": true} (and limits) or one-way. --engine-model serves another folder of
the same weights (a ModelOpt -FP8 checkpoint) against DIR's reference. Checks, each prompt's option probabilities:

  two-way     single prompts (short to ~2k tokens) and a request of three questions over a shared prefix: as the
              two-way reference, not as the causal one
  limits      a prompt over max_prompt and a request over max_record: read one way (engine.two_way_rows)
  replay      the same call again: identical
  batch       every request in one call vs each alone
  one-way     the same weights without "two_way": as the causal reference

"As the reference": within --tol, or no further from fp32 than transformers in bf16 is (x1.5 + 0.01): a reading the
weights were not trained on (a one-way base read two-way) amplifies bf16 rounding through the layers in any bf16
forward; a model trained two-way should pass within --tol.

Exit status 0 when every check passes; the table and a JSON report (--out) either way.
"""
import argparse
import atexit
import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

WORDS = ("sąd okręgowy rozpatrzył apelację pozwanego od wyroku zasądzającego zapłatę kwoty tytułem odszkodowania za "
         "szkodę powstałą w wyniku zdarzenia drogowego które miało miejsce w dniu wskazanym w pozwie przy czym "
         "pozwany kwestionował zarówno zasadę jak i wysokość roszczenia podnosząc zarzut przedawnienia oraz "
         "przyczynienia się poszkodowanego do powstania szkody").split()
CODES = ("A", "B", "C", "D")


def text(n_words, seed):
    """Deterministic Polish-looking text of n_words words."""
    return " ".join(WORDS[(seed * 7 + i * (seed % 5 + 1)) % len(WORDS)] for i in range(n_words))


def text_of(tok, n_tokens, seed):
    """The shortest text(words, seed) of at least n_tokens tokens."""
    lo, hi = 1, n_tokens
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.encode(text(mid, seed), add_special_tokens=False)) >= n_tokens:
            hi = mid
        else:
            lo = mid + 1
    return text(lo, seed)


def question(body, k):
    return f"{body}\n\nPytanie {k}: która odpowiedź jest poprawna?\nA. tak\nB. nie\nC. częściowo\nD. brak danych\nOdpowiedź:"


def folder(src, root, name, basal):
    """A folder of symlinks to src's files (not its basal.json or calibrations) with this basal.json."""
    d = Path(root) / name
    d.mkdir()
    for f in Path(src).iterdir():
        if f.name == "basal.json" or f.name.startswith("CALIBRATION"):
            continue
        (d / f.name).symlink_to(f.resolve())
    (d / "basal.json").write_text(json.dumps(basal), encoding="utf-8")
    return d


def free():
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def reference(model_dir, toks, lids, dtype=torch.float32):
    """transformers forward of every prompt alone in dtype: (two-way probabilities, causal probabilities) per prompt."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).cuda().eval()
    out = []
    for t, ids in zip(toks, lids):
        x = torch.tensor([t], device="cuda")
        L = len(t)
        i = torch.arange(L, device="cuda")
        causal = i[None, :] <= i[:, None]
        pos = i[None]
        pair = []
        for allow in (torch.ones_like(causal), causal):  # two-way (t = L - 1: every token sees the prompt), causal
            mask = torch.where(allow, 0.0, torch.finfo(dtype).min).to(dtype)[None, None]
            h = m.model.embed_tokens(x)
            pe = m.model.rotary_emb(h, position_ids=pos)
            for layer in m.model.layers:
                h = layer(h, attention_mask=mask, position_embeddings=pe, position_ids=pos, use_cache=False)
                h = h[0] if isinstance(h, tuple) else h
            h = m.model.norm(h)[0, -1]
            z = h.float() @ m.lm_head.weight[ids].float().T
            pair.append(torch.softmax(z, -1).tolist())
        out.append(tuple(pair))
    del m
    free()
    return out


def backend(model_dir, args):
    from basal.engine import GraphBackend
    t0 = time.time()
    b = GraphBackend(str(model_dir), quant=args.quant, compile=args.compile == "on", llama_graph="on",
                     warm=args.warm == "on")
    print(f"  loaded {Path(model_dir).name} in {time.time() - t0:.0f} s", flush=True)
    return b


def diff(p, q):
    return max(abs(a - b) for a, b in zip(p, q))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="bf16 Llama folder (the reference's weights)")
    ap.add_argument("--engine-model", help="folder the engine serves (default: --model), e.g. its -FP8 checkpoint")
    ap.add_argument("--quant", choices=["fp8"], default=None, help="--mode fp8 at load time")
    ap.add_argument("--compile", choices=["on", "off"], default="on", help="on: --mode fast; off: fast-nocompile")
    ap.add_argument("--warm", choices=["on", "off"], default="on", help="capture the graph grid at load (served)")
    ap.add_argument("--tol", type=float, default=None,
                    help="largest allowed |p - p_ref| (default 0.03 bf16, 0.08 fp8)")
    ap.add_argument("--out", help="JSON report")
    ap.add_argument("--work", default=".", help="where the folders of symlinks go (default: here)")
    args = ap.parse_args()
    tol = args.tol if args.tol is not None else (0.08 if args.quant or args.engine_model else 0.03)  # (0: exact)
    from basal.engine import two_way_rows
    from basal.prompt import TWO_WAY
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    lids = []
    for c in CODES:
        ids = tok.encode(f" {c}", add_special_tokens=False)
        ids = ids if len(ids) == 1 else tok.encode(c, add_special_tokens=False)
        assert len(ids) == 1, (c, ids)
        lids.append(ids[0])
    # requests (lists of prompts); limits small enough to test both sides of each with short prompts
    limits = {"max_prompt": 3000, "max_record": 6000}
    shared = text_of(tok, 1500, 3)
    reqs = {
        "single-12t": [question(text_of(tok, 12, 1), 1)],
        "single-60t": [question(text_of(tok, 60, 2), 1)],
        "single-250t": [question(text_of(tok, 250, 4), 1)],
        "single-1000t": [question(text_of(tok, 1000, 5), 1)],
        "single-2800t": [question(text_of(tok, 2800, 7), 1)],
        "three-q-shared": [question(shared + " " + text_of(tok, 20 + 9 * k, 10 + k), k) for k in range(3)],
        "over-max_prompt": [question(text_of(tok, 3200, 6), 1)],
        "over-max_record": [question(text_of(tok, 2100, 20 + k), k) for k in range(3)],
    }
    # the engine tokenises: its token ids are the reference's (one tokenizer, the same special tokens)
    root = tempfile.mkdtemp(prefix="basal-two-way-", dir=args.work)
    atexit.register(shutil.rmtree, root, True)  # (the folders of symlinks: read by the engines until the end)
    src = args.engine_model or args.model
    tw_dir = folder(src, root, "two-way", {"prompt": 2, "two_way": limits})
    ow_dir = folder(src, root, "one-way", {"prompt": 2})
    print(f"model {args.model} engine {src} quant {args.quant} compile {args.compile} tol {tol}", flush=True)

    b = backend(tw_dir, args)
    names = list(reqs)
    toks = {n: b.encode(reqs[n]) for n in names}
    flags = {n: two_way_rows(toks[n], limits) for n in names}
    groups = [(reqs[n], [lids] * len(reqs[n])) for n in names]
    t0 = time.time()
    alone = {n: b.run_shared([g])[0] for n, g in zip(names, groups)}
    t_alone = time.time() - t0
    again = {n: b.run_shared([g])[0] for n, g in zip(names, groups)}
    together = dict(zip(names, b.run_shared(groups)))
    del b
    free()
    b = backend(ow_dir, args)
    one_way = {n: b.run_shared([g])[0] for n, g in zip(names, groups)}
    del b
    free()

    flat_toks = [t for n in names for t in toks[n]]
    ref = reference(args.model, flat_toks, [lids] * len(flat_toks))
    ref16 = reference(args.model, flat_toks, [lids] * len(flat_toks), torch.bfloat16)
    rows, ok, k = [], True, 0
    for n in names:
        for a, (t, tw) in enumerate(zip(toks[n], flags[n])):
            (r_tw, r_c), (h_tw, h_c) = ref[k], ref16[k]
            k += 1
            want, other, want16 = (r_tw, r_c, h_tw) if tw else (r_c, r_tw, h_c)
            got = alone[n][a]
            row = {"request": n, "prompt": a, "tokens": len(t), "two_way": tw, "ref_gap": diff(r_tw, r_c),
                   "err": diff(got, want), "err_other": diff(got, other), "err_hf16": diff(want16, want),
                   "replay": diff(got, again[n][a]), "batch": diff(got, together[n][a]),
                   "one_way_err": diff(one_way[n][a], r_c), "one_way_err_hf16": diff(h_c, r_c),
                   "p": got, "p_ref": want, "p_hf16": want16}
            # bf16 noise: a reading the weights were not trained on (a one-way model read two-way) amplifies rounding
            # through the layers; transformers in bf16 shows how much. The engine passes within tol, or no further
            # from fp32 than 1.5 x transformers-bf16 (+0.01)
            lim = max(tol, 1.5 * row["err_hf16"] + 0.01)
            row["limit"] = lim
            row["pass"] = (row["err"] <= lim and row["replay"] == 0 and row["batch"] <= lim
                           and row["one_way_err"] <= max(tol, 1.5 * row["one_way_err_hf16"] + 0.01)
                           and (row["ref_gap"] <= 2 * lim or row["err"] < row["err_other"]))
            ok &= row["pass"]
            rows.append(row)
    expect = {n: not n.startswith("over-") for n in names}
    for n in names:  # the limits' own rule, independently of two_way_rows
        if any(f != expect[n] for f in flags[n]):
            print(f"FAIL {n}: two_way_rows flags {flags[n]}, expected all {expect[n]}")
            ok = False
    print(f"\n{'request':18} {'q':>2} {'tok':>5} {'2way':>5} {'gap':>7} {'err':>7} {'hf16':>7} {'limit':>7} "
          f"{'other':>7} {'replay':>7} {'batch':>7} {'1way':>7}  pass")
    for r in rows:
        print(f"{r['request']:18} {r['prompt']:>2} {r['tokens']:>5} {str(r['two_way']):>5} {r['ref_gap']:7.4f} "
              f"{r['err']:7.4f} {r['err_hf16']:7.4f} {r['limit']:7.4f} {r['err_other']:7.4f} {r['replay']:7.4f} "
              f"{r['batch']:7.4f} {r['one_way_err']:7.4f}  {'ok' if r['pass'] else 'FAIL'}")
    import basal
    report = {"basal": basal.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "model": args.model, "engine_model": src, "quant": args.quant, "compile": args.compile,
              "warm": args.warm, "tol": tol, "limits": limits, "default_limits": TWO_WAY, "seconds_alone": t_alone,
              "pass": ok, "rows": rows}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n{'PASS' if ok else 'FAIL'} ({len(rows)} prompts; option probabilities, max |difference|: gap = fp32 "
          "two-way vs causal reference, err = served vs the expected fp32 reference, hf16 = transformers bf16 vs it, "
          "other = served vs the other reference)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
