"""basal-agree: every backend against the native engine, on the same prompts.

  basal-agree --model Remek/basal-2.0-mini --backends mps mlx mlx=Remek/basal-2.0-mini-MLX-8bit
  basal-agree --model Remek/basal-omni-1.0-mini --reference eager --backends fast vllm --questions items.jsonl
  basal-agree --identity --model Remek/basal-1.5-4.5B    # the identity gate of the CUDA fast path (basal/identity.py)

Items are synthetic (basal.synth, no real data): single questions over ~1.5k-token states, five-question requests over
one state and long states, every question in both option orders; --questions adds your own simple items (a "gold"
index adds accuracy). The reference is the native engine (--reference, default eager-fp32: basal's PyTorch forward in
fp32 on this machine's device) with every prompt alone, one per call. Its rows are cached (--cache) under a key of the
model revision, the basal version, the reference and the prompts, so further runs against other backends reuse them.

A backend is a basal-bench mode (eager, mps, mlx, mlx-q8, fast, vllm, gguf@FILE, ollama, ...), or MODE=WEIGHTS for the
same model in other weights with the same tokenizer (mlx=Remek/basal-2.0-mini-MLX-8bit). Backends are built, run and
freed one at a time; each answers the requests as served: both orders of a question in one call, the five questions of
a request in one call. Per backend:

  readouts     top-1 agreement with the reference, with a 95% bootstrap interval over requests; near ties among the
               disagreements (backend's top within 0.02 of the reference's top, in the reference); mean / p99 / max
               |dp| (per readout: the largest change of an option's probability)
  decisions    the single questions as the server answers them by default: both orders averaged for prompt-format-1
               models, the given order for format-2 models (basal-serve's default orders): top-1 agreement
  accuracy     items with gold: accuracy and the paired bootstrap difference to the reference (95% interval)
  independent  question independence: every prompt of the five-question requests alone through the same backend
               against its readout in the request (top-1 agreement, max |dp|); a backend whose answer moves with the
               other questions of the request shows it here, whatever the reference says

Gate: the readout agreement outside near ties (a disagreement whose backend top option is within 0.02 of the
reference's top, in the reference, counts as agreeing: any change of rounding can flip those) >= --gate (default 0.99),
and the same for question independence.
The exit status is 0 when every backend passes, 1 otherwise.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from . import synth
from .cli import non_negative, positive
from .jsonl import JSONLError, finite, records, write_json
from .prompt import letter_ids, model_format, model_layout, render
from .request import text_of

GATE = 0.99
OLLAMA_URL, LLAMACPP_URL = "http://127.0.0.1:11434", "http://127.0.0.1:8080"
BOOT = 2000

QUESTIONS = {
    "pl": [("Który dział powinien obsłużyć ostatnie zgłoszenie?", ["Reklamacje", "Płatności", "Logistyka", "Sprzedaż"]),
           ("Czy klient zgłosił uszkodzenie przesyłki?", ["Tak", "Nie"]),
           ("Jak pilne jest ostatnie zgłoszenie?", ["niska pilność", "średnia pilność", "wysoka pilność"]),
           ("Jaki status ma ostatnie zgłoszenie?", ["przyjęte", "w toku", "czeka na klienta", "przekazane", "zamknięte",
                                                   "nie wiadomo"]),
           ("Czy w historii są co najmniej trzy zgłoszenia tej samej osoby?", ["Tak", "Nie"])],
    "en": [("Which department should handle the latest ticket?", ["Complaints", "Payments", "Logistics", "Sales"]),
           ("Did the customer report a damaged parcel?", ["Yes", "No"]),
           ("How urgent is the latest ticket?", ["low urgency", "medium urgency", "high urgency"]),
           ("What is the status of the latest ticket?", ["received", "in progress", "waiting for customer", "forwarded",
                                                         "closed", "unknown"]),
           ("Are there at least three tickets from the same person in the history?", ["Yes", "No"])],
}


def orders(tok, fmt, state, question, options, layout="canonical"):
    """Both option orders of one question -> (token lists, code ids)."""
    state_text = text_of(state)
    q_text = text_of(question)
    opt_texts = [text_of(o) for o in options]
    k = len(opt_texts)
    prompts = [render(tok, state_text, q_text, [opt_texts[c] for c in perm], fmt=fmt, layout=layout)
               for perm in (list(range(k)), list(range(k))[::-1])]
    ids = [letter_ids(tok, p, k, fmt) for p in prompts]
    if any(x is None for x in ids):
        raise ValueError("option codes are not single tokens for this tokenizer")
    return tok(prompts, add_special_tokens=False).input_ids, ids


def build(tok, fmt, n_single, n_multi, n_long, seed=0, questions=None, layout="canonical"):
    """Synthetic single questions (plus the simple items of `questions`, a list of dicts with state / question /
    options), five-question requests over one state, long states."""
    items = synth.items(n_single, 1500, seed=seed) + list(questions or [])
    single = [orders(tok, fmt, it["state"], it["question"], it["options"], layout=layout) for it in items]
    multi = []
    for i, it in enumerate(synth.items(n_multi, 1500, seed=seed + 1)):
        lang = "pl" if i % 2 == 0 else "en"
        req = [orders(tok, fmt, it["state"], q, o, layout=layout) for q, o in QUESTIONS[lang]]
        multi.append(([t for r in req for t in r[0]], [x for r in req for x in r[1]]))
    long = [orders(tok, fmt, it["state"], it["question"], it["options"], layout=layout)
            for it in synth.items(n_long, 5600, seed=seed + 2, spread=0.4)]
    return single, multi, long


def _finite(p):
    return bool(p) and all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in p)


def top(p):
    return max(range(len(p)), key=p.__getitem__)


def compare(ref, got):
    """Lists of probability vectors -> agreement, |dp| statistics (per readout: the largest change of an option's
    probability), near-tie disagreements."""
    if len(ref) != len(got):
        raise ValueError(f"readout count mismatch: expected {len(ref)}, got {len(got)}")
    agree, dps, ties = 0, [], 0
    for idx, (r, g) in enumerate(zip(ref, got)):
        if len(r) != len(g) or not r:
            raise ValueError(f"readout {idx}: expected {len(r)} options, got {len(g)}")
        if any(x != x or abs(x) == float("inf") for x in (*g, *r)):  # a NaN or infinite readout or reference disagrees, with the largest change
            dps.append(1.0)
            continue
        a, b = top(r), top(g)
        agree += a == b
        if a != b:
            ties += r[a] - r[b] < 0.02
        dps.append(max(abs(x - y) for x, y in zip(r, g)))
    mean = sum(dps) / len(dps)
    dps.sort()
    return dict(readouts=len(ref), agreement=agree / len(ref), mean_dp=mean, max_dp=dps[-1],
                p99_dp=dps[int(0.99 * (len(dps) - 1))], disagreements=len(ref) - agree, near_ties=ties)


def decisions(readouts, orders=2):
    """Readouts of the single questions (order 1, reversed order, per item) -> the canonical probabilities as the
    server answers with `orders` (server.default_orders: 2 for prompt-format-1 models, the two averaged; 1 for
    format-2 models, the given order alone)."""
    if orders == 1:
        return [list(o1) for o1 in readouts[0::2]]
    out = []
    for o1, o2 in zip(readouts[0::2], readouts[1::2]):
        out.append([(x + y) / 2 for x, y in zip(o1, o2[::-1])])
    return out


def bootstrap(units, stat, n=BOOT, seed=0):
    """95% percentile interval of stat(sample) over n resamples (with replacement) of the units."""
    rnd = random.Random(seed)
    vals = sorted(stat([units[rnd.randrange(len(units))] for _ in units]) for _ in range(n))
    return [vals[int(0.025 * (n - 1))], vals[int(0.975 * (n - 1))]]


def flat(groups):
    return [p for g in groups for p in g]


def run_groups(be, groups, per_call):
    if per_call < 1:
        raise SystemExit("--per-call must be at least 1")
    out = []
    for i in range(0, len(groups), per_call):
        out += be.run_shared(groups[i: i + per_call])
    return out


def alone(groups):
    """Every prompt of the groups as its own group."""
    return [([t], [x]) for toks, ids in groups for t, x in zip(toks, ids)]


def regroup(rows, groups):
    """Flat readouts -> one list per group."""
    out, k = [], 0
    for toks, _ in groups:
        out.append(rows[k: k + len(toks)])
        k += len(toks)
    return out


def shape_mismatch(sets, ref, got, ind=None):
    """Validate group count, readouts per group, and options per readout against reference -> first divergence or None."""
    for k in sets:
        rg_list, gg_list = ref.get(k) or [], got.get(k) or []
        if len(gg_list) != len(rg_list):
            return f"set {k}: expected {len(rg_list)} groups, got {len(gg_list)}"
        for gi, (rg, gg) in enumerate(zip(rg_list, gg_list)):
            if len(gg) != len(rg):
                return f"set {k}, group {gi}: expected {len(rg)} readouts, got {len(gg)}"
            for ri, (r, g) in enumerate(zip(rg, gg)):
                if len(g) != len(r):
                    return f"set {k}, group {gi}, readout {ri}: expected {len(r)} options, got {len(g)}"
    if ind is not None:
        ref_multi = flat(ref.get("multi") or [])
        if len(ind) != len(ref_multi):
            return f"independence: expected {len(ref_multi)} readouts, got {len(ind)}"
        for ri, (r, g) in enumerate(zip(ref_multi, ind)):
            if len(g) != len(r):
                return f"independence, readout {ri}: expected {len(r)} options, got {len(g)}"
    return None


def score(sets, ref, got, ind, gold, seed=0, orders=2):
    """One backend's row: readouts per set and overall (with the bootstrap interval over requests), decisions,
    accuracy against gold, question independence. ref / got: per set, per group, the readouts."""
    bad = shape_mismatch(sets, ref, got, ind)
    if bad:
        total_ref = sum(len(flat(ref[k])) for k in sets if ref.get(k))
        return dict(sets={}, readouts=total_ref, agreement=0.0, mean_dp=1.0, max_dp=1.0, p99_dp=1.0,
                    disagreements=total_ref, near_ties=0, agreement_ci=[0.0, 0.0],
                    readouts_multi=len(flat(ref.get("multi") or [])), shape_error=bad)
    row = {"sets": {k: compare(flat(ref[k]), flat(got[k])) for k in sets if ref[k]}}
    units = [(r, g) for k in sets for r, g in zip(ref[k], got[k])]
    row.update(compare([p for r, _ in units for p in r], [p for _, g in units for p in g]))
    row["agreement_ci"] = bootstrap(
        units,
        lambda s: sum(_finite(a) and _finite(b) and top(a) == top(b) for r, g in s for a, b in zip(r, g))
        / sum(len(r) for r, _ in s), seed=seed)
    rd, gd = decisions(flat(ref["single"]), orders), decisions(flat(got["single"]), orders)
    if rd:  # no single questions (--n-single 0): no decision agreement
        row["decision_agreement"] = compare(rd, gd)["agreement"]
    if gold:  # (decision index, gold index) of the items with gold
        pairs = [(_finite(rd[i]) and top(rd[i]) == y, _finite(gd[i]) and top(gd[i]) == y) for i, y in gold]
        row["accuracy"] = sum(b for _, b in pairs) / len(pairs)
        row["reference_accuracy"] = sum(a for a, _ in pairs) / len(pairs)
        row["accuracy_diff_ci"] = bootstrap(pairs, lambda s: (sum(b for _, b in s) - sum(a for a, _ in s)) / len(s),
                                            seed=seed)
    row["readouts_multi"] = len(flat(ref.get("multi") or []))
    if ind:  # no multi readouts (--n-multi 0): no independence figure
        c = compare(flat(got["multi"]), ind)
        row["independence"] = c["agreement"]
        row["independence_ties"] = c["near_ties"]
        row["independence_max_dp"] = c["max_dp"]
    return row


def gate(row, g=GATE):
    """Agreement outside near ties >= g, for the readouts and for question independence."""
    if row.get("shape_error") or not row.get("readouts"):
        return "FAIL"
    ok = row["agreement"] + row["near_ties"] / row["readouts"] >= g
    if "independence" in row:
        if not row.get("readouts_multi"):
            return "FAIL"
        ok = ok and row["independence"] + row["independence_ties"] / (row["readouts_multi"]) >= g
    return "pass" if ok else "FAIL"


def cache_key(model, revision, version, reference, sets, weights=None, content=None):
    """`weights` holds only what the reference reads and what differs from the default; with none, the key is the
    one of earlier versions, so the cached rows of the default reference stay valid. `content`: the files of a local
    model folder (no revision names them: local_content), so a folder retrained in place is another entry."""
    parts = dict(model=model, revision=revision, version=version, reference=reference, sets=sets)
    if weights:
        parts["weights"] = weights
    if content:
        parts["content"] = content
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:24]


def local_content(md, revision, reference=""):
    """What the cache key names of the reference's weights when no Hugging Face revision does: the model folder's
    content digest (server.model_content_id: its files' sizes and sampled bytes), and that of the folder of a
    MODE=WEIGHTS reference; None for a snapshot of the hub (its revision names it)."""
    from .engine import resolve
    from .server import model_content_id
    out = {}
    if revision is None:
        out["model"] = model_content_id(md)
    weights = reference.partition("=")[2]
    if weights:
        wd = resolve(weights)
        out["reference"] = model_content_id(wd) if Path(wd).parent.name != "snapshots" else Path(wd).name
    return {k: v for k, v in out.items() if v} or None


def file_id(path):
    """A weights file as the cache key sees it: its resolved path, size and modification time, so ./m.gguf and its
    absolute path are one entry and another file written at the same path is another. A path that is no file stays as
    typed (the run then fails on it)."""
    p = Path(path).expanduser()
    if not p.is_file():
        return path
    st = p.stat()
    return [str(p.resolve()), st.st_size, st.st_mtime_ns]


HTTP_REFERENCES = ("llamacpp", "ollama")


def reference_cacheable(reference):
    """Whether a reference backend identifies immutable local weights safe for persistent caching.
    HTTP reference endpoints (llamacpp, ollama) do not supply a verified immutable weights identity, so swapping
    the model served behind a URL would silently hit a stale cache entry; always query them live."""
    mode = reference.partition("=")[0].split("@", 1)[0]
    return mode not in HTTP_REFERENCES and not mode.startswith(("http://", "https://"))


def reference_weights(a):
    """The options that choose the weights of the reference engine (gguf, ollama, llamacpp), if not at the default;
    a GGUF file by file_id."""
    mode = a.reference.partition("=")[0]
    if mode == "gguf":
        fields = dict(gguf=(a.gguf, None))
    elif mode.startswith("gguf@"):  # gguf@<file.gguf>: the file is in the reference itself
        fields = dict(gguf=(mode.split("@", 1)[1], None))
    elif mode == "ollama":
        fields = dict(ollama_model=(a.ollama_model, None), ollama_url=(a.ollama_url, OLLAMA_URL))
    elif mode == "llamacpp":
        fields = dict(llamacpp_url=(a.llamacpp_url, LLAMACPP_URL))
    else:
        fields = {}
    out = {k: v for k, (v, default) in fields.items() if v != default}
    if "gguf" in out:
        out["gguf"] = file_id(out["gguf"])
    return out


def cached_reference(path, make, sets):
    """The reference rows: from the cache file if it is there, else computed (every prompt alone) and stored."""
    if path is not None and path.exists():
        return json.loads(path.read_text(encoding="utf-8")), True
    be = make()
    persist = path is not None and getattr(be, "http", None) is None
    try:
        ref = {k: regroup(flat(run_groups(be, alone(v), 1)), v) for k, v in sets.items()}
    finally:
        if hasattr(be, "llm"):
            del be.llm
        be = None
        free(be)
    if persist:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")  # a kill mid-write must not leave a truncated cache
        tmp.write_text(json.dumps(ref), encoding="utf-8")
        os.replace(tmp, path)
    return ref, False


def free(be=None):
    from .bench import reset_memory
    if be is not None and hasattr(be, "llm"):
        del be.llm
    del be
    gc.collect()
    reset_memory()


def backend_factory(spec, md, a, fmt):
    """basal-bench mode, or MODE=WEIGHTS (the same model in other weights; the tokenizer must match)."""
    from .bench import build as build_mode
    from .engine import resolve
    mode, _, weights = spec.partition("=")
    wd = resolve(weights) if weights else md
    return lambda: build_mode(mode, wd, gguf=a.gguf, ollama_model=a.ollama_model, ollama_url=a.ollama_url,
                              llamacpp_url=a.llamacpp_url, fmt=fmt)


PROBE = "Stan: zażalenie złożono 3 marca 2026 r. State: 12.50 EUR"


def own_questions(path, fmt, n):
    """The --questions items (basal-agree, basal-identity): the lines that are JSON objects with 2 to 10 options (255
    in prompt format 2), the first n. A line that is not JSON stops the tool with its file and line."""
    try:
        qs = [q for _, q in records(path) if isinstance(q, dict)]
    except JSONLError as e:
        raise SystemExit(f"--questions {e}") from None
    return [q for q in qs if "options" in q and 2 <= len(q["options"]) <= (255 if fmt == 2 else 10)][:n]


def gold_items(qs, offset):
    """(item index, gold) of the questions whose gold is an option index; the others are left out, and said."""
    gold = [(offset + i, q["gold"]) for i, q in enumerate(qs)
            if isinstance(q.get("gold"), int) and not isinstance(q["gold"], bool) and 0 <= q["gold"] < len(q["options"])]
    if sum("gold" in q for q in qs) != len(gold):
        print(f"warning: {sum('gold' in q for q in qs) - len(gold)} item(s) with a gold that is not an option index "
              "are left out of the accuracy", file=sys.stderr)
    return gold


def cache_home():
    """$XDG_CACHE_HOME, else ~/.cache; the XDG rule: an empty or relative value is ignored (it would put the cache in
    whatever directory the command runs from)."""
    x = os.environ.get("XDG_CACHE_HOME", "")
    return Path(x) if x and os.path.isabs(x) else Path.home() / ".cache"


def _check_alt_tokenizer(spec, w, base_model, fmt, a, qs, expected, layout="canonical"):
    """Validate an alternate weights checkpoint's tokenizer against the exact rendered prompt token IDs and
    option-code IDs of the evaluation items before reusing the reference inputs."""
    from transformers import AutoTokenizer

    from .engine import resolve
    other_tok = AutoTokenizer.from_pretrained(resolve(w))
    try:
        got = build(other_tok, fmt, a.n_single, a.n_multi, a.n_long, a.seed, qs, layout=layout)
    except (ValueError, TypeError, KeyError) as e:
        raise SystemExit(
            f"{spec}: the weights {w} have a different tokenizer from {base_model} ({e})"
        ) from None
    if got != expected:
        raise SystemExit(
            f"{spec}: the weights {w} have a different tokenizer from {base_model} "
            "(rendered prompt token IDs or option-code IDs differ on the evaluation items)"
        )


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if "--identity" in argv:  # the identity gate of the CUDA fast path
        from .identity import main as identity
        rows = identity([x for x in argv if x != "--identity"])
        return 0 if all(r["gate"] == "pass" for r in rows) else 1
    ap = argparse.ArgumentParser(prog="basal-agree", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backends", nargs="+", required=True, help="basal-bench modes, or MODE=WEIGHTS")
    ap.add_argument("--reference", default="eager-fp32", help="the native engine's mode (default eager-fp32)")
    ap.add_argument("--n-single", dest="n_single", type=non_negative, default=100)  # (checked before the download)
    ap.add_argument("--n-multi", dest="n_multi", type=non_negative, default=20)
    ap.add_argument("--n-long", dest="n_long", type=non_negative, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--questions", default=None, help="JSONL of simple items {state, question, options, gold?}")
    ap.add_argument("--n-questions", dest="n_questions", type=non_negative, default=500)
    ap.add_argument("--per-call", dest="per_call", type=positive, default=8, help="requests per call of a backend")
    ap.add_argument("--independence", choices=["on", "off"], default="on")
    ap.add_argument("--gate", type=float, default=GATE)
    ap.add_argument("--cache", default=str(cache_home() / "basal" / "agree"),
                    help="directory of the cached reference rows ('' = none)")
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--ollama-model", dest="ollama_model", default=None)
    ap.add_argument("--ollama-url", dest="ollama_url", default=OLLAMA_URL)
    ap.add_argument("--llamacpp-url", dest="llamacpp_url", default=LLAMACPP_URL)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.out:
        out_p = Path(a.out)
        if out_p.exists() and out_p.is_dir():
            raise SystemExit(f"basal-agree: --out {a.out}: is a directory; give a file path")
        parent = out_p.absolute().parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if parent.exists() and not parent.is_dir():
            raise SystemExit(f"basal-agree: --out {a.out}: {parent} is not a directory")
    if a.n_single == 0 and a.n_multi == 0 and a.n_long == 0 and (not a.questions or a.n_questions == 0):
        raise SystemExit("basal-agree: nothing to check (--n-single, --n-multi and --n-long are all 0 and no --questions)")
    from transformers import AutoTokenizer

    from . import __version__
    from .bench import offline_reading_refused
    from .engine import resolve
    from .server import default_orders, model_identity
    md = resolve(a.model)
    why = offline_reading_refused(md, "basal-agree")
    if why:
        raise SystemExit(why)
    fmt, layout = model_format(md), model_layout(md)
    tok = AutoTokenizer.from_pretrained(md)
    qs = []
    if a.questions:
        qs = own_questions(a.questions, fmt, a.n_questions)
    single, multi, long = build(tok, fmt, a.n_single, a.n_multi, a.n_long, a.seed, qs, layout=layout)
    if not (single or multi or long):
        raise SystemExit("basal-agree: nothing to check (no synthetic items and no usable --questions items)")
    seen_w = set()
    for spec in [a.reference, *a.backends]:
        w = spec.partition("=")[2]
        if w and w not in seen_w:
            seen_w.add(w)
            why = offline_reading_refused(resolve(w), "basal-agree")
            if why:
                raise SystemExit(why)
            _check_alt_tokenizer(spec, w, a.model, fmt, a, qs, (single, multi, long), layout=layout)
    sets = {"single": single, "multi": multi, "long": long}
    gold = gold_items(qs, a.n_single)
    model, revision = model_identity(a.model, md)
    if a.cache and reference_cacheable(a.reference):
        key = cache_key(model, revision, __version__, a.reference, sets, reference_weights(a),
                        local_content(md, revision, a.reference))
        path = Path(a.cache) / f"{key}.json"
    else:
        path = None
    t0 = time.time()
    ref, hit = cached_reference(path, backend_factory(a.reference, md, a, fmt), sets)
    print(json.dumps(dict(model=model, revision=revision, reference=a.reference, cache=str(path) if path else None,
                          cached=hit, reference_s=round(time.time() - t0, 1),
                          readouts={k: sum(len(g[0]) for g in v) for k, v in sets.items()})), flush=True)
    rows = []
    for spec in a.backends:
        t0 = time.time()
        be = backend_factory(spec, md, a, fmt)()
        try:
            load_s = time.time() - t0
            t0 = time.time()
            got = {k: run_groups(be, v, a.per_call) for k, v in sets.items()}  # per set, per group, readouts
            run_s = time.time() - t0
            ind = flat(run_groups(be, alone(multi), 1)) if a.independence == "on" else None
        finally:
            if hasattr(be, "llm"):
                del be.llm
            be = None
            free(be)
        row = dict(backend=spec, load_s=round(load_s, 1), run_s=round(run_s, 1), **score(sets, ref, got, ind, gold,
                                                                                    orders=default_orders(None, fmt)))
        row["readouts_multi"] = len(flat(ref["multi"]))
        row["gate"] = gate(row, a.gate)
        rows.append(row)
        print(json.dumps({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items() if k != "sets"}),
              flush=True)
    w = max([28] + [len(r["backend"]) + 2 for r in rows])
    print(f"\n{'backend':<{w}}{'readouts':>9}{'top-1':>8}{'95% CI':>16}{'ties':>7}{'mean|dp|':>10}{'max|dp|':>10}"
          f"{'decisions':>10}{'indep.':>8}  gate (reference {a.reference})")
    for r in rows:
        ci = f"[{r['agreement_ci'][0]:.3f}, {r['agreement_ci'][1]:.3f}]"
        ind = f"{r['independence']:.3f}" if "independence" in r else "-"
        print(f"{r['backend']:<{w}}{r['readouts']:>9}{r['agreement']:>8.4f}{ci:>16}"
              f"{str(r['near_ties']) + '/' + str(r['disagreements']):>7}{r['mean_dp']:>10.2e}{r['max_dp']:>10.2e}"
              f"{r.get('decision_agreement', float('nan')):>10.4f}{ind:>8}  {r['gate']}")
        if "accuracy" in r:
            lo, hi = r["accuracy_diff_ci"]
            print(f"{'':<{w}}accuracy {r['accuracy']:.4f} vs {r['reference_accuracy']:.4f} "
                  f"(paired 95% CI of the difference [{lo:+.4f}, {hi:+.4f}], {len(gold)} items)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, finite(dict(model=model, revision=revision, reference=a.reference, version=__version__,
                                      questions=len(qs), rows=rows)), indent=1)  # a metric without a value: null
    return 0 if all(r["gate"] == "pass" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
