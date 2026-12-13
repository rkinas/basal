"""Offline benchmark of serving modes (no HTTP): latency, throughput, agreement with the first mode, accuracy.

  basal-bench --model Remek/basal-1.5-4.5B --modes eager-fp32 fast fp8              # bundled examples
  basal-bench --model Remek/basal-1.5-4.5B --modes eager-fp32 fast --questions my_items.jsonl
  basal-bench --identity --model Remek/basal-1.5-4.5B       # identity gate of the fast path (basal/identity.py)
  basal-bench --order-check --model Remek/basal-1.5-4.5B    # top-pick flips under other option orders (ordercheck.py)

Questions file (JSONL): {"state": ..., "question": ..., "options": [...], "gold": <index, optional>}.
Measured per mode (same definitions as in the technical report):
  lat1_ms  median latency of one decision with ONE option order at batch size 1
  lat2_ms  median latency of one decision with BOTH option orders at batch size 1 (what the server does by default)
  dec_s    two-order decisions per second when 32 option-order passes are processed together
  agree    share of decisions whose top option equals the first mode's (default reference: eager-fp32; on Apple
           Silicon bf16 mps, not fp32)
  acc      accuracy of the averaged two-order decision (if gold is given)
"""
import argparse
import gc
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import torch

from . import adapter as adapter_module
from .cli import positive
from .engine import (EagerBackend, ExitGraphBackend, GGUFBackend, GraphBackend, LlamaCppBackend, MLXBackend,
                     MPSBackend, OllamaBackend, SGLangBackend, VLLMBackend, resolve)
from .jsonl import records, write_json
from .prompt import letter_ids, max_options, model_format, model_layout, render
from .request import text_of
from .server import MODES, adapter_refused, adapter_refused_kind, default_mode

GGUF_KINDS = ("gguf", "edge", "ollama", "llamacpp")  # the engine serves GGUF weights: --model gives tokenizer and calibration
MIN_ITEMS = 6  # the latency runs warm up on the first 5 items and time the ones after them


def mode_kind(mode):
    """The engine kind (server.MODES) a basal-bench mode builds, "" for a mode basal-bench does not know."""
    if mode == "eager-fp32":
        return "eager"
    if mode.startswith("fast-exit@"):
        return "exit" if mode.split("@", 1)[1] else ""
    if mode == "gguf" or mode.startswith("gguf@"):
        return "gguf"
    if mode == "edge" or mode.startswith("edge@"):
        return "edge"
    if mode in ("tpu", "tpu-fp32"):
        return "tpu"
    if mode.startswith("vllm@"):
        return "vllm"
    return MODES.get(mode, ("",))[0]


def offline_reading_refused(md, tool):
    """Why an offline tool that passes plain canonical prompts without per-request state-prefix cuts or isolated option
    blocks (basal-bench, basal-agree, basal-bench --order-check) refuses the model at `md`, or None."""
    from .prompt import model_option_isolation, model_prefix_bidir
    try:
        pb = model_prefix_bidir(md)
        iso = model_option_isolation(md)
        layout = model_layout(md)
    except (ValueError, TypeError) as e:
        return f"{tool}: {md}: {e}"
    if iso:
        return (f"{tool}: {md}: isolated options (basal.json \"option_isolation\") require piece-by-piece OptionIds "
                "blocks that this offline tool does not build; serve the model with basal-serve and check it with "
                "basal-selfcheck")
    if pb:
        return (f"{tool}: {md}: prefix-bidirectional reading (basal.json \"prefix_bidir\") requires the serving prompt "
                "layout and per-request state-prefix cut that this offline tool does not build; serve the model with "
                "basal-serve and check it with basal-selfcheck")
    if layout == "header":
        return (f"{tool}: {md}: header layout (basal.json \"layout\": \"header\") requires per-request question headers "
                "that this offline tool does not build; serve the model with basal-serve and check it with "
                "basal-selfcheck")
    return None


def mode_refused(md, mode, mlx_forward="mlx-lm"):
    """Why basal-serve refuses the model at md on this mode's engine for how the model reads a prompt (basal.json
    "two_way", "prefix_bidir", "option_isolation"), or None: the server's own checks with its default options. A
    benchmark of an engine the server refuses would measure another reading than the model's (an Ollama or llama.cpp
    server reads every prompt one way)."""
    from .prompt import model_option_isolation, model_prefix_bidir, model_two_way
    from .server import option_isolation_refused, parser, prefix_refused, two_way_refused
    prefix, two_way, iso = model_prefix_bidir(md), model_two_way(md), model_option_isolation(md)
    if not (prefix or two_way or iso):
        return None
    kind, a = mode_kind(mode), parser().parse_args([])
    a.mlx_forward = mlx_forward
    why = prefix_refused(kind, a, bool(prefix and two_way)) if prefix else two_way_refused(kind, a) if two_way else None
    if not why and iso:
        why = ("isolated options need prompt format 2 and one-way reading" if two_way or model_format(md) != 2
               else option_isolation_refused(kind, a))
    return why and (f"--modes {mode}: {md}: {why}; basal-serve refuses it, and a benchmark would measure another "
                    "reading than the model's")


def build(mode, md, vllm_model=None, gguf=None, ollama_model=None, ollama_url="http://127.0.0.1:11434",
          llamacpp_url="http://127.0.0.1:8080", fmt=1, mlx_packed=False, mlx_forward="mlx-lm", adapter=None):
    """adapter: a LoRA adapter (basal.adapter.read) merged at load / served natively (main refuses it for the
    ADAPTER_REFUSED kinds). A mode whose engine basal-serve refuses for the model's reading is refused (mode_refused)."""
    why = mode_refused(md, mode, mlx_forward)
    if why:
        raise SystemExit(f"basal-bench {why}")
    ad = dict(adapter=adapter)
    if mode == "eager-fp32":
        return EagerBackend(md, "float32", **ad)
    if mode.startswith("fast-exit@"):
        return ExitGraphBackend(md, "bfloat16", compile=True, default_policy=mode.split("@")[1])
    if mode == "gguf" or mode.startswith("gguf@"):
        path = mode.split("@", 1)[1] if "@" in mode else gguf
        if not path:
            raise SystemExit("mode gguf needs --gguf <file.gguf> (or gguf@<file.gguf>)")
        return GGUFBackend(md, path)
    if mode == "edge" or mode.startswith("edge@"):  # basal-edge (3.0.7): BASAL_EDGE_DEVICE / BASAL_EDGE_THREADS
        from .engine import EdgeBackend
        path = mode.split("@", 1)[1] if "@" in mode else gguf
        if not path:
            raise SystemExit("mode edge needs --gguf <file.gguf> (or edge@<file.gguf>)")
        return EdgeBackend(md, path, device=os.environ.get("BASAL_EDGE_DEVICE", "auto"),
                           threads=int(os.environ.get("BASAL_EDGE_THREADS", "0")))
    if mode in ("tpu", "tpu-fp32"):  # Google TPU (basal-engine[tpu]); tpu-fp32: the same engine in fp32 (parity reference)
        from .tpu import TPUBackend
        return TPUBackend(md, "float32" if mode == "tpu-fp32" else "bfloat16", warm=False, **ad)
    if mode.startswith("vllm@"):  # vllm@<preset>: basal-serve --mode vllm --vllm-preset <preset>
        return VLLMBackend(vllm_model or md, max_options=max_options(fmt), preset=mode.split("@", 1)[1], **ad)
    kind, quant, comp = MODES[mode]
    if kind == "eager":
        return EagerBackend(md, "bfloat16", **ad)
    if kind == "vllm":
        return VLLMBackend(vllm_model or md, max_options=max_options(fmt), **ad)
    if kind == "sglang":
        return SGLangBackend(md, **ad)
    if kind == "mlx":
        return MLXBackend(md, quant=quant, packed=mlx_packed, forward=mlx_forward, **ad)
    if kind == "mps":
        return MPSBackend(md, "bfloat16", **ad)
    if kind == "ollama":
        return OllamaBackend(md, ollama_url, ollama_model)
    if kind == "llamacpp":
        return LlamaCppBackend(md, llamacpp_url)
    if kind == "strix":
        from .strix import StrixHaloFastBackend
        return StrixHaloFastBackend(md, "bfloat16", **ad)
    if kind == "exit":
        return ExitGraphBackend(md, "bfloat16", quant, compile=comp)
    return GraphBackend(md, "bfloat16", quant, compile=comp, shared=True, **ad)


def default_modes(model=None):
    """A reference that fits the device, then the serving default: eager-fp32 on CUDA and CPU, bf16 mps on Apple
    Silicon (the fp32 4.5B needs about 18 GB); a model with recurrent-state layers (Qwen3.5) gets eager alone there
    (mps refuses it)."""
    mode = default_mode(model)
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        return [mode] if mode in ("mps", "eager") else ["mps", mode]
    return ["eager-fp32", mode]


def device_name(be=None):
    if hasattr(be, "device_name"):  # TPU
        return be.device_name()
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    import platform
    import subprocess
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return platform.processor() or "cpu"


def reset_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
    try:
        import mlx.core as mx
        mx.clear_cache(); mx.reset_peak_memory()
    except ImportError:
        pass


def memory_gb(be):
    """Peak allocated memory (CUDA, MLX, TPU); for MPS the memory held by the Metal driver at the end of the run; NaN
    for backends without memory tracking (GGUF, Ollama, llama.cpp server, CPU), written as null by --out."""
    if isinstance(be, MLXBackend):
        return be.mx.get_peak_memory() / 2**30
    if hasattr(be, "memory_gb"):  # TPU: the process-wide HBM peak
        return be.memory_gb()
    dev = getattr(be, "dev", None)
    if dev is not None:
        kind = torch.device(dev).type
        if kind == "cuda":
            return torch.cuda.max_memory_allocated() / 2**30
        if kind == "mps":
            return torch.mps.driver_allocated_memory() / 2**30
    if hasattr(be, "llm") and torch.cuda.is_available():  # vLLM / SGLang
        return torch.cuda.max_memory_allocated() / 2**30
    return float("nan")


def sync(be):
    dev = getattr(be, "dev", None)
    if dev is not None:
        kind = torch.device(dev).type
        if kind == "cuda":
            torch.cuda.synchronize()
        elif kind == "mps":
            torch.mps.synchronize()


EXAMPLES = Path(__file__).resolve().parent / "examples"  # installed with the package
DEFAULT_QUESTIONS = [str(EXAMPLES / f) for f in ("questions.jsonl", "choice.jsonl", "noul.jsonl", "score.jsonl")]


def numbered_questions(paths, n, seed=0):
    """load_questions with the place of each item, for a message about it: ("file:line", item) pairs, the same items
    in the same order."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    qs = []
    for p in paths:
        for i, q in records(p):  # a line that is not JSON: a JSONLError (a ValueError) "<p>:<i>: not JSON (...)"
            if isinstance(q, (str, list)):  # a text or a list is no question: skipped, as it always was
                continue
            if not isinstance(q, dict):
                raise ValueError(f"{p}:{i}: a line must be a JSON object, not {type(q).__name__}")
            if "options" in q:
                qs.append((f"{p}:{i}", q))
    random.Random(seed).shuffle(qs)  # the permutation depends on the length only: the order of load_questions
    return qs[:n]


def load_questions(paths, n, seed=0):
    """Simple-format items {"state", "question", "options", "gold"?} from one or more JSONL files (full-request lines
    with "questions" are skipped). A line that is not JSON, or JSON that is no object, is a ValueError naming its file
    and line."""
    return [q for _, q in numbered_questions(paths, n, seed)]


def questions_or_exit(paths, n, located=False):
    """load_questions (numbered_questions with located) for a command: its ValueError (file:line and what is wrong)
    ends the command with that message, not a traceback."""
    try:
        return (numbered_questions if located else load_questions)(paths, n)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def check_gold(located):
    """basal-bench scores against gold, so a gold that is not an option index stops it (a wrong gold reads as option 0
    and shows an accuracy of 0.9 or 1.0 in silence). located: numbered_questions. Only the bench calls this:
    loadtest and ordercheck never read gold and take such a file as they always did."""
    for where, q in located:
        opts = q.get("options")
        if "gold" not in q:
            continue
        if not isinstance(opts, list):
            raise SystemExit(f"{where}: options must be a list, not {type(opts).__name__}")
        g = q["gold"]
        if not (isinstance(g, int) and not isinstance(g, bool) and 0 <= g < len(opts)):
            raise SystemExit(f"{where}: gold {g!r} of {str(q.get('question', ''))[:40]!r} is not an option index "
                             f"0..{len(opts) - 1}")


def groups_for(tok, qs, fmt=1, layout="canonical"):
    """The questions this prompt format can show (2..max_options(fmt) options) in two orders -> [(question, perms,
    prompts, code ids per prompt)]."""
    out = []
    for q in qs:
        k = len(q["options"])
        if not 2 <= k <= max_options(fmt):
            continue
        state_text = text_of(q["state"])
        q_text = text_of(q["question"])
        opt_texts = [text_of(o) for o in q["options"]]
        perms = [list(range(k)), list(range(k))[::-1]]
        prompts = [render(tok, state_text, q_text, [opt_texts[c] for c in p], fmt=fmt, layout=layout)
                   for p in perms]
        ids = letter_ids(tok, prompts[0], k, fmt)
        if ids:
            out.append((q, perms, prompts, [ids, ids]))
    return out


def decisions(groups, res):
    out = []
    for (q, perms, _, _), probs in zip(groups, res):
        canon = [0.0] * len(q["options"])
        for perm, p in zip(perms, probs):
            for k, j in enumerate(perm):
                canon[j] += p[k] / len(perms)
        out.append(canon)
    return out


def cold(be):
    """vLLM keeps finished prompts in its prefix cache; a repeated prompt would be answered almost for free. Clear it so
    that every timed call computes its prompt (the second option order may still reuse the first order's prefix, as in
    real serving)."""
    if hasattr(be, "llm"):
        clear = getattr(be.llm, "reset_prefix_cache", None) or getattr(be.llm, "flush_cache", None)  # vLLM / SGLang
        if clear is not None:
            clear()


def fresh(be, prompts):
    """llama-server and Ollama keep the last prompts in a KV / prompt cache that no call of ours can clear, and answer
    a repeated prompt (the warm-up of the same group, the single-order call before the two-order call) almost for free.
    Put a new nonce in front of the prompts of a question in a timed call so that they are computed; both option orders
    of the question get the same nonce, so the second order still reuses the first order's prefix, as in real serving
    (in the throughput call every question has its own nonce, so questions share no prefix). The nonce goes after a
    leading BOS text, which Ollama strips before sending the prompt (it adds BOS itself). The answers of timed calls
    are discarded."""
    if getattr(be, "http", None) is None:  # not an HTTP engine: cold() clears what there is to clear
        return prompts
    nonce = f"{random.getrandbits(64):016x}\n"
    bos = getattr(getattr(be, "tok", None), "bos_token", None) or ""
    return [p[:len(bos)] + nonce + p[len(bos):] if bos and p.startswith(bos) else nonce + p for p in prompts]


def timed(fn, reps, be=None):
    lat = []
    for _ in range(reps):
        cold(be)
        sync(be); t = time.perf_counter()
        fn()
        sync(be); lat.append(time.perf_counter() - t)
    return lat


def measure(be, groups, lat_n):
    res = []
    for i in range(0, len(groups), 32):
        res += be.run_shared([(g[2], g[3]) for g in groups[i: i + 32]])
    dec = decisions(groups, res)
    one, two = [], []
    for g in groups[: lat_n + 5]:
        be.run([g[2][0]], [g[3][0]]); be.run_shared([(g[2], g[3])])  # warm-up of the shapes
        one += timed(lambda: be.run(fresh(be, [g[2][0]]), [g[3][0]]), 1, be)
        two += timed(lambda: be.run_shared([(fresh(be, g[2]), g[3])]), 1, be)
    one, two = sorted(one[5:]), sorted(two[5:])
    chunk = groups[: 16 * 8]
    be.run_shared([(g[2], g[3]) for g in chunk[:16]])
    t = sum(timed(lambda: [be.run_shared([(fresh(be, g[2]), g[3]) for g in chunk[i: i + 16]]) for i in range(0, len(chunk), 16)], 1, be))
    return dec, dict(lat1_ms=statistics.median(one) * 1000, lat2_ms=statistics.median(two) * 1000,
                     lat2_p95_ms=two[math.ceil(0.95 * len(two)) - 1] * 1000, dec_s=len(chunk) / t)



def main():
    import sys
    if "--identity" in sys.argv[1:]:  # the identity gate of the fast path (basal/identity.py)
        from .identity import main as identity
        rows = identity([x for x in sys.argv[1:] if x != "--identity"])
        return 0 if all(r["gate"] == "pass" for r in rows) else 1  # the exit status of basal-bench --identity
    if "--order-check" in sys.argv[1:]:  # option-order flips and --order-average K (basal/ordercheck.py)
        from .ordercheck import main as order_check
        order_check([x for x in sys.argv[1:] if x != "--order-check"])
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local directory or Hugging Face repo id")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory, as basal-serve --adapter")
    ap.add_argument("--vllm-model", dest="vllm_model", default=None, help="checkpoint for --modes vllm (e.g. the NVFP4 repo)")
    ap.add_argument("--gguf", default=None, help="GGUF weights for --modes gguf (several files: gguf@<file> per mode)")
    ap.add_argument("--ollama-model", dest="ollama_model", default=None, help="Ollama model name for --modes ollama")
    ap.add_argument("--ollama-url", dest="ollama_url", default="http://127.0.0.1:11434")
    ap.add_argument("--llamacpp-url", dest="llamacpp_url", default="http://127.0.0.1:8080")
    ap.add_argument("--modes", nargs="+", default=None,
                    help="default: eager-fp32 and the serving default (fast on CUDA); on Apple Silicon bf16 mps and mlx "
                         "(--modes eager-fp32 mps mlx for fp32 agreement if memory allows). Modes: eager-fp32, eager, "
                         "fast, fast-nocompile, fp8, nvfp4, vllm, vllm@deterministic (--vllm-preset), "
                         "sglang, fast-exit@off|0.999|0.995|0.99|0.98; Apple Silicon: mlx, mlx-q8, mps; GGUF: gguf, "
                         "gguf@<file.gguf>, edge, edge@<file.gguf>, ollama, llamacpp; AMD Strix Halo: strix; Google TPU (basal-engine[tpu]): tpu, "
                         "tpu-fp32")
    ap.add_argument("--questions", nargs="+", default=DEFAULT_QUESTIONS,
                    help="JSONL file(s) with simple items (default: the bundled examples, 44 items)")
    ap.add_argument("--n", type=positive, default=500)
    ap.add_argument("--lat-n", dest="lat_n", type=positive, default=100)
    ap.add_argument("--out", default=None, help="write results as JSON")
    ap.add_argument("--mlx-packed", dest="mlx_packed", action="store_true",
                    help="mlx modes: the packed forward of short Llama groups (basal-serve --mlx-packed)")
    ap.add_argument("--mlx-forward", dest="mlx_forward", choices=["mlx-lm", "basal", "metal"], default="mlx-lm",
                    help="mlx modes: mlx-lm's forward (default), basal's own, or pure-Metal kernels (3.0.1)")
    a = ap.parse_args()
    if a.out:
        out_p = Path(a.out)
        if out_p.exists() and out_p.is_dir():
            raise SystemExit(f"basal-bench: --out {a.out}: is a directory; give a file path")
        parent = out_p.absolute().parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if parent.exists() and not parent.is_dir():
            raise SystemExit(f"basal-bench: --out {a.out}: {parent} is not a directory")
    a.modes = a.modes or default_modes(a.model)
    unknown = [m for m in a.modes if not mode_kind(m)]  # (before the model is resolved: a download)
    if unknown:
        raise SystemExit(f"basal-bench: unknown --modes {' '.join(unknown)} (see --help for the modes)")
    adapter = adapter_module.read(a.adapter) if a.adapter else None
    for m in a.modes if adapter else ():  # before anything is loaded
        why = adapter_refused_kind(*MODES.get(m.split("@")[0], ("", None))[:2])
        if why:
            raise SystemExit(adapter_refused(adapter.name, f"--modes {m}", why))
    md = resolve(a.model, metadata_only=all(MODES.get(m.split("@")[0], ("",))[0] in GGUF_KINDS for m in a.modes))
    why = offline_reading_refused(md, "basal-bench")
    if why:
        raise SystemExit(why)
    for m in a.modes:  # before anything is loaded: an engine basal-serve refuses for the model's reading
        why = mode_refused(md, m, a.mlx_forward)
        if why:
            raise SystemExit(f"basal-bench {why}")
    vm = resolve(a.vllm_model) if a.vllm_model else None
    located = questions_or_exit(a.questions, a.n, located=True)
    check_gold(located)
    qs = [q for _, q in located]
    if len(qs) < MIN_ITEMS:  # before any engine is loaded
        raise SystemExit(f"basal-bench: {len(qs)} simple items with options in --questions (--n {a.n}); at least "
                         f"{MIN_ITEMS} are needed (5 warm up the latency runs)")
    fmt, layout = model_format(md), model_layout(md)
    ref, rows = None, []
    for mode in a.modes:
        reset_memory()
        t0 = time.time()
        be = build(mode, md, vm, a.gguf, a.ollama_model, a.ollama_url, a.llamacpp_url, fmt, a.mlx_packed,
                   a.mlx_forward, adapter)
        load_s = time.time() - t0
        groups = groups_for(be.tok, qs, fmt) if layout == "canonical" else groups_for(be.tok, qs, fmt, layout=layout)
        if len(groups) < MIN_ITEMS:
            raise SystemExit(f"basal-bench --modes {mode}: {len(groups)} of the {len(qs)} items fit this model's prompt "
                             f"format (at most {max_options(fmt)} options); at least {MIN_ITEMS} are needed")
        dec, r = measure(be, groups, min(a.lat_n, len(groups) - 5))
        top = [max(range(len(d)), key=d.__getitem__) for d in dec]
        mem = memory_gb(be)
        r = dict(mode=mode, reference_mode=a.modes[0], gpu=device_name(be), n=len(groups), load_s=round(load_s, 1),
                 **r, mem_gb=None if math.isnan(mem) else mem)  # null, not NaN (not JSON), when not measured
        if isinstance(getattr(be, "forward", None), str):  # MLX: which forward ran
            r["forward"] = be.forward
        if all("gold" in g[0] for g in groups):
            r["acc"] = sum(t == g[0]["gold"] for t, g in zip(top, groups)) / len(groups)
        if ref is None:
            ref = top
        else:
            r["agree"] = sum(x == y for x, y in zip(top, ref)) / len(ref)
        rows.append(r)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
        if a.out:  # after every mode (whole or not at all): a later mode that fails keeps the rows measured so far
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            write_json(a.out, rows, indent=1)
        if hasattr(be, "llm"):
            del be.llm
        del be; gc.collect(); reset_memory()
    print(f"\n{'mode':<18}{'lat2 ms':>9}{'lat1 ms':>9}{'dec/s':>8}{'agree':>8}{'acc':>7}{'GB':>6}")
    for r in rows:
        print(f"{r['mode']:<18}{r['lat2_ms']:>9.1f}{r['lat1_ms']:>9.1f}{r['dec_s']:>8.1f}"
              f"{r.get('agree', float('nan')):>8.3f}{r.get('acc', float('nan')):>7.3f}"
              f"{float('nan') if r['mem_gb'] is None else r['mem_gb']:>6.1f}")


if __name__ == "__main__":
    raise SystemExit(main())  # the status of --identity (python -m basal.bench, as the Makefile runs it)
