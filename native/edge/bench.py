"""Time the last-token hidden state on deterministic synthetic prompts, without a server.

    python native/edge/bench.py model.gguf --lib build/libbasal_edge.so --threads 8
    python native/edge/bench.py model_dir --eager bfloat16 --threads 8 --batch-sizes 1

Each JSON line describes one batch size and prompt length. Larger batches run in
serial chunks within the token budget. Only size 1 measures single-prompt latency.
Peak RSS is the process high-water mark including load and earlier cases. Run one
case per process to isolate it. Input preparation and output checks are untimed.
"""
import argparse
import ctypes as C
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path


class Params(C.Structure):
    _fields_ = [("device", C.c_char_p), ("n_threads", C.c_int), ("gpu_budget_mb", C.c_int64),
                ("host_tables", C.c_int), ("max_batch_tokens", C.c_int)]


def peak_rss_mib():
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)

    class ProcessMemoryCounters(C.Structure):
        _fields_ = [("cb", C.c_uint32), ("PageFaultCount", C.c_uint32), ("PeakWorkingSetSize", C.c_size_t),
                    ("other_counters", C.c_size_t * 7)]

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = C.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [C.c_void_p, C.POINTER(ProcessMemoryCounters), C.c_uint32]
    counters = ProcessMemoryCounters()
    counters.cb = C.sizeof(counters)
    if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), C.byref(counters), counters.cb):
        raise C.WinError(C.get_last_error())
    return counters.PeakWorkingSetSize / 2**20


@contextmanager
def native(args):
    lib = C.CDLL(str(args.lib.resolve()))
    if lib.basal_edge_abi_version() != 1:
        raise SystemExit("bench.py needs basal_edge ABI 1")
    ptr, integer, buf, size = C.c_void_p, C.c_int, C.c_char_p, C.c_size_t
    ip, i32p = C.POINTER(integer), C.POINTER(C.c_int32)
    lib.basal_edge_load.argtypes = [buf, C.POINTER(Params), buf, size]
    lib.basal_edge_load.restype = ptr
    lib.basal_edge_info.argtypes = [ptr, ip, ip, ip, buf, size]
    lib.basal_edge_forward.argtypes = [ptr, i32p, i32p, C.POINTER(C.c_uint8), integer, C.POINTER(C.c_float), buf, size]
    lib.basal_edge_free.argtypes = [ptr]
    lib.basal_edge_free.restype = None
    params = Params(args.device.encode(), args.threads, args.gpu_budget_mb, 1, args.max_batch_tokens)
    err, desc = C.create_string_buffer(1024), C.create_string_buffer(1024)
    model = lib.basal_edge_load(os.fsencode(args.model), C.byref(params), err, len(err))
    if not model:
        raise SystemExit(err.value.decode())
    try:
        hidden, layers, vocab = integer(), integer(), integer()
        if lib.basal_edge_info(model, C.byref(hidden), C.byref(layers), C.byref(vocab), desc, len(desc)):
            raise SystemExit("basal_edge_info failed")

        def prepare(rows):
            n = len(rows)
            tokens = (C.c_int32 * sum(map(len, rows)))(*(t for row in rows for t in row))
            lengths = (C.c_int32 * n)(*map(len, rows))
            directions = (C.c_uint8 * n)(*([int(not args.one_way)] * n))
            out = (C.c_float * (hidden.value * n))()

            def forward():
                if lib.basal_edge_forward(model, tokens, lengths, directions, n, out, err, len(err)):
                    raise SystemExit(err.value.decode())
                return out

            return forward

        yield desc.value.decode(), vocab.value, prepare
    finally:
        lib.basal_edge_free(model)


@contextmanager
def eager(args):
    import torch
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from basal.gemma4 import Gemma4Forward

    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.eager),
                                                local_files_only=True).cpu().eval()
    limits = None if args.one_way else {"max_prompt": 4096, "max_record": 8192}
    engine = Gemma4Forward(model, two_way=limits)

    def prepare(rows):
        groups = [[row] for row in rows]  # independent requests, no common prefix reuse

        def forward():
            outputs = engine.hidden(groups)
            return (x for group in outputs for x in group[0].tolist())

        return forward

    yield f"eager cpu {args.eager} torch {torch.__version__}", engine.cfg.vocab_size, prepare


def measure(args, desc, vocab, prepare, length, batch):
    rng = random.Random(42)
    rows = [[rng.randrange(4, min(vocab, 250000)) for _ in range(length)] for _ in range(batch)]
    chunk = args.max_batch_tokens // length
    runs = [prepare(rows[i:i + chunk]) for i in range(0, batch, chunk)]
    times = []
    for i in range(args.warmup + args.reps):
        start = time.perf_counter()
        outputs = [run() for run in runs]
        elapsed = time.perf_counter() - start
        if not all(math.isfinite(x) for out in outputs for x in out):
            raise SystemExit("non-finite hidden state")
        if i >= args.warmup:
            times.append(elapsed)
    seconds = statistics.median(times)
    print(json.dumps(dict(model=args.model.absolute().name, backend=desc, arch=platform.machine(),
                          threads=args.threads, two_way=not args.one_way, gpu_budget_mb=args.gpu_budget_mb,
                          length=length, batch=batch, chunks=len(runs), max_batch_tokens=args.max_batch_tokens,
                          warmup=args.warmup, reps=args.reps, median_batch_ms=round(seconds * 1000, 3),
                          ms_per_decision=round(seconds * 1000 / batch, 3), decisions_s=round(batch / seconds, 3),
                          tokens_s=round(batch * length / seconds, 2), peak_rss_mib=round(peak_rss_mib(), 1))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="local GGUF file or, with --eager, local model directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lib", type=Path, help="basal_edge shared library")
    source.add_argument("--eager", choices=["bfloat16", "float32"], help="Gemma4Forward CPU baseline")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "metal", "vulkan", "cuda"])
    parser.add_argument("--gpu-budget-mb", type=int, default=0)
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--max-batch-tokens", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--one-way", action="store_true", help="use causal reading for every layer")
    args = parser.parse_args()
    if args.eager and (args.device != "cpu" or args.gpu_budget_mb or not args.model.is_dir()):
        parser.error("--eager requires a local model directory and CPU only")
    if min(args.threads, args.reps, *args.batch_sizes) < 1 or args.warmup < 0 or args.gpu_budget_mb < 0:
        parser.error("threads, reps and batch sizes must be positive, warmup and GPU budget non-negative")
    limit = 8192 if args.one_way else 4096
    if min(args.lengths) < 1 or max(args.lengths) > min(args.max_batch_tokens, limit):
        parser.error(f"lengths must be in [1, {limit}] and fit --max-batch-tokens")
    with (eager if args.eager else native)(args) as (desc, vocab, prepare):
        for length in args.lengths:
            for batch in args.batch_sizes:
                measure(args, desc, vocab, prepare, length, batch)


if __name__ == "__main__":
    main()
