"""basal-edge: the native decision forward (native/edge, C ABI v1) for CPUs and small GPUs.

The library runs a GGUF file's transformer and returns, for each prompt, the final normalised hidden state (fp32) at its
last token; the engine reads the option codes from it as every torch engine does (basal/readout.py: the fp32 code rows,
the model's final soft cap once). Two-way models (basal.json "two_way") are read two-way per prompt: the global layers
see the whole prompt both ways, the sliding-window layers stay causal.

The library is found, in this order: the BASAL_EDGE_LIB environment variable (a file path); the `basal_edge` package
(the wheel's own build); the repository's build folder (`cmake -S native/edge -B build/edge`).
"""
import ctypes
import os
import sys
import threading
from pathlib import Path

import numpy as np

ABI = 1
DEVICES = ("auto", "cpu", "vulkan", "cuda", "metal")
_ERR = 4096  # bytes of the error buffer the library writes into

_NAMES = {"darwin": ("libbasal_edge.dylib",), "win32": ("basal_edge.dll", "libbasal_edge.dll")}


class EdgeUnavailable(RuntimeError):
    """The native library is missing or cannot be loaded (its message says how to get it)."""


class _Params(ctypes.Structure):
    _fields_ = [("device", ctypes.c_char_p), ("n_threads", ctypes.c_int), ("gpu_budget_mb", ctypes.c_int64),
                ("host_tables", ctypes.c_int), ("max_batch_tokens", ctypes.c_int)]


def _candidates():
    env = os.environ.get("BASAL_EDGE_LIB")
    if env:
        yield Path(env)
        return
    try:
        import basal_edge  # the wheel's build (pip install basal-engine[edge])
        yield Path(basal_edge.lib_path())
    except (ImportError, AttributeError):
        pass
    names = _NAMES.get(sys.platform, ("libbasal_edge.so",))
    root = Path(__file__).resolve().parent.parent
    for sub in ("build/edge", "build/edge/Release", "native/edge/build"):
        for n in names:
            yield root / sub / n


def find_library():
    """The path of the native library, or EdgeUnavailable naming where it was looked for."""
    tried = []
    for p in _candidates():
        if p.is_file():
            return p
        tried.append(str(p))
    raise EdgeUnavailable("the basal-edge native library was not found (looked for: " + ", ".join(tried) + "); build it "
                          "with `cmake -S native/edge -B build/edge && cmake --build build/edge -j`, install "
                          "basal-engine[edge], or set BASAL_EDGE_LIB to its path")


_LIB, _LIB_LOCK = None, threading.Lock()


def load_library(path=None):
    """The ctypes handle of the library (loaded once), its ABI version checked."""
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None and path is None:
            return _LIB
        p = Path(path) if path else find_library()
        try:
            lib = ctypes.CDLL(str(p))
        except OSError as e:
            raise EdgeUnavailable(f"{p}: cannot be loaded ({e})") from e
        i32p, f32p, u8p = (ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
                           ctypes.POINTER(ctypes.c_uint8))
        lib.basal_edge_abi_version.restype = ctypes.c_int
        lib.basal_edge_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(_Params), ctypes.c_char_p, ctypes.c_size_t]
        lib.basal_edge_load.restype = ctypes.c_void_p
        lib.basal_edge_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                        ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
        lib.basal_edge_info.restype = ctypes.c_int
        lib.basal_edge_forward.argtypes = [ctypes.c_void_p, i32p, i32p, u8p, ctypes.c_int, f32p, ctypes.c_char_p,
                                           ctypes.c_size_t]
        lib.basal_edge_forward.restype = ctypes.c_int
        lib.basal_edge_head_rows.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, f32p]
        lib.basal_edge_head_rows.restype = ctypes.c_int
        lib.basal_edge_free.argtypes = [ctypes.c_void_p]
        lib.basal_edge_free.restype = None
        v = lib.basal_edge_abi_version()
        if v != ABI:
            raise EdgeUnavailable(f"{p}: C ABI {v}, this engine needs {ABI}: rebuild the library from this checkout")
        lib._basal_path = str(p)
        if path is None:
            _LIB = lib
        return lib


def _ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def device_type(desc):
    """The device type a loaded model runs on, read from basal_edge_info's description, which starts with ggml's
    backend name (CPU, CUDA0, Vulkan0, MTL0): cpu, cuda, vulkan or metal; None for a description it does not know."""
    name = (desc or "").split(" ", 1)[0].lower()
    for prefix, kind in (("cpu", "cpu"), ("cuda", "cuda"), ("vulkan", "vulkan"), ("mtl", "metal"), ("metal", "metal")):
        if name.startswith(prefix):
            return kind
    return None


def cpu_threads(desc):
    """The CPU threads a model loaded on the CPU runs with (the description's threads=N, --edge-threads 0 resolved to
    the physical cores), else None (a GPU's gather_threads= only copies whole rows). From 512 keys ggml's CPU
    attention splits a prompt's keys over these threads, so they are in the inference signature."""
    if device_type(desc) != "cpu":
        return None
    for t in (desc or "").split():
        if t.startswith("threads=") and t[8:].isdigit():
            return int(t[8:])
    return None


def numerics(desc):
    """basal_edge_info's description without what changes between two starts of the same plan (cuda_check_ms=, how
    long the start-up check took): the backend, threads, prefill path, uploads and CUDA pack that GET /v1/models'
    serving_numerics records (they move answers only at the level of numeric noise: ggml's CPU attention splits a
    long prompt's keys over the threads)."""
    return " ".join(t for t in (desc or "").split() if not t.startswith("cuda_check_ms=")) or None


class EdgeModel:
    """One GGUF file loaded in the native runtime. forward(prompts, two_way) -> final hidden states [n, hidden] fp32;
    head_rows(ids) -> the output head's rows for token ids [n, hidden] fp32. One forward at a time (a lock); ctypes
    releases the GIL during the call, so the server's other threads keep running."""

    def __init__(self, gguf, device="auto", threads=0, gpu_budget_mb=0, host_tables=True, max_batch_tokens=8192,
                 lib=None):
        if device not in DEVICES:
            raise ValueError(f"--edge-device {device!r}: one of {', '.join(DEVICES)}")
        self.lib = lib or load_library()
        self.path = str(gguf)
        self.max_batch_tokens = int(max_batch_tokens)
        p = _Params(device.encode(), int(threads), int(gpu_budget_mb), int(bool(host_tables)), self.max_batch_tokens)
        err = ctypes.create_string_buffer(_ERR)
        h = self.lib.basal_edge_load(self.path.encode(), ctypes.byref(p), err, _ERR)
        if not h:
            raise ValueError(f"basal-edge could not load {self.path}: {err.value.decode(errors='replace') or 'no reason given'}")
        self._h, self._lock = h, threading.Lock()
        hid, nl, nv = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        desc = ctypes.create_string_buffer(512)
        if self.lib.basal_edge_info(h, ctypes.byref(hid), ctypes.byref(nl), ctypes.byref(nv), desc, 512) != 0:
            self.close()
            raise ValueError(f"basal-edge: {self.path}: no model info")
        self.hidden, self.n_layers, self.vocab = hid.value, nl.value, nv.value
        self.desc = desc.value.decode(errors="replace")

    def forward(self, prompts, two_way):
        """prompts: token-id lists; two_way: one flag per prompt -> np.ndarray [len(prompts), hidden] float32."""
        n = len(prompts)
        if n != len(two_way):
            raise ValueError("one two-way flag per prompt")
        if n == 0:
            return np.zeros((0, self.hidden), np.float32)
        lens = np.fromiter((len(t) for t in prompts), np.int32, n)
        if (lens <= 0).any():
            raise ValueError("an empty prompt: every prompt needs at least one token")
        toks = np.ascontiguousarray(np.concatenate([np.asarray(t, np.int32) for t in prompts]))
        if toks.size and (toks.min() < 0 or toks.max() >= self.vocab):
            raise ValueError(f"a token id outside the model's vocabulary of {self.vocab}")
        tw = np.fromiter((1 if f else 0 for f in two_way), np.uint8, n)
        out = np.empty((n, self.hidden), np.float32)
        err = ctypes.create_string_buffer(_ERR)
        with self._lock:
            if self._h is None:
                raise RuntimeError("basal-edge: the model was closed")
            rc = self.lib.basal_edge_forward(self._h, _ptr(toks, ctypes.c_int32), _ptr(lens, ctypes.c_int32),
                                             _ptr(tw, ctypes.c_uint8), n, _ptr(out, ctypes.c_float), err, _ERR)
        if rc != 0:
            raise RuntimeError(f"basal-edge forward failed ({rc}): {err.value.decode(errors='replace')}")
        if not np.isfinite(out).all():
            raise RuntimeError("basal-edge returned non-finite hidden states: the answer cannot be read")
        return out

    def head_rows(self, ids):
        ids = np.ascontiguousarray(np.asarray(ids, np.int32))
        out = np.empty((ids.size, self.hidden), np.float32)
        with self._lock:
            rc = self.lib.basal_edge_head_rows(self._h, _ptr(ids, ctypes.c_int32), int(ids.size),
                                               _ptr(out, ctypes.c_float))
        if rc != 0:
            raise RuntimeError(f"basal-edge: head rows failed ({rc})")
        return out

    def close(self):
        h, self._h = getattr(self, "_h", None), None
        if h:
            self.lib.basal_edge_free(h)

    def __del__(self):
        self.close()


class EdgeHead:
    """The output head of an EdgeModel as basal/readout.py's CodeReadout reads it: `weight.index_select(0, ids)` gives
    the fp32 rows of those ids (the native runtime dequantizes them), no bias, on the host."""

    bias = None

    class _Weight:
        def __init__(self, model):
            self.model = model
            self.device = __import__("torch").device("cpu")

        def index_select(self, dim, sel):
            import torch
            assert dim == 0
            return torch.from_numpy(self.model.head_rows(sel.cpu().numpy()))

    def __init__(self, model):
        self.weight = self._Weight(model)
