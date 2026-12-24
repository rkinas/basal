"""HTTP server for typed decisions (System One-compatible JSON interface).

  POST /v1/systemone   {"state": "...", "questions": {"q1": {"type": "choice"|"noul"|"score"|"act"|"multi"|"tool",
                        "instructions": "...", "criteria": {...} | [...], "option_keys": "show"|"hide" (optional),
                        "evidence": true (optional; models with evidence_head.pt: supporting spans of the state)}},
                        "early_exit": "off"|"0.99"|... (optional)}
                       also the shape of vLLM's structured-diffusion example: "ask_if" / "depends_on" on a question (a
                       skipped question is answered null) and "images" for image media
  POST /v1/basal       same as /v1/systemone; also rank (any number of candidates, basal/rank.py; on /v1/systemone too)
  POST /v1/decisions   OpenAI's Decisions API (predicate / choice / score), decided as /v1/systemone (basal/decisions.py)
  GET  /v1/models
  GET  /health

State once, ask many (SOAM): every question of a request, in both option orders (and every label of a `multi`), is one
branch over the state; the state is computed once per request. `act`, `multi` and `tool` are engine-level types:
  act    the underlying question (criteria = outcomes; {"true", "false"} keys = yes/no) plus "actions" and "costs"
         (cost[action][outcome], or the short form {"wrong": W, "defer": D}); returns the minimum-expected-cost action
  multi  one yes/no branch per label ("does label X apply?"); independent probabilities, the selected set and its
         confidence. "objective": "threshold" (default: >= "threshold", default 0.5, at most "max", at least "min"),
         "exact" (p >= 0.5), "iou" / "f1" (the set with the highest expected IoU / F1; "min" / "max" bound its size);
         "exclusive": [labels selected only alone], "fallback": a label selected only when nothing else is
         ("fallback_threshold")
  tool   options built from OpenAI / MCP tool definitions ("tools") plus "extra" (answer directly / ask the user / no
         suitable tool); the chosen tool, "rank", "multi": true for the set of tools, "max_error" (basal/tools.py)

  basal-serve --model Remek/basal-1.5-4.5B --mode fast --port 8000
"""
import argparse
import asyncio
import contextvars
import faulthandler
import functools
import gc
import hashlib
import heapq
import itertools
import json
import sys
import math
import numbers
import os
import re
import threading
import traceback
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path

import torch

from . import adapter as adapter_module
from .signals import exit_on_sigterm, hard_exit
from .disconnect import CLIENT_GONE, until_disconnect  # (torch-free: basal-router uses it too)
from .engine import (ATTN, EAGER_FORWARDS, EagerBackend, ExitGraphBackend, GGUFBackend, GraphBackend, LlamaCppBackend,
                     FP8_BF16_LAYERS, MLXBackend, MPSBackend, OllamaBackend, SGLangBackend,
                     VLLM_PRESETS, VLLMBackend, default_device, fp8_refused, gdn_mps_refused, gemma_fast_kernels,
                     graph_options, modelopt_algo, modelopt_message, modelopt_refused, nvfp4_refused, recurrent_layers,
                     recurrent_refused, resolve, rope_length_refused, set_fp8_fast_accum, VARLOOP_KINDS,
                     varloop_nvfp4_refused, varloop_refused)
from .evidence import Evidence
from .metrics import prometheus  # noqa: F401  (GET /metrics; torch-free, so basal-router imports it alone)
from .textio import read_text
from .gdn_graph import (default_fast as gdn_default_fast, fp8_experimental_warning as gdn_fp8_experimental_warning,
                        fp8_shape_refused as gdn_fp8_shape_refused, is_gdn, options_refused as gdn_options_refused,
                        refused as gdn_refused)
from . import decision_log, decision_rules, rank
from .request import (BIG_BODY, BODY_TIMEOUT_S, CHECKED, HEAD_TIMEOUT_S, MAX_BODY_BYTES, MAX_HEAD_BYTES,
                      _check_option_keys, _find_head_end, bounded_http_protocol, check_json, is_multipart, json_key,
                      limit_body, multipart_body, multipart_key, named_options, read_multipart, request_json, text_of)
from .prompt import (FORMATS, HEADER_K, LAYOUTS, MAX_OPTIONS, OptionPrompt, RequestError, defang, header_block,
                     lang_of, letter_ids, max_options, media_messages, model_dual, model_format, model_layout,
                     model_option_isolation, model_prefix_bidir, model_two_way, once_ids, option_tokens, reads_request,
                     render, tokens_once, user_template)
from .sets import label_set_id
from .sets import select as select_set
from .sets import validate as validate_set
from .tools import QUESTION as TOOL_Q
from .tools import QUESTION_SET as TOOL_SET_Q
from .tools import answer as tool_answer
from .tools import parse as parse_tools
from .tools import set_answer as tool_set_answer

RELEASE_DATE = "2026-12-18"  # the engine's release date (GET /v1/models), not the served model's

MODES = {
    # mode: (backend, quantisation, compile)
    "eager": ("eager", None, False),        # reference PyTorch forward, any GPU (CUDA, Apple MPS) or CPU
    "fast": ("graph", None, True),          # bf16 + torch.compile + CUDA graphs + shared prefix (recommended)
    "fast-nocompile": ("graph", None, False),  # same without torch.compile (faster start-up, ~1.4x slower on H100)
    "fast-exit": ("exit", None, True),      # "fast" + trained early exits, policy chosen per request
    "fp8": ("graph", "fp8", True),          # "fast" with torchao FP8 (Hopper / Blackwell)
    "nvfp4": ("graph", "nvfp4", True),      # "fast" with torchao NVFP4 (Blackwell, experimental)
    "int8": ("graph", "int8", True),        # "fast" with block-scaled int8 (basal-omni ultra; Ampere and newer)
    "vllm": ("vllm", None, False),          # vLLM, for the ModelOpt FP8 / NVFP4 checkpoints
    "sglang": ("sglang", None, False),      # SGLang offline engine (1.5)
    "mlx": ("mlx", None, False),            # Apple Silicon, MLX (1.5): the MLX fp8 / fp4 exports or bf16 weights
    "mlx-q8": ("mlx", "q8", False),         # "mlx" with 8-bit weights made at load time (less memory, not faster)
    "mps": ("mps", None, False),            # Apple Silicon: PyTorch MPS + shared prefix, no graphs
    "gguf": ("gguf", None, False),          # llama.cpp in process on a GGUF file (--gguf; Metal, CUDA or CPU)
    "edge": ("edge", None, False),          # basal-edge (3.0.7): the native decision forward on a GGUF file (--gguf;
                                            # CPU, Vulkan, CUDA or Metal), two-way models read as trained
    "strix": ("strix", None, False),       # AMD Strix Halo: Triton attention / FFN kernels, one sequence per chunk
    "ollama": ("ollama", None, False),      # Ollama with the GGUF exports (1.5); --ollama-url, --ollama-model
    "llamacpp": ("llamacpp", None, False),  # llama.cpp server with the GGUF exports (1.5); --llamacpp-url
    "tpu": ("tpu", None, False),            # Google TPU (experimental, basal-engine[tpu]): JAX / XLA, SOAM, one program per shape
}


NVFP4_AMAX = "NVFP4_AMAX.json"  # a model folder's own calibrated input amax for --mode nvfp4 (basal-omni ultra)


def nvfp4_args(a, md=None, quant=None):
    """--nvfp4-amax / --nvfp4-scope as GraphBackend arguments (none when not given). Without --nvfp4-amax, --mode
    nvfp4 reads the model folder's NVFP4_AMAX.json when it ships one."""
    path = getattr(a, "nvfp4_amax", None)
    if not path and quant == "nvfp4" and md is not None and (Path(md) / NVFP4_AMAX).exists():
        path = Path(md) / NVFP4_AMAX
    if not path:
        return {}
    from .gemma4_graph import load_nvfp4_amax
    return dict(nvfp4_amax=load_nvfp4_amax(str(path)), nvfp4_scope=getattr(a, "nvfp4_scope", "all"))


def nvfp4_calibration_refused(md, kind, quant, a):
    """None, or why basal-omni in NVFP4 or int8 is refused: it serves only with its own calibration
    (CALIBRATION.nvfp4.json / CALIBRATION.int8.json in the model folder, or --calibration). NVFP4 changes about 2% of
    the top answers and makes them more confident, so the thresholds fitted on bf16 readouts do not hold; int8 passed
    its accuracy check with its own file."""
    if quant not in ("nvfp4", "int8", "int8_w8a16") or kind not in ("graph", "exit") or a.calibration \
            or getattr(a, "no_calibration", False):
        return None
    from .gemma4_graph import is_gemma4_dir
    if not is_gemma4_dir(md) or (Path(md) / f"CALIBRATION.{quant}.json").exists():
        return None
    name = quant.upper() if quant == "nvfp4" else quant
    mode_flag = "int8" if quant == "int8_w8a16" else quant
    return (f"--mode {mode_flag} with basal-omni needs its own calibration: CALIBRATION.{quant}.json in the model folder "
            f"or --calibration <file> (fitted on {name} readouts; the bf16 thresholds do not hold)")


def gdn_fp8_calibration_refused(md, a):
    """None, or why a Qwen3.5 model in block FP8 (--mode fp8) is refused: FP8 moves its probabilities, so it serves only
    with its own calibration, fitted on FP8 readouts (CALIBRATION.fp8.json in the model folder, or --calibration);
    --no-calibration serves it uncalibrated, as any model."""
    if a.calibration or getattr(a, "no_calibration", False) or (Path(md) / "CALIBRATION.fp8.json").exists():
        return None
    return ("--mode fp8 on Qwen3.5 needs its own calibration: CALIBRATION.fp8.json in the model folder or "
            "--calibration <file> (fitted on FP8 readouts; the bf16 thresholds do not hold)")


def default_mode(model=None, revision=None):
    """fast on CUDA, mlx on Apple Silicon when mlx and mlx-lm are installed, mps otherwise there, tpu on a TPU VM
    with basal-engine[tpu] installed, else eager. basal-omni (Gemma 4; model: its directory or repo id) gets fast only on the
    GPU classes where its fast configuration passed its gate (gemma_fast_kernels: Hopper with flash_attn_3, Blackwell
    workstation GPUs), eager on other GPUs until they pass theirs (2.2.0 had no working default for it there: fast
    stopped at "'Gemma4Model' object has no attribute 'layers'"). A model with recurrent-state layers gets eager on CUDA
    and Apple Silicon (mps refuses it; mlx serves Qwen3.5 only when asked, --mode mlx), except a Qwen3.5 model (Gated
    DeltaNet), which gets fast on the capabilities allowed by gdn_graph.default_fast with importable fla:
    sm90 (checked on H100) and sm120 (checked on RTX 5060 Ti). A looped model (varloop.json) gets eager where the pick
    has no looped forward (mlx, mps, tpu: varloop_refused).

    A ModelOpt checkpoint (the -FP8 / -NVFP4 repositories) is never given an engine that cannot read it
    (engine.MODELOPT_READERS): where the pick above is eager, mps, mlx or tpu, SystemExit names the modes that serve it
    (basal-omni-1.0-mini-FP8 on a GPU where basal-omni's fast configuration has not passed its gate was served by eager
    with its FP8 weights unscaled, every answer wrong). Where it is fast, the CUDA graph engine reads its FP8 layers
    (and refuses what it cannot read at start-up)."""
    mode = _default_mode(model, revision)
    if model is not None and MODES[mode][0] not in VARLOOP_KINDS and _varloop(model, revision):
        mode = "eager"  # a looped model: the engines without a looped forward (mlx, mps, tpu) refuse it
    if model is not None and MODES[mode][0] not in ("graph", "exit"):
        algo = _modelopt(model, revision)
        if algo:
            raise SystemExit(f"{model}: {modelopt_message(algo, MODES[mode][0], mode, default=True)}")
    return mode


def _default_mode(model=None, revision=None):
    """default_mode's pick from the hardware and the model's architecture."""
    if torch.cuda.is_available():
        if model is not None and _recurrent(model, revision):
            return "fast" if _gdn(model, revision) and gdn_default_fast() else "eager"
        if model is not None and _varloop(model, revision):
            return "fast"
        if model is not None and gemma_fast_kernels() is None and _gemma4(model, revision):
            return "eager"
        return "fast"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        if model is not None and _recurrent(model, revision):
            return "eager"
        try:
            import mlx.core  # noqa: F401
            import mlx_lm  # noqa: F401
            return "mlx"
        except ImportError:
            return "mps"
    from .tpu import tpu_available
    if tpu_available():
        return "tpu"
    return "eager"


COMPILER_FIX = ("install one: sudo apt install gcc libc6-dev; or, without root, uv pip install ziglang and set CC to a "
                "script that runs python -m ziglang cc (docs/INSTALL.md)")


def compiler_refused(mode, model=None, revision=None, env=None, which=None, platform=None):
    """None, or the one line that refuses a start whose engine runs Triton on a Linux host without a C compiler.
    Triton (torch.compile in the compiled modes, flash-linear-attention in Qwen3.5's CUDA graph engine, the strix
    kernels) builds the launcher of its kernels when it first runs them, with $CC, else gcc or clang on PATH
    (triton/runtime/build.py; CC is one program, run without a shell). Without one the start failed inside Triton,
    after the model had downloaded and loaded. A check of PATH only (shutil.which): nothing is compiled here. Windows
    is left out (triton-windows brings its own compiler), and macOS has no Triton."""
    import shutil
    which = which or shutil.which
    if not (platform or sys.platform).startswith("linux"):
        return None
    kind, _, comp = MODES[mode]
    if not (comp or kind == "strix" or kind in ("graph", "exit") and model is not None and _gdn(model, revision)):
        return None
    cc = (os.environ if env is None else env).get("CC")
    if cc:
        if which(cc):
            return None
        why = f"CC={cc!r} is not a program on PATH (Triton runs it as one command, without a shell)"
    elif which("gcc") or which("clang"):
        return None
    else:
        why = "CC is unset and there is no gcc or clang on PATH"
    return f"basal: --mode {mode} builds Triton kernels, which needs a C compiler: {why}; {COMPILER_FIX}"


def _config_unreadable(probe, model, e):
    """The warning for a model whose config.json a probe could not read: the probe answers its default, the cause
    (a permission error, a full disk) is no longer swallowed with it."""
    print(f"basal: warning: {probe}: cannot read the config of {model}: {type(e).__name__}: {str(e)[:300]}",
          file=sys.stderr, flush=True)


def _gemma4(model, revision=None):
    """A Gemma 4 model (basal-omni), from its config.json; False when that cannot be read (the server says why)."""
    from .gemma4_graph import is_gemma4_dir
    try:
        return is_gemma4_dir(resolve(model, revision, metadata_only=True), strict=True)
    except Exception as e:  # offline without the model cached, a wrong name: the model load reports it
        _config_unreadable("_gemma4", model, e)
        return False


def _varloop(model, revision=None):
    """A VarLoop looped model (varloop.json), from its metadata files; False when absent or unreadable."""
    from .varloop import is_varloop_dir
    try:
        return is_varloop_dir(resolve(model, revision, metadata_only=True), strict=True)
    except Exception as e:
        _config_unreadable("_varloop", model, e)
        return False


def _recurrent(model, revision=None):
    """The recurrent-state layers of a model (recurrent_layers), from its config.json; None when that cannot be read
    (the model load reports it)."""
    try:
        return recurrent_layers(resolve(model, revision, metadata_only=True), strict=True)
    except Exception as e:
        _config_unreadable("_recurrent", model, e)
        return None


def _modelopt(model, revision=None):
    """The algorithm of a ModelOpt checkpoint (engine.modelopt_algo: "FP8", "NVFP4"), from its config.json; None for
    any other model or when that cannot be read (the model load reports it)."""
    try:
        return modelopt_algo(resolve(model, revision, metadata_only=True))
    except Exception as e:
        _config_unreadable("_modelopt", model, e)
        return None


def _gdn(model, revision=None):
    """A Qwen3.5 model of Gated DeltaNet and attention layers (gdn_graph.is_gdn: the recurrent models the CUDA graph
    engine serves), from its config.json; False when that cannot be read."""
    try:
        return is_gdn(resolve(model, revision, metadata_only=True), strict=True)
    except Exception as e:
        _config_unreadable("_gdn", model, e)
        return False


def validate_quant(mode, quant):
    """Reject quantisation overrides that the selected backend cannot apply (before any model is loaded)."""
    if quant is None:
        return
    kind = MODES[mode][0]
    if quant == "q8" and kind == "mlx" or quant in ("fp8", "nvfp4", "int8") and kind in ("graph", "exit"):
        return
    raise SystemExit(f"--quant {quant} is not supported with --mode {mode} "
                     "(q8 only for mlx; fp8, nvfp4 and int8 only for the CUDA graph modes)")


_text = text_of  # (basal/request.py: the helpers basal-serve and basal-router share)


MULTI_Q = {"pl": "{q}\nCzy dotyczy: „{label}”?", "en": "{q}\nDoes this apply: \"{label}\"?"}


def yes_no(lang, crit=None):
    crit = crit or {}
    return (["true", "false"], [_text(crit.get("true") or ("Tak" if lang == "pl" else "Yes")),
                                _text(crit.get("false") or ("Nie" if lang == "pl" else "No"))])


def listed_options(name, crit):
    """A list of option keys -> {key: None}. A key that is a non-finite number (NaN, or 1e999 read as inf) is refused:
    it became a key of the answer's probabilities, which are then no JSON (HTTP 500 after the engine's run). Two keys
    that are one key of the answer are refused too: the same key twice, or keys equal as JSON text (1 and "1") or in
    Python (true and 1), which were merged without a word or written as one JSON key twice."""
    if any(isinstance(k, float) and not math.isfinite(k) for k in crit):
        raise RequestError(f"question {name!r}: an option key must be a string or a finite number")
    if any(isinstance(k, (dict, list)) for k in crit):  # (it failed as "unhashable type: 'dict'")
        raise RequestError(f"question {name!r}: an option key in a list must be a string or a number, not an object "
                           "or a list; give an option's description as criteria {key: description}")
    out, texts = {}, {}
    for k in crit:
        text = json_key(k)  # (the key as the answer's JSON writes it)
        if k in out or text in texts:
            first = texts.get(text, next((x for x in out if x == k), k))
            raise RequestError(f"question {name!r}: the option keys {json.dumps(first)} and {json.dumps(k)} are one "
                               "key of the answer; give each option its own key")
        out[k], texts[text] = None, k
    return out


LOG_BURST, LOG_WINDOW_S = 20, 10.0  # failed requests' stderr lines (other than server errors) per window of seconds
MAX_BRANCHES = 4096  # --max-branches: questions of a request, a multi question or a tool set one per label
MAX_REQUESTS = 1024  # --max-requests: requests in flight at once (a request beyond them: 503 with Retry-After)
SHUTDOWN_S = 25.0  # --shutdown-timeout: seconds the requests in flight get to finish after SIGTERM
MAX_PROMPT_MB = 512  # --max-prompt-mb: the text of a request's prompts (each holds the state), counted before rendering
PREP_INLINE = 2**16  # a request whose prompts hold more text is rendered and tokenized off the event loop (prep_pool)


class Overloaded(RuntimeError):
    """More requests in flight than --max-requests: HTTP 503 with Retry-After, before any work (a retry may succeed)."""
    code = "OVERLOADED"


STALL_FLOOR_S, STALL_FACTOR = 300.0, 20  # --stall-s auto: stalled past max(floor, factor x its expected time)


class EngineStalled(RuntimeError):
    """An engine call ran far past its expected time (--stall-s, Server.on_stall): its requests, those waiting behind
    it and new ones of its lane get HTTP 503 with Retry-After (another server may answer) until the call ends."""
    code = "ENGINE_STALLED"


ERROR_CODES = ("INVALID_REQUEST", "OVERLOADED", "TIMEOUT", "OUT_OF_MEMORY", "ENGINE_STALLED", "INTERNAL_ERROR")


class Slot:
    """A request's place under --max-requests, from the read of its body (taken there, before the body is read: one
    beyond the cap is refused with Overloaded) to its serve, which takes it over with no second check: a request
    admitted to read keeps its place. Given back (release) when the request ends before serve (an invalid
    /v1/decisions body, a client that left while sending). Without it a request that started reading in the await
    between the read and the serve took the place, and the one whose body was read got 503 after its upload."""

    def __init__(self, srv):
        srv.overloaded()
        srv.reading += 1
        self.srv, self.held = srv, True

    def release(self):
        if self.held:
            self.held = False
            self.srv.reading -= 1


LOGGED = contextvars.ContextVar("basal_logged", default=None)  # a list: the --log-decisions lines of the HTTP request
#                                                                 being served (without their time), for the cache
REQUEST_ID = contextvars.ContextVar("basal_request_id", default=None)  # the X-Request-Id of the HTTP request being
API_KEY = contextvars.ContextVar("basal_api_key", default=None)  # the authenticated API key record of the HTTP request
#                                                                         served (auth.request_ids), for the log
ADMITTED = contextvars.ContextVar("basal_admitted", default=None)  # the Slot of the HTTP request being served (its
#                                                                     serve task copies the route's context)
READING_CAL = contextvars.ContextVar("basal_reading_cal", default=None)  # a mutable 1-item list [cal]: the calibration
#                                                                          of the reading the request took (cal_of), for trace
UNCACHEABLE = contextvars.ContextVar("basal_uncacheable", default=None)  # a mutable list: non-empty when the response
ANSWERED_LANE = contextvars.ContextVar("basal_answered_lane", default=None)  # a mutable 1-item list: lane that ran ask()
#                                                                          must not be stored in --response-cache-mb


class TimedOut(RuntimeError):
    """No answer within --request-timeout: HTTP 504; the request's work still queued is dropped."""
    code = "TIMEOUT"


class _OwnTimeout(Exception):
    """A TimeoutError raised by a request's own work, carried past Server.serve's --request-timeout (its cause)."""


def branch_count(q):
    """What a question of a request costs before it is read: one branch per label of a multi question or a tool set
    ("multi": true), one for any other question (rank has limits of its own)."""
    if q.get("type", "choice") == "multi" and isinstance(q.get("criteria"), (dict, list)):
        return max(1, len(q["criteria"]))
    if q.get("type") == "tool" and q.get("multi") and isinstance(q.get("tools"), list):
        return max(1, len(q["tools"]))
    return 1


def check_body(body, max_branches=MAX_BRANCHES):
    """The shape of a decision request (its questions are read by to_items) -> RequestError (HTTP 422); its branches
    (branch_count) at most max_branches, before anything is rendered."""
    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    for k in ("state", "questions"):
        if k not in body:
            raise RequestError(f"missing field {k!r}")
    if not isinstance(body["questions"], dict) or not all(isinstance(q, dict) for q in body["questions"].values()):
        raise RequestError('"questions" must be an object of {name: question object}')
    if not body["questions"]:  # (an empty object reached the engine and failed there with a 500)
        raise RequestError('"questions" must name at least one question')
    check_branches(body["questions"], max_branches)


def check_branches(questions, max_branches=MAX_BRANCHES):
    """At most max_branches branches (branch_count) in a request's questions."""
    n = sum(branch_count(q) for q in questions.values())
    if n > max_branches:
        raise RequestError(f"{n} branches (a question counts 1, a multi question or a tool set one per label): "
                           f"more than this server's --max-branches {max_branches}")


QUESTION_TYPES = ("choice", "noul", "score", "act", "multi", "tool")  # the types a question can have
REMOVED_TASK_TYPES = ("classify", "verify", "compress", "extract")  # experimental task types removed in 3.0.5


def multi_threshold(q):
    """A multi question's threshold (objective threshold): 0.5 when it gives none, or null (float(None) failed with a
    message that named no question)."""
    t = q.get("threshold")
    return 0.5 if t is None else float(t)


@reads_request
def to_items(state, questions, max_opts=MAX_OPTIONS, force_lang=None, langs=None):
    """Questions of a request -> readout items (options as a list) + keys to assemble the answer. Every item has
    `branches` = [(question text, options)]: one for the decision types, one per label for `multi`. max_opts: the
    model's prompt format limit (10 for format 1, 255 for format 2). force_lang: the request's "lang" ("pl" / "en")
    for every question's template, yes/no words and branch text, instead of the language detected from its text.
    langs: {question name: language} of an earlier pass (the questions rebuilt over a truncated state keep the
    language of the whole state)."""
    state = _text(state)
    out = []
    state_pl = not force_lang and lang_of(state) == "pl"
    for name, q in questions.items():
        t = q.get("type", "choice")
        if t in REMOVED_TASK_TYPES:
            raise RequestError(f"question {name!r}: experimental task type {t!r} was removed in basal 3.0.5; "
                               "use choice, noul, score, act, multi, tool, or rank directly")
        if t not in QUESTION_TYPES:
            raise RequestError(f"question {name!r}: unknown type {t!r}")
        instr = _text(q.get("instructions", ""))
        lang = force_lang or (langs or {}).get(name) or ("pl" if state_pl else lang_of(instr))
        extra = {}
        lim = limits(name, q, t)
        if t == "multi":  # one yes/no branch per label
            crit = q.get("criteria") or {}
            if isinstance(crit, list):
                crit = listed_options(name, crit)
            if not crit:
                raise RequestError(f"question {name!r}: multi needs criteria")
            if isinstance(crit, dict):
                _check_option_keys(crit, name=name)
            keys = list(crit)
            labels = [_text(k) if v is None else _text(v) for k, v in crit.items()]  # (null, true: as JSON)
            yn = yes_no(lang)[1]
            branches = [(MULTI_Q[lang].format(q=instr, label=lab), yn) for lab in labels]
            objective = q.get("objective", "threshold")
            validate_set(name, objective, keys, q.get("threshold"), q.get("min"), q.get("max"), q.get("exclusive"),
                         q.get("fallback"), q.get("fallback_threshold"))
            extra = dict(threshold=multi_threshold(q), max=q.get("max"), min=q.get("min"), labels=labels,
                         objective=objective, exclusive=q.get("exclusive") or [], fallback=q.get("fallback"),
                         fallback_threshold=q.get("fallback_threshold"),
                         fallback_threshold_source="request" if q.get("fallback_threshold") is not None else None)
            out.append(dict(name=name, type=t, keys=keys, state=state, question=instr, options=yn, lang=lang,
                            branches=branches, **extra))
            continue
        if t == "tool":  # options from tool definitions (basal/tools.py); "multi": true = one yes/no branch per tool
            keys, opts, names = parse_tools(name, q, lang)
            extra = dict(base="choice", tools=names, rank=q.get("rank"), max_error=q.get("max_error"),
                         multi=bool(q.get("multi")))
            if extra["multi"]:
                instr = instr or TOOL_SET_Q[lang]
                objective = q.get("objective", "threshold")
                yn = yes_no(lang)[1]
                # the extra options can only be chosen alone (an agent either calls tools or does one of them)
                user_excl = q.get("exclusive")
                if user_excl is not None and (not isinstance(user_excl, list)
                                              or not all(isinstance(e, str) for e in user_excl)):
                    excl = user_excl  # let validate_set raise RequestError
                else:
                    excl = list(dict.fromkeys([k for k in keys if k not in names] + (user_excl or [])))
                validate_set(name, objective, keys, q.get("threshold"), q.get("min"), q.get("max"), excl,
                             q.get("fallback"), q.get("fallback_threshold"))
                extra.update(base="noul", threshold=multi_threshold(q), max=q.get("max"), min=q.get("min"),
                             labels=opts, objective=objective, exclusive=excl, fallback=q.get("fallback"),
                             fallback_threshold=q.get("fallback_threshold"),
                             fallback_threshold_source="request" if q.get("fallback_threshold") is not None else None)
                out.append(dict(name=name, type=t, keys=keys, state=state, question=instr, options=yn, lang=lang,
                                branches=[(MULTI_Q[lang].format(q=instr, label=o), yn) for o in opts], **extra))
                continue
            instr = instr or TOOL_Q[lang]
        elif t == "act":
            crit = q.get("criteria") or {}
            if "base" in q and q["base"] not in ("choice", "noul"):
                raise RequestError(f'question {name!r}: base must be "choice" or "noul", got {q["base"]!r}')
            if isinstance(crit, dict) and set(crit) <= {"true", "false"} or q.get("base") == "noul":
                keys, opts = yes_no(lang, crit if isinstance(crit, dict) else None)
                base = "noul"
            else:
                base = q.get("base", "choice")
                if isinstance(crit, list):
                    crit = listed_options(name, crit)
                keys, opts = named_options(crit, q.get("option_keys", "show"), name=name)
            if not 2 <= len(opts) <= max_opts:  # (before act_spec: its cost matrix is outcomes x outcomes)
                raise RequestError(f"question {name!r}: {len(opts)} options (supported: 2..{max_opts})")
            extra = dict(base=base, act=act_spec(name, q, keys))
        elif t == "noul":  # yes/no; optional criteria {"true": ..., "false": ...}; answer = P(true)
            keys, opts = yes_no(lang, q.get("criteria"))
        elif t == "score":  # ordered levels (list or {key: description})
            crit = q.get("criteria") or q.get("levels") or []
            if not isinstance(crit, (list, dict)):  # (a string was one level per character)
                raise RequestError(f"question {name!r}: the levels of a score question are a list, lowest first, or "
                                   "an object {key: description}")
            if isinstance(crit, dict):
                keys, opts = named_options(crit, q.get("option_keys", "show"), name=name)
            else:
                keys, opts = [str(i) for i in range(len(crit))], [_text(v) for v in crit]
        else:  # choice: {key: description} or [keys]
            crit = q.get("criteria") or {}
            if isinstance(crit, list):
                crit = listed_options(name, crit)
            keys, opts = named_options(crit, q.get("option_keys", "show"), name=name)
        if not 2 <= len(opts) <= max_opts:
            what = " (tools and extra options)" if t == "tool" else ""
            raise RequestError(f"question {name!r}: {len(opts)} options{what} (supported: 2..{max_opts})")
        out.append(dict(name=name, type=t, keys=keys, state=state, question=instr, options=opts, lang=lang,
                        branches=[(instr, opts)], option_keys=q.get("option_keys", "show"), **extra, **lim))
    return out


MAX_COST = 1e300  # an act question's costs, in size: their expected costs (sums of p x cost) stay finite


def _cost(name, v):
    """A cost of an act question: a finite number of at most MAX_COST in size (the legacy coercion of numeric text
    stays). Costs near the largest float gave an infinite expected cost when the probabilities summed to a hair over
    1, and the answer could not be written as JSON: an HTTP 500 after the engine's run."""
    try:
        c = float(v)
    except (TypeError, ValueError, OverflowError):  # (OverflowError: an integer beyond the largest float)
        c = math.inf if isinstance(v, int) else None
        if c is None:
            raise RequestError(f"question {name!r}: a cost must be a number, got {v!r}") from None
    if not math.isfinite(c):
        raise RequestError(f"question {name!r}: a cost must be a finite number, got {v!r}")
    if abs(c) > MAX_COST:
        raise RequestError(f"question {name!r}: a cost must be at most {MAX_COST:g} in size, got {v!r}: scale the "
                           "costs down (only their ratios decide the action)")
    return c


def act_spec(name, q, outcomes):
    """The costs of an act question -> {costs: C[action][outcome] of the full form (None for the short form), short:
    (W, D or None) of the short form {"wrong": W, "defer": D} (None for the full form), outcomes, defer, max_error}.
    The short form is kept as its two numbers: its matrix (W off the diagonal, a defer row of D) is outcomes x
    outcomes, built for every act question of a request at admission (255 outcomes: 1.6 MiB each), and
    expected_costs reads the same costs from the two numbers."""
    max_error = q.get("max_error")
    if max_error is not None:
        # as on the other types, a number between 0 and 1 (the legacy coercion of numeric text stays); "nan", 5 or
        # true were taken and deferred every decision as having no certified threshold
        try:
            max_error = None if isinstance(max_error, bool) else float(max_error)
        except (TypeError, ValueError, OverflowError):
            max_error = None
        if max_error is None or not 0 < max_error < 1:
            shown = json.dumps(q["max_error"])
            raise RequestError(f"question {name!r}: max_error must be a number between 0 and 1, got "
                               f"{shown if len(shown) <= 80 else shown[:77] + '...'}") from None
    costs = q.get("costs")
    if not isinstance(costs, dict) or not costs:
        raise RequestError(f"question {name!r}: act needs costs")
    if set(costs) <= {"wrong", "defer"} and not isinstance(costs.get("wrong"), dict):
        w, d = _cost(name, costs["wrong"]), None
        if "defer" in costs:
            if "defer" in outcomes:
                raise RequestError(f"question {name!r}: an outcome named 'defer' clashes with the defer action of costs")
            d = _cost(name, costs["defer"])
        defer = "defer" if "defer" in costs else None
        if q.get("defer_action") is not None and q["defer_action"] != defer:  # the short form has one defer action: "defer"
            raise RequestError(f"question {name!r}: defer_action {q['defer_action']!r} must be 'defer' and costs must give "
                               f"'defer' (the short form {{\"wrong\": W, \"defer\": D}} has no other action)")
        return _needs_defer(name, dict(costs=None, short=(w, d), outcomes=list(outcomes), defer=defer,
                                       max_error=max_error))
    by_key = {json_key(z): z for z in outcomes}
    for a, row in costs.items():
        if not isinstance(row, dict) or set(row) != set(by_key):
            raise RequestError(f"question {name!r}: costs[{a!r}] must give a cost for every outcome {outcomes}")
    C = {a: {by_key[k]: _cost(name, v) for k, v in row.items()} for a, row in costs.items()}
    defer = q.get("defer_action") or next((a for a in ("defer", "human") if a in C), None)
    if defer not in C and q.get("defer_action") is not None:
        raise RequestError(f"question {name!r}: defer_action {defer!r} is not among the actions {list(C)}")
    return _needs_defer(name, dict(costs=C, short=None, outcomes=list(outcomes), defer=defer, max_error=max_error))


def expected_costs(spec, probs):
    """{action: expected cost} of an act question (act_spec) under the outcome probabilities `probs`, in the order of
    its actions (the outcomes, then "defer", for the short form; the order given for the full form). The short form
    sums each action's row as its matrix held it, term for term in the outcomes' order (0.0 on the diagonal, W
    elsewhere; D on the defer row), so the sums are the same floats as from the matrix."""
    if spec.get("short") is None:
        return {a: sum(probs[z] * c for z, c in row.items()) for a, row in spec["costs"].items()}
    (w, d), outcomes = spec["short"], spec["outcomes"]
    exp = {y: sum(probs[z] * (0.0 if z == y else w) for z in outcomes) for y in outcomes}
    if d is not None:
        exp["defer"] = sum(probs[z] * d for z in outcomes)
    return exp


def cost_rows(spec):
    """The cost matrix C[action][outcome] of an act question, as the full form gives it (tests, tools)."""
    if spec.get("short") is None:
        return spec["costs"]
    (w, d), outcomes = spec["short"], spec["outcomes"]
    rows = {y: {z: 0.0 if z == y else w for z in outcomes} for y in outcomes}
    if d is not None:
        rows["defer"] = {z: d for z in outcomes}
    return rows


def _needs_defer(name, spec):
    """max_error refuses automatic actions, so it needs a defer action: checked before the run, not only when a
    decision is refused (the same request answered 200 or 422 by the model's confidence)."""
    if spec["max_error"] is not None and spec["defer"] is None:
        raise RequestError(f"question {name!r}: max_error needs a defer action (\"defer\"/\"human\" or defer_action)")
    return spec


NO_CERTIFICATE = "no certified threshold for this type at this max_error"
PLAIN = ("choice", "noul", "score")

# Decision rules (experimental, docs/DECISION_RULES.md): a noul or score question opts in with "decision_rule": "<rule
# id>" and its answer gains "decision"; a request without one takes the path of before, its answers byte-identical
SELECTOR = "decision_rule"
RULE_TYPES = ("noul", "score")
NO_RULE_CERTIFICATE = ("the decision rule's answer has no certificate: the certified thresholds hold for the most "
                       "probable answer only")


class DecisionRuleRefused(RequestError):
    """A decision_rule this server does not apply (HTTP 422, code INVALID_REQUEST): decision_rules_code says why, a
    code of decision_rules.DecisionRulesError (no_rules, unknown_rule, schema_mismatch, unsupported_type,
    request_mismatch) or the serving's own: invalid_selector, unsupported_media, unsupported_think (basal/think.py),
    unsupported_routing and rules_mismatch (basal-router), unsupported_endpoint (/v1/decisions, a 400 there).
    questions: {name: message} of every question refused once the request's questions were read over its state
    (Server.decide), which "errors": "per_question" answers with their errors while it decides the rest; codes: their
    codes."""

    def __init__(self, code, message, questions=None, codes=None):
        super().__init__(message)
        self.decision_rules_code = code
        if questions:
            self.questions, self.codes = questions, codes or {}


def selectors(questions):
    """{name: its decision_rule} of the questions that give one ({} for none)."""
    return {n: q[SELECTOR] for n, q in questions.items() if isinstance(q, dict) and SELECTOR in q}


def check_selectors(body):
    """The decision_rule of every question of a request that gives one, before anything else of it is read: a
    non-empty string on a noul or score question (not multi, tool, act, choice, rank or a task) -> DecisionRuleRefused.
    Whether the request has media (media_selectors), and whether the rule exists and fits the question's schema
    (Server.rules_for), are read once the whole request is admitted."""
    questions = body["questions"]
    for name, rule_id in selectors(questions).items():
        q = questions[name]
        if not isinstance(rule_id, str) or not rule_id:
            raise DecisionRuleRefused("invalid_selector", f"question {name!r}: decision_rule must be the id of a rule "
                                                          f"(a non-empty string), got {rule_id!r}")
        t = q.get("type", "choice")
        if t not in RULE_TYPES:
            raise DecisionRuleRefused("unsupported_type", f"question {name!r}: decision rules apply to noul and score "
                                                          f"questions, not to {t}")


def decisions_last(out):
    """A response whose answers may carry a "decision" (decision rules) -> the same, each decision moved after every
    field added since the answer was built (a think server's "meta", --review-sample's "review"): the decision comes
    last, every field before it as without the rule."""
    for a in out["answers"].values():
        if isinstance(a, dict) and "decision" in a:
            a["decision"] = a.pop("decision")
    return out


def media_selectors(body):
    """An admitted request with media and questions that select a decision rule -> DecisionRuleRefused naming each of
    them (unsupported_media: rules are fitted on text), before its media is decoded; with "errors": "per_question" the
    other questions are decided."""
    if body.get("media") is None and body.get("images") is None:
        return
    sel = selectors(body["questions"])
    if sel:
        why = {n: f"question {n!r}: decision rules are not applied to requests with media (images or audio)" for n in sel}
        raise DecisionRuleRefused("unsupported_media", next(iter(why.values())), why, dict.fromkeys(sel,
                                                                                               "unsupported_media"))


def rules_block(rules):
    """GET /v1/models' "decision_rules": the --decision-rules file loaded (DecisionRules.describe: its id, sha256,
    format, created, basal_version, metric and per rule the type, method and parameters), null without."""
    return None if rules is None else rules.describe()


def answer_ids(q):
    """The ask_if values that name each answer of a choice / noul / score item -> its canonical answer: noul yes / no
    (or true / false), a choice option key, a score level key or its text. For score questions, any value that matches
    both a key and another level's text (or two distinct levels' texts) is omitted so ask_if refuses it as ambiguous."""
    if q["type"] == "noul":
        return {"yes": "true", "true": "true", "no": "false", "false": "false"}
    # (a key given as a number or null, in a list of options: named by its JSON text, as the answer writes it; a
    # mix of such keys and text gave a 500 sorting them for the message, and they could not be named at all)
    ids = {json_key(k): k for k in q["keys"]}
    if q["type"] == "score":
        ambiguous = set()
        for k, o in zip(q["keys"], q["options"]):
            if o in ids and ids[o] != k:
                ambiguous.add(o)
            elif o not in ambiguous:
                ids[o] = k
        for o in ambiguous:
            ids.pop(o, None)
    return ids


def answer_id(q, ans):
    """The canonical answer of a plain answer: noul "true" / "false" (true on a tie), the choice, the top score level;
    the decision rule's key for an answer with a "decision"."""
    if isinstance(ans.get("decision"), dict):
        dk = ans["decision"]["key"]
        return {json_key(k): k for k in q["keys"]}.get(dk, dk)
    if q["type"] == "noul":
        return "true" if ans["probabilities"]["true"] >= ans["probabilities"]["false"] else "false"
    if q["type"] == "choice":
        return ans["choice"]
    best = max(ans["probabilities"], key=ans["probabilities"].get)
    by_jk = {json_key(k): k for k in q["keys"]}
    return by_jk.get(best, best)


GATES = ("ask_if", "depends_on")


def ungated(q):
    """A question without its ask_if / depends_on (checked on its own fields)."""
    return {k: v for k, v in q.items() if k not in GATES} if isinstance(q, dict) else q


def gate_names(q):
    """The question names a question's ask_if / depends_on give, in order ([] for none, or for fields that give no
    names)."""
    if not isinstance(q, dict):
        return []
    ask, dep = q.get("ask_if"), q.get("depends_on")
    names = (list(ask) if isinstance(ask, dict) else []) + (list(dep) if isinstance(dep, list) else [])
    return list(dict.fromkeys(x for x in names if isinstance(x, str)))


def ask_gates(questions, qs):
    """The questions' depends_on / ask_if (as in vLLM's structured-diffusion example) -> [(name, {question: canonical
    answers})] of the questions with an ask_if, each after every question it names. Checked: known names, no cycle,
    ask_if naming a choice / noul / score question, values among its answers (answer_ids). basal-serve answers every
    question over the state in one pass, so depends_on puts no earlier answer into a prompt; a question whose ask_if
    fails is answered null afterwards (skip_answers)."""
    if not any(isinstance(q, dict) and ("depends_on" in q or "ask_if" in q) for q in questions.values()):
        return []
    plain = {q["name"]: q for q in qs if q["type"] in PLAIN}
    deps, gates = {}, {}
    for name, q in questions.items():
        d = [] if q.get("depends_on") is None else q["depends_on"]
        ask = {} if q.get("ask_if") is None else q["ask_if"]
        if not isinstance(d, list) or not all(isinstance(x, str) for x in d):
            raise RequestError(f"question {name!r}: depends_on must be a list of question names")
        if not isinstance(ask, dict) or not all(isinstance(v, list) and v for v in ask.values()):
            raise RequestError(f"question {name!r}: ask_if must map a question name to a non-empty list of its answers")
        for x in list(d) + list(ask):
            if x not in questions or x == name:
                raise RequestError(f"question {name!r}: depends on unknown question {x!r}")
        for x, vals in ask.items():
            if x not in plain:
                raise RequestError(f"question {name!r}: ask_if names {x!r}, not a choice, noul or score question")
            ids = answer_ids(plain[x])
            # (true / false / null / finite numbers: canonical JSON text form via json_key)
            vals = [json_key(v) if v is None or isinstance(v, (bool, int))
                    or (isinstance(v, float) and math.isfinite(v)) else v for v in vals]
            bad = [v for v in vals if not isinstance(v, str) or v not in ids]
            if bad:
                raise RequestError(f"question {name!r}: ask_if values {bad} for {x!r} must be among {sorted(ids)}")
            gates.setdefault(name, {})[x] = {ids[v] for v in vals}
        deps[name] = set(d) | set(ask)
    # In layers: every question whose names are all in earlier layers, in the request's order. Each question is
    # counted down once per name it gives (rescanning every question per layer was quadratic in a chain of them).
    index = {n: i for i, n in enumerate(deps)}
    left, named_by = {n: len(ds) for n, ds in deps.items()}, {}
    for n, ds in deps.items():
        for x in ds:
            named_by.setdefault(x, []).append(n)
    order, done, ready = [], 0, [n for n in deps if not left[n]]
    while ready:
        done += len(ready)
        order += [(n, gates[n]) for n in ready if n in gates]
        nxt = []
        for x in ready:
            for n in named_by.get(x, ()):
                left[n] -= 1
                if not left[n]:
                    nxt.append(n)
        ready = sorted(nxt, key=index.__getitem__)
    if done < len(deps):
        raise RequestError(f"depends_on / ask_if: a cycle among {sorted(n for n in deps if left[n])}")
    return order


def skip_answers(answers, gates, qs):
    """ask_if as a post-filter: a question whose ask_if fails (the named question's answer is not among the values, or
    it was skipped itself) is answered null -> the skipped names."""
    by = {q["name"]: q for q in qs}
    skipped = []
    for name, ask in gates:
        if any(answers.get(x) is None or answer_id(by[x], answers[x]) not in ok for x, ok in ask.items()):
            answers[name] = None
            skipped.append(name)
    return skipped


def images_as_media(images):
    """"images" (data:image/... URLs or {"content_type": "image/...", "base64": ...}, as in vLLM's structured-diffusion
    example) -> "media" image items."""
    if not isinstance(images, list) or not images:
        raise RequestError("images must be a non-empty list of data:image/... URLs or {content_type, base64} objects")
    out = []
    for i, im in enumerate(images):
        if isinstance(im, str) and im.startswith("data:image/"):
            out.append({"type": "image", "data": im})
        elif isinstance(im, dict) and str(im.get("content_type", "")).startswith("image/") \
                and isinstance(im.get("base64"), str):
            out.append({"type": "image", "data": im["base64"]})
        else:
            raise RequestError(f"images[{i}]: a data:image/... URL or an object with content_type and base64")
    return out


def certified(cal, max_error, q_type):
    """The certified confidence threshold of a max_error target for a question type: the type's own
    (thresholds[target].per_type[type]), else None, and the type's decisions with that max_error are deferred. The
    threshold pooled over the types (thresholds[target].confidence) is informational and never applied: a type without
    its own certificate can run above the target under it. Only a format-1 file written before per-type thresholds
    (no per_type at all, the basal-1.5 files) keeps its pooled threshold, its only certificate."""
    entry = (cal.get("thresholds") or {}).get(str(float(max_error))) or {}
    if "per_type" not in entry and cal.get("prompt", 1) == 1:
        return entry.get("confidence")
    return ((entry.get("per_type") or {}).get(q_type) or {}).get("confidence")


NO_CONFORMAL = "no conformal threshold for this type at this coverage: the set is every option"


def answer_set(p, p_min):
    """Indices of the conformal answer set of probabilities p: every option with p >= p_min, the most probable first
    (ties in option order) and always in; every option when p_min is None."""
    order = sorted(range(len(p)), key=lambda i: -p[i])
    return order if p_min is None else [i for j, i in enumerate(order) if j == 0 or p[i] >= p_min]


def limits(name, q, t):
    """The optional "coverage" (conformal answer set) and "max_error" (abstain flag) of a choice / noul / score
    question -> extra item fields; refused on the other types (act and tool read their own max_error)."""
    plain = t in ("choice", "noul", "score")
    if q.get("coverage") is not None and not plain:
        raise RequestError(f"question {name!r}: coverage is supported on choice, noul and score questions")
    if q.get("max_error") is not None and t == "multi":
        raise RequestError(f"question {name!r}: max_error is not supported on multi questions (the certified thresholds "
                           "are for single decisions)")
    out = {}
    for k in ("coverage", "max_error") if plain else ():
        v = q.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
            raise RequestError(f"question {name!r}: {k} must be a number between 0 and 1")
        out[k] = float(v)
    return out


def plain_limits(ans, q, probs, conf, cal):
    """A plain answer with "coverage": its answer_set (the keys whose probability reaches the type's conformal p_min
    at that level, calibration conformal.levels[L].per_type[type]) and the coverage; with "max_error": "abstain",
    true when the confidence is below the type's certified threshold for that target or it has none."""
    if "coverage" in q:
        level = ((cal.get("conformal") or {}).get("levels") or {}).get(str(q["coverage"])) or {}
        p_min = ((level.get("per_type") or {}).get(q["type"]) or {}).get("p_min")
        keys = list(probs)
        ans["answer_set"] = [keys[i] for i in answer_set([probs[k] for k in keys], p_min)]
        ans["coverage"] = q["coverage"]
        if p_min is None:
            ans["coverage_note"] = NO_CONFORMAL
    if "max_error" in q:
        thr = certified(cal, q["max_error"], q["type"])
        if thr is None:
            ans["max_error"] = NO_CERTIFICATE
        ans["abstain"] = thr is None or conf < thr
    return ans


def certified_table(cal):
    """{max_error target: {question type: certified confidence threshold}} of a calibration ({} without thresholds):
    what a client needs to tell automatable decisions from those to review."""
    table = {}
    for target in (cal.get("thresholds") or {}):
        row = {t: c for t in ("choice", "noul", "score") if (c := certified(cal, float(target), t)) is not None}
        if row:
            table[target] = row
    return table


def act_answer(q, probs, conf, cal):
    """Minimum expected cost action; with max_error, automatic actions below the certified threshold of the question's
    type are refused, and all of them when the type has no certified threshold for that target (`deferred`)."""
    spec = q["act"]
    exp = expected_costs(spec, probs)
    action = min(exp, key=exp.get)
    ans = {"type": "act", "action": action, "expected_costs": {json_key(a): round(v, 6) for a, v in exp.items()},
           "answer": max(probs, key=probs.get), "probabilities": {json_key(k): v for k, v in probs.items()},
           "confidence": conf}
    if spec["max_error"] is not None:
        thr = certified(cal, spec["max_error"], q["base"])
        if thr is None:
            ans["max_error"] = NO_CERTIFICATE
        if (thr is None or conf < thr) and action != spec["defer"]:
            if spec["defer"] is None:
                raise RequestError("max_error needs a defer action (\"defer\"/\"human\" or defer_action)")
            ans["action"], ans["refused"] = spec["defer"], action
        ans["deferred"] = ans["action"] == spec["defer"]
    validated = fitted_temperatures(cal) and (q["base"] == "noul" or q.get("option_keys") == "hide")
    ans["calibration"] = "validated" if validated else "unvalidated"
    return ans


def multi_answer(q, p_yes):
    probs = dict(zip(q["keys"], p_yes))
    objective = q.get("objective", "threshold")
    sel, score, applied = select_set(probs, objective, q["threshold"], q["min"], q["max"], q.get("exclusive"),
                                     q.get("fallback"), q.get("fallback_threshold"))
    conf = 1.0
    for k, v in probs.items():
        conf *= v if k in sel else 1 - v
    out_probs = {json_key(k): v for k, v in probs.items()}
    if objective == "threshold":  # the 1.5 response (plus constraints_applied when the request has constraints)
        ans = {"type": "multi", "selected": sel, "probabilities": out_probs, "threshold": q["threshold"],
               "set_confidence": conf}
    else:
        ans = {"type": "multi", "selected": sel, "probabilities": out_probs, "objective": objective,
               "expected_score": score, "set_confidence": conf}
    if applied is not None:
        if q.get("fallback") is not None:  # request, the calibration file's fit for this label set, or the default
            applied["fallback_threshold_source"] = q.get("fallback_threshold_source") or "default"
        ans["constraints_applied"] = applied
    return ans


def stored_fallback(cal, q):
    """A multi question with a fallback and no fallback_threshold of its own takes the threshold basal-calibrate fitted
    for the same label set (calibration file 2's `multi` section), if any."""
    if q.get("fallback") is None or q.get("fallback_threshold") is not None:
        return
    entry = (cal.get("multi") or {}).get(label_set_id(q["keys"], q["labels"], q["fallback"])) or {}
    if entry.get("fallback_threshold") is not None:
        q["fallback_threshold"], q["fallback_threshold_source"] = float(entry["fallback_threshold"]), "calibration"


def fitted_temperatures(cal):
    """Whether a calibration file holds temperatures someone fitted: an option-count bucket, or a type temperature
    other than those basal-fold-temperature wrote for types that had none (temperature_defaulted: the implicit 1 as
    1 / T)."""
    implicit = set(cal.get("temperature_defaulted") or ())
    return bool(cal.get("temperature_per_bucket")) or any(t not in implicit for t in cal.get("temperature_per_prim") or {})


def temperature(cal, q_type, k):
    """Calibrated temperature of a question type with k options. Calibration file 2 (format-2 models) may give
    temperature_per_bucket[type]["lo-hi"] for option-count buckets ("2-10", "11-26", "27-255"); a type or count without
    a bucket uses temperature_per_prim[type] (the only form in 1.5 files), else 1."""
    for b, T in ((cal.get("temperature_per_bucket") or {}).get(q_type) or {}).items():
        lo, hi = (int(x) for x in b.split("-"))
        if lo <= k <= hi:
            return float(T)
    return float((cal.get("temperature_per_prim") or {}).get(q_type, 1.0))


def _sections(cal, path):
    """The parts of a calibration file basal-serve reads must be objects (a list or a number failed at start-up or at
    a request with a traceback) -> SystemExit naming the part."""
    if not isinstance(cal, dict):
        raise SystemExit(f"{path}: a calibration file is a JSON object, got {type(cal).__name__}")
    for key in ("temperature_per_prim", "temperature_per_bucket", "thresholds", "conformal", "multi"):
        if cal.get(key) is not None and not isinstance(cal[key], dict):
            raise SystemExit(f"{path}: {key} must be an object, got {type(cal[key]).__name__}")
    for t, bs in (cal.get("temperature_per_bucket") or {}).items():
        if not isinstance(bs, dict):
            raise SystemExit(f"{path}: temperature_per_bucket[{t!r}] must be an object of {{\"lo-hi\": T}}")


def _share(path, where, v, key=False):
    """A threshold-like value of a calibration file (a confidence, a p_min, a fallback threshold) -> its number:
    None (no certificate) as it is, a number or numeric text (read as a number, as a temperature is) within 0..1;
    else SystemExit naming it (a string was compared with a float at a request, HTTP 500). key: a max_error or
    coverage key ("0.05"), which must read as a number."""
    if v is None and not key:
        return None
    try:
        x = float(v) if not isinstance(v, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        x = math.nan
    if not math.isfinite(x) or not 0 <= x <= 1:
        what = "a max_error or coverage level" if key else "a threshold"
        raise SystemExit(f"{path}: {where} is {v!r}, {what} is a number from 0 to 1")
    return x


def _entries(path, where, section):
    """{key: object} of a part of a calibration file (None: nothing), each entry an object (or None) -> SystemExit
    naming a part or an entry that is not."""
    if section is None:
        return
    if not isinstance(section, dict):
        raise SystemExit(f"{path}: {where} must be an object, got {type(section).__name__}")
    for k, e in section.items():
        if e is not None and not isinstance(e, dict):
            raise SystemExit(f"{path}: {where}[{k!r}] must be an object, got {type(e).__name__}")
        yield k, e or {}


def check_thresholds(cal, path):
    """The thresholds, conformal levels and fitted fallback thresholds of a calibration file, as
    basal-serve reads them at a request (certified, plain_limits, stored_fallback): objects where it reads
    objects, and each value None, a number or numeric text within 0..1, read as a number (in place). A hand-edited
    or corrupt file is refused at start-up with the key named, not answered 500 at a request or GET /v1/models; the
    files basal-calibrate writes, and every published one, pass unchanged. The max_error and coverage keys are read as
    numbers too: each is written as a request looks it up (str(float(key)): "0.10" as "0.1"), and two keys of the same
    number are refused. Before, a file with "0.10" loaded and every decision with max_error 0.1 found no threshold."""
    def numeric_keys(parent, name, where):
        section = parent.get(name) if isinstance(parent, dict) else None
        if not isinstance(section, dict):
            return
        out, given = {}, {}
        for k, v in section.items():
            key = str(_share(path, f"{where} key {k!r}", k, key=True))
            if key in out:
                raise SystemExit(f"{path}: {where} has the keys {given[key]!r} and {k!r}, both {key}; keep one")
            out[key], given[key] = v, k
        parent[name] = out
    numeric_keys(cal, "thresholds", "thresholds")
    numeric_keys(cal.get("conformal"), "levels", "conformal.levels")
    for target, e in _entries(path, "thresholds", cal.get("thresholds")):
        _share(path, f"thresholds key {target!r}", target, key=True)
        if "confidence" in e:
            e["confidence"] = _share(path, f"thresholds[{target!r}].confidence", e["confidence"])
        for t, pe in _entries(path, f"thresholds[{target!r}].per_type", e.get("per_type")):
            if "confidence" in pe:
                pe["confidence"] = _share(path, f"thresholds[{target!r}].per_type[{t!r}].confidence", pe["confidence"])
    for level, e in _entries(path, "conformal.levels", (cal.get("conformal") or {}).get("levels")):
        _share(path, f"conformal.levels key {level!r}", level, key=True)
        for t, pe in _entries(path, f"conformal.levels[{level!r}].per_type", e.get("per_type")):
            if "p_min" in pe:
                pe["p_min"] = _share(path, f"conformal.levels[{level!r}].per_type[{t!r}].p_min", pe["p_min"])
    for sid, e in _entries(path, "multi", cal.get("multi")):
        if e.get("fallback_threshold") is not None:
            e["fallback_threshold"] = _share(path, f"multi[{sid!r}].fallback_threshold", e["fallback_threshold"])


def check_calibration(cal, fmt, path):
    """Malformed buckets or a file fitted for another prompt format are refused at start-up, not on a request. A
    temperature is refused only when temperature() would break on it (float() of it fails, or it is NaN, infinite,
    0 or below); "1.2" as a string is read as before, and a key that is not a question type is never looked up. The
    parts it reads are objects, and its thresholds are checked as it reads them (check_thresholds)."""
    _sections(cal, path)
    check_thresholds(cal, path)
    for t, bs in (cal.get("temperature_per_bucket") or {}).items():
        for b in bs:
            if not re.fullmatch(r"\d+-\d+", b) or int(b.split("-")[0]) > int(b.split("-")[1]):
                raise SystemExit(f"{path}: temperature_per_bucket[{t!r}] has a bad bucket {b!r} (\"lo-hi\", e.g. \"2-10\")")
    temps = [(f"temperature_per_prim[{t!r}]", T) for t, T in (cal.get("temperature_per_prim") or {}).items()
             if t in QUESTION_TYPES]
    temps += [(f"temperature_per_bucket[{t!r}][{b!r}]", T) for t, bs in (cal.get("temperature_per_bucket") or {}).items()
              if t in QUESTION_TYPES for b, T in bs.items()]
    for where, T in temps:  # temper() divides by T: 0 or NaN gives NaN probabilities (HTTP 500), T < 0 inverts the ranking
        try:
            x = float(T)
        except (TypeError, ValueError, OverflowError):
            x = float("nan")
        if not math.isfinite(x) or x <= 0:
            raise SystemExit(f"{path}: {where} is {T!r}, a temperature is a finite number above 0")
    if cal.get("prompt", fmt) != fmt:
        raise SystemExit(f"{path} was fitted for prompt format {cal['prompt']}, the model uses format {fmt}")


def calibration_name(kind, quant, preset=None, llama_graph=False, mlx_metal=False):
    """Engine name of the per-engine calibration file CALIBRATION.<engine>.json: the opt-in LlamaGraph engine
    (llamagraph, or llamagraph.<quant>), the opt-in MLX pure-Metal engine (mlx.metal), the quantised CUDA modes
    (fp8, nvfp4, int8), the engines other than the basal bf16 path and a --vllm-preset other than the default
    (vllm.<preset>); None = CALIBRATION.json."""
    if kind == "graph" and llama_graph:
        return f"llamagraph.{quant}" if quant in ("fp8", "nvfp4", "int8", "int8_w8a16") else "llamagraph"
    if kind == "mlx" and mlx_metal:
        return "mlx.metal.q8" if quant == "q8" else "mlx.metal"
    if kind in ("graph", "exit") and quant in ("fp8", "nvfp4", "int8", "int8_w8a16"):
        return quant
    if kind == "vllm" and preset not in (None, "default"):
        return f"vllm.{preset}"
    return kind if kind in ("vllm", "sglang", "mlx", "gguf", "edge", "ollama", "llamacpp", "tpu") else None


DETERMINISTIC_KINDS = ("graph", "exit", "eager", "mps", "mlx", "gguf", "edge", "strix", "tpu")  # engines that run in this process


def deterministic_setup(kind):
    """--deterministic: one request per forward (its own packed rows and shapes, never batched with other requests) and
    deterministic kernels, so an answer does not depend on load or on which requests run at the same time. Must run
    before the first cuBLAS call (the workspace setting is read when the handle is created)."""
    if kind not in DETERMINISTIC_KINDS:
        raise SystemExit("--deterministic needs an engine that runs in this process (fast, fast-nocompile, fast-exit, "
                         "fp8, nvfp4, eager, mps, mlx, gguf, edge, strix, tpu); vLLM, SGLang, Ollama and llama.cpp server "
                         "batch requests their own way")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    set_fp8_fast_accum(False)  # FP8 GEMMs with full accumulation (fast accumulation rounds by kernel choice)


def one_request_of(kind, backend):
    """Whether an engine call takes one request only: Gemma 4 on the Apple GPU (eager / mps). Batching requests there
    bought no throughput, and its larger forwards grew the MPS allocator's cache past a 24 GB Mac's memory (4 in
    flight: 6-11x slower than one at a time, swapping); a request's answers then do not depend on what else is in
    flight."""
    return (kind in ("eager", "mps") and getattr(backend, "g4", None) is not None
            and str(getattr(backend, "dev", "")).startswith("mps"))


def one_request_refused(a, one_request):
    """Why the server cannot run as asked with one request per engine call (None: it can): --scheduler on keeps long
    requests in a backlog to join calls with others, which one request per call does not do."""
    if one_request and getattr(a, "scheduler", "auto") == "on":
        return ("--scheduler on: basal-omni on the Apple GPU (--mode eager / mps) runs one request per engine call, so "
                "there is no backlog to schedule; leave --scheduler at auto or off")
    return None


def lanes_refused(a, kind):
    """Why basal-serve --lanes N cannot run as asked (None: it can; Qwen3.5 models are refused where they are found)."""
    n = getattr(a, "lanes", 1)
    if n < 1:
        return "--lanes must be at least 1"
    if n == 1:
        return None
    if not a.deterministic:
        return "--lanes needs --deterministic (without it, concurrent requests share forwards)"
    if kind != "graph":
        return "--lanes needs the CUDA graph engine (--mode fast, fast-nocompile, fp8, nvfp4)"
    if getattr(a, "long_lane", "off") == "on":
        return "--lanes is not combined with --long-lane"
    if lean_arg(getattr(a, "lean", "off")):
        return "--lanes is not combined with --lean"
    if os.environ.get("BASAL_EXPERIMENTAL_LANES") != "1":
        return ("--lanes is experimental in this version: under concurrent requests its lanes can return wrong answers "
                "or stop answering; BASAL_EXPERIMENTAL_LANES=1 turns it on for development only")
    return None


def long_lane_auto_off(kind, a, two_way=None, gdn=False):
    """--long-lane auto (the default, 2.8): why this server has no long lane, or None (it has one). It has one where
    --long-lane on is served and answers may depend on load: the CUDA graph engine, not a two-way model, --lanes or
    --deterministic, and a Qwen3.5 model only with --long-lane-gdn on. A long request takes it only while another
    request is in flight (lane_of), so a request alone on the server is answered by the main lane, as with off."""
    if kind != "graph":
        return "not the CUDA graph engine"
    if two_way:
        return "a two-way model"
    if getattr(a, "lanes", 1) > 1:
        return "--lanes"
    if getattr(a, "deterministic", False):
        return "--deterministic: answers independent of load"
    if gdn and getattr(a, "long_lane_gdn", "off") != "on":
        return "a Qwen3.5 model without --long-lane-gdn on"
    return None


def long_lane_note(srv):
    """The ready line's words on the long lane: why --long-lane auto / eager gave the CUDA graph engine none (a
    Qwen3.5 model without --long-lane-gdn on, a two-way model, --lanes, --deterministic), else nothing."""
    off = getattr(srv, "long_off", None)
    return f" no long lane ({off})" if off else ""


def _answer(fut, res):
    if not fut.done():
        fut.set_result(res)


def out_of_memory(e):
    """The GPU ran out of memory: torch.OutOfMemoryError (CUDA, MPS), or a CUDA / Metal error that says so."""
    return isinstance(e, torch.OutOfMemoryError) or isinstance(e, RuntimeError) and (
        "out of memory" in str(e).lower() or "OutOfMemory" in str(e))


def release_gpu_memory():
    """After an engine call that ran out of GPU memory: the failed forward's blocks back to the device, which the
    allocator keeps cached (CUDA, and Apple's MPS, where the error is a RuntimeError, not torch.OutOfMemoryError, and
    the cache was never released)."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        gc.collect()  # (a failed request's tensors still referenced from its traceback's frames)
        torch.mps.empty_cache()


def http_status(e):
    """The status code of a failed request: 422 for an invalid request (RequestError: the client must change it),
    503 when the GPU ran out of memory (a retry may succeed: the server frees the request's memory) or more requests
    are in flight than --max-requests (Overloaded) or an engine call stalled (EngineStalled), 504 past
    --request-timeout (TimedOut), 500 for any other server error."""
    if isinstance(e, RequestError):
        return 422
    if isinstance(e, TimedOut):
        return 504
    return 503 if isinstance(e, (Overloaded, EngineStalled)) or out_of_memory(e) else 500


def entry_tokens(entry):
    """The prompt tokens of a main-lane queue entry, for --stall-s and the measured speed: its state prefix once (its
    cut), then every prompt's own tokens, as the long lane counts them. Only the longest prompt was counted, so a
    request of 200 questions in one entry (SOAM) was expected to take as long as one of a single question, and on an
    engine that reads prompt by prompt it could be failed as stalled (and the server exit, with --stall-exit on)."""
    prompts, cut = entry[0], (entry[4] if len(entry) > 4 else None) or 0
    shared = min([cut] + [len(p) for p in prompts])
    return shared + sum(len(p) - shared for p in prompts)


def _fail(futs, e):
    """Requests of a failed engine call get its error. Out of GPU memory: the frames of the failed forward are cleared
    first; through the traceback (and the futures that hold it, a reference cycle) they kept its tensors alive until
    a garbage collection, so the handler's empty_cache could not return them and the next requests ran out of memory
    too (ultra in eager: a 2k-token request right after an 82k-token one, 20 Oct)."""
    if out_of_memory(e):
        traceback.clear_frames(e.__traceback__)
    for f in futs:
        if not f.done():
            f.set_exception(e)


def state_disk_supported():
    """Whether --state-cache-dir can run here (POSIX: Linux, macOS), checked before the model loads; the disk tier
    refuses it too (basal/state_disk.py, supported)."""
    from .state_disk import supported
    return supported()


def caches_unused(a, kind, shared):
    """The cache flags given that the engine will not use -> one start-up warning naming them, else None: the CUDA
    graph engine without prefix sharing (--orders 1 with --soam off) caches no state or prefix (--state-cache-gb,
    --prefix-cache on, --state-cache-dir); the early-exit engine (--mode fast-exit) keeps no state cache."""
    if kind == "exit" and getattr(a, "state_cache_gb", 0):
        return ("basal: warning: --state-cache-gb is not used: the early-exit engine (--mode fast-exit) keeps no state "
                "cache")
    if shared or kind != "graph":
        return None
    flags = [f for f, given in (("--state-cache-gb", getattr(a, "state_cache_gb", 0)),
                                ("--prefix-cache", getattr(a, "prefix_cache", "off") == "on"),
                                ("--state-cache-dir", getattr(a, "state_cache_dir", None))) if given]
    if not flags:
        return None
    named = f"{flags[0]} is" if len(flags) == 1 else f"{', '.join(flags[:-1])} and {flags[-1]} are"
    return (f"basal: warning: {named} not used: with --orders 1 and --soam off the engine shares no prefix, so it "
            "caches none")


def state_disk_args(a):
    """The disk tier's GraphBackend arguments (--state-cache-dir); none without it, so other engines' signatures are
    left alone."""
    d = getattr(a, "state_cache_dir", None)
    return dict(state_cache_dir=d, state_cache_disk_gb=getattr(a, "state_cache_disk_gb", 20.0)) if d else {}


def _keeps_length(part, kinds):
    """Whether a tokenizer.json normalizer / pre-tokenizer never makes the text shorter: None, or of the kinds given
    (a Sequence of them; a Replace of a string by one at least as long; a Split that keeps what it splits on)."""
    if part is None:
        return True
    t = part.get("type")
    if t == "Sequence":
        return all(_keeps_length(x, kinds) for x in part.get("normalizers") or part.get("pretokenizers") or ())
    if t == "Replace":
        pat = part.get("pattern") or {}
        return "Replace" in kinds and isinstance(pat.get("String"), str) \
            and len(part.get("content") or "") >= len(pat["String"])
    if t == "Split":
        return "Split" in kinds and part.get("behavior") != "Removed"
    return t in kinds


def token_chars(tok):
    """The most characters of a text that one token can stand for: the tokenizer's longest vocabulary entry, whose
    characters each stand for a byte or a character of the text (a byte-level BPE, or a BPE with byte fallback: no
    character is dropped or folded into an unknown token). None where that bound does not hold or cannot be read: not
    a fast tokenizer, another model, or a normalizer or pre-tokenizer that can make the text shorter (NFC, NFKC,
    Strip, whitespace splits)."""
    try:
        cfg = json.loads(tok.backend_tokenizer.to_str())
        vocab = tok.get_vocab()
    except Exception:  # noqa: BLE001  (no bound: every prompt is tokenized, as before)
        return None
    model, pre = cfg.get("model") or {}, cfg.get("pre_tokenizer")
    byte_level = "ByteLevel" in json.dumps(pre)
    if model.get("type") != "BPE" or not (model.get("byte_fallback") or byte_level) or not vocab \
            or not _keeps_length(cfg.get("normalizer"), ("Replace", "Prepend")) \
            or not _keeps_length(pre, ("ByteLevel", "Metaspace", "Split", "Digits", "Punctuation")):
        return None
    return max(map(len, vocab))


def states_cached(a, backend):
    """--state-cache-gb: requests are cut at their state, unless the engine leaves the cache off (block FP8: the
    request path is then the one without a cache)."""
    return bool(getattr(a, "state_cache_gb", 0)) and not getattr(backend, "state_cache_off", False)


def start_worker(srv, run, lane):
    """Fail outstanding work and make worker loss visible to health probes and the process supervisor."""
    async def supervise():
        try:
            await run()
        except asyncio.CancelledError:
            raise
        except Exception as err:
            print(f"basal: {lane} worker failed: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
        if not isinstance(srv, Server):
            return
        srv.worker_failure = f"{lane} worker stopped; restart this server"
        gate = getattr(srv, "gate", None)
        if gate is not None:
            if lane == "main":
                gate.main_stall(True)
            gate.hold(False)
        failure = EngineStalled(srv.worker_failure)
        _fail(list(getattr(srv, "waiting", None) or ()), failure)
        _fail(list(getattr(srv, "media_futs", None) or ()), failure)
        for watch in (getattr(srv, "watched", None) or {}).values():
            _fail(watch[2], failure)
        if getattr(srv, "stall_exit", False):  # (hard_exit: the vLLM chat server's process group killed first)
            hard_exit(srv.STALL_EXIT)
    return asyncio.create_task(supervise())


class LaneGate:
    """The GPU between the two lanes of --long-lane, main lane first. The long lane runs one decoder layer at a time and
    calls between(i) before each layer: it keeps at most two layers queued on the GPU (so the main lane never waits
    behind more than that), and when the main lane has work, the long lane has run for at least `slice_s` since it
    last resumed and its recent share of the GPU's busy time is at least `share`, it lets its queued layers finish and
    waits for the main lane's next engine call to end (or for the main lane to go idle). Below its share it keeps
    running, so long requests advance under constant short traffic; the busy times decay with a 2 s time constant.

    That share is not enough under a full main queue: both lanes queue their work on the GPU in order, so each long
    layer waits behind the main lane's engine calls queued before it (and that wait counts as the long lane's busy
    time), and a long request advanced about one layer per main-lane call (Gemma 4 31B, 32 clients: long requests
    waited 300-600 s while short ones were answered in 2 s). So a long-lane request waits at most about MAX_WAIT_S:
    once one has waited that long, the long lane's call holds the GPU (hold): it no longer yields, and the main lane
    starts no engine call until it ends (main_turn), its calls in flight finishing first."""

    TAU = 2.0  # seconds: memory of the busy-time shares
    MAX_WAIT_S = 30.0  # seconds a long-lane request may wait before its lane's call holds the GPU

    def __init__(self, slice_s, cuda=True, share=0.5):
        self.slice, self.cuda, self.share = slice_s, cuda, share
        self.cv = threading.Condition()
        self.pending = 0    # main lane: queue entries not yet answered (queued or in an engine call)
        self.calls = 0      # main lane: engine calls finished
        self.resumed, self.last, self.yields = 0.0, None, 0
        self.busy = {"long": 0.0, "main": 0.0}
        self.t_busy = self.mark = time.perf_counter()
        self.held, self.holds, self.opened = False, 0, None  # hold: the long lane's call has the GPU (opened: the
        # main lane's asyncio.Event, set while it may start engine calls)
        self.main_stalled = False  # a main-lane engine call is stalled (Server.on_stall): the long lane waits for none

    def main_stall(self, on):
        """A main-lane engine call is stalled (on) or no longer (off): the long lane does not wait for the main lane's
        next call to end (between), which a hung call would not do. It waited until its call held the GPU, up to
        MAX_WAIT_S of a long request's wait, at every stall."""
        with self.cv:
            self.main_stalled = on
            self.cv.notify_all()

    def hold(self, on):
        """The long lane's call holds the GPU (on) or no longer (off); on the event loop's thread. A long lane waiting
        for the main lane's next engine call (between) goes on at once: while held, the main lane starts none."""
        if self.opened is None:
            self.opened = asyncio.Event()
            self.opened.set()
        with self.cv:
            if on and not self.held:
                self.holds += 1
            self.held = on
            self.cv.notify_all()
        (self.opened.clear if on else self.opened.set)()

    async def main_turn(self):
        """The main lane may start an engine call: at once, unless the long lane's call holds the GPU (hold)."""
        while self.held:
            await self.opened.wait()

    def _account(self, lane, dt):
        now = time.perf_counter()
        k = math.exp(-(now - self.t_busy) / self.TAU)
        for x in self.busy:
            self.busy[x] *= k
        self.busy[lane] += dt
        self.t_busy = now

    def long_share(self):
        total = self.busy["long"] + self.busy["main"]
        return self.busy["long"] / total if total > 0 else 0.0

    def main_add(self, n):
        with self.cv:
            self.pending += n

    def main_done(self, n, seconds=0.0):
        with self.cv:
            self.pending -= n
            self.calls += 1
            self._account("main", seconds)
            self.cv.notify_all()

    def main_dropped(self, n):
        """n main-lane queue entries failed without an engine call (a stalled call's lane drained, Server.on_stall): no
        longer pending, so the long lane does not wait for a main-lane call that will never answer them."""
        with self.cv:
            self.pending -= n
            self.cv.notify_all()

    def start(self):
        """A long-lane engine call begins: its slice starts now."""
        self.resumed = self.mark = time.perf_counter()
        self.last = None

    def between(self, i):
        if self.cuda and self.last is not None:
            self.last.synchronize()  # the layer before the previous one is done: at most two layers queued
        now = time.perf_counter()
        with self.cv:
            self._account("long", now - self.mark)
            share = self.long_share()
        self.mark = now
        if not self.held and not self.main_stalled and self.pending and now - self.resumed >= self.slice \
                and share >= self.share:
            if self.cuda:
                torch.cuda.current_stream().synchronize()
            with self.cv:
                # the hold may begin during the sync or the wait: the main lane then starts no engine call until this
                # one ends (main_turn), so waiting for one would deadlock both lanes (hold notifies)
                target = self.calls + 1
                self.cv.wait_for(lambda: self.held or self.main_stalled or self.calls >= target or self.pending <= 0)
            self.yields += 1
            self.resumed = self.mark = time.perf_counter()
        if self.cuda:
            self.last = torch.cuda.Event()
            self.last.record()


def lean_arg(value):
    """--lean on / pass2 / off -> the GraphBackend argument (True, "pass2", False)."""
    return {"on": True, "off": False}.get(value, value)


def lean_tree(lean, tree, kind, compiled=True, quant=None):
    """--lean / --tree auto (opt-in; v2.0.0 defaults: off / dense) -> the values in effect. The compiled CUDA graph
    engine without torchao quantisation (--mode fast, bf16 or FP8 checkpoints) runs pass 2 with the lean layer and the
    FlexAttention trie mask (faster wherever pass 2 runs; dev v2 accuracy with two orders >= the dense mask's - 0.05
    points, bf16 and FP8); other engines and --lean on keep the dense mask."""
    if lean == "auto":
        lean = "pass2" if kind == "graph" and compiled and not quant and tree in ("auto", "flex") else "off"
    if tree == "auto":
        tree = "flex" if lean == "pass2" else "dense"
    return lean, tree


def refuse_lean_flex(lean, tree):
    """--lean on with --tree flex (both explicit, so refused before a mode is chosen or a model resolved)."""
    if lean == "on" and tree == "flex":
        raise SystemExit("--tree flex runs with --lean pass2; with --lean on its FlexAttention falls back to an "
                         "uncompiled kernel during CUDA graph capture and the engine fails to start")


def merge_arg(value):
    """--merge auto / on / off -> the GraphBackend argument ("auto", True, False)."""
    return {"on": True, "off": False}.get(value, "auto")


def default_orders(orders, fmt):
    """--orders: 1, 2, "auto" or "2le<N>" (both orders for questions with at most N options, one above); default 2
    for prompt-1 models (as in 1.5) and 1 for prompt-2 models."""
    if orders is None:
        return 2 if fmt == 1 else 1
    return orders if orders == "auto" or str(orders).startswith("2le") else int(orders)


def check_graph_shapes(backend, reference):
    """Before readiness, compare the captured graph keys and resolved limits with a qualified deployment."""
    if reference is None:
        return
    shapes = getattr(backend, "shapes", None)
    if not callable(shapes):
        raise SystemExit("--require-graph-shapes: this backend cannot report captured graph shapes")
    try:
        expected = json.loads(Path(reference).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise SystemExit(f"--require-graph-shapes: unable to read the shape record: {err}") from err
    actual = shapes()
    if not isinstance(expected, dict) or not expected.get("hash"):
        raise SystemExit("--require-graph-shapes: give the complete JSON object from a qualified graph-shapes log line")
    if expected != actual:
        fields = ", ".join(sorted(k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)
                                  or (k in expected) != (k in actual)))
        raise SystemExit(f"--require-graph-shapes: graph shapes differ from the qualified record ({fields}); "
                         "restore the qualified configuration and stabilize GPU memory during startup")


def response_cache(srv, a):
    """--response-cache-mb: the server's ResponseCache (basal/response_cache.py), its key under the served model, its
    revision and files, the adapter, the calibration and every option of this start; None without it."""
    mb = getattr(a, "response_cache_mb", None)
    if not mb:
        return None
    from .response_cache import TTL_S, ResponseCache
    adapter = getattr(srv, "adapter", None)
    identity = json.dumps([srv.name, getattr(srv, "revision", None), getattr(srv, "model_files", None),
                           adapter.identity if adapter else None, srv.cal, getattr(srv, "cal_prefix", None),
                           getattr(srv, "think_cal", None), getattr(srv, "think_signature", None), vars(a)],
                          sort_keys=True, default=str)
    ttl = getattr(a, "response_cache_ttl", None)
    return ResponseCache(int(mb * 2**20), TTL_S if ttl is None else ttl, identity)


def served_orders(a, fmt):
    """The option orders served: --order-average K (K orders, their mean), else --orders (default_orders)."""
    k = getattr(a, "order_average", None)
    if k is None:
        return default_orders(a.orders, fmt)
    if a.orders is not None:
        raise SystemExit("--order-average K replaces --orders: give one of them")
    return k


def orders_arg(value):
    """--orders values: 1, 2, auto, 2le<N> (N >= 2)."""
    if value in ("1", "2", "auto") or (re.fullmatch(r"2le[1-9][0-9]*", value) is not None and int(value[3:]) >= 2):
        return value
    raise argparse.ArgumentTypeError(f"--orders must be 1, 2, auto or 2le<N> (N >= 2), got {value!r}")


def orders_for(orders, k):
    """Option orders of a question with k options under --orders (auto: 1 in the first pass) or --order-average K (at
    most the k! distinct orders)."""
    if orders == 2:
        return 2
    if isinstance(orders, int) and orders > 2:
        return min(orders, math.factorial(k))
    if isinstance(orders, str) and orders.startswith("2le"):
        return 2 if k <= int(orders[3:]) else 1
    return 1


def option_orders(k, n):
    """The first n option orders (permutations of range(k)): the given order, the reversed one, then each rotation
    followed by its reverse, then the other permutations in lexicographic order. --orders 2 asks the first two;
    --order-average K the first K, so that with 2k orders every option is read at every position twice."""
    first, seen, out = list(range(k)), set(), []
    for perm in itertools.chain((first, first[::-1]), *(((first[r:] + first[:r]), (first[r:] + first[:r])[::-1])
                                                          for r in range(1, k)), map(list, itertools.permutations(first))):
        if len(out) == n:
            break
        if tuple(perm) not in seen:
            seen.add(tuple(perm))
            out.append(list(perm))
    return out


def order_average_arg(value):
    """--order-average K: K >= 2 option orders."""
    if re.fullmatch(r"[1-9][0-9]*", value) is not None and int(value) >= 2:
        return int(value)
    raise argparse.ArgumentTypeError(f"--order-average needs K >= 2 option orders, got {value!r}")


def models_payload(name, mode, policies, temperatures=None, prompt_format=None, orders=None, media=(),
                   calibration_warning=None, vllm_preset=None, layout=None, two_way=None, option_isolation=False,
                   certified=None, context=None, adapter=None, buckets=None, revision=None, model_files=None,
                   serving=None, model_content=None):
    """GET /v1/models in the official ModelMetadataList shape, plus the serving mode, early-exit levels, the
    temperatures in use ({} = uncalibrated probabilities, what basal-calibrate needs from a running server), the
    model's prompt format, the option orders served, why the --calibration file may not belong to the model, the
    --vllm-preset (--mode vllm), the two-way limits of a model trained with two-way reading, whether its options
    are read in isolated blocks and the --adapter identity (name@hash). revision and model_files (2.8): the Hugging
    Face commit served and its model_files digest, null when the model is no cache snapshot (or the digest cannot be
    read); always present, so basal-calibrate --url tells a server that does not know them from an older one.
    serving (3.0, a server's: models_entry): the rest of what makes its probabilities (serving_fields) and its
    "decision_rules", added last."""
    entry = {"name": name, "release_date": RELEASE_DATE,
             "description": "basal typed-decision model (choice / noul / score / act / multi / tool), Polish and "
                            "English",
             "mode": mode, "early_exit": sorted(policies), "temperature_per_prim": dict(temperatures or {})}
    entry["temperature_per_bucket"] = buckets or {}
    if prompt_format is not None:
        entry["prompt_format"] = prompt_format
    if media:  # --media on: the media the served model takes
        entry["media"] = list(media)
    if orders is not None:
        entry["orders"] = orders
    if calibration_warning:
        entry["calibration_warning"] = calibration_warning
    if vllm_preset:
        entry["vllm_preset"] = vllm_preset
    if layout not in (None, "canonical"):  # the prompt layout served (2.4.1; basal-calibrate fits its file)
        entry["layout"] = layout
    if two_way:
        entry["two_way"] = dict(two_way)
    if option_isolation:
        entry["option_isolation"] = True
    if certified is not None:
        entry["certified"] = certified
    if context is not None:
        entry["context"] = context
    if adapter:  # the LoRA adapter merged at load (basal-calibrate --url records it)
        entry["adapter"] = adapter
    if model_content is not None:
        entry["model_content"] = model_content
    entry["revision"], entry["model_files"] = revision, model_files  # (basal-calibrate --url records them)
    entry.update(serving or {})
    return {"models": [entry]}


TORCH_KINDS = ("eager", "exit", "graph", "mps", "strix")  # the engines that run the model in this process's torch
DTYPE_KINDS = TORCH_KINDS + ("vllm", "sglang", "tpu")  # the engines that load the weights in --dtype


def _varloop_has_auto_defaults(md):
    """True when model_dir is a VarLoop checkpoint with automatic V6/V7 or W4A16 defaults."""
    if md is None:
        return False
    p = Path(md)
    if not (p / "varloop.json").exists():
        return False
    from . import v6v7_ext as v67
    return v67.has_v6v7_controller(p) or (p / "u1a16_gauge_meta.json").exists()


def engine_signature(a, kind, quant, comp, md, backend=None):
    """The engine's part of the inference signature (decision_rules.SIGNATURE_FIELDS): each option as the server runs
    with it, resolved by the backend where it resolves it (the attention kernel, MLX's forward and compute, the readout
    layer), files by their content (path_digest); null for an option the engine kind does not read. kind, quant, comp:
    serve_options' (quant: --quant or the mode's)."""
    def g(name, default=None):
        return getattr(a, name, default)

    def resolved(attr, name, default=None):
        v = getattr(backend, attr, None)
        return v if isinstance(v, (str, bool, int)) and v is not None else g(name, default)
    graph, fp8, nvfp4 = kind in ("graph", "exit"), quant == "fp8", quant == "nvfp4"
    amax = g("nvfp4_amax") or (Path(md) / NVFP4_AMAX if nvfp4 and md is not None and (Path(md) / NVFP4_AMAX).exists()
                               else None)
    vl_res = backend.varloop_resolved() if (kind in ("eager", "graph") and hasattr(backend, "varloop_resolved")) else None
    if vl_res is not None:
        vl_passes = vl_res["varloop_passes"]
        vl_tau = vl_res["varloop_exit_tau"]
        vl_omega = vl_res["varloop_contrast_omega"]
        vl_opts = vl_res["varloop_options"]
    elif kind in ("eager", "graph"):
        vl_passes = g("varloop_passes")
        raw_tau = g("varloop_exit_tau")
        vl_tau = None if (raw_tau is None or raw_tau == "off") else raw_tau
        vl_omega = g("varloop_contrast_omega")
        vl_opts = {"auto": "off"} if (kind == "graph" and g("varloop_auto", "auto") == "off"
                                      and _varloop_has_auto_defaults(md)) else None
    else:
        vl_passes = vl_tau = vl_omega = vl_opts = None
    return {
        "gguf": path_digest(g("gguf")) if kind in ("gguf", "edge") else None,
        "ollama_model": g("ollama_model") if kind == "ollama" else None,
        "dtype": g("dtype", "bfloat16") if kind in DTYPE_KINDS else None,
        "device": device_of(backend, g("device")) if kind in ("eager", "mps")
        else getattr(backend, "edge_device", None) if kind == "edge" else None,
        "edge_threads": getattr(backend, "edge_threads", None) if kind == "edge" else None,
        "vllm_fast_prefill": g("vllm_fast_prefill", "auto") if kind == "vllm" else None,
        "eager_forward": g("eager_forward") if kind == "eager" else None,
        "eager_attn": g("eager_attn", "math") if kind == "eager" else None,
        "mlx_packed": bool(g("mlx_packed", False)) if kind == "mlx" else None,
        "mlx_forward": resolved("forward", "mlx_forward", "mlx-lm") if kind == "mlx" else None,
        "mlx_compute": resolved("compute", "mlx_compute", "auto") if kind == "mlx" else None,
        "attn": resolved("attn", "attn", "auto") if graph else None,
        "gemma_attn": g("gemma_attn", "auto") if kind == "graph" else None,
        "global_attn": g("global_attn", "flex") if kind == "graph" else None,
        "merge": g("merge", "auto") if graph else None,
        "lean": g("lean", "off") if kind == "graph" else None,
        "llama_graph": g("llama_graph", "off") if kind == "graph" else None,
        "compile_scope": g("compile_scope", "model") if kind == "graph" and comp else None,
        "tree": g("tree", "dense") if kind == "graph" else None,
        "batches": g("batches", "auto") if kind == "graph" else None,
        "readout_layer": resolved("readout_layer", "readout_layer", "off") if kind == "graph" else None,
        "template_prefix": g("template_prefix", "auto") if kind == "graph" else None,
        "prefix_cache": g("prefix_cache", "off") if kind in ("graph", "mlx") else None,
        "state_cache_bits": g("state_cache_bits", 16) if kind == "graph" else None,
        "state_cache_match": "whole" if g("state_cache_match") == "whole" else None,
        "fp8_scaling": g("fp8_scaling", "auto") if graph and fp8 else None,
        "fp8_bf16_layers": g("fp8_bf16_layers", FP8_BF16_LAYERS) if graph and fp8 else None,
        "fp8_accum": g("fp8_accum", "fast") if kind in TORCH_KINDS else None,
        "nvfp4_amax": path_digest(amax) if kind == "graph" and nvfp4 else None,
        "nvfp4_scope": g("nvfp4_scope", "all") if kind == "graph" and nvfp4 and amax else None,
        "exit_heads": path_digest(g("exit_heads") or (Path(md) / "exit_heads" if md is not None else None))
        if kind == "exit" else None,
        "early_exit_default": g("early_exit", "off") if kind == "exit" else None,
        "varloop_passes": vl_passes,
        "varloop_exit_tau": vl_tau,
        "varloop_contrast_omega": vl_omega,
        "varloop_options": vl_opts}


def device_of(backend, device=None):
    """The device type an engine runs on: its backend's resolved device (.dev: --device, else the engine's own choice,
    such as MPSBackend's MPS whatever BASAL_DEVICE says), else --device or default_device()."""
    dev = getattr(backend, "dev", None)
    if dev is not None:
        return torch.device(dev).type
    return torch.device(device or default_device()).type


def long_lane_signature(a, long_tokens):
    """The long lane's part of the inference signature: {mode, gdn, tokens} of --long-lane when the server runs one
    (long_lane_setup gave it --long-tokens), else null."""
    if long_tokens is None:
        return None
    return {"mode": getattr(a, "long_lane", "auto"), "gdn": getattr(a, "long_lane_gdn", "off"), "tokens": long_tokens}


def serving_fields(srv):
    """The fields of decision_rules.SIGNATURE_FIELDS that GET /v1/models had not before 3.0, every one present (null
    when it does not apply), so basal-fit-decisions --url and --decision-rules at start-up read the same inference
    signature from the same entry: the engine version, the model folder's content (model_content_id, read once), the
    quantisation, the calibration files applied (the sha256 of their bytes), how a request is read (SOAM, a dual
    model's reading, --orders auto's thresholds, --reread's settings, --mode fast-exit's default policy, which a
    request without "early_exit" takes: decision_rules.request_conditions), the long lane, think mode and the engine's
    options (engine_signature); and whether it runs --deterministic (the fit's provenance, not the signature)."""
    from . import __version__
    reread = getattr(srv, "reread", None)
    dual = getattr(srv, "dual", False)
    out = {"engine_version": __version__, "model_content": content_of(srv), "model_weights": weights_of(srv),
           "quant": getattr(srv, "quant", None),
           "calibration_sha256": getattr(srv, "cal_sha256", None),
           "prefix_calibration_sha256": getattr(srv, "cal_prefix_sha256", None) if dual else None,
           "soam": getattr(srv, "soam", None), "dual_reading": getattr(srv, "dual_reading", None) if dual else None,
           "orders_auto": {"tau": srv.tau, "band": list(srv.band)} if getattr(srv, "orders", None) == "auto" else None,
           "early_exit_default": getattr(srv, "early_exit_default", None),
           "reread": None if reread is None else {
               "threshold": reread, "combine": srv.reread_combine, "max_tokens": srv.reread_max,
               "image": getattr(srv, "reread_image", None)},
           "long_lane": getattr(srv, "long_lane_signature", None),
           "think": getattr(srv, "think_signature", None),
           "deterministic": bool(getattr(srv, "deterministic", False))}
    out.update(getattr(srv, "engine_fields", None) or {})
    return out


def content_of(srv):
    """The served model folder's model_content_id, read the first time it is asked for (a few MiB per file), then kept;
    None for a server without a model folder (or external_content_id for gguf when a local GGUF is known)."""
    if not hasattr(srv, "_model_content"):
        md = getattr(srv, "md", None)
        kind = getattr(srv, "kind", None)
        mc = model_content_id(md, kind) if md is not None else None
        if mc is None and kind in ("gguf", "edge"):
            from .calibrate import external_content_id
            mc = external_content_id(md, kind, getattr(srv, "gguf", None))
        srv._model_content = mc
    return srv._model_content


def weights_of(srv):
    """The served model folder's model_weights_id, read the first time it is asked for (every model file whole), then
    kept; None for a server without a model folder."""
    if not hasattr(srv, "_model_weights"):
        md = getattr(srv, "md", None)
        srv._model_weights = model_weights_id(md, getattr(srv, "kind", None)) if md is not None else None
    return srv._model_weights


# an absolute, home or ./ path in a text (a Hugging Face repo id, "org/name", is not one: its "/" follows a letter)
LOCAL_PATH = re.compile(r"(?<![\w/~.:])(?:~|\.{1,2}|[A-Za-z]:)?[/\\][^\s,;()]*")


def without_local_paths(text, known=()):
    """A text with each local path in it shortened to its last part: the known paths first (they may hold spaces),
    then any absolute, home or ./ path. GET /v1/models names no folder of the machine; the start-up log still does."""
    last = lambda p: re.split(r"[/\\]", p.rstrip("/\\"))[-1] or p
    for p in sorted({str(k) for k in known if k}, key=len, reverse=True):
        if LOCAL_PATH.match(p):
            text = text.replace(p, last(p))
    return LOCAL_PATH.sub(lambda m: last(m.group(0)), text)


def calibration_warning_of(srv):
    """GET /v1/models "calibration_warning": a calibration fitted on another model (calibration_mismatch), or, in the
    opt-in LlamaGraph and MLX Metal engines (3.0.1), why their file is applied unvalidated (fitted on another engine,
    or on other orders / layout: thresholds dropped), which the start-up log warns of too; else None. The models in
    it are named without their local folders (without_local_paths)."""
    fitted = (getattr(srv, "cal", None) or {}).get("fitted_on")
    fitted_p = (getattr(srv, "cal_prefix", None) or {}).get("fitted_on")
    known = (fitted.get("model") if isinstance(fitted, dict) else None,
             fitted_p.get("model") if isinstance(fitted_p, dict) else None,
             getattr(srv, "md", None))
    mismatch = getattr(srv, "cal_mismatch", None) or getattr(srv, "cal_prefix_mismatch", None)
    if mismatch:
        return without_local_paths(mismatch, known)
    if getattr(srv, "llama_graph", False) or getattr(srv, "mlx_metal", False):
        why = getattr(srv, "cal_unvalidated", None) or getattr(srv, "cal_prefix_unvalidated", None)
        return without_local_paths(why, known) if why else None
    return None


def models_entry(srv, mode):
    """A server's GET /v1/models entry (mode: the mode it names, served_mode), with serving_fields, every field of
    decision_rules.SIGNATURE_FIELDS (null where it does not apply; a field the entry had before keeps its form, such
    as "layout" null for the canonical layout) and its "decision_rules" (rules_block)."""
    dual = bool(getattr(srv, "dual", False))
    dual_reading = getattr(srv, "dual_reading", "auto")
    prefix_primary = dual and dual_reading == "prefix" and isinstance(getattr(srv, "cal_prefix", None), dict)
    any_mismatch = bool(getattr(srv, "cal_mismatch", None) or getattr(srv, "cal_prefix_mismatch", None))
    if prefix_primary:
        cert = None if any_mismatch else certified_table(srv.cal_prefix)
    else:
        cert = None if any_mismatch else certified_table(srv.cal)
    temps = srv.temps if srv.cal else (dict(srv.cal_prefix.get("temperature_per_prim") or {}) if prefix_primary else srv.temps)
    buckets = srv.cal.get("temperature_per_bucket") if srv.cal else (
        srv.cal_prefix.get("temperature_per_bucket") if prefix_primary else None)
    entry = models_payload(srv.name, mode, getattr(srv.backend, "policies", {}), temps, srv.fmt, srv.orders,
                          getattr(srv.backend, "media_kinds", ()), calibration_warning_of(srv),
                          getattr(srv.backend, "preset", None), getattr(srv, "layout", None),
                          getattr(srv, "two_way", None), getattr(srv, "iso", False),
                          certified=cert,
                          context={"limit": srv.context[0] if srv.context else None, "overflow": srv.overflow,
                                   "truncate_head": srv.trunc_head},
                          adapter=srv.adapter.identity if getattr(srv, "adapter", None) else None,
                          buckets=buckets, revision=getattr(srv, "revision", None),
                          model_content=getattr(srv, "model_content", None), model_files=getattr(srv, "model_files", None),
                          serving=serving_fields(srv))["models"][0]
    for k in decision_rules.SIGNATURE_FIELDS:  # (every one, null where it does not apply: adapter, layout, media, ...)
        entry.setdefault(k, None)
    entry["prefix_layout"] = getattr(srv, "prefix_layout", None) if (dual and dual_reading != "two-way") else None
    if dual and isinstance(getattr(srv, "cal_prefix", None), dict):
        entry["prefix_temperature_per_prim"] = dict(srv.cal_prefix.get("temperature_per_prim") or {})
        if srv.cal_prefix.get("temperature_per_bucket"):
            entry["prefix_temperature_per_bucket"] = srv.cal_prefix.get("temperature_per_bucket")
    entry["serving_numerics"] = serving_numerics(srv)
    entry["decision_rules"] = rules_block(getattr(srv, "decision_rules", None))
    return entry


def serving_numerics(srv):
    """GET /v1/models' "serving_numerics" (provenance, not the inference signature): the GPU, --graph-memory-gb and
    the graph shapes the engine resolved (its shapes(), null for an engine without graphs), which the GPU's free memory
    can set; with --mode edge, what the native runtime resolved (its prefill path, the table upload and CUDA pack
    --edge-gpu-mb can select: edge.numerics).
    basal-fit-decisions records them with a fit and warns when an evaluation's differ."""
    backend = getattr(srv, "backend", None)
    shapes = getattr(backend, "shapes", None)
    out = {"gpu": getattr(srv, "gpu_name", None), "graph_memory_gb": getattr(srv, "graph_memory_gb", None),
           "graph_shapes": shapes() if callable(shapes) else None}
    if getattr(srv, "kind", None) == "edge":  # (--mode edge: its prefill path, uploads, CUDA pack)
        from .edge import numerics
        out["edge"] = numerics(getattr(backend, "device_desc", None))
    return out


def load_decision_rules(path):
    """--decision-rules FILE, read before the model (decision_rules.load validates it) -> the rules; SystemExit (the
    server does not start) on a file that cannot be read or is not a valid rules file."""
    try:
        return decision_rules.load(path)
    except decision_rules.DecisionRulesError as e:
        raise SystemExit(f"--decision-rules {path}: {e} ({e.code})") from None
    except OSError as e:
        raise SystemExit(f"--decision-rules {path}: {e}") from None


def check_rules_signature(rules, path, entry):
    """The rules' inference signature against the server's own GET /v1/models entry (decision_rules.
    inference_signature of it, as basal-fit-decisions --url computes it) -> SystemExit when they were fitted on another
    serving: another model, adapter, mode, quantisation, layout, option orders, calibration, engine version, ..."""
    try:
        rules.check_signature(decision_rules.inference_signature(entry))
    except decision_rules.DecisionRulesError as e:  # (its message names the fields and says to fit again)
        raise SystemExit(f"--decision-rules {path}: {e} ({e.code})") from None


def refuse_backend(path, sig):
    """--decision-rules on a server whose weights the inference signature cannot identify (decision_rules.
    check_backend: --mode ollama / llamacpp, whose weights another server holds) -> SystemExit naming why;
    builtin:argmax-v1 needs no file and stays available there."""
    try:
        decision_rules.check_backend(sig)
    except decision_rules.DecisionRulesError as e:
        raise SystemExit(f"--decision-rules {path}: {e} ({e.code})") from None


SERVED_TYPES = QUESTION_TYPES + ("rank",)  # the question types a request may ask (GET /v1/capabilities)


def capabilities_payload(srv, mode, mcp=False, ui=False):
    """GET /v1/capabilities (3.0): what this server takes, from its own settings (no I/O, no paths, keys or host
    names), so a client can shape a request before sending it: the endpoints, question types and options per question,
    the request fields this server and model serve (media kinds and how they may be sent, think modes, early-exit
    levels, evidence, the coverage levels and max_error targets its calibration certifies, trace, errors), the
    limits it refuses requests beyond (the response cache's too, or null without it) and its state cache
    (state_cache_caps)."""
    from . import __version__
    from .decisions import MAX_QUESTIONS
    from .request import MAX_DEPTH
    dual = bool(getattr(srv, "dual", False))
    dual_reading = getattr(srv, "dual_reading", "auto")
    mismatch = getattr(srv, "cal_mismatch", None) or getattr(srv, "cal_prefix_mismatch", None)
    if dual and dual_reading == "prefix" and isinstance(getattr(srv, "cal_prefix", None), dict):
        cal = srv.cal_prefix
    else:
        cal = getattr(srv, "cal", None) or {}
    media = list(getattr(srv.backend, "media_kinds", ()) or ())
    cap = getattr(srv.backend, "max_codes", None)
    ev = getattr(srv, "evidence", None)
    levels = ((cal.get("conformal") or {}).get("levels") or {}) if not mismatch else {}
    context = getattr(srv, "context", None)
    timeout = getattr(srv, "request_timeout", None)
    cache = getattr(srv, "response_cache", None)  # --response-cache-mb (None: off)
    endpoints = ["/v1/systemone", "/v1/basal", "/v1/decisions", "/v1/models", "/v1/capabilities", "/health", "/metrics"]
    endpoints += ["/v1/chat/completions"] if getattr(srv, "chat_classify", False) \
        or getattr(srv, "chat_sidecar", None) is not None else []
    return {
        "version": __version__, "model": srv.name, "mode": mode,
        "endpoints": endpoints + (["/mcp"] if mcp else []) + (["/ui"] if ui else []),
        "question_types": list(SERVED_TYPES),
        "decisions_question_types": ["predicate", "choice", "score"],  # POST /v1/decisions
        "options": {"min": 2, "max": srv.max_options if cap is None else min(srv.max_options, cap)},
        "request": {
            "lang": ["pl", "en"],
            "media": media,  # [] : a request with media or images answers 422
            "detail": ["default", "high"] if media else [],
            "early_exit": sorted(getattr(srv.backend, "policies", None) or {}),
            "think": ["off", "auto", "force"] if getattr(srv, "think", "off") != "off" else [],  # [] : "think" ignored
            "evidence": bool(ev and ev.available),
            "coverage": sorted(float(k) for k in levels),  # conformal levels; another level: every option
            "max_error": [] if mismatch else sorted(float(k) for k in certified_table(cal)),
            "trace": [False, True],  # (3.0: "trace": true, the trace object per question)
            "errors": ["request", "per_question"],  # (3.0: "errors": "per_question")
            "media_upload": ["base64", "multipart"] if media else []},  # (3.0: media as multipart/form-data parts)
        "limits": {
            "max_branches": getattr(srv, "max_branches", MAX_BRANCHES),
            "max_body_bytes": getattr(srv, "max_body", MAX_BODY_BYTES),
            "max_prompt_bytes": getattr(srv, "max_prompt", MAX_PROMPT_MB * 2**20),
            "max_requests": getattr(srv, "max_requests", MAX_REQUESTS),
            "request_timeout_s": timeout,
            "rank_max_candidates": getattr(srv, "rank_max", rank.MAX_CANDIDATES),
            "context_tokens": context[0] if context else None,
            "max_depth": MAX_DEPTH,
            "decisions_max_questions": MAX_QUESTIONS,
            "response_cache": None if cache is None else {"max_bytes": cache.max_bytes, "ttl_s": cache.ttl}},
        "state_cache": state_cache_caps(srv.backend)}


def state_cache_caps(backend):
    """GET /v1/capabilities' "state_cache" (3.0): null without one (--state-cache-gb, or an engine that leaves it off);
    else its budget and its disk tier's (--state-cache-dir; null without it, or while another server holds DIR), so a
    client can tell whether its states outlive the server (basal-navigate search warns when its order shares none)."""
    cache = getattr(backend, "state_cache", None)
    if cache is None or getattr(backend, "state_cache_off", False):
        return None
    disk = getattr(cache, "disk", None)
    return {"budget_bytes": int(cache.budget), "disk": None if disk is None else {"budget_bytes": int(disk.budget)}}


# --adapter: the engines that refuse it, and why
ADAPTER_REFUSED = dict.fromkeys(("gguf", "edge", "ollama", "llamacpp"),
                                "serves weights the engine cannot merge into (a GGUF file / another process); fuse "
                                "them with basal-fuse-adapter and convert with basal-export-gguf")
ADAPTER_REFUSED["exit"] = ("reads exit heads trained on the base model's hidden states, whose thresholds do not hold "
                           "for the adapter's; serve it with --mode fast")
# by quantisation of the CUDA graph engine: served only with a calibration (and NVFP4 activation scales) measured on
# the model itself, which the base model's files are not for the adapter's weights
ADAPTER_REFUSED["nvfp4"] = ADAPTER_REFUSED["int8"] = (
    "serves a model with its own calibration for that mode (and NVFP4 activation scales), measured on the base model's "
    "weights, not the adapter's; fuse it with basal-fuse-adapter and calibrate the fused checkpoint for this mode")


def adapter_refused(name, mode, kind):
    """Why an engine refuses --adapter (basal-serve, basal-bench); kind: a key of ADAPTER_REFUSED."""
    return f"--adapter {name}: {mode} {ADAPTER_REFUSED[kind]}"


def adapter_refused_kind(kind, quant):
    """The ADAPTER_REFUSED key of a mode's engine kind and quantisation, None when it takes --adapter."""
    return kind if kind in ADAPTER_REFUSED else quant if quant in ADAPTER_REFUSED else None


IMAGE_BUDGETS = (70, 140, 280, 560, 1120)  # soft tokens per image Gemma 4's vision tower takes


def reread_refused(threshold, fmt, image=None, media=False):
    """Why --reread / --reread-image cannot be used (None: they can): a probability threshold, the state_twice layout
    of format 2; an image budget of Gemma 4's vision tower, for a server that takes media."""
    if image is not None:
        if threshold is None:
            return "--reread-image needs --reread <threshold> (the answers it reads again)"
        if image not in IMAGE_BUDGETS:
            return f"--reread-image takes an image token budget ({', '.join(map(str, IMAGE_BUDGETS))})"
        if not media:
            return "--reread-image needs --media on (a server that reads images)"
    if threshold is None:
        return None
    if not 0 < threshold <= 1:
        return "--reread takes a probability threshold in (0, 1]"
    if fmt == 1:
        return ("--reread reads the state twice (the state_twice layout of prompt format 2); this model uses prompt "
                "format 1")
    return None


def two_way_refused(kind, a):
    """Why a two-way model (basal.json "two_way") cannot be served with these options, or None. It reads the state
    with each question: nothing is shared between questions (SOAM) or cached before the question (the state and prefix
    caches); the engine's own eager Gemma 4 forward, the CUDA graph engine (fast, fast-nocompile; a Llama model with
    --llama-graph on, engine.graph_two_way_refused) and the MLX pure-Metal forward (--mode mlx --mlx-forward metal)
    read two-way."""
    if a.soam == "on":
        return "--soam on: a two-way model reads the state with each question, so the questions cannot share it"
    if getattr(a, "state_cache_gb", 0) or getattr(a, "prefix_cache", "off") == "on":
        return ("--state-cache-gb and --prefix-cache keep a state read before its question; a two-way model reads it "
                "with the question")
    if kind == "mlx":
        if getattr(a, "mlx_forward", "mlx-lm") != "metal":
            return "a two-way model (basal.json \"two_way\") on --mode mlx needs --mlx-forward metal"
    elif kind not in ("eager", "graph", "edge"):
        return ("a two-way model (basal.json \"two_way\") is served with --mode eager, fast, fast-nocompile, edge or "
                "mlx (--mlx-forward metal) in this version")
    if kind == "graph" and getattr(a, "long_lane", "off") == "on":
        return "--long-lane: not with a two-way model (its long prompts are read one way, like the others)"
    if getattr(a, "eager_forward", None) == "hf":
        return "a two-way model needs the engine's own Gemma 4 forward (--eager-forward basal)"
    if getattr(a, "reread", None) is not None:
        return ("--reread reads the state twice (the state_twice layout); a two-way model reads it once, with each "
                "question, and was not trained on that layout")
    return None


def prefix_refused(kind, a, dual=False, layout=None):
    """Why a prefix-bidirectional model (basal.json "prefix_bidir"; dual: also "two_way") cannot be served with these
    options, or None. Its state prefix is read both ways as a whole: the state cache keeps it whole, a template prefix
    cannot be cached alone; the engine's own eager Gemma 4 forward and the CUDA graph engine read it."""
    if getattr(a, "prefix_cache", "off") == "on":
        return ("--prefix-cache keeps a template prefix read before its state; a prefix-bidirectional model reads them "
                "both ways together (--state-cache-gb keeps the whole prefix)")
    lay = layout if layout is not None else getattr(a, "layout", None)
    if lay in ("qfirst", "state_twice"):
        return (f"--layout {lay}: a prefix-bidirectional model reads a shared state prefix once per request "
                "(canonical or header layout only; qfirst and state_twice are not supported)")
    if kind not in ("eager", "graph"):
        return ("a prefix-bidirectional model (basal.json \"prefix_bidir\") is served with --mode eager, fast or "
                "fast-nocompile in this version")
    if getattr(a, "eager_forward", None) == "hf":
        return "a prefix-bidirectional model needs the engine's own Gemma 4 forward (--eager-forward basal)"
    if getattr(a, "reread", None) is not None:
        return ("--reread reads the state twice (the state_twice layout), which a prefix-bidirectional model was not "
                "trained on")
    if not dual and getattr(a, "media", "off") == "on":
        return ("--media on: a prefix-bidirectional model reads text requests only in this version (a dual model reads "
                "requests with media two-way)")
    return None


def option_isolation_refused(kind, a):
    """Why a model trained with isolated options (basal.json "option_isolation") cannot be served with these options,
    or None. Its prompts are read whole by the engine's own eager Gemma 4 forward (nothing shared or cached before the
    options; text only) in this version."""
    if a.soam == "on":
        return "--soam on: a model with isolated options reads each prompt whole in this version"
    if getattr(a, "state_cache_gb", 0) or getattr(a, "prefix_cache", "off") == "on":
        return "--state-cache-gb and --prefix-cache: not with isolated options in this version"
    if kind != "eager":
        return "a model with isolated options (basal.json \"option_isolation\") is served with --mode eager"
    if getattr(a, "eager_forward", None) == "hf":
        return "a model with isolated options needs the engine's own Gemma 4 forward (--eager-forward basal)"
    if getattr(a, "media", "off") == "on":
        return "--media on: not with isolated options in this version (text prompts only)"
    if getattr(a, "reread", None) is not None:
        return ("--reread reads the state twice (the state_twice layout), which a model with isolated options was not "
                "trained on")
    return None


def refuse_layout_caches(layout, a):
    """--state-cache-gb and --prefix-cache cache the prompt up to the end of the state, which only the canonical layout
    starts with."""
    if getattr(a, "state_cache_gb", 0) or getattr(a, "prefix_cache", "off") == "on":
        raise SystemExit(f"layout {layout}: --state-cache-gb and --prefix-cache need the canonical layout (they cache "
                         "the prompt up to the end of the state, which only that layout starts with)")


def calibration_layout(cal):
    """The prompt layout a calibration file was fitted on: fitted_on.layout (basal-calibrate --layout), else a top-level
    "layout" (the training side's files), else canonical."""
    fitted = cal.get("fitted_on")
    return (fitted.get("layout") if isinstance(fitted, dict) else None) or cal.get("layout") or "canonical"


def _parse_order_value(o):
    if o is None:
        return None
    if isinstance(o, bool) or type(o).__name__ == "bool_":
        raise ValueError(f"invalid option orders: {o!r}")
    if isinstance(o, numbers.Integral):
        iv = int(o)
        if iv < 1:
            raise ValueError(f"invalid option orders: {o!r}")
        return iv
    if isinstance(o, numbers.Real):
        try:
            fv = float(o)
        except OverflowError as e:
            raise ValueError(f"invalid option orders: {o!r}") from e
        if not math.isfinite(fv) or not fv.is_integer() or fv < 1 or o != int(fv):
            raise ValueError(f"invalid option orders: {o!r}")
        return int(fv)
    if isinstance(o, str):
        s = o.strip()
        if s == "auto":
            return s
        if s.startswith("2le"):
            if not re.fullmatch(r"2le[1-9][0-9]*", s) or int(s[3:]) < 2:
                raise ValueError(f"invalid option orders: {o!r}")
            return s
        if not re.fullmatch(r"[0-9]+", s) or int(s) < 1:
            raise ValueError(f"invalid option orders: {o!r}")
        return int(s)
    raise ValueError(f"invalid option orders: {o!r}")


def calibration_orders(cal):
    """The option orders a calibration file was fitted with: fitted_on.orders (basal-calibrate, where fitted_on is an
    object) or a top-level "orders" (the training side's files, where fitted_on is a text); None when the file does
    not say (the published basal-1.5 files)."""
    top = _parse_order_value(cal.get("orders"))
    fitted = cal.get("fitted_on")
    fit_o = _parse_order_value(fitted.get("orders")) if isinstance(fitted, dict) else None
    return fit_o if fit_o is not None else top


def model_identity(name, md):
    """(model, revision) of a served model: the repo id and commit of a Hugging Face cache snapshot, else the name as
    given and no revision."""
    p = Path(md) if md is not None else None
    if p is not None and p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        return p.parent.parent.name[len("models--"):].replace("--", "/"), p.name
    return str(name), None


# the engines that serve weights the model directory does not hold (a --gguf file, an Ollama or llama.cpp server): only
# the model's tokenizer, template and calibration are downloaded for them
WEIGHTS_ELSEWHERE = ("gguf", "edge", "ollama", "llamacpp")
# the files of a model repository that do not make its answers: the card (with its images, checksums and git
# attributes), the shipped calibration (a --calibration file is applied instead) and the prepared start-up kernels
# (prepared/, fetched per GPU)
NOT_MODEL_FILES = ("*.md", "SHA256SUMS*", ".gitattributes", "LICENSE*", "*.png", "*.jpg", "*.jpeg", "*.gif", "*.svg",
                   "*.webp", "CALIBRATION*.json", "prepared/*")
WEIGHTS = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".npz")  # a snapshot without one holds the metadata only
INDEX_FILES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
CHAT_TEMPLATE_DIRS = ("chat_templates", "additional_chat_templates")


def _template_dir_entries(p):
    """Yield (logical_rel_posix, Path) for non-directory entries inside recognized chat template directories,
    following directory symlinks safely without infinite loops."""
    try:
        root_st = p.stat()
        root_ancestors = {(root_st.st_dev, root_st.st_ino)}
    except OSError:
        root_ancestors = set()
    for dirname in CHAT_TEMPLATE_DIRS:
        d = p / dirname
        if not d.is_dir():
            continue
        try:
            st = d.stat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key in root_ancestors:
            continue
        stack = [(d, dirname, root_ancestors | {key})]
        while stack:
            cur, rel_dir, ancestors = stack.pop()
            try:
                children = sorted(cur.iterdir(), key=lambda x: x.name)
            except OSError:
                continue
            dirs = []
            for child in children:
                rel = f"{rel_dir}/{child.name}"
                if _is_hidden_path(rel) or _is_ignored_model_file(rel):
                    continue
                if child.is_dir():
                    try:
                        cst = child.stat()
                    except OSError:
                        continue
                    ckey = (cst.st_dev, cst.st_ino)
                    if ckey not in ancestors:
                        dirs.append((child, rel, ancestors | {ckey}))
                else:
                    yield rel, child
            stack.extend(reversed(dirs))


def _is_ignored_model_file(rel):
    return any(fnmatchcase(rel, x) for x in NOT_MODEL_FILES)


def _is_hidden_path(rel):
    return any(part.startswith(".") for part in Path(rel).parts)


def _is_unreferenced_weight_file(rel):
    return rel.endswith(WEIGHTS) and not _is_hidden_path(rel) and not _is_ignored_model_file(rel)


def _has_symlink_on_path(p, rel):
    cur = p
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            return True
        if not cur.exists():
            return False
    return False


def _indexed_shards(p):
    """Unique (normalized_posix_rel, Path) entries named in weight_map of the active weight index in p.

    Follows Transformers' local loader precedence: canonical single-file model.safetensors wins over both index
    files, then model.safetensors.index.json, then canonical single-file pytorch_model.bin, then
    pytorch_model.bin.index.json."""
    from pathlib import PurePosixPath, PureWindowsPath
    out = {}
    canon_st = p / "model.safetensors"
    if canon_st.is_symlink() and not canon_st.exists():
        raise OSError(f"{canon_st}: broken weight symlink")
    if canon_st.is_file():
        return []
    for idx_name in INDEX_FILES:
        if idx_name == "pytorch_model.bin.index.json":
            canon_bin = p / "pytorch_model.bin"
            if canon_bin.is_symlink() and not canon_bin.exists():
                raise OSError(f"{canon_bin}: broken weight symlink")
            if canon_bin.is_file():
                return []
        idx_path = p / idx_name
        if idx_path.is_symlink() and not idx_path.exists():
            raise OSError(f"{idx_path}: broken weight index symlink")
        if not idx_path.exists():
            continue
        if not idx_path.is_file():
            break
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{idx_path}: invalid weight index ({e})") from e
        wm = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(wm, dict):
            raise ValueError(f"{idx_path}: weight_map must be an object")
        for raw_rel in wm.values():
            if not isinstance(raw_rel, str) or not raw_rel or "\x00" in raw_rel or "\\" in raw_rel \
                    or raw_rel.startswith("/"):
                raise ValueError(f"{idx_path}: indexed shard path {raw_rel!r} must be a relative checkpoint path")
            rel_p = PurePosixPath(raw_rel)
            win_p = PureWindowsPath(raw_rel)
            if rel_p.is_absolute() or Path(raw_rel).is_absolute() or win_p.is_absolute() or win_p.drive \
                    or ".." in rel_p.parts:
                raise ValueError(f"{idx_path}: indexed shard path {raw_rel!r} escapes checkpoint directory")
            norm_parts = [part for part in rel_p.parts if part not in ("", ".")]
            if not norm_parts:
                raise ValueError(f"{idx_path}: indexed shard path {raw_rel!r} is empty")
            rel = "/".join(norm_parts)
            if rel not in out:
                out[rel] = p.joinpath(*norm_parts)
        break
    return sorted(out.items())


def _has_weight_files(md):
    p = Path(md)
    for f in p.rglob("*"):
        if f.is_file() and _is_unreferenced_weight_file(f.relative_to(p).as_posix()):
            return True
    try:
        indexed = _indexed_shards(p)
    except (ValueError, OSError):
        return False
    return any(shard.is_file() for _, shard in indexed)


def model_files(md):
    """{path: (size, blob)} of the files of a Hugging Face cache snapshot that make its answers (all unreferenced
    non-hidden files outside NOT_MODEL_FILES, plus every shard named in the active weight index), from the snapshot's
    links into the cache's blobs/ without reading a file: a blob is named by its content (the LFS sha256, else the git
    blob id), so two snapshots that link the same blobs hold the same files. None when md is not a snapshot, holds no
    weights (a download of the metadata only) or holds a file that is not such a link (a cache without symlinks, an
    edited snapshot), which would have to be read."""
    p = Path(md) if md is not None else None
    if p is None or p.parent.name != "snapshots" or not p.parent.parent.name.startswith("models--") or not p.is_dir():
        return None
    blobs, out = (p.parent.parent / "blobs").resolve(), {}
    for f in p.rglob("*"):
        rel = f.relative_to(p).as_posix()
        if f.is_dir() or _is_hidden_path(rel) or _is_ignored_model_file(rel):
            continue
        # the link itself names the blob (a blob may link on, to a store elsewhere)
        blob = Path(os.path.normpath(f.parent.resolve() / os.readlink(f))) if f.is_symlink() else None
        if blob is None or blob.parent.resolve() != blobs or not f.is_file():
            return None
        out[rel] = (f.stat().st_size, blob.name)
    for rel, f in _template_dir_entries(p):
        if rel in out:
            continue
        blob = Path(os.path.normpath(f.parent.resolve() / os.readlink(f))) if f.is_symlink() else None
        if blob is None or blob.parent.resolve() != blobs or not f.is_file():
            return None
        out[rel] = (f.stat().st_size, blob.name)
    try:
        indexed = _indexed_shards(p)
    except (ValueError, OSError):
        return None
    has_rglob_weights = any(r.endswith(WEIGHTS) for r in out)
    has_indexed_shards = False
    if indexed:
        has_any_shard = (
            has_rglob_weights
            or any(f.exists() or _has_symlink_on_path(p, rel) for rel, f in indexed)
        )
        if not has_any_shard:
            return None
        for rel, f in indexed:
            if rel in out:
                has_indexed_shards = True
                continue
            blob = Path(os.path.normpath(f.parent.resolve() / os.readlink(f))) if f.is_symlink() else None
            if blob is None or blob.parent.resolve() != blobs or not f.is_file():
                return None
            out[rel] = (f.stat().st_size, blob.name)
            has_indexed_shards = True
    return out if (has_rglob_weights or has_indexed_shards) else None


def files_digest(files):
    """16 hex digits of the sha256 of a model_files list, sorted: basal-calibrate's fitted_on.model_files."""
    return hashlib.sha256("".join(f"{k}\t{s}\t{b}\n" for k, (s, b) in sorted(files.items())).encode()).hexdigest()[:16]


def model_content(md):
    """Paths, sizes and full content digests of the model files used for inference."""
    from .file_identity import verified_file
    p = Path(md) if md is not None else None
    if p is None or not p.is_dir():
        return None
    out = {}
    for f in sorted(p.rglob("*")):
        rel = f.relative_to(p).as_posix()
        if not f.is_file() or _is_hidden_path(rel) or _is_ignored_model_file(rel):
            continue
        out[rel] = verified_file(f)
    for rel, f in _template_dir_entries(p):
        if rel not in out and f.is_file():
            out[rel] = verified_file(f)
    has_rglob_weights = any(r.endswith(WEIGHTS) for r in out)
    indexed = _indexed_shards(p)
    has_indexed_shards = False
    if indexed:
        has_any_shard = (
            has_rglob_weights
            or any(shard.exists() or _has_symlink_on_path(p, rel) for rel, shard in indexed)
        )
        if not has_any_shard:
            return None
        for rel, shard in indexed:
            if not shard.is_file():
                raise FileNotFoundError(f"{p}: indexed shard {rel!r} is missing or not a file")
            if rel not in out:
                out[rel] = verified_file(shard)
            has_indexed_shards = True
    return out if (has_rglob_weights or has_indexed_shards) else None


def path_digest(path):
    """Fingerprint the complete GGUF, calibration sidecar or exit-head directory."""
    from .file_identity import verified_file
    p = Path(path) if path else None
    if p is None or not p.exists():
        return None
    if p.is_file():
        return files_digest({"": verified_file(p)})
    return files_digest({f.relative_to(p).as_posix(): verified_file(f) for f in sorted(p.rglob("*")) if f.is_file()})


def model_content_id(md, kind=None):
    """fitted_on.model_content of a model folder (16 hex digits over model_content), None when it has none or the
    engine serves weights the folder does not hold (WEIGHTS_ELSEWHERE)."""
    files = model_content(md) if kind not in WEIGHTS_ELSEWHERE else None
    return None if files is None else files_digest(files)


def model_weights(md):
    """Verified model weights and configuration; shared with model_content."""
    return model_content(md)


def model_weights_id(md, kind=None):
    """fitted_on.model_weights of a model folder and GET /v1/models' model_weights (16 hex digits over model_weights),
    None when the directory has no weights or the engine loads weights elsewhere."""
    files = model_weights(md) if kind not in WEIGHTS_ELSEWHERE else None
    return None if files is None else files_digest(files)


def model_files_id(md, kind=None):
    """fitted_on.model_files of a served model (files_digest), None when model_files has none or the engine serves
    weights the model directory does not hold (WEIGHTS_ELSEWHERE)."""
    files = model_files(md) if kind not in WEIGHTS_ELSEWHERE else None
    return None if files is None else files_digest(files)


def revision_mismatch(fitted, md, model, rev, kind=None, files=None):
    """Why a file fitted on another revision of the served model does not hold for the served revision rev; None when
    the two hold the same model files (model_files), as after a commit that changes only the card. basal-calibrate
    records them as fitted_on.model_files. For a file without them (basal-calibrate 2.6.0 and older) the cache's
    snapshot of the fitted revision is compared when it holds the same files as the served one; otherwise, as before,
    the file does not hold, and the reason says how to keep it. The Hub is not asked: the decision rests on the file and
    the cache alone, not on the network. files: the served model_files digest, when md is no snapshot to read (the
    head of a --save-rows file)."""
    fr = str(fitted["revision"])
    said = f"it was fitted on revision {fr[:12]} of {model}"
    hint = f"serve --revision {fr}, or refit with basal-calibrate"
    if kind in WEIGHTS_ELSEWHERE:
        return f"{said}, the served revision is {rev[:12]} ({hint})"
    served, same = model_files(md), None
    digest = files_digest(served) if served is not None else files
    if digest is not None and fitted.get("model_files"):
        same = fitted["model_files"] == digest
    elif served is not None and re.fullmatch(r"[0-9a-f]{40,64}", fr):
        old = model_files(Path(md).parent / fr)
        same = None if old is None or old.keys() != served.keys() else old == served
    if same is None:
        return (f"{said}, the served revision is {rev[:12]}, and the cache cannot tell whether they hold the same "
                f"model files ({hint}" + ("" if fitted.get("model_files") else ", which records them") + ")")
    return None if same else \
        f"{said}, the served revision {rev[:12]} has other model files (weights, tokenizer or configuration)"


def calibration_mismatch(cal, name, md, adapter=None, kind=None, content=None, had_thresholds=False):
    """Why a file written by basal-calibrate for another model, or for a revision of this one with other model files
    (revision_mismatch; kind: the served engine), or with another --adapter (or none), does not belong to the served
    model; None when it does or the file does not say (files that ship with a model)."""
    fitted = cal.get("fitted_on") or {}
    if (md is not None and kind not in WEIGHTS_ELSEWHERE
            and (had_thresholds or any(cal.get(k) for k in UNVALIDATED_OUT))
            and not (isinstance(fitted, dict) and fitted.get("model") and fitted.get("model_content"))
            and model_files(md) is None and _has_weight_files(md)):
        return "the local checkpoint has no verified calibration content binding; refit on these weights"
    fitted = cal.get("fitted_on")
    if not isinstance(fitted, dict) or not fitted.get("model"):
        return None
    model, rev = model_identity(name, md)
    return identity_mismatch(cal, model, rev, adapter.identity if adapter else None, md, kind, content=content)


def identity_mismatch(cal, model, rev, adapter=None, md=None, kind=None, files=None, content=None, weights=None):
    """calibration_mismatch on an identity already resolved: model (repo id or path), its revision (None: unknown),
    the adapter's identity (None: no adapter) and, for another revision (revision_mismatch), the served snapshot md and
    engine kind, or the served model_files digest `files` when there is no snapshot to read (a --save-rows file).
    A side without a revision (a local folder): the files decide when the file records them (fitted_on.model_content,
    against `content` or model_content_id(md), and fitted_on.model_weights, against `weights` or model_weights_id(md):
    each that the file records must match), whatever the folders are called, so two copies of the same weights match
    and another checkpoint in a folder of the same name does not, nor one that differs in a single tensor (both read
    every file whole; before 3.0 model_content read samples of each file, which cannot be compared, and such a file is
    told to be refitted); a file without them is matched by the name."""
    fitted = cal.get("fitted_on")
    if not isinstance(fitted, dict) or not fitted.get("model"):
        return None
    # both Hugging Face snapshots (a revision on each side): the whole repo id, so OrgA/x is not OrgB/x; otherwise the
    # model files' content when the file records it, else the last part of the path, so a local copy matches its repo
    # id
    full = bool(fitted.get("revision") and rev)
    served = served_weights = None
    if (not full or content is not None) and fitted.get("model_content"):
        served = content if content is not None else model_content_id(md, kind) if md is not None else None
    if not full and fitted.get("model_weights"):
        served_weights = weights if weights is not None else model_weights_id(md, kind) if md is not None else None
    key = lambda s: (str(s) if full else Path(str(s)).name).lower()
    if served is not None or served_weights is not None:
        if served is not None and fitted["model_content"] != served:
            old = re.match(r"basal-calibrate (\d+)\.", str(fitted.get("tool") or ""))
            if old and int(old.group(1)) < 3:  # (model_content then read the first, middle and last MiB of a file)
                return (f"it was fitted on {fitted['model']} by {fitted['tool']}, whose older model_content digest "
                        f"read samples of each file; this version reads every file whole, so it cannot tell whether "
                        f"the served model {model} holds the same files: refit with basal-calibrate")
            return (f"it was fitted on {fitted['model']}, and the served model {model} holds other model files "
                    "(weights, tokenizer or configuration)")
        if served_weights is not None and fitted["model_weights"] != served_weights:
            return (f"it was fitted on {fitted['model']}, and the served model {model} holds other weights "
                    "(model_weights: a tensor differs)")
    elif key(fitted["model"]) != key(model):
        return f"it was fitted on {fitted['model']}, the served model is {model}"
    if fitted.get("revision") and rev and fitted["revision"] != rev:
        why = revision_mismatch(fitted, md, model, rev, kind, files)
        if why:
            return why
    fa = fitted.get("adapter")
    if fa != adapter:
        return f"it was fitted with adapter {fa or 'none'}, the served adapter is {adapter or 'none'}"
    return None


def matched_by_name(cal):
    """A note when a file of your own (--calibration) was fitted on a local folder and records none of its files (a
    basal-calibrate before 2.8), so it is matched to the served model by the folder's last name only (another
    checkpoint in a folder of that name would match too); None otherwise."""
    fitted = cal.get("fitted_on")
    if not isinstance(fitted, dict) or not fitted.get("model") or fitted.get("revision") or fitted.get("model_content") \
            or fitted.get("model_weights"):
        return None
    return (f"it was fitted on the folder {fitted['model']} and records none of its model files, so it is matched by "
            "the folder's name alone: refit it with basal-calibrate to tie it to these weights")


def foreign_calibration(cal, name, md, kind=None, content=None, had_thresholds=False):
    """Why a calibration file shipped in the model's own folder was fitted on another model, None when it was not or
    the file does not say: one basal-calibrate wrote for another model or for a revision with other model files
    (calibration_mismatch; kind: the served engine), or one basal-interpolate copied from its source checkpoints
    (basal.json "interpolation") that no basal-calibrate run on this model has replaced (its fitted_on names no
    model)."""
    why = calibration_mismatch(cal, name, md, kind=kind, content=content, had_thresholds=had_thresholds)
    if why:
        return why
    p = Path(md) / "basal.json"
    try:
        interp = json.loads(p.read_text(encoding="utf-8")).get("interpolation") if p.exists() else None
    except (OSError, ValueError, AttributeError):
        return None
    fitted = cal.get("fitted_on")
    if isinstance(interp, dict) and not (isinstance(fitted, dict) and fitted.get("model")):
        return (f"basal-interpolate copied it from a source checkpoint of this merge (old {interp.get('old')}, new "
                f"{interp.get('new')}, alpha {interp.get('alpha')}): it was fitted on that checkpoint's answers")
    return None


# the parts of a file fitted on other option orders, another layout or another model that do not hold for the served
# ones
UNVALIDATED_OUT = ("thresholds", "multi", "conformal")
ENGINE_FILES = ("fp8", "nvfp4", "int8", "int8_w8a16", "llamagraph", "vllm", "sglang", "mlx", "gguf", "edge", "ollama",
                "llamacpp", "tpu")


def engine_family(engine):
    """The calibration file an engine name (calibration_name, or a file's "engine" field) stands for: its
    CALIBRATION.<engine>.json engine (a vLLM preset: vllm; llamagraph.<quant> and mlx.metal[.q8]: kept distinct),
    "bf16" for the engines of CALIBRATION.json, None when unknown."""
    if not engine or engine == "unknown":
        return None
    s = str(engine)
    head = s.split(".")[0]
    if head == "llamagraph" and "." in s:
        return s
    if s == "mlx.metal" or s.startswith("mlx.metal."):
        return s
    return head if head in ENGINE_FILES else "bf16"


def _is_external_calibration(cal_data, cal_path=None):
    """True when a calibration file was fitted for an external-weights engine (gguf, llamacpp, ollama)."""
    if isinstance(cal_data, dict):
        if engine_family(cal_data.get("engine")) in WEIGHTS_ELSEWHERE:
            return True
        fitted = cal_data.get("fitted_on")
        if isinstance(fitted, dict) and isinstance(fitted.get("engine"), str) and fitted["engine"].strip():
            fe = fitted["engine"].split()[0]
            if engine_family(fe) in WEIGHTS_ELSEWHERE:
                return True
    if cal_path is not None:
        name = Path(cal_path).name
        if any(name.startswith(f"CALIBRATION.{e}.") for e in WEIGHTS_ELSEWHERE):
            return True
    return False


def _is_non_external_calibration(cal_data):
    """True when a calibration file explicitly declares a non-external engine (e.g. bf16, fast, mlx)."""
    if not isinstance(cal_data, dict):
        return False
    ef = engine_family(cal_data.get("engine"))
    if ef is not None:
        return ef not in WEIGHTS_ELSEWHERE
    fitted = cal_data.get("fitted_on")
    if isinstance(fitted, dict) and isinstance(fitted.get("engine"), str) and fitted["engine"].strip():
        fef = engine_family(fitted["engine"].split()[0])
        if fef is not None:
            return fef not in WEIGHTS_ELSEWHERE
    return False


def engine_mismatch(cal, kind, quant, preset=None, llama_graph=False, mlx_metal=False):
    """Why a calibration file whose "engine" field (basal-calibrate writes it) names another engine than the served
    one holds no thresholds here, None when it names this engine or none (a file without it is served as before): its
    thresholds were certified on that engine's probabilities (basal-calibrate --keep-shipped's rule, check_keep_engine)."""
    have = engine_family(cal.get("engine")) if isinstance(cal, dict) else None
    want = engine_family(calibration_name(kind, quant, preset, llama_graph, mlx_metal) or "fast")
    if have is None or have == want:
        return None
    return (f"it was fitted on the {cal['engine']} engine ({have}), served on the {want} one, whose probabilities "
            "differ")


VARLOOP_CAL_FIELDS = ("varloop_passes", "varloop_exit_tau", "varloop_contrast_omega", "varloop_options")


def _server_varloop_point(backend, engine_fields=None):
    """Resolved VarLoop operating point of the served model, or None for a non-VarLoop model."""
    fn = getattr(backend, "varloop_resolved", None)
    if callable(fn):
        res = fn()
        return {k: res.get(k) for k in VARLOOP_CAL_FIELDS} if isinstance(res, dict) else None
    if isinstance(engine_fields, dict) and engine_fields.get("varloop_passes") is not None:
        return {k: engine_fields.get(k) for k in VARLOOP_CAL_FIELDS}
    return None


def _vl_norm_val(val):
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, numbers.Integral):
        return int(val)
    if isinstance(val, numbers.Real):
        fv = float(val)
        return int(fv) if math.isfinite(fv) and fv.is_integer() else fv
    if isinstance(val, dict):
        return {k: _vl_norm_val(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_vl_norm_val(v) for v in val]
    return val


_VL_OUTER17 = frozenset({1, 2, 3, 4, 6, 7, 8, 9, 10, 37, 38, 39, 40, 42, 43, 44, 45})
_VL_SLIDING37 = frozenset({
    1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
    24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 37, 38, 39, 40, 42, 43, 44, 45,
})


def _vl_norm_u1_layers(val, embed=False):
    empty = "none" if embed else None
    if val is None:
        return empty
    if not isinstance(val, str):
        return val
    s = val.strip()
    low = s.lower()
    if low in ("outer17", "sliding37"):
        return low
    if not s or low in ("off", "false", "none"):
        return empty
    parts = [p.strip() for p in s.split(",")]
    if all(p == "" for p in parts):
        return empty
    try:
        ints = {int(p) for p in parts if p}
    except ValueError:
        return s
    if not ints:
        return empty
    if ints == _VL_OUTER17:
        return "outer17"
    if ints == _VL_SLIDING37:
        return "sliding37"
    return ",".join(str(x) for x in sorted(ints))


def _vl_norm(key, val):
    if val is None or isinstance(val, bool):
        return val
    if key == "varloop_passes":
        if isinstance(val, numbers.Integral):
            return int(val)
        if isinstance(val, numbers.Real):
            fv = float(val)
            return int(fv) if math.isfinite(fv) and fv.is_integer() else fv
        return val
    if key == "varloop_exit_tau" and isinstance(val, numbers.Real):
        return float(val)
    if key == "varloop_contrast_omega" and isinstance(val, numbers.Real):
        fv = float(val)
        return None if fv == 0.0 else fv
    if key == "varloop_options":
        if isinstance(val, dict) and not val:
            return None
        norm = _vl_norm_val(val)
        if isinstance(norm, dict) and "u1_a16_layers" in norm:
            norm["u1_a16_layers"] = _vl_norm_u1_layers(norm["u1_a16_layers"], bool(norm.get("u1_a16_embed")))
        return norm
    return val


def varloop_mismatch(cal, served_vl, require_recorded=False):
    """Why a calibration file's recorded VarLoop operating point does not match the served VarLoop operating point
    `served_vl`, or None when compatible. When `require_recorded` is True (--strict-calibration on a VarLoop model), a
    non-empty calibration file that records no VarLoop operating point is also refused. When `fitted_on` records
    VarLoop fields but intentionally omits `varloop_options`, `varloop_options` is left unconstrained (an explicit
    `varloop_options`, including null or {}, is still compared strictly)."""
    if not isinstance(cal, dict) or not cal:
        return None
    fitted = cal.get("fitted_on")
    has_vl = isinstance(fitted, dict) and any(k in fitted for k in VARLOOP_CAL_FIELDS)
    if served_vl is None:
        if has_vl and fitted.get("varloop_passes") is not None:
            return "it was fitted on a VarLoop model, served on a non-VarLoop model"
        return None
    if not has_vl:
        if require_recorded:
            return "it records no VarLoop operating point (varloop_passes); refit with basal-calibrate"
        return None
    diffs = []
    for k in VARLOOP_CAL_FIELDS:
        if k == "varloop_options" and k not in fitted:
            continue
        fv, sv = _vl_norm(k, fitted.get(k)), _vl_norm(k, served_vl.get(k))
        if json.dumps(fv, sort_keys=True) != json.dumps(sv, sort_keys=True):
            diffs.append(f"{k} (fitted {fv!r}, served {sv!r})")
    if diffs:
        return "it was fitted on another VarLoop operating point: " + "; ".join(diffs)
    return None


def unvalidated_reason(data, name, orders, layout="canonical"):
    """Why the thresholds of calibration `data` (file `name`) do not hold for the served option orders and layout, None
    when they do (or the file does not say): the rule of load_calibration, shared with basal-calibrate --from-rows."""
    if not data:
        return None
    if calibration_layout(data) != (layout or "canonical"):  # another layout's thresholds do not hold here (2.4.1)
        return f"{name} was fitted on the {calibration_layout(data)} layout, served with --layout {layout or 'canonical'}"
    try:
        fitted = calibration_orders(data)
    except (TypeError, ValueError, OverflowError):
        return f"{name} has invalid option orders"
    if fitted is not None and orders is not None and fitted != orders:
        return f"{name} was fitted on {fitted} option order(s), served with {orders}"
    return None


def validate_baseline(data, name, orders, layout="canonical", identity=None):
    """Why the thresholds of calibration `data` (file `name`) do not hold for the decisions at hand, None when they do:
    other option orders or another layout (unvalidated_reason), and, with `identity` = (model, revision, adapter
    identity[, md, kind, model files]), a file fitted on another model, on a revision with other model files or with
    another adapter (identity_mismatch). basal-serve's rule (load_calibration and Server for an own file), shared with
    basal-calibrate for the file it compares with."""
    why = unvalidated_reason(data, name, orders, layout)
    if why is None and identity is not None and identity[0] and data:
        mismatch = identity_mismatch(data, *identity)
        why = f"{name}: {mismatch}" if mismatch else None
    return why


def read_calibration(path):
    """A calibration file -> its JSON object. A file that is no JSON, no JSON object, or whose option orders are no
    number of orders is refused with SystemExit naming it, before anything reads it (each stopped basal-serve with a
    traceback)."""
    try:
        data = json.loads(read_text(path))
    except (ValueError, UnicodeError) as e:  # (a JSONDecodeError or a UnicodeDecodeError)
        raise SystemExit(f"{path} is no valid JSON ({e}): fix or replace the calibration file") from None
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: a calibration file is a JSON object, got {type(data).__name__}")
    try:
        calibration_orders(data)
    except (TypeError, ValueError, OverflowError):
        raise SystemExit(f"{path}: its option orders (fitted_on.orders or orders) are no number of orders, \"auto\" "
                         "or \"2le...\": fix the file, or refit it with basal-calibrate") from None
    data.pop("task_thresholds", None)
    data.pop("task_gates", None)
    return data


def load_calibration(md, kind, path, quant, orders, off=False, preset=None, layout="canonical", adapter=None,
                     llama_graph=False, mlx_metal=False, gguf=None):
    """The calibration basal-serve applies -> (calibration dict, its file, None or why it is unvalidated). A file
    fitted on other option orders than the served ones gives wrong temperatures and thresholds: the file for the
    served orders, CALIBRATION[.<engine>].o<orders>.json, is used when the model ships one; otherwise the file is kept
    for its temperatures without its thresholds, fitted fallback thresholds and conformal levels
    (max_error defers, answer sets hold every option), and the answers are marked
    unvalidated. An explicit --calibration file is not replaced. adapter (--adapter): the adapter directory's own files
    come first; the model's file is the base model's, kept the same way as a file of other orders. An explicit
    --calibration file is applied as it is under an adapter too (it may be fitted with one); calibration_mismatch checks
    its fitted_on.adapter."""
    layout = layout or "canonical"
    cal = calibration_file(md, kind, path, quant, preset, layout, adapter.path if adapter else None, llama_graph,
                           mlx_metal, gguf=gguf)
    data = {} if off or not cal.exists() else read_calibration(cal)
    if data and adapter and not path and cal.parent != adapter.path:
        why = f"{cal.name} belongs to the base model, served with --adapter {adapter.name}"
        return {k: v for k, v in data.items() if k not in UNVALIDATED_OUT}, cal, why
    if data and (llama_graph or mlx_metal) and not path:
        want = calibration_name(kind, quant, llama_graph=llama_graph, mlx_metal=mlx_metal)
        if want and not cal.name.startswith(f"CALIBRATION.{want}."):
            why = f"{cal.name} was fitted on another engine (not {want}); fit CALIBRATION.{want}.json with basal-calibrate"
            return {k: v for k, v in data.items() if k not in UNVALIDATED_OUT}, cal, why
    fitted = calibration_orders(data)
    alt = cal.with_name(f"{cal.stem}.o{orders}{cal.suffix}")
    if calibration_layout(data) == layout and fitted is not None and fitted != orders and not path and alt.exists():
        return load_calibration(md, kind, alt, quant, orders, off, preset, layout, adapter, llama_graph, mlx_metal,
                                gguf=gguf)
    why = validate_baseline(data, cal.name, orders, layout)
    if why is None:
        return data, cal, None
    return {k: v for k, v in data.items() if k not in UNVALIDATED_OUT}, cal, why


def _gguf_stem(gguf):
    """Filename stem of a --gguf path (for CALIBRATION.<engine>.<stem>.json), or None."""
    if not gguf:
        return None
    return Path(gguf).stem or None


def gguf_calibration_note(kind, a, cal, data):
    """--mode gguf / edge with the calibration of the bf16 model (no CALIBRATION.<kind>[.<stem>].json next to the
    model, no --calibration): the start-up line that says so, else None. Its thresholds were certified on bf16 readouts."""
    if kind not in ("gguf", "edge") or a.calibration or a.no_calibration or not data \
            or cal.name.startswith(f"CALIBRATION.{kind}."):
        return None
    stem = _gguf_stem(getattr(a, "gguf", None))
    want = f"CALIBRATION.{kind}.{stem}.json or CALIBRATION.{kind}.json" if stem else f"CALIBRATION.{kind}.json"
    return (f"--mode {kind}: no {want} next to the model, so {cal.name} (fitted on bf16 readouts) applies; "
            f"fit a {kind} one with basal-calibrate for exact thresholds")


def prefix_calibration(md, kind, quant, orders, preset, layout, adapter, llama_graph=False, mlx_metal=False,
                       gguf=None):
    """A dual model's calibration of its prefix reading (requests of several questions): the model's file for that
    layout (CALIBRATION[.<engine>][.<stem>].<layout>.json; the adapter's own first) when it ships one, by
    load_calibration's rules (the served orders' file; the base model's under --adapter for its temperatures only) ->
    (calibration, file, None or why it is unvalidated); (None, None, None) when it ships none (the main file serves
    both readings)."""
    f = calibration_file(md, kind, None, quant, preset, layout, adapter.path if adapter else None, llama_graph,
                         mlx_metal, gguf=gguf)
    if f".{layout}." not in f.name or not f.exists():
        return None, None, None
    return load_calibration(md, kind, None, quant, orders, False, preset, layout, adapter, llama_graph, mlx_metal,
                            gguf=gguf)


def calibration_file(md, kind, path=None, quant=None, preset=None, layout="canonical", adapter_dir=None,
                     llama_graph=False, mlx_metal=False, gguf=None):
    """The calibration file basal-serve loads: `path` (--calibration), else for gguf / edge with --gguf a per-file
    CALIBRATION.<engine>.<gguf-stem>.json (beside --gguf or in the model directory), else CALIBRATION.<engine>.json
    when the model ships one for the engine (calibration_name; a --vllm-preset without a file of its own:
    CALIBRATION.vllm.json), else CALIBRATION.json. Another --layout than canonical:
    CALIBRATION[.<engine>][.<gguf-stem>].<layout>.json first (2.4.1; without one the canonical file is loaded and its
    thresholds are not applied, load_calibration). adapter_dir (--adapter): any of these files in the adapter directory
    (fitted with the adapter) before the model's."""
    if path:
        return Path(path)
    md = Path(md)
    layout = layout or "canonical"
    # 1.5: each engine has its own calibration file when shipped (fp8 too); 2.2.1: each vLLM preset; 3.0.1/3.0.2: llamagraph / mlx.metal
    engines = dict.fromkeys((calibration_name(kind, quant, preset, llama_graph, mlx_metal), calibration_name(kind, quant)))
    gguf_stem = _gguf_stem(gguf) if kind in ("gguf", "edge") else None
    gguf_dirs = tuple(dict.fromkeys((Path(gguf).parent, md))) if gguf_stem else ()
    for d in ([Path(adapter_dir)] if adapter_dir else []) + [md]:
        for sfx in ([f".{layout}"] if layout != "canonical" else []) + [""]:
            if d == md and gguf_stem:
                for eng in engines:
                    if not eng:
                        continue
                    for gd in gguf_dirs:
                        if (gd / f"CALIBRATION.{eng}.{gguf_stem}{sfx}.json").exists():
                            return gd / f"CALIBRATION.{eng}.{gguf_stem}{sfx}.json"
            for eng in engines:
                if eng and (d / f"CALIBRATION.{eng}{sfx}.json").exists():
                    return d / f"CALIBRATION.{eng}{sfx}.json"
            if (sfx or d != md) and (d / f"CALIBRATION{sfx}.json").exists():
                return d / f"CALIBRATION{sfx}.json"
    return md / "CALIBRATION.json"


def model_context(md):
    """The model's context in tokens (max_position_embeddings in its config.json), None when unknown."""
    try:
        cfg = json.loads((Path(md) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    n = cfg.get("max_position_embeddings") or (cfg.get("text_config") or {}).get("max_position_embeddings")
    return int(n) if n else None


def context_limit(md, backend):
    """(longest prompt in tokens, what sets it): the model's context, or the engine's own limit when that is lower
    (vLLM / SGLang --max-len, Ollama num_ctx, llama-server's context per slot); None when neither is known."""
    limits = [(n, why) for n, why in ((model_context(md), "the model's context"),
                                      (getattr(backend, "context", None), getattr(backend, "context_reason", None)))
              if n]
    return min(limits, key=lambda x: x[0]) if limits else None


def temper(p, T):
    """The calibrated temperature of a question type on a probability vector (a float32 tensor), as served."""
    if T == 1.0:
        return p
    lp = torch.log(p.clamp_min(1e-12))
    t_val = float(T)
    scaled = lp / t_val
    if torch.isfinite(scaled).all():
        return torch.softmax(scaled, -1)
    shifted = lp - lp.max(dim=-1, keepdim=True).values
    if t_val > 0 and torch.tensor(t_val, dtype=p.dtype).item() > 0:
        out = torch.softmax(shifted / t_val, -1)
        if torch.isfinite(out).all():
            return out
    top = (lp == lp.max(dim=-1, keepdim=True).values).to(p.dtype)
    return top / top.sum(dim=-1, keepdim=True)


def serve_options(a):
    """Every check of basal-serve's options (parser) that needs no model, in one function that reads only `a` (and
    whether the --calibration file exists): SystemExit with the reason, as at start-up, before anything is read or
    downloaded; testable without weights or a GPU. Resolves --lean / --tree into `a`. -> (engine kind, quantisation,
    compiled) of --mode. Server.__init__ runs it first; the checks that read the model (its config, basal.json,
    calibration) or the adapter follow there."""
    from .auth import normalize_cors_origins
    try:
        normalize_cors_origins(getattr(a, "cors_origins", ""))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if getattr(a, "think_url", None):
        from .urlutil import normalize_base_url
        try:
            normalize_base_url(a.think_url)
        except ValueError as e:
            raise SystemExit(f"--think-url {e}") from None
    validate_quant(a.mode, a.quant)
    kind, quant, comp = MODES[a.mode]
    if getattr(a, "compile_scope", "model") == "layer" and (kind != "graph" or not comp):
        raise SystemExit(f"--compile-scope layer: the CUDA graph engine's compiled modes (--mode fast), not "
                         f"--mode {a.mode}")
    band = getattr(a, "auto_band", None)
    if band is not None and band[0] > band[1]:
        raise SystemExit(f"--auto-band {band[0]:g} {band[1]:g}: give the lower bound first (--auto-band "
                         f"{band[1]:g} {band[0]:g}); no probability is inside this band")
    if kind in ("gguf", "edge") and not a.gguf:
        raise SystemExit(f"--mode {kind} needs --gguf <file.gguf> (--model gives tokenizer and calibration)")
    if a.calibration and not a.no_calibration and not Path(a.calibration).exists():
        raise SystemExit(f"--calibration {a.calibration}: no such file")  # a typo must not serve uncalibrated
    if getattr(a, "response_cache_ttl", None) is not None and not getattr(a, "response_cache_mb", None):
        raise SystemExit("--response-cache-ttl needs --response-cache-mb")
    if getattr(a, "log_requests", False) and not getattr(a, "log_decisions", None):
        raise SystemExit("--log-requests needs --log-decisions (the log the requests are stored in)")
    if getattr(a, "review_secret", None) is not None and not getattr(a, "review_sample", None):
        raise SystemExit("--review-secret needs --review-sample")
    if getattr(a, "review_sample", None) and getattr(a, "response_cache_mb", None):
        raise SystemExit("--review-sample marks a request's answers by its id, and --response-cache-mb would answer the "
                         "same body with the marks of an earlier request: give one of them")
    if getattr(a, "review_secret", None) is not None:
        decision_log.secret(a.review_secret)  # (a missing or short file: refused before the model loads)
    why = lanes_refused(a, kind)  # before any model is read
    if why:
        raise SystemExit(why)
    if getattr(a, "state_cache_bits", 16) != 16 and (kind != "graph" or not (
            getattr(a, "state_cache_gb", 0) or getattr(a, "prefix_cache", "off") == "on")):
        raise SystemExit("--state-cache-bits 8 needs --state-cache-gb or --prefix-cache on in the CUDA graph "
                         "engine (fast, fast-nocompile, fp8, int8, nvfp4)")
    if getattr(a, "state_cache_dir", None) and not state_disk_supported():
        raise SystemExit("--state-cache-dir needs a POSIX system (Linux, macOS); on Windows run without it")
    if getattr(a, "state_cache_dir", None) and (kind != "graph" or not getattr(a, "state_cache_gb", 0)):
        raise SystemExit("--state-cache-dir needs --state-cache-gb in the CUDA graph engine (fast, fast-nocompile, "
                         "fp8, int8, nvfp4)")
    disk_gb = getattr(a, "state_cache_disk_gb", 20.0)
    if not 0 < disk_gb < math.inf:  # (inf too: the most GB to keep is a number)
        raise SystemExit(f"--state-cache-disk-gb must be more than 0 and finite, got {disk_gb:g}: give the most GB of "
                         "state files to keep")
    if getattr(a, "state_cache_dir", None):  # DIR's own checks (its mode, a symlink, the directories above it)
        from .state_disk import preflight
        try:
            preflight(a.state_cache_dir)
        except (ValueError, OSError) as e:
            raise SystemExit(str(e) if isinstance(e, ValueError) else
                             f"--state-cache-dir: {a.state_cache_dir}: {e}") from None
    if getattr(a, "state_cache_match", "prefix") == "whole":
        if kind != "graph" or not getattr(a, "state_cache_gb", 0) or getattr(a, "state_cache_bits", 16) != 16:
            raise SystemExit("--state-cache-match whole requires the native graph engine with an uncompressed state cache")
        if not getattr(a, "no_calibration", False):
            raise SystemExit("--state-cache-match whole requires --no-calibration on this maintenance line")
    if getattr(a, "state_cache_lock", "off") == "on" and (kind != "graph" or not getattr(a, "state_cache_gb", 0)):
        raise SystemExit("--state-cache-lock on needs --state-cache-gb in the CUDA graph engine (fast, "
                         "fast-nocompile, fp8, int8, nvfp4)")
    if getattr(a, "state_cache_gb", 0) and (a.deterministic or kind not in ("graph", "exit", "mlx")):
        raise SystemExit("--state-cache-gb needs the CUDA graph engine (fast, fast-nocompile, fp8, nvfp4) or "
                         "--mode mlx and is not combined with --deterministic (a cached state changes the shapes of "
                         "the forwards)")
    if getattr(a, "layout", None) not in (None, "canonical"):
        refuse_layout_caches(a.layout, a)
    if getattr(a, "prefix_cache", "off") == "on" and (a.deterministic or kind not in ("graph", "mlx")):
        raise SystemExit("--prefix-cache needs the CUDA graph engine (fast, fast-nocompile, fp8, nvfp4) or --mode "
                         "mlx and is not combined with --deterministic")
    a.lean, a.tree = lean_tree(getattr(a, "lean", "off"), getattr(a, "tree", "dense"), kind, comp, a.quant or quant)
    refuse_lean_flex(a.lean, a.tree)
    if getattr(a, "batches", "default") not in ("default", "auto") and kind not in ("graph", "exit"):
        raise SystemExit("--batches needs the CUDA graph engine (fast, fast-nocompile, fast-exit, fp8, nvfp4)")
    if getattr(a, "fp8_scaling", "auto") == "block" and (a.quant or quant) != "fp8":
        raise SystemExit("--fp8-scaling block needs --mode fp8")
    if getattr(a, "fp8_bf16_layers", FP8_BF16_LAYERS) < 0:
        raise SystemExit("--fp8-bf16-layers: give 0 or more layers")
    if getattr(a, "quant_load", "gpu") != "gpu" and (kind != "graph" or (a.quant or quant) not in ("fp8", "nvfp4",
                                                                                                    "int8")):
        raise SystemExit("--quant-load cpu needs --mode fp8, int8 or nvfp4 (the CUDA graph engine)")
    if getattr(a, "long_lane_gdn", "off") == "on" and (getattr(a, "long_lane", "off") == "off" or kind != "graph"):
        raise SystemExit("--long-lane-gdn on needs the long lane: the CUDA graph engine with --long-lane auto (the "
                         "default) or on")
    if getattr(a, "graph_memory_gb", None) is not None:
        if kind != "graph":
            raise SystemExit("--graph-memory-gb needs the CUDA graph engine (fast, fast-nocompile, fp8, int8, "
                             "nvfp4)")
        if not 0 < a.graph_memory_gb < math.inf:  # (inf too: refused here, not once the weights are loaded)
            raise SystemExit(f"--graph-memory-gb {a.graph_memory_gb:g}: give a finite size in GiB above 0")
    if getattr(a, "vllm_preset", "default") != "default" and kind != "vllm":
        raise SystemExit("--vllm-preset needs --mode vllm (the CUDA graph engine has --deterministic)")
    if getattr(a, "global_attn", "flex") != "flex" and kind != "graph":
        raise SystemExit("--global-attn needs the CUDA graph engine (--mode fast, fast-nocompile, fp8, nvfp4)")
    attn = getattr(a, "attn", "auto")
    if attn not in ("auto", "fa2") and kind not in ("graph", "exit"):
        raise SystemExit(f"--attn {attn} needs the CUDA graph engine (--mode fast, fast-nocompile, fast-exit, fp8, "
                         "nvfp4)")
    if getattr(a, "mlx_packed", False) and kind != "mlx":
        raise SystemExit("--mlx-packed needs --mode mlx (or mlx-q8)")
    if getattr(a, "mlx_forward", "mlx-lm") != "mlx-lm" and kind != "mlx":
        raise SystemExit("--mlx-forward needs --mode mlx (or mlx-q8)")
    if getattr(a, "mlx_compute", "auto") != "auto" and kind != "mlx":
        raise SystemExit("--mlx-compute needs --mode mlx")
    if kind == "mps" and a.device == "cuda":
        raise SystemExit("--mode mps runs on Apple Silicon or the CPU (--device mps / cpu); on CUDA: --mode fast")
    if getattr(a, "media", "off") == "on" and kind not in ("eager", "vllm"):
        raise SystemExit("--media on needs --mode eager or vllm (the media paths of basal-omni)")
    if getattr(a, "ple_offload", "off") == "on" and kind != "eager":
        raise SystemExit("--ple-offload on needs --mode eager")
    if getattr(a, "table_offload", "off") == "on" and kind not in ("eager", "graph"):
        raise SystemExit("--table-offload on needs --mode eager, fast, fast-nocompile, fp8 or int8")
    if getattr(a, "eager_attn", "math") != "math" and kind != "eager":
        raise SystemExit("--eager-attn needs --mode eager (the CUDA graph engine takes --attn)")
    return kind, quant, comp


def chat_template_refused(name, md):
    """The start-up line for a model whose tokenizer has no chat template, None when it has one: every prompt format
    is rendered through it (prompt.render), so such a model (a base checkpoint, such as Gemma 4's) answered every
    request with HTTP 500. md: the model's metadata files (its tokenizer and template), read before any weights. A
    directory without tokenizer files is left to the engine (transformers makes an empty tokenizer of its config)."""
    from transformers import AutoTokenizer
    if not any((Path(md) / f).exists() for f in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")):
        return None
    try:
        tok = AutoTokenizer.from_pretrained(md)
    except Exception:  # (no tokenizer this can read: the engine's own loading says what is wrong)
        return None
    if getattr(tok, "chat_template", None):
        return None
    return (f"{name}: its tokenizer has no chat template, which basal renders every prompt with; serve a model that "
            f"ships one (e.g. the instruction-tuned checkpoint), or attach one first: basal-attach {name} --out DIR "
            "(a plain template, or --chat-template FILE), then basal-serve --model DIR")


def refuse_graph_options(a, quant, comp, attn, md):
    """engine.graph_options for the options GraphBackend will get (as Server.__init__ passes them), on model directory
    md (its metadata is enough) -> SystemExit with the reason instead of the engine's ValueError after the download."""
    scope = getattr(a, "compile_scope", "model")
    quant = a.quant or quant
    try:
        graph_options(md, a.dtype, quant, "layer" if comp and scope == "layer" else comp, attn,
                      lean_arg(getattr(a, "lean", "off")), getattr(a, "tree", "dense"), getattr(a, "state_cache_gb", 0),
                      getattr(a, "prefix_cache", "off") == "on", getattr(a, "batches", "default"),
                      getattr(a, "readout_layer", "off"), getattr(a, "template_prefix", "off"),
                      getattr(a, "gemma_attn", "auto"), getattr(a, "fp8_scaling", "auto"),
                      getattr(a, "fp8_bf16_layers", FP8_BF16_LAYERS), nvfp4_args(a, md, quant).get("nvfp4_amax"),
                      getattr(a, "quant_load", "gpu"), getattr(a, "global_attn", "flex"),
                      getattr(a, "state_cache_dir", None), getattr(a, "llama_graph", "off"),
                      getattr(a, "table_offload", "off"))
    except ValueError as e:
        raise SystemExit(f"{a.model}: {e}") from None


class Server:
    LONG_BATCH, LONG_BATCH_TOKENS = 4, 32768  # --long-lane: long requests (and their tokens) per long-lane engine call
    # --scheduler: prompt tokens of long requests per main-lane engine call (at least one). 4,096 (3.0; 8,192 before):
    # with --long-lane auto the main lane also takes the long requests that fit its graphs, and a short request waits
    # behind at most one call's long work (basal-omni-1.0-mini, RTX PRO 6000, reqs254 at 8 clients: 27.2 decisions/s
    # with 4,096, 21.3 with 8,192; a short single question's median wait 0.78 s against 0.66 s)
    SCHED_CALL_TOKENS = 4096
    TRUNC_MARK, TRUNC_MARGIN = "\n[…]\n", 32  # --context-overflow truncate: the cut in the state, spare tokens
    # GET /health: client requests in flight (serve) and the calls of ask whose queue entries all wait for an engine
    # call (waiting: future of a queue entry -> [True while its call waits])
    in_flight = queued = 0
    long_queued = long_running = 0  # --long-lane: the requests of `queued` / `running` whose work is the long lane's
    clients = 0  # client requests in flight (serve; not the sub-requests of rank): --long-lane auto's other traffic
    long_auto = long_failed = False  # --long-lane auto is on; its engine call failed (long requests in the main lane)
    long_off = None  # --long-lane auto / eager left the CUDA graph engine without a long lane: why (long_lane_setup)
    long_fits_main = False  # --long-lane auto (3.0): a long request within the main lane's graphs stays there while no
    # short request waits (lane_of); --long-lane eager: every long request goes to the long lane under load (2.8)
    waiting = None
    queue_seconds = engine_seconds = 0.0  # time requests waited for the engine; time in engine calls (GET /metrics)
    engine_calls_done = 0
    calls_running = None  # {call: perf_counter at its start} of the engine calls running now (liveness)
    # --stall-s (3.0): None (off), "auto" or seconds; the engine calls watched for a stall {call: [start, limit, its
    # requests' futures, lane, prompt tokens, found stalled]}, the lanes stalled now {lane: call}, the stalls found
    stall_s, stall_exit, watched, stalled, stalls = None, False, None, None, 0
    call_rate = long_rate = 1 / 30000  # seconds per prompt token of an engine call (main lane; the long lane's)
    call_measured = False  # a main-lane call has ended, so call_rate is a measured speed, not the prior
    media_rate = 2.0  # seconds per prompt of a media engine call (ask_media; measured as calls end)
    media_futs = None  # the futures of the media requests waiting for or in the media engine call (--stall-s)
    STALL_FLOOR_S, STALL_FACTOR, STALL_POLL_S = STALL_FLOOR_S, STALL_FACTOR, 1.0  # --stall-s auto (module constants)
    # --stall-s auto before the first main-lane call ends: call_rate's prior (30k tokens/s) is the CUDA graph engine's;
    # any other engine is taken to be as slow as CPU eager can be (20 tokens/s; a 4B model runs 20-100 there), so a
    # long first request is not failed at the 300 s floor. The first call that ends sets the measured speed
    FAST_PRIOR_KINDS, SLOW_PRIOR = ("graph", "exit"), 1 / 20
    kind = None  # the engine kind (MODES), set at start-up
    STALL_EXIT = 70  # --stall-exit on: the exit status of a stalled server

    def __init__(self, a):
        pin_device()  # (BASAL_DEVICE=cuda:N, for a Server built without main)
        kind, quant, comp = serve_options(a)  # (every option check that needs no model, before anything is read)
        # --decision-rules (experimental): the file read and validated before any weights are; its inference signature
        # is checked against this server's GET /v1/models entry once the engine and calibration are known
        rules = load_decision_rules(a.decision_rules) if getattr(a, "decision_rules", None) else None
        if rules is not None and a.mode in decision_rules.REMOTE_MODES:  # (weights another server holds: refused
            refuse_backend(a.decision_rules, {"mode": a.mode})  # before anything is started; the rest at the end)
        # --adapter: read (and refused when it is not a plain LoRA) before any weights are downloaded
        self.adapter = adapter_module.read(a.adapter) if getattr(a, "adapter", None) else None
        if self.adapter and adapter_refused_kind(kind, a.quant or quant):
            raise SystemExit(adapter_refused(self.adapter.name, f"--mode {a.mode}",
                                             adapter_refused_kind(kind, a.quant or quant)))
        if a.deterministic:
            deterministic_setup(kind)
        elif getattr(a, "fp8_accum", "fast") == "full":  # FP8 checkpoints: the same GEMM arithmetic as --deterministic
            set_fp8_fast_accum(False)
        if kind == "vllm" and VLLM_PRESETS.get(getattr(a, "vllm_preset", "default")):
            what = _recurrent(a.model, a.revision)  # before vLLM starts: its batch-invariant mode raises in the engine core
            if what:
                raise SystemExit(f"{a.model}: --vllm-preset {a.vllm_preset}: vLLM's batch-invariant kernels do not cover "
                                 f"{what} (a recurrent state, such as Qwen3.5's Gated DeltaNet); serve it with the default "
                                 "preset (answers can vary run to run on near-ties) or --mode eager (exact)")
        attn = getattr(a, "attn", "auto")
        what = gdn = None
        self.gdn_graph = False  # a Qwen3.5 (Gated DeltaNet) model in the CUDA graph engine
        # --fp8-experimental on: Qwen3.5 in FP8 at a shape that has not passed its gate (its trade-off reported at
        # start-up; GET /v1/capabilities, /v1/models and /metrics name the mode "fp8 (experimental)")
        experimental = getattr(a, "fp8_experimental", "off") == "on"
        self.fp8_experimental, self.mode_label, warning = False, None, None
        if kind not in VARLOOP_KINDS and a.model is not None and _varloop(a.model, a.revision):
            raise SystemExit(varloop_refused(a.model, a.mode))  # (from its metadata files, before any weights)
        if kind == "graph" and getattr(a, "long_lane", "off") == "on" and a.model is not None \
                and _varloop(a.model, a.revision):  # (GraphBackend.long_lane_refused, before any weights)
            raise SystemExit(f"{a.model}: --long-lane on: not with a looped model (varloop.json); serve it with "
                             "--long-lane auto or off")
        if kind in ("graph", "exit"):  # before the weights are downloaded (mps: MPSBackend, when it shares prefixes)
            what = _recurrent(a.model, a.revision)
            gdn = bool(what) and _gdn(a.model, a.revision)
            if what and (kind == "exit" or not gdn):
                raise SystemExit(recurrent_refused(a.model, what, gdn))
            if gdn:  # Qwen3.5 in the graph engine (basal 2.4): bf16, plain and branched rows
                self.gdn_graph = kind == "graph"
                why = gdn_refused(a.quant or quant, getattr(a, "state_cache_gb", 0),
                                  getattr(a, "prefix_cache", "off") == "on", getattr(a, "batches", "default"),
                                  lean_arg(getattr(a, "lean", "off")), getattr(a, "tree", "dense"),
                                  getattr(a, "readout_layer", "off"), getattr(a, "template_prefix", "off"),
                                  fp8_scaling=getattr(a, "fp8_scaling", "auto"))
                if not why:  # two-way, prefix-bidirectional (dual) and isolated-options readings are Gemma 4's: the
                    # GDN engine reads one way, and graph_options (which refuses them for other models) is not its path
                    from .derive import reading_refused
                    how = reading_refused(resolve(a.model, a.revision, metadata_only=True))
                    why = how and (f"{how}: Qwen3.5 (Gated DeltaNet) models are read one way only in this version "
                                   "(two-way, prefix-bidirectional and isolated-options readings run on Gemma 4 models; two-way also "
                                   "on Llama models with --llama-graph on)")
                if not why and (a.quant or quant) == "fp8":  # FP8: the gated shapes, with its own calibration
                    meta = resolve(a.model, a.revision, metadata_only=True)
                    why = gdn_fp8_shape_refused(meta, getattr(a, "fp8_scaling", "auto"), experimental)
                    if not why and getattr(a, "quant_load", "gpu") != "gpu":
                        why = "--quant-load cpu: basal-omni (Gemma 4) only; a Qwen3.5 model is quantised on the GPU"
                    why = why or gdn_fp8_calibration_refused(meta, a)
                    if experimental and kind == "graph":  # (None at a shape that passed: plain --mode fp8)
                        warning = gdn_fp8_experimental_warning(meta, getattr(a, "fp8_scaling", "auto"),
                                                               getattr(a, "fp8_bf16_layers", 2))
                # --long-lane on Qwen3.5: bf16 answers 0.12 pt further from fp32 than eager's (five questions per state),
                # so only with --long-lane-gdn on
                if not why and getattr(a, "long_lane", "off") == "on" and getattr(a, "long_lane_gdn", "off") != "on":
                    why = ("--long-lane is not available for Qwen3.5 (Gated DeltaNet) models in this version by "
                           "default; --long-lane-gdn on serves it anyway (its bf16 answers to five questions per state "
                           "agree with float32 0.12 pt less often than --mode eager's)")
                if not why and getattr(a, "lanes", 1) > 1:
                    why = "--lanes is not available for Qwen3.5 (Gated DeltaNet) models"
                why = why or gdn_options_refused(getattr(a, "state_cache_bits", 16), getattr(a, "global_attn", "flex"),
                                                 getattr(a, "state_cache_dir", None))  # (the engine's, in one line)
                if why:
                    raise SystemExit(f"{a.model}: {why}")
                if warning:  # (once every check passed)
                    print(f"basal: warning: {warning}", flush=True)
                    self.fp8_experimental, self.mode_label = True, "fp8 (experimental)"
        if experimental and not (kind == "graph" and gdn and (a.quant or quant) == "fp8"):
            raise SystemExit("--fp8-experimental on: for a Qwen3.5 model in --mode fp8 only (FP8 at a shape that has not "
                             "passed its accuracy gate)")
        if kind in ("graph", "exit") and (a.quant or quant) == "fp8" and fp8_refused():
            raise SystemExit(fp8_refused())
        if kind == "graph" and (a.quant or quant) == "nvfp4" and _varloop(a.model, a.revision):
            raise SystemExit(varloop_nvfp4_refused(a.model))  # (from its metadata files, on any GPU)
        if kind in ("graph", "exit") and (a.quant or quant) == "nvfp4" and nvfp4_refused():
            raise SystemExit(nvfp4_refused())  # (before any weights are downloaded: an H100 failed at warm-up)
        if getattr(a, "state_cache_match", "prefix") == "whole" and gdn:
            raise SystemExit("--state-cache-match whole requires the attention graph backend")
        if kind == "graph" and not (what and gdn):  # GraphBackend's own option checks (engine.graph_options), on the
            # model's metadata (config, basal.json, quantisation configs): refused before its weights are downloaded
            refuse_graph_options(a, quant, comp, attn, resolve(a.model, a.revision, metadata_only=True))
        # a ModelOpt checkpoint in an engine that would load its quantised weights without their scales (eager, mps,
        # mlx, strix, tpu; the graph engine for Qwen3.5 or another algorithm than FP8): refused before any weights load
        why = modelopt_refused(resolve(a.model, a.revision, metadata_only=True), kind, a.mode, gdn=bool(what and gdn))
        if why:
            raise SystemExit(f"{a.model}: {why}")
        why = chat_template_refused(a.model, resolve(a.model, a.revision, metadata_only=True))
        if why:  # (from the tokenizer's files alone: before any weights are downloaded or loaded)
            raise SystemExit(why)
        # longrope in an engine that would read a prompt with the factors of another length (the graph engines, mps,
        # mlx, gguf; eager reads one prompt per call): refused from config.json, before any weights are downloaded
        why = rope_length_refused(resolve(a.model, a.revision, metadata_only=True), kind)
        if why:
            raise SystemExit(f"{a.model}: {why}")
        # GGUF modes: the engine serves the GGUF weights, so only tokenizer, template and calibration are downloaded
        md = resolve(a.model, a.revision, metadata_only=kind in WEIGHTS_ELSEWHERE)
        self.fmt = model_format(md)  # prompt format of the model (basal.json "prompt"; 1 when absent)
        self.max_options = max_options(self.fmt)
        self.rank_max = getattr(a, "rank_max_candidates", rank.MAX_CANDIDATES)  # rank candidates per request
        self.max_branches = getattr(a, "max_branches", MAX_BRANCHES)
        self.max_requests = getattr(a, "max_requests", MAX_REQUESTS)
        self.request_timeout = getattr(a, "request_timeout", None)
        self.stall_s = {"off": None}.get(getattr(a, "stall_s", "auto"), getattr(a, "stall_s", "auto"))
        self.stall_exit = getattr(a, "stall_exit", "off") == "on"
        self.max_prompt = int(getattr(a, "max_prompt_mb", MAX_PROMPT_MB) * 2**20)
        self.max_body = int(getattr(a, "max_body_mb", MAX_BODY_BYTES / 2**20) * 2**20)
        self.body_timeout = getattr(a, "body_timeout", BODY_TIMEOUT_S)
        self.orders = served_orders(a, self.fmt)
        # the prompt layout (prompt.LAYOUTS; 2.4.1): --layout, else the model's basal.json "layout", else canonical
        self.layout = getattr(a, "layout", None) or model_layout(md)
        if self.layout != "canonical" and self.fmt != 2:
            raise SystemExit(f"layout {self.layout} needs a prompt-format-2 model (basal.json \"prompt\": 2)")
        # prefix-bidirectional reading (basal.json "prefix_bidir"): every request carries its state cut (the
        # prefix the engine reads both ways, once); the questions share it, so SOAM stays on, and the state cache keeps
        # the prefix as a whole (with the header layout: the question list and the state)
        self.prefix_bidir = model_prefix_bidir(md)
        if self.layout != "canonical" and not (self.prefix_bidir and self.layout == "header"):
            refuse_layout_caches(self.layout, a)
        # two-way reading (basal.json "two_way"): each prompt read whole, so SOAM is off (its default) and no cache
        self.two_way = model_two_way(md)
        # a dual model (both readings): a request of one question read two-way in the canonical layout, of several
        # questions prefix-bidirectionally in the model's layout (header); --dual-reading forces one of them
        self.dual = bool(self.two_way and self.prefix_bidir)
        # (not self.reading: that is the count of request bodies being read, which --max-requests adds up)
        self.dual_reading = getattr(a, "dual_reading", "auto") or "auto"
        if self.dual_reading != "auto" and not self.dual:
            raise SystemExit(f"--dual-reading {self.dual_reading}: {a.model} is not a dual model (basal.json "
                             "\"two_way\" and \"prefix_bidir\")")
        self.prefix_layout = self.layout
        dual = model_dual(md)  # basal.json "dual" (the trainer's form): the prefix reading's layout and header size
        if dual and self.dual:
            self.prefix_layout = getattr(a, "layout", None) or dual["layout"]
            self.HEADER_K = dual["header_k"]
        if self.dual:
            self.layout = "canonical"
        why = prefix_refused(kind, a, self.dual, layout=self.prefix_layout) if self.prefix_bidir else (
            two_way_refused(kind, a) if self.two_way else None)
        if why:
            raise SystemExit(f"{a.model}: {why}")
        # isolated options (basal.json "option_isolation"): prompts tokenized piece by piece and read whole
        self.iso = model_option_isolation(md)
        if self.iso and (self.two_way or self.fmt != 2):
            raise SystemExit(f"{a.model}: isolated options need prompt format 2 and one-way reading")
        if self.iso and option_isolation_refused(kind, a):
            raise SystemExit(f"{a.model}: {option_isolation_refused(kind, a)}")
        self.soam = (a.soam or ("off" if self.two_way and not self.dual or self.iso else "on")) == "on"
        self.tau, self.band = a.auto_tau, tuple(a.auto_band)
        # --reread T (2.5): a choice or yes / no answer of a short request whose top probability is below T is read again
        # in the state_twice layout and the two readouts are combined (reread_pass, combined)
        self.reread = getattr(a, "reread", None)
        self.reread_combine = getattr(a, "reread_combine", "mean")
        self.reread_max = getattr(a, "reread_max_tokens", 2048)
        # --reread-image B: a request with an image re-reads its uncertain answers with the image at B soft tokens
        self.reread_image = getattr(a, "reread_image", None)
        why = reread_refused(self.reread, self.fmt, self.reread_image, getattr(a, "media", "off") == "on")
        if why:
            raise SystemExit(why)
        shared = self.orders != 1 or self.soam  # prefix sharing: option orders, or the questions of a request
        note = caches_unused(a, kind, shared)
        if note:
            print(note, flush=True)
        base = Path(a.model).name or Path(a.model).resolve().name  # --model . : the directory's name
        self.name = a.name or (f"{base}+{self.adapter.name}" if self.adapter else base)
        from .engine import resolved_quant_of
        quant = resolved_quant_of(a.quant or quant, md, getattr(a, "table_offload", "off"))
        why = nvfp4_calibration_refused(md, kind, quant, a)
        if why:
            raise SystemExit(why)
        self.prepared = None  # --prepared: the compiled kernels of an earlier start on this GPU class (basal-prepare)
        if kind in ("graph", "exit") and comp and getattr(a, "prepared", "auto") != "off" and torch.cuda.is_available():
            from . import prepared
            fields = prepared.key_fields(md, a.mode, a.dtype, attn)
            self.prepared = prepared.startup(md, fields, getattr(a, "prepared", "auto"), a.model, a.revision)
            print(f"basal: prepared start-up: {self.prepared or 'none for this GPU and version (basal-prepare writes it)'}",
                  flush=True)
        vl_kw = {}
        if getattr(a, "varloop_passes", None) is not None:
            vl_kw["varloop_passes"] = a.varloop_passes
        if getattr(a, "varloop_exit_tau", None) is not None:
            vl_kw["varloop_exit_tau"] = a.varloop_exit_tau
        if getattr(a, "varloop_contrast_omega", None) is not None:
            vl_kw["varloop_contrast_omega"] = a.varloop_contrast_omega
        if getattr(a, "varloop_auto", "auto") != "auto":
            vl_kw["varloop_auto"] = a.varloop_auto
        if kind == "eager":
            self.backend = EagerBackend(md, a.dtype, device=a.device, media=getattr(a, "media", "off") == "on",
                                        forward=getattr(a, "eager_forward", None),
                                        ple_offload=getattr(a, "ple_offload", "off") == "on",
                                        table_offload=getattr(a, "table_offload", "off"),
                                        attn=getattr(a, "eager_attn", "math"), adapter=self.adapter, **vl_kw)
        elif kind == "exit":
            self.backend = ExitGraphBackend(md, a.dtype, quant, compile=comp, heads_dir=a.exit_heads,
                                            default_policy=a.early_exit, attn=attn, merge=merge_arg(a.merge))
        elif kind == "vllm":
            self.backend = VLLMBackend(md, a.dtype, mem=a.gpu_memory, max_len=a.max_len, max_options=self.max_options,
                                       preset=getattr(a, "vllm_preset", "default"),
                                       fast_prefill=getattr(a, "vllm_fast_prefill", "auto") == "auto",
                                       media=getattr(a, "media", "off") == "on",
                                       overlap=getattr(a, "vllm_overlap", "off") == "on", adapter=self.adapter)
        elif kind == "sglang":
            self.backend = SGLangBackend(md, a.dtype, mem=a.gpu_memory, max_len=a.max_len, adapter=self.adapter)
        elif kind == "mlx":
            self.backend = MLXBackend(md, quant=quant, packed=getattr(a, "mlx_packed", False),
                                      forward=getattr(a, "mlx_forward", "mlx-lm"),
                                      compute=getattr(a, "mlx_compute", "auto"),
                                      state_cache_gb=getattr(a, "state_cache_gb", 0),
                                      prefix=getattr(a, "prefix_cache", "off") == "on", adapter=self.adapter)
        elif kind == "mps":
            if shared and os.environ.get("BASAL_EXPERIMENTAL_GDN_MPS") != "1" and is_gdn(md):  # (one line, not
                raise SystemExit(gdn_mps_refused(a.model))  # MPSBackend's ValueError with a traceback)
            self.backend = MPSBackend(md, a.dtype, shared=shared, device=a.device, adapter=self.adapter)
        elif kind == "gguf":
            self.backend = GGUFBackend(md, a.gguf)
        elif kind == "edge":
            from .engine import EdgeBackend
            self.backend = EdgeBackend(md, a.gguf, device=getattr(a, "edge_device", "auto"),
                                       threads=getattr(a, "edge_threads", 0), gpu_budget_mb=getattr(a, "edge_gpu_mb", 0),
                                       max_batch_tokens=getattr(a, "edge_batch_tokens", 8192))
            print(f"basal: --mode edge: {self.backend.device_desc}", flush=True)
        elif kind == "strix":
            from .strix import StrixHaloFastBackend
            self.backend = StrixHaloFastBackend(md, a.dtype, adapter=self.adapter)
        elif kind == "ollama":
            self.backend = OllamaBackend(md, a.ollama_url, a.ollama_model, parallel=a.http_parallel)
        elif kind == "llamacpp":
            self.backend = LlamaCppBackend(md, a.llamacpp_url, parallel=a.http_parallel)
        elif kind == "tpu":
            from .tpu import TPUBackend
            self.backend = TPUBackend(md, a.dtype, shared=shared, max_len=a.max_len, adapter=self.adapter)
        else:
            scope = getattr(a, "compile_scope", "model")
            self.backend = GraphBackend(md, a.dtype, quant, compile="layer" if comp and scope == "layer" else comp,
                                        shared=shared, attn=attn,
                                        state_cache_gb=getattr(a, "state_cache_gb", 0),
                                        merge=merge_arg(a.merge), lean=lean_arg(getattr(a, "lean", "off")),
                                        tree=getattr(a, "tree", "dense"),
                                        prefix=getattr(a, "prefix_cache", "off") == "on",
                                        batches=getattr(a, "batches", "default"),
                                        readout_layer=getattr(a, "readout_layer", "off"),
                                        template=getattr(a, "template_prefix", "off"),
                                        gemma_attn=getattr(a, "gemma_attn", "auto"),
                                        global_attn=getattr(a, "global_attn", "flex"),
                                        fp8_scaling=getattr(a, "fp8_scaling", "auto"),
                                        fp8_bf16_layers=getattr(a, "fp8_bf16_layers", FP8_BF16_LAYERS),
                                        quant_load=getattr(a, "quant_load", "gpu"),
                                        state_cache_bits=getattr(a, "state_cache_bits", 16),
                                        **({"state_cache_match": "whole"} if
                                           getattr(a, "state_cache_match", "prefix") == "whole" else {}),
                                        graph_memory_gb=getattr(a, "graph_memory_gb", None), **nvfp4_args(a, md, quant),
                                        adapter=self.adapter, **state_disk_args(a),
                                        **({"fp8_experimental": True} if self.fp8_experimental else {}),
                                        **({"llama_graph": getattr(a, "llama_graph", "off")}
                                           if getattr(a, "llama_graph", "off") != "off" else {}),
                                        **({"table_offload": getattr(a, "table_offload", "off")}
                                           if getattr(a, "table_offload", "off") != "off" else {}),
                                        **vl_kw)
            if getattr(a, "state_cache_lock", "off") == "on":  # before lane() copies the backend
                self.backend.state_cache_lock = True
        self.lanes = None  # --lanes N: the backend and N - 1 copies (GraphBackend.lane), each serving one request
        if getattr(a, "lanes", 1) > 1:
            t = time.time()
            self.lanes = [self.backend] + [self.backend.lane() for _ in range(a.lanes - 1)]
            self.free_lanes = list(self.lanes)
            print(f"basal: --lanes {a.lanes}: {a.lanes - 1} more copies of the graphs in {time.time() - t:.0f} s",
                  flush=True)
        check_graph_shapes(self.backend, getattr(a, "require_graph_shapes", None))
        if self.adapter:  # every backend has consumed the factors (merged, or written to its PEFT directory)
            self.adapter.deltas.clear()
        quant = resolved_quant_of(quant, md, getattr(a, "table_offload", "off"), self.backend)
        self.quant = quant
        self.llama_graph = getattr(self.backend, "llama", None) is not None
        self.mlx_metal = bool(getattr(self.backend, "_metal", False))
        if self.llama_graph and self.mode_label is None:
            self.mode_label = calibration_name(kind, quant, llama_graph=True)
        elif self.mlx_metal and self.mode_label is None:
            self.mode_label = calibration_name(kind, quant, mlx_metal=True)
        self.engine_fields = engine_signature(a, kind, quant, comp, md, self.backend)  # (GET /v1/models)
        self.tok = self.backend.tok
        self.token_chars = token_chars(self.tok)  # (a prompt longer than the context's tokens can hold: check_chars)
        self.once = once_ids(self.tok)  # the shared part of a request's prompts tokenized once (prompt.tokens_once)
        self.states_cached = states_cached(a, self.backend)
        model = getattr(self.backend, "model", None)  # evidence head: needs the in-process HF model
        # the head was trained on the base model's final-layer states: not read under --adapter
        self.evidence = Evidence(md, model, self.tok, self.fmt,
                                 getattr(self.backend, "_launch", None) or getattr(self.backend, "lock", None)) if isinstance(model, torch.nn.Module) \
            and not self.adapter else None
        self.md, self.kind, self.gguf = md, kind, getattr(a, "gguf", None)
        ext_content = None
        if kind in ("gguf", "edge"):
            from .calibrate import external_content_id
            ext_content = external_content_id(md, kind, self.gguf)
            if ext_content is not None:
                self._model_content = ext_content
        # GET /v1/models: the commit and model files served (basal-calibrate --url records them in fitted_on)
        self.revision, self.model_files = model_identity(a.model, md)[1], model_files_id(md, kind)
        self.model_content = ext_content if ext_content is not None else (
            None if self.revision else model_content_id(md, kind)
        )
        self.context = context_limit(md, self.backend)
        served_vl = _server_varloop_point(self.backend, self.engine_fields)
        explicit_prefix = False
        raw_explicit_cal = None
        if (getattr(self, "dual", False) and not a.no_calibration and a.calibration
                and self.dual_reading != "two-way" and Path(a.calibration).exists()):
            raw_explicit_cal = read_calibration(Path(a.calibration))
            if self.prefix_layout != self.layout and calibration_layout(raw_explicit_cal) == self.prefix_layout:
                explicit_prefix = True
        dual_prefix_explicit = (
            getattr(self, "dual", False) and self.dual_reading == "prefix"
            and bool(a.calibration) and not a.no_calibration and not explicit_prefix
        )
        self.cal_prefix = self.cal_prefix_file = self.cal_prefix_unvalidated = self.cal_prefix_mismatch = None
        if explicit_prefix:
            self.cal_prefix, self.cal_prefix_file, self.cal_prefix_unvalidated = load_calibration(
                md, kind, a.calibration, quant, self.orders, False, getattr(a, "vllm_preset", None),
                self.prefix_layout, self.adapter, self.llama_graph, self.mlx_metal, gguf=self.gguf)
            check_calibration(self.cal_prefix, self.fmt, self.cal_prefix_file)
            self.cal, cal, self.cal_unvalidated = load_calibration(
                md, kind, None, quant, self.orders, False, getattr(a, "vllm_preset", None),
                self.layout, self.adapter, self.llama_graph, self.mlx_metal, gguf=self.gguf)
            check_calibration(self.cal, self.fmt, cal)
            note = gguf_calibration_note(kind, a, cal, self.cal)
            if note:
                print(f"basal: {note}", flush=True)
            self.cal_file = cal
        else:
            cal_layout = self.prefix_layout if dual_prefix_explicit else self.layout
            self.cal, cal, self.cal_unvalidated = load_calibration(md, kind, a.calibration, quant, self.orders,
                                                                    a.no_calibration, getattr(a, "vllm_preset", None),
                                                                    cal_layout, self.adapter, self.llama_graph,
                                                                    self.mlx_metal, gguf=self.gguf)
            check_calibration(self.cal, self.fmt, cal)
            note = gguf_calibration_note(kind, a, cal, self.cal)
            if note:
                print(f"basal: {note}", flush=True)
            self.cal_file = cal  # --ui on: named in the configuration view
            # a dual model: the temperatures of its prefix reading (requests of several questions) from the model's file for
            # that layout (CALIBRATION[.<engine>].<layout>.json) when it ships one; else the file above serves both readings
            if getattr(self, "dual", False) and self.dual_reading != "two-way" and not a.no_calibration and not a.calibration:
                self.cal_prefix, alt, why = prefix_calibration(md, kind, quant, self.orders,
                                                               getattr(a, "vllm_preset", None), self.prefix_layout,
                                                               self.adapter, self.llama_graph, self.mlx_metal,
                                                               gguf=self.gguf)
                self.cal_prefix_file = alt
                if alt is not None:
                    check_calibration(self.cal_prefix, self.fmt, alt)
                    self.cal_prefix_unvalidated = why
        strict_cal = getattr(a, "strict_calibration", False)

        def _cal_ext_content(data, path, is_own):
            if ext_content is None:
                return None
            if _is_external_calibration(data, path):
                return ext_content
            if (is_own and isinstance(data, dict) and isinstance(data.get("fitted_on"), dict)
                    and data["fitted_on"].get("model_content") and not _is_non_external_calibration(data)):
                return ext_content
            return None

        def _adapter_unrecorded(data):
            if not self.adapter or not isinstance(data, dict) or not data:
                return None
            fitted = data.get("fitted_on")
            fa = fitted.get("adapter") if isinstance(fitted, dict) else None
            if fa != self.adapter.identity:
                return f"it was fitted with adapter {fa or 'none'}, the served adapter is {self.adapter.identity}"
            return None

        def _had_thresholds(data, path, unvalidated_why):
            if isinstance(data, dict) and any(data.get(k) for k in UNVALIDATED_OUT):
                return True
            if unvalidated_why and path is not None and Path(path).exists():
                return any(read_calibration(path).get(k) for k in UNVALIDATED_OUT)
            return False

        cal_had_thr = _had_thresholds(self.cal, cal, self.cal_unvalidated)
        p_had_thr = _had_thresholds(self.cal_prefix, self.cal_prefix_file, self.cal_prefix_unvalidated)

        own_prefix = explicit_prefix or (
            bool(self.adapter) and self.cal_prefix_file is not None and self.cal_prefix_file.parent == self.adapter.path
        )
        p_unval = self.cal_prefix_unvalidated
        if own_prefix and not a.no_calibration:
            p_content = _cal_ext_content(self.cal_prefix, self.cal_prefix_file, True)
            self.cal_prefix_mismatch = (
                calibration_mismatch(self.cal_prefix, a.model, md, self.adapter, kind, content=p_content,
                                     had_thresholds=p_had_thr)
                or _adapter_unrecorded(self.cal_prefix)
                or engine_mismatch(self.cal_prefix, kind, quant, getattr(a, "vllm_preset", None),
                                   self.llama_graph, self.mlx_metal)
                or varloop_mismatch(self.cal_prefix, served_vl)
                or (p_unval if self.adapter else None)
            )
            if self.cal_prefix_mismatch:
                if strict_cal:
                    raise SystemExit(f"{self.cal_prefix_file}: {self.cal_prefix_mismatch} (--strict-calibration)")
                self.cal_prefix = {k: v for k, v in self.cal_prefix.items() if k not in UNVALIDATED_OUT}
                self.cal_prefix_unvalidated = p_unval or f"{self.cal_prefix_file.name}: {self.cal_prefix_mismatch}"
                p_head = (self.cal_prefix_mismatch
                          if self.cal_prefix_mismatch.startswith(self.cal_prefix_file.name)
                          else f"{self.cal_prefix_file.name}: {self.cal_prefix_mismatch}")
                print(f"basal: warning: {p_head}; its thresholds were "
                      "certified on that model and engine, so they are not applied: max_error defers and the answers "
                      "are marked \"calibration\": \"unvalidated\" (refit with basal-calibrate, or "
                      "--strict-calibration to refuse such a file)", flush=True)
            elif strict_cal and p_unval:
                raise SystemExit(f"{self.cal_prefix_file}: {p_unval} (--strict-calibration)")
            elif strict_cal and served_vl is not None and self.cal_prefix and (
                    vl_why := varloop_mismatch(self.cal_prefix, served_vl, require_recorded=True)):
                raise SystemExit(f"{self.cal_prefix_file}: {vl_why} (--strict-calibration)")
            elif note := matched_by_name(self.cal_prefix):
                print(f"basal: warning: {self.cal_prefix_file.name}: {note}", flush=True)
        prefix_content = (
            ext_content
            if (not own_prefix and _is_external_calibration(self.cal_prefix, self.cal_prefix_file))
            else None
        )
        auto_prefix_ok = (
            not explicit_prefix
            and getattr(self, "dual", False)
            and self.dual_reading == "prefix"
            and not dual_prefix_explicit
            and not a.calibration
            and bool(self.cal_prefix)
            and not self.cal_prefix_mismatch
            and not p_unval
            and (own_prefix or (
                not foreign_calibration(self.cal_prefix, a.model, md, kind, content=prefix_content,
                                        had_thresholds=p_had_thr)
                and not varloop_mismatch(self.cal_prefix, served_vl,
                                         require_recorded=bool(strict_cal and served_vl is not None))
            ))
            and (not self.adapter or (cal is not None and cal.parent != self.adapter.path))
        )
        if (explicit_prefix or auto_prefix_ok) and (self.cal or self.cal_unvalidated):
            # The shipped canonical file is an optional fallback for empty-state/media requests when the server runs
            # with a validated prefix calibration (explicit --calibration, or --dual-reading prefix with a valid
            # prefix calibration); discard an auto-loaded model-dir canonical file if it does not validate for this
            # serving so an incompatible fallback neither blocks --strict-calibration nor poisons warnings.
            canon_own = bool(self.adapter) and cal is not None and cal.parent == self.adapter.path
            canon_content = _cal_ext_content(self.cal, cal, canon_own)
            canon_bad = (
                self.cal_unvalidated
                or (calibration_mismatch(self.cal, a.model, md, self.adapter, kind, content=canon_content,
                                         had_thresholds=cal_had_thr)
                    or _adapter_unrecorded(self.cal)
                    if canon_own else
                    (foreign_calibration(self.cal, a.model, md, kind, content=canon_content,
                                         had_thresholds=cal_had_thr)
                     if not self.adapter else None))
                or engine_mismatch(self.cal, kind, quant, getattr(a, "vllm_preset", None),
                                   self.llama_graph, self.mlx_metal)
                or varloop_mismatch(self.cal, served_vl,
                                    require_recorded=bool(strict_cal and served_vl is not None))
            )
            if canon_bad:
                self.cal, cal, self.cal_file = {}, None, None
                self.cal_unvalidated, cal_had_thr = None, False
        # a file of your own (--calibration) or the adapter's (fitted with an adapter); the files in the model directory
        # belong to it
        own = (bool(a.calibration) and not explicit_prefix) or (
            bool(self.adapter) and cal is not None and cal.parent == self.adapter.path
        )
        cal_content = _cal_ext_content(self.cal, cal, own)
        # (and on another engine: the file's "engine", as basal-calibrate --keep-shipped checks it)
        prefix_layout_mismatch = None
        if (dual_prefix_explicit and raw_explicit_cal
                and calibration_layout(raw_explicit_cal) != (self.prefix_layout or "canonical")):
            prefix_layout_mismatch = (
                f"it was fitted on the {calibration_layout(raw_explicit_cal)} layout, served with --dual-reading "
                f"prefix ({self.prefix_layout or 'canonical'} layout)"
            )
        unvalidated = self.cal_unvalidated
        self.cal_mismatch = (prefix_layout_mismatch
                             or calibration_mismatch(self.cal, a.model, md, self.adapter, kind, content=cal_content,
                                                     had_thresholds=cal_had_thr)
                             or _adapter_unrecorded(self.cal)
                             or engine_mismatch(self.cal, kind, quant, getattr(a, "vllm_preset", None),
                                                self.llama_graph, self.mlx_metal)
                             or varloop_mismatch(self.cal, served_vl)
                             or (unvalidated if self.adapter else None)) \
            if own and not a.no_calibration else None
        if self.cal_mismatch:
            if strict_cal:
                raise SystemExit(f"{cal}: {self.cal_mismatch} (--strict-calibration)")
            # its thresholds were certified on that model: kept for the temperatures only, as a file of other orders
            self.cal = {k: v for k, v in self.cal.items() if k not in UNVALIDATED_OUT}
            self.cal_unvalidated = unvalidated or f"{cal.name}: {self.cal_mismatch}"
            c_head = (self.cal_mismatch
                      if self.cal_mismatch.startswith(cal.name)
                      else f"{cal.name}: {self.cal_mismatch}")
            print(f"basal: warning: {c_head}; its thresholds were certified on that model "
                  "and engine, so they are not applied: max_error defers and the answers are marked \"calibration\": \"unvalidated\" "
                  "(refit with basal-calibrate, or --strict-calibration to refuse such a file)", flush=True)
        elif own and not a.no_calibration and strict_cal and unvalidated:
            raise SystemExit(f"{cal}: {unvalidated} (--strict-calibration)")
        elif own and not a.no_calibration and strict_cal and served_vl is not None and self.cal and (
                vl_why := varloop_mismatch(self.cal, served_vl, require_recorded=True)):
            raise SystemExit(f"{cal}: {vl_why} (--strict-calibration)")
        # both opt-in engines (LlamaGraph and MLX Metal) refuse a file they would apply unvalidated, as they report it
        # (calibration_warning_of, load_calibration)
        if (self.llama_graph or self.mlx_metal) and strict_cal:
            if unvalidated:
                raise SystemExit(f"{cal}: {unvalidated} (--strict-calibration)")
            if p_unval:
                raise SystemExit(f"{self.cal_prefix_file}: {p_unval} (--strict-calibration)")
        if not self.cal_mismatch and own and not a.no_calibration and (note := matched_by_name(self.cal)):
            print(f"basal: warning: {cal.name}: {note}", flush=True)
        if unvalidated and self.cal_mismatch != unvalidated:
            base_file = self.adapter and (not a.calibration or explicit_prefix) and cal is not None \
                and cal.parent != self.adapter.path
            print(f"basal: warning: {self.cal_unvalidated}; its answers are marked \"calibration\": \"unvalidated\" "
                  "and max_error defers (" + ("fit a file for the adapter with basal-calibrate --adapter and put it in "
                                              "the adapter directory)" if base_file else
                                              "fit a file for this serving with basal-calibrate, or serve with the "
                                              "file's orders and layout)"), flush=True)
        if p_unval and self.cal_prefix_mismatch != p_unval:
            base_p = self.adapter and not own_prefix and self.cal_prefix_file is not None \
                and self.cal_prefix_file.parent != self.adapter.path
            print(f"basal: warning: {self.cal_prefix_unvalidated}; its answers are marked \"calibration\": \"unvalidated\" "
                  "and max_error defers (" + ("fit a file for the adapter with basal-calibrate --adapter and put it in "
                                              "the adapter directory)" if base_p else
                                              "fit a file for this serving with basal-calibrate, or serve with the "
                                              "file's orders and layout)"), flush=True)
        # a file in the model's own folder fitted on another model (copied by basal-interpolate, or by hand): warned,
        # served as it is (--strict-calibration refuses it)
        self.cal_foreign = (foreign_calibration(self.cal, a.model, md, kind, content=cal_content,
                                                had_thresholds=cal_had_thr)
                            or (engine_mismatch(self.cal, kind, quant, getattr(a, "vllm_preset", None),
                                                self.llama_graph, self.mlx_metal)
                                if quant in ("nvfp4", "int8", "int8_w8a16") else None)
                            or varloop_mismatch(self.cal, served_vl)) \
            if not own and not self.adapter and not a.no_calibration and (self.cal or cal_had_thr) else None
        # a dual model's file for its prefix reading (CALIBRATION[.<engine>].<layout>.json), in the model's own folder
        # too: the same check
        self.cal_prefix_foreign = (foreign_calibration(self.cal_prefix, a.model, md, kind, content=prefix_content,
                                                       had_thresholds=p_had_thr)
                                   or varloop_mismatch(self.cal_prefix, served_vl)) \
            if not own_prefix and (self.cal_prefix or p_had_thr) and not self.adapter else None
        for attr, f, why in (("cal", cal, self.cal_foreign),
                             ("cal_prefix", self.cal_prefix_file, self.cal_prefix_foreign)):
            if why:
                if strict_cal:
                    raise SystemExit(f"{f}: {why} (--strict-calibration)")
                setattr(self, attr, {k: v for k, v in getattr(self, attr).items() if k not in UNVALIDATED_OUT})
                setattr(self, attr + "_unvalidated", why)
                print(f"basal: warning: {f.name}: {why}; automatic thresholds disabled for this reading", flush=True)
            elif (strict_cal and served_vl is not None and not self.adapter
                  and (getattr(self, attr) or getattr(self, attr + "_unvalidated"))
                  and not (attr == "cal" and own) and not (attr == "cal_prefix" and own_prefix)):
                vl_cal = getattr(self, attr) or (read_calibration(f) if f is not None and Path(f).exists() else {})
                vl_why = varloop_mismatch(vl_cal, served_vl, require_recorded=True)
                if vl_why:
                    raise SystemExit(f"{f}: {vl_why} (--strict-calibration)")
        self.temps = self.cal.get("temperature_per_prim", {})
        # --log-decisions (basal/decision_log.py: 0600, the serving configuration of every line, --log-requests) and the
        # audit sample of --review-sample
        self.log = decision_log.open_log(a.log_decisions) if a.log_decisions else None
        self.log_requests = bool(getattr(a, "log_requests", False))
        self.review_rate = getattr(a, "review_sample", None)
        self.review_key = decision_log.secret(getattr(a, "review_secret", None)) if self.review_rate else None
        # the calibration file this server applies, hashed; none (null) without one: load_calibration reads nothing
        # with --no-calibration or when the file does not exist
        applied = None if a.no_calibration or self.cal_file is None or not Path(self.cal_file).exists() else self.cal_file
        dual = (self.dual_reading, self.cal_prefix_file) if getattr(self, "dual", False) else None  # (its prefix file)
        self.log_serving = decision_log.serving(
            self.name, self.revision, self.adapter.identity if self.adapter else None, self.mode_label or a.mode,
            self.layout, self.orders, applied, dual, self.model_content) if self.log else None
        # GET /v1/models' serving_fields: what else makes this server's probabilities (decision rules' signature)
        self.cal_sha256, self.quant = decision_log.calibration_sha256(applied), (
            getattr(self.backend, "resolved_quant", None) or quant
        )
        # GET /v1/models' serving_numerics (provenance): the GPU and --graph-memory-gb
        self.gpu_name = torch.cuda.get_device_name() if torch.cuda.is_available() else None
        self.graph_memory_gb = getattr(a, "graph_memory_gb", None)
        self.cal_prefix_sha256 = decision_log.calibration_sha256(dual[1]) if dual and dual[1] is not None else None
        self.early_exit_default = self.engine_fields["early_exit_default"]  # (a request without "early_exit")
        self.deterministic = bool(a.deterministic)
        self.response_cache = response_cache(self, a)  # --response-cache-mb (None: off)
        self.chat_classify = getattr(a, "chat_classify", "off") == "on"  # POST /v1/chat/completions (basal/chat.py)
        self.letters = {}
        self.queue, self.max_batch, self.wait = asyncio.Queue(), a.max_batch, a.wait_ms / 1000
        self.window = a.batch_window_ms / 1000
        if a.deterministic:  # one queue entry (a whole request with SOAM) per forward
            self.max_batch, self.wait, self.window = 1, 0.0, 0.0
        self.one_request = one_request_of(kind, self.backend)
        why = one_request_refused(a, self.one_request)
        if why:
            raise SystemExit(why)
        self.overflow = getattr(a, "context_overflow", "refuse")  # a prompt over the context: truncate the state
        self.trunc_head = getattr(a, "truncate_head", 1 / 3)
        if not 0 <= self.trunc_head <= 1:
            raise SystemExit("--truncate-head must be between 0 and 1")
        self.backlog = None  # --scheduler on: long requests waiting for a main-lane call (schedule)
        if getattr(a, "scheduler", "off") in ("on", "auto") and kind == "graph" and not a.deterministic \
                and getattr(a, "long_lane", "off") != "on" and not self.one_request:
            self.backlog, self.sched_tokens, self.sched_rate = [], a.long_tokens, 1 / 30000
        self.long_lane_setup(kind, a)
        self.long_lane_signature = long_lane_signature(a, self.long_tokens)
        self.decision_rules = None
        entry = models_entry(self, served_mode(self, a)) if rules is not None or self.log_serving is not None else None
        if self.log_serving is not None:  # (the log's serving: the whole inference signature, every option resolved)
            self.log_serving["signature_sha256"] = decision_log.signature_sha256(
                decision_rules.inference_signature(entry))
        if rules is not None:  # (refused at start-up when fitted on another serving: SystemExit)
            check_rules_signature(rules, a.decision_rules, entry)
            self.decision_rules = rules
            print(f"basal: decision rules {rules.id} (experimental): {len(rules.rules)} rules, applied to the "
                  "questions that select one", flush=True)

    def long_lane_setup(self, kind, a):
        """--long-lane: requests whose longest prompt has more than --long-tokens tokens go to the long lane (on, or
        auto / eager where long_lane_auto_off allows one); the CUDA graph engine left without one by auto / eager keeps
        why in long_off, which the ready line names (long_lane_note)."""
        self.long_tokens = None
        mode = getattr(a, "long_lane", "off")
        why = getattr(getattr(self, "backend", None), "long_lane_refused", None)  # (GraphBackend: a looped model)
        if mode == "on":
            if kind != "graph":
                raise SystemExit("--long-lane needs the CUDA graph engine (fast, fast-nocompile, fp8, nvfp4)")
            if why:
                raise SystemExit(f"--long-lane on: not with {why}; serve it with --long-lane auto or off")
            self.long_lane(a.long_tokens, a.long_slice_ms / 1000, cuda=True, share=getattr(a, "long_share", 0.5))
        elif mode in ("auto", "eager") and kind == "graph":
            self.long_off = why or long_lane_auto_off(kind, a, self.two_way, self.gdn_graph)
            if self.long_off is None:
                self.long_lane(a.long_tokens, a.long_slice_ms / 1000, cuda=True, share=getattr(a, "long_share", 0.5))
                self.long_auto, self.long_fits_main = True, mode == "auto"

    def long_lane(self, tokens, slice_s, cuda=True, share=0.5):
        """Turn on the long lane: requests whose longest prompt has more than `tokens` tokens are answered by
        long_worker, the others batch in the main lane as before (LaneGate shares the GPU)."""
        self.long_tokens, self.gate = tokens, LaneGate(slice_s, cuda, share)
        self.long_entries, self.long_ready, self.long_rate = [], asyncio.Event(), 1 / 30000  # s per token, updated

    def jobs_for(self, q, question=None, options=None, perms=None, layout=None):
        """Prompts of one branch in every option order of the first pass (or in `perms`), in the served layout (or
        `layout`): [(perm, prompt, code ids)]."""
        question = q["question"] if question is None else question
        options = q["options"] if options is None else options
        k = len(options)
        if perms is None:
            n = orders_for(self.orders, k)
            perms = [list(range(k)), list(range(k))[::-1]][:n] if n <= 2 else option_orders(k, n)
        jobs = []
        for perm in perms:
            prompt = render(self.tok, q["state"], question, [options[c] for c in perm], q["lang"], self.fmt,
                            layout or q.get("layout") or getattr(self, "layout", "canonical"), q.get("header"))
            if getattr(self, "iso", False):  # its options go with it: the engine tokenizes it piece by piece
                prompt = OptionPrompt(prompt)
                prompt.options = [options[c] for c in perm]
            jobs.append((perm, prompt, self.code_ids(prompt, k)))
        return jobs

    def branch(self, i, bi, q, perms=None, layout=None):
        """Branch bi of question i -> (i, bi, perms, prompts, code ids)."""
        jobs = self.jobs_for(q, *q["branches"][bi], perms, layout)
        if any(ids is None for _, _, ids in jobs):
            raise ValueError("option letters are not single tokens for this tokenizer")
        return (i, bi, [j[0] for j in jobs], [j[1] for j in jobs], [j[2] for j in jobs])

    def encode(self, branches):
        """Tokenize the prompts of all branches at once (the engine takes the ids) -> (number of prompt tokens, the
        longest prompt of each branch)."""
        flat = [p for b in branches for p in b[3]]
        if getattr(self, "iso", False):  # isolated options: the pieces one by one, with their token counts
            toks = [option_tokens(self.tok, p, p.options, self.fmt) for p in flat]
        else:  # the part the prompts share (template and state) once, then each prompt's own tail; else each whole
            once = getattr(self, "once", None)
            toks = (once and tokens_once(self.tok, flat, once)) or self.tok(flat, add_special_tokens=False).input_ids
        longest, j = [], 0
        for b in branches:
            longest.append(max(map(len, toks[j: j + len(b[3])])))
            if not getattr(self.backend, "takes_text", False):  # Ollama takes the text and tokenizes it itself
                b[3][:] = toks[j: j + len(b[3])]
            j += len(b[3])
        return sum(map(len, toks)), longest

    def truncate_state(self, text, excess, ids=None):
        """--context-overflow truncate: the state without its middle, `excess` tokens (plus TRUNC_MARGIN for the marker
        and merges at the cuts) shorter: its first --truncate-head share of the kept tokens, TRUNC_MARK, the rest from
        its end. ids: the text's token ids, when an earlier round read them. -> (state, what was cut, the text's token
        ids, for the next round), state and cut None when too little of the state would be left."""
        if ids is None:
            ids = self.tok(text, add_special_tokens=False).input_ids
        keep = len(ids) - excess - self.TRUNC_MARGIN
        if keep < self.TRUNC_MARGIN:
            return None, None, ids
        head = int(round(keep * self.trunc_head))
        tail = keep - head
        state = self.tok.decode(ids[:head]) + self.TRUNC_MARK + (self.tok.decode(ids[-tail:]) if tail else "")
        return state, {"state_tokens": len(ids), "head_tokens": head, "tail_tokens": tail,
                       "dropped_tokens": len(ids) - keep, "head_share": self.trunc_head}, ids

    def check_chars(self, qs, branches):
        """--context-overflow refuse: a prompt of more characters than the context's tokens can stand for (token_chars
        each at most) is over the context however it is tokenized. It is refused as check_context refuses it, before
        anything is tokenized: 32 MiB of state took seconds of the preparation thread, ahead of every other long
        request, to be refused then."""
        limit, most = getattr(self, "context", None), getattr(self, "token_chars", None)
        if limit and most and getattr(self, "overflow", "refuse") == "refuse" and branches:
            self.check_context(qs, branches, [max(map(len, b[3])) for b in branches], chars=most)

    def check_context(self, qs, branches, longest, chars=None):
        """Every prompt must fit the context: one prompt is the state, one question (a branch) and its options, so
        with SOAM the state counts once plus the longest question. Too long -> HTTP 422 with the count and the limit.
        chars: longest counts characters, each token standing for at most that many (check_chars)."""
        limit = getattr(self, "context", None)
        if not limit or not longest:
            return
        cap = limit[0] if chars is None else limit[0] * chars
        i = max(range(len(longest)), key=longest.__getitem__)
        if longest[i] <= cap:
            return

        def message(j):
            q = qs[branches[j][0]]
            hint = "shorten the state, the question or the options"
            if q["type"] == "tool":
                hint = ("lower description_chars, give fewer tools, or shortlist the tools first (an embedding or "
                        "keyword prefilter to about 30-50)")
            if chars is not None:
                return (f"question {q['name']!r}: the prompt is {longest[j]} characters (state, question and options), "
                        f"more than the {limit[0]} tokens of {limit[1]} can hold ({chars} characters a token at most); "
                        f"{hint}")
            return (f"question {q['name']!r}: the prompt is {longest[j]} tokens (state, question and options), more "
                    f"than the {limit[0]} tokens of {limit[1]}; {hint}")
        e = RequestError(message(i))
        # (every question over the context, with the message of its longest prompt: "errors": "per_question" answers
        # each with its own)
        e.questions = {}
        for j in sorted(range(len(longest)), key=longest.__getitem__, reverse=True):
            if longest[j] > cap:
                q = qs[branches[j][0]]
                e.questions.setdefault(q["name"], message(j))
        raise e

    async def serve(self, body):
        """One client request (POST /v1/systemone, /v1/basal, /v1/decisions or an MCP tool call): decide, which admits
        it first. Counted as in flight from here to its answer or error (GET /health); beyond --max-requests in flight
        it is refused at once (Overloaded), and past --request-timeout it ends (TimedOut: its queued work is dropped,
        an engine call already running finishes). An HTTP request's place, taken before its body was read (Slot,
        ADMITTED), is taken over here with no second check."""
        slot = ADMITTED.get()
        if slot is not None and slot.held and slot.srv is self:
            slot.release()  # (and in flight at once: nothing runs in between)
        else:
            self.overloaded()
        self.in_flight += 1
        self.clients += 1
        try:
            timeout = getattr(self, "request_timeout", None)
            # ("errors", "trace": a client request's own fields; the request is decided as without them)
            own = isinstance(body, dict) and ("errors" in body or "trace" in body)
            deciding = self.respond(body) if own else self.decide(body)
            if timeout is None:
                return await deciding

            async def guarded():  # (a TimeoutError of the request's own work is no --request-timeout: it goes out as
                try:  # it came, a server error, not a 504)
                    return await deciding
                except (TimeoutError, asyncio.TimeoutError) as e:
                    raise _OwnTimeout() from e
            try:
                return await asyncio.wait_for(guarded(), timeout)
            except _OwnTimeout as e:
                raise e.__cause__ from None
            except asyncio.TimeoutError:
                raise TimedOut(f"no answer within this server's --request-timeout of {timeout:g} s") from None
        finally:
            self.in_flight -= 1
            self.clients -= 1

    async def respond(self, body):
        """A request with "errors" or "trace" (3.0), decided as without them: "errors" by decide_each, and "trace":
        true adds the response's "trace" (basal/trace.py: candidates, probabilities, threshold, action and reason per
        question), its answers unchanged."""
        want = body.get("trace", False)
        if not isinstance(want, bool):
            raise RequestError("trace must be true or false")
        rest = {k: v for k, v in body.items() if k != "trace"}
        tok = READING_CAL.set([None])
        try:
            if "errors" in rest:
                fn = getattr(self.decide_each, "__func__", self.decide_each)
                out = await (self.decide_each(rest, request=body) if fn is Server.decide_each
                             else self.decide_each(rest))
            else:
                fn = getattr(self.decide, "__func__", self.decide)
                out = await (self.decide(rest, request=body) if fn is Server.decide else self.decide(rest))
            if want and isinstance(rest.get("questions"), dict):
                from .trace import trace
                cur = READING_CAL.get()  # (a media request's reading has no calibration: {}, not this server's text one)
                cal = cur[0] if isinstance(cur, list) else cur
                out["trace"] = trace(rest["questions"], out["answers"], self.cal if cal is None else cal,
                                     getattr(self, "think_cal", None))
            return out
        finally:
            READING_CAL.reset(tok)

    async def decide_each(self, body, request=None):
        """A request with "errors" (3.0): "request" (the default) decides it as without the field, so one invalid
        question fails the whole request (422); "per_question" answers a question that would fail it with {"error",
        "code": "INVALID_REQUEST"} (the message of that 422) and the others as the same request without it does
        (HTTP 200; usage.errors names them). A valid request is decided once, as without the field. Only when it fails
        are its questions checked one by one, without the engine: each on its own fields over the request's state and
        fields (a check of the request itself, or a limit such as --max-branches or --max-prompt-mb, fails the request
        as before); a question whose ask_if / depends_on names one that failed fails too; the rest is then decided,
        and a question whose prompt is over the context is answered with its error as well."""
        mode = body.get("errors")
        if mode not in ("request", "per_question"):
            raise RequestError('errors must be "request" or "per_question"')
        logged_req = body if request is None else request
        rest, t0 = {k: v for k, v in body.items() if k != "errors"}, time.perf_counter()

        async def _decide(sub):
            fn = getattr(self.decide, "__func__", self.decide)
            if fn is Server.decide:
                return await self.decide(sub, request=logged_req)
            return await self.decide(sub)

        try:
            return await _decide(rest)
        except RequestError as e:
            if mode == "request" or not isinstance(rest.get("questions"), dict) or not rest["questions"]:
                raise
            first = e
        questions, bad, codes = rest["questions"], {}, {}  # (codes: the decision_rules_code of a refused selector)

        def gated_on_bad():  # (an ask_if / depends_on naming a question that failed: it fails too, transitively)
            # As passes over the questions in the request's order until none changes would find them, each naming the
            # first of its names that had failed when its pass reached it, without the passes: a question that fails
            # in pass p at position i, (p, i), makes a question at position j that names it fail in pass p if j > i,
            # else in pass p + 1 (the questions that had failed before: pass 0). Rescanning every question per pass
            # was quadratic in a chain of them (4,096 held the event loop for seconds).
            index = {n: i for i, n in enumerate(questions)}
            named_by = {}
            for name, q in questions.items():
                if name not in bad:
                    for x in gate_names(q):
                        named_by.setdefault(x, []).append(name)
            when = {n: (0, -1) for n in bad}
            heap = [(0, -1, n) for n in bad]
            heapq.heapify(heap)
            found = []
            while heap:
                p, i, x = heapq.heappop(heap)
                if when.get(x) != (p, i) or x in bad and p:
                    continue
                if p:
                    found.append(x)
                    bad[x] = None  # (its message below: the names that had failed before it)
                for n in named_by.get(x, ()):
                    if n in bad:
                        continue
                    t = (1 if not p else p if i < index[n] else p + 1, index[n])
                    if t < when.get(n, (math.inf, 0)):
                        when[n] = t
                        heapq.heappush(heap, (*t, n))
            for name in found:
                x = next(x for x in gate_names(questions[name]) if x in when and when[x] < when[name])
                bad[name] = f"question {name!r}: depends on question {x!r}, which has an error"

        # Question names become keys of answers and usage.errors in the UTF-8 JSON response; reject non-string or
        # lone-surrogate keys at the request level (HTTP 422) before per-question isolation.
        for k in questions:
            if not isinstance(k, str):
                raise RequestError('"questions" keys must be strings')
        check_json({"questions": {k: None for k in questions}})
        over = {n: m for n, m in (getattr(first, "questions", None) or {}).items() if n in questions}
        if over:  # every check before the engine passed, and these prompts are over the context (or their decision
            # rules were refused as the questions were read)
            bad.update(over)
            codes.update(getattr(first, "codes", None) or {})
            gated_on_bad()
        else:
            self.admit(dict(rest, questions={"q": {"type": "noul"}}))  # (the request's own checks: its error fails it)
            limit = getattr(self, "max_branches", MAX_BRANCHES)
            if sum(branch_count(q) if isinstance(q, dict) else 1 for q in questions.values()) > limit \
                    or sum(len(gate_names(q)) for q in questions.values()) > limit \
                    or len(questions) * len(_text(rest["state"])) > getattr(self, "max_prompt", MAX_PROMPT_MB * 2**20):
                raise first  # (over --max-branches, or a state per question over --max-prompt-mb: as a whole)
            small = {k: v for k, v in rest.items() if k not in ("questions", "media", "images")}
            if rest.get("media") is not None or rest.get("images") is not None:
                # The request's media passed its own checks above. A non-empty placeholder stands for it, so that a
                # question that does not take media (evidence, rank) fails on its own, as in a request without the others.
                kinds = getattr(self.backend, "media_kinds", None)
                media_kind = next(iter(kinds)) if kinds else "image"
                small["media"] = [{"type": media_kind, "data": ""}]
            # The request's own checks above read the state. A question that reads no text of it (not a task, not
            # rank) is checked over an empty state, which fails it exactly where the state does: walking the whole
            # state once per question held the event loop for seconds.
            bare = dict(small, state="")

            def fields_for(qs):
                return small if any(rank.is_rank(x) for x in qs.values()) else bare
            for name, q in questions.items():  # each question on its own fields (without its gates), over the state
                try:
                    self.admit(dict(fields_for({name: q}), questions={name: ungated(q)}))
                except RequestError as e:
                    bad[name] = str(e)
                    if getattr(e, "decision_rules_code", None):
                        codes[name] = e.decision_rules_code
            gated_on_bad()
            for name, q in questions.items():  # its gates, over the questions they name (names, values, types)
                if name not in bad and ("ask_if" in q or "depends_on" in q):
                    named = {x: ungated(questions[x]) for x in gate_names(q) if x in questions and x != name}
                    try:
                        self.admit(dict(fields_for({name: q, **named}), questions={name: q, **named}))
                    except RequestError as e:
                        bad[name] = str(e)
            gated_on_bad()
            if not bad:  # (no question of its own failed it: the request's error, as without the field)
                raise first
        out = None
        # the rest, again without the questions each pass found (prompts over the context, refused decision rules):
        # every pass but the last removes at least one question, so there are at most as many as questions
        left = {}
        for _ in range(len(questions) + 1):
            left = {n: q for n, q in questions.items() if n not in bad}
            if not left:
                break
            try:
                out = await _decide(dict(rest, questions=left))
                break
            except RequestError as e:
                over = {n: m for n, m in (getattr(e, "questions", None) or {}).items() if n in left}
                if not over:
                    raise
                bad.update(over)
                codes.update(getattr(e, "codes", None) or {})
                gated_on_bad()
        else:
            raise first
        if out is None:  # (every question failed)
            if rest.get("media") is not None or rest.get("images") is not None:
                pol = rest.get("early_exit")
                pol = None if pol is None else str(pol)
                media_req = dict(rest, questions={"q": {"type": "noul"}})
                if media_req.get("images") is not None:
                    media_req = dict(media_req, media=images_as_media(media_req["images"]))
                await asyncio.get_running_loop().run_in_executor(
                    self.prep_pool(), self.media_of, media_req, pol)
            out = {"model": self.name, "answers": {},
                   "usage": {"input_tokens": 0, "output_tokens": 0, "questions": 0, "branches": 0}}
        answers = out["answers"]
        out["answers"] = {n: {"error": bad[n], "code": "INVALID_REQUEST",
                              **({"decision_rules_code": codes[n]} if n in codes else {})} if n in bad else
                          answers.get(n) for n in questions}
        out["usage"]["errors"] = [n for n in questions if n in bad]
        out["usage"]["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)  # (every pass of the request)
        if not left and (self.log or getattr(self, "think_log", None)):
            self.log_served(body, logged_req, out["answers"], out, None, None)
        return out

    reading = 0  # requests whose body the HTTP routes are reading (not yet in flight)

    def overloaded(self, reading=0):
        """--max-requests: Overloaded when the client requests in flight and those whose body is being read (less
        `reading`, the caller's own) are at the cap. A rank question's own requests are in flight (GET /health) but not
        counted here: two rank requests filled a cap of 8 with theirs and a third client got 503; rank bounds them
        itself (rank.shared_gate: half the cap, all its requests together)."""
        if getattr(self, "worker_failure", None):
            raise EngineStalled(self.worker_failure)
        cap = getattr(self, "max_requests", MAX_REQUESTS)
        n = self.clients + self.reading - reading
        if n >= cap:
            raise Overloaded(f"this server has {n} requests in flight, the most it takes at once (--max-requests "
                             f"{cap}); retry later")

    def read_pool(self):
        """The threads that parse and check the long bodies of requests (request_json): off the event loop, and apart
        from the preparation thread, which can be tokenizing a long request for seconds."""
        if getattr(self, "_read_pool", None) is None:
            self._read_pool = ThreadPoolExecutor(2, thread_name_prefix="basal-read")
        return self._read_pool

    def prep_pool(self):
        """The thread that renders and tokenizes the prompts of long requests (and reads them against the context), so
        the event loop answers /health and admits other requests meanwhile; one thread: they are prepared in the order
        they come."""
        if getattr(self, "_prep_pool", None) is None:
            self._prep_pool = ThreadPoolExecutor(1, thread_name_prefix="basal-prep")
        return self._prep_pool

    async def in_prep(self, big, fn, *args):
        """fn(*args): a request's preparation; big (prompts over PREP_INLINE of text) in the preparation thread, so a
        long request does not hold the event loop for the seconds it takes, a short one at once (as before)."""
        if not big:
            return fn(*args)
        return await asyncio.get_running_loop().run_in_executor(self.prep_pool(), functools.partial(fn, *args))

    def check_prompts(self, qs):
        """--max-prompt-mb: the text of a request's prompts, counted before any is rendered (each prompt holds the
        state, its question and its options, once per option order of the first pass; the header layout: and the
        question list of its header) -> RequestError above it; else the count."""
        limit = getattr(self, "max_prompt", MAX_PROMPT_MB * 2**20)
        n = prompts = 0
        for q in qs:
            head = sum(map(len, q.get("header") or ()))
            for question, options in q["branches"]:
                k = orders_for(self.orders, len(options))
                prompts += k
                n += k * (len(q["state"]) + len(question) + sum(map(len, options)) + head)
        if n > limit:
            raise RequestError(f"the request's {prompts} prompts would hold {n / 2**20:.0f} MiB of text (each holds the "
                               f"state), more than this server's --max-prompt-mb {limit / 2**20:g}: shorten the state "
                               "or ask fewer questions / labels per request")
        return n

    def option_cap(self):
        """The most options a question can have here: the prompt format's (max_options), or fewer when the engine
        reads fewer option codes (max_codes: Ollama's 20). Rank shortlists are built within it."""
        cap = getattr(self.backend, "max_codes", None)
        return self.max_options if cap is None else min(self.max_options, cap)

    def admit(self, body):
        """Every check of a request that needs no engine work, in one place before any of it (media decoding,
        rendering, the queue), so an invalid request answers 422 before the engine runs, never after: the body's shape
        and JSON (check_json), early_exit, lang, media against this server, rank questions (rank.admit), every
        question read as to_items reads it (without the state), ask_if / depends_on, the engine's option cap and
        evidence. Server.decide admits every request it decides (rank's own requests too). -> (the request, its
        ask_if gates: ask_gates, read here once for decide; None for a rank request)."""
        max_branches = getattr(self, "max_branches", MAX_BRANCHES)
        check_body(body, max_branches)
        check_json(body, known=CHECKED.get())  # (the fields of a long body were checked as it was read)
        check_selectors(body)  # (decision rules: noul and score questions without media)
        pol = body.get("early_exit")
        if pol is not None:
            allowed = sorted(getattr(self.backend, "policies", {}))
            if str(pol) not in allowed:
                raise RequestError(f"early_exit={str(pol)!r} not available (server mode must be fast-exit); "
                                   f"allowed: {allowed}")
        if "facts" in body:
            raise RequestError('the "facts" option was removed in basal 3.0.5; compute derived values in your '
                               'application and include them in state')
        lang = body.get("lang")  # the prompt language when the text alone does not show it (a state that is only media)
        if lang is not None and lang not in ("pl", "en"):
            raise RequestError('lang must be "pl" or "en"')
        img_items = None
        if body.get("images") is not None:  # the alias of vLLM's structured-diffusion example
            if body.get("media") is not None:
                raise RequestError("give media or images, not both")
            img_items = images_as_media(body["images"])
        if body.get("media") is not None or img_items is not None:
            self.media_refused(body, pol)
            items = body["media"] if body.get("media") is not None else img_items
            if not isinstance(items, list) or not items:
                raise RequestError('media must be a non-empty list of {"type": "image" | "audio", "data": "<base64>"}')
            kinds = getattr(self.backend, "media_kinds", ())
            for i, m in enumerate(items):
                t = m.get("type") if isinstance(m, dict) else None
                if t not in ("image", "audio"):
                    raise RequestError(f'media {i}: type must be "image" or "audio"')
                if kinds and t not in kinds:
                    raise RequestError(f"media {i}: this model does not take {t} (it takes: {', '.join(kinds)})")
                if not isinstance(m.get("data"), str):
                    raise RequestError(f"media {i}: data must be a base64 string")
        if any(rank.is_rank(q) for q in body["questions"].values()):
            rank.admit(self, body)  # (its own requests are admitted as they are made)
            return body, None
        qs = to_items("", body["questions"], self.max_options, force_lang=lang or "en")  # (read, nothing rendered)
        # (the gates name question keys, noul's yes / no and score levels as the client gave them, never the state's
        # language or text: decide takes them from here, the check of a long chain no longer run twice)
        gates = ask_gates(body["questions"], qs)
        cap = getattr(self.backend, "max_codes", None)  # an engine that reads fewer option codes (Ollama: 20)
        for q in qs:
            if cap is not None and len(q["options"]) > cap:
                raise RequestError(f"question {q['name']!r}: {len(q['options'])} options, but "
                                   f"{type(self.backend).__name__} reads at most {cap} "
                                   f"({self.backend.max_codes_reason})")
        ev_q = [q for q in qs if body["questions"][q["name"]].get("evidence")]
        if ev_q:  # evidence spans: a head of this model, one per decision question
            if getattr(self, "two_way", False) or any(q.get("mode") == "prefix" for q in ev_q):
                raise RequestError("evidence is available only for a causal decision prompt")
            ev = getattr(self, "evidence", None)
            if not (ev and ev.available):
                raise RequestError("evidence is not available with --adapter (the evidence head was trained on the base "
                                   "model's states)" if getattr(self, "adapter", None) else
                                   "evidence is not available for this model (no evidence_head.pt)")
            for q in ev_q:
                if q["type"] == "multi" or q.get("multi"):
                    raise RequestError(f"question {q['name']!r}: evidence is not supported for multi")
        return body, gates

    def media_refused(self, body, pol):
        """A request with media that this server or the request's other fields rule out -> RequestError, before any
        media is decoded."""
        if not getattr(self.backend, "media_kinds", ()):
            raise RequestError("this server does not take media (basal-serve --mode eager or vllm with --media on, and "
                               "a model that has an image / audio encoder)")
        if pol is not None:
            raise RequestError("early_exit is not available with media")
        if any(q.get("evidence") for q in body["questions"].values() if isinstance(q, dict)):
            raise RequestError("evidence is not available with media")
        if getattr(self, "layout", "canonical") != "canonical":
            raise RequestError(f"images and audio are read in the canonical layout only (this server: --layout "
                               f"{self.layout})")

    def engine_started(self, tokens=0, futs=(), lane="main"):
        """An engine call of the main lane, or of the media lane (ask_media), starts (tokens: its requests' prompt
        tokens, a media call's prompts; futs: their futures, for --stall-s) -> its token for engine_done."""
        if self.calls_running is None:
            self.calls_running = {}
        token = object()
        self.calls_running[token] = time.perf_counter()
        self.watch(token, lane, tokens, futs)
        return token

    def engine_done(self, token, tokens=0, lane="main"):
        t0 = self.calls_running.pop(token, None)
        self.unwatch(token)
        if t0 is not None:
            dt = time.perf_counter() - t0
            self.engine_seconds += dt
            self.engine_calls_done += 1
            if tokens and lane == "media":  # (--stall-s auto: the expected time of a call; media: per prompt)
                self.media_rate = 0.8 * self.media_rate + 0.2 * dt / tokens
            elif tokens:  # (the main lane: the first measured call replaces the prior)
                self.call_rate = 0.8 * self.call_rate + 0.2 * dt / tokens if self.call_measured else dt / tokens
                self.call_measured = True

    def stall_limit(self, lane, tokens):
        """--stall-s: the seconds after which an engine call of `tokens` prompt tokens counts as stalled (None: never).
        auto: STALL_FACTOR times its expected time (tokens x the lane's measured seconds per token), at least
        STALL_FLOOR_S (a first compile, a long state on a slow GPU); a number S: /health answers 503 past S as before,
        and the call is failed at the larger of S and the auto limit. Before the first main-lane call ends, an engine
        other than the CUDA graph engine is expected at SLOW_PRIOR or slower."""
        if self.stall_s is None:
            return None
        rate = self.long_rate if lane == "long" else self.media_rate if lane == "media" else self.call_rate
        if lane == "main" and not self.call_measured and self.kind not in self.FAST_PRIOR_KINDS:
            rate = max(rate, self.SLOW_PRIOR)  # (the main lane only: media has its own per-prompt rate)
        auto = max(self.STALL_FLOOR_S, self.STALL_FACTOR * tokens * rate)
        return auto if self.stall_s == "auto" else max(float(self.stall_s), auto)

    def watch(self, token, lane, tokens, futs):
        if self.stall_s is None:
            return
        if self.watched is None:
            self.watched, self.stalled = {}, {}
        self.watched[token] = [time.perf_counter(), self.stall_limit(lane, tokens), list(futs), lane, tokens, False]

    def unwatch(self, token):
        w = (self.watched or {}).pop(token, None)
        if w is not None and self.stalled.get(w[3]) is token:  # a stalled call ended after all: serving again
            # (unless another stalled call of its lane still runs: the CUDA graph engine runs two calls at once)
            other = next((t for t, x in self.watched.items() if x[3] == w[3] and x[5]), None)
            if other is not None:
                self.stalled[w[3]] = other
                return
            del self.stalled[w[3]]
            if w[3] == "main" and getattr(self, "gate", None) is not None:
                self.gate.main_stall(False)
            print(f"basal: the stalled engine call ({w[3]} lane) ended after {time.perf_counter() - w[0]:.0f} s; "
                  "serving again", file=sys.stderr, flush=True)

    async def stall_watch(self):
        """--stall-s: an engine call past its limit (stall_limit) is stalled, once per call (on_stall)."""
        while True:
            await asyncio.sleep(self.STALL_POLL_S)
            now = time.perf_counter()
            for token, w in list((self.watched or {}).items()):
                if not w[5] and w[1] is not None and now - w[0] > w[1]:
                    w[5] = True
                    self.on_stall(token, w, now - w[0])

    def on_stall(self, token, w, seconds):
        """A stalled engine call (a hung GPU call, a deadlock): one line, every thread's stack on stderr; its requests and those waiting in its lane get 503 ENGINE_STALLED, and so do new ones of
        that lane while it runs (/health: 503 "stalled"); with --stall-exit on the server exits (STALL_EXIT), since a
        stuck engine thread cannot be stopped from Python, so that its supervisor starts it again."""
        t0, limit, futs, lane, tokens, _ = w
        self.stalls += 1
        self.stalled[lane] = token
        print(f"basal: an engine call ({lane} lane, {len(futs)} queue entries, {tokens} prompt tokens) has run "
              f"{seconds:.0f} s, past its limit of {limit:.0f} s (--stall-s): its requests and those waiting get 503 "
              f"ENGINE_STALLED{'; the server exits (--stall-exit on)' if self.stall_exit else ''}. Every thread's stack:",
              file=sys.stderr, flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        err = EngineStalled(f"the engine call serving this request has run {seconds:.0f} s, past its limit of "
                            f"{limit:.0f} s (--stall-s); retry on another server")
        _fail(futs, err)
        if lane == "long":
            _fail([e[2] for e in getattr(self, "long_entries", None) or ()], err)
            if getattr(self, "long_entries", None):
                self.long_entries.clear()
            if getattr(self, "gate", None) is not None:  # (a stalled long call never keeps the main lane waiting)
                self.gate.hold(False)
        elif lane == "media":  # the media requests waiting for the one media thread behind it
            _fail(list(self.media_futs or ()), err)
        else:
            drained = 0
            while not self.queue.empty():
                _fail([self.queue.get_nowait()[2]], err)
                drained += 1
            drained += len(getattr(self, "backlog", None) or ())
            _fail([x[0][2] for x in getattr(self, "backlog", None) or ()], err)
            if getattr(self, "backlog", None):
                self.backlog.clear()
            # the drained entries were counted pending in the lane gate (ask) and no engine call will count them done
            # (forward does for its own batch, the stalled call's included, when it ends); left pending, the long lane
            # waited at every slice for a main-lane call to end, and a long request alone on the server hung
            if drained and getattr(self, "gate", None) is not None:
                self.gate.main_dropped(drained)
            if getattr(self, "gate", None) is not None:  # (the stalled call's own entries stay pending until it ends)
                self.gate.main_stall(True)
        if self.stall_exit:
            sys.stdout.flush()
            sys.stderr.flush()
            hard_exit(self.STALL_EXIT)  # (os._exit, after the vLLM chat server's process group is killed: signals.py)

    def liveness(self):
        """-> (seconds the oldest engine call of the main lane or media now running has run, seconds the oldest request
        queued now has waited); 0 for none. A long-lane call is not counted: --stall-s S is the main lane's limit, and
        the long lane's calls are watched with their own (stall_watch)."""
        now = time.perf_counter()
        call = max((now - t for t in (self.calls_running or {}).values()), default=0.0)
        waited = max((now - w[1] for w in (self.waiting or {}).values() if w[0]), default=0.0)
        return call, waited

    def health(self):
        """GET /health -> (body, status): 200 {"status": "ok", running, queued}; 503 {"status": "stalled", ...} while
        an engine call is stalled (--stall-s auto, the default: past its limit, Server.stall_limit), and with --stall-s
        S also while one has run longer than S seconds (a hung GPU call: a router stops sending this replica requests
        until it answers 200 again). "reading": the requests whose body is being read, which hold a --max-requests
        place too (--body-timeout bounds how long)."""
        body = {"status": "ok", **self.load(), "reading": getattr(self, "reading", 0)}
        if getattr(self, "worker_failure", None):
            return dict(body, status="worker_failed", reason=self.worker_failure), 503
        long = self.lane_load()
        if long is not None:
            body["long"] = long
        stall = getattr(self, "stall_s", None)
        if stall is not None:
            call, _ = self.liveness()
            if self.stalled or stall != "auto" and call > stall:
                return dict(body, status="stalled", engine_call_s=round(call, 3)), 503
        return body, 200

    def load(self):
        """GET /health: "queued" = requests waiting for the engine (every queue entry of their current engine work
        still in the main queue, the --scheduler backlog or the --long-lane queue); "running" = the other requests in
        flight (in an engine call, or in the server's own work before and after it). running + queued = 0: idle."""
        return {"running": self.in_flight - self.queued, "queued": self.queued}

    def lane_load(self):
        """GET /health's "long" (2.8, a server with a long lane; None without one): the requests of "queued" that wait
        in the long lane's queue, and of "running" whose work is in a long-lane engine call. The main lane has the
        rest: a load balancer sees it free while only long states run."""
        if getattr(self, "long_tokens", None) is None:
            return None
        return {"running": self.long_running, "queued": self.long_queued}

    def started(self, entries):
        """Queue entries that go into an engine call: their requests are no longer queued (GET /health)."""
        for e in entries:
            wait = self.waiting.get(e[2]) if self.waiting else None
            if wait and wait[0]:
                wait[0] = False
                self.queued -= 1
                if wait[2] == "long":
                    self.long_queued -= 1
                    self.long_running += 1
                self.queue_seconds += time.perf_counter() - wait[1]

    async def ask(self, branches, pol, cut=None, lane="main", answered_lane=None):
        """Position probabilities of every prompt of every branch: [[probs per prompt] per branch]. cut: the number of
        tokens of the request's state prefix (the state cache's unit), passed to the engine with every entry. lane
        "long": the whole request is one entry of the long lane (--long-lane)."""
        if getattr(self, "worker_failure", None):
            raise EngineStalled(self.worker_failure)
        if self.stalled and self.stalled.get(lane) is not None:  # (--stall-s: its lane's engine call is stalled)
            raise EngineStalled(f"an engine call of this server's {lane} lane is stalled (--stall-s); retry on "
                                "another server")
        loop = asyncio.get_running_loop()
        # SOAM: the whole request is one queue entry (one packed row: state once, every branch after it);
        # otherwise one entry per branch (all option orders of one question share the prefix). A two-way model: one
        # entry, so the engine sees the request's record (its one-way fallback above max_record tokens)
        whole = self.soam or lane == "long" or getattr(self, "two_way", None)
        if isinstance(cut, dict):  # header groups (header_cuts): one entry (or one per branch) per group, its own cut
            k, parts = self.HEADER_K, {}
            for b in branches:
                parts.setdefault(b[0] // k, []).append(b)
            entries = [bs for bs in parts.values()] if whole else [[b] for b in branches]
            cuts = [cut[e[0][0] // k] for e in entries]
        else:
            entries = [branches] if whole else [[b] for b in branches]
            cuts = [cut] * len(entries)
        futs, wait = [], [True, time.perf_counter(), lane]  # this call waits (queued) until one of its entries starts an
        # engine call (and since when, and in which lane)
        if self.waiting is None:
            self.waiting = {}
        self.queued += 1
        if lane == "long":
            self.long_queued += 1
        if lane == "main" and getattr(self, "gate", None) is not None:
            self.gate.main_add(len(entries))
        for e, c in zip(entries, cuts):
            fut = loop.create_future()
            self.waiting[fut] = wait
            entry = ([p for b in e for p in b[3]], [x for b in e for x in b[4]], fut, pol, c)
            if lane == "long":
                lens = [len(p) for p in entry[0]]
                shared = c or 0  # the state once, then every prompt's own tokens
                self.long_entries.append(entry + (time.perf_counter(), shared + sum(n - shared for n in lens)))
                self.long_ready.set()
            else:
                await self.queue.put(entry)
            futs.append(fut)
        got = {}
        try:
            for e, fut in zip(entries, futs):
                res, j = await fut, 0
                for b in e:
                    got[id(b)] = res[j: j + len(b[3])]; j += len(b[3])
            outs = [got[id(b)] for b in branches]
        finally:
            for fut in futs:
                self.waiting.pop(fut, None)
                if not fut.done():  # cancelled, or another entry failed: its queued work is dropped (forward)
                    fut.cancel()
                elif not fut.cancelled():  # (read: the error of the engine call that failed this request's other
                    fut.exception()  # entries too is raised once, not logged again for each as never retrieved)
            if wait[0]:
                self.queued -= 1
                if wait[2] == "long":
                    self.long_queued -= 1
            elif wait[2] == "long":
                self.long_running -= 1
        target = answered_lane if answered_lane is not None else ANSWERED_LANE.get()
        if target is not None:
            target[0] = wait[2]
        return outs

    HEADER_K = HEADER_K  # most questions in a header, as the model was trained (a row lists itself and up to 3 others)

    def prepare(self, qs, media=False, forced_mode=None):
        """The reading of a request: a dual model's mode (--dual-reading auto: two-way for one question or with media,
        prefix + header for several; each question's "mode" and "layout"), then the header (set_header)."""
        if getattr(self, "dual", False):
            reading = getattr(self, "dual_reading", "auto")
            if forced_mode in ("prefix", "two-way"):
                mode = forced_mode
            else:
                mode = reading if reading != "auto" else "prefix" if len(qs) > 1 and not media else "two-way"
            if media:
                mode = "two-way"  # media are read in the canonical layout only
            for q in qs:
                q["mode"], q["layout"] = mode, self.prefix_layout if mode == "prefix" else "canonical"
            self.set_header(qs)
            if mode == "prefix" and qs and self.state_cut(qs[0]) is None:  # no state prefix to read both ways (an
                for q in qs:  # empty state): two-way, as a request of one question
                    q["mode"], q["layout"] = "two-way", "canonical"
                    q.pop("header", None)
            return
        self.set_header(qs)

    def set_header(self, qs):
        """The header layout: the request's questions in groups of HEADER_K in request order (question i in group
        i // HEADER_K); every question of a group lists the group's questions (each text once, a multi question's
        labels not one by one), so each question sees its own text in its header, as trained, and a group's prompts
        share one prefix (header_cuts: one state prefix per group)."""
        if ((qs[0].get("layout") if qs else None) or getattr(self, "layout", "canonical")) == "header":
            k = self.HEADER_K
            for g in range(0, len(qs), k):
                hdr = list(dict.fromkeys(q["question"] for q in qs[g: g + k]))
                for q in qs[g: g + k]:
                    q["header"] = hdr

    def header_cuts(self, qs, branches):
        """The engine cut of a request: cut_of its first question, or, with the header layout and more than HEADER_K
        questions, {group: cut} (one state prefix per header group; ask splits the request by group)."""
        if len(qs) > self.HEADER_K and qs[0].get("header") is not None:
            k = self.HEADER_K
            return {g // k: self.cut_of(qs[g], branches) for g in range(0, len(qs), k)}
        return self.cut_of(qs[0], branches)

    def cut_of(self, q, branches):
        """Where the engine's state cache cuts a request's prompts (None: no cut). --state-cache-gb: after the state.
        --prefix-cache: after the template prefix (chat template, system prompt, the user header up to the state) when
        everything below it is short (all prompts together at most the engine's PREFIX_SFX[-1] tokens past the
        prefix), unless the request's state is cached itself. A Qwen3.5 engine (one recurrent state per pass-2 row:
        below the cut it would read the state once per prompt) cuts single-prompt requests only."""
        if getattr(self, "prefix_bidir", None):  # (a dual model's two-way request: no cut, nothing cached)
            return None if q.get("mode") == "two-way" else self.state_cut(q)
        cache = getattr(self.backend, "state_cache", None)
        if cache is None:
            return None
        first = None  # the request's first prompt as encode tokenized it, with its question and option order
        b = branches[0]
        if (b[0] == 0 and not getattr(self, "iso", False) and not isinstance(b[3][0], str)
                and getattr(self, "layout", "canonical") == "canonical"):
            question, options = q["branches"][b[1]]
            first = (b[3][0], question, [options[c] for c in b[2][0]])
        cut = self.state_cut(q, first) if getattr(self, "states_cached", True) else None
        if getattr(self.backend, "prefix", False):
            if cut and cache.has(cache.key(branches[0][3][0][:cut])):
                return cut
            t = self.template_cut(q, branches[0][3][0])
            if t and sum(len(p) - t for b in branches for p in b[3]) <= self.backend.PREFIX_SFX[-1] and (
                    not getattr(self.backend, "row_per_leaf", False) or sum(len(b[3]) for b in branches) == 1):
                return t
        return cut

    def template_cut(self, q, ids):
        """Tokens of the template prefix of a question's prompts (everything before the state: chat template, system
        prompt and the user header "State:" / "Stan:"), checked against the prompt's token ids; None when not found."""
        head = FORMATS[self.fmt]["templates"][q["lang"]]["user"].split("{state}")[0]
        text = render(self.tok, q["state"], q["question"], q["options"], q["lang"], self.fmt)
        i = text.find(head + defang(self.tok, q["state"])) if q["state"] else -1  # as rendered (special tokens broken)
        if i < 0:
            return None
        memo = self.__dict__.setdefault("_template_ids", {})
        pre = memo.get(text[: i + len(head)])
        if pre is None:
            pre = memo[text[: i + len(head)]] = self.tok(text[: i + len(head)], add_special_tokens=False).input_ids
        n = len(pre)
        while n and list(ids[:n]) != pre[:n]:  # the last token merges with what follows: end earlier
            n -= 1
        return n or None

    def state_cut(self, q, first=None):
        """Tokens of the state prefix (chat template up to the end of the state) of a question's prompts, where the
        state cache keys a request; None when it cannot be found (the prompt does not contain the state as rendered).
        The state is found after the user message's header ("State:" / "Stan:"), not where its text first occurs (a
        short state can also be a word of the system prompt). first: (token ids, question, options) of one of the
        request's prompts as encode tokenized it; the cut does not depend on the question, so its ids stand for the
        whole prompt, and with tokenize-once only the state's last line is tokenized again: ids(text up to the end of
        the state) = ids(text up to its last newline before a non-space character), the head of the prompt's own ids,
        + the ids of the rest from that newline on without the newline's own (prompt.tokens_once's property). Without
        first, or where that property cannot be applied, the prefix is tokenized whole as before. The header layout:
        the head lists the request's questions (as rendered, special tokens broken)."""
        layout = q.get("layout") or getattr(self, "layout", "canonical")
        head = user_template(self.fmt, q["lang"], layout).split("{state}")[0].format(
            q=defang(self.tok, q["question"]),
            qs=header_block([defang(self.tok, x) for x in q.get("header") or [q["question"]]]))
        if first is None:
            text = render(self.tok, q["state"], q["question"], q["options"], q["lang"], self.fmt, layout,
                          q.get("header"))
            full = None
        else:
            full, question, options = first
            text = render(self.tok, q["state"], question, options, q["lang"], self.fmt, layout, q.get("header"))
        shown = defang(self.tok, q["state"])  # the state as rendered (special tokens broken)
        i = text.find(head + shown) if q["state"] else -1
        if i < 0:
            return None
        end = i + len(head) + len(shown)
        if full is None:
            full = self.tok(text, add_special_tokens=False).input_ids
        else:
            n = self._spliced_cut(text, end, full)
            if n is not None:
                return n or None
        pre = self.tok(text[:end], add_special_tokens=False).input_ids
        while pre and full[: len(pre)] != pre:  # the last token merges with what follows: end one token earlier
            pre = pre[:-1]
        return len(pre) or None

    def _spliced_cut(self, text, end, full):
        """state_cut's length from full (the prompt's ids) and the ids of the text from the state's last newline on,
        or None where tokenize-once's property does not hold here (no such newline, or tails that do not start with the
        newline's ids)."""
        nl = getattr(self, "once", None)
        c = text.rfind("\n", 0, end - 1) if nl else -1  # the last newline before a character that is not whitespace
        while c >= 0 and text[c + 1].isspace():
            c = text.rfind("\n", 0, c)
        if c < 0:
            return None
        tail, rest = self.tok([text[c:end], text[c:]], add_special_tokens=False).input_ids
        k = len(full) - len(rest) + len(nl)  # full = ids(text[:c + 1]) + rest without the newline's own ids
        if tail[: len(nl)] != nl or rest[: len(nl)] != nl or k < 0 or full[k:] != rest[len(nl):]:
            return None
        tail = tail[len(nl):]
        n = 0
        while n < len(tail) and k + n < len(full) and tail[n] == full[k + n]:
            n += 1
        return k + n

    def uncertain(self, q, perms, outs):
        """--orders auto: does a branch get its second option order? Yes/no branches (noul, multi labels, act on a
        yes/no question) when P(true) is inside the band, the others when the top probability is below tau (both on
        the calibrated first-order probabilities)."""
        t = "noul" if q["type"] == "multi" else q.get("base", q["type"])
        p = self.canonical(t, perms, outs, q)
        if t == "noul":
            return self.band[0] <= p[0] <= self.band[1]
        return max(p) < self.tau

    def code_ids(self, prompt, k):
        """Option code ids at the answer position. They depend only on the number of options, so the ids of all codes of
        the format are computed once (first prompt) and sliced; per k if one of them is not a single token."""
        if k not in self.letters:
            if "all" not in self.letters:
                self.letters["all"] = letter_ids(self.tok, prompt, self.max_options, self.fmt)
            full = self.letters["all"]
            self.letters[k] = full[:k] if full else letter_ids(self.tok, prompt, k, self.fmt)
        return self.letters[k]

    async def worker(self):
        loop = asyncio.get_running_loop()
        # the queue of this loop (a server decided in process under several asyncio.run: a queue bound to an earlier
        # loop would fail its first wait here and leave every request waiting; its entries move to the new one)
        if getattr(self.queue, "_loop", None) not in (None, loop):
            old, self.queue = self.queue, asyncio.Queue()
            while not old.empty():
                self.queue.put_nowait(old.get_nowait())
        gate = getattr(self, "gate", None)
        if gate is not None and not (getattr(self, "stalled", None) or {}).get("main"):
            gate.main_stall(False)
        # engine calls in flight: 2 for the CUDA graph engine (one call's host work overlaps the other's forwards)
        slots = asyncio.Semaphore(len(self.lanes) if getattr(self, "lanes", None)
                                  else max(1, getattr(self.backend, "inflight", 1)))
        watch = loop.create_task(self.stall_watch()) if self.stall_s is not None else None  # (--stall-s)
        try:
            await self._work(loop, slots)
        finally:
            if watch is not None:
                watch.cancel()
            if gate is not None:
                gate.main_stall(True)

    async def _work(self, loop, slots):
        last = 1  # queue entries in the previous call
        gate = getattr(self, "gate", None)
        running = set()  # (the engine calls' tasks: the event loop keeps only a weak reference to a task)
        while True:
            await slots.acquire()
            if gate is not None:  # (--long-lane: a long request that has waited MAX_WAIT_S has the GPU first; checked
                await gate.main_turn()  # after the slot, since the hold may begin while this lane waits for one)
            if getattr(self, "one_request", False):  # (no --scheduler backlog with it: one_request_refused)
                first = await self.queue.get()
                if gate is not None:
                    await gate.main_turn()
                task = loop.create_task(self.forward([first] + self.same_request(first), slots))
                running.add(task)
                task.add_done_callback(running.discard)
                continue
            # with the scheduler and long requests waiting, the call starts without waiting for a new request
            # and reserves a slot so steady short traffic cannot starve the backlog
            has_backlog = bool(getattr(self, "backlog", None))
            batch = [] if has_backlog else [await self.queue.get()]
            room = self.max_batch - (1 if has_backlog else 0)
            # adaptive batching: take everything already waiting (requests queue up while the GPU is busy). An idle
            # server answers immediately; under load (the previous call had several requests) it waits up to
            # --batch-window-ms for as many as before, since concurrent clients send their next requests right after
            # their answers and would otherwise be split into a small and a large forward. --wait-ms > 0: always wait.
            while len(batch) < room and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            window = getattr(self, "window", 0.0) if last > 1 else 0.0
            t_end = loop.time() + max(self.wait, window)
            while len(batch) < room and (self.wait > 0 or len(batch) < last):
                left = t_end - loop.time()
                if left <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), left))
                except asyncio.TimeoutError:
                    break
            if gate is not None:
                await gate.main_turn()
            if getattr(self, "backlog", None) is not None:
                batch = self.schedule(batch)
            last = max(1, len(batch))
            task = loop.create_task(self.forward(batch, slots))
            running.add(task)
            task.add_done_callback(running.discard)

    def same_request(self, first):
        """The queued entries of first's request, at most --max-batch with it (one_request: ask() queues a request's
        entries together, before the worker runs, so they are all there); the other entries stay queued, in order."""
        key = (self.waiting or {}).get(first[2])
        same, rest = [], []
        while not self.queue.empty():
            e = self.queue.get_nowait()
            mine = key is not None and (self.waiting or {}).get(e[2]) is key and len(same) + 1 < self.max_batch
            (same if mine else rest).append(e)
        for e in rest:
            self.queue.put_nowait(e)
        return same

    def schedule(self, entries):
        """--scheduler on: the queue entries of the next engine call. Short requests (longest prompt at most
        --long-tokens) go into the call at once; long ones wait in the backlog and join calls in HRRN order (response
        ratio (waiting + expected service) / expected service: shorter long requests first, and one that has waited
        long enough before shorter ones), at most SCHED_CALL_TOKENS of them per call (at least one). A short request
        then waits behind at most one call's bounded long work instead of every long request queued before it."""
        def alive(entry):
            return entry[2] is None or not entry[2].done()
        before = len(self.backlog) + len(entries)
        self.backlog = [row for row in self.backlog if alive(row[0])]
        entries = [entry for entry in entries if alive(entry)]
        dropped = before - len(self.backlog) - len(entries)
        if dropped and getattr(self, "gate", None) is not None:
            self.gate.main_dropped(dropped)
        now = time.perf_counter()
        call = []
        for e in entries:
            n = max(map(len, e[0]), default=0)
            if n > self.sched_tokens:
                self.backlog.append((e, now, n))
            else:
                call.append(e)
        if self.backlog:
            rate = self.sched_rate
            self.backlog.sort(key=lambda x: ((now - x[1]) / (x[2] * rate) + 1, -x[2]), reverse=True)
            budget, keep = self.SCHED_CALL_TOKENS, []
            for x in self.backlog:
                if len(call) < self.max_batch and (budget == self.SCHED_CALL_TOKENS or x[2] <= budget):
                    call.append(x[0])
                    budget -= x[2]
                else:
                    keep.append(x)
            self.backlog = keep
        return call

    async def long_worker(self):
        """The long lane (--long-lane): up to LONG_BATCH requests per engine call, the waiting ones with the highest
        response ratios first ((waiting time + expected service time) / expected service time, HRRN: shorter long
        requests go first, and one that has waited long enough goes before shorter ones). Its engine call (run_long) runs in a thread of its own
        and gives the GPU to the main lane between decoder layers (LaneGate)."""
        loop = asyncio.get_running_loop()
        pool = ThreadPoolExecutor(1, thread_name_prefix="basal-long-lane")
        self.long_ready = asyncio.Event()  # bound to this loop
        if self.long_entries:
            self.long_ready.set()
        try:
            while True:
                await self.long_ready.wait()
                self.long_entries[:] = [e for e in self.long_entries if not e[2].done()]  # (cancelled: dropped)
                if self.long_failed:  # (--long-lane auto after its engine call failed: the main lane answers them)
                    self.long_to_main(self.long_entries)
                    self.long_entries.clear()
                if not self.long_entries:
                    self.long_ready.clear()
                    continue
                now, rate = time.perf_counter(), self.long_rate
                order = sorted(self.long_entries, key=lambda e: ((now - e[5]) / (e[6] * rate) + 1, -e[6]), reverse=True)
                batch, total = [], 0  # the highest response ratios first, up to LONG_BATCH requests / LONG_BATCH_TOKENS
                for e in order:
                    if batch and (len(batch) >= self.LONG_BATCH or total + e[6] > self.LONG_BATCH_TOKENS
                                  or e[3] != batch[0][3]):
                        continue
                    batch.append(e)
                    total += e[6]
                for e in batch:
                    self.long_entries.remove(e)
                self.started(batch)
                if not self.long_entries:
                    self.long_ready.clear()
                groups = [(e[0], e[1]) + ((e[4],) if e[4] else ()) for e in batch]
                t0 = time.perf_counter()
                self.gate.start()
                call = object()
                self.watch(call, "long", total, [e[2] for e in batch])  # (--stall-s)
                # a bounded wait: once a long request (of this call, or one still waiting for the lane) has waited
                # MAX_WAIT_S, this call holds the GPU until it ends (LaneGate)
                age = t0 - min(e[5] for e in batch + self.long_entries)
                timer = None
                if age >= self.gate.MAX_WAIT_S:
                    self.gate.hold(True)
                else:
                    timer = loop.call_later(self.gate.MAX_WAIT_S - age, self.gate.hold, True)
                try:
                    out = await loop.run_in_executor(pool, functools.partial(self.backend.run_long, groups, batch[0][3],
                                                                             between=self.gate.between))
                    if len(out) != len(batch):
                        raise RuntimeError(f"long backend returned {len(out)} groups for {len(batch)} entries")
                    for e, o in zip(batch, out):
                        _answer(e[2], o)
                    self.long_rate = 0.8 * self.long_rate + 0.2 * (time.perf_counter() - t0) / max(total, 1)
                except Exception as ex:  # noqa: BLE001
                    if out_of_memory(ex):  # the main lane retries a state that does not fit in chunks (_tree_hidden)
                        self.long_oom(batch, ex)
                    elif self.long_auto:  # the default's long lane must not fail requests that the main lane answers:
                        self.long_to_main(batch, ex)  # they, and later ones, go there
                    else:
                        _fail([e[2] for e in batch], ex)
                finally:
                    if timer is not None:
                        timer.cancel()
                    self.gate.hold(False)
                    self.unwatch(call)
        finally:
            pool.shutdown(wait=False)

    long_ooms = 0  # --long-lane: engine calls of the long lane that ran out of GPU memory (their requests: main lane)

    def long_oom(self, batch, ex):
        """The long lane ran out of GPU memory (a long state beside the main lane's work: Gemma 4 31B, 33k tokens, an
        80 GB H100): its requests go to the main lane, which retries a state that does not fit in chunks, instead of
        failing with 503 (every such request did). The long lane stays on; the first time is logged in one line."""
        traceback.clear_frames(ex.__traceback__)  # (the failed forward's tensors, held by the error)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not self.long_ooms:
            print(f"basal: the long lane ran out of GPU memory ({str(ex)[:160]}); its requests go to the main lane, "
                  "which computes such states in chunks (logged once)", file=sys.stderr, flush=True)
        self.long_ooms += 1
        self.long_to_main(batch)

    def long_to_main(self, batch, ex=None):
        """--long-lane auto: its engine call failed (ex, not out of memory). Its requests go to the main queue, as
        without the long lane, and so do the long requests after them; the error is logged once, with its traceback."""
        if ex is not None and not self.long_failed:
            self.long_failed = True
            print(f"basal: the long lane failed ({type(ex).__name__}: {str(ex)[:300]}); long requests go to the main "
                  "lane from now on (--long-lane off does so from the start)", file=sys.stderr, flush=True)
            traceback.print_exception(type(ex), ex, ex.__traceback__, file=sys.stderr)
        live = [e[:5] for e in batch if not e[2].done()]
        self.gate.main_add(len(live))  # (the main lane's engine calls count them done)
        for e in live:
            wait = (self.waiting or {}).get(e[2])
            if wait and wait[2] == "long":
                if wait[0]:
                    self.long_queued -= 1
                else:
                    self.long_running -= 1
                    self.queued += 1
                    wait[0], wait[1] = True, time.perf_counter()
                wait[2] = "main"
            self.queue.put_nowait(e)

    def lane_of(self, branches, longest, cut):
        """--long-lane: a request whose longest prompt has more than --long-tokens tokens goes to the long lane, unless
        its state is in the state cache (then only its questions and options are computed, which is short work).
        --long-lane auto and eager: only while another client request is in flight. A request alone on the server (every
        request of a sequential client) goes to the main lane, so its answer is the one --long-lane off gives: the long
        lane's layered, uncompiled forward rounds differently in bf16 from the main lane's graphs. --long-lane auto
        (3.0): a long request that fits the main lane's graphs (fits_graphs) also stays there while no short request
        waits in the main queue (short_waiting), so it never waits in the long lane, one at a time and uncompiled,
        behind an idle main lane (2.8, now --long-lane eager: 8 clients answered half the decisions per second of one
        client, the main lane busy 13% of the time); the --scheduler backlog bounds its work per call."""
        n = max(longest, default=0)
        if getattr(self, "long_tokens", None) is None or n <= self.long_tokens:
            return "main"
        cache = getattr(self.backend, "state_cache", None)
        if cache is not None and cut and cache.has(cache.key(branches[0][3][0][:cut])):
            return "main"
        if self.long_auto and (self.clients <= 1 or self.long_failed):  # --long-lane auto: alone on the server
            return "main"
        if self.long_fits_main and self.fits_graphs(n) and not self.short_waiting():
            return "main"
        return "long"

    def fits_graphs(self, tokens):
        """Whether a prompt of `tokens` tokens runs in the main lane's graphs (the engine's longest plain graph; an
        engine without graphs: never)."""
        lens = getattr(self.backend, "PLAIN_LENS", None)
        return bool(lens) and tokens <= lens[-1]

    def short_waiting(self):
        """Whether a short request (longest prompt within --long-tokens) waits in the main queue now."""
        return any(max(map(len, e[0]), default=0) <= self.long_tokens for e in getattr(self.queue, "_queue", ()))

    async def forward(self, batch, slots):
        """One engine call for a batch of queue entries. A streaming engine answers every entry as soon as its forwards
        are read out, so its clients can send their next requests while the rest of the call still runs."""
        loop = asyncio.get_running_loop()
        t_call = time.perf_counter()
        if not batch:
            slots.release()
            return
        # (inside the try: an error before the engine call failed no request, and they waited forever)
        live, lanes, backend = list(batch), getattr(self, "lanes", None), None
        try:
            self.started(batch)
            live = [b for b in batch if not b[2].done()]  # (a cancelled request's entries cost the engine nothing)
            backend = self.free_lanes.pop() if lanes else self.backend  # (slots: never more calls than lanes)
            for pol in {b[3] for b in live}:  # requests with the same early-exit policy run together
                ix = [i for i, b in enumerate(live) if b[3] == pol]
                kw = {}
                if getattr(backend, "streams", False):
                    kw["done"] = lambda j, res, ix=ix: loop.call_soon_threadsafe(_answer, live[ix[j]][2], res)
                groups = []
                for i in ix:  # (prompts, code ids[, state prefix length for the state cache])
                    cut = live[i][4] if len(live[i]) > 4 else None
                    groups.append((live[i][0], live[i][1]) + ((cut,) if cut else ()))
                tokens = sum(entry_tokens(live[i]) for i in ix)
                call = self.engine_started(tokens, [b[2] for b in live if not b[2].done()])
                try:
                    out = await loop.run_in_executor(None, functools.partial(backend.run_shared, groups, pol, **kw))
                finally:
                    self.engine_done(call, tokens)
                if len(out) != len(ix):  # a short result must not leave requests waiting (zip would drop them)
                    raise RuntimeError(f"the engine returned {len(out)} results for {len(ix)} groups")
                for i, o in zip(ix, out):
                    _answer(live[i][2], o)
        except Exception as e:  # noqa: BLE001
            _fail([b[2] for b in live], e)
        finally:
            if lanes and backend is not None:
                self.free_lanes.append(backend)
            slots.release()
            if getattr(self, "gate", None) is not None:
                self.gate.main_done(len(batch), time.perf_counter() - t_call)
            if getattr(self, "backlog", None) is not None and live:  # seconds per prompt token, for the HRRN ratios
                tokens = sum(max(map(len, b[0]), default=0) for b in live)
                self.sched_rate = 0.8 * self.sched_rate + 0.2 * (time.perf_counter() - t_call) / max(tokens, 1)

    @staticmethod
    def order_mean(perms, outs):
        """Position probabilities of every option order -> their mean in the canonical order (a tensor)."""
        canon = []
        for perm, p_pos in zip(perms, outs):
            c = [0.0] * len(perm)
            for k, j in enumerate(perm):
                c[j] = p_pos[k]
            canon.append(c)
        return torch.tensor([sum(x) / len(canon) for x in zip(*canon)])

    def cal_of(self, q):
        """The calibration of a question's reading (its temperatures, certified thresholds, conformal levels, fitted
        fallback and task thresholds): a dual model's prefix reading has its own file."""
        if q is not None and q.get("mode") == "prefix" and getattr(self, "cal_prefix", None) is not None:
            return self.cal_prefix
        return self.cal

    def rules_for(self, qs, body):
        """{question name: decision_rules rule} of the request's questions that select a decision rule (their
        selectors checked by check_selectors), resolved on the questions as the request reads them (to_items over its
        state, so the schema hash takes the language the prompts do) and on the request's conditions (its effective
        early-exit policy, media and dual reading mode, decision_rules.request_conditions): builtin:argmax-v1 without
        a file, any other rule from --decision-rules. None when no question selects one: the request takes the path of
        before. DecisionRuleRefused (422) names every question refused, before any engine work."""
        sel = selectors(body["questions"])
        if not sel:
            return None
        reading = ("prefix" if any(q.get("mode") == "prefix" for q in qs) else "two-way") \
            if getattr(self, "dual", False) else None
        cond = decision_rules.request_conditions(body, getattr(self, "early_exit_default", None), reading=reading)
        rules, refused = {}, {}
        for q in qs:
            name = q["name"]
            if name in sel:
                try:
                    rules[name] = decision_rules.resolve(getattr(self, "decision_rules", None), sel[name], q, cond)
                except decision_rules.DecisionRulesError as e:  # (its message names the question)
                    refused[name] = (e.code, str(e))
        if refused:
            code, message = next(iter(refused.values()))
            raise DecisionRuleRefused(code, message, {n: m for n, (_, m) in refused.items()},
                                      {n: c for n, (c, _) in refused.items()})
        return rules

    def canonical(self, q_type, perms, outs, q=None):
        """Position probabilities of every option order -> mean in the canonical order, then the type temperature (of
        the question's reading, cal_of)."""
        p = self.order_mean(perms, outs)
        T = temperature(self.cal_of(q), q_type, len(p))  # calibrated temperature per question type (and option count)
        return temper(p, T).tolist()

    def combined(self, q_type, perms, outs, perms2, outs2, q=None):
        """--reread: the first and the second (state_twice, or the image at --reread-image tokens) readout -> one
        distribution, then the type temperature:
        the mean of their log-probabilities (renormalised), or the second read alone (--reread-combine second)."""
        p2 = self.order_mean(perms2, outs2)
        if self.reread_combine == "second":
            p = p2
        else:
            p = torch.softmax((self.order_mean(perms, outs).clamp_min(1e-12).log() + p2.clamp_min(1e-12).log()) / 2, -1)
        return temper(p, temperature(self.cal_of(q), q_type, len(p))).tolist()

    def to_reread(self, qs, branches, outs):
        """The branches --reread reads again: single-branch choice and yes / no questions whose calibrated top
        probability is below the threshold."""
        redo = []
        for j, (b, o) in enumerate(zip(branches, outs)):
            q = qs[b[0]]
            if q["type"] in ("choice", "noul") and not q.get("multi") and len(q["branches"]) == 1 \
                    and max(self.canonical(q["type"], b[2], o, q)) < self.reread:
                redo.append(j)
        return redo

    async def reread_image_pass(self, qs, branches, outs, m):
        """--reread-image B: a request with an image whose uncertain answers (to_reread) were read with fewer image
        tokens reads them again with every image at B soft tokens (canonical layout, the option orders read so far)
        -> ({branch index: (perms, position probabilities)}, prompt tokens, media tokens, longest per branch)."""
        if not m["images"] or m["max_soft_tokens"] >= self.reread_image:
            return {}, 0, 0, []
        redo = self.to_reread(qs, branches, outs)
        if not redo:
            return {}, 0, 0, []
        o2, n_tok, r_longest, n_media = await self.ask_media(qs, [branches[j] for j in redo],
                                                             dict(m, max_soft_tokens=self.reread_image))
        return {j: (branches[j][2], o) for j, o in zip(redo, o2)}, n_tok, n_media, r_longest

    def reread_branches(self, qs, branches, redo):
        """--reread: the branches redo (indices) in the state_twice layout -> (the indices whose prompts fit the
        context, their branches, their prompt tokens, longest per branch). The state comes twice, so a branch whose
        first prompt fit can be over the context here: it keeps its first answer (it was sent to the engine over the
        context)."""
        def build(js):
            return [self.branch(branches[j][0], branches[j][1], qs[branches[j][0]], list(branches[j][2]), "state_twice")
                    for j in js]
        again = build(redo)
        n_tok, longest = self.encode(again)
        limit = getattr(self, "context", None)
        if limit and max(longest, default=0) > limit[0]:  # (rare: built again without them, for their token count)
            redo = [j for j, n in zip(redo, longest) if n <= limit[0]]
            again = build(redo)
            n_tok, longest = self.encode(again) if again else (0, [])
        return redo, again, n_tok, longest

    async def reread_pass(self, qs, branches, outs, longest, pol, lane, big=False):
        """--reread T: the single-branch choice and yes / no questions of a request whose longest prompt has at most
        --reread-max-tokens tokens and whose calibrated top probability is below T, read again in the state_twice
        layout (in the option orders read so far) -> ({branch index: (perms, position probabilities)}, prompt tokens,
        longest per branch)."""
        if max(longest, default=0) > self.reread_max:
            return {}, 0, []
        redo = self.to_reread(qs, branches, outs)
        if not redo:
            return {}, 0, []
        redo, again, n_tok, r_longest = await self.in_prep(big, self.reread_branches, qs, branches, redo)
        if not again:
            return {}, 0, []
        o2 = await self.ask(again, pol, None, lane)  # (no state-cache cut: the state comes twice)
        return {j: (b2[2], o) for j, b2, o in zip(redo, again, o2)}, n_tok, r_longest

    async def decide(self, body, log=True, review=None, part=None, request=None, _dual_mode=None):
        """A request's response. log: write its line of --log-decisions (False: a task's second round, whose decisions
        go on the client request's line; one line per request the server is sent). review: the client request's
        draw (decision_log.review_of) for a request a rank question sends, else drawn here; part: such a request's
        place in the rank question ({"question", "step", ...}), on its log line."""
        t0 = time.perf_counter()
        orig = body
        logged_req = orig if request is None else request
        body, gates = self.admit(body)  # (every check that needs no engine work, before any)
        media_selectors(body)  # (decision rules: refused per question with media, before it is decoded)
        rate = getattr(self, "review_rate", None)  # --review-sample (basal/decision_log.py), and the log's ids
        # (the think server's log is its think_log: its rank requests take this draw and these ids too)
        if review is None and log and (self.log or getattr(self, "think_log", None) or rate):
            review = decision_log.review_of(logged_req, REQUEST_ID.get(), rate, getattr(self, "review_key", None),
                                            self.request_sha256(logged_req) if rate else None)
        if any(rank.is_rank(q) for q in body["questions"].values()):  # ranking beyond 255 options (basal/rank.py)
            out = await rank.decide(self, body, review)  # (its requests take this request's draw)
            self.mark_review(out, review, orig["questions"])
            return decisions_last(out)
        pol = body.get("early_exit")
        pol = None if pol is None else str(pol)
        state = body["state"]
        if body.get("images") is not None:  # the alias of vLLM's structured-diffusion example
            body = dict(body, media=images_as_media(body["images"]))
        # (a request with media is decoded off the event loop; without, media_of is None at once)
        m = self.media_of(body, pol) if body.get("media") is None else \
            await asyncio.get_running_loop().run_in_executor(self.prep_pool(), self.media_of, body, pol)
        qs = to_items(state, body["questions"], self.max_options, force_lang=body.get("lang"))
        if _dual_mode is not None:
            self.prepare(qs, m is not None, forced_mode=_dual_mode)
        else:
            self.prepare(qs, m is not None)  # (a dual model's reading of the request; the header layout's question list)
        rules = self.rules_for(qs, body)  # (decision rules: read with the questions and dual reading, before the engine)
        for q in qs:  # (the fitted fallback thresholds of that reading's calibration)
            stored_fallback(self.cal_of(q) if m is None else {}, q)
        if log and part is None:  # (not a task's second round or a rank sub-request: the trace reads the client's reading)
            cal = self.cal_of(qs[0] if qs else None) if m is None else {}
            box = READING_CAL.get()
            if isinstance(box, list):
                box[0] = cal
            else:
                READING_CAL.set(cal)
        big = self.check_prompts(qs) > PREP_INLINE  # (counted before any prompt is rendered)
        orig_state = qs[0]["state"] if qs else ""
        orig_langs = {q["name"]: q["lang"] for q in qs}
        truncation, cut, lane, n_media = None, None, "main", 0
        if m is not None:  # media: one forward per prompt (eager) or one vLLM call per request; no queue or truncation
            branches = await self.in_prep(big, self.branches_of, qs)
            outs, n_tok, longest, n_media = await self.ask_media(qs, branches, m)
        else:
            qs, branches, outs, n_tok, longest, truncation, cut, lane = await self.ask_text(
                body, qs, None, pol, big, forced_mode=_dual_mode)
        all_longest = list(longest)
        second = []
        if self.orders == "auto":  # the reversed option order, only for the branches that are uncertain in order 1
            redo = [j for j, (b, o) in enumerate(zip(branches, outs)) if self.uncertain(qs[b[0]], b[2], o)]
            if redo:
                second, n2, long2 = await self.in_prep(big, self.second_order, qs, branches, redo, m is None)
                if m is not None:
                    o2, n2, long2, nm2 = await self.ask_media(qs, second, m)
                    n_tok, n_media = n_tok + n2, n_media + nm2
                else:
                    limit = getattr(self, "context", None)
                    if limit and max(long2, default=0) > limit[0]:
                        if getattr(self, "overflow", "refuse") == "truncate":
                            prev_excess = (truncation["dropped_tokens"] - self.TRUNC_MARGIN) if truncation else 0
                            initial_excess = max(0, prev_excess) + (max(long2) - limit[0])
                            rebuilt = await self.in_prep(
                                big, self.prepare_second_truncation, body, orig_state, orig_langs, initial_excess,
                                _dual_mode,
                            )
                            if rebuilt is None:
                                self.check_context(qs, second, long2)
                            qs, branches, second_all, n1_t, longest, long2_all, truncation, cut = rebuilt
                            lane = self.lane_of(branches, longest, cut[0] if isinstance(cut, dict) else cut)
                            answered = [lane]
                            tok_lane = ANSWERED_LANE.set(answered)
                            try:
                                outs = await self.ask(branches, pol, cut, lane)
                            finally:
                                ANSWERED_LANE.reset(tok_lane)
                            lane = answered[0]
                            if lane == "long" and getattr(self, "long_failed", False):
                                lane = "main"
                            n_tok += n1_t
                            all_longest = list(longest)
                            redo = [j for j, (b, o) in enumerate(zip(branches, outs))
                                    if self.uncertain(qs[b[0]], b[2], o)]
                            if redo:
                                second = [second_all[j] for j in redo]
                                long2 = [long2_all[j] for j in redo]
                                n_tok += sum(long2)
                                o2 = await self.ask(second, pol, cut, lane)
                            else:
                                second, long2, o2 = [], [], []
                        else:
                            self.check_context(qs, second, long2)
                    else:
                        n_tok += n2
                        o2 = await self.ask(second, pol, cut, lane)
                all_longest.extend(long2)
                for j, b2, o in zip(redo, second, o2):
                    for k in (2, 3, 4):  # its permutation with its prompt and code ids: --reread-image reads each order
                        branches[j][k].extend(b2[k])
                    outs[j] = outs[j] + o
        reread = None
        if getattr(self, "reread", None) is not None and m is None:  # a second read of the uncertain short answers
            reread, n2, r_long = await self.reread_pass(qs, branches, outs, longest, pol, lane, big)
            n_tok += n2
            all_longest.extend(r_long)
        elif getattr(self, "reread_image", None) is not None and m is not None:  # ... with the image at more tokens
            reread, n2, nm2, r_long = await self.reread_image_pass(qs, branches, outs, m)
            n_tok, n_media = n_tok + n2, n_media + nm2
            all_longest.extend(r_long)
        out = await self.assemble(body, qs, branches, outs, m, n_tok, n_media, all_longest, second, truncation, lane, t0,
                                  reread, rules)
        decisions = dict(out["answers"])
        out = await self.second_readout(orig, out, qs, log)
        if gates:  # (after a second readout: the gates read the answers the request gets)
            skipped = skip_answers(out["answers"], gates, qs)
            if skipped:
                out["usage"]["skipped"] = skipped
        if log:  # (after ask_if: a question the client gets as null is logged null)
            self.log_served(body, logged_req, decisions, out, review, part)
        self.mark_review(out, review, orig["questions"])
        return decisions_last(out)

    def log_served(self, body, request, decisions, out, review, part):
        """--log-decisions: the request's line, once its answers are final (ask_if decided): its decisions, those of a
        question ask_if skipped null, with the client request's draw and ids (review) and, for a request of a rank
        question, its part. The think server logs its served answers instead (ThinkServer.log_served)."""
        if not self.log:
            return
        skipped = set(out["usage"].get("skipped") or ())
        if skipped:
            decisions = {k: None if k in skipped else a for k, a in decisions.items()}
        self.log_decision(body, {"answers": decisions}, review, request, part)

    @staticmethod
    def mark_review(out, review, questions):
        """--review-sample: a drawn request's automated answers go to a person ("review": true); its deferred ones go
        anyway (decision_log.deferred, with each answer's question)."""
        if review is not None and review["in"]:
            for name, a in out["answers"].items():
                if isinstance(a, dict) and not decision_log.deferred(a, questions.get(name)):
                    a["review"] = True

    async def second_readout(self, body, out, qs, log=True):
        """The answers of a request after its readout, before ask_if decides which are skipped: as they are here; the
        think server (basal/think.py) reads its routed questions again (its log line: log_served, after ask_if).
        qs: the questions as the readout read them (to_items over the state it saw, task questions expanded)."""
        return out

    @reads_request
    def media_of(self, body, pol):
        """The request's media decoded (basal/media.py), or None without media."""
        if body.get("media") is None:
            return None
        from .media import decode, detail_tokens
        kinds = getattr(self.backend, "media_kinds", ())
        self.media_refused(body, pol)  # (admitted already: a request decided without Server.admit)
        soft = detail_tokens(body.get("detail", "default"))
        images, audio, order = decode(body["media"], kinds, getattr(self.backend, "max_audio_s", None))
        return dict(images=images, audio=audio, kinds=order, max_soft_tokens=soft, detail=body.get("detail", "default"))

    def media_pool(self):
        """The thread of the engine's media calls: the engines read one media request at a time (a lock), so requests
        waiting for it wait here, never in the default executor's threads, which the text batches need."""
        if getattr(self, "_media_pool", None) is None:
            self._media_pool = ThreadPoolExecutor(1, thread_name_prefix="basal-media")
        return self._media_pool

    async def ask_media(self, qs, branches, m):
        """Position probabilities of every prompt of every branch, with the request's media -> (outs, prompt tokens,
        the longest prompt of each branch, media tokens). The engine call is a media-lane call (engine_started): counted
        in the engine-call metrics and, with --stall-s, watched from when it starts in the media thread; a stalled one
        fails its request and those waiting for the thread, and new media requests get 503 while it runs."""
        if self.stalled and self.stalled.get("media") is not None:
            raise EngineStalled("an engine call of this server's media lane is stalled (--stall-s); retry on another "
                                "server")
        msgs, ids, where = [], [], []
        for j, b in enumerate(branches):
            q = qs[b[0]]
            question, options = q["branches"][b[1]]
            for perm, lid in zip(b[2], b[4], strict=True):  # (a permutation without its code ids: refused, not dropped)
                msgs.append(media_messages(q["state"], question, [options[c] for c in perm], m["kinds"], q["lang"],
                                           self.fmt, self.tok))
                ids.append(lid)
                where.append(j)
        limit = getattr(self, "context", None)
        loop, call = asyncio.get_running_loop(), {}
        fut = loop.create_future()  # the request's answer: the call's result, or the stall watcher's 503
        if self.media_futs is None:
            self.media_futs = set()
        self.media_futs.add(fut)
        started = threading.Event()

        def start():  # (on the event loop: the watch starts when the call does, not while it waits for the thread)
            if not fut.done():
                call["token"] = self.engine_started(len(msgs), [fut], "media")
            started.set()

        def run():
            loop.call_soon_threadsafe(start)
            while not started.wait(1.0):  # (a loop that stopped before start ran, at shutdown: no wait for ever, which
                if loop.is_closed() or not loop.is_running():  # held the interpreter's exit joining this thread)
                    return None
            if "token" not in call:
                return None
            return self.backend.run_media(msgs, ids, m["images"], m["audio"], m["max_soft_tokens"],
                                          limit[0] if limit else None)

        def ended(f):  # the call ended (after a stall too): its watch and metrics, then the answer if still awaited
            if "token" in call:
                self.engine_done(call["token"], len(msgs), "media")
            if fut.done():
                if not f.cancelled():
                    f.exception()  # consume a backend failure after the caller has left
                return
            if f.cancelled():
                fut.cancel()
            elif f.exception() is not None:
                fut.set_exception(f.exception())
            else:
                fut.set_result(f.result())
        job = self.media_pool().submit(run)
        asyncio.wrap_future(job).add_done_callback(ended)
        try:
            res = await fut
        finally:
            job.cancel()  # only queued calls can be cancelled; a running call keeps its watcher
            self.media_futs.discard(fut)
        outs, longest = [[] for _ in branches], [0] * len(branches)
        for j, (p, n, _) in zip(where, res):
            outs[j].append(p)
            longest[j] = max(longest[j], n)
        return outs, sum(n for _, n, _ in res), longest, sum(nm for _, _, nm in res)

    def branches_of(self, qs):
        """(question index, branch index, perms, prompts, code ids): every branch in the first pass's option orders."""
        return [self.branch(i, bi, q) for i, q in enumerate(qs) for bi in range(len(q["branches"]))]

    def second_order(self, qs, branches, redo, text=True):
        """--orders auto: the branches redo (indices) in the reversed option order -> (branches, their prompt tokens:
        tokenized for the text path, 0 for media, longest per branch)."""
        second = [self.branch(branches[j][0], branches[j][1], qs[branches[j][0]], [branches[j][2][0][::-1]])
                  for j in redo]
        if text:
            self.check_chars(qs, second)
            n_tok, longest = self.encode(second)
            return second, n_tok, longest
        return second, 0, []

    def prepare_second_truncation(self, body, orig_state, langs, initial_excess, forced_mode=None):
        """--orders auto with --context-overflow truncate: when a reversed second-order prompt exceeds the context
        cap, truncate the original state so both order 1 and its reversed order fit the context for every branch."""
        limit, excess, ids, truncation = getattr(self, "context", None), initial_excess, None, None
        qs = branches = second_all = None
        n1, long1, long2 = 0, [], []
        for _ in range(3):
            state, t, ids = self.truncate_state(orig_state, excess, ids)
            if t is None:
                break
            truncation = t
            qs = to_items(state, body["questions"], self.max_options, force_lang=body.get("lang"), langs=langs)
            for q in qs:
                q["lang"] = langs[q["name"]]
            if forced_mode is not None:
                self.prepare(qs, forced_mode=forced_mode)
            else:
                self.prepare(qs)
            for q in qs:
                stored_fallback(self.cal_of(q), q)
            branches = self.branches_of(qs)
            n1, long1 = self.encode(branches)
            second_all = [self.branch(b[0], b[1], qs[b[0]], [b[2][0][::-1]]) for b in branches]
            _, long2 = self.encode(second_all)
            over = max(max(long1, default=0), max(long2, default=0)) - limit[0]
            if over <= 0:
                break
            excess += over
        if truncation is None:
            return None
        if any(body["questions"][q["name"]].get("evidence") for q in qs):
            e = RequestError("evidence is not available for a state truncated to the context (shorten the state)")
            e.questions = {q["name"]: f"question {q['name']!r}: {e}" for q in qs
                           if body["questions"][q["name"]].get("evidence")}
            raise e
        self.check_context(qs, branches, long1)
        self.check_context(qs, second_all, long2)
        cut = self.header_cuts(qs, branches)
        return qs, branches, second_all, n1, long1, long2, truncation, cut

    async def ask_text(self, body, qs, branches, pol, big=False, forced_mode=None):
        """The text path (as before media): prompts rendered and tokenized, the context checked (or the state
        truncated, which rebuilds the questions and branches: prepare_text, in the preparation thread when big); then
        the queue -> (questions, branches, outs, prompt tokens, the longest prompt of each branch, truncation, state
        cut, lane)."""
        qs, branches, n_tok, longest, truncation, cut = await self.in_prep(
            big, self.prepare_text, body, qs, branches, forced_mode)
        lane = self.lane_of(branches, longest, cut[0] if isinstance(cut, dict) else cut)
        answered = [lane]
        tok_lane = ANSWERED_LANE.set(answered)
        try:
            outs = await self.ask(branches, pol, cut, lane)
        finally:
            ANSWERED_LANE.reset(tok_lane)
        lane = answered[0]
        if lane == "long" and self.long_failed:  # (--long-lane auto: its failed call left this request to the main lane)
            lane = "main"
        return qs, branches, outs, n_tok, longest, truncation, cut, lane

    def prepare_text(self, body, qs, branches=None, forced_mode=None):
        """ask_text's work before the queue (in the preparation thread) -> (questions, branches, prompt tokens, the
        longest prompt of each branch, truncation, state cut, lane)."""
        if branches is None:
            branches = self.branches_of(qs)
        self.check_chars(qs, branches)  # (a prompt no tokenization can fit: refused before it is tokenized)
        n_tok, longest = self.encode(branches)
        truncation, limit, orig, excess, ids = None, getattr(self, "context", None), qs[0]["state"], 0, None
        for _ in range(2):  # --context-overflow truncate: the state's head and tail, the questions and options whole
            if getattr(self, "overflow", "refuse") != "truncate" or not limit or max(longest, default=0) <= limit[0]:
                break
            excess += max(longest) - limit[0]
            state, t, ids = self.truncate_state(orig, excess, ids)  # (the state's tokens: read once for both rounds)
            if t is None:
                break
            truncation = t
            langs = {q["name"]: q["lang"] for q in qs}
            qs = to_items(state, body["questions"], self.max_options, force_lang=body.get("lang"), langs=langs)
            for q in qs:
                q["lang"] = langs[q["name"]]  # the language of the whole state
            if forced_mode is not None:
                self.prepare(qs, forced_mode=forced_mode)
            else:
                self.prepare(qs)
            for q in qs:
                stored_fallback(self.cal_of(q), q)
            branches = [self.branch(i, bi, q) for i, q in enumerate(qs) for bi in range(len(q["branches"]))]
            n_tok, longest = self.encode(branches)
        if truncation and any(body["questions"][q["name"]].get("evidence") for q in qs):
            e = RequestError("evidence is not available for a state truncated to the context (shorten the state)")
            # (each question that asks for evidence, by its name: "errors": "per_question" answers each with this
            # error and decides the others, as for a prompt over the context)
            e.questions = {q["name"]: f"question {q['name']!r}: {e}" for q in qs
                           if body["questions"][q["name"]].get("evidence")}
            raise e
        self.check_context(qs, branches, longest)
        cut = self.header_cuts(qs, branches)  # (header groups: {group: cut})
        return qs, branches, n_tok, longest, truncation, cut

    async def assemble(self, body, qs, branches, outs, m, n_tok, n_media, longest, second, truncation, lane, t0,
                       reread=None, rules=None):
        """Answers and usage of a request from the position probabilities of its branches (and of the second reads of
        --reread: {branch index: (perms, position probabilities)}). rules: {question name: decision rule} (rules_for):
        the rule applies once to the answer's probabilities (after the option orders' mean and the temperature), its
        "decision" comes last in the answer, and every field before it is as without the rule, except "abstain"
        under max_error for a decision no certificate covers."""
        loop = asyncio.get_running_loop()
        per_q, again, decided = [[] for _ in qs], {}, {}
        for j, (b, o) in enumerate(zip(branches, outs)):
            per_q[b[0]].append((b[2], o))
            if reread and j in reread:
                again[b[0]] = reread[j]
        answers = {}
        for qi, (q, brs) in enumerate(zip(qs, per_q)):
            if q["type"] == "multi" or q.get("multi"):
                ans = multi_answer(q, [self.canonical("noul", perms, o, q)[0] for perms, o in brs])
                answers[q["name"]] = tool_set_answer(q, ans) if q["type"] == "tool" else ans
                continue
            perms, o = brs[0]
            if qi in again:
                pl = self.combined(q.get("base", q["type"]), perms, o, *again[qi], q=q)
            else:
                pl = self.canonical(q.get("base", q["type"]), perms, o, q)
            probs = {k: float(v) for k, v in zip(q["keys"], pl)}
            out_probs = {json_key(k): v for k, v in probs.items()}
            conf = float(max(pl))
            cal = self.cal_of(q) if m is None else {}  # current threshold files cover text
            if q["type"] == "act":
                ans = act_answer(q, probs, conf, cal)
            elif q["type"] == "tool":
                ans = tool_answer(q, probs, conf, cal)
            elif q["type"] == "noul":
                ans = {"type": "noul", "noul": probs["true"], "probabilities": out_probs, "confidence": conf}
            elif q["type"] == "score":
                ans = {"type": "score", "score": float(sum(i * v for i, v in enumerate(pl))),
                       "legend": {json_key(k): o for k, o in zip(q["keys"], q["options"])},
                       "probabilities": out_probs, "confidence": conf}
            else:
                ans = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": out_probs,
                       "confidence": conf}
            if qi in again:
                ans["reread"] = True
            rule = rules.get(q["name"]) if rules else None
            if rule is not None:  # (before the limits: max_error reads its certification)
                decided[q["name"]] = decision_rules.apply(rule, q, out_probs)
            if q["type"] in ("choice", "noul", "score") and ("coverage" in q or "max_error" in q):
                plain_limits(ans, q, probs, conf, cal)
            if rule is not None and "max_error" in q and decided[q["name"]]["certification"] != "map":
                ans["abstain"], ans["max_error"] = True, NO_RULE_CERTIFICATE
            answers[q["name"]] = ans
        ev_q = [q for q in qs if body["questions"][q["name"]].get("evidence")]
        if ev_q:  # evidence spans: character offsets into the request's state (admitted: a head of this model, no multi
            # question, a state not truncated)
            for q in ev_q:
                answers[q["name"]]["evidence"] = await loop.run_in_executor(
                    None, functools.partial(self.evidence.spans, q["state"], q["question"], q["options"], q["lang"],
                                            None, layout=q.get("layout") or getattr(self, "layout", "canonical"),
                                            header=q.get("header")))
        for q in qs:
            prefix = q.get("mode") == "prefix" and getattr(self, "cal_prefix", None) is not None
            if getattr(self, "cal_prefix_unvalidated" if prefix else "cal_unvalidated", None):
                answers[q["name"]]["calibration"] = "unvalidated"
            elif m is not None:
                answers[q["name"]]["calibration"] = "text"
        for name, d in decided.items():
            answers[name]["decision"] = d
        out = {"model": self.name, "answers": answers,
               "usage": {"input_tokens": n_tok, "output_tokens": 0, "questions": len(qs), "branches": len(branches),
                         "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}}
        if m is not None:
            out["usage"]["media"] = {"images": len(m["images"]), "audio": len(m["audio"]), "media_tokens": n_media,
                                     "detail": m["detail"]}
        if self.orders == "auto":
            out["usage"]["second_order_branches"] = len(second)
        if getattr(self, "reread", None) is not None and (m is None or getattr(self, "reread_image", None) is not None):
            out["usage"]["reread_branches"] = len(reread or {})
        out["usage"]["longest_prompt_tokens"] = max(longest, default=0)
        if truncation:
            out["usage"]["truncated"] = truncation
        if getattr(self, "long_tokens", None) is not None and (lane == "long" or not self.long_auto):
            out["usage"]["lane"] = lane  # (auto: only when it took the long lane; the main lane's answer is as off's)
        return out

    @staticmethod
    def request_sha256(body):
        """The sha256 hex of a request's state and questions, and of its media (each item's sha256) and language when it
        has them (a request without either keeps the key of before 2.8); the "images" alias is keyed as the media items
        it stands for. The log's request_sha256, and with the id what the audit sample draws (decision_log.drawn)."""
        payload = [body.get("state"), body.get("questions")]
        if body.get("media") is not None:
            items = body["media"] if isinstance(body["media"], list) else []
        elif body.get("images") is not None:
            try:
                items = images_as_media(body["images"])
            except RequestError:
                items = []
        else:
            items = []
        media = [hashlib.sha256(str(m.get("data", "") if isinstance(m, dict) else m).encode("utf-8", "surrogatepass")).hexdigest()
                 for m in items]
        if media or body.get("lang"):  # (a request without them keeps the key it always had)
            payload += [media, body.get("lang")]
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        try:
            raw = text.encode("utf-8")
        except UnicodeEncodeError:
            raw = text.encode("utf-8", "surrogatepass")
        return hashlib.sha256(raw).hexdigest()

    def log_decision(self, body, out, review=None, request=None, part=None):
        """Propensity log (one JSON line per request): the served probabilities q(a) of every question, so production
        feedback can later be used off-policy. `reviewed` is filled in by the caller's feedback, not here.
        request_sha256: the sha256 of the request's state and questions as sent (request, default body), and of its
        media and language when it has them; the "images" alias is keyed as the media items it stands for (the think server logs
        the request as it came, decide() as it turned it into media). The audit sample draws by this same key.
        request_key: the request's identity for basal-feedback, from the request as received in the form
        --log-requests stores it (decision_log.request_key: its order and its reading settings kept). After those
        fields (basal/decision_log.py): request_id, id and group, the serving configuration, every answer's review_p,
        the audit sample (--review-sample) and the request as received (request, default body; --log-requests)."""
        h = self.request_sha256(request or body)
        if review is None:
            rate = getattr(self, "review_rate", None)
            review = decision_log.review_of(request or body, REQUEST_ID.get(), rate, getattr(self, "review_key", None),
                                            h if rate else None)
        stored = decision_log.logged_request(request if request is not None else body)  # (what --log-requests keeps)

        def finite(v):  # a NaN / inf would be written as the non-standard JSON tokens NaN / Infinity
            if isinstance(v, float):
                return v if math.isfinite(v) else None
            if isinstance(v, dict):
                return {k: finite(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [finite(x) for x in v]
            return v
        questions = body.get("questions") if isinstance(body.get("questions"), dict) else {}
        rec = {"ts": time.time(), "model": self.name, "request_sha256": h, "reviewed": None,
               "answers": {k: None if a is None else  # (null: skipped by ask_if, as the client got it)
                           {**{f: v for f, v in a.items() if f in ("type", "choice", "action", "selected", "tool",
                                                                   "tools", "probabilities", "confidence", "error",
                                                                   "code")},
                            "review_p": decision_log.review_p(a, review, questions.get(k))}
                           for k, a in out["answers"].items()},
               "request_id": review["request_id"], "id": review["id"], "group": review["group"],
               "request_key": decision_log.request_key(stored),
               "serving": getattr(self, "log_serving", None) or {"model": self.name}}
        if review["rate"]:
            rec["review_sample"] = {"p": review["rate"], "in": review["in"]}
        if part is not None:  # (a request of a rank question: the client's question it is part of)
            rec["rank"] = part
        if getattr(self, "log_requests", False):
            rec["request"] = stored
        line = finite(rec)
        kept = LOGGED.get()
        if kept is not None:  # (--response-cache-mb: a hit writes the line again)
            kept.append({k: v for k, v in line.items() if k != "ts"})
        log_text = json.dumps(line, ensure_ascii=False)
        try:
            log_text.encode("utf-8")
        except UnicodeEncodeError:
            log_text = json.dumps(line, ensure_ascii=True)
        self.log.write(log_text + "\n")


def add_engine_args(ap):
    """The engine options of basal-serve (basal-calibrate runs the same engine in process with them)."""
    ap.add_argument("--model", default="Remek/basal-3.0-mini", help="local directory or Hugging Face repo id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--adapter", default=None,
                    help="a LoRA adapter directory merged into the model's weights at load (mlx-lm: adapter_config.json "
                         "+ adapters.safetensors; PEFT: adapter_config.json + adapter_model.safetensors); vLLM / SGLang "
                         "take it natively; not with GGUF, Ollama, llama.cpp (basal-fuse-adapter, then "
                         "basal-export-gguf) or FP8 checkpoints")
    ap.add_argument("--mode", choices=list(MODES), default=None,
                    help="default: fast on CUDA, mlx on Apple Silicon (mps without mlx / mlx-lm), tpu on a TPU VM "
                         "with basal-engine[tpu], eager otherwise")
    ap.add_argument("--quant", choices=["fp8", "nvfp4", "int8", "q8"], default=None,
                    help="override the quantisation of the mode (fp8 / nvfp4 / int8: CUDA graph modes, q8: mlx)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--media", choices=["off", "on"], default="off",
                    help="on: requests may carry images / audio (\"media\", basal/media.py); --mode eager or vllm "
                         "and a model with an image / audio encoder (basal-omni, Gemma 4)")
    ap.add_argument("--eager-forward", dest="eager_forward", choices=list(EAGER_FORWARDS), default=None,
                    help="--mode eager with a Gemma 4 model (basal-omni): basal = the engine's own forward (the shared "
                         "prefix of a request once, the last layers at the answer rows only; default), hf = the "
                         "transformers forward of basal 2.2.0 (default: BASAL_EAGER_FORWARD, else basal)")
    ap.add_argument("--eager-attn", dest="eager_attn", default="math",
                    help="--mode eager with a Gemma 4 model and the engine's own forward: the attention kernel per layer "
                         "type. math (default) = the math kernel everywhere, as basal 2.2; auto (opt-in) = on Hopper "
                         "FlashAttention 3 in the sliding-window layers (the memory-efficient kernel without "
                         "flash_attn_3) and the memory-efficient kernel in the global layers, the math kernel elsewhere; "
                         "or sliding=K,full=K with K in sdpa, efficient, cudnn, fa3, fa4")
    ap.add_argument("--ple-offload", dest="ple_offload", choices=["off", "on"], default="off",
                    help="--mode eager with Gemma 4 E2B / E4B (basal-omni mini): keep the per-layer embedding table in "
                         "host memory and copy only the rows of each forward's tokens (E4B: 5.6 GB less GPU memory). "
                         "On MPS with torch before 2.14.1 it stays there without it (--mode eager and mps): MPS there "
                         "reads its rows from element 2**31 on as zeros")
    ap.add_argument("--table-offload", dest="table_offload", choices=["off", "on", "auto"], default="off",
                    help="Gemma 4 E2B / E4B (basal-omni nano / mini) on 6-8 GB CUDA GPUs: keep PLE, token embeddings "
                         "and the output head in pinned host memory (only option-code rows on GPU) and use a compact "
                         "graph grid in --mode fast / fp8 / int8 (auto enables on CUDA GPUs with <= 10 GiB VRAM)")
    ap.add_argument("--mlx-packed", dest="mlx_packed", action="store_true",
                    help="--mode mlx, opt-in: a group of a Llama model (basal-1.x, 2.x; static RoPE) whose state and "
                         "option orders fit in 512 tokens runs as one packed forward (explicit positions, block mask) "
                         "instead of a KV cache plus a continuation; faster on short prompts, exact in fp32, but in "
                         "bf16 / 8-bit the probabilities move slightly, so check it against CALIBRATION.mlx.json "
                         "(fitted on the default path) before relying on the calibrated thresholds")
    ap.add_argument("--mlx-forward", dest="mlx_forward", choices=["mlx-lm", "basal", "metal"], default="mlx-lm",
                    help="--mode mlx: mlx-lm (default) = mlx-lm's forward; basal (opt-in, 2.5) = basal's own forward "
                         "over mlx-lm's layers for Llama and Gemma 4; metal (opt-in, 3.0.1) = pure-Metal kernels "
                         "(basal/mlx_metal.py: merged QKV/GateUp, bias-fused Metal ops, zero-copy shared-prefix KV "
                         "attention, and two-way reading, CALIBRATION.mlx.metal.json). Other "
                         "architectures fall back to mlx-lm's")
    ap.add_argument("--mlx-compute", dest="mlx_compute", choices=["auto", "bf16"], default="auto",
                    help="--mode mlx, Qwen3.5 (Gated DeltaNet) models such as basal-omni-pico: auto (default) = "
                         "float32 compute from the bf16 weights; bf16 (opt-in) = compute in bf16: faster, but further "
                         "from float32 (Apple M4 Pro, 1,700 held-out single prompts: 0.136 s per prompt against 0.171 "
                         "s for the GGUF Q8_0 path, 1.25x; the same top answer as CUDA eager float32 on 99.41%%, 1 "
                         "changed where its margin is >= 0.05; 17,000 readouts of five questions in two option orders: "
                         "99.33%%, 8 changed). Other models compute in their weights' dtype")
    ap.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                    help="device for --mode eager (default: BASAL_DEVICE, else cuda, else Apple Silicon mps, else cpu) "
                         "and --mode mps (mps or cpu; default: mps on Apple Silicon, else cpu: a request's state "
                         "computed once for all its prompts, where eager computes it once per prompt)")
    ap.add_argument("--layout", choices=LAYOUTS, default=None,
                    help="prompt layout (prompt-format-2 models trained on it): canonical = the "
                         "state, then the question (questions share the state; state cache); state_twice = the state "
                         "read twice; qfirst = the question also before the state, one pass per question (the state "
                         "is read knowing the question: slower with several questions, no state cache). Default: the "
                         "model's basal.json \"layout\", else canonical. Loads CALIBRATION.<layout>.json when the model "
                         "ships one")
    ap.add_argument("--orders", type=orders_arg, default=None,
                    help="1 = the option order given; 2 = also the reversed order, averaged (shares the state); auto = "
                         "order 1, and the reversed order only where order 1 is uncertain (--auto-tau, --auto-band); "
                         "2le<N> = both orders for questions with at most N options, one above (e.g. 2le3). "
                         "Default: 2 for prompt-format-1 models, 1 for prompt-format-2 models")
    ap.add_argument("--order-average", dest="order_average", type=order_average_arg, default=None, metavar="K",
                    help="the mean of the probabilities over K option orders (the given order, the reversed one, then "
                         "each rotation and its reverse), every order reading the request's state once; off by "
                         "default. --order-average 2 = --orders 2. A calibration fitted on other orders keeps its "
                         "temperatures only and the answers are marked unvalidated, unless the model ships "
                         "CALIBRATION.o<K>.json (basal-calibrate --order-average K fits one)")
    ap.add_argument("--auto-tau", dest="auto_tau", type=_probability, default=0.6,
                    help="--orders auto: a second order when the top probability is below this (choice, score)")
    ap.add_argument("--auto-band", dest="auto_band", type=_probability, nargs=2, default=[0.2, 0.8],
                    metavar=("LOW", "HIGH"),
                    help="--orders auto: a second order when P(true) of a yes/no branch is inside this band")
    ap.add_argument("--reread", type=float, default=None,
                    help="a second read of uncertain answers (prompt format 2): a choice or yes/no answer of a short "
                         "request (--reread-max-tokens) whose calibrated top probability is below this is read again "
                         "with the state twice (the state_twice layout) and the two readouts are combined. Off by "
                         "default")
    ap.add_argument("--reread-combine", dest="reread_combine", choices=["mean", "second"], default="mean",
                    help="--reread: mean of the two readouts' log-probabilities (default), or the second read alone")
    ap.add_argument("--reread-max-tokens", dest="reread_max_tokens", type=_positive(int), default=2048,
                    help="--reread: only requests whose longest first-read prompt has at most this many tokens")
    ap.add_argument("--reread-image", dest="reread_image", type=int, default=None,
                    help="with --reread and --media on: a request with an image reads its uncertain answers again with "
                         "every image at this many soft tokens (Gemma 4: 70, 140, 280, 560 or 1120; the request's "
                         "\"detail\" sets the first read's) and combines the reads as --reread does. Off by default")
    ap.add_argument("--early-exit", dest="early_exit", default="off", help="default policy for --mode fast-exit (basal-1.0 models, which ship exit heads)")
    ap.add_argument("--exit-heads", dest="exit_heads", default=None, help="exit heads dir (default: <model>/exit_heads)")
    ap.add_argument("--prepared", default="auto",
                    help="compiled modes: load the kernels of an earlier start on this GPU class (basal-prepare) before "
                         "the engine compiles. auto (default) = the user cache, or the model's prepared/<key> (a trusted "
                         "publisher's, BASAL_PREPARED_TRUST; a local folder's with BASAL_PREPARED_LOCAL=1), when the key "
                         "matches; off; or a directory")
    ap.add_argument("--soam", choices=["on", "off"], default=None,
                    help="on = the whole request (every question and option order) is one packed row over the state "
                         "(default; off for a two-way model, basal.json \"two_way\")")
    ap.add_argument("--dual-reading", dest="dual_reading", choices=["auto", "two-way", "prefix"], default="auto",
                    help="a dual model (basal.json \"two_way\" and \"prefix_bidir\"): auto (default) = a request of "
                         "one question (or with media) read two-way in the canonical layout, of several questions "
                         "with its state prefix read both ways once in the model's layout (header) and every question "
                         "over it; two-way / prefix = every request that way")
    ap.add_argument("--gpu-memory", dest="gpu_memory", type=_rate, default=0.6, help="vLLM memory fraction")
    ap.add_argument("--vllm-preset", dest="vllm_preset", choices=list(VLLM_PRESETS), default="default",
                    help="--mode vllm: default = as 2.2; deterministic = batch-invariant kernels without the prefix "
                         "cache and chunked prefill (VLLM_BATCH_INVARIANT: answers independent of the other requests, "
                         "lower throughput). Loads CALIBRATION.vllm.<preset>.json when the model ships one, else "
                         "CALIBRATION.vllm.json")
    ap.add_argument("--vllm-fast-prefill", dest="vllm_fast_prefill", choices=["auto", "off"], default="auto",
                    help="--mode vllm: auto = layers that reuse earlier layers' keys and values (Gemma 4 E2B / E4B) "
                         "run at the answer position only during prefill (vLLM's kv_sharing_fast_prefill); off = as 2.2")
    ap.add_argument("--vllm-overlap", dest="vllm_overlap", choices=["on", "off"], default="off",
                    help="--mode vllm: on = several engine calls in flight through vLLM's async engine, batched together "
                         "by its scheduler (the GPU does not wait between one batch's answers and the next batch); off "
                         "= one LLM.generate call at a time. on is opt-in: a little faster, and its answers differ from "
                         "off's (RTX PRO 6000 Max-Q, 16 clients, basal-omni-1.0-mini and 1.0-max: 1.01-1.07x the "
                         "questions per second, 1.21x on mini's development set; the same top answer on 98.17-99.65%%, "
                         "2-6 changed where off's margin is >= 0.05, per 600-2,000 readouts). With --media on it "
                         "batches requests with media too (basal-omni-1.1-max, one H100, 8 clients: new images "
                         "1.18-1.49x the requests per second; audio clips about the same as off (0.89-1.23x); the same "
                         "top answer as off on 99.65-100%%, accuracy within 0.35 points)")
    ap.add_argument("--max-len", dest="max_len", type=_positive(int), default=4096,
                    help="--mode vllm / sglang / tpu: context length in tokens (longer states are refused; raise it for "
                         "long documents)")
    ap.add_argument("--gguf", default=None, help="--mode gguf / edge: GGUF weights (a -GGUF file or one converted from "
                    "--model)")
    ap.add_argument("--edge-device", dest="edge_device", default="auto", choices=["auto", "cpu", "vulkan", "cuda", "metal"],
                    help="--mode edge: where the native forward runs (auto: a GPU backend the library was built with, "
                    "else the CPU)")
    ap.add_argument("--edge-threads", dest="edge_threads", type=int, default=0,
                    help="--mode edge: CPU threads (0: the physical cores)")
    ap.add_argument("--edge-gpu-mb", dest="edge_gpu_mb", type=int, default=0,
                    help="--mode edge: the GPU memory the model may use, in MiB (0: no cap); the start is refused when "
                    "the model and a 4,096-token prompt do not fit")
    ap.add_argument("--edge-batch-tokens", dest="edge_batch_tokens", type=_positive(int), default=8192,
                    help="--mode edge: prompt tokens per native forward (prompts packed back to back); the longest "
                         "prompt is the smaller of this and 8,192")
    ap.add_argument("--ollama-url", dest="ollama_url", default="http://127.0.0.1:11434", help="--mode ollama")
    ap.add_argument("--ollama-model", dest="ollama_model", default=None,
                    help="--mode ollama: Ollama model name (the -GGUF repositories); --model gives the tokenizer")
    ap.add_argument("--llamacpp-url", dest="llamacpp_url", default="http://127.0.0.1:8080", help="--mode llamacpp")
    ap.add_argument("--http-parallel", dest="http_parallel", type=_positive(int), default=1,
                    help="--mode ollama / llamacpp: concurrent requests (match OLLAMA_NUM_PARALLEL / llama-server -np)")
    ap.add_argument("--attn", choices=list(ATTN), default="auto",
                    help="attention kernel of the CUDA graph engine: auto (FlashAttention 3 on Hopper when installed, "
                         "else 2; FP8 checkpoints and --mode fp8: 2), fa2 (torch SDPA), fa3, fa4 (flash-attn-4), cudnn")
    ap.add_argument("--gemma-attn", dest="gemma_attn", choices=["auto", "math", "flex", "fa3", "fa3+math"],
                    default="auto",
                    help="CUDA graph engine, Gemma 4 (basal-omni): the attention kernel of its layers: math (torch "
                         "SDPA's math kernel, as --mode eager), flex (FlexAttention with block masks: sliding window, "
                         "trie), fa3 (FlashAttention 3 in the sliding-window layers' plain rows, flex elsewhere; "
                         "Hopper), fa3+math (FlashAttention 3 in the sliding layers, math in the global ones). auto: "
                         "fa3 in --mode fast where FlashAttention 3 runs (with merged projections and compact rows), "
                         "flex on Blackwell workstation GPUs (sm_120), else math")
    ap.add_argument("--global-attn", dest="global_attn", choices=["flex", "triton"], default="flex",
                    help="CUDA graph engine, basal-omni (Gemma 4): the kernel of the 512-wide global layers on plain "
                         "rows (single prompts and the state of a multi-question request): flex (FlexAttention, as "
                         "before) or triton (basal's causal kernel for 512-wide heads, faster on long states; Hopper); "
                         "pass 2 and compact rows keep flex. triton is opt-in: faster, but answers differ from flex "
                         "(H100, five questions over 24k-32k-token states, 4 clients: basal-omni-1.0-mini 1.10x, the "
                         "same top answer on 99.67%%, none changed where flex's margin is >= 0.05; 1.1-max 1.16x, "
                         "98.33%%, 4 of 600 changed; 1.0-ultra 1.03x, 99.0%%, 2 of 600)")
    ap.add_argument("--merge", choices=["auto", "on", "off"], default="auto",
                    help="CUDA graph engine: one q/k/v and one gate/up GEMM per layer (bf16: the same products; FP8 "
                         "checkpoints: the merged weights re-quantised per tensor). auto: on for bf16 weights, off for "
                         "FP8 checkpoints")
    ap.add_argument("--lean", choices=["auto", "on", "pass2", "off"], default="off",
                    help="CUDA graph engine, Llama models: one compiled layer function for every layer and shape "
                         "(basal/lean.py) instead of transformers' module tree, in both passes or in pass 2 only. "
                         "auto: pass2 on the CUDA graph engine (with --tree auto / flex), else off")
    ap.add_argument("--llama-graph", dest="llama_graph", choices=["on", "off"], default="off",
                    help="CUDA graph engine, Llama / Bielik 3.0 models (opt-in, 3.0.1): pure-Triton LlamaGraph with "
                         "Single-Pass Flat SOAM, fused Triton layer ops, last-layer readout slicing, two-way reading "
                         "(basal.json \"two_way\"), lossless FP8 merging, and block-FP8/INT8 (off: 3.0.0)")
    def _varloop_exit_tau_arg(text):
        s = str(text).strip().lower()
        if s == "off":
            return "off"
        try:
            v = float(s)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"invalid --varloop-exit-tau {text!r}: expected 'off' or a finite float in [0, 1]"
            ) from None
        if not (math.isfinite(v) and 0.0 <= v <= 1.0):
            raise argparse.ArgumentTypeError(f"--varloop-exit-tau must be in [0, 1] or 'off', got {text!r}")
        return v

    ap.add_argument("--varloop-passes", dest="varloop_passes", type=int, default=None,
                    help="VarLoop looped models (varloop.json): number of core passes T (default: model's "
                         "varloop.json default_passes, 1..max_passes)")
    ap.add_argument("--varloop-exit-tau", dest="varloop_exit_tau", type=_varloop_exit_tau_arg, default=None,
                    help="VarLoop adaptive early exit threshold tau in [0, 1] or 'off': exit after Pass 1 when "
                         "CoreGateHead or Coda-Lens confidence >= tau, skipping Passes 2..T "
                         "(default: varloop.json default_exit_tau when set, else 0.88 on Gemma 4 V6/V7 checkpoints "
                         "with CoreGateHead in graph mode; 'off' disables auto exit)")
    ap.add_argument("--varloop-contrast-omega", dest="varloop_contrast_omega", type=_finite_nonnegative, default=None,
                    help="VarLoop LoopCD-Hidden pre-Coda extrapolation strength omega >= 0 (3.0.5): "
                         "extrapolates h' = h_T + omega*(h_T - h_1) before Coda at zero extra Coda cost; with "
                         "CoreGateHead early exit, scales adaptively per item by (1 - p_gate) on looped items "
                         "(default: off / 0.0)")
    ap.add_argument("--varloop-auto", dest="varloop_auto", choices=["auto", "off"], default="auto",
                    help="VarLoop automatic checkpoint defaults (3.0.5): 'auto' (default) enables "
                         "checkpoint-calibrated defaults (varloop.json default_exit_tau, or CoreGateHead exit "
                         "tau=0.88 / WorkSet v2 / PostCoda Clean CD / Pass-1 confidence guard on V6/V7 checkpoints, "
                         "and the W4A16 layers / FP8 experts named in u1a16_gauge_meta.json); 'off' disables all "
                         "automatic VarLoop defaults so only explicit flags / VARLOOP_* overrides apply. The learned "
                         "weights the checkpoint ships (the V6/V7 controller, pass2_lora, pass_embed) still apply with "
                         "'off'")
    ap.add_argument("--compile-scope", dest="compile_scope", choices=["model", "layer"], default="model",
                    help="CUDA graph engine, Llama models, compiled modes: torch.compile the transformers model as a "
                         "whole (model) or each decoder layer, one compiled layer function for all of them (layer: "
                         "start-up compiles one layer instead of the whole model; kernels fuse within a layer only, "
                         "so probabilities move by bf16 rounding). layer is opt-in: a shorter start-up, but answers "
                         "differ from model's (basal 3.0, cold caches, basal-2.0-mini, 4.5B and max on an H100 and "
                         "an RTX PRO 6000: the same top answer on 98.5-99.4%% of the 70,200 readouts the layer scope "
                         "runs, 50 changed where the margin is >= 0.05; graph warm-up of mini 164 -> 37 s on the RTX "
                         "PRO 6000, 269 -> 90 s on the H100, whose compact rows compile the whole model either way; "
                         "on basal-2.0-max the layer scope still changes those compact rows' readouts: none of 2,000 "
                         "single prompts byte-identical, the same top answer on 99.15%%, max |dp| 0.087 on an H100, "
                         "where mini's and 4.5B's are identical; two cold starts of either scope give the same answers)")
    ap.add_argument("--tree", choices=["auto", "dense", "flex"], default="dense",
                    help="with --lean pass2: the pass-2 trie mask as a dense additive mask (KV heads repeated) or as a "
                         "FlexAttention mask over the KV heads as they are. auto: flex with --lean pass2, else dense")
    ap.add_argument("--state-cache-gb", dest="state_cache_gb", type=_finite_nonnegative, default=0,
                    help="CUDA graph engine and --mode mlx: keep the keys and values of request states on the GPU "
                         "up to this many GB (least recently used evicted); a later request with the same state "
                         "computes only its questions and options, one whose state begins with a cached one only its "
                         "new tokens (0: off). The cache is shared by all clients: a client can tell from the response "
                         "time whether a state it guesses is cached")
    ap.add_argument("--state-cache-match", choices=("prefix", "whole"), default="prefix",
                    help="whole reuses identical state roots only and prefills an edited state from its beginning")
    ap.add_argument("--state-cache-lock", dest="state_cache_lock", choices=["off", "on"], default="off",
                    help="--state-cache-gb in the CUDA graph engine: on continues cached states under the engine's "
                         "launch lock, at ~8%% lower throughput at 8 clients (basal-omni-1.0-max, H100: 8.19 vs "
                         "8.88 requests/s, p50 630 vs 577 ms). Not needed since 3.0: the rare HTTP 500 under "
                         "concurrent requests it removed (a torch.compile race, 1 of 8,740 requests at 8 clients) is "
                         "fixed without a lock. off (default): no lock")
    ap.add_argument("--state-cache-bits", dest="state_cache_bits", type=int, choices=[16, 8], default=16,
                    help="--state-cache-gb / --prefix-cache: 16 keeps the cached keys and values as computed; 8 stores "
                         "them as 8-bit integers with a scale per group (keys per channel, values per token): about "
                         "1.7x more cached states per GB, answers close to (not equal to) the uncached ones")
    ap.add_argument("--state-cache-dir", dest="state_cache_dir", default=None, metavar="DIR",
                    help="--state-cache-gb in the CUDA graph engine (models read one way; not Qwen3.5; off unless "
                         "given): also keep every cached state as a file under DIR, read back on a miss, also after a "
                         "restart. One server per DIR (a second waits up to 60 s, then serves without it). DIR holds "
                         "data derived from the prompts, among it their token "
                         "ids, which give the prompt text back: keep it on a local disk only the server's user can "
                         "read (encrypted where prompts are sensitive); like the memory cache it is shared by every "
                         "client of the server. DIR is trusted like the model's files: its directories are made 0700 "
                         "and files 0600, DIR open to others, a symlink or under a directory all users can write is "
                         "refused, and only this user's files of this model, version and settings that pass their "
                         "checks are read (owners and modes on network filesystems are not covered). A write that "
                         "fails (a full disk) is skipped with one line printed, never failing a request. To clear "
                         "it, stop the server and delete DIR")
    ap.add_argument("--state-cache-disk-gb", dest="state_cache_disk_gb", type=float, default=20.0,
                    help="--state-cache-dir: the most GB of state files this server keeps there (least recently used "
                         "out first)")
    ap.add_argument("--prefix-cache", dest="prefix_cache", choices=["on", "off"], default="off",
                    help="CUDA graph engine and --mode mlx: compute the template prefix (chat template, system "
                         "prompt, the header up to the state) once and run short requests over its cached keys and "
                         "values")
    ap.add_argument("--batches", choices=["auto", "compact", "default", "fine"], default="auto",
                    help="CUDA graph engine: compact = single prompts packed back to back into one row (FlashAttention "
                         "3 varlen on Hopper; elsewhere, sm80+, torch's varlen attention, Llama models; basal-omni with "
                         "the flex kernels: flex block masks per prompt), no padding to "
                         "graph lengths and row counts; default = rows padded to graph lengths; fine = more row "
                         "counts (less padding of short batches, longer start-up); auto = compact where FlashAttention "
                         "3 runs, else default. basal-omni's flex compact rows (Blackwell workstation GPUs) are opt-in: "
                         "faster, but answers differ from the default rows (RTX PRO 6000 Max-Q, 16 clients, single "
                         "questions: 1.17-1.20x on basal-omni-1.0-mini, 1.21-1.27x on 1.0-max; the same top answer on "
                         "98.0-99.75%%, up to 4 changed where the default's margin is >= 0.05, per 600-2,000 readouts)")
    ap.add_argument("--readout-layer", dest="readout_layer", choices=["auto", "on", "off"], default="off",
                    help="CUDA graph engine with compact rows, Llama models: the last decoder layer computes keys, values "
                         "and attention for every token and its o_proj and MLP at the readout positions only (auto: on; off by "
                         "default: +1.6%% at best on the H100, below the v2.0 speed gate)")
    ap.add_argument("--template-prefix", dest="template_prefix", choices=["auto", "on", "off"], default="auto",
                    help="CUDA graph engine with compact rows: the template prefix of the prompts (chat template, system "
                         "prompt, the user header up to the state) is computed once at start-up and every prompt runs "
                         "only its own tokens over its keys and values (auto: on)")
    ap.add_argument("--fp8-scaling", dest="fp8_scaling", choices=["auto", "row", "block"], default="auto",
                    help="--mode fp8: row = torchao, one scale per token and per weight row; block = scales per 128 x "
                         "128 weight block and per 128 features of each token (basal-omni ultra and Qwen3.5 models; other "
                         "basal-omni models are refused); auto: block for basal-omni, row otherwise")
    ap.add_argument("--fp8-experimental", dest="fp8_experimental", choices=["on", "off"], default="off",
                    help="--mode fp8 with a Qwen3.5 model whose shape has not passed the FP8 accuracy gate: on serves it "
                         "anyway, with a start-up warning of the trade-off measured at its shape (speed, accepted "
                         "answers, dev-slice accuracy; docs/QUANTIZATION.md), its own CALIBRATION.fp8.json still "
                         "needed; GET /v1/capabilities then names the mode \"fp8 (experimental)\" (off: refused)")
    ap.add_argument("--fp8-bf16-layers", dest="fp8_bf16_layers", type=int, default=FP8_BF16_LAYERS,
                    help="--mode fp8 with block scaling (a Qwen3.5 model: either scaling), int8, nvfp4: the first "
                         "and the last this many decoder layers "
                         f"keep bf16 weights (default {FP8_BF16_LAYERS}; 0 = every layer quantised)")
    ap.add_argument("--quant-load", dest="quant_load", choices=["gpu", "cpu"], default="gpu",
                    help="--mode fp8 (block scaling) / int8 / nvfp4 with basal-omni: where the bf16 weights are held "
                         "while they are quantised. gpu: all on the GPU first (needs their full size); cpu: in host "
                         "memory, one decoder layer at a time to the GPU, quantised there (GPU memory about the "
                         "quantised size: ultra in FP8 or int8 on cards under 64 GB; the same weights). With "
                         "--graph-memory-gb N it answers as any GPU given the same N")
    ap.add_argument("--require-graph-shapes", type=Path, metavar="FILE",
                    help="before accepting requests, require the complete graph-shapes JSON object from a qualified "
                         "start (the line logged with --graph-memory-gb)")
    ap.add_argument("--graph-memory-gb", dest="graph_memory_gb", type=float, default=None,
                    help="the CUDA graph engine: size the graph shapes (the grid, the pass-2 graphs, the longest state "
                         "run as one forward) for this much free GPU memory after the weights, in GiB, instead of the "
                         "free memory measured at start-up (default). Two GPUs given the same value run the same "
                         "shapes and give bit-identical answers; more than is free after the weights is refused")
    ap.add_argument("--nvfp4-amax", dest="nvfp4_amax", default=None,
                    help="--mode nvfp4 with basal-omni ultra (other basal-omni models are refused): the calibrated "
                         "input amax of each decoder linear (JSON, {\"amax\": {\"<layer>.<proj>\": value}}; default: the "
                         "model's NVFP4_AMAX.json): NVFP4 weights and activations (basal/nvfp4.py); --fp8-bf16-layers "
                         "keeps the edge layers bf16. Needs the model's CALIBRATION.nvfp4.json or --calibration")
    ap.add_argument("--nvfp4-scope", dest="nvfp4_scope", choices=["all", "mlp"], default="all",
                    help="--mode nvfp4 with --nvfp4-amax: all decoder projections, or gate / up / down only")
    ap.add_argument("--fp8-accum", dest="fp8_accum", choices=["fast", "full"], default="fast",
                    help="FP8 checkpoints in the CUDA graph engine: cuBLAS fast or full accumulation. Under load the "
                         "answers depend on the batch with either; --deterministic (full, one request per forward) "
                         "makes them independent of it")
    ap.add_argument("--context-overflow", dest="context_overflow", choices=["truncate", "refuse"], default="truncate",
                    help="a prompt longer than the context: truncate = drop the middle of the state (its head and tail "
                         "kept, the questions and options whole; marked in usage.truncated), refuse = HTTP 422")
    ap.add_argument("--truncate-head", dest="truncate_head", type=float, default=1 / 3,
                    help="--context-overflow truncate: the share of the kept state tokens taken from its start (the "
                         "rest from its end)")
    ap.add_argument("--scheduler", choices=["auto", "on", "off"], default="auto",
                    help="CUDA graph engine: requests whose longest prompt has more than --long-tokens tokens wait in a "
                         "backlog and join engine calls in HRRN order, a bounded amount per call, so short requests do "
                         "not queue behind them (auto: on; off with --long-lane on or --deterministic)")
    ap.add_argument("--long-lane", dest="long_lane", choices=["auto", "eager", "on", "off"], default="auto",
                    help="CUDA graph engine: requests whose longest prompt has more than --long-tokens tokens run in a "
                         "lane of their own, one at a time and one decoder layer at a time, giving the GPU to the "
                         "batches of short requests (whose answers then do not wait for a long document). auto (the "
                         "default): where it applies (not two-way models, --lanes, --deterministic, or Qwen3.5 without "
                         "--long-lane-gdn on), and only while another request is in flight: a request alone on the "
                         "server, as every request of a sequential client, is answered by the main lane as with off; "
                         "and (3.0) a long request that fits the main lane's graphs stays in the main lane while no "
                         "short request waits there. eager: as auto, but every long request takes the long lane under "
                         "load (2.8's auto: short requests answer fastest next to long ones, at a quarter to a half "
                         "of the throughput under concurrent long requests). on: every long request (refused where it "
                         "does not apply). off: never")
    ap.add_argument("--long-lane-gdn", dest="long_lane_gdn", choices=["on", "off"], default="off",
                    help="--long-lane with a Qwen3.5 (Gated DeltaNet) model such as basal-omni-pico: on = serve the "
                         "long lane (opt-in), off = refuse it. Its bf16 answers are a little further from float32 than "
                         "--mode eager's (H100, 1,700 held-out decisions, five questions per state: the same top "
                         "answer as float32 on 99.39%% against eager bf16's 99.51%%; single questions 99.71%%, two option "
                         "orders 99.65%%, both 99.46%%, within 0.1 pt of eager bf16's); no speed measured. No effect on other "
                         "models")
    ap.add_argument("--long-tokens", dest="long_tokens", type=_whole_nonnegative, default=2048,
                    help="--long-lane: the prompt length (tokens) above which a request is long")
    ap.add_argument("--long-share", dest="long_share", type=_share_arg, default=0.5,
                    help="--long-lane: the long lane yields to waiting short batches only once its recent share of "
                         "the GPU's busy time reaches this (0: always yield, 1: never)")
    ap.add_argument("--long-slice-ms", dest="long_slice_ms", type=_finite_nonnegative, default=10.0,
                    help="--long-lane: the long lane runs at least this long before it gives the GPU to a waiting "
                         "short batch")
    ap.add_argument("--deterministic", action="store_true",
                    help="answers independent of load: one request per forward, deterministic kernels, FP8 GEMMs with "
                         "full accumulation (lower throughput under concurrency; in-process engines only)")
    ap.add_argument("--lanes", type=int, default=1,
                    help="--deterministic with the CUDA graph engine: N requests at once, each in its own copy of the "
                         "graphs on its own CUDA stream (GPU memory and start-up grow with N). Experimental, not for "
                         "production in this version (its lanes can return wrong answers under concurrency): needs "
                         "BASAL_EXPERIMENTAL_LANES=1")
    ap.add_argument("--max-batch", dest="max_batch", type=_positive(int), default=64)
    ap.add_argument("--wait-ms", dest="wait_ms", type=_finite_nonnegative, default=0.0,
                    help="extra time to wait for more requests before a forward (default 0: adaptive batching)")
    ap.add_argument("--batch-window-ms", dest="batch_window_ms", type=_finite_nonnegative, default=3.0,
                    help="under load, wait up to this long for as many requests as the previous forward had (0: off)")
    return ap


def _positive(kind):
    """argparse type: a number of kind above 0."""
    def read(text):
        v = kind(text)
        if not (v > 0 and math.isfinite(v)):
            raise argparse.ArgumentTypeError(f"must be a number above 0, got {text!r}")
        return v
    read.__name__ = kind.__name__
    return read


def _probability(text):
    """argparse type: a probability, 0 to 1 (--auto-tau, --auto-band). NaN was taken, and no order was ever added."""
    try:
        v = float(text)
    except ValueError:
        v = math.nan
    if not 0 <= v <= 1:
        raise argparse.ArgumentTypeError(f"must be a probability from 0 to 1, got {text!r}")
    return v


def _bind_host(host):
    """Strip outer brackets from a bracketed IPv6 literal such as '[::1]' for socket/uvicorn binding."""
    h = host.strip()
    return h[1:-1] if h.startswith("[") and h.endswith("]") else h


def _socket_family(host, port):
    """Resolve the socket address family for (host, port) via getaddrinfo, falling back cleanly."""
    import socket
    try:
        infos = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM)
        if infos:
            return infos[0][0]
    except OSError:
        pass
    return socket.AF_INET6 if ":" in host else socket.AF_INET


def _port(text):
    """argparse type: a TCP port, 0 to 65535 (0: one the system picks). 99999 was taken and failed only at bind."""
    try:
        v = int(text)
    except ValueError:
        v = -1
    if not 0 <= v <= 65535:
        raise argparse.ArgumentTypeError(f"must be a port from 0 to 65535, got {text!r}")
    return v


def _rate(text):
    """argparse type: a rate above 0, at most 1 (--review-sample)."""
    try:
        v = float(text)
    except ValueError:
        v = math.nan
    if not 0 < v <= 1:
        raise argparse.ArgumentTypeError(f"must be a rate above 0 and at most 1, got {text!r}")
    return v


def _stall_arg(text):
    """--stall-s: auto, off, or seconds above 0."""
    if text in ("auto", "off"):
        return text
    try:
        return _positive(float)(text)
    except (ValueError, argparse.ArgumentTypeError):
        raise argparse.ArgumentTypeError(f"auto, off or a number of seconds above 0, got {text!r}") from None


def _finite_nonnegative(text):
    """argparse type: a finite number >= 0 (float() alone takes "nan" and "inf", which no check below refuses)."""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"{text!r}: give a finite number >= 0")
    return v


def _whole_nonnegative(text):
    """argparse type: a whole number >= 0 (--long-tokens: a negative one made every request long without a word)."""
    try:
        v = int(text)
    except ValueError:
        v = -1
    if v < 0:
        raise argparse.ArgumentTypeError(f"{text!r}: give a whole number >= 0")
    return v


def _share_arg(text):
    """argparse type: a finite number from 0 to 1 (--long-share: float() alone takes "nan", "inf" and 5)."""
    v = _finite_nonnegative(text)
    if v > 1:
        raise argparse.ArgumentTypeError(f"{text!r}: give a number from 0 to 1")
    return v


def parser():
    ap = argparse.ArgumentParser(description="basal typed-decision server")
    add_engine_args(ap)
    ap.add_argument("--name", default=None, help="model name reported in responses (default: last part of --model)")
    ap.add_argument("--no-calibration", dest="no_calibration", action="store_true")
    ap.add_argument("--calibration", default=None,
                    help="calibration file (default: <model>/CALIBRATION.<engine>.json if shipped, else "
                         "CALIBRATION.json; fit your own with basal-calibrate)")
    ap.add_argument("--strict-calibration", dest="strict_calibration", action="store_true",
                    help="refuse to start when the --calibration file was fitted on another model, on a revision "
                         "with other model files (a commit to the card alone keeps it) or with another adapter "
                         "(default: a warning, and its thresholds are not applied)")
    ap.add_argument("--decision-rules", dest="decision_rules", default=None, metavar="FILE",
                    help="experimental: a decision rules file (basal-fit-decisions): a noul or score question that "
                         "gives \"decision_rule\": \"<rule id>\" gets that rule's decision in its answer "
                         "(\"decision\"); the other questions are answered as without it. Refused at start-up when "
                         "the file was fitted on another serving (model, mode, calibration, option orders, ...; "
                         "docs/DECISION_RULES.md). Off by default: builtin:argmax-v1 needs no file")
    ap.add_argument("--log-decisions", dest="log_decisions", default=None,
                    help="append a propensity log (JSONL, created 0600): per request its id, the serving configuration "
                         "and every decision's probabilities and review probability (basal/decision_log.py)")
    ap.add_argument("--log-requests", dest="log_requests", action="store_true",
                    help="with --log-decisions: also store every request body in the log, so reviewed decisions can "
                         "become basal-calibrate input (basal-feedback). PRIVACY: the log then holds every state in "
                         "plain text, in most uses personal data; keep the file private and delete it on your "
                         "retention schedule. Images and audio are stored as each file's sha256 and size, not its "
                         "bytes (basal-feedback leaves such requests out). Off by default")
    ap.add_argument("--review-sample", dest="review_sample", type=_rate, default=None, metavar="P",
                    help="mark a uniform sample (rate P, 0 < P <= 1) of requests, drawn by a keyed hash of their id, "
                         "\"review\": true on their automated answers, for a person to check: the unbiased labels a "
                         "calibration needs (docs/CALIBRATION.md). Off by default")
    ap.add_argument("--review-secret", dest="review_secret", default=None, metavar="FILE",
                    help="--review-sample: the hash's secret key (a file of at least 16 bytes), the same for every "
                         "server that must draw the same sample; default: random at every start")
    ap.add_argument("--response-cache-mb", dest="response_cache_mb", type=_positive(float), default=None, metavar="MB",
                    help="keep the responses of decision requests in memory, at most MB MiB: a request whose path "
                         "and body bytes (a multipart/form-data request: its parts, with any boundary) were answered "
                         "before (HTTP 200) gets that response again, byte for byte, "
                         "without the engine (header x-basal-cache: hit / miss; counted in /metrics). Per API key with "
                         "--api-keys; without it shared by every client, so a client can tell whether the same request "
                         "was answered before: keep it off where clients must not learn of each other's requests. Off "
                         "by default")
    ap.add_argument("--response-cache-ttl", dest="response_cache_ttl", type=_positive(float), default=None,
                    metavar="S", help="--response-cache-mb: a response is kept at most S seconds (default 600)")
    ap.add_argument("--chat-classify", dest="chat_classify", choices=["off", "on"], default="off",
                    help="also serve POST /v1/chat/completions for an LLM gateway's classification prompt (a numbered "
                         "list of options, \"answer with the number, or 0 if none\"): answered by one choice decision, "
                         "the chosen number as the reply (docs/API.md); other chat requests answer 400")
    ap.add_argument("--max-body-mb", dest="max_body_mb", type=_positive(float), default=MAX_BODY_BYTES / 2**20,
                    metavar="MB", help="a request body over MB megabytes (MiB) answers 413 before it is read whole. "
                                       "Default %(default)g: the largest media request (8 items of 20 MB) fits")
    ap.add_argument("--max-branches", dest="max_branches", type=_positive(int), default=MAX_BRANCHES, metavar="N",
                    help="a request with more than N branches (a question counts 1, a multi question or a tool set "
                         "one per label) answers 422 before it is rendered. Default %(default)s")
    ap.add_argument("--max-requests", dest="max_requests", type=_positive(int), default=MAX_REQUESTS, metavar="N",
                    help="at most N requests in flight at once (their bodies being read, queued, prepared or in the "
                         "engine); one beyond them answers 503 (code OVERLOADED, Retry-After: 1) before its body is "
                         "read. A rank question's own requests do not count: at most half of N of them run at once, "
                         "all rank questions together. Default %(default)s")
    ap.add_argument("--max-prompt-mb", dest="max_prompt_mb", type=_positive(float), default=MAX_PROMPT_MB,
                    metavar="MB", help="a request whose prompts would hold more than MB MiB of text (each prompt holds "
                                       "the state, its question and options; counted in characters before anything is "
                                       "rendered, once per option order) answers 422. Default %(default)s")
    ap.add_argument("--request-timeout", dest="request_timeout", type=_positive(float), default=None, metavar="S",
                    help="a request not answered in S seconds answers 504 (code TIMEOUT); its work still queued is "
                         "dropped, an engine call already running finishes. Default: none")
    ap.add_argument("--body-timeout", dest="body_timeout", type=_positive(float), default=BODY_TIMEOUT_S, metavar="S",
                    help="a request body not whole S seconds after its headers answers 408 (code REQUEST_TIMEOUT) and "
                         "gives back its --max-requests place. Default %(default)s")
    ap.add_argument("--shutdown-timeout", dest="shutdown_timeout", type=_positive(float), default=SHUTDOWN_S,
                    metavar="S", help="on SIGTERM / SIGINT / SIGHUP the requests in flight get at most S seconds to "
                                      "finish; then they are cancelled and the exit handlers run (the vLLM servers of "
                                      "--think and --chat stopped). Default %(default)s")
    ap.add_argument("--stall-s", dest="stall_s", type=_stall_arg, default="auto", metavar="auto|S|off",
                    help="an engine call stalled (a hung GPU call): auto (the default, 3.0) = one that has run past "
                         f"{STALL_FACTOR} times its expected time (its prompt tokens at the measured speed), at "
                         f"least {STALL_FLOOR_S:g} s. Then every thread's stack is printed once, its requests and "
                         "those waiting get 503 ENGINE_STALLED (Retry-After), and GET /health answers 503 {\"status\": "
                         "\"stalled\"} until it ends, so a router sends this server nothing. S: /health answers 503 "
                         "while a call (main lane) has run longer than S seconds, as before 3.0, and the call is failed "
                         "at the larger of S and the auto limit. off: neither")
    ap.add_argument("--stall-exit", dest="stall_exit", choices=["on", "off"], default="off",
                    help="on: a stalled server exits (status 70) after failing its requests, so that its supervisor "
                         "starts it again (a stuck engine thread cannot be stopped from Python); the container image "
                         "sets it. Default: off")
    ap.add_argument("--rank-max-candidates", dest="rank_max_candidates", type=_positive(int), default=rank.MAX_CANDIDATES,
                    metavar="N", help="rank questions (experimental): at most N candidates per request, all its rank "
                                      "questions together (HTTP 422 above; every 50 take one engine request through "
                                      "the shared queue). Default %(default)s")
    ap.add_argument("--api-keys", default=None, metavar="PATH",
                    help="JSON API key file; when set, require a key for every endpoint except GET and HEAD /health")
    ap.add_argument("--cors-origins", default="", help="comma-separated browser origins allowed by CORS (\"*\": any); "
                    "a page of another site, not among them, is refused (403) a request that acts (not GET)")
    ap.add_argument("--allowed-hosts", dest="allowed_hosts", default=None, metavar="H[,H...]",
                    help="the Host names a request may give (and the hosts of web pages that may call it), besides "
                         "localhost / 127.0.0.1 / ::1; others answer 403. Default: checked only when bound to a "
                         "loopback --host without --api-keys (a web page cannot reach the server through DNS "
                         "rebinding); \"*\": never checked")
    ap.add_argument("--host", type=_bind_host, default="127.0.0.1",
                    help="the address to listen on (default %(default)s: this machine only; 0.0.0.0: every "
                         "interface, to serve other machines, with --api-keys)")
    ap.add_argument("--port", type=_port, default=8000)
    ap.add_argument("--error-format", dest="error_format", choices=["basal", "openai"], default="basal",
                    help="body of a failed request: {\"error\": message} (basal) or {\"error\": {\"message\", \"type\", "
                         "\"code\"}} (openai, as OpenAI-style servers answer); the status codes are the same")
    ap.add_argument("--mcp", choices=["off", "on"], default="off",
                    help="also serve MCP (streamable HTTP) at /mcp for agents: tools decide and decide_many over the "
                         "same queue (needs basal-engine[mcp]; without --api-keys no authentication, like the HTTP API: bind "
                         "--host 127.0.0.1 for agents on this machine; with --api-keys /mcp needs a key too)")
    ap.add_argument("--mcp-tree", dest="mcp_tree", default=None, metavar="TREE.jsonl",
                    help="with --mcp on: also the tools navigate and read_page over this basal-navigate tree "
                         "(basal-navigate build), through the same queue")
    ap.add_argument("--mcp-navigate", dest="mcp_navigate", default=None, metavar="JSON",
                    help="with --mcp-tree: basal.navigate.Navigator's settings as JSON, e.g. '{\"levels\": [{\"keep\": "
                         "10}], \"final\": {\"top\": 20}}' (default: those of basal-navigate search)")
    ap.add_argument("--ui", choices=["off", "on", "full"], default="off",
                    help="also serve a live page of this server at /ui: status, traffic since start, state cache, GPU "
                         "and host telemetry, configuration and the recent requests (their metadata, never their "
                         "text), polled from /ui/state; each request adds one append to an in-memory ring. full: the "
                         "page also shows the last 200 requests and their answers (kept in memory, visible to whoever "
                         "can open the page). Open one page at a time: each open page reads the state once a second, "
                         "and more pages can slow requests down (one H100, 8 clients: p50 +0.4-2.2%% with 1-2 pages, "
                         "+5.2%% with full and 1 page; 1 client: answers byte-identical; docs/SERVING.md, Live web "
                         "page). With --api-keys the page asks for a key; without, it is open to whoever reaches the "
                         "port")
    from .think import add_think_args  # --think off|auto (experimental; off = this server unchanged)
    add_think_args(ap)
    from .chat_sidecar import add_chat_args  # --chat off|sidecar (experimental; off = this server unchanged)
    add_chat_args(ap)
    return ap


class Starting:
    """basal-serve while the model loads and warms up (2.5): the port answers every request with HTTP 503
    {"status": "starting"} (a router or a load balancer sees a server that is not ready, not a closed port), from a
    small thread server; stop() frees the port for the real one. Start-up stays in the main thread (CUDA graphs,
    torch.compile)."""

    def __init__(self, host, port):
        import io
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        max_head = MAX_HEAD_BYTES
        head_timeout = HEAD_TIMEOUT_S

        class H(BaseHTTPRequestHandler):
            timeout = head_timeout

            def _send_raw(self, status_line, msg):
                body = msg.encode("ascii")
                try:
                    self.connection.settimeout(min(5.0, max(1.0, head_timeout)))
                    self.wfile.write(
                        status_line
                        + b"Content-Type: text/plain; charset=utf-8\r\n"
                        + f"Content-Length: {len(body)}\r\n".encode("ascii")
                        + b"Connection: close\r\n\r\n"
                        + body
                    )
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_WR)
                    # Drain already-buffered peer bytes (up to 64 KiB) so close() sends FIN rather than TCP RST
                    self.connection.settimeout(0.05)
                    drained = 0
                    while drained < 65536:
                        more = self.connection.recv(4096)
                        if not more:
                            break
                        drained += len(more)
                except OSError:
                    pass
                self.close_connection = True

            def handle_one_request(self):
                deadline = time.monotonic() + head_timeout
                buf = bytearray()
                head = None
                lead = 0
                try:
                    while True:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError()
                        self.connection.settimeout(rem)
                        chunk = self.connection.recv(4096)
                        if not chunk:
                            self.close_connection = True
                            return
                        buf.extend(chunk)
                        while lead < len(buf) and buf[lead] in (10, 13):
                            lead += 1
                        if lead > max_head:
                            self._send_raw(b"HTTP/1.1 431 Request Header Fields Too Large\r\n",
                                           "Request header fields too large.")
                            return
                        if lead < len(buf):
                            nl = buf.find(b"\n", lead)
                            if nl >= 0:
                                first = bytes(buf[lead:nl + 1])
                                if len(first.rstrip(b"\r\n").split()) < 3:
                                    if nl + 1 > max_head:
                                        self._send_raw(b"HTTP/1.1 431 Request Header Fields Too Large\r\n",
                                                       "Request header fields too large.")
                                        return
                                    head = first
                                    break
                                # look for end of headers (\r\n\r\n, \n\r\n, \r\n\n, or \n\n)
                                end = _find_head_end(buf[lead:])
                                if end >= 0:
                                    if lead + end > max_head:
                                        self._send_raw(b"HTTP/1.1 431 Request Header Fields Too Large\r\n",
                                                       "Request header fields too large.")
                                        return
                                    head = bytes(buf[lead:lead + end])
                                    break
                        if len(buf) > max_head:
                            self._send_raw(b"HTTP/1.1 431 Request Header Fields Too Large\r\n",
                                           "Request header fields too large.")
                            return
                except TimeoutError:
                    self._send_raw(b"HTTP/1.1 408 Request Timeout\r\n", "Request header timeout.")
                    return
                except OSError:
                    self.close_connection = True
                    return
                if lead + len(head) > max_head:
                    self._send_raw(b"HTTP/1.1 431 Request Header Fields Too Large\r\n",
                                   "Request header fields too large.")
                    return
                self.connection.settimeout(head_timeout)
                nl = head.find(b"\n")
                self.raw_requestline = head[:nl + 1]
                orig_rfile = self.rfile
                self.rfile = io.BytesIO(head[nl + 1:])
                try:
                    if not self.parse_request():
                        return
                    method = getattr(self, "do_" + self.command)
                    method()
                    self.wfile.flush()
                except OSError:
                    pass
                finally:
                    self.rfile = orig_rfile
                    self.close_connection = True

            def _answer(self):
                body = b'{"status": "starting"}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Retry-After", "5")
                self.end_headers()
                if self.command != "HEAD":  # HEAD gets the status and the headers of GET, never a body
                    self.wfile.write(body)

            def __getattr__(self, name):  # any method (TRACE, CONNECT, a made-up one) gets the same answer, not a 501
                if name.startswith("do_"):
                    return self._answer
                raise AttributeError(name)

            def log_message(self, *_):
                pass
        import socket

        bind_host = _bind_host(host)
        family = _socket_family(bind_host, port)

        class Placeholder(ThreadingHTTPServer):  # (its own class: setting ThreadingHTTPServer's changed it everywhere)
            # an IPv6 host (--host :: or an IPv6-only hostname) too; HTTPServer already reuses the address
            address_family = family
        self.ephemeral = port == 0
        self.port = None
        try:
            self.httpd = Placeholder((bind_host, port), H)
        except OSError as e:  # the port is taken: start without it (uvicorn reports the port when it binds)
            print(f"basal: warning: no 503 answers during start-up on port {port}: {e}", flush=True)
            self.httpd = None
            return
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        # a process forked during start-up (vLLM's engine core) would hold a copy of this listening socket for its
        # whole life, so the port stayed taken after stop() and the real server's bind failed (address already in
        # use): the child closes its copy at once
        sock = self.httpd.socket
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=sock.close)

    def handoff(self):
        """Stop serving 503 responses and return the bound listening socket without closing it (for --port 0)."""
        if self.httpd is None:
            return None
        sock = self.httpd.socket
        self.httpd.shutdown()
        self.httpd = None
        return sock

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def error_code(e):
    """The code of a failed request's error: INVALID_REQUEST (422), OVERLOADED (503 beyond --max-requests),
    OUT_OF_MEMORY (503), ENGINE_STALLED (503, --stall-s), TIMEOUT (504), INTERNAL_ERROR (500)."""
    if isinstance(e, (Overloaded, TimedOut, EngineStalled)):
        return e.code
    return {422: "INVALID_REQUEST", 503: "OUT_OF_MEMORY", 500: "INTERNAL_ERROR"}[http_status(e)]


def reply_message(e, status):
    """The message of a failed request's reply: its error's text, except for a server error (HTTP 500), whose text
    can hold local paths or driver messages, and out of GPU memory (503), whose driver message names the card's
    capacity and use. Those replies name the request id instead, under which the server's log has the error."""
    rid = REQUEST_ID.get()
    if status == 503 and out_of_memory(e):
        return (f"out of GPU memory{f' (request id {rid})' if rid else ''}: retry later, or send a shorter request "
                "or fewer questions; the server's log has the details")
    if status != 500:
        return str(e)
    return f"internal server error{f' (request id {rid})' if rid else ''}: the server's log has its cause"


def error_body(e, error_format="basal"):
    """The body and status of a failed request: {"error": message, "code": code} (a 422 adds "detail"); with
    --error-format openai {"error": {"message", "type", "code"}}, the shape of OpenAI-style servers (vLLM's
    structured-diffusion example among them). A refused decision rule (DecisionRuleRefused) adds its
    "decision_rules_code" (in the error object of the openai format). The message: reply_message."""
    status = http_status(e)
    why = getattr(e, "decision_rules_code", None) if status == 422 else None
    if error_format == "openai":
        kind = "validation_error" if status == 422 else "server_error"
        err = {"message": reply_message(e, status), "type": kind, "code": status}
        return {"error": {**err, "decision_rules_code": why} if why else err}, status
    code = error_code(e)
    body = {"error": reply_message(e, status), "code": code}
    if why:
        body["decision_rules_code"] = why
    if status == 422:
        body["detail"] = [{"loc": ["body"], "msg": str(e), "type": "value_error"}]
    return body, status


def http_app(srv, mode, mcp=None, error_format="basal", ui=None):
    """The app of basal-serve: POST /v1/systemone and /v1/basal, POST /v1/decisions (OpenAI's Decisions API), GET
    /v1/models, /v1/capabilities (and /capabilities), /health and /metrics; mcp: (routes,
    lifespan) of --mcp on. A failed request answers error_body with http_status: 422 invalid request, 503 out of GPU memory, 500
    any other server error. ui: the basal.ui.UI of --ui on (its decision routes recorded, and GET /ui/state)."""
    from contextlib import asynccontextmanager, nullcontext

    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.requests import ClientDisconnect
    from starlette.responses import JSONResponse, PlainTextResponse, Response
    from starlette.routing import Route
    from . import __version__
    from . import decisions as dec
    from .response_cache import relog
    counts = {"requests": 0, "failed": 0, "seconds": 0.0}  # GET /metrics
    failures = dict.fromkeys(ERROR_CODES, 0)  # failed requests by error_code (an invalid request, overload, the engine)
    cache_seen = {"stats": None, "at": 0}  # the last state-cache snapshot /metrics read, and its Unix time

    quiet = {"until": 0.0, "lines": 0, "hidden": 0}  # the failed requests' lines of the current LOG_WINDOW_S

    def logged(e):
        """The failed request on stderr: one line with its request id, plus the traceback for a server error (HTTP
        500), whose cause is in the server (the line alone hid a TypeError deep in the engine). The reply never
        carries the traceback, nor a server error's text (reply_message). Every server error is printed; of the
        others (an invalid request, an overload) at most LOG_BURST lines per LOG_WINDOW_S, the rest counted and the
        count printed after the window, so a client that sends invalid requests in a loop cannot flood the log."""
        status, now = http_status(e), time.monotonic()
        if now >= quiet["until"]:
            if quiet["hidden"]:
                print(f"basal: {quiet['hidden']} more failed requests in {LOG_WINDOW_S:g} s were not printed (GET "
                      "/metrics counts failed requests by code)", file=sys.stderr, flush=True)
            quiet.update(until=now + LOG_WINDOW_S, lines=0, hidden=0)
        if status == 500 or quiet["lines"] < LOG_BURST:
            quiet["lines"] += 1
            rid = REQUEST_ID.get()
            print(f"basal: request failed{f' ({rid})' if rid else ''}: {type(e).__name__}: {str(e)[:300]}",
                  file=sys.stderr, flush=True)
        else:
            quiet["hidden"] += 1
        if status == 500:
            traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)
            sys.stderr.flush()
        if out_of_memory(e):  # the failed forward's blocks back to the GPU: kept by the allocator, they failed the
            release_gpu_memory()  # next requests too (ultra, 20 Oct; on MPS the error is a RuntimeError)
        return e

    async def tool_call(body):
        """An MCP tool call (--mcp on, mcp_server.http), served as a decision route serves a request: counted in
        /metrics, and a failure logged (a server error with its traceback, the GPU's cache emptied after an
        out-of-memory error) and worded as a route's reply (reply_message: a server error names the request id, its
        text stays in the log). The agent got the exception's own text, with local paths or driver messages."""
        t = time.perf_counter()
        counts["requests"] += 1
        status = 200
        try:
            return await getattr(srv, "serve", srv.decide)(body)
        except Exception as e:  # noqa: BLE001
            status = http_status(e)
            counts["failed"] += 1
            failures[error_code(e)] += 1
            raise RuntimeError(reply_message(logged(e), status)) from None
        finally:
            dt = time.perf_counter() - t
            counts["seconds"] += dt
            if ui is not None and hasattr(ui, "record_call"):
                ui.record_call("/mcp", status, dt, body, key=API_KEY.get())
    if mcp is not None:
        srv.tool_call = tool_call

    def retry(e):  # (an overloaded server: when to ask again)
        return {"Retry-After": "1"} if isinstance(e, Overloaded) else {"Retry-After": "5"} \
            if isinstance(e, EngineStalled) else None

    def failed(e):
        body, status = error_body(logged(e), error_format)
        return JSONResponse(body, status_code=status, headers=retry(e))


    def route(answer, error, multipart=False, cached=True):
        """A decision route: the body read once (request_json) within --max-requests (a Slot taken before it is
        read: a request beyond them is refused before its body is read, and one admitted keeps its place until its
        serve takes it over: ADMITTED), answer(body) -> its JSON response, error(e) -> the response of a failure; every
        request counted for /metrics (a body that is not JSON too). A client that disconnects, while it sends the
        body or while its request is served (until_disconnect: its queued work is dropped), gets the 499 that nobody
        reads; that is no failure. cached: the route's responses may go to --response-cache-mb (not a chat completion,
        whose id and time are its own)."""
        async def handle(request):
            t = time.perf_counter()
            counts["requests"] += 1
            slot = None
            REQUEST_ID.set(request.scope.get("basal.request_id"))  # (the log's request_id; its serve task copies it)
            try:
                slot = Slot(srv) if hasattr(srv, "overloaded") else None  # (a server stand-in without the cap)
                ctype = request.headers.get("content-type", "")
                parts = None  # (a multipart request's parts, read once: its body and its response cache key)
                if is_multipart(ctype):  # (3.0: the JSON request and its media as parts, /v1/systemone and /v1/basal)
                    if not multipart:
                        raise RequestError("multipart/form-data is taken on /v1/systemone and /v1/basal; this route "
                                           "takes JSON")
                    raw = await request.body()
                    if len(raw) > BIG_BODY and hasattr(srv, "read_pool"):
                        def parse_mp():
                            ps = read_multipart(raw, ctype)
                            return ps, multipart_body(raw, ctype, ps)
                        parts, body = await asyncio.get_running_loop().run_in_executor(srv.read_pool(), parse_mp)
                    else:
                        parts = read_multipart(raw, ctype)
                        body = multipart_body(raw, ctype, parts)
                    request._json = body  # (--ui reads it there)
                else:  # (a long body: parsed, and on the System One routes checked, in the read threads)
                    reads = srv.read_pool() if hasattr(srv, "read_pool") else None
                    body = await request_json(request, reads, check=multipart)
                cache = getattr(srv, "response_cache", None) if cached else None
                if cache is not None:  # --response-cache-mb: the bytes of the same request answered before
                    record = request.scope.get("basal.api_key")  # (--api-keys: the key protect matched; never shared)
                    client = record.get("sha256", "").lower() if isinstance(record, dict) else ""
                    key = cache.key(request.url.path, await request.body(), client,
                                    None if parts is None else multipart_key(parts))  # (not its random boundary)
                    hit = cache.get(key)
                    if hit is not None:
                        if getattr(srv, "log", None) or getattr(srv, "think_log", None):
                            relog(srv.log or srv.think_log, hit[1], request.scope.get("basal.request_id"))
                        return Response(hit[0], media_type="application/json", headers={"x-basal-cache": "hit"})
                    LOGGED.set([])
                    UNCACHEABLE.set([])
                ADMITTED.set(slot)  # (this request's task: its serve task copies it)
                out = await until_disconnect(request, answer(body))
                if out is None:
                    return JSONResponse(*CLIENT_GONE)
                response = JSONResponse(out)
                if cache is not None and not UNCACHEABLE.get():
                    cache.put(key, response.body, LOGGED.get())
                    response.headers["x-basal-cache"] = "miss"
                return response
            except ClientDisconnect:  # the client left while sending the body: as when it leaves later (not a 500)
                return JSONResponse(*CLIENT_GONE)
            except Exception as e:  # noqa: BLE001
                counts["failed"] += 1
                failures[error_code(e)] += 1
                return error(e)
            finally:
                CHECKED.set(None)  # (this request's body: not kept past it)
                LOGGED.set(None)
                UNCACHEABLE.set(None)
                if slot is not None:
                    slot.release()  # (nothing once serve has taken it over)
                counts["seconds"] += time.perf_counter() - t
        return handle

    async def as_decision(body):
        """POST /v1/decisions (OpenAI's Decisions API, basal/decisions.py): the System One request it stands for,
        decided as POST /v1/systemone."""
        check_json(body, finite=())  # (to_systemone reads it recursively)
        s1, specs = dec.to_systemone(body)
        return dec.to_decision(await srv.serve(s1), specs)

    def decision_failed(e):
        """An error of /v1/decisions in OpenAI's shape (400 for an invalid request)."""
        status = 400 if isinstance(logged(e), RequestError) else http_status(e)
        body = dec.error_body(e, status)
        body["error"]["message"] = reply_message(e, status)  # (a server error's text stays in the log)
        return JSONResponse(body, status_code=status, headers=retry(e))

    systemone, decisions = route(lambda body: srv.serve(body), failed, multipart=True), route(as_decision,
                                                                                             decision_failed)

    async def as_chat(body):
        """POST /v1/chat/completions (--chat-classify on, basal/chat.py): a gateway's "pick 1..n or 0" prompt as the
        choice question it stands for, answered as a chat completion whose message is the number."""
        from . import chat
        cap = getattr(srv.backend, "max_codes", None)

        def convert():  # (the body's walk and the lists' search: in a read thread, off the event loop)
            check_json(body, finite=())
            lim, most = getattr(srv, "context", None), getattr(srv, "token_chars", None)
            ctx_cap = lim[0] * most if lim and most else None
            max_chars = ctx_cap if getattr(srv, "overflow", "refuse") == "refuse" else None
            return chat.to_systemone(body, srv.max_options if cap is None else min(srv.max_options, cap),
                                     max_prompt=getattr(srv, "max_prompt", None),
                                     max_chars=max_chars, max_instr_chars=ctx_cap)
        if hasattr(srv, "read_pool"):
            s1, crit = await asyncio.get_running_loop().run_in_executor(srv.read_pool(), convert)
        else:
            s1, crit = convert()
        return chat.to_completion(await srv.serve(s1), crit, body, srv.name)
    chat_route = route(as_chat, decision_failed, cached=False)  # (each reply has its own id and time)

    async def models(_):
        if not (hasattr(srv, "_model_content") and hasattr(srv, "_model_weights")):  # (the model folder's files,
            # read once: off the event loop in read_pool, and the first calls that come together wait for one read)
            if getattr(srv, "_identity_read", None) is None:
                pool = srv.read_pool() if hasattr(srv, "read_pool") else None

                async def read():
                    try:
                        await asyncio.get_running_loop().run_in_executor(
                            pool, lambda: (content_of(srv), weights_of(srv)))
                    finally:  # (before the calls that wait see the result: a failed read is never the next call's; a
                        # done callback runs after them where the executor's future is done at once, Python 3.13.17)
                        srv._identity_read = None
                srv._identity_read = asyncio.get_running_loop().create_task(read())
            await asyncio.shield(srv._identity_read)  # (a call that ends early leaves the read to the others)
        chat = getattr(srv, "chat_sidecar", None)  # (--chat sidecar)
        return JSONResponse({"models": [models_entry(srv, mode)], **({"chat": chat.status()} if chat else {})})

    async def capabilities(_):
        return JSONResponse(capabilities_payload(srv, mode, mcp=bool(mcp), ui=ui is not None))

    async def health(_):
        body, status = srv.health() if hasattr(srv, "health") else ({"status": "ok", **srv.load()}, 200)
        chat = getattr(srv, "chat_sidecar", None)  # (--chat sidecar: reported beside the engine, its status unchanged)
        return JSONResponse(dict(body, chat=chat.status()) if chat else body, status_code=status)

    def lanes(load, long):
        """--long-lane: the requests waiting / running by lane (2.8), in families of their own so that a sum over
        basal_requests_waiting stays the total."""
        if long is None:
            return []
        return [("basal_lane_requests_waiting", "basal_requests_waiting by lane (main + long = the total)", "gauge",
                 [({"lane": "main"}, load["queued"] - long["queued"]), ({"lane": "long"}, long["queued"])]),
                ("basal_lane_requests_running", "basal_requests_running by lane (long: in a long-lane engine call)",
                 "gauge", [({"lane": "main"}, load["running"] - long["running"]), ({"lane": "long"}, long["running"])])]

    async def metrics(_):
        """Prometheus metrics (2.5): the engine version and the served model, requests waiting / running (also under
        vLLM's names, which routers such as llm-d read), requests served / failed and their time, the state cache when
        there is one. The cache is read without waiting for its lock: while the engine holds it, the last snapshot is
        reported again (its time in basal_state_cache_snapshot_timestamp_seconds)."""
        load = srv.load()
        info = {"version": __version__, "model": srv.name, "mode": mode, "layout": getattr(srv, "layout", "canonical")}
        m = [("basal_build_info", "engine version, served model, mode and prompt layout", "gauge", [(info, 1)]),
             ("basal_requests_waiting", "requests waiting for the engine", "gauge", [({}, load["queued"])]),
             ("basal_requests_running", "requests in flight, not waiting", "gauge", [({}, load["running"])]),
             ("basal_requests_reading", "requests whose body is being read (they hold a --max-requests place)",
              "gauge", [({}, getattr(srv, "reading", 0))]),
             ("vllm:num_requests_waiting", "as basal_requests_waiting (vLLM's name)", "gauge", [({}, load["queued"])]),
             ("vllm:num_requests_running", "as basal_requests_running (vLLM's name)", "gauge", [({}, load["running"])]),
             *lanes(load, getattr(srv, "lane_load", lambda: None)()),
             ("basal_requests_total", "requests served (POST /v1/systemone, /v1/basal, /v1/decisions, /v1/chat/completions, MCP tool calls)",
              "counter",
              [({}, counts["requests"])]),
             ("basal_requests_failed_total", "requests answered with an error", "counter", [({}, counts["failed"])]),
             ("basal_request_errors_total", "those errors by code (INVALID_REQUEST: the client's request; OVERLOADED, "
              "TIMEOUT: the load; OUT_OF_MEMORY, INTERNAL_ERROR: the server)", "counter",
              [({"code": c}, n) for c, n in failures.items()]),
             ("basal_request_seconds_total", "time spent on those requests", "counter",
              [({}, round(counts["seconds"], 6))])]
        if hasattr(srv, "liveness"):  # where that time went: waiting for the engine, in its calls (main lane)
            call, waited = srv.liveness()
            m += [("basal_queue_wait_seconds_total", "time requests waited for the engine (until their first engine "
                   "call)", "counter", [({}, round(srv.queue_seconds, 6))]),
                  ("basal_engine_seconds_total", "time in engine calls (main lane and media calls)", "counter",
                   [({}, round(srv.engine_seconds, 6))]),
                  ("basal_engine_calls_total", "engine calls (main lane and media calls)", "counter",
                   [({}, srv.engine_calls_done)]),
                  ("basal_engine_call_running_seconds", "how long the oldest engine call of the main lane or media "
                   "running now has run (0: none of those; --long-lane calls are not counted, they have their own "
                   "stall limit; --stall-s S: GET /health answers 503 above it)", "gauge", [({}, round(call, 3))]),
                  ("basal_engine_stalls_total", "engine calls found stalled (--stall-s: their requests got 503 "
                   "ENGINE_STALLED)", "counter", [({}, srv.stalls)]),
                  ("basal_queue_oldest_seconds", "how long the oldest request waiting for the engine has waited",
                   "gauge", [({}, round(waited, 3))])]
        cache = getattr(srv.backend, "state_cache", None)
        if cache is not None:
            st = cache.stats(blocking=False)
            if st is not None:
                cache_seen.update(stats=st, at=round(time.time(), 3))
            st = cache_seen["stats"]
            if st is not None:
                m += [("basal_state_cache_bytes", "bytes of cached states", "gauge", [({}, st["used_bytes"])]),
                      ("basal_state_cache_budget_bytes", "--state-cache-gb", "gauge", [({}, st["budget_bytes"])]),
                      ("basal_state_cache_entries", "cached states", "gauge", [({}, st["entries"])]),
                      ("basal_state_cache_hits_total", "requests whose state was cached", "counter",
                       [({}, st["hits"])]),
                      ("basal_state_cache_misses_total", "requests whose state was not", "counter",
                       [({}, st["misses"])]),
                      ("basal_state_cache_prefix_hits_total", "states that began with a cached one", "counter",
                       [({}, st["prefix_hits"])]),
                      ("basal_state_cache_evictions_total", "states evicted for the budget", "counter",
                       [({}, st["evictions"])])]
                if "disk_entries" in st:  # --state-cache-dir
                    m += [("basal_state_cache_disk_bytes", "bytes of state files", "gauge", [({}, st["disk_bytes"])]),
                          ("basal_state_cache_disk_entries", "state files", "gauge", [({}, st["disk_entries"])]),
                          ("basal_state_cache_disk_loads_total", "states read from disk (also as the prefix of a "
                           "longer one)", "counter", [({}, st["disk_loads"])]),
                          ("basal_state_cache_disk_writes_total", "states written to disk", "counter",
                           [({}, st["disk_writes"])]),
                          ("basal_state_cache_disk_write_drops_total", "writes dropped (queue full, or a state over "
                           "--state-cache-disk-gb)", "counter",
                           [({}, st["disk_write_drops"])]),
                          ("basal_state_cache_disk_errors_total", "state files refused or unreadable", "counter",
                           [({}, st["disk_errors"])]),
                          ("basal_state_cache_disk_evictions_total", "state files removed for the budget", "counter",
                           [({}, st["disk_evictions"])])]
            m.append(("basal_state_cache_snapshot_timestamp_seconds", "Unix time of the cache values above (0: none "
                      "read yet)", "gauge", [({}, cache_seen["at"])]))
        if getattr(srv, "response_cache", None) is not None:  # --response-cache-mb
            m += srv.response_cache.metrics()
        return PlainTextResponse(prometheus(m), media_type="text/plain; version=0.0.4")

    mcp_routes, mcp_run = mcp or ([], None)

    @asynccontextmanager
    async def lifespan(_app):
        gate = getattr(srv, "gate", None)
        if gate is not None and not (getattr(srv, "stalled", None) or {}).get("main"):
            gate.main_stall(False)
        tasks = [start_worker(srv, srv.worker, "main")]
        if srv.long_tokens is not None:
            tasks.append(start_worker(srv, srv.long_worker, "long"))
        async with mcp_run() if mcp_run else nullcontext():
            yield
        if gate is not None:
            gate.main_stall(True)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for car in (getattr(srv, "chat_sidecar", None), getattr(srv, "sidecar", None)):  # (--chat sidecar, --think)
            if car is not None and hasattr(car, "aclose"):
                await car.aclose()  # (their clients' connections: never closed)

    routes = [Route("/v1/systemone", systemone, methods=["POST"]), Route("/v1/basal", systemone, methods=["POST"]),
              Route("/v1/decisions", decisions, methods=["POST"]), Route("/v1/models", models),
              Route("/v1/capabilities", capabilities), Route("/capabilities", capabilities),
              Route("/health", health), Route("/health/", health), Route("/metrics", metrics), *mcp_routes]
    if getattr(srv, "chat_classify", False):  # (--chat-classify on)
        routes.append(Route("/v1/chat/completions", chat_route, methods=["POST"]))
    elif getattr(srv, "chat_sidecar", None) is not None:  # (--chat sidecar: the chat server's, basal/chat_sidecar.py)
        routes.append(Route("/v1/chat/completions", srv.chat_sidecar.proxy, methods=["POST"]))
    limit = [Middleware(limit_body, getattr(srv, "max_body", MAX_BODY_BYTES),  # (413 before a body is read whole)
                        getattr(srv, "body_timeout", BODY_TIMEOUT_S))]
    return Starlette(routes=ui.routes(routes, counts) if ui is not None else routes, lifespan=lifespan,
                     middleware=limit)


def mcp_navigation(a):
    """--mcp on: the mcp package must import; --mcp-tree / --mcp-navigate: the tree and Navigator's settings
    (mcp_server.navigation), or None. SystemExit when one is wrong or given without --mcp on: before the model loads."""
    if a.mcp != "on":
        if a.mcp_tree or a.mcp_navigate:
            raise SystemExit("--mcp-tree and --mcp-navigate need --mcp on")
        return None
    from .mcp_server import available, navigation
    missing = available()
    if missing:
        raise SystemExit(missing)
    if a.mcp_navigate is not None and a.mcp_tree is None:
        raise SystemExit("--mcp-navigate needs --mcp-tree")
    return navigation(a.mcp_tree, a.mcp_navigate) if a.mcp_tree else None


def served_mode(srv, a):
    """The mode GET /v1/capabilities, /v1/models and /metrics name: --mode's, or the server's label ("fp8
    (experimental)": a Qwen3.5 model in FP8 at a shape that has not passed its gate, --fp8-experimental on)."""
    return getattr(srv, "mode_label", None) or a.mode


def served_app(srv, a, mcp=None, ui=None):
    """The ASGI app basal-serve runs: http_app behind the API keys (protect), request ids, the UI page and the Origin
    check (a page of another site is refused); when auth.allowed_hosts says so (a loopback --host without --api-keys,
    or --allowed-hosts), the Host check too. Bound to the network without --api-keys: a warning at start-up."""
    from .auth import ApiKeys, allowed_hosts, host_check, loopback, normalize_cors_origins, protect, request_ids
    origins = normalize_cors_origins(a.cors_origins)
    app = protect(http_app(srv, served_mode(srv, a), mcp, a.error_format, ui),
                  ApiKeys(a.api_keys) if a.api_keys else None, origins)
    app = request_ids(ui.page(app) if ui is not None else app)
    hosts = allowed_hosts(a.host, getattr(a, "allowed_hosts", None), a.api_keys)
    app = host_check(app, hosts, origins)  # (outermost: a page of another site is refused before anything reads it)
    if hosts is not None:
        print(f"basal: requests must name {', '.join(sorted(hosts))} as their host (--allowed-hosts to widen)",
              flush=True)
    if not loopback(a.host) and not a.api_keys:
        print(f"basal: warning: --host {a.host} without --api-keys: anyone who can reach port {a.port} can use this "
              "server" + (", and a web page can reach it through DNS rebinding" if hosts is None else "")
              + "; give --api-keys PATH, or --host 127.0.0.1 to serve this machine only", file=sys.stderr, flush=True)
    return app


def pin_device():
    """BASAL_DEVICE=cuda:N at start-up (engine.pin_basal_device): that GPU made the current device; an index beyond
    the host's GPUs stops the start with the reason."""
    from .engine import pin_basal_device
    try:
        pin_basal_device()
    except ValueError as e:
        raise SystemExit(str(e)) from None


def parse_cli(argv=None):
    """basal-serve's arguments (default: sys.argv's), with --chat-vllm-args always taking the next argument as its value
    (chat_sidecar.join_values)."""
    from .chat_sidecar import join_values
    return parser().parse_args(join_values(sys.argv[1:] if argv is None else list(argv)))


def main():
    from . import cli
    cli.warn_mixed_install()  # basal 2.x next to basal-engine: one line
    exit_on_sigterm()  # SIGTERM (kill, docker stop) runs the exit handlers: the merged adapter copy, the vLLM sidecar
    a = parse_cli()
    pin_device()  # (BASAL_DEVICE=cuda:N: before default_mode and the other checks read a GPU)
    if a.api_keys and not Path(a.api_keys).is_file():  # the file is re-read while running, so only a warning
        print(f"warning: --api-keys {a.api_keys}: no such file; every request gets 401 until it exists", file=sys.stderr)
    refuse_lean_flex(a.lean, a.tree)  # before default_mode, which resolves the model on CUDA GPUs without FA3
    a.mode = a.mode or default_mode(a.model, a.revision)
    validate_quant(a.mode, a.quant)
    why = compiler_refused(a.mode, a.model, a.revision)  # (before the model downloads and loads, not inside Triton)
    if why:
        raise SystemExit(why)
    a.mcp_navigation = mcp_navigation(a)  # (before the model loads: the tree and its settings are checked first)
    chat_on = getattr(a, "chat", "off") != "off"
    if chat_on or getattr(a, "chat_model", None) or getattr(a, "chat_url", None) or getattr(a, "chat_name", None):
        from .chat_sidecar import refused as chat_refused
        why = chat_refused(a, MODES[a.mode][0])
        if why:
            raise SystemExit(why)
    # every check that needs no model, also before --think auto's or --chat sidecar's vLLM server starts: those ran in
    # Server.__init__ only (again there), after the vLLM server was started and ready, which takes minutes
    serve_options(a)
    import uvicorn  # noqa: F401  (missing: an ImportError now, before the model loads; run_http serves with it)

    t0 = time.time()
    starting = Starting(a.host, a.port)  # 503 on the port until the model is ready
    if a.port == 0 and getattr(starting, "port", None):
        a.port = starting.port
    chat = None
    try:
        if chat_on:  # --chat sidecar: its server started and ready before the engine loads (basal/chat_sidecar.py)
            from .chat_sidecar import ChatSidecar
            chat = ChatSidecar.start(a, None if a.chat_model else resolve(a.model, a.revision, metadata_only=True))
        if a.think == "off":
            srv = Server(a)
        else:
            from .think import ThinkServer
            srv = ThinkServer(a)
        if chat is not None:
            srv.chat_sidecar = chat
    except BaseException as e:  # a failed start-up exits (exit 1), the port closes: never a half-started server
        starting.stop()
        if chat is not None:
            chat.close()
        if isinstance(e, SystemExit):
            raise
        traceback.print_exc()
        raise SystemExit(f"basal: start-up failed: {type(e).__name__}: {e}") from None
    attn = getattr(srv.backend, "attn", None)
    rows = getattr(srv.backend, "compact_kernel", None)  # compact rows: their kernel, and the template prefix with them
    fwd = getattr(srv.backend, "forward", None)  # MLX: basal's forward (what it merged) or mlx-lm's
    conv = getattr(srv.backend, "conv_kernel", None)  # Qwen3.5: the Gated DeltaNet convolution's kernel
    fla = getattr(srv.backend, "fla_configs", None)  # Qwen3.5 on CUDA: fla's kernel configs pinned or timed
    info = (f" attention {attn}" if attn else "") + (f" compact rows {rows}" if rows else "") \
        + (" template prefix" if rows and getattr(srv.backend, "template", None) else "") \
        + (f" convolution {conv}" if conv else "") + (f" fla configs {fla}" if fla else "") \
        + (f" forward {fwd}" if isinstance(fwd, str) else "") \
        + (" compute bfloat16" if getattr(srv.backend, "compute", None) == "bfloat16" else "") \
        + (f" adapter {srv.adapter.name} ({srv.backend.adapter_modules} layers)" if srv.adapter else "") \
        + long_lane_note(srv) \
        + (f" calibration {srv.cal_file if srv.adapter else Path(srv.cal_file).name}" if srv.cal and srv.cal_file
           else f" calibration {srv.cal_prefix_file if srv.adapter else Path(srv.cal_prefix_file).name}"
           if getattr(srv, "cal_prefix", None) and getattr(srv, "cal_prefix_file", None) else " uncalibrated")
    # everything built so far (weights, graphs, compiled code) lives as long as the server: out of the garbage
    # collector's sight, so a full collection no longer walks it (up to 1.4 s each at the end of start-up on 4.5B, and
    # a 2.9 s stall of one request under nsys, 20 Oct)
    gc.collect()
    gc.freeze()
    print(f"basal: model {a.model} mode {a.mode}{info} ready in {time.time() - t0:.0f}s on port {a.port}", flush=True)

    url_host = f"[{a.host}]" if ":" in a.host and not a.host.startswith("[") else a.host
    mcp = None
    if a.mcp == "on":
        from .mcp_server import http
        mcp = http(srv, a.host, navigate=a.mcp_navigation)
        print(f"basal: MCP (streamable HTTP) at http://{url_host}:{a.port}/mcp"
              + (f", navigate over {a.mcp_tree}" if a.mcp_navigation else ""), flush=True)
    ui = None
    if a.ui != "off":  # basal/ui.py: the page at /ui, its state at /ui/state
        from .ui import UI
        ui = UI(srv, a, a.mode, vars(parser().parse_args([])), t0, full=a.ui == "full")
        print(f"basal: web UI at http://{url_host}:{a.port}/ui" + (" (/ui/state needs an API key)" if a.api_keys else
              " (open to whoever reaches this port; --api-keys to require a key)")
              + ("; --ui full keeps the last 200 requests' text in memory for it" if a.ui == "full" else ""), flush=True)
    app = served_app(srv, a, mcp, ui)
    try:  # uvloop when available (uvicorn[standard]); bounded HTTP protocol always
        import uvloop  # noqa: F401
        fast = dict(loop="uvloop")
    except ImportError:
        fast = {}
    sock = starting.handoff() if getattr(starting, "ephemeral", False) else None
    if sock is None:
        starting.stop()
    run_http(app, a, sockets=[sock] if sock is not None else None, **fast)


def run_http(app, a, sockets=None, **kw):
    """uvicorn serving app on --host / --port. Its graceful shutdown is bounded by --shutdown-timeout: it waited
    without bound for every open request (a stream, a slow client), and `docker stop` / systemd then killed the
    process before its exit handlers ran."""
    import uvicorn
    host = _bind_host(a.host)
    if kw.get("http") in (None, "auto", "httptools", "h11"):
        kw["http"] = bounded_http_protocol()
    if kw.get("ws") in (None, "auto"):
        kw["ws"] = "none"
    if sockets is not None:
        config = uvicorn.Config(app, host=host, port=a.port, log_level="warning",
                                timeout_graceful_shutdown=getattr(a, "shutdown_timeout", SHUTDOWN_S), **kw)
        uvicorn.Server(config).run(sockets=sockets)
    else:
        uvicorn.run(app, host=host, port=a.port, log_level="warning",
                    timeout_graceful_shutdown=getattr(a, "shutdown_timeout", SHUTDOWN_S), **kw)


if __name__ == "__main__":
    main()
