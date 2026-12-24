"""Inference backends. Every backend exposes the same two calls:

  run(prompts, ids_list)          -> one probability list per prompt (softmax over its option letters)
  run_shared(groups[, policy])    -> groups = [(prompts, ids_list)]; the prompts of one group share a prefix (all option
                                     orders of one question, or every branch of a whole request: state once, ask many)

A prompt is a string or a list of token ids (the server tokenizes once and passes ids).

Backends:
  EagerBackend      plain PyTorch forward (reference, any GPU, Apple MPS or CPU); Gemma 4 (basal-omni) through
                    basal/gemma4.py: the shared prefix of a group once, the last layers at the answer rows only
  GraphBackend      static shapes + CUDA graphs, optional torch.compile, shared prefix for the two option orders,
                    token-budget batching, optional torchao FP8 / NVFP4 quantisation
  ExitGraphBackend  GraphBackend split into graph segments at trained early-exit layers; exit policy per request
  MPSBackend        GraphBackend's shared prefix + token-budget batching without graphs, on Apple MPS or the CPU
  VLLMBackend       vLLM: bf16 checkpoints, ModelOpt FP8 / NVFP4 ports, a repeatable preset, basal-omni media
  SGLangBackend     SGLang offline engine (1.5): the same letter readout from the log-probabilities of the option tokens
  MLXBackend        Apple Silicon, MLX / mlx-lm (1.5): MLX fp8 / fp4 exports or bf16 weights (optional 8-bit at load
                    time); shared-prefix KV cache; opt-in (2.5, --mlx-forward basal) for Llama and Gemma 4:
                    basal/mlx_forward.py, the last layers at the readout rows only, merged projections checked bit for
                    bit at load; Qwen3.5 (2.5, Gated DeltaNet: basal-omni-pico) in float32, with the prefix's
                    recurrent states
  GGUFBackend       a GGUF file in process through llama.cpp (llama-cpp-python; Metal, CUDA or CPU); shared prefix as
                    llama.cpp sequences
  EdgeBackend       (3.0.7) a GGUF file in basal-edge, the native decision forward (basal/edge.py; CPU, Vulkan, CUDA
                    or Metal): two-way models read as trained, one prompt per unit
  OllamaBackend     Ollama with the GGUF exports (1.5): raw prompt, one token, top log-probabilities of the letters
  LlamaCppBackend   llama.cpp server with the GGUF exports (1.5): token-id prompt, `n_probs` log-probabilities
  TPUBackend        (basal/tpu.py, extra basal-engine[tpu]; experimental) the same SOAM packing in JAX / XLA on Google TPU
"""
import copy
import functools
import gc
import hashlib
import inspect
import json
import math
import os
import re
import threading
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import adapter as adapter_module
from .prompt import (PREFILL, RequestError, check_option_tokenizer, model_option_isolation, model_prefix_bidir,
                     model_two_way, shared_length)
from .readout import WROWS_BYTES, CodeReadout, code_rows, logit_scales_of  # noqa: F401  (the one code readout; re-exported)


METADATA_FILES = ["*.json", "*.jinja", "*.model", "*.txt", "*.md", "Modelfile*"]  # tokenizer, template, calibration


def resolve(name, revision=None, metadata_only=False):
    """Local directory or Hugging Face repo id (downloaded once to the HF cache). metadata_only: tokenizer, chat
    template and calibration files only (the Ollama / llama.cpp modes, where the engine serves the GGUF weights)."""
    p = Path(name)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download
    # (prepared/: start-up kernels per GPU class; basal-serve fetches its own one, prepared.fetch. Left out of the
    # metadata download as well: its *.json would bring a prepared manifest into the snapshot without its kernels)
    return Path(snapshot_download(name, revision=revision, allow_patterns=METADATA_FILES if metadata_only else None,
                                  ignore_patterns=["prepared/*"]))


def default_device():
    """BASAL_DEVICE if set, else cuda, else Apple Silicon (mps), else cpu."""
    if os.environ.get("BASAL_DEVICE"):
        return os.environ["BASAL_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def serve_on(device):
    """The device an engine serves on; a CUDA device with an index (BASAL_DEVICE=cuda:1, a library caller's) is made
    the current device. The capability checks (attention kernels, the GEMM formats, the prepared engine's record) read
    the current device, and the CUDA graph engines place the model there: on a host with mixed GPUs they all use the
    one asked for. An index beyond the host's GPUs is a ValueError. "cuda" (the current device) and other devices are
    left as they are."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is not None:
        n = torch.cuda.device_count()
        if d.index >= n:
            raise ValueError(f"{device}: this host has {n} CUDA GPU{'' if n == 1 else 's'}"
                             + (f" (cuda:0 .. cuda:{n - 1})" if n else ""))
        if d.index != torch.cuda.current_device():
            torch.cuda.set_device(d)
    return device


def pin_basal_device():
    """At start-up (basal-serve, Server): BASAL_DEVICE naming a numbered CUDA device (cuda:1) is made the current
    device before anything reads a GPU (serve_on), so every engine, the CUDA graph engines included, and every
    capability check use that GPU. An index beyond the host's GPUs is a ValueError naming BASAL_DEVICE."""
    d = os.environ.get("BASAL_DEVICE")
    if not d:
        return
    try:
        serve_on(d)
    except (ValueError, RuntimeError) as e:  # (RuntimeError: torch.device of a malformed name)
        raise ValueError(f"BASAL_DEVICE={d}: {e}") from None


def eager_sdpa_kernels(device):
    """The SDPA kernels the eager backend's transformers forward may use: None (every enabled one), or, on CUDA with
    torch older than 2.14.1, the enabled ones without the memory-efficient kernel. That kernel returns wrong attention
    for keys / values expanded from one KV head (zero stride, transformers' repeat_kv with a mask) at query lengths
    = 1 mod 32 (head size 256 / 512) or 1 mod 64 (128): pytorch/pytorch#191937, fixed in 2.14.1; basal-omni max was off
    by 6.2 in code log-prob on a 1,857-token prompt (2026-10-07)."""
    from torch.torch_version import TorchVersion
    if torch.device(device).type != "cuda" or TorchVersion(torch.__version__) >= "2.14.1":
        return None
    from torch.nn.attention import SDPBackend
    on = ((SDPBackend.FLASH_ATTENTION, torch.backends.cuda.flash_sdp_enabled()),
          (SDPBackend.CUDNN_ATTENTION, torch.backends.cuda.cudnn_sdp_enabled()),
          (SDPBackend.MATH, torch.backends.cuda.math_sdp_enabled()))
    return [k for k, enabled in on if enabled]


# PyTorch MPS before 2.14.1 reads no row of an embedding table that starts at element 2**31 or beyond: F.embedding and
# index_select return zeros for it, with no error (torch 2.13.0, M5 Max, 18 Nov: from id 199,729 of a 262,144 x 10,752
# table on, fp32 and bf16 alike; a row that only ends past it is read whole; torch 2.14.1 and 2.15.0 read every row).
# That table is Gemma 4 E4B's per-layer embedding table (E2B's, 262,144 x 8,960: from id 239,675 on), whose high ids
# include ":", "," and the digits: basal-omni mini in --mode eager or mps on MPS was off by up to 0.16 in probability
# from the CPU on the bundled questions. Every token embedding table of the basal models is smaller (Gemma 4 31B:
# 262,144 x 5,376)
MPS_ROW_LIMIT = 2 ** 31
MPS_ROWS_READ = "2.14.1"  # the first torch measured to read them


def mps_unreadable(model):
    """The embedding tables (nn.Embedding) of model with a row MPS reads as zeros (MPS_ROW_LIMIT) -> their names; none
    from torch MPS_ROWS_READ on."""
    from torch.torch_version import TorchVersion
    if TorchVersion(torch.__version__) >= MPS_ROWS_READ:
        return []
    return [n for n, m in model.named_modules()
            if isinstance(m, torch.nn.Embedding) and (m.num_embeddings - 1) * m.embedding_dim >= MPS_ROW_LIMIT]


def mps_host_tables(model, device, what, offload=True):
    """Before model.to(device): on MPS, Gemma 4's per-layer embedding table stays in host memory as with --ple-offload
    on (gemma4.offload_ple) where MPS would read rows of it as zeros (mps_unreadable); any other such table, or that
    one without offload (a checkpoint written from the model) -> ValueError of `what`. -> bytes kept in host memory
    (0 on every other device, from torch MPS_ROWS_READ on and for the tables MPS reads whole: nothing changes
    there)."""
    if torch.device(device).type != "mps":
        return 0
    names = mps_unreadable(model)
    if not names:
        return 0
    from .gemma4 import is_gemma4, offload_ple, text_model
    ple = getattr(text_model(model), "embed_tokens_per_layer", None) if is_gemma4(model) else None
    if not offload or any(model.get_submodule(n) is not ple for n in names):
        raise ValueError(f"{what}: PyTorch MPS (torch {torch.__version__}) reads the rows of {', '.join(names)} that "
                         "start at element 2**31 or beyond as zeros, so the answers would be wrong; install torch "
                         f"{MPS_ROWS_READ} or later, or run it on the CPU (--device cpu) or a CUDA GPU")
    return offload_ple(model)


def _memo_media(proc):
    """The processor prepares a request's images / audio once for all its prompts (questions and option orders): at
    1,120 soft tokens the image preprocessing took ~2.8 s a call against 0.65 s for the forward (measured
    2026-10-07). Keyed on the media objects, which the memo keeps alive while the request runs (their ids are not
    reused) and lets go when it ends (_media_request); one request at a time (EagerBackend.media_lock)."""
    proc._basal_media_memos = []
    for name in ("_process_images", "_process_audio"):
        f, last = getattr(proc, name, None), {}
        if f is None:
            continue
        proc._basal_media_memos.append(last)

        def wrapped(x, _f=f, _last=last, **kw):
            flat = [i for sub in x for i in (sub if isinstance(sub, (list, tuple)) else [sub])]
            key = (tuple(id(i) for i in flat), repr(sorted(kw.items())))
            if _last.get("key") != key:
                _last.update(key=key, ref=flat, val=_f(x, **kw))
            return _last["val"]
        setattr(proc, name, wrapped)
    return proc


@contextmanager
def _media_request(proc):
    """One media request's use of the processor's memo (_memo_media): emptied when the request ends, so the backend
    holds none of its images or audio afterwards (it kept the last request's until the next one)."""
    try:
        yield
    finally:
        for memo in getattr(proc, "_basal_media_memos", ()):
            memo.clear()


def _one_call(f):
    """A backend's run_shared that runs one call at a time on that backend (_calls): the kinds KIND_CAPS gives one call
    in flight (exit, mps, gguf) share state across a call (graph inputs, llama.cpp's context, the MPS buffers), and a
    library caller from several threads has no server semaphore to keep them apart."""
    @functools.wraps(f)
    def run(self, *a, **k):
        with self._calls:
            return f(self, *a, **k)
    return run


def has_sliding_window(cfg):
    """Whether a decoder config has sliding-window attention layers (Gemma 4's layer_types, or a sliding_window in use)."""
    sw = getattr(cfg, "sliding_window", None)
    sw_pos = isinstance(sw, int) and not isinstance(sw, bool) and sw > 0
    mt = getattr(cfg, "model_type", None)
    if mt == "mistral":
        return sw_pos
    types = getattr(cfg, "layer_types", None)
    if types:
        if mt in ("qwen2", "qwen3") and not (getattr(cfg, "use_sliding_window", False) and sw_pos):
            return False
        return "sliding_attention" in types
    if mt in ("qwen2", "qwen3"):
        if not (getattr(cfg, "use_sliding_window", False) and sw_pos):
            return False
        n_layers = getattr(cfg, "num_hidden_layers", None)
        max_wl = getattr(cfg, "max_window_layers", None)
        if (isinstance(n_layers, int) and not isinstance(n_layers, bool)
                and isinstance(max_wl, int) and not isinstance(max_wl, bool)):
            return max_wl < n_layers
        return True
    return sw_pos and getattr(cfg, "use_sliding_window", True) is not False


class Refused(SystemExit, ValueError):
    """An engine's constructor refusing a model or an option: a SystemExit for the commands (their message and exit 1,
    no traceback, as before) that is also a ValueError, so code that builds an engine as a library catches it with
    `except ValueError` or `except Exception` as it does the constructors' other refusals."""


class Capabilities(NamedTuple):
    """What the engine of one kind (server.MODES: eager, graph, exit, mps, ...) can do, the one place this is said: its
    class reads streams / inflight from it, and the server's option checks (server.options_refused) read the rest."""
    streams: bool = False           # run_shared(..., done=callback) reports each group as soon as it is read out
    inflight: int = 1               # engine calls the server may run at once
    state_cache: bool = False       # --state-cache-gb
    prefix_cache: bool = False      # --prefix-cache on
    batches: bool = False           # --batches (compact rows ...)
    attn: bool = False              # --attn (the kernel of the causal forwards)
    media: bool = False             # --media on (images, audio)
    two_way: bool = False           # models trained with two-way reading (basal.json "two_way")
    option_isolation: bool = False  # models with isolated option blocks (basal.json "option_isolation")
    in_process: bool = True         # the model runs in this process (--deterministic, the long lane)


KIND_CAPS = {
    "eager": Capabilities(media=True, two_way=True, option_isolation=True),
    "graph": Capabilities(streams=True, inflight=2, state_cache=True, prefix_cache=True, batches=True, attn=True,
                          two_way=True),
    "exit": Capabilities(state_cache=True, batches=True, attn=True),
    "mps": Capabilities(),
    "mlx": Capabilities(state_cache=True, prefix_cache=True, two_way=True),
    "gguf": Capabilities(),
    "edge": Capabilities(two_way=True),
    "strix": Capabilities(),
    "tpu": Capabilities(streams=True),
    "vllm": Capabilities(media=True, in_process=False),
    "sglang": Capabilities(in_process=False),
    "ollama": Capabilities(in_process=False),
    "llamacpp": Capabilities(in_process=False),
}


class Capable:
    """A backend's capabilities: those of its KIND (KIND_CAPS), or its own (_caps: vLLM's overlapping calls)."""
    KIND = None

    @property
    def caps(self):
        return self.__dict__.get("_caps") or KIND_CAPS[self.KIND]

    @property
    def streams(self):
        return self.caps.streams

    @property
    def inflight(self):
        return self.caps.inflight


class EagerBackend(Capable):
    KIND = "eager"

    # one forward at a time (text batches and media requests share _head_in), one media request at a time (the
    # processor's media memo); class defaults, so a backend built without __init__ (tests) has them too
    lock = threading.Lock()
    media_lock = threading.Lock()
    g4 = None  # basal/gemma4.py: the own Gemma 4 forward (shared prefixes, answer rows), None = the transformers forward
    varloop = None  # basal/varloop.py: VarLoop looped transformer forward (Llama or Gemma 4 MoE)
    sdpa_kernels = None  # eager_sdpa_kernels: the SDPA kernels of the transformers forward (None: every enabled one)
    fla_configs = None  # Qwen3.5 on CUDA: fla's kernel configs "pinned" or "timed" (gdn_graph.eager_fla_configs)
    rope_limit = None  # longrope's original_max_position_embeddings (longrope_limit): one prompt per call

    def __init__(self, model_dir, dtype="bfloat16", device=None, media=False, forward=None, ple_offload=False,
                 attn="math", adapter=None, varloop_passes=None, varloop_exit_tau=None, varloop_contrast_omega=None,
                 varloop_auto="auto", table_offload="off", quant=None):
        why = modelopt_refused(model_dir, self.KIND)  # (eager, and mps through MPSBackend: transformers' loader)
        if why:
            raise ValueError(f"{model_dir}: {why}")
        why = rope_length_refused(model_dir, "eager")  # (a looped or Gemma 4 model with longrope: its own forwards)
        if why:
            raise ValueError(f"{model_dir}: {why}")
        from .varloop import is_varloop_dir
        if is_varloop_dir(model_dir):
            if media:  # (run_media runs the transformers forward: no loop)
                raise ValueError(f"{model_dir}: --media on: a looped model (varloop.json) reads text requests only in this "
                                 "version; its media requests would run its base model without the loop. Serve it with "
                                 "--media off")
            if why := _noncausal_reason_dir(model_dir):
                raise ValueError(f"{model_dir}: a looped model (varloop.json) supports causal text attention only "
                                 f"({why} is unsupported)")
        two_way = model_two_way(model_dir)  # basal.json "two_way": read as the model was trained (here: Gemma 4 only)
        iso = model_option_isolation(model_dir)  # basal.json "option_isolation": isolated option blocks (Gemma 4 only)
        prefix = model_prefix_bidir(model_dir)  # basal.json "prefix_bidir": the state prefix read both ways
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "left"
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        dev = serve_on(device or default_device())
        # media (basal-omni, --media on): the model with its image / audio encoders and the processor; text requests
        # read the same decoder as AutoModelForCausalLM does
        self.media_kinds, self.max_audio_s, self.proc = (), None, None
        cls = AutoModelForCausalLM
        if media:
            from .media import audio_window, kinds_of
            self.media_kinds = kinds_of(json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8")))
            if not self.media_kinds:
                raise Refused("--media on: the model has no image or audio encoder (config.json: vision_config, "
                                 "audio_config)")
            from transformers import AutoModelForImageTextToText, AutoProcessor
            cls, self.proc = AutoModelForImageTextToText, AutoProcessor.from_pretrained(model_dir)
            pc = Path(model_dir) / "processor_config.json"
            self.max_audio_s = audio_window(json.loads(pc.read_text(encoding="utf-8"))) if pc.exists() else None
            _memo_media(self.proc)
        self.lock, self.media_lock = threading.Lock(), threading.Lock()
        self.model = cls.from_pretrained(model_dir, dtype=getattr(torch, dtype))
        self.adapter_modules = adapter_module.merge_torch(self.model, adapter) if adapter else 0  # --adapter
        use_table_offload = resolve_table_offload(table_offload, model_dir, dev)
        if use_table_offload:
            from .gemma4 import is_gemma4, offload_tables
            if not is_gemma4(self.model):
                raise Refused("--table-offload on: basal-omni (Gemma 4) models only")
            if not media:
                # text-only edge serving: drop unused vision/audio towers before moving to GPU (~0.9-1.0 GiB on E2B/E4B)
                for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                    if getattr(self.model.model, name, None) is not None:
                        setattr(self.model.model, name, None)
            offload_tables(self.model, dev)
            vram = effective_vram_bytes(dev)
            if vram is not None and vram <= SMALL_GPU_VRAM_BYTES:
                self.MAX_BATCH_TOKENS = 4096
        elif ple_offload:  # --ple-offload on (Gemma 4 E2B / E4B): the per-layer embedding table stays in host memory
            from .gemma4 import offload_ple
            if not offload_ple(self.model):
                raise Refused("--ple-offload on: the model has no per-layer embeddings (Gemma 4 E2B / E4B)")
        # (the per-layer table of --ple-offload on is no nn.Embedding any more: any other table MPS would read in part
        # as zeros is refused here too)
        if held := mps_host_tables(self.model, dev, f"{model_dir}: --mode {self.KIND} on MPS"):
            # (Gemma 4 E2B / E4B on MPS: their per-layer embedding table, which MPS would read in part as zeros)
            print(f"basal: the per-layer embedding table ({held / 2 ** 30:.1f} GiB) stays in host memory: MPS in torch "
                  f"{torch.__version__} reads its rows from element 2**31 on as zeros", flush=True)
        if quant in ("fp8", "int8", "int8_w8a16") and torch.device(dev).type == "cuda":
            from . import gemma4_graph
            from .gemma4 import is_gemma4, text_model
            if not is_gemma4(self.model):
                raise Refused(f"--mode eager quant={quant!r}: basal-omni (Gemma 4) only")
            lm = text_model(self.model)
            gemma4_graph.move_except(self.model, dev, lm.layers)
            if quant == "int8_w8a16":
                from .int8block import Int8W8A16Linear as QLin, fits, int8_refused, w8a16_build
                if why := int8_refused():
                    raise ValueError(why)
                if torch.cuda.get_device_capability(dev) >= (8, 0):
                    w8a16_build()
            elif quant == "int8":
                from .int8block import Int8BlockLinear as QLin, build, fits, int8_refused
                if why := int8_refused():
                    raise ValueError(why)
                if torch.cuda.get_device_capability(dev) >= (8, 0):
                    build()
            else:
                from .fp8block import BlockFP8Linear as QLin, fits, sm90
                sm90(dev)
            for layer in lm.layers:
                layer.to(dev)
                a, m = layer.self_attn, layer.mlp
                for mod, nm in ((a, "q_proj"), (a, "k_proj"), (a, "v_proj"), (a, "o_proj"),
                                (m, "gate_proj"), (m, "up_proj"), (m, "down_proj")):
                    lin = getattr(mod, nm, None)
                    if isinstance(lin, torch.nn.Linear) and fits(lin):
                        setattr(mod, nm, QLin.of(lin))
                torch.cuda.empty_cache()
            self.model = self.model.eval()
        else:
            self.model = self.model.to(dev).eval()
        if torch.device(dev).type == "cuda":
            # no cuDNN attention for any model (the graph engine never uses it either): it builds an execution plan for
            # every new prompt length (H100, torch 2.11: 573 ms for a new length, 20 ms for a repeated one), so
            # a Qwen3 model and basal-2.0 in eager paid ~0.45 s a request
            torch.backends.cuda.enable_cudnn_sdp(False)
            # a Qwen3.5 model: fla's kernel configs pinned as in --mode fast (timed at every start, the starts' answers
            # differed: basal-omni-pico on an RTX PRO 6000 Blackwell, 12 of 36 answers identical between two starts)
            from .gdn_graph import eager_fla_configs
            self.fla_configs = eager_fla_configs(model_dir)
        else:
            # a Qwen3.5 model off CUDA: its Gated DeltaNet layers on transformers' torch versions also where fla is
            # installed (transformers called fla's Triton kernels with CPU tensors: without a GPU every request failed)
            from .gdn_graph import torch_kernels_off_cuda
            torch_kernels_off_cuda(self.model)
        from .gemma4 import is_gemma4
        from .varloop import VarLoopForward, is_varloop_dir
        self._is_gemma4_cuda = bool(torch.device(dev).type == "cuda" and is_gemma4(self.model))
        if is_varloop_dir(model_dir):
            from .llama_graph import bidir_layers_of
            self.varloop = VarLoopForward(self.model, model_dir, num_passes=varloop_passes,
                                          exit_tau=varloop_exit_tau, two_way=two_way, prefix=prefix,
                                          bidir_layers=bidir_layers_of(model_dir),
                                          contrast_omega=varloop_contrast_omega,
                                          auto_mode=varloop_auto, has_adapter=bool(adapter))
        elif is_gemma4(self.model):
            # Gemma 4 (basal-omni): SDPA's memory-efficient kernel returned wrong attention on real activations (omni
            # kernel check 2026-10-07: expanded keys / values at query lengths = 1 mod 32, pytorch/pytorch#191937, as
            # the transformers forward passes max's one global KV head); the math kernel is pinned locally in _forward,
            # run_media and Gemma4Forward (SDPA_KERNELS["sdpa"] = "MATH") without mutating process-wide CUDA SDP flags.
            # basal 2.3: the engine's own Gemma 4 forward (basal/gemma4.py) unless --eager-forward hf (or
            # BASAL_EAGER_FORWARD=hf), the transformers forward of 2.2.0
            forward = forward or os.environ.get("BASAL_EAGER_FORWARD") or "basal"
            if forward not in EAGER_FORWARDS:
                raise ValueError(f"eager forward {forward!r} (one of {', '.join(EAGER_FORWARDS)})")
            if forward == "basal" and noncausal_reason_cfg(self.model.config) is None:
                from .gemma4 import Gemma4Forward, attention_plan
                self.g4 = Gemma4Forward(self.model, attn=attention_plan(attn), two_way=two_way, option_isolation=iso,
                                        prefix=prefix)
        if prefix and self.g4 is None and self.varloop is None:
            raise Refused(f"{model_dir}: prefix-bidirectional reading (basal.json \"prefix_bidir\") runs in the "
                             "engine's own Gemma 4 forward only (a Gemma 4 model, --eager-forward basal)")
        if two_way and self.g4 is None and self.varloop is None:
            raise Refused(f"{model_dir}: two-way reading (basal.json \"two_way\") runs in the engine's own Gemma 4 "
                             "forward only (a Gemma 4 model, --eager-forward basal); a Llama model's in the CUDA graph "
                             "engine with --llama-graph on")
        if iso:
            if self.g4 is None or media:
                raise Refused(f"{model_dir}: isolated options (basal.json \"option_isolation\") run in the engine's "
                                 "own Gemma 4 forward only (a Gemma 4 model, --eager-forward basal), text only")
            check_option_tokenizer(self.tok)
        self.resolved_quant = quant
        self.dev = dev
        self.sdpa_kernels = eager_sdpa_kernels(dev)
        self.prefill = PREFILL
        # option-code logits in fp32, as in GraphBackend._rows: the output head's input (the normalised last hidden
        # state) is taken from a hook and multiplied by the fp32 code rows; the model's final logit softcap (Gemma)
        # is applied in fp32 as well, so only the model body runs in the serving dtype
        self.head = self.model.get_output_embeddings()
        cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        self.logit_scale, self.logits_scaling = logit_scales_of(cfg)
        self._head_in = None
        self.head.register_forward_hook(self._grab)
        # longrope: transformers chooses its short or long factors in each call by the call's last position, so a
        # prompt batched with a longer one, or a long prompt's later parts, read with the factors of another length.
        # Such a model runs one prompt per call (_run), and a long prompt's parts with its whole length's (_rope_pinned)
        self.rope_limit = longrope_limit(model_dir)

    def varloop_resolved(self):
        vl = getattr(self, "varloop", None)
        if vl is None:
            return None
        return {
            "varloop_passes": vl.num_passes,
            "varloop_exit_tau": vl.exit_tau,
            "varloop_contrast_omega": vl.contrast_omega or None,
            "varloop_options": vl.signature_options(),
        }

    def _grab(self, module, inputs, output):
        self._head_in = inputs[0]

    _is_gemma4_cuda = False

    def _forward(self, **kw):
        """The transformers forward on the SDPA kernels of sdpa_kernels (or MATH locally for Gemma 4 on CUDA)."""
        if self._is_gemma4_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.MATH]):
                return self.model(**kw)
        if self.sdpa_kernels is None:
            return self.model(**kw)
        from torch.nn.attention import sdpa_kernel
        with sdpa_kernel(self.sdpa_kernels):
            return self.model(**kw)

    def _eager_forward(self, **kw):
        """Keyword transformers forward for EagerBackend paths, avoiding GraphBackend._forward's positional MRO shadow
        on MPSBackend(shared=False) while honoring instance monkeypatches and plain EagerBackend subclass overrides."""
        if "_forward" in self.__dict__:
            return self.__dict__["_forward"](**kw)
        if type(self)._forward is not GraphBackend._forward:
            return self._forward(**kw)
        return EagerBackend._forward(self, **kw)

    def encode(self, prompts):
        """Strings -> token id lists (one batched tokenizer call); id lists pass through."""
        txt = [k for k, p in enumerate(prompts) if isinstance(p, str)]
        if txt and getattr(self, "g4", None) is not None and self.g4.iso:
            raise ValueError("option_isolation requires OptionIds prompts with blocks, not plain strings")
        out = list(prompts)
        if txt:
            for k, ids in zip(txt, self.tok([prompts[k] for k in txt], add_special_tokens=False).input_ids):
                out[k] = ids
        return out

    # memory bounds of the eager forward (the attention scores are B x heads x L x L on the math kernel): prompts longer
    # than CHUNK run alone, prefilled CHUNK tokens at a time through the KV cache; shorter ones are batched by length up
    # to MAX_BATCH_TOKENS padded tokens (basal-omni 2026-10-08: concurrent long contracts made the server run out of
    # GPU memory and fail its requests)
    CHUNK = 2048
    MAX_BATCH_TOKENS = 16384
    # MPS: the freed blocks the allocator may keep after a call (its driver memory beyond the live tensors). It keeps
    # every block a request freed, and on Apple Silicon these did not come back: basal-omni-2.0-max in --mode eager
    # grew by ~3 GB with each 10k-token request until MPS ran out of memory (M5 Ultra, torch 2.14.1, 3 Dec 2026).
    # A short request keeps less than this, so it pays nothing (releasing after each one cost ~50 ms in 0.7 s).
    MPS_CACHE_BYTES = 2 << 30

    def _mps_release(self):
        """After a call on MPS: the allocator's freed blocks back to the system when they are over MPS_CACHE_BYTES
        (gc first, for tensors held in reference cycles). The answers do not change: it runs after the forward."""
        if torch.device(self.dev).type != "mps":  # (a string here: "mps", "cuda:0", "cpu")
            return
        if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > self.MPS_CACHE_BYTES:
            gc.collect()
            torch.mps.empty_cache()

    def run(self, prompts, ids_list):
        if self.g4 is not None or self.varloop is not None:
            return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)])]
        with self.lock:
            try:
                return self._run(prompts, ids_list)
            finally:
                self._mps_release()

    @torch.no_grad()
    def run_media(self, msgs_list, ids_list, images, audio, max_soft_tokens, max_tokens=None):
        """Prompts of one request with media (basal/media.py; the same images / audio in every prompt), one forward
        each, as the basal-omni evaluation reads them: [(position probabilities, prompt tokens, media tokens)]. A prompt over
        max_tokens -> ValueError before any forward."""
        with self.media_lock, _media_request(self.proc):
            encs = []
            for msgs in msgs_list:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False) + self.prefill
                # the template's text has its special tokens already, as the text path reads it (encode): a tokenizer
                # that adds BOS itself (Gemma 3's) started the prompt with two; Gemma 4's adds none (the same ids)
                kw = dict(text=[text], return_tensors="pt", add_special_tokens=False)
                if images:
                    kw.update(images=[images], images_kwargs=dict(max_soft_tokens=max_soft_tokens))
                if audio:
                    kw.update(audio=audio)
                enc = self.proc(**kw)
                ids = enc["input_ids"][0]
                n_media = int(sum((ids == t).sum() for t in (getattr(self.proc, "image_token_id", None),
                                                             getattr(self.proc, "audio_token_id", None)) if t is not None))
                if max_tokens and ids.shape[0] > max_tokens:
                    raise RequestError(f"the prompt with its media is {ids.shape[0]} tokens, more than the "
                                       f"{max_tokens} tokens of the context; send fewer or shorter media, or detail "
                                       "\"default\"")
                encs.append((enc, int(ids.shape[0]), n_media))
            if self.g4 is not None:  # the towers once, the prompts' shared prefix (template, media, state) once
                with self.lock:
                    try:  # (released also when a forward fails, an out-of-memory error, as run and run_shared do)
                        if self._is_gemma4_cuda:
                            from torch.nn.attention import SDPBackend, sdpa_kernel
                            with sdpa_kernel([SDPBackend.MATH]):
                                feats = self.g4.media_features(encs[0][0])
                        else:
                            feats = self.g4.media_features(encs[0][0])
                        hid = self.g4.hidden([[e["input_ids"][0].tolist() for e, _, _ in encs]], media=feats)[0]
                        ps = self._codes(torch.stack(hid).float(), ids_list)
                    finally:
                        self._mps_release()
                return [(p, n, n_media) for p, (_, n, n_media) in zip(ps, encs)]
            out = []
            for (enc, n, n_media), lid in zip(encs, ids_list):
                x = {k: (v.to(self.dev, self.model.dtype) if v.is_floating_point() else v.to(self.dev))
                     for k, v in enc.items() if isinstance(v, torch.Tensor)}
                kw = {"use_cache": False} if self._is_noncausal() else {}
                with self.lock:
                    try:
                        self._eager_forward(**x, logits_to_keep=1, **kw)
                        p = self._codes(self._head_in[:, -1, :].float(), [lid])[0]
                    finally:
                        self._mps_release()
                out.append((p, n, n_media))
            return out

    _NO_KV_CACHE_MODEL_TYPES = (
        "mamba", "mamba2", "falcon_mamba", "rwkv",
        "jamba", "zamba", "zamba2", "bamba",
        "falcon_h1", "lfm2", "lfm2_moe",
    )

    def _is_noncausal(self):
        m = getattr(self, "model", None)
        return bool(m is not None and noncausal_reason_cfg(getattr(m, "config", None)) is not None)

    def _supports_chunked_kv(self):
        """Whether self.model.forward supports causal KV-cache chunking via `past_key_values` (False for recurrent,
        conv, and hybrid Mamba-attention models such as Mamba / Mamba2 / FalconMamba / FalconH1 / Lfm2 / RWKV / Jamba /
        Zamba / Zamba2 / Bamba or all-non-attention hybrids whose forward uses `cache_params` or a recurrent cache
        instead of plain `DynamicCache`)."""
        m = getattr(self, "model", None)
        if m is None:
            return True
        cfg = getattr(m, "config", None)
        tc = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
        mt = str(getattr(tc, "model_type", None) or getattr(cfg, "model_type", None) or "")
        if mt in self._NO_KV_CACHE_MODEL_TYPES:
            return False
        attn_kinds = ("full_attention", "sliding_attention", "chunked_attention", "attention")
        for attr in ("layer_types", "layers_block_type"):
            lts = getattr(tc, attr, None) or getattr(cfg, attr, None) or ()
            if lts:
                lower = [str(lt).lower() for lt in lts]
                if any(tok in lt for lt in lower for tok in ("mamba", "hybrid", "conv")):
                    return False
                if not any(lt in attn_kinds for lt in lower):
                    return False
        try:
            params = inspect.signature(m.forward).parameters
        except (TypeError, ValueError):
            return True
        if "cache_params" in params:
            return False
        if "input_ids" in params and "past_key_values" not in params:
            return False
        return True

    @torch.no_grad()
    def _run(self, prompts, ids_list):
        enc = self.encode(prompts)
        out, cur = [None] * len(enc), []
        no_kv = not self._supports_chunked_kv()
        whole = self._is_noncausal() or no_kv
        for k in sorted(range(len(enc)), key=lambda k: len(enc[k])):
            if len(enc[k]) > self.CHUNK:
                out[k] = self._whole(enc[k], ids_list[k]) if whole else self._chunked(enc[k], ids_list[k])
                continue
            if cur and ((len(cur) + 1) * len(enc[k]) > self.MAX_BATCH_TOKENS
                        or self.rope_limit is not None
                        or (no_kv and len(enc[k]) != len(enc[cur[0]]))):
                for j, p in zip(cur, self._batch([enc[j] for j in cur], [ids_list[j] for j in cur])):
                    out[j] = p
                cur = []
            cur.append(k)
        if cur:
            for j, p in zip(cur, self._batch([enc[j] for j in cur], [ids_list[j] for j in cur])):
                out[j] = p
        return out

    def _whole(self, e, lid):
        """One whole prompt without causal KV-cache chunking (for non-causal models where earlier tokens attend to later tokens)."""
        ids = torch.tensor([list(e)], device=self.dev)
        with self._rope_pinned(ids.shape[1]):
            self._eager_forward(input_ids=ids, use_cache=False, logits_to_keep=1)
        return self._codes(self._head_in[:, -1, :].float(), [lid])[0]

    def _chunked(self, e, lid):
        """One long prompt, prefilled in CHUNK-token parts through the KV cache (exact up to float rounding)."""
        if self._is_noncausal() or not self._supports_chunked_kv():
            return self._whole(e, lid)
        from transformers import DynamicCache
        # a hybrid model (Qwen3.5: Gated DeltaNet and attention layers) needs its layer types in the cache, so the
        # linear-attention layers carry their conv and recurrent states from part to part (an empty DynamicCache()
        # raised IndexError there); attention-only models (Llama, Gemma 4) keep the plain cache
        cfg = self.model.config
        types = getattr(cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg, "layer_types", None) or ()
        cache = DynamicCache(config=cfg) if "linear_attention" in types else DynamicCache()
        ids = torch.tensor([list(e)], device=self.dev)
        with self._rope_pinned(ids.shape[1]):
            for s0 in range(0, ids.shape[1], self.CHUNK):
                part = ids[:, s0:s0 + self.CHUNK]
                pos = torch.arange(s0, s0 + part.shape[1], device=self.dev)[None]
                res = self._eager_forward(input_ids=part, position_ids=pos, past_key_values=cache, use_cache=True,
                                          logits_to_keep=1)
                cache = getattr(res, "past_key_values", None)
                if cache is None and s0 + self.CHUNK < ids.shape[1]:
                    return self._whole(e, lid)
        return self._codes(self._head_in[:, -1, :].float(), [lid])[0]

    @contextmanager
    def _rope_pinned(self, n):
        """longrope (rope_limit): every call inside reads the factors of a prompt of n tokens, the short ones up to the
        limit and the long ones past it, as one forward of the whole prompt does (transformers would choose them by each
        part's last position). Any other model: nothing changes."""
        mods = [m for m in self.model.modules() if getattr(m, "rope_type", None) == "longrope"] \
            if self.rope_limit is not None else []
        if not mods:
            yield
            return
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        saved = [m.inv_freq for m in mods]
        try:
            for m in mods:
                if n > self.rope_limit:  # (the long factors as transformers computes them past the limit)
                    inv = ROPE_INIT_FUNCTIONS["longrope"](m.config, m.inv_freq.device, seq_len=self.rope_limit + 1)[0]
                else:
                    inv = m.original_inv_freq.to(m.inv_freq.device)
                m.register_buffer("inv_freq", inv, persistent=False)
                m.rope_type = "default"  # (transformers' per-call update then leaves inv_freq as set)
            yield
        finally:
            for m, inv in zip(mods, saved):
                m.register_buffer("inv_freq", inv, persistent=False)
                m.rope_type = "longrope"

    def _batch(self, enc, ids_list):
        # Recurrent / conv / hybrid models (RWKV, Mamba, Mamba2, FalconMamba, ...) can advance recurrent or conv state
        # over left-padding tokens (RWKV ignores attention_mask completely; Mamba with bias leaks in_proj bias through
        # conv1d), so only equal-length prompts share a forward (zero left padding).
        if len(enc) > 1 and not self._supports_chunked_kv() and len({len(e) for e in enc}) > 1:
            groups = {}
            for idx, e in enumerate(enc):
                groups.setdefault(len(e), []).append(idx)
            out = [None] * len(enc)
            for idxs in groups.values():
                for idx, p in zip(idxs, self._batch([enc[i] for i in idxs], [ids_list[i] for i in idxs])):
                    out[idx] = p
            return out
        L = max(map(len, enc))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (L - len(e)) + list(e) for e in enc], device=self.dev)
        att = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device=self.dev)
        # positions that skip the left pads, so a padded prompt reads as it does alone: on Gemma 4 (basal-omni) the
        # default arange moved a 44-option distribution by 0.12 with 1,458 pads (RoPE is relative only up to rounding)
        pos = (att.cumsum(-1) - 1).clamp_min(0)
        kw = {"use_cache": False} if (self._is_noncausal() or not self._supports_chunked_kv()) else {}
        self._eager_forward(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=1, **kw)
        return self._codes(self._head_in[:, -1, :].float(), ids_list)

    def _code_readout(self):
        """The code readout of the output head (basal/readout.py), its fp32 rows cached on the backend."""
        return CodeReadout(self.head, self.softcap, self.__dict__.setdefault("_wrows", {}),
                           logit_scale=getattr(self, "logit_scale", None),
                           logits_scaling=getattr(self, "logits_scaling", None))

    def _codes(self, h, ids_list):
        """Hidden states [B, D] -> the probabilities over each prompt's codes, each prompt read alone (its numbers do not
        depend on its batch), read back in one copy."""
        return self._code_readout().probs_each(h, ids_list)

    def run_shared(self, groups, policy=None):
        if not groups:  # (as GraphBackend: Gemma 4's forward stacked an empty list)
            return []
        if self.varloop is not None:
            with self.lock, torch.no_grad():
                try:
                    return self.varloop.run_groups([(self.encode(g[0]), g[1]) for g in groups])
                finally:
                    self._mps_release()
        if self.g4 is not None:  # Gemma 4: the shared prefix of each group once (SOAM)
            with self.lock, torch.no_grad():
                try:
                    kw = dict(cuts=[g[2] if len(g) > 2 else None for g in groups]) if self.g4.prefix else {}
                    hid = self.g4.hidden([self.encode(g[0]) for g in groups], **kw)
                    flat = self._codes(torch.stack([h for g in hid for h in g]).float(),
                                       [x for g in groups for x in g[1]])
                finally:
                    self._mps_release()
        else:
            flat = self.run([p for g in groups for p in g[0]], [x for g in groups for x in g[1]])
        return _split(flat, groups)


EAGER_FORWARDS = ("basal", "hf")
ATTN = ("auto", "fa2", "fa3", "fa4", "cudnn")
_ATTN = {"impl": "fa2", "direct": None}  # the attention of causal forwards without a mask (process-wide)


def attention_available(impl):
    """None if `impl` can run here, else why not (an optional package, the GPU)."""
    if impl == "fa2":
        return None
    if not torch.cuda.is_available():
        return "needs CUDA"
    major = torch.cuda.get_device_capability()[0]
    if impl == "fa3":
        if major != 9:
            return "FlashAttention 3 runs on Hopper (sm_90) only"
        try:
            import flash_attn_interface  # noqa: F401  (the flash_attn_3 wheel)
        except ImportError:
            return ("the flash_attn_3 package is not installed (uv pip install flash_attn_3 --extra-index-url "
                    "https://download.pytorch.org/whl/cu128)")
        return None
    if impl == "fa4":
        if major < 9:
            return "FlashAttention 4 runs on Hopper and Blackwell (sm_90+)"
        try:
            from flash_attn.cute import interface  # noqa: F401  (the flash-attn-4 wheel)
        except ImportError:
            return "the flash-attn-4 package is not installed (pip install --pre flash-attn-4)"
        return None
    if impl == "cudnn":
        return None if torch.backends.cudnn.is_available() else "cuDNN is not available"
    if impl == "flex":  # Gemma 4's FlexAttention: Inductor generates its kernel with Triton (not in Windows wheels)
        import importlib.util
        return None if importlib.util.find_spec("triton") else "FlexAttention needs Triton (the triton package)"
    return f"unknown attention {impl!r} (one of {', '.join(ATTN)})"


def auto_attention(fp8=False):
    """--attn auto: FlashAttention 3 on Hopper when the flash_attn_3 wheel is installed (gated on an H100: bf16 decisions
    against the plain path >= 0.99 on every path, dev v2 accuracy within 0.2 points of FA2), else torch's built-in
    FlashAttention 2. fp8 (an FP8 checkpoint or --mode fp8): FlashAttention 2, the checked path (the FP8 ports were
    gated, measured and calibrated on it); with FA3, 3-8% of FP8 decisions differ from the fa2 rows, mostly near
    ties, and accuracy moved by -0.8 to +1.4 points against them (dev sample, H100, 2026-10-12); --attn fa3 still
    selects FA3. FA4 and cuDNN run when asked for (--attn fa4 / cudnn) until they are gated on Blackwell."""
    if fp8:
        return "fa2"
    return "fa3" if attention_available("fa3") is None else "fa2"


def gemma_fast_kernels():
    """The kernels of basal-omni's (Gemma 4) compiled fast forward where it passed its gate on this GPU class, else None
    (the math kernel, uncompiled; eager without --mode): fa3 where FlashAttention 3 runs (Hopper; E3, 20 Oct), flex on
    Blackwell workstation GPUs (sm_120: FlexAttention with the smaller tiles of 99 KB of shared memory per block; RTX
    PRO 6000, 20 Oct)."""
    if attention_available("flex"):  # both run FlexAttention (fa3: in the 512-wide global layers)
        return None
    if attention_available("fa3") is None:
        return "fa3"
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12:
        return "flex"
    return None


def resolve_attention(choice="auto", fp8=False):
    """The kernel --attn names (auto: auto_attention) when it runs here, else ValueError; nothing is set."""
    impl = auto_attention(fp8) if choice == "auto" else choice
    why = attention_available(impl)
    if why:
        raise ValueError(f"--attn {impl}: {why}")
    return impl


def set_attention(choice="auto", fp8=False):
    """Choose the kernel of the causal forwards without a mask (plain prompts and the root pass of branched units):
    fa2 = torch SDPA's built-in FlashAttention 2, fa3 = FlashAttention 3 in SDPA's flash slot (torch's registry),
    fa4 = flash-attn-4 called directly, cudnn = SDPA's cuDNN kernel. Masked attention (the branch pass) and fp32 keep
    SDPA. Process-wide; call before any graph is captured. fp8: the model runs FP8 GEMMs (auto_attention).
    -> the attention in use."""
    impl = resolve_attention(choice, fp8)
    if _ATTN["impl"] == "fa3" and impl != "fa3":
        torch.nn.attention.restore_flash_attention_impl()
    if impl == "fa3" and _ATTN["impl"] != "fa3":
        torch.nn.attention.activate_flash_attention_impl("FA3")
    _ATTN.update(impl=impl, direct=_direct_attention(impl))
    return impl


def _direct_attention(impl):
    """A causal attention for the kernels that SDPA does not route to: [b, heads, L, d] in, [b, L, heads, d] out."""
    if impl == "fa4":
        from flash_attn.cute import interface as fa4

        @torch.compiler.disable
        def run(q, k, v, scale):
            o = fa4.flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), softmax_scale=scale,
                                    causal=True)
            return o[0] if isinstance(o, (tuple, list)) else o
        return run
    if impl == "cudnn":
        @torch.compiler.disable
        def run(q, k, v, scale):
            return _cudnn_causal(q, k, v, scale).transpose(1, 2).contiguous()
        return run
    return None


def _cudnn_causal(q, k, v, scale):
    """torch's cuDNN attention op, called as SDPA calls it once it chose cuDNN (the inputs as given, no mask; the
    log-sum-exp only for a gradient), so the same kernel and bits as SDPA under sdpa_kernel([CUDNN_ATTENTION]).
    sdpa_kernel's backend switches are process-wide: with the long lane's call in flight beside the main lane's, one
    call's exit restored the switches the other had set (flash, memory-efficient and math attention off for every later
    masked call), and a masked call in between saw cuDNN only."""
    lse = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    return torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, lse, 0.0, True, False, scale=scale)[0]


def torch_varlen_available(dtype):
    """None if torch's varlen attention (torch's built-in FlashAttention 2 on packed sequences, grouped-query: the op
    aten::_flash_attention_forward, which torch.nn.attention.varlen.varlen_attn wraps) can run compact rows here, else
    why not. The op is called directly (_varlen_attention): torch 2.11's varlen_attn takes no enable_gqa (2.5.2-2.8
    refused compact rows there), but its op takes grouped-query heads and the window sizes, as 2.13's does."""
    if not torch.cuda.is_available():
        return "needs CUDA"
    if torch.cuda.get_device_capability()[0] < 8:
        return "needs an sm80+ GPU"
    if dtype not in (torch.bfloat16, torch.float16):
        return "needs bf16 / fp16 activations"
    if not torch.backends.cuda.is_flash_attention_available():  # Windows wheels: built without USE_FLASH_ATTENTION
        return "this torch is built without FlashAttention"
    op = getattr(torch.ops.aten, "_flash_attention_forward", None)
    schema = str(op.default._schema) if op is not None else ""
    if "window_size_left" not in schema or "window_size_right" not in schema:
        return "this torch's FlashAttention op takes no window sizes"
    return None


GEMMA_COMPACT = "Gemma 4 needs --gemma-attn fa3 (Hopper) or flex"


def compact_rows(batches, fa3, gemma_kernels, varlen_why, cuda):
    """--batches -> (the kernel of compact rows: "fa3", "torch varlen" or "flex"; None for rows padded to graph lengths,
    why compact rows cannot run here or None). fa3: FlashAttention 3 runs here (Gemma 4: in its sliding layers);
    gemma_kernels: Gemma 4's kernel per layer type (None for other models); varlen_why: torch_varlen_available's answer
    (other models). auto takes compact rows only where FlashAttention 3 runs; torch's varlen attention (Llama models) and
    flex block masks per prompt (Gemma 4 with flex in every layer, the Blackwell workstation GPUs) need --batches
    compact."""
    gemma_flex = gemma_kernels is not None and set(gemma_kernels.values()) == {"flex"}
    why = varlen_why if gemma_kernels is None else None if gemma_flex else GEMMA_COMPACT
    torch_varlen = not fa3 and batches == "compact" and why is None and gemma_kernels is None
    flex_rows = not fa3 and batches == "compact" and gemma_flex
    if not (batches in ("compact", "auto") and (fa3 or torch_varlen or flex_rows) and cuda):
        return None, why
    return ("torch varlen" if torch_varlen else "flex" if flex_rows else "fa3"), why


def compact_refused(why):
    return ("--batches compact needs FlashAttention 3 (--attn fa3 / auto on Hopper; Gemma 4: --gemma-attn fa3) or "
            f"torch's varlen attention ({why})")


def persist_compile_cache():
    """torch.compile's cache (Inductor's compiled graphs, and the Triton kernels it keeps under them) in
    ~/.cache/basal/torchinductor, as --mode tpu keeps JAX's in ~/.cache/basal/jax. Inductor's default,
    /tmp/torchinductor_<user>, is emptied by a reboot on most systems (/tmp a tmpfs or cleaned at boot), so the first
    start after one compiled every forward again. A cached graph is the compiled code itself: the same kernels, the same
    answers. A TORCHINDUCTOR_CACHE_DIR given before basal was imported, or set to another directory since, is kept;
    Inductor writes its default there the first time it is asked (importing transformers' models already asks), and
    that one is replaced, Inductor's memoised paths cleared after the switch as its temporary_cache_dir does (the
    previous value back if that fails). Nothing changes without a usable home directory or a writable cache
    directory. Then Triton's cache directory follows it (pin_triton_cache)."""
    _persist_inductor_cache()
    pin_triton_cache()


def _persist_inductor_cache():
    from . import INDUCTOR_CACHE_DIR_GIVEN
    try:  # (a private module of torch's: a torch without it leaves the cache directory as it is)
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir
    except ImportError:
        return
    set_to = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    try:
        if INDUCTOR_CACHE_DIR_GIVEN or (set_to and os.path.abspath(set_to) != os.path.abspath(default_cache_dir())):
            return
        path = Path.home() / ".cache" / "basal" / "torchinductor"
        path.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError, KeyError):  # no home directory (RuntimeError), no account (KeyError)
        return
    if not os.access(path, os.W_OK | os.X_OK):
        return
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(path)
    try:
        from torch._inductor.utils import clear_caches
        clear_caches()
    except Exception:
        if set_to is None:
            del os.environ["TORCHINDUCTOR_CACHE_DIR"]
        else:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = set_to


def pin_triton_cache():
    """TRITON_CACHE_DIR set, before anything compiles, to the directory Inductor puts it in when it compiles: <its cache
    directory>/triton/<device>. Inductor sets it in the first start only, when it compiles a kernel, so the Triton
    kernels basal and fla launch themselves (fla's Gated DeltaNet kernels and convolution, basal's attention and
    quantisation kernels) were written there in a cold start, and every later start, whose compiled graphs came from
    Inductor's cache (or a prepared directory), looked for them in Triton's default (~/.triton/cache) and compiled them
    again: basal-omni-pico's first restart and its start after basal-prepare compiled 66 kernels and built 12
    launchers, 14 s of 56 s, on an RTX PRO 6000 Blackwell (only a second restart found them: 42 s). A TRITON_CACHE_DIR
    given is kept. A cached kernel is the compiled kernel itself: the same code, the same answers -> the directory, or
    None when it was given or cannot be named."""
    if os.environ.get("TRITON_CACHE_DIR"):
        return None
    try:
        from torch._inductor.runtime.cache_dir_utils import triton_cache_dir
        dev = torch.cuda.current_device() if torch.cuda.is_available() else 0
        path = triton_cache_dir(dev)
    except Exception:  # (no torch compiler, no CUDA device, no writable cache directory)
        return None
    os.environ["TRITON_CACHE_DIR"] = path
    return path


# config.json "layer_types" of attention layers; any other kind (Qwen3.5's linear_attention: Gated DeltaNet, Mamba,
# conv) carries a recurrent state from token to token
ATTENTION_LAYERS = {"full_attention", "sliding_attention", "chunked_attention"}
RECURRENT_MODEL_TYPES = ("qwen3_5", "qwen3_next", "mamba", "jamba", "zamba", "bamba", "falcon_h1", "granitemoehybrid",
                         "nemotron_h", "lfm2", "recurrent_gemma", "rwkv")


def recurrent_layers(model_dir, strict=False):
    """The recurrent-state layers of a model (Gated DeltaNet / linear attention as in Qwen3.5, Mamba, conv), read from
    its config.json before any weights are -> e.g. "18 linear_attention layers" or "model_type qwen3_5_text"; None for
    an attention-only decoder or without a readable config.json (strict: one that exists but cannot be read or
    parsed raises instead)."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        if strict and not isinstance(e, FileNotFoundError):
            raise
        return None
    cfgs = (cfg, cfg.get("text_config") or {})  # multimodal models: the decoder's settings in text_config
    for c in cfgs:
        kinds = [k for k in c.get("layer_types") or () if k not in ATTENTION_LAYERS]
        if kinds:
            return ", ".join(f"{kinds.count(k)} {k}" for k in sorted(set(kinds))) + " layers"
    for c in cfgs:
        if str(c.get("model_type") or "").startswith(RECURRENT_MODEL_TYPES):
            return f"model_type {c['model_type']}"
    return None


def recurrent_refused(model, what, gdn=False):
    """The refusal of the shared-prefix engines for a model with recurrent-state layers. Their prefix tries, two passes,
    compact rows and caches hold attention keys and values only: a Gated DeltaNet layer would restart from zero state
    below a shared prefix and run across the prompts of a packed row, so the answers would be wrong without any error
    (v2.3.1 with the 0.8B pico, 21 Oct). Since 2.4 the CUDA graph engine carries the recurrent state of Qwen3.5 decoders
    (gdn: basal/gdn_graph.py, --mode fast and fast-nocompile); fast-exit still refuses them, --mode mps too
    (gdn_mps_refused), and every other recurrent model stays refused by all of them."""
    if gdn:
        return (f"{model}: {what} (recurrent state: Gated DeltaNet, Qwen3.5). --mode fast-exit keeps attention keys "
                "and values only, between exit heads trained for Llama models, and would answer wrongly; serve it with "
                "--mode fast (CUDA), --mode eager (exact) or --mode vllm")
    return (f"{model}: {what} (recurrent state: Gated DeltaNet / linear attention, as in Qwen3.5). The CUDA graph "
            "engine (--mode fast, fast-nocompile, fast-exit, fp8, nvfp4) carries the recurrent state of Qwen3.5 "
            "decoders only, and --mode mps of none: they would answer wrongly; serve it with --mode eager (exact) or "
            "--mode vllm (faster), or --mode gguf with a GGUF file")


def gdn_mps_refused(model):
    """--mode mps of a Qwen3.5 model (basal 2.5). GDNMPSBackend (basal/gdn_graph.py) carries the recurrent state and
    answers as --mode eager does, but without flash-linear-attention (CUDA only) its Gated DeltaNet layers run the
    reference PyTorch kernels: about 3.75 s per prompt for the 0.8B pico on an M4 Pro (eager: 4.2 s). Refused
    until a Metal kernel exists; BASAL_EXPERIMENTAL_GDN_MPS=1 turns it on for development only."""
    return (f"{model}: --mode mps is not served for Qwen3.5 (Gated DeltaNet) models in this version: without "
            "flash-linear-attention's kernels (CUDA only) its Gated DeltaNet layers take seconds per prompt on an Apple "
            "GPU. On a Mac serve it with --mode mlx (MLX: the model's own bf16 weights, computed in float32) or the "
            "-GGUF file with --mode gguf (llama.cpp on Metal). --mode eager (exact) runs it anywhere, --mode fast on "
            "CUDA")


VARLOOP_KINDS = ("eager", "graph")  # the engines with a looped forward: VarLoopForward, the CUDA graph engine's


def varloop_refused(model, mode):
    """The refusal of an engine without a looped forward (MLX, MPS, vLLM, GGUF, ...; VARLOOP_KINDS have one) for a
    VarLoop checkpoint (varloop.json). Its config.json and weights are its base model's, so such an engine loaded them
    as a plain model: 3.0.3's --mode mps and mlx (the default on a Mac with mlx installed) served the base model's
    answers without its loop and without a word."""
    return (f"{model}: a looped model (varloop.json) runs its middle layers more than once per read; --mode {mode} has "
            "no looped forward and would serve its base model without the loop. Serve it with --mode fast or fp8 "
            "(the CUDA graph engine, NVIDIA GPUs); --mode eager also serves one without a V6/V7 controller")


def varloop_nvfp4_refused(model):
    """The refusal of --mode nvfp4 (--quant nvfp4) for a VarLoop checkpoint: the looped graph engines quantise row FP8,
    block FP8, int8 and W4A16 layers, and have no NVFP4 quantiser: without this check such a model was served with its
    bf16 weights while GET /v1/models, the inference signature and the state-cache identity named it nvfp4."""
    return (f"{model}: a looped model (varloop.json) has no NVFP4 quantiser for its looped layers; --mode nvfp4 would "
            "serve its bf16 weights and report them as nvfp4. Serve it with --mode fp8 (row FP8, plus the W4A16 "
            "layers a checkpoint names in u1a16_gauge_meta.json) or --mode fast (bf16)")


def refuse_looped(model_dir, mode):
    """ValueError(varloop_refused) for a looped model (varloop.json) in an engine without a looped forward, before
    anything is loaded or started. The server refuses it from its metadata files; basal-bench, basal-agree and library
    callers build the engines directly (vLLM, SGLang, llama.cpp, Ollama, strix, tpu and fast-exit had no check)."""
    from .varloop import is_varloop_dir
    if is_varloop_dir(model_dir):
        raise ValueError(varloop_refused(model_dir, mode))


def one_way_refused(model_dir, mode):
    """Why an engine that reads every prompt one way with the plain causal forward (tpu, strix) cannot serve the model
    at model_dir (derive.reading_refused: read two-way, with isolated options or its state prefix both ways), or None.
    The server refuses such a model for them (two_way_refused); basal-bench builds the engines directly."""
    from .derive import reading_refused
    how = reading_refused(model_dir)
    return how and (f"{model_dir}: {how}; --mode {mode} reads every prompt one way (causally) and would serve another "
                    "reading than the model's. Serve it with --mode eager, which reads every such model as trained")


def noncausal_reason_cfg(cfg):
    """Reason string if a config dict or HF PreTrainedConfig specifies native non-causal text attention
    (`is_causal=False` or `use_bidirectional_attention` set to `"all"` or `True`), else None."""
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        cfgs = [cfg]
        if isinstance(cfg.get("text_config"), dict):
            cfgs.append(cfg["text_config"])
        for c in cfgs:
            uba = c.get("use_bidirectional_attention")
            if uba == "all" or uba is True:
                return "use_bidirectional_attention=True" if uba is True else 'use_bidirectional_attention="all"'
        for c in cfgs:
            if c.get("is_causal") is False:
                return "is_causal=False"
        return None
    cfgs = [cfg]
    if hasattr(cfg, "get_text_config"):
        tc = cfg.get_text_config()
        if tc is not None and tc is not cfg:
            cfgs.append(tc)
    else:
        tc = getattr(cfg, "text_config", None)
        if tc is not None:
            cfgs.append(tc)
    for c in cfgs:
        uba = getattr(c, "use_bidirectional_attention", None)
        if uba == "all" or uba is True:
            return "use_bidirectional_attention=True" if uba is True else 'use_bidirectional_attention="all"'
    for c in cfgs:
        if getattr(c, "is_causal", True) is False:
            return "is_causal=False"
    return None


def _noncausal_reason_dir(model_dir):
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(cfg, dict):
        return None
    return noncausal_reason_cfg(cfg)


def noncausal_refused(model_dir, mode):
    """Why a causal-only backend cannot serve a checkpoint whose config.json enables native non-causal text attention
    (`is_causal=False` or `use_bidirectional_attention` set to `"all"` or `True`), or None."""
    why = _noncausal_reason_dir(model_dir)
    if not why:
        return None
    return (f"its config.json sets {why} (non-causal text attention), which --mode {mode} cannot represent; "
            "serve this model with --mode eager")


def code_logprobs(got, ids, engine):
    """An external engine's log-probabilities of the option codes (got: {code: log-probability} of the codes it
    returned) -> one per code of ids, for the softmax of the code readout. A code the engine did not return gets -1e9
    (no mass: an engine that lists its top tokens left it below them). A reply with no code of a finite
    log-probability, or with a NaN or +inf one, raises RuntimeError: the softmax gave every option the same
    probability (or NaN), an answer the engine never gave."""
    vals = [got.get(i) for i in ids]
    bad = next((v for v in vals if v is not None and (math.isnan(v) or v == math.inf)), None)
    if bad is not None:
        raise RuntimeError(f"{engine} returned the log-probability {bad} for an option code: its answer cannot be read")
    if not any(v is not None and math.isfinite(v) for v in vals):
        raise RuntimeError(f"{engine} returned no log-probability for any of the {len(ids)} option codes at the answer "
                           "position: its answer cannot be read (check that it serves this model, with the tokenizer "
                           "of the model folder)")
    return [-1e9 if v is None else v for v in vals]


def fp8_refused():
    """Why torchao FP8 (--mode fp8, --quant fp8) cannot run here, None if it can: its FP8 matrix multiplies need a GPU
    of compute capability 8.9 or newer (Ada, Hopper, Blackwell); on older GPUs torchao failed only after the model was
    loaded (RTX 3090, #33)."""
    if not torch.cuda.is_available():
        return "--mode fp8 needs a CUDA GPU of compute capability 8.9 or newer (Ada, Hopper, Blackwell)"
    cc = torch.cuda.get_device_capability()
    if tuple(cc) < (8, 9):
        return (f"--mode fp8 needs a GPU of compute capability 8.9 or newer (Ada, Hopper, Blackwell) for its FP8 "
                f"matrix multiplies; {torch.cuda.get_device_name()} is sm_{cc[0]}{cc[1]}. Serve with --mode fast "
                "(bf16) on this GPU")
    return None



def nvfp4_refused():
    """Why NVFP4 (--mode nvfp4, --quant nvfp4) cannot run here, None if it can: its block-scaled FP4 matrix multiplies
    (torchao's, and basal/nvfp4.py's for basal-omni) need a GPU of compute capability 10.0 or newer (B200 / B300
    sm_100, RTX PRO 6000 / RTX 50xx sm_120, GB10 sm_121). Without this check an H100 or an Ada GPU loaded the weights
    and failed in the first FP4 GEMM at warm-up."""
    if not torch.cuda.is_available():
        return "--mode nvfp4 needs a CUDA GPU of compute capability 10.0 or newer (Blackwell)"
    cc = torch.cuda.get_device_capability()
    if tuple(cc) < (10, 0):
        other = "--mode fp8 or --mode fast (bf16)" if tuple(cc) >= (8, 9) else "--mode fast (bf16)"
        return (f"--mode nvfp4 needs a GPU of compute capability 10.0 or newer (Blackwell) for its FP4 matrix "
                f"multiplies; {torch.cuda.get_device_name()} is sm_{cc[0]}{cc[1]}. Serve with {other} on this GPU")
    return None

# block FP8 (basal-omni): the first and the last this many decoder layers keep bf16 weights (--fp8-bf16-layers)
FP8_BF16_LAYERS = 2


def quant_load_refused(quant_load, quant, fp8_scaling, nvfp4_amax, gemma4, fp8_checkpoint, llama_graph="off",
                       looped_gemma=False):
    """Why --quant-load cannot be used as given (None when it can): cpu keeps the bf16 weights in host memory and
    quantises one decoder layer at a time on the GPU, so it needs a quantisation made at load time (--mode fp8 with
    block scaling, --mode nvfp4 with --nvfp4-amax, or --mode int8) of basal-omni (Gemma 4), or block FP8 / int8 of
    LlamaGraph (its NVFP4 is torchao's, which quantises every layer at once). A looped Gemma 4 model (looped_gemma)
    is moved to the GPU whole before it is quantised, so it is refused."""
    if quant_load not in ("gpu", "cpu"):
        return f"--quant-load {quant_load!r}: gpu or cpu"
    if quant_load == "cpu" and looped_gemma:
        return ("--quant-load cpu: a looped Gemma 4 model (varloop.json) is loaded whole on the GPU before it is "
                "quantised in this version; serve it with --quant-load gpu (the default) on a GPU that holds its "
                "bf16 weights")
    ok_arch = gemma4 or llama_graph == "on"
    if quant_load == "cpu" and (fp8_checkpoint or not ok_arch or not (
            quant == "fp8" and fp8_scaling == "block" or quant == "nvfp4" and nvfp4_amax is not None and gemma4
            or quant in ("int8", "int8_w8a16"))):
        return ("--quant-load cpu: basal-omni (Gemma 4) in --mode fp8 (block scaling), int8 or nvfp4 with "
                "--nvfp4-amax, or --llama-graph on in --mode fp8 (block scaling) or int8, from its bf16 weights")
    return None


def graph_memory_bytes(gb):
    """--graph-memory-gb N -> bytes (None: the measured free memory, the default)."""
    if gb is None:
        return None
    if not gb > 0:
        raise ValueError(f"--graph-memory-gb {gb}: give a size in GiB above 0")
    return int(gb * 2 ** 30)


def fp8_scaling_of(scaling, quant, gemma4, fp8_checkpoint):
    """--fp8-scaling auto -> block for basal-omni's bf16 weights under --mode fp8 (torchao's per-row FP8 failed its
    port gate there), row otherwise; an FP8 checkpoint keeps its stored weights. row / block are kept as given."""
    if scaling != "auto":
        return scaling
    return "block" if quant == "fp8" and gemma4 and not fp8_checkpoint else "row"


def state_cache_used(state_cache_gb, quant, fp8_scaling):
    """--state-cache-gb as the graph engine uses it: 0 for block FP8 at load time (--mode fp8 on basal-omni's bf16
    weights), with one start-up warning: a state continued from a cached one answered NaN there, then CUDA errors on
    every request (basal-omni-1.0-ultra, H100), so in this release block FP8 serves without the state cache."""
    if state_cache_gb and quant == "fp8" and fp8_scaling == "block":
        print("basal: warning: --state-cache-gb is not used with --mode fp8 (block scaling) in this release: the state "
              "cache is off", flush=True)
        return 0
    return state_cache_gb


def state_disk_unused(used, shared):
    """--state-cache-dir where block FP8 serves without the state cache (used 0, state_cache_used) -> its start-up
    warning (the disk tier is not built), else None. Without prefix sharing (not shared: --orders 1 with --soam off)
    the engine keeps no state cache either; basal-serve names --state-cache-gb and DIR for it in one line before the
    engine is built (server.caches_unused), so None."""
    if used or not shared:
        return None
    return ("basal: warning: --state-cache-dir is not used: the state cache is off with --mode fp8 (block scaling), so "
            "no state is kept on disk")


def looped_exit_rows(varloop_graph, flat):
    """Where a looped model's early exit is decided (GraphBackend._run_shared): None without an early exit; "flat" in
    the Llama looped graph's flat rows (flat: llama_flat), which decide it per question, branched rows too; "plain" in
    one-prompt plain rows (the Gemma 4 looped graph). Shared, cached and template-prefix rows run every pass."""
    if varloop_graph is None or getattr(varloop_graph, "exit_tau", None) is None:
        return None
    return "flat" if flat else "plain"


def v6v7_serving_policy(v6v7_op, shared, two_way, has_pb, prefix, state_cache_gb, quant, fp8_scaling,
                        state_cache_dir=None, looped_exit=None):
    """Resolve prefix-sharing and state-cache flags for GraphBackend.

    V6/V7 operating points (CoreGateHead exit, WorkSet v2, PostCoda Clean CD, Pass-1 confidence guard) must serve
    every question through the same plain path whether alone, grouped on one state, or repeated, so prefix sharing,
    --prefix-cache, --state-cache-gb, and --state-cache-dir are disabled with one start-up notice. A looped model's
    early exit (looped_exit_rows) is decided in plain and flat rows only: "plain" is served as a V6/V7 operating point;
    "flat" keeps prefix sharing (its flat rows exit per question) and disables the caches, whose rows run every pass.
    Returns (eff_shared, eff_prefix, used_gb, notices)."""
    eff_shared = bool(shared) and (not two_way or bool(has_pb))
    if looped_exit == "flat" and not v6v7_op:
        off = [name for name, on in (("--prefix-cache", prefix and shared), ("--state-cache-gb", state_cache_gb),
                                     ("--state-cache-dir", state_cache_dir)) if on]
        notices = [f"basal: note: VarLoop early exit (--varloop-exit-tau) disables {', '.join(off)} so every question "
                   "decides its own exit"] if off else []
        return eff_shared, False, 0, notices
    if looped_exit == "plain" and not v6v7_op:
        _, _, _, notices = v6v7_serving_policy(True, shared, two_way, has_pb, prefix, state_cache_gb, quant,
                                               fp8_scaling, state_cache_dir)
        return False, False, 0, [n.replace("V6/V7 operating point", "early exit (--varloop-exit-tau)") for n in notices]
    if not v6v7_op:
        eff_prefix = bool(prefix) and bool(shared)
        used = state_cache_used(state_cache_gb, quant, fp8_scaling)
        unused = state_disk_unused(used, shared) if state_cache_dir else None
        return eff_shared, eff_prefix, used, ([unused] if unused else [])
    disabled = []
    if eff_shared:
        disabled.append("prefix sharing")
    if prefix and shared:
        disabled.append("--prefix-cache")
    if state_cache_gb:
        disabled.append("--state-cache-gb")
    if state_cache_dir:
        disabled.append("--state-cache-dir")
    notices = []
    if disabled:
        notices.append(
            "basal: note: VarLoop V6/V7 operating point disables "
            + ", ".join(disabled)
            + " so every question runs through the same plain path"
        )
    return False, False, 0, notices


# basal-omni quantised at load time (--mode fp8 with block scaling, --mode nvfp4 --nvfp4-amax, --mode int8) serves only
# the text shapes (hidden size, decoder layers) that kept the paired accuracy rule against bf16 with their own
# calibration: ultra (31B) in all three (NVFP4 by a narrow margin, 2.4% of top answers change; int8 0.6%); max (12B)
# failed NVFP4 and int8 (int8: 1.13% errors among the answers accepted at the 1% target)
OMNI_QUANT_SHAPES = {(5376, 60): "basal-omni ultra (31B)"}
OMNI_EDGE_QUANT_SHAPES = {(2560, 42): "basal-omni mini (E4B)"}
SMALL_GPU_VRAM_BYTES = 10 * (1 << 30)  # <= 10 GiB (6-8 GB cards) triggers auto table-offload & compact graph plan


def effective_vram_bytes(dev=None):
    """Total usable VRAM on a CUDA device, respecting torch.cuda.set_per_process_memory_fraction (None off CUDA)."""
    if not torch.cuda.is_available():
        return None
    d = torch.device(dev) if dev is not None else torch.device("cuda", torch.cuda.current_device())
    if d.type != "cuda":
        return None
    idx = d.index if d.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(idx).total_memory
    frac = (torch.cuda.get_per_process_memory_fraction(idx)
            if hasattr(torch.cuda, "get_per_process_memory_fraction") else 1.0)
    return int(total * frac)


def resolve_table_offload(spec, model_dir, dev=None):
    """Resolve table_offload ('off'|'on'|'auto'|bool) -> bool: offloads PLE, token embeddings, and lm_head to host."""
    if isinstance(spec, bool):
        return spec
    if spec in (None, "off"):
        return False
    if spec == "on":
        return True
    if spec == "auto":
        from . import gemma4_graph
        vram = effective_vram_bytes(dev)
        return bool(vram is not None and vram <= SMALL_GPU_VRAM_BYTES and gemma4_graph.is_gemma4_dir(model_dir))
    raise ValueError(f"--table-offload {spec!r}: off, on or auto")


def resolved_quant_of(quant, model_dir, table_offload="off", backend=None):
    """Actual quantization format served for `quant`: on Gemma 4 E4B (mini) with table offload active,
    --mode int8 selects weight-only 1x128 row-block W8A16 ('int8_w8a16') instead of 128x128 W8A8 ('int8')."""
    rq = getattr(backend, "resolved_quant", None)
    if isinstance(rq, str):
        return rq
    if quant == "int8" and model_dir is not None and resolve_table_offload(table_offload, model_dir):
        try:
            cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        text = cfg.get("text_config") or cfg
        if (text.get("hidden_size"), text.get("num_hidden_layers")) in OMNI_EDGE_QUANT_SHAPES:
            return "int8_w8a16"
    return quant


def omni_quant_refused(model_dir, quant, nvfp4_amax=None, table_offload=False):
    """None when basal-omni at `model_dir` may be quantised at load time with `quant` (fp8 = block FP8, nvfp4 = NVFP4
    with calibrated input scales), else why not; read from config.json before any weight is loaded."""
    if quant == "nvfp4" and nvfp4_amax is None:
        return ("--mode nvfp4 with basal-omni (Gemma 4) needs the calibrated input amax of each decoder linear: "
                "--nvfp4-amax <file>, or NVFP4_AMAX.json in the model folder")
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    text = cfg.get("text_config") or cfg
    shape = (text.get("hidden_size"), text.get("num_hidden_layers"))
    if shape in OMNI_QUANT_SHAPES:
        return None
    if table_offload and quant in ("fp8", "int8", "int8_w8a16") and shape in OMNI_EDGE_QUANT_SHAPES:
        return None
    return (f"--mode {quant} at load time passed its accuracy gate on {', '.join(OMNI_QUANT_SHAPES.values())} only; "
            f"this model (hidden size {shape[0]}, {shape[1]} layers) is refused. Serve it with --mode fast (bf16) or "
            "its -FP8 checkpoint")


def _copy_same(dst, src):
    """dst.copy_(src) for a captured graph's shared output: the same dtype and shape, so the copy is exact."""
    if dst.dtype != src.dtype or dst.shape != src.shape:
        raise RuntimeError(f"graph output {tuple(src.shape)} {src.dtype} does not fit its buffer {tuple(dst.shape)} "
                           f"{dst.dtype}")
    return dst.copy_(src)


class _EagerGraph:
    """Stands in for a graph that a serving lane lacks (GraphBackend.lane: no capture while other lanes replay):
    replay() runs the forward on the current stream into the output of its first call."""

    def __init__(self, fn, static):
        self.fn, self.static = fn, static
        self.out = fn(*static)

    def replay(self):
        _copy_same(self.out, self.fn(*self.static))


class _ColdCaptureFailed(Exception):
    """GraphBackend._record_cold: graph `key`, captured without a warm-up call, needed one (why: the error)."""

    def __init__(self, key, why):
        super().__init__(f"graph {key}: {why}")
        self.key, self.why = key, why


def _graph_tokens(key):
    """A graph's size for the capture order: (tokens it runs, pass 2: query-key pairs). key: ("p", rows, length),
    ("c", tokens), ("lf", tokens, reads) or ("x", rows, branch length, root length)."""
    if key[0] == "p":
        return key[1] * key[2], 0
    if key[0] in ("c", "lf"):
        return key[1], 0
    return key[1] * key[2], key[1] * key[2] * (key[3] + key[2])


def _varlen_attention(q, k, v, cu, scale, layer=0, impl="fa3"):
    """Causal attention of compact rows: [1, heads, T, d] in (prompts packed back to back, cu = their cumulative token
    counts, int32, empty prompts at the end), [1, T, heads, d] out. impl (the backend's compact_kernel): "fa3" =
    FlashAttention 3's varlen kernel, "torch varlen" = torch's FlashAttention 2 on packed sequences (any sm80+ GPU:
    the op aten::_flash_attention_forward with the arguments torch 2.13's varlen_attn passes it for a causal window
    (-1, 0), so the same kernel and numbers; torch 2.11's varlen_attn cannot pass grouped-query heads); both are torch
    ops, so the compiled forward has no graph break. FA3: the same rows as the padded forward on an H100.
    With a template prefix cu = (cu_q, cu_k, gather, prefix): every prompt's keys / values are its template prefix's
    (prefix[layer] = (K, V) [prefix tokens, kv heads, d], computed at start-up) followed by its own; gather picks them
    from prefix + own tokens, and the queries (own tokens) attend bottom-right causally."""
    T = q.shape[2]
    k, v = k[0].transpose(0, 1), v[0].transpose(0, 1)
    if isinstance(cu, tuple):
        cu, cu_k, gather, prefix = cu
        pk, pv = prefix[layer]
        k = torch.cat([pk, k]).index_select(0, gather)
        v = torch.cat([pv, v]).index_select(0, gather)
    else:
        cu_k = cu
    if impl == "torch varlen":  # (varlen_attn's call: dropout 0, causal, no debug mask, window (-1, 0))
        return torch.ops.aten._flash_attention_forward(q[0].transpose(0, 1), k, v, cu, cu_k, T, k.shape[0], 0.0, True,
                                                       return_debug_mask=False, scale=scale, window_size_left=-1,
                                                       window_size_right=0)[0][None]
    import flash_attn_interface as fa3
    o = fa3.flash_attn_varlen_func(q[0].transpose(0, 1), k, v, cu, cu_k, T, k.shape[0], softmax_scale=scale,
                                   causal=True)
    return (o[0] if isinstance(o, (tuple, list)) else o)[None]


def basal_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None,
                    basal_kv=None, basal_prefix=None, basal_cu=None, basal_varlen="fa3", basal_tree=None,
                    basal_layer_kv=None, **kwargs):
    """torch SDPA with additions for the two-pass forward of branched units and for compact rows (the kwargs pass
    through the transformers model forward): basal_kv[layer] = (K, V) buffers that receive this layer's keys and
    values (the root pass; basal_layer_kv = this layer's (K, V) alone, as the per-layer compiled forward passes them,
    so that a compiled layer does not depend on its index), basal_prefix[layer] = (K, V) of a computed prefix that the
    queries also attend to (the branch pass), basal_cu = cumulative token counts of prompts packed into one row (each
    attends to itself only), basal_varlen = the kernel of those rows (_varlen_attention's impl), basal_tree = the
    branch pass without dense masks: the queries attend to the prefix and, per trie block, to their own ancestors
    separately, merged by log-sum-exp (no concatenated keys, no [N, P + N] mask); _block_plan's batches on the CPU, a
    _VarlenTree on CUDA.
    A causal forward without a mask uses the kernel chosen by set_attention (--attn)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if basal_cu is not None:
        return _varlen_attention(query, key, value, basal_cu, scaling, module.layer_idx, basal_varlen), None
    if basal_tree is not None:
        k, v = basal_prefix[module.layer_idx]
        if isinstance(basal_tree, _VarlenTree):
            return _cascade_varlen(query, key, value, k, v, basal_tree, scaling), None
        o_p, l_p = _attention_lse(query, k, v, scaling)
        o_b, l_b = _branch_attention(query, key, value, scaling, basal_tree)
        return _merge_attention(o_p, l_p, o_b, l_b).transpose(1, 2).contiguous(), None
    if basal_kv is not None or basal_layer_kv is not None:
        k, v = basal_layer_kv if basal_layer_kv is not None else basal_kv[module.layer_idx]
        k.copy_(key); v.copy_(value)
    if basal_prefix is not None:
        k, v = basal_prefix[module.layer_idx]
        key, value = torch.cat([k, key], 2), torch.cat([v, value], 2)
    direct = _ATTN["direct"]
    if (direct is not None and attention_mask is None and basal_prefix is None and query.shape[2] > 1
            and query.dtype in (torch.bfloat16, torch.float16)):
        return direct(query, key, value, scaling), None
    groups = getattr(module, "num_key_value_groups", 1)
    if attention_mask is not None and key.shape[1] == 1 and groups > 1:
        # one key / value head: transformers' repeat_kv would hand SDPA a stride-0 view, and the memory-efficient
        # kernel (the dispatcher's pick for a masked call) then returns a wrong last query row on torch < 2.14.1 at
        # query lengths 1 mod 64 (head size 128; 1 mod 32 at 256 and 512): pytorch/pytorch#191937, fp32 last rows off
        # by ~3 on an H100 (20 Oct). The heads are copied here instead (basal-2.0 has 2 or 8 key / value heads, which
        # repeat_kv already copies)
        key, value = (x.expand(-1, groups, -1, -1).contiguous() for x in (key, value))
        module = SimpleNamespace(num_key_value_groups=1, is_causal=getattr(module, "is_causal", True))
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                  is_causal=is_causal, **kwargs)


def fp32_masked_attention(module, query, key, value, attention_mask, **kwargs):
    """transformers' SDPA attention with a masked call computed in fp32 (--mode mps --dtype float16): PyTorch's MPSGraph
    attention multiplies queries by keys in the input dtype, then adds the mask, so a masked key whose fp16 score
    overflows gave inf + -inf = NaN for the whole row (on the Apple GPUs whose MPSGraph does not fuse the three)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if attention_mask is None:
        return sdpa_attention_forward(module, query, key, value, None, **kwargs)
    if attention_mask.is_floating_point():
        attention_mask = attention_mask.float()
    o, w = sdpa_attention_forward(module, query.float(), key.float(), value.float(), attention_mask, **kwargs)
    return o.to(query.dtype), w


def _attention_lse(q, k, v, scale, mask=None):
    """Attention and its log-sum-exp on the CPU (SDPA's CPU flash kernel, the one SDPA picks there): q [B, H, S, d],
    k / v [B, Hkv, L, d], mask bool broadcastable to [B, 1, S, L] or None -> (o [B, H, S, d], lse [B, H, S] fp32).
    Without a mask the H / Hkv query heads of each key / value head are folded into the query length (grouped-query
    attention without copying keys)."""
    flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
    B, H, S, d = q.shape
    r = H // k.shape[1]
    if mask is None:
        o, lse = flash(q.reshape(B, k.shape[1], r * S, d), k, v, scale=scale)
        return o.reshape(B, H, S, d), lse.reshape(B, H, S)
    # -inf so large FP16 scores cannot overwhelm a finite mask floor (_block_plan ensures every row sees at least one key)
    add = torch.zeros(mask.shape, dtype=q.dtype, device=q.device).masked_fill(~mask, float("-inf"))
    if r > 1:
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    return flash(q, k, v, attn_mask=add, scale=scale)


def _merge_attention(o1, l1, o2, l2):
    """Two attentions over disjoint key sets with their log-sum-exp -> the attention over the union: the softmax over
    all the keys, summed in another order. Weights in fp32; a part that saw no key weighs 0."""
    lse = torch.logaddexp(l1, l2)
    w1, w2 = torch.exp(l1 - lse)[..., None], torch.exp(l2 - lse)[..., None]
    return (torch.where(w1 > 0, o1.float() * w1, 0.0) + torch.where(w2 > 0, o2.float() * w2, 0.0)).to(o1.dtype)


def _block_plan(seg, parents, waste=1.5):
    """The branch pass per trie block, without a trie mask: block b's queries see the tokens of its ancestor blocks
    below the root and its own earlier tokens, i.e. keys = (ancestors' tokens, b's tokens) with a causal mask aligned at
    the end. seg: block of every token below the root (0..; each block contiguous, flattened depth first), parents: the
    parent block of every block (-1 = the root); a slice of whole top-level subtrees works as well. -> [(queries
    [n, m], keys [n, k], mask bool [n, 1, m, k])]: token indices (len(seg) = padding) of blocks of similar shape
    batched, padded to the batch's longest, at most `waste` x the real query-key pairs per batch (one block alone may
    exceed it)."""
    N = len(seg)
    span = {}
    for i, s in enumerate(seg):
        span[s] = (span.get(s, (i,))[0], i + 1)
    items = []
    for blk, (a, b) in span.items():
        anc, p = [], parents[blk]
        while p >= 0:
            anc = list(range(*span[p])) + anc
            p = parents[p]
        items.append((list(range(a, b)), anc))
    items.sort(key=lambda x: (len(x[0]), len(x[1])))
    plan, cur = [], []
    for it in items + [None]:
        if it is not None:
            nxt = cur + [it]
            m, k = max(len(q) for q, _ in nxt), max(len(q) + len(an) for q, an in nxt)
            if not cur or len(nxt) * m * k <= waste * sum(len(q) * (len(q) + len(an)) for q, an in nxt):
                cur = nxt
                continue
        m = max(len(q) for q, _ in cur)
        k = max(len(q) + len(an) for q, an in cur)
        qi = torch.full((len(cur), m), N, dtype=torch.long)
        ki = torch.full((len(cur), k), N, dtype=torch.long)
        mask = torch.zeros((len(cur), 1, m, k), dtype=torch.bool)
        i, j = torch.arange(m)[:, None], torch.arange(k)[None]
        for r, (q, an) in enumerate(cur):
            qi[r, : len(q)] = torch.tensor(q)
            ki[r, : len(an) + len(q)] = torch.tensor(an + q)
            mask[r, 0] = (j <= len(an) + i) & (j < len(an) + len(q))
            mask[r, 0, len(q):, 0] = True  # padding queries see one key (no row without keys)
        plan.append((qi, ki, mask))
        cur = [it] if it is not None else []
    return plan


def attention_only(cfg):
    """A model whose layers all attend to every earlier key (the Llama-based basal models): no sliding-window or
    linear-attention layers, so every key a branch token sees is in the root or in its block's ancestors and the branch
    pass can run as a cascade (_cascade on the CPU, _cascade_varlen on CUDA)."""
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return set(getattr(cfg, "layer_types", None) or ["full_attention"]) == {"full_attention"} \
        and not getattr(cfg, "sliding_window", None)


def cascade_ok(cfg):
    """The CPU branch pass of _cascade: attention-only models (attention_only); models with sliding-window or
    linear-attention layers keep the dense pass over the transformers cache, as does a torch without the CPU flash
    kernel _attention_lse calls (a private aten op; basal pins only torch>=2.11,<2.15)."""
    return attention_only(cfg) and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention_for_cpu")


def _branch_attention(q, k, v, scale, plan):
    """The branch part of the branch pass: q [1, H, N, d], k / v [1, Hkv, N, d] (the tokens below the root) and
    _block_plan's batches -> (o [1, H, N, d], lse [1, H, N] fp32)."""
    _, H, N, d = q.shape
    o = q.new_empty(H, N + 1, d)
    lse = torch.empty(H, N + 1, dtype=torch.float32, device=q.device)
    qp, kp, vp = (torch.cat([x[0], x.new_zeros(x.shape[1], 1, d)], 1) for x in (q, k, v))  # [heads, N + 1, d]
    for qi, ki, mask in plan:
        ob, lb = _attention_lse(qp[:, qi].transpose(0, 1), kp[:, ki].transpose(0, 1), vp[:, ki].transpose(0, 1),
                                scale, mask)
        o[:, qi] = ob.transpose(0, 1)
        lse[:, qi] = lb.transpose(0, 1)
    return o[None, :, :N], lse[None, :, :N]


class _VarlenTree(NamedTuple):
    """The branch pass of B rows of S tokens on CUDA (_cascade_varlen), built by _varlen_tree. Root part: every token
    of row r over the first used[r] keys of its root buffer (cu_qr / cu_kr: S / Lk tokens per row). Branch part: per
    trie block, its queries (flat indices qi, cu_q) over its ancestors' and own tokens (flat indices ki, cu_k), causal
    at the end; full: no padding tokens (qi is every token in order); fused: the merge compiled (_merge_fused)."""
    cu_qr: torch.Tensor
    cu_kr: torch.Tensor
    used: torch.Tensor
    qi: torch.Tensor
    ki: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q: int
    max_k: int
    full: bool
    fused: bool = False


def _ranges(starts, ends):
    """np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)]) in one expansion (int64)."""
    starts, ends = np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)
    lens = ends - starts
    total = int(lens.sum())
    return np.repeat(starts - (np.cumsum(lens) - lens), lens) + np.arange(total, dtype=np.int64)


def _varlen_tree(seg, parents, roots, Lk, to_dev, fused=False):
    """seg [B, S] numpy: the block of every token below the root (0..; contiguous, flattened depth first; -1 =
    padding), parents: per row the parent block of every block (-1 = the root), roots: the root's tokens per row, Lk:
    the length of the root key / value buffers, fused: merge with _merge_fused -> _VarlenTree on the device (to_dev:
    host array -> device)."""
    B, S = seg.shape
    ks, ke, qs, qe, cq, ck = [], [], [], [], [0], [0]  # (start, end) of every query and key range, flat indices
    for r in range(B):
        s, par, base = seg[r], parents[r], r * S
        n = int((s >= 0).sum())
        starts = np.flatnonzero(np.r_[True, s[1:n] != s[: n - 1]]) if n else np.zeros(0, dtype=np.int64)
        runs = list(zip(starts.tolist(), np.r_[starts[1:], n].tolist(), s[starts].tolist()))
        span = {x: (a, b) for a, b, x in runs}
        for a, b, x in runs:
            chain, p = [], par[x]
            while p >= 0:
                chain.append(span[p])
                p = par[p]
            m = b - a
            for pa, pb in reversed(chain):  # ancestors' tokens first, then the block's own
                ks.append(base + pa); ke.append(base + pb); m += pb - pa
            ks.append(base + a); ke.append(base + b)
            qs.append(base + a); qe.append(base + b)
            cq.append(cq[-1] + b - a)
            ck.append(ck[-1] + m)
    qi, ki = _ranges(qs, qe), _ranges(ks, ke)
    i32 = lambda x: to_dev(np.asarray(x, dtype=np.int32))  # noqa: E731
    return _VarlenTree(i32(np.arange(B + 1) * S), i32(np.arange(B + 1) * Lk), i32(roots), to_dev(qi), to_dev(ki),
                       i32(cq), i32(ck), int(np.diff(cq).max()), int(np.diff(ck).max()), len(qi) == B * S, fused)


def _varlen(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal=False, used=None):
    """torch's varlen attention (FlashAttention 2 on packed sequences, grouped-query) with its log-sum-exp: q [Tq, H,
    d], k / v [Tk, Hkv, d], cu_q / cu_k cumulative lengths (int32), used: the keys each sequence uses (seqused_k) or
    None, causal: aligned at the end of each sequence -> (o [Tq, H, d], lse [Tq, H] fp32). The log-sum-exp comes as
    [H, Tq] (torch 2.13, RTX 4090). The op varlen_attn (torch.nn.attention.varlen) runs, with the arguments it passes,
    called directly: varlen_attn wraps it in a Python custom op and allocates a random-number state per call, host
    time that an uncompiled pass 2 paid twice per layer (_cascade_varlen), more than the kernels took on a fast GPU."""
    o, lse, *_ = torch.ops.aten._flash_attention_forward(
        q, k, v, cu_q, cu_k, max_q, max_k, 0.0, causal, False, scale=scale, window_size_left=-1,
        window_size_right=0 if causal else -1, seqused_k=used)
    return o, (lse.transpose(0, 1) if lse.shape == (q.shape[1], q.shape[0]) else lse).float()


def _cascade_varlen(q, k, v, kp, vp, tree, scale):
    """The branch pass on CUDA: q [B, H, S, d], k / v [B, Hkv, S, d] (the rows' own tokens), kp / vp [B, Hkv, Lk, d]
    (the roots' key / value buffers, row r's root in its first tree.used[r] keys) -> [B, S, H, d]. The root part reads
    the buffers with no mask and no repeated heads, the branch part only each block's ancestors and own tokens; a
    padding token sees the root only, as in the dense mask."""
    B, H, S, d = q.shape
    Hkv, Lk = kp.shape[1], kp.shape[2]
    qf = q.transpose(1, 2).reshape(B * S, H, d)
    o_r, l_r = _varlen(qf, kp.transpose(1, 2).reshape(B * Lk, Hkv, d), vp.transpose(1, 2).reshape(B * Lk, Hkv, d),
                       tree.cu_qr, tree.cu_kr, S, Lk, scale, used=tree.used)
    kf, vf = (x.transpose(1, 2).reshape(B * S, Hkv, d) for x in (k, v))
    o_b, l_b = _varlen(qf if tree.full else qf[tree.qi], kf[tree.ki], vf[tree.ki], tree.cu_q, tree.cu_k, tree.max_q,
                       tree.max_k, scale, causal=True)
    if not tree.full:
        o_b = qf.new_zeros(B * S, H, d).index_copy_(0, tree.qi, o_b)
        l_b = torch.full((B * S, H), float("-inf"), device=q.device).index_copy_(0, tree.qi, l_b)
    return (_merge_fused() if tree.fused else _merge_attention)(o_r, l_r, o_b, l_b).view(B, S, H, d)


TORCHAO_VERSION = []


def key_pass(uuid):
    """A no-op Inductor pass whose uuid is `uuid`: as post_grad_custom_post_pass it changes no graph, and the compile
    caches (FX graph and AOTAutograd, on disk) key their entries on it (CustomGraphPass, their own way to key on a
    pass)."""
    from torch._inductor.custom_graph_pass import CustomGraphPass

    class BasalKey(CustomGraphPass):
        def __call__(self, graph):
            return None

        def uuid(self):
            return uuid

    return BasalKey()


def compile_key(extra=None):
    """The Inductor cache key for the torchao kernels active in this process."""
    parts = (["torchao:" + TORCHAO_VERSION[0]] if TORCHAO_VERSION else []) + ([extra] if extra else [])
    return {"post_grad_custom_post_pass": key_pass("|".join(parts))} if parts else {}


def compile_llama(fn, deterministic=False, extra_key=None, **kw):
    """torch.compile for the compiled functions of the graph engine's Llama forward (the forwards, the per-layer step,
    the lean layer, the early-exit segments, the cascade's merge), with Inductor's pointwise autotuning off: each
    pointwise kernel takes its first candidate config, untimed. Timed, a kernel's block shapes are within noise of each
    other, and some of them give other last bits: run on the same inputs, 6 of 28 of basal-2.0-mini's pointwise kernels
    (the fused rotary embeddings) changed a few elements with the block shape (H100, torch 2.11). So each cold start
    kept other shapes and could land in another answer set: 3 sets in 4 starts of basal-2.0-mini on an H100, and giving
    a start the configs another start had timed gave that start's answers byte for byte. BASAL_POINTWISE_AUTOTUNE=1:
    timed, as before.

    deterministic (--mode fp8, torchao's FP8 activations): Inductor's deterministic mode as well, so its reduction
    kernels take one config too, untimed. Its activation quantisation (the down projection's input: the SiLU product,
    each row's maximum and the scale) became reductions that Inductor timed at their first launch, and the block shape
    it kept changed the last bits: every cold start of basal-2.0-mini in --mode fp8 answered differently (two starts
    agreed on 0 of 36 gate answers on an H100). Untimed, two H100 starts answer the same byte for byte, and start
    sooner (nothing is timed: 588-604 s instead of 1,039-1,057 s). bf16 has no timed reduction and keeps its options,
    so its kernels and answers. Coordinate-descent tuning off as well: it times every kernel's neighbouring configs at
    its first launch, and deterministic mode spares only the reductions. torchao's FP8 config used to switch it on for
    the whole process (quantize: set_inductor_config=False now), and its pointwise picks (the rotary embeddings, the FP8
    cast of the SiLU product) differed per process: on an RTX PRO 6000 every start of basal-2.0-mini landed in one of
    two answer sets (4 of 36 gate answers identical between them); this option keeps it off whatever turns it on."""
    if os.environ.get("BASAL_POINTWISE_AUTOTUNE") == "1":
        k = compile_key(extra_key)
        return torch.compile(fn, options=k, **kw) if k else torch.compile(fn, **kw)
    options = {"triton.autotune_pointwise": False}
    if deterministic:
        options["deterministic"] = True
        options["coordinate_descent_tuning"] = False
    return torch.compile(fn, options={**options, **compile_key(extra_key)}, **kw)


def compile_untimed(fn, **kw):
    """torch.compile for basal's other compiled functions: basal-omni's (Gemma 4) forward pieces and its compiled
    flex_attention, Qwen3.5's layer functions, the block-quantised activations (--mode fp8 / int8 on basal-omni) and
    the FP8 checkpoints' input cast. Nothing in them is timed at a first launch: Inductor's deterministic mode (each
    reduction one config; TORCHINDUCTOR_DETERMINISTIC=0: without it), pointwise autotuning off (each pointwise kernel
    its first candidate config) and coordinate-descent tuning off. With pointwise autotuning on, each start timed the
    pointwise kernels' block shapes and kept its own picks: two cold starts of a dual basal-omni model picked
    differently for 17 of the 36 kernels they timed, and its long rank requests (states read in chunks, beyond the
    graphs) answered differently from start to start. compile_llama's note has why a block shape changes the
    last bits (the rotary embeddings)."""
    options = {"triton.autotune_pointwise": False, "coordinate_descent_tuning": False,
               "deterministic": os.environ.get("TORCHINDUCTOR_DETERMINISTIC", "1") == "1"}
    return torch.compile(fn, options={**options, **compile_key()}, **kw)


@functools.cache
def _merge_fused():
    """_merge_attention compiled for _cascade_varlen (dynamic shapes; a GraphBackend that compiles, with Triton): one
    kernel per layer instead of ~15 small ones (log-sum-exp, the two weights, casts, products, guards, sum, cast back),
    which the uncompiled pass 2 launched one by one: on a fast GPU the GPU then waits for the host, and basal-2.0-mini's
    40-question requests ran 0.90x as fast as the dense pass on an H100 (#39). The same operations in the same order in
    fp32 (Inductor's exp is libdevice's, as ATen's). GraphBackend._warm_cascade compiles it at start-up."""
    return compile_llama(_merge_attention, dynamic=True, fullgraph=True)


def _layer_call(layer, h, mask, pe, pos, kv):
    """One decoder layer as the transformers model's loop calls it, its (K, V) buffers passed alone (basal_layer_kv):
    compiled once (--compile-scope layer), it serves every layer, which differ only in their weights (inputs to the
    compiled code), not in an index it would have to specialise on."""
    return layer(h, attention_mask=mask, position_embeddings=pe, position_ids=pos, past_key_values=None,
                 use_cache=False, basal_layer_kv=kv)


def causal_sdpa(model):
    """Attention through torch SDPA under a name transformers has no mask builder for: a forward without a mask runs
    with SDPA's is_causal (the flash kernel), a prepared 4D mask is used as given. Under torch.compile transformers
    would otherwise materialise the causal mask of every plain forward (it never skips it while tracing), which forces
    the slower masked kernel: 1.6x the time of a plain 8k-token forward on an H100."""
    from transformers import AttentionInterface
    AttentionInterface.register("basal_sdpa", basal_attention)
    model.config._attn_implementation = "basal_sdpa"
    return model


class _Rows(tuple):
    """A packed unit (GraphBackend._pack) that carries whether its prompt is read two-way (attribute two_way), or, of a
    prefix-bidirectional model, how many of its first tokens (the state prefix) are read both ways (bidir; 0: none)."""
    two_way = False
    bidir = 0

    @property
    def twl(self):
        """The last token the unit's root (or single prompt) reads both ways in the global layers, -1: none."""
        return len(self[0]) - 1 if self.two_way else self.bidir - 1


def two_way_rows(toks, limits):
    """Which prompts of one request (token ids) are read two-way: at most max_prompt tokens each, when the request's
    record (its shared prefix once, then every prompt's own tokens) has at most max_record (as gemma4.Gemma4Forward)."""
    P = len(os.path.commonprefix(toks))
    record = P + sum(len(t) - P for t in toks)
    return [record <= limits["max_record"] and len(t) <= limits["max_prompt"] for t in toks]


def graph_prefix_refused(model_dir, prefix=False, batches="default", readout_layer="off", template="off",
                         global_attn="flex"):
    """Why the CUDA graph engine cannot serve a prefix-bidirectional model (basal.json "prefix_bidir") with these
    settings, or None: Gemma 4 models only (the others have no bidirectional forward here), and none of the options
    whose prefixes are not the whole state prefix."""
    from .gemma4_graph import is_gemma4_dir
    if not is_gemma4_dir(model_dir):
        return "prefix-bidirectional reading (basal.json \"prefix_bidir\") runs for Gemma 4 models only"
    opts = [name for name, on in (("--prefix-cache on", prefix), ("--batches compact", batches == "compact"),
                                  ("--readout-layer on", readout_layer == "on"), ("--template-prefix on", template == "on"),
                                  ("--global-attn triton", global_attn == "triton")) if on]
    if opts:
        return (f"{', '.join(opts)}: not with a prefix-bidirectional model (its state prefix is read both ways as a "
                "whole: a template prefix cannot be cached alone, and its prompts are not packed back to back)")
    return None


def is_llama_dir(model_dir):
    """True for a Llama decoder by its config.json (model_type "llama", no sliding window): the models LlamaGraph
    serves (llama_graph.is_llama checks the loaded modules)."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and cfg.get("model_type") == "llama" and not cfg.get("sliding_window")


LLAMA_GRAPH_HEADS = (16, 32, 64, 128)  # head sizes of LlamaGraph's Triton attention (tl.arange takes powers of two)


def llama_graph_head_refused(model_dir, looped=False):
    """Why LlamaGraph (--llama-graph on) or the looped Llama graph (looped) cannot run a Llama model's attention, from
    its config.json, or None: the Triton kernels take head sizes LLAMA_GRAPH_HEADS only (96 or 80 failed to compile at
    the first forward)."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        d = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, AttributeError):
        return None  # (unknown: the model load reports what is wrong)
    if d in LLAMA_GRAPH_HEADS:
        return None
    sizes = ", ".join(map(str, LLAMA_GRAPH_HEADS))
    if looped:
        return (f"a looped Llama model with head size {d}: the CUDA graph engine's Triton attention takes {sizes}; "
                "serve it with --mode eager")
    return f"--llama-graph on: head size {d}: its Triton attention takes {sizes}; serve it with --llama-graph off"


def _longrope(model_dir):
    """(original_max_position_embeddings, max_position_embeddings) of a model with longrope rotary embeddings ("su" in
    older configs), from its config.json (either may be None when it gives none), else None."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # (unknown: the model load reports what is wrong)
    for c in (cfg, cfg.get("text_config") if isinstance(cfg, dict) else None):
        if not isinstance(c, dict):
            continue
        ropes = [c.get("rope_scaling"), c.get("rope_parameters")]
        ropes += [v for r in ropes if isinstance(r, dict) for v in r.values() if isinstance(v, dict)]  # (per layer type)
        for r in ropes:
            if isinstance(r, dict) and (r.get("rope_type") or r.get("type")) in ("longrope", "su"):
                return (r.get("original_max_position_embeddings", c.get("original_max_position_embeddings")),
                        c.get("max_position_embeddings"))
    return None


def longrope_limit(model_dir):
    """original_max_position_embeddings of a model whose rotary frequencies depend on the sequence's length, from its
    config.json, else None. longrope uses its short factors up to that limit and its long ones past it, chosen in each
    transformers call by the call's last position. A model whose original limit is max_position_embeddings or more
    never switches within its context (basal-serve's longest prompt), and dynamic NTK keeps its base for every
    position below max_position_embeddings: None for both."""
    lr = _longrope(model_dir)
    if lr is None:
        return None
    orig, n = lr
    return orig if isinstance(orig, int) and not (isinstance(n, int) and orig >= n) else None


# Why an engine cannot read longrope exactly (rope_length_refused): it would read a prompt with the factors of another
# length. The eager engine's transformers forward reads one prompt per call (EagerBackend._run): its entry is for its
# own looped and Gemma 4 forwards only.
ROPE_LENGTH_ENGINES = {
    "graph": "the CUDA graph engine reads every prompt with one set of factors (one rotary table in its Llama forwards, "
             "chosen by a padded batch's length in the transformers forward)",
    "exit": "the early-exit engine reads every prompt with the factors of its padded batch's length",
    "mps": "--mode mps reads prompts packed into padded rows with the factors of the rows' length",
    "mlx": "mlx-lm reads every prompt with the long factors",
    "gguf": "llama.cpp chooses the factors by its context size, not by the prompt's length",
    "eager": "the engine's own looped and Gemma 4 forwards read a batch of prompts with the factors of its longest",
}


def rope_length_refused(model_dir, kind="graph"):
    """Why engine `kind` cannot serve a model with longrope rotary embeddings (longrope_limit), from its config.json,
    or None. LlamaGraph, the lean layer and the looped Llama graph build one table at start-up (the short factors);
    every engine that runs the transformers forward over padded or packed rows (the graph engine's, exit, mps, Qwen3.5's
    graph engine) chooses them by the rows' length. The eager engine reads a plain model exactly: one prompt per call,
    a long prompt's parts with the factors of its whole length (EagerBackend._rope_pinned). Engines of other programs
    (vLLM, SGLang, Ollama, llama-server) are not checked here."""
    if kind not in ROPE_LENGTH_ENGINES:
        return None
    orig = longrope_limit(model_dir)
    if kind == "mlx" and _longrope(model_dir):  # (mlx-lm's long factors also where transformers never switches)
        orig = _longrope(model_dir)[0]
    elif orig is None:
        return None
    from .gemma4_graph import is_gemma4_dir
    from .varloop import is_varloop_dir
    own = is_varloop_dir(model_dir) or is_gemma4_dir(model_dir)
    if kind == "eager" and not own:
        return None
    instead = ("no basal engine reads a looped or Gemma 4 model with longrope exactly in this version" if own
               else "serve it with --mode eager")
    return (f"longrope rotary embeddings (short factors up to {orig} positions, long ones past them): "
            f"{ROPE_LENGTH_ENGINES[kind]}, so a prompt can be read with the frequencies of another length; {instead}")


def fix_dynamic_rope(model):
    """Dynamic NTK RoPE keeps its base for every position below max_position_embeddings and recomputes its
    frequencies, keeping them for later calls, when a call's last position passes it. The engines that pad or pack
    rows, or capture graphs, past the context with positions no prompt has (graph, exit, mps, Qwen3.5's) changed the
    frequencies of every row of such a call and of the calls after it. A prompt is never longer than the context
    (basal-serve's longest), so these engines keep the starting frequencies, which one transformers forward of any
    prompt alone reads. -> the number of rotary modules fixed (0 for every other RoPE type)."""
    n = 0
    for m in model.modules():
        rt = getattr(m, "rope_type", None)
        if isinstance(rt, str) and "dynamic" in rt and hasattr(m, "original_inv_freq"):
            m.register_buffer("inv_freq", m.original_inv_freq.clone(), persistent=False)
            m.rope_type = "default"  # (transformers' per-call update then leaves inv_freq as it is)
            n += 1
    return n


def graph_two_way_refused(model_dir, state_cache_gb=0, prefix=False, batches="default", lean=False, tree="dense",
                          readout_layer="off", template="off", global_attn="flex", llama_graph="off"):
    """Why the CUDA graph engine cannot serve a two-way model (basal.json "two_way") with these settings, or None:
    Gemma 4 models, and Llama models in the pure-Triton LlamaGraph forward (--llama-graph on, 3.0.1; the others have
    no two-way forward here), and none of the options that share or cache a state prefix or pack prompts back to
    back."""
    from .gemma4_graph import is_gemma4_dir
    from .varloop import is_varloop_dir
    if not is_gemma4_dir(model_dir) and not is_varloop_dir(model_dir):
        if not is_llama_dir(model_dir):
            return "two-way reading (basal.json \"two_way\") runs for Gemma 4 and Llama models only"
        if llama_graph != "on":
            return ("two-way reading (basal.json \"two_way\") of a Llama model runs in the pure-Triton LlamaGraph "
                    "forward only: serve it with --llama-graph on")
    if global_attn == "triton":
        return ("--global-attn triton: not with a two-way model (its global layers read each prompt both ways, with "
                "the math kernel; the triton kernel is causal only)")
    opts = [name for name, on in (("--state-cache-gb", state_cache_gb), ("--prefix-cache on", prefix),
                                  ("--batches compact", batches == "compact"), ("--lean", lean),
                                  ("--tree flex", tree == "flex"), ("--readout-layer on", readout_layer == "on"),
                                  ("--template-prefix on", template == "on")) if on]
    if opts:
        return (f"{', '.join(opts)}: not with a two-way model (each prompt is read whole, nothing shared or cached "
                "before its question)")
    return None


KV_GROUP = 128  # low-bit state cache: tokens per group of a key channel
KV_GROUP_D = 64  # and channels per group of a value token
# kv_quant_layers: layers stacked per call, up to this many bytes of keys (or values); the stack and kv_quant's float32
# temporaries are a few times this per store (16 MB: ~0.1 GB, where 64 MB took ~0.45 GB on a long state)
KV_STACK_BYTES = 16 << 20


FP16_MAX = 65504.0  # the largest finite fp16 value


@torch.no_grad()
def kv_quant(x, bits, keys):
    """One layer's keys or values [heads, tokens, head size] -> (codes, scales, lows, shape, dtype): asymmetric
    integers of `bits` (8 or 4: two per byte), each group with its own fp16 low value and step. Keys per channel
    (groups of KV_GROUP tokens of one channel: a key channel keeps its size across tokens), values per token (groups of
    KV_GROUP_D channels of one token)."""
    H, T, D = x.shape
    levels = 2 ** bits - 1
    xf = x.float()
    if keys:
        pad = -T % KV_GROUP
        if pad:  # the last group padded with its last token (no new extremes)
            xf = torch.cat([xf, xf[:, -1:].expand(H, pad, D)], 1)
        g = xf.view(H, (T + pad) // KV_GROUP, KV_GROUP, D)
        lo, hi = g.amin(2, keepdim=True), g.amax(2, keepdim=True)
    else:
        G = KV_GROUP_D if D % KV_GROUP_D == 0 else D
        g = xf.view(H, T, D // G, G)
        lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    # The low value and the step are fp16: a group beyond its range (|x| > 65504, which bf16 holds) is stored
    # saturated to it (an infinite low value made the whole state NaN); within it the clamps change nothing.
    lo, hi = lo.clamp(-FP16_MAX, FP16_MAX).half(), hi.clamp(-FP16_MAX, FP16_MAX)
    step = ((hi - lo.float()) / levels).half().clamp(min=2 ** -14)  # (fp16 normal range: never 0)
    q = ((g - lo.float()) / step.float()).round().clamp(0, levels).to(torch.uint8).flatten()
    if bits == 4:
        q = q[0::2] | (q[1::2] << 4)
    return q, step, lo, (H, T, D), x.dtype


@torch.no_grad()
def kv_dequant(e, bits, keys):
    """kv_quant's tuple -> the keys or values [heads, tokens, head size] in their dtype."""
    q, step, lo, (H, T, D), dtype = e
    if bits == 4:
        q = torch.stack([q & 15, q >> 4], -1).flatten()
    if keys:
        Tp = T + (-T % KV_GROUP)
        x = (q.view(H, Tp // KV_GROUP, KV_GROUP, D).float() * step.float() + lo.float()).view(H, Tp, D)[:, :T]
    else:
        G = KV_GROUP_D if D % KV_GROUP_D == 0 else D
        x = (q.view(H, T, D // G, G).float() * step.float() + lo.float()).view(H, T, D)
    if dtype.is_floating_point:
        lim = torch.finfo(dtype).max
        x = x.clamp(-lim, lim)
    return x.to(dtype).contiguous() if keys else x.to(dtype)


class GraphOptions(NamedTuple):
    """GraphBackend's options as graph_options resolved them."""
    two_way: dict           # basal.json "two_way" limits, or None
    batches: str
    fp8_checkpoint: bool    # a ModelOpt FP8 checkpoint (its weights are FP8 as stored)
    fp8_scaling: str
    attn: str               # the kernel of the causal forwards (resolve_attention)
    pb: dict = None         # basal.json "prefix_bidir" limits ({"max_prefix"}), or None


GRAPH_FP8_REFUSED = {(3840, 48): ("basal-omni-1.0-max-FP8", "its text path in the CUDA graph engine is not gated yet")}


def graph_fp8_refused(model_dir):
    """Why the CUDA graph engine refuses a basal-omni (Gemma 4) -FP8 checkpoint for text and media alike
    (GRAPH_FP8_REFUSED), from its config.json before any weights load; None for any other model. A refused checkpoint is
    served by --mode vllm, its bf16 model by --mode fast."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or not str(cfg.get("model_type", "")).startswith("gemma4"):
        return None
    text = cfg.get("text_config") or cfg
    shape = (text.get("hidden_size"), text.get("num_hidden_layers"))
    if shape not in GRAPH_FP8_REFUSED:
        return None
    name, why = GRAPH_FP8_REFUSED[shape]
    return (f"{name} (hidden size {shape[0]}, {shape[1]} layers): {why}; serve it with --mode vllm (its card's engine), "
            "or serve the bf16 model with --mode fast")


def graph_options(model_dir, dtype="bfloat16", quant=None, compile=False, attn="auto", lean=False, tree="dense",
                  state_cache_gb=0, prefix=False, batches="default", readout_layer="off", template="off",
                  gemma_attn="auto", fp8_scaling="auto", fp8_bf16_layers=None, nvfp4_amax=None, quant_load="gpu",
                  global_attn="flex", state_cache_dir=None, llama_graph="off", table_offload="off"):
    """Every check of GraphBackend's options that needs no weights, in one pure function (ValueError with the reason;
    only the model's config / basal.json and what this machine runs are read): recurrent models, two-way and
    prefix-bidirectional reading (with --global-attn, --state-cache-dir), the quantisations, --compile-scope layer, --fp8-scaling /
    --fp8-bf16-layers, --quant-load, --attn, --batches compact, --gemma-attn and longrope RoPE. -> GraphOptions, the
    values the engine then applies."""
    from . import gemma4_graph
    from .varloop import is_varloop_dir
    varloop_m = is_varloop_dir(model_dir)
    if llama_graph not in ("on", "off"):
        raise ValueError(f"--llama-graph {llama_graph!r}: on or off")
    what = recurrent_layers(model_dir)
    if what:
        from .gdn_graph import is_gdn
        raise ValueError(recurrent_refused(model_dir, what, is_gdn(model_dir)))
    why = rope_length_refused(model_dir)
    if why:
        raise ValueError(f"{model_dir}: {why}")
    if why := noncausal_refused(model_dir, "fast"):
        raise ValueError(f"{model_dir}: {why}")
    if model_option_isolation(model_dir):
        raise ValueError(f"{model_dir}: isolated options (basal.json \"option_isolation\") run in --mode eager "
                         "(Gemma 4, --eager-forward basal) only")
    pb = model_prefix_bidir(model_dir)  # (a dual model: both keys; its prefix is cacheable as a whole)
    if pb:
        why = graph_prefix_refused(model_dir, prefix, batches, readout_layer, template, global_attn)
        if why:
            raise ValueError(f"{model_dir}: {why}")
        batches = "default" if batches == "auto" else batches
    two_way = model_two_way(model_dir)
    if state_cache_dir and (two_way or pb):
        raise ValueError("--state-cache-dir: models read one way only (not two-way, dual or prefix-bidirectional)")
    if two_way:
        why = graph_two_way_refused(model_dir, 0 if pb else state_cache_gb, prefix, batches, lean, tree, readout_layer,
                                    template, global_attn, llama_graph)
        if why:
            raise ValueError(f"{model_dir}: {why}")
        batches = "default" if batches == "auto" else batches
    if quant == "fp8" and fp8_refused():
        raise ValueError(fp8_refused())
    if quant == "nvfp4" and varloop_m:  # (before the GPU check: no GPU serves it)
        raise ValueError(varloop_nvfp4_refused(model_dir))
    if quant == "nvfp4" and nvfp4_refused():
        raise ValueError(nvfp4_refused())
    if quant in ("int8", "int8_w8a16"):
        from .int8block import int8_refused
        if int8_refused():
            raise ValueError(int8_refused())
    gemma = gemma4_graph.is_gemma4_dir(model_dir)
    if not gemma and (varloop_m or llama_graph == "on" and is_llama_dir(model_dir)):
        why = llama_graph_head_refused(model_dir, looped=varloop_m)
        if why:
            raise ValueError(f"{model_dir}: {why}")
    ckpt = modelopt_fp8(model_dir)
    if ckpt and (why := graph_fp8_refused(model_dir)):
        raise ValueError(why)

    if compile == "layer":  # measured on the bf16 Llama forward only
        what = "FP8 / NVFP4 weights" if quant or ckpt else "Gemma 4" if gemma else "--lean" if lean else None
        if what:
            raise ValueError(f"--compile-scope layer: the bf16 Llama forward only, not {what}")
    fp8_scaling = fp8_scaling_of(fp8_scaling, quant, gemma, ckpt)
    if fp8_scaling == "block" and (quant != "fp8" or (not gemma and llama_graph != "on" and not varloop_m)):
        raise ValueError("--fp8-scaling block: --mode fp8 with basal-omni (Gemma 4), a looped model or a Llama model "
                         "with --llama-graph on only; leave --fp8-scaling at auto for this one")
    if fp8_bf16_layers is not None and fp8_bf16_layers < 0:
        raise ValueError(f"--fp8-bf16-layers {fp8_bf16_layers}: give 0 or more layers")
    use_table_offload = resolve_table_offload(table_offload, model_dir)
    if gemma and not varloop_m and (fp8_scaling == "block" or quant in ("nvfp4", "int8", "int8_w8a16")):
        why = omni_quant_refused(model_dir, quant, nvfp4_amax, table_offload=use_table_offload)
        if why:
            raise ValueError(why)
    if quant in ("int8", "int8_w8a16") and not gemma and llama_graph != "on" and not varloop_m:
        raise ValueError("--mode int8 (block-scaled int8 weights and activations) is for basal-omni (Gemma 4), looped "
                         "models and Llama models with --llama-graph on; serve this one with --mode fast (bf16)")
    why = quant_load_refused(quant_load, quant, fp8_scaling, nvfp4_amax, gemma or varloop_m, ckpt, llama_graph,
                             looped_gemma=gemma and varloop_m)
    if why:
        raise ValueError(why)
    # the kernel of the causal forwards (--attn; auto keeps FlashAttention 2 for FP8 GEMMs; Gemma 4 picks its own)
    impl = resolve_attention(attn, fp8=ckpt or quant == "fp8" and fp8_scaling != "block")
    if batches == "compact" and varloop_m and gemma:  # (LlamaGraph, looped too, packs every row flat: flat_plan)
        raise ValueError("--batches compact: a looped Gemma 4 model (varloop.json) runs its prompts in rows padded to "
                         "graph lengths in this version; serve it with --batches auto or default")
    if batches == "compact" and impl != "fa3" and llama_graph != "on":
        flex = gemma_attn == "flex" or gemma_attn == "auto" and compile and gemma_fast_kernels() == "flex"
        why = (None if flex else GEMMA_COMPACT) if gemma else torch_varlen_available(getattr(torch, dtype))
        if why:
            raise ValueError(compact_refused(why))
    if gemma_attn in ("flex", "fa3") and attention_available("flex") and gemma:
        raise ValueError(f"--gemma-attn {gemma_attn}: {attention_available('flex')}")  # fa3: flex in global layers
    return GraphOptions(two_way, batches, ckpt, fp8_scaling, impl, pb)


def kv_quant_layers(kv, bits):
    """kv_quant of every layer's keys and values ([(K, V)] per layer), the layers of one shape and dtype stacked into
    one call per KV_STACK_BYTES (kv_quant's float32 temporaries are a few times the stacked bytes: a long state's
    store stays within the memory the per-layer calls needed, give or take one chunk): kv_quant's groups never span
    heads, so each layer's codes, steps and lows are those of the layer alone (and 4-bit pairs never span layers: head
    sizes are even), in a few dozen kernel launches instead of 16-18 per tensor and layer (basal-2.0-4.5B: 1,920 per
    store) -> (number of layers, [(layer indices, keys' kv_quant, values' kv_quant)])."""
    groups = {}
    for i, (k, v) in enumerate(kv):
        groups.setdefault((tuple(k.shape), k.dtype, tuple(v.shape), v.dtype), []).append(i)
    out = []
    for (ks, _, vs, _), idx in groups.items():
        per = max(t.numel() * t.element_size() for t in kv[idx[0]])  # bytes of one layer's keys or values
        step = max(1, KV_STACK_BYTES // max(per, 1))
        for c in range(0, len(idx), step):
            part = idx[c: c + step]
            if len(part) == 1:  # a layer larger than the stack bytes goes alone, without torch.stack's copy
                K, V = kv[part[0]]
            else:
                K = torch.stack([kv[i][0] for i in part]).view(len(part) * ks[0], *ks[1:])
                V = torch.stack([kv[i][1] for i in part]).view(len(part) * vs[0], *vs[1:])
            out.append((part, kv_quant(K, bits, True), kv_quant(V, bits, False)))
    return len(kv), out


def kv_dequant_layers(e, bits):
    """kv_quant_layers' entry -> [(K, V)] per layer in their dtype (views of one dequantised tensor per group)."""
    n, groups = e
    out = [None] * n
    for idx, kq, vq in groups:
        K, V = kv_dequant(kq, bits, True), kv_dequant(vq, bits, False)
        K, V = K.view(len(idx), -1, *K.shape[1:]), V.view(len(idx), -1, *V.shape[1:])
        for j, i in enumerate(idx):
            out[i] = (K[j], V[j])
    return out


class StateCache:
    """Keys and values of request states (the root of a unit cut at the state boundary: template and state), keyed by a
    hash of their token ids, kept on the GPU within a byte budget with least-recently-used eviction. A request whose
    state is cached runs only its questions and options (pass 2 over the cached keys and values). An entry stored with
    its token ids is also found by a state that only begins with it (a growing agent trace or chat history, or an edited
    one): longest() finds the cached state sharing the longest prefix, through chained hashes of 256-token blocks.

    bits (--state-cache-bits 16 or 8): 16 keeps the keys and values as computed; 8 stores them as integers with a scale
    per group (kv_quant: keys per channel, values per token), 2x more states per GB, given back in their dtype. 4 (~3.5x)
    is kept for library callers only: basal-serve does not offer it, since 4-bit states failed its accuracy check.

    disk (--state-cache-dir, basal/state_disk.py): a DiskTier that keeps every state stored with its token ids as a file
    (the keys / values as computed, before any quantisation), read back on a memory miss (get, longest), also by a
    later server; an entry evicted here stays on disk. A state read from disk is stored here as one computed now
    would be, so it is used exactly as a memory hit."""

    BLOCK = 256  # tokens per block of the prefix index

    def __init__(self, budget_bytes, salt=b"", bits=16, disk=None):
        from collections import OrderedDict
        if bits not in (16, 8, 4):
            raise ValueError(f"StateCache bits={bits}: 16, 8 or 4 (basal-serve's --state-cache-bits takes 16 or 8)")
        self.bits = bits
        self.budget, self.used, self.salt = int(budget_bytes), 0, salt
        self.entries, self.lock = OrderedDict(), threading.Lock()
        self.index = {}  # chained block hash -> one key, or insertion-ordered keys sharing this prefix
        self.hits = self.misses = self.evictions = self.prefix_hits = 0
        self.disk, self.closed = disk, False

    def _blocks(self, tokens):
        """Chained hashes of the full BLOCK-token blocks of tokens: the i-th covers tokens[: BLOCK * (i + 1)]."""
        import hashlib
        a, h, out = np.asarray(tokens, dtype=np.int64), b"", []
        for i in range(len(a) // self.BLOCK):
            h = hashlib.blake2b(h + a[i * self.BLOCK: (i + 1) * self.BLOCK].tobytes(), digest_size=16,
                                key=self.salt).digest()
            out.append(h)
        return out

    @staticmethod
    def _is_cuda_tensor(x):
        return isinstance(x, torch.Tensor) and x.is_cuda

    @classmethod
    def _cuda_tensors(cls, obj):
        if cls._is_cuda_tensor(obj):
            yield obj
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                yield from cls._cuda_tensors(item)

    @classmethod
    def _record_event(cls, kv):
        """Record a CUDA event on the producer's current stream when kv holds CUDA tensors, else None."""
        for t in cls._cuda_tensors(kv):
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(t.device))
            return ev
        return None

    @classmethod
    def _sync_and_record_stream(cls, kv, ev):
        """Wait for the producer's CUDA event on the consumer's current stream and mark every CUDA tensor
        as used on that stream so eviction cannot reuse its storage while the consumer is still reading it."""
        cur = None
        for t in cls._cuda_tensors(kv):
            if cur is None:
                cur = torch.cuda.current_stream(t.device)
                if ev is not None:
                    cur.wait_event(ev)
            t.record_stream(cur)

    DISK_TRIES = 4  # files longest() reads from the disk tier at most, the next shorter one after an unusable one

    def longest(self, tokens, usable=None, use=None, accept=None):
        """The longest cached prefix -> (key, KV, matched length, state length), or None.
        usable(KV, matched length, state length) may reject a match whose KV cannot continue it. use(key): whether the
        caller will continue the found entry (a prefix hit is counted only then; default: yes). accept(key): optional
        key filter applied during candidate scanning so incompatible entries never shadow shorter compatible prefixes.
        With the disk tier, a file that matches more than every entry in memory is read and stored here first (then
        used as an entry); one usable rejects leaves the next shorter file to try (Gemma 4: a long state's sliding
        layers too short for the match, beside a shorter state that can continue it), DISK_TRIES files at most."""
        t = np.asarray(tokens, dtype=np.int64)
        blocks = self._blocks(t)
        with self.lock:
            best = self._scan(t, blocks, usable, accept)
            disk = None if self.closed else self.disk
        read = False  # best is a state read from disk that the memory budget cannot hold (as computed)
        skip = set()  # files found unusable (or unreadable): the next best file is tried, a few at most
        while disk is not None and len(skip) < self.DISK_TRIES:
            d = disk.best(t, blocks, skip)  # (key, matched length) of the best file, or None
            if d is None or not (best is None or d[1] > best[2]):
                break
            skip.add(d[0])
            if accept is not None and not accept(d[0]):
                continue
            if self._in_memory(d[0]):  # (_scan weighed it already)
                continue
            got = self._promote(d[0], disk)
            if got is None:
                continue
            with disk.lock:
                disk.prefix_loads += 1
            raw_kv, own, promoted = got
            if promoted is not None:  # (stored: used as a memory entry, at 8 / 4 bits as quantised there)
                kv, ev = promoted
            else:
                kv, ev = raw_kv, None
            if usable is None or usable(kv if promoted is None else self._shapes(kv), d[1], len(own)):
                best, read = (d[0], kv, d[1], len(own), ev), promoted is None
                break
        if best is None:
            return None
        with self.lock:
            if best[0] in self.entries:
                self.entries.move_to_end(best[0])
            self.prefix_hits += use is None or bool(use(best[0]))
        self._sync_and_record_stream(best[1], best[4])
        out_kv = best[1] if read else self._unpack(best[1])
        return (best[0], out_kv, best[2], best[3])

    def prefix_hit(self):
        """Counts a prefix hit for an entry longest(..., use=) found and the caller continued after all."""
        with self.lock:
            self.prefix_hits += 1

    def _scan(self, t, blocks, usable, accept=None):
        """longest()'s search of the entries in memory (lock held) -> (key, stored KV, matched, state length, ev) or None."""
        rejected = set() if usable is not None else ()
        best = None
        for i in range(len(blocks) - 1, -1, -1):
            keys = self.index.get(blocks[i])
            if keys is None:
                continue
            start = (i + 1) * self.BLOCK
            # Deeper matching candidates have already been rejected, so only the next block can match.
            stop, limit = min(len(t), start + self.BLOCK), min(len(t), start + self.BLOCK - 1)
            matched = start - 1
            # shortcut: scan this bucket only; consider a trie if large buckets dominate measured lookup time.
            for key in keys if isinstance(keys, dict) else (keys,):
                if key in rejected or (accept is not None and not accept(key)):
                    continue
                kv, _, own, _, ev = self.entries[key]
                n = min(len(own), stop)
                if n <= matched or (matched >= start and own[matched] != t[matched]):
                    continue
                diff = np.nonzero(own[start:n] != t[start:n])[0]
                m = start + int(diff[0]) if len(diff) else n
                if m > matched:
                    # the check reads the stored shapes only: an 8 / 4-bit entry is dequantised once, for the
                    # winner, after the lock (2.5.3 dequantised every improving candidate under it)
                    if usable is not None and not usable(self._shapes(kv), m, len(own)):
                        rejected.add(key)
                        continue
                    best, matched = (key, kv, m, len(own), ev), m
                    if m == limit:
                        break
            if best is not None:
                return best
        return None

    def _shapes(self, kv):
        """A stored entry as usable() reads it: its tensors (16 bits), or stand-ins with each layer's shapes only (8 / 4
        bits: kv_quant keeps the shape of a stack, layers of one stack alike)."""
        if self.bits == 16:
            return kv
        from types import SimpleNamespace
        n, stacks = kv
        out = [None] * n
        for idx, kq, vq in stacks:
            k, v = (SimpleNamespace(shape=(s[0] // len(idx), *s[1:])) for s in (kq[3], vq[3]))
            for i in idx:
                out[i] = (k, v)
        return out

    def _drop(self, key):
        """Removes an entry and its blocks from the index (lock held)."""
        _, size, _, blocks, _ = self.entries.pop(key)
        self.used -= size
        for h in blocks:
            keys = self.index[h]
            if isinstance(keys, dict):
                del keys[key]
                if len(keys) == 1:
                    self.index[h] = next(iter(keys))
            else:
                del self.index[h]

    def key(self, tokens):
        import hashlib
        return hashlib.blake2b(np.asarray(tokens, dtype=np.int64).tobytes(), digest_size=16, key=self.salt).digest()

    def _in_memory(self, key):
        with self.lock:
            return key in self.entries

    def _promote(self, key, disk=None):
        """A state read from disk, stored in memory (not written back) -> (raw KV, token ids, promoted), or None.
        `promoted` is (stored KV, ev) captured under the insertion lock when admitted (or already in memory), or None
        when the encoded entry exceeded self.budget."""
        if disk is None:
            with self.lock:
                disk = None if self.closed else self.disk
        if disk is None:
            return None
        found = disk.load(key)
        if found is None:
            return None
        promoted = self._store(key, found[0], tokens=found[1], persist=False)
        return found[0], found[1], promoted

    def get(self, key):
        with self.lock:
            e = self.entries.get(key)
            if e is not None:
                self.entries.move_to_end(key)
                self.hits += 1
                stored, ev = e[0], e[4]
                hit = True
                disk = None
            else:
                hit = False
                disk = None if self.closed else self.disk
                if disk is None:
                    self.misses += 1
                    return None
        if hit:
            self._sync_and_record_stream(stored, ev)
            return self._unpack(stored)
        found = self._promote(key, disk)  # (the file is read outside the lock)
        if found is None:
            with self.lock:
                self.misses += 1
            return None
        raw_kv, _, promoted = found
        with self.lock:
            self.hits += 1
            if key in self.entries:
                self.entries.move_to_end(key)
        if promoted is None:
            return raw_kv  # (None: larger than the memory budget)
        stored, ev = promoted
        self._sync_and_record_stream(stored, ev)
        return self._unpack(stored)

    def has(self, key):
        """Whether a state is cached, in memory or on disk (no recency update, not counted as a hit or a miss)."""
        with self.lock:
            if self.closed:
                return False
            if key in self.entries:
                return True
            disk = self.disk
        return disk is not None and disk.has(key)

    def _store(self, key, kv, tokens=None, replaces=None, persist=True):
        """Internal implementation of put(): returns (stored KV, ev) captured under the insertion lock when admitted
        (or already in memory), or None when the encoded entry exceeds self.budget."""
        own = None
        if tokens is not None:
            own = np.array(tokens, dtype=np.int64, copy=True)
            own.flags.writeable = False
        if persist and own is not None:
            with self.lock:
                disk = None if self.closed else self.disk
            if disk is not None:
                try:  # (a dropped write keeps the file it would replace: a shorter state, still a correct one)
                    disk.save(key, kv, own, replaces)
                except Exception as e:  # (the disk never fails a request: the state is kept in memory as without it)
                    disk.warn("queued for writing", e)
        if self.bits != 16:
            kv = kv_quant_layers(kv, self.bits)
            size = sum(t.numel() * t.element_size() for _, kq, vq in kv[1] for x in (kq, vq) for t in x[:3])
        else:
            size = sum(k.nbytes + v.nbytes for k, v in kv)  # torch tensors and MLX arrays alike
        if size > self.budget:  # (counted as evicted for the budget: otherwise nothing showed the state was not kept)
            with self.lock:
                self.evictions += 1
            return None
        ev = self._record_event(kv)
        with self.lock:
            if replaces in self.entries:
                self._drop(replaces)
            existing = self.entries.get(key)
            if existing is not None:
                return existing[0], existing[4]
            blocks = () if own is None else self._blocks(own)
            self.entries[key] = (kv, size, own, blocks, ev)
            self.used += size
            for h in blocks:
                keys = self.index.get(h)
                if keys is None:
                    self.index[h] = key
                elif isinstance(keys, dict):
                    keys[key] = None
                else:
                    self.index[h] = {keys: None, key: None}
            while self.used > self.budget:
                self._drop(next(iter(self.entries)))
                self.evictions += 1
            return kv, ev

    def put(self, key, kv, tokens=None, replaces=None, persist=True):
        """Stores a state's keys / values; with its token ids (tokens) it is also found by states that begin with it.
        replaces: the key of an entry this one extends to its end (an agent loop keeps one entry, not one per step).
        persist: also to the disk tier, as computed (a state read from there is not written back)."""
        self._store(key, kv, tokens=tokens, replaces=replaces, persist=persist)

    def _unpack(self, kv):
        """A stored entry's keys / values in their dtype (dequantised for 8 / 4 bits)."""
        if self.bits == 16:
            return kv
        return kv_dequant_layers(kv, self.bits)

    def stats(self, blocking=True):
        """A CPU-only snapshot; nonblocking readers get None while the cache is busy."""
        if not self.lock.acquire(blocking=blocking):
            return None
        try:
            out = dict(entries=len(self.entries), used_bytes=self.used, budget_bytes=self.budget, hits=self.hits,
                       misses=self.misses, evictions=self.evictions, prefix_hits=self.prefix_hits)
            disk = self.disk
        finally:
            self.lock.release()
        if disk is not None:
            out.update(disk.stats(blocking) or {})  # (nonblocking: the tier's last snapshot while it is busy)
        return out

    def close(self):
        """Writes the disk tier's queued states and stops its writer."""
        import atexit
        with self.lock:
            self.closed = True  # (a tier taken later, GraphBackend._attach_disk, is closed there)
            disk = self.disk
            atexit.unregister(self.close)
        if disk is not None:
            disk.close()


def compiled_calls_beside_compiles():
    """A graph engine runs compiled functions from several threads (its two engine calls in flight, its lanes) while
    one of them may compile (a cached state continued at a new length, a shape no graph has). torch 2.11's FX tracing
    flag, which AOTAutograd sets while it traces a new graph, is one for the whole process, and while it was set Dynamo
    refused every other thread's compiled calls ("Detected that you are using FX to symbolically trace a
    dynamo-optimized function"): the rare HTTP 500 under --mode fast with --state-cache-gb, about 1 in 8,000 requests
    (2.5). Dynamo's force_compile_during_fx_trace runs those calls' compiled code instead, as when nothing compiles;
    basal traces no compiled function with torch.fx itself (CPU, torch 2.11: of a compiled function's calls beside a
    compile loop 6,416 of 66,668 failed, 0 of 70,464 with it, the results bit-identical). It also skips AOTAutograd's
    check of custom operators' aliasing at a compiled function's first call (a warning outside torch's CI). No lock,
    so nothing waits: --state-cache-lock on's cost (8.19 instead of 8.88 requests/s, 2.5) is not paid. For the whole
    process, as Dynamo's cache_size_limit (compile_set)."""
    compile_set("dynamo", force_compile_during_fx_trace=True)


COMPILE_SETTINGS = {}  # basal's settings of torch's compiler, {(module, name): value} (compile_set), applied again in
# every thread that runs the engine (compile_apply)


def _compile_config(module):
    if module == "dynamo":
        import torch._dynamo
        return torch._dynamo.config
    import torch._inductor.config
    return torch._inductor.config


def compile_set(module, **kw):
    """Settings of Dynamo ("dynamo") or Inductor ("inductor") meant for the whole process (cache_size_limit,
    force_compile_during_fx_trace, Qwen3.5's emulate_precision_casts): set in the calling thread and kept in
    COMPILE_SETTINGS for compile_apply. torch 2.11 keeps them process-wide; from torch 2.13 a setting holds in the
    thread that made it (a ContextVar), so the ones made at start-up, in the main thread, did not reach the engine
    calls the server runs in its worker threads: there the recompile limit was the default 8, and basal-omni's
    compiled flex_attention, 22 entries after warm-up, ran FlexAttention's unfused reference for every shape class it
    met under load from then on (--state-cache-gb, RTX PRO 6000 Blackwell)."""
    cfg = _compile_config(module)
    for k, v in kw.items():
        setattr(cfg, k, v)
        COMPILE_SETTINGS[(module, k)] = v


def compile_apply():
    """COMPILE_SETTINGS in the calling thread, where they differ (each engine call: GraphBackend.run_shared and
    run_long, the fast-exit engine's run_shared). Nothing to do with torch 2.11, or in a thread that has them."""
    for (module, k), v in COMPILE_SETTINGS.items():
        cfg = _compile_config(module)
        if getattr(cfg, k) != v:
            setattr(cfg, k, v)


class GraphBackend(EagerBackend):
    """Fast path. Inputs are padded on the RIGHT into a small set of static shapes, one CUDA graph per shape, all graphs
    in one memory pool, captured at start-up (lazy capture under load would stall the server). Every group of prompts
    (all option orders of a question, or every branch of a request: SOAM) becomes the compressed prefix trie of its
    prompts ("unit"), and the units of all groups of a call -- of all concurrent requests -- are batched together,
    sorted by length, into forwards of at most TOKEN_BUDGET padded tokens:

    - a unit that is a single prompt runs in a plain graph: causal attention without a mask (the flash kernel);
      padding after the last real token cannot influence it, so the hidden state is read at the last real position.
      Longer than the largest graph: the same forward without a graph.
    - a unit with several branches runs in two passes. Pass 1 is the same plain graph over the unit's root (the state
      and whatever all its prompts share), which also writes every layer's keys and values into a shared buffer.
      Pass 2 runs every other block of the trie as one row per unit over those keys and values: positions continue
      from the root, and a block mask lets each branch see the root, its ancestors and itself only. Exactly equivalent
      to separate forwards, the state (usually most of the tokens) is computed once, and the long part runs with the
      flash kernel; pass 2 is short and replays a graph of the normal forward (up to 8 rows x 64 / 128 / 256 branch
      tokens over roots up to the largest of LENS), or runs as a normal forward for other shapes. Llama on CUDA, where
      such a forward's rows hold CASCADE_TOKENS or more tokens (compress, many questions) and torch's varlen attention
      runs (sm80+, bf16 / fp16, seqused_k; _cascade_why): a cascade instead of the block mask, the roots' keys and
      values and each block's ancestors in two varlen calls merged by log-sum-exp (_cascade_varlen).

    All forwards of a call are launched back to back; host buffers are pinned and copied asynchronously, and each
    forward's readout is copied back behind it, so a group is reported as soon as its forwards are done while later
    ones still run (run_shared's `done` callback; the server answers the request then)."""

    LENS = [128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
            2304, 2560, 2816, 3072]
    PLAIN_LENS = LENS + [3584, 4096, 5120, 6144, 8192]
    BATCHES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]  # rows per graph
    TOKEN_BUDGET = 12288  # max rows x bucket length per forward
    SUFFIX = 32                   # pass-2 rows without a graph are padded to a multiple of this
    BRANCH_TOKENS = 8192          # most tokens below the root of one packed row (more: split into parts)
    # the parts of a split group whose root is beyond the largest graph read it once (_split_roots): the first part's
    # pass-1 keys / values, kept for the others up to this many bytes per call (more: each computes its own, as before)
    SHARE_SPLIT_ROOTS = True
    SPLIT_ROOT_BYTES = 2 << 30    # 2 GiB
    # Llama on CUDA: a pass 2 without a graph whose longest row has at least this many tokens runs as a cascade
    # (_cascades). Below it the dense masked call is faster: with the cascade 5-10 questions over 1.5k tokens took
    # 0.83-0.98x, 40 questions 1.07-1.11x, compress requests 1.15-1.39x (basal-2.0-mini / 4.5B, RTX 4090 and A100,
    # 22 Oct)
    CASCADE_TOKENS = 1024
    SUFFIX_LENS = [64, 128, 256]  # pass-2 branch lengths with graphs, for roots up to the largest of LENS
    TREE_ROWS = [1, 2, 4, 8]      # pass-2 graph rows: branched units per forward with such roots
    # --batches fine: more row counts for the plain graphs (less padding of short batches, more graphs at start-up)
    FINE_BATCHES = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32]
    # --prefix-cache: the template prefix of a short request (chat template, system prompt and the user header up to the
    # state) comes from the state cache, and the rest of the request runs as pass 2 over it. Its pass-2 graphs: roots up
    # to PREFIX_ROOT tokens, rows below the root up to PREFIX_SFX[-1], up to PREFIX_ROWS[-1] units per forward.
    PREFIX_ROWS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    PREFIX_SFX = [64, 96, 128, 160, 192, 256]
    PREFIX_ROOT = 256
    PREFIX_GB = 0.25              # state-cache budget when only the template prefixes are kept
    # --batches compact (FlashAttention 3): single prompts packed back to back into one row with varlen attention, no
    # padding of rows to LENS and of row counts to BATCHES; one graph per total token count of COMPACT_LENS (fine
    # steps: a prompt alone pads to the next multiple of 16 below 512 tokens), up to COMPACT_SEQS prompts per forward
    COMPACT_LENS = (list(range(16, 512, 16)) + list(range(512, 1024, 32)) + list(range(1024, 2048, 64))
                    + list(range(2048, 4096, 128)) + list(range(4096, 8192, 256)) + list(range(8192, 12289, 512)))
    COMPACT_SEQS = 32
    compact = False
    compact_kernel = None  # with compact rows: "fa3", "torch varlen" (_varlen_attention's impl) or "flex" (Gemma 4);
    # the start-up line
    readout_layer = False  # --readout-layer on (with compact rows): the last layer's o_proj / MLP at the readouts only
    template = ()          # --template-prefix on (with compact rows): template prefixes computed at start-up
    prefix = False
    lean, flex = None, False      # the lean layer (basal/lean.py) and its FlexAttention pass 2, when enabled
    state_cache = None            # StateCache: keys / values of request states, reused across requests
    gemma = None                  # basal/gemma4_graph.py: the forward of a Gemma 4 model (basal-omni)
    llama = None                  # basal/llama_graph.py: pure-Triton Llama / Bielik 3.0 forward (--llama-graph on)
    varloop_graph = None          # basal/varloop_graph.py: VarLoop looped transformer GPU graph engine (3.0.3)
    _calls = threading.RLock()    # _one_call's lock; each backend makes its own (a default for stubs)
    llama_flat = False            # Single-Pass Flat SOAM via LlamaGraph.forward_flat
    LLAMA_FLAT_READS = [8, 32, 128]
    _staging = None               # persistent pinned host staging ring (llama_kernels.HostStaging)
    shared = True                 # prompts sharing a prefix packed together (the prefix trie, SOAM)
    pb = None                     # basal.json "prefix_bidir": {"max_prefix"} of a prefix-bidirectional model
    two_way = None                # basal.json "two_way": {"max_prompt", "max_record"} of a two-way model
    softcap = None                # the model's final logit softcap (Gemma), applied to the fp32 code logits
    logit_scale = None            # Cohere output logit multiplier
    logits_scaling = None         # Granite output logit divisor
    _out = None                   # Llama graphs: the output buffers their captures share (_shared_out)
    _side = None                  # the stream the captures warm up on (one: each new stream pins a cuBLAS workspace)
    _deferred = None              # warm(): graphs waiting for their capture, the largest first (_capture_deferred)
    _warmed = None                # warm(): the shapes per graph family warmed up (_needs_warm_up); the others: _cold
    _cold = None                  # warm(): the keys captured without a warm-up call (_record_cold)
    cold_retries = 0              # warm(): of those, the captures that failed and were warmed up after all
    COLD_CAPTURE = True           # capture shapes past a family's first ones without a warm-up call (_needs_warm_up)
    stream = None                 # a lane's own CUDA stream (lane(); None: every thread's current stream)
    _lane_streams = None          # the CUDA streams the lanes capture and run on, kept apart (_own_stream)
    _is_lane = False              # a copy made by lane() (it keeps its backend's one_forward)
    frozen = False                # a serving lane: a graph missing at run time runs eagerly instead of being captured
    capture_blocker = None        # why the looped Gemma 4 forwards read on the host (no capture: they run eagerly)
    state_cache_off = False       # --state-cache-gb given but not used (state_cache_used): requests are not cut
    state_cache_match = "prefix"   # whole: reuse identical roots only
    state_cache_lock = False      # --state-cache-lock on: cached states continued under _launch (_extend_states)
    _eager_lock = threading.Lock()  # every lane: the first run of such a forward (it may compile: Dynamo / Inductor)
    fuse_merge = False            # the cascade's merge compiled (_merge_fused): with torch.compile on, Llama, Triton

    def __new__(cls, model_dir=None, *args, **kwargs):
        """GraphBackend(model_dir, ...) of a Qwen3.5 model (Gated DeltaNet and attention layers, from its config.json)
        builds GDNGraphBackend (basal/gdn_graph.py, basal 2.4), which carries the recurrent state through both passes;
        the subclasses (fast-exit, mps, gguf) keep their own class."""
        if cls is GraphBackend and model_dir is not None:
            from .gdn_graph import GDNGraphBackend, is_gdn
            if is_gdn(model_dir):
                return super().__new__(GDNGraphBackend)
        return super().__new__(cls)

    def __init__(self, model_dir, dtype="bfloat16", quant=None, compile=False, shared=True, warm=True, attn="auto",
                 merge="auto", lean=False, tree="dense", state_cache_gb=0, prefix=False, batches="default",
                 readout_layer="off", template="off", gemma_attn="auto", fp8_scaling="auto", fp8_bf16_layers=FP8_BF16_LAYERS,
                 nvfp4_amax=None, nvfp4_scope="all", quant_load="gpu", state_cache_bits=16, graph_memory_gb=None,
                 global_attn="flex", adapter=None, state_cache_dir=None, state_cache_disk_gb=20.0,
                 state_cache_match="prefix", llama_graph="off", varloop_passes=None, varloop_exit_tau=None,
                 varloop_contrast_omega=None, varloop_auto="auto", table_offload="off"):
        if compile:
            persist_compile_cache()  # before anything compiles
        # every option checked before anything is loaded (graph_options); then the process-wide settings
        self.table_offload = resolve_table_offload(table_offload, model_dir)
        if self.table_offload and quant in ("fp8", "int8") and quant_load == "gpu":
            quant_load = "cpu"  # stream decoder layers to GPU one at a time so 6-8 GB cards never hold full bf16
        opt = graph_options(model_dir, dtype, quant, compile, attn, lean, tree, state_cache_gb, prefix, batches,
                            readout_layer, template, gemma_attn, fp8_scaling, fp8_bf16_layers, nvfp4_amax, quant_load,
                            global_attn, state_cache_dir, llama_graph, table_offload=self.table_offload)
        # basal.json "two_way" (a model trained with two-way reading): every prompt is a plain row of its own, read
        # two-way in the global layers where it fits the limits (Gemma4Graph._plain_masks), nothing shared or cached
        # basal.json "prefix_bidir" (prefix-bidirectional reading): a request's state prefix (the server's cut) read
        # both ways in the global layers, in pass 1 (the root) or in a plain row of a single prompt; every question
        # causally over its keys in pass 2 (SOAM), and the prefix cacheable as a whole (the state cache). A dual model
        # (both keys): a request with a cut is read this way, one without a cut two-way (_units)
        self.two_way, self.pb, batches = opt.two_way, opt.pb, opt.batches
        torch.backends.cuda.enable_cudnn_sdp(False)  # before capture: a captured graph keeps its attention kernel
        compiled_calls_beside_compiles()  # no compiled call fails while another thread compiles
        from . import gemma4_graph
        # every captured graph keeps its own cuBLAS workspace (32 MB on an H100): basal-omni-1.1-max's ~400 graphs held
        # 37 GB of graph pool and ran out of memory in warm-up; 8 MB workspaces made no difference to its forwards
        # (1.1-max, H100, 20 Oct). basal-2.0 (2.3.1): the same speed, 0.6-0.9 GB less GPU memory, 4.5B's start-up
        # 452 s instead of 554 s, dev v2 top answers as two runs differ (H100, 20 Oct). Read when the first cuBLAS
        # handle is made, so set before any GEMM; a value the user set is kept, and --deterministic has set :4096:8 before
        # (deterministic cuBLAS needs it)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:2")
        self.fp8_checkpoint, fp8_scaling = opt.fp8_checkpoint, opt.fp8_scaling
        self.fp8_scaling, self.fp8_bf16_layers = fp8_scaling, fp8_bf16_layers
        self.graph_memory = graph_memory_bytes(graph_memory_gb)
        self.attn = set_attention(opt.attn)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        self.u1a16_compact = is_u1a16_compact(model_dir)
        if self.u1a16_compact:
            if adapter:
                raise ValueError(f"--adapter {adapter.name}: {model_dir} is a physical W4A16 compact checkpoint; "
                                 "its weights cannot take a merge, serve the bf16 repository")
            if quant not in (None, "fp8"):
                raise ValueError(f"{model_dir} is a physical W4A16 compact checkpoint; serve it with --mode fast or --mode fp8")
            self.model, quant = load_u1a16_compact(model_dir, "cuda", getattr(torch, dtype)), None
            self.adapter_modules = 0
            _tb_env = os.environ.get("BASAL_TOKEN_BUDGET", "").strip()
            if _tb_env:
                self.TOKEN_BUDGET = int(_tb_env)
            else:
                try:
                    _cm = json.loads((Path(model_dir) / "u1a16_gauge_meta.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    _cm = {}
                _gpu = torch.cuda.current_device()  # the GPU the compact weights were loaded on, not GPU 0
                _eff_vram = (
                    torch.cuda.get_device_properties(_gpu).total_memory
                    * (torch.cuda.get_per_process_memory_fraction(_gpu) if hasattr(torch.cuda, "get_per_process_memory_fraction") else 1.0)
                )
                if _eff_vram <= 28 * (1024 ** 3):
                    self.TOKEN_BUDGET = int(_cm.get("token_budget_24g", 4096)) if isinstance(_cm, dict) else 4096
                elif isinstance(_cm, dict) and isinstance(_cm.get("token_budget"), int):
                    self.TOKEN_BUDGET = int(_cm["token_budget"])
        elif self.fp8_checkpoint:
            if adapter:
                raise ValueError(f"--adapter {adapter.name}: {model_dir} is an FP8 checkpoint; its weights cannot take "
                                 "a merge, serve the bf16 repository with --quant fp8")
            if quant not in (None, "fp8"):
                raise ValueError(f"{model_dir} is an FP8 checkpoint; serve it without --quant {quant}")
            self.model, quant = load_modelopt_fp8(model_dir, "cuda", getattr(torch, dtype)), None
            self.adapter_modules = 0  # an adapter was refused above
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype))
            # --adapter: merged on the CPU (as basal-fuse-adapter, so the weights are the same), before the projection
            # merge and the torchao quantisation
            self.adapter_modules = adapter_module.merge_torch(self.model, adapter) if adapter else 0
            if self.table_offload:
                from .gemma4 import offload_tables
                from .varloop import is_varloop_dir as _is_vl
                for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                    if getattr(self.model.model, name, None) is not None:
                        setattr(self.model.model, name, None)
                offload_tables(self.model, torch.device("cuda", torch.cuda.current_device()))
                if quant in ("fp8", "int8", "int8_w8a16") and gemma4_graph.is_gemma4(self.model) and not _is_vl(model_dir):
                    quant_load = "cpu"
            if quant_load == "cpu":  # the bf16 weights stay in host memory until _gemma_init moves them, layer by layer
                self.model = self.model.eval()
            else:
                self.model = self.model.cuda().eval()
        fix_dynamic_rope(self.model)  # (rows padded, and graphs captured, past the context)
        self.quant_load = quant_load
        self.dev = (torch.device("cuda", torch.cuda.current_device()) if quant_load == "cpu"
                    else next(self.model.parameters()).device)
        self.prefill = PREFILL
        _tc = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        self.softcap = getattr(_tc, "final_logit_softcapping", None)
        self.logit_scale, self.logits_scaling = logit_scales_of(self.model.config)
        from .varloop import is_varloop_dir
        if is_varloop_dir(model_dir):
            self._varloop_graph_init(model_dir, merge, quant, compile, fp8_scaling, fp8_bf16_layers,
                                     varloop_passes, varloop_exit_tau, varloop_contrast_omega,
                                     varloop_auto=varloop_auto, adapter=adapter)
        elif gemma4_graph.is_gemma4(self.model):
            self._gemma_init(gemma_attn, quant, compile, merge, fp8_scaling, fp8_bf16_layers, nvfp4_amax, nvfp4_scope,
                             global_attn)
        elif global_attn != "flex":
            raise ValueError(f"--global-attn {global_attn}: basal-omni (Gemma 4) only")
        elif llama_graph == "on":
            self._llama_graph_init(model_dir, merge, quant, compile, fp8_scaling, fp8_bf16_layers)
        else:
            causal_sdpa(self.model)
            self._llama_init(merge, quant, lean, tree, compile)
        self.resolved_quant = getattr(self, "resolved_quant", None) or getattr(self.varloop_graph, "resolved_quant", None)
        looped_exit = looped_exit_rows(self.varloop_graph, flat=self.llama is not None)  # (llama: flat rows, below)
        self._v6v7_op = bool(self.varloop_graph is not None and getattr(self.varloop_graph, "uses_v6v7_operating_point", False))
        self.shared, self.prefix, used, policy_notices = v6v7_serving_policy(
            self._v6v7_op, shared, self.two_way, bool(self.pb), prefix,
            state_cache_gb, quant, fp8_scaling, state_cache_dir=state_cache_dir, looped_exit=looped_exit,
        )
        self._v6v7_op = self._v6v7_op or looped_exit == "plain"  # (one-prompt rows: _prefix_units)
        self._launch, self._calls = threading.Lock(), threading.RLock()  # (_calls: _one_call)
        self._wrows = {}
        if batches == "fine":
            self.BATCHES = self.FINE_BATCHES
        if self.llama is not None:
            self.compact = False
            self.compact_kernel = "llama_triton"
            self.readout_layer = True
            self.llama_flat = True
        elif self.varloop_graph is not None:
            self.compact = False
            self.compact_kernel = "varloop_gemma4"
            self.readout_layer = True
            self.llama_flat = False
        else:
            # compact rows need a varlen kernel: FlashAttention 3's (Hopper; auto: compact where it runs; Gemma 4 with its
            # fa3 kernels: FA3 varlen in the sliding layers, a flex block mask per prompt in the 512-wide global ones), or,
            # with --batches compact on other GPUs, torch's FlashAttention 2 varlen op (sm80+; Llama) or, for
            # Gemma 4 with the flex kernels (Blackwell workstation GPUs), flex block masks per prompt in every layer
            fa3 = self.attn == "fa3" and (self.gemma is None or self.gemma.kernels.get("sliding_attention") == "fa3"
                                          and self.gemma.kernels.get("full_attention") != "math")
            why = torch_varlen_available(getattr(torch, dtype)) if self.gemma is None else None
            self.compact_kernel, why = compact_rows(batches, fa3, None if self.gemma is None else self.gemma.kernels, why,
                                                    self.dev.type == "cuda")  # per backend
            self.compact = self.compact_kernel is not None
            if batches == "compact" and not self.compact:
                raise ValueError(compact_refused(why))
            if self.compact and self.gemma is not None:  # its forward reads out at one row per prompt
                self.fwd_c, self.readout_layer = self.gemma.forward_compact, True
            elif self.compact:
                self.fwd_c = (compile_llama(self._forward_compact, dynamic=True, deterministic=quant == "fp8") if compile
                              else self._forward_compact)
                last = self.model.model.layers[-1]
                self.readout_layer = readout_layer in ("on", "auto") and type(last).__name__ == "LlamaDecoderLayer" \
                    and type(last.self_attn).__name__ == "LlamaAttention" and type(last.mlp).__name__ == "LlamaMLP"
        if state_cache_match not in ("prefix", "whole") or state_cache_match == "whole" and state_cache_bits != 16:
            raise ValueError("whole-state matching requires uncompressed KV and a valid match mode")
        self.state_cache_match = state_cache_match
        self.state_cache_off = bool(state_cache_gb) and not used
        gb = max(used, self.PREFIX_GB if self.prefix else 0)
        self.state_cache = StateCache(gb * 2 ** 30, bits=state_cache_bits) if (gb and shared and not self._v6v7_op) else None
        for notice in policy_notices:
            print(notice, flush=True)
        if state_cache_dir and used and self.state_cache is not None:  # --state-cache-dir: the disk tier (two-way,
            # dual and prefix-bidirectional models are refused by graph_options)
            amax_id = None
            if nvfp4_amax is not None:
                from .gemma4_graph import load_nvfp4_amax
                amax_id = hashlib.sha256(
                    json.dumps(load_nvfp4_amax(nvfp4_amax), sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
            options = dict(dtype=dtype, quant=quant, fp8_checkpoint=self.fp8_checkpoint, fp8_scaling=fp8_scaling,
                           fp8_bf16_layers=fp8_bf16_layers, nvfp4_amax=amax_id, nvfp4_scope=nvfp4_scope,
                           quant_load=quant_load, compile=compile, attn=self.attn, merge=merge, lean=lean, tree=tree,
                           batches=batches, readout_layer=readout_layer, template=template, prefix=self.prefix,
                           gemma=None if self.gemma is None else dict(self.gemma.kernels), global_attn=global_attn,
                           adapter=None if adapter is None else [adapter.identity, adapter.scale])
            if state_cache_match == "whole":
                options["state_cache_match"] = "whole"  # isolate roots previously produced by partial continuation
            self._state_disk(model_dir, state_cache_dir, state_cache_disk_gb, self._state_options(options), gb,
                             state_cache_bits)
        self._alloc_kv()
        self.template = []  # --template-prefix (with compact rows): [(start in template_kv, prefix token ids)]
        if self.compact and template in ("on", "auto") and self.gemma is None:  # (Gemma 4's template: 7 tokens)
            self._template_prefixes(model_dir)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        if warm and not (self.varloop_graph is not None and self.llama is None):
            self.warm()  # (sets one_forward before its long-shape warm-up)
        # (a looped Gemma 4 model is not warmed up. Its single-prompt units run forward_with_exit eagerly, dense or MoE:
        # the early exit picks the rows of the second pass from the first pass's answers, on the host. With V6/V7
        # controllers (basal-cortex 1.0) prefix sharing is off, so every unit runs that way; without them, units with
        # a shared prompt capture their tree / suffix graphs on first use)
        if not (warm and self.__dict__.get("one_forward")):
            self.one_forward = self._one_forward_tokens()
        self._shape_line()

    def _state_options(self, options):
        """The options of the disk tier's signature (state_signature) and what else decides the keys / values of a
        state, resolved as server.engine_signature resolves it: the forward (--llama-graph), a looped model's settings
        (passes, early exit, contrast, its runtime options) and the FP8 GEMMs' accumulation (--fp8-accum,
        --deterministic). Without them a restart with another of these continued states of the other forward."""
        return dict(options, llama_graph=self.llama is not None, varloop=self.varloop_resolved(),
                    fp8_accum="fast" if FP8_FAST_ACCUM[0] else "full")

    def close(self):
        """Flush and close the state cache (and its disk tier) and unregister its atexit hook."""
        import atexit
        cache = getattr(self, "state_cache", None)
        if cache is not None:
            with cache.lock:
                cache.closed = True
                disk = cache.disk
                atexit.unregister(cache.close)
            if disk is not None:
                try:
                    disk.close()
                finally:
                    with cache.lock:
                        if cache.disk is disk:
                            cache.disk = None

    def _state_disk(self, model_dir, root, disk_gb, options, gb, bits):
        """--state-cache-dir: the state cache with a disk tier (basal/state_disk.py) under root, disk_gb on disk, its
        keys salted with the signature of this model and these options (so a state of any other is never found)."""
        import atexit
        import sys
        import weakref

        from .state_disk import Busy, DiskTier, state_signature
        # (the bit depth too: a state continued from an 8- or 4-bit prefix holds that quantisation, whole as its file is)
        sig = state_signature(model_dir, dict(options, state_cache_bits=bits), self.dev)
        cache = StateCache(gb * 2 ** 30, salt=hashlib.sha256(sig.encode()).digest(), bits=bits)
        check_ref = (weakref.WeakMethod(self._state_check) if hasattr(self._state_check, "__self__")
                     else weakref.ref(self._state_check))

        def _weak_check(n, kv):
            fn = check_ref()
            if fn is None:
                raise RuntimeError("engine closed")
            return fn(n, kv)

        try:
            tier = DiskTier(root, disk_gb * 2 ** 30, sig, cache.key, cache._blocks, _weak_check, self.dev)
        except Busy as e:  # (another server holds DIR, past the wait: this one serves without the disk tier until the
            print(e, file=sys.stderr, flush=True)  # other one lets it go, _attach_disk)
            threading.Thread(target=self._attach_disk, args=(cache, root, disk_gb, sig, check_ref, self.dev),
                             daemon=True, name="basal-state-cache-disk-wait").start()
        except (ValueError, OSError) as e:  # (DIR refused: what to fix in one line, no traceback; basal-serve checked
            # what it could before loading the model, state_disk.preflight)
            raise Refused(str(e) if isinstance(e, ValueError) else f"--state-cache-dir: {root}: {e}") from None
        else:
            with cache.lock:
                cache.disk = tier
                atexit.register(cache.close)  # (the writes still queued at exit)
        self.state_cache = cache

    @staticmethod
    def _attach_disk(cache, root, disk_gb, sig, check_ref, dev):
        """--state-cache-dir held by another server of this model and settings past DiskTier.LOCK_WAIT: the tier is
        taken as soon as that server lets it go. Uses a WeakMethod reference to _state_check so the waiting thread
        does not pin the backend in memory."""
        import atexit
        import sys

        from .state_disk import Busy, DiskTier

        def _weak_check(n, kv):
            fn = check_ref()
            if fn is None:
                raise RuntimeError("engine closed")
            return fn(n, kv)

        while True:
            with cache.lock:
                if cache.closed:
                    return
            if check_ref() is None:
                return
            try:  # (each attempt waits up to LOCK_WAIT for the lock, its descriptors closed when it fails)
                tier = DiskTier(root, disk_gb * 2 ** 30, sig, cache.key, cache._blocks, _weak_check, dev, quiet=True)
            except Busy:
                continue
            except Exception as e:
                print(f"basal: --state-cache-dir: {root}: this server goes on without the disk tier "
                      f"({type(e).__name__}: {e})", file=sys.stderr, flush=True)
                return
            with cache.lock:
                if cache.closed or check_ref() is None:
                    attached = False
                else:
                    cache.disk = tier
                    atexit.register(cache.close)
                    attached = True
            if not attached:  # (stopped meanwhile: close() saw no tier, so close this one here)
                tier.close()
                return
            print(f"basal: --state-cache-dir: {root} is free now: this server uses the disk tier", file=sys.stderr,
                  flush=True)
            return

    def _state_check(self, n, kv):
        """Raises ValueError unless kv (per layer (K, V) [kv heads, tokens, head size], read from disk) is what this
        engine stores for a state of n tokens: a layer per own layer, its heads, head size and dtype, and all n tokens
        or (Gemma 4's sliding layers of a long state) its last kv_lens (_kv_new), or fewer of them down to a window (a
        state continued from a cached one, _continue: the tokens of the prefix it read and its own)."""
        keep = self.gemma.kv_lens(n) if self.gemma is not None else [n] * len(self.kv_shapes)
        sliding = [self.gemma is not None and x == "sliding_attention" for x in
                   (self.gemma.types[: len(keep)] if self.gemma is not None else [None] * len(keep))]
        if len(kv) != len(self.kv_shapes):
            raise ValueError(f"{len(kv)} layers, not {len(self.kv_shapes)}")
        sw_len = None
        for i, ((k, v), (H, D), t, sw) in enumerate(zip(kv, self.kv_shapes, keep, sliding)):
            # (a sliding layer: a window back at least, also in a state no longer than kv_lens keeps, continued from a
            # longer one whose sliding layers held its last tokens only)
            lo = min(n, self.gemma.window) if sw else n
            for x in (k, v):
                if x.dtype != self._dtype or x.dim() != 3 or x.shape[0] != H or x.shape[2] != D \
                        or not (x.shape[1] == n or lo <= x.shape[1] <= t):
                    want = n if lo >= n else f"{n} or {lo}..{t}"
                    raise ValueError(f"layer {i}: {tuple(x.shape)} {x.dtype}, not [{H}, {want}, {D}] {self._dtype}")
            if k.shape != v.shape:
                raise ValueError(f"layer {i}: key shape {tuple(k.shape)} != value shape {tuple(v.shape)}")
            if sw:
                if sw_len is None:
                    sw_len = k.shape[1]
                elif k.shape[1] != sw_len:
                    raise ValueError(f"layer {i}: sliding-layer token length {k.shape[1]} != {sw_len}")

    def _init_packing(self, dev, shared=True):
        """The packing state of an engine that runs its own forwards over GraphBackend's packing (the prefix trie, SOAM,
        token-budget chunks, the code readout) without GraphBackend.__init__ (mps, gguf, strix, tpu), set explicitly:
        the device, whether prefixes are shared, and none of the CUDA graph engine's caches or readings."""
        self._launch, self._calls = threading.Lock(), threading.RLock()
        self.dev, self.shared, self._wrows = dev, shared, {}
        self.graphs, self.compact, self.prefix, self.state_cache, self.two_way = {}, False, False, None, None

    def _gemma_init(self, kernels, quant, compile, merge, fp8_scaling="row", fp8_bf16_layers=0, nvfp4_amax=None,
                    nvfp4_scope="all", global_attn="flex"):
        """basal-omni (Gemma 4): the forward of basal/gemma4_graph.py under the same packing, graphs and caches. Its
        own layer code reads the code rows at the readout positions (`ro`), so its plain graphs take them as an
        input; pass 2 with flex takes the trie as a TreeMask.

        auto (--gemma-attn, --merge): the configuration gated on an H100 (E3, 20 Oct: dev v2 against eager bf16,
        mini 0.9933 / 1.1-max 0.9891 of top answers equal, 0.9990-0.9998 at margin >= 0.2; automated at 1% within
        -0.11 points, each engine its own calibration; 1.1-max 3.4x eager's decisions/s, mini 6.1x): fa3 kernels,
        merged projections and (--batches auto) compact rows where FlashAttention 3 runs and the engine compiles; flex
        and merged projections on Blackwell workstation GPUs (gemma_fast_kernels); else the math kernel, uncompiled
        (E2's gate)."""
        from . import gemma4_graph
        why = gemma4_graph.supports(self.model)
        if why:
            raise ValueError(why)
        for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):  # text only here (31B: ~1.7 GB)
            if getattr(self.model.model, name, None) is not None:
                setattr(self.model.model, name, None)
        stream = None
        if self.quant_load == "cpu":  # all but the decoder layers to the GPU now; Gemma4Graph brings the layers one at
            # a time and quantises each before the next (the GPU holds one bf16 layer at most, not all 59 GB of ultra's)
            stream = self.dev
            gemma4_graph.move_except(self.model, stream, gemma4_graph.text_model(self.model).layers)
        torch.cuda.empty_cache()
        block = quant == "fp8" and fp8_scaling == "block"  # --fp8-scaling block: basal/fp8block.py, after merging
        fp4 = quant == "nvfp4" and nvfp4_amax is not None  # basal/nvfp4.py with calibrated input scales (--nvfp4-amax)
        cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        shape = (getattr(cfg, "hidden_size", None), getattr(cfg, "num_hidden_layers", None))
        int8_w8a16 = quant == "int8_w8a16" or (quant == "int8" and self.table_offload and shape in OMNI_EDGE_QUANT_SHAPES)
        int8 = quant == "int8" and not int8_w8a16  # basal/int8block.py: W8A8 on ultra; W8A16 on edge mini (6-8 GB GPUs)
        self.resolved_quant = "int8_w8a16" if int8_w8a16 else quant
        if quant and not (block or fp4 or int8 or int8_w8a16):  # NVFP4: its vLLM ports failed (15 Oct); torchao FP8 (per-row scales) on 1.1-max failed
            # the port gate (2-10 options at margin >= 0.2: 0.9892, bar 0.9893; 20 Oct). The -FP8 checkpoints run in
            # --mode fast / fp8 as stored
            raise ValueError(f"--mode {quant} quantisation at load time is not available for basal-omni (Gemma 4) "
                             "except --mode fp8 --fp8-scaling block; or serve its -FP8 checkpoint")
        if kernels == "auto":
            kernels = (gemma_fast_kernels() if compile else None) or "math"
        if self.two_way and not self.pb:  # two-way rows: the math kernel in the global layers (their mask is not
            # causal); a prefix-bidirectional or dual model keeps flex there (Gemma4Graph._twoway_block)
            kernels = {"fa3": "fa3+math", "flex": {"sliding_attention": "flex", "full_attention": "math"}}.get(
                kernels, kernels)
        if merge == "auto":
            merge = kernels != "math"
        if "fa3" in str(kernels) and attention_available("fa3"):
            raise ValueError(f"--gemma-attn {kernels}: {attention_available('fa3')}")
        # the math kernel runs uncompiled in --mode fast too: the configuration its gate measured (E2, 20 Oct:
        # agreement with eager 0.998-0.999 on dev v2, mini and 1.1-max); the compiled forward comes with the flex /
        # fa3 kernels
        compile = compile and kernels != "math"
        # merged projections: bf16 linears only (an FP8 checkpoint's FP8Linear layers keep theirs); block FP8 quantises
        # the merged weights
        vram = effective_vram_bytes(self.dev)
        scores_cap = (1 << 24) if (vram is not None and vram <= SMALL_GPU_VRAM_BYTES) else None
        self.gemma = gemma4_graph.Gemma4Graph(self.model, kernels, compile=compile, merge=merge is True,
                                              fp8=("block" if block else "nvfp4" if fp4 else "int8_w8a16" if int8_w8a16
                                                   else "int8" if int8 else None),
                                              fp8_bf16_layers=fp8_bf16_layers, nvfp4_amax=nvfp4_amax,
                                              nvfp4_scope=nvfp4_scope, stream=stream, global_attn=global_attn,
                                              scores_cap=scores_cap)
        self.softcap, self.merged, self.lean = self.gemma.softcap, self.gemma.merged, None
        self.fwd, self.fwd_sfx = self.gemma.forward, self.gemma.forward_suffix
        self.flex = all(k != "math" for k in self.gemma.kernels.values())

    def _varloop_graph_init(self, model_dir, merge, quant, compile, fp8_scaling="auto",
                            fp8_bf16_layers=FP8_BF16_LAYERS, varloop_passes=None, varloop_exit_tau=None,
                            varloop_contrast_omega=None, varloop_auto="auto", adapter=None):
        """VarLoop GPU Graph Engine (3.0.5): supports both Llama and Gemma 4 (dense and MoE) models
        with fused Triton cross-loop gates, independent per-pass KV cache, two-way reading, adaptive early exit,
        WorkSet v2 active-token attention, and Rowwise-FP8 / Had.16.3+A16 W4A16 quantization."""
        from . import gemma4_graph, llama_graph as lg, llama_kernels, varloop_graph as vg
        if getattr(self, "u1a16_compact", False):
            # a physical W4A16 compact checkpoint runs its own graph module (fused W4A16 kernels, merged projections,
            # a sparse code head); every other looped model keeps varloop_graph and its answers
            from . import varloop_graph_compact as vg
        row_fp8 = quant == "fp8" and fp8_scaling == "row"
        block = quant == "fp8" and fp8_scaling == "block"
        int8 = quant == "int8"
        vl_fp8 = "row" if row_fp8 else "block" if block else "int8" if int8 else None
        bidir_layers = lg.bidir_layers_of(model_dir)
        has_adapter = bool(adapter)
        weights_digest = f"adapter:{adapter.identity}:{adapter.scale}" if adapter is not None else None
        if gemma4_graph.is_gemma4(self.model):
            for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                if getattr(self.model.model, name, None) is not None:
                    setattr(self.model.model, name, None)
            if self.quant_load == "cpu":
                self.model = self.model.to(self.dev)
            torch.cuda.empty_cache()
            do_merge = merge is not False
            self.varloop_graph = vg.VarLoopGemma4Graph(
                self.model, model_dir, num_passes=varloop_passes, exit_tau=varloop_exit_tau,
                merge=do_merge, fp8=vl_fp8,
                fp8_bf16_layers=fp8_bf16_layers, bidir_layers=bidir_layers,
                contrast_omega=varloop_contrast_omega, auto_mode=varloop_auto,
                weights_digest=weights_digest, has_adapter=has_adapter)
            self.softcap = self.varloop_graph.softcap
            self.merged = self.varloop_graph.merged
            self.lean = None
            self.flex = False
            self.fwd = self.varloop_graph.forward
            self.fwd_sfx = self.varloop_graph.forward_suffix
            self.capture_blocker = self.varloop_graph.capture_blocker()
        else:
            stream = None
            if self.quant_load == "cpu":
                stream = self.dev
                gemma4_graph.move_except(self.model, stream, self.model.model.layers)
            do_merge = merge is not False
            self.varloop_graph = vg.VarLoopLlamaGraph(
                self.model, model_dir, num_passes=varloop_passes, exit_tau=varloop_exit_tau,
                compile=bool(compile), merge=do_merge,
                fp8=vl_fp8,
                fp8_bf16_layers=fp8_bf16_layers, bidir_layers=bidir_layers,
                stream=stream, deterministic=quant == "fp8",
                contrast_omega=varloop_contrast_omega, auto_mode=varloop_auto, has_adapter=has_adapter)
            self.llama = self.varloop_graph
            self.merged = self.varloop_graph.merged
            self.lean = None
            self.flex = True
            self.fwd = self.varloop_graph.forward
            self.fwd_sfx = self.varloop_graph.forward_suffix
            self.fwd_c = self.varloop_graph.forward_compact
            self._staging = llama_kernels.HostStaging(self.dev)

    def varloop_resolved(self):
        if self.varloop_graph is None:
            return EagerBackend.varloop_resolved(self)
        return {
            "varloop_passes": self.varloop_graph.num_passes,
            "varloop_exit_tau": self.varloop_graph.exit_tau,
            "varloop_contrast_omega": self.varloop_graph.contrast_omega or None,
            "varloop_options": self.varloop_graph.signature_options(),
        }

    def _llama_graph_init(self, model_dir, merge, quant, compile, fp8_scaling="auto", fp8_bf16_layers=FP8_BF16_LAYERS):
        """Pure-Triton LlamaGraph (--llama-graph on, 3.0.1): Single-Pass Flat SOAM, fused Triton layer ops,
        last-layer readout slicing, two-way reading (basal.json "two_way"; its prefix_bidir / dual rows are not
        served: graph_prefix_refused), lossless FP8 merging, and block-FP8/INT8."""
        from . import gemma4_graph, llama_graph as lg, llama_kernels
        stream = None
        if self.quant_load == "cpu":
            stream = self.dev
            gemma4_graph.move_except(self.model, stream, self.model.model.layers)
        block = quant == "fp8" and fp8_scaling == "block"
        int8 = quant == "int8"
        if quant and not (block or int8):
            quantize(self.model, quant)
            if quant == "fp8" and self.dev.type == "cuda":
                props = torch.cuda.get_device_properties(self.dev)
                shapes = [(m.in_features, m.out_features) for m in self.model.model.modules()
                          if isinstance(m, torch.nn.Linear)]
                msg = llama_kernels.install_fp8_row_chunks(torch.cuda.get_device_capability(self.dev),
                                                           getattr(props, "L2_cache_size", 0), shapes)
                if msg:
                    print(f"basal: {msg}", flush=True)
        do_merge = (merge is True) or (merge == "auto" and not (quant and not (block or int8)))
        bidir_layers = lg.bidir_layers_of(model_dir)
        self.llama = lg.LlamaGraph(self.model, compile=bool(compile), merge=do_merge,
                                   fp8="block" if block else "int8" if int8 else None,
                                   fp8_bf16_layers=fp8_bf16_layers, bidir_layers=bidir_layers,
                                   stream=stream, deterministic=quant == "fp8")
        self.merged = self.llama.merged
        self.lean = None
        self.flex = True  # Pass 2 uses TreeMask (zero dense 4D masks)
        self.fwd, self.fwd_sfx, self.fwd_c = self.llama.forward, self.llama.forward_suffix, self.llama.forward_compact
        self._staging = llama_kernels.HostStaging(self.dev)

    def _llama_init(self, merge, quant, lean, tree, compile):
        # one q / k / v and one gate / up GEMM per layer (before torchao, which quantises the merged linears as such).
        # auto: on for bf16 / fp32 weights (gated: same bf16 identity, dev v2 accuracy +0.01 points); off for FP8
        # checkpoints and torchao quantisation until their gate decides
        if merge == "auto":
            merge = not self.fp8_checkpoint and not quant
        self.merged = merge_projections(self.model) if merge else 0
        if quant:
            quantize(self.model, quant)
        if quant == "nvfp4":  # torchao's NVFP4 forward compiles again past a family's first shapes (the plain graph
            # (1, 8192); RTX PRO 6000, basal-2.0-mini, 8 Nov): a cold capture fails there and the start falls back to the
            # warm-up of every shape (_capture_deferred) after capturing for nothing. That warm-up straight away
            self.COLD_CAPTURE = False
        self.fwd, self.fwd_sfx = self._forward, self._forward_suffix
        self.lean = None
        if lean:  # one compiled layer function for every layer and shape (basal/lean.py): both passes, or pass 2 only
            from . import lean as lean_module
            if lean_module.supports(self.model):
                self.lean = lean_module.Lean(self.model, compile=compile, deterministic=quant == "fp8")
                self.fwd_sfx = self.lean.forward_suffix
                if lean != "pass2":
                    self.fwd = self.lean.forward
        # pass 2 with the lean layer: the trie as a FlexAttention mask (no dense mask, no repeated KV heads)
        self.flex = self.lean is not None and tree == "flex"
        import importlib.util
        self.fuse_merge = bool(compile) and importlib.util.find_spec("triton") is not None
        if compile and self.fwd == self._forward:  # fuse normalisation / rotary / activation kernels, capture graphs
            compile_set("dynamo", cache_size_limit=64)
            # pass 2 stays uncompiled: compiled graphs for its (rows, branch length, root length) grid took minutes
            # to capture; its graphs replay the normal forward
            det = quant == "fp8"  # (compile_llama: torchao's FP8 activations time their reductions otherwise)
            if compile == "layer":  # --compile-scope layer: one compiled layer function (_forward_by_layer)
                self._layer_step = compile_llama(_layer_call, dynamic=True, deterministic=det)
                self.fwd = self._forward_by_layer
            else:
                self.fwd = compile_llama(self._forward, dynamic=True, deterministic=det)

    @property
    def _dtype(self):
        """The dtype of the model body (its token embeddings)."""
        if self.gemma is not None:
            from .gemma4 import decoder_dtype
            return decoder_dtype(self.gemma.lm)
        if self.varloop_graph is not None:
            return self.varloop_graph.dtype  # (VARLOOP_U1_A16_EMBED packs the embedding: it has no weight then)
        return self.model.model.embed_tokens.weight.dtype

    def _alloc_kv(self):
        """The keys / values buffer that pass 1 writes and pass 2 reads: per layer, room for the largest plain graph
        and for the largest pass-2 graph's rows over the longest root. kv_shapes: (kv heads, head size) per layer
        with its own keys and values (Gemma 4: per layer type; its KV-shared layers read those of an earlier layer;
        VarLoop: independent per-pass logical KV slots L_pre + T * L_core + L_coda)."""
        self._pin_memory()
        self._fit_context()
        if self.gemma is not None:
            self.kv_shapes = list(self.gemma.kv_shapes)
            self._fit_grid()
            self._fit_small_gpu()
            self._alloc_host_emb_bufs()
        elif self.varloop_graph is not None:
            self.kv_shapes = list(self.varloop_graph.kv_shapes)
            self._fit_grid()
        else:
            cfg = self.model.config
            H = cfg.num_key_value_heads
            D = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
            self.kv_shapes = [(H, D)] * len(self.model.model.layers)
        self.kv_shape = self.kv_shapes[0]
        self._kv_buffers()

    def _kv_buffers(self):
        """The key / value buffer for the grid as it is (_alloc_kv; a lane's own, the same size as its backend's)."""
        if not self.shared or (getattr(self, "llama_flat", False) and self.state_cache is None):
            self._kv = None
            return
        n = self._kv_tokens()
        dt = self._dtype
        # zeros, not empty: below a cached root the masked tail of its rows is never written, and a masked NaN still
        # poisons the readout (0 x NaN)
        self._kv = [tuple(torch.zeros(n * H * D, dtype=dt, device=self.dev) for _ in "kv") for H, D in self.kv_shapes]

    PASS2_POOL = 1 << 30  # Gemma 4: the most the pass-2 graphs over roots longer than LENS may add to the GPU memory
    # pass-2 graphs are captured only while at least this much GPU memory stays free (_capture_deferred): the forwards
    # without a graph (states beyond the grid, pass 2 of other shapes) need room at run time
    PASS2_RESERVE = 3 << 29  # 1.5 GiB
    KV_SHARE = 0.15  # Gemma 4: the most of the free GPU memory (after the weights) its key / value buffers may take

    def _fit_context(self):
        """LlamaGraph, the lean layer and the looped Llama graph read RoPE tables of _max_pos rows: their plain graphs
        (positions 0 .. L - 1) and the roots of their pass-2 graphs stay within the model's context, the longest prompt
        basal-serve takes (a Llama model with a context below 8,192 tokens hit a device-side assert in the start-up
        captures). A context of 8,192 or more, and the forwards without a table (Gemma 4, transformers'), keep the grid
        as it is."""
        if self.llama is None and self.lean is None:  # (the others read no table: their config is not needed)
            return
        n = self._max_pos
        if not n:
            return
        self.PLAIN_LENS = [x for x in self.PLAIN_LENS if x <= n] or [n]
        self.LENS = [x for x in self.LENS if x <= n] or [n]

    def _fit_grid(self):
        """Gemma 4: every layer with its own keys and values keeps them for every token (31B: 0.9 MB per token in
        bf16, 12B: 0.34 MB), so buffers for the largest graph shapes could leave the activations no room next to the
        weights. Its pass-2 graphs are captured only where pass 1 can fill them (rows x root length within
        TOKEN_BUDGET; warm), so the buffers hold max(TOKEN_BUDGET, PLAIN_LENS[-1]) tokens, and both shrink until they
        take at most KV_SHARE of the free memory; longer units run without a graph, as beyond PLAIN_LENS."""
        if self.dev.type != "cuda" or not self.shared:
            return
        per = sum(2 * H * D for H, D in self.kv_shapes) * self._dtype.itemsize
        free = self.graph_memory if self.graph_memory is not None else torch.cuda.mem_get_info(self.dev)[0]
        cap = int(self.KV_SHARE * free / per)
        if max(self.TOKEN_BUDGET, self.PLAIN_LENS[-1]) > cap:  # 31B on an 80 GB GPU (a quarter of free memory
            # left 76 GB allocated and ran out in warm-up: graph pools and activations need the rest, 20 Oct)
            self.TOKEN_BUDGET = min(self.TOKEN_BUDGET, max(cap // 512 * 512, 1024))
            self.PLAIN_LENS = [x for x in self.PLAIN_LENS if x <= max(cap, self.PLAIN_LENS[0])]
            self.LENS = [x for x in self.LENS if x <= self.PLAIN_LENS[-1]]
            # compact rows hold no keys / values, but their activations and graph pool grow with the row: 31B with
            # compact rows of 12,288 tokens ran out of memory in warm-up (12.5 GB of graph pool, 20 Oct)
            self.COMPACT_LENS = [x for x in self.COMPACT_LENS if x <= self.TOKEN_BUDGET]

    def _fit_small_gpu(self):
        """Compact graph grid & token budget for 6-8 GB NVIDIA GPUs (Gemma 4 with host-side tables)."""
        if self.dev.type != "cuda" or self.gemma is None:
            return
        vram = effective_vram_bytes(self.dev)
        if vram is None or vram > SMALL_GPU_VRAM_BYTES:
            return
        torch.cuda.empty_cache()
        free_eff = self._free_memory()
        # Two-way prompts cap at 4,096 tokens; keep graph count tiny so CUDA graph pool + cuBLAS workspace fit.
        if free_eff >= int(2.2 * (1 << 30)):
            self.PLAIN_LENS = [256, 512, 1024, 2048, 4096]
            self.BATCHES = [1, 2, 4]
            self.TOKEN_BUDGET = 4096 if free_eff >= int(2.8 * (1 << 30)) else 2048
        else:
            self.PLAIN_LENS = [256, 512, 1024, 2048]
            self.BATCHES = [1]
            self.TOKEN_BUDGET = 2048
        self.LENS = [x for x in self.LENS if x <= self.PLAIN_LENS[-1]]
        self.COMPACT_LENS = [x for x in self.COMPACT_LENS if x <= self.TOKEN_BUDGET]

    def _alloc_host_emb_bufs(self):
        """Allocate ONE shared static GPU input buffer pair for Gemma 4 host-table CUDA graphs."""
        self._host_emb_buf = None
        self._host_ple_buf = None
        if self.gemma is None or not self.gemma.host_tables:
            return
        max_tok = max(b * L for b, L in self.grid(self.PLAIN_LENS))
        cfg = self.gemma.cfg
        self._host_emb_buf = torch.empty((max_tok, cfg.hidden_size), dtype=self._dtype, device=self.dev)
        if self.gemma.ple:
            self._host_ple_buf = torch.empty(
                (max_tok, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input),
                dtype=self._dtype, device=self.dev,
            )

    def _prefix_graph_shapes(self):
        """(rows, branch tokens, root length) of the pass-2 graphs over cached template prefixes (--prefix-cache); Gemma 4:
        only those whose rows x root fit the key / value buffer, which _fit_grid may have shrunk below them (the Llama
        buffer holds them all, _kv_tokens)."""
        out = [(b, S, L) for L in self.LENS if L <= self.PREFIX_ROOT for S in self.PREFIX_SFX for b in self.PREFIX_ROWS
               if b * S <= self.TOKEN_BUDGET]
        return [x for x in out if not self._gemma_kv or x[0] * x[2] <= self._kv_tokens()]

    def _prefix_rows(self):
        """Most short requests per forward over cached template prefixes: PREFIX_ROWS[-1], and for Gemma 4 no more rows
        of the longest such root than its key / value buffer holds."""
        if not self._gemma_kv:
            return self.PREFIX_ROWS[-1]
        L = next((x for x in self.PLAIN_LENS if x >= self.PREFIX_ROOT), self.PREFIX_ROOT)
        return max(1, min(self.PREFIX_ROWS[-1], self._kv_tokens() // L))

    @property
    def _gemma_kv(self):
        """Whether the key / value buffer and the pass-2 graphs follow Gemma 4's rule (_fit_grid): a Gemma 4 forward,
        plain or looped. A looped Gemma 4 model's grid was fitted by that rule and its buffer then sized by Llama's:
        16,384 tokens instead of 12,288 on the default grid, room no forward used."""
        return self.gemma is not None or (self.varloop_graph is not None and self.llama is None)

    def _kv_tokens(self):
        """Tokens of the key / value buffer: the largest plain graph and the largest captured pass-2 graph's rows over
        its root (_pass2_ok; Gemma 4: within TOKEN_BUDGET, see _fit_grid)."""
        if self._gemma_kv:
            return max(self.TOKEN_BUDGET, self.PLAIN_LENS[-1])
        n = [self.TOKEN_BUDGET, self.PLAIN_LENS[-1]]
        n += [b * L for b in self.TREE_ROWS for L in self.LENS if self._pass2_ok(b, L)]
        if self.prefix:
            n += [b * L for L in self.LENS if L <= self.PREFIX_ROOT for S in self.PREFIX_SFX for b in self.PREFIX_ROWS
                  if b * S <= self.TOKEN_BUDGET]
        return max(n)

    def _pass2_ok(self, b, L):
        """Whether pass 1 can produce a batch for the pass-2 graph of b rows over roots of length L: that graph (b =
        TREE_ROWS[i]) serves TREE_ROWS[i - 1] + 1 to b units, whose roots pass 1 runs padded to BATCHES rows x L
        within TOKEN_BUDGET (_chunks; units with cached roots are chunked the same way). Llama: 12 of the 276 default
        pass-2 graphs (8 rows over roots of 2,304-3,072 tokens) could never run, and the key / value buffer held
        24,576 tokens for them instead of 16,384. Gemma 4: rows x root within TOKEN_BUDGET (_fit_grid)."""
        if self._gemma_kv:
            return b * L <= self.TOKEN_BUDGET
        prev = ([0] + self.TREE_ROWS)[self.TREE_ROWS.index(b)]
        return self._bucket(prev + 1, self.BATCHES) * L <= self.TOKEN_BUDGET

    def _shared_out(self, name, n, dtype):
        """A flat buffer of at least n elements shared by the captures of one graph family (Llama): a captured graph's
        output stays allocated in the graph pool for as long as the graph lives, so 169 plain graphs kept 169 hidden
        state tensors [b, L, D] (and 276 pass-2 graphs their outputs and masks) although every forward's readout is
        copied out right after its replay, under _launch, on the same stream. RTX 4090, 21 Oct, with the one warm-up
        stream and _pass2_ok: basal-2.0-mini 12.7 -> 10.0 GB after warm-up, basal-2.0-4.5B 24.1 -> 20.5 GB, the
        probabilities bit-identical (420 of 420 readouts each), the same decisions per second."""
        if self._out is None:
            self._out = {}
        buf = self._out.get(name)
        if buf is None or buf.numel() < n or buf.dtype != dtype:
            buf = self._out[name] = torch.zeros(n, dtype=dtype, device=self.dev)
        return buf

    def _kv_new(self, L):
        """Fresh per-layer (K, V) buffers [1, kv heads, L, head size] (a root longer than the largest graph). Gemma 4:
        a sliding layer's last `window` tokens only (kv_lens: pass 2 reads no further back), so a long state takes a
        fifth of the memory on 31B (0.9 MB per token: its 10k-token states ran out of memory on an 80 GB H100 next to
        59 GB of weights, 20 Oct); the state cache keeps the same. Zeros, as _kv_buffers: a cached state copied in can
        be shorter than the buffer (a sliding layer of an edited state continued from inside its window), and a masked
        NaN in the rest still poisons the attention (0 x NaN)."""
        dt = self._dtype
        lens = self.gemma.kv_lens(L) if self.gemma is not None else [L] * len(self.kv_shapes)
        return [(torch.zeros((1, H, n, D), dtype=dt, device=self.dev), torch.zeros((1, H, n, D), dtype=dt,
                                                                                  device=self.dev))
                for (H, D), n in zip(self.kv_shapes, lens)]

    @torch.no_grad()
    def _template_prefixes(self, model_dir):
        """--template-prefix: the tokens every prompt of a language starts with (chat template, system prompt and the
        user header up to the state; one token less, which can merge with the state's first) and their keys / values
        in every layer, computed once: template_kv[layer] = (K, V) [prefix tokens of all languages, kv heads, d]. A
        compact prompt that starts with one runs only its own tokens over them."""
        from .prompt import FORMATS, model_format, render
        fmt = model_format(model_dir)
        H, D = self.kv_shape
        dt = self.model.model.embed_tokens.weight.dtype
        kvs, a = [], 0
        for lang, t in FORMATS[fmt]["templates"].items():
            head = t["user"].split("{state}")[0]
            state = "Stan klienta: zgłoszenie" if lang == "pl" else "Customer state: a request"
            text = render(self.tok, state, "Q?", ["a", "b"], lang, fmt)
            i = text.find(head + state)
            if i < 0:
                continue
            ids = self.tok(text[: i + len(head)], add_special_tokens=False).input_ids
            full = self.tok(text, add_special_tokens=False).input_ids
            n = len(ids) - 1
            while n and full[:n] != ids[:n]:
                n -= 1
            if n < 2:
                continue
            kv = [(torch.empty((1, H, n, D), dtype=dt, device=self.dev), torch.empty((1, H, n, D), dtype=dt,
                                                                                     device=self.dev))
                  for _ in self.model.model.layers]
            self._forward(self._to_dev(torch.tensor([full[:n]])), kv)
            kvs.append(kv)
            self.template.append((a, tuple(full[:n])))
            a += n
        if not self.template:
            return
        self.template.sort(key=lambda x: -len(x[1]))  # the longest match first
        self.template_tokens, self.template_max = a, max(len(x[1]) for x in self.template)
        self.template_kv = [tuple(torch.cat([kv[i][j][0].transpose(0, 1) for kv in kvs]).contiguous() for j in (0, 1))
                            for i in range(len(self.model.model.layers))]

    def _kv_views(self, b, L):
        """Per-layer (K, V) views [b, kv heads, L, head dim] at the start of the buffer (one layout for every graph,
        so that the compiled forward is compiled once)."""
        if self._kv is None:
            return None
        return [(k[: b * H * L * D].view(b, H, L, D), v[: b * H * L * D].view(b, H, L, D))
                for (k, v), (H, D) in zip(self._kv, self.kv_shapes)]

    def grid(self, lens):
        """(rows, length) shapes of one graph family."""
        return [(b, L) for L in lens for b in self.BATCHES if b * L <= self.TOKEN_BUDGET or b == 1]

    def warm(self):
        """Capture every plain graph of the grid, and with `shared` the pass-2 graphs for roots up to the largest of
        LENS (Gemma 4: of PLAIN_LENS, _warm_long_sfx). The graphs are warmed up here in this order (each family's first
        shapes: _needs_warm_up) and captured afterwards (_capture_deferred): the plain and compact graphs the largest
        first, then the pass-2 graphs the smallest first while PASS2_RESERVE stays free; Gemma 4's pass-2 graphs over
        the longer roots after those, one at a time, as _warm_long_sfx keeps the pool growth they add within PASS2_POOL
        and the reserve free."""
        self._deferred = {}  # key -> (function, static inputs), in warm-up order
        self._warmed, self._cold, self.cold_retries = {}, set(), 0
        if self.llama_flat:
            if self.varloop_graph is None or self.varloop_graph.exit_tau is None:
                for R in self.LLAMA_FLAT_READS:
                    for T in self.COMPACT_LENS:
                        if T >= R:
                            self._graph_llama_flat(T, R)
            if self.state_cache is not None and self.shared:
                for b, L in self.grid(self.PLAIN_LENS):
                    if b <= self.TREE_ROWS[-1]:
                        self._graph(b, L)
                for b in self.TREE_ROWS:
                    for L in self.LENS:
                        for S in self.SUFFIX_LENS:
                            if b * S <= self.TOKEN_BUDGET and self._pass2_ok(b, L):
                                self._graph_sfx(b, S, L)
                if self.prefix:
                    for b, S, L in self._prefix_graph_shapes():
                        self._graph_sfx(b, S, L)
        else:
            if self.compact:  # plain graphs only for pass 1 of branched units (at most TREE_ROWS[-1] roots)
                for T in self.COMPACT_LENS:
                    self._graph_c(T)
            for b, L in self.grid(self.PLAIN_LENS):
                if not self.compact or self.shared and b <= self.TREE_ROWS[-1]:
                    self._graph(b, L)
            if self.shared:
                for b in self.TREE_ROWS:
                    for L in self.LENS:
                        for S in self.SUFFIX_LENS:
                            if b * S <= self.TOKEN_BUDGET and self._pass2_ok(b, L):
                                self._graph_sfx(b, S, L)
                if self.prefix:  # pass 2 of short requests over a cached template prefix
                    for b, S, L in self._prefix_graph_shapes():
                        self._graph_sfx(b, S, L)
                if self.gemma is not None:
                    self._capture_deferred()
                    self._warm_long_sfx()
        if self._deferred is not None:
            self._capture_deferred()
        self._cold_line()
        # beyond the largest graph the forwards run uncompiled; their first use sets up kernels and memory for long
        # shapes (3 s of the first long request on an H100), so a long prompt and a long branched unit run here once
        n = self.PLAIN_LENS[-1] + 64
        cfg = self.model.config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg  # Gemma 4: the decoder's settings
        _small_tight = (self.gemma is not None and self.gemma.host_tables
                        and self.dev.type == "cuda" and (self._free_memory() or 0) < int(1.5 * (1 << 30)))
        if getattr(cfg, "max_position_embeddings", 0) >= n + 8 and not _small_tight:
            # the longest state run as one forward, from the memory the graphs left: set first, so the long shapes warm
            # up the path a request of their length takes (one forward, not chunks). A lane keeps its backend's: with
            # the memory left after the other lanes' graphs, a long state ran in chunks in one lane, whole in another
            if not self._is_lane:
                self.one_forward = self._one_forward_tokens()
            root = [self.tok.pad_token_id] * n
            self.run_shared([([root + [5]], [[10, 11]])] + ([([root + [5, 6], root + [6, 5]], [[10, 11], [10, 11]])]
                                                             if self.shared else []))
            if self.gemma is not None and self.flex and self.shared:
                self._warm_pass2(n)
        if self.shared and self.fuse_merge and self._cascade_why is None:
            self._warm_cascade()

    def _warm_cascade(self):
        """Compile the cascade's merge (_merge_fused) at start-up, not in the first request that runs a cascade: on tiny
        rows, without padding and with (the log-sum-exp of the branch part comes as the kernel returns it, or scattered
        into a full-length one), the two layouts a cascade passes."""
        H, (Hkv, d) = self.model.config.num_attention_heads, self.kv_shape
        for seg in ([[0, 0, 1, 1]], [[0, 0, 1, 1], [0, 1, -1, -1]]):
            seg = np.array(seg)
            B, S = seg.shape
            q = torch.zeros((B, H, S, d), dtype=self._dtype, device=self.dev)
            k = torch.zeros((B, Hkv, S, d), dtype=self._dtype, device=self.dev)
            _cascade_varlen(q, k, k, k, k, _varlen_tree(seg, [[-1, -1]] * B, [S] * B, S, self._to_dev, True), 1.0)

    def lane(self):
        """A copy of this backend for basal-serve --deterministic --lanes N: it shares the weights, the tokenizer, the
        compiled forwards and the grid, and has its own graphs (captured here, in its own graph pool), key / value and
        output buffers and CUDA stream, so its calls run at the same time as the other lanes'. Under --deterministic a
        call is one request, whose shapes do not depend on other requests, and a graph replays the same kernels on any
        stream: N requests at once get the answers each gets alone. The grid is not refitted to the memory left (that
        would change shapes); afterwards neither lane captures (frozen: a missing graph runs eagerly)."""
        if self.dev.type != "cuda":
            raise ValueError("--lanes needs a CUDA GPU")
        if getattr(self, "u1a16_compact", False):
            # its W4A16 kernels keep one scratch buffer per GPU: lanes running at the same time would share it
            raise ValueError("--lanes: a physical W4A16 compact checkpoint is served by one lane; leave --lanes at 1")
        new = self._lane_copy()
        new.pool = torch.cuda.graph_pool_handle()
        # its own capture stream: cuBLAS keeps one workspace per handle and stream, and a graph keeps the workspace of
        # the stream it was captured on; on torch.cuda.graph's one default capture stream every lane's GEMMs shared
        # one workspace, so lanes replayed at once overwrote each other's partial sums (wrong answers on an H100, and
        # split-K kernels waiting forever on another lane's flags)
        new._capture_stream = self._own_stream()
        new._kv_buffers()
        if not (new.varloop_graph is not None and new.llama is None):  # (as __init__: a looped Gemma 4 model's
            new.warm()  # single-prompt units run forward_with_exit eagerly, and it captures nothing at start-up)
        self.frozen = new.frozen = True
        new.stream = self._own_stream()
        if self.stream is None:
            self.stream = self._own_stream()
        return new

    def _own_stream(self):
        """A CUDA stream for a lane that no other lane captures or runs on. torch.cuda.Stream draws from torch's pool
        of 32 streams per device, round robin: after 32 draws (the lanes' and anyone else's) it hands out a stream
        again, and two lanes captured on one stream would share its cuBLAS workspace once more (lane()). The capture
        streams and the lanes' own streams are kept apart here, torch.cuda.graph's default (the first backend's
        captures) included."""
        if self._lane_streams is None:
            first = [torch.cuda.graph.default_capture_stream, getattr(self, "_capture_stream", None), self.stream]
            self._lane_streams = {x.cuda_stream for x in first if x is not None}
        for _ in range(32):
            st = torch.cuda.Stream(self.dev)
            if st.cuda_stream not in self._lane_streams:
                self._lane_streams.add(st.cuda_stream)
                return st
        raise ValueError(f"--lanes: torch's pool of 32 CUDA streams has none left that another lane does not use "
                         f"({len(self._lane_streams)} in use); serve fewer lanes")

    def _lane_copy(self):
        """The copy lane() starts from: the weights, tokenizer, compiled forwards and grid shared; its own graphs, lock
        and the caches its calls fill. The fp32 head rows of _rows are written on the stream of the lane that first
        asks for them, so another lane, on its own stream, must not read them before that stream ran (an H100 with 4
        lanes answered NaN)."""
        new = copy.copy(self)
        new.graphs, new.pool, new._wrows = {}, None, {}
        new._out, new._side, new._deferred = None, None, None
        new._launch, new.frozen, new.stream, new._is_lane = threading.Lock(), False, None, True
        if self._staging is not None:
            from .llama_kernels import HostStaging
            new._staging = HostStaging(self.dev)
        return new

    def _warm_long_sfx(self):
        """Gemma 4: pass-2 graphs over the roots of the plain graphs longer than LENS (states of 3k-8k tokens: the
        questions of a multi-question request over them ran kernel by kernel, mini's GPU idle 11-13% of the time under
        load, nsys 20 Oct), rows x root within TOKEN_BUDGET, while the graph pool grows by at most PASS2_POOL."""
        r0 = torch.cuda.memory_reserved(self.dev) if self.dev.type == "cuda" else 0
        for L in (x for x in self.PLAIN_LENS if x > self.LENS[-1]):
            for b in (x for x in self.TREE_ROWS if x * L <= self.TOKEN_BUDGET):
                for S in self.SUFFIX_LENS:
                    if (self.dev.type == "cuda" and torch.cuda.memory_reserved(self.dev) - r0 > self.PASS2_POOL
                            or not self._room()):
                        return
                    self._measured(self._graph_sfx, b, S, L)

    def _warm_pass2(self, n):
        """Gemma 4: pass 2 without a graph calls one compiled flex_attention, which compiles anew for each shape class
        it has not seen (one row or several, fresh key / value buffers or the graphs', readout rows or all, a second
        size of a dimension makes it dynamic): 1.8-2.4 s each, under the launch lock, the first time a class came up
        under load (nsys, 20 Oct: 4-5 such stalls in the first multi-question run on mini and 1.1-max). The classes
        run here once: branched units of five 64-token branches over a root beyond the largest graph (fresh buffers)
        and over a root of the plain graphs (their buffers), one and two units per forward."""
        pad = self.tok.pad_token_id

        def unit(L):  # five branches of 64 tokens below an L-token root
            return ([[pad] * L + [5 + k] + [7] * 63 for k in range(5)], [[10, 11]] * 5)
        L = self.LENS[-1] + 64  # a root of the plain graphs (none on ultra, whose grid ends at LENS: _fit_grid)
        if L <= self.PLAIN_LENS[-1] and 2 * self._bucket(L, self.PLAIN_LENS) <= self.TOKEN_BUDGET:
            self.run_shared([unit(L)])
            self.run_shared([unit(L), unit(L)])
        self.run_shared([unit(n)])

    # -- helpers -------------------------------------------------------------------------------------------------
    def _bucket(self, n, xs):
        for x in xs:
            if n <= x:
                return x
        raise ValueError(f"too long: {n} > {xs[-1]}")

    def _chunks(self, lens, grid_lens=None, extra=None, rows=None):
        """Indices sorted by length, cut into chunks with padded size <= TOKEN_BUDGET (short: big batches); an item
        longer than the largest length of grid_lens (default LENS) is a chunk of its own. extra: a second length per
        item (pass 2 of branched units) whose rows x longest must also stay within the budget; rows: most per chunk."""
        grid_lens = grid_lens or self.LENS
        rows = min(rows or self.BATCHES[-1], self.BATCHES[-1])
        order = sorted(range(len(lens)), key=lambda k: lens[k])
        out, cur = [], []
        for k in order:
            nxt = cur + [k]
            if cur and (len(nxt) > rows or lens[k] > grid_lens[-1] or
                        self._bucket(len(nxt), self.BATCHES) * self._bucket(lens[k], grid_lens) > self.TOKEN_BUDGET or
                        extra is not None and len(nxt) * max(extra[j] for j in nxt) > self.TOKEN_BUDGET):
                out.append(cur); nxt = [k]
            cur = nxt
        return out + ([cur] if cur else [])

    def _to_dev(self, x):
        """Host array / tensor -> device through pinned memory, asynchronously (a copy from pageable memory would wait
        for every forward already queued)."""
        x = torch.from_numpy(x) if isinstance(x, np.ndarray) else x
        cuda = self.dev.type == "cuda" if isinstance(self.dev, torch.device) else torch.device(self.dev).type == "cuda"
        return x.pin_memory().to(self.dev, non_blocking=True) if cuda else x.to(self.dev)

    @torch.no_grad()
    def _forward(self, ids, kv=None, ro=None, twl=None, kv_only=False):
        """Plain causal forward; kv: per-layer (K, V) buffers [rows, kv heads, length, head dim] it fills (pass 1).
        Gemma 4 / LlamaGraph: uncompiled; ro [rows, R]: the readout positions -> [rows, R, D]; twl: two-way rows."""
        if self.gemma is not None:
            if self.gemma.host_tables:
                h_cpu, ple_cpu = self.gemma.gather_host_inputs(ids)
                pre = (h_cpu.to(self.dev, non_blocking=True),
                       ple_cpu.to(self.dev, non_blocking=True) if ple_cpu is not None else None)
                return self.gemma.forward(None, kv, ro, compiled=False, twl=twl, pre_emb=pre)
            return self.gemma.forward(ids, kv, ro, compiled=False, twl=twl)
        if self.llama is not None:
            return self.llama.forward(ids, kv, ro, compiled=False, twl=twl, kv_only=kv_only)
        if self.varloop_graph is not None:  # a looped Gemma 4 model (a looped Llama one is self.llama): never the base
            # model, which has no loop and ignores kv
            return self.varloop_graph.forward(ids, kv, ro, compiled=False, twl=twl, kv_only=kv_only)
        return self.model.model(input_ids=ids, use_cache=False, basal_kv=kv).last_hidden_state

    @torch.no_grad()
    def _forward_compact(self, ids, pos, cu, ro=None, cu_k=None, gather=None):
        """Compact rows: prompts packed back to back in one row [1, T] (positions from 0 per prompt, cu = cumulative
        token counts), each attending to itself only -> hidden states [1, T, D]. ro (--readout-layer on): the readout
        positions [R]; the last decoder layer then computes keys / values and attention for every position and the
        o_proj, MLP and final norm at the readout positions only -> [R, D]. cu_k / gather (--template-prefix on): the
        prompts continue the template prefix computed at start-up (see _varlen_attention)."""
        m = self.model.model
        if cu_k is not None:
            cu = (cu, cu_k, gather, self.template_kv)
        if ro is None:
            return m(input_ids=ids, position_ids=pos, use_cache=False, basal_cu=cu,
                     basal_varlen=self.compact_kernel).last_hidden_state
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        h = m.embed_tokens(ids)
        pe = m.rotary_emb(h, position_ids=pos)
        layers = m.layers[: m.config.num_hidden_layers]
        for layer in layers[:-1]:
            h = layer(h, attention_mask=None, position_embeddings=pe, position_ids=pos, past_key_values=None,
                      use_cache=False, basal_cu=cu, basal_varlen=self.compact_kernel)
        last, a = layers[-1], layers[-1].self_attn
        x = last.input_layernorm(h)
        if hasattr(a, "qkv_proj"):
            q, k, v = a.qkv_proj(x).split(a.qkv_sizes, -1)
        else:
            q, k, v = a.q_proj(x), a.k_proj(x), a.v_proj(x)
        shape = (*x.shape[:-1], -1, a.head_dim)
        q, k = apply_rotary_pos_emb(q.view(shape).transpose(1, 2), k.view(shape).transpose(1, 2), *pe)
        o = _varlen_attention(q, k, v.view(shape).transpose(1, 2), cu, a.scaling, a.layer_idx,
                              self.compact_kernel)[0, ro]  # [R, heads, d]
        h = h[0, ro] + a.o_proj(o.reshape(o.shape[0], -1))
        h = h + last.mlp(last.post_attention_layernorm(h))
        return m.norm(h)

    @torch.no_grad()
    def _forward_masked(self, ids, mask, pos):
        return self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state

    @torch.no_grad()
    def _forward_suffix(self, ids, mask, pos, prefix, ro=None, kv=None):
        """Pass 2: rows that continue computed prefixes (per-layer (K, V) [rows, kv heads, prefix length, head dim]);
        mask [rows, 1, length, prefix length + length] (Gemma 4 / LlamaGraph: a TreeMask)."""
        if self.gemma is not None:
            return self.gemma.forward_suffix(ids, mask, pos, prefix, ro, compiled=False, kv=kv)
        if self.llama is not None:
            return self.llama.forward_suffix(ids, mask, pos, prefix, ro, compiled=False, kv=kv)
        if self.varloop_graph is not None:  # a looped Gemma 4 model: its own pass 2 (a dense mask), as _forward
            return self.varloop_graph.forward_suffix(ids, mask, pos, prefix, ro, compiled=False, kv=kv)
        return self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                                basal_prefix=prefix, basal_kv=kv).last_hidden_state

    @torch.no_grad()
    def _forward_cascade(self, ids, pos, prefix, tree):
        """Pass 2 as a cascade (_cascade_varlen): ids / pos [rows, length] host arrays, prefix: the roots' per-layer
        (K, V) [rows, kv heads, Lk, head dim], tree: _varlen_tree of the rows -> hidden states [rows, length, D]."""
        return self.model.model(input_ids=self._to_dev(ids), position_ids=self._to_dev(pos), use_cache=False,
                                basal_prefix=prefix, basal_tree=tree).last_hidden_state

    def _cascades(self, n):
        """Whether a pass 2 without a graph whose longest row has n tokens runs as a cascade (_cascade_varlen):
        CASCADE_TOKENS or more, where _cascade_why has no objection."""
        return n >= self.CASCADE_TOKENS and self._cascade_why is None

    @functools.cached_property
    def _cascade_why(self):
        """None if pass 2 can run as a cascade here, else why not: CUDA, a Llama-style model with attention layers
        only (attention_only; the CPU flash op that cascade_ok also asks for plays no part here), torch's varlen
        attention with grouped-query heads and per-sequence key counts in this dtype, the transformers forward (not
        --lean, which has its own pass 2). The key counts are asked of the varlen_attn wrapper, as before: torch 2.11's
        has none, so the cascade, whose answers differ from the dense pass 2's in rounding, stays off there (its op
        would take them; compact rows call it directly, torch_varlen_available)."""
        if self.dev.type != "cuda" or self.gemma is not None or self.lean is not None:
            return "CUDA graph engine, Llama, without --lean"
        if self.llama is not None or self.varloop_graph is not None:  # (_forward_cascade is the transformers forward,
            # which these engines do not install basal's attention in: it would drop the roots' keys / values)
            return "LlamaGraph and looped models run their own pass 2"
        if not attention_only(self.model.config):
            return "sliding-window or linear-attention layers"
        why = torch_varlen_available(self._dtype)
        if why is None:
            import inspect
            try:
                from torch.nn.attention.varlen import varlen_attn
            except ImportError:
                return "needs torch with torch.nn.attention.varlen"
            if "seqused_k" not in inspect.signature(varlen_attn).parameters:
                why = "this torch's varlen_attn has no seqused_k"
        return why

    one_forward = 0  # tokens of the longest state run as one forward (_one_forward_tokens; 0: every one in chunks)
    # of the free memory after warm-up a state beyond the largest graph may take in one forward (else in chunks; one
    # that runs out of memory anyway is redone in chunks): ultra on an 80 GB H100 has 8-12 GB free after warm-up, and
    # one forward of 32k tokens ran in one start-up and out of memory in another (20 Oct): at the edge, so chunked
    ONE_FORWARD_SHARE = 0.5
    # with --graph-memory-gb N: the share of N counted as free after warm-up, so the limit follows N alone (the warm-up's
    # own use, measured, moved it by ~200 tokens between two servers with the same N; ultra in fp8, N = 10: 0.81 free)
    ONE_FORWARD_PINNED = 0.75

    def _one_forward_tokens(self):
        """The longest prompt or state beyond the largest graph that runs as one forward (2.3.0's path, the fastest);
        longer ones are prefilled in chunks (_continue). From the free memory after warm-up (with --graph-memory-gb N:
        ONE_FORWARD_PINNED x N, the same on every GPU) and an estimate of one forward's memory per token: the MLP's
        gate / up rows, a few hidden-size rows, and the keys / values a root keeps (Gemma 4: its global layers; sliding
        layers keep their window). Ultra: 32k tokens on an 80 GB H100."""
        if self.dev.type != "cuda":
            return 1 << 30
        cfg = (self.gemma.cfg if self.gemma is not None
               else self.varloop_graph.cfg if self.varloop_graph is not None else self.model.config)
        b = self._dtype.itemsize
        kept = self.gemma.kv_lens(1 << 30) if self.gemma is not None else [1 << 30] * len(self.kv_shapes)
        kv = sum(2 * H * D * b for (H, D), t in zip(self.kv_shapes, kept) if t >= 1 << 30)
        per = (2 * cfg.intermediate_size + 4 * cfg.hidden_size) * b + kv
        free = self._free_memory() if self.graph_memory is None else int(self.ONE_FORWARD_PINNED * self.graph_memory)
        n = int(self.ONE_FORWARD_SHARE * free / per)
        print(f"basal: states beyond {n} tokens are prefilled in chunks of {self.CHUNK}", flush=True)
        return n

    CHUNK = 2048  # tokens per forward of a long state (and of a state's new part over a cached one): _continue

    @torch.no_grad()
    def _continue(self, tokens, prefix=None, m=0):
        """tokens[m:] at positions m.. over prefix (per own layer (K, V) [kv heads, length, head size] of tokens[:m];
        Gemma 4's sliding layers may hold its last tokens only) in forwards of at most CHUNK tokens, each over the keys
        and values before it, so the activations scale with the chunk, not the state (basal-omni-1.0-ultra's
        76k-token states ran out of memory as one forward on an 80 GB H100, 20 Oct). The keys / values go into
        buffers allocated once: the whole length for layers that keep every token, window + MARGIN + CHUNK for
        Gemma 4's sliding layers (no copy of the growing prefix per chunk) -> (per own layer (K, V) [kv heads,
        length, head size] of all of tokens, sliding layers their last window + MARGIN (kv_lens); the hidden state of
        the last token [D]). Uncompiled, as beyond the largest graph."""
        dt, L, h = self._dtype, len(tokens), None
        keep = self.gemma.kv_lens(L) if self.gemma is not None else [L] * len(self.kv_shapes)
        full = [t >= L for t in keep]
        bufs, cur = [], []  # per layer: (K, V) [1, kv heads, room, d]; tokens held (positions s - cur .. s - 1)
        for (H, D), t, f, pre in zip(self.kv_shapes, keep, full, prefix or [None] * len(keep)):
            room = L if f else min(L, t + self.CHUNK)
            kb = torch.empty((1, H, room, D), dtype=dt, device=self.dev)
            vb = torch.empty((1, H, room, D), dtype=dt, device=self.dev)
            c = 0
            if pre is not None:
                c = min(pre[0].shape[1], m if f else t)
                kb[0, :, :c].copy_(pre[0][:, pre[0].shape[1] - c:])
                vb[0, :, :c].copy_(pre[1][:, pre[1].shape[1] - c:])
            bufs.append((kb, vb))
            cur.append(c)
        for s in range(m, L, self.CHUNK):
            e = min(L, s + self.CHUNK)
            n = e - s
            ids = self._to_dev(torch.tensor([tokens[s:e]]))
            ro = self._to_dev(torch.tensor([[n - 1]])) if self.gemma is not None or self.llama is not None else None
            out_kv = [(kb[:, :, c: c + n], vb[:, :, c: c + n]) for (kb, vb), c in zip(bufs, cur)]
            if s == 0:  # from position 0: a plain causal forward
                out = self._forward(ids, out_kv, ro)
            else:  # the chunk as one block of a trie over the keys / values before it: positions continue from s
                pos = self._to_dev(torch.arange(s, e)[None])
                if self.flex and (self.gemma is not None or self.llama is not None):  # (LlamaGraph: a TreeMask only)
                    mask = self._tree_mask(np.zeros((1, n), dtype=np.int64), [[-1]], [s], n)
                else:
                    m2 = self._mask_from_seg(self._to_dev(torch.zeros((1, n), dtype=torch.long)), [[-1]])
                    mask = torch.cat([torch.zeros((1, 1, n, s), dtype=m2.dtype, device=self.dev), m2], -1)
                pre = [(kb[:, :, :c], vb[:, :, :c]) for (kb, vb), c in zip(bufs, cur)]
                out = self._forward_suffix(ids, mask, pos, pre, ro, kv=out_kv)
            h = out[0, -1]
            for i, ((kb, vb), c, t, f) in enumerate(zip(bufs, cur, keep, full)):
                c += n
                if not f and c > t:  # a sliding layer: its last t tokens to the front
                    kb[:, :, :t] = kb[:, :, c - t: c].clone()
                    vb[:, :, :t] = vb[:, :, c - t: c].clone()
                    c = t
                cur[i] = c
        if self.dev.type == "cuda" and L - m > self.CHUNK:  # the allocator's blocks of a long state back to the GPU
            torch.cuda.empty_cache()  # (after one 32k-token ultra request the next ones ran out of memory)
        # (layers that hold less than their room copied out of it, sliding layers: what the state cache holds is what
        # it counts)
        return [(kb[0, :, :c], vb[0, :, :c]) if c == kb.shape[2] else (kb[0, :, :c].clone(), vb[0, :, :c].clone())
                for (kb, vb), c in zip(bufs, cur)], h

    def _usable(self, kv, m, n):
        """The common prefix m of a cached state of n tokens that its keys / values can continue (0: none): Gemma 4's
        sliding layers of a long state hold its last tokens only, which must reach a window back from m."""
        if self.gemma is None:
            return m
        types = getattr(self.gemma, "types", None)
        sw_len = None
        for i, (k, v) in enumerate(kv):
            if k.shape[1] != v.shape[1]:
                return 0
            if types is not None and i < len(types) and types[i] == "sliding_attention":
                if sw_len is None:
                    sw_len = k.shape[1]
                elif k.shape[1] != sw_len:
                    return 0
            if n - k.shape[1] > max(0, m - self.gemma.window):
                return 0
        return m

    def _extend_states(self, units, keys, hits):
        """Incremental states: a unit whose state (root) is not cached but begins with a cached state's first m tokens
        (a growing agent trace or chat history, or an edited one up to the edit) computes only tokens m.. over that
        state's keys / values (_continue); the result is cached, replacing the old entry when it extends it to its
        end, and used as a hit."""
        if not keys or self.state_cache is None or self.state_cache_match == "whole":
            return
        for k, key in enumerate(keys):
            if key is None or k in hits or self._reads_root(units[k][0]):  # (the last: it runs pass 1, _cache_keys)
                continue
            pk = units[k][0]
            root = list(pk[0][: pk[2].index(1)])
            usable = self._usable if self.gemma is not None else None
            if self.pb:  # a prefix read both ways: its keys depend on every token of it, so it neither continues a
                # cached state nor is continued; only states longer than max_prefix (read one way) take part
                mp = self.pb["max_prefix"]
                if getattr(pk, "bidir", 0) or len(root) <= mp:
                    continue
                usable = lambda kv, m, n, mp=mp: n > mp and self._usable(kv, m, n)  # noqa: E731
            # (a prefix hit counted for an entry that is continued only: one the root ends inside is not)
            found = self.state_cache.longest(root, usable, use=lambda old, key=key: old == key)
            if found is None:
                continue
            old, kv, m, n = found
            if old == key:  # cached by an earlier unit of this call
                hits[k] = kv
                continue
            if m < self.state_cache.BLOCK or m >= len(root):
                continue
            self.state_cache.prefix_hit()
            prefix = []
            for (ck, cv), t in zip(kv, self.gemma.kv_lens(n) if self.gemma is not None else [n] * len(kv)):
                o = n - ck.shape[1]  # position of the entry's first stored token (sliding layers of a long state)
                prefix.append((ck[:, : m - o], cv[:, : m - o]))
            # --state-cache-lock on: the continuation (uncompiled) not beside the other call's forwards, as
            # GDNGraphBackend's always is. It removed a rare HTTP 500 (a torch.compile in one thread failed the other's
            # compiled calls, "FX to symbolically trace") that compiled_calls_beside_compiles now fixes without a
            # lock; off by default: it cost ~8% of the requests per second at 8 clients (basal-omni-1.0-max, H100)
            with self._launch if self.state_cache_lock else nullcontext():
                new, _ = self._continue(root, prefix, m)
            self.state_cache.put(key, new, tokens=root, replaces=old if m == n else None)
            hits[k] = new

    @torch.no_grad()
    def _forward_layered(self, ids, kv=None, between=None, step=None, twl=None):
        """The plain causal forward (`_forward`, uncompiled) one decoder layer at a time, calling between(i) before
        layer i (the long lane gives the GPU to the main lane there): the transformers model's own loop, the same
        modules with the same arguments, so the same result. step: run each layer as step(layer, hidden states, mask,
        rotary embeddings, positions, this layer's (K, V)) (_layer_call compiled: --compile-scope layer). Gemma 4: its
        own forward, uncompiled; twl: the rows' last tokens read both ways (Gemma4Graph.forward)."""
        if self.gemma is not None:
            return self.gemma.forward(ids, kv, between=between, compiled=False, twl=twl)
        if self.llama is not None:
            return self.llama.forward(ids, kv, between=between, compiled=False, twl=twl)
        from transformers.masking_utils import create_causal_mask
        m = self.model.model
        h = m.embed_tokens(ids)
        pos = torch.arange(h.shape[1], device=h.device)[None]
        mask = create_causal_mask(config=m.config, inputs_embeds=h, attention_mask=None, past_key_values=None,
                                  position_ids=pos)
        pe = m.rotary_emb(h, position_ids=pos)
        for i, layer in enumerate(m.layers[: m.config.num_hidden_layers]):
            if between is not None:
                between(i)
            if step is not None:
                h = step(layer, h, mask, pe, pos, None if kv is None else kv[i])
            else:
                h = layer(h, attention_mask=mask, position_embeddings=pe, position_ids=pos, past_key_values=None,
                          use_cache=False, basal_kv=kv)
        return m.norm(h)

    def _forward_by_layer(self, ids, kv=None, ro=None):
        """The plain causal forward with each decoder layer compiled (--compile-scope layer): the same transformers
        layers as the model compiled as a whole, one compiled layer function for every layer and shape, so start-up
        compiles one layer instead of the whole model; the loop, the embeddings and the final norm stay uncompiled."""
        return self._forward_layered(ids, kv, step=self._layer_step)

    def _capture(self, key, fn, *static):
        """Warm fn up (or not: _needs_warm_up) and capture it as graph `key`; in warm() the capture waits for
        _capture_deferred, and a key already waiting is not warmed up again (with --prefix-cache the two pass-2
        families share some shapes)."""
        if self._deferred is not None:
            if key not in self._deferred:
                if self._needs_warm_up(key):
                    self._warm_up(fn, static)
                else:
                    self._cold.add(key)
                self._deferred[key] = (fn, static)
            return None
        # (a lane: a capture would collide with the other lanes' work on the GPU; capture_blocker: the forward reads
        # on the host, which a capture cannot do. The forward runs eagerly, kept for the shape; its first run one lane
        # at a time, as torch.compile is not thread-safe)
        if self.frozen or self.capture_blocker:
            with self._eager_lock:
                eager = _EagerGraph(fn, static)
            self.graphs[key] = (eager, *static, eager.out)
            return self.graphs[key]
        self._warm_up(fn, static)
        return self._record(key, fn, static)

    def _warm_up(self, fn, static):
        """One call of fn on the side stream before its capture: what a capture cannot do happens at a forward's first
        call (torch.compile compiles, or recompiles for a shape its guards reject; cuBLAS sets up its handle and
        workspace; Triton loads its kernels). The second and third calls (plain graphs 3, pass-2 graphs 2 before) ran
        the same kernels again and only took start-up time: RTX 4060 Ti, 22 Oct, warm() 468 -> 323 s on basal-2.0-mini
        and 1,094 -> 680 s on basal-2.0-4.5B, the probabilities bit-identical (420 readouts each)."""
        if self._side is None:
            self._side = torch.cuda.Stream()
        st = self._side; st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn(*static)
        torch.cuda.current_stream().wait_stream(st)

    def _needs_warm_up(self, key):
        """Whether warm() calls graph `key`'s forward once before its capture. What only a first call does (Dynamo
        compiles, Inductor tunes, cuBLAS and Triton set up) happens at a family's first shapes: the forwards are
        compiled with dynamic shapes, specialised only for one row, so the plain forward compiles twice at its first
        length (one row, then more) and the compact forward once; pass 2 runs uncompiled. Warmed up, in the grid's order
        as before: plain shapes of the first two lengths, compact shapes of the first two, pass-2 shapes of every
        (rows, branch length) at their first root length. The others are captured without a warm-up call, which only
        ran the same kernels once more (_record_cold). Every shape is warmed up for Gemma 4 (flex attention compiled per
        shape class; the two-way, prefix-bidirectional and dual models are Gemma 4) and where COLD_CAPTURE is off
        (Qwen3.5: fla tunes per shape at first launch; fast-exit)."""
        if not self.COLD_CAPTURE or self.gemma is not None:
            return True
        if self._warmed is None:
            self._warmed = {}
        if key[0] == "x":
            fam, shape, keep = ("x", key[1], key[2]), key[3], 1
        elif key[0] == "lf":
            fam, shape, keep = ("lf", key[2], key[1] >= 1024), key[1], 2
        else:
            fam, shape, keep = key[0], key[-1], 2
        seen = self._warmed.setdefault(fam, [])
        if shape in seen or len(seen) < keep:
            if shape not in seen:
                seen.append(shape)
            return True
        return False

    def _record(self, key, fn, static):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, stream=getattr(self, "_capture_stream", None)):  # (None: torch's)
            out = fn(*static)
        self.graphs[key] = (g, *static, out)
        return self.graphs[key]

    def _record_cold(self, key, fn, static):
        """_record of a shape whose forward has not run before, under fail_on_recompile: a compiled forward that would
        compile again for it raises inside the capture (a RuntimeError) instead of compiling there, as does what else a
        capture cannot do (CUDA's capture errors) -> _ColdCaptureFailed, which _capture_deferred answers with the
        warm-up of before. Running out of memory, which a warm-up cannot help, and errors of other kinds are raised as
        before."""
        try:
            with torch.compiler.set_stance("fail_on_recompile"):
                return self._record(key, fn, static)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError as e:
            self.graphs.pop(key, None)
            raise _ColdCaptureFailed(key, f"{type(e).__name__}: {str(e)[:120]}") from e

    def _cold_line(self):
        """warm(): one start-up line of how the graphs were captured: how many without a warm-up call
        (_needs_warm_up), or that a shape needed one after all, so the start fell back to the warm-up of every shape
        (_capture_deferred). None when every graph was warmed up anyway (Gemma 4, Qwen3.5, fast-exit)."""
        cold = sum(1 for k in self._cold or () if k in self.graphs)
        if self.cold_retries:
            print(f"basal: {len(self.graphs)} CUDA graphs captured after the warm-up of every shape: a shape captured "
                  "without a warm-up call needed one, so this start fell back to the slower start-up of before",
                  flush=True)
        elif cold:
            print(f"basal: {len(self.graphs)} CUDA graphs captured, {cold} of them without a warm-up call", flush=True)

    def _capture_deferred(self):
        """warm(): capture the graphs warmed up so far, the one with the most tokens first. Every graph's memory stays
        in the shared pool; what a graph frees at the end of its capture, a later capture reuses, but only in blocks no
        larger than the freed ones, so captured from the smallest up (the grid's order: compact graphs of 16, 32, ...
        12,288 tokens) each larger graph allocated new blocks and the pool grew to many times the largest graph's
        working set. torch.compile still sees the shapes in the grid's order (the warm-up calls in _capture), so the
        compiled kernels are those of capturing in that order. RTX 4090, basal-2.0-mini, --batches compact, 21 Oct:
        graph pool 9.0 -> 1.0 GiB, 17.6 -> 9.4 GB after warm-up, the probabilities bit-identical.

        The pass-2 graphs come last, the smallest (the commonest shapes) first, and only while PASS2_RESERVE of GPU
        memory stays free after the capture (_room: free memory less what the last capture took): each keeps 10-20 MB
        outside the pool for its kernels (basal-2.0-mini / 4.5B, RTX 4090), 264 of them about 5 GB on basal-2.0-4.5B,
        which therefore did not start on a 16 GB card. A pass 2 without its graph runs uncompiled, as one beyond the
        grid does (_tree_hidden); the plain and compact graphs, which a forward cannot do without, are all captured.

        The shapes past a family's first ones are captured without a warm-up call, under fail_on_recompile
        (_record_cold). If one of them needs a compile after all, a compile there would see that shape instead of the
        one the grid's order showed first, and Inductor would generate other kernels for every later shape (other last
        bits: basal-2.0-mini on an RTX PRO 6000, a test tree that warmed up one plain shape only, 0 of 12,224 readouts
        identical to the warm-up of every shape). So the first such failure falls back to the warm-up of before: the
        graphs captured so far are dropped (their memory back to the pool), every shape not warmed up yet is warmed up
        in the grid's order (each compiled forward then sees its shapes in the order it saw them before, so it compiles
        where it did before), and every graph is captured again, as before."""
        deferred, self._deferred = self._deferred, None
        cold = set(self._cold or ())
        try:
            self._capture_all(deferred, cold)
        except _ColdCaptureFailed as e:
            for key in deferred:
                self.graphs.pop(key, None)
            gc.collect()  # the dropped graphs' memory back to the allocator, and the pool's blocks back to the GPU,
            if self.dev.type == "cuda":  # before the warm-ups: the peak stays the warm-up of before's (a 16 GB card)
                torch.cuda.empty_cache()
            self.cold_retries += 1
            print(f"basal: graph {e.key} needed a warm-up call ({e.why}): every shape is warmed up as before and the "
                  "graphs are captured again", flush=True)
            for key, (fn, static) in deferred.items():  # (in the order they were asked for: the grid's)
                if key in cold:
                    self._warm_up(fn, static)
            self._capture_all(deferred, ())

    def _capture_all(self, deferred, cold):
        """_capture_deferred's captures: the plain and compact graphs the most tokens first, then the pass-2 graphs the
        smallest first while _room; the keys in `cold` without a warm-up call before (_record_cold)."""
        def rec(key):
            self._measured(self._record_cold if key in cold else self._record, key, *deferred[key])
        keys = sorted(deferred, key=_graph_tokens, reverse=True)
        for key in (k for k in keys if k[0] != "x"):
            rec(key)
        pass2 = [k for k in reversed(keys) if k[0] == "x"]
        if pass2 and self.dev.type == "cuda":
            torch.cuda.empty_cache()  # (blocks the warm-up calls left cached are no graph's)
        for n, key in enumerate(pass2):
            if not self._room():
                print(f"basal: {n} of {len(pass2)} pass-2 graphs captured, {self.PASS2_RESERVE >> 20} MiB of GPU "
                      "memory kept free; the other shapes run pass 2 without a graph", flush=True)
                break
            rec(key)

    _capture_cost = 0  # the GPU memory the last measured capture took (_measured): the estimate for the next one

    def _room(self):
        """Whether one more pass-2 graph fits: the free GPU memory less what the last capture took stays at or above
        PASS2_RESERVE (always off CUDA)."""
        free = self._free_memory()
        return free is None or free - self._capture_cost >= self.PASS2_RESERVE

    def _measured(self, capture, *args):
        """capture(*args), keeping the GPU memory it took as _capture_cost."""
        before = self._free_memory()
        capture(*args)
        if before is not None:
            self._capture_cost = max(before - self._free_memory(), 0)

    def _free_memory(self):
        """Free GPU memory in bytes as the shape decisions see it (None off CUDA: no budget): with --graph-memory-gb,
        less what was free beyond it after the weights (_pin_memory). Also respects set_per_process_memory_fraction."""
        if self.dev.type != "cuda":
            return None
        phys_free = torch.cuda.mem_get_info(self.dev)[0] - self._memory_offset
        eff = effective_vram_bytes(self.dev)
        if eff is not None:
            cap_free = max(0, eff - torch.cuda.memory_allocated(self.dev))
            return min(phys_free, cap_free)
        return phys_free

    graph_memory = None  # --graph-memory-gb in bytes: the free GPU memory after the weights the graph shapes are sized
    _memory_offset = 0   # for instead of the measured one; the offset: the measured free memory beyond it (_pin_memory)

    def _pin_memory(self):
        """--graph-memory-gb: the grid (_fit_grid), the pass-2 graphs captured (_room) and the long-state one-forward
        limit (_one_forward_tokens: from graph_memory alone) follow graph_memory instead of the free memory measured at
        start-up, so two GPUs
        with different free memory run the same graph shapes, and give bit-identical answers, when both take the same
        value. (By default a 48 GB card runs smaller shapes than an 80 GB one, whose answers differ in the last bits:
        H100, basal-omni ultra in FP8 under a 32 GB ballast, 1,216 of 1,700 rows identical, 26 Oct.) Measured once,
        after the weights and with the allocator's unused blocks released; less free memory than that is refused."""
        if self.graph_memory is None or self.dev.type != "cuda":
            return
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(self.dev)[0]
        if free < self.graph_memory:
            raise ValueError(f"--graph-memory-gb {self.graph_memory / 2 ** 30:g}: only {free / 2 ** 30:.1f} GiB of GPU "
                             "memory are free after the weights; give at most that")
        self._memory_offset = free - self.graph_memory
        print(f"basal: graph shapes sized for {self.graph_memory / 2 ** 30:g} GiB of free GPU memory "
              f"(--graph-memory-gb; {free / 2 ** 30:.1f} GiB free after the weights)", flush=True)

    def shapes(self):
        """The graph shapes this engine runs: the grid, the graphs per kind ("p" plain, "c" compact, "x" pass 2) and
        a hash of their keys, the one-forward limit. Two engines with the same shapes run the same kernels."""
        keys = sorted(repr(k) for k in self.graphs)
        kinds = {}
        for k in self.graphs:
            kinds[k[0]] = kinds.get(k[0], 0) + 1
        h = hashlib.sha256("\n".join(keys).encode()).hexdigest()[:12]
        return dict(token_budget=self.TOKEN_BUDGET, plain=self.PLAIN_LENS[-1], lens=self.LENS[-1],
                    compact=self.COMPACT_LENS[-1] if self.compact else None, graphs=kinds, hash=h,
                    one_forward=self.one_forward)

    def _shape_line(self):
        """With --graph-memory-gb: one start-up line of the shapes (compare two servers' lines)."""
        if self.graph_memory is not None:
            print(f"basal: graph shapes {json.dumps(self.shapes(), sort_keys=True)}", flush=True)

    def _graph(self, b, L):
        """Plain graph (b rows, length L): (graph, ids, kv buffers or None, hidden states [b, L, D]); Gemma 4: (graph,
        ids, kv buffers or None, readout position of every row [b, 1], hidden states there [b, 1, D]).
        When Gemma 4 runs with host-side tables, captures on shared static (h_raw, ple_raw) GPU input views instead
        of token ids so the host table lookup runs outside the CUDA graph."""
        key = ("p", b, L)
        if key in self.graphs:
            return self.graphs[key]
        if self.gemma is not None and self.gemma.host_tables:
            h_in = self._host_emb_buf[: b * L].view(b, L, -1)
            ple_in = self._host_ple_buf[: b * L].view(b, L, -1) if self._host_ple_buf is not None else None
            ro = torch.zeros((b, 1), dtype=torch.long, device=self.dev)
            eng = self.gemma
            if self.two_way or self.pb:
                twl = torch.full((b,), -1, dtype=torch.long, device=self.dev)
                return self._capture(key, lambda h, p, kv, r, w: eng.forward(None, kv, r, twl=w, pre_emb=(h, p)),
                                     h_in, ple_in, self._kv_views(b, L), ro, twl)
            return self._capture(key, lambda h, p, kv, r: eng.forward(None, kv, r, pre_emb=(h, p)),
                                 h_in, ple_in, self._kv_views(b, L), ro)
        ids = torch.full((b, L), self.tok.pad_token_id, dtype=torch.long, device=self.dev)
        if self.gemma is not None or self.llama is not None or self.varloop_graph is not None:
            ro = torch.zeros((b, 1), dtype=torch.long, device=self.dev)
            eng = self.gemma if self.gemma is not None else (self.llama if self.llama is not None else self.varloop_graph)
            if self.two_way or self.pb:  # and each row's last token read both ways (_Rows.twl), else -1
                twl = torch.full((b,), -1, dtype=torch.long, device=self.dev)
                return self._capture(key, lambda i, kv, r, w: eng.forward(i, kv, r, twl=w), ids,
                                     self._kv_views(b, L), ro, twl)
            return self._capture(key, self.fwd, ids, self._kv_views(b, L), ro)
        out = self._shared_out("plain", max(b * L for b, L in self.grid(self.PLAIN_LENS)) * self._hidden_size,
                               self._dtype)[: b * L * self._hidden_size].view(b, L, -1)
        fwd = self.fwd

        def plain(i, kv):  # the output in the buffer every plain graph shares (_shared_out)
            return _copy_same(out, fwd(i, kv))
        return self._capture(key, plain, ids, self._kv_views(b, L))

    def _graph_c(self, T):
        """Compact graph of T tokens: (graph, ids, positions, cumulative counts, hidden states)."""
        key = ("c", T)
        if key in self.graphs:
            return self.graphs[key]
        ids = torch.full((1, T), self.tok.pad_token_id, dtype=torch.long, device=self.dev)
        pos = torch.arange(T, device=self.dev)[None].contiguous()
        cu = torch.full((self.COMPACT_SEQS + 2,), T, dtype=torch.int32, device=self.dev)
        cu[0] = 0
        # readout positions: one per prompt (duplicates share it), the rest point at 0
        ro = torch.zeros(self.COMPACT_SEQS, dtype=torch.long, device=self.dev) if self.readout_layer else None
        if self.template:  # key counts and the gather of prefix + own keys / values (no prompt continues a prefix)
            cu_k = cu.clone()
            gather = torch.zeros(T + self.COMPACT_SEQS * self.template_max, dtype=torch.long, device=self.dev)
            gather[:T] = self.template_tokens + torch.arange(T, device=self.dev)
            return self._capture(key, self._compact_out(T, ro), ids, pos, cu, ro, cu_k, gather)
        return self._capture(key, self._compact_out(T, ro), ids, pos, cu, *([ro] if ro is not None else []))

    def _compact_out(self, T, ro):
        """The compact forward of T tokens, its hidden states [1, T, D] in the buffer every compact graph shares
        (_shared_out; 104 graphs of up to 12,288 tokens kept 0.8 GB on basal-2.0-mini). With readout positions it
        returns [COMPACT_SEQS, D] (a few KB per graph) as it is."""
        if ro is not None or self.gemma is not None:
            return self.fwd_c
        D = self._hidden_size
        out = self._shared_out("compact", max(self.COMPACT_LENS) * D, self._dtype)[: T * D].view(1, T, D)
        fwd = self.fwd_c

        def compact(*s):
            return _copy_same(out, fwd(*s))
        return compact

    def _graph_sfx(self, b, S, L):
        """Pass-2 graph (b rows of S tokens over root keys / values of length L, the layout of the plain graphs):
        (graph, ids, mask, positions, kv, hidden states)."""
        key = ("x", b, S, L)
        if key in self.graphs:
            return self.graphs[key]
        ids = torch.full((b, S), self.tok.pad_token_id, dtype=torch.long, device=self.dev)
        pos = torch.arange(L, L + S, device=self.dev)[None].expand(b, S).contiguous()
        if self._max_pos:  # (the capture's positions, replaced before every replay: within the RoPE tables' rows, as
            pos = pos.clamp(max=self._max_pos - 1)  # _tree_hidden keeps the padding's)
        dt = self._dtype
        if self.flex:
            from .lean import TreeMask
            mask = TreeMask(torch.zeros(b, dtype=torch.long, device=self.dev),
                            torch.full((b, S), S, dtype=torch.long, device=self.dev),
                            torch.zeros((b, S + 1, S + 1), dtype=torch.bool, device=self.dev))
        elif self.gemma is not None:
            mask = torch.zeros((b, 1, S, L + S), dtype=dt, device=self.dev)
        else:  # the mask is written whole before every replay: one buffer for every pass-2 graph (_shared_out)
            mask = self._shared_out("pass2 mask", self._pass2_max(lambda b, S, L: b * S * (L + S)), dt)[
                : b * S * (L + S)].view(b, 1, S, L + S)
        if self.gemma is not None or self.flex:
            return self._capture(key, self.fwd_sfx, ids, mask, pos, self._kv_views(b, L))
        out = self._shared_out("pass2", self._pass2_max(lambda b, S, L: b * S) * self._hidden_size, dt)[
            : b * S * self._hidden_size].view(b, S, -1)
        fwd = self.fwd_sfx

        def suffix(i, m, p, kv):
            return _copy_same(out, fwd(i, m, p, kv))
        return self._capture(key, suffix, ids, mask, pos, self._kv_views(b, L))

    @functools.cached_property
    def _max_pos(self):
        """The model's context in positions (max_position_embeddings): the rows of the RoPE tables of LlamaGraph, the
        lean layer and the looped Llama graph; None when the config has none."""
        cfg = self.model.config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        return getattr(cfg, "max_position_embeddings", None)

    @property
    def _hidden_size(self):
        if self.varloop_graph is not None:
            return self.varloop_graph.cfg.hidden_size
        return self.model.config.hidden_size

    def _pass2_max(self, size):
        """The largest size(b, S, L) over the pass-2 graphs warm captures (Llama)."""
        shapes = [(b, S, L) for b in self.TREE_ROWS for L in self.LENS for S in self.SUFFIX_LENS
                  if b * S <= self.TOKEN_BUDGET and self._pass2_ok(b, L)]
        if self.prefix:
            shapes += [(b, S, L) for L in self.LENS if L <= self.PREFIX_ROOT for S in self.PREFIX_SFX
                       for b in self.PREFIX_ROWS if b * S <= self.TOKEN_BUDGET]
        return max(size(*s) for s in shapes)

    def _tree_mask(self, seg, parents, roots, S):
        """The trie of pass-2 rows as a TreeMask (basal/lean.py): root tokens per row, block per token (S: padding),
        ancestors per block."""
        from .lean import TreeMask
        anc = np.zeros((len(parents), S + 1, S + 1), dtype=bool)
        for r, par in enumerate(parents):
            if par:
                anc[r, : len(par), : len(par)] = self._ancestors([par], len(par))[0]
        s = np.where(seg >= 0, seg, S)
        return TreeMask(self._to_dev(torch.tensor(roots)), self._to_dev(torch.from_numpy(s)),
                        self._to_dev(torch.from_numpy(anc)))

    @staticmethod
    def _ancestors(parents, NB):
        """Per row, anc[k, j] = block j is block k or one of its ancestors; index NB - 1 is padding (sees nothing)."""
        anc = np.zeros((len(parents), NB, NB), dtype=bool)
        for r, par in enumerate(parents):
            a = anc[r]
            for k, pk in enumerate(par):  # parents precede children (depth-first order)
                if pk >= 0:
                    a[k] = a[pk]
                a[k, k] = True
        return anc

    def _mask_from_seg(self, seg, parents=None):
        """seg [b, L]: block id of every token, -1 = padding; parents: per row, the parent block of every block (-1 =
        root). A token sees earlier tokens of its own block and all tokens of its ancestor blocks (the prefix trie of
        the prompts), so every readout equals a separate forward of its own prompt. Without parents: block 0 is the
        shared prefix of all other blocks. -> additive 4D mask [b, 1, L, L]."""
        b, L = seg.shape
        if parents is None:
            nb = int(seg.max()) + 1
            parents = [[-1] + [0] * (nb - 1)] * b
        NB = max(map(len, parents)) + 1  # last index: padding, sees nothing
        anc = self._to_dev(self._ancestors(parents, NB))
        s = torch.where(seg >= 0, seg, NB - 1)
        allow = anc[torch.arange(b, device=seg.device)[:, None, None], s[:, :, None], s[:, None, :]]
        allow &= torch.ones(L, L, dtype=torch.bool, device=seg.device).tril()[None]
        allow |= torch.eye(L, dtype=torch.bool, device=seg.device)[None]
        dt = next(self.model.parameters()).dtype
        return torch.where(allow, 0.0, float("-inf")).to(dt)[:, None]

    @staticmethod
    def _pack(toks, cut=None):
        """Token lists of one group -> (ids, positions, block ids, readout positions, block parents): the compressed
        prefix trie of the prompts, flattened depth-first. Shared prefixes (the state for all questions, a question's
        text for its option orders) are computed once; positions are each token's index in its own prompt. cut: the
        root block ends after this many tokens (the state prefix of a request, the unit of the state cache) when every
        prompt is longer."""
        if not all(len(t) for t in toks):  # (a prompt is read at its last token; basal-serve's always has its template's)
            raise ValueError("an empty prompt: every prompt needs at least one token")
        ids, pos, seg, parent, last = [], [], [], [], [None] * len(toks)

        def common(members, start):
            """Tokens the members share from `start` on: the common prefix of all of them is that of their least and
            greatest (list order), found by binary search over slice comparisons (os.path.commonprefix walked it in a
            Python loop, token by token: 6k-token states over hundreds of prompts in rank / compress requests)."""
            if len(members) == 1:
                return len(toks[members[0]]) - start
            seqs = [toks[m] for m in members] if start == 0 else [toks[m][start:] for m in members]
            return shared_length(min(seqs), max(seqs))

        if not cut or not (all(len(t) > cut for t in toks) and (len(toks) == 1 or common(range(len(toks)), 0) >= cut)):
            cut = None  # (a cut of 0 is none, as before)

        roots = {}
        for m, tk in enumerate(toks):
            roots.setdefault(tk[0], []).append(m)
        pending = [(ms, 0, -1) for ms in reversed(roots.values())]
        while pending:
            members, start, par = pending.pop()
            end = start + common(members, start)
            if par == -1 and cut is not None:
                end = min(end, cut)
            blk = len(parent)
            parent.append(par)
            ids.extend(toks[members[0]][start:end]); pos.extend(range(start, end)); seg.extend([blk] * (end - start))
            kids = {}
            for m in members:
                if len(toks[m]) == end:
                    last[m] = len(ids) - 1
                else:
                    kids.setdefault(toks[m][end], []).append(m)
            pending.extend((ms, end, blk) for ms in reversed(kids.values()))
        return ids, pos, seg, last, parent

    def _code_readout(self):
        head = getattr(self, "head", None)
        if head is None or not hasattr(head, "weight"):
            head = getattr(self.model, "lm_head", None) or self.model.get_output_embeddings()
        return CodeReadout(head, self.softcap, self.__dict__.setdefault("_wrows", {}), self._to_dev,
                           logit_scale=getattr(self, "logit_scale", None),
                           logits_scaling=getattr(self, "logits_scaling", None))

    def _rows(self, lids):
        """The fp32 code rows (and bias) of the LM head for the codes in lids, each readout's columns into them and their
        padding (basal/readout.py: the softmax over these rows' logits equals the softmax over the codes of the full
        log-softmax)."""
        return self._code_readout().rows(lids)

    def _letters(self, z, idx, pad, lids):
        p = CodeReadout.probs_of(z, idx, pad).tolist()  # one device sync
        return [row[: len(ids)] for row, ids in zip(p, lids)]

    def _code_logits(self, h, W):
        """fp32 logits of the code rows W (_rows) from normalised hidden states h, the model's final softcap once."""
        return self._code_readout().logits(h, W)

    def _readout(self, h, lids):
        return self._code_readout().probs(h, lids)  # last_hidden_state is already normalised

    def _host_rows(self, packs, idx, b, L):
        """Packed rows -> padded host arrays ids / positions / block ids [b, L], readout rows and columns, and the
        block parents of every row."""
        h_ids = np.full((b, L), self.tok.pad_token_id, dtype=np.int64)
        h_pos = np.tile(np.arange(L, dtype=np.int64), (b, 1))
        h_seg = np.full((b, L), -1, dtype=np.int64)
        rows, cols, parents = [], [], [[] for _ in range(b)]
        for r, k in enumerate(idx):
            t, pp, sg, last, parents[r] = packs[k]
            h_ids[r, : len(t)] = t; h_pos[r, : len(t)] = pp; h_seg[r, : len(t)] = sg
            rows += [r] * len(last); cols += last
        return torch.from_numpy(h_ids), torch.from_numpy(h_pos), torch.from_numpy(h_seg), rows, cols, parents

    def _fill(self, packs, idx, b, L, ids, mask, pos):
        h_ids, h_pos, h_seg, rows, cols, parents = self._host_rows(packs, idx, b, L)
        ids.copy_(self._to_dev(h_ids), non_blocking=True)
        pos.copy_(self._to_dev(h_pos), non_blocking=True)
        mask.copy_(self._mask_from_seg(self._to_dev(h_seg), parents))
        return self._to_dev(torch.tensor(rows)), self._to_dev(torch.tensor(cols))

    def _plain_hidden(self, packs, idx):
        """Single-prompt units -> hidden states at their readout positions (a plain graph, or an eager forward without
        a mask when longer than the largest plain graph)."""
        n = max(len(packs[k][0]) for k in idx)
        if n > self.PLAIN_LENS[-1] or (self.varloop_graph is not None and self.llama is None):
            if self.varloop_graph is not None and self.llama is None and len(idx) >= 1:
                b = len(idx)
                h_ids, _, _, rows, cols, _ = self._host_rows(packs, idx, b, n)
                h_ro = np.zeros((b, 1), dtype=np.int64)
                for r, c in zip(rows, cols):
                    h_ro[r, 0] = c
                has_tw = any(getattr(packs[k], "two_way", False) or getattr(packs[k], "bidir", 0) for k in idx)
                twl = None
                if has_tw:
                    h_tw = np.full(b, -1, dtype=np.int64)
                    for r, c in zip(rows, cols):
                        if getattr(packs[idx[r]], "two_way", False):
                            h_tw[r] = c
                        elif getattr(packs[idx[r]], "bidir", 0):
                            h_tw[r] = packs[idx[r]].bidir - 1
                    twl = self._to_dev(torch.from_numpy(h_tw))
                vg = self.varloop_graph
                chunk_unsafe = (
                    vg.num_passes > 1 and (
                        getattr(self, "_v6v7_op", False)
                        or vg.v6v7 is not None
                        or (vg.rt_cfg.workset and not vg._has_moe)
                        or vg.rt_cfg.postcoda_clean_cd > 0.0
                    )
                )
                if not chunk_unsafe and len(idx) == 1 and not has_tw and n > getattr(self, "_vl_oom_limit", 1 << 30):
                    t, _, _, last, _ = packs[idx[0]]
                    if all(i == len(t) - 1 for i in last):
                        return self._continue(list(t))[1][None].expand(len(last), -1).clone()
                try:
                    out = vg.forward(self._to_dev(h_ids), ro=self._to_dev(torch.from_numpy(h_ro)), twl=twl)
                except torch.OutOfMemoryError as e:  # a single prompt beyond what one forward holds: in chunks after
                    # all (_continue runs the loop), as the other engines' long prompts; rows read two-way or with
                    # whole-prompt-only multi-pass features (V6/V7, WorkSet, PostCoda clean CD) cannot chunk
                    t, _, _, last, _ = packs[idx[0]]
                    if chunk_unsafe or len(idx) > 1 or has_tw or any(i != len(t) - 1 for i in last):
                        raise
                    traceback.clear_frames(e.__traceback__)  # (the failed forward's tensors, held by the error)
                    torch.cuda.empty_cache()
                    self.one_forward = min(self.one_forward, n - 1)
                    self._vl_oom_limit = min(getattr(self, "_vl_oom_limit", 1 << 30), n - 1)
                    return self._continue(list(t))[1][None].expand(len(last), -1).clone()
                return out[self._to_dev(torch.tensor(rows)), 0]
            assert len(idx) == 1
            t, _, _, last, _ = packs[idx[0]]
            both = getattr(packs[idx[0]], "twl", -1) >= 0  # read two-way, or a prefix read both ways
            # in chunks (_continue); a prompt read two-way is read whole (its tokens see the later ones)
            if n > self.one_forward and not both:
                assert all(i == len(t) - 1 for i in last)  # a single prompt (or duplicates) reads out at its last token
                h = self._continue(list(t))[1][None].expand(len(last), -1).clone()
                torch.cuda.empty_cache()
                return h
            try:
                if self.gemma is not None or self.llama is not None or self.varloop_graph is not None:  # a single prompt reads out at its last token
                    tw = self._to_dev(torch.tensor([packs[idx[0]].twl])) if both else None
                    return self._forward(self._to_dev(torch.tensor([t])), ro=self._to_dev(torch.tensor([[last[0]]])),
                                         twl=tw)[0, [0] * len(last)]
                return self._forward(self._to_dev(torch.tensor([t])))[0, last]
            except torch.OutOfMemoryError as e:  # beyond what the estimate allowed for: in chunks after all
                if both:  # (a prompt read two-way cannot run in chunks)
                    raise
                traceback.clear_frames(e.__traceback__)  # (the failed forward's tensors, held by the error until then)
                torch.cuda.empty_cache()
                self.one_forward = min(self.one_forward, n - 1)
                return self._plain_hidden(packs, idx)
        L, b = self._bucket(n, self.PLAIN_LENS), self._bucket(len(idx), self.BATCHES)
        h_ids, _, _, rows, cols, _ = self._host_rows(packs, idx, b, L)
        if self.gemma is not None and self.gemma.host_tables:
            g, h_in, ple_in, _, *ro, out = self._graph(b, L)
            self.gemma.fill_host_inputs(h_ids, h_in, ple_in)
        else:
            g, ids, _, *ro, out = self._graph(b, L)
            ids.copy_(self._to_dev(h_ids), non_blocking=True)
        if ro:  # Gemma 4: the forward reads out at each row's last token (duplicates share it)
            h_ro = np.zeros((b, 1), dtype=np.int64)
            for r, c in zip(rows, cols):
                h_ro[r, 0] = c
            ro[0].copy_(self._to_dev(h_ro), non_blocking=True)
            if len(ro) > 1:  # each row's last token read both ways (two-way: its last; a prefix: the prefix's), else -1
                h_tw = np.full(b, -1, dtype=np.int64)
                for r, c in zip(rows, cols):
                    if getattr(packs[idx[r]], "two_way", False):
                        h_tw[r] = c
                    elif getattr(packs[idx[r]], "bidir", 0):
                        h_tw[r] = packs[idx[r]].bidir - 1
                ro[1].copy_(self._to_dev(h_tw), non_blocking=True)
            cols = [0] * len(rows)
        g.replay()
        return out[self._to_dev(torch.tensor(rows)), self._to_dev(torch.tensor(cols))]

    def _llama_flat_key(self, n, r):
        """Smallest flat CUDA graph key ("lf", T, R) that fits n tokens and r readout slots, or None."""
        if self.dev.type != "cuda":
            return None
        T = next((x for x in self.COMPACT_LENS if x >= n), None)
        R = next((x for x in self.LLAMA_FLAT_READS if x >= r), None)
        return ("lf", T, R) if T is not None and R is not None and T >= R else None

    def _graph_llama_flat(self, T, R):
        """Flat Single-Pass SOAM CUDA graph for LlamaGraph: [1, T] row with R readout positions -> [R, D]."""
        from .llama_graph import flat_plan
        key = ("lf", T, R)
        if key in self.graphs:
            return self.graphs[key]
        has_tw = bool(self.two_way or self.pb)
        max_p = min(T, int(getattr(self.model.config, "max_position_embeddings", T)))
        pos_w = [i % max_p for i in range(T)]
        host, _ = flat_plan([([self.tok.pad_token_id] * T, pos_w, [0] * T, [T - 1], [-1])],
                            [0], self.tok.pad_token_id, T=T, R=R, has_tw=has_tw)
        static = [self._to_dev(torch.from_numpy(x)) for x in host]
        fwd = self.llama.forward_flat
        if has_tw:
            return self._capture(key, lambda i, p, st, pr, se, ro, tw: fwd(i, p, st, pr, se, ro, tw=tw), *static)
        return self._capture(key, fwd, *static)

    def _llama_flat_hidden(self, packs, idx):
        """Single-Pass Flat SOAM for LlamaGraph: runs mixed single prompts, multi-question prefix tries, two_way,
        and prefix_bidir units in ONE flat forward pass (weights read once, last-layer readout slicing)."""
        from .llama_graph import flat_plan
        n = sum(len(packs[k][0]) for k in idx)
        r = len({(k, i) for k in idx for i in packs[k][3]})
        has_tw = bool(self.two_way or self.pb)
        key = self._llama_flat_key(n, r)
        graph = self.graphs.get(key) if key is not None else None
        T, R = (key[1], key[2]) if graph is not None else (None, None)
        host, slots = flat_plan(packs, idx, self.tok.pad_token_id, T=T, R=R, has_tw=has_tw, max_pos=self._max_pos)
        if graph is not None:
            g, *static, h = graph
            for j, (dst, arr) in enumerate(zip(static, host)):
                if self._staging is not None:
                    self._staging.copy_to(f"lf_{j}", dst, arr)
                else:
                    dst.copy_(self._to_dev(arr), non_blocking=True)
            g.replay()
        else:
            dev_t = [self._to_dev(x) for x in host]
            if has_tw:
                h = self.llama.forward_flat(*dev_t[:6], tw=dev_t[6], compiled=False)
            else:
                h = self.llama.forward_flat(*dev_t[:6], compiled=False)
        return h[self._to_dev(torch.tensor(slots, dtype=torch.long))]

    def _compact_hidden(self, packs, idx):
        """Single-prompt units packed into one compact row (the graph of the next COMPACT_LENS total; the padding after
        the last prompt is one more prompt nobody reads) -> hidden states at their readout positions."""
        pre = {}  # prompt -> (start of its template prefix in template_kv, prefix tokens): only its own tokens run
        if self.template:
            packs = list(packs)
            for j, k in enumerate(idx):
                t, pp, sg, last, par = packs[k]
                for a, ids_p in self.template:
                    P = len(ids_p)
                    if len(t) > P and tuple(t[:P]) == ids_p:
                        pre[j] = (a, P)
                        packs[k] = (t[P:], pp[P:], sg[P:], [i - P for i in last], par)
                        break
        n = [len(packs[k][0]) for k in idx]
        T = self._bucket(sum(n), self.COMPACT_LENS)
        g, ids, pos, cu, *extra, out = self._graph_c(T)
        ro = extra[0] if self.readout_layer else None
        h_ids = np.full(T, self.tok.pad_token_id, dtype=np.int64)
        h_pos = np.arange(T, dtype=np.int64)
        h_cu = np.full(self.COMPACT_SEQS + 2, T, dtype=np.int32)
        h_ro = np.zeros(self.COMPACT_SEQS, dtype=np.int64)
        if self.template:
            h_cuk = np.zeros(self.COMPACT_SEQS + 2, dtype=np.int32)
            h_g = np.zeros(T + self.COMPACT_SEQS * self.template_max, dtype=np.int64)
            ok = 0  # keys so far
        cols, rows, o = [], [], 0
        for j, (k, m) in enumerate(zip(idx, n)):
            t, pp, _, last, _ = packs[k]
            h_ids[o: o + m] = t
            h_pos[o: o + m] = pp
            h_cu[j] = o
            h_ro[j] = o + m - 1  # a single prompt (or duplicates) is read out at its last token
            cols += [o + i for i in last]
            rows += [j] * len(last)
            if self.template:
                h_cuk[j] = ok
                if j in pre:  # the template prefix's keys / values, then the prompt's own
                    a, P = pre[j]
                    h_g[ok: ok + P] = np.arange(a, a + P)
                    ok += P
                h_g[ok: ok + m] = self.template_tokens + np.arange(o, o + m)
                ok += m
            o += m
        h_cu[len(idx)] = o
        h_pos[o:] = np.arange(T - o) % (self._max_pos or T)  # the padding: one more prompt from position 0 (within
        # the RoPE tables of a model whose context is shorter than the padding)
        ids.copy_(self._to_dev(h_ids[None]), non_blocking=True)
        pos.copy_(self._to_dev(h_pos[None]), non_blocking=True)
        cu.copy_(self._to_dev(h_cu), non_blocking=True)
        if ro is not None:
            ro.copy_(self._to_dev(h_ro), non_blocking=True)
        if self.template:
            h_cuk[len(idx)] = ok
            h_g[ok: ok + T - o] = self.template_tokens + np.arange(o, T)
            h_cuk[len(idx) + 1:] = ok + T - o
            extra[-2].copy_(self._to_dev(h_cuk), non_blocking=True)
            extra[-1].copy_(self._to_dev(h_g), non_blocking=True)
        g.replay()
        if ro is not None:
            return out[self._to_dev(torch.tensor(rows))]
        return out[0, self._to_dev(torch.tensor(cols))]

    @torch.no_grad()
    def _tree_hidden(self, packs, idx, keys=None, hits=None, root=None):
        """Branched units (one root each) -> hidden states at their readout positions, in two passes: their roots in a
        plain graph that also writes the keys and values (an uncompiled-shape forward beyond the largest graph), then
        all other blocks, one row per unit, over those keys and values with the trie mask. keys / hits: per unit, the
        state-cache key of its root and the cached keys / values; when every root is cached, pass 1 is skipped and the
        cached keys / values go where pass 1 would have written them; the roots computed here are stored. root (one
        unit, a root beyond the largest graph that parts of its split group share, _split_roots): a dict whose "kv"
        holds the keys / values an earlier part's pass 1 computed (pass 1 is skipped, pass 2 reads those buffers as
        they are), or which receives this pass 1's. Gemma 4: pass 1 reads out at the root's last token (the only
        readout a root can hold: a prompt that is the shared prefix itself) and pass 2 without a graph at the readout
        positions only."""
        P = [packs[k][2].index(1) for k in idx]  # block 0 (the root) comes first and is contiguous
        b = len(idx)
        n2 = max(len(packs[k][0]) - p for k, p in zip(idx, P))  # longest part below the root
        keys, hits = keys or [None] * b, hits or [None] * b
        # pass-2 shapes: the template-prefix family (--prefix-cache: short roots and rows, more units per forward) or
        # the branched units of SOAM / option orders
        short = self.prefix and max(P) <= self.PREFIX_ROOT and n2 <= self.PREFIX_SFX[-1]
        rows, sfx = (self.PREFIX_ROWS, self.PREFIX_SFX) if short else (self.TREE_ROWS, self.SUFFIX_LENS)
        h1, computed = None, False
        if root is not None and "kv" in root:  # computed by an earlier part of the split group: no pass 1
            assert b == 1 and P[0] > self.PLAIN_LENS[-1]
            L, B, kv = P[0], 1, root["kv"]
        elif all(e is not None for e in hits):  # every root from the state cache: no pass 1
            if max(P) > self.PLAIN_LENS[-1]:
                assert b == 1
                L = P[0]
                kv = self._kv_new(L)
            else:
                L = self._bucket(max(P), self.PLAIN_LENS)
                B = max(b, self._bucket(b, rows) if L <= self.LENS[-1] else b)
                kv = self._kv_views(B if B * L <= self._kv_tokens() else b, L)  # the rows of a pass-2 graph if any
            same = {}  # rows with the same cached root (a template prefix): one broadcast copy per layer
            for r, e in enumerate(hits):
                same.setdefault(id(e), (e, P[r], []))[2].append(r)
            for e, p, rs in same.values():
                # a cached entry may hold the root's last tokens only (Gemma 4's sliding layers, _kv_new): they end
                # where the root ends (a buffer of the graph) or the buffer does (a fresh one as long as the entry)
                if len(rs) == 1:
                    for (kb, vb), (ke, ve) in zip(kv, e):
                        z = min(p, kb.shape[2])
                        ke, ve = ke[:, -z:], ve[:, -z:]
                        kb[rs[0], :, z - ke.shape[1]: z].copy_(ke, non_blocking=True)
                        vb[rs[0], :, z - ke.shape[1]: z].copy_(ve, non_blocking=True)
                    continue
                ix = self._to_dev(torch.tensor(rs))
                for (kb, vb), (ke, ve) in zip(kv, e):
                    z = min(p, kb.shape[2])
                    ke, ve = ke[:, -z:], ve[:, -z:]
                    kb[:, :, z - ke.shape[1]: z].index_copy_(0, ix, ke[None].expand(len(rs), *ke.shape))
                    vb[:, :, z - ke.shape[1]: z].index_copy_(0, ix, ve[None].expand(len(rs), *ve.shape))
        elif max(P) > self.PLAIN_LENS[-1]:
            # a root longer than the largest graph runs uncompiled, like a long single prompt: the compiled forward
            # recompiles for these fresh key / value buffers (44-109 s on the first long request on an H100), the
            # uncompiled one costs a few percent of a forward that is rare and long anyway
            assert b == 1
            L, B = P[0], 1
            bidir = getattr(packs[idx[0]], "bidir", 0)  # (a prefix read both ways is read whole)
            if L > self.one_forward and not bidir:  # in chunks (_continue); pass 1 holds the root's last token only
                kv, h1 = self._continue(list(packs[idx[0]][0][:L]))
                kv, h1 = [(k[None], v[None]) for k, v in kv], h1[None, None]
            else:
                try:
                    kv = self._kv_new(L)
                    need_h1 = any(i < P[0] for i in packs[idx[0]][3])
                    ro = self._to_dev(torch.tensor([[L - 1]])) if (self.gemma is not None or (self.llama is not None and need_h1)) else None
                    tw = self._to_dev(torch.tensor([bidir - 1])) if bidir else None
                    if self.llama is not None and not need_h1:
                        h1 = self._forward(self._to_dev(torch.tensor([packs[idx[0]][0][:L]])), kv, None, tw, kv_only=True)
                    else:
                        h1 = self._forward(self._to_dev(torch.tensor([packs[idx[0]][0][:L]])), kv, ro, tw)
                except torch.OutOfMemoryError as e:  # beyond what the estimate allowed for: in chunks after all
                    if bidir:
                        raise
                    kv = None
                    traceback.clear_frames(e.__traceback__)  # (the failed forward's tensors, held by the error)
                    torch.cuda.empty_cache()
                    self.one_forward = min(self.one_forward, L - 1)
                    return self._tree_hidden(packs, idx, keys, hits, root)
            if root is not None:  # for the split group's other parts
                root["kv"] = kv
            computed = True
        else:
            L, B = self._bucket(max(P), self.PLAIN_LENS), self._bucket(b, self.BATCHES)
            g, ids, kv, *ro, h1 = self._graph(B, L)
            h_ids = np.full((B, L), self.tok.pad_token_id, dtype=np.int64)
            for r, k in enumerate(idx):
                h_ids[r, : P[r]] = packs[k][0][: P[r]]
            ids.copy_(self._to_dev(h_ids), non_blocking=True)
            if ro:
                ro[0].copy_(self._to_dev(np.array([[p - 1] for p in P] + [[0]] * (B - b), dtype=np.int64)),
                            non_blocking=True)
                if len(ro) > 1:  # a prefix-bidirectional model's roots: the last token of the prefix read both ways
                    tw = [getattr(packs[k], "bidir", 0) - 1 for k in idx] + [-1] * (B - b)
                    ro[1].copy_(self._to_dev(np.array(tw, dtype=np.int64)), non_blocking=True)
            g.replay()
            computed = True
        if computed and self.state_cache is not None:  # store the roots computed here
            for r, key in enumerate(keys):
                if key is not None and hits[r] is None:
                    self.state_cache.put(key, [(kb[r, :, : P[r]].clone(), vb[r, :, : P[r]].clone()) for kb, vb in kv],
                                         tokens=packs[idx[r]][0][: P[r]])
        S = next((x for x in sfx if n2 <= x), None)
        graph = None
        # a pass-2 graph, rows padded (stale buffer rows are masked); Gemma 4: over the longer plain graphs' roots too
        if S and (L <= self.LENS[-1] or self.gemma is not None) and b <= rows[-1]:
            Bc = self._bucket(b, rows)
            graph = self.graphs.get(("x", Bc, S, L))
        if graph is not None:
            B = Bc
            kv = self._kv_views(B, L)
        else:
            S, B = -(-n2 // self.SUFFIX) * self.SUFFIX, b
            kv = [(k[:b], v[:b]) for k, v in kv]
        ids2 = np.full((B, S), self.tok.pad_token_id, dtype=np.int64)
        pos2 = np.tile(np.arange(L, L + S, dtype=np.int64), (B, 1))
        seg2 = np.full((B, S), -1, dtype=np.int64)
        par2, sel = [[] for _ in range(B)], []  # sel: (pass, row, column) of every readout, in unit order
        cap = self._max_pos - 1 if self._max_pos else None
        if cap is not None:  # (and of the padding rows of a graph)
            np.minimum(pos2[b:], cap, out=pos2[b:])
        for r, (k, p) in enumerate(zip(idx, P)):
            t, pp, sg, last, par = packs[k]
            n = len(t) - p
            ids2[r, :n], seg2[r, :n] = t[p:], [x - 1 for x in sg[p:]]  # blocks 1.. -> 0..: the trie below the root
            pos2[r, :n], pos2[r, n:] = pp[p:], pp[-1] + 1 + np.arange(S - n)
            if cap is not None:  # the padding's positions within the RoPE tables (LlamaGraph, lean, the looped Llama
                # graph) near the context limit; it is masked, so no real row changes
                np.minimum(pos2[r, n:], cap, out=pos2[r, n:])
            par2[r] = [-1 if q <= 0 else q - 1 for q in par[1:]]
            # Gemma 4: pass 1 holds the root's last token only (column 0 of its readout rows)
            sel += [(1, r, i if self.gemma is None and h1.shape[1] > 1 else 0) if i < p else (2, r, i - p) for i in last]
        # FlexAttention only in the pass-2 graphs captured at start-up: an uncaptured shape (long roots, many or long
        # branches) runs the dense pass 2 uncompiled, as without flex. The compiled flex layer specialises on shape
        # classes, and a request of a new class compiled for 1-4 s (SPEED.md sections 6 and 11). Gemma 4: its flex
        # kernel takes the TreeMask in uncaptured shapes too (one compiled flex_attention of dynamic shapes)
        if self.flex and (graph is not None or self.gemma is not None or self.llama is not None):  # root tokens, blocks, ancestors
            tm = self._tree_mask(seg2, par2, P + [0] * (B - b), S)
            if graph is None:
                h2, sel = self._gemma_suffix(ids2, tm, pos2, kv, sel, B)
            else:
                g2, s_ids, s_mask, s_pos, _, h2 = graph
                s_ids.copy_(self._to_dev(ids2), non_blocking=True)
                s_pos.copy_(self._to_dev(pos2), non_blocking=True)
                for dst, src in zip(s_mask, tm):
                    dst.copy_(src)
                g2.replay()
        elif graph is None and self._cascades(n2):
            h2 = self._forward_cascade(ids2, pos2, kv, _varlen_tree(seg2, par2, P, kv[0][0].shape[2], self._to_dev,
                                                                    self.fuse_merge))
        else:
            m2 = self._mask_from_seg(self._to_dev(seg2), par2)                             # [B, 1, S, S]
            Pr = self._to_dev(torch.tensor(P + [0] * (B - b)))
            root = Pr[:, None] > torch.arange(L, device=self.dev)[None]                     # [B, L]
            pre = torch.where(root, 0.0, float("-inf")).to(m2.dtype)[:, None, None].expand(B, 1, S, L)
            if graph is None and self.gemma is not None:
                h2, sel = self._gemma_suffix(ids2, torch.cat([pre, m2], -1), pos2, kv, sel, B)
            elif graph is None:
                fwd = self._forward_suffix if self.flex else self.fwd_sfx
                h2 = fwd(self._to_dev(ids2), torch.cat([pre, m2], -1), self._to_dev(pos2), kv)
            else:
                g2, s_ids, s_mask, s_pos, _, h2 = graph
                s_ids.copy_(self._to_dev(ids2), non_blocking=True)
                s_pos.copy_(self._to_dev(pos2), non_blocking=True)
                s_mask[..., :L].copy_(pre); s_mask[..., L:].copy_(m2)
                g2.replay()
        out = torch.empty((len(sel), h2.shape[-1]), dtype=h2.dtype, device=self.dev)
        for src, h in ((1, h1), (2, h2)):
            j = [n for n, x in enumerate(sel) if x[0] == src]
            if j:
                assert h is not None, "a readout inside a cached root"
                rows = self._to_dev(torch.tensor([sel[n][1] for n in j]))
                cols = self._to_dev(torch.tensor([sel[n][2] for n in j]))
                out[self._to_dev(torch.tensor(j))] = h[rows, cols]
        if max(P) > max(self.PLAIN_LENS[-1], self.one_forward) and self.dev.type == "cuda":  # a root in chunks: its
            del kv, h1, h2  # passes' cached blocks back to the GPU (an 82k-token ultra request left 6 GB of them
            torch.cuda.empty_cache()  # behind; after every long root it cost ultra's multi profile 4%, 20 Oct)
        return out

    def _gemma_suffix(self, ids2, mask, pos2, kv, sel, B):
        """Gemma 4, pass 2 without a graph: uncompiled, the layers from the last own-key one on at the readout rows
        only. -> (hidden states [B, R, D], sel with each pass-2 readout's slot in its row)."""
        ro2, slot = self._readout_slots(sel, B)
        h2 = self._forward_suffix(self._to_dev(ids2), mask, self._to_dev(pos2), kv, self._to_dev(ro2))
        return h2, [(x[0], x[1], slot[n]) if x[0] == 2 else x for n, x in enumerate(sel)]

    @staticmethod
    def _readout_slots(sel, B):
        """The pass-2 readouts of _tree_hidden ((2, row, column) in sel) as readout positions per row [B, R] (padded
        with each row's first; R = the most of any row) and the slot of each readout in its row (None for pass 1)."""
        cols = [[] for _ in range(B)]
        slot = [None] * len(sel)
        for n, (src, r, c) in enumerate(sel):
            if src == 2:
                if c not in cols[r]:
                    cols[r].append(c)
                slot[n] = cols[r].index(c)
        R = max(1, max(map(len, cols)))
        return np.array([c + [c[0] if c else 0] * (R - len(c)) for c in cols], dtype=np.int64), slot

    @torch.no_grad()
    def _tree_cache(self, pack):
        """A branched unit in two eager passes over a transformers KV cache (the MPS and early-exit backends, whose
        attention has no key / value buffers): the root with causal attention, then every other block as one packed
        row over that cache with the trie mask; on the CPU the branch pass of _cascade instead. -> hidden states at the
        readout positions."""
        t, pp, sg, last, par = pack
        P = sg.index(1) if 1 in sg else len(t)  # block 0 (the root) comes first and is contiguous
        out = self.model.model(input_ids=self._to_dev(torch.tensor([t[:P]])), use_cache=True)
        h = [None] * len(last)
        for m, i in enumerate(last):
            if i < P:  # a prompt that ends inside the root (a duplicate of the shared prefix)
                h[m] = out.last_hidden_state[0, i]
        rest = [m for m, i in enumerate(last) if i >= P]
        if rest and self.dev.type == "cpu" and cascade_ok(self.model.config):
            h2 = self._cascade(t[P:], pp[P:], [s - 1 for s in sg[P:]], [-1 if q <= 0 else q - 1 for q in par[1:]],
                               out.past_key_values)
        elif rest:
            N = len(t) - P
            seg2 = torch.tensor([[s - 1 for s in sg[P:]]])  # blocks 1.. -> 0..; their trie without the root
            par2 = [[-1 if q <= 0 else q - 1 for q in par[1:]]]
            m2 = self._mask_from_seg(self._to_dev(seg2), par2)  # [1, 1, N, N]
            m2 = torch.cat([torch.zeros((1, 1, N, P), dtype=m2.dtype, device=m2.device), m2], -1)  # root: visible
            h2 = self.model.model(input_ids=self._to_dev(torch.tensor([t[P:]])), attention_mask=m2,
                                  position_ids=self._to_dev(torch.tensor([pp[P:]])), past_key_values=out.past_key_values,
                                  use_cache=True).last_hidden_state[0]
        for m in rest:
            h[m] = h2[last[m] - P]
        return torch.stack(h)

    def _cascade(self, toks, pos, seg, parents, cache):
        """The branch pass of _tree_cache on the CPU: the tokens below the root (toks, their positions pos, their blocks
        seg 0.., the blocks' parents with -1 = the root) attend to the root's keys / values in the KV cache as they are
        and, per trie block, to their own ancestors (basal_attention's basal_tree), merged by log-sum-exp: no copied
        keys and no [N, P + N] mask, so a unit need not be split (_oversize) and the root runs once. Parts of whole
        top-level subtrees (each sees only the root and itself) of at most BRANCH_TOKENS tokens (one larger subtree:
        a part of its own) bound the activations. -> hidden states of the tokens below the root [N, D]."""
        from transformers import AttentionInterface
        AttentionInterface.register("basal_sdpa", basal_attention)
        prefix = [(layer.keys, layer.values) for layer in cache.layers]
        top = []  # the top-level subtree of every block (a block comes after its parent)
        for b, p in enumerate(parents):
            top.append(b if p < 0 else top[p])
        runs, a = [], 0  # top-level subtrees: contiguous runs of tokens (the trie is flattened depth first)
        for i in range(1, len(seg) + 1):
            if i == len(seg) or top[seg[i]] != top[seg[i - 1]]:
                runs.append((a, i))
                a = i
        parts = [list(runs[0])]
        for a, b in runs[1:]:
            if b - parts[-1][0] > self.BRANCH_TOKENS:
                parts.append([a, b])
            else:
                parts[-1][1] = b
        cfg = self.model.config  # basal_attention for this pass only (the MPS backend runs one call at a time)
        impl, cfg._attn_implementation = cfg._attn_implementation, "basal_sdpa"
        try:
            return torch.cat([self.model.model(input_ids=self._to_dev(torch.tensor([toks[a:b]])),
                                               position_ids=self._to_dev(torch.tensor([pos[a:b]])), use_cache=False,
                                               basal_prefix=prefix, basal_tree=_block_plan(seg[a:b], parents)
                                               ).last_hidden_state[0] for a, b in parts])
        finally:
            cfg._attn_implementation = impl

    def _long(self, pack, lids):
        """Readout of a unit longer than the largest graph: one forward without a mask (a single prompt) or the two
        passes over the root's KV cache (branches)."""
        if len(pack[4]) == 1:
            return self._readout(self._forward(self._to_dev(torch.tensor([pack[0]])))[0, pack[3]], lids)
        return self._readout(self._tree_cache(pack), lids)

    def _oversize(self, pack, n):
        """A packed row of n readouts that must be split: prompts without one common root (no shared prefix to
        compute once; the two passes need one root), or more than BRANCH_TOKENS tokens below the root. Pass 2 builds
        dense masks of (tokens below the root)^2 and (tokens below the root) x (root): many long questions over one
        state (32 questions of 1-2k tokens each) made them tens of GB and ran out of memory."""
        root = pack[2].index(1) if 1 in pack[2] else len(pack[0])
        return pack[4].count(-1) > 1 or len(pack[0]) - root > self.BRANCH_TOKENS

    def _units(self, groups):
        """Groups -> packed rows ("units"). A group whose packed row must be split is bisected (exact: every branch
        still sees its own prompt only). Without `shared` every prompt is a unit of its own. -> [(pack, lids, group,
        first)]."""
        units = []
        for k, g in enumerate(groups):
            prompts, lids = g[0], g[1]
            cut = g[2] if len(g) > 2 and self.state_cache is not None else None
            toks = self.encode(prompts)
            if self.pb and (len(g) > 2 and g[2] or not self.two_way):  # a dual model: a request with a cut only
                units += self._prefix_units(toks, lids, g[2] if len(g) > 2 else None, k)
                continue
            if self.two_way:  # each prompt alone, flagged where it is read two-way
                for a, (tk, x, tw) in enumerate(zip(toks, lids, two_way_rows(toks, self.two_way))):
                    pk = _Rows(self._pack([tk]))
                    pk.two_way = tw
                    units.append((pk, [x], k, a))
                continue
            if not self.shared:
                units += [(self._pack([tk]), [x], k, a) for a, (tk, x) in enumerate(zip(toks, lids))]
                continue
            todo = [(0, len(toks))]
            while todo:
                a, b = todo.pop()
                pk = self._pack(toks[a:b], cut)
                if self._oversize(pk, b - a) and b - a > 1:
                    m = (a + b) // 2
                    todo += [(m, b), (a, m)]
                else:
                    units.append((pk, lids[a:b], k, a))
        return units

    def _prefix_units(self, toks, lids, cut, k):
        """A prefix-bidirectional model's group (a request, or one branch with --soam off): its prompts packed as
        usual, their first `cut` tokens (the state prefix) read both ways where the cut holds for every prompt (each
        longer, all equal over it) and has at most max_prefix tokens (as Gemma4Forward._prefix_bidir; otherwise one
        way, as trained). Read both ways, the root is the prefix itself (packed at the cut: the state cache's unit, and
        pass 2 reads every question causally over it), except a single prompt within the largest plain graph without
        the state cache: one plain row whose prefix is read both ways."""
        ok = bool(cut) and cut <= self.pb["max_prefix"] and all(len(t) > cut for t in toks) \
            and len({tuple(t[:cut]) for t in toks}) == 1
        if getattr(self, "_v6v7_op", False):
            out = []
            for a, (tk, x) in enumerate(zip(toks, lids)):
                pk = _Rows(self._pack([tk]))
                pk.bidir = cut if ok else 0
                out.append((pk, [x], k, a))
            return out
        cache = getattr(self, "state_cache", None) is not None
        if ok and not cache and len(toks) == 1 and len(toks[0]) <= self.PLAIN_LENS[-1]:
            pk = _Rows(self._pack(toks))
            pk.bidir = cut
            return [(pk, lids, k, 0)]
        at = cut if ok or cache else None
        units, todo = [], [(0, len(toks))]
        while todo:
            a, b = todo.pop()
            pk = _Rows(self._pack(toks[a:b], at))
            if self._oversize(pk, b - a) and b - a > 1:
                m = (a + b) // 2
                todo += [(m, b), (a, m)]
            else:
                pk.bidir = cut if ok else 0
                units.append((pk, lids[a:b], k, a))
        return units

    @staticmethod
    def _assemble(groups, units, probs):
        res = [[None] * len(g[0]) for g in groups]
        for (pk, lids, k, a), pr in zip(units, probs):
            res[k][a: a + len(lids)] = pr
        return res

    # -- public calls --------------------------------------------------------------------------------------------
    KIND = "graph"  # streams (run_shared(..., done=callback) reports every group as soon as its forwards are read out)
    # and two calls in flight (one call's host work overlaps the other's forwards): KIND_CAPS
    # a forward's input copies, replay and readout are enqueued by one call at a time, all on the device's default
    # stream (every thread's current stream; nothing here sets another), so the graphs' static inputs, the key / value
    # buffer and the shared graph outputs (_shared_out) are reused only after the previous call's reads, in launch order
    _launch = threading.Lock()

    @torch.no_grad()
    def run(self, prompts, ids_list):
        return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)])]

    def _forwards(self, units, cached=()):
        """Units -> [(unit indices, kind)] in launch order: single prompts in plain graphs (short first), then branched
        units in two passes, batched by the length of their roots; units whose root is in the state cache (`cached`)
        are batched separately ("cached": pass 2 only). With LlamaGraph flat SOAM, uncached units pack back-to-back
        into single-pass flat rows."""
        packs = [u[0] for u in units]
        out = []
        if self.llama_flat:
            # Single prompts always run in flat rows; branched units run in flat rows when state_cache is off
            # (when state_cache is on, branched units use 2-pass so roots are stored/reused in StateCache).
            flat_u = [k for k, pk in enumerate(packs)
                      if k not in cached and (len(pk[4]) == 1 or self.state_cache is None)]
            flat_set = set(flat_u)
            flat_u.sort(key=lambda k: len(packs[k][0]))
            cur, tot, reads = [], 0, 0
            max_r = self.LLAMA_FLAT_READS[-1]
            for k in flat_u:
                m = len(packs[k][0])
                rk = len(set(packs[k][3]))
                if m > self.TOKEN_BUDGET or rk > max_r:
                    if cur:
                        out.append((cur, "llama_flat"))
                        cur, tot, reads = [], 0, 0
                    out.append(([k], "llama_flat"))
                    continue
                if cur and (tot + m > self.TOKEN_BUDGET or reads + rk > max_r):
                    out.append((cur, "llama_flat"))
                    cur, tot, reads = [], 0, 0
                cur.append(k); tot += m; reads += rk
            if cur:
                out.append((cur, "llama_flat"))
            for kind in ("tree", "cached"):
                tree = [k for k, pk in enumerate(packs)
                        if k not in flat_set and len(pk[4]) > 1 and (k in cached) == (kind == "cached")]
                if not tree:
                    continue
                if kind == "cached" and self.prefix:  # short requests over a cached template prefix: by length below it
                    short = [k for k in tree if packs[k][2].index(1) <= self.PREFIX_ROOT
                             and len(packs[k][0]) - packs[k][2].index(1) <= self.PREFIX_SFX[-1]]
                    rest = [len(packs[k][0]) - packs[k][2].index(1) for k in short]
                    out += [([short[j] for j in idx], kind) for idx in self._chunks(rest, self.PREFIX_SFX, None,
                                                                                    self._prefix_rows())]
                    tree = [k for k in tree if k not in set(short)]
                roots = [packs[k][2].index(1) for k in tree]
                rest = [len(packs[k][0]) - r for k, r in zip(tree, roots)]
                out += [([tree[j] for j in idx], kind) for idx in self._chunks(roots, self.PLAIN_LENS, rest,
                                                                               self.TREE_ROWS[-1])]
            return out
        plain = [k for k, pk in enumerate(packs) if len(pk[4]) == 1]  # one block: a single prompt (or duplicates)
        out = []
        if self.compact:  # short first, up to COMPACT_SEQS prompts and the largest compact graph per forward
            plain.sort(key=lambda k: len(packs[k][0]))
            cur, tot = [], 0
            for k in plain:
                n = len(packs[k][0])
                if n > self.PLAIN_LENS[-1] or n > self.COMPACT_LENS[-1]:  # _fit_grid can cut COMPACT_LENS below PLAIN_LENS
                    if cur:
                        out.append((cur, "compact"))
                        cur, tot = [], 0
                    out.append(([k], "plain"))
                    continue
                if cur and (len(cur) == self.COMPACT_SEQS or tot + n > self.COMPACT_LENS[-1]):
                    out.append((cur, "compact")); cur, tot = [], 0
                cur.append(k); tot += n
            out += [(cur, "compact")] if cur else []
            plain = []
        out += [([plain[j] for j in idx], "plain") for idx in self._chunks([len(packs[k][0]) for k in plain],
                                                                           self.PLAIN_LENS)]
        for kind in ("tree", "cached"):
            tree = [k for k, pk in enumerate(packs) if len(pk[4]) > 1 and (k in cached) == (kind == "cached")]
            if kind == "cached" and self.prefix:  # short requests over a cached template prefix: by length below it
                short = [k for k in tree if packs[k][2].index(1) <= self.PREFIX_ROOT
                         and len(packs[k][0]) - packs[k][2].index(1) <= self.PREFIX_SFX[-1]]
                rest = [len(packs[k][0]) - packs[k][2].index(1) for k in short]
                out += [([short[j] for j in idx], kind) for idx in self._chunks(rest, self.PREFIX_SFX, None,
                                                                                self._prefix_rows())]
                tree = [k for k in tree if k not in set(short)]
            roots = [packs[k][2].index(1) for k in tree]
            rest = [len(packs[k][0]) - r for k, r in zip(tree, roots)]
            out += [([tree[j] for j in idx], kind) for idx in self._chunks(roots, self.PLAIN_LENS, rest,
                                                                           self.TREE_ROWS[-1])]
        return out

    @staticmethod
    def _reads_root(pk):
        """Whether a branched unit reads out inside its root (a prompt that is the root itself, or ends inside it):
        a cached state of the root (a hit) skips pass 1, which gives that readout."""
        return len(pk[4]) > 1 and min(pk[3]) < pk[2].index(1)

    def _cache_keys(self, groups, units):
        """Per unit, the state-cache key of its root when the root is the state prefix its group was cut at (None
        otherwise), and the cached keys / values of the units whose root is in the cache. A unit with a prompt that ends
        at the cut (the state itself asked, library use: basal-serve adds a question) reads out inside its root, which a
        hit does not compute: it stores its state, and runs pass 1 again on every call (_reads_root)."""
        if self.state_cache is None:
            return None, {}
        keys, hits = [], {}
        for k, (pk, _, g, _) in enumerate(units):
            cut = groups[g][2] if len(groups[g]) > 2 else None
            root = pk[2].index(1) if len(pk[4]) > 1 else None
            if cut and root == cut:
                root_toks = pk[0][:root]
                if self.pb:
                    bidir = int(getattr(pk, "bidir", 0))
                    canonical = (bidir == root) if root <= self.pb["max_prefix"] else (bidir == 0)
                    key = (self.state_cache.key(root_toks) if canonical
                           else self.state_cache.key(list(root_toks) + [-1, bidir]))
                else:
                    key = self.state_cache.key(root_toks)
            else:
                key = None
            keys.append(key)
            if key is not None and not self._reads_root(pk):
                e = self.state_cache.get(key)
                if e is not None:
                    hits[k] = e
        return keys, hits

    def _split_roots(self, units, hits):
        """The parts of a group that _units split (more than BRANCH_TOKENS below its root: a rank stage over hundreds
        of passages in one context, navigate's last stage) with the same root beyond the largest graph: each part ran
        pass 1 of that root on its own (one unit per forward, uncompiled or in chunks), the same forward of the same
        tokens, so the first part's keys / values are what every other part would compute, and the others read them
        instead (_run_shared). Parts are cut as before (each at its own common prefix, or at the state with
        --state-cache-gb); only roots of the same tokens are shared, never a part with a readout inside the root (a
        prompt that is the root itself: it needs pass 1), nor a root from the state cache (a hit: no pass 1 anyway).
        -> {unit: (share id, whether it can read a root computed before it)}; parts of a root no other part reads are
        left out. Models read one way only: a prefix-bidirectional or dual model (self.pb) keeps one root per part, as
        before (its gate on a long rank list in one context was not byte-identical: until that is understood)."""
        if not self.SHARE_SPLIT_ROOTS or self.pb:
            return {}
        by = {}
        for k, (pk, _, g, _) in enumerate(units):
            if k in hits or len(pk[4]) == 1:
                continue
            p = pk[2].index(1)
            if p > self.PLAIN_LENS[-1]:
                by.setdefault((g, tuple(pk[0][:p]), getattr(pk, "bidir", 0)), []).append(k)
        share = {}
        for sid, ks in enumerate(ks for ks in by.values() if len(ks) > 1):
            reads = {k: min(units[k][0][3]) >= units[k][0][2].index(1) for k in ks}
            if sum(reads.values()) >= (2 if reads[ks[0]] else 1):  # someone reads a root computed before it
                share.update({k: (sid, r) for k, r in reads.items()})
        return share

    @torch.no_grad()
    def run_shared(self, groups, policy=None, done=None):
        """All forwards of the call are launched first; each one's option probabilities are copied to pinned host
        memory behind it, so the readouts are collected in launch order while later forwards still run. done(k, res)
        (optional) is called for group k as soon as all its units are read out."""
        compile_apply()  # (this thread: a server's worker)
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            return self._run_shared(groups, done)

    def _varloop_exit_probs(self, packs, idx, lids):
        """Batched Coda-Lens adaptive early exit for plain / two-way VarLoop units -> probs tensor [len(lids), K]."""
        # (a plain unit is one prompt repeated, all read at one position; prompts of it with other option codes get a
        # row of their own, so each decides its early exit, the Coda-Lens and pass-1 guard confidences, on its own
        # codes. With one set of codes per unit, as every request with distinct prompts, the rows are the units)
        ridx, row_lids, prow = [], [], []
        off = 0
        for k in idx:
            seen = {}
            for x in lids[off: off + len(packs[k][3])]:
                if tuple(x) not in seen:
                    seen[tuple(x)] = len(ridx)
                    ridx.append(k)
                    row_lids.append(x)
                prow.append(seen[tuple(x)])
            off += len(packs[k][3])
        idx = ridx
        b = len(idx)
        L = max(len(packs[k][0]) for k in idx)
        h_ids, _, _, rows, cols, _ = self._host_rows(packs, idx, b, L)
        ids = self._to_dev(h_ids)
        h_ro = np.zeros((b, 1), dtype=np.int64)
        for r, c in zip(rows, cols):
            h_ro[r, 0] = c
        ro = self._to_dev(torch.from_numpy(h_ro))
        has_tw = any(getattr(packs[k], "two_way", False) or getattr(packs[k], "bidir", 0) for k in idx)
        twl = None
        if has_tw:
            h_tw = np.full(b, -1, dtype=np.int64)
            for r, c in zip(rows, cols):
                if getattr(packs[idx[r]], "two_way", False):
                    h_tw[r] = c
                elif getattr(packs[idx[r]], "bidir", 0):
                    h_tw[r] = packs[idx[r]].bidir - 1
            twl = self._to_dev(torch.from_numpy(h_tw))
        vg = self.varloop_graph
        chunk_unsafe = (
            vg.num_passes > 1 and (
                getattr(self, "_v6v7_op", False)
                or vg.v6v7 is not None
                or (vg.rt_cfg.workset and not vg._has_moe)
                or vg.rt_cfg.postcoda_clean_cd > 0.0
                or vg.exit_tau is not None
                or getattr(vg, "needs_readout_for_guard", False)
            )
        )
        can_chunk = (not chunk_unsafe and b == 1 and not has_tw
                     and all(i == len(packs[idx[0]][0]) - 1 for i in packs[idx[0]][3]))
        if can_chunk and L > getattr(self, "_vl_oom_limit", 1 << 30):
            h_out = self._continue(list(packs[idx[0]][0]))[1][None]
        else:
            try:
                if getattr(self, "u1a16_compact", False):
                    # the compact graph reads the codes itself (its sparse head never builds full-vocabulary logits)
                    _, p_out, _ = vg.forward_with_exit(
                        ids, ro, self._code_readout(), row_lids, twl=twl)
                    if prow == list(range(b)):
                        return p_out
                    return p_out.index_select(0, self._to_dev(torch.tensor(prow, dtype=torch.long)))
                h_out, _, _ = vg.forward_with_exit(
                    ids, ro, self._code_readout(), row_lids, twl=twl)
            except torch.OutOfMemoryError as e:
                if not can_chunk:
                    raise
                traceback.clear_frames(e.__traceback__)
                torch.cuda.empty_cache()
                self.one_forward = min(self.one_forward, L - 1)
                self._vl_oom_limit = min(getattr(self, "_vl_oom_limit", 1 << 30), L - 1)
                h_out = self._continue(list(packs[idx[0]][0]))[1][None]
        if prow != list(range(b)):
            h_out = h_out[self._to_dev(torch.tensor(prow, dtype=torch.long))]
        W, col_idx, pad_m = self._rows(lids)
        return CodeReadout.probs_of(self._code_logits(h_out, W), col_idx, pad_m)

    def _run_shared(self, groups, done):
        units = self._units(groups)
        packs = [u[0] for u in units]
        cuda = self.dev.type == "cuda"
        pending = []
        keys, hits = self._cache_keys(groups, units)
        self._extend_states(units, keys, hits)
        share = self._split_roots(units, hits)
        left = {}  # per shared root: its parts that read it and have not run yet
        for sid, r in share.values():
            left[sid] = left.get(sid, 0) + r
        kept, held = {}, [0]  # per shared root: its keys / values ({"kv": ...}, _tree_hidden); their bytes
        try:
            for idx, kind in self._forwards(units, hits):
                with self._launch:  # the static buffers of a graph are shared by concurrent calls
                    if (kind in ("plain", "llama_flat") and self.varloop_graph is not None
                            and (self.varloop_graph.exit_tau is not None
                                 or getattr(self.varloop_graph, "needs_readout_for_guard", False))):
                        if kind == "llama_flat" and self.llama is not None:
                            has_tw = bool(self.two_way or self.pb)
                            _, p, _ = self.varloop_graph.forward_flat_with_exit(
                                packs, idx, self.tok.pad_token_id, self._code_readout(),
                                [x for k in idx for x in units[k][1]], has_tw=has_tw)
                        else:
                            p = self._varloop_exit_probs(packs, idx, [x for k in idx for x in units[k][1]])
                    else:
                        if kind == "llama_flat":
                            h = self._llama_flat_hidden(packs, idx)
                        elif kind == "compact":
                            h = self._compact_hidden(packs, idx)
                        elif kind == "plain":
                            h = self._plain_hidden(packs, idx)
                        else:
                            sid, reads = share.get(idx[0], (None, False)) if len(idx) == 1 else (None, False)
                            root = None
                            if sid is not None:
                                left[sid] -= reads
                                root = kept[sid] if reads and sid in kept else {} if left[sid] else None
                            cache = () if keys is None else ([keys[k] for k in idx], [hits.get(k) for k in idx])
                            if root is None:
                                h = self._tree_hidden(packs, idx, *cache)
                            else:
                                h = self._tree_hidden(packs, idx, *(cache or (None, None)), root)
                            if sid is not None:
                                self._keep_root(sid, root, kept, held, left[sid], packs[idx[0]][2].index(1))
                        W, cols, pad = self._rows([x for k in idx for x in units[k][1]])
                        p = CodeReadout.probs_of(self._code_logits(h, W), cols, pad)
                    if cuda:
                        host = torch.empty(p.shape, dtype=p.dtype, pin_memory=True)
                        host.copy_(p, non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record()
                        pending.append((idx, host, ev))
                    else:
                        pending.append((idx, p, None))
        finally:
            kept.clear()  # (an error on the way: the buffers go with it)
        res = [[None] * len(g[0]) for g in groups]
        left = [0] * len(groups)
        for u in units:
            left[u[2]] += 1
        for idx, host, ev in pending:
            if ev is not None:
                ev.synchronize()
            rows, j = host.tolist(), 0
            for k in idx:
                _, lids, g, a = units[k]
                res[g][a: a + len(lids)] = [r[: len(x)] for r, x in zip(rows[j: j + len(lids)], lids)]
                j += len(lids)
                left[g] -= 1
                if left[g] == 0 and done is not None:
                    done(g, res[g])
        return res

    def _keep_root(self, sid, root, kept, held, left, n):
        """After a forward of a part of shared root sid (_split_roots; n tokens): keep the keys / values it computed
        while other parts still read them, within SPLIT_ROOT_BYTES for the whole call (a root beyond that is computed
        again by each part, as before); drop them after the last reader (a root in chunks: its blocks back to the GPU,
        as _tree_hidden does)."""
        if left and sid not in kept and root and "kv" in root:
            size = sum(k.nbytes + v.nbytes for k, v in root["kv"])
            if held[0] + size <= self.SPLIT_ROOT_BYTES:
                kept[sid], held[0] = root, held[0] + size
        elif not left and sid in kept:
            e = kept.pop(sid)
            held[0] -= sum(k.nbytes + v.nbytes for k, v in e["kv"])
            e.clear()
            if n > max(self.PLAIN_LENS[-1], self.one_forward) and self.dev.type == "cuda":
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _long_hidden(self, pack, key=None, hit=None, between=None, last_root=None):
        """One unit of the long lane -> hidden states at its readout positions: a single prompt in one layered forward;
        a branched unit in the two passes over fresh key / value buffers (pass 1 layered, or the cached state; pass 2
        uncompiled). The static buffers of the main lane's graphs are never touched. last_root (a dict, run_long's):
        the previous unit's root, its pass 1 kept for the next parts of a split group, as the main lane does (pass 1
        ran again for each part)."""
        t, pp, sg, last, par = pack
        twl = getattr(pack, "twl", -1)  # a two-way prompt or a prefix read both ways (dual / prefix models)
        tw = self._to_dev(torch.tensor([twl])) if twl >= 0 else None
        if len(par) == 1:
            return self._forward_layered(self._to_dev(torch.tensor([t])), None, between, twl=tw)[0, last]
        P = sg.index(1)  # block 0 (the root) comes first and is contiguous
        h1 = None
        rk = (tuple(t[:P]), twl)
        if hit is not None:
            kv = [(k[None], v[None]) for k, v in hit]
        elif last_root is not None and last_root.get("root") == rk:
            kv, h1 = last_root["kv"], last_root["h1"]  # (pass 2 only reads the root's keys / values)
        else:
            if last_root is not None:
                last_root.clear()  # (the previous root's buffers freed before this one's are made)
            kv = self._kv_new(P)
            h1 = self._forward_layered(self._to_dev(torch.tensor([t[:P]])), kv, between, twl=tw)[0]
            if key is not None and self.state_cache is not None:
                self.state_cache.put(key, [(k[0].clone(), v[0].clone()) for k, v in kv], tokens=t[:P])
            if last_root is not None:
                last_root.update(root=rk, kv=kv, h1=h1)
        n = len(t) - P
        seg2, par2 = np.array([[x - 1 for x in sg[P:]]]), [[-1 if q <= 0 else q - 1 for q in par[1:]]]
        if self._cascades(n):
            h2 = self._forward_cascade(np.array([t[P:]]), np.array([pp[P:]]), kv,
                                       _varlen_tree(seg2, par2, [P], kv[0][0].shape[2], self._to_dev,
                                                    self.fuse_merge))[0]
        else:
            if self.llama is not None:  # LlamaGraph takes a TreeMask only, as in _continue
                m2 = self._tree_mask(seg2, par2, [P], n)
            else:
                m2 = self._mask_from_seg(self._to_dev(torch.from_numpy(seg2)), par2)                # [1, 1, n, n]
                m2 = torch.cat([torch.zeros((1, 1, n, P), dtype=m2.dtype, device=self.dev), m2], -1)  # the root
            h2 = self._forward_suffix(self._to_dev(torch.tensor([t[P:]])), m2, self._to_dev(torch.tensor([pp[P:]])),
                                      kv)[0]
        assert h1 is not None or min(last) >= P, "a readout inside a cached root"
        return torch.stack([h1[i] if i < P else h2[i - P] for i in last])

    @property
    def long_lane_refused(self):
        """Why the long lane (run_long) does not serve this engine, or None. A looped model (varloop.json): its Gemma 4
        forward does not give the GPU back between layers, and its early exit and serving policy are the main lane's
        only, so a request would be answered otherwise in the long lane (basal-serve leaves it out)."""
        if self.varloop_graph is not None:
            return "a looped model (varloop.json)"
        return None

    @torch.no_grad()
    def run_long(self, groups, policy=None, between=None):
        """The long lane's engine call (basal-serve --long-lane): every unit of the groups on its own, uncompiled and
        one decoder layer at a time (between(i) before layer i), over fresh key / value buffers, so it can run while
        the main lane's graphs replay; the state cache is shared with the main lane. -> the option probabilities of
        every prompt, as run_shared."""
        if self.long_lane_refused:
            raise ValueError(f"the long lane does not serve {self.long_lane_refused}; use the main lane (run_shared)")
        compile_apply()
        units = self._units(groups)
        keys, hits = self._cache_keys(groups, units)
        self._extend_states(units, keys, hits)
        last_root = {}  # (the parts of a split group are consecutive units)
        probs = [self._readout(self._long_hidden(pk, keys[k] if keys else None, hits.get(k), between, last_root), lids)
                 for k, (pk, lids, _, _) in enumerate(units)]
        return self._assemble(groups, units, probs)


class ExitHead(torch.nn.Module):
    """Trained early-exit head: RMSNorm (initialised from the final norm) + residual low-rank adapter, followed by the
    frozen LM head restricted to the option letters."""

    def __init__(self, final_norm, d, r=256):
        super().__init__()
        self.norm = type(final_norm)(d, eps=final_norm.variance_epsilon)
        self.a = torch.nn.Linear(d, r, bias=False)
        self.b = torch.nn.Linear(r, d, bias=False)

    def forward(self, h):
        x = self.norm(h.float())
        return x + self.b(self.a(x))


class ExitGraphBackend(GraphBackend):
    """Shared-prefix fast path split into CUDA-graph segments at the exit layers. After each segment the exit heads
    score the letters at the readout positions; if every readout in the chunk reaches the threshold of that layer the
    chunk stops there (a batch stops only as a whole). `policy` selects the thresholds per request: "off" = always the
    final layer, or an agreement level calibrated in advance ("0.999", "0.995", "0.99", "0.98")."""

    KIND = "exit"  # its own run_shared: no early readouts, one call at a time (KIND_CAPS)
    COLD_CAPTURE = False  # its segments warm up every shape, as before

    LENS = [128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 3072]
    BATCHES = [1, 2, 4, 8, 16, 32]

    def __init__(self, model_dir, dtype="bfloat16", quant=None, compile=False, heads_dir=None, default_policy="off",
                 attn="auto", merge="auto"):
        # no --adapter: the exit heads and their thresholds were trained on the base model's hidden states
        refuse_looped(model_dir, "fast-exit")  # (its segments run the plain layers: no loop)
        super().__init__(model_dir, dtype, quant, compile=False, shared=True, warm=False, attn=attn, merge=merge)
        hd = Path(heads_dir) if heads_dir else Path(model_dir) / "exit_heads"
        # (explicit: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD turns off torch's default only where a call does not set it)
        ck = torch.load(hd / "heads.pt", map_location="cpu", weights_only=True)
        th = json.loads((hd / "thresholds.json").read_text(encoding="utf-8"))
        self.policies = {k: {int(L): t for L, t in v["taus"].items() if t <= 1.0} for k, v in th["levels"].items()}
        self.policies["off"] = {}
        if default_policy not in self.policies:  # (else every request without its own policy failed)
            raise ValueError(f"--early-exit {default_policy}: not a level of {hd / 'thresholds.json'} (one of "
                             f"{', '.join(sorted(self.policies))})")
        missing = sorted({L for pol in self.policies.values() for L in pol} - {int(L) for L in ck["layers"]})
        if missing:
            raise ValueError(f"{hd}: thresholds for layers without an exit head in heads.pt: {missing}")
        self.default_policy = default_policy
        self.exits = sorted({L for pol in self.policies.values() for L in pol})
        H = self.model.config.hidden_size
        self.heads = torch.nn.ModuleDict({str(L): ExitHead(self.model.model.norm, H, ck["rank"]) for L in ck["layers"]})
        self.heads.load_state_dict(ck["state"])
        self.heads = self.heads.to(self.dev).eval()
        n = len(self.model.model.layers)
        self.bounds = [0] + self.exits + [n]
        self.segs = [self._seg_fn(a, b, b == n) for a, b in zip(self.bounds, self.bounds[1:])]
        if compile:
            compile_set("dynamo", cache_size_limit=64)
            self.segs = [compile_llama(f, dynamic=True) for f in self.segs]
        self.stats = {}
        self._kv = None  # its segments read whole masked rows: the key / value buffer of pass 1 is never used
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        for L in self.LENS:
            for b in self.BATCHES:
                if b * L <= self.TOKEN_BUDGET or b == 1:
                    self._graph_exit(b, L)

    def _seg_fn(self, a, b, last):
        mm = self.model.model

        @torch.no_grad()
        def f(h, mask, pos, cos, sin):
            for layer in mm.layers[a:b]:
                h = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
                h = h[0] if isinstance(h, tuple) else h
            return mm.norm(h) if last else h
        return f

    def _graph_exit(self, b, L):
        key = ("e", b, L)
        if key in self.graphs:
            return self.graphs[key]
        mm = self.model.model
        ids = torch.full((b, L), self.tok.pad_token_id, dtype=torch.long, device=self.dev)
        pos = torch.arange(L, device=self.dev)[None].expand(b, L).contiguous()
        mask = self._mask_from_seg(torch.ones((b, L), dtype=torch.long, device=self.dev))

        @torch.no_grad()
        def emb():
            h = mm.embed_tokens(ids)
            cos, sin = mm.rotary_emb(h, pos)
            return h, cos, sin
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                h, cos, sin = emb()
                for f in self.segs:
                    h = f(h, mask, pos, cos, sin)
        torch.cuda.current_stream().wait_stream(st)
        graphs, outs = [], []
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            h, cos, sin = emb()
            h = self.segs[0](h, mask, pos, cos, sin)
        graphs.append(g); outs.append(h)
        for f in self.segs[1:]:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                h = f(outs[-1], mask, pos, cos, sin)
            graphs.append(g); outs.append(h)
        self.graphs[key] = (graphs, ids, mask, pos, outs)
        return self.graphs[key]

    @torch.no_grad()
    def run(self, prompts, ids_list, policy=None):
        return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)], policy)]

    @_one_call
    @torch.no_grad()
    def run_shared(self, groups, policy=None):
        compile_apply()
        taus = self.policies[policy or self.default_policy]
        units = self._units(groups)
        res = [None] * len(units)
        for idx in self._chunks([len(u[0][0]) for u in units]):
            if len(units[idx[-1]][0][0]) > self.LENS[-1]:
                for k in idx:
                    res[k] = self._long(units[k][0], units[k][1])
                continue
            L = self._bucket(max(len(units[k][0][0]) for k in idx), self.LENS)
            b = self._bucket(len(idx), self.BATCHES)
            graphs, ids, mask, pos, outs = self._graph_exit(b, L)
            ri, ci = self._fill([u[0] for u in units], idx, b, L, ids, mask, pos)
            lids = [x for k in idx for x in units[k][1]]
            W, cols, pad = self._rows(lids)
            probs, depth = None, self.bounds[-1]
            for s, g in enumerate(graphs):
                g.replay()
                if s < len(self.exits) and self.exits[s] in taus:
                    Lx = self.exits[s]
                    z = self._code_logits(self.heads[str(Lx)](outs[s][ri, ci]), W)
                    p = torch.softmax(z.float().gather(1, cols).masked_fill(pad, float("-inf")), -1)
                    if float(p.max(-1).values.min()) >= taus[Lx]:
                        probs, depth = [row[: len(x)] for row, x in zip(p.tolist(), lids)], Lx
                        break
            if probs is None:
                probs = self._letters(self._code_logits(outs[-1][ri, ci], W), cols, pad, lids)
            key = (policy or self.default_policy, depth)
            self.stats[key] = self.stats.get(key, 0) + len(idx)
            j = 0
            for k in idx:
                n = len(units[k][1]); res[k] = probs[j: j + n]; j += n
        return self._assemble(groups, units, res)


class MPSBackend(GraphBackend):
    """The shared-prefix packing (prefix trie, SOAM) and token-budget batching of GraphBackend, run as plain forwards
    without CUDA graphs: on the Apple GPU through PyTorch MPS, or on the CPU (no MPS, or device="cpu"), where a
    request's state is then computed once instead of once per prompt as in EagerBackend. Rows are padded on the right
    to the longest packed row of the chunk."""

    KIND = "mps"  # its own run_shared: no early readouts, one call at a time (KIND_CAPS)

    def __new__(cls, model_dir=None, *args, **kwargs):
        """MPSBackend(model_dir, ...) of a Qwen3.5 model with prefix sharing is refused (gdn_mps_refused) before
        anything is loaded; with BASAL_EXPERIMENTAL_GDN_MPS=1 it builds GDNMPSBackend (basal/gdn_graph.py), which
        carries the recurrent state through both passes."""
        if cls is MPSBackend and model_dir is not None and kwargs.get("shared", args[1] if len(args) > 1 else True):
            from .gdn_graph import GDNMPSBackend, is_gdn
            if is_gdn(model_dir):
                if os.environ.get("BASAL_EXPERIMENTAL_GDN_MPS") != "1":
                    raise ValueError(gdn_mps_refused(model_dir))
                return super().__new__(GDNMPSBackend)
        return super().__new__(cls)

    def __init__(self, model_dir, dtype="bfloat16", shared=True, device=None, adapter=None):
        from .varloop import is_varloop_dir
        if is_varloop_dir(model_dir):
            raise ValueError(varloop_refused(model_dir, "mps"))
        why = rope_length_refused(model_dir, "mps")
        if why:
            raise ValueError(f"{model_dir}: {why}")
        if shared and (why := noncausal_refused(model_dir, "mps")):
            raise ValueError(f"{model_dir}: {why}")
        what = recurrent_layers(model_dir) if shared else None  # without sharing: EagerBackend's forwards (exact)
        if what:
            from .gdn_graph import is_gdn
            raise ValueError(recurrent_refused(model_dir, what, is_gdn(model_dir)))
        mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        device = device or ("mps" if mps else "cpu")
        EagerBackend.__init__(self, model_dir, dtype, device, adapter=adapter)
        if shared:  # (packed rows padded past the context: fix_dynamic_rope)
            fix_dynamic_rope(self.model)
        cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        if shared and self.g4 is None and has_sliding_window(cfg):
            raise ValueError(f"{model_dir}: --mode mps shares prefixes through one mask of the transformers forward, which "
                             "every layer reads as it is: the sliding-window layers would read whole states. Use the "
                             "engine's own Gemma 4 forward (--eager-forward basal, the default) or --mode eager")
        if self.g4 is None and torch.device(device).type == "mps" and dtype in ("float16", torch.float16):
            from transformers import AttentionInterface, AttentionMaskInterface
            from transformers.masking_utils import sdpa_mask
            AttentionInterface.register("basal_fp32_masked", fp32_masked_attention)
            AttentionMaskInterface.register("basal_fp32_masked", sdpa_mask)  # (the masks "sdpa" gets)
            self.model.config._attn_implementation = "basal_fp32_masked"
        self._init_packing(torch.device(device), shared)

    def _oversize(self, pack, n):
        """On the CPU (cascade_ok models) the branch pass runs in parts of whole top-level subtrees over one root
        (_cascade): a unit is split only when its prompts have no common root or one top-level subtree (a question with
        its option orders, ...) holds more than BRANCH_TOKENS tokens; splitting then moves its shared block into the
        root of the smaller units."""
        if self.dev.type != "cpu" or not cascade_ok(self.model.config):
            return GraphBackend._oversize(self, pack, n)
        top, size = [], {}  # the top-level subtree of every block (block 0 = the root); its tokens
        for b, p in enumerate(pack[4]):
            top.append(b if p <= 0 else top[p])
        for s in pack[2]:
            if s > 0:
                size[top[s]] = size.get(top[s], 0) + 1
        return pack[4].count(-1) > 1 or max(size.values(), default=0) > self.BRANCH_TOKENS

    @torch.no_grad()
    def run(self, prompts, ids_list):
        if not self.shared:
            return EagerBackend.run(self, prompts, ids_list)
        return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)])]

    @_one_call
    @torch.no_grad()
    def run_shared(self, groups, policy=None):
        # Gemma 4 (basal-omni): the engine's own forward, as --mode eager runs it: its masks per layer type keep the
        # sliding window (one trie mask through the transformers forward reaches every layer as it is), and each
        # group's shared prefix is computed once
        if not self.shared or self.g4 is not None:
            return EagerBackend.run_shared(self, groups)
        try:  # the MPS allocator's freed blocks back after the call, as EagerBackend's calls do (_mps_release)
            units = self._units(groups)
            probs = [None] * len(units)
            for idx in self._chunks([len(u[0][0]) for u in units]):
                if len(units[idx[-1]][0][0]) > self.LENS[-1]:
                    for k in idx:
                        probs[k] = self._long(units[k][0], units[k][1])
                    continue
                L = max(len(units[k][0][0]) for k in idx)
                ids, pos, seg, rows, cols, parents = self._host_rows([u[0] for u in units], idx, len(idx), L)
                h = self._forward_masked(ids.to(self.dev), self._mask_from_seg(seg.to(self.dev), parents),
                                         pos.to(self.dev))
                pr = self._readout(h[rows, cols], [x for k in idx for x in units[k][1]])
                j = 0
                for k in idx:
                    n = len(units[k][1]); probs[k] = pr[j: j + n]; j += n
            return self._assemble(groups, units, probs)
        finally:
            self._mps_release()


VLLM_PRESETS = {
    # --vllm-preset: repeatable. The weights are the checkpoint's own (bf16, or a ModelOpt FP8 / NVFP4 port): bf16
    # weights quantised to FP8 at load time cost basal-omni 0.5-9.5 points of automation at 1%
    "default": False,
    "deterministic": True,   # batch-invariant kernels, no prefix cache, no chunked prefill: answers independent of load
}


def vllm_args(cfg, preset="default", media=False, fast_prefill=True):
    """vLLM engine arguments and environment of a --vllm-preset for a model's config.json -> (kwargs, env).
    fast_prefill:
    models whose last layers reuse earlier layers' keys and values (Gemma 4 E2B / E4B: num_kv_shared_layers) run those
    layers at the answer position only during prefill (vLLM's kv_sharing_fast_prefill, YOCO); the generated token, the
    only one basal reads, is the same, prompt log-probabilities would not be. media (--media on): at most
    media.MAX_ITEMS items per prompt of the media the model takes, no video; Gemma 4 Unified models (basal-omni-1.1-max)
    with vllm_unified's patch, in vLLM's worker as its worker extension. A text-only server still loads the
    encoders: without them (language_model_only) vLLM 0.31 picks another attention backend for Gemma 4 on an H100
    (FlashAttention instead of Triton + FlashAttention) and keeps fewer KV tokens (mini: 911k instead of 978k)."""
    if preset not in VLLM_PRESETS:
        raise ValueError(f"unknown --vllm-preset {preset!r} (one of: {', '.join(VLLM_PRESETS)})")
    invariant = VLLM_PRESETS[preset]
    text = cfg.get("text_config") or cfg
    kw, env = {}, {}
    if invariant:
        # batch-invariant kernels without the prefix cache and without chunked prefill: with them, a request's numbers
        # depend on the states earlier requests left in the cache and on where the scheduler cut a long prompt (the
        # 31B FP8 port, 2,000 decisions at 32 in flight, two runs: 96.9% the same top answer with the prefix cache,
        # 99.95% without; basal-omni-1.1-max without it: every decision with 2-10 options bit-identical, 95.6% of
        # those with 11-127). Triton attention: vLLM's batch-invariant FlashAttention is FlashAttention 2, which takes
        # heads up to 256 wide (Gemma 4's global layers: 512; vLLM 0.31)
        env["VLLM_BATCH_INVARIANT"] = "1"
        kw.update(enable_prefix_caching=False, enable_chunked_prefill=False, attention_backend="TRITON_ATTN")
    if fast_prefill and text.get("num_kv_shared_layers"):
        kw["kv_sharing_fast_prefill"] = True
    if media:
        from .media import MAX_ITEMS, kinds_of
        from .vllm_unified import ENV, WORKER_EXTENSION, is_unified
        kw["limit_mm_per_prompt"] = {k: MAX_ITEMS if k in kinds_of(cfg) else 0 for k in ("image", "audio", "video")}
        if is_unified(cfg):  # basal-omni-1.1-max: the image attention and audio counts of the model (vllm_unified.py)
            kw["worker_extension_cls"], env[ENV] = WORKER_EXTENSION, "1"
    return kw, env


_VLLM_ENVIRON = {}  # variables a VLLMBackend of this process set in os.environ -> each one's value before (None: unset)


def vllm_environ(env):
    """Put a --vllm-preset's environment (vllm_args) in os.environ for the vLLM engine about to start, which reads it
    when it starts. What an earlier VLLMBackend of this process set goes back to its value from before that first: it
    stayed, so basal-bench --modes vllm@deterministic vllm ran the second mode on batch-invariant kernels too. Each
    value stays set while its engine runs (an engine in this process may read it after its start)."""
    for k, old in _VLLM_ENVIRON.items():
        if old is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = old
    _VLLM_ENVIRON.clear()
    for k, v in env.items():
        _VLLM_ENVIRON[k] = os.environ.get(k)
        os.environ[k] = v


class _VLLMOverlap:
    """vLLM's AsyncLLM behind LLM.generate's interface (basal-serve --vllm-overlap on): the prompts of several engine
    calls at once go to one running engine, whose scheduler batches them together, so the GPU does not wait between
    one call's readouts and the next call's prompts (with LLM.generate, one call at a time, it idles there). Engine
    arguments and scheduler limits as LLM's (its defaults: seed 0, no stats log; LLM_CLASS usage context). The engine
    runs on an asyncio loop of its own thread; generate() blocks the calling thread only."""

    def __init__(self, **kw):
        import asyncio
        import itertools
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.usage.usage_lib import UsageContext
        from vllm.v1.engine.async_llm import AsyncLLM
        args = AsyncEngineArgs(**{"seed": 0, "disable_log_stats": True, **kw})
        self.loop = asyncio.new_event_loop()
        thread = threading.Thread(target=self.loop.run_forever, name="basal-vllm", daemon=True)
        thread.start()

        async def start():
            return AsyncLLM.from_engine_args(args, usage_context=UsageContext.LLM_CLASS)
        try:
            self.engine = asyncio.run_coroutine_threadsafe(start(), self.loop).result()
        except BaseException:  # the engine did not start: its loop and thread stop too (they ran on, one per failure)
            self.loop.call_soon_threadsafe(self.loop.stop)
            thread.join(10)
            if not thread.is_alive():
                self.loop.close()
            raise
        self.ids = itertools.count()

    def generate(self, reqs, sps, use_tqdm=False):
        """-> the final RequestOutput of every prompt, in order (as LLM.generate)."""
        import asyncio

        async def every():
            rids = [f"basal-{next(self.ids)}" for _ in reqs]
            done = set()

            async def one(rid, r, sp):
                out = None
                async for out in self.engine.generate(r, sp, request_id=rid):
                    pass
                done.add(rid)
                return out

            tasks = [asyncio.create_task(one(rid, r, sp)) for rid, r, sp in zip(rids, reqs, sps)]
            try:
                return await asyncio.gather(*tasks)
            except BaseException:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                abort = getattr(self.engine, "abort", None)
                if abort is not None:
                    for rid in rids:
                        if rid not in done:
                            try:
                                res = abort(rid)
                                if asyncio.iscoroutine(res):
                                    await res
                            except Exception:
                                pass
                raise

        return asyncio.run_coroutine_threadsafe(every(), self.loop).result()

    def collective_rpc(self, method, *args, **kw):
        """LLM.collective_rpc: a method of every worker (basal/vllm_unified.py's check)."""
        import asyncio
        return asyncio.run_coroutine_threadsafe(self.engine.collective_rpc(method, *args, **kw), self.loop).result()


def vllm_adapter_refused(name, what):
    """--mode vllm --adapter on a model of recurrent-state layers (Qwen3.5): vLLM has no deterministic preset for them
    (--vllm-preset deterministic is refused), and its answers move between starts of the same server (one readout in
    558 by 0.002 on basal-omni-pico), so they could not be shown equal to the merged checkpoint's."""
    return (f"--adapter {name}: --mode vllm does not take an adapter for a model with {what} (Qwen3.5): vLLM has no "
            "deterministic preset for it, so its answers could not be checked against the merged checkpoint's; serve "
            "it with --mode fast or eager, or serve a checkpoint written by basal-fuse-adapter with --mode vllm")


class VLLMBackend(Capable):
    """vLLM backend: bf16 checkpoints and the ModelOpt FP8 / NVFP4 ports, with the engine settings of a --vllm-preset
    (VLLM_PRESETS, vllm_args). One generated token restricted to the option letters; with
    logprobs_mode="processed_logprobs" the log-probabilities are computed after that restriction, so the softmax over
    the letters equals the readout of the other backends. Where vLLM supports it, logprob_token_ids asks for exactly
    the letter ids: vllm-metal ignores the logprobs mode and returns the top-k of the unrestricted vocabulary, which
    can miss a letter. vLLM's automatic prefix caching shares the state between the two option orders. max_options:
    the most option codes one readout asks for (vLLM refuses more log-probabilities than its max_logprobs, default 20,
    so it is raised to the model's prompt format limit: 255 for format 2). vLLM 0.31 accepts at most 128
    logprob_token_ids; a question with more options takes the top-k of the restricted distribution instead, which on
    CUDA (processed log-probabilities) are exactly the allowed codes."""
    KIND = "vllm"

    LOGPROB_TOKEN_IDS = 128  # longest logprob_token_ids list vLLM accepts
    OVERLAP_CALLS = 4        # --vllm-overlap on: engine calls the server runs at once
    lock = threading.Lock()  # one vLLM call at a time (text batches and media requests); a class default for tests
    media_kinds, max_audio_s, unified = (), None, False

    def __init__(self, model_dir, dtype="bfloat16", mem=0.6, max_len=4096, max_options=10, preset="default",
                 fast_prefill=True, media=False, overlap=False, adapter=None):
        refuse_looped(model_dir, "vllm")
        if why := one_way_refused(model_dir, "vllm"):
            raise Refused(why)
        if why := noncausal_refused(model_dir, "vllm"):
            raise Refused(f"{model_dir}: {why}")
        # --adapter: vLLM serves a copy of the checkpoint with the adapter merged (adapter.fused_copy), the weights
        # basal-fuse-adapter writes, so its answers are those of the fused checkpoint
        self.adapter_modules = len(adapter.deltas) if adapter else 0
        if adapter and recurrent_layers(model_dir):
            raise Refused(vllm_adapter_refused(adapter.name, recurrent_layers(model_dir)))
        model_dir = adapter_module.fused_copy(model_dir, adapter) if adapter else model_dir
        cfg_file = Path(model_dir) / "config.json"
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        kw, env = vllm_args(cfg, preset, media=media, fast_prefill=fast_prefill)
        if media:  # --media on: the media the model takes (basal/media.py), as EagerBackend
            from .media import audio_window, kinds_of
            self.media_kinds = kinds_of(cfg)
            if not self.media_kinds:
                raise Refused("--media on: the model has no image or audio encoder (config.json: vision_config, "
                                 "audio_config)")
            pc = Path(model_dir) / "processor_config.json"
            self.max_audio_s = audio_window(json.loads(pc.read_text(encoding="utf-8"))) if pc.exists() else None
        vllm_environ(env)  # before vLLM starts its engine process, which reads it
        unified = self.unified = bool(media and kw.get("worker_extension_cls"))
        if unified:  # Gemma 4 Unified: patch the prompt processor here, the model in vLLM's worker (vllm_unified.py)
            from . import vllm_unified
            vllm_unified.patch()
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.prefill = PREFILL
        self.preset, self.engine_args, self.lock = preset, kw, threading.Lock()
        kw = {**dict(model=str(model_dir), dtype=dtype, gpu_memory_utilization=mem, max_model_len=max_len,
                     enable_prefix_caching=True, logprobs_mode="processed_logprobs", max_logprobs=max(16, max_options)),
              **kw}
        if overlap:  # several calls in flight, batched by vLLM's scheduler (_VLLMOverlap)
            self.llm, self.lock = _VLLMOverlap(**kw), nullcontext()
            self._caps = KIND_CAPS["vllm"]._replace(inflight=self.OVERLAP_CALLS)
        else:
            from vllm import LLM
            self.llm = LLM(**kw)
        if unified:
            vllm_unified.check(self.llm)
        self.context = max_len - 1  # longest prompt: max_model_len holds the one generated token too
        self.context_reason = f"vLLM's --max-len {max_len}"
    def run(self, prompts, ids_list):
        from vllm.inputs import TokensPrompt
        reqs = [TokensPrompt(prompt_token_ids=list(ids)) for ids in EagerBackend.encode(self, prompts)]
        return [p for p, _ in self._generate(reqs, ids_list)]

    def _generate(self, reqs, ids_list):
        """One vLLM call -> [(softmax over the option codes, vLLM's output)]."""
        from vllm import SamplingParams
        import inspect
        exact = "logprob_token_ids" in inspect.signature(SamplingParams).parameters
        sps = [SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(ids), allowed_token_ids=list(ids),
                              **(dict(logprob_token_ids=list(ids)) if exact and len(ids) <= self.LOGPROB_TOKEN_IDS
                                 else {}))
               for ids in ids_list]
        with self.lock:
            outs = self.llm.generate(reqs, sps, use_tqdm=False)
        res = []
        for o, ids in zip(outs, ids_list):
            lp = o.outputs[0].logprobs[0]
            x = torch.tensor(code_logprobs({i: lp[i].logprob for i in ids if i in lp}, ids, "vLLM"),
                             dtype=torch.float32)
            res.append((torch.softmax(x, -1).tolist(), o))
        return res

    def run_media(self, msgs_list, ids_list, images, audio, max_soft_tokens, max_tokens=None):
        """Prompts of one request with media, as EagerBackend.run_media reads them: the chat template's text with one
        placeholder per item, which vLLM's Gemma 4 processor expands with the Hugging Face processor (detail: the
        image's soft tokens). All prompts go into one vLLM call, so they share the request's media and state through
        the prefix cache: [(position probabilities, prompt tokens, media tokens)]."""
        from .media import DETAIL, SAMPLE_RATE
        if self.unified and images and max_soft_tokens > DETAIL["default"]:
            # basal-omni-1.1-max, detail "high" (1,120 soft tokens, past its 1,024-token sliding window): through vLLM
            # 0.31 the eager answer on 54.8% of the media check set's images only (accuracy -29.7 points); "default"
            # passed its gate (97.4%)
            raise RequestError('detail "high" is not served with --mode vllm for Gemma 4 Unified models '
                               '(basal-omni-1.1-max): use detail "default", or --mode eager --media on')
        mm = {k: v for k, v in (("image", list(images)), ("audio", [(a, SAMPLE_RATE) for a in audio])) if v}
        reqs = [{"prompt": self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False) + self.prefill,
                 "multi_modal_data": mm, "mm_processor_kwargs": {"max_soft_tokens": max_soft_tokens}}
                for msgs in msgs_list]
        try:
            outs = self._generate(reqs, ids_list)
        except ValueError as e:  # vLLM: "The decoder prompt (length N) is longer than the maximum model length ..."
            n = re.search(r"\(length (\d+)\) is longer than", str(e))
            if not n:
                raise
            raise RequestError(f"the prompt with its media is {n.group(1)} tokens, more than the {max_tokens or '?'} "
                               "tokens of the context; send fewer or shorter media, or detail \"default\"") from None
        media_ids = {t for t in (getattr(self.tok, "image_token_id", None), getattr(self.tok, "audio_token_id", None))
                     if t is not None}
        return [(p, len(o.prompt_token_ids), sum(t in media_ids for t in o.prompt_token_ids)) for p, o in outs]

    def run_shared(self, groups, policy=None):
        flat = self.run([p for g in groups for p in g[0]], [x for g in groups for x in g[1]])
        return _split(flat, groups)


class SGLangBackend(Capable):
    """SGLang offline engine (1.5). One generated token; the engine returns the log-probabilities of the option letters
    at the answer position (`token_ids_logprob`), and the softmax over them equals the readout of the other backends
    (a softmax over a subset of log-softmax values is the softmax over the same logits). RadixAttention shares the
    state between the option orders of one question and between the questions of one request."""
    KIND = "sglang"

    def __init__(self, model_dir, dtype="bfloat16", mem=0.6, max_len=4096, adapter=None):
        refuse_looped(model_dir, "sglang")
        if why := one_way_refused(model_dir, "sglang"):
            raise Refused(why)
        if why := noncausal_refused(model_dir, "sglang"):
            raise Refused(f"{model_dir}: {why}")
        import sglang
        # --adapter: SGLang serves a copy of the checkpoint with the adapter merged, as vLLM (VLLMBackend)
        self.adapter_modules = len(adapter.deltas) if adapter else 0
        model_dir = adapter_module.fused_copy(model_dir, adapter) if adapter else model_dir
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.prefill = PREFILL
        self.llm = sglang.Engine(model_path=str(model_dir), dtype=dtype, mem_fraction_static=mem,
                                 context_length=max_len, log_level="error")
        self.context = max_len - 1  # longest prompt: the context holds the one generated token too
        self.context_reason = f"SGLang's --max-len {max_len}"

    @staticmethod
    def _letters(meta, ids):
        """meta_info["output_token_ids_logprobs"][0] -> logprob per requested id ((logprob, token_id, text) tuples)."""
        got = {int(x[1]): float(x[0]) for x in meta["output_token_ids_logprobs"][0]}
        return code_logprobs(got, ids, "SGLang")

    def run(self, prompts, ids_list):
        enc = [list(ids) for ids in EagerBackend.encode(self, prompts)]
        outs = self.llm.generate(input_ids=enc, sampling_params=[{"max_new_tokens": 1, "temperature": 0.0}] * len(enc),
                                 return_logprob=True, logprob_start_len=-1,
                                 token_ids_logprob=[list(ids) for ids in ids_list])
        return [torch.softmax(torch.tensor(self._letters(o["meta_info"], ids), dtype=torch.float32), -1).tolist()
                for o, ids in zip(outs, ids_list)]

    def run_shared(self, groups, policy=None):
        flat = self.run([p for g in groups for p in g[0]], [x for g in groups for x in g[1]])
        return _split(flat, groups)


def _split(flat, groups):
    out, j = [], 0
    for g in groups:
        out.append(flat[j: j + len(g[0])]); j += len(g[0])
    return out


def _qwen35_interval(cfg, _parent_type=None):
    """For a Qwen3.5 config with explicit layer_types, return (interval, error):
    - (None, None) if not a Qwen3.5 config or layer_types is absent;
    - (k, None) if layer_types is periodic (every k-th layer is full_attention, others linear_attention);
    - (None, reason) if layer_types is nonperiodic or incompatible with mlx-lm."""
    mt = str(cfg.get("model_type") or _parent_type or "")
    if not (mt == "qwen3_5" or mt.startswith("qwen3_5_")):
        return None, None
    types = cfg.get("layer_types")
    if not types:
        return None, None
    if not isinstance(types, list) or not all(t in ("linear_attention", "full_attention") for t in types):
        return None, f"unsupported Qwen3.5 layer_types {types!r} for --mode mlx; serve with --mode eager"
    if "full_attention" not in types:
        return None, "Qwen3.5 config has no full_attention layers, which mlx-lm does not support; serve with --mode eager"
    k = types.index("full_attention") + 1
    expected = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(len(types))]
    if types != expected:
        return None, (f"Qwen3.5 config has nonperiodic layer_types ({types}), which mlx-lm's fixed "
                      "full_attention_interval cannot represent; serve this model with --mode eager")
    explicit = cfg.get("full_attention_interval")
    if explicit is not None and explicit != k:
        return None, (f"Qwen3.5 config has full_attention_interval={explicit} conflicting with layer_types "
                      f"(periodic interval {k}); serve this model with --mode eager")
    return k, None


def _sliding_window_pattern(cfg, _parent_type=None):
    """For Gemma 3 / Cohere 2 configs, validate and derive `sliding_window_pattern` for mlx-lm.
    Returns (pattern_override_or_None, error_or_None)."""
    mt = str(cfg.get("model_type") or _parent_type or "")
    if mt not in ("gemma3", "gemma3_text", "cohere2"):
        return None, None
    default_p = 6 if mt in ("gemma3", "gemma3_text") else 4
    n_layers = cfg.get("num_hidden_layers")
    has_n = isinstance(n_layers, int) and not isinstance(n_layers, bool)
    types = cfg.get("layer_types")
    explicit = cfg.get("sliding_window_pattern")
    if types is not None:
        if not isinstance(types, list) or not types or not all(
            t in ("sliding_attention", "full_attention") for t in types
        ):
            return None, f"unsupported {mt} layer_types {types!r} for --mode mlx; serve this model with --mode eager"
        if has_n and n_layers != len(types):
            return None, (f"{mt} config has num_hidden_layers={n_layers} conflicting with len(layer_types)="
                          f"{len(types)}; serve this model with --mode eager")
        if "full_attention" not in types:
            return None, (f"{mt} config has no full_attention layers ({types!r}), which mlx-lm cannot run "
                          "without indexing past its cache; serve this model with --mode eager")
        p = types.index("full_attention") + 1
        expected = ["full_attention" if (i + 1) % p == 0 else "sliding_attention" for i in range(len(types))]
        if types != expected:
            return None, (f"{mt} config has nonperiodic layer_types ({types}), which mlx-lm's fixed "
                          "sliding_window_pattern cannot represent; serve this model with --mode eager")
        if explicit is not None and (not isinstance(explicit, int) or isinstance(explicit, bool) or explicit != p):
            return None, (f"{mt} config has sliding_window_pattern={explicit} conflicting with layer_types "
                          f"(periodic pattern {p}); serve this model with --mode eager")
        if has_n and n_layers < p:
            return None, (f"{mt} config has num_hidden_layers={n_layers} < sliding_window_pattern={p}, which "
                          "mlx-lm cannot run; serve this model with --mode eager")
        return (p if explicit is None else None), None
    eff_p = default_p if explicit is None else explicit
    if not isinstance(eff_p, int) or isinstance(eff_p, bool) or eff_p < 1:
        return None, f"{mt} config has invalid sliding_window_pattern={eff_p!r}; serve this model with --mode eager"
    if has_n and n_layers < eff_p:
        return None, (f"{mt} config has num_hidden_layers={n_layers} < sliding_window_pattern={eff_p}, which "
                      "mlx-lm cannot run; serve this model with --mode eager")
    return None, None


def _cohere_rope_refused(cfg, _parent_type=None):
    """Why --mode mlx cannot serve a Cohere / Cohere2 checkpoint with non-default RoPE scaling: mlx-lm uses plain
    `nn.RoPE` and ignores `rope_scaling` / `rope_parameters` scaling."""
    mt = str(cfg.get("model_type") or _parent_type or "")
    if mt not in ("cohere", "cohere2"):
        return None
    for key in ("rope_scaling", "rope_parameters"):
        val = cfg.get(key)
        if isinstance(val, dict):
            rt = val.get("rope_type") or val.get("type")
            if rt not in (None, "", "default"):
                return (f"{mt} config sets non-default {key} ({rt!r}), which mlx-lm ignores "
                        "(plain nn.RoPE only); serve this model with --mode eager")
    return None


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@functools.lru_cache(maxsize=None)
def _hf_default_rope_theta(model_type):
    """Transformers' default scalar rope_theta for `model_type`, or None when unknown or per-layer."""
    if not model_type:
        return None
    try:
        from transformers import CONFIG_MAPPING
        if model_type not in CONFIG_MAPPING:
            return None
        c = CONFIG_MAPPING[model_type]()
        tc = c.get_text_config() if hasattr(c, "get_text_config") else c
        rp = getattr(tc, "rope_parameters", None)
        if isinstance(rp, dict):
            if "rope_theta" in rp:
                return float(rp["rope_theta"]) if _is_number(rp["rope_theta"]) else None
            return None
        rt = getattr(tc, "rope_theta", None)
        return float(rt) if _is_number(rt) else None
    except Exception:
        return None


def _hf_effective_rope_theta(cfg, _parent_type=None):
    """Resolve the effective scalar RoPE base frequency that Transformers uses for `cfg`, honoring nested
    `rope_parameters["rope_theta"]` precedence over legacy top-level `rope_theta` and model-family defaults."""
    mt = cfg.get("model_type") or _parent_type
    rp = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else None
    rs = cfg.get("rope_scaling") if isinstance(cfg.get("rope_scaling"), dict) else None
    if mt:
        try:
            from transformers import CONFIG_MAPPING
            if mt in CONFIG_MAPPING:
                cls = CONFIG_MAPPING[mt]
                sub_configs = getattr(cls, "sub_configs", None) or {}
                payload = ({"text_config": copy.deepcopy(cfg)}
                           if "text_config" in sub_configs and not isinstance(cfg.get("text_config"), dict)
                           else copy.deepcopy(cfg))
                c = cls.from_dict(payload)
                tc = c.get_text_config() if hasattr(c, "get_text_config") else c
                tf_rp = getattr(tc, "rope_parameters", None)
                if isinstance(tf_rp, dict):
                    if "rope_theta" in tf_rp:
                        return tf_rp["rope_theta"] if _is_number(tf_rp["rope_theta"]) else None
                    return None
                rt = getattr(tc, "rope_theta", None)
                return rt if _is_number(rt) else None
        except Exception:
            pass
    rp_src = rs or rp
    if isinstance(rp_src, dict) and _is_number(rp_src.get("rope_theta")):
        return rp_src["rope_theta"]
    if _is_number(cfg.get("rope_theta")):
        return cfg["rope_theta"]
    return _hf_default_rope_theta(mt)


# Fallback table used only when mlx_lm is not installed (e.g. host-only tests on Linux).
_MLX_DEFAULT_ROPE_THETA_FALLBACK = {
    "llama": 10000.0,
    "mistral": 10000.0,
    "gemma": 10000.0,
    "gemma2": 10000.0,
    "phi3": 10000.0,
    "qwen2": 1000000.0,
    "qwen2_moe": 1000000.0,
    "qwen3": None,
    "qwen3_moe": None,
    "qwen3_5": 100000.0,
    "qwen3_5_text": 100000.0,
    "cohere": 8000000.0,
    "cohere2": 50000.0,
    "granite": None,
    "granitemoe": None,
    "granitemoehybrid": 10000.0,
    "smollm3": 10000.0,
    "starcoder2": 100000.0,
}


@functools.lru_cache(maxsize=None)
def _mlx_default_rope_theta(model_type):
    """(has_rope_theta_field, default_value_or_None) for mlx_lm's ModelArgs of `model_type`."""
    if not model_type:
        return False, None
    mlx_mt = "qwen3_5" if model_type == "qwen3_5_text" else model_type
    try:
        import dataclasses
        import importlib
        import mlx_lm.utils as mlx_utils
        _, args_cls = mlx_utils._get_classes({"model_type": mlx_mt})
        target = args_cls
        if dataclasses.is_dataclass(args_cls) and "rope_theta" not in {f.name for f in dataclasses.fields(args_cls)}:
            mod = importlib.import_module(args_cls.__module__)
            tma = getattr(mod, "TextModelArgs", None)
            if tma is not None and dataclasses.is_dataclass(tma):
                target = tma
        if not dataclasses.is_dataclass(target):
            return False, None
        fmap = {f.name: f for f in dataclasses.fields(target)}
        if "rope_theta" not in fmap:
            return False, None
        default = fmap["rope_theta"].default
        if default is dataclasses.MISSING or default is None:
            return True, None
        if _is_number(default):
            return True, float(default)
        return True, None
    except ImportError:
        if model_type in _MLX_DEFAULT_ROPE_THETA_FALLBACK:
            return True, _MLX_DEFAULT_ROPE_THETA_FALLBACK[model_type]
        return False, None
    except (Exception, SystemExit):
        if model_type in _MLX_DEFAULT_ROPE_THETA_FALLBACK:
            return True, _MLX_DEFAULT_ROPE_THETA_FALLBACK[model_type]
        return False, None


def mlx_config_overrides(cfg, _parent_type=None):
    """transformers 5 writes the rotary settings as `rope_parameters`; mlx-lm reads `rope_theta` / `rope_scaling` only
    (and uses model-specific defaults such as 1_000_000 for Qwen2 where HF defaults to 10_000). HF Llama / Mistral /
    Qwen2 / Qwen3 / Granite configs default `tie_word_embeddings` to False while mlx-lm defaults it to True or requires
    it, and HF LlamaForCausalLM ignores `layer_types` / `sliding_window` while mlx-lm honors them. Gemma 4
    (basal-omni): transformers 5 writes the global layers' head size (and KV heads) in `per_layer_config`; mlx-lm reads
    `global_head_dim` / `num_global_key_value_heads` only (without, it assumes 512), and HF defaults
    `final_logit_softcapping` to None while mlx-lm defaults it to 30.0. Qwen3.5 (basal-omni-pico): transformers writes
    the text-only decoder as model_type `qwen3_5_text`, which mlx-lm does not know; its `qwen3_5` reads a config without
    `text_config` as that decoder, and transformers omits `full_attention_interval` when `layer_types` is written. A
    multimodal config gets its `text_config` back whole."""
    if isinstance(cfg.get("text_config"), dict):
        t = mlx_config_overrides(cfg["text_config"], _parent_type=cfg.get("model_type") or _parent_type)
        out = {"text_config": {**cfg["text_config"], **t}} if t else {}
        if cfg.get("model_type") in ("gemma3", "gemma4", "gemma4_unified") and "vocab_size" not in cfg and "vocab_size" in cfg["text_config"]:
            out["vocab_size"] = cfg["text_config"]["vocab_size"]
        return out
    raw_rp = cfg.get("rope_parameters")
    rp = raw_rp if isinstance(raw_rp, dict) else {}
    mt = cfg.get("model_type")
    eff_mt = mt or _parent_type
    out = {"model_type": "qwen3_5"} if mt == "qwen3_5_text" else {}
    if eff_mt in ("llama", "mistral", "qwen2", "qwen3", "granite", "granitemoe", "granitemoehybrid") and "tie_word_embeddings" not in cfg:
        out["tie_word_embeddings"] = False
    if str(eff_mt or "").startswith("gemma4") and "final_logit_softcapping" not in cfg:
        if _parent_type is None and mt in ("gemma4", "gemma4_unified") and cfg.get("text_config") is None:
            out["text_config"] = {"final_logit_softcapping": None}
        else:
            out["final_logit_softcapping"] = None
    if mt == "llama":
        if cfg.get("layer_types") is not None:
            out["layer_types"] = None
        if cfg.get("sliding_window") is not None:
            out["sliding_window"] = None
    k, err = _qwen35_interval(cfg, _parent_type=eff_mt)
    if err is not None:
        raise Refused(err)
    if k is not None and cfg.get("full_attention_interval") is None:
        out["full_attention_interval"] = k
    swp, swp_err = _sliding_window_pattern(cfg, _parent_type=eff_mt)
    if swp_err is not None:
        raise Refused(swp_err)
    if swp is not None:
        out["sliding_window_pattern"] = swp
    if eff_mt in ("gemma3", "gemma3_text") and "sliding_window" not in cfg:
        out["sliding_window"] = 4096
    if cohere_err := _cohere_rope_refused(cfg, _parent_type=eff_mt):
        raise Refused(cohere_err)
    if eff_mt in ("gemma3", "gemma3_text") and isinstance(raw_rp, dict):
        full_rp = raw_rp.get("full_attention")
        local_rp = raw_rp.get("sliding_attention")
        if isinstance(full_rp, dict):
            if _is_number(full_rp.get("rope_theta")):
                out["rope_theta"] = float(full_rp["rope_theta"])
            full_type = full_rp.get("rope_type") or full_rp.get("type") or "default"
            if not cfg.get("rope_scaling") and (full_type != "default" or "factor" in full_rp):
                out["rope_scaling"] = dict(full_rp)
        if isinstance(local_rp, dict):
            local_type = local_rp.get("rope_type") if local_rp.get("rope_type") not in (None, "") else local_rp.get("type")
            if local_type not in (None, "", "default"):
                raise Refused(
                    f"{eff_mt} config sets non-default sliding_attention RoPE scaling ({local_type!r}), "
                    "which mlx-lm ignores on sliding-window layers; serve this model with --mode eager"
                )
            local_factor = local_rp.get("factor")
            if local_factor is not None:
                if not _is_number(local_factor) or not math.isfinite(float(local_factor)) or float(local_factor) != 1.0:
                    raise Refused(
                        f"{eff_mt} config sets sliding_attention RoPE factor={local_factor!r}, "
                        "which mlx-lm ignores on sliding-window layers; serve this model with --mode eager"
                    )
            if _is_number(local_rp.get("rope_theta")):
                out["rope_local_base_freq"] = float(local_rp["rope_theta"])
    eff_theta = _hf_effective_rope_theta(cfg, _parent_type=eff_mt)
    if eff_theta is not None:
        if "rope_theta" in cfg:
            raw_rt = cfg["rope_theta"]
            if not _is_number(raw_rt) or float(raw_rt) != float(eff_theta):
                out["rope_theta"] = float(eff_theta)
        elif isinstance(raw_rp, dict) and "rope_theta" in raw_rp:
            out["rope_theta"] = float(eff_theta)
        else:
            has_field, mlx_default = _mlx_default_rope_theta(eff_mt)
            if has_field and (mlx_default is None or float(mlx_default) != float(eff_theta)):
                out["rope_theta"] = float(eff_theta)
        if eff_mt in ("qwen3_5", "qwen3_5_text"):
            raw_rs = cfg.get("rope_scaling")
            rs_type = (raw_rs.get("rope_type") or raw_rs.get("type") or "default") if isinstance(raw_rs, dict) else "default"
            has_rs = isinstance(raw_rs, dict) and bool(raw_rs)
            needs_rp_theta = (not isinstance(raw_rp, dict)
                              or not _is_number(raw_rp.get("rope_theta"))
                              or float(raw_rp["rope_theta"]) != float(eff_theta))
            needs_rp_prf = "partial_rotary_factor" in cfg and (
                not isinstance(raw_rp, dict) or "partial_rotary_factor" not in raw_rp
            )
            if needs_rp_theta or needs_rp_prf or has_rs:
                if has_rs:
                    new_rp = dict(raw_rs)
                    new_rp["rope_type"] = rs_type
                    new_rp.pop("type", None)
                else:
                    new_rp = dict(raw_rp) if isinstance(raw_rp, dict) else {"rope_type": "default"}
                if "partial_rotary_factor" in cfg and "partial_rotary_factor" not in new_rp:
                    new_rp["partial_rotary_factor"] = cfg["partial_rotary_factor"]
                new_rp["rope_theta"] = float(eff_theta)
                out["rope_parameters"] = new_rp
                out["rope_theta"] = float(eff_theta)
    rp_type = (rp.get("rope_type") or rp.get("type") or "default") if isinstance(rp, dict) else "default"
    if not cfg.get("rope_scaling") and rp_type != "default":
        out["rope_scaling"] = {k: v for k, v in rp.items() if k != "rope_theta"}
    types = cfg.get("layer_types")
    if str(eff_mt or "").startswith("gemma4"):
        if types is None:
            n_layers = cfg.get("num_hidden_layers")
            if isinstance(n_layers, int) and not isinstance(n_layers, bool) and n_layers > 0:
                # Transformers Gemma4TextConfig / Gemma4UnifiedTextConfig default: 5:1 (pattern=6), forcing
                # the last layer to full_attention (mlx-lm defaults to pattern=5 without forcing last).
                types = [
                    "sliding_attention" if (i + 1) % 6 else "full_attention"
                    for i in range(n_layers)
                ]
                types[-1] = "full_attention"
                out["layer_types"] = types
        elif isinstance(types, list) and types and types[-1] != "full_attention":
            types = [*types[:-1], "full_attention"]
            out["layer_types"] = types
    types = types or []
    plc = cfg.get("per_layer_config")
    full = [c for i, c in (plc or {}).items()
            if isinstance(c, dict) and int(i) < len(types) and types[int(i)] == "full_attention"]
    for key, name in (("global_head_dim", "head_dim"), ("num_global_key_value_heads", "num_key_value_heads")):
        vals = {c[name] for c in full if name in c}
        if cfg.get(key) is None and len(vals) == 1:
            out[key] = vals.pop()
    if (str(eff_mt or "").startswith("gemma4") and isinstance(plc, dict)
            and cfg.get("global_head_dim") is None and "global_head_dim" not in out
            and not any(isinstance(c, dict) and "head_dim" in c for c in plc.values())):
        out["global_head_dim"] = cfg["head_dim"] if cfg.get("head_dim") is not None else 256
    return out


def _safetensors_shards(model_dir):
    """Resolve checkpoint safetensors files -> (ordered shard Paths, {shard Path: set(tensor_keys)} | None).
    Matches Transformers' local loader precedence: canonical `model.safetensors` wins first when present (failing
    closed on a broken symlink). Otherwise, when `model.safetensors.index.json` exists (or is a broken symlink),
    strictly parse and validate its `weight_map` (relative paths within `model_dir`, every shard present as a file) and
    never fall back to globbing unrelated top-level files. Without either, return sorted top-level
    `model*.safetensors` and None."""
    from .interpolate import outside
    root = Path(model_dir)
    single = root / "model.safetensors"
    if single.is_file() or single.is_symlink():
        if not single.is_file():
            raise FileNotFoundError(f"{single}: broken safetensors symlink")
        return [single], None
    index = root / "model.safetensors.index.json"
    if not (index.exists() or index.is_symlink()):
        return sorted(root.glob("model*.safetensors")), None
    if not index.exists():
        raise FileNotFoundError(f"{index}: broken safetensors index symlink")
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{index}: invalid safetensors index JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{index}: expected a JSON object")
    wm = data.get("weight_map")
    if not isinstance(wm, dict) or not wm:
        raise ValueError(f"{index}: weight_map must be a non-empty JSON object")
    shards = []
    shard_keys = {}
    for tensor_name, rel in wm.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError(f"{index}: invalid tensor name {tensor_name!r} in weight_map")
        if not isinstance(rel, str) or not rel or "\x00" in rel or rel.strip() != rel:
            raise ValueError(f"{index}: invalid shard path {rel!r} for tensor {tensor_name!r}")
        norm = rel.replace("\\", "/")
        parts = Path(norm).parts
        if (not parts or parts == (".",) or outside(rel) or outside(norm)
                or outside(rel, PureWindowsPath) or norm.startswith("/")):
            raise ValueError(f"{index}: shard path {rel!r} is outside the model folder")
        shard_path = root.joinpath(*parts)
        if shard_path not in shard_keys:
            if not shard_path.is_file():
                raise FileNotFoundError(f"{index}: indexed shard {rel!r} not found at {shard_path}")
            shards.append(shard_path)
            shard_keys[shard_path] = set()
        shard_keys[shard_path].add(tensor_name)
    return shards, shard_keys


def _load_mlx_model(model_path, lazy=False, strict=True, model_config=None):
    """Load an MLX model from `model_path`, loading strictly the exact safetensors shards resolved by
    `_safetensors_shards` (honoring `model.safetensors.index.json`, keeping single `model.safetensors` isolated from
    extra backup files, and refusing duplicate tensor keys across unindexed shards)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    import mlx_lm.utils as mlx_utils

    md = Path(model_path)
    shards, shard_keys = _safetensors_shards(md)
    if not shards and strict:
        raise FileNotFoundError(f"No safetensors found in {md}")
    if shard_keys is None and len(shards) <= 1 and len(list(md.glob("model*.safetensors"))) == len(shards):
        return mlx_utils.load_model(md, lazy=lazy, strict=strict, model_config=model_config)

    config = mlx_utils.load_config(md)
    if model_config is not None:
        config.update(model_config)

    weights = {}
    index_path = md / "model.safetensors.index.json"
    for wf in shards:
        loaded = mx.load(str(wf))
        if shard_keys is not None:
            wanted = shard_keys[wf]
            missing = [k for k in sorted(wanted) if k not in loaded]
            if missing:
                raise ValueError(
                    f"{index_path}: shard {wf.relative_to(md).as_posix()!r} is missing indexed tensor(s) {missing[:5]}"
                )
            for k in wanted:
                weights[k] = loaded[k]
        else:
            dups = [k for k in sorted(loaded) if k in weights]
            if dups:
                raise ValueError(
                    f"{md}: duplicate tensor key(s) {dups[:5]} across unindexed safetensors shards "
                    f"(including {wf.name!r})"
                )
            weights.update(loaded)

    if (model_file := config.get("model_file")) is not None:
        raise ValueError(
            f"The model at {md} requires importing and running a custom module ({model_file!r}) to build its "
            "architecture. This is disabled by default."
        )
    model_class, model_args_class = mlx_utils._get_classes(config=config)

    if "quantization_config" not in config:
        text_config = config.get("text_config", {})
        if isinstance(text_config, dict) and "quantization_config" in text_config:
            config["quantization_config"] = text_config["quantization_config"]

    model_args = model_args_class.from_dict(config)
    model = model_class(model_args)

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    def _quantize(quantization):
        def class_predicate(p, m):
            if p in config["quantization"]:
                return config["quantization"][p]
            if not hasattr(m, "to_quantized"):
                return False
            if f"{p}.scales" not in weights:
                return False
            return mlx_utils.infer_quant_config(p, m, weights)

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    if (quantization := config.get("quantization", None)) is not None:
        _quantize(quantization)
    elif quantization_config := config.get("quantization_config", False):
        quant_method = quantization_config["quant_method"]
        if quant_method == "bitnet":
            from mlx_lm.models.bitlinear_layers import bitnet_quantize
            model = bitnet_quantize(model, quantization_config)
        elif quant_method == "mxfp4":
            quantization = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "mxfp8":
            quantization = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif (
            quant_method == "fp8"
            and quantization_config.get("scale_fmt") == "ue8m0"
            and list(quantization_config.get("weight_block_size", ())) == [32, 32]
        ):
            quantization = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "compressed-tensors":
            quantization = mlx_utils._compressed_tensors_quantization(quantization_config)
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method in ("awq", "gptq"):
            weights, quantization = mlx_utils._transform_awq_weights(weights, quantization_config)
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)

    if config.get("quantize_activations", False):
        def _maybe_qq(m):
            if isinstance(m, nn.QuantizedLinear):
                if m.mode not in ("nvfp4", "mxfp8"):
                    raise ValueError(f"Mode ({m.mode}) does not support activation quantization")
                if m.get("bias", False):
                    raise ValueError("Linear layer with bias does not support activation quantization")
                out_dims, in_dims = m.weight.shape
                in_dims *= 32 // m.bits
                return nn.QQLinear(in_dims, out_dims, m.group_size, m.bits, m.mode)
            return m

        leaves = tree_map(_maybe_qq, model.leaf_modules(), is_leaf=nn.Module.is_module)
        model.update_modules(leaves)

    model.eval()
    model.load_weights(list(weights.items()), strict=strict)
    if not lazy:
        mx.eval(model.parameters())
    return model, config


# transformers' Qwen3_5RMSNorm scales by (1 + w): the decoder layers' two norms, the attention layers' q / k norms and the
# final norm (not the Gated DeltaNet output norm, which scales by w)
QWEN35_NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight",
                "model.norm.weight", "language_model.norm.weight")


def qwen35_norms(model_dir):
    """{checkpoint key: 1 + w in float32} of the (1 + w) RMSNorms of a Qwen3.5 checkpoint (QWEN35_NORMS), read from its
    safetensors files (strictly following model.safetensors.index.json when present); {} for a checkpoint that already
    holds 1 + w (mlx-lm's export, recognised by its transposed conv1d weights or format='mlx' metadata when
    linear_conv_kernel_dim == 1)."""
    from safetensors import safe_open
    out, raw, conv1d_shapes, formats = {}, False, set(), set()
    shards, shard_keys = _safetensors_shards(model_dir)
    for f in shards:
        allowed = shard_keys[f] if shard_keys is not None else None
        with safe_open(str(f), framework="pt") as t:
            meta = t.metadata() or {}
            if "format" in meta:
                formats.add(meta["format"])
            for k in t.keys():
                if allowed is not None and k not in allowed:
                    continue
                if "conv1d.weight" in k:
                    shape = tuple(t.get_slice(k).get_shape())
                    conv1d_shapes.add(shape)
                    if shape[-1] != 1:
                        raw = True
                elif k.endswith(QWEN35_NORMS) and "mtp." not in k:
                    out[k] = 1.0 + t.get_tensor(k).float()
    if not raw and conv1d_shapes and all(len(s) == 3 and s[1] == 1 and s[2] == 1 for s in conv1d_shapes):
        # linear_conv_kernel_dim == 1: HF [C, 1, 1] and MLX [C, 1, 1] share the same shape so mlx-lm skips (1 + w)
        # on raw HF checkpoints too; check safetensors format metadata / quantization to apply (1 + w) exactly once.
        if "mlx" not in formats:
            cfg_p = Path(model_dir) / "config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
            if "pt" in formats or not cfg.get("quantization"):
                raw = True
    return out if raw else {}


def mlx_sliding_mistral_refused(model_dir):
    """Why --mode mlx cannot serve a sliding-window Mistral checkpoint: HF Mistral applies positive sliding_window on
    every layer regardless of extraneous layer_types, whereas mlx-lm remaps mistral to llama full attention."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    tc = cfg.get("text_config")
    text = tc if isinstance(tc, dict) else cfg
    mt = str(text.get("model_type") or cfg.get("model_type") or "")
    if mt != "mistral":
        return None
    if "sliding_window" in text:
        sw = text["sliding_window"]
        if not isinstance(sw, int) or isinstance(sw, bool) or sw <= 0:
            return None
        how = f"sets sliding_window={sw}"
    else:
        try:
            from transformers import MistralConfig
            sw = MistralConfig().sliding_window
        except Exception:
            sw = 4096
        if not isinstance(sw, int) or isinstance(sw, bool) or sw <= 0:
            return None
        how = f"omits sliding_window (defaults to {sw})"
    return (f"its config.json {how} on a mistral model, which mlx-lm maps to Llama full "
            "attention (wrong answers); serve this model with --mode eager (or --mode mps on a Mac)")


def mlx_sliding_window_refused(model_dir):
    """Why --mode mlx cannot serve a checkpoint whose HF sliding-window schedule mlx-lm cannot reproduce (Mistral,
    Qwen2, Qwen3, Gemma2)."""
    if why := mlx_sliding_mistral_refused(model_dir):
        return why
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    tc = cfg.get("text_config")
    text = tc if isinstance(tc, dict) else cfg
    mt = str(text.get("model_type") or cfg.get("model_type") or "")
    if mt == "gemma2":
        sw = text["sliding_window"] if "sliding_window" in text else 4096
        has_sw = False
        if isinstance(sw, int) and not isinstance(sw, bool) and sw > 0:
            lt = text.get("layer_types")
            if isinstance(lt, list):
                has_sw = "sliding_attention" in lt
            else:
                n_layers = text.get("num_hidden_layers", 26)
                has_sw = isinstance(n_layers, int) and not isinstance(n_layers, bool) and n_layers > 0
        if has_sw:
            return (f"its config.json enables sliding-window attention (sliding_window={sw}) on a gemma2 model, which "
                    "mlx-lm runs with full attention (wrong answers); serve this model with --mode eager (or --mode mps on a Mac)")
        if "attn_logit_softcapping" in text:
            cap = text["attn_logit_softcapping"]
            if not _is_number(cap) or not math.isfinite(float(cap)) or float(cap) <= 0:
                return (f"its config.json sets attn_logit_softcapping={cap!r} on a gemma2 model, which "
                        "mlx-lm unconditionally divides by in attention; serve this model with --mode eager (or --mode mps on a Mac)")
        return None
    if mt not in ("qwen2", "qwen3"):
        return None
    if not text.get("use_sliding_window"):
        return None
    sw = text["sliding_window"] if "sliding_window" in text else 4096
    if not isinstance(sw, int) or isinstance(sw, bool) or sw <= 0:
        return None
    lt = text.get("layer_types")
    if isinstance(lt, list):
        has_sw = "sliding_attention" in lt
    else:
        n_layers = text.get("num_hidden_layers", 32)
        max_wl = text.get("max_window_layers", 28)
        has_sw = (isinstance(n_layers, int) and not isinstance(n_layers, bool)
                  and isinstance(max_wl, int) and not isinstance(max_wl, bool)
                  and max_wl < n_layers)
    if not has_sw:
        return None
    return (f"its config.json enables sliding-window attention (sliding_window={sw}) on a {mt} model, which "
            "mlx-lm runs with full attention (wrong answers); serve this model with --mode eager (or --mode mps on a Mac)")


# The MLP activation that mlx-lm's forward computes for each architecture the MLX backend serves, whatever the checkpoint's
# config says (mlx-lm reads no activation from it; basal's MLX forwards run the same modules): the config key, the values
# for which transformers computes the same function, and the key's default. Exact model types match first; families in
# _MLX_ACTIVATION_PREFIXES also match subtypes with a "_" suffix (qwen3_5_text, gemma3_text, gemma4_text,
# gemma4_unified_text).
MLX_ACTIVATIONS = {"llama": ("hidden_act", ("silu", "swish"), "silu"),
                   "mistral": ("hidden_act", ("silu", "swish"), "silu"),
                   "qwen2": ("hidden_act", ("silu", "swish"), "silu"),
                   "qwen3": ("hidden_act", ("silu", "swish"), "silu"),
                   "qwen3_5": ("hidden_act", ("silu", "swish"), "silu"),
                   "granite": ("hidden_act", ("silu", "swish"), "silu"),
                   "granitemoe": ("hidden_act", ("silu", "swish"), "silu"),
                   "granitemoehybrid": ("hidden_act", ("silu", "swish"), "silu"),
                   "cohere": ("hidden_act", ("silu", "swish"), "silu"),
                   "cohere2": ("hidden_act", ("silu", "swish"), "silu"),
                   "gemma": ("hidden_act", ("gelu", "gelu_python", "gelu_pytorch_tanh"), "gelu_pytorch_tanh"),
                   "gemma2": ("hidden_activation", ("gelu_pytorch_tanh",), "gelu_pytorch_tanh"),
                   "gemma3": ("hidden_activation", ("gelu_pytorch_tanh",), "gelu_pytorch_tanh"),
                   "gemma4": ("hidden_activation", ("gelu_pytorch_tanh",), "gelu_pytorch_tanh")}
_MLX_ACTIVATION_PREFIXES = ("qwen3_5", "gemma3", "gemma4")


def mlx_activation_refused(model_dir):
    """Why --mode mlx cannot serve the model at model_dir: its config.json (its text_config for a multimodal wrapper)
    asks for an MLP activation other than the one MLX computes for its architecture (MLX_ACTIVATIONS). Read before any
    weights are loaded; None when it matches, or for another architecture or an unreadable config."""
    try:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    tc = cfg.get("text_config")
    text = tc if isinstance(tc, dict) else cfg
    mt = str(text.get("model_type") or cfg.get("model_type") or "")
    if mt in MLX_ACTIVATIONS:
        family = mt
    else:
        family = next((f for f in _MLX_ACTIVATION_PREFIXES if mt.startswith(f + "_")), None)
    if family is None:
        return None
    key, same, default = MLX_ACTIVATIONS[family]
    raw = text.get(key)
    act = default if raw is None else raw
    if act in same:
        return None
    return (f"its config.json sets {key} {act!r}, but --mode mlx computes the MLP of a {family} model with {same[0]} "
            "whatever the config says; serve this model with --mode eager (or --mode mps on a Mac)")


class _PackedRow:
    """mlx-lm's cache interface for the packed rows of MLXBackend._packed: one position per token (offset [B, L], read
    by the wrapped RoPE) and the block mask; nothing is stored (keys and values pass through)."""

    def __init__(self, pos, mask):
        self.offset, self.mask = pos, mask

    def make_mask(self, n, return_array=False, window_size=None):
        return self.mask

    def update_and_fetch(self, keys, values):
        return keys, values


class MLXBackend(Capable):
    """Apple Silicon (MLX / mlx-lm): the MLX exports (the -MLX-8bit / -MLX-fp4 repositories) or a bf16 Hugging Face
    directory. Same prompts, tokens and letter readout as the PyTorch backends. The shared prefix of a group (both
    option orders of a question; with SOAM every question and order of a request, i.e. the state) is computed once into
    a KV cache, and the remaining suffixes run as one right-padded batch continuing that cache (the default). With
    packed=True (basal-serve / basal-bench --mlx-packed, opt-in), a group of a Llama decoder (basal-1.x, 2.x) with a
    static RoPE (default, linear, llama3) whose prefix and all suffixes fit in PACK_TOKENS runs instead as one packed
    row (the prefix, then every suffix, with explicit positions and a block mask), several groups per forward; other
    groups (Gemma 4, long groups, sequence-length-dependent RoPE) keep the KV cache. Either way a suffix sees the prefix
    and its own earlier tokens only, so every readout equals a separate forward of its prompt; the packed row sums in a
    different order, so in bf16 / quantised weights its probabilities differ slightly from the KV-cache path (identical
    decisions in fp32) and the shipped CALIBRATION.mlx.json was fitted on the KV-cache path. With a state cache
    (state_cache_gb, prefix: --state-cache-gb / --prefix-cache, as on the CUDA graph engine) a group the server cut at
    its state or template prefix takes the keys / values of that root from the cache across requests (_state) and
    computes only the rest; such groups use the KV-cache path, and those forwards run at the row and key counts of
    the uncached forward (_uncut), so their probabilities equal it bit for bit. Not with --mlx-forward metal (an author
    decision, for speed): its cut forwards run at their own shapes and a cached state is reused at any row count (one
    entry per state), so an answer over a cached state equals the uncached one to rounding only (a cached continuation
    runs other Metal kernels than the uncached packed row: up to 0.029 in probability on basal-2.0-mini-MLX-8bit), and
    a state that continues a cached shorter one depends on which request cached that one first (up to 0.006 there);
    without the state cache, or with --mlx-forward basal, an answer does not depend on request order. All MLX work runs
    on one dedicated thread (the server calls the backend from an executor).

    forward="mlx-lm" (the default) is mlx-lm's forward, as before 2.5. forward="basal" (opt-in, basal-serve --mlx-forward
    basal, 2.5): Llama and Gemma 4 decoders run through basal/mlx_forward.py, which reads the same modules and weights
    but runs the layers from the last one with its own keys and values on at the readout rows only (a prefix stops
    after that layer's keys and values), starts the GPU early (mx.async_eval) and merges the projections that read one
    input where a self-check at load finds the same bits; the probabilities equal mlx-lm's forward up to float rounding
    (not bit for bit). Other architectures keep mlx-lm's forward.

    Qwen3.5 (2.5; Gated DeltaNet and attention layers, basal-omni-pico) runs mlx-lm's forward with its Metal kernel of
    the gated delta rule, in float32 from bf16 weights (not quantised; compute="bf16", --mlx-compute bf16, keeps them
    in bf16: faster, further from float32): the prefix of a group keeps each Gated DeltaNet
    layer's convolution and recurrent states beside the attention layers' keys and values, and every suffix row
    continues them (as the CUDA graph engine carries the state into each branch); a right-padded row reads its last real
    token, which the padding after it cannot reach. No packed rows and no --mlx-forward basal for it (mlx-lm's forward). Other recurrent models (Mamba,
    Qwen3-Next and hybrids) are refused: their states are not carried here."""
    KIND = "mlx"

    MAX_ROWS = 16      # suffix rows per forward
    TOKEN_BUDGET = 8192  # rows x padded length per forward without a shared prefix (and per batch of a group's suffixes)
    PACK_TOKENS = 512  # longest packed row (prefix + all suffixes of a group); longer groups use the KV cache (above
    # about 600 tokens a forward is compute-bound and the packed row's dense mask makes it no faster, M5 Max)
    PACK_BUDGET = 2048  # packed rows x padded length per forward: on an M4 Pro 16 rows of ~250 tokens in one forward
    # (TOKEN_BUDGET) gave 9-11% fewer decisions/s than chunks of 2,048 tokens (44 bench examples, two orders)
    CACHE_BYTES = 2 << 30  # MLX buffer cache limit (and wired headroom above the weights)
    # --prefix-cache: a request whose prompts together run at most PREFIX_SFX[-1] tokens past the template prefix is cut
    # there (server.cut_of); PREFIX_GB is the state-cache budget when only the template prefixes are kept
    PREFIX_SFX = [256]
    PREFIX_GB = 0.25
    # a prefill that continues cached keys / values runs at least this many tokens: MLX's fused attention over a cache
    # (mx.fast.scaled_dot_product_attention, MLX 0.32) reads up to 8 queries per row with unfused bf16 ops, which lose
    # precision, when the queries times the query heads per KV head exceed 32 (SDPA_VECTOR_DIMS; basal-2.0-mini, 6 per
    # KV head: 6-8 queries; 4.5B, 8: 5-8; max error against an fp32 reference 4-6e-2 instead of 5-8e-3, any key length; on
    # basal-2.0-mini a BAN-PL decision went from 0.46 to 0.16 when a state continued a cached one by 8 tokens), and
    # each row has the bits of the uncached forward's same row only from 16 queries on (basal-omni-1.0-mini's
    # sliding-window layers, head size 256, M4 Pro: 9 queries differ in the last bits, 16-1,024 equal)
    MIN_CONTINUE = 16
    # MLX's fused attention (measured on MLX 0.32.3, M4 Pro, bf16) reads up to 8 queries per row with its vector kernel
    # while the queries times the query heads per KV head stay within 32, for the head sizes SDPA_VECTOR_DIMS; 9 queries
    # or more with its full kernel, for SDPA_FULL_DIMS; every other case with unfused ops that round the scores and
    # probabilities to bf16 (4-6e-2 off against float64 on peaked attention, against one bf16 unit for either kernel)
    SDPA_VECTOR_DIMS = (64, 96, 128, 256)
    SDPA_FULL_DIMS = (64, 80, 96, 128)
    # MLX picks its matmul kernel by the row count (quantised: a vector kernel for a few rows, split-K while the output
    # tiles are few, plain tiles above), and each sums in another order: a row's bits depend on how many rows its
    # forward runs. A cut forward (the state, its continuation, the rest of a single prompt) therefore runs every
    # linear layer at the row count of the uncached forward, or at the fewest rows from which the kernel no longer
    # depends on it (probed per weight shape at up to PROBE_ROWS rows), padded with zero rows (_uncut)
    PROBE_ROWS = 4096
    # more padding keys with which an attention's rows must not change, beside its first half and third over their own
    # keys (_uncut: whether a row's attention depends on the key count)
    KEY_CHECKS = (1, 37, 128, 512)
    state_cache = None  # StateCache: keys / values of request states (or template prefixes), reused across requests
    prefix = False
    _metal = False  # --mlx-forward metal with its forward built (MLXMetalForward)

    FORWARDS = ("mlx-lm", "basal", "metal")
    COMPUTES = ("auto", "bf16")

    def __init__(self, model_dir, max_rows=None, quant=None, packed=False, forward="mlx-lm", state_cache_gb=0,
                 prefix=False, compute="auto", adapter=None):
        from concurrent.futures import ThreadPoolExecutor

        from .varloop import is_varloop_dir
        if is_varloop_dir(model_dir):
            raise ValueError(varloop_refused(model_dir, "mlx"))
        why = rope_length_refused(model_dir, "mlx")
        if why:
            raise ValueError(f"{model_dir}: {why}")
        self.prefix = bool(prefix)
        gb = max(state_cache_gb, self.PREFIX_GB if self.prefix else 0)
        self.state_cache = StateCache(gb * 2 ** 30) if gb else None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
        self.prefill = PREFILL
        self.max_rows = max_rows or self.MAX_ROWS
        self.pool.submit(self._load, Path(model_dir), quant, packed, forward, compute, adapter).result()
        if self.state_cache is not None and not self._cache_rope_ok():
            raise Refused("--state-cache-gb / --prefix-cache on --mode mlx need a RoPE that does not depend on the "
                             "sequence length in every layer (default, linear, llama3, yarn, longrope, Gemma 4's "
                             "proportional; not dynamic NTK): cached keys are continued in forwards of other lengths")

    def _load(self, md, quant=None, packed=False, forward="mlx-lm", compute="auto", adapter=None):
        """quant: None, or "q8": MLX affine 8-bit weights (group size 64) of the decoder blocks' linear layers, made at
        load time from bf16 weights (the embeddings and the LM head stay bf16); the -MLX-8bit exports need no quant.
        forward: "mlx-lm" or "basal" (basal/mlx_forward.py where the architecture allows). adapter: a LoRA adapter
        merged into the loaded weights (bf16, or dequantised and re-quantised for an export), before q8."""
        from .gdn_graph import is_gdn
        if model_prefix_bidir(md):
            raise Refused(f"{md}: prefix-bidirectional / dual reading (basal.json \"prefix_bidir\") is not "
                          "supported on --mode mlx in this version")
        if model_option_isolation(md):
            raise Refused(f"{md}: isolated options (basal.json \"option_isolation\") are not supported on "
                          "--mode mlx; serve this model with --mode eager")
        if why_nc := noncausal_refused(md, "mlx"):
            raise Refused(f"{md}: {why_nc}")
        if why_sw := mlx_sliding_window_refused(md):
            raise Refused(f"{md}: {why_sw}")
        why = modelopt_refused(md, "mlx") or mlx_activation_refused(md)  # (mlx-lm's loader: no ModelOpt scales, and
        if why:  # one MLP activation per architecture)
            raise ValueError(f"{md}: {why}")
        what = recurrent_layers(md)
        if what and not is_gdn(md):  # before mlx is imported or any weights are read
            raise ValueError(f"{md}: {what}: --mode mlx carries the recurrent states of Qwen3.5 (Gated DeltaNet) "
                             "only; serve this model with --mode eager")
        if what and self.state_cache is not None:
            raise ValueError(f"{md}: --state-cache-gb / --prefix-cache on --mode mlx keep attention keys and values only, "
                             "not the recurrent states of Qwen3.5 (Gated DeltaNet) models; serve it without them")
        if what and compute != "bf16":
            # Qwen3.5 computes in float32 by default (below; --mlx-compute bf16 keeps bf16, where this changes nothing),
            # and an M5's GPU runs float32 matmuls in TF32 unless MLX_ENABLE_TF32=0, which MLX reads at its first matmul;
            # a value already set stays
            os.environ.setdefault("MLX_ENABLE_TF32", "0")
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        self.mx = mx
        cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
        if quant not in (None, "q8"):
            raise ValueError(f"unknown MLX quantisation {quant!r} (q8)")
        if forward not in self.FORWARDS:
            raise ValueError(f"unknown MLX forward {forward!r} ({', '.join(self.FORWARDS)})")
        if compute not in self.COMPUTES:
            raise ValueError(f"unknown MLX compute {compute!r} ({', '.join(self.COMPUTES)})")
        if compute == "bf16" and not what:
            raise ValueError(f"{md}: --mlx-compute bf16 is for Qwen3.5 (Gated DeltaNet) models, which compute in "
                             "float32 by default; other models compute in their weights' dtype")
        if what and (quant or cfg.get("quantization")):
            raise ValueError(f"{md}: quantised MLX weights are not checked for Qwen3.5 (Gated DeltaNet) models; serve "
                             "its bf16 weights with --mode mlx")
        # lazy for q8: the weights are materialised once, after quantisation (never the full bf16 copy)
        overrides = mlx_config_overrides(cfg)
        self.model, self.config = _load_mlx_model(md, lazy=bool(quant), model_config=overrides)
        # --adapter: merged before q8 quantises the merged bf16 weights; merge_mlx evaluates only the adapter's layers,
        # so q8 still never materialises the full bf16 copy (keep this order)
        self.adapter_modules = adapter_module.merge_mlx(self.model, adapter) if adapter else 0
        # the final logit softcap (Gemma) and output logit scaling (Cohere / Granite) are applied to fp32 code logits
        self.softcap = getattr(self.lm.args, "final_logit_softcapping", None)
        if self.softcap is None:
            tc = cfg.get("text_config")
            text_cfg = tc if isinstance(tc, dict) else cfg
            self.softcap = text_cfg.get("final_logit_softcapping")
            if self.softcap is None and text_cfg is not cfg:
                self.softcap = cfg.get("final_logit_softcapping")
        self.logit_scale, self.logits_scaling = logit_scales_of(self.lm.args)
        self.quantization = self.config.get("quantization")
        if what:
            # Qwen3.5 computes in float32, its bf16 weights upcast here: with bf16 activations the 0.8B pico's readouts
            # moved with the rounding (17,000 held-out readouts against CUDA eager fp32: top-1 99.33%, 8 flips at a margin
            # >= 0.05; CUDA's own bf16 path 99.48%, 3); --mlx-compute bf16 (opt-in) casts non-protected weights to bf16
            # while preserving float32 Gated DeltaNet state/norm parameters (A_log, dt_bias, linear_attn.norm.weight)
            # and exact (1 + w) RMSNorm weights (rounded back to the input dtype on call).
            if compute == "bf16":
                keep_fp32 = (".A_log", ".dt_bias", ".linear_attn.norm.weight")
                self.model.update(tree_unflatten([
                    (k, v if not mx.issubdtype(v.dtype, mx.floating) or v.dtype == mx.bfloat16
                     or (v.dtype == mx.float32 and k.endswith(keep_fp32)) else v.astype(mx.bfloat16))
                    for k, v in tree_flatten(self.model.parameters())
                ]))
                self._exact_norms(md)
            else:
                self._exact_norms(md)
                self.model.set_dtype(mx.float32)
            mx.eval(self.model.parameters())
        self.compute = "bfloat16" if compute == "bf16" else "float32" if what else None
        if quant:
            if self.quantization:
                raise ValueError(f"{md} is already quantised ({self.quantization}); use it without --quant")
            import mlx.nn as nn
            nn.quantize(self.model, group_size=64, bits=8,
                        class_predicate=lambda path, m: isinstance(m, nn.Linear)
                        and path.removeprefix("language_model.").startswith("model.layers."))
            mx.eval(self.model.parameters())
            self.quantization = {"group_size": 64, "bits": 8}
        # keep the weights resident (wired: under memory pressure macOS would page them out and every forward would
        # wait for them) and the buffer cache small (by default it grows towards the whole working set, one entry per
        # new shape, and on a 16-24 GB Mac pushes everything else into swap)
        weights = sum(v.nbytes for _, v in tree_flatten(self.model.parameters()))
        if mx.metal.is_available():
            rec = mx.device_info().get("max_recommended_working_set_size", weights)
            cached = self.state_cache.budget if self.state_cache is not None else 0
            mx.set_wired_limit(min(rec, weights + self.CACHE_BYTES + cached))
        mx.set_cache_limit(self.CACHE_BYTES)
        self.fwd = None  # basal/mlx_forward.py or basal/mlx_metal.py, before the packed rows wrap the RoPE layers
        self._metal = False
        if forward == "basal":
            from .mlx_forward import MLXForward
            self.fwd = MLXForward.build(self.lm)
        elif forward == "metal":
            from .mlx_metal import MLXMetalForward
            self.fwd = MLXMetalForward.build(self.lm)
            self._metal = self.fwd is not None
            if self.fwd is None:
                from .mlx_forward import MLXForward
                self.fwd = MLXForward.build(self.lm)
                print("basal: --mlx-forward metal runs Llama / Bielik decoders without sliding windows, with a static RoPE "
                      "(default, linear, llama3) over whole heads of size 64 or 128, with plain or quantised weights "
                      "(not quantised activations); this model runs "
                      f"{'--mlx-forward basal' if self.fwd is not None else 'the mlx-lm forward'} instead", flush=True)
        self.forward = (f"metal ({self.fwd.describe()})" if self._metal else
                        f"basal ({self.fwd.describe()})" if self.fwd else "mlx-lm")
        self.packed = (bool(packed) or self._metal) and (self._metal or self._position_rope())
        # Read on every forward: a two-way model on a forward that cannot read it two-way is refused below, not read
        # one way (the server refuses it as well; basal-bench and library use reach this check only).
        self.two_way = model_two_way(md)
        if self.two_way:
            from .llama_graph import bidir_layers_of
            bidir = bidir_layers_of(md)
            if bidir is not None and not set(range(len(self.lm.model.layers))) <= set(bidir):
                # The Metal forward reads every layer two-way.
                raise Refused(f"{md}: two-way reading in some layers only (basal.json \"bidir_layers\") is not "
                                 "supported on --mode mlx; serve this model with --mode fast --llama-graph on (NVIDIA)")
            if self.state_cache is not None:
                raise Refused(f"{md}: --state-cache-gb and --prefix-cache are not supported with two-way reading")
            if not self._metal:
                raise Refused(f"{md}: two-way reading (basal.json \"two_way\") on --mode mlx requires "
                                 "--mlx-forward metal on a supported Llama / Bielik decoder (head_dim 64 or 128)")
        if self._metal and self.state_cache is not None:
            # a cached continuation runs the prefix / past-key Metal kernels, the uncached request the packed row
            # (MLX's masked attention up to STEEL_FLAT_TOKENS, flat_soam_attn above): not bit for bit (a 2-layer bf16
            # test model: up to 9e-4 in probability; float32: 4e-7; basal-2.0-mini-MLX-8bit: 0.029). A cached state is
            # reused at any row count (_state): a state continued from a cached shorter one depends on request order
            print("basal: --mlx-forward metal with --state-cache-gb / --prefix-cache: an answer over a cached state can "
                  "differ from the uncached one by rounding (not bit for bit), and over a state that continues a cached "
                  "shorter one it can depend on which request cached that one first; --mlx-forward basal keeps it bit "
                  "for bit, and without the state cache answers do not depend on request order", flush=True)
        # Qwen3.5: unrelated prompts run one per forward. Its forward is compute-bound from a few hundred tokens, so a
        # right-padded batch costs its longest prompt for every row (0.8B pico, M4 Pro, 200 held-out prompts of 722
        # tokens on average: 175 ms per prompt in batches of 16, 146 ms one at a time). The suffixes of a group go by
        # length in batches of at most TOKEN_BUDGET padded tokens: ten suffixes of ~7k tokens in one float32 forward
        # asked Metal for an 18.7 GB buffer (the attention scores)
        self.alone = bool(what)
        self.compact = False
        if forward == "mlx-lm" and not (packed or what or adapter or self.two_way or self.state_cache is not None):
            from .mlx_compact import supported
            self.compact = supported(self.lm, self.quantization)
            if self.compact:
                # This unequal pair crosses the 128-row kernel boundary (118 compact, 154 padded).
                rows = [[(13 + i * 7919 + j) % self.lm.args.vocab_size for i in range(n)]
                        for j, n in enumerate((77, 41))]
                prefix = self._prefix(rows[0][:16])
                ref = self._padded(rows, prefix)
                self.compact = bool(mx.array_equal(self._forward(rows, prefix), ref).item())

    def _exact_norms(self, md):
        """Qwen3.5: the (1 + w) RMSNorms as transformers computes them, (1 + w) in float32 and the product rounded to
        the input's dtype. mlx-lm folds the 1 into the bf16 weights at load (1 + w rounded to bf16, up to 2^-9 off per
        channel): with it every readout of the 0.8B pico moved by ~0.001 even in float32. A checkpoint that holds 1 + w
        already (an MLX export) keeps its weights."""
        mx = self.mx
        import mlx.nn as nn

        class Norm(nn.Module):
            def __init__(self, weight, eps):
                super().__init__()
                self.weight, self.eps = weight, eps

            def __call__(self, x):
                return mx.fast.rms_norm(x, self.weight, self.eps).astype(x.dtype)

        raw = qwen35_norms(md)
        # mlx-lm's own key mapping; without conv1d weights in the dict its sanitize does not add the 1 again
        for path, w in self.model.sanitize({k: mx.array(v.numpy()) for k, v in raw.items()}).items():
            *parents, name, _ = path.split(".")
            mod = self.model
            for part in parents:
                mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
            setattr(mod, name, Norm(w, getattr(mod, name).eps))

    @staticmethod
    def _static_rope(rope):
        """RoPE layers whose frequencies do not depend on the sequence length (mlx-lm: default and linear = nn.RoPE,
        llama3), so that rotating each token as its own length-1 row equals the contiguous run. Not packed: dynamic NTK
        (its base grows with the length of the call), longrope / su, yarn and anything else."""
        import mlx.nn as nn
        from mlx_lm.models.rope_utils import Llama3RoPE
        return type(rope) in (nn.RoPE, Llama3RoPE)

    def _cache_rope_ok(self):
        """Whether cached keys can be continued: every layer's RoPE rotates a position the same way at any length of the
        forward, i.e. its frequencies are fixed when it is built: mlx-lm's RoPE (default, linear), Llama3RoPE, YarnRoPE,
        SuScaledRoPE (longrope) and Gemma 4's ProportionalRoPE (tests/test_mlx_state_cache.py rotates each split and
        whole). A dynamic NTK base grows with the length of the call, so a state's keys from its own forward would not
        match the longer one; a RoPE of any other kind is refused as well."""
        import mlx.nn as nn
        from mlx_lm.models import rope_utils as ru
        names = ("Llama3RoPE", "YarnRoPE", "SuScaledRoPE", "ProportionalRoPE")  # a kind a later mlx-lm renames is refused
        fixed = (nn.RoPE, *(c for c in (getattr(ru, n, None) for n in names) if c is not None))
        for layer in self.lm.model.layers:
            rope = getattr(getattr(layer, "self_attn", None), "rope", None)
            rope = getattr(rope, "rope", rope)  # under --mlx-packed's PositionRoPE
            if rope is None or type(rope) not in fixed:
                return False
        return True

    def _position_rope(self):
        """Llama decoders without sliding windows and with a static RoPE (_static_rope): wraps each layer's RoPE so that an offset of shape [B, L] (one
        position per token, _PackedRow) rotates every token at its own position, each token as its own row of the same
        mx.fast.rope (bit-identical to a contiguous run); any other offset (the KV cache path) is passed on. Returns
        whether the packed rows can be used."""
        import mlx.nn as nn
        from mlx_lm.models import llama
        if not isinstance(self.lm, llama.Model) or self.lm.model.swa_idx is not None:
            return False
        if not all(self._static_rope(layer.self_attn.rope) for layer in self.lm.model.layers):
            return False  # the KV-cache path

        class PositionRoPE(nn.Module):
            def __init__(self, rope):
                super().__init__()
                self.rope = rope

            def __call__(self, x, offset=0):
                if getattr(offset, "ndim", 0) != 2:
                    return self.rope(x, offset=offset)
                B, H, L, D = x.shape
                y = self.rope(x.transpose(0, 2, 1, 3).reshape(B * L, H, 1, D), offset=offset.reshape(-1))
                return y.reshape(B, L, H, D).transpose(0, 2, 1, 3)

        for layer in self.lm.model.layers:
            layer.self_attn.rope = PositionRoPE(layer.self_attn.rope)
        return True

    def encode(self, prompts):
        return EagerBackend.encode(self, prompts)

    @property
    def lm(self):
        """The decoder: the model itself (Llama, Bielik) or the text model of a multimodal wrapper (Gemma 4,
        basal-omni; mlx-lm drops its image / audio towers)."""
        return getattr(self.model, "language_model", self.model)

    def _tied_head(self):
        """Whether the decoder uses tied input embeddings as its output head (safe when ModelArgs omits
        `tie_word_embeddings`, e.g. Cohere / Cohere2 / Gemma2)."""
        m = self.lm
        tie = getattr(getattr(m, "args", None), "tie_word_embeddings", None)
        if tie is not None:
            return bool(tie)
        return getattr(m, "lm_head", None) is None

    def _head(self, h):
        m = self.lm
        return m.model.embed_tokens.as_linear(h) if self._tied_head() else m.lm_head(h)

    def _code_rows(self, key):
        """fp32 rows (and optional bias) of the output head for the code ids in key (cached), as GraphBackend._rows:
        the code logits are computed in fp32 from the hidden state (bf16 logits of magnitude 16-32 step by 0.125, which
        clumps the probabilities). None for a quantised head (its logits come from the head itself)."""
        def make():
            m = self.lm
            head = m.model.embed_tokens if self._tied_head() else m.lm_head
            if hasattr(head, "scales"):
                return None
            idx = self.mx.array(key)
            w = head.weight[idx].astype(self.mx.float32)
            bias = getattr(head, "bias", None)
            b = None if bias is None else bias[idx].astype(self.mx.float32)
            return w, b
        return code_rows(self.__dict__.setdefault("_wrows", {}), key, make)

    def _letters(self, h, lids):
        """Hidden states [n, d] at the readout positions -> softmax over each readout's codes (float32)."""
        mx = self.mx
        key = tuple(sorted({i for ids in lids for i in ids}))
        rows = self._code_rows(key)
        if rows is None:
            z, col = self._head(h).astype(mx.float32), None
        else:
            W, b = rows if isinstance(rows, tuple) else (rows, None)
            z, col = h.astype(mx.float32) @ W.T, {t: j for j, t in enumerate(key)}
            if b is not None:
                z = z + b
        ls = getattr(self, "logit_scale", None)
        if ls is not None:
            z = z * ls
        lsc = getattr(self, "logits_scaling", None)
        if lsc is not None:
            z = z / lsc
        if self.softcap:
            z = mx.tanh(z / self.softcap) * self.softcap
        K = max(map(len, lids))
        idx = mx.array([[col[i] if col else i for i in ids] + [col[ids[0]] if col else ids[0]] * (K - len(ids))
                        for ids in lids])
        pad = mx.array([[False] * len(ids) + [True] * (K - len(ids)) for ids in lids])
        z = mx.where(pad, -mx.inf, mx.take_along_axis(z, idx, axis=1))
        p = mx.softmax(z, axis=-1).tolist()
        return [row[: len(ids)] for row, ids in zip(p, lids)]

    def _trim_conv_state(self, layer, arr):
        """Enforce exact (kernel_width - 1) convolution history rows at the cache boundary (mlx-lm slices [-0:] when
        kernel_width == 1, which keeps the entire prefix instead of an empty time axis)."""
        mx = self.mx
        la = getattr(layer, "linear_attn", None)
        kw = getattr(la, "conv_kernel_size", None)
        if arr is None or kw is None:
            return arr
        n_keep = max(0, int(kw) - 1)
        if n_keep == 0:
            return mx.zeros((arr.shape[0], 0, arr.shape[2]), dtype=arr.dtype)
        if arr.shape[1] > n_keep:
            return mx.contiguous(arr[:, -n_keep:, :])
        if arr.shape[1] < n_keep:
            pad = mx.zeros((arr.shape[0], n_keep - arr.shape[1], arr.shape[2]), dtype=arr.dtype)
            return mx.concatenate([pad, arr], axis=1)
        return arr

    def _forward(self, rows, prefix=None):
        S = max(map(len, rows))
        if not self._metal and S <= 8 and self._pads_to_full_kernel(prefix, S):
            S = 9  # (right padding after every row's last token: no real token attends to it, the readout is unchanged)
        if getattr(self, "compact", False) and len(rows) > 1 and len(rows) * S <= self.TOKEN_BUDGET:
            from .mlx_compact import hidden
            h = hidden(self.lm.model, rows, prefix, S)
            if h is not None:
                return h
        return self._padded(rows, prefix, S)

    def _padded(self, rows, prefix=None, S=None):
        """Token rows (right-padded into one batch) -> hidden state at each row's last token. `prefix`: per-layer
        (keys, values) of a shared prefix that every row continues (positions start after it), or the ArraysCache of a
        recurrent layer (Qwen3.5's Gated DeltaNet: convolution and recurrent states), copied for each row."""
        mx = self.mx
        from mlx_lm.models.cache import ArraysCache, KVCache
        B = len(rows)
        if S is None:
            S = max(map(len, rows))
            if not self._metal and S <= 8 and self._pads_to_full_kernel(prefix, S):
                S = 9  # (right padding after every row's last token: no real token attends to it, the readout is unchanged)
        pad = self.tok.pad_token_id
        ids = mx.array([list(r) + [pad] * (S - len(r)) for r in rows])
        if self.fwd is not None:
            return self.fwd.hidden(ids, mx.array([[len(r) - 1] for r in rows]), past=prefix)[:, 0]
        cache = None
        if prefix is not None:
            cache = []
            layers = getattr(self.lm.model, "layers", ())
            for idx_l, p in enumerate(prefix):
                if isinstance(p, ArraysCache):
                    c = ArraysCache(len(p.cache))
                    layer = layers[idx_l] if idx_l < len(layers) else None
                    c.cache = [
                        mx.repeat(self._trim_conv_state(layer, x) if j == 0 else x, B, axis=0)
                        for j, x in enumerate(p.cache)
                    ]
                else:
                    k, v = p
                    c = KVCache()
                    c.keys, c.values, c.offset = mx.repeat(k, B, axis=0), mx.repeat(v, B, axis=0), k.shape[2]
                cache.append(c)
        h = self.lm.model(ids, cache=cache)
        return h[mx.arange(B), mx.array([len(r) - 1 for r in rows])]

    def _pads_to_full_kernel(self, prefix, S):
        """Whether rows of S <= 8 tokens (over cached keys / values or unprefixed) are read padded to 9 queries: when
        some layer would read them with MLX's unfused bf16/fp16 attention (SDPA_VECTOR_DIMS: more than 32 queries times
        query heads per KV head, in bf16 or fp16) and every layer's head size has MLX's full kernel, which reads 9
        queries. Rows of a group of up to 8 tokens past its shared prefix moved by up to 0.045 in probability on a
        two-layer bf16 model (16 query and 2 KV heads) with the rows beside them. Gemma 4's head sizes (256, 512) are
        never padded: 9 queries take the unfused ops there too, and its sliding-window layers would lose their vector
        kernel. The Metal forward reads such rows with its own zero-copy kernel."""
        if prefix is not None:
            if not all(isinstance(p, tuple) for p in prefix) or prefix[0][0].dtype == self.mx.float32:
                return False
            heads = getattr(self.lm.args, "num_attention_heads", 0)
            unfused = [k.shape[-1] not in self.SDPA_VECTOR_DIMS or S * heads > 32 * k.shape[1] for k, _ in prefix]
            return any(unfused) and all(k.shape[-1] in self.SDPA_FULL_DIMS for k, _ in prefix)
        model = getattr(self.lm, "model", None)
        layers = getattr(model, "layers", None)
        emb = getattr(model, "embed_tokens", None)
        if not layers or emb is None:
            return False
        dt = emb.scales.dtype if hasattr(emb, "scales") else getattr(getattr(emb, "weight", None), "dtype", None)
        if dt is None:
            return False
        in_w = getattr(getattr(layers[0], "input_layernorm", None), "weight", None)
        if in_w is not None:
            dt = self.mx.result_type(dt, in_w.dtype)
        if dt == self.mx.float32:
            return False
        dims = []
        for layer in layers:
            a = getattr(layer, "self_attn", None)
            if a is None:
                return False
            H = getattr(a, "n_heads", getattr(self.lm.args, "num_attention_heads", 0))
            Hkv = getattr(a, "n_kv_heads", getattr(self.lm.args, "num_key_value_heads", H))
            if not H or not Hkv:
                return False
            D = getattr(a, "head_dim", None)
            if D is None:
                kp = getattr(a, "k_proj", None)
                kw = getattr(kp, "weight", None)
                if kw is None:
                    return False
                D = int(kw.shape[0] // Hkv)
            dims.append((int(H), int(Hkv), int(D)))
        unfused = [D not in self.SDPA_VECTOR_DIMS or S * H > 32 * Hkv for H, Hkv, D in dims]
        return any(unfused) and all(D in self.SDPA_FULL_DIMS for _, _, D in dims)

    def _prefix(self, toks, initial=None, ref=None):
        """Per-layer (keys, values) [1, kv heads, length, head size] of toks. initial: those of toks[:m], which the
        forward continues over toks[m:] (positions m..). ref: the rows of the uncached forward these keys / values
        stand for (a cut forward, _uncut)."""
        mx = self.mx
        from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
        m = 0
        if initial is not None:
            m = initial[0][0].shape[2]
            if m >= len(toks):
                return initial
            if len(toks) - m < self.MIN_CONTINUE:  # start earlier: MIN_CONTINUE tokens over the shorter prefix
                m = max(0, len(toks) - self.MIN_CONTINUE)
                initial = [(k[..., :m, :], v[..., :m, :]) for k, v in initial] if m else None
        with self._uncut(len(toks) - m, ref) if ref else nullcontext():
            if self.fwd is not None:  # basal/mlx_forward.py: the own-key layers' keys / values, continuing initial
                kv = self.fwd.prefix(mx.array([list(toks[m:])]), past=initial)
                mx.eval(kv)
                return kv
            # plain caches: a sliding-window layer (Gemma 4) gets a rotating cache from mlx-lm, which keeps only the
            # last window of the prefix; here every layer keeps the whole prefix and the window is applied by the mask.
            # A recurrent layer (Qwen3.5's Gated DeltaNet) keeps mlx-lm's ArraysCache: its states after the prefix (no
            # initial: the state cache is refused for it)
            cache = [c if isinstance(c, ArraysCache) else KVCache() for c in make_prompt_cache(self.model)]
            if initial is not None:
                for c, (k, v) in zip(cache, initial):  # the forward writes into new buffers, never into these
                    c.keys, c.values, c.offset = k, v, m
            self.lm.model(mx.array([list(toks[m:])]), cache=cache)
            layers = getattr(self.lm.model, "layers", ())
            for idx_l, c in enumerate(cache):
                if isinstance(c, ArraysCache) and c.cache:
                    layer = layers[idx_l] if idx_l < len(layers) else None
                    c.cache[0] = self._trim_conv_state(layer, c.cache[0])
            kv = [c if isinstance(c, ArraysCache) else (c.keys[..., : c.offset, :], c.values[..., : c.offset, :])
                  for c in cache]
            mx.eval([c.cache if isinstance(c, ArraysCache) else c for c in kv])
        return kv

    def _kernel_rows(self, f, x, w, kw):
        """The fewest rows from which the product f (a quantised or dense linear layer: x -> x times w) gives each row
        the bits it has at PROBE_ROWS rows, for this weight shape, layer kind (kw) and input dtype: probed once (a
        bisection over random inputs, then checked at rows above it); None when no such row count checks out."""
        mx = self.mx
        key = (tuple(w.shape), str(w.dtype), x.shape[-1], str(x.dtype),
               tuple(sorted((k, (v.shape, str(v.dtype)) if isinstance(v, mx.array) else str(v)) for k, v in kw.items())))
        memo = self.__dict__.setdefault("_qmm_rows", {})
        if key not in memo:
            n = self.PROBE_ROWS
            xs = [mx.random.normal((n, x.shape[-1]), key=mx.random.key(k)).astype(x.dtype) for k in range(3)]
            refs = [f(z) for z in xs]
            mx.eval(*refs)

            def same(r):
                return all(bool(mx.array_equal(f(z[:r]), ref[:r]).item()) for z, ref in zip(xs, refs))
            lo, hi = 1, n
            while lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if same(mid) else (mid + 1, hi)
            if lo >= n:
                memo[key] = None
            else:
                checks = sorted(set(range(lo + 1, min(n, lo + 64) + 1)) | {r for r in (2 * lo, (lo + n) // 2) if r < n})
                memo[key] = lo if all(same(r) for r in checks) else None
        return memo[key]

    def _keys_padded(self, sdpa, q, k, v, mask, pad, kw):
        """sdpa (MLX's fused attention) of the queries q over the keys / values k, v, all padded at the end with `pad`
        zero rows: the call's key count is that of the uncached forward (on head sizes without a fused kernel, 256 / 512
        on Gemma 4, MLX sums a row's attention by the key count). The mask keeps its rows, with the padding keys masked
        ("causal" keeps them out by itself); the padding rows see the keys up to their own. -> the rows of q."""
        mx = self.mx
        qL, kL = q.shape[2], k.shape[2]

        def z(x):
            return mx.concatenate([x, mx.zeros((*x.shape[:2], pad, x.shape[3]), dtype=x.dtype)], axis=2)
        if not isinstance(mask, str):
            lead = mask.shape[:-2]
            top = mx.concatenate([mask, mx.zeros((*lead, qL, pad), dtype=mx.bool_)], axis=-1)
            low = mx.concatenate([mx.ones((pad, kL), dtype=mx.bool_), mx.tril(mx.ones((pad, pad), dtype=mx.bool_))],
                                 axis=-1)
            mask = mx.concatenate([top, mx.broadcast_to(low, (*lead, pad, kL + pad))], axis=-2)
        return sdpa(z(q), z(k), z(v), mask=mask, **kw)[:, :, :qL]

    @contextmanager
    def _uncut(self, rows, ref):
        """While a cut forward of `rows` tokens (one row) builds its graph, it runs as the uncached forward of `ref`
        tokens would: every linear layer over its rows (MLX's quantised matmul, or a dense nn.Linear such as Gemma 4's
        per-layer input projection) padded with zero rows to ref, or to fewer rows when from that many on its kernel no
        longer depends on the row count (_kernel_rows); its attention over ref keys (_keys_padded). So each of its rows
        has the bits of the same row of the uncached forward (PROBE_ROWS). Products over other row counts (the readout
        rows of basal's forward) and every other op are left as they are; attention runs at least MIN_CONTINUE
        queries. The first padded attention of each shape also checks whether its rows depend on the key count
        (KEY_CHECKS; _attn_keys, used by _kernels). mx.quantized_matmul, nn.Linear.__call__ and
        mx.fast.scaled_dot_product_attention are replaced for the duration, for calls from this thread (all MLX work of
        the backend runs on its one thread). Not on --mlx-forward metal (an author decision, for speed): its cut
        forwards run at their own shapes, so a cached state is reused at any row count (_kernels: None)."""
        if self._metal:
            yield
            return
        import mlx.nn as nn
        mx = self.mx
        qmm, linear, sdpa = mx.quantized_matmul, nn.Linear.__call__, mx.fast.scaled_dot_product_attention
        me, by_keys = threading.get_ident(), self.__dict__.setdefault("_attn_keys", {})

        def ours(x):
            return (threading.get_ident() == me and x.ndim >= 2 and x.shape[-2] == rows
                    and x.size == rows * x.shape[-1])

        def run(f, x, w, kw):  # f over x padded to the uncached row count, then x's rows
            fewest = self._kernel_rows(f, x, w, kw)
            to = ref if fewest is None else min(ref, max(fewest, rows))
            if to <= rows:
                return f(x)
            pad = mx.zeros((*x.shape[:-2], to - rows, x.shape[-1]), dtype=x.dtype)
            return f(mx.concatenate([x, pad], axis=-2))[..., :rows, :]

        def quantized(x, w, *a, **kw):
            if a or not kw.get("transpose", True) or not ours(x):
                return qmm(x, w, *a, **kw)
            return run(lambda y: qmm(y, w, **kw), x, w, kw)

        def dense(mod, x):
            if not ours(x):
                return linear(mod, x)
            return run(lambda y: linear(mod, y), x, mod["weight"], {"bias": "bias" in mod})

        fwd = getattr(self, "fwd", None)
        attn_ref = 9 if fwd is not None and ref <= 8 and self._pads_to_full_kernel(None, ref) else ref

        def attention(q, k, v, *a, mask=None, **kw):
            pad = attn_ref - k.shape[2]
            causal = isinstance(mask, str) and mask == "causal"
            boolean = isinstance(mask, mx.array) and mask.dtype == mx.bool_ and mask.shape[-2:] == (q.shape[2],
                                                                                                    k.shape[2])
            if (a or kw.get("sinks") is not None or threading.get_ident() != me or q.ndim != 4 or q.shape[0] != 1
                    or q.shape[2] != rows or pad < 0 or not (causal or boolean)):
                return sdpa(q, k, v, *a, mask=mask, **kw)
            out = self._keys_padded(sdpa, q, k, v, mask, pad, kw) if pad > 0 else sdpa(q, k, v, mask=mask, **kw)
            sig = (q.shape[1], k.shape[1], q.shape[3], str(q.dtype), causal)
            if sig not in by_keys:  # its rows over other key counts: equal unless summed by the key count
                off = k.shape[2] - q.shape[2]
                alt = [self._keys_padded(sdpa, q, k, v, mask, pad + e, kw) for e in self.KEY_CHECKS]
                alt += [sdpa(q[:, :, :r], k[:, :, :off + r], v[:, :, :off + r],
                             mask=mask if causal else mask[..., :r, :off + r], **kw)
                        for r in (rows // 2, rows // 3) if r >= self.MIN_CONTINUE]
                by_keys[sig] = not all(mx.array_equal(x, out[:, :, :x.shape[2]]).item() for x in alt)
            return out
        prev_uncut = getattr(fwd, "_in_uncut", False) if fwd is not None else False
        if fwd is not None:
            fwd._in_uncut = True
        mx.quantized_matmul, nn.Linear.__call__, mx.fast.scaled_dot_product_attention = quantized, dense, attention
        try:
            yield
        finally:
            if fwd is not None:
                fwd._in_uncut = prev_uncut
            mx.quantized_matmul, nn.Linear.__call__, mx.fast.scaled_dot_product_attention = qmm, linear, sdpa

    def _state(self, root, ref=None):
        """Per-layer (keys, values) of a group's root (its tokens up to the server's cut: the state, or the template
        prefix) from the state cache, computed and stored on a miss. A root that begins with a cached one (a growing
        agent trace or chat history, or an edited state up to the edit, StateCache.longest) computes only its tokens
        past the common prefix, and the entry it extends to its end is replaced. Entries are stored as copies
        (mx.contiguous): a slice of mlx-lm's KVCache buffer, which grows in steps of 256 tokens, keeps the whole buffer
        alive, so the cache would hold more memory than its budget counts. ref: the rows of the request's uncached
        forward (_uncut). A cached entry is continued only when its rows have the bits this request's uncached forward
        gives them (the same _kernels for the row count it was computed for); otherwise the root is computed afresh
        (and still replaces the entry it extends). The same holds for an entry of exactly this root: one computed at
        other row counts (another request about the same state: a single question, then other questions) is not
        returned; the root's first entry keeps the plain key (StateCache.has, the server's cut), an entry at other
        bits is keyed by the root and its kernels. On --mlx-forward metal none of this (an author decision, for speed:
        _kernels gives None): one entry per root, reused at any row count, and every cached entry a root begins with
        is continued. A root reused as it is has the bits of its own forward whichever request computed it, but a root
        that continues a cached shorter one has other bits than when computed whole, so its answers depend on which
        request cached the shorter one first (basal-2.0-mini-MLX-8bit: up to 0.006 in probability); without the state
        cache, an answer does not depend on request order."""
        mx, cache = self.mx, self.state_cache
        refs = self.__dict__.setdefault("_refs", {})  # entry key -> the uncached row count its rows were computed for
        bits = self._kernels(ref)

        def same_bits(old):
            return self._kernels(refs.get(old)) == bits
        key1 = cache.key(root)
        key2 = cache.key(list(root) + [-1, *bits]) if bits else key1
        if cache.has(key1) and (not bits or same_bits(key1)):
            key = key1
        elif key2 != key1 and cache.has(key2):
            key = key2
        else:
            key = key2 if (bits and cache.has(key1)) else key1
        kv = cache.get(key)
        if kv is not None:
            return kv
        initial, replaces = None, None
        found = cache.longest(root, accept=same_bits)
        if found is not None:
            old, pkv, m, n = found
            if cache.BLOCK <= m < len(root):
                replaces = old if m == n else None
                initial = [(k[..., :m, :], v[..., :m, :]) for k, v in pkv]
        else:
            ext = cache.longest(root, use=lambda _: False)
            if ext is not None:
                old, _, m, n = ext
                if cache.BLOCK <= m < len(root) and m == n:
                    replaces = old
        kv = [(mx.contiguous(k), mx.contiguous(v)) for k, v in self._prefix(root, initial, ref)]
        mx.eval(kv)
        cache.put(key, kv, tokens=root, replaces=replaces)
        refs[key] = ref
        if len(refs) > 2 * len(cache.entries) + 64:  # entries evicted or replaced since
            self._refs = {k: r for k, r in refs.items() if k in cache.entries}
        return kv

    def _kernels(self, ref):
        """What decides a cut forward's bits for an uncached forward of ref rows (_uncut): per probed weight shape the
        row count its products run at, and ref itself when an attention's rows depend on the key count. Two row counts
        with the same give every row the same bits. None: not known, and on --mlx-forward metal (no _uncut): one entry
        per state, reused by every request."""
        if ref is None or self._metal:
            return None
        rows = tuple(ref if c is None else min(ref, c) for c in self.__dict__.get("_qmm_rows", {}).values())
        return rows + ((ref,) if any(self.__dict__.get("_attn_keys", {}).values()) else ())

    @staticmethod
    def _shared_len(toks):
        """Tokens of the prefix shared by all prompts of a group (each prompt keeps at least its last token)."""
        return min(len(os.path.commonprefix(toks)), min(map(len, toks)) - 1)

    def _packed(self, groups):
        """Groups -> hidden states at every prompt's last token, one forward: each group is one row (its shared prefix
        once, then every suffix; each suffix's positions continue from the end of the prefix, and the mask lets it see
        the prefix and its own earlier tokens only), the rows right-padded into one batch. Under --mlx-forward metal
        the groups are packed into one flat row without padding: up to STEEL_FLAT_TOKENS (1,024) MLX's attention with
        a [1, 1, T, T] block mask, above it flat_soam_attn, which builds no mask."""
        mx = self.mx
        if self._metal:
            from . import mlx_attn_kernels as ma
            ids_l, pos_l, grp_l, seg_l, ro_l, sfx_bstart_l = [], [], [], [], [], []
            single_p = None
            for g_idx, toks in enumerate(groups):
                P = self._shared_len(toks)
                if len(groups) == 1:
                    single_p = P
                ids_l.extend(toks[0][:P])
                pos_l.extend(range(P))
                grp_l.extend([g_idx] * P)
                seg_l.extend([0] * P)
                for s, t in enumerate(toks, 1):
                    bstart = len(ids_l)
                    slen = len(t) - P
                    ids_l.extend(t[P:])
                    pos_l.extend(range(P, len(t)))
                    grp_l.extend([g_idx] * slen)
                    seg_l.extend([s] * slen)
                    sfx_bstart_l.extend([bstart] * slen)
                    ro_l.append(len(ids_l) - 1)
            ids = mx.array(ids_l, dtype=mx.int32)
            pos = mx.array(pos_l, dtype=mx.int32)
            grp = mx.array(grp_l, dtype=mx.int32)
            seg = mx.array(seg_l, dtype=mx.int32)
            ro = mx.array(ro_l, dtype=mx.int32)
            if len(ids_l) <= self.fwd.STEEL_FLAT_TOKENS:  # (MLX's attention with a mask: no block bounds, no sfx_bstart;
                return self.fwd.hidden_flat(ids, pos, grp, seg, ro, None)  # their Python loops cost every request)
            blk_bounds = ma.compute_block_bounds(grp_l, seg_l, two_way=False)
            if len(groups) == 1 and single_p and single_p < len(ids_l):
                sfx_bstart = mx.array(sfx_bstart_l, dtype=mx.int32)
                return self.fwd.hidden_flat(ids, pos, grp, seg, ro, blk_bounds,
                                            single_group_p=single_p, sfx_bstart=sfx_bstart)
            return self.fwd.hidden_flat(ids, pos, grp, seg, ro, blk_bounds)
        rows = []
        for toks in groups:
            P = self._shared_len(toks)
            ids, pos, seg, last = list(toks[0][:P]), list(range(P)), [0] * P, []
            for s, t in enumerate(toks, 1):
                ids += t[P:]; pos += range(P, len(t)); seg += [s] * (len(t) - P); last.append(len(ids) - 1)
            rows.append((ids, pos, seg, last))
        L, pad = max(len(r[0]) for r in rows), self.tok.pad_token_id
        ids = mx.array([r[0] + [pad] * (L - len(r[0])) for r in rows])
        pos = mx.array([r[1] + [0] * (L - len(r[1])) for r in rows])
        seg = mx.array([r[2] + [-1] * (L - len(r[2])) for r in rows])  # -1: padding (sees itself only)
        si, sj = seg[:, :, None], seg[:, None, :]
        mask = mx.tril(mx.ones((L, L), dtype=mx.bool_)) & (sj >= 0) & ((sj == 0) | (sj == si))
        mask = mask | mx.eye(L, dtype=mx.bool_)
        if self.fwd is not None:  # every row's readouts, padded with its last one
            R = max(len(r[3]) for r in rows)
            h = self.fwd.hidden(ids, mx.array([r[3] + r[3][-1:] * (R - len(r[3])) for r in rows]), pos=pos,
                                mask=mask[:, None])
            return h[mx.array([b for b, r in enumerate(rows) for _ in r[3]]),
                     mx.array([k for r in rows for k in range(len(r[3]))])]
        h = self.lm.model(ids, cache=[_PackedRow(pos, mask[:, None])] * len(self.lm.model.layers))
        return h[mx.array([b for b, r in enumerate(rows) for _ in r[3]]), mx.array([j for r in rows for j in r[3]])]

    def _group(self, toks, lids, cut=None):
        """One group: shared prefix once, then the suffixes in batches of max_rows, a batch of more than TOKEN_BUDGET
        padded tokens split by length (with `alone`, Qwen3.5: every batch sorted by length, at most TOKEN_BUDGET padded
        tokens per batch). cut: the server's state-cache cut
        (tokens of the root, which every prompt of the group begins with): the root's keys / values come from the state
        cache (_state) and only the rest of the shared prefix is computed over them; a single prompt runs as
        _cut_single. The cold and the cached request run the same forwards, so a cached state gives bit-identical
        probabilities. Against the same request without the cache (the shared prefix in one forward) the cut forwards
        run their linear layers and attention at the uncached forward's row and key counts (_uncut), so a state
        computed for this request gives the uncached bits; one computed for another request (other questions) can
        differ in the last bits where that request's length picked other kernels
        (HARDWARE.md#apple-m4-state-cache-on---mode-mlx). On --mlx-forward metal the cut forwards run at their own
        shapes instead (_uncut, _state)."""
        if cut and self.state_cache is not None and len(toks) == 1 and cut < len(toks[0]):
            return [self._cut_single(toks[0], lids[0], cut)]
        P = self._shared_len(toks)
        if cut and self.state_cache is not None and cut <= P:
            prefix = self._state(list(toks[0][:cut]), P)
            if P > cut:
                prefix = self._prefix(toks[0][:P], prefix, P)
        else:
            prefix = self._prefix(toks[0][:P]) if P > 0 else None
        if self.alone:
            res = [None] * len(toks)
            for c in self._chunks([len(t) - P for t in toks]):
                for j, p in zip(c, self._letters(self._forward([toks[j][P:] for j in c], prefix), [lids[j] for j in c])):
                    res[j] = p
            return res
        out = [None] * len(toks)
        for i in range(0, len(toks), self.max_rows):
            batch = list(range(i, min(i + self.max_rows, len(toks))))
            lens = [len(toks[j]) - P for j in batch]
            # A batch over TOKEN_BUDGET padded tokens (long suffixes) is split by length, as _singles splits; one within
            # it runs whole, as before (the same forward, so the same bits).
            parts = [batch] if len(batch) * max(lens) <= self.TOKEN_BUDGET else \
                [[batch[k] for k in c] for c in self._chunks(lens)]
            for c in parts:
                for j, p in zip(c, self._letters(self._forward([toks[j][P:] for j in c], prefix), [lids[j] for j in c])):
                    out[j] = p
        return out

    def _cut_single(self, toks, lids, cut):
        """A single prompt with a cut, as the uncached path reads it (_singles: one forward of the whole prompt): the
        state's keys / values from the cache (_state), then the rest of the prompt in one forward over them (at least
        MIN_CONTINUE tokens: from earlier in the state when the rest is shorter), read out at its last token, at the
        whole prompt's row and key counts (_uncut)."""
        L = len(toks)
        root = self._state(list(toks[:cut]), L)
        m = max(0, min(cut, L - self.MIN_CONTINUE))
        past = [(k[..., :m, :], v[..., :m, :]) for k, v in root] if m else None
        with self._uncut(L - m, L):
            h = self._forward([toks[m:]], past)
        return self._letters(h, [lids])[0]

    def _chunks(self, lens, budget=None):
        """Indices of rows of these lengths, sorted by length, in right-padded batches of at most max_rows rows and
        `budget` (default TOKEN_BUDGET) tokens."""
        chunks, cur, budget = [], [], budget or self.TOKEN_BUDGET
        for k in sorted(range(len(lens)), key=lambda k: lens[k]):
            if cur and (len(cur) >= self.max_rows or (len(cur) + 1) * lens[k] > budget):
                chunks.append(cur); cur = []
            cur.append(k)
        return chunks + [cur]

    def _singles(self, toks, lids):
        """Unrelated prompts: right-padded batches of similar length, no cache; with `alone` (Qwen3.5) one prompt per
        forward, each queued (mx.async_eval) while the GPU runs the one before."""
        if self.alone:
            hs = []
            for t in toks:
                hs.append(self._forward([t]))
                self.mx.async_eval(hs[-1])
            return self._letters(self.mx.concatenate(hs), lids)
        res = [None] * len(toks)
        for c in self._chunks([len(t) for t in toks]):
            for j, p in zip(c, self._letters(self._forward([toks[j] for j in c]), [lids[j] for j in c])):
                res[j] = p
        return res

    def _two_way_singles(self, toks, lids):
        """Read each prompt whole with full bidirectional attention (`allow(i,j) = True` across all layers).

        Each prompt runs in its own forward (no cross-request flat packing) so answers are bit-identical regardless
        of concurrent traffic and match the single-request forward calibration was fitted on: short prompts up to
        half of STEEL_FLAT_TOKENS run through single-prompt `hidden_flat`, and longer prompts (up to
        max_prompt=4096) run via `hidden_two_way_single` with unmasked Steel FlashAttention + Split-KV FP32 readout.
        """
        mx = self.mx
        from . import mlx_attn_kernels as ma

        res = [None] * len(toks)
        limit = self.fwd.STEEL_FLAT_TOKENS
        short_idx = [i for i, t in enumerate(toks) if len(t) <= limit // 2]
        long_idx = [i for i, t in enumerate(toks) if len(t) > limit // 2]

        # Run each short two-way prompt in its own single-prompt forward so its tile offsets (and therefore
        # probabilities on deep bf16 models) never depend on neighbouring requests in the same engine call.
        chunks = [[i] for i in sorted(short_idx, key=lambda k: len(toks[k]))]

        for chunk in chunks:
            ids_l, pos_l, grp_l, seg_l, ro_l = [], [], [], [], []
            for g_i, k in enumerate(chunk):
                t = toks[k]
                L = len(t)
                ids_l.extend(t)
                pos_l.extend(range(L))
                grp_l.extend([g_i] * L)
                seg_l.extend([0] * L)
                ro_l.append(len(ids_l) - 1)
            ids = mx.array(ids_l, dtype=mx.int32)
            pos = mx.array(pos_l, dtype=mx.int32)
            grp = mx.array(grp_l, dtype=mx.int32)
            seg = mx.array(seg_l, dtype=mx.int32)
            ro = mx.array(ro_l, dtype=mx.int32)
            bb = (None if len(ids_l) <= self.fwd.STEEL_FLAT_TOKENS  # (read only above it, by flat_soam_attn)
                  else ma.compute_block_bounds(grp_l, seg_l, two_way=True))
            h = self.fwd.hidden_flat(ids, pos, grp, seg, ro, bb, two_way=True)
            for k, p in zip(chunk, self._letters(h, [lids[k] for k in chunk])):
                res[k] = p

        for k in long_idx:
            h = self.fwd.hidden_two_way_single(mx.array(toks[k], dtype=mx.int32))
            res[k] = self._letters(h, [lids[k]])[0]
        return res

    def _run_shared(self, groups):
        # An empty prompt has no last token to read: every forward would read a padding position (or index -1)
        # instead, and answer for nothing. Refused, as GraphBackend._pack refuses it.
        groups = [(self.encode(g[0]), *g[1:]) for g in groups]
        if any(not t for g in groups for t in g[0]):
            raise ValueError("an empty prompt: every prompt needs at least one token")
        # Two-way model (basal.json "two_way"): each prompt is read whole without sharing prefix KV;
        # prompts within two_way_rows caps run bidirectionally, over-cap prompts fall back to causal.
        if getattr(self, "two_way", None):
            enc = [(self.encode(g[0]), g[1]) for g in groups]
            out = [[None] * len(t) for t, _ in enc]
            tw_items, causal_items = [], []
            for gi, (toks, lids) in enumerate(enc):
                for pi, (t, x, is_tw) in enumerate(zip(toks, lids, two_way_rows(toks, self.two_way))):
                    (tw_items if is_tw else causal_items).append((gi, pi, t, x))
            if tw_items:
                probs = self._two_way_singles([x[2] for x in tw_items], [x[3] for x in tw_items])
                for (gi, pi, _, _), p in zip(tw_items, probs):
                    out[gi][pi] = p
            if causal_items:
                if self._metal:
                    probs = [self._letters(self._forward([x[2]]), [x[3]])[0] for x in causal_items]
                else:
                    probs = self._singles([x[2] for x in causal_items], [x[3] for x in causal_items])
                for (gi, pi, _, _), p in zip(causal_items, probs):
                    out[gi][pi] = p
            return out
        # a group the server cut for the state cache (its third element) runs through _group, single prompts too
        cut = self.state_cache is not None
        enc = [(self.encode(g[0]), g[1], g[2] if cut and len(g) > 2 else None) for g in groups]
        out = [None] * len(groups)
        single = [k for k, (t, _, c) in enumerate(enc) if len(t) == 1 and not c]
        if single:
            for k, p in zip(single, self._singles([enc[k][0][0] for k in single], [enc[k][1][0] for k in single])):
                out[k] = [p]
        if self.packed:  # packed row length: the prefix once, then every suffix
            n = {k: sum(map(len, t)) - (len(t) - 1) * self._shared_len(t)
                 for k, (t, _, c) in enumerate(enc) if out[k] is None and not c}
            max_pack = self.fwd.FLAT_PACK_TOKENS if self._metal else self.PACK_TOKENS
            fit = [k for k in n if n[k] <= max_pack]
            for c in self._chunks([n[k] for k in fit], self.PACK_BUDGET) if fit else []:
                ks = [fit[j] for j in c]
                probs = self._letters(self._packed([enc[k][0] for k in ks]), [x for k in ks for x in enc[k][1]])
                for k in ks:
                    out[k], probs = probs[: len(enc[k][1])], probs[len(enc[k][1]):]
        for k, (t, x, c) in enumerate(enc):
            if out[k] is None:
                out[k] = self._group(t, x, c)
        return out

    def run_shared(self, groups, policy=None):
        return self.pool.submit(self._run_shared, groups).result()

    def run(self, prompts, ids_list):
        return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)])]


class GGUFBackend(GraphBackend):
    """A GGUF file in process through llama.cpp (llama-cpp-python: Metal on Apple Silicon, CUDA or CPU elsewhere). Only
    the weights come from the GGUF file; tokenizer, chat template and CALIBRATION.json come from the Hugging Face model
    directory, so the token ids are exactly those of the other backends. The packed prefix trie of a group (as in
    GraphBackend: the state once, every question and option order after it) becomes llama.cpp sequences: every readout
    has its own sequence and every token belongs to the sequences of all readouts below its block, so a shared prefix
    is computed once and each readout sees its own prompt only. All rows of a chunk go through one llama_decode
    (unified KV cache, cleared per chunk).

    Hybrid and recurrent architectures (Qwen3.5's Gated DeltaNet layers: GGUF architecture qwen35; Mamba, RWKV) keep
    a recurrent state per sequence, which a token shared by several sequences cannot have; on the CPU llama.cpp
    returned non-finite logits whenever several sequences shared one llama_decode (the 0.8B pico's Q8_0: 300 of 300
    held-out prompts at 16 per decode, 0 of 300 at one; llama-cpp-python 0.3.36, 22 Oct). Such a model decodes one prompt
    per llama_decode, from its first token (N_SEQ = 1: every group is split into single prompts), so a request's
    state is computed once per question and option order."""

    KIND = "gguf"  # its own run_shared: no early readouts, one call at a time (KIND_CAPS)

    N_CTX = 16384  # KV cells per chunk: room for a single long prompt
    context, context_reason = N_CTX, f"the in-process llama.cpp context ({N_CTX} cells)"
    N_SEQ = 64     # readouts (sequences) per chunk
    # GGUF architectures with recurrent-state layers (beside llama.cpp's own is_recurrent / is_hybrid flags)
    RECURRENT_ARCHS = ("qwen35", "qwen3next", "mamba", "rwkv", "jamba", "falcon-h1", "plamo2", "granitehybrid",
                       "nemotron_h", "lfm2", "kimi-linear")

    def __init__(self, model_dir, gguf, n_gpu_layers=-1):
        import logging

        refuse_looped(model_dir, "gguf")  # (a -GGUF repository of a looped model: llama.cpp has no loop either)
        if why := one_way_refused(model_dir, "gguf"):
            raise Refused(why)
        if why := noncausal_refused(model_dir, "gguf"):
            raise Refused(f"{model_dir}: {why}")
        why = rope_length_refused(model_dir, "gguf")
        if why:
            raise ValueError(f"{model_dir}: {why}")
        import llama_cpp as C
        logging.getLogger("llama-cpp-python").setLevel(logging.ERROR)  # llama.cpp load / Metal info lines
        self.C = C
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.prefill = PREFILL
        self._init_packing(torch.device("cpu"))  # (llama.cpp runs the forwards; the packing is on the host)
        C.llama_backend_init()
        mp = C.llama_model_default_params()
        mp.n_gpu_layers = n_gpu_layers
        self.cmodel = C.llama_model_load_from_file(str(gguf).encode(), mp)
        if not self.cmodel:
            raise ValueError(f"llama.cpp could not load {gguf}")
        self.arch = self._meta("general.architecture") or ""
        self.recurrent = bool(C.llama_model_is_recurrent(self.cmodel) or C.llama_model_is_hybrid(self.cmodel)
                              or self.arch.startswith(self.RECURRENT_ARCHS)
                              or self._meta(f"{self.arch}.ssm.state_size"))
        if self.recurrent:
            self.N_SEQ = 1
        # a full model directory: its architecture must match the GGUF file; the -GGUF repositories carry tokenizer and
        # calibration without config.json (their .gguf files belong to them)
        cp = Path(model_dir) / "config.json"
        cfg = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
        cfg = cfg.get("text_config") or cfg  # Gemma 4 (basal-omni): the decoder's settings are in text_config
        for name, llama_name in (("num_hidden_layers", "llama_model_n_layer"), ("hidden_size", "llama_model_n_embd")):
            if not cfg:
                break
            expected = cfg.get(name)
            if expected is None:
                raise ValueError(f"{model_dir}/config.json is missing {name}")
            actual = getattr(C, llama_name)(self.cmodel)
            if actual != expected:
                raise ValueError(f"{gguf}: {llama_name.removeprefix('llama_model_')} is {actual}, "
                                 f"but {model_dir}/config.json specifies {name}={expected}")
        self.n_vocab = C.llama_vocab_n_tokens(C.llama_model_get_vocab(self.cmodel))
        expected_vocab = cfg.get("vocab_size")
        if expected_vocab is not None and self.n_vocab != expected_vocab:
            raise ValueError(f"{gguf}: vocabulary is {self.n_vocab}, "
                             f"but {model_dir}/config.json specifies vocab_size={expected_vocab}")
        if self.n_vocab < len(self.tok):
            raise ValueError(f"{gguf}: vocabulary of {self.n_vocab} tokens, tokenizer of {model_dir} has {len(self.tok)}")
        cp = C.llama_context_default_params()
        cp.n_ctx = cp.n_batch = self.N_CTX
        cp.n_ubatch = 512
        cp.n_seq_max = self.N_SEQ
        cp.kv_unified = True  # sequences share the cells of their common prefix
        cp.swa_full = True  # sliding-window layers (Gemma 4) keep every cell: a shared prefix cell stays readable
        # llama.cpp's own default is 4 threads (GGML_DEFAULT_N_THREADS); PyTorch's count is the physical cores (or
        # OMP_NUM_THREADS / torch.set_num_threads). Each output element stays one dot product in one thread: same logits.
        cp.n_threads = cp.n_threads_batch = torch.get_num_threads()
        self.ctx = C.llama_init_from_model(self.cmodel, cp)
        if not self.ctx:
            raise ValueError("llama.cpp could not create a context")
        self.batch = C.llama_batch_init(self.N_CTX, 0, self.N_SEQ)  # a prefix token belongs to every readout below it

    def _meta(self, key):
        """A metadata value of the GGUF file as a string, None if absent."""
        import ctypes
        buf = ctypes.create_string_buffer(256)
        n = self.C.llama_model_meta_val_str(self.cmodel, key.encode(), buf, ctypes.sizeof(buf))
        return buf.value.decode() if n >= 0 else None

    def close(self):
        C = getattr(self, "C", None)
        if C is None:
            return
        batch, self.batch = getattr(self, "batch", None), None
        ctx, self.ctx = getattr(self, "ctx", None), None
        cmodel, self.cmodel = getattr(self, "cmodel", None), None
        if batch is not None:
            C.llama_batch_free(batch)
        if ctx:
            C.llama_free(ctx)
        if cmodel:
            C.llama_model_free(cmodel)

    def __del__(self):
        self.close()

    def _oversize(self, pack, n):
        return len(pack[0]) > self.N_CTX or n > self.N_SEQ

    def _decode_chunks(self, units):
        """Units sorted by length, cut into chunks of at most N_CTX tokens and N_SEQ readouts."""
        out, cur, n_tok, n_seq = [], [], 0, 0
        for k in sorted(range(len(units)), key=lambda k: len(units[k][0][0])):
            t, r = len(units[k][0][0]), len(units[k][1])
            if t > self.N_CTX:
                raise RequestError(f"prompt too long for the GGUF backend: {t} tokens (max {self.N_CTX})")
            if cur and (n_tok + t > self.N_CTX or n_seq + r > self.N_SEQ):
                out.append(cur); cur, n_tok, n_seq = [], 0, 0
            cur.append(k); n_tok += t; n_seq += r
        return out + ([cur] if cur else [])

    def _decode(self, packs, idx):
        """One llama_decode for the packed rows idx -> readout logits [n_readouts, n_vocab] (float32)."""
        C, b = self.C, self.batch
        n, base, reads = 0, 0, []
        for k in idx:
            t, pos, seg, last, parent = packs[k]
            below = [[] for _ in parent]  # sequences (readouts) below every block of the trie
            for r, i in enumerate(last):
                blk = seg[i]
                while blk >= 0:
                    below[blk].append(base + r); blk = parent[blk]
            for tok, p, s in zip(t, pos, seg):
                b.token[n], b.pos[n], b.logits[n] = tok, p, 0
                b.n_seq_id[n] = len(below[s])
                for j, q in enumerate(below[s]):
                    b.seq_id[n][j] = q
                n += 1
            for i in last:
                b.logits[n - len(t) + i] = 1
                reads.append(n - len(t) + i)
            base += len(last)
        b.n_tokens = n
        C.llama_memory_clear(C.llama_get_memory(self.ctx), False)
        if C.llama_decode(self.ctx, b) != 0:
            raise RuntimeError("llama_decode failed")
        return np.stack([np.ctypeslib.as_array(C.llama_get_logits_ith(self.ctx, r), shape=(self.n_vocab,))
                         for r in reads])

    def run(self, prompts, ids_list):
        return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)])]

    @_one_call
    def run_shared(self, groups, policy=None):
        units = self._units(groups)
        probs = [None] * len(units)
        for idx in self._decode_chunks(units):
            lg = self._decode([u[0] for u in units], idx)
            pr = []
            for m, ids in enumerate(x for k in idx for x in units[k][1]):
                z = lg[m, list(ids)].astype(np.float64)
                if np.isnan(z).any() or np.isposinf(z).any() or not np.isfinite(z).any():  # (the softmax gave NaN)
                    raise RuntimeError(f"llama.cpp returned non-finite logits for the option codes ({z.tolist()}): "
                                       "its answer cannot be read")
                e = np.exp(z - z.max())
                pr.append((e / e.sum()).tolist())
            j = 0
            for k in idx:
                n = len(units[k][1]); probs[k] = pr[j: j + n]; j += n
        return self._assemble(groups, units, probs)


class EdgeBackend(GraphBackend):
    """basal-edge (3.0.7): a GGUF file in the native decision forward (native/edge through basal/edge.py; CPU with
    runtime ISA dispatch, Vulkan, CUDA or Metal). Only the weights come from the GGUF file; tokenizer, chat template,
    basal.json and calibration come from the model directory, as for GGUFBackend. Unlike llama.cpp it reads a two-way
    model (basal.json "two_way") as trained: each prompt whole, the global layers both ways where two_way_rows allows,
    the sliding-window layers causal, so it serves the bf16 model's reading. The library returns the final normalised
    hidden state at each prompt's last token; the code rows are read here in fp32 with the model's soft cap
    (basal/readout.py), as in every torch engine.

    Every prompt is a unit of its own (no prefix trie: a two-way prompt's state is read knowing its question); the
    prompts of a call go to the library in chunks of at most max_batch_tokens tokens."""

    KIND = "edge"
    EDGE_MAX_PROMPT = 8192  # the native graph's longest single prompt (one-way; two-way prompts stop at 4,096)

    def __init__(self, model_dir, gguf, device="auto", threads=0, gpu_budget_mb=0, max_batch_tokens=8192, native=None):
        from .prompt import model_option_isolation, model_prefix_bidir, model_two_way
        refuse_looped(model_dir, "edge")
        if model_option_isolation(model_dir) or model_prefix_bidir(model_dir):
            raise Refused(f"{model_dir}: isolated options and state prefixes read both ways are not in --mode edge; "
                          "serve this model with --mode eager")
        if why := noncausal_refused(model_dir, "edge"):
            raise Refused(f"{model_dir}: {why}")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.prefill = PREFILL
        self._init_packing(torch.device("cpu"), shared=False)
        self.two_way = model_two_way(model_dir)
        if native is None:
            from .edge import EdgeModel
            native = EdgeModel(gguf, device=device, threads=threads, gpu_budget_mb=gpu_budget_mb,
                               max_batch_tokens=max_batch_tokens)
        self.native, self.max_batch_tokens = native, int(max_batch_tokens)
        # the longest prompt the native forward takes: one-way (causal) up to max_batch_tokens and at most 8,192 (a
        # two-way model's max_record); two-way prompts are within max_prompt (4,096) by two_way_rows
        self.context = min(self.max_batch_tokens, self.EDGE_MAX_PROMPT)
        self.context_reason = f"the native edge forward's longest prompt ({self.context} tokens; --edge-batch-tokens)"
        cp = Path(model_dir) / "config.json"
        cfg = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
        cfg = cfg.get("text_config") or cfg
        for name, got in (("num_hidden_layers", native.n_layers), ("hidden_size", native.hidden),
                          ("vocab_size", native.vocab)):
            want = cfg.get(name)
            if want is not None and want != got:
                raise ValueError(f"{gguf}: {name} is {got}, but {model_dir}/config.json specifies {want}")
        if native.vocab < len(self.tok):
            raise ValueError(f"{gguf}: vocabulary of {native.vocab} tokens, tokenizer of {model_dir} has {len(self.tok)}")
        self.softcap = cfg.get("final_logit_softcapping")
        from .edge import EdgeHead
        self.head = EdgeHead(native)
        self.device_desc = native.desc
        # the device the native forward resolved (--edge-device auto picks a GPU when the wheel has one): the
        # inference signature's "device" (decision_rules: kernels differ between devices)
        from .edge import cpu_threads, device_type
        self.edge_device = device_type(native.desc)
        self.edge_threads = cpu_threads(native.desc)  # (CPU only: the order of ggml's split attention sums)

    def _to_dev(self, x):  # (everything here is on the host)
        return torch.from_numpy(x) if isinstance(x, np.ndarray) else x

    def close(self):
        native, self.native = getattr(self, "native", None), None
        if native is not None:
            native.close()

    def _chunks(self, units):
        """Unit indices sorted by length, in chunks of at most max_batch_tokens tokens (a longer prompt alone)."""
        out, cur, n = [], [], 0
        for k in sorted(range(len(units)), key=lambda k: len(units[k][0][0])):
            t = len(units[k][0][0])
            if cur and n + t > self.max_batch_tokens:
                out.append(cur); cur, n = [], 0
            cur.append(k); n += t
        return out + ([cur] if cur else [])

    def run(self, prompts, ids_list):
        return [r[0] for r in self.run_shared([([p], [x]) for p, x in zip(prompts, ids_list)])]

    @_one_call
    def run_shared(self, groups, policy=None):
        units = self._units(groups)
        probs = [None] * len(units)
        for idx in self._chunks(units):
            packs = [units[k][0] for k in idx]
            h = self.native.forward([list(pk[0]) for pk in packs], [bool(getattr(pk, "two_way", False)) for pk in packs])
            lids = [list(units[k][1][0]) for k in idx]
            for k, p in zip(idx, self._code_readout().probs_each(torch.from_numpy(h), lids)):
                probs[k] = [p]
        return self._assemble(groups, units, probs)


class _HTTPLetters(Capable):
    """Shared part of the HTTP backends (Ollama, llama.cpp server): one request per prompt (one generated token with
    the top log-probabilities at the answer position), sent sequentially so that the engine's prompt cache reuses the
    state between the option orders and the questions of a request; `parallel` > 1 sends that many at once (for an
    engine started with several slots / OLLAMA_NUM_PARALLEL)."""

    TOP = 20  # top log-probabilities requested; the option letters dominate the answer position
    RETRIES = 3  # dropped connections retried per request
    max_codes = None  # most options per question the engine can read (None: no limit of its own)
    context = None  # longest prompt in tokens the engine takes (None: unknown; the model's context applies)

    def __init__(self, model_dir, url, parallel=1, timeout=120.0):
        import httpx
        refuse_looped(model_dir, self.KIND)  # (the GGUF file it serves has no loop)
        if why := one_way_refused(model_dir, self.KIND):
            raise Refused(why)
        if why := noncausal_refused(model_dir, self.KIND or "http"):
            raise Refused(f"{model_dir}: {why}")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.prefill = PREFILL
        from .auth import env_certs, proxied  # (an engine server on this machine: directly, never through a proxy)
        from .urlutil import normalize_base_url
        self.base_url = normalize_base_url(url)
        self.http = httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=proxied(self.base_url),
                                 **env_certs(self.base_url))
        self.parallel = parallel
        self.pool = None
        if parallel > 1:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(max_workers=parallel)

    def _url(self, path):
        base = getattr(self, "base_url", None)
        if not base:
            return path
        from .urlutil import join_url
        return join_url(base, path)

    def _post(self, path, body):
        """POST with a few retries on dropped connections (an engine restarting or closing an idle keep-alive). A read
        timeout is not retried: the engine has the prompt and is still computing it, and each retry posted it again
        (up to 4 times, 120 s each)."""
        import time

        import httpx
        target = self._url(path)
        for k in range(self.RETRIES + 1):
            try:
                r = self.http.post(target, json=body)
                r.raise_for_status()
                return r.json()
            except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
                raise
            except httpx.TransportError:  # connection refused / reset, server disconnected
                if k == self.RETRIES:
                    raise
                time.sleep(0.5 * 2 ** k)

    def run(self, prompts, ids_list):
        jobs = list(zip(prompts, ids_list))
        lps = list(self.pool.map(lambda j: self._one(*j), jobs)) if self.pool else [self._one(*j) for j in jobs]
        return [torch.softmax(torch.tensor(x, dtype=torch.float32), -1).tolist() for x in lps]

    def run_shared(self, groups, policy=None):
        return _split(self.run([p for g in groups for p in g[0]], [x for g in groups for x in g[1]]), groups)

    def close(self):
        pool, self.pool = getattr(self, "pool", None), None
        if pool is not None:
            pool.shutdown(wait=True)
        self.http.close()


class OllamaBackend(_HTTPLetters):
    """Ollama (GGUF exports: the -GGUF repositories; Apple Silicon, CPU, CUDA). The prompt is rendered and
    calibrated here (the model directory gives the tokenizer, chat template and CALIBRATION.json) and sent as a raw
    prompt (`raw: true`: no Ollama template) to /api/generate with one generated token and `logprobs` /
    `top_logprobs`; Ollama tokenizes it with the GGUF vocabulary. Letters missing from the top list get -1e9 (their
    log-probability is below the TOP-th token, i.e. practically zero next to the letters that are listed)."""
    KIND = "ollama"

    takes_text = True  # Ollama accepts text only; the server skips its own tokenization
    max_codes = 20  # Ollama refuses top_logprobs > 20, so a question can have at most 20 options
    max_codes_reason = "Ollama returns at most 20 top log-probabilities per position; use --mode gguf or llamacpp"

    def __init__(self, model_dir, url="http://127.0.0.1:11434", model=None, parallel=1, num_ctx=4096, keep_alive="30m"):
        super().__init__(model_dir, url, parallel)
        if not model:
            raise ValueError("--ollama-model is required for --mode ollama")
        self.name, self.num_ctx, self.keep_alive = model, num_ctx, keep_alive
        self.letter_text = {}
        self.checked = False
        self.context = num_ctx - 1  # Ollama truncates a longer prompt silently; num_ctx holds the generated token
        self.context_reason = f"Ollama's num_ctx {num_ctx}"

    def _raw(self, prompt):
        """The rendered prompt starts with the BOS text; the GGUF exports set add_bos_token, so Ollama adds BOS itself
        (sending it as text too would give two)."""
        bos = self.tok.bos_token
        return prompt[len(bos):] if bos and prompt.startswith(bos) else prompt

    def _text(self, i):
        if i not in self.letter_text:
            self.letter_text[i] = self.tok.decode([i])
        return self.letter_text[i]

    def body(self, prompt):
        return {"model": self.name, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
                "top_logprobs": self.TOP, "keep_alive": self.keep_alive,
                "options": {"num_predict": 1, "temperature": 0, "num_ctx": self.num_ctx}}

    @staticmethod
    def parse(resp, letters):
        """/api/generate response -> log-probability of each letter text at the first generated position."""
        if not resp.get("logprobs"):  # (an Ollama without log-probabilities: a bare KeyError before)
            raise RuntimeError("Ollama returned no log-probabilities (\"logprobs\" of /api/generate): --mode ollama "
                               "needs an Ollama version that returns them; update Ollama, or serve the GGUF file with "
                               "--mode gguf or llamacpp")
        first = resp["logprobs"][0]
        got = {}
        for x in first.get("top_logprobs") or []:
            tok, lp = x["token"], float(x["logprob"])
            if tok not in got or lp > got[tok]:
                got[tok] = lp
        ftok, flp = first["token"], float(first["logprob"])
        if ftok not in got or flp > got[ftok]:
            got[ftok] = flp
        return code_logprobs(got, letters, "Ollama")

    def _one(self, prompt, ids):
        if not isinstance(prompt, str):
            prompt = self.tok.decode(prompt)
        out = self._post("/api/generate", self.body(self._raw(prompt)))
        if not self.checked:  # first request: Ollama's token count must equal ours (same tokenizer, one BOS)
            self.checked = True
            n, got = len(self.tok(prompt, add_special_tokens=False).input_ids), out.get("prompt_eval_count")
            if got is not None and got != n:
                import warnings
                warnings.warn(f"Ollama evaluated {got} prompt tokens, the basal tokenizer gives {n}: the GGUF vocabulary "
                              "differs from the model's tokenizer (use the GGUF files of the -GGUF repositories)")
        return self.parse(out, [self._text(i) for i in ids])


class LlamaCppBackend(_HTTPLetters):
    """llama.cpp server (`llama-server -m model.gguf`): the same readout from /completion with the prompt given as
    token ids (exactly the server's tokens) and `n_probs`; the log-probabilities are those of the raw logits
    (`post_sampling_probs` off). The prompt cache (`cache_prompt`) shares the state between requests of one slot.
    llama.cpp has no cap on `n_probs` below the vocabulary, so a question with k options asks for max(20, k + 10)."""
    KIND = "llamacpp"

    def __init__(self, model_dir, url="http://127.0.0.1:8080", parallel=1, timeout=120.0):
        super().__init__(model_dir, url, parallel, timeout)
        n = self.slot_context()
        if n:
            self.context, self.context_reason = n - 1, f"llama-server's context per slot ({n} tokens)"

    def slot_context(self):
        """The context of one slot from GET /props (llama-server -c divided by -np), None for a server without it."""
        try:
            r = self.http.get(self._url("/props"))
            if r.status_code != 200:
                return None
            props = r.json()
        except Exception:  # noqa: BLE001  (an older server, or one behind a proxy: the model's context applies)
            return None
        if not isinstance(props, dict):
            return None
        dgs = props.get("default_generation_settings")
        n = (dgs.get("n_ctx") if isinstance(dgs, dict) else None) or props.get("n_ctx")
        return int(n) if n else None

    def body(self, ids, k=0):
        return {"prompt": list(ids), "n_predict": 1, "n_probs": max(self.TOP, k + 10), "temperature": 0.0,
                "cache_prompt": True, "post_sampling_probs": False, "return_tokens": False}

    @staticmethod
    def parse(resp, ids):
        """/completion response -> log-probability of each code id at the first generated position."""
        probs = resp.get("completion_probabilities") if isinstance(resp, dict) else None
        if not probs or not isinstance(probs[0], dict) or "logprob" not in probs[0] or "id" not in probs[0]:
            # (a llama-server without log-probabilities, or one of the older "probs" format: a bare KeyError before)
            raise RuntimeError("llama-server returned no log-probabilities (\"completion_probabilities\" with \"id\" and "
                               "\"logprob\" of /completion with n_probs): --mode llamacpp needs a llama-server version "
                               "that returns them; update llama.cpp, or serve the GGUF file with --mode gguf")
        first = probs[0]
        got = {int(x["id"]): float(x["logprob"]) for x in first.get("top_logprobs") or []}
        got.setdefault(int(first["id"]), float(first["logprob"]))
        return code_logprobs(got, [int(i) for i in ids], "llama.cpp")

    def _one(self, prompt, ids):
        toks = prompt if not isinstance(prompt, str) else self.tok(prompt, add_special_tokens=False).input_ids
        return self.parse(self._post("/completion", self.body(toks, len(ids))), ids)


def modelopt_fp8(model_dir):
    """True for a ModelOpt FP8 checkpoint (the -FP8 repositories): FP8 linear weights with static per-tensor weight and
    input scales (modelopt_quant)."""
    return modelopt_algo(model_dir) == "FP8"


def modelopt_quant(model_dir):
    """A ModelOpt checkpoint's algorithm and where its folder says so -> ("FP8" / "NVFP4" / ..., "config.json
    \"quantization_config\"" or "hf_quant_config.json"), or None for any other model. config.json's
    quantization_config with quant_method "modelopt" (what ModelOpt writes for transformers and vLLM, the basal -FP8
    and -NVFP4 repositories), else ModelOpt's own hf_quant_config.json ({"producer": {"name": "modelopt"},
    "quantization": {"quant_algo": ...}}), which older ModelOpt exports write alone: transformers reads neither, so
    either one marks weights that need their scales. A file that cannot be read counts as none (the model load reports
    it)."""
    def read(name):
        try:
            v = json.loads((Path(model_dir) / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return v if isinstance(v, dict) else None
    cfg = read("config.json") or {}
    q = cfg.get("quantization_config")
    if isinstance(q, dict) and q.get("quant_method") == "modelopt":
        return str(q.get("quant_algo") or "unknown"), 'config.json "quantization_config"'
    h = read("hf_quant_config.json")
    if h is not None:
        q = h.get("quantization") if isinstance(h.get("quantization"), dict) else h
        producer = (h.get("producer") or {}).get("name") if isinstance(h.get("producer"), dict) else None
        if q.get("quant_algo") and producer in (None, "modelopt"):
            return str(q["quant_algo"]), "hf_quant_config.json"
    return None


def modelopt_algo(model_dir):
    """The algorithm of a ModelOpt checkpoint ("FP8" for the -FP8 repositories, "NVFP4" for -NVFP4; modelopt_quant:
    config.json's "quantization_config", else hf_quant_config.json); None for any other model, or when neither file
    can be read (the model load then reports it)."""
    q = modelopt_quant(model_dir)
    return q[0] if q else None


# the engines that read a ModelOpt checkpoint's quantised layers, with the algorithms they read (None: every one): the
# CUDA graph engine its FP8 layers (load_modelopt_fp8; not for Qwen3.5, whose engine loads with transformers), vLLM
# and SGLang theirs; gguf, ollama and llamacpp serve a GGUF file and read only the folder's tokenizer and calibration.
# The other engines (eager, mps, mlx, strix, tpu) load the weights with transformers or their own readers, which have no
# ModelOpt loader: transformers 5.17 warns "Unknown quantization type, got modelopt ... we will skip the quantization"
# and takes the FP8 weights without their scales, so every answer is wrong (basal-omni-1.0-mini-FP8 in --mode eager,
# RTX PRO 6000, 15 Nov: a sign bf16 read as "stop" at 0.36 became "zakaz" at 0.98). They refuse it before any weights
# load
MODELOPT_READERS = {"graph": ("FP8",), "exit": ("FP8",), "vllm": None, "sglang": None, "gguf": None, "ollama": None,
                    "llamacpp": None, "edge": None}


def modelopt_message(algo, kind, mode=None, gdn=False, default=False, where='config.json "quantization_config"'):
    """Why the engine `kind` (--mode `mode`) refuses a ModelOpt checkpoint of `algo` (where: the file that declares it,
    modelopt_quant); default: the mode basal-serve picks without --mode (default_mode)."""
    fast = algo == "FP8" and not gdn
    serve = ("--mode fast (the CUDA graph engine reads its FP8 layers) or --mode vllm" if fast else "--mode vllm")
    what = (f"without --mode this machine serves it with --mode {mode or kind}, which cannot read a ModelOpt {algo} "
            "checkpoint" if default else f"--mode {mode or kind} cannot read a ModelOpt {algo} checkpoint")
    return (f"{what} ({where}{', a Qwen3.5 model' if gdn else ''}): it would load the "
            f"{algo} weights without their scales, and every answer would be wrong. Serve it with {serve} on a CUDA "
            f"GPU, or serve its bf16 model{'' if default else ' with this mode'}")


def is_u1a16_compact(model_dir) -> bool:
    """Whether model_dir is a physical W4A16 compact checkpoint (u1a16_gauge_meta.json "physical_compact": true). Metadata
    that names a compact format without that flag is refused: its packed weights would otherwise load as a 16-bit
    model with the missing tensors initialised at random."""
    try:
        meta = json.loads((Path(model_dir) / "u1a16_gauge_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict):
        return False
    if meta.get("compact_format") is not None and meta.get("physical_compact") is not True:
        raise ValueError(f"{model_dir}: u1a16_gauge_meta.json names compact_format {meta.get('compact_format')!r} but "
                         "\"physical_compact\" is not true: refusing to load its packed weights as a 16-bit model")
    return meta.get("physical_compact") is True


def modelopt_refused(model_dir, kind, mode=None, gdn=False):
    """Why the engine `kind` (--mode `mode`; gdn: a Qwen3.5 model) cannot serve the model at model_dir as a ModelOpt
    or physical W4A16 compact checkpoint, from its metadata before any weights load; None for any other model, or an
    engine that reads it."""
    if is_u1a16_compact(model_dir) and kind != "graph":
        return (f"--mode {mode or kind} cannot read a physical W4A16 compact checkpoint "
                "(u1a16_gauge_meta.json \"physical_compact\"): serve it with --mode fast or --mode fp8 on a CUDA GPU")
    q = modelopt_quant(model_dir)
    if q is None:
        return None
    algo, where = q
    reads = MODELOPT_READERS.get(kind, ())
    if reads is None or (algo in reads and not gdn):
        return None
    return modelopt_message(algo, kind, mode, gdn, where=where)


def _fp8_cast_ops(x, scale):
    return (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


_FP8_CAST = []
# FP8 GEMMs use cuBLAS's fast (reduced-precision) accumulation, whose rounding depends on the kernel cuBLAS picks for
# the shape (batch) and on deterministic algorithms: a 4.5B FP8 checkpoint on a dev set scored 0.6915 with
# --deterministic, 0.6969 batched, 0.6978 one request at a time. --deterministic turns it off (set_fp8_fast_accum):
# full accumulation gives 0.6958 with and without batching and the same decisions in both
FP8_FAST_ACCUM = [True]


def set_fp8_fast_accum(on):
    FP8_FAST_ACCUM[0] = bool(on)


def fp8_cast(x, scale):
    """x / scale as saturated FP8 e4m3. On CUDA one fused kernel (compiled once, any shape), also where the model runs
    uncompiled (pass 2): there the three separate ops of every linear layer were most of the work."""
    if not x.is_cuda:
        return _fp8_cast_ops(x, scale)
    if not _FP8_CAST:
        _FP8_CAST.append(compile_untimed(_fp8_cast_ops, dynamic=True))
    return _FP8_CAST[0](x, scale)


class FP8Linear(torch.nn.Module):
    """A linear layer of a ModelOpt FP8 checkpoint: the FP8 weight and its per-tensor scale, the input cast to FP8
    with the checkpoint's static per-tensor input scale, and one FP8 GEMM (torch._scaled_mm, bias fused, bf16 out);
    the same arithmetic as vLLM's kernels for these checkpoints. Off CUDA the product is emulated in fp32."""

    def __init__(self, weight, weight_scale, input_scale, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale.float().reshape(()))
        self.register_buffer("input_scale", input_scale.float().reshape(()))
        self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)

    def forward(self, x):
        shape, dt = x.shape, x.dtype
        x = x.reshape(-1, self.in_features)
        if x.shape[0] == 0:
            return x.new_empty((*shape[:-1], self.out_features))
        q = fp8_cast(x, self.input_scale)
        if x.is_cuda:
            m = q.shape[0]
            if m % 16:  # FP8 GEMM operands: rows padded to a multiple of 16
                q = torch.nn.functional.pad(q.view(torch.uint8), (0, 0, 0, -m % 16)).view(torch.float8_e4m3fn)
            fuse_bias = self.bias is not None and dt != torch.float32
            y = torch._scaled_mm(q, self.weight.t(), scale_a=self.input_scale, scale_b=self.weight_scale,
                                 bias=self.bias.to(dt) if fuse_bias else None, out_dtype=dt,
                                 use_fast_accum=FP8_FAST_ACCUM[0])
            y = y[:m]
            if self.bias is not None and not fuse_bias:
                y = y + self.bias.to(torch.float32)
        else:
            y = (q.float() * self.input_scale) @ (self.weight.float() * self.weight_scale).t()
            y = (y if self.bias is None else y + self.bias.float()).to(dt)
        return y.reshape(*shape[:-1], self.out_features)


def _input_scales_differ(mods):
    """Whether FP8 projections were calibrated with different static input scales: one GEMM reads its input at one
    scale, so the projection of the smaller one would read it more coarsely (merge_projections keeps them apart)."""
    return isinstance(mods[0], FP8Linear) and not all(torch.equal(m.input_scale, mods[0].input_scale) for m in mods)


def merged_linear(mods):
    """One linear for several that read the same input (q / k / v, gate / up): bf16 weights and biases concatenated,
    the same products in one GEMM. FP8: the merged weight re-quantised with one per-tensor scale (its amax / 448) and
    the projections' common input scale; projections with different input scales are refused (ValueError)."""
    bias = None if mods[0].bias is None else torch.cat([m.bias.detach() for m in mods])
    if _input_scales_differ(mods):
        raise ValueError("FP8 projections with different input scales cannot share one GEMM: keep them unmerged "
                         "(--merge off)")
    if isinstance(mods[0], FP8Linear):
        w = torch.cat([m.weight.float() * m.weight_scale for m in mods])
        s = (w.abs().amax() / 448.0).clamp_min(1e-12)
        q = (w / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return FP8Linear(q, s, torch.stack([m.input_scale for m in mods]).max(), bias)
    w = torch.cat([m.weight.detach() for m in mods])
    lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=bias is not None, device="meta", dtype=w.dtype)
    lin.weight = torch.nn.Parameter(w, requires_grad=False)
    if bias is not None:
        lin.bias = torch.nn.Parameter(bias, requires_grad=False)
    return lin


def _merged_attention(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None,
                      **kwargs):
    """transformers' LlamaAttention.forward with one q / k / v projection."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, eager_attention_forward
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q, k, v = self.qkv_proj(hidden_states).split(self.qkv_sizes, -1)
    query_states, key_states = q.view(hidden_shape).transpose(1, 2), k.view(hidden_shape).transpose(1, 2)
    value_states = v.view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
    attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    attn_output, attn_weights = attention(self, query_states, key_states, value_states, attention_mask,
                                          dropout=0.0 if not self.training else self.attention_dropout,
                                          scaling=self.scaling, **kwargs)
    return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), attn_weights


def _merged_mlp(self, x):
    """transformers' LlamaMLP.forward with one gate / up projection."""
    gate, up = self.gate_up_proj(x).chunk(2, -1)
    return self.down_proj(self.act_fn(gate) * up)


def merge_projections(model):
    """Merge every Llama layer's q / k / v and gate / up projections into one linear each (merged_linear): five GEMMs per
    layer instead of seven. Layers of another architecture, whose projections differ in kind (FP8 and bf16) or in
    having a bias, or whose FP8 projections have different input scales, keep theirs. -> the number of merged layers."""
    import types
    n = 0
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        if type(a).__name__ != "LlamaAttention" or type(m).__name__ != "LlamaMLP":
            continue
        qkv, gu = [a.q_proj, a.k_proj, a.v_proj], [m.gate_proj, m.up_proj]
        if len({type(x) for x in qkv + gu}) != 1 or len({x.bias is None for x in qkv}) != 1 \
                or len({x.bias is None for x in gu}) != 1 or _input_scales_differ(qkv) or _input_scales_differ(gu):
            continue
        a.qkv_sizes = [x.out_features for x in qkv]
        a.qkv_proj = merged_linear(qkv)
        del a.q_proj, a.k_proj, a.v_proj
        a.forward = types.MethodType(_merged_attention, a)
        m.gate_up_proj = merged_linear(gu)
        del m.gate_proj, m.up_proj
        m.forward = types.MethodType(_merged_mlp, m)
        n += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


def _as_transformers_names(model, sd):
    """A checkpoint's tensors under the names the model has, as transformers' from_pretrained renames them on load: the
    plain renamings of its conversion mapping for the model (transformers.conversion_mapping). A ModelOpt checkpoint
    keeps the names of the release it was made from: basal-omni-1.0-max-FP8 (Gemma 4 Unified) holds its image embedder
    as model.vision_embedder.* and its projection as model.embed_vision.embedding_projection, which transformers 5.17
    reads as model.embed_vision.* and model.embed_vision.multimodal_embedder.embedding_projection; this loader missed
    them and the checkpoint did not start in the CUDA graph engine. Only a name the model does not have is renamed, and
    only to one it has, so a checkpoint whose names match (the other -FP8 repositories) loads as before; conversions
    other than renaming (merges of tensors) are not applied, and what they would need stays missing."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming
    except ImportError:  # (a transformers without conversion mappings: the names as stored)
        return sd
    renames = [t for t in get_model_conversion_mapping(model) if type(t) is WeightRenaming]
    have = set(model.state_dict())
    out = {}
    for k, v in sd.items():
        if renames and k not in have:
            r = k
            for t in renames:
                r, _ = t.rename_source_key(r)
            k = r if r in have else k
        out[k] = v
    return out


MODELOPT_ELSE = "Serve it with --mode vllm (which reads every ModelOpt layout), or serve its bf16 model"


def load_modelopt_fp8(model_dir, device="cuda", dtype=torch.bfloat16):
    """A ModelOpt FP8 checkpoint as a transformers model whose decoder linears are FP8Linear (embeddings, norms and
    the LM head stay in bf16, as in the checkpoint). The model is built with its parameters on the meta device (its
    buffers, such as the rotary frequencies, on `device` as before) and takes the checkpoint's tensors as its
    parameters: built with its bf16 weights on `device`, it did not fit next to the checkpoint (basal-omni-1.0-ultra-FP8:
    ~95 GB on an 80 GB H100)."""
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig
    try:
        from transformers.initialization import no_init_weights  # transformers 5
    except ImportError:
        from transformers.modeling_utils import no_init_weights
    cfg = AutoConfig.from_pretrained(model_dir)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    with torch.device(device), init_empty_weights(include_buffers=False), no_init_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    sd = {}
    # Follow Transformers' local loader precedence: canonical model.safetensors wins first (failing closed on a broken
    # symlink); otherwise read strictly each mapped tensor from its designated shard in model.safetensors.index.json;
    # without either, load unindexed shards while rejecting duplicate tensor keys across files.
    root = Path(model_dir)
    shards, shard_keys = _safetensors_shards(root)
    if not shards and shard_keys is None:
        shards = sorted(root.glob("*.safetensors"))
    index_path = root / "model.safetensors.index.json"
    for f in shards:
        loaded = load_file(str(f), device=str(device))
        if shard_keys is not None:
            wanted = shard_keys[f]
            missing_shard = [k for k in sorted(wanted) if k not in loaded]
            if missing_shard:
                raise ValueError(
                    f"{index_path}: shard {f.relative_to(root).as_posix()!r} is missing indexed tensor(s) "
                    f"{missing_shard[:5]}"
                )
            for k in wanted:
                sd[k] = loaded[k]
        else:
            dups = [k for k in sorted(loaded) if k in sd]
            if dups:
                raise ValueError(
                    f"{root}: duplicate tensor key(s) {dups[:5]} across unindexed safetensors shards "
                    f"(including {f.name!r})"
                )
            sd.update(loaded)
    sd = _as_transformers_names(model, sd)
    fp8 = set()
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and f"{name}.weight_scale" in sd:
            if f"{name}.input_scale" not in sd:  # (a KeyError before: an export with dynamic activation scales)
                raise ValueError(f"{model_dir}: {name} has FP8 weights without a static input_scale; basal reads "
                                 f"ModelOpt FP8 with per-tensor weight and input scales only. {MODELOPT_ELSE}")
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child,
                    FP8Linear(sd.pop(f"{name}.weight"), sd.pop(f"{name}.weight_scale"), sd.pop(f"{name}.input_scale"),
                              sd.pop(f"{name}.bias", None)))
            fp8.add(name)
    if not fp8:
        raise ValueError(f"{model_dir}: no FP8 linear layers (weight_scale / input_scale) in the checkpoint")
    # the checkpoint's tensors become the parameters (assign), in the dtype the model gives them (as a copy into
    # them would)
    ref = model.state_dict()
    sd = {k: v.to(ref[k].dtype) if k in ref and v.is_floating_point() and v.dtype != ref[k].dtype else v
          for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    del ref, sd
    missing = [k for k in missing if k.rsplit(".", 1)[0] not in fp8]
    if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" in missing:
        model.tie_weights()  # the output head is the embedding (Gemma 4): not in the checkpoint
        missing.remove("lm_head.weight")
    if missing or unexpected:
        raise ValueError(f"{model_dir}: checkpoint does not match the model (missing {missing[:5]}, unexpected "
                         f"{unexpected[:5]}): basal reads a ModelOpt FP8 export's decoder linears and the model's own "
                         f"tensors only (not FP8 key / value cache scales or other additions). {MODELOPT_ELSE}")
    return model.eval()


def load_u1a16_compact(model_dir, device="cuda", dtype=torch.bfloat16):
    """Load a pre-packed physical Had.16.3 + A_16 W4A16 (+ optional RowFP8 / BF16 boundary) VarLoop checkpoint
    directly onto `device` using meta-device skeleton initialization (zero transient 57 GiB BF16 allocation!)."""
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        from transformers.modeling_utils import no_init_weights
    from . import u1_a16_compact as u1a, varloop_kernels as vk

    root = Path(model_dir)
    meta = json.loads((root / "u1a16_gauge_meta.json").read_text(encoding="utf-8"))
    cfg = AutoConfig.from_pretrained(model_dir)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    with torch.device(device), init_empty_weights(include_buffers=False), no_init_weights():
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    if hasattr(model, "model"):
        for tower_nm in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if getattr(model.model, tower_nm, None) is not None:
                setattr(model.model, tower_nm, None)

    sd = {}
    shards, shard_keys = _safetensors_shards(root)
    if not shards and shard_keys is None:
        shards = [
            f for f in sorted(root.glob("*.safetensors"))
            if f.name not in ("varloop_gates.safetensors", "pass2_lora.safetensors", "v6_controller.safetensors",
                              "v7_controller.safetensors", "core_gate_head.safetensors")
            and not f.name.startswith("u1_a16_cache_")
        ]
    index_path = root / "model.safetensors.index.json"
    for f in shards:
        loaded = load_file(str(f), device=str(device))
        if shard_keys is not None:
            wanted = shard_keys[f]
            missing_shard = [k for k in sorted(wanted) if k not in loaded]
            if missing_shard:
                raise ValueError(
                    f"{index_path}: shard {f.relative_to(root).as_posix()!r} is missing indexed tensor(s) "
                    f"{missing_shard[:5]}"
                )
            for k in wanted:
                sd[k] = loaded[k]
        else:
            dups = [k for k in sorted(loaded) if k in sd]
            if dups:
                raise ValueError(
                    f"{root}: duplicate tensor key(s) {dups[:5]} across unindexed safetensors shards "
                    f"(including {f.name!r})"
                )
            sd.update(loaded)

    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming
        renames = [t for t in get_model_conversion_mapping(model) if type(t) is WeightRenaming]
    except ImportError:
        renames = []
    if renames:
        have = set(model.state_dict())
        remapped = {}
        for k, v in sd.items():
            matched_sfx = None
            for sfx in (".qweight", ".scales", ".row_scale"):
                if k.endswith(sfx):
                    matched_sfx = sfx
                    break
            probe_k = (k[: -len(matched_sfx)] + ".weight") if matched_sfx else k
            if probe_k not in have:
                r = probe_k
                for t in renames:
                    r, _ = t.rename_source_key(r)
                if r in have:
                    k = (r[: -len(".weight")] + matched_sfx) if matched_sfx else r
            remapped[k] = v
        sd = remapped

    r_mat = u1a.get_had16_3_matrix(device, torch.bfloat16)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    default_emb_scale = float(meta.get("embed_scale", math.sqrt(float(tc.hidden_size))))
    replaced = set()
    packed_emb_mod = None

    expert_format = meta.get("expert_format")
    if expert_format is not None and (expert_format != "had16_int4_g32_v1"
                                      or not getattr(tc, "enable_moe_block", False)):
        raise ValueError(f"{model_dir}: unsupported packed expert format {expert_format!r}"
                         + ("" if expert_format == "had16_int4_g32_v1" else " (this engine reads had16_int4_g32_v1)")
                         + ("" if getattr(tc, "enable_moe_block", False) else " for a model without MoE layers"))
    for name, mod in list(model.named_modules()):
        if expert_format and name.endswith(".experts"):
            from .compact_experts import PackedExperts
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, PackedExperts.from_checkpoint(mod, name, sd, r_mat))
            replaced.add(name)
            continue
        if isinstance(mod, torch.nn.Linear) and f"{name}.qweight" in sd:
            parent, child = name.rsplit(".", 1)
            qw = sd.pop(f"{name}.qweight")
            sc = sd.pop(f"{name}.scales")
            b = sd.pop(f"{name}.bias", None)
            setattr(model.get_submodule(parent), child, u1a.PackedU1A16Linear(qw, sc, r_mat, b, _keep_views=True))
            replaced.add(name)
        elif isinstance(mod, torch.nn.Linear) and f"{name}.row_scale" in sd:
            parent, child = name.rsplit(".", 1)
            wq = sd.pop(f"{name}.weight")
            ws = sd.pop(f"{name}.row_scale")
            b = sd.pop(f"{name}.bias", None)
            setattr(model.get_submodule(parent), child, vk.RowFP8Linear(wq, ws, b))
            replaced.add(name)
        elif name.endswith("embed_tokens") and f"{name}.qweight" in sd:
            parent, child = name.rsplit(".", 1)
            qw = sd.pop(f"{name}.qweight")
            sc = sd.pop(f"{name}.scales")
            raw_es = getattr(mod, "scalar_embed_scale", getattr(mod, "embed_scale", None))
            if isinstance(raw_es, torch.Tensor):
                emb_scale = default_emb_scale if raw_es.is_meta else float(raw_es.item())
            elif isinstance(raw_es, (int, float)):
                emb_scale = float(raw_es)
            else:
                emb_scale = default_emb_scale
            packed_emb_mod = u1a.PackedU1A16Embedding(qw, sc, r_mat, embed_scale=emb_scale, out_dtype=dtype)
            setattr(model.get_submodule(parent), child, packed_emb_mod)
            replaced.add(name)

    if not replaced:
        raise ValueError(f"{model_dir}: physical_compact checkpoint contains no packed W4A16 or RowFP8 modules")

    if packed_emb_mod is not None and getattr(tc, "tie_word_embeddings", True) and "lm_head.weight" not in sd:
        model.lm_head = u1a.PackedU1A16Head(packed_emb_mod)
        replaced.add("lm_head")

    ref = model.state_dict()
    sd = {k: v.to(ref[k].dtype) if k in ref and v.is_floating_point() and v.dtype != ref[k].dtype else v
          for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    del ref, sd
    missing = [k for k in missing if k.rsplit(".", 1)[0] not in replaced]
    if getattr(tc, "tie_word_embeddings", False) and "lm_head.weight" in missing:
        model.tie_weights()
        missing.remove("lm_head.weight")
    if missing or unexpected:
        raise ValueError(f"{model_dir}: physical_compact checkpoint mismatch (missing {missing[:5]}, unexpected {unexpected[:5]})")
    return model.eval()


def quantize(model, quant):
    """On-the-fly torchao quantisation of the decoder layers (the LM head stays in bf16).
    fp8   -- dynamic FP8 activations + FP8 weights, per-row scales (Ada, Hopper, Blackwell)
    nvfp4 -- NVFP4 activations + weights (Blackwell); for best FP4 speed prefer the ModelOpt NVFP4 checkpoint + vLLM"""
    from torchao.quantization import quantize_
    if quant == "fp8":
        import inspect
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow
        # set_inductor_config=False: by default the transform calls torchao's recommended_inductor_config_setter,
        # which turns on Inductor's coordinate-descent tuning (and its check of all directions) for the whole process:
        # every kernel timed at its first launch, other picks and other answers per cold start (compile_llama). Its other
        # settings are torch 2.11's defaults already (FX graph cache, unique kernel names) or int8 only
        kw = dict(granularity=PerRow(), set_inductor_config=False)
        if "mm_config" in inspect.signature(Float8DynamicActivationFloat8WeightConfig).parameters:
            mm_cls = None
            for mod_name in ("torchao.quantization", "torchao.dtypes", "torchao.float8.config"):
                try:
                    mm_cls = getattr(__import__(mod_name, fromlist=["Float8MMConfig"]), "Float8MMConfig", None)
                    if mm_cls is not None:
                        break
                except ImportError:
                    continue
            if mm_cls is not None:
                kw["mm_config"] = mm_cls(use_fast_accum=FP8_FAST_ACCUM[0])
        cfg = Float8DynamicActivationFloat8WeightConfig(**kw)
    elif quant == "nvfp4":
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
        cfg = NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False)
    else:
        raise ValueError(f"unknown quantisation {quant!r} (fp8 | nvfp4)")
    quantize_(model.model, cfg)
    import torchao
    TORCHAO_VERSION[:] = [str(getattr(torchao, "__version__", "unknown"))]
