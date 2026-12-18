# basal 3.0.7

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-basal--cortex--1.0%20models-yellow)](https://huggingface.co/collections/Remek/basal-cortex-10-6b1d31d472765c22db532865)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-basal--3.0%20models-yellow)](https://huggingface.co/collections/Remek/basal-30-6b043088e52f449b99649734)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-basal--omni--2.0%20models-yellow)](https://huggingface.co/collections/Remek/basal-omni-20-6b04308b8a39b1d979c2cee0)
[![Website](https://img.shields.io/badge/web-basal.si5.pl-0a7d5a)](https://basal.si5.pl/)
[![basal-cortex](https://img.shields.io/badge/web-basal--cortex.si5.pl-0a7d5a)](https://basal-cortex.si5.pl/)
[![basal-1.0 technical report](https://img.shields.io/badge/basal--1.0%20technical%20report-PDF-b31b1b.svg)](https://github.com/rkinas/basal/blob/main/docs/basal-1.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23022986.svg)](https://doi.org/10.5281/zenodo.23022986)

Inference engine and models for **basal-cortex-1.0**, **basal-3.0**, and **basal-omni-2.0**: fast, calibrated
*typed-decision* models for Polish and English. The 9-model basal-cortex-1.0 family — 16-bit (`max` 12B, `expert`
26B-A4B MoE, `ultra` 31B), mixed-precision Edge editions (`edge` 12B, `expert-edge` 26B-A4B MoE, `ultra-edge`
31B) and the 4-bit compact editions (`ultra-compact` 31B, and from 3.0.6 `max-compact` 12B and `expert-compact`
26B-A4B MoE) — is our main architecture for 12B+ models ([3.0.5 release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_5.md#launch-models), [3.0.6](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_6.md)).
The basal-omni-2.0 models are nano (Gemma 4 E2B), mini (Gemma 4 E4B) and max (Gemma 4 12B); the basal-omni-1.0 models
also take **images and audio** in a request (experimental). The basal-3.0 text models, built on Bielik v3.0, are
basal-3.0-mini (4.5B) and basal-3.0-max (11B) ([3.0.3 release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_3.md#launch-models)).

**What it is.** basal is inspired by *System 1* (fast, intuitive) decision models such as Jev: instead of a chatbot
that writes an answer, the model reads a **state** (a message, a document, a case file, retrieved passages, an agent
trace, a web page as JSON) and answers a **typed question** about it by returning a **probability for each allowed
answer**, in one forward pass, without generating text. The answer can never fall outside the options you gave, and
the probability says how sure the model is.

**What it is for: a dynamic classifier.** You describe the classes *in the request*, in plain language, per call,
instead of training a classifier for them: routing tickets and documents (up to 255 options), rule and policy
checks, questions about long documents, RAG decisions, scoring on ordered scales, the next step of an agent, judging
answers, and triage with a confidence threshold that sends uncertain cases to a person.

> The name comes from the *basal ganglia*, the part of the brain that selects one action among competing options.

## Quick start

Install the server and start a model, one of three ways. Each starts
[basal-3.0-mini](https://huggingface.co/Remek/basal-3.0-mini) on port 8000.

The server's package is `basal-engine`: `pip install basal` installs an unrelated project of that name.

**NVIDIA GPU** (Linux, a driver for CUDA 12.8 or newer, Python 3.10 to 3.13 in a fresh virtual environment):

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install "basal-engine[fp8]"
basal-serve --model Remek/basal-3.0-mini --mode fast --llama-graph on --template-prefix off
```

**Docker** (NVIDIA GPU and the NVIDIA Container Toolkit; the image holds the install above):

```bash
docker run --gpus all -p 8000:8000 -v basal-cache:/home/basal/.cache ghcr.io/rkinas/basal-serve:3.0.7 \
    --model Remek/basal-3.0-mini --mode fast --llama-graph on --template-prefix off
```

**Apple Silicon** (macOS, a native arm64 Python 3.11 to 3.13 in a fresh virtual environment; the `mlx` extra installs
nothing on Python 3.10):

```bash
pip install "basal-engine[mlx]"
basal-serve --model Remek/basal-3.0-mini-MLX-8bit --mode mlx --mlx-forward metal
```

The first start downloads the model (9.5 GB; the MLX port 5.2 GB). `--mode fast` then compiles it, which takes
several minutes. The server prints `basal: model ... ready` when it serves. It listens on 127.0.0.1, this machine
only: to serve other machines, pass `--host 0.0.0.0` with `--api-keys`
([API access](https://github.com/rkinas/basal/blob/main/docs/SERVING.md#api-access)); the Docker image listens on
every interface. Coming from basal 2.x? Run
`pip uninstall basal` first ([why](https://github.com/rkinas/basal/blob/main/docs/UPGRADING.md#install-two-packages)).

Ask questions with curl. Several questions about one state go into one request and share the state; each answer has a
probability for every option, the chosen key and the confidence ([response](https://github.com/rkinas/basal/blob/main/docs/API.md#response)):

```bash
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Klient: od wczoraj nie mogę zalogować się do bankowości internetowej, system pokazuje błąd hasła.",
  "questions": {
    "dept":   {"type": "choice", "instructions": "Do którego działu skierować zgłoszenie?",
               "criteria": {"cards": "Reklamacje kart", "online": "Wsparcie bankowości elektronicznej", "loans": "Kredyty"}},
    "urgent": {"type": "noul", "instructions": "Czy klient nie może korzystać z usługi?"}}}'
```

The answers look like this (example numbers):

```jsonc
"answers": {
  "dept":   {"type": "choice", "choice": "online", "probabilities": {"cards": 0.03, "online": 0.95, "loans": 0.02},
             "confidence": 0.95},
  "urgent": {"type": "noul", "noul": 0.91, "probabilities": {"true": 0.91, "false": 0.09}, "confidence": 0.91}}
```

`probabilities` lists every option, so the runner-up and its margin are in every answer; `confidence` is
`probabilities[choice]`, the probability of the chosen option.

- **Only the client:** `pip install basal-sdk` (Python, no torch) or `npm install basal-client` (TypeScript).
- **Another model:** pick one from [Models](#models) and start it with its card's flags: basal-3.0-max with
  `--mode fast --llama-graph on`, the basal-omni-2.0 models with `--mode fast`.
- **More:** uv, the notes on torch and CUDA, and other engines (vLLM, Ollama, llama.cpp, LM Studio):
  [Install and run](#install-and-run).

## Contents

- [Quick start](#quick-start) · [What is new in basal 3.0.7](#what-is-new-in-basal-307) · [Upgrading from 2.x](https://github.com/rkinas/basal/blob/main/docs/UPGRADING.md) · [Models](#models) · [Results](#results) · [Install and run](#install-and-run) · [API](#api)
- [Images and audio: basal-omni](#images-and-audio-basal-omni-experimental) · [MCP for agents](#mcp-basal-as-a-tool-for-agents) · [Documentation](#documentation)
- [Limitations](#limitations) · [Previous releases](#previous-releases) · [Citation](#citation) · [Contributors](#contributors) · [License](#license)

## What is new in basal 3.0.7

Released as 3.0.7 on 18 December 2026. **basal-omni-2.0 nano and mini on CPUs and 6–8 GB GPUs.** `--mode edge` serves new
edge GGUF files of the two models from a native ggml runtime (`pip install "basal-engine[edge]"`: Linux x86_64 and
aarch64, macOS 14 or later on Apple Silicon, Windows x64; `basal-edge-cuda` adds CUDA on Linux x86_64). Unlike the
experimental one-way ports, the edge files read two-way like the bf16 models, and each one passes the release gate
against the fp32 model: every high-margin answer kept, at most twice the bf16 model's probability error, and no
significant change in accuracy. nano is the model for laptops and CPUs (`basal-omni-2.0-nano-edge-Q8.gguf`, about
3 GB of memory), mini for Intel AMX servers and GPUs (`basal-omni-2.0-mini-edge-Q5.gguf` on 6 GB cards, `-Q8` on
8 GB). Every other model is served as in 3.0.6. The
[basal 3.0.7 release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_7.md) and the [edge guide](https://github.com/rkinas/basal/blob/main/docs/EDGE.md).

## What is new in basal 3.0.6

Released as 3.0.6 on 14 December 2026. Two compact basal-cortex 1.0 models: **`basal-cortex-1.0-max-compact`** (12B, a `7.49 GiB` checkpoint, 90.69% mean
exact match on three development sets vs. 93.11% for Max) and **`basal-cortex-1.0-expert-compact`** (26B-A4B MoE with
all 128 experts in 4 bits, a `13.70 GiB` checkpoint, 93.48% vs. 95.21% for Expert, and 2.17× the throughput of Expert
on a mixed workload). Expert Compact needs basal-engine 3.0.6 or later; every other model is served as in 3.0.5. The
[basal 3.0.6 release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_6.md).

## What is new in basal 3.0.5

<a id="what-is-new-in-basal-30"></a>

Released as 3.0.5 on 12 December 2026: the [basal 3.0.5 release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_5.md). All changes: [WHATS_NEW](https://github.com/rkinas/basal/blob/main/docs/WHATS_NEW.md).

- **basal-cortex 1.0, looped models (VarLoop)**: checkpoints with a `varloop.json` run their middle layers more than
  once per read, with learned gates between the passes (`--mode fast`, `fp8`, `int8` and `eager`; the compact checkpoint:
  `fast` or `fp8`). `basal-cortex` is
  now basal's main architecture for 12B+ models, launching as a 7-model text-only `v1.0` lineup — 16-bit
  (**`basal-cortex-1.0-max`** 12B Dense, **`basal-cortex-1.0-expert`** 26B-A4B MoE, **`basal-cortex-1.0-ultra`** 31B
  Dense) and mixed-precision Edge editions (**`basal-cortex-1.0-edge`** at `13.27 GiB` ready VRAM,
  **`basal-cortex-1.0-expert-edge`** at `24.4 dec/s` / `35.13 GiB`, and **`basal-cortex-1.0-ultra-edge`** at `88.13%`
  Enterprise / `31.17 GiB`) and the pre-packed 4.5-bit **`basal-cortex-1.0-ultra-compact`** (31B, `20.56 GiB` ready
  VRAM) — with confidence early exit after the first pass, adaptive middle-layer looping, optional
  Contrastive Loop Decoding (`--varloop-contrast-omega`), grouped-MoE kernels, and pre-packed mixed-precision Edge
  quantization (`--mode fp8`). All seven models configure automatically from their own files with zero environment
  variables, exclusively on **`basal-engine >= 3.0.5`** on NVIDIA GPUs. Other models are served as before, apart from
  the fixes the 3.0.5 release notes list.
- **Chat beside the decisions** (`--chat sidecar`, experimental): `POST /v1/chat/completions` on the same port,
  answered by a vLLM server on the chat model you name, which basal-serve starts and stops.
- **Removed**: the experimental task types `classify`, `verify`, `compress` and `extract` and their SDK helpers. A
  request that uses one is refused (HTTP 422) with the question types to use instead.
- **Fixes**: basal-omni on Apple Silicon, the state cache with `--llama-graph on`, and the fixes of the pre-release
  review ([release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_5.md#fixes)).

### What came with basal 3.0.3

Released on 2 December 2026: the [basal 3.0.3 release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_3.md).

- **Two packages**: `basal-engine`, the server (**uninstall 2.x's `basal` first**: [why](https://github.com/rkinas/basal/blob/main/docs/UPGRADING.md#install-two-packages)),
  and `basal-sdk`, the Python client alone (httpx only, `import basal_sdk`; `basal.client` keeps working with the
  engine). From 3.0.3 both are published to PyPI, the TypeScript client `basal-client` to npm, and a `basal-serve`
  container image to ghcr.io.
- **New kinds of models**: dual models read a one-question request two-way and a request of several questions over a
  state prefix read both ways once (`--dual-reading`); prefix-bidirectional models are served as they were trained.
- **Requests and answers**: `GET /v1/capabilities` says what a server takes; `"errors": "per_question"` answers the
  other questions when one is invalid; `"trace": true` says why each question got its answer; images and audio go as
  `multipart/form-data` files; and `--chat-classify on` answers an LLM gateway's "pick 1..n" chat prompt with one
  calibrated decision.
- **Serving**: a response cache (`--response-cache-mb`); the state cache on disk, also after a restart
  (`--state-cache-dir`); a stalled engine call fails its requests and `/health` says so (`--stall-s auto`, and
  `--stall-exit on` for a supervisor); concurrent long requests at 1.7x (H100) to 3.6x (RTX PRO 6000) the throughput
  at 8 clients (`--long-lane auto`; `eager` keeps 2.8's rule); a shorter start of the CUDA graph engine; `--mode fp8`
  answers the same at every start; and the rare HTTP 500 with `--mode fast` and the state cache is fixed.
- **Bielik / Llama pure-Triton engine (opt-in `--llama-graph on`)**: a dedicated pure-Triton CUDA graph forward
  (`basal/llama_graph.py`) with Single-Pass Flat SOAM, native NHD layout, fused RMSNorm/RoPE/SwiGLU, complete last-layer
  readout slicing, lossless per-column merged ModelOpt FP8, and 128×128 Block-FP8 / Block-INT8 (`--fp8-scaling block`,
  `--mode int8`, `--quant-load cpu`) for Bielik / Llama models. The default, `--llama-graph off`,
  answers as before; `--llama-graph on` uses its own engine label (`llamagraph`, `llamagraph.fp8`, `llamagraph.int8`)
  and `CALIBRATION.llamagraph*.json` (falling back to temperatures-only with `"calibration": "unvalidated"` until fitted).
  On an H100, against `--llama-graph off` on the same Bielik weights: **top-1 agreement of 1.000** in bf16 on the
  bundled decisions, a **5× to 17× faster cold start** and **2.1× to 3.1× the throughput**.
- **Apple Silicon MLX pure-Metal kernels & two-way reading (opt-in `--mlx-forward metal`)**: pure-Metal
  kernels (`basal/mlx_kernels.py`, `basal/mlx_attn_kernels.py`, `basal/mlx_metal.py`) via `mx.fast.metal_kernel`
  adding unconditional merged QKV/GateUp projections, bias-fused `add_rmsnorm` / `swiglu` / `qkv_rope`, zero-copy
  shared-prefix KV attention, Split-KV FP32 readout attention, and full **two-way reading (`basal.json` `"two_way"`)**
  for Bielik/Llama models on Apple Silicon (`CALIBRATION.mlx.metal.json`; default `mlx-lm` and `basal` stay untouched).
  Measured on a 48 GB Apple M4 Pro: **14% to 33% higher batched throughput** and state-cache hits up to **1.68×
  faster**.
- **basal-router**: bounded (`--max-requests`), checks API keys itself (`--api-keys`, `--max-requests-per-key`), and
  sends a growing state to the replica that has its beginning cached (`--prefix-affinity`, `--state-holders`).
- **Clients** (Python and TypeScript): a timeout per call, retries with jittered backoff, `fail_open`; the
  TypeScript client runs in Cloudflare Workers and browsers.
- **Calibration from production**: the decision log as calibration input, with an audit sample of requests for review
  (`--log-requests`, `--review-sample`) and `basal-feedback`; `basal-calibrate` refits about 14x faster;
  `basal-fold-temperature` puts a calibrated temperature into a checkpoint for other engines.
- **Retrieval**: `basal-navigate` reads PDF documents and fits a calibrated cut-off for how many pages to open
  (`basal-navigate calibrate`); MCP tools `navigate` and `read_page` search a tree through the server.
- Thank you to Miłosz Kucharski for his pull requests, to Paweł Kiszczak, whose pull request the state cache's disk
  tier is based on, and to Dariusz Koryto, whose design the decision log's audit sample follows.

2.x releases (2.5 to 2.8.0): [WHATS_NEW](https://github.com/rkinas/basal/blob/main/docs/WHATS_NEW.md#what-is-new-in-basal-280).

## Models

**basal-3.0** (text; built on Bielik v3.0; read two-way up to 4,096 prompt tokens, longer prompts causally; served with
`--llama-graph on`):

| model | params | use | Hugging Face |
|---|---|---|---|
| **basal-3.0-mini** | 4.5B (Bielik-4.5B-v3.0-Instruct) | text decisions (Werdykt 2.0 0.771); `--mode fast --llama-graph on --template-prefix off` | [`Remek/basal-3.0-mini`](https://huggingface.co/Remek/basal-3.0-mini) · [`-FP8`](https://huggingface.co/Remek/basal-3.0-mini-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-3.0-mini-GGUF) · [`-one-way-GGUF`](https://huggingface.co/Remek/basal-3.0-mini-one-way-GGUF) · [`-MLX-8bit`](https://huggingface.co/Remek/basal-3.0-mini-MLX-8bit) |
| **basal-3.0-max** | 11B (Bielik-PL-11B-v3.0-Instruct) | text decisions (Werdykt 2.0 0.816); `--mode fast --llama-graph on` | [`Remek/basal-3.0-max`](https://huggingface.co/Remek/basal-3.0-max) · [`-FP8`](https://huggingface.co/Remek/basal-3.0-max-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-3.0-max-GGUF) · [`-one-way-GGUF`](https://huggingface.co/Remek/basal-3.0-max-one-way-GGUF) · [`-MLX-8bit`](https://huggingface.co/Remek/basal-3.0-max-MLX-8bit) |

**basal-omni-2.0** (text; built on Google Gemma 4; read two-way up to 4,096 prompt tokens; Gemma 4's image and audio
encoders are included, but these models were trained and evaluated on text only):

| model | params | use | Hugging Face |
|---|---|---|---|
| **basal-omni-2.0-nano** | 2B (Gemma 4 E2B) | text decisions (Werdykt 2.0 0.756); about 14 GiB of GPU memory (`--mode fast`, H100) | [`Remek/basal-omni-2.0-nano`](https://huggingface.co/Remek/basal-omni-2.0-nano) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF) · [`-MLX`](https://huggingface.co/Remek/basal-omni-2.0-nano-MLX) (both experimental, one-way; from 3.0.7 `-GGUF` also holds the two-way edge files for `--mode edge`) |
| **basal-omni-2.0-mini** | 4B (Gemma 4 E4B) | text decisions (Werdykt 2.0 0.822); about 20 GiB of GPU memory (`--mode fast`, H100) | [`Remek/basal-omni-2.0-mini`](https://huggingface.co/Remek/basal-omni-2.0-mini) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-2.0-mini-GGUF) · [`-MLX`](https://huggingface.co/Remek/basal-omni-2.0-mini-MLX) (both experimental, one-way; from 3.0.7 `-GGUF` also holds the two-way edge files for `--mode edge`) |
| **basal-omni-2.0-max** | 12B (Gemma 4 12B) | text decisions (Werdykt 2.0 0.843); about 32 GiB of GPU memory (`--mode fast`, H100); bf16 only | [`Remek/basal-omni-2.0-max`](https://huggingface.co/Remek/basal-omni-2.0-max) |

Each repository ships its prompt format (`basal.json`) and calibration files, and every port is checked against its
bf16 model ([files in detail](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#what-the-model-repositories-contain)): `-FP8` for the basal engine,
`-GGUF` for Ollama and llama.cpp, `-MLX` for Apple Silicon. llama.cpp and Ollama read one way: a basal-3.0 `-GGUF`
file reads its two-way model causally, at a cost its card measures, and `-one-way-GGUF` is a separately trained
one-way model of the same size with its own scores. The basal-omni-2.0 models also read two-way, and their `-GGUF` and
`-MLX` ports read them one way: their cards mark them experimental and not recommended, and measure the cost.
From 3.0.7 the nano and mini `-GGUF` repositories also hold edge files that `--mode edge` reads two-way on CPUs and
6–8 GB GPUs ([edge guide](https://github.com/rkinas/basal/blob/main/docs/EDGE.md)). All
models are fine-tuned from Apache-2.0 base models (Bielik v3 for basal-3.0 and basal-2.0, Gemma 4 for basal-omni and basal-cortex; see
[NOTICE](https://github.com/rkinas/basal/blob/main/NOTICE)) and released under Apache-2.0. Choose a size from the basal-3.0 and basal-omni-2.0 tables above;
each model card gives its results, calibration and speed. For requests with images or audio, use basal-omni-1.0
(below).

**basal-cortex 1.0** (3.0.5; recurrent typed-decision models — unused multimodal parts of the base model are omitted
from the checkpoint files, with zero change to answer probabilities; our main architecture for 12B+ models; requires
**`basal-engine >= 3.0.5`** on an NVIDIA GPU, zero environment variables; measured on 1× NVIDIA RTX PRO 6000 Blackwell
Max-Q 96 GB across 1,848 requests / 13,423 decisions;
[release notes](https://github.com/rkinas/basal/blob/main/docs/RELEASE_NOTES_3_0_5.md#looped-models-basal-cortex-10)):

| model | architecture & mode | Enterprise (`n=6,000`) | 21-Set General | speed (`c=16` dec/s) | ready / `c=16` post-load VRAM | Hugging Face |
|---|---|---|---|---|---|---|
| **basal-cortex-1.0-max** | 12B Dense (`google/gemma-4-12B-it`, `--mode fast`) | **78.73%** (`76.37%` `T=1`) | **71.63%** (`71.51%` `T=1`) | **14.8 dec/s** (`18.3` `T=1`) | `34.40 / 66.88 GiB` (`32.40` `T=1`) | [`Remek/basal-cortex-1.0-max`](https://huggingface.co/Remek/basal-cortex-1.0-max) |
| **basal-cortex-1.0-edge** | 12B Dense Edge (`--mode fp8`) | **78.59%** (`84.07%` Core) | **71.32%** | **11.0 dec/s** | **`13.27 / 46.96 GiB`** (`-61%` ready) | [`Remek/basal-cortex-1.0-edge`](https://huggingface.co/Remek/basal-cortex-1.0-edge) |
| **basal-cortex-1.0-expert** | 26B-A4B MoE (`3.8B` active, `--mode fast`) | **81.66%** (`81.28%` `T=1`) | **73.97%** (`73.61%` `T=1`) | **18.8 dec/s** (`25.3` `T=1`) | `48.80 / 73.50 GiB` (`73.90` `T=1`) | [`Remek/basal-cortex-1.0-expert`](https://huggingface.co/Remek/basal-cortex-1.0-expert) |
| **basal-cortex-1.0-expert-edge** | 26B-A4B MoE Edge (`--mode fp8`) | **81.27%** (`84.85%` Core) | **73.76%** | **`24.4 dec/s`** (`+29.8%`, `p50` `347.5 ms`) | **`35.13 / 72.33 GiB`** (`-28%` ready) | [`Remek/basal-cortex-1.0-expert-edge`](https://huggingface.co/Remek/basal-cortex-1.0-expert-edge) |
| **basal-cortex-1.0-ultra** | 31B Dense (`google/gemma-4-31B-it`, `--mode fast`) | **88.02%** (`91.42%` Core; `87.83%` `T=1`) | **77.13%** (`76.84%` `T=1`) | **5.9 dec/s** (`6.8` `T=1`) | `84.87 / 86.98 GiB` (`72.80` `T=1`) | [`Remek/basal-cortex-1.0-ultra`](https://huggingface.co/Remek/basal-cortex-1.0-ultra) |
| **basal-cortex-1.0-ultra-edge** | 31B Dense Edge (`--mode fp8`) | **88.13%** (`91.24%` Core) | **77.19%** | **4.4 dec/s** | **`31.17 / 80.50 GiB`** (`-63%` ready) | [`Remek/basal-cortex-1.0-ultra-edge`](https://huggingface.co/Remek/basal-cortex-1.0-ultra-edge) |
| **basal-cortex-1.0-ultra-compact** | 31B Dense Compact (pre-packed 4.5-bit, `--mode fast`) | **87.02%** (`90.36%` Core) | **76.39%** | **6.9 dec/s** | **`20.56 / 30.77 GiB`** (`-76%` ready) | [`Remek/basal-cortex-1.0-ultra-compact`](https://huggingface.co/Remek/basal-cortex-1.0-ultra-compact) |

VRAM above is measured on a 96 GB GPU under 16-client replay; smaller cards can bound KV/state pools via `--max-len` and `--state-cache-gb`. `basal-cortex-1.0-ultra-compact` is a 19.6 GB download and is ready in `20.56 GiB`, so one 24 GB GPU holds it (tested on an H100 capped at 24 GiB); other engines refuse it before loading. All six other `basal-cortex-1.0` models support four runtime operating options in both `--mode fast` (16-bit) and `--mode fp8` (Edge):

- **Adaptive Loop (default):** zero extra flags (`default_passes=2`, `default_exit_tau=0.80` on 12B and `0.88` on 26B/31B loaded from `varloop.json`; confident questions exit after Pass 1, harder questions loop to Pass 2).
- **Base Mode (`T=1`, single pass):** `--varloop-passes 1` (maximum throughput, zero loop overhead).
- **Full 2-Pass Loop:** `--varloop-passes 2 --varloop-exit-tau off` (always runs 2 passes).
- **Optional Contrastive Loop Decoding (`LoopCD`):** `VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1` with `--varloop-contrast-omega 0.10` (contrasts Pass-2 vs. Pass-1 states with zero extra passes; small `< 0.1–0.2 pt` shift: `78.78%` Enterprise / `84.25%` Core / `71.70%` 21-Set on `12B max`, `81.65% / 85.17% / 73.80%` on `26B expert`, `87.96% / 91.37% / 77.28%` on `31B ultra`).

```bash
# Mixed-precision 12B Edge (13.27 GiB ready / 46.96 GiB c=16 post-load VRAM)
basal-serve --model Remek/basal-cortex-1.0-edge --mode fp8 --port 8000

# High-throughput 26B-A4B MoE Edge (24.4 dec/s, 35.13 GiB ready VRAM — zero env vars)
basal-serve --model Remek/basal-cortex-1.0-expert-edge --mode fp8 --port 8000

# Flagship 31B Edge (88.13% Enterprise, 31.17 GiB ready / 80.50 GiB c=16 post-load VRAM)
basal-serve --model Remek/basal-cortex-1.0-ultra-edge --mode fp8 --port 8000

# 31B on one 24 GB GPU: pre-packed 4.5-bit weights (87.02% Enterprise, 20.56 GiB ready VRAM)
basal-serve --model Remek/basal-cortex-1.0-ultra-compact --port 8000

# Optional Contrastive Loop Decoding (LoopCD)
VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1 \
  basal-serve --model Remek/basal-cortex-1.0-max --mode fast --varloop-contrast-omega 0.10 --port 8000
```

### Previous models

**basal-omni** (experimental; text, images and audio; built on Google Gemma 4, pico on Qwen3.5):

| model | params | use | Hugging Face |
|---|---|---|---|
| **basal-omni-pico** | 0.8B (Qwen3.5-0.8B) | the smallest basal model: text decisions on a CPU or a small GPU (Werdykt 0.660); `--mode fast` on CUDA from basal 2.4 (with flash-linear-attention; 2.3.2-2.3.x: `--mode eager`), `--mode gguf` on the CPU | [`Remek/basal-omni-pico`](https://huggingface.co/Remek/basal-omni-pico) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-pico-GGUF) |
| **basal-omni-1.0-mini** | 4B (Gemma 4 E4B) | decisions about text, images and audio; about 16 GB of GPU memory | [`Remek/basal-omni-1.0-mini`](https://huggingface.co/Remek/basal-omni-1.0-mini) · [`-FP8`](https://huggingface.co/Remek/basal-omni-1.0-mini-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-1.0-mini-GGUF) · [`-MLX`](https://huggingface.co/Remek/basal-omni-1.0-mini-MLX) |
| **basal-omni-2.0-mini (preview)** | 4B (Gemma 4 E4B) | typed decisions about text, read two-way; the preview checkpoint that preceded the final E4B mini; about 21 GB of GPU memory (`--mode fast`, H100) | [`Remek/basal-omni-2.0-mini-preview`](https://huggingface.co/Remek/basal-omni-2.0-mini-preview) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-2.0-mini-preview-GGUF) (experimental, one-way) · [`-MLX`](https://huggingface.co/Remek/basal-omni-2.0-mini-preview-MLX) (experimental, one-way) |
| **basal-omni-1.0-max** | 12B | the default 12B model (Werdykt 0.823); text, images and audio; about 24 GB of GPU memory | [`Remek/basal-omni-1.0-max`](https://huggingface.co/Remek/basal-omni-1.0-max) · [`-FP8`](https://huggingface.co/Remek/basal-omni-1.0-max-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-1.0-max-GGUF) · [`-MLX`](https://huggingface.co/Remek/basal-omni-1.0-max-MLX) |
| **basal-omni-1.1-max** | 12B | *previous 12B variant*: slightly behind 1.0-max on general decisions (Werdykt 0.821) | [`Remek/basal-omni-1.1-max`](https://huggingface.co/Remek/basal-omni-1.1-max) · [`-MLX`](https://huggingface.co/Remek/basal-omni-1.1-max-MLX) |
| **basal-omni-1.0-ultra** | 31B (Gemma 4 31B) | highest Werdykt score of the basal models (0.879); text and images (no audio); 59 GB of bf16 weights | [`Remek/basal-omni-1.0-ultra`](https://huggingface.co/Remek/basal-omni-1.0-ultra) · [`-FP8`](https://huggingface.co/Remek/basal-omni-1.0-ultra-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-omni-1.0-ultra-GGUF) |

**basal-2.0** (Bielik-based text models)

| model | params | use | Hugging Face |
|---|---|---|---|
| **basal-2.0-mini** | 1.5B | fastest; high-volume routing, laptops and small GPUs; context 8,192 tokens | [`Remek/basal-2.0-mini`](https://huggingface.co/Remek/basal-2.0-mini) · [`-FP8`](https://huggingface.co/Remek/basal-2.0-mini-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-2.0-mini-GGUF) · [`-MLX-8bit`](https://huggingface.co/Remek/basal-2.0-mini-MLX-8bit) |
| **basal-2.0** | 4.5B | main model: best balance of accuracy and speed; experimental thinking mode | [`Remek/basal-2.0-4.5B`](https://huggingface.co/Remek/basal-2.0-4.5B) · [`-FP8`](https://huggingface.co/Remek/basal-2.0-4.5B-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-2.0-4.5B-GGUF) · [`-MLX-8bit`](https://huggingface.co/Remek/basal-2.0-4.5B-MLX-8bit) |
| **basal-2.0-max** | 11B | most accurate; long documents, judging, hard English decisions | [`Remek/basal-2.0-max`](https://huggingface.co/Remek/basal-2.0-max) · [`-FP8`](https://huggingface.co/Remek/basal-2.0-max-FP8) · [`-GGUF`](https://huggingface.co/Remek/basal-2.0-max-GGUF) · [`-MLX-8bit`](https://huggingface.co/Remek/basal-2.0-max-MLX-8bit) |

This engine still serves the 2.x models; the answers that change from 2.x are in
[UPGRADING](https://github.com/rkinas/basal/blob/main/docs/UPGRADING.md#answers-that-change). Their `-FP8` ports need sm89+ (basal-omni-1.0: `--mode vllm`, text only).

## Results

The Werdykt 2.0 scores of the basal-3.0 and basal-omni-2.0 launch models are in the [Models](#models) tables, and
each model card gives its full results. The results below are those of the 2.x models.

The published Werdykt macro accuracy is 0.823 for basal-omni-1.0-max, 0.821 for basal-omni-1.1-max and 0.879 for basal-omni-1.0-ultra. The model table links each checkpoint and its evaluation.

[Werdykt](https://basal.si5.pl/benchmark/): 10 categories in Polish and English, 5,000 decisions whose items are
not published, one protocol for every model. Each basal-2.0 model against the basal-1.5 model of the same size:

| | mini: 1.5 → 2.0 | 4.5B: 1.5 → 2.0 | max: 1.5 → 2.0 |
|---|---|---|---|
| Werdykt macro accuracy | 0.607 → **0.618** | 0.721 → **0.729** | 0.773 → **0.784** |
| calibration error (ECE, lower is better) | 0.086 → **0.035** | 0.068 → **0.060** | 0.074 → **0.044** |
| decisions/s at 16 clients, bf16, one H100 | 20.5 → **106.4** | 23.0 → **32.2** | 10.2 → **16.2** |
| English panel (10 public tasks), points | −2.1 | −3.6 | −1.8 |

basal-1.5 (4.5B) and basal-1.5-max are measured on SGLang, their fastest configuration. basal-omni-1.0 scores 0.769
(mini) and 0.823 (max). Hosted API models and larger open decision systems score above basal-2.0 (the
[board](https://basal.si5.pl/benchmark/)). Intervals, calibration, other benchmarks, speed: [RESULTS](https://github.com/rkinas/basal/blob/main/docs/RESULTS.md).

## Install and run

The [Quick start](#quick-start) install with [uv](https://docs.astral.sh/uv/), which also fetches a matching Python,
and what to know about it.

NVIDIA GPU, with uv in a fresh environment:

```bash
uv venv --python 3.12 --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "basal-engine[fp8]"
basal-serve --model Remek/basal-3.0-mini --mode fast --llama-graph on --template-prefix off --port 8000
```

- **`--template-prefix off` for basal-3.0-mini** (bf16 and `-FP8`); basal-3.0-max and the basal-omni-2.0 models run
  with the default.
- **Install torch first, from the CUDA 12.8 index**: a plain `pip install basal-engine` may take a torch built for a
  newer CUDA than your driver. DGX Spark and B300: the cu130 build ([docs/HARDWARE.md](https://github.com/rkinas/basal/blob/main/docs/HARDWARE.md)).
- **Upgrading from basal 2.x: `uv pip uninstall basal` first.** The package is now `basal-engine` (the same import and
  commands), and the two share their files. What else to check: [UPGRADING](https://github.com/rkinas/basal/blob/main/docs/UPGRADING.md).
- The first start in `--mode fast` compiles the model (several minutes); `--mode fast-nocompile` starts in seconds.

Apple Silicon, with the native arm64 Python (`--python 3.12` can take an x86_64 one under Rosetta) and no torch step:

```bash
uv python install cpython-3.12-macos-aarch64-none
uv venv --python cpython-3.12-macos-aarch64-none --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv pip install "basal-engine[mlx]"
basal-serve --model Remek/basal-3.0-mini-MLX-8bit --mode mlx --mlx-forward metal --port 8000
```

`uname -m` prints `arm64` in a terminal that does not run under Rosetta (`x86_64` under Rosetta). An environment made
earlier under Rosetta keeps its x86_64 packages under `--allow-existing`: if
`grep -l x86_64 ~/basal-env/lib/python3*/site-packages/*.dist-info/WHEEL` lists any, make it once with `--clear` in
place of `--allow-existing`.

The [curl request in the Quick start](#quick-start) then works as it is.

Other ways to run: [FP8 checkpoints](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#fp8-checkpoints-basal-engine), [in a container (Docker)](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#nvidia-gpu-in-a-container), [vLLM or SGLang](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#vllm-or-sglang-with-bf16-weights),
[Ollama and llama.cpp](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#ollama-and-llamacpp-gguf), [LM Studio](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#lm-studio-gguf-as-a-decision-model), [Apple Silicon in detail, CPU](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#apple-silicon-mlx),
[all seven engines compared](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#engines), the [Python client](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#python-client); a JSONL file, serving flags and
benchmarking your GPU: [SERVING](https://github.com/rkinas/basal/blob/main/docs/SERVING.md).

## API

`POST /v1/systemone` with a `state` (text or JSON) and named, typed `questions`; every answer has a calibrated
probability for each option and a `confidence`. Up to 255 options per question (basal-1.x models: 10); several
questions over one state are answered in one pass. `POST /v1/decisions` takes OpenAI's Decisions API
([docs/API.md](https://github.com/rkinas/basal/blob/main/docs/API.md#openais-decisions-api-post-v1decisions)).

| type | answer | example |
|---|---|---|
| `choice` | distribution over named options (up to 255) | route a ticket, pick the applicable rule, the intent among 150 |
| `noul` | probability of *yes* (with optional descriptions of both sides) | "was the appeal filed on time?" |
| `score` | distribution over ordered levels + expected level | urgency 0–3, severity, grade of an answer |
| `multi` | independent probability per label + the selected set | "which of these issues does the message raise?" |
| `act` | the action with the lowest expected cost under your cost matrix | approve / reject / send to a person |
| `tool` | the next tool from OpenAI / MCP tool definitions, or answer directly / ask the user / no suitable tool | the next step of an agent |

To send uncertain decisions to a person, use `act` or `tool` with `"max_error": 0.05`: the answer says
`"deferred": true` below the certified confidence threshold. Every field and question type, using the confidence and
how to ask: [docs/API.md](https://github.com/rkinas/basal/blob/main/docs/API.md). Python client alone (`pip install basal-sdk`, no torch):
[clients/python](https://github.com/rkinas/basal/blob/main/clients/python/README.md); TypeScript client: [clients/typescript](https://github.com/rkinas/basal/blob/main/clients/typescript/README.md).

## Images and audio: basal-omni (experimental)

The basal-omni models answer the same questions; with `--media on` a request may also carry images and audio (`"media"`):

```bash
uv venv --python 3.12 --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "basal-engine[media]"
basal-serve --model Remek/basal-omni-1.0-mini --mode eager --media on --port 8000   # or Remek/basal-omni-1.0-max
```

They were trained on text decisions only: Gemma 4's encoders read the media zero-shot and the answers use the text
calibration, so validate them on your own media. Request format and limits:
[INSTALL](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md#images-and-audio-basal-omni-experimental); memory and engine details: [OMNI](https://github.com/rkinas/basal/blob/main/docs/OMNI.md).

## MCP: basal as a tool for agents

*Experimental.* With the `basal-engine[mcp]` extra, `basal-serve --mcp on` also serves the decisions over the
[Model Context Protocol](https://modelcontextprotocol.io) at `/mcp` (tools `decide` and `decide_many`); `basal-mcp` is
a stdio bridge for hosts that start local processes. basal-serve listens on `127.0.0.1` by default; to serve other
machines, pass `--host 0.0.0.0` and protect HTTP and MCP requests with `--api-keys PATH` ([SERVING](https://github.com/rkinas/basal/blob/main/docs/SERVING.md#api-access), [MCP](https://github.com/rkinas/basal/blob/main/docs/MCP.md)).

```bash
uv pip install "basal-engine[fp8,mcp]"
basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off --host 127.0.0.1 --port 8000 --mcp on
claude mcp add --transport http basal http://127.0.0.1:8000/mcp     # Claude Code; other hosts take the same URL
```

## Documentation

| | |
|---|---|
| [INSTALL](https://github.com/rkinas/basal/blob/main/docs/INSTALL.md) · [SERVING](https://github.com/rkinas/basal/blob/main/docs/SERVING.md) | engines, model files and every install path; serving modes and flags, a JSONL file, benchmarking your GPU |
| [API](https://github.com/rkinas/basal/blob/main/docs/API.md) · [QUESTION_TYPES](https://github.com/rkinas/basal/blob/main/docs/QUESTION_TYPES.md) · [FEATURES](https://github.com/rkinas/basal/blob/main/docs/FEATURES.md) | request, response, using the confidence, how to ask; every question type on one page; `multi`, `act`, `tool` and evidence in detail |
| [CALIBRATION](https://github.com/rkinas/basal/blob/main/docs/CALIBRATION.md) · [FINETUNE](https://github.com/rkinas/basal/blob/main/docs/FINETUNE.md) | calibrating on your own data; LoRA on your own labelled decisions (`basal-finetune`) |
| [NAVIGATE](https://github.com/rkinas/basal/blob/main/docs/NAVIGATE.md) | *experimental*: `rank` and `basal-navigate` (retrieval by navigating a document tree) |
| [BACKEND](https://github.com/rkinas/basal/blob/main/docs/BACKEND.md) · [MCP](https://github.com/rkinas/basal/blob/main/docs/MCP.md) | basal-serve as the local backend of code that asked a hosted LLM for decisions; the MCP server and bridge |
| [RESULTS](https://github.com/rkinas/basal/blob/main/docs/RESULTS.md) · [THINKING](https://github.com/rkinas/basal/blob/main/docs/THINKING.md) | results against basal-1.5: Werdykt, other benchmarks, speed; the experimental thinking mode |
| [OMNI](https://github.com/rkinas/basal/blob/main/docs/OMNI.md) · [HARDWARE](https://github.com/rkinas/basal/blob/main/docs/HARDWARE.md) · [OLD_GPUS](https://github.com/rkinas/basal/blob/main/docs/OLD_GPUS.md) | basal-omni on the engine; which mode on which GPU; GTX 10xx, RX 480 / 580, Iris Xe with llama.cpp's Vulkan backend |
| [FORMATS](https://github.com/rkinas/basal/blob/main/docs/FORMATS.md) · [FORMAT2](https://github.com/rkinas/basal/blob/main/docs/FORMAT2.md) · [SOAM](https://github.com/rkinas/basal/blob/main/docs/SOAM.md) | prompt formats, option orders and calibration files; the runtime contract; shared-state packing |
| [PORTS](https://github.com/rkinas/basal/blob/main/docs/PORTS.md) · [GGUF](https://github.com/rkinas/basal/blob/main/docs/GGUF.md) · [EDGE](https://github.com/rkinas/basal/blob/main/docs/EDGE.md) · [QUANTIZATION](https://github.com/rkinas/basal/blob/main/docs/QUANTIZATION.md) | MLX and GGUF ports; the two-way edge files on CPUs and 6–8 GB GPUs (`--mode edge`); FP8 and other low precision |
| [WHATS_NEW](https://github.com/rkinas/basal/blob/main/docs/WHATS_NEW.md) · [UPGRADING](https://github.com/rkinas/basal/blob/main/docs/UPGRADING.md) · [CONTRIBUTING](https://github.com/rkinas/basal/blob/main/CONTRIBUTING.md) · [basal-1.0 report](https://github.com/rkinas/basal/blob/main/docs/basal-1.pdf) | every release's changes; upgrading from 2.x to 3.0; development commands, checks and release-note fragments; the basal-1.0 technical report |

**Community projects:** [basal-lite](https://github.com/lukaszpodgorski-pl/basal-lite) by @lukaszpodgorski-pl serves basal
models from a stock `vllm serve` through a thin client (community-maintained, not verified by us).

## Limitations

- Evaluated on held-out and hidden test sets and on public benchmarks; validate claims about a specific document
  collection on your own data. Decisions with serious consequences for people should be reviewed by a person.
- On a panel of 10 public English decision tasks all three basal-2.0 models are below basal-1.5 (−2.1 / −3.6 / −1.8
  points for mini / 4.5B / max); basal-2.0-mini is also below basal-1.5-mini on Polish decisions (−1.4 points).
- The calibration is cautious on unseen tasks: `max_error: 0.01` defers every decision with the shipped files (except
  `choice` with `basal-2.0-max-GGUF`'s `CALIBRATION.ollama.json`, confidence 0.989); use 0.05 or fit thresholds on your
  data. At the 1% target on Werdykt, basal-2.0 (4.5B) and max automate fewer decisions than basal-1.5.
- A small model's Polish world knowledge is limited, and it does not know rules introduced after its training: supply
  the facts and rules in the state. Compute exact arithmetic and thresholds in code before passing the state.
  basal-2.0-mini has an 8,192-token context; longer states are cut in the middle.
- Experimental: the thinking mode (less accurate, less calibrated and slower on Werdykt); `act`, `tool`, `multi` over
  many labels and evidence spans; basal-omni's images and audio, read zero-shot by Gemma 4's encoders with the text
  calibration.

## Previous releases

basal-1.5 and basal-1.0 remain on Hugging Face and are served unchanged by this engine: [previous releases](https://github.com/rkinas/basal/blob/main/docs/WHATS_NEW.md#previous-releases-basal-15-and-basal-10).

## Citation

```bibtex
@software{kinas2026basal20,
  title   = {basal-2.0: typed-decision models and inference engine for Polish and English},
  author  = {Kinas, Remigiusz},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/rkinas/basal}
}

@techreport{kinas2026basal,
  title       = {basal-1.0: Reliable, Highly Optimized Typed Decisions for Polish},
  author      = {Kinas, Remigiusz},
  institution = {ai5},
  year        = {2026},
  type        = {Technical report},
  doi         = {10.5281/zenodo.23022986},
  url         = {https://doi.org/10.5281/zenodo.23022986}
}

@software{kinas2026basalomni10,
  title   = {basal-omni-1.0: typed-decision models for text, images and audio in Polish and English},
  author  = {Kinas, Remigiusz},
  year    = {2026},
  version = {1.0},
  url     = {https://huggingface.co/collections/Remek/basal-omni-10-6acea28e8b5baed2db475c1f}
}
```

## Contributors

Thank you to [Paweł Kiszczak](https://github.com/pawelkiszczak), [Piotr Durlej](https://github.com/pdurlej), [Kuba Sołtys](https://github.com/qooba),
[Michał Kardyś](https://github.com/kardysm), [@lukaspoloki](https://github.com/lukaspoloki), [Miłosz Kucharski](https://github.com/Butterski),
[Grzegorz Brzezinka](https://github.com/agentGreg), [@piotrkowski](https://github.com/piotrkowski), [@lukaszpodgorski-pl](https://github.com/lukaszpodgorski-pl),
[Marcin Brzeżański](https://github.com/marcinbrzezanski), [Grzegorz Stark](https://github.com/gstark0), [Dariusz Koryto](https://github.com/dkoryto) and
[Rafal Wiktorowicz](https://github.com/onlypositivetravelvibes-dotcom), whose pull requests are in this repository, and to [Kamil](https://github.com/kamilrosa) and [@krzysztofkaminski](https://github.com/krzysztofkaminski) for their measurements.
What each one contributed, by pull request: [CONTRIBUTING](https://github.com/rkinas/basal/blob/main/CONTRIBUTING.md#contributors-by-pull-request). `--mode tpu`
and `--mode strix` are community-maintained: their numbers in [HARDWARE](https://github.com/rkinas/basal/blob/main/docs/HARDWARE.md) are the contributors' own.

## License

Apache-2.0. The models are derivatives of Apache-2.0 base models (Bielik v3, SpeakLeash and ACK Cyfronet AGH, for
basal-3.0 and basal-2.0; Gemma 4, Google, for basal-omni and basal-cortex); see [NOTICE](https://github.com/rkinas/basal/blob/main/NOTICE).
Report a vulnerability privately, not in a public issue: [SECURITY.md](https://github.com/rkinas/basal/blob/main/SECURITY.md).
