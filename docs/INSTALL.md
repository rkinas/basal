# Install and run

Every way to run basal, all behind the same `basal-serve` HTTP API. The short version is in the
[README](../README.md#quick-start).

## What the model repositories contain

basal-3.0 (3.0.3; the [launch models](RELEASE_NOTES_3_0_3.md#launch-models)):

- **bf16** weights of basal-3.0-mini (4.5B) and basal-3.0-max (11B), built on Bielik v3.0, run in this engine with
  `--llama-graph on` (`--mode fast`; mini also with `--template-prefix off`). They read two-way up to 4,096 prompt
  tokens, longer prompts causally. Each repository ships `basal.json` and its calibration files.
- Ports: **`-FP8`** for the basal engine (`--mode fp8`), **`-GGUF`** for Ollama and llama.cpp (which read one way: the
  file reads the two-way model causally, at a cost its card measures), **`-one-way-GGUF`** (a separately trained
  one-way model of the same size, with its own scores) and **`-MLX-8bit`** for Apple Silicon.
- Fine-tuned from Apache-2.0 Bielik v3.0 models (see [NOTICE](../NOTICE)) and released under Apache-2.0.

basal-omni-2.0 (3.0.3):

- **bf16** weights of nano (Gemma 4 E2B), mini (Gemma 4 E4B) and max (Gemma 4 12B), run in this engine with
  `--mode fast`. They read two-way up to 4,096 prompt tokens. Gemma 4's image and audio encoders are included, but
  the models were trained and evaluated on text only.
- Ports of nano and mini: **`-GGUF`** and **`-MLX`**, both experimental: they read the two-way model one way, and their
  cards measure the cost. max has no ports (bf16 only).
- From 3.0.7, **edge files** of nano and mini in their `-GGUF` repositories
  (`basal-omni-2.0-{nano,mini}-edge-*.gguf`): `--mode edge` (`pip install "basal-engine[edge]"`) reads them two-way on
  CPUs, Apple Silicon and 6–8 GB GPUs from a native ggml runtime. On Linux without an NVIDIA GPU, install `torch` from
  the CPU index first (`uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu`; macOS and
  Windows PyPI wheels are CPU-only already) so PyPI does not pull the CUDA build of `torch` with its `nvidia-*` wheels.
  Which file for which machine: [EDGE.md](EDGE.md).
- Fine-tuned from Apache-2.0 Gemma 4 models (see [NOTICE](../NOTICE)) and released under Apache-2.0.

basal-cortex 1.0 (3.0.5 and 3.0.6; [release notes](RELEASE_NOTES_3_0_5.md#looped-models-basal-cortex-10),
[3.0.6](RELEASE_NOTES_3_0_6.md#compact-models-basal-cortex-10-max-compact-and-expert-compact)):

- 9 text-only recurrent looped models (`varloop.json`; unused multimodal parts of the base model are omitted from the
  checkpoint files, with zero change to answer probabilities) in both **16-bit (`--mode fast`)** —
  **basal-cortex-1.0-max** (12B Dense, `google/gemma-4-12B-it`), **basal-cortex-1.0-expert** (26B-A4B MoE,
  `google/gemma-4-26B-A4B-it`, 3.8B active, grouped-MoE kernels), and **basal-cortex-1.0-ultra** (31B Dense,
  `google/gemma-4-31B-it`) — and **mixed-precision Edge editions (`--mode fp8`)** — **basal-cortex-1.0-edge** (12B
  Edge, `13.27 GiB` ready / `46.96 GiB` `c=16` post-load VRAM on a 96 GB GPU), **basal-cortex-1.0-expert-edge**
  (26B-A4B MoE Edge, `24.4 dec/s`, `35.13 / 72.33 GiB` VRAM, `73.76%` 21-Set, automatic FP8 routed experts), and
  **basal-cortex-1.0-ultra-edge** (31B Edge, `31.17 / 80.50 GiB` VRAM, holding `88.13%` vs. `88.02%` on Enterprise
  Decisions), plus **basal-cortex-1.0-ultra-compact** (31B, pre-packed 4.5-bit weights, `20.56 GiB` ready VRAM: one
  24 GB GPU; `--mode fast`), and from 3.0.6 **basal-cortex-1.0-max-compact** (12B, a `7.49 GiB` checkpoint) and
  **basal-cortex-1.0-expert-compact** (26B-A4B MoE, all 128 experts in 4 bits, a `13.70 GiB` checkpoint; it needs
  `basal-engine >= 3.0.6`), both `--mode fast`; smaller cards can bound KV/state pools via `--max-len` and `--state-cache-gb`. `basal-serve`
  (`basal-engine >= 3.0.5`) configures all nine automatically from their own files with zero environment variables
  (confidence early exit, adaptive middle-layer looping, pre-packed Edge weights, and certified calibration files).
  Optional runtime flags: `--varloop-passes 1` (Base Mode `T=1`), `--varloop-passes 2 --varloop-exit-tau off` (Full
  2-Pass Loop), and `VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1` with `--varloop-contrast-omega 0.10`
  (optional `LoopCD`). They need an NVIDIA GPU (`--mode fast` or `--mode fp8`). Released under Apache-2.0 (see
  [NOTICE](../NOTICE)). No GGUF or MLX ports.

basal-2.0:

- **bf16** weights run in this engine (`fast`, `eager`, `mps`, `mlx`) and in vLLM / SGLang. Each repository ships
  `basal.json` (prompt format and readout), `CALIBRATION.json` (one option order) and `CALIBRATION.o2.json` (two
  orders): per-type temperatures and confidence thresholds. The 4.5B repository also ships `think/` and
  `CALIBRATION.think.json` for the thinking mode. The 2.0 models ship no evidence head.
- **`-FP8`**: NVIDIA ModelOpt FP8 checkpoints, served by the basal engine itself (`--mode fp8`, sm89+).
- **`-GGUF`** (`Q8_0`, `Q5_K_M`) for Ollama and llama.cpp, **`-MLX-8bit`** for Apple Silicon.
- Every port is checked against its bf16 model on the development set (agreement of decisions, accuracy, calibration
  error); the FP8, GGUF and MLX ports of all three tiers pass their bars. Each port's card has its numbers, its
  calibration files and, where a port misses a bar, an *experimental* label.
- The basal-2.0 models are fine-tuned from Apache-2.0 Bielik v3 base models (see [NOTICE](../NOTICE)) and released under
  Apache-2.0.

basal-omni-1.0:

- bf16 weights, served by `basal-serve --mode eager` on an NVIDIA GPU (`--media on` for images and audio). Ports, each
  with its own calibration file: `-FP8` (NVIDIA, `--mode vllm`, text only), `-GGUF` (`Q8_0`, `Q6_K`; text only:
  llama.cpp, Ollama, LM Studio) and `-MLX` (8-bit, Apple Silicon); basal-omni-pico has a `-GGUF` (`Q8_0`) and runs
  `--mode mlx` from its bf16 weights ([OMNI.md](OMNI.md#gguf-llamacpp-ollama-and-mlx-text), [GGUF.md](GGUF.md#files)).
  No NVFP4 port and no thinking mode yet. Fine-tuned from Apache-2.0 Gemma 4 models (see [NOTICE](../NOTICE)) and
  released under Apache-2.0.

## Engines

basal runs on seven engines, all behind the same `basal-serve` HTTP API (`POST /v1/systemone`), and in LM Studio,
which serves that API itself. Commands below use
basal-2.0 (4.5B); replace the repository name for mini or max. The basal-3.0 and basal-omni-2.0 models start with
their own flags (the [README's quick start](../README.md#quick-start)), and basal-cortex 1.0 needs an NVIDIA GPU.

<!-- engines -->
| engine | `basal-serve` mode | hardware | what it is for | quick start |
|---|---|---|---|---|
| **basal engine** (PyTorch) | `fast` (also `fast-nocompile`); `mps`; `eager --device mps\|cpu` | NVIDIA GPUs (sm80+); Apple Silicon (`mps`); CPU (`mps --device cpu`, `eager`) | the primary server: packed requests (SOAM), compact batching, `--deterministic` | `basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off` |
| **basal engine, FP8** | `fp8` | NVIDIA sm89+ (Hopper, Blackwell) | the `-FP8` checkpoints in the same engine (bf16 weights are quantised on load) | `basal-serve --model Remek/basal-2.0-4.5B-FP8 --mode fp8 --template-prefix off` |
| **vLLM** | `vllm` | NVIDIA GPUs | an alternative CUDA server for bf16 weights (the `-FP8` checkpoints are checked in `--mode fp8` only) | `basal-serve --model Remek/basal-2.0-4.5B --mode vllm` (extra `basal-engine[vllm]`) |
| **SGLang** | `sglang` | NVIDIA GPUs | an alternative CUDA server (measured with basal-1.5) | `basal-serve --model Remek/basal-2.0-4.5B --mode sglang` (own environment) |
| **MLX** | `mlx` (default on a Mac with `basal-engine[mlx]`) | Apple Silicon | Macs: the `-MLX-8bit` ports (basal-2.0), the `-MLX` ports (basal-omni), basal-omni-pico's bf16 repository | `basal-serve --model Remek/basal-2.0-4.5B-MLX-8bit --mode mlx` (extra `basal-engine[mlx]`) |
| **Ollama** | `ollama` | CPU, Apple Silicon, consumer GPUs | local and desktop use with the `-GGUF` files (up to 20 options per question) | `basal-serve --model ./basal-2.0-4.5B-GGUF --mode ollama --ollama-model basal-2.0-4.5b:q8_0` |
| **llama.cpp** | `llamacpp`; `gguf` | CPU, Apple Silicon, consumer GPUs | `llama-server` with the `-GGUF` files, or the file in process (`--mode gguf`, extra `basal-engine[gguf]`) | `basal-serve --model ./basal-2.0-4.5B-GGUF --mode llamacpp` |
| **LM Studio** | none: LM Studio answers itself | Apple Silicon, CPU, consumer GPUs | the `-GGUF` files as decision models in LM Studio 0.4.26+ (`/v1/systemone`, `/v1/decisions`): choice, yes/no and score, up to 26 options | `basal-export-gguf ... --systemone`, then `lms import` ([below](#lm-studio-gguf-as-a-decision-model)) |

**`basal-serve` is the decision layer in every row but LM Studio's.** vLLM, SGLang, MLX, Ollama and llama.cpp only run the weights;
the typed, calibrated answers (a probability for each of your options, the state shared by several questions,
`multi`, `act` and `tool`) come from `basal-serve --mode <engine>` in front of them, with the same HTTP API
in every mode. A plain `ollama run`, `llama-cli` or `mlx_lm.generate` gives free text only. vLLM and SGLang start with
a 4,096-token context (longer states are cut or refused, see `--context-overflow`); raise it with `--max-len` (e.g.
32768 for long documents). LM Studio is the exception: with the decision metadata of `basal-export-gguf --systemone` it
renders basal's prompt and reads the calibrated option probabilities itself, for the plain question types only.
Install and first request for each engine: [quick start](#quick-start).
<!-- /engines -->

The basal-omni models (Gemma 4) run on an NVIDIA GPU in the basal engine's `eager` mode (text, and images and audio
with `--media on`: [images and audio](#images-and-audio-basal-omni-experimental)), in `fast` (text; the mode of the
basal-omni-2.0 models) and in `vllm`, and as their GGUF and MLX ports elsewhere ([OMNI.md](OMNI.md#serve)).

## Quick start

### NVIDIA GPU: the basal engine (recommended)

Install with [uv](https://docs.astral.sh/uv/) into a fresh environment (no git needed; `pip install uv` if it is
missing):

```bash
uv venv --python 3.12 --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "basal-engine[fp8]"
basal-serve --model Remek/basal-3.0-mini --mode fast --llama-graph on --template-prefix off --port 8000
```

- **`--llama-graph on` for the basal-3.0 models**: they read two-way, which a Llama model does in that forward only,
  and without it basal-serve refuses them at start-up. **`--template-prefix off` for basal-3.0-mini** (bf16 and
  `-FP8`); basal-3.0-max and the basal-omni-2.0 models run with the default. basal-serve without `--model` loads
  basal-3.0-mini, and these flags still need to be given.
- **A specific release, or no PyPI** (a tag's archive on GitHub): install the client from the same archive, in
  the same command. basal-engine requires basal-sdk at its own version, and an archive install of basal-engine
  alone looks for basal-sdk on PyPI:

  ```bash
  uv pip install "basal-sdk @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.7.tar.gz#subdirectory=clients/python" \
      "basal-engine[fp8] @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.7.tar.gz"
  ```
- **Install torch first, from the CUDA 12.8 index.** A plain `pip install basal-engine` takes the newest torch from
  PyPI, which may be built for a newer CUDA than your GPU driver ("The NVIDIA driver on your system is too old"). The
  cu128 build needs a driver that supports CUDA 12.8 or newer (`nvidia-smi` shows it top right). DGX Spark and B300: use
  the cu130 build ([HARDWARE.md](HARDWARE.md)).
- **torchao prints two "Failed to load" lines** at start-up (`_C_mxfp8` and `_C_cutlass_90a`) next to the cu128
  build of torch: the C++ extensions of torchao 0.18.0's wheel (the `fp8` extra) are built for CUDA 13. This is
  expected, and `--mode fp8` does not use those kernels.
- **Upgrading from basal 2.x: uninstall `basal` first** (`uv pip uninstall basal`), then install as above. From 3.0
  the package is called `basal-engine`; the import (`basal`) and every command stay the same, so both packages hold the
  same `basal/` files. Installed over 2.x, the two share them, and uninstalling `basal` later deletes the files
  `basal-engine` needs (`import basal` then finds an empty package). `basal-serve`, `basal-router` and
  `basal-calibrate` print a warning at start while both are installed: then `uv pip uninstall basal basal-engine` and
  install `basal-engine` again.
- **A C compiler on the host for `--mode fast`** (and `fast-exit`, `fp8`, `nvfp4`, `int8`, and basal-omni-pico's
  flash-linear-attention in any CUDA graph mode): Triton builds the launcher of its kernels with the host's C compiler
  at the first start. A minimal Ubuntu or a slim container has none; `basal-serve` then refuses to start, before the
  model downloads, and says so. Install one with `sudo apt install gcc libc6-dev` (or `build-essential`). Without
  root, zig's compiler from PyPI works. Triton runs `CC` as one program, without a shell, so point it at a small
  script:

  ```bash
  uv pip install ziglang
  printf '#!/bin/sh\nexec "%s" -m ziglang cc "$@"\n' "$(command -v python)" > ~/basal-env/bin/zig-cc
  chmod +x ~/basal-env/bin/zig-cc
  export CC=~/basal-env/bin/zig-cc      # in the shell that starts basal-serve
  ```
- **Use a fresh environment on cloud GPU images.** Their system Python often ships a `torchvision` built for another
  torch, which breaks `transformers` ("operator torchvision::nms does not exist"). The text models do not need
  torchvision (the `basal-engine[media]` extra for basal-omni installs it).
- **An environment of basal's own.** basal-engine pins `transformers==5.17.0` exactly: the released answers are
  byte-identical on that version, and a newer transformers is a release of its own, checked on GPUs first. A project
  that needs another transformers cannot share basal's environment, so install basal-engine in a fresh environment, as
  above, and reach it over HTTP: the Python client (basal-sdk) needs no transformers.
- The first start in mode `fast` compiles the model and captures CUDA graphs (several minutes); `--mode
  fast-nocompile` starts in seconds. The compiled code is cached in `~/.cache/basal/torchinductor` (set
  `TORCHINDUCTOR_CACHE_DIR` to put it elsewhere), so later starts, after a reboot too, skip most of the compiling;
  delete the directory to free its space. The Triton kernels basal and flash-linear-attention launch themselves are
  kept under its `triton/` (set `TRITON_CACHE_DIR` to put them elsewhere). On Hopper, FlashAttention 3 is used when its wheel is installed
  (`uv pip install flash_attn_3 --extra-index-url https://download.pytorch.org/whl/cu128`); compact batching and
  the template cache use it. On other GPUs, `--batches compact` runs them through torch's varlen attention (about
  6 GB more GPU memory for mini and 7 GB for the 4.5B where the card has room, 2.4 GB on a full 16 GB card;
  [SERVING.md](SERVING.md#serving-modes)).
- When a start packs a looped model's W4A16 layers (`u1a16_gauge_meta.json`), it keeps them in
  `~/.cache/basal/u1_a16` (`$XDG_CACHE_HOME/basal/u1_a16`): one file per set of weights and packed layers, with the
  mode your umask gives a new file, as Hugging Face's cache does. Nothing removes the old files. To free their space,
  delete the directory, or the files of models you no longer serve; the next start packs again.
- Other models: `--model Remek/basal-3.0-max --llama-graph on`; the basal-2.0 models `--model Remek/basal-2.0-max`,
  `--model Remek/basal-2.0-mini`, and `--model Remek/basal-2.0-4.5B --template-prefix off` (the prompt-template
  cache failed that model's check, and its numbers were measured without it).
- **basal-omni-pico (Qwen3.5) needs flash-linear-attention** for its Gated DeltaNet layers in `--mode fast` (2.4+):
  `uv pip install "flash-linear-attention==0.5.2"`, then `basal-serve --model Remek/basal-omni-pico`. Without it,
  `--mode fast` refuses the model and says so, and without `--mode` the model runs in `eager` (3-10x slower).
- From a clone instead: `git clone https://github.com/rkinas/basal && cd basal && uv pip install -e ".[fp8]"`
  (after the torch line above). uv installs the client, basal-sdk, from the clone's `clients/python` too; pip does
  not read that, so with pip name both: `pip install -e ./clients/python -e ".[fp8]"`.

On native Windows, Qwen3.5 on SM120 was checked with PyTorch 2.11.0+cu128 and these kernel packages
(install after PyTorch and basal above):

```powershell
python -m pip install triton-windows==3.6.0.post26 flash-linear-attention==0.5.2
```

See the [RTX 5060 Ti environment and measurements](HARDWARE.md#basal-omni-pico-on-rtx-5060-ti-sm120-native-windows).

Ask questions with curl. Several questions about one state go into one request and share the state:

```bash
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "Klient: od wczoraj nie mogę zalogować się do bankowości internetowej, system pokazuje błąd hasła.",
  "questions": {
    "dept":   {"type": "choice", "instructions": "Do którego działu skierować zgłoszenie?",
               "criteria": {"cards": "Reklamacje kart", "online": "Wsparcie bankowości elektronicznej", "loans": "Kredyty"}},
    "urgent": {"type": "noul", "instructions": "Czy klient nie może korzystać z usługi?"}}}'
```

Each answer has a probability for every option, the chosen key and the confidence:

```jsonc
{
 "model": "basal-3.0-mini",
 "answers": {
  "dept":   {"type": "choice", "choice": "<key>", "probabilities": {"cards": p, "online": p, "loans": p}, "confidence": p},
  "urgent": {"type": "noul", "noul": p_yes, "probabilities": {"true": p, "false": p}, "confidence": p}
 },
 "usage": {"input_tokens": n, "output_tokens": 0, "questions": 2, "branches": 2, "latency_ms": t}
}
```

To send uncertain decisions to a person instead, ask the same question as an `act` question with a defer action and
`"max_error": 0.05` ([question types](API.md#question-types)), for example with `"option_keys": "hide"` and
`"costs": {"wrong": 19, "defer": 1}`; the answer then says `"deferred": true` when the model is not sure enough.

### Python client

The Python client is its own package, basal-sdk (httpx only: no torch, no model), for an application that calls a
server; basal-engine installs it, at the same version:

| Install | Imports |
|---|---|
| `pip install basal-sdk` | `basal_sdk` |
| `pip install basal-engine` (the server) | `basal` and `basal_sdk`; `basal.client`, `basal.presets` and `basal.adapters` are the modules of `basal_sdk` |

Code written for 2.x (`from basal.client import Basal`) runs unchanged where basal-engine is installed; with
basal-sdk alone, import `basal_sdk` (`from basal_sdk import Basal`, or `basal_sdk.client`, `basal_sdk.presets`).

```python
from basal_sdk import Basal
b = Basal("http://127.0.0.1:8000")
state = ("Zgłoszenie z oddziału w Gdańsku: od 7:40 nie działa żaden terminal płatniczy, klienci odchodzą od kas, "
         "kolejka na 30 osób. Obejście: tylko gotówka.")
a = b.score(state, "Jak pilne jest to zgłoszenie?",
            ["niska — można zaplanować", "średnia — w ciągu kilku dni", "wysoka — dziś", "krytyczna — natychmiast"])
print(round(a["score"], 2), a["probabilities"])          # expected level 0-3 and the distribution
print(b.yes_no(state, "Czy problem dotyczy płatności kartą?")["noul"])   # P(yes)
```

Every question type has a method (`choice`, `yes_no`, `score`, `multi`, `act`, `tool`, `rank`); `decide` asks
several questions over one state in one request, and `AsyncBasal` has the same methods for asyncio:

```python
import asyncio
from basal_sdk import AsyncBasal, choice, yes_no

async def main():
    async with AsyncBasal("http://127.0.0.1:8000", retries=2) as b:   # retries: 429, 502, 503, 504, no connection
        a = await b.decide(state, {"dept": choice("Który dział?", {"it": "IT", "kasy": "Obsługa kas"}),
                                   "card": yes_no("Czy problem dotyczy płatności kartą?")})
        print(a["dept"]["choice"], a["card"]["noul"])

asyncio.run(main())
```

Errors are `InvalidRequest` (422), `OutOfMemory` (503 `OUT_OF_MEMORY`), `NotReady` (an `OutOfMemory`: the 503 of a
server still starting, with `--max-requests` in flight or a router with no replica ready), `EngineStalled` (a
`ServerError`: 503 `ENGINE_STALLED`, or `/health` `"stalled"`, a hung engine call), `AuthError` (a `ServerError`:
401 / 403) and `ServerError` (500 and any other status, including other 503s such as `/health` `"worker_failed"`), all
`BasalError` with `.status`, `.retry_after` (seconds, the reply's `Retry-After`; a `RuntimeError`, as before) and
`.code`, the server's error code (`OVERLOADED`, `OUT_OF_MEMORY`, `ENGINE_STALLED`, ...: it tells the 503s apart;
`None` without one). No answer at all raises httpx's error
(`httpx.ReadTimeout`, `httpx.ConnectError`, ...), as before. `http=` takes your own `httpx.Client` /
`httpx.AsyncClient` (headers, proxies, transport); `close()` / `aclose()` (and the end of a `with` block) leave it
open, as it may serve other clients.

Timeouts, retries and fail-open (`Basal` and `AsyncBasal` alike):

```python
def fail_open(error, questions):              # once the retries are spent: answers instead of an error
    log.warning("basal: %s", error)
    return {}                                 # every question unanswered (None), as a skipped one

b = Basal(url, timeout=10, retries=2, backoff=0.5, fail_open=fail_open)
b.yes_no(state, "Is it urgent?", timeout=2)   # this call's own timeout
b.decide(state, questions, fail_open=False)   # this call raises instead
```

- `timeout` (default 60) is what each attempt may take in all, from connecting to the reply's last byte
  (`httpx.ReadTimeout` past it), as in the TypeScript client; every method (`health`, `models` and `capabilities`
  too) takes its own `timeout=` for that call. An `httpx.Timeout` instead keeps httpx's own limits per connect, read
  and write, and an `http=` client of your own keeps its timeouts unless the call gives one.
- `retries` (default 0) retries what `basal_sdk.retryable(error)` says a later attempt may get past: HTTP 429,
  502, 503 (out of GPU memory, a server still starting, `--max-requests` in flight: code `OVERLOADED`), 504
  (`--request-timeout`: code `TIMEOUT`, or a proxy), a timeout, and a connection refused or closed before the reply.
  Decisions change nothing on the server, so a retry is safe. The n-th retry waits `backoff` x 2^(n-1) seconds, at
  random between half and all of it (clients refused together do not come back together), plus the server's
  `Retry-After` (basal-serve sends `Retry-After: 1` with `OVERLOADED` and 5 while it starts); a `Retry-After` over 60
  seconds ends the retries.
- `fail_open(error, questions)` (default off) returns the answers by question name for `decide` and the methods built
  on it (one question is named `q`; `preset`, `guard` and `route` too); a question it leaves out answers `None`. It
  is called for failures of the server or the connection (HTTP 429 and 5xx, a reply without answers, a timeout, no
  connection); a request the server refuses as it is (422, 401 / 403 and other 4xx) and a redirect (3xx: the URL is
  not the server's) still raise, as do `request`, `models`, `capabilities` and `health`. In `AsyncBasal` it may be a
  coroutine function. A call's own `fail_open=` replaces the client's, and `False` turns it off for that call.

Trace, errors per question and media as files (basal 3.0 servers; `b.capabilities()` says whether a server takes
them: `request` `trace`, `errors` and `media_upload`):

```python
from basal_sdk import QuestionError, yes_no

a = b.yes_no(state, "Is it urgent?", max_error=0.05, trace=True)
print(a["trace"]["action"], a["trace"]["reason"])   # why: e.g. abstain, the confidence below the certified threshold

answers = b.decide(state, questions, errors="per_question")
for name, a in answers.items():
    if isinstance(a, QuestionError):                # this question could not be answered; the others are
        print(name, a.code, a.message)

b.decide("", {"receipt": yes_no("Is there a receipt in the picture?")}, files=["photo.jpg"])   # multipart
```

- `trace=True` (every method and `decide`) gives each answer its trace under `"trace"` (`candidates`,
  `probabilities`, `chosen`, `threshold`, `action`, `reason`: [API.md](API.md#response)); the rest of the answer is
  the same as without it. A question skipped by `ask_if` answers `None`; `request` returns the response's own
  `"trace"` by question name, that question's too.
- `errors="per_question"` (every method and `decide`) answers a question the server cannot answer (its type, options,
  `ask_if`, a prompt over the context) with a `QuestionError` in its place, a dict `{"error", "code"}` with `.message`
  and `.code`, and the others as without it. Without it one such question fails the call with `InvalidRequest`, as
  before; a `QuestionError` is an answer, so `fail_open` is not called for it.
- `files=[...]` (`decide` and `request`) sends images and audio as `multipart/form-data` parts instead of base64 in
  the JSON, to a server started with media on, after any `media` the call gives: each file a path, bytes, a binary
  file object or `(one of them, content type)`. The type is the one given, else the file name's, else what its first
  bytes show (PNG, JPEG, GIF, WebP, BMP, TIFF, AVIF, HEIC, HEIF, WAV, FLAC, Ogg, MP3; `basal_sdk.media_type`); a file of no known
  type raises `ValueError` before any request. The files are read once, so a retry sends the same bytes. The answer
  is that of the same request with base64 `media`.

Without these keywords a call sends and returns what it did before.

### FP8 checkpoints (basal engine)

The `-FP8` repositories are NVIDIA ModelOpt FP8 checkpoints that the basal engine loads natively (the same install as
above; GPU with FP8, sm89+). The CUDA graph engine (`fast`, `fp8`) and `--mode vllm` read them; `eager`, `mps`, `mlx`,
`strix` and `tpu` refuse them at start-up, since they cannot read the checkpoints' scales (serve the bf16 repository
there):

```bash
basal-serve --model Remek/basal-2.0-mini-FP8 --mode fp8 --port 8000
basal-serve --model Remek/basal-2.0-4.5B-FP8 --mode fp8 --template-prefix off --port 8000
basal-serve --model Remek/basal-2.0-max-FP8 --mode fp8 --port 8000
```

In FP8 the batch can change near-tie decisions; `--deterministic` runs every request alone with full FP8
accumulation. With a bf16 model, `--mode fp8` quantises the weights at load time (torchao) instead. FP8 keeps
FlashAttention 2 (no compact batching or template prefix) also where FlashAttention 3 is installed: the FP8 ports were
checked on that path. `--attn fa3` selects FlashAttention 3 anyway: it is 21–26% faster on an H100 (4.5B, 16 clients:
48.6 vs 39.5 decisions/s) but is not the checked path: 3–8% of decisions then differ from the checked rows, mostly near
ties, and accuracy moved by −0.8 to +1.4 points against them on a development sample.

### NVIDIA GPU in a container

The repository's `Dockerfile` builds `basal-serve` with the install above in an image: Python 3.12, torch 2.11.0 and
torchvision 0.26.0 for CUDA 12.8, FlashAttention 3, flash-linear-attention 0.5.2 and `basal-engine[fp8,media]` of the
release, with its other dependencies at the versions of the release's `uv.lock`, the ones CI tests
(`docker/constraints.txt`). Each release's image is published on ghcr.io (`:3` follows the latest 3.x): pull it and
start it with your model.

```bash
docker pull ghcr.io/rkinas/basal-serve:3.0.7
docker run --gpus all -p 8000:8000 -v basal-cache:/home/basal/.cache ghcr.io/rkinas/basal-serve:3.0.7 \
    --model Remek/basal-3.0-mini --mode fast --llama-graph on --template-prefix off
```

The [curl request above](#nvidia-gpu-the-basal-engine-recommended) then works as it is. To build the same image
yourself (no clone needed; the default branch's `Dockerfile` installs the latest release), run
`docker build -t basal-serve https://github.com/rkinas/basal.git` and give `basal-serve` as the image name.

- **It needs** Linux on x86_64, an NVIDIA driver for CUDA 12.8 or newer (`nvidia-smi` shows it top right) and the
  NVIDIA Container Toolkit, which gives `docker run` its `--gpus` flag. A driver too old for CUDA 12.8 stops the start
  with "unsatisfied condition: cuda>=12.8". DGX Spark and B300 need the cu130 build of torch, which this image does
  not have ([HARDWARE.md](HARDWARE.md)).
- **What follows the image name are `basal-serve`'s flags**; without any, the image serves basal-3.0-mini as above.
  The image itself adds `--host 0.0.0.0 --port 8000 --prepared auto --stall-exit on`: in a container the server
  listens on every interface, where `-p` reaches it (basal-serve's own default is 127.0.0.1). `-p 8000:8000`
  publishes the port on every interface of the host: without `--api-keys`, `-p 127.0.0.1:8000:8000` keeps it to
  this machine. With `--stall-exit on`, a
  server whose engine call stalls fails its requests and exits (status 70): start the container with a restart
  policy (`--restart unless-stopped`) so that Docker starts it again
  ([a stalled engine call](SERVING.md#a-stalled-engine-call-30)). Pick another port on the host with `-p 9000:8000`,
  not with `--port`, which would move the server away from the port its health check asks. Other models:
  `--model Remek/basal-omni-pico --mode fast` (flash-linear-attention is in the image),
  `--model Remek/basal-2.0-mini-FP8 --mode fp8`, `--model Remek/basal-omni-1.0-mini --mode eager --media on` for
  images and audio.
- **The volume** at `/home/basal/.cache` keeps what a start downloads and compiles: the models (`HF_HOME`), the
  compiled code of `--mode fast` and the prepared kernels. A new container with the same volume does not download the
  model again, and reuses most of the compiled code. Without `-v`, every container gets a new, empty volume. A host
  directory in its place (`-v ~/basal-cache:/home/basal/.cache`) must be writable by uid 1000, the image's user, or
  add `--user "$(id -u):$(id -g)"` for a directory of your own.
- **Health:** `docker ps` shows `health: starting` until the model is loaded (`GET /health` answers 503 until then)
  and `healthy` once it serves. A first start may take up to 30 minutes (download and compile) before the check
  counts a failure. `GET /health` needs no API key, so the check works with `--api-keys` too.
- **Files from the host:** a model directory with `-v /data/my-model:/models/my-model:ro` and
  `--model /models/my-model`; an API key file with `-v "$PWD/keys.json:/keys.json:ro"` and `--api-keys /keys.json`;
  a token for a private model repository with `-e HF_TOKEN`.
- **Size and start:** the image takes 14.8 GB on disk (4.9 GB compressed, what `docker pull` downloads), most of it
  torch's CUDA libraries. Building it yourself took 12.5 minutes, downloads included, and left 24 GB of build cache
  (`docker builder prune` removes it), so leave about 45 GB free for a build. A first start also downloads the model into the volume
  (basal-3.0-mini: 9.5 GB; basal-2.0-4.5B: about 19 GB, its `think/` weights included) and, in `--mode fast`,
  compiles it. A later start with the same volume skips the download and most of the compiling. Measured with the
  image (basal-2.0-4.5B with `--mode fast --template-prefix off`, an RTX PRO 6000 Blackwell, the model already
  downloaded, basal 3.0 development tree, 8 Nov 2026): ready in 265 s with a new volume and in 138 s at the next start
  with it, and `healthy` in `docker ps` a second or two later; the volume then held 54 MB of compiled code.
- **Not in the image:** vLLM, SGLang, llama.cpp and MLX (their sections below).

### vLLM or SGLang with bf16 weights

```bash
# vLLM brings its own torch: a separate environment. vLLM 0.31 brings torch built for CUDA 13.0: NVIDIA driver >= 580
uv venv --python 3.12 --allow-existing ~/basal-vllm && source ~/basal-vllm/bin/activate
uv pip install "basal-engine[vllm]"
basal-serve --model Remek/basal-2.0-4.5B --mode vllm --port 8000          # --max-len 32768 for long documents

# SGLang (own environment; its kernels need a CUDA 12.9+ toolkit; it also brings torch for CUDA 13.0: driver >= 580)
uv venv --python 3.12 --allow-existing ~/basal-sglang && source ~/basal-sglang/bin/activate
uv pip install --prerelease=allow "sglang[srt]==0.5.21"
uv pip install --no-deps "basal-engine"
uv pip install "basal-sdk==3.0.7"   # the Python client (basal.client, presets, adapters) at the engine's version
uv pip install starlette uvicorn httpx accelerate safetensors   # if missing
basal-serve --model Remek/basal-2.0-4.5B --mode sglang --port 8000
```

The basal server, API and calibration stay the same; the backend reads the option codes' log-probabilities (vLLM up
to 255 codes, see [FORMATS.md](FORMATS.md#engines-and-the-number-of-options)). A per-engine calibration file
(`CALIBRATION.<mode>.json`) is used when a model ships one, else `CALIBRATION.json`. The basal-2.0 release numbers
were measured with the basal engine, not with these backends; their agreement with the basal engine was measured on
basal-1.5 ([QUANTIZATION.md](QUANTIZATION.md)).

### Apple Silicon (MLX)

```bash
uv python install cpython-3.12-macos-aarch64-none
uv venv --python cpython-3.12-macos-aarch64-none --allow-existing ~/basal-mlx && source ~/basal-mlx/bin/activate
uv pip install "basal-engine[mlx]"
basal-serve --model Remek/basal-2.0-4.5B-MLX-8bit --mode mlx --port 8000
```

- **The native arm64 Python.** `uv venv --python 3.12` can take an x86_64 Python that runs under Rosetta, and there
  torch has no build and the `mlx` extra installs nothing; the full name asks uv for the arm64 build. `uname -m`
  prints `arm64` in a terminal that does not run under Rosetta (`x86_64` under Rosetta). An environment made with an
  x86_64 Python keeps its packages under `--allow-existing`, though its interpreter becomes arm64: the line after
  replaces basal's own, but any other stays x86_64 and fails to import. If
  `grep -l x86_64 ~/basal-mlx/lib/python3*/site-packages/*.dist-info/WHEEL` lists any, make the environment once with
  `--clear` in place of `--allow-existing` (not in the line itself: it would also empty an environment that is right,
  with anything else installed into it).

The request and response are the same as above. `-MLX-8bit` holds affine 8-bit decoder weights; the token embeddings
and the output head stay in bf16, because the decision is read from the output head. The state of a request is
computed once into a KV cache shared by all its questions. With `basal-engine[mlx]` installed, `mlx` is the default mode
on a Mac; `--mode mlx` also loads a bf16 model directory, and `--mode mps` runs the PyTorch engine on the Mac's GPU
instead ([HARDWARE.md](HARDWARE.md#apple-silicon)). With torch before 2.14.1, `--mode mps` and `eager` keep basal-omni
mini's per-layer embedding table in host memory: MPS there reads part of it as zeros
([OMNI.md](OMNI.md)). How the ports work: [PORTS.md](PORTS.md).

basal-omni on a Mac uses its own repositories:

```bash
basal-serve --model Remek/basal-omni-1.0-mini-MLX --mode mlx --port 8000   # the 8-bit port of basal-omni-1.0-mini
basal-serve --model Remek/basal-omni-pico --mode mlx --port 8000           # pico: its bf16 repository, float32 compute
```

- **basal-omni ports are named `-MLX`** (8-bit, with their own `CALIBRATION.mlx.json`): `basal-omni-1.0-mini-MLX`,
  `basal-omni-1.0-max-MLX`, `basal-omni-1.1-max-MLX`. basal-omni-1.0-mini-MLX took 8.4 GB of MLX memory at its peak on
  a 24 GB Apple M4 Pro (8 Nov 2026, basal 3.0 development tree `ee919dc`); the bf16 weights of basal-omni-1.0-mini are
  15 GB, and on a 24 GB Mac its longest prompts run out of GPU memory, so use the port there
  ([OMNI.md](OMNI.md#gguf-llamacpp-ollama-and-mlx-text)).
- **basal-omni-pico has no MLX port**: `--mode mlx` reads its bf16 repository and computes in float32, 3.8 GB at its
  peak on the same Mac and tree ([QUANTIZATION.md](QUANTIZATION.md#mlx-apple-silicon)).
- Speed and agreement with CUDA on that Mac: [HARDWARE.md](HARDWARE.md#basal-omni-on-apple-silicon-mlx-apple-m4-pro-24-gb).

### Ollama and llama.cpp (GGUF)

The basal server runs in front of Ollama or llama.cpp: it renders basal's own prompt, sends it raw and reads the
log-probabilities of the option codes of one generated token. Ollama 0.12.11 or newer:

```bash
# On a Mac, the native arm64 Python (Apple Silicon (MLX) above) in place of the next line:
#   uv python install cpython-3.12-macos-aarch64-none
#   uv venv --python cpython-3.12-macos-aarch64-none --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv venv --python 3.12 --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv pip install "basal-engine"   # also installs the hf CLI
hf download Remek/basal-2.0-4.5B-GGUF --local-dir basal-2.0-4.5B-GGUF
cd basal-2.0-4.5B-GGUF && ollama create basal-2.0-4.5b:q8_0 -f Modelfile.Q8_0 && cd ..
basal-serve --model ./basal-2.0-4.5B-GGUF --mode ollama --ollama-model basal-2.0-4.5b:q8_0 --port 8000
```

`--model` points at the downloaded folder for the tokenizer, chat template and calibration files; Ollama serves the
weights. Ollama returns at most 20 log-probabilities per position, so questions with more than 20 options need
llama.cpp. The llama.cpp server takes the engine's token ids directly:

```bash
llama-server -m basal-2.0-4.5B-GGUF/basal-2.0-4.5B-Q8_0.gguf -c 4096 --port 8080
basal-serve --model ./basal-2.0-4.5B-GGUF --mode llamacpp --llamacpp-url http://127.0.0.1:8080 --port 8000
```

Without a separate server, `--mode gguf` loads the file in process through llama-cpp-python (Metal, CUDA or CPU; for
CUDA build it first, see [GGUF.md](GGUF.md)):

```bash
uv pip install "basal-engine[gguf]"
basal-serve --model ./basal-2.0-4.5B-GGUF --mode gguf --gguf basal-2.0-4.5B-GGUF/basal-2.0-4.5B-Q8_0.gguf --port 8000
```

`--mode gguf` loads `CALIBRATION.gguf.json` when the folder ships one; the basal-2.0 `-GGUF` folders do not, so it uses
`CALIBRATION.json` (the bf16 fit); add `--calibration basal-2.0-4.5B-GGUF/CALIBRATION.llamacpp.json` to use the
llama.cpp fit. Context: Ollama mode reads at most 4,096 tokens per prompt (basal sends `num_ctx` 4096, which
overrides the Modelfile) and llama.cpp mode reads `llama-server -c`; longer states are cut in the middle
(`usage.truncated`). For long documents use `llama-server -c 32768` or `--mode gguf`.

Quantisations: `Q8_0` (recommended) and `Q5_K_M` (smaller). Requests of one state are sent one after another, so the
prompt cache of Ollama / llama.cpp computes the state once; `--http-parallel N` (with `OLLAMA_NUM_PARALLEL` /
`llama-server -np`) serves concurrent clients. GGUF is the slow path for batches: it is for desktops and laptops, not
servers. Details: [PORTS.md](PORTS.md), [GGUF.md](GGUF.md). Other GGUF files with the same tokenizer fix (other
quantisations, basal-1.0): `basal-export-gguf` ([GGUF.md](GGUF.md#convert-yourself)).

### LM Studio (GGUF as a decision model)

LM Studio serves a basal GGUF file as a decision model: its own `POST /v1/systemone` takes the request shape of
`basal-serve`, and `POST /v1/decisions` the one of OpenAI's Decisions API (`client.decisions.create` of the OpenAI
Python SDK works against it). LM Studio renders basal's prompt and reads the calibrated option probabilities itself,
with no `basal-serve` in front. Requirements:

- **LM Studio 0.4.26 or newer with the llama.cpp engine 2.65.1 or newer** (`lms runtime get llama.cpp`). Headless:
  `llmster` 0.0.26 or newer, at the time of writing on the beta channel (`lms daemon update --beta`); 0.0.25 has no
  `/v1/systemone`.
- **A GGUF file with basal's decision metadata.** `basal-export-gguf --systemone` adds it to a copy of a `-GGUF` file;
  the weights are not touched. Prompt-format-2 models only (basal-2.0, basal-omni); checked with basal-2.0-4.5B and
  basal-omni-pico.
- **Not the MLX ports:** LM Studio's MLX engine does not serve decision models. On a Mac, load the GGUF file (LM Studio
  runs it with Metal), or use the `-MLX-8bit` ports with `basal-serve --mode mlx`.

```bash
uv pip install "basal-engine[gguf-export]"
hf download Remek/basal-2.0-4.5B-GGUF --local-dir basal-2.0-4.5B-GGUF
basal-export-gguf ./basal-2.0-4.5B-GGUF lmstudio/basal-2.0-4.5B-Q8_0.gguf \
    --gguf basal-2.0-4.5B-GGUF/basal-2.0-4.5B-Q8_0.gguf --systemone
lms import -y --user-repo local/basal-2.0-4.5B-decision lmstudio/basal-2.0-4.5B-Q8_0.gguf
lms load basal-2.0-4.5b-decision -y --identifier basal -c 16384
curl http://127.0.0.1:1234/v1/systemone -H "Content-Type: application/json" -d '{"model": "basal",
  "state": "I was charged twice for order 4471.", "questions": {"dept": {"type": "choice",
  "instructions": "Which team?", "criteria": {"billing": null, "shipping": null, "technical": null}}}}'
```

`GET /api/v0/models` lists the file with `"type": "decision"`. What LM Studio serves, and what stays with
`basal-serve`:

- **choice** (2 to 26 options), **noul** (yes/no) and **score** (2 to 10 levels) only, the System One types;
  `/v1/decisions` maps predicate to noul. Each question is read once (one option order), the option keys shown, Polish
  or English picked from the text as `basal-serve` does. A question with more than 26 options gets an HTTP error
  (llama.cpp codes options 27+ differently from basal); `basal-serve --mode gguf` takes up to 255.
- **Calibrated with the temperatures written into the file**, per question type and option count as in
  `basal-serve`, from the calibration file the tool names when it writes the file: `CALIBRATION.llamacpp.json`, else
  `CALIBRATION.gguf.json`, else `CALIBRATION.json` (basal-2.0-4.5B: `CALIBRATION.llamacpp.json`, basal-omni-pico:
  `CALIBRATION.gguf.json`). Nothing else of basal's calibration: no certified thresholds, `coverage` or `max_error`.
- **Not in LM Studio:** `act`, `multi`, `tool`, `ask_if`, `option_keys: "hide"`, more than one option order,
  images. Run `basal-serve --mode gguf` (or `--mode llamacpp`) on the same file for those.
- **A 30-second limit per request:** LM Studio stops a `/v1/systemone` request after 30 s with HTTP 504. On an Apple
  M4 Pro the 4.5B reads about 400 prompt tokens per second, so a long state with several questions can hit it. Split
  long states, or send fewer questions per request; for long documents use `basal-serve --mode gguf` on the same file,
  which has no such limit. In our check none of the 306 requests hit it on an otherwise idle M4 Pro; the 5 that
  did ran while macOS's background media analysis was busy.
- **The same answers as `basal-serve`:** LM Studio 0.4.26 (llama.cpp engine 2.65.1) against `basal-serve --mode gguf`
  on the same files, Apple M4 Pro, 620 questions per model (synthetic, Polish and English, states up to ~2,000
  tokens): the prompts are identical token for token; basal-omni-pico 620 of 620 answered, the same top answer on all,
  probabilities within 0.0013; basal-2.0-4.5B 607 of 620 answered (13 questions in 5 long requests stopped at the
  30-second limit), the same top answer on all 607, probabilities within 0.0041. LM Studio's `/v1/decisions`
  renders the same prompt as its `/v1/systemone`; the probabilities agree within LM Studio's own run-to-run variation
  (max 0.0014; two identical calls differ by up to 0.0008).

For your own calibration, fit it with `basal-calibrate` on the same file (`--model ./basal-2.0-4.5B-GGUF --mode gguf
--gguf <file>`) and write it into a new copy with `--systemone --calibration CALIBRATION.custom.json`. Details of the
metadata: [GGUF.md](GGUF.md#decision-metadata-for-lm-studio-and-llama-server---systemone).

### Google TPU (experimental, community-maintained)

`--mode tpu` runs the bf16 weights in JAX / XLA on one TPU chip (measured on a v5e-1, the Colab TPU runtime), with
the same SOAM packing, option codes, calibration and API as the basal engine. basal-2.0-mini and basal-2.0 (4.5B) fit
one 16 GB v5e chip; basal-2.0-max (11B) does not. Install a CPU build of torch (the tokenizer and the chat template
use transformers), then the `tpu` extra (JAX and libtpu from PyPI; Python 3.12 or newer):

```bash
uv venv --python 3.12 --allow-existing ~/basal-tpu && source ~/basal-tpu/bin/activate
uv pip install "torch>=2.11,<2.15" --index-url https://download.pytorch.org/whl/cpu
uv pip install "basal-engine[tpu]"   # 2.2.0: the first release with --mode tpu
basal-serve --model Remek/basal-2.0-4.5B --port 8000   # --mode tpu is the default on a TPU VM
```

- The server compiles one XLA program per shape before it accepts requests (3–5 minutes; cached in
  `~/.cache/basal/jax`, or `$JAX_COMPILATION_CACHE_DIR`, for the next start).
- `--max-len` (default 4,096 tokens) is the longest prompt; longer states are cut or refused (`--context-overflow`).
  Above 3,072 tokens the attention runs in blocks, so long documents fit (basal-2.0 up to its 32k context).
- On a Colab TPU runtime, install into the system Python as above and remove the torch add-ons Colab ships for its own
  older torch (`pip uninstall torchvision torchaudio torchcodec torch-xla`): transformers fails to import next to them.
  [`notebooks/tpu.ipynb`](../notebooks/tpu.ipynb) does all of this and runs the examples and benchmarks.
- Not on TPU: evidence spans (they need the PyTorch model), `--media`, early exit and quantisation.
  Measurements: [HARDWARE.md](HARDWARE.md#google-tpu-experimental-community-maintained).

### CPU

`basal-serve --model Remek/basal-2.0-mini --mode eager --device cpu` runs everywhere, for tests and low volumes.
Requests with several questions or option orders over one state (`multi`, `--orders 2`) run faster with
`--mode mps --device cpu`: the packed engine computes the state once, where `eager` computes it once per prompt
(basal-2.0-mini, `--dtype float32`, a 6-core Zen 2: 838 s -> 88 s on three multi-question requests, 75 of 75 top answers the
same; single questions take as long as in `eager`).

### Images and audio: basal-omni (experimental)

Install the `media` extra (pillow, soundfile, scipy, torchvision) and serve a basal-omni model in `eager` mode with
`--media on`. torchvision must be the build of the installed torch (the same CUDA), which no version in the extra can
name: install the pair together from torch's index, as in the second line, and the extra then keeps it. A torchvision of
another build fails at load ("operator torchvision::nms does not exist").

```bash
uv venv --python 3.12 --allow-existing ~/basal-env && source ~/basal-env/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "basal-engine[media]"
basal-serve --model Remek/basal-omni-1.0-mini --mode eager --media on --port 8000   # or Remek/basal-omni-1.0-max
```

A request may then carry images and audio with its state; they go where the state text goes, before it:

```bash
IMG=$(base64 < paragon.jpg | tr -d '\n')
curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
  "state": "", "lang": "pl",
  "media": [{"type": "image", "data": "'"$IMG"'"}],
  "questions": {
    "card": {"type": "noul", "instructions": "Czy zapłacono kartą?"},
    "vat":  {"type": "choice", "instructions": "Jaka jest najwyższa stawka VAT na paragonie?",
             "criteria": {"23": "23%", "8": "8%", "5": "5%", "0": "0% lub zwolniony"}}}}'
```

- Images: JPEG (an MPO phone photo as its photo), PNG, WebP, GIF, BMP, TIFF, AVIF or HEIF, where Pillow reads them;
  since 3.0.5 the other formats Pillow knows (EPS, DDS, ICO, PSD, TGA, PPM, ...) are refused with a 422 that lists
  these. One frame (an animated GIF, PNG or WebP, or a multi-page TIFF, is refused); the EXIF orientation is applied, a transparent image is put on white, and an image is kept at most 4,096 px a side.
  `"detail": "high"` reads small print (1,120 image tokens instead of 280; slower).
  Audio: WAV, FLAC, OGG or MP3, at a sample rate of 800 to 384,000 Hz (3.0.5: others get a 422), at most 30 s a clip (a longer clip is refused after reading 30 s of it). At most 8
  items and 20 MB each per request.
- Answers carry `"calibration": "text"`: temperatures from the calibration file apply (media decisions in
  `basal-calibrate` contribute to temperature fitting only), while certified thresholds (`max_error`) and conformal
  answer sets (`coverage`) apply to text requests only (media requests abstain/defer under `max_error` and return all
  options under `coverage`). Text requests to the same server take the usual text path.
- Details, memory and what the engine does differently for Gemma 4: [OMNI.md](OMNI.md). Media results:
  the model cards.
