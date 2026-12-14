# Edge serving (`--mode edge` and 6–8 GB GPUs)

`basal-serve --mode edge` runs the two-way Gemma 4 edge models (`basal-omni-2.0-nano` / E2B and `basal-omni-2.0-mini` /
E4B) from GGUF files on CPUs, Apple Silicon, Vulkan GPUs, and 6–8 GB NVIDIA GPUs through a native ggml runtime. On
6–8 GB NVIDIA GPUs you can also run the PyTorch CUDA engine directly with `--table-offload`.

## What edge is

Stock `llama.cpp` (`--mode gguf`) reads prompts one way (causally). Two-way Gemma 4 models were trained so global
attention layers read the whole prompt in both directions — letting the state see the question and options — while
sliding-window layers stay causal. Running those models one way drops accuracy by ~3 percentage points ([below](#the-four-tiers-and-two-way-gain)).

The native `--mode edge` runtime is built specifically for decision scoring:

- **Exact two-way reading.** Global layers attend bidirectionally up to 4,096 tokens and switch to causal one-way
  attention above 4,096 tokens (up to 8,192), matching `basal-serve --mode eager`. Sliding-window layers stay causal.
- **One forward per decision.** Decisions have no autoregressive decode loop and keep no KV cache across requests.
  Compatible short CPU prompts can be packed back to back up to `--edge-batch-tokens`.
- **Answer row only after the last KV-producing layer.** Gemma 4 E2B shares keys and values across its last 20 of 35
  layers; E4B shares them across its last 18 of 42 layers. Only the final readout row runs through those shared layers.
- **Host-resident tables.** The token embedding, per-layer embedding (PLE), and output head tables stay memory-mapped
  on the host. Only the rows for a prompt's tokens and option codes enter compute memory.

## Which file, which path

| Hardware | Recommended path | Recommended file | Measured speed and memory |
|---|---|---|---|
| Intel / AMD laptop (AVX2) | `--mode edge --edge-device cpu` (`BASAL_EDGE_PREFILL=ggml`, default) | `nano-tier2` (low RAM) or `nano-tier1` | 8 cores of an Intel Xeon Platinum 8460Y+ forced to AVX2, 256 tokens: `nano` Q8_0 `705 ms` (`2,894 MiB` RSS), `nano-tier1` `767 ms`; `nano-f16` with `BASAL_EDGE_PREFILL=avx2-f16` `641 ms` (`4,621 MiB` RSS). |
| Intel server (AMX-BF16) | `--mode edge --edge-device cpu` with `BASAL_EDGE_PREFILL=amx-bf16` | `nano-tier1` / `nano-tier2` or `mini-tier1` / `mini-tier2` | Intel Xeon Platinum 8460Y+, 8 physical cores, 256 tokens: `nano-tier1` `151 ms` (`2,706 MiB` RSS), `nano-tier2` `130 ms` (`2,229 MiB` RSS), `mini-tier1` `340 ms` (`6,517 MiB` RSS), `mini-tier2` `342 ms` (`5,687 MiB` RSS). |
| Mac (Apple Silicon) | `--mode edge --edge-device metal` (`auto` selects Metal on macOS arm64) | `nano-tier1` / `nano-tier2` or `mini-tier1` / `mini-tier2` | Apple M4 Pro 24 GiB, 256 tokens, batch 1: `nano-tier1` `59.8 ms` (`4,263 MiB` RSS), `nano-tier2` `59.8 ms` (`3,553 MiB` RSS), `mini-tier1` `200.9 ms` (`9,324 MiB` RSS), `mini-tier2` `200.6 ms` (`7,400 MiB` RSS). On Mac CPU (`--edge-device cpu`), use `Q8_0` / `tier1` / `tier2`, not `F16`. |
| NVIDIA 6–8 GB GPU (PyTorch engine) | `nano`: `--mode fast-nocompile` or `--mode fast` with `--table-offload auto`<br>`mini`: `--mode int8 --table-offload auto` (1×128 row-block W8A16 int8, BF16 activations) | Standard safetensors checkpoint (no GGUF needed) | NVIDIA H100 80 GB capped via `set_per_process_memory_fraction` (`n=2,052` incl. 4k two-way): `nano` bf16 `fast-nocompile` @ `6.0 GiB` cap: `5.49 GiB` peak reserved, `11.4 ms` p50, `149.1 dec/s`; `mini` W8A16 `int8` @ `6.0 GiB` cap: `5.91 GiB` peak reserved (`24.7 ms` p50), @ `8.0 GiB` cap: `6.15 GiB` peak reserved (`24.7 ms` p50, `51.4 dec/s`). |
| NVIDIA 6–8 GB GPU (native edge) | `--mode edge --edge-device cuda` with `basal-edge-cuda` and `--edge-gpu-mb` | `nano-tier1` / `nano-f16` or `mini-tier1` / `mini-tier2` / `mini` Q8_0 | NVIDIA H100 80 GB at 4,096-token capacity: `nano` F16 and `mini` Q8_0 fit a `6,144 MiB` `--edge-gpu-mb` budget; `mini` F16 exceeds `8,192 MiB`. |
| Vulkan GPU (Linux / Windows) | `--mode edge --edge-device vulkan` (`auto` selects Vulkan when built and present) | `nano-tier1` / `nano-tier2` or `mini-tier1` / `mini-tier2` | Uses host-mapped tables and caps device memory with `--edge-gpu-mb`. |

Laptop clock speeds, cache sizes, and memory bandwidth will differ from the Xeon Platinum 8460Y+ AVX2 rows above.

## Install

Install the engine with the `edge` extra to pull the matching `basal-edge` native wheel (CPU + Vulkan on Linux and
Windows; CPU + embedded Metal on macOS arm64):

```bash
pip install "basal-engine[edge]"
```

For native CUDA execution on Linux x86_64 (`--mode edge --edge-device cuda`), also install the CUDA 12 add-on wheel
alongside a compatible NVIDIA driver:

```bash
pip install basal-edge-cuda
```

`basal-edge-cuda` depends on `basal-edge`, `nvidia-cuda-runtime-cu12`, and `nvidia-cublas-cu12`, and places
`libggml-cuda.so` next to the base runtime library.

The wheel ships native libraries only — no model weights. Keep the model folder (`--model`) for its tokenizer,
`config.json`, `basal.json`, and calibration; `--gguf` supplies the weights.

## Usage

### Serving with `--mode edge`

```bash
basal-serve --mode edge \
  --model ./basal-omni-2.0-nano \
  --gguf ./nano-tier1.gguf \
  --edge-device auto \
  --edge-threads 0 \
  --edge-gpu-mb 0 \
  --edge-batch-tokens 8192 \
  --port 8000
```

Flags of `--mode edge`:

- `--gguf <file.gguf>`: GGUF weight file (required).
- `--edge-device auto|cpu|vulkan|cuda|metal`: where the native forward runs (`auto` selects an available GPU backend
  built into the wheel, else `cpu`).
- `--edge-threads N`: CPU worker threads (`0`, default, uses physical cores and prefers one NUMA node on Linux).
- `--edge-gpu-mb N`: GPU memory budget in MiB (`0`, default, uncapped). Start-up checks transformer weights, the graph
  arena at the largest supported prompt, and a driver reserve (`896 MiB` on CUDA, `384 MiB` otherwise) against the
  smaller of free VRAM and `--edge-gpu-mb`, refusing start-up if the plan does not fit.
- `--edge-batch-tokens N`: maximum packed prompt tokens per native forward (default `8192`).

### CPU prefill selection (`BASAL_EDGE_PREFILL`)

Set `BASAL_EDGE_PREFILL` before start-up to control CPU prefill kernels:

- `auto` *(default)*: on Linux x86_64, selects `amx-bf16` when the AMX backend is active, the OS grants tile
  permission, and every transformer matrix (including per-layer projections and readout layers, excluding host-mapped
  token/PLE/head tables) is F16 or BF16. All other configurations use `ggml`.
- `amx-bf16`: forces AMX BF16 prefill on supported CPUs, including mixed `tier1` and `tier2` GGUF files. Aligned F16,
  BF16, and Q8_0 prefill matrices are packed into BF16 panels at load with fp32 accumulation; Q5_K/Q6_K weights, short
  prompts, and readout rows stay on `ggml`. Consecutive prompts of matching padded length (32–480 tokens) share
  projection and MLP matrix multiplies automatically.
- `avx2-f16`: on x86_64 CPUs with AVX2, FMA, and F16C, packs F16 prefill matrices into 16-output tiles (6-token tiles,
  fp32 activations and accumulation). Prompts under 32 tokens and readout layers stay on `ggml`. Rejects non-F16
  prefill weights (use `ggml` for Q8_0 and mixed tiers).
- `ggml`: forces ggml's own CPU kernels (x86_64 wheels build with tiled llamafile matmul enabled).

Example on an Intel AMX server with a mixed tier file:

```bash
BASAL_EDGE_PREFILL=amx-bf16 basal-serve --mode edge \
  --model ./basal-omni-2.0-mini --gguf ./mini-tier2.gguf --edge-device cpu
```

### Serving 6–8 GB NVIDIA GPUs with `--table-offload`

The PyTorch engine supports `--table-offload off|on|auto` on Gemma 4 (`--mode eager`, `fast`, `fast-nocompile`, `fp8`,
`int8`). With `--table-offload auto`, cards with `<= 10 GiB` effective VRAM keep the PLE table, token embeddings, and
tied output head in pinned host memory and fetch only the requested option-code rows onto the GPU.

```bash
# Nano (bf16 decoder blocks, ~3.6 GiB loaded, fits 6 GB with CUDA graphs)
basal-serve --model ./basal-omni-2.0-nano --mode fast-nocompile --table-offload auto

# Mini (1x128 row-block W8A16 int8 weights + bf16 activations, ~4.0 GiB loaded, fits 6-8 GB)
basal-serve --model ./basal-omni-2.0-mini --mode int8 --table-offload auto
```

On `mini` with `table_offload` enabled, `--mode int8` automatically selects weight-only 1×128 row-block int8 with
native BF16 activations (zero activation quantization error; runs on Turing `sm_75` through Blackwell `sm_120`).
`basal-omni-1.0-ultra` keeps its calibrated 128×128 W8A8 `--mode int8` path unchanged.

### Benchmarking with `basal-bench`

Pass `edge@<file.gguf>` to `basal-bench` to compare latency and parity against an eager reference:

```bash
BASAL_DEVICE=cpu BASAL_EDGE_DEVICE=cpu BASAL_EDGE_THREADS=8 \
  basal-bench --model ./basal-omni-2.0-nano \
  --modes eager-fp32 edge@./nano-tier1.gguf --n 44
```

`basal-bench` honors `BASAL_EDGE_DEVICE` (`auto`, `cpu`, `vulkan`, `cuda`, `metal`) and `BASAL_EDGE_THREADS`.

## The four tiers and two-way gain

All four tiers are built from the F16 GGUF using a two-way importance matrix calibrated on 460 non-test prompts
([`tools/edge/imatrix_twoway.py`](../tools/edge/imatrix_twoway.py)) and per-tier recipes in
[`tools/edge/recipes/`](../tools/edge/recipes/). The PLE lookup table compresses to `IQ4_XS` with negligible quality
loss (`-1.16 GiB` on nano, `-1.39 GiB` on mini), while KV-producing layers and sensitive attention projections stay at
`Q8_0` or `F16`.

Verified on an NVIDIA H100 80 GB (`fp32`, batch size 1) over all 2,052 public parity decisions (44 bundled examples,
2,000 `LocalLLaMA/typed-decisions` test decisions, and 8 long-context / multi-option synthetic prompts; `n=2,045` gold):

| Tier | Disk | Resident blocks | Recipe summary | vs BF16: top / margin >= 0.20 / mean \|dp\| / acc delta | vs FP32: top / margin >= 0.20 / mean \|dp\| / cos |
|---|---:|---:|---|---|---|
| `nano-tier1` | `3.57 GiB` | `2.00 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v,o}` `F16` | `99.37%` / **100.00%** / `0.00818` / `+0.10 pt` | `99.46%` / **100.00%** / `0.00704` / `0.99980` |
| `nano-tier2` | `3.13 GiB` | `1.65 GiB` | `nano-tier1` + `tok` `Q6_K` + `blk.15..34` FFN `Q5_K`/`Q6_K` | `99.27%` / **100.00%** / `0.01081` / `-0.10 pt` | `99.17%` / **100.00%** / `0.00969` / `0.99945` |
| `mini-tier1` | `6.54 GiB` | `4.47 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{q,k,v,o}` `F16` | `99.61%` / **100.00%** / `0.00592` / `-0.05 pt` | `99.61%` / **100.00%** / `0.00497` / `0.99955` |
| `mini-tier2` | `5.60 GiB` | `3.53 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v}` `F16`, `blk.24..41` FFN `Q5_K` | `99.56%` / **100.00%** / `0.00701` / `+0.20 pt` | `99.46%` / **100.00%** / `0.00621` / `0.99894` |

Every tier hits **100.00%** top-choice agreement at margin >= 0.20 against both BF16 and FP32, with gold accuracy
within the paired 95% CI of BF16 on every slice. On native runs of all four tiers (Intel Xeon Platinum 8460Y+ on
AMX-BF16 and AVX-512 VNNI; Apple M4 Pro on Metal), all 44 bundled decisions matched both FP32 and BF16 top choices
(44/44), with Metal bundled probability errors (`0.00659` / `0.00800` / `0.00120` / `0.00141`) matching the table
above.

### Two-way vs one-way gain

Reading these models two-way instead of causally adds **+3.0 percentage points** of gold accuracy on the 2,045-decision
public gold set (NVIDIA H100 80 GB, FP32):

- **nano (E2B)**: `63.03% -> 66.11%` (**`+3.08 pt`**, 95% CI `[+1.42, +4.71]`; one-way agrees on only `84.50%` of top
  answers and shifts probabilities by `0.1597` mean `|dp|`).
- **mini (E4B)**: `69.39% -> 72.37%` (**`+2.98 pt`**, 95% CI `[+1.30, +4.82]`; one-way agrees on only `83.28%` of top
  answers and shifts probabilities by `0.1554` mean `|dp|`).

Evaluating the exact same four GGUF files through stock one-way `llama.cpp` on 200 stratified gold decisions (44
bundled + 39 from each of the 4 `LocalLLaMA/typed-decisions` workflows, Linux x86_64 CPU) confirms the same gap:
one-way shifts probabilities by `0.132–0.149` mean `|dp|` (12×–25× larger than tier quantization error) and loses
`2.0–2.5` points on `nano-tier1`/`nano-tier2` and `5.5–6.0` points on `mini-tier1`/`mini-tier2` (stock one-way F16
matched PyTorch causal FP32 on 200/200 decisions with `0.00013–0.00016` mean `|dp|`).

## Limits

- **Windows has not yet been run end to end.** The Windows x64 CPU + Vulkan wheel build is wired in CI, not yet
  measured on a Windows host.
- **No physical 6 GB or 8 GB NVIDIA card has been measured yet.** The 6 GB and 8 GB CUDA numbers above were measured on
  an NVIDIA H100 80 GB under a process memory cap (`torch.cuda.set_per_process_memory_fraction` and `--edge-gpu-mb`).
  Real consumer cards will have different latency and bandwidth.
- **`mini` (E4B) on a laptop CPU is slow.** Eight AVX2 cores on a Xeon Platinum 8460Y+ take `2.4–2.8 s` for one
  256-token decision; use `nano` on laptop CPUs or run `mini` on AMX, Metal, Vulkan, or CUDA.
- **`F16` on a Mac's CPU is slower than PyTorch.** On Apple Silicon, use Metal (`--edge-device auto` or `metal`), or
  use `Q8_0` / `tier1` / `tier2` if running on CPU.
