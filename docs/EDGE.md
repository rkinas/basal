# Edge serving (`--mode edge` and 6–8 GB GPUs)

`basal-serve --mode edge` runs the two-way Gemma 4 edge models (`basal-omni-2.0-nano` / E2B and `basal-omni-2.0-mini` /
E4B) from GGUF files on CPUs, Apple Silicon, Vulkan GPUs, and 6–8 GB NVIDIA GPUs through a native ggml runtime. On
6–8 GB NVIDIA GPUs you can also run the PyTorch CUDA engine directly with `--table-offload`.

File names below (`nano-tier1.gguf`, `mini-tier2.gguf`, etc.) are placeholders; final repository and file names have
not been chosen yet.

## What edge is

Stock `llama.cpp` (`--mode gguf`) reads prompts one way (causally). Two-way Gemma 4 models were trained so global
attention layers read the whole prompt in both directions — letting the state see the question and options — while
sliding-window layers stay causal. Running those models one way drops accuracy by ~3 percentage points
([below](#two-way-vs-one-way-gain)).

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

| Hardware | Recommended path | Recommended file | Verified speed and memory |
|---|---|---|---|
| Intel / AMD laptop (AVX2) | `--mode edge --edge-device cpu` with `BASAL_EDGE_PREFILL=avx2-f16` | `nano` F16 (exact; keep F16 on laptops while an AVX2 W8A16 path is being built) | Intel Xeon Platinum 8460Y+ forced to AVX2, 8 physical cores, 256 tokens: `nano` F16 (`avx2-f16`) `641 ms`, `4.6 GiB` RSS (`2,052/2,052` vs fp32). |
| Intel server (AMX) | `--mode edge --edge-device cpu` (`BASAL_EDGE_PREFILL=auto`) | `nano` F16 or `mini` F16 (`auto` selects `amx-bf16`); `nano-tier1` or `mini-tier1` as a lower-memory option (`auto` selects `amx-w8a16` for `Q8_0 + F16` files) | Intel Xeon Platinum 8460Y+, 8 physical cores (256 / 1,024 / 4,096 tok): `nano` F16 `133 ms` @ 256 tok (`2,050/2,052` vs fp32), `mini` F16 `346 ms` @ 256 tok (`2,049/2,052` vs fp32), 44 bundled examples (best of 3): `7.98 dec/s` vs eager BF16 `5.44 dec/s`; `amx-w8a16`: `nano-tier1` `144 / 749 / 4,105 ms` (`1.66×` BF16 `\|dp\|`), `mini-tier1` `380.8 / 1,814.1 / 9,207.5 ms` (`1.62×` BF16 `\|dp\|`, `1,883/1,883` m>=0.20). |
| Mac (Apple Silicon) | `--mode edge --edge-device metal` (`auto` selects Metal on macOS arm64) | `nano` F16 (`2,051/2,052` vs fp32) or GPU/Metal quantized tiers (`tier1` / `tier2`) | Native Metal parity verified on Apple Silicon (`nano` F16: `2,051/2,052` vs fp32). |
| NVIDIA 6–8 GB GPU — `nano` | **Dedicated card:** PyTorch `--mode fast-nocompile --table-offload auto` (fastest, exact BF16)<br>**Shared / under 6 GB:** `--mode edge --edge-device cuda` with `basal-edge-cuda` (~half the memory) | Standard safetensors checkpoint for PyTorch; `nano-tier1` / `nano-tier2` (or `nano` F16) for edge | NVIDIA H100 80 GB under a 6 GiB cap (matched 400×5 public `typed-decisions` HTTP traffic, 4 / 16 clients, compressed PLE/token uploads): PyTorch `fast-nocompile --table-offload auto` `146.7 / 161.0 dec/s` (peak `~6.06 GiB`) vs edge `nano-tier1` `124.3 / 127.0 dec/s` and `nano-tier2` `128.7 / 131.6 dec/s` (`nano-tier2` peak `3,019 MiB` at 4,352 tok). |
| NVIDIA 6–8 GB GPU — `mini` | **First choice:** `--mode edge --edge-device cuda` with `basal-edge-cuda` (~2× faster than PyTorch W8A16, ~1.2 GiB headroom)<br>**Second choice:** PyTorch `--mode int8 --table-offload auto` (1×128 W8A16 int8, no GGUF needed) | **6 GB:** `mini-tier2` (recommended first; `6.46 GiB` disk, `3.78 GiB` GPU blocks)<br>**8 GB:** adds `mini-tier1` (`7.30 GiB` disk, `4.47 GiB` GPU blocks)<br>**11 GB+:** `mini` F16 | NVIDIA H100 80 GB under a 6 GiB cap (matched 400×5 public `typed-decisions` HTTP traffic, 4 / 16 clients, compressed PLE/token uploads): edge `mini-tier2` `62.0 / 62.8 dec/s` (peak `5,361 MiB` at 4,352 tok) and `mini-tier1` `62.5 / 63.3 dec/s` (peak `6,063 MiB` at 4,352 tok) vs PyTorch `int8` W8A16 `32.3 / 32.3 dec/s` (`5,831 MiB`). Single-prompt H100 under `--edge-gpu-mb 6144` / `8192` (256 / 1,024 / 4,096 tok): `mini-tier2` `17.5 / 62.8 / 269.6 ms`, `mini-tier1` `17.4 / 67.6 / 314.0 ms`. |
| Vulkan GPU (Linux / Windows) | `--mode edge --edge-device vulkan` (`auto` selects Vulkan when built and present; keeps FP16 / FP32 activations by default) | `nano-tier1` / `nano-tier2` or `mini-tier1` / `mini-tier2` | Uses host-mapped tables, keeps FP16/FP32 activations by default, and caps device memory with `--edge-gpu-mb`. NVIDIA H100 80 GB Vulkan (256 / 1,024 / 4,096 tok): `nano-tier2` `12.9 / 51.7 / 227.8 ms` (peak `2,585 MiB`), `mini-tier1` `24.6 / 87.2 / 371.7 ms` (peak `5,615 MiB`), `mini-tier2` `24.5 / 79.2 / 344.6 ms` (peak `4,912 MiB`). |

Laptop clock speeds, cache sizes, and memory bandwidth will differ from the Xeon Platinum 8460Y+ AVX2 rows above.

## Install

Install the engine with the `edge` extra to pull the matching `basal-edge` native wheel:

```bash
pip install "basal-engine[edge]"
```

Supported platforms for `basal-edge` in 3.0.7:

- **Linux (`x86_64` and `aarch64`):** glibc 2.28+ (`manylinux_2_28`: RHEL 8+, Debian 11+, Ubuntu 20.04+); CPU + Vulkan.
- **macOS:** macOS 14+ on Apple Silicon (`arm64`) only (no Intel Mac support in 3.0.7); CPU + embedded Metal.
- **Windows (`x64`):** MSVC build (CPU AVX2, AVX-VNNI, AVX-512, no AMX; Vulkan packaged, not yet run on a GPU in CI).

For native CUDA execution on Linux `x86_64` (`--mode edge --edge-device cuda`), also install the CUDA 12 add-on wheel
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
  --gguf ./nano-f16.gguf \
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
- `--edge-threads N`: CPU worker threads (`0`, default, uses physical cores and, on Linux, honors process cpuset
  affinity and prefers one NUMA node).
- `--edge-gpu-mb N`: GPU memory budget in MiB (`0`, default, uncapped). Start-up checks transformer weights, the graph
  arena at the largest supported prompt, and a driver reserve (`896 MiB` on CUDA, `384 MiB` otherwise) against the
  smaller of free VRAM and `--edge-gpu-mb`, refusing start-up if the plan does not fit.
- `--edge-batch-tokens N`: maximum packed prompt tokens per native forward (default `8192`).

### CPU prefill selection (`BASAL_EDGE_PREFILL`)

On Linux Intel AMX servers (the custom `amx-bf16` and `amx-w8a16` paths are Linux only), `BASAL_EDGE_PREFILL=auto`
selects **`amx-bf16`** for F16 / BF16 files and **`amx-w8a16`** automatically for `Q8_0 + F16` files (`nano-tier1` and
`mini-tier1`, keeping BF16 activations with no activation quantization loss). On AVX2 laptops and other non-AMX CPUs, use the **F16** files (`BASAL_EDGE_PREFILL=avx2-f16`)
while an AVX2 W8A16 path is being built: ggml's CPU kernels quantize activations for `Q8_0` and K-quant matrix
multiplications, which loses accuracy on CPU. `tier2` files (which use K-quant FFN weights) remain GPU / Metal files.

Set `BASAL_EDGE_PREFILL` before start-up to control CPU prefill kernels:

- `auto` *(default)*: on Linux x86_64 with AMX active and OS tile permission granted, selects `amx-bf16` when every
  transformer matrix (excluding host-mapped token, PLE, and head tables) is F16 or BF16, and selects `amx-w8a16` when
  the transformer matrices are `Q8_0` and `F16` (`nano-tier1` / `mini-tier1`). All other configurations fall back to
  `ggml`.
- `amx-w8a16`: forces AMX W8A16 prefill (on-the-fly `Q8_0` weight dequantization with BF16 activations) on AMX CPUs for
  `Q8_0 + F16` files.
- `avx2-f16`: on x86_64 CPUs with AVX2, FMA, and F16C, packs F16 prefill matrices into 16-output tiles (6-token tiles,
  fp32 activations and accumulation). Prompts under 32 tokens and readout layers stay on `ggml`. Rejects non-F16
  prefill weights.
- `amx-bf16`: forces AMX BF16 prefill on supported CPUs. Intended for F16 / BF16 files; forcing `amx-bf16` on mixed
  quantized files expands `Q8_0` weights into BF16 panels (doubling their memory) and forces prompts to run one at a
  time.
- `ggml`: forces ggml's own CPU kernels (x86_64 wheels build with tiled llamafile matmul enabled).

Example on an AVX2 laptop with the exact F16 file:

```bash
BASAL_EDGE_PREFILL=avx2-f16 basal-serve --mode edge \
  --model ./basal-omni-2.0-nano --gguf ./nano-f16.gguf --edge-device cpu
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
  --modes eager-fp32 edge@./nano-f16.gguf --n 44
```

`basal-bench` honors `BASAL_EDGE_DEVICE` (`auto`, `cpu`, `vulkan`, `cuda`, `metal`) and `BASAL_EDGE_THREADS`.

### Calibration

- **`--mode edge`**: loads `CALIBRATION.edge.json` from the model folder when present (or `--calibration <file>`). If
  `CALIBRATION.edge.json` is absent, the server falls back to `CALIBRATION.json` (fitted on bf16 readouts) and prints
  a start-up note. Use `basal-calibrate` to fit a `CALIBRATION.edge.json` file for exact thresholds, or
  `--no-calibration` to serve uncalibrated.
- **`--mode int8 --table-offload` on `mini`**: resolves to `int8_w8a16` (distinct from 128×128 W8A8 `int8` in both
  the inference signature and calibration engine tag), loads `CALIBRATION.int8_w8a16.json` from the model folder (or
  `--calibration <file>`), and refuses start-up without it unless `--no-calibration` is passed. A calibration file
  fitted on 128×128 W8A8 (`int8`) is not applied to `int8_w8a16` (and vice versa). Fit a `CALIBRATION.int8_w8a16.json`
  file on W8A16 readouts with `basal-calibrate`.

## Exact files (F16) on the native runtime

Full 2,052-decision public parity replay of the F16 GGUF files against the PyTorch FP32 reference (for comparison, the
released PyTorch BF16 engine matches FP32 on `99.71%` (`2,046/2,052`) of `nano` decisions and `99.81%` (`2,048/2,052`)
of `mini` decisions):

| Backend / ISA | Hardware | `nano` F16 vs FP32 | `mini` F16 vs FP32 |
|---|---|---|---|
| AVX2 / AVX-VNNI (`ggml` and `avx2-f16`) | Intel Xeon Platinum 8460Y+, 16 physical cores | `2,052/2,052` (mean `\|dp\|` `0.00014`) | — |
| AMX-BF16 (`auto`) | Intel Xeon Platinum 8460Y+ | `2,050/2,052` | `2,049/2,052` |
| Metal | Apple Silicon | `2,051/2,052` | — |
| CUDA | NVIDIA H100 80 GB | `2,050/2,052` | `2,050/2,052` |
| PyTorch BF16 *(reference)* | NVIDIA H100 80 GB | `2,046/2,052` (`99.71%`) | `2,048/2,052` (`99.81%`) |

## The four quantized tiers and two-way gain

The four quantized tiers target **GPU / Metal** backends (CUDA with cuBLAS prefill, Apple Silicon Metal, and Vulkan
with FP16/FP32 activations enabled by default); on Intel AMX servers, `nano-tier1` and `mini-tier1` also run cleanly
via automatic `amx-w8a16` as a lower-memory alternative to F16 (keep F16 on AVX2 laptops while a laptop W8A16 path is
being built). Each tier is built from the F16 GGUF using a two-way importance matrix calibrated on 460 non-test prompts
([`tools/edge/imatrix_twoway.py`](../tools/edge/imatrix_twoway.py)) and per-tier recipes in
[`tools/edge/recipes/`](../tools/edge/recipes/). The host-resident PLE lookup table uses `IQ4_XS` on both `nano` tiers
and `Q6_K` on both `mini` tiers (`+0 MiB` VRAM, faster 4k lookup, and clean high-margin and gold parity across CUDA,
Vulkan, and AMX W8A16), while KV-producing layers and sensitive attention projections stay at `Q8_0` or `F16`.

Verified in PyTorch (`fp32`, batch size 1, NVIDIA H100 80 GB) by dequantizing the real GGUF files over all 2,052 public
parity decisions (44 bundled examples, 2,000 `LocalLLaMA/typed-decisions` test decisions, and 8 long-context /
multi-option synthetic prompts; `n=2,045` gold):

| Tier *(placeholder name)* | Disk | Resident blocks | Recipe summary | vs BF16: top / margin >= 0.20 / mean \|dp\| / acc delta | vs FP32: top / margin >= 0.20 / mean \|dp\| / cos |
|---|---:|---:|---|---|---|
| `nano-tier1` | `3.57 GiB` | `2.00 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v,o}` `F16` | `99.37%` / **100.00%** / `0.00818` / `+0.10 pt` | `99.46%` / **100.00%** / `0.00704` / `0.99980` |
| `nano-tier2` | `3.23 GiB` | `1.74 GiB` | `nano-tier1` + `tok` `Q6_K` + `blk.15..34` FFN `Q6_K` | `99.46%` / **100.00%** / `0.00901` / `+0.00 pt` | `99.46%` / **100.00%** / `0.00790` / `0.99970` |
| `mini-tier1` | `7.30 GiB` | `4.47 GiB` | `Q8_0`, PLE `Q6_K`, `attn_{q,k,v,o}` `F16` | `99.56%` / **100.00%** / `0.00576` / `+0.00 pt` | `99.46%` / **100.00%** / `0.00475` / `0.99967` |
| `mini-tier2` | `6.46 GiB` | `3.78 GiB` | `Q8_0`, PLE `Q6_K`, `tok` `Q6_K`, `blk.0..23` `attn_{q,k,v,o}` `F16`, `blk.24..41` FFN `Q5_K` | `99.51%` / **100.00%** / `0.00621` / `+0.24 pt` | `99.51%` / **100.00%** / `0.00524` / `0.99908` |

Every tier hits **100.00%** top-choice agreement at margin >= 0.20 against both BF16 and FP32, with gold accuracy
within the paired 95% CI of BF16 and FP32.

On the native runtime (all 2,052 public decisions vs FP32; NVIDIA H100 80 GB for CUDA cuBLAS and Vulkan with FP16/FP32
activations, Intel Xeon Platinum 8460Y+ for CPU `amx-w8a16`), all four tiers stay under `2×` the BF16 mean `|dp|`
baseline with `100.00%` high-margin agreement and gold accuracy inside the paired 95% CI:

- **`nano-tier1`**: CUDA cuBLAS `0.00781` (`1.78×` BF16), `1,890/1,890` m >= 0.20, gold `+0.00 pt` `[-0.38, +0.35]`,
  peak `3,279 MiB`; Vulkan `0.00723` (`1.64×` BF16), `1,890/1,890`, gold `-0.05 pt` `[-0.39, +0.29]`; CPU `amx-w8a16`
  `1.66×` BF16 (`144 / 749 / 4,105 ms` on 8 cores).
- **`nano-tier2`**: CUDA cuBLAS `0.00854` (`1.94×` BF16), `99.32%` (`2,038/2,052`) top, **100.00%** (`1,890/1,890`) at
  margin >= 0.20, gold `66.11%` (`+0.00 pt`, 95% CI `[-0.35, +0.35]`), `1,784 MiB` weights, peak `3,019 MiB` VRAM;
  Vulkan `0.00797` (`1.81×` BF16), `1,890/1,890`, peak `2,585 MiB` VRAM.
- **`mini-tier1`**: CUDA cuBLAS `0.00505` (`1.65×` BF16), `99.51%` (`2,042/2,052`) top, **100.00%** (`1,883/1,883`),
  gold `72.22%` (`-0.15 pt`, `[-0.44, +0.15]`), `4,577 MiB` weights, peak `6,063 MiB` VRAM; Vulkan `0.00491` (`1.60×`
  BF16), `1,883/1,883`, gold `72.18%` (`-0.20 pt`, `[-0.50, +0.10]`), peak `5,615 MiB` VRAM; CPU `amx-w8a16` `0.00497`
  (`1.62×` BF16), `1,883/1,883`, gold `72.13%` (`-0.24 pt`, `[-0.58, +0.05]`; `-0.05 pt` vs BF16), `380.8 / 1,814.1 /
  9,207.5 ms` on 8 cores.
- **`mini-tier2`** *(recommended 6 GB file for `mini`)*: CUDA cuBLAS `0.00571` (`1.86×` BF16), `99.56%` (`2,043/2,052`)
  top, **100.00%** (`1,883/1,883`) at margin >= 0.20, gold `72.27%` (`-0.10 pt`, 95% CI `[-0.39, +0.15]`), `3,874 MiB`
  weights, peak `5,361 MiB` VRAM; Vulkan `0.00539` (`1.76×` BF16), `99.61%` (`2,044/2,052`) top, **100.00%**
  (`1,883/1,883`) at margin >= 0.20, gold `72.32%` (`-0.05 pt`, 95% CI `[-0.34, +0.20]`), peak `4,912 MiB` VRAM.

### Two-way vs one-way gain

Reading these models two-way instead of causally adds **+3.0 percentage points** of gold accuracy on the 2,045-decision
public gold set (NVIDIA H100 80 GB, FP32):

- **nano (E2B)**: `63.03% -> 66.11%` (**`+3.08 pt`**, 95% CI `[+1.42, +4.71]`; one-way agrees on only `84.50%` of top
  answers and shifts probabilities by `0.1597` mean `|dp|`).
- **mini (E4B)**: `69.39% -> 72.37%` (**`+2.98 pt`**, 95% CI `[+1.30, +4.82]`; one-way agrees on only `83.28%` of top
  answers and shifts probabilities by `0.1554` mean `|dp|`).

Evaluating the exact same four GGUF files through stock one-way `llama.cpp` on 200 stratified gold decisions (44
bundled + 39 from each of the 4 `LocalLLaMA/typed-decisions` workflows, Linux x86_64 CPU) shows one-way shifting
probabilities by `0.132–0.149` mean `|dp|` (12×–25× larger than tier quantization error). On this 200-decision slice,
two-way reading adds `+2.0` to `+2.5` points on `nano-tier1` / `nano-tier2` (within the paired 95% CI: `[-2.48, +6.60]`
/ `[-2.13, +7.32]`) and a statistically significant `+5.5` to `+6.0` points on `mini-tier2` / `mini-tier1` (`[+0.51,
+10.33]` / `[+1.03, +10.90]`). As a sanity check, stock one-way F16 matched PyTorch causal FP32 on 200/200 decisions
(`0.00013–0.00016` mean `|dp|`).

## Limits

- **Quantized tiers on non-AMX CPUs (and `tier2` on any CPU) lose accuracy.** ggml's CPU kernels quantize activations
  for `Q8_0` and K-quant matmuls (for example, on Intel Xeon Platinum 8460Y+ default CPU ggml, original `mini-tier2`
  reached `2.63×` BF16 mean `|dp|` with a high-margin mismatch, and on a 500-decision stratified subset `mini-tier2`
  AVX2 and `mini-tier1` AVX-512 VNNI saw `-0.80 pt` `[-1.62, -0.19]` gold accuracy). On Intel AMX servers, `nano-tier1`
  and `mini-tier1` run cleanly via automatic `amx-w8a16`; on AVX2 laptops and non-AMX CPUs, use the F16 files
  (`avx2-f16`) while an AVX2 W8A16 path is being built, and keep `tier2` files on GPU / Metal.
- **Windows:** the Windows wheel is built with MSVC with CPU backends for AVX2, AVX-VNNI (laptops), and AVX-512, and
  no AMX (the custom `amx-bf16` and `amx-w8a16` paths are Linux only). The Vulkan module is packaged in the Windows
  wheel, but CI has not run it on a GPU yet.
- **No physical 6 GB or 8 GB NVIDIA card has been measured yet.** The 6 GB and 8 GB CUDA numbers above were measured on
  an NVIDIA H100 80 GB under a process memory cap (`torch.cuda.set_per_process_memory_fraction` and `--edge-gpu-mb`).
  Real consumer cards will have different latency and bandwidth.
- **`mini` (E4B) on a laptop CPU is slow.** On an Intel Xeon Platinum 8460Y+ forced to AVX2 (8 physical cores), one
  256-token decision takes `2,403 ms` (`F16`, `avx2-f16`); use `nano` F16 on laptop CPUs or run `mini` on AMX, Metal,
  Vulkan, or CUDA.
- **`F16` on a Mac's CPU is slower than PyTorch.** On Apple Silicon, use Metal (`--edge-device auto` or `metal`), where
  both the F16 files and the quantized tiers run cleanly.
