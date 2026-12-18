# Edge serving (`--mode edge` and 6–8 GB GPUs)

`basal-serve --mode edge` runs the two-way Gemma 4 edge models (`basal-omni-2.0-nano` / E2B and `basal-omni-2.0-mini` /
E4B) from GGUF files on CPUs, Apple Silicon, Vulkan GPUs, and 6–8 GB NVIDIA GPUs through a native ggml runtime. On
6–8 GB NVIDIA GPUs you can also run the PyTorch CUDA engine directly with `--table-offload`.

Release GGUF filenames (in the `-GGUF` repositories):

- `basal-omni-2.0-nano`: `basal-omni-2.0-nano-edge-F16.gguf` (`F16`), `basal-omni-2.0-nano-edge-Q8.gguf` (`Q8_0 + F16`,
  tier 1), `basal-omni-2.0-nano-edge-Q6.gguf` (`Q8_0 + Q6_K`, tier 2).
- `basal-omni-2.0-mini`: `basal-omni-2.0-mini-edge-F16.gguf` (`F16`), `basal-omni-2.0-mini-edge-Q8.gguf` (`Q8_0 + F16`,
  tier 1), `basal-omni-2.0-mini-edge-Q5.gguf` (`Q8_0 + Q5_K`, tier 2).

## What edge is

Stock `llama.cpp` (`--mode gguf`) reads prompts one way (causally). Two-way Gemma 4 models were trained so global
attention layers read the whole prompt in both directions — letting the state see the question and options — while
sliding-window layers stay causal. Running those models one way drops accuracy by ~3 percentage points
([below](#two-way-vs-one-way-gain)).

The native `--mode edge` runtime is built specifically for decision scoring:

- **Exact two-way reading.** Global layers attend bidirectionally up to 4,096 tokens and switch to causal one-way
  attention above 4,096 tokens (up to 8,192), matching `basal-serve --mode eager`. Sliding-window layers stay causal.
- **One forward per decision.** Decisions have no autoregressive decode loop and keep no KV cache across requests.
  Compatible short prompts can share a graph on CPU, CUDA and Radeon 8060S (RADV) within `--edge-batch-tokens`.
- **Answer row only after the last KV-producing layer.** Gemma 4 E2B shares keys and values across its last 20 of 35
  layers; E4B shares them across its last 18 of 42 layers. Only the final readout row runs through those shared layers.
- **Host-resident tables.** The token embedding, per-layer embedding (PLE), and output head tables stay memory-mapped
  on the host. Only the rows for a prompt's tokens and option codes enter compute memory.

## Which file, which path

| Hardware | Recommended path | Recommended file | Verified speed and memory |
|---|---|---|---|
| AVX2 laptop without AMX or AMD AVX-512 BF16 | `--mode edge --edge-device cpu` (`auto` selects `avx2-w8a16` for Q8 and `ggml` for F16, with `avx2-f16` available explicitly) | `basal-omni-2.0-nano-edge-Q8.gguf` (recommended: ~3 GB RAM, full quality); `basal-omni-2.0-nano-edge-F16.gguf` as the exact alternative. Keep `Q6` / `Q5` K-quant files on GPU / Metal. | Intel Xeon Platinum 8460Y+ restricted to AVX2, 8 physical cores (256 / 1,024 / 4,096 tok): `basal-omni-2.0-nano-edge-Q8.gguf` (`avx2-w8a16`) `569 / 2,897 / 14,100 ms`, `2,957 MiB` peak RSS (`2,041/2,052`, `1,890/1,890`, `1.60×` BF16 `\|dp\|`); `basal-omni-2.0-nano-edge-F16.gguf` (`avx2-f16`) `641 ms` @ 256 tok, `4.6 GiB` RSS (`2,052/2,052`). Hardware laptop latency remains unmeasured. |
| Intel server (AMX) | `--mode edge --edge-device cpu` (`BASAL_EDGE_PREFILL=auto`) | `basal-omni-2.0-nano-edge-F16.gguf` or `basal-omni-2.0-mini-edge-F16.gguf` (`auto` selects `amx-bf16`); `basal-omni-2.0-nano-edge-Q8.gguf` or `basal-omni-2.0-mini-edge-Q8.gguf` as a lower-memory option (`auto` selects `amx-w8a16`) | Intel Xeon Platinum 8460Y+, 8 physical cores (256 / 1,024 / 4,096 tok): `nano` F16 `133 ms` @ 256 tok (`2,050/2,052`), `mini` F16 `346 ms` @ 256 tok (`2,049/2,052`), 44 bundled examples (best of 3): `7.98 dec/s` vs eager BF16 `5.44 dec/s`; `amx-w8a16`: `nano-edge-Q8` `144 / 749 / 4,105 ms` (`1.66×` BF16 `\|dp\|`), `mini-edge-Q8` `380.8 / 1,814.1 / 9,207.5 ms` (`1.62×` BF16 `\|dp\|`, `1,883/1,883`). |
| AMD Ryzen AI Max+ PRO 395 (Linux, Zen 5) | `--edge-device cpu --edge-threads 16` with automatic AVX-512 prefill | `nano` or `mini` in F16 or Q8 | Single-prompt Q8 latency at 256 / 1,024 / 4,096 tokens for `nano` was `83.0 / 283.2 / 1,385.0 ms` and for `mini` was `246.5 / 917.1 / 4,098.0 ms`. |
| AMD Radeon 8060S (Strix Halo, Linux RADV) | `--edge-device vulkan --edge-threads 4` | `nano` in F16, Q8 or Q6 and `mini` in F16, Q8 or Q5 | Single-prompt Q8 latency at 256 / 1,024 / 4,096 tokens for `nano` was `34.9 / 96.4 / 413.7 ms` and for `mini` was `97.7 / 293.7 / 1,273.2 ms`. [Latency and memory by file](../native/edge/BENCHMARKS.md#hp-z2-mini-g1a). |
| Mac (Apple Silicon) | `--mode edge --edge-device metal` (`auto` selects Metal on macOS arm64) | `basal-omni-2.0-nano-edge-F16.gguf` / `basal-omni-2.0-mini-edge-F16.gguf` or quantized GPU/Metal tiers (`Q8` / `Q6` / `Q5`) | Apple M4 Pro (Metal, tested on macOS 15; 2,052 decisions vs fp32): `nano` F16 `2,051/2,052`, `mini` F16 `2,052/2,052`, `nano-edge-Q8` `2,040/2,052` (`58 / 208 / 911 ms`), `nano-edge-Q6` `2,041/2,052` (`57 / 213 / 901 ms`), `mini-edge-Q8` `2,040/2,052`, `mini-edge-Q5` `2,041/2,052` (all `100%` high-margin). |
| NVIDIA 4–8 GB GPU — `nano` | **Dedicated 6+ GB card:** PyTorch `--mode fast-nocompile --table-offload auto` (fastest, exact BF16)<br>**4 GB+ / shared card:** `--mode edge --edge-device cuda` with `basal-edge-cuda` (~half the memory) | Standard safetensors checkpoint for PyTorch; **4 GB+ cards:** `basal-omni-2.0-nano-edge-Q8.gguf` (`2,866 MiB` peak @ 4k) or `basal-omni-2.0-nano-edge-Q6.gguf` (`2,604 MiB` peak @ 4k) | RTX 5080 (tested on RunPod, preflight CUDA build; 256 / 1,024 / 4,096 tok): `nano-edge-Q8` `7.8 / 17.4 / 100.5 ms` (`2,866 MiB` peak, HTTP 4/16c `96.4 / 98.0 dec/s`), `nano-edge-Q6` `7.5 / 17.1 / 101.8 ms` (`2,604 MiB` peak, HTTP 4/16c `99.0 / 100.7 dec/s`). RTX 3090 (tested on RunPod, preflight CUDA build; 16/16 HTTP trials, 0 errors): `nano-edge-Q8` `13.0 / 30.0 / 144.0 ms` (`2,834 MiB` peak, HTTP 4/16c `56.4 / 56.3 dec/s`), `nano-edge-Q6` `12.6 / 30.4 / 145.4 ms` (`2,572 MiB` peak, HTTP 4/16c `57.6 / 57.4 dec/s`). H100 80 GB under 6 GiB cap (matched HTTP 4/16c): PyTorch `fast-nocompile --table-offload auto` `146.7 / 161.0 dec/s` (`~6.06 GiB`) vs edge `nano-edge-Q8` `124.3 / 127.0 dec/s` and `nano-edge-Q6` `128.7 / 131.6 dec/s`. |
| NVIDIA 6–8 GB GPU — `mini` | **First choice:** `--mode edge --edge-device cuda` with `basal-edge-cuda` (~2× faster than PyTorch W8A16)<br>**Second choice:** PyTorch `--mode int8 --table-offload auto` (1×128 W8A16 int8, no GGUF needed) | **6 GB cards:** `basal-omni-2.0-mini-edge-Q5.gguf` (`4,942 MiB` peak @ 4k; `6.46 GiB` disk, `3.78 GiB` blocks)<br>**8 GB cards:** `basal-omni-2.0-mini-edge-Q8.gguf` (`5,634 MiB` peak @ 4k; `7.30 GiB` disk, `4.47 GiB` blocks)<br>**11 GB+:** `basal-omni-2.0-mini-edge-F16.gguf` | RTX 5080 (tested on RunPod, preflight CUDA build; 256 / 1,024 / 4,096 tok): `mini-edge-Q5` `20.4 / 50.7 / 246.2 ms` (`4,942 MiB` peak, HTTP 4/16c `35.5 / 35.8 dec/s`), `mini-edge-Q8` `21.4 / 51.7 / 247.0 ms` (`5,634 MiB` peak, HTTP 4/16c `34.5 / 34.7 dec/s`). RTX 3090 (tested on RunPod, preflight CUDA build; 16/16 HTTP trials, 0 errors): `mini-edge-Q5` `31.5 / 82.0 / 347.8 ms` (`4,910 MiB` peak, HTTP 4/16c `22.9 / 22.9 dec/s`), `mini-edge-Q8` `31.2 / 83.3 / 350.9 ms` (`5,602 MiB` peak, HTTP 4/16c `22.4 / 22.6 dec/s`). H100 80 GB under 6 GiB cap (matched HTTP 4/16c): edge `mini-edge-Q5` `62.0 / 62.8 dec/s` (`5,361 MiB` @ 4,352 tok) and `mini-edge-Q8` `62.5 / 63.3 dec/s` (`6,063 MiB` @ 4,352 tok) vs PyTorch `int8` W8A16 `32.3 / 32.3 dec/s` (`5,831 MiB`). |
| Vulkan GPU (Linux / Windows) | `--mode edge --edge-device vulkan` with FP32 accumulation | `nano` in Q8 or Q6 and `mini` in Q8 or Q5 | On an NVIDIA H100 80 GB on RunPod, the final Linux wheel took `13.0 / 27.7 / 176.3 ms` for `nano` Q8, `13.0 / 26.1 / 186.4 ms` for `nano` Q6, `21.9 / 81.3 / 400.2 ms` for `mini` Q8 and `21.9 / 80.5 / 377.7 ms` for `mini` Q5 at 256 / 1,024 / 4,096 tokens. [GPU budgets and F16 timings](../native/edge/BENCHMARKS.md#vulkan-on-nvidia-h100) |
| Raspberry Pi 5 (8 GB, Linux `aarch64`) | `--mode edge --edge-device cpu --edge-threads 4` (ggml NEON) | Tested `nano` Q6 and Q8. Neither met the [release accuracy rule](#limits). | At 256 / 1,024 / 4,096 tokens, Q6 took `3.72 / 15.77 / 74.28 s` and Q8 took `3.74 / 15.68 / 74.67 s`. Peak RSS was `2,698 MiB` for Q6 and `2,927 MiB` for Q8. No throttling was recorded. |

**NVIDIA GPU card-size guidance** (from measured peak device VRAM at 4,096 tokens on an RTX 5080 and an RTX 3090,
tested on RunPod with preflight CUDA builds; the all-arch CUDA CI wheel was also verified on RTX 3090 with `11/11`
engine tests passing and `176/176` rows bit-for-bit identical vs preflight; a physical 6 GB or 8 GB card run is still
pending):

- **4 GB+ cards:** `basal-omni-2.0-nano-edge-Q8.gguf` (`2,866 MiB` RTX 5080 / `2,834 MiB` RTX 3090) and
  `basal-omni-2.0-nano-edge-Q6.gguf` (`2,604 MiB` / `2,572 MiB`).
- **6 GB cards:** `basal-omni-2.0-mini-edge-Q5.gguf` (`4,942 MiB` / `4,910 MiB`).
- **8 GB cards:** `basal-omni-2.0-mini-edge-Q8.gguf` (`5,634 MiB` / `5,602 MiB`).

Laptop clock speeds, cache sizes, and memory bandwidth will differ from the Xeon Platinum 8460Y+ AVX2 rows above
(hardware laptop latency remains unmeasured).

## Install

Install the engine with the `edge` extra to pull the matching `basal-edge` native wheel:

```bash
pip install "basal-engine[edge]"
```

On Linux without an NVIDIA GPU, `pip install "basal-engine[edge]"` pulls the CUDA build of `torch` from PyPI along with
its `nvidia-*` wheels. Install `torch` from the CPU index first (macOS and Windows PyPI wheels are CPU-only already):

```bash
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

Supported platforms for `basal-edge` in 3.0.7:

- **Linux (`x86_64` and `aarch64`)** requires glibc 2.28+ (`manylinux_2_28`, RHEL 8+, Debian 11+, Ubuntu 20.04+).
  The `x86_64` wheel includes CPU and Vulkan backends. The `aarch64` wheel is CPU-only.
- **macOS:** Built for macOS 14 or later on Apple Silicon. The CPU path is tested on macOS 14 (in a virtual machine)
  and on macOS 15; Metal is tested on macOS 15. (No Intel Mac support in 3.0.7.)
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
  --gguf ./basal-omni-2.0-nano-edge-Q8.gguf \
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

### Vulkan on AMD Strix Halo

Select `--edge-device vulkan` to run the transformer on the Radeon 8060S. With Linux and RADV, the default path
uses tuned matrix tiles and fused GEGLU. When the driver can import coherent host memory, the GPU reads gathered
embedding rows and attention masks directly. The runtime compares grouped and individual outputs at load before
packing up to four compatible prompts. Look for `strix=1`
and `vk_pack=verified` in the startup line. If memory import or the
check fails, prompts run individually.

On every Vulkan device the runtime reports `vk_acc=f32` and requests FP32 accumulation for matrix products
and Flash Attention. This also applies when `BASAL_EDGE_VULKAN_INTEGER_DOT=1` lets the backend choose activation precision.

### CPU prefill selection (`BASAL_EDGE_PREFILL`)

On Linux Intel AMX servers (the custom `amx-bf16` and `amx-w8a16` paths are Linux only), `BASAL_EDGE_PREFILL=auto`
selects **`amx-bf16`** for F16 / BF16 files and **`amx-w8a16`** automatically for `Q8_0 + F16` files
(`basal-omni-2.0-nano-edge-Q8.gguf` and `basal-omni-2.0-mini-edge-Q8.gguf`, keeping BF16 activations with no activation
quantization loss). On Linux with AMD Zen 4 or Zen 5 and AVX-512 BF16, `auto` selects **`avx512-bf16`** for F16 / BF16
and **`avx512-w8a16`** for Q8. We measured both on Zen 5. Intel retains AMX, AVX2 and ggml dispatch.
The Windows wheel keeps its existing AVX2 or ggml prefill selection.
On other AVX2 CPUs, `auto` selects **`avx2-w8a16`** for `Q8_0 + F16` files. We recommend **`basal-omni-2.0-nano-edge-Q8.gguf`**
(~3 GB RAM, full quality), with `basal-omni-2.0-nano-edge-F16.gguf` (`avx2-f16`) as the exact alternative. The `Q6` /
`Q5` K-quant files (`basal-omni-2.0-nano-edge-Q6.gguf` and `basal-omni-2.0-mini-edge-Q5.gguf`) are GPU / Metal files and
are not recommended on non-AMX CPUs (ggml's generic CPU kernels quantize activations for K-quant matmuls).

Set `BASAL_EDGE_PREFILL` before start-up to control CPU prefill kernels:

- `auto` *(default)*:
  - on Linux x86_64 with AMX active and OS tile permission granted, selects `amx-bf16` for F16 / BF16 transformer files
    and `amx-w8a16` for `Q8_0 + F16` files (`nano-edge-Q8` / `mini-edge-Q8`);
  - on Linux with AMD CPUs that support AVX-512 BF16, selects `avx512-bf16` for F16 / BF16 and `avx512-w8a16` for `Q8_0 + F16`.
    If the weights fit the narrower AVX2 panels only, it tries `avx2-w8a16` for Q8 or `avx2-f16` for F16.
    Setting `BASAL_EDGE_CPU_ISA=avx2` or `avx-vnni` skips the AVX-512 step.
  - on other x86_64 CPUs with AVX2, selects `avx2-w8a16` for `Q8_0 + F16` files (`nano-edge-Q8` /
    `mini-edge-Q8`);
  - all other configurations fall back to `ggml`.
- `avx512-bf16` and `avx512-w8a16` request BF16 prefill with FP32 accumulation on compatible Linux CPUs,
  including Intel. The W8A16 path decodes Q8_0 weights into BF16 panels during prefill.
- `amx-w8a16`: forces AMX W8A16 prefill (on-the-fly `Q8_0` weight dequantization with BF16 activations) on Linux AMX
  CPUs for `Q8_0 + F16` files.
- `avx2-w8a16`: forces AVX2 W8A16 prefill (on-the-fly `Q8_0` weight dequantization with fp32 activations and
  accumulation) on AVX2 CPUs for `Q8_0 + F16` files (`nano-edge-Q8` / `mini-edge-Q8`).
- `avx2-f16`: on x86_64 CPUs with AVX2, FMA, and F16C, packs F16 prefill matrices into 16-output tiles (6-token tiles,
  fp32 activations and accumulation). Prompts under 32 tokens and readout layers stay on `ggml`. Rejects non-F16
  prefill weights.
- `amx-bf16`: forces AMX BF16 prefill on supported Linux CPUs. Intended for F16 / BF16 files; forcing `amx-bf16` on
  mixed quantized files expands `Q8_0` weights into BF16 panels (doubling their memory) and forces prompts to run one at
  a time.
- `ggml`: forces ggml's own CPU kernels (x86_64 wheels build with tiled llamafile matmul enabled).

Example on an AVX2 laptop with the recommended Q8 file (auto-selects `avx2-w8a16`):

```bash
basal-serve --mode edge \
  --model ./basal-omni-2.0-nano --gguf ./basal-omni-2.0-nano-edge-Q8.gguf --edge-device cpu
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
  --modes eager-fp32 edge@./basal-omni-2.0-nano-edge-F16.gguf --n 44
```

`basal-bench` honors `BASAL_EDGE_DEVICE` (`auto`, `cpu`, `vulkan`, `cuda`, `metal`) and `BASAL_EDGE_THREADS`.

### Calibration

- **`--mode edge`**: resolves a per-GGUF calibration file `CALIBRATION.edge.<gguf-stem>.json` (beside `--gguf` or in
  the model folder, plus `.o2.json` for `--orders 2`), then falls back to `CALIBRATION.edge.json`, and finally to
  `CALIBRATION.json` (fitted on bf16 readouts, with a start-up note). Every edge calibration file binds to the served
  GGUF's full SHA-256 `model_content` digest. Explicit `--calibration <file>` always overrides auto-discovery, and
  `--no-calibration` serves uncalibrated.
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
| AVX2 / AVX-VNNI (`ggml` and `avx2-f16`) | Intel Xeon Platinum 8460Y+, 8–16 physical cores | `2,052/2,052` (mean `\|dp\|` `0.00014`) | `2,052/2,052` (mean `\|dp\|` `0.00009`) |
| AMX-BF16 (`auto`) | Intel Xeon Platinum 8460Y+ | `2,050/2,052` | `2,049/2,052` |
| Metal | Apple M4 Pro (macOS 15) | `2,051/2,052` (mean `\|dp\|` `0.00023`) | `2,052/2,052` (mean `\|dp\|` `0.00014`) |
| CUDA | NVIDIA H100 80 GB | `2,050/2,052` | `2,050/2,052` |
| AVX-512 BF16 (`avx512-bf16`) | AMD Ryzen AI Max+ PRO 395, 16 threads | `2,048/2,052` (mean `\|dp\|` `0.00118`) | `2,051/2,052` (mean `\|dp\|` `0.00084`) |
| Vulkan (FP32 accumulation) | AMD Radeon 8060S, RADV | `2,052/2,052` (mean `\|dp\|` `0.00029`) | `2,051/2,052` (mean `\|dp\|` `0.00018`) |
| Vulkan (int-dot off, FP32 accumulation) | NVIDIA H100 80 GB | `2,050/2,052` (mean `\|dp\|` `0.00030`) | `2,052/2,052` (mean `\|dp\|` `0.00020`) |
| PyTorch BF16 *(reference)* | NVIDIA H100 80 GB | `2,046/2,052` (`99.71%`) | `2,048/2,052` (`99.81%`) |

## The four quantized tiers and two-way gain

The four quantized tiers target **GPU / Metal** backends (CUDA with cuBLAS prefill, Apple Silicon Metal, and Vulkan
with FP16/FP32 activations enabled by default); the two `Q8_0 + F16` files (`basal-omni-2.0-nano-edge-Q8.gguf` and
`basal-omni-2.0-mini-edge-Q8.gguf`) also run cleanly on x86_64 CPUs via automatic `amx-w8a16` on Linux Intel AMX
servers, `avx512-w8a16` on Linux with AMD AVX-512 BF16 and `avx2-w8a16` on other AVX2 CPUs. Keep the `Q6` / `Q5` K-quant files
(`basal-omni-2.0-nano-edge-Q6.gguf`, `basal-omni-2.0-mini-edge-Q5.gguf`) on GPU / Metal. Each tier is built from the
F16 GGUF using a two-way importance matrix calibrated on 460 prompts
([`tools/edge/imatrix_twoway.py`](../tools/edge/imatrix_twoway.py)) and per-tier recipes in
[`tools/edge/recipes/`](../tools/edge/recipes/). The host-resident PLE lookup table uses `IQ4_XS` on both `nano` tiers
and `Q6_K` on both `mini` tiers (`+0 MiB` VRAM, faster 4k lookup, and clean high-margin and gold parity across CUDA,
Vulkan, Metal, AMX W8A16, and AVX2 W8A16), while KV-producing layers and sensitive attention projections stay at `Q8_0`
or `F16`.

Verified in PyTorch (`fp32`, batch size 1, NVIDIA H100 80 GB) by dequantizing the real GGUF files over all 2,052 public
parity decisions, including 2,045 with gold labels.

| Release file *(tier)* | Disk | Resident blocks | Recipe summary | vs BF16: top / margin >= 0.20 / mean \|dp\| / acc delta | vs FP32: top / margin >= 0.20 / mean \|dp\| / cos |
|---|---:|---:|---|---|---|
| `basal-omni-2.0-nano-edge-Q8.gguf` *(tier 1)* | `3.57 GiB` | `2.00 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v,o}` `F16` | `99.37%` / **100.00%** / `0.00818` / `+0.10 pt` | `99.46%` / **100.00%** / `0.00704` / `0.99980` |
| `basal-omni-2.0-nano-edge-Q6.gguf` *(tier 2)* | `3.23 GiB` | `1.74 GiB` | `nano-Q8` + `tok` `Q6_K` + `blk.15..34` FFN `Q6_K` | `99.46%` / **100.00%** / `0.00901` / `+0.00 pt` | `99.46%` / **100.00%** / `0.00790` / `0.99970` |
| `basal-omni-2.0-mini-edge-Q8.gguf` *(tier 1)* | `7.30 GiB` | `4.47 GiB` | `Q8_0`, PLE `Q6_K`, `attn_{q,k,v,o}` `F16` | `99.56%` / **100.00%** / `0.00576` / `+0.00 pt` | `99.46%` / **100.00%** / `0.00475` / `0.99967` |
| `basal-omni-2.0-mini-edge-Q5.gguf` *(tier 2)* | `6.46 GiB` | `3.78 GiB` | `Q8_0`, PLE `Q6_K`, `tok` `Q6_K`, `blk.0..23` `attn_{q,k,v,o}` `F16`, `blk.24..41` FFN `Q5_K` | `99.51%` / **100.00%** / `0.00621` / `+0.24 pt` | `99.51%` / **100.00%** / `0.00524` / `0.99908` |

Every tier hits **100.00%** top-choice agreement at margin >= 0.20 against both BF16 and FP32, with gold accuracy
within the paired 95% CI of BF16 and FP32.

On the native runtime (all 2,052 public decisions vs FP32; NVIDIA H100 80 GB for CUDA cuBLAS and Vulkan with FP16/FP32
activations, NVIDIA RTX 5080 SM120 and RTX 3090 SM86 tested on RunPod with preflight CUDA builds, Apple M4 Pro for
Metal on macOS 15, Intel Xeon Platinum 8460Y+ for CPU `amx-w8a16` and AVX2-restricted `avx2-w8a16`), all four tiers
stay under `2×` the BF16 mean `|dp|` baseline with `100.00%` high-margin agreement and gold accuracy inside the paired
95% CI:

- **`basal-omni-2.0-nano-edge-Q8.gguf`**: CUDA H100 `0.00781` (`1.78×`), `1,890/1,890`, gold `+0.00 pt` `[-0.38, +0.35]`,
  peak `3,279 MiB`; RTX 5080 (preflight CUDA) `0.00773` (`1.76×`), `1,890/1,890`, gold `-0.05 pt` `[-0.43, +0.30]`,
  4k peak `2,866 MiB`; RTX 3090 (preflight CUDA) `0.00766` (`1.74×`), `1,890/1,890`, gold `+0.05 pt` `[-0.25, +0.35]`,
  `13.0 / 30.0 / 144.0 ms`, 4k peak `2,834 MiB`. For Vulkan and Metal, mean errors round to `0.00704` (`1.60×`)
  with `1,890/1,890` high-margin matches. CPU `amx-w8a16` `1.66×` (`144 / 749 / 4,105 ms`, 8 cores). CPU `avx2-w8a16` `0.00703` (`1.60×`),
  `1,890/1,890`, gold `+0.00 pt` `[-0.29, +0.30]` (`569 / 2,897 / 14,100 ms`, `2,957 MiB` RSS, 8 AVX2 cores).
- **`basal-omni-2.0-nano-edge-Q6.gguf`**: CUDA H100 `0.00854` (`1.94×`), `1,890/1,890`, gold `+0.00 pt` `[-0.35, +0.35]`,
  peak `3,019 MiB`; RTX 5080 (preflight CUDA) `0.00849` (`1.93×`), `1,890/1,890`, gold `-0.20 pt` `[-0.58, +0.15]`,
  4k peak `2,604 MiB`; RTX 3090 (preflight CUDA) `0.00860` (`1.95×`), `1,890/1,890`, gold `-0.05 pt` `[-0.39, +0.29]`,
  `12.6 / 30.4 / 145.4 ms`, 4k peak `2,572 MiB`. For Vulkan and Metal, mean errors round to `0.00789` (`1.79×`)
  with `1,890/1,890` high-margin matches.
- **`basal-omni-2.0-mini-edge-Q8.gguf`**: CUDA H100 `0.00505` (`1.65×`), `1,883/1,883`, gold `-0.15 pt` `[-0.44, +0.15]`,
  peak `6,063 MiB`; RTX 5080 (preflight CUDA) `0.00500` (`1.63×`), `1,883/1,883`, gold `-0.10 pt` `[-0.39, +0.20]`,
  4k peak `5,634 MiB`; RTX 3090 (preflight CUDA) `0.00508` (`1.66×`), `1,883/1,883`, gold `-0.20 pt` `[-0.54, +0.10]`,
  `31.2 / 83.3 / 350.9 ms`, 4k peak `5,602 MiB`. Vulkan measured `0.00477` (`1.55×`), `1,883/1,883`.
  Metal measured `0.00475` (`1.55×`), `1,883/1,883`. CPU `amx-w8a16` `0.00496` (`1.62×`), `1,883/1,883` (`380.8 / 1,814.1 /
  9,207.5 ms`, 8 cores); CPU `avx2-w8a16` `0.00475` (`1.55×`), `1,883/1,883`, gold `-0.20 pt` `[-0.50, +0.10]` (`2,194 /
  11,239 / 50,911 ms`, `5,749 MiB` RSS, 8 AVX2 cores).
- **`basal-omni-2.0-mini-edge-Q5.gguf`** *(recommended 6 GB file for `mini`)*: CUDA H100 `0.00571` (`1.86×`),
  `1,883/1,883`, gold `-0.10 pt` `[-0.39, +0.15]`, peak `5,361 MiB`; RTX 5080 (preflight CUDA) `0.00582` (`1.90×`),
  `1,883/1,883`, gold `-0.10 pt` `[-0.40, +0.19]`, 4k peak `4,942 MiB`; RTX 3090 (preflight CUDA) `0.00581` (`1.89×`),
  `1,883/1,883`, gold `-0.15 pt` `[-0.45, +0.15]`, `31.5 / 82.0 / 347.8 ms`, 4k peak `4,910 MiB`.
  Vulkan measured `0.00525` (`1.71×`), `1,883/1,883`. Metal measured `0.00524` (`1.71×`), `1,883/1,883`.

### Quantized files on AMD Strix Halo

On the HP Z2 Mini G1a, all four files on Vulkan and both Q8 files on CPU kept every high-margin answer and
stayed below twice the BF16 mean probability error. For CPU results with Q6 and Q5, see [Limits](#limits).
Each cell gives mean `|dp|` vs FP32, its ratio to the BF16 baseline, agreement at margin ≥ 0.20
and the change in gold accuracy with a paired 95% confidence interval. [Full measurements](../native/edge/BENCHMARKS.md#hp-z2-mini-g1a)
include single-prompt latency and memory use.

| Release file | Ryzen AI Max+ PRO 395 (`avx512-w8a16`) | Radeon 8060S (Vulkan) |
| --- | --- | --- |
| `nano-edge-Q8` | `0.00736` (`1.67×`), `1,890/1,890`, gold `-0.10 pt` `[-0.44, +0.24]` | `0.00702` (`1.59×`), `1,890/1,890`, gold `+0.00 pt` `[-0.29, +0.29]` |
| `nano-edge-Q6` | — | `0.00787` (`1.79×`), `1,890/1,890`, gold `-0.10 pt` `[-0.40, +0.20]` |
| `mini-edge-Q8` | `0.00492` (`1.60×`), `1,883/1,883`, gold `-0.20 pt` `[-0.50, +0.10]` | `0.00475` (`1.55×`), `1,883/1,883`, gold `-0.20 pt` `[-0.49, +0.10]` |
| `mini-edge-Q5` | — | `0.00524` (`1.71×`), `1,883/1,883`, gold `+0.05 pt` `[-0.24, +0.34]` |

### Two-way vs one-way gain

Reading these models two-way instead of causally adds **+3.0 percentage points** of gold accuracy on the 2,045-decision
public gold set (NVIDIA H100 80 GB, FP32):

- **nano (E2B)**: `63.03% -> 66.11%` (**`+3.08 pt`**, 95% CI `[+1.42, +4.71]`; one-way agrees on only `84.50%` of top
  answers and shifts probabilities by `0.1597` mean `|dp|`).
- **mini (E4B)**: `69.39% -> 72.37%` (**`+2.98 pt`**, 95% CI `[+1.30, +4.82]`; one-way agrees on only `83.28%` of top
  answers and shifts probabilities by `0.1554` mean `|dp|`).

Running the edge GGUF files through stock one-way `llama.cpp` on 200 stratified gold decisions (44 bundled + 39 from
each of four public workflows, Linux x86_64 CPU) confirms that causal reading overwhelms
quantization error:

- **Shipped files measured directly in stock one-way `llama.cpp`:** `basal-omni-2.0-nano-edge-F16.gguf` shifts
  probabilities by `0.1346` mean `|dp|` vs two-way FP32 (`178/200` top agreement; two-way gain `+3.00 pt`, 95% CI
  `[-1.52, +7.66]`), `basal-omni-2.0-nano-edge-Q8.gguf` shifts by `0.1339` mean `|dp|` (`17×–19×` larger than its
  shipped quantization error `0.0070–0.0078`; `178/200`, two-way gain `+2.00 pt`, `[-2.48, +6.60]`), and
  `basal-omni-2.0-mini-edge-F16.gguf` shifts by `0.1483` mean `|dp|` (`170/200`, two-way gain `+4.50 pt`,
  `[-0.53, +9.64]`). As a sanity check, both shipped F16 files matched PyTorch causal FP32 on `200/200` decisions
  (`0.00013–0.00016` mean `|dp|`).
- **One-way shift vs shipped tier quantization error:** comparing the 200-decision stock `llama.cpp` causal shift
  against the shipped files' 2,052-decision quantization error gives **`15×–19×`** on `nano` (`nano-edge-Q8`
  `0.0070–0.0078`, `nano-edge-Q6` `0.0079–0.0086`) and **`26×–32×`** on `mini` (`mini-edge-Q8` `0.0048–0.0051`,
  `mini-edge-Q5` `0.0052–0.0058`); on the full 2,045-decision FP32 set (`0.1597` / `0.1554`), the ratio is `19×–23×`
  (`nano`) and `27×–33×` (`mini`).
- **Pre-recut quantized files (not re-run in `llama.cpp` after the final PLE / tier-2 recut):** on the same 200-decision
  slice, pre-recut `nano` tier 2 shifted by `0.1308` mean `|dp|` (`177/200`, two-way gain `+2.50 pt`, `[-2.13, +7.32]`),
  pre-recut `mini` tier 1 by `0.1498` (`169/200`, `+6.00 pt`, `[+1.03, +10.90]`), and pre-recut `mini` tier 2 by
  `0.1501` (`170/200`, `+5.50 pt`, `[+0.51, +10.33]`).

## Limits

- **K-quant files (`Q6` / `Q5`) on non-AMX CPUs lose accuracy.** ggml's generic CPU kernels quantize activations for
  K-quant matmuls (for example, on Intel Xeon Platinum 8460Y+ default CPU ggml, original `mini` tier 2 reached `2.63×`
  BF16 mean `|dp|` with a high-margin mismatch). On a Ryzen AI Max+ PRO 395, both the original and updated CPU
  libraries exceeded the `2×` limit with `nano` Q6 (`2.50×` BF16) and `mini` Q5 (`2.43×` BF16).
  On x86_64 CPUs, use the `Q8_0 + F16` files
  (`basal-omni-2.0-nano-edge-Q8.gguf` / `basal-omni-2.0-mini-edge-Q8.gguf`, with automatic W8A16 on Linux AMX,
  Linux AMD AVX-512 BF16 and AVX2) or the `F16` files. Keep `basal-omni-2.0-nano-edge-Q6.gguf` and
  `basal-omni-2.0-mini-edge-Q5.gguf` on GPU / Metal.
- **ARM (`aarch64`) CPUs** use ggml for these files. We tested the shipped `nano` files on a Raspberry Pi 5
  with a pre-release Linux ARM wheel. Q8 passed the quant gate and kept every high-margin answer. Q6 failed
  the gate and missed one high-margin answer. Both exceeded the release limit of twice the BF16 mean probability
  error. Q8 measured `2.26×` BF16 and Q6 measured `2.61×`.
- **macOS:** Built for macOS 14 or later on Apple Silicon. The CPU path is tested on macOS 14 (in a virtual machine)
  and on macOS 15; Metal is tested on macOS 15. Intel Macs are not supported in 3.0.7.
- **Windows:** the Windows wheel is built with MSVC with CPU backends for AVX2, AVX-VNNI (laptops), and AVX-512, and
  no AMX (the custom `amx-bf16` and `amx-w8a16` paths are Linux only). The Vulkan module is packaged in the Windows
  wheel, but CI has not run it on a GPU yet.
- **No physical 6 GB or 8 GB NVIDIA card has been measured yet.** The 6 GB and 8 GB CUDA numbers above were measured on
  an NVIDIA H100 80 GB under a process memory cap (`torch.cuda.set_per_process_memory_fraction` and `--edge-gpu-mb`),
  an NVIDIA RTX 5080 (16 GB), and an NVIDIA RTX 3090 (24 GB; both consumer cards tested on RunPod with preflight CUDA
  builds). A physical 6 GB or 8 GB card run is still pending.
- **`mini` (E4B) on an AVX2 CPU is slow.** On an Intel Xeon Platinum 8460Y+ restricted to AVX2 (8 physical cores), one
  256-token decision takes `2,194 ms` (`basal-omni-2.0-mini-edge-Q8.gguf`, `avx2-w8a16`) or `2,338 ms` (`F16`,
  `avx2-f16`); recommend `basal-omni-2.0-nano-edge-Q8.gguf` on AVX2 laptops (hardware laptop latency remains
  unmeasured), or run `mini` on AMX, Metal, Vulkan, or CUDA.
- **`F16` on a Mac's CPU is slower than PyTorch.** On Apple Silicon, use Metal (`--edge-device auto` or `metal`), where
  both the F16 files and the quantized tiers run cleanly (Metal tested on macOS 15).
