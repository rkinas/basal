# basal 3.0.7 release notes

basal 3.0.7 follows 3.0.6. It adds `--mode edge` (a native ggml runtime for exact two-way Gemma 4 edge GGUF models
on CPUs, Apple Silicon, Vulkan, and CUDA) and `--table-offload` with weight-only 1×128 W8A16 int8 for serving
Gemma 4 nano and mini on 6–8 GB NVIDIA GPUs. Every other model is served as in 3.0.6. Released 18 December 2026.
[WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-307) lists every change, and [EDGE.md](EDGE.md) is the full guide. To
upgrade from 3.0.6: `pip install -U "basal-engine[edge]"` (plus `pip install basal-edge-cuda` for native CUDA on
Linux x86_64).

Release GGUF filenames: `basal-omni-2.0-nano-edge-{F16,Q8,Q6}.gguf` and `basal-omni-2.0-mini-edge-{F16,Q8,Q5}.gguf`.

## Native edge serving (`--mode edge`)

`basal-engine[edge]` installs the matching `basal-edge` native wheel for supported 3.0.7 platforms: Linux `x86_64` and
`aarch64` with glibc 2.28+ (`manylinux_2_28`, RHEL 8+, Debian 11+, Ubuntu 20.04+), Apple Silicon macOS
(Built for macOS 14 or later on Apple Silicon. The CPU path is tested on macOS 14 (in a virtual machine) and on macOS
15; Metal is tested on macOS 15. No Intel Mac support in 3.0.7.), and Windows `x64` (MSVC build; CPU + Vulkan). On Linux
`x86_64`, the base wheel includes CPU and Vulkan backends and `basal-edge-cuda` adds CUDA 12. The Linux `aarch64`
wheel is CPU-only.
The runtime computes exact two-way global attention (up to 4,096 tokens, causal above up to 8,192), runs one forward
per decision with no KV cache across calls, evaluates only the readout row after the last KV-producing layer, and
keeps token, per-layer embedding (PLE), and head tables memory-mapped on the host.

- **CPU serving:**
  - **Automatic AMX-BF16 and AMX-W8A16 (`BASAL_EDGE_PREFILL=auto`, Linux only):** on Linux x86_64 servers with AMX tile permission,
    `auto` selects `amx-bf16` for F16 / BF16 files and `amx-w8a16` for `Q8_0 + F16` files
    (`basal-omni-2.0-nano-edge-Q8.gguf` and `basal-omni-2.0-mini-edge-Q8.gguf`, offering a lower-memory option next to
    F16 without activation quantization loss). On an Intel Xeon Platinum 8460Y+ (8 physical cores): `nano` F16 `133 ms`
    @ 256 tok (`2,050/2,052` vs fp32), `mini` F16 `346 ms` @ 256 tok (`2,049/2,052` vs fp32), 44 bundled examples (best
    of 3): `7.98 dec/s` vs `5.44 dec/s` for eager BF16; automatic `amx-w8a16` (256 / 1,024 / 4,096 tok): `nano-edge-Q8`
    `144 / 749 / 4,105 ms` (`1.66×` BF16 `|dp|`), `mini-edge-Q8` `380.8 / 1,814.1 / 9,207.5 ms` (`1.62×` BF16 `|dp|`,
    `1,883/1,883` m >= 0.20).
  - **AMD Zen 4 and Zen 5 on Linux** use AVX-512 BF16 by default when available, selecting `avx512-bf16` for F16 / BF16 and
    `avx512-w8a16` for Q8 files. We measured both paths on the Zen 5 Ryzen AI Max+ PRO 395.
    Intel and Windows keep their previous CPU choices.
  - **Automatic AVX2 W8A16 (`BASAL_EDGE_PREFILL=auto`) and packed AVX2 F16 (`avx2-f16`)** remain available. On other
    AVX2 CPUs, `auto` selects `avx2-w8a16` for `Q8_0 + F16` files. We recommend **`basal-omni-2.0-nano-edge-Q8.gguf`**
    (`2,957 MiB` peak RSS, `569 / 2,897 / 14,100 ms` at 256 / 1,024 / 4,096 tok on 8 Xeon Platinum 8460Y+ cores
    restricted to AVX2, `2,041/2,052`, `1,890/1,890`, `1.60×` BF16 `|dp|`), with `basal-omni-2.0-nano-edge-F16.gguf`
    (`avx2-f16`: `641 ms` @ 256 tok, `4.6 GiB` RSS, `2,052/2,052`) as the exact alternative.
    `basal-omni-2.0-mini-edge-Q8.gguf` also passes `avx2-w8a16` (`2,194 / 11,239 / 50,911 ms`, `5,749 MiB` RSS,
    `1.55×` BF16 `|dp|`, `1,883/1,883`). Hardware laptop latency remains unmeasured. Keep `Q6` / `Q5` K-quant files on
    GPU / Metal.
- **Consumer NVIDIA GPUs (RTX 5080 SM120 and RTX 3090 SM86, tested on RunPod with preflight CUDA builds) and card-size
  guidance:** all four quantized tiers pass 2,052-decision parity on both cards (`100%` high-margin, `< 2×` BF16 `|dp|`,
  gold within 95% CI) and complete 16/16 matched 400×5 HTTP trials (4 / 16 concurrent clients, 0 errors); measured peak
  VRAM at 4,096 tokens sets the card-size guidance: **4 GB+ cards** for `basal-omni-2.0-nano-edge-Q8.gguf` (`2,866 MiB`
  RTX 5080 `7.8 / 17.4 / 100.5 ms`, HTTP `96.4 / 98.0 dec/s`; `2,834 MiB` RTX 3090 `13.0 / 30.0 / 144.0 ms`, HTTP
  `56.4 / 56.3 dec/s`) and `basal-omni-2.0-nano-edge-Q6.gguf` (`2,604 MiB` RTX 5080 `7.5 / 17.1 / 101.8 ms`, HTTP
  `99.0 / 100.7 dec/s`; `2,572 MiB` RTX 3090 `12.6 / 30.4 / 145.4 ms`, HTTP `57.6 / 57.4 dec/s`); **6 GB cards** for
  `basal-omni-2.0-mini-edge-Q5.gguf` (`4,942 MiB` RTX 5080 `20.4 / 50.7 / 246.2 ms`, HTTP `35.5 / 35.8 dec/s`;
  `4,910 MiB` RTX 3090 `31.5 / 82.0 / 347.8 ms`, HTTP `22.9 / 22.9 dec/s`); **8 GB cards** for
  `basal-omni-2.0-mini-edge-Q8.gguf` (`5,634 MiB` RTX 5080 `21.4 / 51.7 / 247.0 ms`, HTTP `34.5 / 34.7 dec/s`;
  `5,602 MiB` RTX 3090 `31.2 / 83.3 / 350.9 ms`, HTTP `22.4 / 22.6 dec/s`). The all-arch CUDA CI wheel was also verified
  on RTX 3090 (`11/11` engine tests pass, `176/176` rows bit-for-bit identical vs preflight). A physical 6 GB or 8 GB
  card run is still pending.
- **Native CUDA (`--edge-device cuda`) vs PyTorch `--table-offload` (H100 under a 6 GiB cap):** with compressed PLE /
  token uploads on matched 400×5 public HTTP traffic (4 / 16 concurrent clients, NVIDIA
  H100 80 GB capped to 6 GiB):
  - **`nano`:** use PyTorch `--mode fast-nocompile --table-offload auto` when the card is free (**`146.7 / 161.0 dec/s`**,
    exact BF16, peak `~6.06 GiB`), or native edge `basal-omni-2.0-nano-edge-Q8.gguf` (**`124.3 / 127.0 dec/s`**) /
    `basal-omni-2.0-nano-edge-Q6.gguf` (**`128.7 / 131.6 dec/s`**, peak `3,019 MiB` at 4,352 tok) when GPU memory is
    shared or under 6 GB (~half the memory).
  - **`mini`:** use native edge **`basal-omni-2.0-mini-edge-Q5.gguf`** first (**`62.0 / 62.8 dec/s`**, peak
    `5,361 MiB` at 4,352 tok; `basal-omni-2.0-mini-edge-Q8.gguf` **`62.5 / 63.3 dec/s`**, peak `6,063 MiB` at
    4,352 tok) — nearly 2× faster than PyTorch `--mode int8 --table-offload auto` W8A16 (`32.3 / 32.3 dec/s`, peak
    `5,831 MiB`).
  - Single-prompt native CUDA latency on H100 under `--edge-gpu-mb 6144` / `8192` (256 / 1,024 / 4,096 tokens): `nano`
    F16 `10.9 / 43.1 / 202.2 ms` (peak `4,823 MiB`), `nano-edge-Q6` `10.9 / 40.9 / 221.4 ms` (`3,019 MiB`),
    `mini-edge-Q8` `17.4 / 67.6 / 314.0 ms` (`6,063 MiB`), `mini-edge-Q5` `17.5 / 62.8 / 269.6 ms` (`5,361 MiB`).
    `mini` F16 needs an 11 GiB budget. These are H100-under-cap numbers; physical 6–8 GB cards will differ.
- **Vulkan** requests FP32 accumulation for matrix products and Flash Attention on every device. Activations stay
  in FP16 or FP32 by default. On Linux with RADV, the Radeon 8060S (Strix Halo) path uses tuned matrix tiles,
  reads inputs from shared memory and checks packed prompts against individual outputs at load.

## 6–8 GB NVIDIA GPUs in PyTorch (`--table-offload` and 1×128 W8A16)

`--table-offload auto|on` keeps Gemma 4's PLE table, token embeddings, and tied output head in pinned host memory
(auto-enabled on CUDA GPUs with `<= 10 GiB` effective VRAM) and fetches only requested option-code rows to the GPU.
On `mini` with `table_offload` enabled, `--mode int8` automatically selects weight-only 1×128 row-block int8 weights
with native BF16 activations (zero activation quantization error; runs on Turing `sm_75` through Blackwell `sm_120`).
`basal-omni-1.0-ultra` keeps its calibrated 128×128 W8A8 `--mode int8` path unchanged.

Measured on an NVIDIA H100 80 GB under `torch.cuda.set_per_process_memory_fraction` (`n=2,052` decisions including 4k
two-way prompts):

- **nano (`--mode fast-nocompile --table-offload auto`, bf16, 6.0 GiB cap):** `5.49 GiB` peak reserved (10 CUDA
  graphs), `11.4 ms` p50, `149.1 dec/s`, `100.00%` top agreement at margin >= 0.20, `0.00140` mean `|dp|` vs bf16.
- **mini (`--mode int8 --table-offload auto`, 1×128 W8A16 int8):** `5.91 GiB` peak reserved under a 6.0 GiB cap
  (`24.7 ms` p50, `100.00%` at margin >= 0.20, `0.00593` mean `|dp|` vs bf16; `5.86 GiB` in `--mode eager`) and
  `6.15 GiB` under an 8.0 GiB cap (12 CUDA graphs, `24.7 ms` p50, `51.4 dec/s`).

## Calibration

- **`--mode edge`** resolves `CALIBRATION.edge.<gguf-stem>.json` (beside `--gguf` or in the model folder, plus
  `.o2.json` for `--orders 2`), then `CALIBRATION.edge.json`, falling back to `CALIBRATION.json` (fitted on bf16
  readouts, with a start-up note). Every edge calibration file is bound to the served GGUF's SHA-256 `model_content`
  digest.
- **`--mode int8 --table-offload` on `mini`** resolves `quant` to `int8_w8a16` (distinct from 128×128 W8A8 `int8` in
  the inference signature and calibration engine check), loads `CALIBRATION.int8_w8a16.json` (or `--calibration
  <file>`), and refuses start-up without it unless `--no-calibration` is passed; `basal-calibrate` fits one on
  `int8_w8a16` readouts.

## Four quantized GGUF tiers and two-way reading gain

Four mixed-precision GGUF tiers for GPU and Metal backends (CUDA, Apple Silicon Metal, Vulkan with FP16/FP32
activations by default) were built with a 460-prompt two-way importance matrix (recipes in
[`tools/edge/recipes/`](../tools/edge/recipes/)). Verified on an NVIDIA H100 80 GB (`fp32`, batch size 1, `n=2,052`):

| Release file *(tier)* | Disk / Blocks | Recipe | vs BF16: top / m >= 0.20 / mean \|dp\| | vs FP32: top / m >= 0.20 / mean \|dp\| |
|---|---|---|---|---|
| `basal-omni-2.0-nano-edge-Q8.gguf` *(tier 1)* | `3.57 / 2.00 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v,o}` `F16` | `99.37%` / **100.00%** / `0.00818` | `99.46%` / **100.00%** / `0.00704` |
| `basal-omni-2.0-nano-edge-Q6.gguf` *(tier 2)* | `3.23 / 1.74 GiB` | `nano-Q8` + `tok` `Q6_K` + `blk.15..34` FFN `Q6_K` | `99.46%` / **100.00%** / `0.00901` | `99.46%` / **100.00%** / `0.00790` |
| `basal-omni-2.0-mini-edge-Q8.gguf` *(tier 1)* | `7.30 / 4.47 GiB` | `Q8_0`, PLE `Q6_K`, `attn_{q,k,v,o}` `F16` | `99.56%` / **100.00%** / `0.00576` | `99.46%` / **100.00%** / `0.00475` |
| `basal-omni-2.0-mini-edge-Q5.gguf` *(tier 2)* | `6.46 / 3.78 GiB` | `Q8_0`, PLE `Q6_K`, `tok` `Q6_K`, `blk.0..23` `attn_{q,k,v,o}` `F16`, `blk.24..41` FFN `Q5_K` | `99.51%` / **100.00%** / `0.00621` | `99.51%` / **100.00%** / `0.00524` |

On the NVIDIA H100 80 GB, all four quantized files passed the native CUDA cuBLAS and Vulkan checks against FP32
on 2,052 public decisions. Each matched every high-margin answer, stayed below twice the BF16 mean probability
error and had a paired 95% confidence interval for the change in gold accuracy that included zero.
The [Vulkan measurements](../native/edge/BENCHMARKS.md#vulkan-on-nvidia-h100) used the final Linux wheel on
RunPod with FP32 accumulation and integer dot products off.

| File | CUDA mean `\|dp\|` (× BF16) | Vulkan mean `\|dp\|` (× BF16) | CUDA gold change in pp [95% CI] | Vulkan gold change in pp [95% CI] | CUDA peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nano-edge-Q8` | 0.00781 (1.78×) | 0.00704 (1.60×) | +0.00 [-0.38, +0.35] | +0.00 [-0.29, +0.29] | 3,279 MiB |
| `nano-edge-Q6` | 0.00854 (1.94×) | 0.00789 (1.79×) | +0.00 [-0.35, +0.35] | -0.05 [-0.35, +0.25] | 3,019 MiB |
| `mini-edge-Q8` | 0.00505 (1.65×) | 0.00477 (1.55×) | -0.15 [-0.44, +0.15] | -0.20 [-0.49, +0.10] | 6,063 MiB |
| `mini-edge-Q5` | 0.00571 (1.86×) | 0.00525 (1.71×) | -0.10 [-0.39, +0.15] | +0.00 [-0.29, +0.25] | 5,361 MiB |

On the Intel Xeon Platinum 8460Y+, CPU `amx-w8a16` measured `1.66×` the BF16 error for `nano` Q8 and `1.62×` for
`mini` Q8 (mean `|dp|` `0.00497`, gold change `-0.24 pt`, 95% CI `[-0.58, +0.05]`).

**Two-way vs one-way gain:** reading these models two-way adds **+3.0 percentage points** on the 2,045-decision public
gold set (NVIDIA H100 80 GB, FP32: `nano` `+3.08 pt` `[+1.42, +4.71]`, `mini` `+2.98 pt` `[+1.30, +4.82]`; one-way
shifts probabilities by `~0.16` mean `|dp|`). In stock one-way `llama.cpp` over 200 stratified gold decisions (Linux
x86_64 CPU), the shipped files shift probabilities by `0.1346` (`nano-edge-F16`, two-way gain `+3.00 pt`), `0.1339`
(`nano-edge-Q8`, `+2.00 pt`), and `0.1483` (`mini-edge-F16`, `+4.50 pt`) — **`15×–19×`** (`nano`) and **`26×–32×`**
(`mini`) larger than the shipped files' quantization error (`0.1308–0.1501` and `+2.5–6.0 pt` on the pre-recut
quantized files; full breakdown in [EDGE.md](EDGE.md#two-way-vs-one-way-gain)).

## Limits

- **K-quant files (`Q6` / `Q5`) on non-AMX CPUs:** ggml's generic CPU kernels quantize activations for K-quant matmuls
  (for example, original `mini` tier 2 on Xeon Platinum 8460Y+ default ggml reached `2.63×` BF16 mean `|dp|` with a
  high-margin miss). On x86_64 CPUs, use `basal-omni-2.0-nano-edge-Q8.gguf` / `basal-omni-2.0-mini-edge-Q8.gguf`
  (automatic W8A16 on Linux AMX, Linux AMD AVX-512 BF16 and AVX2) or `F16` files. Keep `Q6` / `Q5` files on GPU / Metal.
- **Raspberry Pi 5 (`aarch64`)** ran `nano` Q6 and Q8 in about 3.7 seconds per 256-token decision on four cores
  with a pre-release ARM wheel. Neither met the release accuracy rule. We observed no throttling.
- **macOS:** Built for macOS 14 or later on Apple Silicon. The CPU path is tested on macOS 14 (in a virtual machine)
  and on macOS 15; Metal is tested on macOS 15. Intel Macs are not supported in 3.0.7.
- **Windows:** the Windows wheel is built with MSVC covering AVX2, AVX-VNNI (laptops), and AVX-512 on CPU, with no AMX
  (the custom `amx-bf16` and `amx-w8a16` paths are Linux only). The Vulkan module is packaged, but CI has not run it on
  a GPU yet.
- **Physical 6 GB / 8 GB NVIDIA GPUs:** a physical 6 GB or 8 GB card run is still pending; CUDA numbers were measured
  on an NVIDIA H100 80 GB under a process memory cap, an RTX 5080 (16 GB), and an RTX 3090 (24 GB; both consumer cards
  tested on RunPod with preflight CUDA builds).
- **`mini` on an AVX2 CPU:** slow (`2,194 ms` per 256-token decision for `basal-omni-2.0-mini-edge-Q8.gguf` on 8 Xeon
  Platinum 8460Y+ cores restricted to AVX2; hardware laptop latency remains unmeasured); recommend
  `basal-omni-2.0-nano-edge-Q8.gguf` on AVX2 laptops or run `mini` on AMX, Metal, Vulkan, or CUDA.
- **`F16` on a Mac's CPU:** slower than PyTorch; use Metal (`--edge-device auto` or `metal`, tested on macOS 15), where
  both F16 and the quantized tiers run cleanly.

## Upgrading from 3.0.6

`pip install -U "basal-engine[edge]"` (plus `pip install basal-edge-cuda` for native CUDA on Linux x86_64). Existing
3.0.6 models load, answer, and validate their calibration files as before.
