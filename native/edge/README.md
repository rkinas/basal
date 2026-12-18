# Gemma 4 decision runtime

The runtime reads nano (E2B) and mini (E4B) GGUF files using the ggml revision pinned in [CMakeLists.txt](CMakeLists.txt). It computes one final hidden row per prompt. It keeps no KV cache across calls.

## Python wheels

`basal-engine[edge]` installs the matching `basal-edge` wheel. It exposes `basal_edge.lib_path()` for the engine's ctypes binding. An explicit `BASAL_EDGE_LIB` takes precedence. The wheel contains the native libraries, LICENSE and NOTICE. It contains no model files. Keep the model directory for its tokenizer, configuration and calibration.

The [wheel workflow](../../.github/workflows/edge.yml) builds and tests wheels without publishing them. Linux release wheels target glibc 2.28 or newer. The x86_64 base includes CPU variants and a Vulkan plugin that uses the system's `libvulkan.so.1`. CPU inference works without the loader. The aarch64 base is CPU-only and selects a ggml kernel at runtime, starting with NEON and using instructions such as dot product where available. The CUDA add-on is for Linux x86_64.

For a local wheel, build from the repository root with Python 3.10+ and the compiler and SDK for the target. Use a separate environment per platform. Local builds inherit the host's runtime requirements. To reproduce the release ABI, use the pinned containers and audit steps in the workflow.

```sh
# Linux x86_64 or Windows x64 with the Vulkan SDK. Linux Vulkan builds require patch.
python -m pip wheel --no-deps -w dist ./native/edge -Ccmake.define.GGML_VULKAN=ON

# Linux aarch64 with CPU dispatch
python -m pip wheel --no-deps -w dist ./native/edge -Ccmake.define.GGML_CPU_ALL_VARIANTS=ON -Ccmake.define.GGML_BACKEND_DL=ON

# Apple Silicon with embedded Metal source
MACOSX_DEPLOYMENT_TARGET=14.0 python -m pip wheel --no-deps -w dist ./native/edge \
    -Ccmake.define.CMAKE_OSX_ARCHITECTURES=arm64 -Ccmake.define.CMAKE_OSX_DEPLOYMENT_TARGET=14.0
```

The Apple Silicon wheel is built for macOS 14+ and tested on macOS 15.

In a fresh environment on the target machine, install the engine and SDK from the checkout alongside the built wheel. Use `--find-links` to resolve the extra from the local output directory.

```sh
python -m pip install --find-links dist ./clients/python ".[edge]" numpy gguf
python -I native/edge/tests/check_wheel.py
basal-bench --model /path/to/nano --modes eager-fp32 edge@/path/to/nano.gguf --n 44 --lat-n 1
```

The benchmark uses two option orders per decision. Set `BASAL_DEVICE=cpu` for an eager CPU reference, `BASAL_EDGE_DEVICE=cpu` or `metal` for the native device, and `BASAL_EDGE_THREADS` for the native CPU worker count. Set the eager thread count separately, for example with `OMP_NUM_THREADS`. The server uses `--mode edge --gguf /path/to/nano.gguf --edge-device auto`.

### Linux CUDA add-on

Use the CUDA 12.9 toolkit, including the NVML development header (`nvml.h`), to build the separate `basal-edge-cuda` wheel. Install it alongside the matching base wheel. It adds `libggml-cuda.so` beside the base library and has its own license directory. GPU execution requires a compatible NVIDIA driver. Pip supplies the CUDA 12 runtime and cuBLAS libraries, so the machine running the model can omit the toolkit.

```sh
python -m pip wheel --no-deps -w dist ./native/edge/cuda
python -m pip install --find-links dist basal-edge-cuda
python -I native/edge/tests/check_wheel.py --cuda
```

The check verifies plugin placement, CPU execution and resolution of CUDA 12 libraries from the installed NVIDIA packages with the library search path cleared. It runs without a GPU. To exercise CUDA on a GPU host, set `BASAL_EDGE_DEVICE=cuda` for the benchmark.

CUDA builds default to `GGML_CUDA_FORCE_CUBLAS=ON`. Quantized prefill uses dequantized weights and half-precision activations on the tested H100. Single-row readouts can still use ggml's MMVQ kernels. To test MMQ instead, configure a fresh build with `-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_CUDA_FORCE_MMQ=ON`. For the CUDA wheel pass `-Ccmake.define.GGML_CUDA_FORCE_CUBLAS=OFF -Ccmake.define.GGML_CUDA_FORCE_MMQ=ON` to `pip wheel`. See [CUDA measurements](BENCHMARKS.md#cuda-prefill) for the accuracy and speed tradeoff.

## Build and stage

Use CMake 3.24+, a C++17 compiler and a fresh build directory per target. Run from the repository root. Add the target flags below to the configure command.

```sh
cmake -S native/edge -B build/edge -DCMAKE_BUILD_TYPE=Release
cmake --build build/edge --config Release --parallel 4
cmake --install build/edge --config Release --prefix build/edge-stage
```

| Native target | Additional CMake flags | Files to keep together under the staging prefix |
| --- | --- | --- |
| Linux x86_64 CPU + Vulkan | `-DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON -DGGML_VULKAN=ON` | `lib/libbasal_edge.so`, `lib/libggml*.so*` including the CPU and Vulkan modules |
| Windows x86_64 CPU + Vulkan | `-G "Visual Studio 17 2022" -A x64 -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON -DGGML_VULKAN=ON` | `bin/basal_edge.dll`, `bin/ggml*.dll` |
| macOS arm64 CPU + Metal | `-DCMAKE_OSX_ARCHITECTURES=arm64 -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON` | `lib/libbasal_edge.dylib` |
| Standalone Linux x86_64 CUDA | `-DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON -DGGML_CUDA=ON` | Same as Linux, with the CUDA module |

Vulkan needs the SDK with `glslc` and SPIRV-Headers. CUDA needs a compatible toolkit and driver. The H100 test used CUDA 12.9 and `-DCMAKE_CUDA_ARCHITECTURES=90`. Leave architectures at the pinned ggml defaults for a general CUDA build. Omit GPU flags for CPU only. For a single CPU library, set `GGML_CPU_ALL_VARIANTS`, `GGML_BACKEND_DL` and `BUILD_SHARED_LIBS` to `OFF`. For offline builds use `-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp` at revision `5e2a182d83913362371493031fe8f3a0c3aa1d82`.

Include the ggml license from [NOTICE](../../NOTICE). Preserve Linux SONAME filenames when packaging. Dynamic builds find modules beside the runtime, including when loaded by Python. The Linux install uses `$ORIGIN`.

Fresh x86_64 builds enable ggml's tiled llamafile matrix multiplication. Set `-DGGML_LLAMAFILE=ON` explicitly when reusing an older CMake cache. See [CPU measurements](BENCHMARKS.md) for timings and parity results.

## ABI v1

See [basal_edge.h](include/basal_edge.h). Pass a UTF-8 path to `basal_edge_load`, inspect dimensions and the selected backend with `basal_edge_info`, and serialize calls on each handle. Keep the GGUF unchanged until `basal_edge_free`.

- `basal_edge_forward` takes consecutive unpadded int32 token IDs, one positive length and one uint8 direction per prompt. Supply space for `n * hidden` fp32 values. A direction of 1 enables bidirectional global attention up to 4,096 tokens. A direction of 0 keeps global attention causal up to 8,192. Sliding layers always use their causal window.
- `max_batch_tokens` limits the sum of input lengths and defaults to 4,096. Compatible CPU, CUDA and Radeon 8060S (RADV) prompts can share a graph. Other GPU backends and batches with ggml AMX weight buffers run prompt by prompt. Each prompt produces all keys and values through the final KV-producing layer, then only its readout row continues.
- `basal_edge_head_rows` returns the requested unscaled fp32 code vectors. The caller computes option dot products, logit softcap and probabilities. Check return codes and the error buffer on load and forward.

## Devices and memory

`auto` tries an available GPU then CPU. Explicit `cpu`, `metal`, `vulkan` and `cuda` require that backend. CPU thread count 0 selects physical cores. The Linux pool honors process affinity and prefers one NUMA node. Set `BASAL_EDGE_CPU_ISA` before the first load to test an installed variant (`avx2`, `avx-vnni`, `avx512-vnni`, `amx-int8`). The default is automatic. Set `BASAL_EDGE_REPACK=0` to disable ggml CPU repacking.

The CPU default is `BASAL_EDGE_PREFILL=auto`. The loader checks every transformer matrix, including the per-layer projection and all readout layers. Token embeddings, per-layer embeddings and the output head are separate tables. A Q6_K per-layer embedding is fine even when all transformer matrices use Q8_0. The startup line shows the selection and reason, for example `prefill=avx2-w8a16(auto) reason=avx2+q8_0`.

The first usable column wins. Linux on AMD Zen 4 and Zen 5 (CPUID vendor `AuthenticAMD`) selects the AVX-512 prefill kernels automatically when BF16 is available. Intel CPUs retain AMX, AVX2 or ggml dispatch. Windows keeps its AVX2 or ggml choices. On any compatible Linux CPU, `BASAL_EDGE_PREFILL=avx512-bf16` or `avx512-w8a16` explicitly requests that kernel. An explicit `BASAL_EDGE_CPU_ISA=avx2` or `avx-vnni` keeps automatic prefill on the AVX2 column.

| Transformer matrices | Linux with active AMX and OS tile permission | Linux on AMD x86_64 with AVX-512 F, BW, VL and BF16 | x86_64 with AVX2, FMA and F16C |
| --- | --- | --- | --- |
| F16 and BF16 only | `amx-bf16` | `avx512-bf16` | `ggml` |
| At least one Q8_0, all others Q8_0, F16 or BF16 | `amx-w8a16` | `avx512-w8a16` | `avx2-w8a16` |
| Any other type, including a single Q5_K or Q6_K readout | `ggml` | `ggml` | `ggml` |

All W8A16 paths require contiguous Q8_0 matrices with dimensions divisible by 32. AMX W8A16 also requires AVX-512 BF16, FMA and F16C. AVX2 prefill panels require contiguous matrices with a multiple of 16 outputs. AVX-512 prefill requires contiguous panels with both dimensions divisible by 32, compiler support for BF16 intrinsics and OS support for XMM, YMM, opmask and ZMM state. If a 32-output AVX-512 panel does not fit, automatic selection tries the 16-output AVX2 layout for compatible Q8 files or all-F16 prefill weights. Unsupported layouts fall back to ggml. Set `BASAL_EDGE_PREFILL` to a path in the table to require it. The AVX-512 and W8A16 modes reject incompatible CPUs and weights.

On AVX-512 BF16, the loader converts F16 and BF16 prefill weights into pairs of BF16 values for 16 adjacent output channels. Q8_0 panels keep the original scales and bytes. Workers decode two panels at a time into 32 KiB of BF16 scratch and reuse them across up to 256 prompt rows. The kernel applies `vdpbf16ps` to BF16 weights and activations, accumulating in FP32. Q8_0 readouts use mapped rows with FP32 inputs and sums. F16 and BF16 readouts use ggml. See [Ryzen AI Max+ measurements](BENCHMARKS.md#hp-z2-mini-g1a).

On AVX2 laptops, start with nano tier 1 (nano-edge-Q8). The Linux and Windows x64 kernels pack the original Q8_0 scales and signed bytes at load. Each worker decodes 16 KiB of FP32 values at a time and reuses them across prompt rows. Packed F16 and BF16 matrices retain their original bits. These kernels use FP32 inputs and accumulation even for short prompts. Q8_0 readouts use mapped rows with FP32 inputs and sums. F16 and BF16 readouts use ggml. See [AVX2 measurements](BENCHMARKS.md#avx2-w8a16).

On AMX, each worker decodes 32 KiB of BF16 tiles at a time and reuses them across prompt rows. Activations stay in BF16 with FP32 accumulation. Q8_0 readouts use mapped rows with FP32 inputs and sums. See [AMX measurements](BENCHMARKS.md#amx-w8a16).

Use `BASAL_EDGE_PREFILL=ggml` to force the backend's kernels. Setting `BASAL_EDGE_PREFILL=amx-bf16` explicitly also permits mixed files on supported CPUs. It packs aligned F16, BF16 and Q8_0 prefill matrices into BF16 panels at load, accumulating products in fp32. Other types such as Q5_K and Q6_K use ggml, as do short inputs and readout rows. MSVC builds omit AMX.

With automatic AVX2 W8A16, AVX-512 or AMX prefill and memory-mapped readout weights, consecutive prompts with the same padded length (32 through 480 tokens in steps of 32) share projection and MLP matrix multiplies. Attention masks, positions and readout operations stay separate per prompt. For best throughput, group similar lengths before calling `basal_edge_forward`. The engine does this automatically.

CUDA cuBLAS builds can combine up to four consecutive prompts totaling at most 256 tokens. They share the transformer projections and feed-forward layers. Attention and the projection for per-layer embeddings retain each prompt's standalone shape. On load, the runtime confirms each pack fits the single-prompt plan. It then compares deterministic prompts run alone and packed in both orders, using the loaded weights. A bitwise mismatch or a recoverable packed-graph error disables packing for that model. The probe samples a few inputs and cannot cover every kernel and input combination.

`BASAL_EDGE_CUDA_BATCH=auto` (the default) and `4` request up to four prompts. Set `2` to cap the pack at two, or `1` to skip the check and execute one prompt at a time. The device description reports the active limit in `cuda_rows`, the status in `cuda_pack` and the check duration in `cuda_check_ms`. MMQ builds and models without room for a pack remain at one prompt.

On x86_64 CPUs with AVX2, FMA and F16C, set `BASAL_EDGE_PREFILL=avx2-f16` to pack the F16 prefill matrices at load. The kernel reorders the original half-precision values into groups of 16 outputs. It processes up to six tokens per tile with fp32 activations and accumulation. Prompts shorter than 32 tokens, unsupported shapes and the final readout layers stay on ggml. CPU load rejects non-F16 prefill weights in this mode.

F16 packing adds two bytes per packed weight alongside the file mapping. A Q8_0 panel uses 34 bytes per 32 weights. Linux can reclaim the original file-backed pages.

Vulkan disables the integer dot product path by default and requires at least FP16 activations for matrix multiplies with quantized weights, including KHR cooperative matrices. The device description reports `vk_integer_dot_policy=off vk_activations=f16-or-f32`. To let ggml choose both settings, set `BASAL_EDGE_VULKAN_INTEGER_DOT=1` before the first load. This reports `vk_integer_dot_policy=allowed vk_activations=backend`. An existing `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` takes precedence. ggml checks for its presence, so even `0` disables the path. Dynamic and Vulkan builds set the process-wide policy at first backend registration, including a CPU-first load.

On every Vulkan device the runtime requests FP32 accumulation for matrix products and Flash Attention and reports `vk_acc=f32`, including when the integer dot override is active. This keeps long sums in FP32 even when both input operands use FP16.

On the Radeon 8060S with RADV (`STRIX_HALO`), the [Linux Vulkan patch](PATCHES.md#vulkan-matrix-tiles) tunes large F16 and Q8_0 matrix products for 40 compute units. With the default activation policy, the runtime also fuses GEGLU and passes the sliding window size to Flash Attention. The device description adds `strix=1` and the size of the imported input buffer in `vk_inputs`. If the memory budget and driver allow, the runtime gathers token and per-layer rows into coherent host pages that Vulkan reads directly. The same allocation holds the position vectors and attention masks. Without an import, the runtime uses ordinary uploads and runs each prompt separately.

With imported inputs, up to four adjacent prompts in the same 32-token bucket (64 tokens or longer) can run together within 4,096 padded tokens and the configured capacity. Each prompt keeps its own attention block and prefill matrix shape. The readout multiplies share the weights across up to four vectors. When two full groups have matching shapes and both tables decode on the GPU, the next group can gather into a spare region while the current group runs.

At load, the runtime sizes the largest bucket for each pack width against the GPU budget. It then verifies packed outputs against standalone outputs in both orders on the loaded weights. The device description reports the maximum width in `vk_rows` and the result in `vk_pack`. A failed check disables packing for that model.

Token, per-layer and head tables stay memory-mapped on the host for both values of `host_tables`. Only gathered rows transfer. For F16, Q8_0, IQ4_XS and Q6_K the runtime tests the device's `GET_ROWS` output against the host decoder at load. The sample includes signed zeros and subnormal scales. Each table that passes transfers in its original format. An unsupported operation or bit mismatch selects host decoding and FP32 transfer for that table. The device description shows the two actual transfer types in token and per-layer order, for example `upload=q8_0/iq4_xs`.

`--edge-threads` controls host gathering on GPU too. Zero selects up to eight available physical cores, and one runs inline. For larger transfers the default build reuses CPU workers that sleep between requests. Small transfers run inline to avoid wakeup costs. The device description reports the pool size as `gather_threads`.

GPU load checks transformer weights, the graph arena at the largest supported prompt within capacity, and a reserve for the driver and kernel workspace. CUDA reserves at least 896 MiB, increasing this to 768 MiB plus the largest prefill conversion workspace rounded up to 16 MiB when needed. Other GPU backends reserve 384 MiB. Driver allocations can vary.

The limit is the smaller of reported free memory and a nonzero `gpu_budget_mb` in MiB. When the compressed plan exceeds the budget, the loader also tries FP32 uploads before reducing capacity. On the H100, mini tier 1 needed a 6,095 MiB budget for 4,096 tokens and accepted 4,352 causal tokens at 6,144 MiB. A display or another process can leave too little free memory on a 6 GiB card. If the requested graph exceeds the budget, load reports the largest context that fits. Lower `--edge-batch-tokens` to the suggested value or use a smaller file such as mini tier 2. At 6,000 MiB the mini tier 1 limit was 3,584 tokens.

## Check and measure

The synthetic test needs NumPy and `gguf>=0.19`. It compares against an independent full-row reference and checks exact packed and reversed results. Change the library path and `--device` for other targets.

```sh
lib=build/edge-stage/lib/libbasal_edge.so
python native/edge/tests/test_forward.py "$lib" --device cpu
python native/edge/bench.py model.gguf --lib "$lib" --threads 8 --batch-sizes 1 --warmup 1 --reps 3
python native/edge/tests/parity_dump.py public-reference model.gguf --lib "$lib" --out candidate
python tools/edge/compare.py public-reference candidate --gate runtime
```

On a GPU with two available CPU cores, run `python native/edge/tests/check_gather.py "$lib" --device cuda` (or `metal` or `vulkan`). It compares raw hidden-state bits against an equivalent FP32 table fixture across thread counts, changing batch lengths and padding.

The parity commands use the separate quality tools and a public reference dump. Benchmark JSON reports warm median latency, throughput and process peak RSS. Measure device memory separately.

Run `python -I native/edge/tests/check_wheel.py --check-avx2` on a supported x86_64 host to test the installed AVX2 variant. For a build with dynamic CPU variants, use `BASAL_EDGE_CPU_ISA=avx2 python native/edge/tests/test_forward.py "$lib" --check-avx2`. These checks cover automatic and forced selection, rejected matrix layouts, mixed files and bitwise agreement between single and batched prompts in both orders. To check packed F16, set `BASAL_EDGE_PREFILL=avx2-f16` before running the ordinary CPU forward test.

Build and run the standalone `test_dispatch` CMake target on any host to check the CPU and Radeon selection rules. On Linux with AVX-512 BF16, run `python native/edge/tests/test_forward.py "$lib" --check-avx512` to test automatic selection, explicit overrides and bitwise packing with F16, BF16 and mixed files. Use `--check-amx` on an AMX-BF16 host with AVX-512 BF16 and OS tile permission. On x86_64 Linux the optional CMake target `test_q8_panel` checks all 16,777,216 half-scale and signed-byte combinations against the ggml decoder.
