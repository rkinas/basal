# ggml integration and patch inventory

Edge builds the ggml subdirectory of llama.cpp at [5e2a182d83913362371493031fe8f3a0c3aa1d82](https://github.com/ggml-org/llama.cpp/tree/5e2a182d83913362371493031fe8f3a0c3aa1d82/ggml). `CMakeLists.txt:57–63` pins the archive and SHA-256 digest. The wheel builds customize configuration and linking. Linux Vulkan builds also apply one device-specific patch to a copy in the build directory.

Numbered Edge locations below refer to Edge revision `e3a1886a`, relative to `native/edge`, and the ggml revision above. The test scripts live in `tests/`. An offline `FETCHCONTENT_SOURCE_DIR_LLAMA_CPP` override bypasses the archive check. Verify the checkout and its `ggml/` working tree separately when using it.

## Vulkan matrix tiles

[strix-halo.patch](patches/strix-halo.patch) changes the large KHR cooperative-matrix tiles in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`. It targets the 40-CU RADV Strix Halo UMA device with wave32 control. With FP32 accumulation, the dense F16 pipeline uses a 128 × 128 × 16 tile across eight wave32 subgroups. The Q8_0 pipeline dequantizes into a 64 × 64 × 32 tile across four wave32 subgroups. Narrow matrices, integer matmuls, indexed matmuls and attention retain the upstream configurations.

The reduced Q8_0 tile changes the workgroup count used to split large dot products across workgroups. Keep the original 128 × 128 grid for that heuristic. On the all-Q8 nano development file, using the new tile for the heuristic changed 68 of 149 sampled readouts. Keeping the original grid reproduced all 2,052 standalone hidden states bit for bit with the same shader compiler.

CMake uses `patch` with zero fuzz and leaves the pinned checkout intact. Without the tool, CMake warns and retains the upstream tiles. When updating the pin, check the KHR pipeline registrations, large tile index, subgroup size, split-K heuristic and Q8_1 precision gate. Run the Vulkan tests below and replay both standalone and grouped public prompts before accepting new tiles.

## Runtime workarounds

| Edge location | Reason and behavior | Verification | Upstream relevance |
| --- | --- | --- | --- |
| `src/cpu.cpp:220–236`, `CpuPool::packed_type` | For a single 32-element quantization block, a full AMX tile can accumulate stale output. Skip the AMX buffer for K = 32. The relevant initialization and accumulation are in `ggml/src/ggml-cpu/amx/mmq.cpp:2024–2113`. | `test_forward.py --check-amx` includes the explicit ggml Q8_0 case with per-layer width 32, full tiles, reversed order and a NumPy oracle. | The kernel initialization issue is a potential upstream fix. The buffer exclusion belongs to Edge. |
| `src/edge.cpp:308–323`, `src/graph.cpp:43–57` | ggml AMX packed weights assume one weight plane per stream. Run those prompts individually. Edge AMX panels share prefill rows and preserve independent readouts. | `test_forward.py:290–335,354–381` checks solo and packed calls, both input orders and explicit CPU paths. | Edge graph layout and dispatch policy. |
| `src/edge.cpp:23–42,129,148–149,193–196`, `src/graph.cpp:187–193` | Vulkan integer dot and KHR cooperative matrices can each select Q8_1 activations. Default to integer dot off and a minimum FP16 activation precision for quantized matrix products. The explicit override returns both decisions to the backend. | `check_vulkan_env.py` tests first load and override precedence. `test_forward.py --device vulkan` checks the device policy and reference outputs. See [KHR results](BENCHMARKS.md#vulkan-activation-precision). | Edge precision policy using existing ggml functionality. |
| `src/edge.cpp:114–120,214–293`, `src/graph.cpp:89–103,151–174` | CUDA attention uses 256-token buckets. Packing mini's per-layer embedding projection can change reduction order. Keep the projection and attention separate and check each enabled pack width against solo outputs on load. | `test_forward.py --device cuda` exercises the bucket boundaries and reverse order. [CUDA packing](BENCHMARKS.md#cuda-packing) records the negative control and full replay. | Edge batch invariance requirement. |
| `src/edge.cpp:63–79,155–191` | Reserve for CUDA conversion workspace and reject an over-budget graph before inference. | `test_forward.py --device cuda` tests refusal. [CUDA prefill](BENCHMARKS.md#cuda-prefill) records the measured device peak and capacity. | Edge memory budget policy. |
| `src/weights.cpp` (`exact_upload`), `src/graph.cpp` (`Graph::run`) | A device decoder can change signed zeros or flush half subnormals. Probe each table format at load and use the host decoder on mismatch. Encode Q6_K padding with signed codes of zero. | `check_gather.py` compares with FP32 table fixtures. Native Metal on M4 Pro required host Q6_K decoding. | Edge checks existing ggml operations. The signed-zero difference may be relevant to ggml Metal. |
| `src/vulkan.cpp`, `src/graph.cpp`, `src/edge.cpp` | On RADV Strix Halo use FP32 accumulation and import aligned host inputs. Keeping inputs out of the scratch allocator stabilizes the 16-byte K/V alignment that selects flipped KHR attention. Each packed prompt keeps its own attention geometry and zero padding. | `test_forward.py --device vulkan` exercises both pack orders, mixed directions and overlapping gather. `check_gather.py` checks the decoded rows. | The pinned Vulkan backend implements `ggml_backend_dev_buffer_from_host_ptr` for aligned, coherent host pages even though the generic device capability flag is false. Edge checks the returned buffer and falls back on failure. |

The precision setter is part of the pinned public API in `ggml/include/ggml.h:1304`, implemented at `ggml/src/ggml.c:3336`. The pinned Vulkan backend already has `ggml_vk_src1_prec_allows_q8` at `ggml/src/ggml-vulkan/ggml-vulkan.cpp:7292–7304`. Its KHR integer pipeline registrations at lines 3216–3229 and precision check at lines 7715–7716 explain why disabling the dot product extension alone is insufficient on RDNA3 and RDNA4.

## Build customizations

| Edge location | Purpose | Verification | Upstream relevance |
| --- | --- | --- | --- |
| `CMakeLists.txt:23–33` | Prefer cuBLAS over MMQ to preserve floating-point prefill activations. Keep the explicit MMQ build option. | [CUDA prefill comparison](BENCHMARKS.md#cuda-prefill) and `test_forward.py --device cuda`. | Edge defaults. |
| `CMakeLists.txt:42–55,87–113` | Select the CUDA 12 toolkit and matching shared libraries, set wheel search paths and install the needed ggml modules and license files. | `check_wheel.py --cuda` verifies installed library placement and CUDA runtime dependency resolution. | Edge wheel packaging. |

Edge owns the AVX2 and AMX custom operations in `src/avx2.cpp`, `src/bf16.cpp` and `src/q8_panel.h`. The two W8A16 paths use different layouts for the same Q8_0 scales and bytes. Check automatic selection, explicit overrides and packing with `test_forward.py --check-avx2` and `--check-amx` on the respective CPUs. The optional `test_q8_panel` target checks the AMX decoder. The ggml checkout stays unchanged.
