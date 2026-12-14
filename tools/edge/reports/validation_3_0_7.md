# basal 3.0.7 Edge Internal Validation Matrix

Generated directly from raw parity (`compare.py` / `quant_eval.py`), `bench.py`, and VRAM log files on `f6` and Apple M4 Pro. Every measured cell covers all **2,052** public parity decisions (`2,045` gold in `445` groups; `margin >= 0.20`: `1,890` nano / `1,883` mini) against the PyTorch FP32 reference (`bf16` baseline `mean |dp|`: `0.004402` nano, `0.003065` mini; `2×` ceiling: `0.008804` nano, `0.006130` mini).

## 1. Final Artifact Inventory

| File | Model | Artifact path (`edge307/...`) | Recipe | Disk | GPU blocks | PLE / token_embd |
|---|---|---|---|---:|---:|---|
| `nano-f16` | `nano` | `edge307/runtime/nano-f16.gguf` | F16 export | `8.637 GiB` | — | F16 mmap |
| `nano-tier1` | `nano` | `edge307/quality/gguf/nano-tier1.gguf` | `tools/edge/recipes/nano-tier1.json` | `3.573 GiB` | `1.998 GiB` | `1.162 / 0.398 GiB` |
| `nano-tier2` | `nano` | `edge307/quality/gguf/nano-tier2-recut.gguf` | `tools/edge/recipes/nano-tier2.json` | `3.227 GiB` | `1.743 GiB` | `1.162 / 0.308 GiB` |
| `mini-f16` | `mini` | `edge307/runtime/mini-f16.gguf` | F16 export | `13.917 GiB` | — | F16 mmap |
| `mini-tier1` | `mini` | `edge307/quality/gguf/mini-tier1-ple-q6k.gguf` | `tools/edge/recipes/mini-tier1.json` | `7.302 GiB` | `4.470 GiB` | `2.153 / 0.664 GiB` |
| `mini-tier2` | `mini` | `edge307/quality/gguf/mini-tier2-ple-q6k.gguf` | `tools/edge/recipes/mini-tier2.json` | `6.464 GiB` | `3.783 GiB` | `2.153 / 0.513 GiB` |

## 2. Coverage Matrix (2,052 Public Decisions vs FP32)

| File | PyTorch FP32 bs=1 | CUDA cuBLAS | Vulkan (int-dot off) | CPU amx-w8a16 | CPU amx-bf16 | CPU avx2-f16 | Metal (Apple Silicon) |
|---|---|---|---|---|---|---|---|
| `nano-f16` | N/A | **PASS** `dp=0.00151` (`0.34×`), `m02=1890/1890`, `gold +0.00pt [-0.15,+0.15]` (job `67538892`) | **GAP** (not measured on final file) | N/A | **PASS** `dp=0.00131` (`0.30×`), `m02=1890/1890`, `gold +0.00pt [+0.00,+0.00]` (job `67538886`) | **PASS** `dp=0.00014` (`0.03×`), `m02=1890/1890`, `gold +0.00pt [+0.00,+0.00]` (job `67538927`) | **PASS** `dp=0.00023` (`0.05×`), `m02=1890/1890`, `gold +0.00pt [+0.00,+0.00]` (job `local-mac-m4pro (bitwise re-verified in final-f98c9b7af337/metal-full)`) |
| `nano-tier1` | **PASS** `dp=0.00704` (`1.60×`), `m02=1890/1890`, `gold +0.00pt [-0.29,+0.30]` (job `67538926`) | **PASS** `dp=0.00781` (`1.78×`), `m02=1890/1890`, `gold +0.00pt [-0.38,+0.35]` (job `67539023`) | **PASS** `dp=0.00723` (`1.64×`), `m02=1890/1890`, `gold -0.05pt [-0.39,+0.29]` (job `67539071`) | **PASS** `dp=0.00730` (`1.66×`), `m02=1890/1890`, `gold -0.15pt [-0.48,+0.19]` (job `67539081`) | N/A | N/A | **GAP** (not measured on final file) |
| `nano-tier2` | **PASS** `dp=0.00790` (`1.80×`), `m02=1890/1890`, `gold -0.10pt [-0.39,+0.20]` (job `67539058`) | **PASS** `dp=0.00854` (`1.94×`), `m02=1890/1890`, `gold +0.00pt [-0.35,+0.35]` (job `67539038`) | **PASS** `dp=0.00797` (`1.81×`), `m02=1890/1890`, `gold -0.15pt [-0.45,+0.15]` (job `67539072`) | N/A | N/A | N/A | **GAP** (not measured on final file) |
| `mini-f16` | N/A | **PASS** `dp=0.00125` (`0.41×`), `m02=1883/1883`, `gold +0.10pt [+0.00,+0.25]` (job `67538885`) | **GAP** (not measured on final file) | N/A | **PASS** `dp=0.00086` (`0.28×`), `m02=1883/1883`, `gold +0.00pt [-0.15,+0.15]` (job `67538887`) | **GAP** (not measured on final file) | **GAP** (not measured on final file) |
| `mini-tier1` | **PASS** `dp=0.00475` (`1.55×`), `m02=1883/1883`, `gold -0.20pt [-0.50,+0.10]` (job `67539122`) | **PASS** `dp=0.00505` (`1.65×`), `m02=1883/1883`, `gold -0.15pt [-0.44,+0.14]` (job `67539097`) | **PASS** `dp=0.00491` (`1.60×`), `m02=1883/1883`, `gold -0.20pt [-0.50,+0.10]` (job `67539097`) | **PASS** `dp=0.00496` (`1.62×`), `m02=1883/1883`, `gold -0.24pt [-0.58,+0.05]` (job `67539098`) | N/A | N/A | **GAP** (not measured on final file) |
| `mini-tier2` | **PASS** `dp=0.00524` (`1.71×`), `m02=1883/1883`, `gold +0.05pt [-0.24,+0.34]` (job `67539090`) | **PASS** `dp=0.00571` (`1.86×`), `m02=1883/1883`, `gold -0.10pt [-0.39,+0.15]` (job `67539083`) | **PASS** `dp=0.00539` (`1.76×`), `m02=1883/1883`, `gold -0.05pt [-0.34,+0.20]` (job `67539083`) | N/A | N/A | N/A | **GAP** (not measured on final file) |

## 3. Detailed Measured Cells (with Source Files, Job IDs, VRAM, and Speed)

| File | Runtime | `mean \|dp\|` (`×BF16`) | Top (`n=2,052`) | `m >= 0.20` | Gold vs FP32 (`95% CI`) | Peak VRAM | `bench.py` 256 / 1k / 4k (ms) | Job | Source file(s) |
|---|---|---:|---:|---:|---|---:|---|---|---|
| `nano-f16` | CUDA cuBLAS | `0.00151` (`0.34×`) | `99.90%` (2050/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[-0.15, +0.15]`) | `4823 MiB` | `10.9 / 43.1 / 202.2` | `67538892` / speed `67538897` | `edge307/runtime/nano-cuda-f16-report.json`, `edge307/runtime/confirmed-nano-cuda-F16.jsonl`, `edge307/runtime/confirmed-nano-cuda-F16.vram` |
| `nano-f16` | CPU amx-bf16 | `0.00131` (`0.30×`) | `99.90%` (2050/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[+0.00, +0.00]`) | — | `133.4 / 627.5 / 3594.9` (8t) | `67538886` | `edge307/runtime/nano-amx-bf16-report.json`, `edge307/runtime/dev-nano-f16.gguf-bf16-8.jsonl` |
| `nano-f16` | CPU avx2-f16 | `0.00014` (`0.03×`) | `100.00%` (2052/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[+0.00, +0.00]`) | — | `641.4 / 2481.8 / 10964.1` (8t) | `67538927` | `edge307/runtime/nano-avx2-tuned-f16-report.json`, `edge307/runtime/lp-nano-tuned-avx2-f16.jsonl`, `edge307/runtime/lp-nano-tuned-avx2-f16-long.jsonl` |
| `nano-f16` | Metal (Apple Silicon) | `0.00023` (`0.05×`) | `99.95%` (2051/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[+0.00, +0.00]`) | — | — | `local-mac-m4pro (bitwise re-verified in final-f98c9b7af337/metal-full)` | `local:307-edge-runtime/build/metal-report.json` |
| `nano-tier1` | PyTorch FP32 bs=1 | `0.00704` (`1.60×`) | `99.46%` (2041/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[-0.29, +0.30]`) | — | — | `67538926` | `edge307/quality/gguf/nano-tier1.eval.json` |
| `nano-tier1` | CUDA cuBLAS | `0.00781` (`1.78×`) | `99.27%` (2037/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[-0.38, +0.35]`) | `3279 MiB` | `10.8 / 40.9 / 204.8` | `67539023` | `edge307/runtime/pkg/matrix/nano-tier1-cuda-fc/check-2052.json`, `edge307/runtime/pkg/matrix/nano-tier1-cuda-fc/speed.jsonl`, `edge307/runtime/pkg/matrix/nano-tier1-cuda-fc/memory-67539023` |
| `nano-tier1` | Vulkan (int-dot off) | `0.00723` (`1.64×`) | `99.32%` (2038/2052) | `100.00%` (1890/1890) | `66.06%` (`-0.05 pt` `[-0.39, +0.29]`) | — | `12.6 / 50.5 / 230.5` | `67539071` | `edge307/quality/vulkan/out/nano-tier1-nointdot-vs-fp32.json`, `edge307/quality/vulkan/out/nano-tier1-nointdot.bench.jsonl` |
| `nano-tier1` | CPU amx-w8a16 | `0.00730` (`1.66×`) | `99.46%` (2041/2052) | `100.00%` (1890/1890) | `65.97%` (`-0.15 pt` `[-0.48, +0.19]`) | — | `144.3 / 748.5 / 4104.8` (8t) | `67539081` | `edge307/runtime/pkg/matrix/nano-tier1-w8a16/check-2052.json`, `edge307/runtime/pkg/matrix/nano-tier1-w8a16/speed.jsonl` |
| `nano-tier2` | PyTorch FP32 bs=1 | `0.00790` (`1.80×`) | `99.46%` (2041/2052) | `100.00%` (1890/1890) | `66.01%` (`-0.10 pt` `[-0.39, +0.20]`) | — | — | `67539058` | `edge307/quality/gguf/nano-tier2-recut.eval.json` |
| `nano-tier2` | CUDA cuBLAS | `0.00854` (`1.94×`) | `99.32%` (2038/2052) | `100.00%` (1890/1890) | `66.11%` (`+0.00 pt` `[-0.35, +0.35]`) | `3019 MiB` | `10.9 / 40.9 / 221.4` | `67539038` / speed `67539058` | `edge307/quality/recut/out/nano-c1-vs-fp32.json`, `edge307/quality/gguf/nano-tier2-recut.bench.jsonl`, `edge307/quality/recut/out/nano-c1.vram_peak` |
| `nano-tier2` | Vulkan (int-dot off) | `0.00797` (`1.81×`) | `99.42%` (2040/2052) | `100.00%` (1890/1890) | `65.97%` (`-0.15 pt` `[-0.45, +0.15]`) | — | `12.9 / 51.7 / 227.8` | `67539072` | `edge307/quality/vulkan/out/nano-tier2-nointdot-vs-fp32.json`, `edge307/quality/vulkan/out/nano-tier2-nointdot.bench.jsonl` |
| `mini-f16` | CUDA cuBLAS | `0.00125` (`0.41×`) | `99.90%` (2050/2052) | `100.00%` (1883/1883) | `72.47%` (`+0.10 pt` `[+0.00, +0.25]`) | `9139 MiB` | `16.9 / 63.3 / 292.2` | `67538885` / speed `67538897` | `edge307/runtime/mini-cuda-f16-report.json`, `edge307/runtime/confirmed-mini-cuda-F16.jsonl`, `edge307/runtime/confirmed-mini-cuda-F16.vram` |
| `mini-f16` | CPU amx-bf16 | `0.00086` (`0.28×`) | `99.85%` (2049/2052) | `100.00%` (1883/1883) | `72.37%` (`+0.00 pt` `[-0.15, +0.15]`) | — | `345.9 / 1609.9 / 8667.0` (8t) | `67538887` | `edge307/runtime/mini-amx-bf16-report.json`, `edge307/runtime/dev-mini-f16.gguf-bf16-8.jsonl` |
| `mini-tier1` | PyTorch FP32 bs=1 | `0.00475` (`1.55×`) | `99.46%` (2041/2052) | `100.00%` (1883/1883) | `72.18%` (`-0.20 pt` `[-0.50, +0.10]`) | — | — | `67539122` | `edge307/quality/gguf/mini-tier1-ple-q6k.eval.json` |
| `mini-tier1` | CUDA cuBLAS | `0.00505` (`1.65×`) | `99.51%` (2042/2052) | `100.00%` (1883/1883) | `72.22%` (`-0.15 pt` `[-0.44, +0.14]`) | `6063 MiB` | `17.4 / 67.6 / 314.0` | `67539097` | `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-cuda-vs-fp32.json`, `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-cuda.bench.jsonl`, `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-cuda.vram_peak` |
| `mini-tier1` | Vulkan (int-dot off) | `0.00491` (`1.60×`) | `99.46%` (2041/2052) | `100.00%` (1883/1883) | `72.18%` (`-0.20 pt` `[-0.50, +0.10]`) | `5615 MiB` | `24.6 / 87.2 / 371.7` | `67539097` | `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-vk-vs-fp32.json`, `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-vk.bench.jsonl`, `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-vk.vram_peak` |
| `mini-tier1` | CPU amx-w8a16 | `0.00496` (`1.62×`) | `99.37%` (2039/2052) | `100.00%` (1883/1883) | `72.13%` (`-0.24 pt` `[-0.58, +0.05]`) | — | `380.8 / 1814.1 / 9207.5` (8t) | `67539098` | `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-amx-w8a16-vs-fp32.json`, `edge307/quality/ple_sweep/out/mini-tier1-ple-q6k-amx-w8a16-t8.bench.jsonl` |
| `mini-tier2` | PyTorch FP32 bs=1 | `0.00524` (`1.71×`) | `99.51%` (2042/2052) | `100.00%` (1883/1883) | `72.42%` (`+0.05 pt` `[-0.24, +0.34]`) | — | — | `67539090` | `edge307/quality/gguf/mini-tier2-ple-q6k.eval.json` |
| `mini-tier2` | CUDA cuBLAS | `0.00571` (`1.86×`) | `99.56%` (2043/2052) | `100.00%` (1883/1883) | `72.27%` (`-0.10 pt` `[-0.39, +0.15]`) | `5361 MiB` | `17.5 / 62.8 / 269.6` | `67539083` | `edge307/quality/ple_sweep/out/mini-ple-q6_k-cuda-vs-fp32.json`, `edge307/quality/ple_sweep/out/mini-ple-q6_k-cuda.bench.jsonl`, `edge307/quality/ple_sweep/out/mini-ple-q6_k-cuda.vram_peak` |
| `mini-tier2` | Vulkan (int-dot off) | `0.00539` (`1.76×`) | `99.61%` (2044/2052) | `100.00%` (1883/1883) | `72.32%` (`-0.05 pt` `[-0.34, +0.20]`) | `4912 MiB` | `24.5 / 79.2 / 344.6` | `67539083` | `edge307/quality/ple_sweep/out/mini-ple-q6_k-vk-vs-fp32.json`, `edge307/quality/ple_sweep/out/mini-ple-q6_k-vk.bench.jsonl`, `edge307/quality/ple_sweep/out/mini-ple-q6_k-vk.vram_peak` |

## 4. Gaps (Applicable Cells Not Yet Measured on Final Files)

| File | Runtime | Status / Details |
|---|---|---|
| `nano-f16` | Vulkan (int-dot off) | Full 2,052 Vulkan replay not yet run on nano-f16.gguf |
| `nano-tier1` | Metal (Apple Silicon) | Full 2,052 Metal replay not yet run on nano-tier1.gguf |
| `nano-tier2` | Metal (Apple Silicon) | Full 2,052 Metal replay not yet run on nano-tier2-recut.gguf |
| `mini-f16` | Vulkan (int-dot off) | Full 2,052 Vulkan replay not yet run on mini-f16.gguf |
| `mini-f16` | CPU avx2-f16 | 8-core AVX2-F16 speed measured (2,403 / 9,198 / 38,563 ms) but full 2,052 parity replay not run on mini-f16 avx2-f16 |
| `mini-f16` | Metal (Apple Silicon) | Full 2,052 Metal replay not yet run on mini-f16.gguf |
| `mini-tier1` | Metal (Apple Silicon) | Full 2,052 Metal replay not yet run on final mini-tier1-ple-q6k.gguf (44-row smoke existed only for earlier IQ4_XS PLE mini-tier1) |
| `mini-tier2` | Metal (Apple Silicon) | Full 2,052 Metal replay not yet run on final mini-tier2-ple-q6k.gguf (44-row smoke existed only for earlier pre-recut mini-tier2) |

## 5. Not-Applicable Cells

- `nano-f16`: **PyTorch FP32 bs=1**: F16 base file (unquantized reference); **CPU amx-w8a16**: F16 file uses amx-bf16 on AMX servers
- `nano-tier1`: **CPU amx-bf16**: amx-bf16 is for F16/BF16 transformer files (tier1 uses amx-w8a16; tier2 targets GPU/Metal); **CPU avx2-f16**: avx2-f16 rejects non-F16 prefill weights (AVX2 W8A16 path pending)
- `nano-tier2`: **CPU amx-w8a16**: Contains Q6_K FFN blocks (not eligible for Q8_0+F16 amx-w8a16; GPU/Metal tier); **CPU amx-bf16**: amx-bf16 is for F16/BF16 transformer files (tier1 uses amx-w8a16; tier2 targets GPU/Metal); **CPU avx2-f16**: avx2-f16 rejects non-F16 prefill weights (AVX2 W8A16 path pending)
- `mini-f16`: **PyTorch FP32 bs=1**: F16 base file (unquantized reference); **CPU amx-w8a16**: F16 file uses amx-bf16 on AMX servers
- `mini-tier1`: **CPU amx-bf16**: amx-bf16 is for F16/BF16 transformer files (tier1 uses amx-w8a16; tier2 targets GPU/Metal); **CPU avx2-f16**: avx2-f16 rejects non-F16 prefill weights (AVX2 W8A16 path pending)
- `mini-tier2`: **CPU amx-w8a16**: Contains Q5_K FFN blocks (not eligible for Q8_0+F16 amx-w8a16; GPU/Metal tier); **CPU amx-bf16**: amx-bf16 is for F16/BF16 transformer files (tier1 uses amx-w8a16; tier2 targets GPU/Metal); **CPU avx2-f16**: avx2-f16 rejects non-F16 prefill weights (AVX2 W8A16 path pending)
