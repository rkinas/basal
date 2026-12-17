# Edge runtime measurements

## x86 CPU

These tests forced each ggml CPU variant on a shared Linux host with an Intel Xeon Platinum 8460Y+. Laptop clock speeds, cache sizes and memory bandwidth will differ.

## Latency and memory

Times are milliseconds per two-way decision on eight physical cores. Each case used one warmup, then the median of two timed runs of [bench.py](bench.py) at batch size one. Timing excludes model loading and packing. Peak RSS is the largest process high-water mark across these runs, including load. The `ggml` rows use the x86 default `GGML_LLAMAFILE=ON`. The `avx2-f16` rows use the same AVX2 kernel with either CPU variant. See [device selection](README.md#devices-and-memory) for the load options.

| Model | CPU variant | GGUF | Prefill | 256 tokens | 1,024 tokens | 4,096 tokens | Peak RSS (MiB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| nano | AVX2 | Q8_0 | ggml | 705 | 3,011 | 14,410 | 2,894 |
| nano | AVX2 | F16 | ggml | 1,079 | 4,351 | 19,111 | 4,623 |
| nano | AVX2 | F16 | avx2-f16 | 641 | 2,482 | 10,964 | 4,621 |
| nano | AVX-VNNI | Q8_0 | ggml | 644 | 2,723 | 12,693 | 2,896 |
| nano | AVX-VNNI | F16 | ggml | 1,072 | 4,368 | 19,101 | 4,626 |
| nano | AVX-VNNI | F16 | avx2-f16 | 623 | 2,455 | 10,938 | 4,621 |
| mini | AVX2 | Q8_0 | ggml | 2,792 | 11,644 | 50,182 | 5,256 |
| mini | AVX2 | F16 | ggml | 4,224 | 17,272 | 71,431 | 8,862 |
| mini | AVX2 | F16 | avx2-f16 | 2,403 | 9,198 | 38,563 | 8,820 |
| mini | AVX-VNNI | Q8_0 | ggml | 2,359 | 10,189 | 43,770 | 5,254 |
| mini | AVX-VNNI | F16 | ggml | 4,236 | 17,291 | 71,338 | 8,861 |
| mini | AVX-VNNI | F16 | avx2-f16 | 2,351 | 9,214 | 38,504 | 8,818 |

For comparison, profiling nano at 256 tokens with `GGML_LLAMAFILE=OFF` gave 976 ms on AVX2 and 949 ms on AVX-VNNI for Q8_0. F16 took 1,135 ms and 1,134 ms respectively. These baselines used one warmup and three timed runs.

The eight-core allocation exposed one hardware thread per physical core. Toggling strict worker pinning within this allocation changed the 256-token nano results by less than 1.1% across both variants and files, using the average of two three-run medians per setting.

## Public nano F16 replay

The runtime gate compares 2,052 decisions against FP32 on the same inputs. Each candidate used 16 physical cores. Probability error is the largest absolute difference across options per decision, averaged over the replay.

| CPU variant | Prefill | Same top choice | Same top at margin ≥ 0.20 | Mean hidden cosine | Mean probability error |
| --- | --- | ---: | ---: | ---: | ---: |
| AVX2 | ggml | 2,052/2,052 | 1,890/1,890 | 0.99999993 | 0.00013603 |
| AVX-VNNI | ggml | 2,052/2,052 | 1,890/1,890 | 0.99999993 | 0.00013603 |
| AVX2 | avx2-f16 | 2,052/2,052 | 1,890/1,890 | 0.99999993 | 0.00013630 |

## Packing checks

On eight cores, each CPU variant returned identical hidden rows when prompts ran alone, packed and in reversed order. The ggml tests covered nano F16 and Q8_0. The `avx2-f16` tests covered nano and mini F16. The six groups included short prompts, shared padded lengths, the 40/300 pair and the 480/512 packing boundary. Each ran with causal, two-way and mixed directions.

## AVX2 W8A16

The final tier 1 files selected `avx2-w8a16` automatically with `BASAL_EDGE_CPU_ISA=avx2` and `BASAL_EDGE_PREFILL` unset. Mini's Q6_K per-layer embeddings stayed on the host. Both tier 2 files selected ggml because they include K-quant transformer matrices. The results below come from the Xeon restricted to the AVX2 variant. Laptop performance remains unmeasured.

Each replay used three independent processes on eight physical cores each. We restored the 2,052 decisions to reference order before comparing with FP32. Every choice with a reference margin of at least 0.20 matched. Mean probability error was below twice the BF16 baseline. The paired 95% intervals cover 2,045 labeled decisions from 445 groups, with 2,000 bootstrap resamples.

| Tier 1 | Same top | High margin | Mean probability error | Relative to BF16 | Gold change in pp (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano | 2,041/2,052 | 1,890/1,890 | 0.007032 | 1.60× | 0.000 (−0.294, +0.295) |
| mini | 2,041/2,052 | 1,883/1,883 | 0.004753 | 1.55× | −0.196 (−0.495, +0.097) |

These are median times for one two-way prompt on eight physical cores after one warmup and three timed runs. A replay ran on separate cores on the same host. Peak RSS includes model loading and packing.

| Tier 1 | 256 tokens (ms) | 1,024 tokens (ms) | 4,096 tokens (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| nano | 569 | 2,897 | 14,100 | 2,957 |
| mini | 2,194 | 11,239 | 50,911 | 5,749 |

The synthetic AVX2 tests compare hidden rows bit for bit when prompts run alone, batched and in reverse order. They cover mixed attention directions, short prompts and files mixing Q8_0 with F16 or BF16.

## AMX W8A16

The original tier 1 files use Q8_0 and F16 transformer matrices with IQ4_XS per-layer embeddings. On eight physical Xeon Platinum 8460Y+ cores, the compressed AMX path matched every FP32 decision with margin at least 0.20. Both paired 95% intervals include zero. The upper endpoint for mini is exactly zero. The comparison covers 2,045 labeled decisions in 445 groups, with 2,000 paired bootstrap resamples.

| Tier 1 | Same top | High margin | Mean probability error | Relative to BF16 | Gold change in pp (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano | 2,041/2,052 | 1,890/1,890 | 0.007296 | 1.66× | −0.147 (−0.481, +0.191) |
| mini | 2,043/2,052 | 1,883/1,883 | 0.005214 | 1.70× | −0.244 (−0.530, 0.000) |

Single-prompt timings use the same warmup and two-run median as the CPU latency table. Mini tier 1 and mini F16 were timed consecutively on the same cores. Peak RSS includes model loading.

| Model | Prefill | 256 tokens (ms) | 1,024 tokens (ms) | 4,096 tokens (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| nano tier 1 | AMX W8A16 | 144 | 749 | 4,105 | 3,004 |
| mini tier 1 | AMX W8A16 | 385 | 2,022 | 11,040 | 5,779 |
| mini F16 | AMX BF16 | 366 | 1,663 | 8,715 | 8,841 |

All 470 packable decisions in the 500-prompt mini sample returned bitwise-identical hidden rows in both input orders. Separate stress tests on each model matched all 116 comparisons, including mixed attention directions. The decoder reproduced ggml's Q8_0-to-FP32-to-BF16 conversion for every half-scale and signed-byte pair.

## HP Z2 Mini G1a CPU prefill

These are **dev file** measurements on an AMD Ryzen AI Max+ PRO 395 with 16 Zen 5 cores across two CCDs. We used the dev F16 exports and rebuilt the tier 1 Q8 files from them with the release recipes and two-way importance matrices. Release file verification is pending.

The Linux 3.0.7 wheel selected `ggml` for F16 and `avx2-w8a16` for Q8. The new library used the same ggml modules and selected `avx512-bf16` and `avx512-w8a16`, respectively. Both runs left the CPU ISA and prefill overrides unset. The timed runs used the `performance` power profile, CPU governor and energy preference with `amd_pstate` active.

The 16-thread replay compared each dev file with FP32 on 2,052 public decisions. Probability error is the largest absolute difference across options per decision, averaged over the replay. The paired 95% gold intervals cover 2,045 labeled decisions from 445 groups.

| Model | Gate | Same top | Margin ≥ 0.20 | Mean probability error | Gold change in pp (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| nano F16 (dev file) | runtime pass | 2048/2052 | 1890/1890 | 0.001180 | -0.049 (-0.239, +0.099) |
| nano Q8 tier 1 (dev file) | quant pass | 2040/2052 | 1890/1890 | 0.007364 | -0.098 (-0.442, +0.242) |
| mini F16 (dev file) | runtime pass | 2051/2052 | 1883/1883 | 0.000841 | -0.049 (-0.150, +0.000) |
| mini Q8 tier 1 (dev file) | quant pass | 2040/2052 | 1883/1883 | 0.004919 | -0.196 (-0.496, +0.097) |

Each timing pair gives shipped auto → new auto in **milliseconds per two-way decision**, followed by the speedup. [bench.py](bench.py) used one warmup and the median of three calls, excluding load and packing. The 16-thread runs used one worker per core. The 32-thread runs used SMT. Peak RSS includes load and is the maximum across the nine cases for each file and thread count.

Batch 1 measures single-prompt latency. Larger batches measure amortized time. At 256 tokens, prompts can share projection and MLP matrix multiplies. At 1,024 and 4,096 tokens, the CPU runs prompts separately. The benchmark splits batches into calls of at most 4,096 tokens.

On 16 physical cores, single-prompt speedups ranged from 1.44× to 2.18× for F16 and 2.17× to 2.85× for Q8. At 256 tokens and batch 16 the Q8 speedups were 2.94× for nano and 3.09× for mini. SMT helped mini F16 at longer lengths, while mini Q8 had lower single-prompt latency with 16 threads at all three lengths.

### nano F16 (dev file)

| Threads | Batch | 256 tokens | 1,024 tokens | 4,096 tokens | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 154.6 → 90.9 (1.70×) | 555.7 → 307.8 (1.81×) | 2,328.3 → 1,621.3 (1.44×) | 7,641.3 → 7,699.2 |
| 16 | 4 | 133.6 → 70.0 (1.91×) | 552.3 → 307.4 (1.80×) | 2,313.1 → 1,607.4 (1.44×) | — |
| 16 | 16 | 128.7 → 64.4 (2.00×) | 536.0 → 306.5 (1.75×) | 2,300.3 → 1,467.1 (1.57×) | — |
| 32 | 1 | 157.9 → 94.9 (1.66×) | 544.3 → 292.2 (1.86×) | 2,374.9 → 1,372.8 (1.73×) | 7,692.0 → 7,702.9 |
| 32 | 4 | 132.0 → 73.3 (1.80×) | 543.5 → 293.1 (1.85×) | 2,374.7 → 1,432.2 (1.66×) | — |
| 32 | 16 | 131.3 → 61.5 (2.14×) | 539.4 → 301.9 (1.79×) | 2,452.0 → 1,384.7 (1.77×) | — |

### nano Q8 tier 1 (dev file)

| Threads | Batch | 256 tokens | 1,024 tokens | 4,096 tokens | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 180.1 → 82.8 (2.17×) | 699.7 → 293.7 (2.38×) | 3,441.8 → 1,427.5 (2.41×) | 4,090.5 → 4,065.7 |
| 16 | 4 | 165.1 → 65.1 (2.53×) | 700.4 → 290.0 (2.42×) | 3,429.2 → 1,425.8 (2.41×) | — |
| 16 | 16 | 185.6 → 63.2 (2.94×) | 700.0 → 289.9 (2.41×) | 3,432.6 → 1,425.0 (2.41×) | — |
| 32 | 1 | 186.5 → 86.7 (2.15×) | 687.8 → 285.2 (2.41×) | 3,130.1 → 1,383.4 (2.26×) | 4,068.7 → 4,081.2 |
| 32 | 4 | 164.7 → 64.3 (2.56×) | 688.0 → 285.6 (2.41×) | 3,140.2 → 1,385.6 (2.27×) | — |
| 32 | 16 | 178.4 → 62.4 (2.86×) | 687.5 → 286.7 (2.40×) | 3,140.8 → 1,424.5 (2.20×) | — |

### mini F16 (dev file)

| Threads | Batch | 256 tokens | 1,024 tokens | 4,096 tokens | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 550.3 → 256.2 (2.15×) | 2,109.6 → 969.5 (2.18×) | 8,887.3 → 4,224.0 (2.10×) | 12,552.6 → 12,631.7 |
| 16 | 4 | 531.4 → 228.8 (2.32×) | 2,097.7 → 958.0 (2.19×) | 9,038.3 → 4,207.6 (2.15×) | — |
| 16 | 16 | 524.6 → 227.9 (2.30×) | 2,086.5 → 938.0 (2.22×) | 9,020.5 → 4,224.4 (2.14×) | — |
| 32 | 1 | 520.0 → 255.7 (2.03×) | 2,002.1 → 914.0 (2.19×) | 8,389.0 → 4,063.2 (2.06×) | 12,624.6 → 12,637.6 |
| 32 | 4 | 485.6 → 215.8 (2.25×) | 2,001.7 → 919.6 (2.18×) | 8,362.5 → 4,053.9 (2.06×) | — |
| 32 | 16 | 499.7 → 215.4 (2.32×) | 1,996.0 → 929.5 (2.15×) | 8,361.7 → 4,057.3 (2.06×) | — |

### mini Q8 tier 1 (dev file)

| Threads | Batch | 256 tokens | 1,024 tokens | 4,096 tokens | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 659.5 → 248.0 (2.66×) | 2,676.3 → 964.3 (2.78×) | 11,886.4 → 4,174.9 (2.85×) | 7,731.9 → 7,773.5 |
| 16 | 4 | 655.2 → 226.9 (2.89×) | 2,673.1 → 959.6 (2.79×) | 11,908.3 → 4,169.1 (2.86×) | — |
| 16 | 16 | 709.5 → 229.7 (3.09×) | 2,665.5 → 938.1 (2.84×) | 11,888.3 → 4,164.9 (2.85×) | — |
| 32 | 1 | 695.0 → 267.4 (2.60×) | 2,641.9 → 989.4 (2.67×) | 11,064.3 → 4,227.7 (2.62×) | 7,754.1 → 7,773.5 |
| 32 | 4 | 675.3 → 229.7 (2.94×) | 2,627.6 → 992.3 (2.65×) | 11,101.6 → 4,180.7 (2.66×) | — |
| 32 | 16 | 678.7 → 234.4 (2.90×) | 2,602.8 → 958.9 (2.71×) | 11,109.5 → 4,068.2 (2.73×) | — |

## Vulkan activation precision

The pinned ggml Vulkan backend can select a Q8_0 × Q8_1 kernel on AMD RDNA3 and RDNA4 through KHR cooperative matrices even with integer dot products disabled. Edge also sets the activation operand's minimum precision to FP16 on quantized matrix multiplies. `BASAL_EDGE_VULKAN_INTEGER_DOT=1` restores the backend's choice when the ggml disable variable is absent.

On one H100 with `GGML_VK_DISABLE_COOPMAT2=1`, the device log confirmed `KHR_coopmat`. Both default and override runs produced identical hidden states and probabilities on the same 500 public decisions for each original tier 1 file. Nano agreed with FP32 on 496/500 decisions (454/454 high margin, mean probability error 0.00745). Mini agreed on 499/500 (444/444 high margin, 0.00496). The H100 exercises the KHR path. The RDNA-specific kernels still need testing on AMD hardware.

## CUDA prefill

One H100, CUDA 12.9 build, one host thread and a 6,144 MiB budget. Each timing is median milliseconds for one two-way prompt after two warmups and five timed calls. These measurements use the original mixed files, including the first tier 2 recipes. Each pair shows ggml's default MMQ path followed by forced cuBLAS. MMQ quantizes activations. cuBLAS dequantizes the matrix and uses FP16 activations on this host. Single-row readouts still use the standard vector kernels.

| Model | 256 tokens | 1,024 tokens | 4,096 tokens | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| nano tier 1 | 12.94 → 10.85 | 53.04 → 40.92 | 230.97 → 204.79 | 3,279 → 3,279 |
| nano tier 2 | 12.27 → 10.88 | 53.61 → 42.09 | 259.04 → 210.87 | 2,923 → 2,923 |
| mini tier 1 | 19.31 → 17.64 | 70.78 → 60.84 | 334.98 → 294.70 | 6,017 → 6,063 |
| mini tier 2 | 21.43 → 17.63 | 82.15 → 61.16 | 369.80 → 296.30 | 5,051 → 5,097 |

The replay compares 2,052 public decisions with FP32. Every path agreed at a margin of at least 0.20 on all 1,890 nano and 1,883 mini decisions. Probability error is the mean of the largest absolute probability difference per decision. BF16 reference errors were 0.00440 and 0.00307 respectively. The last column gives the cuBLAS change in gold accuracy versus FP32 in percentage points, with the paired 95% interval over 2,045 labeled decisions in 445 groups.

| Model | Matching decisions | Probability error | Gold change in pp (95% CI) |
| --- | ---: | ---: | ---: |
| nano tier 1 | 2,036 → 2,037 | 0.00996 → 0.00781 | 0.000 (−0.384, +0.346) |
| nano tier 2 | 2,029 → 2,036 | 0.01231 → 0.01033 | −0.244 (−0.624, +0.146) |
| mini tier 1 | 2,045 → 2,044 | 0.00643 → 0.00517 | −0.244 (−0.501, 0.000) |
| mini tier 2 | 2,037 → 2,042 | 0.00776 → 0.00673 | −0.147 (−0.444, +0.145) |

Both original tier 2 files still exceed twice the BF16 probability error. Peak device usage was sampled with `nvidia-smi` every 50 ms through the 4,352-token CUDA bucket. A separate 4,352-token causal run confirmed 6,063 MiB for mini tier 1 with cuBLAS. Its 6,139 MiB plan includes 928 MiB for the CUDA context and workspace. On a 6 GiB device, display memory alone can prevent this plan from fitting. The speed comparison remains unmeasured on consumer Turing, Ampere and Ada GPUs. MMQ may win there.

### RTX 5080 preflight

These runs used a 16 GB RTX 5080 on RunPod with a CUDA 12.9 build targeting SM 120a. They measure a preflight build. The model files include the revised nano tier 2 and the Q6_K per-layer embeddings for both mini tiers. Each model matched every high-margin FP32 decision in the 2,052-decision replay. Mean probability error was within twice the BF16 baseline and all paired 95% gold intervals included zero.

| Model | Same top | Mean probability error | 4,096 tokens (ms) | Peak device memory (MiB) | Suggested card |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano tier 1 | 2,037/2,052 | 0.007726 | 100.5 | 2,866 | 4 GB+ |
| nano tier 2 | 2,036/2,052 | 0.008489 | 101.8 | 2,604 | 4 GB+ |
| mini tier 1 | 2,041/2,052 | 0.004995 | 247.0 | 5,634 | 8 GB+ |
| mini tier 2 | 2,039/2,052 | 0.005817 | 246.2 | 4,942 | 6 GB+ |

Times are medians of three single-prompt runs after one warmup, with four host gather threads. A separate probe sampled total device memory every 20 ms through load and a 4,096-token forward. Short peaks can be missed. The card sizes allow room for the runtime reserve and are estimates. We tested 6,144 and 8,192 MiB plan limits on the same 16 GB card. All 16 HTTP trials at four and 16 clients completed without errors and returned identical top choices for each model across settings.

## CUDA packing

On the same H100, a 256-column prefill can fit four 64-token prompts or two 128-token prompts. These are median milliseconds per prompt over seven calls after three warmups. At 192 tokens each prompt ran alone.

| Model | 64 tokens, one → four | 128 tokens, one → two | 192 tokens, one |
| --- | ---: | ---: | ---: |
| nano tier 2 | 8.13 → 3.94 | 9.00 → 6.22 | 9.87 |
| mini tier 1 | 14.81 → 6.28 | 15.62 → 10.05 | 16.67 |

With eight decisions per call, the full public replay matched the standalone hidden rows bit for bit in both ascending and descending length order on each of the four mixed files. Peak device memory was 6,065 MiB. The 2,000 typed-decision records were all at least 167 tokens long. Only 13 of the 2,052 individual prefill calls were saved in ascending order, all among the bundled examples.

The startup probe took 333 ms for nano tier 2 and 428 ms for mini tier 1 on the first load in a fresh process. Warm medians over three reloads were 134 and 218 ms respectively. A negative control that packed mini's per-layer embedding projection changed outputs past column 128. The probe disabled packing, and both input orders then matched standalone execution exactly.

### HTTP throughput with FP32 uploads

The default enables guarded packing of up to four prompts within one 256-token tile. `BASAL_EDGE_CUDA_BATCH=1` runs each prompt alone. Both configurations use the same cuBLAS build. The tables report **decisions per second at 4 / 16 concurrent clients** on one H100 with one engine thread, one option order and calibration disabled. Each pair is a single timed pass at each client count. All timed requests succeeded. The tier 2 files use the original recipes.

Short requests benefited from packing. Each pass below sent 88 single-decision requests drawn from the 44 bundled examples, with one host core.

| Model | Alone | Default |
| --- | ---: | ---: |
| nano tier 1 | 80.41 / 76.94 | 85.64 / 84.54 |
| nano tier 2 | 81.40 / 77.75 | 86.61 / 82.09 |
| mini tier 1 | 52.27 / 44.40 | 57.75 / 61.69 |
| mini tier 2 | 52.17 / 52.01 | 57.67 / 61.43 |

The second workload used four host cores and the public `LocalLLaMA/typed-decisions` test split at revision `1d1b0308`. Each pass sent the same 400 requests in seed-0 order after warmup. Each request contained five decisions, for 2,000 decisions and 691,110 input tokens. No pair fit one 256-token tile. The last column gives the highest device memory sample across both client counts for the default or table-offload run.

| Model | Alone | Default | Wider experiment | Table offload | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano tier 1 | 71.05 / 72.17 | 70.98 / 71.97 | 71.08 / 72.07 | — | 3,191 |
| nano tier 2 | 70.27 / 70.99 | 70.43 / 71.14 | 70.67 / 71.66 | — | 2,835 |
| nano engine | — | — | — | 146.66 / 161.00 | 6,059 |
| mini tier 1 | 43.04 / 43.52 | 43.19 / 43.65 | 40.24 / 40.92 | — | 5,935 |
| mini tier 2 | 42.64 / 43.14 | 43.13 / 43.47 | 39.77 / 40.53 | — | 4,969 |
| mini engine | — | — | — | 32.26 / 32.25 | 5,831 |

The engine comparison used `--table-offload auto` at revision `31da0039`, with math attention, `fast-nocompile` on nano and `int8` (W8A16, CPU weight loading) on mini. Both runs confirmed host-resident tables. The 6,144 MiB cap applied to the Edge memory plan or the PyTorch allocator. Device usage was sampled every 50 ms.

We rejected wider grouping. The experiment packed three or four prompts into two or three tiles of their original width, keeping attention and per-layer embedding projections separate. The startup check allowed 256- and 512-token tiles on mini and only 256 on nano. Both orders of the full replay were bitwise exact with that check enabled and peaked at 6,065 MiB. On typed requests, nano throughput changed by less than 1% and mini throughput fell by 6–7% versus running alone.

### Compressed table uploads

On the same H100, nano tier 1 transferred 1.16 MiB of IQ4_XS per-layer rows at 256 tokens, down from 8.75 MiB of FP32. Token rows fell from 1.50 MiB to 0.398 MiB. The following medians use one host thread and a single two-way prompt. Each length had four warmups and 12 distinct matched inputs. All 24 hidden-state hashes matched.

| Tokens | FP32 upload, wall ms | Compressed, wall ms | Compressed, kernel ms |
| ---: | ---: | ---: | ---: |
| 256 | 12.907 | 8.649 | 5.734 |
| 512 | 18.872 | 10.643 | 6.904 |

Wall times come from uninstrumented runs. Kernel times are the union of active CUDA intervals from a separate Nsight Systems trace. Profiling itself slowed some forwards substantially.

The same public typed HTTP workload as above gave the following decisions per second at **4 / 16 clients** with one gather thread. Peaks cover both client counts and startup. Every request succeeded.

| Model | FP32 uploads, guarded packing | Compressed, guarded packing | Compressed peak MiB |
| --- | ---: | ---: | ---: |
| nano tier 1 | 70.98 / 71.97 | 124.34 / 126.96 | 3,163 |
| nano tier 2 | 70.43 / 71.14 | 128.72 / 131.59 | 2,805 |
| mini tier 1 | 43.19 / 43.65 | 62.52 / 63.30 | 5,931 |
| mini tier 2 | 43.13 / 43.47 | 62.02 / 62.82 | 4,965 |

Four gather threads on nano tier 1 produced 120.67 / 123.11 decisions per second. Table offload in the engine was faster on nano (146.66 / 161.00) and slower on mini (32.26 / 32.25). The engine used different transformer weight formats.

At a 6,000 MiB budget, mini tier 1 accepted 3,584 causal tokens and rejected 3,585. At 6,144 MiB it accepted 4,352 and rejected 4,353. On M4 Pro, a 4,390 MiB budget selected host decoding for nano F16, lowering arena usage from 450 to 420 MiB. The 4,096-token output was bitwise identical to the device-decoded result.
