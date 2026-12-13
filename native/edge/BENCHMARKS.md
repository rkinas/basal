# x86 CPU measurements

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
