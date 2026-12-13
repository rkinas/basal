# x86 CPU measurements

These tests forced each ggml CPU variant on a shared Linux host with an Intel Xeon Platinum 8460Y+. The numbers describe that host. Laptop clock speeds, cache sizes and memory bandwidth will differ.

## Nano with tiled ggml matmuls

Median latency in milliseconds for one two-way decision on eight physical cores. Each case used one warmup, then three timed runs for the profiled baseline and two for the tiled build. Model loading is excluded. The build switch is `GGML_LLAMAFILE`.

| CPU variant | GGUF | 256 tokens, off | 256 tokens, on | 1,024 tokens, on |
| --- | --- | ---: | ---: | ---: |
| AVX2 | Q8_0 | 976 | 705 | 3,011 |
| AVX-VNNI | Q8_0 | 949 | 644 | 2,723 |
| AVX2 | F16 | 1,135 | 1,079 | 4,351 |
| AVX-VNNI | F16 | 1,134 | 1,072 | 4,368 |

Each variant ran the full public nano F16 replay against FP32 on 16 physical cores. Both matched all 2,052 top choices, including all 1,890 with reference margin at least 0.20. Both had mean hidden cosine 0.99999993 and mean maximum absolute probability error 0.000136. The latter is the mean of the largest error across options per decision.

On eight cores, each variant returned identical hidden rows for nano F16 and Q8_0 when run alone, packed and in reversed order. The six groups covered short prompts, shared padded lengths, the 40/300 pair, and the 480/512 packing boundary. Each ran with causal, two-way and mixed directions.
