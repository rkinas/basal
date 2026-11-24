# basal 3.0.3 release notes

basal 3.0.3 is the first 3.x release. It follows 2.8.1, and it brings the 3.0 engine together with two new engines for Bielik / Llama models and the first support for looped models. [PLACEHOLDER: release date] [WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-303) lists every change; the [upgrade guide](UPGRADING.md) covers the new package names and the answers that change from 2.x.

## New engines

- **Bielik / Llama** (`--llama-graph on`, opt-in): a pure-Triton CUDA graph engine with FP8 and INT8 weights and two-way reading. The default engine answers as before.
- **Apple Silicon** (`--mode mlx --mlx-forward metal`, opt-in): Metal kernels for Bielik / Llama models, with two-way reading.
- **Looped models** (VarLoop, preview): checkpoints with a `varloop.json` run their middle layers more than once per read, with a confident first pass able to stop early (`--varloop-passes`, `--varloop-exit-tau`). Llama and the Gemma 4 26B-A4B mixture of experts are supported; looped Gemma 4 is served text-only for now.

## Engine

The engine supports dual and prefix-bidirectional models, list fields in extraction, file uploads for images, request traces and bounded response caching. The router checks upstream keys and bounds requests. The clients support retries and fail-open behavior.

For a long rank request with automatic chunking, states above 16,384 tokens use groups of 50 candidates before the final shortlist. An explicit request to turn off thinking also applies to extraction's span decision. On H100, compiled torchao FP8 starts use fixed activation quantization kernels. Recheck thresholds for that mode.

The Gemma maintenance fixes protect cached text history, media certification, local model identity and whole-root cache reuse. A pinned BF16 validation compared 96 full answers with the reference and matched all 96. Prepared kernels must match this release and its target hardware.

## Launch models

[PLACEHOLDER: the launch line-up, from the model cards: basal-3.0 (Bielik) and basal-omni-2.0 (Gemma) repos, sizes, and the -FP8 / -GGUF / -MLX ports. The earlier six-model plan table is kept below until then.]

The 3.0 release plans six models. The final basal-omni-2.0 family follows the preview. All three Gemma tiers are included.

| Tier | Final basal-omni-2.0 family | Bielik 3.0 text family |
|---|---|---|
| Nano | `basal-omni-2.0-nano` · Gemma E2B | `basal-nano` · 1.5B |
| Mini | `basal-omni-2.0-mini` · Gemma E4B | `basal-mini` · 4.5B |
| Max | `basal-omni-2.0-max` · Gemma 12B | `basal-max` · 11B |
