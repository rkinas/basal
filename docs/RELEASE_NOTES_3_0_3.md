# basal 3.0.3 release notes

basal 3.0.3 is the first 3.x release. It follows 2.8.1, and it brings the 3.0 engine together with two new engines for Bielik / Llama models and the first support for looped models. [PLACEHOLDER: release date] [WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-303) lists every change; the [upgrade guide](UPGRADING.md) covers the new package names and the answers that change from 2.x.

## New engines

- **Bielik / Llama** (`--llama-graph on`, opt-in): a pure-Triton CUDA graph engine with FP8 and INT8 weights and two-way reading. The default engine answers as before.
- **Apple Silicon** (`--mode mlx --mlx-forward metal`, opt-in): Metal kernels for Bielik / Llama models, with two-way reading.
- **Looped models** (VarLoop, preview): checkpoints with a `varloop.json` run their middle layers more than once per read, with a confident first pass able to stop early (`--varloop-passes`, `--varloop-exit-tau`). Models without a `varloop.json` are served as before.

## Engine

The engine supports dual and prefix-bidirectional models, list fields in extraction, file uploads for images, request traces and bounded response caching. The router checks upstream keys and bounds requests. The clients support retries and fail-open behavior.

For a long rank request with automatic chunking, states above 16,384 tokens use groups of 50 candidates before the final shortlist. An explicit request to turn off thinking also applies to extraction's span decision. On H100, compiled torchao FP8 starts use fixed activation quantization kernels. Recheck thresholds for that mode.

The Gemma maintenance fixes protect cached text history, media certification, local model identity and whole-root cache reuse. A pinned BF16 validation compared 96 full answers with the reference and matched all 96. Prepared kernels must match this release and its target hardware.

## Launch models

Two model families are served by basal 3.0.3. Each port is built from the model in its row.

**basal-3.0**, built on Bielik, reads two-way:

| Model | Size | Base | Ports |
|---|---|---|---|
| [basal-3.0-mini](https://huggingface.co/Remek/basal-3.0-mini) | 4.5B | speakleash/Bielik-4.5B-v3.0-Instruct | [-FP8](https://huggingface.co/Remek/basal-3.0-mini-FP8), [-GGUF](https://huggingface.co/Remek/basal-3.0-mini-GGUF), [-one-way-GGUF](https://huggingface.co/Remek/basal-3.0-mini-one-way-GGUF), [-MLX-8bit](https://huggingface.co/Remek/basal-3.0-mini-MLX-8bit) |
| [basal-3.0-max](https://huggingface.co/Remek/basal-3.0-max) | 11B | speakleash/Bielik-PL-11B-v3.0-Instruct | [-FP8](https://huggingface.co/Remek/basal-3.0-max-FP8), [-GGUF](https://huggingface.co/Remek/basal-3.0-max-GGUF), [-one-way-GGUF](https://huggingface.co/Remek/basal-3.0-max-one-way-GGUF), [-MLX-8bit](https://huggingface.co/Remek/basal-3.0-max-MLX-8bit) |

**basal-omni-2.0**, built on Gemma 4:

| Model | Base | Ports |
|---|---|---|
| [basal-omni-2.0-mini](https://huggingface.co/Remek/basal-omni-2.0-mini) | Gemma 4 E4B (google/gemma-4-E4B-it) | [-GGUF](https://huggingface.co/Remek/basal-omni-2.0-mini-GGUF), [-MLX](https://huggingface.co/Remek/basal-omni-2.0-mini-MLX) |
| [basal-omni-2.0-nano](https://huggingface.co/Remek/basal-omni-2.0-nano) | Gemma 4 E2B (google/gemma-4-E2B-it) | [-GGUF](https://huggingface.co/Remek/basal-omni-2.0-nano-GGUF), [-MLX](https://huggingface.co/Remek/basal-omni-2.0-nano-MLX) |
| [basal-omni-2.0-max](https://huggingface.co/Remek/basal-omni-2.0-max) | Gemma 4 12B (google/gemma-4-12B-it) | no ports |
