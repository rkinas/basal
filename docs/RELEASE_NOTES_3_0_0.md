# basal 3.0.0 release notes

The engine supports dual and prefix-bidirectional models, list fields in extraction, file uploads for images, request traces and bounded response caching. The router checks upstream keys and bounds requests. The clients support retries and fail-open behavior.

For a long rank request with automatic chunking, states above 16,384 tokens use groups of 50 candidates before the final shortlist. An explicit request to turn off thinking also applies to extraction's span decision. On H100, compiled torchao FP8 starts use fixed activation quantization kernels. Recheck thresholds for that mode.

The Gemma maintenance fixes protect cached text history, media certification, local model identity and whole-root cache reuse. A pinned BF16 validation compared 96 full answers with the reference and matched all 96. Prepared kernels must match this release and its target hardware.

## Launch models

The 3.0 release plans six models. The final basal-omni-2.0 family follows the preview. All three Gemma tiers are included.

| Tier | Final basal-omni-2.0 family | Bielik 3.0 text family |
|---|---|---|
| Nano | `basal-omni-2.0-nano` · Gemma E2B | `basal-nano` · 1.5B |
| Mini | `basal-omni-2.0-mini` · Gemma E4B | `basal-mini` · 4.5B |
| Max | `basal-omni-2.0-max` · Gemma 12B | `basal-max` · 11B |

The model bundle tracker records checkpoint availability, immutable distribution revisions and per-model qualification.
