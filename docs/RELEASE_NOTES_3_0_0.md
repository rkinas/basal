# basal 3.0.0 release notes

The engine supports dual and prefix-bidirectional models, list fields in extraction, file uploads for images, request traces and bounded response caching. The router checks upstream keys and bounds requests. The clients support retries and fail-open behavior.

For a long rank request with automatic chunking, states above 16,384 tokens use groups of 50 candidates before the final shortlist. An explicit request to turn off thinking also applies to extraction's span decision. On H100, compiled torchao FP8 starts use fixed activation quantization kernels. Recheck thresholds for that mode.

The Gemma maintenance fixes protect cached text history, media certification, local model identity and whole-root cache reuse. A pinned BF16 validation compared 96 full answers with the reference and matched all 96. Prepared kernels must match this release and its target hardware.

## Launch models

The release targets Gemma E2B and E4B, plus a Llama refresh of the basal text line previously built on Bielik (mini/4.5 and basal-max 12B). Gemma 12B is tentative. The exact training base and checkpoint revisions are pending. The model bundle tracker records the final checkpoint repositories, immutable revisions and per-model qualification. Earlier measurements for pico and 31B cover the existing model catalog.
