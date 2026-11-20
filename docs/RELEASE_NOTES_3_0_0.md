# basal 3.0.0 release notes

The engine supports dual and prefix-bidirectional models, list fields in extraction, file uploads for images, request traces and bounded response caching. The router checks upstream keys and bounds requests. The clients support retries and fail-open behavior.

For a long rank request with automatic chunking, states above 16,384 tokens use groups of 50 candidates before the final shortlist. An explicit request to turn off thinking also applies to extraction's span decision. On H100, compiled torchao FP8 starts use fixed activation quantization kernels. Recheck thresholds for that mode.

The Gemma maintenance fixes protect cached text history, media certification, local model identity and whole-root cache reuse. A pinned BF16 validation compared 96 full answers with the reference and matched all 96. Prepared kernels must match this release and its target hardware.
