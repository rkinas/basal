# basal 3.0.6 release notes

basal 3.0.6 follows 3.0.5. It serves two new compact basal-cortex 1.0 models, whose 4-bit experts and long-input
memory bounds need this release. Every other model, including `basal-cortex-1.0-ultra-compact`, is served as in 3.0.5.
Released 14 December 2026. [WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-306) lists every change. To upgrade from 3.0.5:
`pip install -U "basal-engine[fp8]"`; nothing else is needed.

## Compact models: basal-cortex 1.0 Max Compact and Expert Compact

The basal-cortex 1.0 family now has 9 models. The two new ones are packed 4-bit editions of 16-bit models, in
`--mode fast` on an NVIDIA GPU with BF16, configured from their own files:

| Model | Base | Checkpoint | Mean exact match (3 dev sets) | 400 requests, 16 clients |
|---|---|---|---|---|
| [basal-cortex-1.0-max-compact](https://huggingface.co/Remek/basal-cortex-1.0-max-compact) | 12B Dense | **7.49 GiB** (Max: 22.81 GiB) | 90.69% (Max: 93.11%) | 59.16 s (Max: 59.68 s) |
| [basal-cortex-1.0-expert-compact](https://huggingface.co/Remek/basal-cortex-1.0-expert-compact) | 26B-A4B MoE, 128 experts, top 8 | **13.70 GiB** (Expert: 47.31 GiB) | 93.48% (Expert: 95.21%) | **28.53 s** (Expert: 61.94 s) |

- **Expert Compact** keeps all 128 experts in every layer as 4-bit stacks and runs them with a grouped GPU kernel
  that picks each token's experts on the GPU, skips padding and bounds the expert activations to 4,096 rows at a
  time. It completed the mixed workload **2.17×** faster than the 16-bit Expert. It needs basal-engine 3.0.6 or later:
  basal 3.0.5 refuses its checkpoint at start-up.
- **Max Compact** takes about a third of the original checkpoint's space and completed the mixed workload in
  about the same time as Max.
- **Memory:** after loading, PyTorch allocated 7.47 GiB (Max Compact) and 13.68 GiB (Expert Compact). In single
  inputs of up to 14,696 tokens the peak reached 11.23 GiB and 15.43 GiB, under a PyTorch allocation cap of 12 GiB and
  16 GiB on a 96 GB GPU. Physical 12 GB and 16 GB cards were not tested; the CUDA context and other processes need
  more. Long inputs run their query rotation and dense feed-forward in blocks, so their memory grows more slowly
  with the length.
- **Calibration:** in a choice-only analysis of 2,400 development questions, the expected calibration error was
  1.54 points (Max Compact) and 1.87 points (Expert Compact). Each model ships its own `CALIBRATION.json`, fitted on
  its own weights and settings; `--strict-calibration` checks that the two match.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True BASAL_TOKEN_BUDGET=4096 \
  basal-serve --model Remek/basal-cortex-1.0-expert-compact --mode fast --strict-calibration --port 8000
```

The model cards give each measurement's conditions and the models' limits.

## Fixes

- **A compact model on a second GPU** (`BASAL_DEVICE=cuda:1`, `basal-cortex-1.0-ultra-compact` since 3.0.5): its
  packed kernels launched on the calling thread's current device, cuda:0 in a server thread, and failed. They now run
  on the model's GPU. Answers on the first GPU do not change.

## Upgrading from 3.0.5

`pip install -U "basal-engine[fp8]"`. Nothing else is needed: the models of 3.0.5 load, answer and validate their
calibration files as before.
