# basal 3.0.7 release notes

basal 3.0.7 follows 3.0.6. It adds `--mode edge` (a native ggml runtime for exact two-way Gemma 4 edge GGUF models
on CPUs, Apple Silicon, Vulkan, and CUDA) and `--table-offload` with weight-only 1×128 W8A16 int8 for serving
Gemma 4 nano and mini on 6–8 GB NVIDIA GPUs. Every other model is served as in 3.0.6. Released [[DAY]].
[WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-307) lists every change, and [EDGE.md](EDGE.md) is the full guide. To
upgrade from 3.0.6: `pip install -U "basal-engine[edge]"` (plus `pip install basal-edge-cuda` for native CUDA on
Linux x86_64).

Model and GGUF file names below (`nano-tier1.gguf`, `mini-tier2.gguf`, etc.) are placeholders; final repository and
file names have not been chosen yet.

## Native edge serving (`--mode edge`)

`basal-engine[edge]` installs the matching `basal-edge` native wheel (x86_64 CPU + Vulkan on Linux and Windows; CPU +
embedded Metal on macOS arm64). On Linux x86_64, `basal-edge-cuda` adds the CUDA 12 backend beside the base library.
The runtime computes exact two-way global attention (up to 4,096 tokens, causal above up to 8,192), runs one forward
per decision with no KV cache across calls, evaluates only the readout row after the last KV-producing layer, and
keeps token, per-layer embedding (PLE), and head tables memory-mapped on the host.

- **Automatic AMX-BF16 (`BASAL_EDGE_PREFILL=auto`):** on Linux x86_64 with AMX tile permission, `auto` selects
  AMX-BF16 for F16 and BF16 transformer files and leaves quantized tiers on `ggml` (forcing `amx-bf16` on mixed tiers
  expands `Q8_0` weights to BF16 panels, doubling memory, and forces single-prompt execution). On an Intel Xeon
  Platinum 8460Y+ (8 physical cores, 256 tokens): `nano` F16 `133 ms` (`2,050/2,052` vs fp32), `mini` F16 `346 ms`
  (`2,049/2,052` vs fp32); on the 44 bundled examples (best of 3): `7.98 dec/s` vs `5.44 dec/s` for eager BF16.
- **Packed AVX2 F16 (`BASAL_EDGE_PREFILL=avx2-f16`):** on x86_64 CPUs with AVX2, FMA, and F16C, packs F16 prefill
  weights into 16-output tiles with fp32 accumulation (`nano` F16 on 8 Xeon Platinum 8460Y+ cores forced to AVX2, 256
  tokens: `641 ms`, `4.6 GiB` RSS, `2,052/2,052` vs fp32; `nano` Q8_0 on `ggml`: `705 ms`, `2.8 GiB` RSS).
- **Native CUDA (`--edge-device cuda`):** on an NVIDIA H100 80 GB under `--edge-gpu-mb 6144` (256 / 1,024 / 4,096
  tokens): `nano` F16 `10.9 / 43.1 / 202.2 ms` (peak `4,823 MiB`), `nano` Q8_0 `10.0 / 38.1 / 182.2 ms` (`2,993 MiB`),
  `mini` Q8_0 `18.2 / 58.8 / 290.9 ms` (`5,431 MiB`). `mini-tier1` plans about `6,234 MiB` at 4,096 tokens (8 GB);
  `mini` F16 needs an 11 GiB budget.

## 6–8 GB NVIDIA GPUs in PyTorch (`--table-offload` and 1×128 W8A16)

`--table-offload auto|on` keeps Gemma 4's PLE table, token embeddings, and tied output head in pinned host memory
(auto-enabled on CUDA GPUs with `<= 10 GiB` effective VRAM) and fetches only requested option-code rows to the GPU.
On `mini` with `table_offload` enabled, `--mode int8` automatically selects weight-only 1×128 row-block int8 weights
with native BF16 activations (zero activation quantization error; runs on Turing `sm_75` through Blackwell `sm_120`).
`basal-omni-1.0-ultra` keeps its calibrated 128×128 W8A8 `--mode int8` path unchanged.

Measured on an NVIDIA H100 80 GB under `torch.cuda.set_per_process_memory_fraction` (`n=2,052` decisions including 4k
two-way prompts):

- **nano (`--mode fast-nocompile --table-offload auto`, bf16, 6.0 GiB cap):** `5.49 GiB` peak reserved (10 CUDA
  graphs), `11.4 ms` p50, `149.1 dec/s`, `100.00%` top agreement at margin >= 0.20, `0.00140` mean `|dp|` vs bf16.
- **mini (`--mode int8 --table-offload auto`, 1×128 W8A16 int8):** `5.91 GiB` peak reserved under a 6.0 GiB cap
  (`24.7 ms` p50, `100.00%` at margin >= 0.20, `0.00593` mean `|dp|` vs bf16; `5.86 GiB` in `--mode eager`) and
  `6.15 GiB` under an 8.0 GiB cap (12 CUDA graphs, `24.7 ms` p50, `51.4 dec/s`).

## Calibration

- **`--mode edge`** loads `CALIBRATION.edge.json` when the model folder contains one; otherwise it falls back to
  `CALIBRATION.json` (fitted on bf16 readouts) and prints a start-up note. `basal-calibrate` fits a
  `CALIBRATION.edge.json` file.
- **`--mode int8 --table-offload` on `mini`** resolves `quant` to `int8_w8a16` (distinct from 128×128 W8A8 `int8` in
  the inference signature and calibration engine check), loads `CALIBRATION.int8_w8a16.json` (or `--calibration
  <file>`), and refuses start-up without it unless `--no-calibration` is passed; `basal-calibrate` fits one on
  `int8_w8a16` readouts.

## Four GGUF tiers and two-way reading gain

Four mixed-precision GGUF tiers were built with a 460-prompt non-test two-way importance matrix (recipes in
[`tools/edge/recipes/`](../tools/edge/recipes/)). Verified on an NVIDIA H100 80 GB (`fp32`, batch size 1, `n=2,052`):

| Tier *(placeholder)* | Disk / Blocks | Recipe | vs BF16: top / m >= 0.20 / mean \|dp\| | vs FP32: top / m >= 0.20 / mean \|dp\| |
|---|---|---|---|---|
| `nano-tier1` | `3.57 / 2.00 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v,o}` `F16` | `99.37%` / **100.00%** / `0.00818` | `99.46%` / **100.00%** / `0.00704` |
| `nano-tier2` | `3.13 / 1.65 GiB` | `nano-tier1` + `tok` `Q6_K` + `blk.15..34` FFN `Q5_K`/`Q6_K` | `99.27%` / **100.00%** / `0.01081` | `99.17%` / **100.00%** / `0.00969` |
| `mini-tier1` | `6.54 / 4.47 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{q,k,v,o}` `F16` | `99.61%` / **100.00%** / `0.00592` | `99.61%` / **100.00%** / `0.00497` |
| `mini-tier2` | `5.60 / 3.53 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v}` `F16`, `blk.24..41` FFN `Q5_K` | `99.56%` / **100.00%** / `0.00701` | `99.46%` / **100.00%** / `0.00621` |

On the native runtime (44 bundled examples, one option order, 8 threads, Intel Xeon Platinum 8460Y+ across AVX2,
AVX-512 VNNI, and default AMX), all four tiers matched `44/44` FP32 top choices (`0.0067–0.0096` mean `|dp|` on nano
tiers, `0.0012–0.0030` on mini tiers); larger native tier replays are still running.

**Two-way vs one-way gain:** reading these models two-way adds **+3.0 percentage points** on the 2,045-decision public
gold set (NVIDIA H100 80 GB, FP32: `nano` `+3.08 pt` `[+1.42, +4.71]`, `mini` `+2.98 pt` `[+1.30, +4.82]`; one-way
shifts probabilities by `~0.16` mean `|dp|`). Against stock one-way `llama.cpp` on the exact four GGUF files over 200
stratified gold decisions (Linux x86_64 CPU), one-way shifts probabilities by `0.132–0.149` mean `|dp|`, with two-way
adding `+2.0–2.5 pt` on `nano-tier1`/`nano-tier2` (within the 95% CI) and a significant `+5.5–6.0 pt` on
`mini-tier2`/`mini-tier1`.

## Limits

- **Windows:** the Windows x64 CPU + Vulkan wheel is cross-built and the CI workflow has not run yet.
- **Physical 6 GB / 8 GB NVIDIA GPUs:** none were measured yet; 6 GB and 8 GB CUDA numbers were measured on an NVIDIA
  H100 80 GB under a process memory cap.
- **`mini` on a laptop CPU:** slow (`2.4–2.8 s` per 256-token decision on 8 Xeon Platinum 8460Y+ cores forced to
  AVX2); use `nano` on laptop CPUs or run `mini` on AMX, Metal, Vulkan, or CUDA.
- **`F16` on a Mac's CPU:** slower than PyTorch; use Metal (`--edge-device auto` or `metal`), or `Q8_0` / `tier1` /
  `tier2` on CPU.

## Upgrading from 3.0.6

`pip install -U "basal-engine[edge]"` (plus `pip install basal-edge-cuda` for native CUDA on Linux x86_64). Existing
3.0.6 models load, answer, and validate their calibration files as before.
