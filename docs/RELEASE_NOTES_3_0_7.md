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

- **CPU serving (use F16 files):** on CPUs, recommend the F16 files while a CPU W8A16 path is being built — ggml's CPU
  kernels quantize activations for `Q8_0` and K-quant weights, which loses accuracy on the quantized tiers.
  - **Automatic AMX-BF16 (`BASAL_EDGE_PREFILL=auto`):** on Linux x86_64 servers with AMX tile permission, `auto` selects
    AMX-BF16 for F16 and BF16 files. On an Intel Xeon Platinum 8460Y+ (8 physical cores, 256 tokens): `nano` F16
    `133 ms` (`2,050/2,052` vs fp32), `mini` F16 `346 ms` (`2,049/2,052` vs fp32); on the 44 bundled examples (best of
    3): `7.98 dec/s` vs `5.44 dec/s` for eager BF16.
  - **Packed AVX2 F16 (`BASAL_EDGE_PREFILL=avx2-f16`):** on x86_64 laptops with AVX2, FMA, and F16C, packs F16 prefill
    weights into 16-output tiles with fp32 accumulation (`nano` F16 on 8 Xeon Platinum 8460Y+ cores forced to AVX2, 256
    tokens: `641 ms`, `4.6 GiB` RSS, `2,052/2,052` vs fp32).
- **Native CUDA (`--edge-device cuda`) vs PyTorch `--table-offload` (H100 under a 6 GiB cap):** on matched 400×5
  public `LocalLLaMA/typed-decisions` HTTP traffic (4 / 16 concurrent clients, NVIDIA H100 80 GB capped to 6 GiB):
  - **`nano`:** use PyTorch `--mode fast-nocompile --table-offload auto` when the card is free (**`146.7 / 161.0 dec/s`**,
    exact BF16, peak `6,059 MiB`), or native edge `nano-tier1` (`71.0 / 72.0 dec/s`, `3,191 MiB`) / `nano-tier2`
    (`70.4 / 71.1 dec/s`, `2,835 MiB` on original tier2) when GPU memory is shared or under 6 GB (~half the memory).
  - **`mini`:** use native edge **`mini-tier2`** first (**`43.1 / 43.5 dec/s`**, peak `4,969 MiB` on original tier2,
    ~1.2 GiB headroom; `mini-tier1` `43.2 / 43.7 dec/s`, `5,935 MiB`), then PyTorch `--mode int8 --table-offload auto`
    W8A16 (`32.3 / 32.3 dec/s`, peak `5,831 MiB`) when serving directly from safetensors.
  - Single-prompt native CUDA latency on H100 under `--edge-gpu-mb 6144` (256 / 1,024 / 4,096 tokens): `nano` F16
    `10.9 / 43.1 / 202.2 ms` (peak `4,823 MiB`), `nano-tier2` `10.9 / 40.9 / 221.4 ms` (`3,019 MiB`), `mini-tier2`
    `17.5 / 62.8 / 269.6 ms` (`5,361 MiB`). `mini-tier1` plans about `6,234 MiB` at 4,096 tokens (8 GB); `mini` F16
    needs an 11 GiB budget. These are H100-under-cap numbers; physical 6–8 GB cards will differ.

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

## Four GPU / Metal GGUF tiers and two-way reading gain

Four mixed-precision GGUF tiers for GPU and Metal backends (CUDA, Apple Silicon Metal, Vulkan; use F16 files on CPU
while a CPU W8A16 path is being built) were built with a 460-prompt non-test two-way importance matrix (recipes in
[`tools/edge/recipes/`](../tools/edge/recipes/)). Verified on an NVIDIA H100 80 GB (`fp32`, batch size 1, `n=2,052`):

| Tier *(placeholder)* | Disk / Blocks | Recipe | vs BF16: top / m >= 0.20 / mean \|dp\| | vs FP32: top / m >= 0.20 / mean \|dp\| |
|---|---|---|---|---|
| `nano-tier1` | `3.57 / 2.00 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{k,v,o}` `F16` | `99.37%` / **100.00%** / `0.00818` | `99.46%` / **100.00%** / `0.00704` |
| `nano-tier2` | `3.23 / 1.74 GiB` | `nano-tier1` + `tok` `Q6_K` + `blk.15..34` FFN `Q6_K` | `99.46%` / **100.00%** / `0.00901` | `99.46%` / **100.00%** / `0.00790` |
| `mini-tier1` | `6.54 / 4.47 GiB` | `Q8_0`, PLE `IQ4_XS`, `attn_{q,k,v,o}` `F16` | `99.61%` / **100.00%** / `0.00592` | `99.61%` / **100.00%** / `0.00497` |
| `mini-tier2` | `6.46 / 3.78 GiB` | `Q8_0`, PLE `Q6_K`, `tok` `Q6_K`, `blk.0..23` `attn_{q,k,v,o}` `F16`, `blk.24..41` FFN `Q5_K` | `99.51%` / **100.00%** / `0.00621` | `99.51%` / **100.00%** / `0.00524` |

On the native CUDA runtime (cuBLAS prefill, NVIDIA H100 80 GB, `--edge-gpu-mb 6144`, all 2,052 public decisions vs
FP32), both tier2 files stay under `2×` BF16 mean `|dp|` with `100.00%` high-margin agreement and gold accuracy inside
the paired 95% CI: `nano-tier2` `0.00854` (`1.94×` BF16, `99.32%` top, `1,890/1,890` m >= 0.20, gold `+0.00 pt`
`[-0.35, +0.35]`, peak `3,019 MiB`) and `mini-tier2` `0.00571` (`1.86×` BF16, `99.56%` top, `1,883/1,883` m >= 0.20,
gold `-0.10 pt` `[-0.39, +0.15]`, peak `5,361 MiB`). On native Vulkan (H100, integer-dot disabled), `nano-tier2` hits
`0.00797` (`1.81×` BF16, `1,890/1,890`, peak `2,585 MiB`) and `mini-tier2` hits `0.00539` (`1.76×` BF16, `1,883/1,883`,
peak `4,912 MiB`).

**Two-way vs one-way gain:** reading these models two-way adds **+3.0 percentage points** on the 2,045-decision public
gold set (NVIDIA H100 80 GB, FP32: `nano` `+3.08 pt` `[+1.42, +4.71]`, `mini` `+2.98 pt` `[+1.30, +4.82]`; one-way
shifts probabilities by `~0.16` mean `|dp|`). Against stock one-way `llama.cpp` on the exact four GGUF files over 200
stratified gold decisions (Linux x86_64 CPU), one-way shifts probabilities by `0.132–0.149` mean `|dp|`, with two-way
adding `+2.0–2.5 pt` on `nano-tier1`/`nano-tier2` (within the 95% CI) and a significant `+5.5–6.0 pt` on
`mini-tier2`/`mini-tier1`.

## Limits

- **Quantized tiers on CPU:** ggml's CPU kernels quantize activations for `Q8_0` and K-quant matmuls, which loses
  accuracy (for example, `mini-tier2` on Xeon Platinum 8460Y+ AMX reached `2.63×` BF16 mean `|dp|` with a high-margin
  miss, and on a 500-decision stratified subset `mini-tier2` AVX2 and `mini-tier1` AVX-512 VNNI dropped `-0.80 pt`
  `[-1.62, -0.19]` gold accuracy). Use F16 files on CPU (`AMX-BF16` automatic on servers, `avx2-f16` on laptops) and
  the quantized tiers on GPU / Metal; a CPU W8A16 path is being built.
- **Windows:** the Windows x64 CPU + Vulkan wheel is cross-built and the CI workflow has not run yet.
- **Physical 6 GB / 8 GB NVIDIA GPUs:** none were measured yet; 6 GB and 8 GB CUDA numbers were measured on an NVIDIA
  H100 80 GB under a process memory cap.
- **`mini` on a laptop CPU:** slow (`2.4 s` per 256-token decision on 8 Xeon Platinum 8460Y+ cores forced to AVX2 with
  F16 `avx2-f16`); use `nano` F16 on laptop CPUs or run `mini` on AMX, Metal, Vulkan, or CUDA.
- **`F16` on a Mac's CPU:** slower than PyTorch; use Metal (`--edge-device auto` or `metal`), where both F16 and the
  quantized tiers run cleanly.

## Upgrading from 3.0.6

`pip install -U "basal-engine[edge]"` (plus `pip install basal-edge-cuda` for native CUDA on Linux x86_64). Existing
3.0.6 models load, answer, and validate their calibration files as before.
