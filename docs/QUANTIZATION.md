# Low precision and ports: FP8, MLX, GGUF

All routes read the same answer: the probabilities of the option letters at the answer position. Lower precision and
other runtimes change a small share of decisions, which we report as agreement of the top answer with the bf16 / fp32
model on the same items.

## What ships with basal-1.5

| format | repositories | runs on | how |
|---|---|---|---|
| bf16 safetensors | `Remek/basal-1.5-4.5B`, `Remek/basal-1.5-max`, `Remek/basal-1.5-mini` | NVIDIA GPUs (basal engine, vLLM, SGLang), Apple Silicon (MPS) and CPU (eager) | `basal-serve --model ...` |
| MLX 8-bit (affine, group 64) | `...-MLX-8bit` | Apple Silicon | `basal-serve --mode mlx` |
| MLX 4-bit (`nvfp4`, group 16, FP8 scales) | `...-MLX-fp4` | Apple Silicon | `basal-serve --mode mlx` |
| GGUF (Q8_0, Q4_K_M) | `...-GGUF` | Ollama, llama.cpp (CPU, Apple Silicon, consumer GPUs) | `basal-serve --mode ollama` / `--mode llamacpp` |
| FP8 (NVIDIA ModelOpt) | `...-FP8` | vLLM on Hopper, Ada and Blackwell | `basal-serve --mode vllm` |
| NVFP4 (NVIDIA ModelOpt) | `...-NVFP4` (4.5B, max) | vLLM on Blackwell | `basal-serve --mode vllm` |

For vLLM, basal-1.5 also ships FP8 / NVFP4 ModelOpt checkpoints ([below](#basal-15-the-modelopt-checkpoints)). In the
basal engine itself, the bf16 weights are quantised on the fly:

| precision | how | GPUs | agreement with fp32 (basal-1.0-4.5B) | basal-1.5 |
|---|---|---|---|---|
| bf16 | `--mode fast` | any CUDA GPU, sm80+ | ≥ 0.99 (identical decisions up to bf16 noise) | 0.997 |
| FP8 (on the fly) | `--mode fp8` (torchao dynamic FP8, per-row scales) | Hopper, Blackwell (Ada: FP8 compilation stalled on an RTX 4090) | ≈ 0.96–0.98 | not measured |
| NVFP4 (on the fly) | `--mode nvfp4` (torchao, experimental) | Blackwell | 0.90–0.91 (−3 accuracy points) | not recommended |

**basal-2.0 under FP8** (3.0): the decisions of 15 served requests (59 choice questions; compress requests over 1.5k-6k
tokens, 370 sentences kept or dropped; single, five, ten and forty questions per request) against the same model in
bf16 (`--mode fast`). "Confident changes" counts the changed choices that bf16 made by a margin of 0.05 or more; max
\|dp\| is the largest move of a choice probability.

| model | GPU | `--mode fp8` (on the fly): choices / compress sentences / all | confident changes | max \|dp\| | the `-FP8` checkpoint |
|---|---|---|---|---|---|
| basal-2.0-mini | H100 | 96.6% / 90.5% / 92.3% (2 starts, identical) | 1 (margin 0.107) | 0.090 | 100% / 88.1% / 91.1% |
| basal-2.0-mini | RTX PRO 6000 Blackwell | 93.2% / 88.9% / 90.7% (2 starts, identical) | 1 (margin 0.091) | 0.099 | 96.6% / 87.0% / 89.8% (2 confident changes) |
| basal-2.0-4.5B | RTX PRO 6000 Blackwell | 76.3% / 83.2% / 84.6% (1 start) | 0 (every change at a margin under 0.015) | 0.037 | not measured |

Small models lose more under FP8: FP8 moves basal-2.0-mini's probabilities by up to 0.09-0.10 and changes choices that
bf16 made with a clear margin; the 4.5B moves by under 0.04 and changes only near-ties. The 4.5B's lower raw agreement
on this set comes from its near-ties: on the ten- and forty-question requests it gives three options about 0.34 each,
and FP8 flips which one is on top. A compress request keeps a sentence by its rank, so close sentences swap at both
sizes. For decisions that must match bf16, serve bf16 (`--mode fast`).

**basal-2.0 under NVFP4** (`--mode nvfp4`, experimental), the same requests and measures:

| model | GPU | `--mode nvfp4` (on the fly): choices / compress sentences / all | confident changes | max \|dp\| |
|---|---|---|---|---|
| basal-2.0-mini | RTX PRO 6000 Blackwell | 96.6% / 71.6% / 78.0% (1 start) | 1 (margin 0.067) | 0.159 |

NVFP4 keeps most choices, but it moves the probabilities about twice as far as FP8 and changes about three in ten of
the sentences a compress request keeps or drops. It stays experimental, and not for decisions that must match bf16.
Its first start compiles for about 25 minutes on an RTX PRO 6000 (about 50 on a B300).

## Engines

The same table as in the README: which engine serves which format, and what is verified on basal-1.5.

<!-- engines -->
| engine | `basal-serve` mode | hardware | what it is for | quick start | status (basal-1.5, 4.5B) |
|---|---|---|---|---|---|
| **basal engine** (PyTorch) | `fast` (also `fast-nocompile`, `fp8`, `nvfp4`); `mps`; `eager --device mps\|cpu` | NVIDIA GPUs (sm80+); Apple Silicon with `mps` (packed requests on the Mac's GPU, no CUDA graphs) or `eager`; CPU with `mps --device cpu` (packed requests) or `eager` | the primary server: packed requests (SOAM), evidence spans, `fp8` on Hopper and Blackwell | `basal-serve --model Remek/basal-1.5-4.5B --mode fast` | **verified**: served check on one H100, 13.7 ms p50 per question over HTTP, 64.4 decisions/s with 32 clients |
| **vLLM** | `vllm` | NVIDIA GPUs | an alternative CUDA server | `basal-serve --model Remek/basal-1.5-4.5B --mode vllm` (extra `basal-engine[vllm]`) | **verified offline** (one H100, `basal-bench`, 1,000 development decisions): agreement 0.994 with the fp32 engine, accuracy 0.928 vs 0.930, 147 decisions/s |
| **SGLang** | `sglang` | NVIDIA GPUs | an alternative CUDA server (RadixAttention prefix sharing) | `basal-serve --model Remek/basal-1.5-4.5B --mode sglang` (own environment: `sglang[srt]==0.5.21`, then basal with `--no-deps`) | **verified offline** (one H100, `basal-bench`, 1,000 development decisions): agreement 0.995 with the fp32 engine, accuracy 0.925 vs 0.930, 104.6 decisions/s; on Werdykt the same answer as the basal engine on 98.3% of items (97.0% for states over 8k tokens) |
| **MLX** | `mlx` (default on a Mac with `basal-engine[mlx]`); `mlx-q8` | Apple Silicon | Macs: `-MLX-8bit` (recommended) or `-MLX-fp4` (half the memory); `mlx-q8` makes 8-bit weights from bf16 at load time | `basal-serve --model Remek/basal-1.5-4.5B-MLX-8bit --mode mlx` (extra `basal-engine[mlx]`) | **verified** on an Apple M4 Pro (500 development decisions): agreement with bf16 0.992 (`-MLX-8bit`) / 0.970 (`-MLX-fp4`), 587 / 581 ms per question |
| **Ollama** | `ollama` | CPU, Apple Silicon, consumer GPUs | local and desktop use with Ollama (`-GGUF`) | 1. `hf download Remek/basal-1.5-4.5B-GGUF --local-dir basal-1.5-4.5B-GGUF` 2. in that folder: `ollama create basal-1.5-4.5b:q8_0 -f Modelfile.Q8_0` 3. `basal-serve --model ./basal-1.5-4.5B-GGUF --mode ollama --ollama-model basal-1.5-4.5b:q8_0` | **verified** on an Apple M4 Pro (500 development decisions): agreement with bf16 0.994 (`Q8_0`) / 0.980 (`Q4_K_M`), 518 / 542 ms per question |
| **llama.cpp** | `llamacpp`; `gguf` | CPU, Apple Silicon, consumer GPUs | `llama-server` with the `-GGUF` files; the engine's token ids are sent as is. `--mode gguf --gguf <file>` runs the file in process instead (extra `basal-engine[gguf]`, [GGUF.md](GGUF.md)) | 1. `llama-server -m basal-1.5-4.5B-GGUF/basal-1.5-4.5B-Q8_0.gguf -c 4096 --port 8080` 2. `basal-serve --model ./basal-1.5-4.5B-GGUF --mode llamacpp` | **verified** on an Apple M4 Pro (500 development decisions): agreement with bf16 0.994 (`Q8_0`) / 0.980 (`Q4_K_M`), 427 / 446 ms per question |

**`basal-serve` is the decision layer in every row.** vLLM, SGLang, MLX, Ollama and llama.cpp run the weights; the typed answers (a calibrated probability for each of your options, both option orders, the state shared by several questions, `multi`, `act` and `facts`) come from `basal-serve --mode <engine>` in front of them, with the same HTTP API in every mode. A plain `ollama run` or `llama-cli` gives free text only. Evidence spans need the PyTorch engine (`fast`, `eager`); vLLM and SGLang start with a 4,096-token context (longer states are refused); raise it with `--max-len` (e.g. 32768 for long documents). Install and first request for each engine: [install and run](INSTALL.md).
<!-- /engines -->

## Ports: agreement and speed

Apple M4 Pro, 24 GB, macOS 15.7; the uploaded files.

| model | port, engine | agreement with the reference | accuracy (change) | ECE | latency, 1 / 5 questions per state | memory |
|---|---|---|---|---|---|---|
| basal-1.5 (4.5B) | PyTorch MPS, bf16 (reference) | – | 0.936 | 0.030 | 817 ms / 3.99 s | 9.5 GB |
| basal-1.5 (4.5B) | MLX `-MLX-8bit` | 0.992 | 0.940 (+0.004) | 0.037 | 587 ms / 2.19 s | 5.2 GB |
| basal-1.5 (4.5B) | MLX `-MLX-fp4` (nvfp4) | 0.970 | 0.922 (−0.014) | 0.039 | 581 ms / 2.10 s | 2.9 GB |
| basal-1.5 (4.5B) | GGUF Q8_0, llama.cpp | 0.994 | 0.938 (+0.002) | 0.031 | 427 ms / 1.67 s | 5.1 GB |
| basal-1.5 (4.5B) | GGUF Q8_0, Ollama | as llama.cpp | as llama.cpp | as llama.cpp | 518 ms / 1.76 s | 5.1 GB |
| basal-1.5 (4.5B) | GGUF Q4_K_M, llama.cpp | 0.980 | 0.936 (±0.000) | 0.030 | 446 ms / 1.73 s | 2.9 GB |
| basal-1.5 (4.5B) | GGUF Q4_K_M, Ollama | as llama.cpp | as llama.cpp | as llama.cpp | 542 ms / 1.84 s | 2.9 GB |
| basal-1.5-max (11B) | GGUF Q8_0, llama.cpp (reference) | – | 0.948 | 0.033 | 1.16 / 3.67 s | 11.9 GB |
| basal-1.5-max (11B) | GGUF Q8_0, Ollama | as llama.cpp | as llama.cpp | as llama.cpp | 1.10 / 3.67 s | 11.9 GB |
| basal-1.5-max (11B) | MLX `-MLX-8bit` | 0.996 | 0.948 (±0.000) | 0.027 | 1.36 / 5.20 s | 12.1 GB |
| basal-1.5-max (11B) | MLX `-MLX-fp4` (nvfp4) | 0.972 | 0.928 (−0.020) | 0.025 | 1.32 / 4.92 s | 6.7 GB |
| basal-1.5-max (11B) | GGUF Q4_K_M, llama.cpp | 0.994 | 0.942 (−0.006) | 0.027 | 1.22 / 3.85 s | 6.8 GB |
| basal-1.5-max (11B) | GGUF Q4_K_M, Ollama | as llama.cpp | as llama.cpp | as llama.cpp | 1.16 / 3.84 s | 6.8 GB |
| basal-1.5-mini (1.5B) | PyTorch MPS, bf16 (reference) | – | 0.918 | 0.037 | 279 ms / 1.35 s | 3.2 GB |
| basal-1.5-mini (1.5B) | MLX `-MLX-8bit` | 0.998 | 0.916 (−0.002) | 0.037 | 196 / 713 ms | 1.8 GB |
| basal-1.5-mini (1.5B) | MLX `-MLX-fp4` (nvfp4) | 0.908 | 0.882 (−0.036) | 0.059 (0.046 with its `CALIBRATION.mlx.json`) | 197 / 728 ms | 1.0 GB |
| basal-1.5-mini (1.5B) | GGUF Q8_0, llama.cpp | 0.998 | 0.918 (±0.000) | 0.036 | 160 / 613 ms | 1.7 GB |
| basal-1.5-mini (1.5B) | GGUF Q8_0, Ollama | as llama.cpp | as llama.cpp | as llama.cpp | 186 / 647 ms | 1.7 GB |
| basal-1.5-mini (1.5B) | GGUF Q4_K_M, llama.cpp | 0.964 | 0.914 (−0.004) | 0.032 | 157 / 613 ms | 1.0 GB |
| basal-1.5-mini (1.5B) | GGUF Q4_K_M, Ollama | as llama.cpp | as llama.cpp | as llama.cpp | 196 / 641 ms | 1.0 GB |

Measured on 500 held-out Polish development decisions, both option orders, calibrated; reference = the same weights in
PyTorch bf16 on the same machine (for basal-1.5-max, which does not fit this Mac in bf16: GGUF Q8_0 with llama.cpp);
agreement = same top option as the reference; latency = median per decision (both option orders) through the basal
server path, with 1 and 5 questions per state.

Accuracy here is on a 500-decision sample, to check that each port matches its reference; to compare model sizes, see
the basal-1.5 benchmark table ([v1.5.0 README](https://github.com/rkinas/basal/tree/v1.5.0#other-results)).

4-bit ports trade accuracy for memory: on basal-1.5 the 4-bit MLX port costs about 1.4 points (4.5B), 2.0 points (max, against its GGUF Q8_0) and 3.6 points (mini); the 8-bit ports and GGUF Q8_0 stay within noise. Use 8-bit when accuracy matters.

> [!WARNING]
> **Quality warning.** The 4-bit MLX ports of basal-1.5-mini and basal-1.5-max lose accuracy, and their confidence thresholds are not certified: mini's about 3.6 points against bf16 (0.882 vs 0.918), max's about 2.0 points against its GGUF Q8_0 reference (0.928 vs 0.948). For mini, use `-MLX-8bit` or GGUF (`Q8_0` / `Q4_K_M`), whose accuracy stays within noise of bf16; for max, use `-MLX-8bit` (agreement 0.996, accuracy 0.948) or, with Ollama / llama.cpp, GGUF `Q4_K_M` (0.994, 0.942). For vLLM, the NVFP4 checkpoint of basal-1.5 (4.5B) loses about 2.8 accuracy points (0.902 vs 0.930; agreement 0.937); use `-FP8` unless memory or throughput matters more.

## MLX (Apple Silicon)

`basal-serve --mode mlx` runs the `-MLX-8bit` or `-MLX-fp4` ports, or a bf16 model directory, with MLX / mlx-lm on
the GPU of an Apple Silicon Mac (install `basal-engine[mlx]`). The state of a request is computed once into a KV cache
shared by all its questions and option orders.

`--mlx-packed` (opt-in, off by default) runs a group of a Llama model (basal-1.x, 2.x) whose state and option orders fit
in 512 tokens as one packed forward instead: the state once, then every option order, with explicit positions and a
mask that lets each order see the state and itself only; several groups share one forward. Groups that do not fit,
Gemma 4 (basal-omni) and RoPE variants whose frequencies depend on the sequence length (dynamic, yarn, longrope) keep
the KV cache. In fp32 the decisions equal the KV-cache path; in bf16 and 8-bit the probabilities move slightly (a
different summation order), and the shipped `CALIBRATION.mlx.json` was fitted on the default path, so check
`--mlx-packed` against it before relying on the calibrated thresholds.

Our 2.3.1 checks on an Apple M4 Pro (24 GB), `--mlx-packed` against the default path:

| | basal-2.0-mini-MLX-8bit | basal-1.0-1.5B (bf16) | basal-2.0-4.5B-MLX-8bit |
|---|---|---|---|
| 2 orders, 44 bench examples (ms, two runs) | 118 / 124 -> 104 / 107 | 158 / 164 -> 136 / 130 | 379 / 390 -> 331 / 330 |
| decisions/s, two orders | 8.9 / 6.1 -> 9.5 / 8.1 | 6.4 / 6.4 -> 7.7 / 8.1 | 2.7 / 2.7 -> 2.9 / 3.0 |
| top answer = eager-fp32, per readout (frozen dev v2) | 0.9925 -> 0.9925 (4,000) | 0.9975 -> 0.9958 (2,400; McNemar p 0.29) | not run (fp32 does not fit in 24 GB) |
| same decision as the default path at margin >= 0.2 | 1,903 / 1,903 | 1,043 / 1,043 | 2,904 / 2,905 |
| largest probability change | 0.095 | 0.021 | 0.176 |
| automated at 5% with the shipped `CALIBRATION.mlx.json` (no type is certified at 1%) | 41.8% -> 42.1%, +0.25 pt [-0.10, +0.60] | (no MLX file) | 28.7% -> 28.5%, -0.20 pt [-0.60, +0.20] |

One order is unchanged (single prompts never pack), and no length band up to 512 tokens was slower than the default
path. The automated decisions made no error on either path. `--mlx-packed` stays opt-in in 2.3.1: on
basal-2.0-4.5B-MLX-8bit the lower bound of the change in the automated share at 5% (-0.60 pt) is below our -0.5 pt
bar for a change of path under a shipped calibration file.

`--mlx-forward basal` (opt-in, 2.5; the default `mlx-lm` is the path above) runs Llama (basal-1.x, 2.x) and Gemma 4
(basal-omni) through basal's own loop over mlx-lm's layers and weights. From the last layer with its own keys and
values on, only the readout rows run (that layer still computes its keys and values at every position): for Llama
the last layer, for Gemma 4 E2B / E4B the last 19 of 42 layers (the
last 18 reuse the keys and values of earlier layers). A shared state stops after that layer's keys and values. The
projections that read one input become one matrix where a self-check at load finds the same bits (on our models
gate / up; q / k / v stays separate). With every layer at every position this forward equals mlx-lm's bit for bit;
the readout rows only change the rounding. Our checks on an Apple M4 Pro (24 GB): 184 readouts per model (the 44
bundled items in two orders, and four questions in two orders over 1,000- and 3,000-token states), against PyTorch
eager on MPS, and the median of 7 (mini) or 5 (omni) interleaved runs:

| | basal-2.0-mini-MLX-8bit | basal-omni-1.0-mini-MLX |
|---|---|---|
| top answer = eager bf16, `mlx-lm` -> `basal` | 178 -> 178 / 184 | 181 -> 181 / 184 |
| top answer = default path | 184 / 184 | 184 / 184 |
| mean / largest probability change vs the default path | 0.0001 / 0.0008 | 0.0019 / 0.070 |
| one prompt (ms) | 93 -> 90 | 175 -> 105 |
| one question, two orders (ms) | 126 -> 121 | 193 -> 155 |
| four questions x two orders over 1,000 tokens (ms) | 972 -> 972 | 1,717 -> 1,462 |
| one prompt over 3,000 tokens (ms) | 1,877 -> 1,922 | 5,341 -> 3,003 |

The basal-omni-1.0-mini-MLX one-prompt and one-question rows were measured again on 8 Nov 2026 (Apple M4 Pro 24 GB,
basal 3.0 development tree `ee919dc`, mlx 0.32.4, `basal-bench` on the 44 bundled examples; in 2.5 they were 225 -> 131
and 222 -> 179 ms); the other rows are the 2.5 measurement.

In fp32 (basal-2.0-mini) both forwards give eager-fp32's top answer on all 184 readouts. The gain is where the skipped
layers are: basal-omni at its readout rows, little for Llama (one layer of 32). The shipped `CALIBRATION.mlx.json`
was fitted on the default path, so check `--mlx-forward basal` against it before relying on the calibrated
thresholds; on basal-omni the probabilities move more (8-bit matmuls of a few rows round differently).

basal-omni-pico (Qwen3.5, Gated DeltaNet) runs `--mode mlx` from its own repository's bf16 weights, computed in
float32 (2.5). `--mlx-compute bf16` (opt-in, off by default) keeps the weights in bf16 and computes in bf16: faster,
but further from float32. Apple M4 Pro, 1,700 held-out decisions, against CUDA eager float32:

| | `--mlx-compute auto` (float32, the default) | `--mlx-compute bf16` |
|---|---|---|
| single prompts: same top answer / changed where float32's margin >= 0.05 | 100.00% / 0 | 99.41% / 1 |
| five questions in two option orders (17,000 readouts) | 99.98% / 0 | 99.33% / 8 |

`--mlx-compute bf16` read the 1,700 single prompts in 0.136 s each on a 48 GB M4 Pro, 1.25x the GGUF Q8_0 path's
0.171 s on the same Mac. For comparison, CUDA's own bf16 path (eager) agrees with float32 on 99.48% of the 17,000
readouts, with 3 changed at a margin >= 0.05.

The default float32 compute on a 24 GB M4 Pro (8 Nov 2026, basal 3.0 development tree `ee919dc`, mlx 0.32.4): 34 ms for
one prompt and 55 ms for one question in two orders, 17.4 decisions/s (`basal-bench`, the 44 bundled examples), 3.8 GB
of MLX memory at its peak; the 81 requests of our backend parity set in 52.9 s one at a time, with CUDA float32's top
answer on all 660 decisions ([HARDWARE.md](HARDWARE.md#basal-omni-on-apple-silicon-mlx-apple-m4-pro-24-gb)).

- `-MLX-8bit`: affine 8-bit decoder weights (group 64, a bf16 scale and bias per group);
- `-MLX-fp4`: MLX `nvfp4` decoder weights (4-bit floating point E2M1, group 16, FP8 scales);
- in both, the token embeddings and the output head stay in bf16, because the decision is read from the output head's
  logits of the option letters.

**Why these two formats.** On a development 4.5B checkpoint (500 decisions, Mac M4 Pro), the agreement of the top
answer with the bf16 model was 0.998 for affine 8-bit, 0.966 for `nvfp4`, 0.940 for MLX `mxfp8` and 0.938 for `mxfp4`:
MLX's 8-bit floating-point format changed as many decisions as the 4-bit ones, so the 8-bit port uses affine 8-bit, and
the 4-bit port uses `nvfp4`. Prefer `-MLX-8bit`; use `-MLX-fp4` when memory is tight. For basal-1.5-mini use `-MLX-8bit` (1.8 GB, agreement 0.998) or GGUF `Q4_K_M` (1.0 GB, 0.964); its `-MLX-fp4` port costs about 3.6 accuracy points (agreement 0.908, accuracy 0.882 vs 0.918). (`nvfp4` is
still the best MLX 4-bit format on mini.) Mini's `-MLX-fp4` ships its own temperatures in `CALIBRATION.mlx.json`; its
thresholds are copied from bf16 and not certified for that port.

```bash
uv pip install "basal-engine[mlx] @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.2.tar.gz"
basal-serve --model Remek/basal-1.5-4.5B-MLX-8bit --mode mlx --port 8000
```

## GGUF for Ollama and llama.cpp

The `-GGUF` repositories hold `Q8_0` and `Q4_K_M` files, one Ollama `Modelfile.<quant>` per file, the tokenizer,
chat template and calibration file. Two details of the export matter for decisions:

- **Tokenizer fields.** The stock llama.cpp conversion writes the same score (−1000) for every token of this
  tokenizer, so Ollama and other text clients split prompts differently from the original tokenizer (on a check of
  400 prompts, none was identical). The export sets the scores from the BPE merge ranks and `add_space_prefix =
  false`, and matches every added token (`<|im_start|>`, `<|im_end|>`, …) whole, as the Hugging Face tokenizer does:
  all 400 prompts are then tokenized exactly as by the original tokenizer, and `--mode ollama` and `--mode llamacpp`
  give the same answers.
- **`Q4_K_M`** is quantised with an importance matrix computed on decision prompts and keeps the output head and the
  token embeddings at Q8_0 (on a development 4.5B checkpoint the importance matrix raised agreement with bf16 from
  0.920 to 0.978; `Q8_0`: 0.990). basal is a
typed-decision model, not a chat model, so the basal server runs in front of the runtime: it renders basal's own prompt
with the answer prefix, sends it raw (Ollama 0.12.11 or newer: log-probabilities) or as token ids (llama.cpp), and reads
the option letters' log-probabilities of one generated token.

```bash
hf download Remek/basal-1.5-4.5B-GGUF --local-dir basal-1.5-4.5B-GGUF
cd basal-1.5-4.5B-GGUF && ollama create basal-1.5-4.5b:q8_0 -f Modelfile.Q8_0 && cd ..
basal-serve --model ./basal-1.5-4.5B-GGUF --mode ollama --ollama-model basal-1.5-4.5b:q8_0 --port 8000

llama-server -m basal-1.5-4.5B-GGUF/basal-1.5-4.5B-Q8_0.gguf -c 4096 --port 8080
basal-serve --model ./basal-1.5-4.5B-GGUF --mode llamacpp --llamacpp-url http://127.0.0.1:8080 --port 8000
```

**Requirements.** MLX: `basal-engine[mlx]` (mlx ≥ 0.32, mlx-lm ≥ 0.32), macOS 14 or newer on Apple Silicon (measured on
macOS 15.7). Ollama 0.12.11 or newer (log-probabilities; measured with 0.35.0). llama.cpp: measured with 0.5.0
(b11146). Every port supports both option orders, the calibration file, the shared state of several questions,
`multi`, `act` and `facts`; none supports evidence spans or early exit. On basal-1.5 (4.5B) the temperatures that fit
the ports best are 0.93–1.05 times the bf16 ones, so no per-engine calibration file is shipped; the one exception is
mini's `-MLX-fp4` (`CALIBRATION.mlx.json`).

How the ports are made and read, prefix sharing, tokens and options (`--http-parallel`, `--calibration`):
[PORTS.md](PORTS.md).

**Why through the basal server.** The basal server asks every question in two option orders, averages them and applies
the calibrated temperature of the question type; its thresholds for 1% and 5% error are fitted on exactly that
prediction. Calling a GGUF model directly with another prompt, one option order and raw probabilities gives different
answers and confidences. When we tested the basal-1.0-1.5B GGUF (Q8_0) on a Mac M4 Pro with llama.cpp, the conversion
itself was faithful (97.6% agreement with the H100 bf16 model with basal's own prompt, same accuracy), while a generic
decision prompt instead of basal's own format cost about 3 accuracy points. Even through the basal server, the
calibration of a quantised port is inherited, not validated: refit thresholds on your own labelled requests before
automating decisions with it.

## When does low precision help?

At batch size 1 a 4.5B model on a 400-token prompt is limited by kernel-launch overhead on server GPUs, by compute on
workstation and consumer GPUs, and by memory bandwidth on the DGX Spark. On Apple Silicon (M4 Pro) the prefill of a
decision is compute-bound: the 8-bit and 4-bit ports take about the same time (basal-1.5: MLX 8-bit 587 ms, fp4
581 ms; GGUF Q8_0 427 ms, Q4_K_M 446 ms) and only save memory. On NVIDIA GPUs, FP8 therefore helps most
where memory or compute is the bottleneck (DGX Spark: 92.0 → 44.6 ms, RTX PRO 6000: 18.9 → 14.9 ms, RTX 5090: 27.3 →
19.4 ms per decision, measured with the 4.5B architecture), little on the H100 (12.5 → 11.3 ms) and not at all on the
B300 (8.8 → 9.7 ms). The price is that 2–4% of decisions change. 4-bit formats change more decisions (about 10% for
NVFP4 on the 4.5B model, with −3 accuracy points; about 7 points on the 1.5B). Use bf16 when every decision counts, FP8
on workstation, consumer and desktop GPUs, and 4-bit formats where memory or throughput matters more than the last
points of accuracy.

## Prompt-format-2 models: the FP8 export

The `-FP8` checkpoints of the prompt-format-2 models are made with the same
[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) post-training quantisation (`FP8_DEFAULT_CFG`,
calibrated on 2,048 prompts of the model's calibration decisions, nvidia-modelopt 0.47.0), with more of the model
kept in bf16:

- the token embeddings and the output head (the decision is read from its logits);
- **the first two and the last two decoder layers** (layers 0, 1, 30, 31 of the 1.5B model; 0, 1, 58, 59 of the 4.5B;
  0, 1, 48, 49 of the 11B). Of the exports compared on the 4.5B model, this one had the best accuracy and calibration
  at 40 decisions/s or more: a fully quantised decoder agrees with bf16 as often (0.950) and is 4% faster, but loses
  0.2 points more accuracy; keeping every `down_proj` in bf16 as well agrees more often (0.957) but costs 13% of the
  speed.

The basal engine serves them natively in the `fast` mode (`FP8Linear` on `torch._scaled_mm`), with the projections
**unmerged** (`--merge auto` keeps FP8 checkpoints unmerged): re-quantising a merged weight per tensor moves decisions
as much as the quantisation itself.

How an export is accepted: on development decisions with 2–10 options, the items basal-1.5's own `-FP8` checkpoint
answers too, its decisions must agree with the bf16 model's at least as often as basal-1.5's FP8 does with its bf16
(within 0.5 points), both overall and where the bf16 model's top two options differ by at least 0.2; accuracy within
1 point and ECE within 0.01 of the bf16 model. Agreement on questions with 11–255 options, which basal-1.5 cannot
answer, is reported separately. The 4.5B export: agreement 0.950 overall and 0.991 at a margin of at least 0.2
(basal-1.5 FP8: 0.947 / 0.991), accuracy −0.2 points, ECE 0.054 against 0.061; on 11–255 options agreement 0.90.

## basal-omni-1.0-ultra quantised at load time (2.5)

The CUDA graph engine can quantise ultra's bf16 weights (31B, 59 GB) as it loads them. Both modes are opt-in and
serve basal-omni-1.0-ultra only: on basal-omni-1.0-max (12B) both lost too much accuracy against bf16, so basal-serve
refuses them for every other basal-omni model before any weight is loaded.

| | block FP8 | NVFP4 |
|---|---|---|
| command | `--mode fp8` (block scaling is the default for basal-omni) | `--mode nvfp4`, with the calibrated input amax (`--nvfp4-amax <file>` or the model's `NVFP4_AMAX.json`) and its own calibration (`CALIBRATION.nvfp4.json` or `--calibration`) |
| GPUs | Hopper, Blackwell; 80 GB (the bf16 weights are loaded on the GPU before they are quantised) | Blackwell |
| numbers | weights: one scale per 128 x 128 block; activations: one scale per 128 features of each token | e2m1 values, one FP8 scale per 16 inputs and a global scale per tensor; activations with a fixed global scale from calibration, block scales per token |
| bf16 layers | the first and the last 2 decoder layers (`--fp8-bf16-layers`), embeddings and head | the same |
| top answer as bf16 (calibration test) | 99.3% | 97.6% |
| error of the answers accepted at the 1% target | 0.57% (bf16 0.47%) | 0.72% |
| speed (one question over a ~1.5k-token state, 1 / 8 clients) | H100, the documented install: 5.3 / 5.2 requests/s (bf16 6.1 / 5.9, 0.87x; 2.3 / 2.4 before 3.0); with flashinfer (below): 7.7 / 7.5 (1.26x). RTX PRO 6000 Blackwell: 2.7 / 2.4 (bf16 2.25 / 2.1, 1.2x). 52.9 GB peak at 16 clients on the H100 (bf16 74.1 GB) | RTX PRO 6000 Blackwell: scoring 2.3x faster than bf16 on the same GPU |

Both kept the paired check against bf16 that a quantised mode has to pass (accepted answers at the 1% and 5% targets,
with confidence bounds), NVFP4 by a narrow margin. Use block FP8 when ultra has to fit one 80 GB GPU with room for
traffic; use NVFP4 when throughput on Blackwell matters more than the last half point of accuracy. `--nvfp4-scope mlp`
quantises the MLP only (1.6x); it was not better than the full variant.

Block FP8's GEMM is basal's own Triton kernel unless flashinfer is installed on a Hopper GPU: then it is flashinfer's
SM90 block-scaled kernel (DeepGEMM's), which is faster than bf16 on the H100 where the Triton kernel is not (table).
Neither the `fp8` extra nor the container image installs it:

- **Install it in the same command as torch**, so that both are resolved together:
  `uv pip install torch==2.11.0 torchvision==0.26.0 flashinfer-python==0.7.3 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`.
  Installed on its own, flashinfer-python 0.7.3 replaced torch 2.11.0 with 2.15.0 and Triton 3.6.0 with 3.9.0.
- **It needs nvcc**: its kernels are compiled at first use with the CUDA toolkit's nvcc (on `PATH`, in `CUDA_HOME` or
  in `/usr/local/cuda`), which the image's CUDA base does not include. Without nvcc the server takes the Triton
  kernel, as where flashinfer is not installed.
- Two cold starts with it gave byte-identical answers, and its GEMM gives a row the same bits whatever the rows around
  it. Its answers are not the Triton kernel's: it quantises the activations itself.

Before 3.0, block FP8 ran at 2.3 / 2.4 requests/s on the H100 without flashinfer (0.39x bf16). There one projection's
layer was compiled with its input width as a symbol, and the Triton kernel compiled for it read its operands one byte
at a time (about 25x slower than the other projections' kernels at 1,000 rows and more). 3.0's kernel addresses its
rows as multiples of 128 and loads 16 bytes at a time there too, with the same answers to the bit. `--mode int8` runs
the same kernel: 2.3 / 2.4 requests/s on the H100 before, 5.2 / 5.1 now.

The state cache is off in block FP8: `--state-cache-gb` is not used there (a warning at start-up), since continuing a
cached state gave NaN answers on ultra (H100). Requests are then served as without the cache. The 2.5.0 notes
announced the cache in block FP8 for 2.5.1; it has not been delivered yet.

### int8 for GPUs without FP8 (2.5)

Ampere GPUs (A100, A6000, RTX 30xx) have no FP8 tensor cores. `--mode int8` gives ultra the block layout of block FP8
with int8 values: weights in 128 x 128 blocks and activations in 128-feature tiles of each token, each with its own
scale (largest value / 127). The GEMM multiplies int8 by int8 into int32 for each 128-deep slice, which is exact, and
applies both scales in fp32. The first and the last 2 decoder layers stay bf16, as in FP8. It needs a GPU of compute
capability 8.0 or newer and the model's own calibration (`CALIBRATION.int8.json`, or `--calibration`). The weights take
about 31 GB.

| ultra, calibration test (8,560 decisions) | bf16 | int8 |
|---|---|---|
| top answer as bf16 | - | 99.4% |
| answers accepted at the 1% target | 56.8% | 56.7% (-0.16 points, 95% interval -0.40 to +0.08) |
| error of those answers | 0.47% | 0.52% |

It kept the same paired check as FP8 and NVFP4. On basal-omni-1.0-max (12B) the error of the accepted answers rose to
1.13% (target 1%), so int8 serves ultra only. Speeds on Ampere cards will come from users' measurements.

### Ultra on a 48 GB card: `--quant-load cpu` and `--graph-memory-gb` (2.5)

`--quant-load gpu` (the default) puts ultra's bf16 weights on the GPU before they are quantised, which needs an 80 GB
card. `--quant-load cpu` keeps them in host memory and moves one decoder layer at a time to the GPU, where it is
quantised, so the GPU holds about the quantised size: ultra in `--mode fp8` or `--mode int8` fits a 48 GB card. The
weights are the same as with the GPU load.

A GPU with less free memory runs smaller CUDA graph shapes, and its answers then differ from an 80 GB card's in the last
bits. `--graph-memory-gb N` sizes the shapes for N GiB of free memory after the weights instead of what is measured, so
every GPU given the same N runs the same shapes and gives the same answers. Measured on an H100 with 32 GB taken by
another process (about a 48 GB card): with `--mode fp8 --quant-load cpu --graph-memory-gb 10`, 1,700 of 1,700 answers
bit-identical to the same flags on the unloaded card, start-up 276 s, 5.9 decisions/s at 16 clients (single questions)
and 1.1 requests/s with five questions over long states, no errors.

```bash
basal-serve --model Remek/basal-omni-1.0-ultra --mode fp8 --quant-load cpu --graph-memory-gb 10 --port 8000
```

## Qwen3.5 in block FP8 with vLLM (experimental, 3.0)

The CUDA graph engine's own FP8 for Qwen3.5 (Gated DeltaNet) models such as basal-omni-pico is experimental: see
[Qwen3.5 in FP8 at load time](#qwen35-in-fp8-at-load-time-30). Plain `--mode fp8` serves only a shape that passed its
gate, and none has yet; `--fp8-experimental on` serves the others. `--mode nvfp4` and `--mode int8` are refused for
these models before loading. `--mode vllm` is the other path: it serves a Qwen3.5 checkpoint written in Qwen's own
block-FP8 format, the format of Qwen's FP8 releases (such as `Qwen/Qwen3.5-27B-FP8`). It is experimental and opt-in, and
no basal model ships in it: you write the port from a bf16 checkpoint with the script below. It saves memory, it is
not faster at 4B, and it changes more decisions than bf16 does.

> **Quality warning.** On a development 4B Qwen3.5 checkpoint, the port gave the top answer of the same checkpoint in
> bf16 under vLLM on 98.6% of 35,008 decisions. At the 5% error target it automated 1.57 points fewer of the `noul`
> decisions (80.6% -> 79.0%, 95% interval -3.00 to -0.14 points), and at the 1% target the error of the `noul`
> decisions it automated rose from 0.36% to 1.02%. Keeping every `down_proj` in bf16 recovered the pooled share but
> not `noul` (again -1.57 points at 5%, 0.98% error at 1%), and cost 0.93 accuracy points on the agent-action items
> (95% interval -1.67 to -0.27). The model's `CALIBRATION.json` was fitted in bf16 and is not certified for the
> port: fit its own before automating decisions with it. For decisions that must match bf16, serve bf16 (`--mode
> fast`, or `--mode vllm` on the bf16 checkpoint).

**The format** (what vLLM reads):

- `config.json` gets `"quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
  "weight_per_tensor": false, "act_per_tensor": false, "weight_block_size": [128, 128], "modules_to_not_convert":
  [...]}`.
- In FP8: every decoder layer's `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`, and
  each linear-attention layer's `in_proj_qkv`, `in_proj_z` and `out_proj`. Each weight is `float8_e4m3fn` `[out, in]`
  with a bf16 `weight_scale_inv` `[ceil(out / 128), ceil(in / 128)]`: one scale per 128 x 128 block, the block's
  largest absolute value / 448 (E4M3's largest), and the weight is the block divided by it. No bf16 first or last
  layers, and no calibration data.
- In bf16 (`modules_to_not_convert`, as in Qwen's releases): the output head, the token embeddings, and each
  linear-attention layer's `conv1d`, `in_proj_a` and `in_proj_b`; with `--keep-down` also every `down_proj`.
- Activations: quantised at run time (`dynamic`), one scale per 128 consecutive input features of each token.

The script takes a text-only Qwen3.5 checkpoint (`Qwen3_5ForCausalLM`, the form basal's Qwen3.5 models ship in) and
runs on the CPU (a 4B model in a few minutes; torch and safetensors):

```python
# block_fp8.py SRC OUT [--keep-down]: a text-only Qwen3.5 checkpoint (Qwen3_5ForCausalLM, bf16) in Qwen's block FP8
import json, re, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, out, keep_down = Path(sys.argv[1]), Path(sys.argv[2]), "--keep-down" in sys.argv[3:]
FP8 = re.compile(r"\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj"
                 r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))\.weight$")
BF16 = re.compile(r"(embed_tokens|\.linear_attn\.(conv1d|in_proj_a|in_proj_b)"
                  + (r"|\.mlp\.down_proj" if keep_down else "") + r")\.weight$")


def block_fp8(w, B=128, MAX=448.0):  # -> e4m3 [out, in], bf16 weight_scale_inv [ceil(out / 128), ceil(in / 128)]
    o, i = w.shape
    p = torch.zeros(-(-o // B) * B, -(-i // B) * B)
    p[:o, :i] = w.float()
    b = p.view(p.shape[0] // B, B, p.shape[1] // B, B)
    s = (b.abs().amax(dim=(1, 3)) / MAX).clamp(min=1e-12).to(torch.bfloat16)
    q = (b / s.float()[:, None, :, None]).clamp(-MAX, MAX).to(torch.float8_e4m3fn)
    return q.view(p.shape)[:o, :i].contiguous(), s


cfg = json.loads((src / "config.json").read_text())
assert cfg["architectures"] == ["Qwen3_5ForCausalLM"] and "quantization_config" not in cfg
out.mkdir(parents=True)
weight_map, keep = {}, ["lm_head"]
for shard in sorted(p.name for p in src.glob("*.safetensors")):
    t = {}
    with safe_open(str(src / shard), "pt") as f:
        for k in f.keys():
            t[k] = f.get_tensor(k)
            if BF16.search(k):
                keep.append(k[: -len(".weight")])
            elif FP8.search(k):
                t[k], t[k + "_scale_inv"] = block_fp8(t[k])
    save_file(t, str(out / shard), metadata={"format": "pt"})
    weight_map.update(dict.fromkeys(t, shard))
cfg["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_per_tensor": False,
                              "act_per_tensor": False, "weight_block_size": [128, 128],
                              "modules_to_not_convert": keep[:1] + sorted(keep[1:])}
(out / "config.json").write_text(json.dumps(cfg, indent=2))
(out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "basal.json"):
    if (src / name).exists():  # not CALIBRATION.json: it was fitted on the bf16 model
        shutil.copyfile(src / name, out / name)
```

Then serve the port in vLLM's environment (`basal-engine[vllm]`, [install](INSTALL.md)) and fit its calibration on
your labelled requests ([CALIBRATION.md](CALIBRATION.md)); `--mode vllm` loads `CALIBRATION.vllm.json` from the
model's folder:

```bash
python block_fp8.py ./my-qwen35-model ./my-qwen35-model-FP8      # --keep-down: every down_proj stays in bf16
basal-serve --model ./my-qwen35-model-FP8 --mode vllm --no-calibration --port 8000
basal-calibrate labelled.jsonl --url http://127.0.0.1:8000 --model ./my-qwen35-model --out CALIBRATION.vllm.json
cp CALIBRATION.vllm.json ./my-qwen35-model-FP8/                 # then restart basal-serve without --no-calibration
```

Measured on a development 4B Qwen3.5 checkpoint, one H100 80 GB, vLLM 0.33.0 (torch 2.14, CUDA 13.0), against the
same checkpoint in bf16 under vLLM, with the CUDA graph engine's bf16 beside it for scale. Every serving fitted its
own calibration with `basal-calibrate` on a calibration set of 7,468 decisions; the shares and errors are those of its
2,209 held-out decisions (1,343 choice, 700 `noul`, 166 `score`), each type at its own threshold, with paired 95%
intervals; the top answers and accuracies cover 35,008 development decisions in 12 sets, the calibration set among
them. Speed: `basal-loadtest
--synthetic 1500` (states of about 1,500 tokens, one question each, 400 requests at each number of clients; p50 over
40 requests one at a time).

| | bf16, `--mode vllm` (reference) | bf16, `--mode fast` | block FP8 | block FP8, `down_proj` in bf16 |
|---|---|---|---|---|
| checkpoint on disk / weights in GPU memory | 7.9 GB / 7.94 GiB | 7.9 GB / - | 4.6 GB / 4.66 GiB | 5.3 GB / 5.34 GiB |
| top answer as the reference | - | 99.74% | 98.63% | 98.70% |
| automated at 1%, pooled (error) | 60.66% (0.60%) | 60.75% (0.67%) | 61.48% (0.81%) | 62.15% (0.66%) |
| automated at 1%, `noul` (error) | 39.86% (0.36%) | 39.57% (0.36%) | 42.00% (1.02%, +0.66 pt [-0.03, +1.72]) | 43.71% (0.98%, +0.62 pt [-0.06, +1.65]) |
| automated at 5%, pooled (error) | 84.43% (4.08%) | 84.74%, +0.32 pt [+0.05, +0.63] (4.06%) | 83.66%, -0.77 pt [-1.40, -0.09] (4.27%) | 84.65%, +0.23 pt [-0.41, +0.86] (4.12%) |
| automated at 5%, choice (error) | 93.22% (3.99%) | 93.15% (3.92%) | 93.52% (4.22%) | 93.67% (4.13%) |
| automated at 5%, `noul` (error) | 80.57% (4.61%) | 81.71%, +1.14 pt [+0.43, +2.00] (4.72%) | 79.00%, -1.57 pt [-3.00, -0.14] (4.70%, +0.09 pt [+0.01, +0.19]) | 79.00%, -1.57 pt [-2.86, -0.43] (4.52%) |
| automated at 5%, `score` | 29.52% | 29.52% | 23.49%, -6.02 pt [-9.64, -2.41] | 35.54%, +6.02 pt [+2.41, +9.64] |
| accuracy, agent-action items (1,501) | 91.54% | 91.47%, -0.07 pt [-0.40, +0.27] | 91.07%, -0.47 pt [-1.13, +0.13] | 90.61%, -0.93 pt [-1.67, -0.27] |
| accuracy, English test set (1,479) | 70.99% | 70.93%, -0.07 pt [-0.47, +0.34] | 70.72%, -0.27 pt [-1.01, +0.54] | 70.45%, -0.54 pt [-1.28, +0.20] |
| accuracy, the calibration set (7,468) | 89.86% | 89.82% | 89.65% | 89.65% |
| decisions/s at 1 / 2 / 4 / 8 clients (FlashInfer's kernel) | 26.3 / 29.4 / 33.2 / 39.8 | not measured | 20.0 / 21.5 / 27.7 / 41.2 | 21.3 / 22.8 / 29.2 / 41.2 |
| p50, one client | 37.6 ms | - | 50.1 ms | 47.5 ms |

The agent-action items are 1,501 choice decisions on the next action (in games, web pages, JSON tool calls and agent
traces), and the English test set 1,479 choice, `noul` and `score` decisions across many domains; no other set's
accuracy interval lay below 0 for either port. `score` has 166 held-out decisions, so its ±6 points are 10 decisions
either way.

Why, and what to check before you serve it:

- **What moves the decisions.** Each value keeps 3 mantissa bits, and the activations are quantised as they arrive,
  in 128-feature tiles of each token, each tile scaled to its own largest value, in every layer: the rounding follows
  each prompt's numbers and adds up over the decoder. The engine's block FP8 for ultra (above) keeps its first and
  last two layers in bf16 and serves a 31B model; this format quantises every layer of a 4B one. On Qwen's base
  Qwen3.5-4B in the same text-only form (1,000 synthetic decisions over 1,500-token states), FP8 moved the option
  probabilities by 0.031 on average (at most 0.258) and gave bf16's top answer on 90.2% (99.6% where bf16's margin was
  at least 0.2); a second start of the bf16 server moved them by 0.0007 (at most 0.057) and changed none.
- **No speed gain at 4B.** With FlashInfer's kernel (the table) the ports are 12-27% slower than bf16 at 1 to 4
  clients and 3.5% faster at 8. With DeepGEMM's kernel, on Qwen's base Qwen3.5-4B (the same load): bf16 27.2 / 30.1 /
  33.7 / 39.5 decisions/s, FP8 22.8 / 24.6 / 30.9 / 41.5, p50 36 -> 44 ms: 8-18% slower at 1 to 4 clients, 5% faster
  at 8.
- **vLLM picks the kernel by the machine.** It chooses the block-FP8 GEMM at start-up and names it in its log
  (`Selected ... for Fp8LinearMethod`). On one H100 node it chose FlashInfer's
  (`FlashInferFp8DeepGEMMDynamicBlockScaledKernel`); on another, in the same environment, it chose it too and stopped
  at start-up with "FlashInfer backend is not available": FlashInfer's kernels were disabled there (no
  `flashinfer-cubin` package, and no nvcc and ninja to build them).
  `VLLM_DISABLED_KERNELS=FlashInferFp8DeepGEMMDynamicBlockScaledKernel` makes it take DeepGEMM's
  (`DeepGemmFp8BlockScaledMMKernel`), which the shares and accuracies above were read with. The two kernels round
  differently, and FlashInfer's was not checked against bf16.
- **DeepGEMM needs nvcc 12.9 or newer.** It compiles its kernels when vLLM starts (about 2,000 shapes on a first
  start), with the toolkit in `CUDA_HOME`; with CUDA 12.8 vLLM stops with "NVCC version must be at least 12.9". Point
  `CUDA_HOME` and `PATH` at a 12.9 or newer toolkit (we used 13.0).
- **No state cache, and no repeatable preset.** basal's state cache (`--state-cache-gb`) belongs to the CUDA graph
  engine and does not run with `--mode vllm`; vLLM's own prefix cache stays on (its `align` mode for Qwen3.5).
  `--vllm-preset deterministic` is refused for Qwen3.5 models (vLLM's batch-invariant kernels do not cover their
  recurrent state), so answers on near-ties can vary from run to run.

## basal-1.5: the ModelOpt checkpoints

`Remek/basal-1.5-4.5B-FP8` / `-NVFP4`, `Remek/basal-1.5-max-FP8` / `-NVFP4` and `Remek/basal-1.5-mini-FP8` were produced with [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) post-training quantisation
(`FP8_DEFAULT_CFG` / `NVFP4_DEFAULT_CFG`), calibrated on basal-1.5 calibration decisions, with the token embeddings and
the output head kept in bf16 (the decision is read from the output head's logits). FP8 runs on Hopper, Ada and Blackwell;
NVFP4 needs Blackwell (B200, B300, RTX 50xx, RTX PRO 6000, DGX Spark). basal-1.5-mini has no NVFP4 checkpoint: NVFP4
costs basal-1.5-mini about 6 accuracy points with almost no speed gain over FP8; use `-FP8`. Run them with vLLM in a separate environment:

```bash
uv pip install "basal-engine[vllm] @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.2.tar.gz"
basal-serve --model Remek/basal-1.5-4.5B-FP8 --mode vllm --port 8000
```

| model | checkpoint | GPU | agreement with the bf16 model | accuracy (change) | speed | size |
|---|---|---|---|---|---|---|
| basal-1.5 (4.5B) | `-FP8` | RTX PRO 6000 Blackwell | 0.983 | 0.931 (+0.001) | 17.2 ms, 143.5 dec/s | 4.9 GB |
| basal-1.5 (4.5B) | `-NVFP4` | RTX PRO 6000 Blackwell | 0.937 | 0.902 (−0.028) | 17.4 ms, 163.4 dec/s | 2.9 GB |
| basal-1.5-max (11B) | `-FP8` | RTX PRO 6000 Blackwell | 0.989 | 0.941 (−0.003) | 24.5 ms, 76.4 dec/s | 11.4 GB |
| basal-1.5-max (11B) | `-NVFP4` | RTX PRO 6000 Blackwell | 0.979 | 0.943 (−0.001) | 22.0 ms, 120.8 dec/s | 6.7 GB |
| basal-1.5-mini (1.5B) | `-FP8` | RTX PRO 6000 Blackwell | 0.979 | 0.903 (−0.013) | 8.8 ms, 337.2 dec/s | 1.7 GB |

Measured on 1,000 development decisions, both option orders, with vLLM 0.30.0 on one RTX PRO 6000 Blackwell (native CUTLASS FP8 / NVFP4 kernels), 2026-10-03; reference: the bf16 weights in fp32 PyTorch on the same GPU (accuracy 0.930 / 0.944 / 0.916 for basal-1.5 / max / mini); latency = one two-order decision at batch 1 (median), decisions/s with 32 option-order passes per call; size = checkpoint size. At batch 1 FP8 and NVFP4 are equally fast on this GPU; NVFP4 gains batched throughput. On max, NVFP4 is as accurate as FP8 (0.943 vs 0.941) at 58% more throughput. `CALIBRATION.json` carries the bf16 model's temperatures and thresholds; the thresholds are not
validated for these checkpoints, so refit them on your own labelled requests before automating decisions with them.

Reproducibility: the checkpoints were quantised with nvidia-modelopt 0.47.0, which requires transformers < 5.15, so the
quantisation environment pins transformers 5.14.1 (the basal engine pins 5.17.0); vLLM 0.30.0 serves the checkpoints
from its own environment.

## Qwen3.5 in FP8 at load time (3.0)

The CUDA graph engine can quantise a Qwen3.5 model's projections as it loads it (`--mode fp8`), in one of two layouts:

- **row** (`--fp8-scaling row`, the default for Qwen3.5): one scale per weight row and one per token, and one cuBLAS
  FP8 GEMM with row-wise scales. It uses fast accumulation, as the FP8 checkpoints do; `--deterministic` or
  `--fp8-accum full` turns it off.
- **block** (`--fp8-scaling block`): basal-omni's block FP8, with 128 x 128 weight blocks and 128-feature activation
  tiles. On an H100 without flashinfer it runs a Triton block GEMM, which is slower than bf16.

Both layouts quantise the attention's q / k / v and o_proj, Gated DeltaNet's input projections (qkv, z) and its
output projection, and the MLP, as Qwen's own FP8 checkpoints do. These stay as loaded:

- Gated DeltaNet's small b and a projections;
- the first and the last two layers (`--fp8-bf16-layers`);
- the embeddings, the norms, the convolution, the recurrent state and the readout.

Plain `--mode fp8` serves a model only at a shape (hidden size, layers) that passed the paired gate below, and only
with its own calibration: `CALIBRATION.fp8.json` in the model folder, or `--calibration`. No shape has passed yet.
Any other shape is refused in one line, before a weight is read.

`--fp8-experimental on` serves such a shape anyway:

- at start-up, one warning line gives the trade-off measured at that shape (the table below), or says that none was
  measured;
- the model's own `CALIBRATION.fp8.json` is still needed;
- `/v1/capabilities`, `/v1/models` and `/metrics` name the mode `fp8 (experimental)`.

At a shape that passed, the flag changes nothing. Qwen's own FP8 checkpoints run with `--mode vllm`.

**The gate.** Each check is paired against bf16 on the same certification decisions. Each mode has its own fitted
calibration and is held to its own per-type thresholds, as basal-serve applies them. Every check takes the change
(FP8 minus bf16) and its 95 % bootstrap interval over the split groups:

- **Answers accepted at the 1 % target:** change at least -1.5 points, interval's lower end at least -3.0 points.
- **Answers accepted at the 5 % target:** change at least -1.0 points, lower end at least -2.0 points.
- **Error of the accepted answers:** change at most +0.3 points at 1 %, interval's upper end at most +0.6 points. At
  5 %, change at most +0.5 points and upper end at most +1.0 points.
- **Scope:** all types together, and every question type with at least 500 certification decisions. A smaller type is
  reported but does not decide.
- **Every development slice's accuracy, the Polish ones included:** change at least -0.5 points, lower end at least
  -1.0 points.

**Measured so far** on a Qwen3.5-4B fine-tune (hidden size 2560, 32 layers), on one H100, against its bf16. The
calibration set is used as the release packages hold it: 7,389 requests in 6,407 groups of questions that share a
state, each question asked as its type. That gives 2,174 certification decisions: 1,337 single choice, 680 yes / no,
and 157 score (reported only). There are 34,929 decisions over twelve development slices.

| | row, 2 bf16 layers | row, 0 | block, 2 | block, 0 |
|---|---|---|---|---|
| speed against bf16 (1, 2, 4 and 8 clients) | 1.02-1.07x | 1.00-1.08x | 0.22-0.24x | not measured |
| top answer as bf16 | 98.99% | 98.90% | 99.06% | 99.05% |
| accepted at 1 %, all types (bf16 60.90%) | -1.33 points (-1.86 to -0.82) | -0.41 (-0.87 to +0.05) | -0.14 (-0.50 to +0.23) | -0.37 (-0.74 to +0.00) |
| single choice (bf16 79.66%) | -1.05 (-1.72 to -0.51) | +0.07 (-0.52 to +0.66) | -0.22 (-0.74 to +0.22) | -0.45 (-0.96 to +0.00) |
| yes / no (bf16 38.09%) | **-2.21** (**-3.42** to -1.16) | -1.47 (-2.50 to -0.58) | +0.00 (-0.73 to +0.73) | -0.29 (-1.18 to +0.44) |
| their error, all types (bf16 0.68%) | -0.22 points (upper +0.01) | -0.07 (+0.01) | -0.23 (+0.00) | -0.22 (+0.00) |
| accepted at 5 %, all types (bf16 85.46%) | -0.14 points (-0.74 to +0.46) | -0.18 (-0.70 to +0.36) | **-1.01** (-1.55 to -0.46) | -0.41 (-0.92 to +0.09) |
| yes / no at 5 % (bf16 81.03%) | -0.44 (-1.63 to +0.87) | +0.29 (-0.89 to +1.61) | **-2.65** (**-4.01** to -1.33) | **-1.76** (-3.00 to -0.58) |
| their error, all types (bf16 4.09%) | +0.28 points (upper +0.64) | +0.22 (+0.54) | -0.17 (+0.17) | +0.07 (+0.34) |
| lowest development slice | -0.27 points (-0.81 to +0.27) | **-0.75** (Polish general knowledge, -1.27 to -0.23) | **-0.53** (actions, **-1.17** to +0.07) | -0.47 (actions, **-1.06** to +0.07) |
| the rule | fails: yes / no at 1 % | fails: the Polish slice | fails: 5 %, yes / no at 5 %, two slices | fails: yes / no at 5 %, two slices |

Bold marks a value beyond the rule. In both block columns the English test slice's lower end is also beyond it
(-1.02). Row FP8 loses most on the yes / no questions at the 1 % target, and block FP8 at the 5 % target. With two bf16
layers, row's Polish slice holds (+0.06 points), but its yes / no questions lose more at 1 % (-2.21 points, against
-1.47 with none).

The same shape with two bf16 layers, on three Qwen3.5-4B merges, each against its own bf16 (the checks beyond the rule):

| merge | row | block |
|---|---|---|
| TIES | all types at 1 % **-2.21** points; yes / no at 1 % **-5.59**; the actions slice **-0.53** (lower end **-1.01**) | yes / no error at 1 % **+0.34** points (upper **+1.08**); the actions slice **-0.87** (**-1.39**) |
| DELLA | error at 1 % upper **+0.63**; single choice at 5 % **-1.12**; two slices' lower ends **-1.12** and **-1.08** | all types at 5 % **-1.01**; single choice at 5 % **-1.20**; yes / no at 5 % lower end **-2.21**; the English test slice **-0.54** (**-1.13**) |
| SLERP (self) | yes / no at 1 % **-2.21** (**-3.46**) | yes / no at 5 % **-1.47** |

All six fail the rule. Their top answers are the same as their bf16's on 98.7-99.0% of the decisions.

A first run asked every question as single choice and split the set by item (7,468 decisions, 2,209 certified). On it,
row FP8 with two bf16 layers kept every check, and the other three configurations failed. The typed run above decides.

On Qwen3.5-9B (hidden size 4096, 32 layers; the base model's text decoder), row scaling with two bf16 layers ran
1.12-1.16x bf16's speed on an H100 at 1-8 clients (median 62 -> 55 ms). Its accuracy on the calibration set and the
Polish development slice was the same as bf16's or better, and the answers that changed were near ties. The full gate
was not run on it.

## basal-1.0: the ModelOpt checkpoints

The `Remek/basal-1.0-4.5B-FP8` / `-NVFP4` and `Remek/basal-1.0-1.5B-FP8` / `-NVFP4` repositories were produced with
[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) post-training quantisation (`NVFP4_DEFAULT_CFG` /
`FP8_DEFAULT_CFG`), with the output head kept in bf16 (the decision is read from its logits). They are standard
ModelOpt Hugging Face exports and load in vLLM (tested):

```bash
uv pip install "basal-engine[vllm] @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.2.tar.gz"   # separate environment: vLLM brings its own torch
basal-serve --model Remek/basal-1.0-4.5B-NVFP4 --mode vllm --port 8000
```

The `vllm` mode asks vLLM for one token restricted to the option letters and reads the log-probabilities computed
*after* that restriction (`logprobs_mode="processed_logprobs"`), which is exactly the letter softmax of the other modes.
vLLM's prefix caching shares the state between the option orders and the questions of a request. The same mode serves
the bf16 basal-1.5 weights (`--model Remek/basal-1.5-4.5B --mode vllm`), and `--mode sglang` the same way. On one
H100, offline (`basal-bench`, 1,000 development decisions, both option orders), vLLM agrees with the engine's fp32 reference on 0.994 of decisions (accuracy 0.928 vs 0.930, 147 decisions/s) and SGLang on 0.995 (accuracy 0.925 vs 0.930, 104.6 decisions/s, 14.1 ms p50 for one question); on Werdykt, SGLang gives the same answer as the basal engine on 98.3% of items (97.0% for states over 8k tokens). Neither ships its own
calibration file for 1.5; both use `CALIBRATION.json`.

SGLang runs in its own environment. Install it with `uv pip install --prerelease=allow "sglang[srt]==0.5.21"` (its kernels need a CUDA 12.9+ toolkit), then
`uv pip install --no-deps "basal-engine @ https://github.com/rkinas/basal/archive/refs/tags/v3.0.2.tar.gz"`, then the
Python client at the engine's version, `uv pip install "basal-sdk==3.0.2"` (basal-engine requires it; `--no-deps`
left it out), and, if missing, `uv pip install starlette uvicorn httpx accelerate safetensors`. This is the setup the
SGLang numbers were measured with; the basal engine's own modes (`fast`, `eager`) and vLLM use the default install.
