# What is new in basal 3.0.7

Released 18 December 2026. Native `--mode edge` serving for two-way Gemma 4 edge GGUFs on CPUs, Apple Silicon, Vulkan, and
CUDA, plus `--table-offload` and 1×128 row-block W8A16 int8 for serving Gemma 4 nano and mini on 6–8 GB NVIDIA GPUs.
Every other model is served as in 3.0.6. The [release notes](RELEASE_NOTES_3_0_7.md) and [edge guide](EDGE.md).

- **Native edge serving (`--mode edge`)** (`basal-engine[edge]` installs `basal-edge`; Linux x86_64 CUDA adds
  `basal-edge-cuda`; `BASAL_EDGE_LIB` overrides the shared library path): runs two-way Gemma 4 GGUFs (`--gguf <file>`,
  required; tokenizer, `config.json`, `basal.json`, and calibration come from `--model`) in process with exact two-way
  global attention up to 4,096 tokens (causal above), one forward per decision with no cross-call KV cache, readout-row
  execution after the last KV-producing layer, and host memory-mapped token, per-layer embedding (PLE), and head
  tables. Flags: `--edge-device auto|cpu|vulkan|cuda|metal` (`auto` picks an available GPU backend built into the
  wheel, else `cpu`), `--edge-threads N` (`0` uses physical cores and on Linux honors cpuset affinity and prefers one
  NUMA node), `--edge-gpu-mb N`, and `--edge-batch-tokens N` (default `8192`). Start-up refuses a missing `--gguf`,
  missing native library, invalid `--edge-device`, looped models (`varloop.json`), `option_isolation`, `prefix_bidir`,
  non-causal models, or a `num_hidden_layers` / `hidden_size` / `vocab_size` mismatch with `config.json`. Loads
  `CALIBRATION.edge.<gguf-stem>.json` (beside `--gguf` or in the model folder, plus `.o2.json` for `--orders 2`), then
  `CALIBRATION.edge.json`, otherwise falls back to `CALIBRATION.json` (bf16 thresholds) with a start-up note;
  `basal-calibrate` fits per-GGUF edge calibration files.
- **CPU prefill selection (`BASAL_EDGE_PREFILL`)**: on Linux Intel AMX servers, `auto` (default) selects `amx-bf16`
  when every transformer matrix (excluding host-mapped token, PLE, and head tables) is F16 or BF16, and selects
  `amx-w8a16` automatically for `Q8_0 + F16` files (`basal-omni-2.0-nano-edge-Q8.gguf` and
  `basal-omni-2.0-mini-edge-Q8.gguf`, offering a lower-memory server option without activation quantization loss). On
  Linux with AMD Zen 4 or Zen 5 and AVX-512 BF16, `auto` selects `avx512-bf16` for F16 / BF16 and `avx512-w8a16` for Q8.
  We measured both on the Zen 5 Ryzen AI Max+ PRO 395. Intel and Windows keep their previous CPU choices.
  On other AVX2 CPUs, `auto` selects **`avx2-w8a16`** for `Q8_0 + F16` files. We recommend
  `basal-omni-2.0-nano-edge-Q8.gguf` (~3 GB RAM, full quality), with `basal-omni-2.0-nano-edge-F16.gguf` (`avx2-f16`,
  packing F16 prefill weights into 16-output tiles with fp32 accumulation, keeping prompts under 32 tokens and readout
  layers on `ggml`, and refusing non-F16 prefill weights at load) as the exact alternative. Keep the `Q6` / `Q5`
  K-quant files (`basal-omni-2.0-nano-edge-Q6.gguf`, `basal-omni-2.0-mini-edge-Q5.gguf`) on GPU and Metal backends
  because ggml's generic CPU kernels quantize activations for K-quant matmuls. All prefill kernels remain explicitly
  selectable on compatible CPUs.
- **Vulkan** requests FP32 accumulation for matrix products and Flash Attention on all devices and keeps FP16 / FP32
  activations by default. On Linux with RADV, the Radeon 8060S (Strix Halo) path uses tuned matrix tiles, reads
  inputs from shared memory and packs compatible prompts after a startup check. In [RunPod tests on an NVIDIA
  H100](../native/edge/BENCHMARKS.md#vulkan-on-nvidia-h100), all six files passed the release accuracy checks
  with the final Linux wheel.
- **CUDA** uploads compressed PLE and token rows and decodes them on the device.
- **GPU memory planning (`--edge-gpu-mb N`)**: on GPU backends, start-up checks transformer weights, the graph arena
  at the largest supported prompt within capacity, and a driver reserve (`896 MiB` on CUDA, `384 MiB` otherwise)
  against the smaller of reported free VRAM and `--edge-gpu-mb` (`0` = uncapped), and refuses to start when the plan
  does not fit.
- **Edge context cap**: `--mode edge` caps the server's context to `min(--edge-batch-tokens, 8192)` tokens (the
  longest prompt the native forward takes: two-way up to 4,096 tokens, causal one-way above). Prompts longer than that
  cap are handled by `--context-overflow` (truncated by default, refused with HTTP 422 under
  `--context-overflow refuse`).
- **Benchmarking (`basal-bench`)**: accepts `edge@<file.gguf>` (or `--modes edge --gguf <file.gguf>`) alongside other
  modes, honoring `BASAL_EDGE_DEVICE` and `BASAL_EDGE_THREADS`.
- **6–8 GB NVIDIA path selection (H100 under a 6 GiB cap, plus RTX 5080 and RTX 3090 preflight)**: with compressed
  PLE / token uploads on matched 400×5 public HTTP traffic (4 / 16 clients, NVIDIA H100 80 GB capped
  to 6 GiB), `nano` is fastest on PyTorch `--mode fast-nocompile --table-offload auto` (`146.7 / 161.0 dec/s`, exact
  BF16, peak `~6.06 GiB`) when the card is free, while edge `basal-omni-2.0-nano-edge-Q8.gguf` (`124.3 / 127.0 dec/s`)
  and `basal-omni-2.0-nano-edge-Q6.gguf` (`128.7 / 131.6 dec/s`, peak `3,019 MiB` at 4,352 tok) use half the memory
  when the card is shared or under 6 GB; `mini` is fastest with most headroom on edge
  `basal-omni-2.0-mini-edge-Q5.gguf` (`62.0 / 62.8 dec/s`, `6.46 GiB` disk with host-resident `Q6_K` PLE, `3.78 GiB`
  GPU blocks, CUDA peak `5,361 MiB`) and `basal-omni-2.0-mini-edge-Q8.gguf` (`62.5 / 63.3 dec/s`,
  `7.30 GiB` disk with `Q6_K` PLE, `4.47 GiB` GPU blocks, CUDA peak `6,063 MiB`), nearly 2× faster
  than PyTorch `--mode int8 --table-offload auto` W8A16 (`32.3 / 32.3 dec/s`, `5,831 MiB`). On consumer NVIDIA cards
  (tested on RunPod, preflight CUDA builds, 16/16 HTTP trials, 0 errors): RTX 5080 (`nano-edge-Q8` `96.4 / 98.0 dec/s`,
  `nano-edge-Q6` `99.0 / 100.7 dec/s`, `mini-edge-Q5` `35.5 / 35.8 dec/s`, `mini-edge-Q8` `34.5 / 34.7 dec/s`) and
  RTX 3090 (`nano-edge-Q8` `56.4 / 56.3 dec/s`, `nano-edge-Q6` `57.6 / 57.4 dec/s`, `mini-edge-Q5` `22.9 / 22.9 dec/s`,
  `mini-edge-Q8` `22.4 / 22.6 dec/s`); the all-arch CUDA CI wheel also passed `11/11` engine tests on RTX 3090 with
  `176/176` rows bit-for-bit identical vs preflight. A physical 6 GB or 8 GB card run is still pending.
- **Host-resident tables in PyTorch (`--table-offload off|on|auto`)**: keeps Gemma 4's PLE table, token embeddings,
  and tied output head in pinned host memory (`HostRows`, `HostCodeHead`), copying only each prompt's token rows and
  requested option-code rows to the GPU, and drops unused vision/audio towers in text-only eager mode. `auto` enables
  offloading on CUDA GPUs with `<= 10 GiB` effective VRAM (`set_per_process_memory_fraction` respected) and caps
  small-GPU CUDA graph grids and scratch budgets (`MAX_BATCH_TOKENS=4096`, `SCORES=1<<24`). `--table-offload on` is
  refused on non-Gemma-4 models or modes outside `eager`, `fast`, `fast-nocompile`, `fp8`, and `int8`.
- **Weight-only 1×128 row-block int8 for `mini` (`--mode int8 --table-offload auto|on`)**: on Gemma 4 E4B (`2560`
  hidden, `42` layers) with `table_offload` enabled, `--mode int8` automatically selects `Int8W8A16Linear` (1×128
  row-block int8 weights with native BF16 activations via Triton `basal::int8_w8a16_gemm` on `sm_80+`, fp16 block
  dequant fallback on Turing `sm_75`). `basal-omni-1.0-ultra` keeps its calibrated 128×128 W8A8 `--mode int8` path
  unchanged. Resolved `quant` in the inference signature and calibration engine tag is `int8_w8a16` (distinct from
  128×128 W8A8 `int8`, so files fitted on one int8 path are refused on the other); `--mode int8 --table-offload` on
  `mini` looks for `CALIBRATION.int8_w8a16.json` (or `--calibration <file>`) and refuses start-up without it unless
  `--no-calibration` is passed.

# What is new in basal 3.0.6

Released 14 December 2026. Two compact basal-cortex 1.0 models, and the engine changes they need. Every other model, among
them `basal-cortex-1.0-ultra-compact`, is served as in 3.0.5. The [release notes](RELEASE_NOTES_3_0_6.md).

- **Packed 4-bit experts** (`u1a16_gauge_meta.json` `"expert_format": "had16_int4_g32_v1"`,
  **`basal-cortex-1.0-expert-compact`**, 26B-A4B MoE): every layer's 128 experts stay in two 4-bit stacks (one FP16
  scale per 32 weights, one Hadamard rotation), run by a grouped GPU kernel that picks each token's experts on the GPU,
  skips empty experts and padding (`"skip_pad": true` sets `VARLOOP_SKIP_PAD`'s default) and bounds the expert
  activations to 4,096 rows at a time; no BF16 copy of the experts is made. The router stays in BF16, and the inference
  signature records `expert_format`. An unknown `expert_format`, one on a model without MoE layers, or a missing or
  malformed packed tensor is refused at start-up; basal 3.0.5 refuses such a checkpoint too.
- **Long-input memory** (`"quantizer": "had16_mse_int4_g32_v1"`, **`basal-cortex-1.0-max-compact`** and Expert
  Compact): past 4,096 positions the query rotation runs in blocks of 1,024 positions and a dense layer's feed-forward
  in blocks of 2,048 rows, a one-query readout groups the query heads instead of repeating keys and values, the
  working set keeps only the readout rows of the queries it scores, and buffers no longer read are released earlier.
  The answers are those of the layers run at once.
- **Fix: a compact model on a second GPU** (`BASAL_DEVICE=cuda:1`, `basal-cortex-1.0-ultra-compact` since 3.0.5 and
  the new compact models): the packed kernels launched on the calling thread's current device, which in a server
  thread is cuda:0, and failed ("cannot be accessed from Triton"). They now launch on the model's GPU. On the current
  device nothing changes.

# What is new in basal 3.0.5

Released 12 December 2026. Serving for the basal-cortex 1.0 looped models, chat beside the decisions on one port
(experimental), and fixes for Apple Silicon, the state cache with `--llama-graph on` and the router. Every other model,
and every looped checkpoint without the new files listed below, is served as in 3.0.3, apart from the fixes below:
some of them change answers that were wrong, and [answers that change](#answers-that-change) names each one's engine
and condition. The [release notes](RELEASE_NOTES_3_0_5.md). 3.0.4 was an internal build and was not published: 3.0.5
follows 3.0.3.

- **Looped models: basal-cortex 1.0** (VarLoop; the CUDA graph engine, `--mode fast` and `--mode fp8`). The 7-model
  text-only `basal-cortex 1.0` lineup — 16-bit (**`basal-cortex-1.0-max`** 12B, **`basal-cortex-1.0-expert`** 26B-A4B
  MoE, **`basal-cortex-1.0-ultra`** 31B) and mixed-precision Edge editions (**`basal-cortex-1.0-edge`** `13.27 GiB`
  ready / `46.96 GiB` `c=16`, **`basal-cortex-1.0-expert-edge`** `24.4 dec/s`, `35.13 / 72.33 GiB`, `73.76%` 21-Set,
  **`basal-cortex-1.0-ultra-edge`** `88.13%` / `77.19%` 21-Set, `31.17 / 80.50 GiB`, and the pre-packed 4.5-bit
  **`basal-cortex-1.0-ultra-compact`** 31B, `87.02%` / `76.39%` 21-Set, `20.56 / 30.77 GiB`; unused multimodal parts of the base
  model are omitted from the checkpoint files, with zero change to answer probabilities) — runs its middle layers up to
  twice per read and decides per question whether the second pass is needed, automatically with zero env vars:
  - `varloop.json` `default_exit_tau` + `core_gate_head.safetensors`: a question the first pass already answers with
    confidence at or above `default_exit_tau` (`0.80` on 12B `max`/`edge`, `0.88` on 26B `expert`/`expert-edge` and
    31B `ultra`/`ultra-edge`) skips the second pass;
  - `pass2_lora.safetensors` and a `pass_embed` tensor in `varloop_gates.safetensors`: learned changes to the later
    passes (the first pass is unchanged);
  - optional V6/V7 controller checkpoints (`v6_controller.safetensors` or `v7_controller.safetensors`) additionally
    activate learned pass controllers, a 0.88 fallback exit threshold when `default_exit_tau` is not set, a dense
    pass-2 working set (on prompts over 512 tokens, re-reading the last 256 tokens and the 256 most salient state
    tokens while reusing pass-1 KV for the rest), a contrast step after the last pass (strength 0.10), and a 0.95
    pass-1 confidence guard;
  - pre-packed Edge metadata (`u1a16_gauge_meta.json`): automatically loads the checkpoint's pre-packed mixed-precision
    Edge layers and, when `"fp8_experts": true` is present (`basal-cortex-1.0-expert-edge`), automatically enables FP8
    routed experts under `--mode fp8` (`VARLOOP_FP8_EXPERTS=0` forces BF16 experts);
  - physical compact checkpoints (`u1a16_gauge_meta.json` `"physical_compact": true`, `basal-cortex-1.0-ultra-compact`):
    the 4.5-bit weights load straight into packed modules, without a 16-bit copy in GPU memory, and run fused W4A16
    kernels, merged projections and a code head that reads only the option codes, in a graph module of their own, so
    the other models' answers do not change. The metadata sets the pass-2 working set, a 0.95 pass-1 confidence guard
    and a 0.10 contrast step, and on a GPU of 28 GiB or less a smaller token budget. `--mode fast` and `--mode fp8`
    serve them on a CUDA GPU; every other engine refuses them before loading, and so does `--adapter`.

  Four runtime operating options work across `--mode fast` (16-bit) and `--mode fp8` (Edge): **Adaptive Loop**
  (default, zero extra flags), **Base Mode (`T=1`)** (`--varloop-passes 1`), **Full 2-Pass Loop**
  (`--varloop-passes 2 --varloop-exit-tau off`), and optional **Contrastive Loop Decoding (`LoopCD`)**
  (`VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1` with `--varloop-contrast-omega 0.10`, a small `< 0.1–0.2 pt`
  switch: `78.78%` Enterprise / `84.25%` Core / `71.70%` 21-Set on `12B max`, `81.65% / 85.17% / 73.80%` on
  `26B expert`, `87.96% / 91.37% / 77.28%` on `31B ultra`). Smaller GPUs can bound KV/state pools via `--max-len` and
  `--state-cache-gb`.

  `--varloop-auto off` turns off the automatic settings (the checkpoint's default early exit, Edge packed layers and
  metadata-driven FP8 experts, plus on V6/V7 checkpoints the shorter second pass, the contrast step, the 0.95 pass-1
  guard and the faster paths); the learned weights the checkpoint ships (the V6/V7 controller, `pass2_lora`,
  `pass_embed`) still apply.
  `--varloop-exit-tau off` turns off only the early exit; explicit flags and `VARLOOP_*` variables still take
  precedence. A checkpoint with a V6/V7 controller needs an NVIDIA GPU: the eager engine, Apple Silicon and the Llama
  engine refuse it at start-up. A V6/V7 checkpoint reads a question through the same path alone, beside other questions
  on its state and after a state-cache hit. For one that does not read two-way, that means one full read per question,
  with `--prefix-cache` and the state cache off; the server says so at start-up.
  The basal-cortex 1.0 models read two-way and batch the questions on a state as before.
  In the CUDA graph engine basal-cortex 1.0 runs its looped layers without CUDA graphs: the early exit picks the
  questions of the second pass from the first pass's answers, on the CPU.
  On dense V6/V7 checkpoints, the tokens the second pass reads again do not depend on the batch: a question selects the
  ones it selects alone.
  The first pass's rounding still depends on the batch's shape, so under concurrent load a question near the early-exit
  threshold can take one pass in one batch and two in another, and its answer can move further with the batch than
  with a model that has no early exit. `--deterministic` makes every answer independent of the other requests and
  repeatable (the questions of one request still share forwards, so they can move each other by rounding), at 39–48%
  lower throughput with 8 concurrent clients on an RTX PRO 6000.
- **4.5-bit packed layers** (W4A16, when a checkpoint ships `u1a16_gauge_meta.json`): the layers
  it names are stored at 4.5 bits per weight and run in a Triton kernel on NVIDIA GPUs.
  Without Triton those layers run in PyTorch in fp32: slower, the same maths, not bitwise the same.
  - The packed layers come from the model's own cache file when its fingerprint matches the weights being served.
    Otherwise (with `--adapter`, for example) they are packed at start-up, in about 12 s on an RTX PRO 6000, into
    `$XDG_CACHE_HOME/basal/u1_a16` (else `~/.cache/basal/u1_a16`): about 2 GB per variant of a 12B model, which
    nothing deletes. The model folder is never written to, so its calibration stays bound to it.
  - The fingerprint also covers the order of the weights, so a cache made for other weights is not taken for these.
    A cache file whose fingerprint does not match, in the cache folder or in the model's repository, is not reused:
    the first start packs those layers again, once, and writes a new file.
  - A cache folder that can't be written, or a cache file that can't be read, gives a warning, and the model is
    served all the same. `VARLOOP_U1_A16_LAYERS=off` serves those layers unpacked.
- **Looped checkpoints from 3.0.3 answer as in 3.0.3, apart from fixes.** A checkpoint without `pass2_lora.safetensors`,
  a `pass_embed` tensor, a V6/V7 controller or `u1a16_gauge_meta.json` gives the same answers as in 3.0.3, bit for bit,
  on the CPU and on NVIDIA GPUs, in `--mode fast` and `--mode fp8`. The faster paths written for basal-cortex (the
  Triton RMSNorm and attention kernels, skipping padding rows) are on only for checkpoints with a V6/V7 controller, and
  FP8 MoE experts are on automatically for V6/V7 checkpoints or Edge MoE checkpoints declaring `"fp8_experts": true` in
  `u1a16_gauge_meta.json` under `--mode fp8`. `VARLOOP_FP8_EXPERTS=1`, `VARLOOP_FAST_KERNELS=1` and `VARLOOP_SKIP_PAD=1`
  turn them on for another checkpoint, where they change its answers slightly (`VARLOOP_FP8_EXPERTS=0` forces BF16
  experts).
  - **The fix with the default settings:** a looped Gemma 4 model without a V6/V7 controller, with prefix sharing or
    the state cache, read a root prefilled in chunks, a root longer than the largest CUDA graph, or a continued cached
    state with its base model, without the loop, or the request failed. 3.0.3 did the same. Those requests now run the
    loop and answer as each prompt does alone.
  - The other fixes that change a looped model's answers need a setting that is not the default, or touch answers
    that were wrong (NaN, a sliding window FlashAttention-2 cannot run). Each is named under
    [answers that change](#answers-that-change).
- **`--varloop-contrast-omega`** (looped models, off by default): moves the last pass's hidden state away from the
  first pass's before the readout, by the strength given (a finite number of 0 or more). A question's answer does not
  depend on the other questions in its batch.
- **The inference signature names the VarLoop settings in effect** (decision rules, `GET /v1/models`): the passes, the
  exit threshold, `--varloop-contrast-omega`, the automatic settings and the W4A16 layers, as the server resolved
  them. Rules and rows files written by 3.0.3, which lack the new fields, still load and read them as null.
  `VARLOOP_*` variables are read once at start-up, and a malformed value stops the server with its name.
- **Chat beside the decisions** (`--chat sidecar`, experimental, opt-in): one basal-serve, one port, for chat and
  typed decisions. `POST /v1/chat/completions` (tool calls, reasoning, streaming) is answered by vLLM's OpenAI server
  on the chat model you name (`--chat-model`, or `basal.json` `"chat_model"`; there is no default), which
  basal-serve starts in its own process and stops with it; `--chat-url` uses one already running. The decisions are
  served as without it; with the CUDA graph engine it needs `--graph-memory-gb`. The GPU holds both models' weights
  (`--chat-gpu-memory` is the chat server's share). `--chat-max-requests` bounds the chat requests on their own, and
  `GET /health` and `GET /v1/models` report `"chat"`.
  - The chat server listens on 127.0.0.1 only. basal-serve's `--api-keys` guards the chat route, and requests to the
    chat server skip `HTTP_PROXY` and `ALL_PROXY`.
  - `--chat-vllm-args` passes options to vLLM's server, such as the chat model's tool-call and reasoning parsers
    ([SERVING](SERVING.md#chat-beside-the-decisions-305-experimental)). It refuses the options basal-serve sets itself:
    `--host`, `--port`, `--uds` and `--api-key`, and the ones with a `--chat-*` flag.
- **basal-omni mini answers on the Mac's GPU as on the CPU** (`--mode eager` and `--mode mps` on Apple Silicon, torch
  before 2.14.1). PyTorch MPS in torch 2.13.0 reads no row of an embedding table that starts at element 2**31 or
  beyond: it returns zeros for it, with no error. Gemma 4 E4B's per-layer embedding table (262,144 x 10,752) has such
  rows from token id 199,729 on, and they include ":", "," and the digits, so almost every prompt read some of them
  as zeros: on the bundled questions basal-omni-2.0-mini-preview in `--mode eager` or `--mode mps` on MPS was off by up
  to 0.16 in probability from the CPU (bf16 and fp32 alike), and 1 of 48 top answers differed.
  - **Now:** on MPS with torch before 2.14.1 that table stays in host memory, as with `--ple-offload on`, and only the
    rows of each forward's tokens go to the GPU: the answers are the CPU's (fp32: within 1.4e-5; 48 of 48 top
    answers), at no cost in speed we could measure (bf16, 24 bundled questions: 1.4 s either way, single timings,
    M5 Max). Gemma 4 E2B (262,144 x 8,960, from id 239,675 on) gets the same. Any other embedding table with such
    rows is refused at start-up (none of the basal models has one), as is `basal-finetune --device mps` of E2B / E4B,
    which writes its merged checkpoint from the model.
  - torch 2.14.1 and 2.15.0 read every row, and there, on the CPU, on CUDA and for every other model, nothing changes.
    `--mode mlx` reads them whole (MLX 0.32.4). Contributed by Greg Brzezinka (@agentGreg),
    [#153](https://github.com/rkinas/basal/pull/153).
- **One default model: basal-3.0-mini.** basal-serve without `--model`, and the Docker image, now load
  Remek/basal-3.0-mini (they loaded basal-1.5-4.5B and basal-2.0-4.5B). On an NVIDIA GPU it runs with `--mode fast
  --llama-graph on --template-prefix off`, as README's command and the image's default command give it: it reads
  two-way, and without `--llama-graph on` basal-serve refuses it at start-up. basal-bench (also `--identity` and
  `--order-check`) and basal-viz no longer have a default model and need `--model`, as basal-agree does: the engines
  they run by default refuse a two-way Llama model. To keep the image's old model, give
  `--model Remek/basal-2.0-4.5B --mode fast --template-prefix off` after the image name.
- **A looped model is no longer served without its loop.** A VarLoop checkpoint's `config.json` and weights are its
  base model's, and only the eager and CUDA graph engines checked for one: `--mode mlx`, the default on a Mac with
  mlx installed, served a looped model as its base model without a word, as did `--mode mps` a looped Llama model.
  Every engine without a looped forward (MLX, MPS, vLLM, SGLang, GGUF, Ollama, llama.cpp, Strix Halo, TPU) and
  `--mode fast-exit` now refuse a looped model at start-up, before any weights are downloaded. Without `--mode`, a
  looped model gets `--mode eager` where the default engine has no looped forward: it serves a looped model without
  a V6/V7 controller and refuses the basal-cortex 1.0 models, which need an NVIDIA GPU. basal-bench, basal-agree and
  library code that build those engines directly refuse a looped model too, before importing or connecting, and so do
  the offline tools: basal-finetune, basal-interpolate, basal-export-gguf (also `--gguf`), basal-fold-temperature,
  basal-viz, `basal-bench --identity` and an `evidence_head.pt`, from the model's metadata before the weights
  download where the tool downloads.
- **`--mode nvfp4` is refused at start-up below Blackwell.** NVFP4's block-scaled FP4 matrix multiplies need compute
  capability 10.0 or newer (B200, B300, RTX PRO 6000, RTX 50xx, DGX Spark). `--mode fp8` had this check; `--mode
  nvfp4` had none, so on an H100 or an Ada GPU it loaded the weights and failed at warm-up.
- **`--mlx-forward metal` with a state cache says it is equal to rounding.** A cached continuation on the Metal forward
  runs other kernels than the uncached request, so its answers can differ from the uncached ones by rounding (up to
  0.0009 in probability on a two-layer bf16 test model, 0.029 on basal-2.0-mini-MLX-8bit), not bit for bit as with
  `--mlx-forward basal`.
  basal-serve now says so at start-up, and the test of this path runs the Metal forward.
- **Looped models without MoE layers skip two host synchronisations per call** (`basal-cortex-1.0-max` and
  `basal-cortex-1.0-ultra`): the row indices they computed are read by MoE layers only.
- **`--llama-graph on` with `--state-cache-gb` no longer fails on cached or long states** (Llama models read one way,
  the CUDA graph engine). A cached state continued, and a shared prompt whose state is longer than one forward can take
  (the server prints the limit at start-up: "states beyond N tokens are prefilled in chunks"), are prefilled in parts.
  Every part after the first raised an error, an HTTP 500, and with a small `--graph-memory-gb` the server did not
  start. Those parts now run as on the Gemma 4 graph engine and decide as one forward does (on an RTX PRO 6000: the
  same 15 decisions, probabilities within 5e-4). The basal-3.0 models read two-way, which takes no state cache, and
  were not affected. Found and fixed by Miłosz Kucharski (@Butterski), in
  [#167](https://github.com/rkinas/basal/pull/167).
- **`--mode eager` on Apple Silicon gives back the memory a long request freed.** The MPS allocator kept every block
  a request freed: with basal-omni-2.0-max each 10k-token request added about 3 GB, until MPS ran out of memory and
  every later request got HTTP 503 (reported on an M5 Ultra, torch 2.14.1). After a call that leaves more than
  2 GiB of freed blocks, the server now runs gc and hands them back (`torch.mps.empty_cache()`), after the forward,
  so the answers do not change. basal-omni-2.0-nano on an M4 Pro, 10k-token requests: 7.8 GB instead of 12 GB,
  the same answers and speed; short requests stay under the bound and release nothing. Reported by @suchysuchar,
  [#162](https://github.com/rkinas/basal/issues/162).
- **The Claude Code plugin's marketplace entry gives the plugin's version** (it said 2.5.0). Reported by
  @suchysuchar, [#164](https://github.com/rkinas/basal/issues/164).
- **Correct cascade fallback provenance** (`basal-router`): fallback after one escalation names the model that produced
  the replaced basal answer, or null if no model was reported, without changing ordinary cascade response fields.
  Contributed by Paweł Kiszczak (@pawelkiszczak), [#152](https://github.com/rkinas/basal/pull/152).
- **Removed `"facts": "auto"`:** the experimental Polish `"facts": "auto"` request option was removed in 3.0.5 so
  applications compute derived arithmetic and calendar values directly before passing `state` (keeping the inference
  server leaner). Legacy decision-rule files fitted with `"facts": "off"` normalize cleanly; legacy files fitted with
  `"facts": "auto"` are rejected at start-up.
- **Removed experimental task types (`classify`, `verify`, `compress`, `extract`):** the experimental server-side task
  types (`basal/tasks.py`) and their SDK helpers were removed in 3.0.5 to keep the inference engine simpler and
  cleaner. Requests with those types return HTTP `422`, legacy `task_thresholds` and `task_gates` in shipped
  calibration files continue to load cleanly (and are ignored), and applications should compose core primitives
  (`choice`, `noul`, `score`, `act`, `multi`, `tool`, `rank`) directly.

## Fixes from the pre-release review

A review of 3.0.5 before its release found and fixed the following. A line whose fix changes answers says on which
engine and when; most of them are under [answers that change](#answers-that-change).

### Changes that need action

- basal-serve listens on 127.0.0.1 by default (it listened on every interface); pass `--host 0.0.0.0`, with
  `--api-keys`, to serve other machines. A local reverse proxy that passes its public Host needs `--allowed-hosts`.
  The Docker image is unchanged.

### Answers that change

Each line names the engine and the condition: most of these answers were wrong, and some move only by rounding.

- `--mlx-forward metal` (Apple Silicon, Llama / Bielik models): requests packed into one engine call of 1,025 to 2,048
  tokens with two or more groups got wrong answers at random, from a data race in the Metal attention kernel there
  since the Metal forward shipped in 3.0.3. They now get the right ones; answers that were right keep their bits.
- `--mode mlx` with the mlx-lm or basal forward (`--mlx-forward mlx-lm`, the default, or `basal`), basal-1.x and 2.x
  models in bf16, 8 or 4 bits: a request whose prompts all end at most 8 tokens after the part they share, where that
  length times the query heads per KV head is over 32 (basal-1.5 and 2.0 mini: 6 to 8 tokens; the 4.5B models: 5 to 8;
  never the 11B models, Gemma 4, Qwen3.5 or float32 weights). MLX read such rows with unfused bf16 attention, so an
  answer depended on the rows batched with it (up to 0.045 in probability on a test model). They are now read with MLX's
  full attention kernel (largest change on the test models: 0.030). No request basal-serve builds reaches this case:
  with every shipped model's chat template, prompts that differ do so at least 14 tokens before their end. Only library
  callers that pass their own token ids can see the change.
- `--mlx-forward metal`, the same models (the 3.0 two-way models never take this path): 9 to 16 such rows in a request
  of more than 1,024 tokens, or over a cached state, are now read with basal's zero-copy kernel. MLX's unfused bf16
  attention read them before, and answered the same rows up to 0.05 apart in different batches (largest change on the
  test models: 0.067 in bf16, under 6e-6 in float32; the 11B models are unchanged). No basal-serve request reaches this
  case either.
- `--mlx-forward metal` on M3 and later Macs, basal-1.x and 2.x models in bf16 or MLX-quantised weights: when one engine
  call packs two or more requests into 1,025 to 2,048 tokens, the attention now multiplies float probabilities by V.
  Those answers move in the last bits and now equal what M1 and M2 Macs compute (largest change on the test models:
  0.011). Single requests, float32 models and M1 / M2 Macs are unchanged; such calls take 1–2% longer.
- `--mlx-forward metal` with the state cache (`--state-cache-gb`, `--prefix-cache on`): a cached state is reused
  whatever request cached it, so cached requests run faster (basal-2.0-mini-MLX-8bit on an M4 Pro: 9 instead of 15
  misses in 18 cached requests; 116 instead of 178 ms for a request over a state another request cached, 146 instead
  of 223 ms over a state that grows from a cached one). An answer over a state that grows from a cached one can move by
  up to 0.006 depending on request order (no top answer changed in that test); a state reused as it is answers the
  same whichever request cached it. Turn the state cache off, or use `--mlx-forward basal`, for answers that do not
  depend on request order.
- `--llama-graph on` on CUDA: prompts of one group that begin with different tokens could attend to each other. Such
  a group now reads as the CPU does. The models' templates begin every prompt with the same tokens, so their groups
  have one root and are unchanged.
- Looped Gemma 4 models without a V6/V7 controller, with prefix sharing or the state cache (CUDA graph engine):
  chunked roots, roots longer than the largest graph and continued cached states now run the loop (above).
- basal-cortex 1.0 with `--varloop-passes 3` or `4`, prompts over 512 tokens (CUDA graph engine): in a batch with
  padding, a question now selects in passes 3 and later the tokens it selects alone, so its answer no longer depends
  on how long the other questions are. At the default 2 passes nothing changes.
- Looped Gemma 4 sliding layers on the CUDA graph engine where FlashAttention-2 cannot run (bf16 or fp16 with a
  sliding head size over 256, or no FlashAttention-2 op): they keep their 1024-token window; those answers were wrong.
  The shipped models (head size 256) take FlashAttention-2 as before.
- `--varloop-exit-tau` on a looped model without a V6/V7 controller: every question decides its own early exit. On
  Gemma 4, questions of one request answer as each does alone (prefix sharing and the caches turn off, with a start-up
  notice); on Llama, `--prefix-cache` and the state cache turn off.
- Early exit: a NaN gate or first-pass probability now runs every pass, and a probability exactly at the threshold
  exits in the eager engine as in the graph engine.
- `--mode eager` with a looped model: a request of several whole rows beyond the eager memory bounds runs in several
  batches, so large two-way requests no longer run out of memory; such requests can move by rounding.
- A pass-2 LoRA with only a gate or only an up projection now applies in `--mode fast` and `--mode fp8` (it was
  skipped). The shipped LoRAs, which have both, are unchanged.
- Looped Gemma 4 with `--merge off` and fp8, int8 or W4A16 layers (CUDA graph engine): the gate and up projections are
  quantised too, so the answers agree with `--merge auto` up to rounding.
- Looped models with row FP8 layers and `--fp8-accum full` or `--deterministic` (CUDA graph engine): their FP8 GEMMs
  accumulate fully, so the answers move by rounding. The default `--fp8-accum fast` is unchanged.
- Looped models with W4A16 layers (CUDA graph engine): a packed layer gives a row the same
  numbers in a forward of 8 rows or fewer as in a larger one, so answers from short pass-2 forwards can move slightly.
- `--adapter` on a looped model (basal-cortex 1.0): the model's core gate head, fitted on the base model, is not read,
  so the early exit after the first pass is off and the answers are those of `--varloop-exit-tau off`. A start-up line
  says so.
- A V6/V7 controller layer that updates only the MLP's gate projection, or only its up projection, now has that update
  applied, with `--merge` on and off (it was dropped). Layers that update both, or neither, answer as before.
- `--mode eager` with a looped model whose `basal.json` `"bidir_layers"` leaves out the first full-attention layer: the
  listed layers are read both ways, as `--mode fast` reads them (they were read one way).
- `--varloop-contrast-omega`: prompts longer than the working set answer the same with and without the early exit, and
  without a core gate the step is no longer scaled by the gate's probability. `VARLOOP_RICCATI_RHO` damps each token by
  its own scale, and runs in captured CUDA graphs.
- `VARLOOP_U1_A16_EMBED=1`: a tied output head reads its code rows from the packed embedding, and the dense copy is
  freed, so the option saves the memory it was meant to. The code probabilities change for this opt-in setting only.
- `--mode mlx`: a group of long suffixes (more than 8,192 padded tokens in one batch of up to 16) runs in several
  forwards and needs less memory; its answers can move by rounding.
- `--mode tpu`, Llama models in bf16: every RMSNorm rounds to bf16 as transformers does, so bf16 answers move by
  rounding; fp32 is unchanged.
- vLLM, SGLang, Ollama, llama.cpp and GGUF: a reply with none of the option codes, or with a NaN or +inf value, is an
  error (the batch fails with the engine's name) instead of a uniform or NaN answer.
- `--mode nvfp4`: an infinite or NaN activation gives NaN, as bf16 does, instead of a finite answer.
- `--state-cache-bits 8`: keys or values beyond ±65504 are cached saturated instead of making the cached state NaN.
- Qwen3.5 on the graph engine with `--state-cache-gb`: when a longer, partly different state is also cached, a request
  continues the cached state it begins with; its answers are a continued state's, which can differ from a full run in
  the last bits.
- `--lanes N` (experimental): every lane prefills long states the same way.
- FP8 checkpoints whose q/k/v or gate/up projections differ in having a bias keep every bias (none of the shipped
  models is known to have them).
- basal-omni with `--media on`: audio at a sample rate whose ratio to 16 kHz needs a denominator over 16,384 is
  resampled within 0.003% of the exact rate, so its answers can move slightly. Standard rates such as 8, 16, 44.1 and
  48 kHz are unchanged bit for bit.
- Calibration files whose keys are not written as basal-calibrate writes them (such as `"0.10"`): their thresholds
  apply; before, every such decision was deferred. basal-calibrate's files and the shipped ones are unchanged.
- `"errors": "per_question"` with media, or with a state cut to the context: only the evidence and rank questions
  fail. The other questions, which failed with the request, get the answers they get alone.
- basal-router cascade: a level that answers one question with an error keeps the previous level's answer for it.
- basal-router: `ask_if` is decided from the parsed questions, so a request whose keys use JSON escapes is gated like
  the same request written plainly.
- The TypeScript client's preset(), guard() and route(), and the Python SDK's with a dict or list state: Polish state
  without diacritics gets the Polish questions and template (the Python SDK failed on such a state).
- Option keys `null`, `true` and `false` in a list of options are shown to the model as JSON, as the answer writes them,
  not as `None`, `True` and `False`; those requests' probabilities can move.
- `--calibration FILE` (or an adapter's file) fitted on another engine family than the one served: only its temperatures
  apply, the answers are `unvalidated` and `max_error` automation is off; `--strict-calibration` refuses the file.
- Models whose longrope RoPE switches factors below `max_position_embeddings` (such as Phi-3.5-mini), in `--mode eager`:
  each prompt is read as one forward of its own, also in a batch and past 2,048 tokens (slower: one prompt per call);
  those answers were wrong. Dynamic NTK models on the graph, exit, MPS and Qwen3.5 engines keep their starting
  frequencies, so a prompt packed beside a longer row reads as it does alone.
- `--orders auto` with `--reread-image`: an image question that is still uncertain is reread in both option orders (only
  the first was). `--reread`: a question whose second prompt (the state twice) is over the context keeps its first
  answer, instead of sending the engine a prompt over its context.
- `--media on` with a Gemma 3 model: the prompt starts with one BOS, as text prompts do (it had two). Gemma 4 is
  unchanged.
- basal-omni with `--media on`: a 16-bit grey PNG or TIFF reaches the model as its picture (the high byte of each
  pixel), not as a white frame, and one wider than 4096 px is accepted. A 32-bit integer or float TIFF within 0..255
  decodes as before; a float one within 0..1 is scaled by 255 (it was black), and any other is stretched from its own
  range to 0..255 (it was white or clipped). 8-bit images are unchanged.
- `"evidence": true`: a state token of no width (a special token broken by a zero-width space, or a token without
  offsets) no longer gives an empty or inverted span; the next valid span takes its place.
- `--merge on` with an FP8 checkpoint whose merged projections have different input scales: those layers stay unmerged
  (they shared the largest scale, which quantised the other projections' inputs at a coarser step). `--merge auto` never
  merges FP8 checkpoints, and equal scales merge as before.
- `--llama-graph on` with FP8 weights: the static FP8 RMSNorm and SwiGLU kernels, and the block FP8 SwiGLU kernel, keep
  a NaN activation NaN, as their torch fallbacks do, instead of giving a finite answer.
- basal-export-gguf `--systemone`: LM Studio options without a description (`{"value": "approve"}`, `{"label": "low"}`)
  get basal's prompt, as a System One request with no description does, so the GGUF's template text changes; the prompts
  of every other request shape are unchanged.
- basal-navigate trees rebuilt with `--split-long`: a section's text is cut at 300 characters, ending with "…", as a
  page's is. A heading that ends in `#` keeps it ("Intro to C#"; closing `#`s still need a space before them), so
  rebuilt trees can show other section titles.
- New `basal-calibrate` runs on data whose decisions share groups: certificates now assume that the errors within a
  group are fully correlated (each level's design effect is the Kish design effect of the decisions accepted at that
  level — the sum of squared accepted group sizes over the accepted count — whatever the errors), so one more error never
  certifies more, and the estimated ICC is reported only. Such runs certify the same levels or fewer, so answers abstain
  more under such a file. Decisions whose errors are independent within a group certify less than before (a 1% target on
  1,000 documents × 10 fields with independent 0.3% errors: 68.5% of runs certified before, none now): give each
  question its own `group`. Leaving the field out does not help, as the questions of a line then share its `id` or line
  number. The shipped calibration files are unchanged.

### Refused at start-up

Each refusal names what to use instead.

- `--mode nvfp4` with a looped model, before the weights download (`--mode fp8` or `--mode fast`); it served bf16
  weights reported as nvfp4.
- `--long-lane on` with a looped model. With the default `--long-lane auto` it runs without a long lane, and the ready
  line says why.
- `--quant-load cpu` with a looped Gemma 4 model, and with `--llama-graph on --mode nvfp4` (`--quant-load gpu`).
- `--batches compact` with a looped Gemma 4 model (`--batches auto` or `default`).
- `--llama-graph on`, and looped Llama models on the graph engine, with a head size other than 16, 32, 64 or 128,
  instead of failing at the first request.
- `--mode eager` with a looped model whose basal.json sets `"prefix_bidir"` (it read the prefix one way), or whose Coda
  and Core layers differ in attention type, a Coda longer than its Core included (it failed on shared prefixes; the
  message names both layers). `--mode eager --media on` refuses a looped model at load, after the weights download
  ("Serve it with --media off").
- `VARLOOP_WORKSET_CODA=1` (the fixed-pass and early-exit forwards answered differently with it), `VARLOOP_TAPS=1` (its
  damping ran only in the working-set passes, so a short prompt answered differently beside a long one), and
  `VARLOOP_CD_REF=prev` in `--mode eager` and for looped Llama models, where it did nothing.
- `VARLOOP_U1_A16_LAYERS`, or a `u1a16_gauge_meta.json`, that names a layer the model does not have; it was ignored,
  or a negative number packed a layer counted from the end.
- A malformed `varloop.json`, a pass-2 LoRA with a missing file, a lora_A without its lora_B or tensors for other
  layers, and a `varloop_gates.safetensors` or `core_gate_head.safetensors` that does not fit the model: the start stops
  and names the file, the key and the shapes (a gate file failed mid-request, on pass 2).
- A looped model whose `"bidir_layers"` lists a sliding-window layer ("list full-attention layers only"), and one whose
  row FP8 layers take rows wider than 65,536 values, which the kernels were not built for (none of the basal models).
- A longrope model whose RoPE switches factors below `max_position_embeddings` (such as Phi-3.5-mini), before the
  weights download, on the CUDA graph and exit engines, `--mode mps`, `--mode gguf` and the Qwen3.5 engines
  (`--mode eager` reads it). `--mode mlx` refuses every longrope model, and every engine refuses a looped or Gemma 4
  model with longrope.
- `--mode mlx` with a model whose `config.json` asks for an MLP activation MLX does not compute (a Llama with
  `hidden_act` relu or gelu, a Gemma 4 with exact gelu), at load, naming `--mode eager` or `--mode mps`; it served them
  with SiLU or the tanh GELU. `--mlx-forward metal --strict-calibration` when the only calibration was fitted on another
  engine, as `--llama-graph on` does.
- `--mode tpu` with a Llama checkpoint whose activation is not SiLU (`--mode eager`); `--global-attn triton` with
  float32 weights (`--dtype bfloat16`); `--lanes` with more lanes than torch's stream pool holds; `--mode strix` with a
  projection of more than 2^31 weights.
- A ModelOpt FP8 export basal cannot read (no static input scales, or extra tensors such as FP8 key / value cache
  scales) fails with a message naming `--mode vllm` or the bf16 model, instead of a KeyError. The refusals of
  `--fp8-scaling block` and `--mode int8` name every engine that serves them and what to use instead.
- Qwen3.5 on the graph engine (`--mode fast`) with attention biases or an activation other than SiLU (`--mode eager`).
- A calibration file (also `--think-calibration`) that is not JSON, not a JSON object, or has option orders that are
  not numbers is named, instead of a traceback; two keys that are the same number are refused.
- `--wait-ms`, `--batch-window-ms`, `--long-slice-ms`, `--long-share` and `--long-tokens` refuse nan, inf and negative
  values. Out of range, each with the range to give: `--state-cache-gb` below 0 or not finite, `--gpu-memory` outside
  (0, 1], `--max-len`, `--http-parallel`, `--think-tokens`, `--rank-max-candidates` and `--reread-max-tokens` below 1,
  `--auto-tau` and `--auto-band` outside 0..1 (or a band given high first), `--port` outside 0..65535,
  `--state-cache-disk-gb` or `--graph-memory-gb` inf, and the chat and think vLLM servers' memory share and lengths; a
  `--chat-url` or `--think-url` without http(s) and a host.
- basal-router: a replica URL without a scheme, a repeated `--route SCRIPT=`, a `--port` among the `--replica-port`
  range, `--escalate-below` outside (0, 1] or without `--escalate`, and an endless `--fallback-timeout`.

### Server and API

- An HTTP 500 reply says "internal server error (request id …)" instead of the error's text. The server's log keeps
  the text and the traceback, with the request id on the line.
- Log lines for failed requests other than server errors are limited to 20 per 10 s, and the rest are counted in one
  line. Every server error is still printed.
- `/health` answers 503 until every stalled engine call of a lane has ended; before, it answered 200 after the first
  ended.
- An error before an engine call fails its requests instead of leaving them waiting.
- `--long-lane`: a long request's hold that begins while the long lane yields no longer deadlocks both lanes. With
  `--llama-graph on`, the long lane answers long branched requests that used to fail.
- Requests that end within a few tokens of the model's context limit no longer fail in the graph engine's second pass.
- `--attn cudnn` no longer switches PyTorch's attention backends for the whole process while a request runs.
- Qwen3.5 on the graph engine: out of memory while continuing a cached state, the state runs again instead of the
  request failing; it counts no prefix hit, and replaces the cache entry it extends.
- `--state-cache-dir`: the signature also covers `--llama-graph`, a looped model's settings and settings files, and
  `--fp8-accum`, so state files written by earlier versions are computed once again. A state larger than
  `--state-cache-disk-gb` is not written (`basal_state_cache_disk_write_drops_total`), and a state saved again while
  queued keeps the file it replaces until it is written.
- `basal_state_cache_prefix_hits_total` counts only states that were continued. A state too large for the whole
  `--state-cache-gb` budget counts in `basal_state_cache_evictions_total`.
- W4A16 caches: one made for other weights is no longer accepted when the change keeps the per-chunk sums (swapped
  weights, for example). A cache with a missing, misshapen or damaged entry is repaired once and written to the user
  cache, a shipped one too (the model folder is never written), instead of failing at start-up or packing the missing
  layers at every start. A stale shipped cache beside a complete user cache gives one line naming both, not a
  "repacking" warning at every start. The cache file gets the mode your umask gives a new file, as Hugging Face's cache
  does (0o644 under the usual umask, as before).
- `VARLOOP_U1_A16_EMBED=1` starts the CUDA graph engine, and the packed embedding returns the model's dtype.
- A looped Llama model with row FP8 and `--fp8-bf16-layers 0` serves, with its last layer in bf16; before, every
  request failed.
- Looped models on a CUDA install of torch without Triton run on the PyTorch reference kernels instead of failing with
  an import error.
- The W4A16, 512-wide and Llama attention kernels no longer overflow 32-bit offsets on very large outputs or very long
  contiguous rows.
- Looped models whose last global Core layer is in the first Core block run WorkSet instead of failing.
- Long requests on a looped Gemma 4 model no longer allocate an unused L×L mask when the fast kernels are off.
- `VARLOOP_WORKSET` on a MoE model, and the WorkSet, PostCoda and pass-1 guard settings with one pass, do nothing
  there and no longer turn off prefix sharing or change the decision-rules signature.
- `VARLOOP_EXIT_STATS_FILE`: a write failure prints a warning, and two writers no longer clash.
- ModelOpt FP8 checkpoints with `model.safetensors.index.json` load only the shards the index names.
- `--mode fast-exit` reads `exit_heads/heads.pt` as tensors only, even with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` set.
- `--mode ollama` against an Ollama without log-probabilities says "update Ollama, or serve the GGUF file with --mode
  gguf or llamacpp", and `--mode llamacpp` against a llama-server without them says what to do, instead of a KeyError.
  Against Ollama or a llama.cpp server, a read timeout is raised at once instead of the prompt being posted up to 3 more
  times.
- `--mode tpu`: warm-up compiles only the buckets up to `--max-len`, so a small `--max-len` starts faster. A truncated
  or damaged weights file is named with "download it again".
- Media (basal-omni): images open only as JPEG, MPO, PNG, WEBP, GIF, BMP, TIFF, AVIF or HEIF, and audio only as WAV,
  FLAC, OGG or MP3, at a sample rate of 800 to 384,000 Hz; others get a 422 (the image one lists the accepted formats).
  An image with NaN or infinite pixels, a clip with a NaN or infinite sample or one beyond ±2^32, and an EXIF or TIFF
  directory that cannot be read are a 422; an image whose EXIF is damaged but readable is turned and decoded instead of
  a server error.
- `multi` under the default objective refuses a negative or fractional `min` / `max` and a `threshold` outside 0..1,
  as under iou and f1; `threshold: null` means the default.
- HTTP 422 for duplicate option keys in a list (also keys that are one key of the answer: `1` and `"1"`, `true` and
  `1`), a string as a score question's levels, and an act `max_error` outside 0..1.
- `/v1/decisions` reads `"description": null` as no description.
- `"errors": "per_question"` no longer re-reads the whole state once per question on the event loop.
- An `ask_if` / `depends_on` chain of thousands of questions is ordered in linear time. The navtree sentence splitter
  and `--chat-classify`'s list reader run in linear time on long runs of punctuation or spaces.
- `--think auto`: a failed think call keeps readout 1's answer with `"think": {"skipped": "error"}` instead of failing
  the request with HTTP 500. A request runs at most 256 think calls at once, so vLLM may batch readout 2 of a larger
  request differently, as under any concurrent load. A rank question's own requests never think, as THINKING.md says,
  and `usage.output_tokens` and `usage.think_questions` count the reasoning of the request's other questions.
- `"trace": true`: when a decision rule without a certificate abstains above the certified threshold, the reason names
  the rule.
- A calibration file written before 3.0 for a local folder is told to be refitted (the message said "other model
  files"), and `GET /v1/models` `calibration_warning` names local folders by their last part.
- First `GET /v1/models` calls that arrive together read the model folder once.
- The 503 placeholder during start-up binds an IPv6 host too.
- A damaged prepared `manifest.json` is skipped with one line instead of stopping the start.
- `--adapter` on vLLM or SGLang: a merged copy left in `$TMPDIR` by a killed server is removed when the next server
  starts.
- Request bodies: a body that has not arrived whole within `--body-timeout` seconds of its headers (new; default 60)
  answers 408 REQUEST_TIMEOUT and gives back its `--max-requests` place, on basal-serve, basal-router and the chat
  route; `/health` and `/metrics` report `reading`. A body over 1 MiB is parsed and checked off the event loop, so
  `/health` and other requests no longer wait behind it, and one whose JSON values would take more than 8 times its size
  and more than 64 MiB in memory gets a 422 before it is parsed.
- New `--shutdown-timeout S` (default 25) on basal-serve and basal-router: stopping waits at most that long for the
  requests in flight. SIGHUP stops basal-serve as SIGTERM does.
- HTTP 422 instead of 500 for a number beyond the largest float, an `act` cost over 1e300 in size (scale the costs
  down), and an object or a list as an option key. Also a 422: a multi question's `threshold`, `min` or `max` given
  as `true` or `false`, and a `min` larger than its labels without the exclusive and fallback ones (lower `min`); and
  a rank question's `"label": null`, `"choice_instructions": null` or `"prior": []`, before any request runs.
- `ask_if` names a choice key given as a number or null by the number or by its JSON text (`1` or `"1"`, `"null"`), on
  basal-serve and basal-router; it gave an HTTP 500.
- A prompt too long for any tokenization to fit the context is refused (422, as before) before it is tokenized; under
  truncate, a state of more than 4 × context × token_chars characters is cut from its start and end without tokenizing
  all of it. `"errors": "per_question"` with a long dependency chain and `--chat-classify on` with a
  long prompt no longer hold the server or delay other requests' engine calls.
- Rank: each of a rank question's requests, which holds the whole state, is built only when it starts, so memory stays
  bounded by the parallel limit, with the same answers. Its requests no longer count against `--max-requests`: two rank
  requests in flight no longer refuse a third client's request, and together they take at most half the cap.
- `--log-decisions`: every line has `"request_key"` (`v2:` and the sha256 of the request as sent, without its `id` and
  `group`), and `serving` has `"v": 2`, `model_content` and `signature_sha256`. A question
  `ask_if` skipped is logged as null, as the client got it, and a `--think auto` server's lines keep the client
  request's audit draw, `request_id`, `id`, `group` and a rank question's `"rank"` part. With a Hugging Face snapshot,
  the server reads the model files once at start-up to record the signature; without `--log-requests`, each image or
  audio item is decoded to its digest for the key.
- `"trace": true` on a media request reports the media reading's calibration, not the text thresholds.
- `--request-timeout`: a timeout of a request's own work is reported as a server error, not as a 504 request timeout. A
  failed engine call is logged once per request, not once per branch, and `--stall-s` counts every prompt of a main-lane
  call, so a large request on a prompt-by-prompt engine is not taken for a stalled call. With `--long-lane`, a long
  request no longer waits up to 30 s at each slice for a stalled main-lane call, and a split group's root runs once, not
  once per part. A media call whose event loop stopped before it started no longer holds its thread.
- `--mcp on`: a tool call's failure is logged, counted in `/metrics` and worded as a route's (a server error names the
  request id); navigate's searches run in a thread pool of their own; a handler cancelled while its client is still
  connected ends with that cancellation, not a 499. An out-of-memory 503 names the request id instead of the driver's
  message.
- `--state-cache-dir`: a changed shard in a subfolder, or a changed `model.safetensors.index.json`, gives a new
  signature (existing disk caches miss once), and the disk tier hashes every weight file whole, so start-up reads the
  weights once more. A second server on the same directory runs without the tier until the first stops, then takes it
  and says so. Short Gemma 4 states are read back instead of deleted, a file the model cannot use leaves the next
  shorter one to try, misplaced tensor data counts as damage, and the writer goes on after a failure. `NEW/..` with NEW
  missing makes no stray NEW directory. The `--state-cache-disk-gb` budget covers every file in the directory: files of
  other signatures in directories no server holds are removed first, oldest first.
- `--llama-graph on` or `--lean` with `--state-cache-gb`: a Llama model with a context below 8,192 tokens starts (its
  graph grid ends at the context), and the padding of flat or compact rows stays inside a short context's RoPE table;
  both hit a device-side assert. `--llama-graph on` keeps one copy of a ModelOpt FP8 checkpoint's merged projections,
  and a per-tensor FP8 scale is no longer cut into the row chunks of a long GEMM (the later chunks had no scale).
- Looped models: a looped Gemma 4 prompt too long for one forward runs in chunks instead of failing; `--lanes` starts
  with a looped Gemma 4 model, each lane on CUDA streams of its own; looped Gemma 4 models in `--mode fast` on a torch
  without FlashAttention-2 answer through SDPA instead of failing on every request; a looped Gemma 4 MoE model without a
  V6/V7 controller on a GPU before sm90 (or FP8 experts before sm89) answers shared prompts, without CUDA graphs. Their
  Triton kernels build once, and a failed build is reported by its own error on every later call.
- `VARLOOP_EXIT_STATS_FILE`: a Coda-Lens early exit writes it too; a row the pass-1 confidence guard keeps counts as one
  pass and exited, and a new `guarded` count says how many exited rows still ran the deep passes; the counts hold with
  several threads or lanes. Answers are unchanged. basal-cortex 1.0's early-exit passes copy each continuing row's
  first-pass keys and values once, and not at all when every row continues.
- Library code calling one eager looped Gemma 4 model (`basal.varloop.VarLoopForward`) from two threads: each call
  gets its own answer. A shared-prefix call running beside one with another pass count could fail on keys longer than
  its mask. Answers of calls made one at a time are unchanged.
- `--mode tpu` reads the weights through `model.safetensors.index.json` (shards in subfolders too): a leftover file or a
  W4A16 cache beside them is not read, and without an index a tensor in two files is refused, naming both.
- `--mode strix` (AMD Strix): a launch whose 32-bit element offsets would reach 2^31 is refused, naming the tensor and
  the offset (it would read the wrong memory; on the 4.5B models that takes about 195,000 tokens in one forward, far
  beyond what the mode runs). Plain multi-head models with 16-row attention tiles run.
- Qwen3.5: the fla ready line says how many kernel configs a recorded table pinned ("pinned 7 of 30, the others timed if
  launched"), and `basal-prepare` with several flag sets keeps every set's configs.
- `--mode vllm --vllm-overlap on`: a failed engine start no longer leaves its event-loop thread running (library and
  basal-bench callers). A torch without its private Inductor cache module no longer stops the start.
- `BASAL_DEVICE=cuda:N` makes that GPU the current device at start-up, so the CUDA graph engines and every capability
  check use it, not GPU 0; an index beyond the host's GPUs stops the start with a message naming BASAL_DEVICE.
- Library callers: an engine's refusal at construction is also a ValueError. The exit, MPS and GGUF backends run one
  call at a time on their own and let a request's media go when it ends; the Qwen3.5 graph engine refuses `lane()`; an
  unreadable basal.json raises in `bidir_layers_of`; `BlockLinear.part` refuses a part off its blocks; an eager engine
  on `cuda:N` makes that GPU current, and the int8 GEMM takes that GPU's pipeline stages. A working set holds every
  readout of a row (with `VARLOOP_WORKSET_V2=0` too), and a looped Gemma 4 early exit gives each set of option codes in
  a unit a row of its own; basal-serve sends one readout per row and one prompt per unit there, so served answers are
  unchanged.

### Security, router and chat sidecar

- **An Origin check on every bind.** A request whose Origin header is neither in `--cors-origins` nor the server's own
  host (nor an `--allowed-hosts` name) gets 403 on every method other than GET, HEAD and OPTIONS. This covers
  cross-site multipart POSTs, which need no preflight. Where the Host check applies (loopback binds, or
  `--allowed-hosts`), it covers every method, and an empty Host gets 403. Clients that are not browsers send no Origin
  and are not affected; `--cors-origins '*'` still allows any origin.
- **A start-up warning without `--api-keys` on a network address.** basal-serve listening on an address other than
  loopback without `--api-keys` says so at start-up and names `--api-keys PATH` and `--host 127.0.0.1`, the default
  now ([changes that need action](#changes-that-need-action)).
- basal-viz checks Host and Origin as basal-serve does and refuses bodies over the limit (413).
- `/mcp` accepts `--allowed-hosts` names behind a loopback bind (no more 421), and its decision log line has the HTTP
  request id. basal-mcp's `--api-key` defaults to `$BASAL_API_KEY`.
- `--api-keys`: a key file being rewritten keeps its last keys for 2 s; a file still unreadable then revokes them, with
  one warning. The file is looked at once a second at most, and an unchanged one is not read again. API keys with
  characters beyond ASCII authenticate.
- basal-router never sends replica or health traffic through HTTP_PROXY / ALL_PROXY, and the `--fallback` LLM goes
  through it only on another host; basal-mcp follows the same rule.
- Think mode, the Ollama and llama.cpp server backends, `basal-calibrate --url`, basal-fit-decisions, basal-loadtest,
  basal-run and basal-selfcheck reach a server on this machine (localhost, 127.0.0.0/8, ::1) directly: HTTP_PROXY /
  ALL_PROXY apply only to another host. A `--chat-url` anywhere in 127.0.0.0/8 or on *.localhost is reached directly
  too.
- basal-router relays chat completions event by event and passes on Retry-After, WWW-Authenticate, x-basal-cache and
  Cache-Control (plus Content-Type and Content-Encoding on streams).
- basal-router sends a request once more when the replica closed its keep-alive connection, and `/v1/models` and
  `/v1/capabilities` ask the next ready replica after a 5xx.
- basal-router answers a decision-rule request with the replicas' 401 / 403 for a bad key, instead of 422
  rules_mismatch.
- basal-router: a cascade's level counters count returned answers; `--load-factor` must be a finite number above 0; a
  replica URL with a trailing slash becomes ready; replica URL credentials no longer appear in `/metrics` labels or
  error bodies.
- basal-router `--ui on`: beyond 8 new sets of key headers per second, GET /ui/state answers with the shared snapshot
  that needs no key, marked busy, so no client can lock other viewers out. Both UI pages escape the GPU temperature, and
  the router page says "1 replica".
- `--chat sidecar`: the vLLM server gets its own key (VLLM_API_KEY, overriding the environment's) and runs in its own
  session. Stopping basal-serve ends its whole process group, and on Linux it gets SIGTERM if basal-serve dies. It
  counts as ready only when it lists the chat model under its own key; if another process took its port, it starts again
  on another port, up to 3 tries. The check that the server on the port is basal's asks first without the key, so
  another server never gets it (the think-mode vLLM server too). The refusal of `--chat-vllm-args --api-key` names
  `--api-keys`.
- `--think auto`: the think-mode vLLM server also runs in its own session, and stopping basal-serve, or `--stall-exit`,
  ends its whole process group, so its engine processes do not outlive the server.
- The chat route: a client that leaves before the answer of a non-streamed request cancels it (499), as does one that
  leaves mid-body; NaN, lone surrogates and deep nesting get 400.
- `--chat-url`: "ready" follows the chat server down and back up (GET /health every 5 s at most).
- `--stall-exit` first kills the chat vLLM group and the think-mode vLLM, and removes the merged adapter copy. A
  second SIGTERM during shutdown ends basal-serve at once, after killing those children.
- `--prepared auto` no longer loads the prepared kernels a local model folder ships (a repository fetched with
  `hf download --local-dir`, for example) unless you set `BASAL_PREPARED_LOCAL=1` or pass `--prepared <dir>`: compiled
  kernels run as code. Without it the start names the directory it left out and compiles; kernels `basal-prepare` wrote
  into your user cache still load. "publisher is not trusted" is printed only when that publisher's prepared kernels for
  this GPU and version are on this disk, decided from local files with no Hub request, and it says that compiled kernels
  run as code.
- Special tokens written in a request: a special token that starts inside another one is broken too (with special tokens
  "ab" and "bc", "abc" kept "bc" whole). Prompts without such overlaps are byte-identical (43,840 texts on 8
  tokenizers); none of the shipped tokenizers has such a pair.
- `evidence_head.pt` is always read as tensors and plain values (`weights_only=True`), even with
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` set.
- The Host check answers the bind's own loopback address, reads `--allowed-hosts` and Host strictly, refuses a repeated
  Host or Origin header, and takes another allowed name's page only as the request's own site; a server on https takes
  no plain-http page of its host for one of its own site. With `--cors-origins`, the preflight allows DELETE too (a
  browser MCP client can end its `/mcp` session), and browsers may read Retry-After and x-basal-cache.
- An Origin of this machine on another port is another site: it passes only as the server's own site (scheme, host and
  port, on any name the Host check takes) or through `--cors-origins`, on basal-serve and basal-router. A local web app
  on another port could make a loopback server without keys act. `localhost.` and other loopback names with a trailing
  dot are loopback, so `--host localhost.` gets the Host check.
- `/ui`: with `--api-keys`, a client key sees only its own recent requests (an admin key sees all), and a request's
  owner is its key, not the key's name. `--chat-vllm-args` is shown on `/ui/state` only to an admin key (any other reads
  "(set)"). The pages' content security policy lets only their own scripts run. The configuration view hides a password
  inside a composite value and keeps an IPv6 host's brackets; `--ui full` keeps a multipart request as its JSON with
  each file's type and size; `--chat-classify` decisions show on the page. basal-viz serves its page with the UI's
  security headers, and its `/api/explain` checks a body as basal-serve does.
- basal-router: only a replica it cannot reach leaves rotation, and a refused connection goes once to another ready
  replica instead of a 502; a request it cannot send on answers 400; a replica that breaks a call mid-way answers 502
  and stays until its next `/health` poll; a body over a replica's own limit answers 413, not 502; `--gpus` replicas get
  the router's `--max-body-mb`; serving starts after the first poll; a relayed stream cancelled at shutdown gives the
  replica's connection back, and a relayed chat stream the replica breaks mid-way counts as its failed call. Cascade,
  blend and gated sub-requests are sent in UTF-8; a `--fallback` answer with malformed logprobs is kept without
  probabilities instead of a 500; a question whose next cascade level is down, or did not answer it, still goes to the
  `--fallback` LLM; one whose `ask_if` fails on the final answers leaves the cascade and fallback lists and is not
  counted as answered, nor is a fallback call for it counted in `/metrics`. The router's page records the chat
  completions it relays. Decision rules read with one client's key are not answered to another's, and `--route` compares
  the rules of the request's own pool. The `--ui` page is behind the Host check, and a network bind without `--api-keys`
  warns.
- The clients of a server on this machine skip the proxy and still verify https with SSL_CERT_FILE / SSL_CERT_DIR, as in
  3.0.3; 0.0.0.0, `localhost.` and `127.1` count as this machine too (basal and basal-sdk). The container's health check
  and the examples skip HTTP_PROXY for a local server.
- `--think`: the vLLM server gets a key of its own, and basal checks that the server on the port is the one it started;
  a VLLM_API_KEY in the environment no longer makes every question `"skipped": "error"`. The think server gets its
  Python's tools on its PATH, the clients of the chat and think servers are closed when basal-serve stops, and an
  unreadable basal.json says what to do. `--chat-classify` refuses a `"basal"` field that is not an object, where it was
  ignored.

### Tools

- `basal-run` refuses to start when any file it would write (the output, `.part`, `.part.json`, its temporary file or
  `.lock`) is the input, also through a symlink or hard link.
- `basal-run` takes a lock per output: a second run on the same output stops with a busy message before it writes
  anything.
- `basal-run` resumes against a server whose chat sidecar has served traffic, or whose CUDA graphs were captured since
  the first run.
- `basal-run` sends a row that got 429 or 503 again, up to 3 times, honouring Retry-After (at most 30 s).
- `basal-run`: a reply that is not 200 and has no `"error"` is an error line (`HTTP <status>: ...`), not an answer; an
  input line that is not UTF-8 is its own error line, not a crash; `items_per_s` counts only the lines sent in this
  run.
- `basal-navigate build` cuts sentences longer than `--max-chars` at whitespace (the passages change only when a tree
  is rebuilt from such documents), and reads Markdown and text files with a BOM or in UTF-16, naming bytes that are
  not UTF-8 on stderr.
- `basal-navigate` ends with a message instead of a traceback on bad input or server errors, and checks its output
  folder before working; `search` and `calibrate` read `$BASAL_API_KEY`.
- `basal-calibrate --url` records the served model's `model_weights`, so basal-serve applies the file's thresholds on
  a server with those weights and drops them on another. `basal-fuse-adapter` writes `model_weights` into the copied
  calibration.
- `basal-calibrate`: a labelled line without group or id no longer shares a group with a line whose group or id equals
  its line number; `--from-rows` names the missing fields of a file instead of crashing; `fitted_on.requests` counts
  failed requests, not unanswered questions. On files with such lines, the FIT / CERT split and basal-finetune's holdout
  change for them.
- `basal-calibrate --url`: a compared file fitted on other weights than the server reports (`model_content`,
  `model_weights`; without `--model` also the adapter; a file with only a revision, by the server's revision and model
  files) keeps no thresholds, and with `--keep-shipped` the tool stops and says so. Against a server started with
  `--quant` (such as `--mode fast --quant int8`), it compares with `CALIBRATION.int8.json` and writes engine `int8`, as
  the in-process fit does.
- `basal-calibrate` refuses `--orders auto` and `--reread`, in process and for a `--url` server that runs with them
  (their picks would use other temperatures). `--conformal` takes levels from 1e-6 to 1 − 1e-6; the answer sets of
  accepted levels are unchanged (at 1e-12 it took the smallest p(gold), and close to 1 the count took seconds to
  minutes). A run on labelled multi questions only keeps the compared file's `choice`, `noul` and `score` thresholds.
  The error-correlation estimate is much faster on large groups, with the same results.
- `basal-attach --force` onto a folder attached to another base removes that base's links, the copies it made and the
  chat template it wrote, and keeps your own files (`basal.json` `attached` gains `files`); a `chat_template.jinja` in
  `--out` that is not the base's, and that basal-attach did not write, is refused.
- `basal-bench` and `--order-check` leave out items with more options than the model's prompt format shows, or only one,
  instead of crashing after the model loads. basal-bench stops on an unknown `--modes` entry before the download and
  writes `--out` after every mode, and a vLLM mode that follows `vllm@deterministic` runs its own preset (it inherited
  `VLLM_BATCH_INVARIANT=1`; a value you set is kept). `--identity`: `reference_s` is right with `--reference-attn`,
  `-merge` and `-lean`. basal-agree reads a local model folder retrained in place again instead of taking it from its
  cache.
- basal-bench, basal-agree and the order check refuse a mode basal-serve refuses for a two-way, prefix-bidirectional or
  isolated-options model, with the server's reason, and they, the identity gate and basal-finetune refuse an unusable
  count before the model downloads.
- `basal-finetune`: bad `--epochs`, `--lr`, `--batch`, `--max-steps`, `--rank`, `--alpha` or `--max-len` stop it at
  start; an over-limit question is skipped and counted, and a header-layout model is refused. basal-selfcheck, adapters and `--order-check` stop with a message on a URL that is no basal server, an
  `adapter_config.json` that is not JSON, or no usable item. basal-viz compares a question `ask_if` skipped as
  unanswered instead of crashing, and keeps a server error's text in the terminal.
- basal-bench, basal-agree and library code that build an engine without a looped forward (`--mode` vllm, sglang,
  gguf, ollama, llamacpp, fast-exit, tpu, strix) refuse a looped model with the server's message, before importing or
  connecting. `--mode tpu` and `strix` built that way also refuse a model read two-way, with isolated options, or with
  its state prefix both ways ("Serve it with --mode eager").
- basal-finetune, basal-interpolate, basal-export-gguf (also `--gguf`), basal-fold-temperature, basal-viz,
  `basal-bench --identity` and an `evidence_head.pt` refuse a looped model, from its metadata before the weights
  download where the tool downloads. basal-viz, the identity gate and evidence heads also refuse a two-way,
  isolated-options or `prefix_bidir` model, and basal-finetune checks those from metadata before the download.
- basal-export-gguf `--gguf` also downloads `varloop.json` with the tokenizer files; "." and ".." are named after
  their folder; a converter that crashes on `--help` is reported as a crash, with its requirements file named.
  basal-fold-temperature no longer copies the source's MANIFEST.md and SHA256SUMS into the folded folder.
- basal-selfcheck counts a null, text or boolean probability as the largest change. basal-feedback joins a decision line
  without `request_id` by its body's id, and treats a request with its score levels or options in another order, or sent
  with other `think` or `early_exit`, as a request of its own (it was dropped as a repeat, and its label joined
  to the other request). A log of an earlier release is keyed from the requests it stored, and a line stored without its
  request is listed as unmatched. Weights replaced in the same local folder, or another numerical setting under the same
  name, start another serving configuration, and `--serving latest` keeps only the last start's decisions; in a log that
  spans the upgrade, the lines written before 3.0.5 are another configuration. A null gold is not labelled, so it no
  longer conflicts with another reviewer's label.
- `basal-loadtest` counts failed sequential requests in `sequential_errors` instead of stopping, and warns when its
  requests repeat; a server that is down or busy is a message, not a traceback; `--determinism` exits 1 when an answer
  differs, and counts a load request that lost its connection as a load error. `basal-fit-decisions` refuses a negative
  `--seed`, and a GATE part of a few groups no longer keeps a rule on noise (the gate's p has a floor of 2^-G).
  basal-loadtest, basal-run, and basal-calibrate / basal-fit-decisions with `--url` keep `--concurrency` requests in
  flight above 100.
- `examples/triage`: the webhook answers 502 when basal cannot be reached, `run.py` refuses `--concurrency 0` and an
  empty input, and a ticket with U+2028 in its text is read whole. `scripts/check_jsonl.py` accepts files with a BOM and
  UTF-16 files, as basal-run does. `tools/check_llama_two_way.py` honours `--tol 0` and removes its folder of symlinks.
  `python scripts/ts_presets.py` reads the Python client of its own tree.
- `basal-fold-temperature`: a calibration file that holds for the source (one option order; for example a file without
  `fitted_on` in a Hugging Face snapshot) is bound to the folded files, so basal-serve applies its thresholds on the
  folded model. One fitted on other weights, or with no binding to a local source's weights, keeps its own identity,
  loses its thresholds (and multi and conformal), is marked `recertification_required`, and the tool
  warns. A `--calibration` file outside the model folder is written into `--out` too, rescaled, under its own name (a
  name the model's files already take is refused first); a path that is not a file, or a file that is not JSON, is
  refused before anything is written. The final norm folded is the one `model.safetensors.index.json` names, shards in
  subfolders keep their paths, and `--type` takes only choice, noul or score (another name folded temperature 1).
- `basal-interpolate`: each run stages in a folder of its own and removes only that one; of two runs to the same
  `--out`, the first to publish wins and the other stops with "another run wrote it meanwhile". A pair whose tensors
  differ in dtype is refused, naming the tensor, and float64 tensors mix in float64; a read-only `basal.json` and
  `--out .` no longer fail the run. The interpolation analysis prints no NaN for candidates with no item in common.
- `basal-export-gguf --systemone` refuses a calibration fitted on more than one option order, or in a layout other than
  canonical, naming its reading; an output named `converted.gguf` is written correctly (the export stalled).
  `basal-fuse-adapter` refuses a looped model, from its metadata before the download (serve it with `--adapter`).
- `basal-navigate build --clusters` on one page, or on pages without terms of their own, ends with a message naming what
  to do. `search`: nodes of no kind and of kind `"item"` are both ranked (the first group was always pruned);
  `--per-page` counts passages per page, by the page's rank; a last stage too large for `--split-at` ends with its
  message; `--keep 0` and an empty `--levels` list are refused.

### Apple Silicon and MLX

- The Metal forward's data race, the short suffix rows of the MLX and Metal forwards, and the Metal attention bits on M3
  and later: under [answers that change](#answers-that-change).
- `--mode mlx` in basal-bench and library use: a two-way model (basal.json `"two_way"`) on `--mlx-forward mlx-lm` or
  `basal` is refused with a message to use `--mlx-forward metal`; it was read one way. basal-serve already refused it.
  `basal-bench --modes mlx` on basal-3.0-mini-MLX-8bit now needs `--mlx-forward metal`.
- `--mode mlx`: a two-way model whose `"bidir_layers"` names only some layers is refused at load, with `--mode fast
  --llama-graph on` as the alternative. No shipped model has such a list.
- `--mlx-forward metal` on a model it cannot run says so at start-up and names the forward that runs instead.
- With `--mlx-forward metal`, requests are always packed, so an answer can differ by rounding with the other requests
  in the same engine call.
- `--mode mps`: the MPS allocator's cache is given back after each shared call, as `--mode eager` does.
- `--deterministic` with a looped MoE Gemma 4 model in `--mode eager` on an Apple GPU runs; it raised before.
- `--mlx-forward metal`: a model whose `config.json` quantises the activations runs `--mlx-forward basal`, and the start
  says so (its first request failed); a model whose query heads are not a multiple of its KV heads runs
  `--mlx-forward basal`, which refuses it at the first request as every other path does (a pack over 1,024 tokens
  answered from out-of-range KV heads); a forward of 2^31 or more MLP elements no longer fails in MLX's grid size.
  Start-up holds one layer's merged projections at a time, not every layer's (a 60-layer, 2048-wide Llama in 8 bits: 51
  MiB of extra memory instead of 3.0 GiB), with the same answers bit for bit.
- The Metal attention functions give a key whose score overflows to -inf zero weight, as MLX's attention does (it takes
  |q·k| > 3.4e38); they answered NaN, or a wrong readout. Finite scores are unchanged bit for bit. The Metal RoPE and
  attention kernels, and the basal MLX forward, refuse shapes and masks they would read wrongly (direct callers only).
- `--mode mlx` (library and basal-bench use): an empty prompt raises "an empty prompt: every prompt needs at least one
  token" instead of answering from padding.
- On Apple's MPS, a request that runs out of GPU memory releases the allocator's cache, as on CUDA, also when a media
  forward fails.
- SERVING.md: an mlx-lm adapter's scale is `lora_parameters.scale`, as mlx-lm 0.15 and later apply it; an adapter
  trained with mlx-lm 0.14 or earlier needs its scale set to `scale × alpha / rank`.

### Clients and packaging

- TypeScript client: headers given in any case replace the client's own, so `Content-Type` and `Authorization` are no
  longer sent twice.
- TypeScript client: preset(), guard() and route() send `lang` (from `options.lang` or the client's detection);
  yesNo() without criteria sends no `criteria` key, as the Python client does.
- TypeScript client: models() on a reply without a models array throws `BasalError("server", ...)`; errors carry the
  server's `code`.
- TypeScript client: `require("basal-client")` works on Node with require(esm); types for `answered_by`, `blend`,
  `calibrated`, `review` and `reread`; `npm pack` builds the client first.
- TypeScript and Python clients: a 3xx reply raises and no longer reaches failOpen / fail_open.
- Python SDK: a bad constructor timeout raises ValueError at construction; close() / aclose() leave an http client
  passed in open.
- Python SDK: preset(), guard() and route() take a dict or list state; errors have `.code`; models() on a reply
  without models raises ServerError; AsyncBasal reads files in a thread.
- Python SDK: the client it makes for itself reaches a server on this machine (the default `http://127.0.0.1:8000`,
  localhost, ::1) directly, without HTTP_PROXY / ALL_PROXY; an http client passed in is used as it is. basal-navigate
  gets the same.
- TypeScript client: redirects are never followed and do not fail open; a non-http(s) URL is refused when the client is
  made; GET sends no Content-Type; a malformed noul is a server error; Retry-After is read as a date only when it is
  one. Its types name `Capabilities.state_cache`, `Health.reading`, `ModelInfo`'s `model_content`, `model_weights` and a
  looped model's varloop settings, a multi tool answer as the set it is, objective `"threshold"`, and evidence, ask_if
  and depends_on on choice, yesNo and score questions. Its README says the types need TypeScript 5.0 or newer.
- Python SDK: a noul answer without a probability is a ServerError that fail_open answers, and a 503 ENGINE_STALLED
  raises EngineStalled, not OutOfMemory. Both clients know an AVIF or HEIF / HEIC image given as bytes without a file
  name, or as an untyped Blob.
- Presets: a preset tool ignores the questions an agent passes anyway, and the TypeScript presets read a structured
  state as its JSON text.
- basal-sdk's wheel and sdist and basal-client's package include LICENSE and NOTICE, and basal-sdk's wheel ships
  py.typed. The PyPI pages of basal-engine and basal-sdk link the repository, the docs, this file and the issues, and
  carry classifiers and keywords; basal-client carries keywords on npm.
- The `media` extra requires Pillow 12.2 or later, which turns a TIFF by its orientation tag as it loads it.
- The Docker image installs the locked versions of its dependencies, so every build of a tag runs what CI tested
  (apart from the image's own CUDA torch).
- README: its links work on PyPI and npm, it lists basal-cortex 1.0, and it asks Python 3.11 to 3.13 on Apple Silicon
  (the mlx extra installs nothing on 3.10). INSTALL describes the basal-3.0, basal-omni-2.0 and basal-cortex 1.0
  repositories; NOTICE names their base models.
- The release workflow publishes only a tag whose commit is on main, after the whole CPU suite. On a final tag it
  refuses a placeholder left in the release text, or a RELEASE_DATE other than this file's date.
- Docs: FINETUNE.md no longer shows a RESULTS placeholder; CALIBRATION.md
  says what certificates on grouped data assume; INSTALL.md says where the W4A16 cache is and how to clear it, and why
  basal-engine wants a fresh environment (its exact transformers pin).
- For contributors: CI also runs the whole CPU suite on torch 2.11.0, pyproject.toml's floor and the image's torch, and
  the TypeScript client's edge checks on Node 18.17, its `engines` floor. Every pull request checks the image's
  ENTRYPOINT / CMD against the tree's basal-serve, and the image check fails rather than warns. Release dry runs and
  pull requests build the image with a read-only token. `check_release_text.py`, and a normal CI test, name a
  placeholder word left in the docs. uv.lock holds vLLM 0.31.0, the version the docs name. SECURITY.md says how to
  report a vulnerability privately. Dependabot proposes the workflows' actions and the TypeScript client's
  dependencies weekly, and uv.lock security updates only.

# What is new in basal 3.0.3

Released 2 December 2026. The first 3.x release: the 3.0 engine, two opt-in engines for Bielik / Llama models
(`--llama-graph on` on NVIDIA GPUs, `--mlx-forward metal` on Apple Silicon), and looped models (VarLoop, preview).
From this release basal-engine and basal-sdk are on PyPI, basal-client on npm and the basal-serve image on ghcr.io.
Upgrading from 2.x: [UPGRADING](UPGRADING.md); the [release notes](RELEASE_NOTES_3_0_3.md).

- **The CUDA graph engine keeps its compile settings with PyTorch 2.13** (`--mode fast` and `fast-exit` with PyTorch
  2.13 or newer, which `basal-engine[vllm]` installs). PyTorch 2.13 keeps such settings per thread, so the ones the
  engine makes at start-up did not reach the engine calls the server runs in its worker threads. The recompile limit
  there fell back to PyTorch's 8, and on basal-omni with `--state-cache-gb` FlexAttention ran its slow unfused version
  for the questions under load from then on: on one RTX PRO 6000 Blackwell, basal-omni-1.0-mini answered repeated
  states at 17 and 43 questions/s at 8 and 16 clients. It now answers them at 124 and 130/s, as with PyTorch 2.11.
  Each engine call now applies the start-up settings in its own thread first. With PyTorch 2.11 nothing changes: the
  answers are byte-identical ([#160](https://github.com/rkinas/basal/pull/160)).
- **A restart and a prepared start no longer compile fla's kernels again** (`--mode fast`, Qwen3.5 models such as
  basal-omni-pico). A cold start filed the Triton kernels that basal and flash-linear-attention launch themselves in
  one directory. Every start that took its compiled graphs from a cache then looked for them in another, so the first
  restart, and the start after `basal-prepare`, compiled them all again. They now live in one directory,
  `~/.cache/basal/torchinductor/triton/` (or `TRITON_CACHE_DIR` when it is set). basal-omni-pico on an RTX PRO 6000
  Blackwell is ready in 41 s instead of 56 s after a restart or after `basal-prepare`. Answers are byte-identical ([#160](https://github.com/rkinas/basal/pull/160)).
- **torch below 2.15.** basal 3.0 requires `torch>=2.11,<2.15`. A plain install without a torch step (Apple Silicon,
  CPU, TPU) took torch 2.15.0, on which 3.0 was never measured. The CUDA install in INSTALL.md (torch 2.11.0, CUDA
  12.8 build) is unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **Qwen3.5 models with a reading they can't be served with are refused.** A Qwen3.5 model whose basal.json sets
  `"two_way"`, `"prefix_bidir"` (a dual model's too) or `"option_isolation"` is now refused in `--mode fast`,
  `fast-nocompile` and `fp8` before its weights are downloaded. It used to start and read each question one way with
  the state again, a reading it was not trained on. These readings run on Gemma 4 models only. Published models are
  not affected ([#160](https://github.com/rkinas/basal/pull/160)).
- **Qwen3.5 models answer on the CPU where flash-linear-attention is installed** (`--mode eager --device cpu`,
  basal-omni-pico and the Qwen3.5 models). Transformers runs the Gated DeltaNet layers on flash-linear-attention's
  Triton kernels whenever that package is installed (and the convolution on causal-conv1d's), for CPU tensors too: on
  a machine without a visible GPU the server started, then every request failed with `RuntimeError: 0 active
  drivers`. Off CUDA these layers now run in PyTorch whatever is installed, with the answers of a machine without
  flash-linear-attention, bit for bit. On CUDA nothing changes ([#160](https://github.com/rkinas/basal/pull/160)).
- **A rank question no longer fills the server with its own requests** (`rank`, `basal-serve`): a list in small
  chunks started every request at once (10,000 at `chunk: 1`), counted in flight without the `--max-requests` check,
  and every other client got 503 until it was done. At most 256 requests of a rank request now run at once, and at
  most half of `--max-requests`; the default chunk's 200 requests for 10,000 candidates still run together. With
  `chunk: 0`, a list with more candidates than `--max-branches` is answered in requests of 50 instead of refused.
  Contributed by Dariusz Koryto (@dkoryto), [#142](https://github.com/rkinas/basal/pull/142).
- **The TypeScript client refuses a 200 response without answers** (`clients/typescript`): a 200 body that is JSON
  but not a basal response (`{}`, `{"answers": []}`, `[]`, from a proxy or gateway) came back as a result without
  answers, and `null` threw a TypeError. It is now a `BasalError` of kind `server` with status 200, as the Python
  client raises `ServerError`. Contributed by Dariusz Koryto (@dkoryto),
  [#143](https://github.com/rkinas/basal/pull/143).
- **Decision rules, fitted on your own labelled requests** (experimental, `basal-fit-decisions fit | evaluate`): for
  each answer space of your labelled noul and score questions, the command fits a yes/no threshold or a score decoder:
  the most probable level, or the expected level rounded. It fits them on the probabilities a running `basal-serve`
  returns, after its option orders and temperatures. A change is kept only when it beats the model's own answer out
  of fold on one part of the data, and then on a second part under a paired bootstrap of whole groups with Holm's
  correction. A third part, or `--test`, reports the frozen file once, per space and in total, with paired 95%
  intervals. The rules file records the server's inference setup, the exact question each rule was fitted on and how
  its requests were asked. `--save-rows` / `--from-rows` fit again without a server. The idea follows the
  experimental ReAnchor optimizer of DSPy; basal's implementation and its fitting rules are its own ([#160](https://github.com/rkinas/basal/pull/160)).
- **Decision rules in basal-serve** (experimental, `basal-serve --decision-rules`): a noul or score question that gives
  `"decision_rule": "<rule id>"` gets the rule's `decision` (the decided option, its method and whether the
  calibration's certificates cover it) after its other fields, which stay as they were; `builtin:argmax-v1` needs no
  file. A rules file fitted on another serving stops the server at start-up (its inference signature against `GET
  /v1/models`, which now carries every field the signature reads and a `decision_rules` block). A rule for another
  question or other request conditions, and a rule with media, in think mode or on `/v1/decisions`, is refused with a
  `decision_rules_code`. With `max_error`, a decision no certificate covers abstains, and `ask_if` reads the decision.
  basal-router passes such requests on only when every replica serves the same rules, and never through `--blend`,
  `--escalate` or `--fallback`. The Python client reads a typed `Decision` (`Basal.decision`, `decision_of`), and the
  TypeScript client types it (`DecisionInfo`). Requests without a rule are answered byte for byte as before
  ([DECISION_RULES.md](DECISION_RULES.md)) ([#160](https://github.com/rkinas/basal/pull/160)).
- **A local model's identity covers every tensor** (`basal-serve`, `basal-calibrate`, decision rules): a local model
  folder was identified by its files sampled at their first, middle and last MiB (`model_content`), so a checkpoint
  that differs from another in one deep tensor had the same identity. Rules fitted on one loaded on the other, and a
  calibration file fitted on one was not flagged on the other. `model_weights` now identifies the same files tensor by
  tensor: a safetensors file by its header and every tensor's start, middle and end, any other file whole. `GET
  /v1/models` reports it, the decision rules' inference signature compares it, and basal-calibrate and
  basal-fold-temperature record it in `fitted_on`. A calibration file that records only `model_content` is compared as
  before ([CALIBRATION.md](CALIBRATION.md)) ([#160](https://github.com/rkinas/basal/pull/160)).
- **An -FP8 checkpoint is refused by the engines that cannot read it** (`--mode eager`, `mps`, `mlx`, `strix`,
  `tpu`): transformers has no loader for NVIDIA ModelOpt checkpoints, so these engines took the FP8 weights without
  their scales. `basal-serve --model Remek/basal-omni-1.0-mini-FP8 --mode eager` started and every answer was wrong:
  on 68 synthetic questions 24 kept bf16's top answer, and 18 of 62 were right against bf16's 57. Without `--mode`
  this also hit basal-omni's -FP8 checkpoints on every GPU but Hopper with `flash_attn_3` and Blackwell workstation
  GPUs, where basal-omni runs `eager` by default. Such a start is now refused before any weights download, naming
  `--mode fast` (the CUDA graph engine reads the FP8 layers) or `--mode vllm`, or the bf16 model; without `--mode` it
  is refused the same way where the default would be one of those engines. `--mode fast`, `fp8` and `vllm` serve the
  -FP8 checkpoints as before, and no other answers change ([#160](https://github.com/rkinas/basal/pull/160)).
- **Dual models: two readings, chosen per request** (`basal-serve --mode eager`, `fast`, `fast-nocompile`): a model
  trained in both readings (basal.json `"dual"`, or `"two_way"` with `"prefix_bidir"`) reads a request of one
  question two-way, as before, and a request of several questions with its state prefix read both ways once and every
  question causally over it. The prompts list their questions in a header, in groups of at most 4 questions (one
  state prefix per group); a prefix over 4,096 tokens is read one way, as trained. `--dual-reading auto` (the default)
  chooses by the number of questions; `two-way` or `prefix` reads every request that way, and a request with images
  or audio is read two-way. `--state-cache-gb` keeps the prefix whole. The prefix reading takes its own calibration
  file when the model ships one (`CALIBRATION[.<engine>].header.json`), else the main file's. `--max-prompt-mb` counts
  the header's question list ([#160](https://github.com/rkinas/basal/pull/160)).
- **Prefix-bidirectional models and the header layout** (`--mode eager`, `fast`, `fast-nocompile`): a model trained
  with its state prefix read both ways (basal.json `"prefix_bidir"`) is served that way, also in the header layout
  (`"layout": "header"`). basal-finetune and `basal-export-gguf --systemone` refuse such models and dual models: they
  read one prompt per question with the plain causal forward ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-fold-temperature`** (new tool): folds a calibrated temperature into a checkpoint (the final norm's weight
  and the logit soft cap scaled by 1 / T), so engines that read the model's logits as they are (vLLM, SGLang,
  llama.cpp / GGUF, transformers) return probabilities calibrated at that temperature. The folded model's
  calibration files keep every other temperature as its ratio to the folded one, so basal-serve serves the same
  probabilities from it ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-loadtest` sends up to 64 questions per request**: past the 5 fixed questions they repeat, numbered, so each
  question keeps its own text; requests of 1-5 questions are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **Rank on a dual model reads its list in requests of 50** (`basal-serve`, `rank` questions; `basal-navigate`'s final
  stage): a dual model reads a request of several questions in groups of at most 4, each reading the whole state
  again, so one shared context of a long list (`"chunk": 0`) was read once per 4 candidates; on a dual model chunk 0
  now reads requests of 50 candidates, as the default does, and a chunk the client sets is kept. One-way models are
  unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **A long rank list is read in chunks, not in one shared context** (`basal-serve`, `rank` questions with
  `"chunk": 0`; `basal-navigate`'s final stage): one shared context is now read only while its state has at most
  16,384 tokens. Every question of the request reads the whole state, so past that size requests of 50 candidates
  answer the same list faster: one shared context took 1.4× the time of chunks at 17,700 tokens, 2.7× at 40,000 and 6×
  at 84,000 (basal-omni-1.0-mini, `--mode fast`, an RTX PRO 6000), and 12× on a 1,371-passage `basal-navigate` final
  stage (77.8 -> 6.5 s, the same model and GPU with `--state-cache-gb 4`). **Answers change** for such lists, as for
  any list read in chunks: each candidate is judged beside the 49 others of its request instead of beside all of
  them; the final choice still reads the shortlist together ([#160](https://github.com/rkinas/basal/pull/160)).
- **The rare HTTP 500 with `--mode fast` and the state cache is fixed, without a lock** (`basal-serve`, the CUDA
  graph engine with `--state-cache-gb`; 2.5's known limit): while one thread of the engine compiled (a cached state
  continued at a new length, or a shape no graph has), another thread's compiled call could fail with an error about
  FX symbolic tracing, 1 of 8,740 requests in 2.5's test (one H100, basal-omni-1.0-max, 8 clients). torch 2.11 keeps
  its FX tracing flag for the whole process; the engine now lets those calls run their compiled code. RTX PRO 6000,
  basal-omni-1.0-mini, 8 clients of growing conversations (every request continues a cached state): with a compile
  every 50 ms in the server, 147 of 2,000 requests failed before and 0 of 5,000 now; in 20,000 requests without
  them, 0 failed, at 1.02x the requests per second of the engine before (`--state-cache-lock on`: 0.83x). That flag,
  which removed the failure at a cost (2.5; the fix without the cost was announced for 2.5.1), is no longer needed;
  it is still accepted. Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **A long rank list in one context computes its state once** (`basal-serve --mode fast` and the other CUDA graph
  modes; Gemma 4 and Llama models read one way only, not Qwen3.5, dual or prefix-bidirectional models): a request
  with more than 8,192 tokens of questions below a state longer than the largest graph (a `rank` list of hundreds of
  passages in one shared context, navigate's last stage) is split into parts, and each part computed the same state
  again. The first part's keys and values are now read by the others (up to 2 GiB per engine call, and only between
  the parts of one request), so the parts run their questions only. One H100, basal-omni-1.0-mini, 300 to 400
  candidates in one context (states of 10k-14k tokens, under rank's 16,384 limit): 1.15-1.21x faster (1.81 -> 1.57 s
  for 400), 1.16-1.22x with `--state-cache-gb` (16 or 8 bits); basal-2.0-4.5B, 300 candidates: 3.04 -> 2.64 s. The
  probabilities are byte-identical: each part reads exactly the keys and values its own pass would have computed. The
  idea of Miłosz Kucharski (@Butterski), [#112](https://github.com/rkinas/basal/pull/112).
- **basal-router bounds its requests in flight** (`basal-router --max-requests`): the router took any number of
  requests at once, each holding its body and a connection to a replica, so a client could fill its memory and its
  connections. A decision request beyond `--max-requests N` in flight at the router (1,024 per replica of
  `--replicas` / `--gpus` by default, basal-serve's own cap for each) now answers 503 (`OVERLOADED`, `Retry-After: 1`;
  the Python client's `NotReady`, retried) before its body is read, as basal-serve does, and a request admitted keeps
  its place until its answer. `/metrics` adds `basal_router_requests_in_flight` and `basal_router_overloaded_total`.
  Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-router checks API keys itself, and one key cannot take every place** (`basal-router --api-keys`,
  `--max-requests-per-key`): the router only passed a client's key on to the replicas, so its own routes were open
  and every request reached it in full before a replica refused the key. With `--api-keys PATH` (basal-serve's key
  file and rules) a missing or unknown key answers 401 before the router reads the request, every route but
  `GET /health` needs a key, `GET /v1/keys` needs an admin key, and the key still goes on to the replicas. With it,
  `--max-requests-per-key N` (no cap of its own by default) answers a key's request beyond N in flight with 503
  `OVERLOADED` while the other keys' requests are still admitted. Without these options the router checks no key, as
  before ([#160](https://github.com/rkinas/basal/pull/160)).
- **The decision log has one line per request, also for `extract`** (`basal-serve --log-decisions`): a request with
  an `extract` text field wrote two lines, its own and one for the second round of decisions the server makes inside
  it (which span of the chosen line is the value), so the log had more lines than the server had requests, and the
  extra line had a key no client sent. The span decisions now go on the request's line, after its line decisions
  (`<name>::s::<field>`); with `--think auto` the request's line is the only one, as for any other request. Every
  other line is as before, and so are the answers ([#160](https://github.com/rkinas/basal/pull/160)).
- **`GET /v1/capabilities`: what a server takes, before a request is sent** (`basal-serve`, `basal-router`,
  `basal.client`): a client learned the server's limits and features from the 422 of a request it had already sent.
  `GET /v1/capabilities` (also `GET /capabilities`) gives the endpoints, the question types, the options per question,
  the request fields the server and model serve (media kinds, think modes, early-exit levels, evidence, the coverage
  levels and `max_error` targets the calibration certifies) and the limits (`--max-branches`, `--max-body-mb`,
  `--max-prompt-mb`, `--max-requests`, `--request-timeout`, `--rank-max-candidates`, the context), read from the
  server's own settings, with no path, key or host name in it. basal-router answers it from a ready replica, as
  `/v1/models`; `Basal(url).capabilities()`, `AsyncBasal` and the TypeScript client's `capabilities()` read it.
  Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **`"errors": "per_question"`: one invalid question no longer fails a request of many** (`basal-serve`,
  `basal-router`; opt-in): a request of many questions with one invalid question (an unknown type, too many options, a
  task or rank field, an `ask_if` that names an unknown question, a prompt over the context) failed whole with a 422,
  and every answer was lost. With `"errors": "per_question"` that question is answered with `{"error", "code":
  "INVALID_REQUEST"}` (the message of that 422), the other questions are answered as the same request without it, and
  `usage.errors` names the questions answered with an error (HTTP 200). A question whose `ask_if` names one that
  failed fails too. The request's own checks (the body, `state`, `media`, `lang`, an `ask_if` cycle,
  `--max-branches`, `--max-prompt-mb`) still fail it. A valid request is answered as without the field, and without
  it every request is answered as before. basal-router keeps the error answers as the replica gave them through its
  cascade and its `ask_if` pass ([#160](https://github.com/rkinas/basal/pull/160)).
- **`"think": "off"` holds for an `extract` field's span decision too** (`basal-serve --think auto`, experimental;
  answers change): the second round of decisions an `extract` text field takes (which span of the chosen line is the
  value) left out the request's `think`, so it followed the server's `--think`: on a `--think auto` server, a request
  with `"think": "off"` still had its span decisions read again by the second readout, and its value could differ
  from a one-pass answer. The second round now keeps the request's `think`: with `"think": "off"` its values are the
  one-pass ones; a request that thinks (`auto`, `force`, or none given on a `--think auto` server) reads them as
  before. Answers change only for requests with `"think": "off"` and an `extract` text field, on a server started with
  `--think auto`; without it nothing changes ([#160](https://github.com/rkinas/basal/pull/160)).
- **Python and TypeScript clients: a timeout per call, retries with backoff, and fail-open** (`basal.client`,
  `basal-client`): every method takes its own `timeout`, the seconds each attempt may take in all, from connecting
  to the reply's last byte (otherwise the client's, 60 by default). The Python client's `timeout` was httpx's limit
  on each connect, read and write, so a reply sent slowly could take longer in all; an `httpx.Timeout` still keeps
  those limits. With `retries` (0 by default, as before) a call is retried after HTTP 429, 502, 503 or 504
  (basal-serve's `OVERLOADED` and `TIMEOUT` among them), a timeout, or a connection refused or closed before the
  reply; the n-th retry waits `backoff` x 2^(n-1) seconds, at random between half and all of it, plus the server's
  `Retry-After`, and a `Retry-After` over 60 s ends the retries. Before, the Python client retried a 503 only, after
  exactly `backoff` x 2^(n-1) seconds, and the TypeScript client did not retry. `fail_open` / `failOpen` (off by
  default) answers a decision call that failed on the server's or the network's side with the answers it returns (a
  question it leaves out answers null); a request the server refuses as it is (422, 401 / 403, other 4xx) still
  raises. Errors carry the reply's `Retry-After` (`retry_after`, `retryAfter`) ([#160](https://github.com/rkinas/basal/pull/160)).
- **The tools read and write JSONL one way** (`basal-run`, `basal-calibrate`, `basal-bench`, `basal-agree`,
  `basal-loadtest`, `basal-navigate`, `basal-selfcheck`, `python -m basal.synth`, `basal.think`, `basal.ordercheck`):
  a line that is not JSON stops a tool with its file, line and column (`q.jsonl:3: not JSON (Expecting ',' delimiter
  at column 41)`), where `basal-agree --questions` (also with `--identity`) and `basal-navigate` (its tree,
  `--queries` and the JSONL documents of `build`) stopped with a traceback that named neither. The files they write
  (`--out`, `--save-rows`, `build -o`, `--make`) are written whole or not at all, into a temp file renamed at the end,
  so a run that fails or is interrupted leaves the file that was there instead of half of one. No file gets the
  `NaN` / `Infinity` tokens, which are not JSON: a calibration file or a selfcheck reference with one is not written
  (the tool says where it is), `--save-rows` writes a probability the server did not return as `null` (`--from-rows`
  leaves that row out, as it did), the reports of `basal-agree`, `basal-loadtest` and `basal.ordercheck` write a
  value they have none for as `null`, and `basal-run` writes an answer with one (another server's) as an error line ([#160](https://github.com/rkinas/basal/pull/160)).
- **MCP tools `navigate` and `read_page`** (`basal-serve --mcp on --mcp-tree`, `basal-mcp --tree`): given a
  basal-navigate tree, the MCP server also searches it through the same queue. `navigate` takes the fields of a
  `basal-navigate search --queries` line (`query` or `turns`, `pin`, `extra`) and `k`, and returns the passages best
  first with their page and headings; `read_page` returns a node of the tree with its first 100 children and the
  passages under it (its text and theirs at most `max_chars`). `--mcp-navigate` / `--navigate` take `Navigator`'s
  settings as JSON; the tree and the settings are checked before a model loads, and a cancelled call sends no more
  requests. Without a tree the tools are `decide` and `decide_many`, as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **TypeScript client in Cloudflare Workers and browsers** (`basal-client`): a `fetch` given in the options was
  called as a method of the client, so the native `fetch` of Workers and browsers threw "Illegal invocation"
  (`new Basal({ fetch })`); it is now called as a plain function. The client no longer needs `AbortSignal.any` or
  `AbortSignal.timeout` (missing in Safari before 17.4 and Firefox before 124), and an attempt's timer ends with the
  attempt (Deno waited for it after a request the caller had aborted). Its tests run the client where Node's own
  globals throw, and under Deno and Bun when they are installed ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-navigate reads PDF documents** (`basal-navigate build`, `uv pip install "basal-engine[pdf]"`: pypdf 6.21.2,
  pure Python, BSD-3-Clause): each PDF page with text is a navigate page (`manual/p12`, `manual (p. 12)`) whose passages
  are its paragraphs under the PDF's outline headings, and with `--group-dirs` the PDF is the topic of its pages.
  A PDF is read in a separate process within limits, so a hostile file cannot take the build's memory or time:
  `--pdf-max-mb` (100), checked before the file is opened, `--pdf-max-pages` (2,000), `--pdf-seconds` (300), the text
  kept per page and per file, and the reader's memory on Linux; a file beyond one of the three options stops the build
  with that option to raise, one past the fixed text or memory limit with that limit. Pages without text (scanned) are
  left out and counted, and a character a broken font map gives that UTF-8 cannot hold (a lone surrogate) is read as
  U+FFFD. An encrypted PDF is read when it opens without a password. Without the extra, a PDF stops the build with the
  install line ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-navigate calibrate`: a calibrated cut-off for how many pages to open** (`basal-navigate`): fitted on your
  labelled queries (`{"query" | "turns", "pages" | "passages"}` per line), it sets at each level of the tree the score
  a branch needs to be opened, so that the page with the answer is opened with at least the probability given by
  `--coverage` on queries like them (split conformal per level, a union bound over the levels; a level with too few
  queries for the coverage stops the tool with the number it needs). It writes the levels for `basal-navigate search
  --levels @cutoff.json` and a report on held-out queries (coverage, pages opened, and the same for `--levels`); a
  cut-off fitted on another model stops the search unless `--force`, another tree or other settings warn. On a stub
  tree of 30 pages, `--coverage 0.9` opened 2.4 pages on average (held-out coverage 0.92) where `keep` 10 opened 10 ([#160](https://github.com/rkinas/basal/pull/160)).
- **Windows is checked on every change** (CI): the package is built and installed on Windows as an install from the
  release archive does it, `basal-serve` starts there and answers a request, and the tests of start-up, paths, API key
  files and file encodings run; on every change the built wheel is also checked to hold the whole package (the web
  pages and their fonts, the examples, the kernel configs) and every command ([#160](https://github.com/rkinas/basal/pull/160)).
- **A container image for `basal-serve`** (`Dockerfile`, NVIDIA GPUs): CUDA 12.8 with torch 2.11.0 and torchvision
  0.26.0, FlashAttention 3, flash-linear-attention 0.5.2 and `basal-engine[fp8,media]` of the release, the basal
  engine's modes (`fast`, `fp8`, `eager`, `--media on`) in one image:
  `docker build -t basal-serve https://github.com/rkinas/basal.git`, then
  `docker run --gpus all -p 8000:8000 -v basal-cache:/home/basal/.cache basal-serve --model <model>`. One volume keeps
  the downloaded models and the compiled code between containers, the server does not run as root, and a health check
  reads `GET /health` ([INSTALL](INSTALL.md#nvidia-gpu-in-a-container)) ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-interpolate on Windows refuses a shard path that starts with a slash** (`basal-interpolate`): in a model's
  `model.safetensors.index.json`, a shard path such as `/x.safetensors` or `\x.safetensors` has no drive, so it passed
  the check that keeps shards inside the model folder, and was read from the root of the folder's drive. It is now
  refused like an absolute path or one with `..`. Other systems are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **The package is now called `basal-engine`** (install lines, wheel): `uv pip install "basal-engine[fp8] @ ..."`,
  `pip install "basal-engine[finetune]"`. The import name stays `basal`, and every command (`basal-serve`,
  `basal-router`, ...) is unchanged. (The name `basal` on PyPI belongs to an unrelated package.) **Upgrading from
  2.x: uninstall `basal` first** (`uv pip uninstall basal`), then install `basal-engine`. Both packages hold the same
  `basal/` files: installed over 2.x they share them, and uninstalling `basal` afterwards deletes the files
  `basal-engine` needs, with uv and pip alike. `basal-serve`, `basal-router` and `basal-calibrate` say so at start
  when both are installed (`pip uninstall basal basal-engine`, then reinstall `basal-engine`) ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-engine and basal-sdk on PyPI, basal-client on npm, the basal-serve image on ghcr.io** (release): from 3.0.3
  each release is published from its tag. basal-engine and basal-sdk go to PyPI with trusted publishing (no stored
  token), basal-client to npm with provenance (each version linked to the run that built it), and the image to
  `ghcr.io/rkinas/basal-serve:<version>` (and `:3`). One workflow builds and checks all four, and a maintainer approves
  each upload. The image installs basal-sdk from the release's own archive (`clients/python`), so it never waits for
  PyPI. The installs from the release archive keep working ([#160](https://github.com/rkinas/basal/pull/160)).
- **TypeScript client: a request JSON cannot hold throws its own error** (`basal-client`): a state or field JSON
  cannot serialize (a circular object, a BigInt) failed inside the attempt, so it was taken for a network error:
  retried with `retries`, then answered by `failOpen` as an outage although no request was sent. The request is now
  serialized once, before the first attempt, and its `TypeError` reaches the caller: no request, no retry, no
  `failOpen`. The same holds for the JSON part of a request with `files` ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--response-cache-mb` answers a repeated multipart upload from the cache** (`basal-serve`): the cache keyed a
  request by its body bytes, and a `multipart/form-data` body holds a boundary the client picks at random for each
  request (httpx, fetch, and so the clients' `files=`), so the same upload never hit and each one filled the cache with
  another entry nobody could reach. A multipart request is now keyed by its parts as the server reads them: the
  `request` part as sent, and each media part's kind and bytes, not its boundary or file name. The same request sent
  again with another boundary is a hit; JSON requests are keyed as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--review-sample` draws a request by its id and its content** (`basal-serve`): the draw was a keyed hash of the
  request's id alone, and the response shows the mark, so a client could send a harmless probe until one id came back
  unmarked and then send every later request under it: none was ever sampled or marked. The draw now covers the id
  and the request's content (the sha256 of its state, questions, media and language), so a retry of the same request
  is drawn as its first try was, and the same id with other content is another draw. Which requests are drawn, and so
  which automated answers carry `"review": true`, changes with this release; answers without `--review-sample` do not
  change. SERVING.md now says what the sample still trusts a client with: one that sends a request again under new
  ids until its answer is unmarked keeps the answer it acts on out of review (every try is in the log) ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--review-sample` reaches `rank` questions** (`basal-serve`): a rank answer never carried `"review": true`, even
  at a sample rate of 1, since a request with a rank question returned before the draw; and the requests the rank
  question sends were drawn one by one and logged as unrelated requests of questions named `0`, `1`, ... A request is
  now drawn once: a drawn request's rank answer is marked like its other automated answers (an answer change under
  `--review-sample` only), and every request its rank question sends takes that draw. Their `--log-decisions` lines
  also say `"rank": {"question", "step", "chunk", "chunks"}`: the client's question, and `screen` (with the chunk's
  number and their count) or `choice` ([#160](https://github.com/rkinas/basal/pull/160)).
- **`extract` list fields: the lines of an invoice or an order** (`basal-serve`, `extract`, experimental): an extract
  schema could hold arrays of enum values only, so invoice lines and ordered products could not be read. An array of
  strings, numbers or objects (of text, number, enum and boolean fields) is now a list field, read with decisions as
  the other fields are, never generated: one yes / no per line of the state (is it an item?), then, for each line
  taken, a choice of each field's exact span in that line (or of its value, for enum and boolean fields). Each item
  is one line of the document and each value exact text of it, with character offsets; at most `maxItems` items
  (50 by default). It costs one decision per line of the state, then one per field of each item, in the same two
  rounds as the other fields; the worst case is counted against `--max-branches` before the run. Requests without
  list fields are built and answered as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **Shorter start-up of the CUDA graph engine** (`--mode fast`, `fast-nocompile`, `fp8`, `nvfp4`; the Llama-based
  basal-2.0 models): the warm-up ran every graph shape once before its capture; now only each graph family's first
  shapes run, in the same order (where torch.compile compiles), and the other shapes are captured directly. If a shape
  captured that way would compile after all, the start falls back to the warm-up of every shape, as before, and its
  start-up line says so. Answers are byte-identical for bf16 (plain and compact rows, `--compile-scope layer`,
  `--prefix-cache`, `fast-nocompile`) and the FP8 checkpoints, also after such a fall-back. On an RTX PRO 6000,
  `--mode fp8` (torchao) answers differ from one cold start to the next, with or without this change, and this
  change adds no difference beyond that (four cold starts compared); on an H100 its cold starts answer the same, with
  this change as without it. Graph warm-up from empty compile caches: RTX PRO 6000
  Blackwell, basal-2.0-mini 164 -> 150 s, with `--compile-scope layer` 37 -> 20 s, basal-2.0-4.5B 314 -> 279 s; H100
  (compact rows), basal-2.0-mini 269 -> 245 s, with `--compile-scope layer` 90 -> 74 s, basal-2.0-4.5B 498 -> 459 s;
  RTX 4060 Ti (the contributor's measurement), basal-2.0-mini 245 -> 171 s, basal-2.0-4.5B 530 -> 313 s, with
  `--compile-scope layer` 98.6 -> 22.2 s and 256.5 -> 33.5 s. basal-omni (Gemma 4, the two-way and dual models
  included), Qwen3.5 and `fast-exit` warm up every shape as before. Contributed by Miłosz Kucharski (@Butterski),
  [#107](https://github.com/rkinas/basal/pull/107).
- **`--compile-scope layer` stays opt-in** (`--mode fast`, the Llama-based basal-2.0 models): re-checked on more
  readouts, as promised in [#49](https://github.com/rkinas/basal/pull/49). Every start from empty compile caches, the
  identity check's synthetic items (single questions, five-question requests, long states) through the served engine,
  the layer scope against the whole-model compile: basal-2.0-mini, 4.5B and max on an H100 (its default compact rows;
  mini and 4.5B also with `--batches default`) and basal-2.0-mini and 4.5B on an RTX PRO 6000 Blackwell, 78,400
  readouts. Since 2.6.0 two cold starts of either scope give byte-identical readouts, so what differs is the scope
  alone: the same top answer on 98.5-99.4% of the 70,200 readouts the layer scope runs (per model and GPU), and 50
  changed where the whole-model compile's margin was 0.05 or more (up to 0.24, on basal-2.0-max). That misses the bar
  for a default (99%, and none at 0.05 or more). The shorter start-up holds: graph warm-up from empty caches,
  basal-2.0-mini 164 -> 37 s and basal-2.0-4.5B 314 -> 74 s on the RTX PRO 6000; on the H100, whose compact rows
  compile the whole model either way, 269 -> 90 s, 498 -> 169 s and basal-2.0-max 422 -> 147 s. `--help` and
  SERVING.md give the new numbers.
- **`--mode fp8` answers the same at every start on an H100, and starts sooner** (`--mode fp8`, torchao FP8 on the
  Llama-based basal-2.0 models). **This changes `--mode fp8` answers.** The compiler turned the quantisation of the
  down projection's input (the SiLU product, each row's maximum and the scale) into reduction kernels that it timed at
  the first start, keeping the faster block shape; the shape it kept changed the last bits, so every cold start
  answered a little differently (basal-2.0-mini: two starts agreed on 0 of 36 answers byte for byte and 16-24
  decisions changed, mostly the kept sentences of compress requests). Those kernels now take one block shape without
  timing: two cold starts on an H100 give the same answers byte for byte (36 of 36 served answers, and 11,200 of
  11,200 readouts, batched and one at a time), the start-up is shorter (basal-2.0-mini ready in about 600 s instead of
  1,050 s on an H100, 450 s instead of 700 s on an RTX PRO 6000), and requests are as fast as before (basal-2.0-mini
  on an H100, ~1.5k-token states: 65.9 decisions/s at one client and 67.8 at eight, against 65.4 and 68.1). On an RTX
  PRO 6000 Blackwell the starts still differed a little (up to 0.05, where they differed by up to 0.21), from a second
  cause, which 938 fixes. `--mode fast` (bf16) and the FP8 checkpoints are unchanged. How far `--mode fp8` decisions
  land from bf16 on basal-2.0-mini and the 4.5B is now in the quantisation guide: small models lose more ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--mode fp8` answers the same at every start on an RTX PRO 6000 too, and starts sooner** (`--mode fp8`, torchao
  FP8 on the Llama-based basal-2.0 models). **This changes `--mode fp8` answers again**, against 937's, on an H100 and
  for some RTX PRO 6000 starts. Setting up torchao's FP8 turned on a compiler setting for the whole process. That
  setting tries the neighbouring block shapes of each kernel at its first use and keeps the fastest. 937 had stopped
  this for the reduction kernels only. The element-wise kernels (the rotary embeddings, the FP8 cast of the SiLU
  product) kept whatever shapes each start happened to time, and on an RTX PRO 6000 those shapes changed the last
  bits. Each cold start of basal-2.0-mini landed in one of two answer sets: 4 of 36 served answers were identical
  between them, and probabilities moved by up to 0.05. basal now sets up torchao's FP8 without that setting, and its
  compiled forwards keep it off. On an RTX PRO 6000, cold starts now give the same answers byte for byte: 36 of 36
  served answers in two starts, and 11,200 of 11,200 readouts, batched and one at a time, in three. Those answers are
  one of the two former sets, so a start that used to land in the other set now answers differently. On an H100 the
  answers move once more (basal-2.0-mini: 4 of 36 served answers identical to 937's, probabilities up to 0.08 apart,
  12 decisions changed) and are again the same at every start (36 of 36). The start-up is shorter, because nothing is
  timed any more: basal-2.0-mini is ready in about 475 s instead of 560 s on an H100, and in 340 s instead of 445 s on
  an RTX PRO 6000. Requests are as fast as before (basal-2.0-mini on an H100, ~1.5k-token states: 68.0 decisions/s at
  one client and 68.6 at eight, against 67.5 and 67.8). `--mode fast` (bf16), `--mode nvfp4` and the FP8 checkpoints
  are unchanged. The quantisation guide gives the new agreement with bf16 ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--mode nvfp4` warms up every graph shape from the start** (`--mode nvfp4` on the Llama-based basal-2.0 models).
  3.0 captures most graph shapes without a warm-up call. Under NVFP4 the compiled forward compiles again at a longer
  shape, so every start hit that, printed that it fell back, and then warmed up every shape after all. NVFP4 now warms
  up every shape straight away, so its start skips the captures it used to drop, and the two fallback lines are gone.
  Answers are unchanged: this is the same start-up as the fallback. The quantisation guide now gives NVFP4's agreement
  with bf16 on basal-2.0-mini (RTX PRO 6000: 78.0% of decisions and 96.6% of choices, probabilities moved by up to
  0.16). NVFP4 stays experimental ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-serve --response-cache-mb`: the same request answered from memory** (`basal-serve`; off by default): a
  client that sent the same decision request again (a retry, a page reload, the same document asked by many users)
  had it decided again. With `--response-cache-mb MB`, a request whose path and body bytes were answered before
  (HTTP 200) gets the same response bytes again, without the engine, for `--response-cache-ttl` seconds (600 by
  default), the least recently used dropped first; the header `x-basal-cache` says `hit` or `miss`. The key covers
  the body as sent and the server's model, files, adapter, calibration and options, and with `--api-keys` the client's
  key, so clients of different keys never share an entry. Without `--api-keys` the cache is shared by every client,
  so a client can tell whether the same request was answered before: keep it off where clients must not learn about
  each other's requests. Errors are not kept, a hit writes the request's `--log-decisions` lines again, and
  `/metrics` counts hits, misses, entries, bytes and evictions. Without the option nothing changes ([#160](https://github.com/rkinas/basal/pull/160)).
- **`"trace": true`: why each question got its answer** (`basal-serve`): the response gains a `trace` object per
  question with its candidates, probabilities, the option chosen, the threshold `max_error` applied, the action
  (`answer`, `abstain`, `defer`, `act`, `select`, `skip`, `error`) and the reason in a sentence; the answers are the
  same bytes as without it ([#160](https://github.com/rkinas/basal/pull/160)).
- **Images and audio as files: `multipart/form-data` on `/v1/systemone`** (`basal-serve --media on`, `basal-router`):
  a request could carry its media only as base64 inside the JSON body, a third larger than the files and built in
  the client's memory. `/v1/systemone` and `/v1/basal` now also take `multipart/form-data`: a `request` part with the
  JSON request and one `media` part per image or clip, typed by its `Content-Type`. The parts become the same media
  items as base64, so the answer, `--max-body-mb`, the media limits and image checks (EXIF orientation,
  transparency, animated or multi-page images refused) and the decision log key are those of the same request in
  JSON. A malformed body answers 422 with the reason; `/v1/decisions` takes JSON only. basal-router passes such a
  request on as it came. JSON requests are read as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-serve --chat-classify on`: a gateway's "pick 1..n or 0" prompt answered by one decision**
  (`basal-serve`, `basal-router`; off by default): LLM gateways route, guard or tag text by asking a chat model to
  answer a numbered list with a number, a reply the model has to generate. `POST /v1/chat/completions` now
  takes that OpenAI chat request: the numbered list of the system or user messages becomes the options of one `choice`
  question over the last user message (0 for none when the prompt says so, or `"basal": {"none": true}`), and the reply
  is a chat completion whose message is the chosen number, with logprobs of the calibrated probabilities when asked.
  Streaming, `n` > 1, tools, other response formats, history and image parts are refused with OpenAI's error object,
  as is a prompt without such a list. basal-router passes it on to a replica ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-router --prefix-affinity` and `--state-holders`: a state goes where its beginning is cached**
  (`basal-router`; both off by default): the router sent each request by the hash of its whole state, so a growing
  agent trace or chat went to another replica at each turn, and a state passed on to a second replica under load was
  a state-cache miss there every time. `--prefix-affinity on` sends a state that begins with one answered before to
  the replica that answered it (256-character blocks with chained hashes, at most the first MiB of a state hashed and
  at most 13 of its blocks kept; the beginning must be at least as long as the rest); `--state-holders on` sends a
  state's later requests to the least loaded replica that already answered it. Both stay within `--load-factor`, remember
  only answered states and are counted in `/metrics`. On stub replicas with growing traces, the share of state text
  computed drops from 0.51 (4 replicas) to 0.17, a single replica's. Based on the prefix affinity proposed by Miłosz
  Kucharski (@Butterski), [#109](https://github.com/rkinas/basal/pull/109). Without the options the router routes as
  before.
- **`GET /v1/capabilities` reports what 3.0 added** (`basal-serve`, `basal.client`): it named the 2.8 features only,
  so a client could not find out that the server takes `"trace": true`, `"errors": "per_question"` or media as
  `multipart/form-data` parts, nor whether it has a response cache. `request` now lists `trace`, `errors` and
  `media_upload` (`base64`, and `multipart` on a server with media), and `limits.response_cache` gives
  `--response-cache-mb` and `--response-cache-ttl` (`{"max_bytes", "ttl_s"}`, null without the cache); the
  TypeScript client's `Capabilities` type has them ([#160](https://github.com/rkinas/basal/pull/160)).
- **`/v1/chat/completions` answers every error in OpenAI's shape** (`basal-serve --chat-classify on`, `basal-router`):
  the errors made before the route came in basal's `{"error": "...", "code": "..."}`, which an OpenAI client does
  not read: the 401 of `--api-keys`, the 413 of `--max-body-mb`, the 403 of the Host check, and basal-router's own 503
  (`--max-requests`, `--max-requests-per-key`, no replica ready), 502 and 504. They now carry OpenAI's error object
  there, as the route's own errors did, and so does the Host check's 403 and basal-router's 502 / 503 / 504 on
  `/v1/decisions`. The errors of the other routes are as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **Through basal-router, `GET /v1/capabilities` says what the router itself takes** (`basal-router`): it was a
  replica's answer as it came, so a client saw the replica's limits and none of the router's, which apply first. It
  now adds `"router"`: the replicas and how many are ready, `--max-requests`, `--max-requests-per-key`,
  `--max-body-mb`, whether `--api-keys` is on, `--replica-timeout`, `--load-factor`, `--prefix-affinity`,
  `--state-holders`, the cascade levels, the blend models, the fallback and the `--route` scripts, with no URL, path
  or key in it. `/v1/models` is the replica's as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **The Python and TypeScript clients take a 3.0 server's trace, errors per question and media files**
  (`basal.client`, `basal-client`): `decide` sent `"trace": true` but returned the answers without their trace, the
  one-question methods had no way to ask for it or for `"errors": "per_question"`, a question's error came back as an
  untyped answer, and media went only as base64 inside the JSON. Now `trace=True` (`{ trace: true }`) on `decide` and
  the question methods gives each answer its trace under `"trace"`; `errors="per_question"` answers a question the
  server cannot answer with a `QuestionError` in its place (in Python a dict with `.message` and `.code`, in
  TypeScript typed, told by `isQuestionError()`) while the others are answered; and `files=` sends images and audio
  as `multipart/form-data` parts (Python: paths, bytes or binary files; TypeScript: `Blob` or `File`), their type from
  the name or the first bytes, the same bytes again on a retry. The TypeScript `Capabilities` type has the router's
  part (`router`), and the Python `capabilities()` names the fields it returns. Without these options a call sends and
  returns what it did before ([#160](https://github.com/rkinas/basal/pull/160)).
- **`extract` list fields: how well they read, and what to use when exact items matter** (docs, `extract`,
  experimental): the docs described list fields without saying how often they get the items right. TASKS.md,
  QUESTION_TYPES.md and API.md now mark them experimental and give what was measured: on the 16 made-up invoices and
  orders of `tests/data/extract_line_items.jsonl`, basal-omni-1.0-mini (8 November 2026) took the right number of
  items for 7 of 18 lists, and got 11 of 54 items fully right and 43 of 138 fields of items. Accuracy depends on the
  model, so check list fields on your own documents; when the exact items matter, extract one item at a time (an
  extract without a list) or ask explicit questions ([#160](https://github.com/rkinas/basal/pull/160)).
- **Through basal-router, `"trace": true` explains the answer it returns** (`basal-router`): a cascade level, a blend
  or the fallback that replaced an answer kept the first replica's trace, so the response could answer `b` while its
  trace explained `a` with the first replica's probabilities, and a question that the router's `ask_if` over the final
  answers set to null kept an `answer` trace. Now an escalated answer has its level's trace, followed by why it was
  escalated; a blended answer and a fallback LLM's answer have their own options, probabilities and choice, with no
  threshold and a reason naming the models (a blend of several models and the LLM's answer are not calibrated); when
  no other model of a blend answered, the first replica's answer comes back unchanged with its own trace, noted as the
  only model of the blend that answered; a question the gates now skip has a `skip` trace, and one they now ask has
  the trace of its answer. Requests without `trace` are answered as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--batches compact` on torch 2.11 off Hopper** (`basal-serve --mode fast`, Llama models such as basal-2.0, sm80+
  GPUs): torch 2.11 (the version README and INSTALL install) refused compact rows (`this torch's varlen_attn has no
  enable_gqa`); they now call the FlashAttention op that torch's `varlen_attn` wraps, which takes grouped-query heads
  on 2.11 too, with the arguments 2.13's `varlen_attn` passes it. Opt-in as before: `--batches auto` (the default)
  still takes compact rows only where FlashAttention 3 runs, and the CUDA cascade of pass 2 still needs torch 2.13.
  Answers are unchanged wherever this ran before (one H100, `--mode fast`: basal-2.0-4.5B with `--batches auto` on
  torch 2.11 and with `auto` and `--batches compact` on 2.13, basal-2.0-mini with `--batches compact` on 2.13,
  byte-identical to 3.0's tree before the change). The compact half of
  [#101](https://github.com/rkinas/basal/pull/101) by Miłosz Kucharski (@Butterski).
- **The state cache on disk: `--state-cache-dir DIR`** (`basal-serve`, the CUDA graph engine with `--state-cache-gb`;
  models read one way, not Qwen3.5 yet; off unless given): every cached state is also kept as a file under DIR (up to
  `--state-cache-disk-gb` for all of DIR, default 20, least recently used out first) and read back when it is not in
  memory, an exact state or the longest stored prefix of a growing one, also after a restart. One server per DIR (a
  second waits up to 60 s, then serves without it). A state read from disk answers as one from the memory cache: on one H100,
  with basal-omni-1.0-mini at 16 and 8 bits and basal-2.0-4.5B, a restarted server's answers from disk were
  byte-identical to its memory hits (at 16 bits to computed states too), and growing conversations continued from
  disk to ones continued in memory. **DIR holds data derived from the prompts, among it their token ids, which give
  the prompt text back:** keep it on a local disk only the server's user can read, encrypted where prompts are
  sensitive; like the memory cache it is shared by every client of the server, and it is trusted like the model's
  files. Its directories are made 0700 and its files 0600; a DIR open to others, a symlink, or under a directory all
  users can write is refused (a group-writable one is named in a warning); a file is read only when it is this
  user's, of this model, version and settings, and passes its checks (its key, digests of its data, its shapes).
  Owners and modes on network filesystems are not covered. A write that fails (a full disk) is skipped with one line
  printed and never fails a request; to clear the cache, stop the server and delete DIR. With the tier on, the states
  waiting to be written take a pinned host buffer of 2 GiB. `/metrics` counts the files, loads, writes and refusals.
  Based on [#79](https://github.com/rkinas/basal/pull/79) by Paweł Kiszczak (@pawelkiszczak).
- **`basal-navigate search` says when its order shares no state** (3.0): with the default `--order state_first`
  against a server that keeps its states on disk (`--state-cache-dir`) it prints one line, since each query comes
  before its lists and no list is shared between queries; `--order candidates_first` shares them. The search itself
  is unchanged. `GET /v1/capabilities` reports the state cache (`state_cache`: its budget, and its disk tier's or
  null; null without `--state-cache-gb`). NAVIGATE.md now says what a search reuses from earlier ones (with
  `candidates_first`: the top level and identical frontiers) and SERVING.md when the disk tier pays off. **Reading
  a state back from disk costs about what computing it costs for states of a few thousand tokens on an H100:** with
  basal-omni-1.0-mini (`--state-cache-gb 40`), 8 navigate searches run again took 25.8 s from memory, but 48.3 s
  from disk after a restart against 45.4 s cold. The disk tier is meant for long states, slower GPUs and busy ones,
  and in bursts it drops writes (43% and 57% of them in two navigate runs) ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-serve refuses a model without a chat template at start-up** (3.0): every prompt is rendered with the
  model's chat template, so a model whose tokenizer has none (a base checkpoint, such as Gemma 4's) started and then
  answered every request with HTTP 500. It now stops at start-up, before any weights are downloaded or loaded, with
  one line naming the model and the fix: serve a checkpoint that ships a template (the instruction-tuned one), or
  `basal-attach MODEL --out DIR` (a plain template, or `--chat-template FILE`) and serve DIR ([#160](https://github.com/rkinas/basal/pull/160)).
- **A stalled engine call no longer wedges a server** (`basal-serve`, 3.0): `--stall-s auto`, the default, watches
  every engine call of both lanes. One that runs past 20 times its expected time (its prompt tokens at the measured
  speed), at least 300 s, prints every thread's stack once, fails its requests and those waiting with HTTP 503
  `ENGINE_STALLED` (`Retry-After: 5`), refuses new ones of its lane and answers `GET /health` 503 "stalled" until it
  ends, so a router sends the server nothing. Before, `/health` said "ok" and every request waited. `--stall-exit on`
  (set in the container image) then exits with status 70 so that a supervisor restarts the server. `--stall-s S`
  keeps its 2.8 meaning for `/health` and fails the call at the larger of S and the automatic limit; `--stall-s off`
  turns the watch off. `/metrics`: `basal_engine_stalls_total`. No answer changes ([#160](https://github.com/rkinas/basal/pull/160)).
- **Concurrent long requests no longer cost half the throughput** (`basal-serve --mode fast`, `--long-lane auto`, the
  default; it fixes 2.8): under load, 2.8 sent every request longer than `--long-tokens` (2,048) to the long lane,
  which reads one request at a time, uncompiled, while the main lane's graphs sat mostly idle. basal-omni-1.0-mini on
  reqs254 at 8 clients answered 19.6 decisions/s on an H100 (one client: 37.5) and 7.5 on an RTX PRO 6000 (31.0). Now
  `auto` keeps a long request that fits the main lane's graphs (8,192 tokens for basal-omni-1.0-mini; 3,072 for
  Gemma 4 31B, whose long requests mostly keep the long lane) in the main lane while no short request waits there, and
  `--scheduler` takes at most 4,096 long tokens per call (8,192 before): 33.7 decisions/s at 8 clients on the H100 (90%
  of one client) and 27.2 on the RTX PRO 6000 (88%). **The trade-off: a short request may wait behind one main-lane
  call of such a request.** At 8 clients a short single question waited 0.74 s median on the H100 (0.02 s before) and
  0.78 s on the RTX PRO 6000 (0.04 s); next to one client streaming 3k-7k-token states, 0.11 s median and 0.16 s p90
  on the H100 (0.02 s and 0.02 s before) and 0.19 s and 0.28 s on the RTX PRO 6000 (0.04 s and 0.05 s), while that
  client got 2.9 and 2.8 times as many answers. Documents beyond
  the graphs keep the long lane, as before. **`--long-lane eager`** keeps 2.8's rule: choose it where short requests
  must stay fastest next to long ones and the throughput of the long ones matters less. **Answers change:** under
  concurrency these long requests are now answered by the main lane's graphs, the path a single client gets, so their
  answers move in the last digits, closer to the one-client answers (compress text identical to the one-client
  answer for 14 of 18 requests against 6 of 18 before, RTX PRO 6000); answers of requests alone on the server are
  unchanged. 2.8 users can get the throughput now with `--long-lane off`, at the cost of short requests waiting behind
  long ones (median 0.02 s → 1.7 s at 8 clients on the H100) ([#160](https://github.com/rkinas/basal/pull/160)).
- **A long state no longer fails with 503 when the long lane runs out of GPU memory** (`basal-serve`, the CUDA
  graph engine with a long lane, `--long-lane auto` by default; it fixes 2.8): on Gemma 4 31B on an 80 GB H100, every
  33k-token state that came while other requests were in flight got 503 `OUT_OF_MEMORY` (18 of 18 at 8 clients). The
  long lane now hands such a request to the main lane, which computes the state in chunks as it does without the long
  lane, and stays on for the next ones; the first time is logged in one line. No answer of a request that was answered
  before changes. SERVING.md also says that which lane serves a long request can change its probabilities beyond
  rounding (up to 0.21 on the uncalibrated 31B), so evaluation runs that must be reproducible send their requests from
  one client or serve with `--deterministic` ([#160](https://github.com/rkinas/basal/pull/160)).
- **A dual model's prefix reading applies its own calibration file's thresholds** (`basal-serve`, dual models that
  ship `CALIBRATION[.<engine>].header.json`): a request of several questions took its temperatures from that file,
  but its `max_error` thresholds, `act` and `tool` limits, `coverage` sets, fitted fallback thresholds, task
  thresholds and `"trace"` from the main file. They now all come from the file of the reading the request took, as
  the prefix reading's own file was documented to be used. **Answers change** for such requests with `max_error`,
  `coverage`, `act`, `tool`, a `multi` question with a fitted fallback, or a task: `abstain`, the answer set, the
  action, the selected labels and `automated` follow the prefix file's certificates (with a prefix threshold of 0.95
  and a main one of 0.4, a confidence of 0.5 now abstains). Probabilities do not change, nor does a request of one
  question, nor a model without that file ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-calibrate` refits about 14 times faster** (`basal-calibrate`, also `--from-rows`): the leave-one-family-out
  ECE gate fits the temperatures again for every family it leaves out, and each fit computed every FIT decision's NLL
  at all 241 grid temperatures. Each decision's NLLs are now computed once per run and reused by those fits. The
  grid, the padding to the most options and the order of every sum are unchanged, so the means are the same bit for
  bit: the same temperatures (an equal minimum still takes the lowest temperature), gates and calibration file. A
  10,606-decision refit over 78 families on an Apple M4 Pro: 87 -> 6 s ([#160](https://github.com/rkinas/basal/pull/160)).
- **The README shows an answer, with every option's probability** (docs): the quick start showed a request but not
  what comes back, so a client could read `choice` and `confidence` and miss that every `choice`, `noul` and `score`
  answer also lists `probabilities` for every option (the runner-up and its margin). The README now shows the
  answers of its example, and [API.md](API.md#response) says that `confidence = probabilities[choice]` and that
  a rule such as "accept when the top answer has at least 0.9" is `confidence >= 0.9`. Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-omni on the Mac's GPU: one request per engine call** (`--mode eager` and `mps` on Apple Silicon,
  basal-omni / Gemma 4): requests in flight together were batched into one engine call. On the Apple GPU that bought
  no throughput, and its larger forwards grew the GPU memory PyTorch keeps cached: on a 24 GB Mac with
  basal-omni-1.0-mini in bf16, 31 requests 4 at a time took 6-11x as long as one at a time, swapping. Each engine call
  now takes one request's prompts only, so the server holds the GPU memory of one request at a time (on a 12-layer
  copy of the model, 8.8 GB at 4 in flight as at 1, instead of 10.1 GB), and requests in flight together are answered
  as each is alone, byte for byte (before, batching moved 13-18 of 31 answers by up to 0.013, differently from run to
  run). It is also faster there: 31 requests 4 at a time in 6.7 s instead of 8.5 s; four long requests sent at once
  take 3.9-4.0x one alone, as before; four short six-question ones 3.7x instead of 3.2x. A request alone is answered as
  before, byte for byte. The MLX engine (the default on Apple Silicon) and the other models of `--mode mps` batch as
  before ([#160](https://github.com/rkinas/basal/pull/160)).
- **The Mac docs match today's MLX measurements** (docs, `--mode mlx`, basal-omni): measured on an Apple M4 Pro (24
  GB), 8 Nov 2026, basal 3.0 development tree. HARDWARE.md has a table for basal-omni-1.0-mini's `-MLX` port and
  basal-omni-pico: memory, `basal-bench` latency, 81 requests of the backend parity set one at a time and 4 in flight,
  and agreement with CUDA (mini: 0.997 of 660 decisions with CUDA float32's top answer, pico: all). INSTALL.md names
  the basal-omni `-MLX` ports and pico's bf16 repository with their memory (8.4 GB, 3.8 GB); OMNI.md's examples and port
  table add the mini `-MLX` port, the one for a 24 GB Mac; the `--mlx-forward` and pico timings are today's; PORTS.md
  gives memory per model; and the docs say that MLX gains no throughput from concurrent requests, whose answers move
  slightly unless `--deterministic` is on. Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-export-gguf` converts basal-omni-pico (Qwen3.5) to a GGUF llama.cpp loads** (`basal-export-gguf`,
  `basal-serve --mode gguf`): pico's `config.json` declares a multi-token-prediction layer its weights do not have, and
  llama.cpp's converter (since its MTP export) wrote that layer from the config alone: 25 blocks for 24 layers, and
  llama.cpp refused the file ("tensor 'blk.24.attn_norm.weight' not found"). The export now passes the converter's
  `--no-mtp` for a model whose config declares such layers (basal reads no MTP head), refuses with "update llama.cpp"
  when the converter has no such option, and checks that the written file has as many blocks as the model has layers.
  The file's `general.name` is the model's (the repository's name for a Hugging Face snapshot), not the snapshot's hash.
  The shipped `-GGUF` files and `--gguf` / `--systemone` on them are unchanged. `basal-serve --mode gguf` without a
  `CALIBRATION.gguf.json` next to the model says at start that it applies `CALIBRATION.json` (fitted on bf16
  readouts), and the ready line names the calibration file in every mode. Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **GGUF docs for basal-omni** (docs, `--mode gguf`): INSTALL.md no longer says that basal-omni-1.0 has no FP8, GGUF
  or MLX ports; GGUF.md lists the basal-omni `-GGUF` repositories (mini, max, pico) with their `CALIBRATION.gguf.json`
  and says that `basal-export-gguf` converts basal-omni too; PORTS.md has a table for basal-omni-1.0-mini's and
  basal-omni-pico's GGUF files on an Apple M4 Pro (24 GB, 8 Nov 2026, basal 3.0 development tree): `Q8_0` agrees with
  CUDA (mini: every top answer of CUDA float32's on 660 decisions, pico: all but one near-tie), pico's `Q4_K_M` falls
  below the gate's agreement as mini's does, so use `Q8_0`; and on a Mac pico runs about 10x faster through MLX than
  through GGUF. Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **The presets' thresholds are hand-picked, and the docs say so** (`preset`, `guard`, `route`; docs): no preset comes
  with certified thresholds in 3.0, for any model. The guard policies' `act_at` / `review_at` and `route`'s
  `min_confidence` are hand-picked defaults, not certified for a model. For a certified decision, pass `max_error`,
  which uses the model's calibration (`certified` in `GET /v1/models`), and check it on your own labelled data.
  [SERVING.md](SERVING.md#guardrails-and-routing-25) ([#160](https://github.com/rkinas/basal/pull/160)).
- **The decision log as calibration input, and an audit sample** (`basal-serve --log-decisions`, `--log-requests`,
  `--review-sample`): so that decisions people review in production can be turned into labels for `basal-calibrate`.
  - Every `--log-decisions` line gains, after the fields of before:
    - `request_id` (the request's `X-Request-Id`, or the one basal-serve generated), and `id` and `group` (the
      request body's own, null when it has none);
    - `serving` (`model`, `revision`, `adapter`, `mode`, `layout`, `orders`, and `calibration_sha256`, the sha256 of
      the calibration file the server applies, null without one);
    - per question `review_p`, the probability that the decision went to a person: 1 deferred, else the sample's
      rate, 0 without one;
    - on a line written again for a `--response-cache-mb` hit, the hit's own `request_id` and `"cache": "hit"`.

    The log file is created 0600, and an existing one is made 0600.
  - `--log-requests` (off by default) also stores each request body (`request`). The log then holds every state in
    plain text, in most uses personal data. Images and audio are stored as each file's sha256 and size, not its
    bytes.
  - `--review-sample P` (off by default) marks `"review": true` on the automated answers of a uniform sample of
    requests at rate P, drawn by a keyed hash of the request's id; the key is random at start unless
    `--review-secret FILE` gives it. Its line adds `"review_sample": {"p", "in"}`. It is refused with
    `--response-cache-mb`.

  Without the new options no answer changes. The idea and its design are by Dariusz Koryto (@dkoryto),
  [#57](https://github.com/rkinas/basal/issues/57) ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-feedback`: reviewed production decisions as basal-calibrate input** (new tool): `basal-feedback
  decisions.jsonl labels.jsonl -o labelled.jsonl` joins basal-serve's decision log (`--log-decisions` with
  `--log-requests` and `--review-sample`) with your reviewers' labels (`{"id", "gold": {question: answer}}` per line).
  It writes the labelled requests that `basal-calibrate` reads, so the fit and the certificate are unchanged. It keeps
  only the audit sample: labels of deferred decisions alone would describe the uncertain tail, not the errors among
  the accepted decisions a threshold certifies. It also keeps only one serving configuration (`--serving latest |
  most | all`) and one line per request (response-cache hits and repeats out). It matches a label by the request's
  `X-Request-Id` or the body's `id`, merges the labels of one request whichever id they use (a question they answer
  differently is left out), and counts what it leaves out. The idea and its design are by Dariusz Koryto
  (@dkoryto), [#57](https://github.com/rkinas/basal/issues/57) ([#160](https://github.com/rkinas/basal/pull/160)).
- **The Python client is its own package, `basal-sdk`** (import `basal_sdk`): `pip install basal-sdk` installs the
  client, its preset question sets and the agent-framework adapters with httpx as the only dependency (no torch, no
  model), for an application that only calls a server: `from basal_sdk import Basal`. `basal-engine` installs it at
  its own version, and there `basal.client`, `basal.presets` and `basal.adapters` are the same modules as
  `basal_sdk.client`, `basal_sdk.presets` and `basal_sdk.adapters`, so code written for 2.x
  (`from basal.client import Basal`) runs unchanged. From a clone, `uv pip install -e .` installs the client from the
  clone too; with pip, name both: `pip install -e ./clients/python -e .` ([#160](https://github.com/rkinas/basal/pull/160)).
- **Upgrading from 2.x, on one page** (docs): [UPGRADING.md](UPGRADING.md) says what an operator and an integrator
  check when they move to 3.0. It covers the two packages (uninstall `basal` before installing `basal-engine`; the
  client alone is `basal-sdk`), the limits and checks of 2.8 and 3.0 (`--max-requests`, `--max-prompt-mb`, the
  loopback Host check, basal-router's own bound, `--stall-s auto`), `--long-lane auto`'s 3.0 rule and `eager`, every
  answer that changes, dual models' readings and calibration files, and the new flags, commands and endpoints. It
  also covers the clients' timeouts and retries, and a checklist for each role. The README's first section is now
  what is new in 3.0 ([#160](https://github.com/rkinas/basal/pull/160)).
- **The TypeScript client imports in Safari before 16.4** (`basal-client`): its language guess (`langOf`, which the
  presets use) built a pattern with a lookbehind when the module loaded, which those versions do not have, so
  `import "basal-client"` threw a SyntaxError there and the whole client failed. The guess now uses no lookbehind and
  gives the same languages as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **TypeScript types that match what the server sends** (`basal-client`): a `multi` answer's `threshold` is optional,
  since the server sends it only with objective `threshold` (the default; `f1`, `iou` and `exact` answers carry
  `objective` and `expected_score`). `Health` has the long lane's counts (`long`) and room for a newer server's fields ([#160](https://github.com/rkinas/basal/pull/160)).
- **FP8 for Qwen3.5 models with vLLM, experimental** (`--mode vllm`, docs): the CUDA graph engine has no FP8 for
  Qwen3.5 (Gated DeltaNet) models such as basal-omni-pico. vLLM serves them in Qwen's own block-FP8 format, the
  format of Qwen's FP8 releases. [QUANTIZATION.md](QUANTIZATION.md#qwen35-in-block-fp8-with-vllm-experimental-30)
  gives a short script that writes the port from a bf16 checkpoint on the CPU, and how to fit the port's own
  calibration. It also has what we measured on a development 4B checkpoint on an H100 against the same checkpoint
  in bf16 under vLLM. The port saves memory: the weights take 4.7 instead of 7.9 GiB. It is not faster at 4B: 12-27%
  slower at 1 to 4 clients with FlashInfer's kernel and 8-18% slower with DeepGEMM's, and level or a little faster at
  8 clients. It changes more decisions: the top answer on 1.4% of them. At the 5% target it automates 1.57 points
  fewer `noul` decisions, and at 1% the error of the `noul` decisions it automates rises from 0.36% to 1.02%.
  Keeping every `down_proj` in bf16 does not recover that, and it costs 0.93 accuracy points on agent-action
  questions. So it is not for decisions that must match bf16. The section also covers what to
  check before serving it. vLLM picks its FP8 kernel by the machine, and FlashInfer's can stop the start-up
  (`VLLM_DISABLED_KERNELS` takes DeepGEMM's). DeepGEMM needs nvcc 12.9 or newer. basal's state cache does not run
  with `--mode vllm`. The restored heading "basal-1.5: the ModelOpt checkpoints" brings back the target of the links
  to it ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-omni and Qwen3.5 compile without timing any kernel** (the compiled modes of basal-omni (Gemma 4) and Qwen3.5
  models, `--mode fp8` / `--mode int8` on basal-omni, and the FP8 checkpoints' input cast). Their compiled functions
  timed the block shapes of their element-wise kernels at each start's first launch and kept that start's own picks;
  only the Llama forwards had this switched off. Now nothing is timed, as for the Llama forwards. On the sets measured
  this is a precaution, not an answer change: basal-omni-1.0-mini and basal-omni-pico (Qwen3.5) in `--mode fast`
  answer byte for byte as before (the gate's standard requests and four rank requests over 10k-14k-token states, two
  cold starts of each on an RTX PRO 6000), and already gave the same answers at every start. A dual model's long rank
  requests vary less from one start to the next: one of four still moves (probabilities up to 0.005 apart), where two
  moved (up to 0.019). Speed and start-up are unchanged (RTX PRO 6000, the gate's requests at one and eight clients,
  questions/s before and after: basal-omni-1.0-mini 31.4 and 31.4, 12.5 and 12.5; basal-omni-pico 81 and 85
  (run-to-run noise), 89.1 and 89.2). Qwen3.5's fla kernels have recorded configs for the H100 80GB HBM3 and the RTX
  PRO 6000 Blackwell Max-Q only: on other GPUs the first start times them and keeps its picks in `~/.cache/basal/fla`,
  so starts there with a fresh cache can answer differently ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-fold-temperature` folds Qwen3.5 correctly, its calibration holds for the folded model, and every
  temperature is folded.** Three fixes to the folded checkpoint and its CALIBRATION files:
  - Qwen3.5's final norm scales by 1 + its weight, so folding divided the wrong quantity and a folded basal-omni-pico
    gave other probabilities. The folded weight is now (1 + w) / T - 1 there, and w / T for Llama and Gemma 4 as
    before. A decoder whose norm the tool does not know is refused instead of folded by a guess.
  - The folded calibration kept the source model's content identity, so `--strict-calibration` refused it on the
    folded model, and without it the calibration's thresholds were dropped as mismatched. It now records the folded
    model's own files, and keeps the source's identity as provenance (`folded_from_identity`).
  - A question type the calibration has no temperature for takes 1, and the folded file kept that 1 instead of 1 / T,
    so such questions (a noul question when only choice was calibrated, for example) came out at another temperature.
    Every type now gets its temperature divided by T. The types that only had the default are listed as
    `temperature_defaulted`, so they still don't count as fitted temperatures ([#160](https://github.com/rkinas/basal/pull/160)).
- **A stalled main-lane call no longer leaves the long lane waiting** (the CUDA graph engine with its long lane and
  `--stall-s`, both on by default). When a stalled engine call's requests and those queued behind it were failed, the
  queued ones stayed counted as main-lane work. Once the stall ended, every long-lane call waited at its slice
  boundaries for a main-lane call to finish, and a long request alone on the server hung until the stall watcher
  failed it too (with `--stall-exit on`, the server exited a second time). The failed entries are now dropped from
  that count ([#160](https://github.com/rkinas/basal/pull/160)).
- **Media requests are covered by the stall watch and the engine-call metrics** (`--media on`, with `--stall-s`,
  which is on by default). The engine calls of requests with images or audio ran outside the watch, so a hung media
  forward wedged the server as before 3.0: `/health` answered "ok" and every later media request waited. A media call
  is now watched from when it starts. Past its limit, its request and the media requests waiting behind it get 503
  `ENGINE_STALLED`, `/health` answers 503, new media requests are refused until the call ends, and `--stall-exit on`
  exits the server. Media calls now also count in `basal_engine_calls_total`, `basal_engine_seconds_total` and
  `basal_engine_call_running_seconds` ([#160](https://github.com/rkinas/basal/pull/160)).
- **A long first request on a slow engine is no longer taken for a stall** (`--stall-s auto`, the default, on
  engines other than the CUDA graph engine, such as CPU `--mode eager`, `gguf`, `llamacpp` and `ollama`). Before any
  engine call had ended, the stall watch expected every engine to read 30,000 tokens/s, the CUDA graph engine's speed.
  A 15k-30k-token first request on a CPU therefore ran past the 300 s floor: it got 503 `ENGINE_STALLED`, a stack dump
  and `/health` 503, although it was only slow. Until its first call ends, such an engine is now expected at 20 tokens
  per second, and that first call's measured speed then takes over. The CUDA graph engine is unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **A dedicated engine for Bielik / Llama models** (`--llama-graph on`, opt-in; `--mode fast`, `fp8` and `int8`):
  a pure-Triton CUDA graph forward that reads a request of several questions over its shared state in one pass, with
  fused layer kernels, last-layer readout slicing, lossless merged FP8 for ModelOpt `-FP8` checkpoints, and 128×128
  block FP8 / INT8 weights (`--fp8-scaling block`, `--mode int8`, `--quant-load cpu`). It reads two-way Llama models
  (`basal.json` `"two_way"`). The default, `--llama-graph off`, answers as before. The engine has its own label
  (`llamagraph`, `llamagraph.fp8`, `llamagraph.int8`) and its own calibration file (`CALIBRATION.llamagraph*.json`):
  served with another engine's file, its answers are marked `"calibration": "unvalidated"`, and `GET /v1/models`
  says why in `calibration_warning`. On an H100, against `--llama-graph off` on the same Bielik weights: top-1
  agreement of 1.000 in bf16 on the bundled decisions, a 5× to 17× faster cold start and 2.1× to 3.1× the throughput ([#160](https://github.com/rkinas/basal/pull/160)).
- **Metal kernels for Bielik / Llama models on Apple Silicon** (`--mode mlx --mlx-forward metal`, opt-in): fused
  projections and layer kernels, shared-prefix attention without copies, and two-way reading (`basal.json`
  `"two_way"`). The engine has its own calibration file (`CALIBRATION.mlx.metal.json`), which `basal-calibrate` fits;
  served with another engine's file, its answers are marked `"calibration": "unvalidated"`. The default MLX forward is
  unchanged. On a 48 GB Apple M4 Pro: 14% to 33% higher batched throughput, and state-cache hits up to 1.68× faster ([#160](https://github.com/rkinas/basal/pull/160)).
- **Looped models (VarLoop, preview)** (`--mode fast`, `fp8`, `int8` and `eager`; checkpoints with a `varloop.json`):
  a looped checkpoint runs its middle layers more than once for each read, with learned gates between the passes.
  `--varloop-passes T` sets the number of passes (otherwise the model's own default, from 1 to its `max_passes`).
  `--varloop-exit-tau τ` stops after the first pass when that pass is already confident (off by default). Each pass
  keeps its own keys and values, and two-way reading works as for the base model. Both settings are in
  `GET /v1/models` (`varloop_passes`, `varloop_exit_tau`) and in the decision-rules signature. Models without a
  `varloop.json` are served as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **An `extract` list item with one candidate span no longer copies it into every field** (list fields,
  experimental; **answers change**): when an item's line had only one candidate span, each text or number field of
  the item took that span with confidence 1, without asking whether the line holds the field. A line `Apple` in a
  list of `{"name", "serial_number"}` objects gave `"serial_number": "Apple"`. Each such field is now asked as on any
  other line: the span, or "not stated". Answers change for items of object lists whose line has one candidate span:
  a field the line does not hold is now null, and a field's `confidence` and `span_probability` are its decision's
  probability instead of 1. Such a line costs one more second-round decision per text or number field, within the
  `--max-branches` count made before the run. Lists of plain strings or numbers, and lines with several candidate
  spans, are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-navigate calibrate` goes on when the server's scores move between its passes**: each level searches the
  FIT queries again from the top, and a warm `--state-cache-gb` server can score the same query slightly
  differently than in the last pass. An answer branch that sat at a level's cut-off could then be pruned on the next
  pass, and the run stopped with an internal "cannot happen" error after hundreds of requests, without a cut-off
  file. Such a query now counts as lost at the level above, as a new query would be, and the level below is fitted
  on the other queries. The report and the cut-off file give each level's `lost` count, and the summary line on
  stderr names it ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-navigate --levels @FILE` reads a file saved on Windows**: a levels or cut-off file saved by Notepad (a
  UTF-8 BOM) or PowerShell 5's `>` (UTF-16) was refused, while the tree and the labels are read in these encodings
  since 2.6. It is now read the same way ([#160](https://github.com/rkinas/basal/pull/160)).
- **`basal-navigate` says what is wrong with an input instead of a traceback**: `--levels` given as an object
  (`'{"keep": 3}'`) or with a level that is not an object, `--per-page` that is not JSON or not a list of
  `[rank, n]` pairs, a `--queries` line without `query` or `turns`, and a hand-edited cut-off file without its
  `levels` crashed with a Python traceback. Each now stops with one line naming the input, the level or the
  `--queries` file and line, and what it must be (a level's `keep` a whole number of at least 1, its `min_p` a
  number). In a `--queries` line `"pin": null` and `"extra": null` now mean none, and a `pin` or `extra` that is not a
  list of node ids is refused instead of being read one character at a time ([#160](https://github.com/rkinas/basal/pull/160)).
- **An `extract` list field over a blank state answers 422, not 500**: a state with no text line (`"\n\n"`, spaces,
  an empty page after OCR) passed the "text is empty" check, so a request whose only question was a list field
  reached the engine with no decision to make and failed with HTTP 500. A list or text field over such a state is
  now refused as over an empty one (422, "taken from the state's text, which is empty"). Beside other questions, a
  list field there answered an empty list and a text field gave a confusing "1 options" 422; both now get the same
  422. Enum and boolean fields over a blank state are asked as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--mode ollama` answers `extract` text and list fields over longer documents** (**answers change** on Ollama):
  a text field's "which line" choice had one option per line up to 254 lines, so a document of more than 19 lines
  was refused with HTTP 422 ("26 options, but OllamaBackend reads at most 20"), although the field works with its
  lines grouped. The questions basal builds for a task now keep within the engine's option cap: a text field groups
  the lines into at most 19 regions, and its spans and a list item's spans are capped the same. A `rank` question
  whose `top` is above 20 is refused before any of its requests runs, instead of after them. On Ollama, requests that
  were refused are now answered, and a value can change where a line's candidate spans are now made to fit 19 (runs
  of fewer words on a line of many words). On other engines nothing changes ([#160](https://github.com/rkinas/basal/pull/160)).
- **`compress` refuses a negative `min_keep`** (422): `"min_keep": -1` kept every unit but the least probable one,
  the opposite of a minimum. `min_keep` must now be at least 0. It is still read as a whole number as in 2.8 (`2.0`
  and `"2"` are 2), and `true` / `false` or a value that is no number (`"x"`, a list) now get a one-line 422 (`true`
  was taken as 1) ([#160](https://github.com/rkinas/basal/pull/160)).
- **An `extract` request's `early_exit` holds for its second round too** (`--mode fast-exit`; **answers change**):
  the span decisions of text fields and the item decisions of list fields left out the request's `early_exit`, so
  they were read at the server's default policy, slower than asked and at another readout than the first round. They
  now use the request's policy. Answers change only for `extract` requests with `early_exit` and a text or list
  field, on a fast-exit server; other servers refuse `early_exit`, and requests without it are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **The decision log's `review_p` and the review marks follow deferred task and `act` answers** (`basal-serve`):
  `review_p` is 1 for a decision basal-serve deferred, but a task answer's `automated` is a map per `max_error`
  target, written after the log line, and an `act` that picks its defer action without `max_error` has no
  `deferred` flag, so both were logged at the `--review-sample` rate. Now a task's decisions take their task
  answer's disposition, deferred when its `automated` is false at one target and true at none (any claim or field
  so for `verify` and `extract`), and an `act` whose action is its defer action is deferred with or without
  `max_error`. A task answer without a task certificate (`automated` null at every target, as on most models) is
  not deferred: basal-serve sends it to no one and its client decides, so it is logged at the rate and marked when
  drawn. The same rule decides the `"review": true` marks of a drawn request: deferred answers no longer get one (an
  answer change under `--review-sample` only) ([#160](https://github.com/rkinas/basal/pull/160)).
- **A dual model's prefix calibration is part of the decision log's serving configuration** (`basal-serve`,
  `basal-feedback`): a dual model's requests of several questions take the temperatures and thresholds of its prefix
  reading's file (`CALIBRATION[.<engine>].<layout>.json`), but a log line's `serving` named the main file only, so
  lines served under two different prefix files (the same request automated by one, deferred by the other) were one
  configuration to `basal-feedback --serving`. A dual model's lines now also have `dual_reading` and
  `prefix_calibration_sha256` (null when the main file serves both readings); other models' lines keep the fields of
  before. The response cache's key covers the prefix file too ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--log-requests` names the right file for every media encoding the server takes** (`basal-serve`): a logged
  request's images and audio are kept as `{"type", "sha256", "bytes"}` of each file, but the digest decoded the base64
  itself, without the request's rules: for URL-safe or unpadded base64 it hashed other bytes (the `-` and `_`
  dropped), and for a `DATA:` URL (upper case) it decoded the prefix too, so the line's `sha256` and `bytes` did not
  identify the file. The digest now decodes as the request does (a data: URL in any case, wrapped lines, the URL-safe
  alphabet, missing padding) ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--chat-classify` reads "0 for none" from whole words only** (`basal-serve`): the words that mark a prompt's "0
  means none" were matched inside other words ("other" in "mother", "inn" in "beginning" and "Innovation", "none" in
  "nonetheless", "brak" in "brake"), so a prompt with a lone 0 nearby got a "0" option the gateway never defined, and
  the gateway could get an answer outside its 1..n. They are now whole words, the Polish ones by their forms ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--chat-classify` takes `"n": null`** (`basal-serve`): OpenAI reads an explicit null as the default, but the
  endpoint refused it with `400 n must be 1`, so clients that write unset fields as null were refused. Null is now
  the default (1); any other value but 1 is still refused ([#160](https://github.com/rkinas/basal/pull/160)).
- **`--chat-classify` refuses a user message with several numbered lists** (`basal-serve`): without a list in the
  system messages, the first numbered list of the user message was the options, and the user message is also the
  text to classify: a template that put the text before its categories took the customer's own "1. ... 2. ..." lines
  as the options, deterministically. When the system messages hold no list, a user message with two or more lists is
  now refused (HTTP 400, `param` `messages`) instead of read by its first one; API.md says to put the options in a
  system message, where a list in the text is never read as options, and names the case still taken (a user message
  whose only list is the text's own) ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-mcp says why a call failed when the server does not answer** (the stdio bridge): past `--timeout` (60 s),
  the agent saw only `Error executing tool decide: `, as httpx's timeouts have no message. The tool call now fails
  with "the basal server at URL did not answer within 60.0 s (basal-mcp --timeout; ReadTimeout)", and a server that
  cannot be reached with the connection error and its type, so the agent (or its user) can raise `--timeout` or start
  the server ([#160](https://github.com/rkinas/basal/pull/160)).
- **basal-serve says at start when the host has no C compiler** (`--mode fast`, `fast-exit`, `fp8`, `nvfp4`, `int8`,
  `strix`, and Qwen3.5 models in the CUDA graph engine, on Linux): Triton builds the launcher of its kernels with a C
  compiler, so on a host without one (a minimal Ubuntu, a slim container) the start failed inside Triton, after the
  model had downloaded and loaded. `basal-serve` and `basal-prepare` now refuse such a start first, in one line:
  install `gcc` and `libc6-dev`, or, without root, `ziglang` with `CC` set to a script that runs
  `python -m ziglang cc`. `CC` must name one program, as Triton runs it without a shell. INSTALL.md and UPGRADING.md
  say what the CUDA graph engine needs. Answers are unchanged ([#160](https://github.com/rkinas/basal/pull/160)).
- **Qwen3.5 models take less GPU memory in the CUDA graph engine** (`--mode fast`, `fast-nocompile`; answer-neutral):
  the branch pass gathered every layer's root keys, values and recurrent states for its rows before the first layer,
  and a captured graph's memory pool kept them all for the whole pass. Each layer now gathers its own when it runs.
  Answers are byte-identical and the speed is unchanged. basal-omni-pico on an RTX PRO 6000 Blackwell Max-Q: 1.7 GiB
  less GPU memory in use at start-up (8.8 → 7.1 GiB) and under 8 clients (9.0 → 7.3 GiB) ([#160](https://github.com/rkinas/basal/pull/160)).
- **Fix: block FP8 and int8 on an H100 run at their GEMM's speed** (`--mode fp8`, `--mode int8`; basal-omni-1.0-ultra;
  answer-neutral): one projection's compiled layer passed the block GEMM its input width as a symbol, and the Triton
  kernel compiled for it read its operands one byte at a time, about 25x slower than the other projections' kernels at
  1,000 rows and more. The kernel now addresses its rows as multiples of 128 wherever the width is one (every weight
  these modes hold), so it loads 16 bytes at a time whatever Triton knows of the width. Ultra on an H100 without
  flashinfer, one question over a ~1.5k-token state, requests/s at 1 / 8 clients: block FP8 5.3 / 5.2 and int8
  5.2 / 5.1, both 2.3 / 2.4 before (bf16 6.1 / 5.9); the answers are byte-identical. QUANTIZATION.md's H100 speed for
  block FP8 (1.35x bf16) was not what the documented install gives. It now gives the speed with the documented install
  and with flashinfer's SM90 kernel (7.7 / 7.5 requests/s), and how to install flashinfer without replacing torch ([#160](https://github.com/rkinas/basal/pull/160)).
- **FP8 for Qwen3.5 models in the fast engine** (`--mode fp8`, new; **a new FP8 mode for Qwen3.5, with bf16 answers
  unchanged**): the CUDA graph engine quantises a Qwen3.5 model's projections as it loads it. There are two layouts:
  - **row** (`--fp8-scaling row`, the default for Qwen3.5): one scale per weight row and per token, one cuBLAS FP8
    GEMM;
  - **block** (`--fp8-scaling block`): basal-omni's 128 x 128 weight blocks and 128-feature activation tiles.

  What is quantised:
  - in FP8: the attention's q / k / v and o_proj, Gated DeltaNet's input projections (qkv, z) and output projection,
    and the MLP, as in Qwen's own FP8 checkpoints;
  - as loaded: Gated DeltaNet's small b and a projections, the first and the last two layers (`--fp8-bf16-layers`),
    the embeddings, the norms, the convolution, the recurrent state and the readout.

  Which shapes are served:
  - Plain `--mode fp8` serves only the model shapes that kept the paired accuracy check against bf16, each mode with
    its own calibration (listed in QUANTIZATION.md), and needs the model's own `CALIBRATION.fp8.json` (or
    `--calibration`). Other shapes are refused in one line, before any weight is read.
  - `--fp8-experimental on` serves another shape anyway. One start-up warning gives the trade-off measured at that
    shape: speed, accepted answers and development-slice accuracy against bf16, or that none was measured. The
    model's own `CALIBRATION.fp8.json` is still needed. `/v1/capabilities` then names the mode `fp8 (experimental)`.

  The state cache, the prefix cache and the long lane work as in bf16. A server in bf16 (`--mode fast`) builds the same
  graphs and gives the same answers as before ([#160](https://github.com/rkinas/basal/pull/160)).
- **A long request no longer starves under a full queue** (`basal-serve`, `--long-lane`): both lanes queue their
  work on the GPU in order, so under constant short traffic each long-lane layer waited behind the main lane's engine
  calls queued before it, and a long request advanced about one layer per main-lane call. Gemma 4 31B on an RTX PRO
  6000 at 32 clients: 29 of 1,000 requests waited 300 to 596 s (a client with the usual 300 s timeout saw them fail)
  while the others were answered in about 2 s, with no error on the server. Once a long-lane request has waited 30 s,
  its lane's call now holds the GPU until it ends: it stops giving way between layers, and the main lane starts no
  engine call meanwhile, its running calls finishing first. Short requests keep their order and wait at most for that
  call. Answers do not change: each lane computes as before ([#160](https://github.com/rkinas/basal/pull/160)).

# What is new in basal 2.8.1

Released 15 November 2026. One fix, for the `-FP8` checkpoints: if you serve an `-FP8` model with basal 2.8.0, please
update. Every other start answers as in 2.8.0, byte for byte (checked on an H100 and on an RTX PRO 6000 Blackwell
with basal-omni-1.0-mini in `--mode fast`, `--mode eager` and with `--media on`, basal-omni-1.0-mini-FP8,
basal-omni-pico and basal-2.0-mini-FP8 in `--mode fast`, and basal-2.0-4.5B).

- **The `-FP8` checkpoints are refused by the modes that cannot read them** (`--mode eager`, `mps`, `mlx`, `strix`,
  `tpu`). basal 2.8.0 loaded an NVIDIA ModelOpt FP8 checkpoint in `--mode eager` and `--mode mps` without its scales
  and served wrong answers with no error; the log showed only a warning from transformers ("Unknown quantization
  type, got modelopt"). On basal-omni-1.0-mini-FP8 in `--mode eager`, 24 of 68 answers on a test set kept the top
  answer of the bf16 model.
  - **Which checkpoints:** every public `-FP8` repository: basal-omni-1.0-mini-FP8, -ultra-FP8 and -max-FP8,
    basal-2.0-mini-FP8, -4.5B-FP8 and -max-FP8, and the basal-1.5 and basal-1.0 `-FP8` checkpoints.
  - **Who got it without asking:** without `--mode`, basal-omni's `-FP8` checkpoints ran in `eager` on every NVIDIA
    GPU except Hopper (H100, H200) with the `flash_attn_3` package and Blackwell workstation GPUs (RTX PRO 6000,
    RTX 50xx): for example A100, A10, L4, L40S, RTX 6000 Ada, RTX 30xx and 40xx, and B200. On a machine without a GPU
    every `-FP8` checkpoint ran in `eager`, and on Apple Silicon without mlx in `mps`.
  - **Now:** such a start stops at once, before any weights download, with a message naming `--mode fast` (it reads
    the FP8 layers on a CUDA GPU) or `--mode vllm`, or the bf16 model. Without `--mode`, a machine whose default
    would be one of those modes stops the same way. The `-NVFP4` checkpoints, which failed to load outside
    `--mode vllm`, get the same message.
  - `--mode fast`, `fp8` and `vllm` serve the `-FP8` checkpoints as before, and every other start answers as in 2.8.0 ([#148](https://github.com/rkinas/basal/pull/148)).

# What is new in basal 2.8.0

Released 8 November 2026. Bug fixes and the groundwork for 3.0, with contributions from Dariusz Koryto, Rafal
Wiktorowicz (NovaraX), Miłosz Kucharski and Marcin Brzeżański. Answers to valid requests are byte-identical to 2.6.0
(checked on an H100 and on an RTX PRO 6000 Blackwell with basal-omni-1.0-mini in `--mode fast`, `--mode eager` and
with `--media on`, basal-omni-1.0-mini-FP8, basal-omni-pico and basal-2.0-mini-FP8 in `--mode fast`, and
basal-2.0-4.5B and basal-omni-1.0-mini with `--state-cache-bits 8`). Two defaults change: the long lane is on
(`--long-lane auto`) while other requests are in flight, and basal-omni-pico started without `--mode` on an RTX PRO
6000 Blackwell (SM120) runs `--mode fast`. A request alone on the server is still answered by the main lane, byte for
byte.

- **Less host work per request** (`basal-serve`; answers unchanged): with `--state-cache-gb`, the state's end in tokens
  is found from the ids the request's first prompt already has, tokenizing only the state's last line again (2.5.4
  tokenized the prompt and its prefix whole on every request); the prefix trie of a request's prompts and the CUDA
  cascade's index arrays are built without Python loops over tokens. CPU: one question over 1.5k tokens with the
  state cache 3.1 -> 1.75 ms of host time, five over 6k 10.8 -> 4.8 ms; the trie of a 300-sentence compress 17.7 ->
  8.5 ms. Contributed by Miłosz Kucharski (@Butterski), [#100](https://github.com/rkinas/basal/pull/100).
- **`--state-cache-bits 8` quantises the layers of one shape together** (`basal-serve`; answers unchanged): a cached
  state was quantised and every hit dequantised layer by layer, 16-18 kernels per tensor (basal-2.0-4.5B: 3,180
  operations per store and lookup); the layers of one shape now go through one call per 16 MB, with every layer's
  codes and scales as before (179 operations for a 1.5k-token state). RTX 4090, basal-2.0-mini, 104 requests: 5.11 ->
  4.52 s storing their states, 2.64 -> 2.13 s reading them back; answers bit-identical. On an RTX PRO 6000 one store /
  read of a 1.5k-token basal-2.0-4.5B state takes 1.3 / 0.5 ms instead of 11.3 / 6.4 ms, and a long state's store
  (30k tokens, or basal-omni's 39k) takes the time and GPU memory it took before. Contributed by Miłosz Kucharski
  (@Butterski), [#110](https://github.com/rkinas/basal/pull/110).
- **`basal-calibrate --keep-shipped TYPE`** (`basal-calibrate`): a question type keeps the compared file's temperature
  and thresholds together instead of being fitted, for a type your labels do not certify at a `max_error` the shipped
  file did (a fitted file would defer all its answers). The kept thresholds are marked `"kept": "shipped"`, measured
  on your FIT and CERT split, and listed in `fitted_on.kept_shipped`, with the compared file named in
  `fitted_on.kept_shipped_from`. The warning for an uncertified type names the option. A kept threshold that your
  decisions refute is withdrawn, as a fitted one is. A pooled-only threshold (a file without per-type ones) and a file
  of another engine are refused, and so are the base model's thresholds under `--adapter`, also with `--url` to a
  server started with `--adapter` and in the `--from-rows` refit of such a run. Contributed by Dariusz Koryto
  (@dkoryto),
  [#113](https://github.com/rkinas/basal/pull/113).
- **Qwen3.5 defaults to `fast` on SM120** with importable FLA. Validated on RTX 5060 Ti 16 GB under native Windows:
  the synthetic agreement gate passed, and median throughput across three workloads was 2.46x–8.64x Eager. A
  Qwen3.5 model such as basal-omni-pico started without `--mode` on an SM120 GPU (RTX 50 series, RTX PRO 6000
  Blackwell) now answers as `--mode fast` does there, no longer as `--mode eager`; a start that gives `--mode`, and
  every other GPU (sm121 GB10 among them), answers as before. Contributed by Marcin Brzeżański (@marcinbrzezanski),
  [#114](https://github.com/rkinas/basal/pull/114).
- **One code readout for every torch engine** (`--mode eager`, `fast`, `fast-exit`, `strix`, `basal-finetune`): the
  fp32 rows of the option codes, the head's bias and the final logit soft cap once, one masked softmax and one copy
  to the host. `--mode fast-exit` now applies the soft cap it skipped (its answers on soft-capped models change);
  eager and graph engine answers are unchanged (eager reads each prompt alone, as before, with one copy to the host). The
  long-shape warm-up of `--mode fast` runs after the one-forward limit is measured, so it warms the path long
  requests take. [#138](https://github.com/rkinas/basal/pull/138).
- **One rule for what a derived model keeps of its source** (`basal-finetune`, `basal-fuse-adapter`,
  `basal-interpolate`, `basal-export-gguf --systemone`): the tools that write a model with other weights now leave
  out the same files, those fitted to the source weights (NVFP4 activation scales, evidence head, early-exit heads,
  thinking folder) and those describing it (model card, manifest, checksums). `basal-fuse-adapter` no longer copies
  the base model's card and manifest; `basal-interpolate` no longer copies the manifest or half of `exit_heads/`
  (its thresholds without the heads, which were trained on the source's hidden states). Calibrations as before:
  dropped by fine-tuning and fusing, kept by interpolation as a starting point.
  [#138](https://github.com/rkinas/basal/pull/138).
- **TypeScript client: 429, 502 and 504 are retryable** (`basal-client`): `retryable` is also true for HTTP 429, 502
  and 504, which a proxy or a router in front of `basal-serve` answers.
  [#138](https://github.com/rkinas/basal/pull/138).
- **TypeScript client: types of rank questions, router fallback answers and the usage block** (`basal-client`):
  `RankQuestion` / `RankAnswer` (a rank question did not compile); a choice answered by basal-router's `--fallback`
  is a `FallbackChoiceAnswer` (`answered_by: "fallback"`, `probabilities` and `confidence` may be `null`), so
  `AnswerOf["choice"]` and `choice()` return `ChoiceAnswer | FallbackChoiceAnswer`; `calibration` may be `"text"`
  (media); answers may carry the router's `level` and `model`; `usage` is always there (`full.usage.skipped`
  compiles), `usage.truncated` is the object the server sends (it was declared a boolean), with `usage.media`; the
  response may carry `fallback`. Code that reads `confidence` of a choice answer as a `number` must now narrow it
  first (`answered_by !== "fallback"`). [#138](https://github.com/rkinas/basal/pull/138).
- **TypeScript client: `langOf` as the Python presets' language guess** (`basal-client`): the Python fix for short
  Polish lines typed without diacritics (#97) was not in the TypeScript client, so `preset("nie dziala logowanie")`
  was worded in English from TypeScript and in Polish from Python. `langOf` now counts the same signs as
  `basal.presets.lang_of`; `scripts/ts_presets.py` writes `src/presets.ts` and the shared test fixture (371 language
  cases, every counted word among them) from `basal/presets.py`, and a Python test fails when they drift.
  [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-run`, `basal-loadtest` and `basal-calibrate --url` work with a server started with `--api-keys`**
  (`basal-run`, `basal-loadtest`, `basal-calibrate`): they had no way to send a key; `--api-key KEY` (or
  `BASAL_API_KEY`) is sent as `Authorization: Bearer`, and a missing or refused key stops the tool with a message
  that says so (it wrote an error per line, ended in a traceback, or reported that no server answers).
  [#138](https://github.com/rkinas/basal/pull/138).
- **CI tests uv.lock's versions; a nightly run tests the newest** (CI): the Linux and TypeScript jobs installed the
  newest dependency versions on every run (macOS used `uv.lock`), so a dependency release could fail a pull request
  that changed nothing; every gate job now installs `uv.lock`'s versions, and `nightly.yml` tests the newest versions
  `pyproject.toml` allows every night. [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-bench --identity --quant nvfp4` on basal-omni** (`basal-bench --identity`): the identity gate built the
  engine without the calibrated input amax, so basal-omni in NVFP4 was refused before the check started. It reads
  the model folder's `NVFP4_AMAX.json` as basal-serve does, or `--nvfp4-amax FILE`.
  [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-selfcheck --api-key`** (`basal-selfcheck`): the check sent no API key, so against a basal-serve started
  with `--api-keys` it stopped at its first request with HTTP 401. `--api-key` (default `$BASAL_API_KEY`) is sent as
  `Authorization: Bearer` with every request, also with `--make-reference`.
  [#138](https://github.com/rkinas/basal/pull/138).
- **A thought answer keeps the request's contracts** (`basal-serve --think auto`, experimental): readout 2's answer
  dropped the `abstain` / `answer_set` a question asked for with `max_error` / `coverage` (a confident answer without
  its safety fields when readout 2 has no calibration); it now carries them under readout 2's calibration (without
  one: `abstain: true`, the set of every option). `ask_if` now reads the answers after thinking, so a question is
  skipped by the answer the request gets, not the one before; and a request with images or audio no longer thinks
  (readout 2 read its text only). [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-router` keeps `ask_if` consistent through the cascade, the blend and the fallback** (`basal-router
  --escalate`, `--blend`, `--fallback`): a question asked again kept its `ask_if` / `depends_on`, so a replica refused
  the sub-request when the question it names was not asked again (a 422, and nothing was escalated or blended), and a
  replaced answer left its gated questions as the first replica had decided them (a child of a parent that changed
  from `a` to `b` stayed answered under `ask_if: {"parent": ["a"]}`). The questions asked again now go without their
  gates, and the router applies `ask_if` to the final answers: a question whose gate now fails is `null` and in
  `usage.skipped`, one whose gate now passes is asked of the first replica and goes through the same levels. When that
  call fails, the request fails with its status and error, as basal-serve fails a request when one of its engine calls
  fails. [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-serve --max-body-mb` and `--max-branches`: a request's size is bounded before any work** (`basal-serve`):
  a request body of any size was read whole and every question and label rendered before a limit applied; a body
  over `--max-body-mb` (default 256 MiB: the largest media request, 8 items of 20 MB, is about 214 MB in base64) now
  answers 413 (`PAYLOAD_TOO_LARGE`) before it is read whole, also when it is sent without a length, and a request with
  more than `--max-branches` branches (default 4,096; a question counts 1, a `multi` question or a tool set one per
  label, as `usage.branches` counts them) answers 422 before it is rendered. Requests within the defaults are answered
  as before. [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-router --replica-timeout S`** (`basal-router`): a replica that accepted a request and never answered held
  the client and the router's in-flight count forever; with `--replica-timeout` such a call ends after S seconds with a
  504 (an escalation level or a blend model that times out leaves the previous answers, as one that is down). The
  replica stays in rotation: one slow call says nothing about the next. Off by default, as before; connecting to a
  replica now fails after 10 s (a 504), and the replica then leaves the rotation until it answers its health check
  again, instead of waiting for the system's TCP timeout. [#138](https://github.com/rkinas/basal/pull/138).
- **`act` with `max_error` and no defer action is refused before the run** (`basal-serve`): API.md asks for a `defer`
  / `human` action (or `defer_action`) with `max_error`, but the request was refused (422, the whole response lost)
  only when a decision was below its threshold and answered 200 otherwise; it is now refused before the engine runs,
  whatever the confidence, and so is a `defer_action` that names no row of `costs` (it was returned as the action).
  [#138](https://github.com/rkinas/basal/pull/138).
- **`basal-router` serves `POST /v1/decisions`** (`basal-router`): OpenAI SDK clients of the Decisions API got a 404
  from the router; the route now goes to a replica, routed by the request's `input` as a state is (with the client's
  key), and its response comes back as the replica gave it. The cascade, the blend and the fallback, which read basal
  answers, apply to `/v1/systemone` and `/v1/basal` only. [#138](https://github.com/rkinas/basal/pull/138).
- **The Python client tells a key error and a starting server from the rest** (`basal.client`): a 401 / 403 was a
  `ServerError`, the 503 of a server still loading its model an `OutOfMemory`, and an OpenAI-style error body
  (`--error-format openai`, `/v1/decisions`) came back as the text of a dict. They are now `AuthError` (a `ServerError`) and
  `NotReady` (an `OutOfMemory`, retried the same way), so existing `except` clauses still catch them, and the message
  is the error's own text (`"<type>: <message>"`). [#138](https://github.com/rkinas/basal/pull/138).
- **A lone surrogate in a request answers 422** (`basal-serve`): a string with an unpaired `\ud800`-`\udfff` escape
  (valid JSON, but no Unicode text) in the state, a question name, its instructions or an option failed with HTTP 500
  from the tokenizer or the answer's UTF-8; it is now refused before the engine runs (400 on `/v1/decisions`), an
  escaped pair such as an emoji is read as before, and `--ui full` shows such a kept request instead of failing. A
  lone surrogate in a field the server does not read (an unknown key, an `id`) is refused too: such a request was
  answered before.
  [#138](https://github.com/rkinas/basal/pull/138).
- **Every request is admitted before any work** (`basal-serve`): the checks of a request that need no engine work now
  run in one place before the facts, media decoding, rendering and the queue, for `/v1/systemone`, `/v1/basal`,
  `/v1/decisions` and the MCP tools alike. A string with a lone surrogate (`"\udead"`) failed in the tokenizer with a
  500, a NaN or an infinity among a question's options failed the response with a 500 after the engine's run, a
  `/v1/decisions` body nested several hundred levels deep failed with a 500, and evidence on a `multi` question or
  on a model without an evidence head was refused only after the run; each now answers 422 (400 on
  `/v1/decisions`) before it. Task questions (`verify` claims, `extract` fields) count toward `--max-branches` as the
  questions they expand to, a rank request with an invalid other question runs none of its rank requests, and a
  wrong `lang` or `layout` is refused before the facts are computed or the media decoded. Objects and arrays may nest
  256 levels. Valid requests are answered as before. [#138](https://github.com/rkinas/basal/pull/138).
- **basal-router reads a request once, and never fails on a body it cannot read** (`basal-router`): the router parsed
  the body again for routing, `--route` and every cascade, blend, fallback and `ask_if` step, and a body nested
  beyond the JSON parser (`RecursionError`) or a state with a lone surrogate (`"\udead"`) failed in the router with a
  500. The body is now read once; one it cannot read as a request goes to a replica as it came, whose own 422 the
  client gets. `--route` names each distinct character of the state once (the same script as before, in a fraction
  of the time on long states). basal-serve and basal-router share one module of request helpers (`basal/request.py`:
  the body read, the option texts, the JSON text of a state), and `/v1/systemone` and `/v1/decisions` one handler.
  Answers and routing are unchanged. [#138](https://github.com/rkinas/basal/pull/138).
- **The think pass reads the questions as the first readout read them** (`basal-serve --think auto`, experimental):
  readout 2 rebuilt every question from the request and, with `"facts": "auto"`, computed the facts block a second
  time (seconds on a long state); it now takes the questions the first readout read, facts included, from the
  request's own pass. Answers are unchanged. [#138](https://github.com/rkinas/basal/pull/138).
- **A bounded server under load** (`basal-serve`): requests in flight were unbounded, a request could wait for ever
  behind a stalled engine, a request whose prompts held gigabytes of text (a long state times thousands of labels and
  two option orders) was rendered and tokenized whole, and that work held the event loop, so `/health` and every other
  client waited. Now `--max-requests N` (1,024 by default) answers a request beyond N in flight with 503
  (`OVERLOADED`, `Retry-After: 1`; the Python client's `NotReady`, retried) before its body is read, and a request
  admitted keeps its place from the read of its body to its answer;
  `--request-timeout S` (off by default) answers 504 (`TIMEOUT`) and drops the request's queued work;
  `--max-prompt-mb` (512 by default) refuses with 422, before anything is rendered, a request whose prompts would
  hold more text; and the prompts of a request holding over 64 KiB of text are rendered and tokenized in a thread of
  their own, while the event loop answers. A server decided in process under several event loops (a test, a tool
  calling `asyncio.run` more than once) no longer waits for ever when a request's preparation yields before its queue
  entry. Answers are unchanged. [#138](https://github.com/rkinas/basal/pull/138).
- **basal-router bounds a request body, and `--ui full` the requests it keeps** (`basal-router`, `basal-serve --ui
  full`): the router read every request body whole, of any size; it now answers 413 (`PAYLOAD_TOO_LARGE`) above
  `--max-body-mb` (256 MiB by default, basal-serve's limit) before reading it. `--ui full` kept the last 200 requests'
  bodies and answers whatever their size (200 bodies at the 256 MiB limit are 50 GB); it now keeps at most 256 MiB of
  them as sent, the oldest dropped first and the newest always kept. It keeps a body's bytes and parses them when the
  page shows the request: the parsed body could take about 19 times its bytes in memory.
  [#138](https://github.com/rkinas/basal/pull/138).
- **Engine liveness in `/health` and `/metrics`** (`basal-serve`, `basal-router`): a hung engine call left `/health`
  at 200, so a router kept sending the replica requests that waited for ever, and `/metrics` gave one total of request
  time. With `--stall-s S` (off by default) `GET /health` answers 503 `{"status": "stalled"}` while an engine call of
  the main lane has run longer than S seconds, and basal-router sends that replica nothing until it answers 200
  again; `/metrics` adds the time requests waited for the engine (`basal_queue_wait_seconds_total`), the time and
  number of engine calls (`basal_engine_seconds_total`, `basal_engine_calls_total`), and how long the oldest running
  call and the oldest waiting request have taken so far. [#138](https://github.com/rkinas/basal/pull/138).
- **Every option basal-serve refuses is refused before the model is downloaded** (`basal-serve`): `--media on`,
  `--ple-offload on` and `--eager-attn` with a mode that does not take them were refused only after the model was
  resolved, which downloads its weights; basal-serve's option checks that need no model now run in one function
  (`serve_options`) before anything is read, and are tested without weights or a GPU.
  [#138](https://github.com/rkinas/basal/pull/138).
- **`/metrics` tells the client's errors from the server's** (`basal-serve`): `basal_request_errors_total{code=...}`
  counts the failed requests by error code (`INVALID_REQUEST`, `OVERLOADED`, `TIMEOUT`, `OUT_OF_MEMORY`,
  `INTERNAL_ERROR`), so an alert on server errors no longer fires on invalid requests.
  [#138](https://github.com/rkinas/basal/pull/138).
- **The CUDA graph engine's option checks run before the weights are downloaded** (`basal-serve --mode fast`, `fp8`,
  `int8`, `nvfp4`): a combination the engine refuses for the model (`--compile-scope layer` on basal-omni, a
  quantisation the model does not take, `--batches compact` without its kernel, ...) was found only after the model's
  weights were downloaded, with a traceback; basal-serve now runs the engine's checks on the model's configuration
  first and exits with the reason. [#138](https://github.com/rkinas/basal/pull/138).
- **Long requests are prepared off the event loop** (`basal-serve`): a request whose prompts hold over 64 KiB of
  text is rendered and tokenized in a worker thread while the event loop answers other clients and `/health` (the
  option codes of a long prompt are read at its end since 2.5.4). Answers are unchanged.
  [#138](https://github.com/rkinas/basal/pull/138).
- **basal-serve warns when a model's own calibration was fitted on another model** (`basal-serve`,
  `basal-interpolate`): a merged model served the `CALIBRATION*.json` that basal-interpolate copied from a source
  checkpoint as its own, without a word; a file in the model's folder that basal-interpolate copied (and no
  basal-calibrate run replaced), or that basal-calibrate fitted on another model or on a revision with other model
  files (a commit to the card alone keeps it, as for `--calibration`), now gives a start-up warning, and
  `--strict-calibration` refuses it. The file is still served as it is.
  [#138](https://github.com/rkinas/basal/pull/138).
- **A loopback server answers only its own host** (`basal-serve`, `basal-router`): a server bound to 127.0.0.1 without
  `--api-keys` answered any request that reached the port, so a web page could reach it through DNS rebinding (its
  own name pointed at 127.0.0.1) and read `/ui/request/<id>` or call the decision routes. Such a server now answers
  only requests whose `Host` names a loopback host and that no other site's page sent, others with 403 before they
  are read; `--allowed-hosts` widens the list (`*` turns the check off). A reverse proxy on the same machine that
  keeps the public `Host` (nginx `proxy_set_header Host $host`) needs `--allowed-hosts <that name>`; basal-router,
  bound to 127.0.0.1 by default, checks the same way. GET and HEAD of `/health` and `/health/` stay open, as with
  `--api-keys`, for probes that send a host of their own. Servers bound to the network or with `--api-keys` are
  unchanged. [#138](https://github.com/rkinas/basal/pull/138).
- **Two kept behaviours are now documented and pinned** (`basal-serve`): a `multi` question whose `min` is above its
  `max` returns the `min` most probable labels (as since 1.5), and the think pass's second readout reads the
  canonical prompt layout, as its weights and `CALIBRATION.think.json` were made, also when the first readout serves
  another layout (said at start-up). [#138](https://github.com/rkinas/basal/pull/138).
- **`extract` keeps large integers exact** (task type `extract`, all modes): every number went through a float, so
  9007199254740993 came back as 9007199254740992. Integers are now parsed exactly; a number beyond a float's range is
  still "not a number" (the field reports the error and is never automated). `basal-calibrate` compares integer fields
  exactly.
  [#138](https://github.com/rkinas/basal/pull/138).
- **`extract` keeps property names and enum values apart from its own identifiers** (task type `extract`): a property
  named `customer.name` came back nested as `customer` → `name` (and `a` next to `a.b` raised an error, HTTP 500);
  enum values `1` and `"1"` were one option, and a value `"__missing__"` read as "not stated". `data` now follows the
  property names as given, a schema where a dotted name and a nested object give the same path is refused (422), and
  enum values that would read the same are keyed by their JSON form and come back with their type. Schemas without
  such names or values keep their option keys and answers. `basal-calibrate` reads the gold of such fields the same way.
  [#138](https://github.com/rkinas/basal/pull/138).
- **`extract` reads a Polish thousands dot** (task type `extract`, all modes): "2.500 zł" came back as 2.5 while the
  helper facts read it as 2500, and the field could still be automated. In a Polish question a single dot before
  exactly three digits is now a thousands dot (an English question keeps 2.5), and a comma or dot followed by a space
  ends the number ("1, 2" is 1, not 1.2; "Rok 2024, 10 osób" is 2024, not 2024.1). `basal-calibrate` reads a number
  given as text in the gold of a field the same way. [#138](https://github.com/rkinas/basal/pull/138).
- **"N dni temu" helper facts are deduplicated and capped** (`facts: "auto"`): every occurrence added a fact line, so
  a state repeating "2 dni temu" two hundred times got two hundred identical lines in its prompt. Each N now gives one
  line, and at most three (`MAX_DURATIONS`, as for durations). A state with more than three such values, or repeated
  ones, gets a shorter prompt, which can move its probabilities. [#138](https://github.com/rkinas/basal/pull/138).
- **A threshold the held-out CERT decisions refute is withdrawn** (`basal-calibrate`, decision types and tasks): a
  threshold certified on FIT was written whatever CERT showed, even 100 errors in 100 accepted CERT decisions. When
  CERT's errors at the threshold put the one-sided 95% lower bound of the error above the target, the type or task now
  gets no threshold at that target (`"refuted"` keeps the FIT one, the reason names CERT's errors). A threshold that
  holds is withdrawn at most 5% of the time; CERT too small to confirm a threshold still only adds a note.
  [#138](https://github.com/rkinas/basal/pull/138).
- **Decisions whose errors go together count as fewer independent ones in the bound** (`basal-calibrate`, decision
  types and tasks): the Clopper-Pearson bound counted every claim of a document, or every field of a form, as an
  independent decision, so a task with 70 FIT documents × 30 claims at a mean error just above the target was
  certified in 15-20% of runs instead of at most 5%. The correlation of the errors within groups (ICC) is now
  estimated on FIT and the accepted decisions and errors are divided by the design effect 1 + (m − 1) ICC (5-7% in
  the same simulations: an approximation, since the ICC is estimated from the same decisions).
  One decision per group, or errors that do not go together, change nothing; the report gives `icc` and
  `design_effect` per type and task, and the CERT figures and the CERT refutation use the same discount.
  [#138](https://github.com/rkinas/basal/pull/138).
- **The long lane is on by default** (basal-serve, the CUDA graph engine: `fast`, `fast-nocompile`, `fp8`, `nvfp4`):
  `--long-lane` takes `auto` (the new default), `on` and `off`. Without the long lane, one long state made every
  short request wait for its whole engine call. On a GB10 (basal-2.0-4.5B, 32k-token states every 3 s and two short
  requests a second), short p50 was 23.4 s instead of 0.33 s with `--long-lane on`. On an RTX PRO 6000 Blackwell
  (basal-omni-1.0-mini, 60k-token states every 3 s), short p50 went from 3.9 s to 0.17 s. Long requests pay for it:
  under that stream their p50 went from 3.3 s to 21 s, since the long lane reads one long state at a time,
  uncompiled and yielding to the short batches. `auto` gives a long request
  (over `--long-tokens`, 2,048) the long lane only while another request is in flight. A request alone on the
  server, as every request of a sequential client, is answered by the main lane, so **its answer is the one 2.7
  gives, byte for byte**. `usage.lane` appears only when a request took the long lane. `auto` has no long lane for
  two-way models, `--lanes`, `--deterministic`, or Qwen3.5 without `--long-lane-gdn on`. If its engine call fails,
  its requests and later long ones go to the main lane, and the error is logged once. `--long-lane off` keeps 2.7's
  behaviour. `--long-lane-gdn on` without `--long-lane on` is accepted now, and refused only with `off`. Reported by
  Dariusz Koryto (@dkoryto), [#130](https://github.com/rkinas/basal/issues/130) ([#138](https://github.com/rkinas/basal/pull/138)).
- **basal-run resumes an interrupted run** (`basal-run`): the same command, run again, goes on from `<output>.part`
  instead of starting again. Its answers are kept and only the lines after them are sent, so a run of tens of hours
  loses no more than the lines in flight when it stopped. A line cut short by the interruption, and errors written
  after the last answer, are sent again. `<output>.part.json` records the input file (size and sha256), the options
  that make the requests (`--preset`, `--lang`, `--early-exit`) and the server's `GET /v1/models`. A `.part` of
  another input, other options or another server is refused, and `--restart` replaces it. `--concurrency` may differ.
  Before, the command started again and replaced the `.part` ([#138](https://github.com/rkinas/basal/pull/138)).
- **basal-run stops when the server stops answering** (`basal-run`): after `--stop-after` (16) lines in a row that
  the server did not answer (a connection error, or HTTP 502, 503 or 504), the run exits with the reason. Before, it
  failed every remaining line in seconds and renamed `<output>.part` to `<output>` as if done, so there was nothing
  to resume. Those lines are not written, so the same command, run once the server is back, goes on from the last
  answer. Fewer such lines between answers are error lines, as before; `--stop-after 0` keeps the old behaviour ([#138](https://github.com/rkinas/basal/pull/138)).
- **`GET /health` and `/metrics` show the long lane apart** (basal-serve with a long lane, the default on the CUDA
  graph engine): `/health` adds `"long": {"running", "queued"}`, the requests whose work is in a long-lane engine
  call or waiting in its queue, and `/metrics` adds `basal_lane_requests_waiting{lane="main"|"long"}` and
  `basal_lane_requests_running{lane=...}`. A load balancer can then see the main lane free while only long states
  run. `running`, `queued`, `basal_requests_waiting` and `basal_requests_running` are unchanged (both lanes
  together), and a server without a long lane reports nothing new. Suggested by Dariusz Koryto (@dkoryto),
  [#130](https://github.com/rkinas/basal/issues/130) ([#138](https://github.com/rkinas/basal/pull/138)).
- **A prepared start reads and writes only its own compile cache** (`--prepared`, the default `auto`). Kernels that
  torch launches statically kept the paths of the machine that prepared them. A start therefore looked for their
  autotune results in the builder's Inductor cache (`/tmp/basal-prepare/.cache/...` for the directories shipped with
  the models), took another cache's picks when they were there, and wrote its own there. Where that directory was
  absent, the start created it. Where it was read-only, or another user's, the start failed with a `PermissionError`.
  Those kernels now take the prepared results in the start's own cache, as every other loaded kernel does. The answers
  are the same; on an RTX PRO 6000 with basal-omni-pico, every start gave the same answers byte for byte, before and
  after ([#138](https://github.com/rkinas/basal/pull/138)).
- **Correction to the 2.5.0 release notes:** the items they listed as "Coming in 2.5.1" were not delivered, in 2.5.1
  or since. These are: certified default thresholds for the ready question sets (the presets' and guards' `act_at` and
  `review_at` are still hand-picked; with `max_error` they use the served model's own calibration); int8 on Apple
  M5; the state cache in block FP8 (`--mode fp8` still serves without it); and a fix for the rare HTTP 500 with
  `--mode fast` and the state cache without the throughput that `--state-cache-lock on` costs (that flag is still the
  way to avoid it). The docs now describe what holds today.
  [SERVING.md](SERVING.md#agent-frameworks-and-ready-question-sets-25),
  [QUANTIZATION.md](QUANTIZATION.md#basal-omni-10-ultra-quantised-at-load-time-25), [#138](https://github.com/rkinas/basal/pull/138).
- **The decision log tells requests with other media or another language apart, and stays strict JSON**
  (`--log-decisions`): two requests that differed only in their images or audio (`media`, or the `images` alias), or
  in `lang`, were logged under the same `request_sha256`. The key now also covers the sha256 of each media item and
  the language, when the request has them. A NaN or infinite probability was written as the non-standard token
  `NaN` / `Infinity`, which strict JSON parsers (jq, most libraries) refuse; it is written as null now.
  **Log format:** a request without media and `lang` keeps the key it had in earlier releases. A request with them
  gets a new key, so lines of earlier logs for such requests no longer join with new ones by key (the log does not
  hold the media, so they cannot be re-keyed). [SERVING.md](SERVING.md#serving-modes). Contributed by Rafal
  Wiktorowicz (NovaraX), [#119](https://github.com/rkinas/basal/pull/119).
- **A file fitted through a server records the revision the server serves** (`basal-calibrate --url --model`):
  `GET /v1/models` now reports `revision` (the Hugging Face commit served) and `model_files` (the digest of its model
  files), null when the model is no cache snapshot. basal-calibrate records them in `fitted_on`. Before, it recorded
  the revision the local cache resolved `--model` to: a server pinned to an older revision got main's commit, so
  basal-serve judged the file by the wrong snapshot's files. When the two differ, basal-calibrate warns, and checks the
  `--calibration` file it compares with against the server's model files. Against a server before 2.8, which does
  not report them, it records the cache's as before and warns: pass the server's revision with `--revision`.
  basal-router passes the fields through. [API.md](API.md),
  [CALIBRATION.md](CALIBRATION.md#which-model-a-file-belongs-to), [#138](https://github.com/rkinas/basal/pull/138).
- **A rank request that fails stops its other requests** (`rank`, basal-serve): a rank question is screened in one
  request per `chunk` of candidates, all started at once. When one of them failed (a chunk longer than the context,
  say), the client got its error, but the others went on being prepared and run for nobody, and every later
  request waited behind them. Sending such a request again piled up more of that work: with 10,000 candidates in
  chunks of 1,000 on a small model, the error came after 10 s, then 13 s, then 67 s, and the next client's request
  timed out. The other requests are now cancelled at the first failure, as for a client that disconnects: their
  queued work is dropped, and only a preparation already running finishes. Requests that do not fail are answered
  as before. [#138](https://github.com/rkinas/basal/pull/138).
- **basal-router answers `GET /health/`** (`basal-router`): `/health/` (and `HEAD /health/`) answered a 307 redirect
  to `/health`, so a load balancer's probe that does not follow redirects marked the router down. It now gets the
  answer of `/health`, as basal-serve gives since 2.6.0. [#138](https://github.com/rkinas/basal/pull/138).
- **basal-calibrate checks its minimums before the readout** (`basal-calibrate`): `--min-family 0` and
  `--min-blend -1` failed with a traceback after the whole readout, and its results were lost. `--min-family` below 1,
  and `--min-blend`, `--min-per-type` or `--min-per-set` below 0, now stop the command at once with a message, as
  `--targets` out of range does. [#138](https://github.com/rkinas/basal/pull/138).
- **basal-calibrate names an input file it cannot read** (`basal-calibrate`): a missing file, a directory or a binary
  file given as the labelled input stopped the command with a traceback (`FileNotFoundError`, `IsADirectoryError`,
  `UnicodeDecodeError`). It now stops with the file's name and what is wrong, as it does for a bad line.
  [#138](https://github.com/rkinas/basal/pull/138).
- **basal-calibrate reads the compared calibration as basal-serve does** (`basal-calibrate`): a temperature written
  as text (`"1.2"`, which basal-serve reads since 2.6.0), a `null` thresholds entry or a bad bucket name in the file
  it compares with made it fail with a traceback after the whole readout, and its results were lost. A temperature
  given as text is now a number to the fit, a `null` entry is no threshold, and a value basal-serve refuses at
  start-up stops the command before any readout, with the key named. A compared file of another prompt format than
  the model's is refused, as basal-serve refuses it: its temperatures were blended in (and, with `--keep-shipped`,
  kept with its thresholds) although they were fitted on other prompts. [#138](https://github.com/rkinas/basal/pull/138).
- **A question with far more options than the cap is refused at once** (`basal-serve`): the options of a `choice`,
  `score`, `act` or `tool` question were read in full before the cap of 255 refused them, in time that grew with
  the square of their number, on the event loop that answers every client: 32,000 criteria held the server for
  4.5 s, as many tools for 4.5 s, and as many `act` outcomes for 30 s (their cost matrix was built first). They
  are now read in linear time, and an `act` question's options are counted before its costs, so such a request
  gets its 422 at once. [#138](https://github.com/rkinas/basal/pull/138).
- **`act`'s short-form costs no longer build a cost matrix** (`basal-serve`, `act` with `costs: {"wrong": W, "defer":
  D}`): each such question became a matrix of its outcomes by its outcomes when the request was read, 1.6 MiB for 255
  outcomes, so a 1 MiB request of such questions took 417 MiB, and one at the limits about 6.7 GB. The two costs are
  now kept as they are and the expected costs computed from them, term for term as from the matrix: the answers,
  `expected_costs` and the action chosen on a tie are byte-identical. The full form (`costs` per action and outcome)
  is read as before. [#138](https://github.com/rkinas/basal/pull/138).
- **A calibration file fitted on a local folder is matched by the folder's files** (`basal-calibrate`,
  `basal-serve --calibration`): a file fitted on a local model folder was matched to the served model by the folder's
  last name only, so one fitted on `/data/run1/final` was applied to `/data/run2/final`, another checkpoint, with
  thresholds certified on the first, and refused for a copy of the same weights under another name. basal-calibrate
  now records `fitted_on.model_content`, a digest of the model files' sizes and sampled content (a few MiB read per
  file), and basal-serve compares it whenever a side has no Hugging Face revision: the same files match whatever the
  folder is called, other files do not. A file written before keeps the name match, and when it was fitted on a local
  folder basal-serve warns that it is matched by that name alone. Files shipped with a model are not affected.
  [#138](https://github.com/rkinas/basal/pull/138).
- **A calibration file for a format-1 model says its format** (`basal-calibrate`): a file fitted for a prompt-format-1
  model (basal-1.5 and the other 10-option models) carried no `"prompt"`, so basal-serve took it for a format-2 model,
  with temperatures and thresholds fitted on other prompts, while it refuses a file 2 for a format-1 model. Files
  basal-calibrate writes for format 1 now say `"prompt": 1` (as `basal-attach` writes them), and basal-serve refuses
  them for a format-2 model at start-up. Files without the key, such as those shipped with the basal-1.5 models, are
  read as before. [#138](https://github.com/rkinas/basal/pull/138).
- **basal-serve checks a calibration file's thresholds at start-up** (`basal-serve`, `basal-calibrate`): since 2.6.0 a
  temperature that would break the answers stops the server at start-up with the key named; the other values it
  reads were not checked. A hand-edited or corrupt thresholds entry, conformal level, fitted fallback threshold or
  task threshold (a number where an object belongs, a string for a confidence, a value outside 0 to 1) answered 500 at
  a request with `max_error` or `coverage`, or at `GET /v1/models`. Such a file is now refused at start-up with the
  key named; a value written as numeric text is read as a number, as a temperature is. Every calibration file
  published with a basal model passes unchanged, and so do the files basal-calibrate writes. basal-calibrate applies
  the same check to the file it compares with. [#138](https://github.com/rkinas/basal/pull/138).
- **A rank list too long for one shared context is answered in chunks** (`basal-serve`, `rank` questions with
  `"chunk": 0`): a list whose one shared context fits the model's context but would exceed `--max-prompt-mb` (every
  prompt holds that context) is read in requests of 50 candidates, as a list longer than the context is, instead of
  being refused with 422. So `basal-navigate`'s defaults work on `basal-serve`'s defaults: its final stage reads the
  passages it reached in one shared context when it can, and in chunks when that would be too much text ([#138](https://github.com/rkinas/basal/pull/138)).
- **`basal-calibrate` keeps only the temperatures of a compared file fitted on another model** (`basal-calibrate`):
  the file it compares with (`--calibration`, the model's or the adapter's file, or for `--from-rows` the one the
  `--save-rows` run compared with) is checked by `basal-serve`'s rule. Fitted on another model, on a revision with
  other model files or with another adapter, its temperatures still stand in for the types with too few decisions,
  but its thresholds and task thresholds are neither compared nor kept: a run with task questions only copied them
  into the new file, under this model's `fitted_on`. [#138](https://github.com/rkinas/basal/pull/138).
- **One calibration core in `basal-calibrate`** (`basal-calibrate`): the pooled, per-type and task thresholds are built
  by one function and floored by one rule (a pooled entry it floors no longer keeps the reason it had no threshold of
  its own), the automated share is measured as `basal-serve` applies a file, every row is tempered once (a refit no
  longer recomputes the same probabilities for each target and report), and the rows of the engine and of a
  `--from-rows` file pass one check. Calibration files are otherwise byte-identical.
  [#138](https://github.com/rkinas/basal/pull/138).
- **A calibration file outlives a commit to the model card** (basal-serve `--calibration`): basal-calibrate records
  `fitted_on.model_files`, the identity of the model's files in the Hugging Face cache (their paths, sizes and blob
  names, read without opening a file; the card, its images, `SHA256SUMS` and the shipped calibration left out), and
  basal-serve compares it instead of the revision. Before, a new revision with the same weights, such as a commit that
  only updates the model card, dropped the file's thresholds and marked every answer `"calibration": "unvalidated"`
  (`--strict-calibration` refused it). A file fitted before this release records the revision only: it is compared
  with the fitted revision's snapshot when the cache still holds it, and otherwise the warning says how to keep its
  thresholds (`--revision <commit>`, or refit). The Hub is not asked. Another model, another adapter and a change to
  the weights, tokenizer or configuration are caught as before.
  [CALIBRATION.md](CALIBRATION.md#which-model-a-file-belongs-to), [#138](https://github.com/rkinas/basal/pull/138).

# What is new in basal 2.6.0

Released 7 November 2026. Bug fixes, most of them contributed by Rafal Wiktorowicz (NovaraX), Dariusz Koryto and Grzegorz
Stark, and our own. Answers to valid requests are byte-identical to 2.5.5 except where a fix below says it changes
them (checked on an H100 and on an RTX PRO 6000 Blackwell with basal-omni-1.0-mini in `--mode fast` and `--mode
eager`, basal-omni-1.0-mini-FP8, basal-omni-pico and basal-2.0-mini-FP8 in `--mode fast`). The answers that change:
a typeset minus in `extract` (#121), the language of a truncated state (#126), amounts written with special spaces
and rank listings with line breaks (#120), images with transparency, an EXIF orientation or more than 4,096 px a
side (#120), and the start-to-start answer sets of basal-omni-pico on the RTX PRO 6000 Blackwell and in `--mode
eager` and of basal-2.0 in `--mode fast`, now one set (#137). New refusals: an animated or multi-page image
(#120), two short-form `act` inputs (#125), `--targets` below 1e-6 (#116) and a calibration temperature that is not
a finite number above 0 (#119). A request whose client disconnects is cancelled and answers 499 (#132).

- **`--mode mlx` refuses the state cache for a RoPE that depends on the sequence length** (`--state-cache-gb`,
  `--prefix-cache`). Cached keys are continued in forwards of other lengths. With a dynamic-NTK RoPE, a state
  continued from the cache was therefore read with keys rotated for another length. On a small test model past its
  `max_position_embeddings` this gave probabilities 6e-5 off the uncached ones, which the cache otherwise matches bit
  for bit. Such a model is now refused at start with a message. The default, linear, llama3, yarn, longrope and
  Gemma 4's proportional RoPE take the cache as before; every basal model uses one of them, so nothing changes for
  basal's models. The `--state-cache-gb` help and SERVING.md also say that the cache is shared by all clients: a
  client can tell from the response time whether a state it guesses is cached. Contributed by Grzegorz Stark
  (@gstark0), [#50](https://github.com/rkinas/basal/pull/50).
- **A worked example: helpdesk ticket triage** (`examples/triage/`): the `triage` preset on 300 labelled Polish
  tickets, a held-out set and a blind safety set, `basal-calibrate` input with the Polish and the English wording, a
  webhook that routes tickets to queues (an alarm queue first for a risk to people), and a guide in English and Polish
  with the measured results. Contributed by Dariusz Koryto (@dkoryto), [#96](https://github.com/rkinas/basal/pull/96).
- **Files saved by Notepad or PowerShell 5 are read** (basal-serve, basal-calibrate, basal-run, basal-bench,
  basal-agree, basal-selfcheck and the other tools): a calibration, API key, `--reference` or JSONL file saved with a
  BOM (Notepad) or in UTF-16 (PowerShell 5 `>` and `Out-File`) stopped basal-serve at start-up or failed on its first
  line. These files are now read in UTF-8 with or without a BOM and in UTF-16 with its BOM. A UTF-8 file without a BOM
  reads as before, and JSONL input is still split at `\n` only. Contributed by Rafal Wiktorowicz (NovaraX),
  [#115](https://github.com/rkinas/basal/pull/115), [#123](https://github.com/rkinas/basal/pull/123).
- **A valid Bearer is accepted next to a stale X-API-Key** (basal-serve `--api-keys`): with both headers sent, the
  `X-API-Key` won, so a stale one gave a 401 even with a valid `Authorization: Bearer`. A request is now let through
  when either header holds a valid key. Contributed by Rafal Wiktorowicz (NovaraX),
  [#115](https://github.com/rkinas/basal/pull/115).
- **A load balancer's probe of `/health` is open** (basal-serve `--api-keys`): only `GET /health` was open, so
  `HEAD /health` and `/health/` got a 401 and took the server out of rotation. `GET` and `HEAD` of `/health` and
  `/health/` are now open; every other route still needs a key. Without `--api-keys`, `GET /health/` answers 200
  instead of a redirect. Contributed by Rafal Wiktorowicz (NovaraX), [#115](https://github.com/rkinas/basal/pull/115).
- **basal-calibrate refuses `--targets` below 1e-6**: a tiny `max_error` made the threshold scan very slow, and 1e-17
  ended in a `ZeroDivisionError`; such a target would need millions of labelled decisions. The parser now asks for
  targets in [1e-6, 1). A per-bucket temperature of calibration file 2 that sits on the edge of the search is warned
  about, as a type's already was. Contributed by Rafal Wiktorowicz (NovaraX),
  [#116](https://github.com/rkinas/basal/pull/116).
- **`fitted_on` counts the decisions that were fitted** (basal-calibrate, `--from-rows` too): rows left out of the fit
  (NaN probabilities, a gold that is no option index) were still counted in `fitted_on.decisions` and in the
  sample-size warning of `--from-rows`; `decisions` is now `fit + cert` again.
  [#116](https://github.com/rkinas/basal/pull/116).
- **A gold that is not an option index is no longer scored in silence** (basal-bench, basal-agree): a gold of `true`,
  `false`, `7`, `-1` or `"B"` was read as an option (`false` as option 0), so basal-bench showed an accuracy of 0.9
  or 1.0 and basal-agree counted the item as never correct. basal-bench now stops before any engine is loaded and
  names the file and line of the question; basal-agree leaves such items out of the accuracy and says how many.
  Contributed by Rafal Wiktorowicz (NovaraX), [#117](https://github.com/rkinas/basal/pull/117).
- **`basal-loadtest --determinism` sees an answer that vanished under load**: the answers alone and under load were
  zipped, so a question missing under load was cut away and the request counted as identical. It now counts as the
  largest change, 1.0. With fewer than 2 x N distinct questions, the run warns that the mixed pass repeats requests of
  the probe (a weaker test). Contributed by Rafal Wiktorowicz (NovaraX),
  [#117](https://github.com/rkinas/basal/pull/117).
- **basal-serve refuses a calibration temperature that would break the answers**: a temperature of 0 or NaN gave
  NaN probabilities (a 500 or NaN answers), one below 0 inverted the ranking without any error, and infinity gave
  uniform answers. A hand-edited or corrupt calibration file with such a temperature for a question type now stops
  basal-serve at start-up with the key named. Files that basal-calibrate writes are unaffected, and a temperature
  written as a string (`"1.2"`) is read as before. Contributed by Rafal Wiktorowicz (NovaraX),
  [#119](https://github.com/rkinas/basal/pull/119).
- **A missing `--api-keys` file is warned about at start-up** (basal-serve): the server started and answered 401 to
  every request without a hint. It still starts (the file is read again while it runs), and says so on stderr.
  Contributed by Rafal Wiktorowicz (NovaraX), [#119](https://github.com/rkinas/basal/pull/119).
- **Amounts written with an NBSP, a thin or another Unicode space are read whole** (`"facts": "auto"`): a space other
  than the plain one between the digit groups, or before `zł` / `PLN` / `EUR`, cut the amount to its tail or hid it.
  "1 234,56 zł" with an NBSP got the VAT of 234,56 zł, two totals with thin spaces were compared as "500,00 zł >
  0,00 zł", and "1 250 000,00 zł" with narrow NBSPs gave "0,00 zł × 1,08". Every space separator of Unicode (Zs: NBSP,
  the narrow NBSP, the figure, thin, en / em and ideographic spaces) now counts as the plain space does. This changes
  the facts appended to such a state, and so its answers: they are now the facts of the same text written with plain
  spaces. A state whose amounts use plain spaces only gets the same facts as before. A long run of digit groups
  separated by such spaces is still read in linear time. Contributed by Rafal Wiktorowicz (NovaraX),
  [#120](https://github.com/rkinas/basal/pull/120).
- **A rank candidate or group name with a line break cannot forge a listing line** (`rank`): the screening list put
  a candidate's text in raw, so its second line could read as the entry of another candidate ("Passage 1: ...") or
  as a group line. Each line of a candidate's text after its first is now indented by two spaces. A group name is
  put on one line, and so is every line break Python knows (`\r`, `\r\n`, `\x0b`, `\x0c`, `\x1c`-`\x1e`, `\x85`,
  U+2028, U+2029). This changes the screening prompt, and so the scores and the final choice, of every request
  whose list holds such a text. That covers most multi-line passages, and a text ending in a line break, which is
  now dropped. Lists of one-line candidates and group names are read as before. Contributed by Rafal Wiktorowicz
  (NovaraX), [#120](https://github.com/rkinas/basal/pull/120).
- **A typeset minus keeps its sign** (`extract` number / integer fields): a value written with U+2212 (`−5`, the
  minus of typeset and word-processed text) lost its sign and was read as 5. It is now -5, as `-5` is. This changes
  the `value` of such a field (and `data`); the span chosen, its text and offsets, and every probability are as
  before. basal-calibrate reads such a gold value the same way. Contributed by Rafal Wiktorowicz (NovaraX),
  [#121](https://github.com/rkinas/basal/pull/121).
- **`basal-router --gpus` follows your `CUDA_VISIBLE_DEVICES`**: each replica got the `--gpus` entry itself as its
  `CUDA_VISIBLE_DEVICES`, so with `CUDA_VISIBLE_DEVICES=2,3`, `--gpus 0,1` started the replicas on GPUs 0 and 1,
  outside your mask. With the variable set, an entry of `--gpus` is now an index of the GPUs it lists (`--gpus 0,1`
  runs on 2 and 3), as CUDA numbers them, and anything else (an index past the list, a UUID, an empty entry) is
  refused before a replica starts. Without it, `--gpus` takes the GPUs' own ids, as before. Contributed by Rafal
  Wiktorowicz (NovaraX), [#121](https://github.com/rkinas/basal/pull/121).
- **A NaN no longer passes basal-selfcheck, basal-agree or `basal-loadtest --determinism`**: `max()` and the
  comparisons skip NaN, so an answer or a reference with a NaN probability counted as agreeing (one NaN readout of four
  gave an agreement of 1.0 and a max |dp| of 0.0), and under load a NaN or `inf - inf` gave a max_abs_diff of nan or
  0.0. A NaN or infinite probability on either side is now a disagreement with the largest change, 1.0. Contributed
  by Rafal Wiktorowicz (NovaraX), [#122](https://github.com/rkinas/basal/pull/122).
- **basal-agree with `--n-single 0`, `--n-multi 0` or `--per-call 0`**: the first two divided by zero after the whole
  run, and its results were lost; the row now leaves out the measure it has no readouts for. `--per-call 0` is
  refused with a message before any model is loaded instead of a `ValueError`. Contributed by Rafal Wiktorowicz
  (NovaraX), [#122](https://github.com/rkinas/basal/pull/122).
- **A bad line in a question file names its file and line** (basal-bench, basal-loadtest, `basal-bench --order-check`):
  a line that is not JSON, or JSON that is no object (`5`, `null`), stopped the command with a bare traceback; it now
  stops with `<file>:<line>` and what is wrong. A text or a list line that held the word "options" was taken as a
  question and failed later; it is skipped. Contributed by Rafal Wiktorowicz (NovaraX),
  [#123](https://github.com/rkinas/basal/pull/123).
- **`--out` in a folder that does not exist is created** (basal-loadtest, basal-bench, basal-agree): the result was
  lost to a `FileNotFoundError` after the whole run. Contributed by Rafal Wiktorowicz (NovaraX),
  [#123](https://github.com/rkinas/basal/pull/123).
- **basal-agree's reference cache**: an empty or relative `XDG_CACHE_HOME` put the cache under the current folder; it
  is ignored, as the XDG rule says, and the cache goes to `~/.cache`. The cache is written to a temporary file and
  moved into place, so a kill in the middle of the write no longer leaves a truncated file that failed every later
  run. Contributed by Rafal Wiktorowicz (NovaraX), [#123](https://github.com/rkinas/basal/pull/123).
- **`basal-loadtest --determinism` reports `load_errors`**: when the requests mixed in under load failed, the report
  still said identical N of N; it now counts the mixed-in requests that were not a 200. Contributed by Rafal
  Wiktorowicz (NovaraX), [#123](https://github.com/rkinas/basal/pull/123).
- **act's short form refuses what it cannot serve** (`act`, `costs: {"wrong": W, "defer": D}`): an outcome named
  `defer` next to a defer cost had its row overwritten by the defer row, so answering "defer" and deferring became
  one action and the decision could be wrong without an error; and a `defer_action` other than `defer` was ignored
  without a word. Both are now a request error (HTTP 422) that names the problem. Requests without them are answered
  as before. Contributed by Rafal Wiktorowicz (NovaraX), [#125](https://github.com/rkinas/basal/pull/125).
- **A truncated state keeps the language of the request** (`--context-overflow truncate`, the default): the questions
  rebuilt over the cut state took the language of the cut state. A Polish state whose Polish letters were all in the
  middle that the cut dropped got English option words (`Yes` / `No` for `Tak` / `Nie`) and the English branch text of
  `multi` and `tool` questions, under the Polish prompt. This changes answers in such a request when it has no `lang`
  and the question's own text has no Polish letter: `noul` and `act` questions with the default yes / no words, every
  `multi` label, and `tool` questions (their default question and extra options). They are now read as the same
  request with `"lang": "pl"`. Requests that are not cut, that give `lang`, or whose kept head and tail still have a
  Polish letter are answered as before. Contributed by Rafal Wiktorowicz (NovaraX),
  [#126](https://github.com/rkinas/basal/pull/126).
- **A request whose client disconnects is cancelled** (basal-serve): a client that timed out or closed its
  connection left its request to run in full, since uvicorn does not cancel the handler, and a burst of them held the
  GPU for minutes (48 abandoned 6k-token requests: 74 s on a GB10). POST /v1/systemone, /v1/basal and /v1/decisions
  now cancel the request as soon as the client is gone: its queued entries never reach the engine (3.8 s, the batch
  already on the GPU), the reasoning of a think request stops, and it answers 499. A client that stays connected gets
  its answer as before. Reported and contributed by Dariusz Koryto (@dkoryto),
  [#129](https://github.com/rkinas/basal/issues/129); [#132](https://github.com/rkinas/basal/pull/132).
- **A client that leaves while sending its body is no server error** (basal-serve): a connection closed before the
  request body was complete answered 500 and logged a traceback ("Exception in ASGI application" on POST
  /v1/systemone and /v1/basal), and /v1/decisions also counted it as a failed request. It now answers 499, as a client
  that leaves later does, with nothing logged ([#137](https://github.com/rkinas/basal/pull/137)).
- **A client that disconnects cancels its request behind basal-router and at `/mcp` too** (basal-router,
  `basal-serve --mcp on`): the router held its connection to the replica until the replica answered, so the
  replica never saw the client leave and ran the request in full. The router now cancels its own call to the
  replica, and with it any escalation, blend or fallback call. That closes the connection, and the replica cancels
  the request in turn: its work still waiting for the engine is dropped. An MCP tool call whose client disconnects
  is cancelled the same way. Both answer 499, as basal-serve does ([#137](https://github.com/rkinas/basal/pull/137)).
- **How to tell an old Rosetta environment on a Mac** (docs; `--mode mlx`, `--mode gguf` on a Mac): an environment
  made earlier with an x86_64 Python keeps its x86_64 packages under the install lines' `--allow-existing`. The
  interpreter becomes arm64 and basal's own packages are replaced, but any other package stays x86_64 and fails to
  import. README, INSTALL.md, PORTS.md and GGUF.md now give a one-line check of the environment's wheels, and say to
  make it once with `--clear` when the check lists any ([#137](https://github.com/rkinas/basal/pull/137)).
- **basal-omni-pico answers the same at every start on the RTX PRO 6000 Blackwell, and in `--mode eager`** (Qwen3.5
  models on CUDA): fla's kernel configs were recorded for the H100 only and pinned in `--mode fast` only, so
  elsewhere fla timed its kernels at every start. Some of their configs time within 0.4% of each other and round
  differently, so each start could land in another answer set: on an RTX PRO 6000 Blackwell Max-Q, 2.5.5's pico gave
  3 sets in 6 cold starts in `--mode fast` and 2 sets in 3 starts in `--mode eager`, its default there: probabilities
  up to 0.019 apart, and one or two of 18 test requests (long compress requests) kept other sentences. basal now
  ships the configs that GPU picked as well, and `--mode eager` pins them as `--mode fast` does, so every start gives
  the same answers; `--mode fast` there also starts in 80 s instead of 220 s (nothing timed). This is an intended
  answer change on that GPU: pico in `--mode fast` now always gives one of 2.5.5's sets, and pico in `--mode eager`
  one set of its own. On the H100 `--mode eager` takes the recorded configs too, and gave 2.5.5's answers (3 cold
  starts, and 2 of 2.5.5); `--mode fast` there does not change. On a GPU without a recorded table the first start
  times the kernels and keeps its picks in `~/.cache/basal/fla/`, and later starts take them, so a restart answers as
  the first start did. The ready line and `/ui` say `fla configs pinned`, `kept` or `timed` ([#137](https://github.com/rkinas/basal/pull/137)).
- **basal-2.0 models answer the same at every start in `--mode fast`** (the CUDA graph engine's compiled Llama
  forward, bf16 and FP8 checkpoints): Inductor timed the block shapes of every pointwise kernel at the first start, and
  some block shapes of the fused rotary-embedding kernels give other last bits in a few elements. The timings are
  within noise of each other, so a cold start of basal-2.0-mini on an H100 could keep another shape and land in
  another answer set (3 sets in 4 starts: probabilities up to 0.021 apart, two long compress requests keeping other
  sentences); a start given the shapes another start had timed gave that start's answers byte for byte. The compiled
  Llama functions now take each pointwise kernel's first shape without timing, so every start runs the same kernels.
  This is an intended answer change for basal-2.0-mini bf16 on the H100: every start now gives the set 2.5.5's starts
  gave most often (9 of 11). basal-2.0-mini-FP8, basal-omni and basal-omni-pico do not change. A prepared start-up
  built before this change leaves these kernels to compile at start (the answers do not depend on it).
  `BASAL_POINTWISE_AUTOTUNE=1` times them as before ([#137](https://github.com/rkinas/basal/pull/137)).
- **How far concurrent clients go over 3k-token states**
  ([HARDWARE.md](HARDWARE.md#concurrent-clients-over-3k-token-states-basal-omni)): basal-omni-1.0-mini, -ultra-FP8 and
  -ultra (bf16) on an RTX PRO 6000 Blackwell, and mini on an H100, `basal-loadtest --synthetic 3000` at 1 to 32
  clients, with and without `--deterministic`. One 3k-token prefill keeps the GPU busy, so throughput stays flat from
  one client to 32 on the RTX PRO 6000 and gains 18% by 4–8 clients on the H100; `--deterministic` costs 0–5% at that
  length. The table comes with the command to measure it on another GPU. Asked by @patrykorwat,
  [#136](https://github.com/rkinas/basal/issues/136) ([#137](https://github.com/rkinas/basal/pull/137)).
- **Images are read as they are meant to be seen** (`media`, basal-omni with `--media on`): a transparent image was
  converted to RGB by dropping its alpha channel, so black text on a transparent background became black on black.
  It is now composited onto white. A phone photo is now turned as its EXIF orientation says; it was read sideways or
  upside down. An image larger than 4,096 px a side is now shrunk to 4,096 px (keeping its aspect) before the
  model's own resize, so 8 images of 50 megapixels no longer hold 1.1 GB per request. An animated GIF, PNG or WebP, or
  a multi-page TIFF, was read as its first frame without a word, and is now refused (HTTP 422); an MPO phone photo is
  still read as its photo. These change the answers to transparent images, to images with an EXIF orientation other
  than the normal one, and to images over 4,096 px a side. Opaque, upright images of at most 4,096 px a side are read
  as before. Contributed by Rafal Wiktorowicz (NovaraX), [#120](https://github.com/rkinas/basal/pull/120).

# What is new in basal 2.5.5

Released 6 November 2026. Bug fixes, contributed by Rafal Wiktorowicz (NovaraX), and our own. Answers to valid requests
are byte-identical to 2.5.4 (checked on an H100 with basal-omni-1.0-mini in `--mode fast` and `--mode eager`,
basal-omni-1.0-mini-FP8, basal-omni-pico and basal-2.0-mini-FP8 in `--mode fast`). Some requests that failed
now get an answer: media data in wrapped or URL-safe base64 (#120), and an extract number of 309 digits or more
(#122). `basal-selfcheck` exits 1 in more cases (#118), and `basal-export-gguf` refuses a two-way model unless
`--one-way` (#134).

- **basal-selfcheck no longer passes a server it barely compared**: a near tie in the reference forgave a flip to
  any option, even one the reference ranked clearly lower, and now forgives only an option within 0.02 of the
  reference's top. A question the server left unanswered, or answered without probabilities, is a FAIL; it was
  skipped. The run FAILs when fewer than half of the requests were compared (the others cut by the context). A
  200 that is not JSON, or not an answer, is a clean failure instead of a traceback. Contributed by Rafal
  Wiktorowicz (NovaraX), [#118](https://github.com/rkinas/basal/pull/118).
- **Media data as base64 tools write it is accepted** (`media`): base64 wrapped every 76 characters (coreutils,
  MIME), the URL-safe alphabet with or without its padding, and an upper-case `DATA:` scheme were refused with a
  422. They now decode to the same bytes as the plain form, which decodes as before. Contributed by Rafal
  Wiktorowicz (NovaraX), [#120](https://github.com/rkinas/basal/pull/120).
- **The client's API key goes with each request** (`basal.client`): `Basal` and `AsyncBasal` with `api_key` and a
  shared httpx client (`http=`) wrote the key into that client's headers. Every request made through it, by the
  caller too and to any host, then carried the key, and a second basal client on it sent the other's key. The key
  is now a header of each request of the basal client, and the httpx client is left as it was. Contributed by
  Rafal Wiktorowicz (NovaraX), [#121](https://github.com/rkinas/basal/pull/121).
- **A reply that is not JSON, or has no answers, is a `ServerError`** (`basal.client`): a 200 with a proxy's HTML
  page raised a `JSONDecodeError`, and a JSON without `answers` (or with a list there) raised a `KeyError`,
  `TypeError` or `AttributeError` from `decide`. Both now raise `ServerError` with the status and the first 200
  characters of the reply, like every other failure. Contributed by Rafal Wiktorowicz (NovaraX),
  [#121](https://github.com/rkinas/basal/pull/121).
- **A number too large for a float is no value, not a 500** (`extract` number / integer fields): 309 digits or more
  in the text were float infinity, and turning that into an integer raised `OverflowError`, so the request failed.
  Such a number now gives no value, like text that is no number. Contributed by Rafal Wiktorowicz (NovaraX),
  [#122](https://github.com/rkinas/basal/pull/122).
- **SIGTERM runs basal-serve's exit handlers** (`kill`, `docker stop`, `systemctl stop`): uvicorn hands SIGTERM back
  to Python's default action after its shutdown, so no exit handler ran. The vLLM process of think mode outlived the
  server, and a merged adapter copy stayed in /tmp. basal-serve now runs them and still ends with status -15, as an
  unhandled SIGTERM does. A program that uses basal as a library keeps its own signal handling. Contributed by Rafal
  Wiktorowicz (NovaraX), [#123](https://github.com/rkinas/basal/pull/123).
- **A short engine result no longer leaves a request waiting** (basal-serve): when a backend returned fewer results
  than the groups of its call, the requests past the end were never answered and their HTTP requests hung. The call
  now fails as a whole, and each of its requests gets a 500. Contributed by Rafal Wiktorowicz (NovaraX),
  [#126](https://github.com/rkinas/basal/pull/126).
- **The macOS install lines take the native arm64 Python** (docs; `--mode mlx`, `--mode gguf` on a Mac):
  `uv venv --python 3.12` can take an x86_64 Python that runs under Rosetta, where torch has no build and
  `basal[mlx]` installs no MLX. The Apple Silicon lines of the README, INSTALL.md, PORTS.md and GGUF.md now install
  and use `cpython-3.12-macos-aarch64-none`, and `uname -m` (`arm64`) tells whether the terminal runs under Rosetta.
  Reported on Hugging Face by [adamage](https://huggingface.co/adamage),
  [#128](https://github.com/rkinas/basal/pull/128).
- **A server error is logged with its traceback** (basal-serve): an HTTP 500 printed only its one line, such as
  `basal: request failed: TypeError: …`, which hid where the error came from. The line is now followed by the
  traceback on stderr. The reply is unchanged and never carries the traceback. An invalid request (422 / 400) and
  out of GPU memory (503) keep their one line. [#134](https://github.com/rkinas/basal/pull/134).
- **`python -m basal.think rows --concurrency 0` is refused** instead of waiting for ever, as basal-run and
  basal-calibrate refuse it since 2.5.4. [#134](https://github.com/rkinas/basal/pull/134).
- **basal-mcp answers a line it cannot read** (the stdio bridge): a JSON-RPC line with a lone surrogate
  (`"\ud800"`), invalid JSON, or JSON that is not a JSON-RPC message got no reply, so the agent host waited for
  ever. It now gets a JSON-RPC error: a parse error (-32700), or an invalid request (-32600), with the line's id
  when it has one. [#134](https://github.com/rkinas/basal/pull/134).
- **`--fp8-accum full` no longer promises batch-independent answers** (docs): the help said "decisions independent
  of batching, as --deterministic", but under load the answers still depend on the batch. Only `--deterministic`
  (one request per forward) makes them independent. The help and SERVING.md say so now.
  [#134](https://github.com/rkinas/basal/pull/134).
- **basal-agree caches a GGUF reference by the file, not the path as typed**: `--gguf ./m.gguf` and the same file
  by its absolute path were two cache entries, and a GGUF re-exported to the same path was answered from the old
  rows. The key now holds the file's resolved path, size and modification time (`--reference gguf@<file>` too).
  [#134](https://github.com/rkinas/basal/pull/134).
- **basal-export-gguf refuses a two-way model unless `--one-way`**: a model trained to read two ways
  (basal.json `"two_way"`) was exported silently, and llama.cpp then reads it one way (causally), so its answers
  differ from basal-serve's (61% of the top answers agreed on a two-way model we measured). The export now stops
  with that cost named. `--one-way` exports it for llama.cpp's reading anyway. The exporter never writes
  `attention.causal = false`: on Gemma 4, stock llama.cpp would then read the sliding window only, further off still.
  [#134](https://github.com/rkinas/basal/pull/134).
- **The `--systemone` template reads Polish written in NFD** (basal-export-gguf): a state or question whose Polish
  letters are decomposed (`o` + U+0301 for `ó`, as macOS writes text) got the English prompt in llama.cpp and the
  Polish one in basal-serve, which normalises such text. The template now looks for the decomposed letters too, and
  the export checks it on NFD probes. A GGUF exported before keeps the old template until it is exported again
  (`--gguf <file> --systemone`). [#134](https://github.com/rkinas/basal/pull/134).
- **`basal-run` sends every field of a request line** (`basal-run`): a full-request line was sent with `state`,
  `questions` and `early_exit` only, so `media`, `images`, `facts`, `lang`, `think`, `detail` and `model` were
  dropped; it is now sent as it is, without the line's own `id`, `gold`, `group`, `family` and `_` fields. Answers of
  such lines change: they now answer the request the line holds. [#134](https://github.com/rkinas/basal/pull/134).

# What is new in basal 2.5.4

Released 5 November 2026. Bug fixes, contributed by Rafal Wiktorowicz (NovaraX) and Miłosz Kucharski, and fixes from a
review of the whole code base. Answers to valid requests are byte-identical to 2.5.3 (checked on an H100 with
basal-omni-1.0-mini in `--mode fast` and `--mode eager`, basal-omni-1.0-mini-FP8, basal-omni-pico and
basal-2.0-mini-FP8 in `--mode fast`)
except in three cases: a request whose text contains the tokenizer's special tokens, which can no longer forge a
turn (#104); basal-omni on `--mode mps` over a state longer than the sliding window, which now gets
`--mode eager`'s answers; and `--mode mlx` with the state cache, whose answers no longer depend on what an earlier
request cached (#127). The prepared start-up directories shipped for 2.5.0 still load (the compiled code
is the same), from the publishers `BASAL_PREPARED_TRUST` names (default `Remek`). Some requests that were answered
or failed after the run are now refused with a 422 before it (#103, #127); a `--calibration` file fitted on another
model keeps only its temperatures, and the presets' `guard()` / `route()` send incomplete or malformed answers to
review (#127).

- **`basal-loadtest` reports the nearest-rank p95** (`basal-loadtest`): `p95_ms` was one rank too high when 0.95 n is
  a whole number, with the default `--n-seq 200` the 191st smallest sequential latency instead of the 190th; it now
  follows the same rule as `basal-bench` (2.5.3, #90). p95 values in the docs measured before are not re-measured.
  [#99](https://github.com/rkinas/basal/pull/99).
- **`basal-loadtest`, `basal-calibrate` and `basal-agree` stop failing on inputs they should handle**
  (`basal-loadtest`, `basal-calibrate`, `basal-agree`): a transport error (timeout, refused connection) in the
  concurrent phase of `basal-loadtest` is counted in `errors` instead of ending the run without numbers, and `--n-seq
  0` and `--concurrency` below 1 are refused before the first request; `basal-calibrate --min-per-type 0` and
  `--min-per-set 0` behave as a minimum of 1, and `--from-rows` on an empty, binary or not JSON file, or with a row
  that is not a JSON object, exits with a message; the cache of `basal-agree` reference rows includes the gguf file,
  the Ollama model and URL or the llama-server URL when the chosen `--reference` reads them (the key of the default
  `eager-fp32` is unchanged, so its cached rows stay valid). [#102](https://github.com/rkinas/basal/pull/102).
- **`basal-serve` refuses more malformed requests with a 4xx before the GPU run** (`basal-serve`, `--api-keys`): a
  body nested too deeply answers 422 on `/v1/systemone` and 400 on `/v1/decisions` instead of a 500; an `act` question
  whose `base` is not `"choice"` or `"noul"` and a `multi` or `tool` question whose `threshold` is NaN, infinite or an
  integer beyond the largest float answer 422 instead of a 500 after the run; an `--api-keys` file saved with a UTF-8
  BOM (Notepad, PowerShell 5) is read instead of answering 401 to every request.
  [#103](https://github.com/rkinas/basal/pull/103).
- **A request text cannot forge the prompt, and Polish in NFD is Polish** (`basal-serve`, `Basal`, `basal-omni`):
  special tokens of the model's tokenizer (not its ordinary added tokens, such as the line-break runs of Gemma)
  written in the state, the question or an option (for example `<|im_end|>`) are broken with a zero-width space, also
  in requests with images or audio and in the template that `basal-export-gguf --systemone` gives llama.cpp, so they
  no longer close the user turn and open a forged one; the language of a text in NFD (macOS) is read as the language
  of its NFC form, and `lang_of` scans the text once (12 ms against 112 ms on 3.9 million English characters).
  `facts=auto` with a date out of years 1..9999 gives no fact instead of a 500 and runs off the event loop. [#104](https://github.com/rkinas/basal/pull/104).
- **`basal-prepare` prepares what `basal-serve` runs** (`basal-prepare`, `--prepared auto`): it built the engine with
  the graph engine's own defaults (padded rows, no template prefix), not basal-serve's (on Hopper: compact rows with
  the template prefix), so a prepared H100 start still compiled its compact forward cold. It now takes basal-serve's
  engine flags and builds the engine as basal-serve does; with none, basal-serve's defaults. RTX 4060 Ti,
  basal-2.0-mini, `--batches compact`, empty compile caches: start-up 613 s cold, 558 s with a 2.5.2-prepared
  directory, 345 s with one prepared by this version; answers bit-identical. The shipped `prepared/` directories need
  rebuilding to cover the compact forward. Contributed by Miłosz Kucharski (@Butterski),
  [#106](https://github.com/rkinas/basal/pull/106).
- **RTX 4090 measured with basal-2.0**
  ([HARDWARE.md](HARDWARE.md#rtx-4090-basal-20-in-bf16-its-fp8-checkpoints-and-fp8-mode)): the "FP8 compilation
  stalled" note was a long start (`--mode fp8`: about 18 minutes on basal 2.5.3); the `-FP8` checkpoints in `--mode
  fast` give 1.29x (mini) and 1.40x (4.5B) the decisions/s of bf16. Contributed by Miłosz Kucharski (@Butterski),
  [#111](https://github.com/rkinas/basal/pull/111).
- **Engine, export and fine-tune fixes** (`basal-serve`, `basal-export-gguf`, `basal-finetune`, `--adapter`):
  `--prefix-cache on` with a Gemma 4 model whose key / value buffer was shrunk to fit a smaller GPU (`--mode fast`)
  failed in warm-up or on short requests over a cached prefix: those graphs and batches now stay within the buffer
  (with the default buffer nothing changes); `--mode fast-exit` refuses an `--early-exit` level missing from the
  heads' thresholds at start-up (it failed every request), as well as thresholds for layers without an exit head, and
  releases the key / value buffer it never uses; with `--state-cache-bits 8` or `4` a lookup dequantises only the entry
  it returns, outside the cache's lock; the fp32 rows of the option codes are kept for the recently used option sets
  within 64 MB (every set was kept for good); an unreadable `inductor.bin` in a prepared directory no longer skips its
  fla kernel configs; evidence spans are scored over the band of span ends only (a 32k-token state took 4 GB per score
  matrix; the same spans), and a state of a few tokens returns no inverted or empty span. `basal-finetune` trains the
  readout `basal-serve` serves (Gemma's final soft cap once, not twice), refuses models served with other attention
  masks (two-way, isolated options), trains the decoder's linear layers only (as `--adapter` takes them) and leaves the
  base model's NVFP4 activation scales out of the merged model; `--adapter` loads bf16 adapters and refuses a merge
  into integer (quantised) weights instead of writing damaged ones; `basal-export-gguf` writes under a temporary name
  and renames when complete, so an interrupted export leaves no truncated file; the graph engine reads an NVFP4 amax
  file wrapped or plain, also from a path. Answers to valid requests do not change.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-attach` refuses an `--out` that overlaps the base model** (`basal-attach`): with `--force`, an `--out` equal
  to the base's own directory (also through a symlink) replaced the base's files with links to themselves; such an
  `--out`, one inside the base's directory or one containing it is now refused before anything is written.
  [#127](https://github.com/rkinas/basal/pull/127).
- **JSONL lines with U+2028, U+2029 or U+0085 in a string are read whole** (`basal-run`, `basal-bench`,
  `basal-calibrate`, `basal-agree`, `basal-finetune`, `basal-viz`): the readers split lines with `str.splitlines`, which
  also splits at these separators, so a valid line written with `ensure_ascii=False` (text pasted from a word processor
  or a PDF) was cut in two; they now split at `\n` only, as `scripts/check_jsonl.py` does.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-run` survives a bad line and streams its output** (`basal-run`): a line that is not JSON, a simple item
  without options or an answer that cannot be read gets its own `error` instead of ending the run without output;
  lines are read and answers written as they go (at most a few times `--concurrency` lines held), through
  `<output>.part`, which an interrupted run leaves with its answers so far; `--output` equal to `--input` (also
  through a link) is refused instead of replacing the requests. [#127](https://github.com/rkinas/basal/pull/127).
- **`--concurrency 0` is refused** (`basal-run`, `basal-calibrate`): it made a semaphore that admits nothing, so the
  run waited for ever. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-loadtest` exits on a question file without simple items** (`basal-loadtest`): a `--questions` file of full
  requests only, or an empty one, gave no request bodies and the tool spun one CPU at 100% for ever (also with
  `--determinism`); it now exits with a message before any request. `--n-conc` and `--determinism` below 0 are
  refused. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-bench`: valid JSON without a memory reading, a message for too few items, the `--identity` status with
  `python -m`** (`basal-bench`): `--out` wrote `NaN` for `mem_gb` (GGUF, Ollama, llama.cpp and the CPU have no
  memory tracking), which is not JSON; it is now `null`. Fewer than 6 usable items (5 warm up the latency runs), or
  `--n` / `--lat-n` below 1, crashed in the timing code; they now exit with a message before an engine is loaded.
  `python -m basal.bench --identity` (as `make bench` runs it) exited 0 when the gate failed; it now exits 1, as
  `basal-bench --identity` does. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-navigate build`: Polish k-means topics, and inputs whose files have the same name** (`basal-navigate`):
  `--clusters K --lang pl` failed in scikit-learn (the Polish stop words were passed as a tuple); two inputs with a
  file of the same name (`docs1/index.md`, `docs2/index.md`) gave the same page id and the build failed, and now
  their page ids get the input's folder in front (ids of a build without such a collision are unchanged); the tree
  written to `-o` inside an input folder is no longer read back as a document by the next build.
  [#127](https://github.com/rkinas/basal/pull/127).
- **UTF-8 text in the tools, and the format-2 vectors replaced only when complete** (`basal-interpolate`, tools):
  the interpolation panel builders and run comparison, `basal-interpolate` (tokenizer, config and basal.json) and the
  figure script opened text without an encoding, which on Windows is the locale's (cp1252: Polish text cannot be
  written, a tokenizer vocabulary is misread); they open it as UTF-8, and a test checks every text open in these
  files. `docs/format2_vectors.py` wrote its output in place, so a run that failed left a truncated vectors file; it
  writes `<out>.part` and replaces the file at the end. [#127](https://github.com/rkinas/basal/pull/127).
- **TypeScript client: errors while the body is read are `BasalError`s; Node >= 18.17** (`basal-client`): a body
  that stalled after the headers ended in a raw `DOMException` instead of a `timeout`, and a body that broke off in a
  generic `Error` instead of a `network` error; the read is now inside the same error boundary (the caller's own
  abort still passes through). A `timeout` that is not a number of seconds > 0 is refused when the client is made,
  and a fraction of a millisecond no longer fails in `AbortSignal.timeout`. `engines` says Node >= 18.17, the first
  18.x with `AbortSignal.any`. [#127](https://github.com/rkinas/basal/pull/127).
- **The plugin and the TypeScript client carry the release version** (packaging): `.claude-plugin/plugin.json` and
  `clients/typescript/package.json` still said 2.5.0 in 2.5.3; they now carry the package's version, and a test
  fails when a release bumps `basal/__init__.py` and `pyproject.toml` without them.
  [#127](https://github.com/rkinas/basal/pull/127).
- **CI runs the TypeScript client's tests and one Ruff over the whole repository** (CI): a job builds and tests
  `clients/typescript` (`npm ci`, `npm test` against `basal-serve` on the stub engine), so an API or preset change
  that breaks the client no longer merges green. pre-commit and CI use the same Ruff (0.15.16) with the rules of
  `pyproject.toml`, over every Python file and notebook (pre-commit checked 4 rule groups with another version, CI
  `basal` and `tests` only). [#127](https://github.com/rkinas/basal/pull/127).
- **`--ui full` with `--api-keys` shows a request only to its own key** (`basal-serve --ui full`): any valid key could
  read every kept request at `GET /ui/request/<id>` (the ids count up), the text and answer of another client's
  request included; it now opens for the key that sent the request or an admin key, and another key gets 403. Without
  `--api-keys` the page stays open, as documented. [#127](https://github.com/rkinas/basal/pull/127).
- **Think mode answers every request it takes** (`basal-serve --think auto`, experimental): a request with a question
  that `ask_if` skipped (a `null` answer) failed with a 500, also with `"think": "off"`, and a request with a task
  (`classify`, `verify`, `compress`, `extract`) or `rank` question was refused with a 422 after the first readout; such
  questions now keep their answers (tasks and rank never think, as multi questions do not), and the vLLM log file the
  think server writes is closed when it stops. [#127](https://github.com/rkinas/basal/pull/127).
- **Audio is read up to the model's window, media work leaves the event loop** (`basal-serve --media on`,
  basal-omni): a clip was decoded whole before its length was checked, so a few hundred kB of FLAC silence could
  decode to gigabytes of float32; a clip is now read up to the window (30 s on Gemma 4; one frame more shows it is
  longer) and refused with the same 422 as before, and a clip of a model without a known window up to 67 million
  samples (`MAX_AUDIO_SAMPLES`, 256 MB of float32). Images and audio are decoded in a worker thread instead of the
  event loop, and the engine's media calls run in a thread of their own, so media requests waiting for the engine no
  longer take the threads text batches need. Answers are unchanged. [#127](https://github.com/rkinas/basal/pull/127).
- **Cancelled requests cost the engine nothing** (`basal-serve`): a request cancelled while its work waited in the queue
  (an MCP call cancelled, a caller's timeout) left its queue entries, which the engine still ran; they are now dropped
  before the engine call (the main lane, `--scheduler` and `--long-lane`), and a request whose entry failed drops its
  other queued entries too. Work already in the engine finishes as before; answers are unchanged.
  [#127](https://github.com/rkinas/basal/pull/127).
- **More bad numbers answer 422 before the run** (`basal-serve`): an `act` cost that is NaN, infinite or an integer
  beyond the largest float (also as text, `"NaN"`, `"1e400"`) gave a 500 after the engine's run, or answers with
  non-finite expected costs; a `multi` question with more than 256 labels under `objective` `iou` or `f1` gave a 500
  after the run. Both are now refused with a 422 before it; numbers given as text (`"9"`) are read as before.
  [#127](https://github.com/rkinas/basal/pull/127).
- **One request, one id and one count** (`basal-serve`, `basal-router`): a body that is not JSON is counted in
  `basal_requests_total` and `basal_requests_failed_total` (and the `--ui` traffic totals) on `/v1/systemone` and
  `/v1/basal` too, as it was on `/v1/decisions`; basal-router answers with `x-request-id` and passes the client's
  `X-Request-Id` (or one it makes) to every replica the request reaches, so the replicas' logs name the request the
  client knows. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-router --blend` with a weight of 0 on `--replicas`** (`basal-router --blend`): when only one model with a
  weight above 0 answered, the answer was the first replica's even if its weight was 0 (`--blend-weights 0 1` gave the
  first model's choice under the second model's name); it is now that model's own answer, and a blend of several
  models leaves the zero-weight ones out of the answer as well as out of the mean.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-router --route` and `--fallback` read every request as the replicas do** (`basal-router`): `--route`
  answered a 500 for a state that is a JSON number, list or object (it now reads the state's JSON text, as
  basal-serve shows it to the model, so such a state routes like the same text would), and `--fallback` sent a
  question of a request with `images` (the alias of `media`) to the text-only LLM, which never saw the images; such
  requests now keep the basal answer, as requests with `media` did. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-router`'s `/health` and `/v1/models` follow the pool of ordinary requests** (`basal-router`): `/health`
  answered 200 while only an `--escalate` or `--blend` replica was ready, though every ordinary request then got a 503,
  and `/v1/models` gave the first ready replica in URL order, which could be the escalation model; both now read the
  replicas of `--replicas` / `--gpus` only, and `/health` also gives the ready replicas of every pool (`"pools"`).
  [#127](https://github.com/rkinas/basal/pull/127).
- **`"facts": "auto"` reads a long state in linear time** (`basal-serve`): the fact extraction rescanned the text
  per match (a long run of space-separated digit groups, many zł amounts, many percentages without VAT, many exchange
  rates), so a 40 kB state could take 14 s and a 1 MB state minutes, with the server answering nothing else meanwhile;
  its time now grows linearly with the state, and a state over 1,000,000 characters with `"facts": "auto"` answers
  422 (send `"facts": "off"` or a shorter state). The facts themselves are unchanged.
  [#127](https://github.com/rkinas/basal/pull/127).
- **Gemma 4 on `--mode mps` keeps the sliding window** (`--mode mps`, basal-omni): one mask went through the
  transformers forward to every layer, so the sliding-window layers read whole states; the engine's own Gemma 4
  forward now runs there with its masks per layer type, as in `--mode eager`. Answers over states longer than the
  window change to eager's, and a `compress` request over such a state, which failed with HTTP 500 (the mask did not
  fit the sliding layers), is answered.
  [#127](https://github.com/rkinas/basal/pull/127).
- **Prepared kernels from the Hub only for trusted publishers** (`--prepared auto`): compiled kernels are code the
  compiler cache runs, so the ones a Hugging Face repository ships load only for the owners in
  `BASAL_PREPARED_TRUST` (comma-separated, `*` for every one; default `Remek`); a local model directory,
  `--prepared <dir>` and what `basal-prepare` wrote on this machine load as before.
  [#127](https://github.com/rkinas/basal/pull/127).
- **The Gated DeltaNet convolution's kernel is said and checked** (`--mode fast`, Qwen3.5 models): without
  flash-linear-attention's `causal_conv1d` the convolution silently ran on torch's `conv1d` (cuDNN), which rounds
  differently from the fla kernel `--mode fast` was checked with; start-up now warns, and the ready line and `/ui`
  name the kernel in use. `--batches compact`, which needs fla's kernel, is refused at start-up without it instead of
  failing at the first request. [#127](https://github.com/rkinas/basal/pull/127).
- **fla kernels outside the recorded table autotune again** (`--mode fast`, Qwen3.5 models): with the recorded fla
  configs in use, a kernel the recording never launched was pinned to its first candidate config without timing, a
  config never measured on that GPU (it may not fit there); only the recorded kernels are pinned now, the others pick
  their config as fla does without a table. The recorded kernels keep their configs.
  [#127](https://github.com/rkinas/basal/pull/127).
- **One launch rule for the block-scaled FP8 and int8 GEMMs** (`--mode fp8 --fp8-scaling block`, `--mode int8`): both
  kernels carried a tile-width override that could never apply, under a comment describing a rule they did not follow;
  one grid helper now serves both and refuses an output size that is not a multiple of 128 (whose last outputs would
  have stayed unwritten) instead of launching. Every basal-omni layer is such a multiple: answers are unchanged.
  [#127](https://github.com/rkinas/basal/pull/127).
- **Less attention work on long TPU prompts** (`--mode tpu`, experimental): the blocked attention of prompts longer
  than the largest bucket scanned every key block for every query block, also the blocks after the query block's last
  token, which causality hides from all its queries (about half of the attention work of a long prompt). Each query
  block now stops at the key block of its last query; the result is bit-identical (JAX on the CPU, fp32 and bf16).
  [#127](https://github.com/rkinas/basal/pull/127).
- **basal-finetune's training steps read the codes in fp32** (`basal-finetune`, bf16 / fp16 training): under the
  training steps' autocast the code readout (the output head's input times the code rows) was a bf16 product, so the
  loss saw logits rounded to bf16 steps (0.125 at 16-32); it is fp32 now, as `basal-serve` reads them. The accuracy
  before and after training was already read in fp32. [#127](https://github.com/rkinas/basal/pull/127).
- **Fused and interpolated models leave out what was fitted to the source weights** (`basal-fuse-adapter`,
  `basal-interpolate`): a fused checkpoint kept the base model's evidence head, trained on the base model's hidden
  states (`--adapter` already answered evidence requests with HTTP 422 for that reason), and an interpolated one kept
  `--meta-from`'s `NVFP4_AMAX.json`, whose activation scales `--mode nvfp4` then read for other weights (values above
  a stale scale are clipped). Neither is copied now: evidence and `--mode nvfp4` need the model's own files.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`guard()` and `route()` fail closed on incomplete or malformed answers** (Python `basal.presets` and the
  TypeScript client): both started from pass and looked only at the answers present, so an empty object or a battery
  without its hazardous checks passed, and a NaN probability passed every threshold comparison. Every question of the
  battery must now be answered (`expect`: `"input"`, `"output"`, a list of names for a battery of your own, or the
  built-in battery of the answers by default); a missing, null or malformed answer (a probability that is not a finite
  number in [0, 1], a severity without level probabilities, with `max_error` an `abstain` that is not true / false) is a
  review, and `route()` sends such answers to a human. The shared test fixture holds the new cases for both languages.
  A call that passes a battery of its own without `expect` now gets a review.
  [#127](https://github.com/rkinas/basal/pull/127).
- **A calibration file of another model no longer certifies decisions** (`basal-serve --calibration`, all modes): a
  file fitted on another model, revision or adapter only warned at start-up and kept its thresholds, so `max_error`,
  tasks and answer sets acted on certificates of that model while `GET /v1/models` showed none. It is now kept for its
  temperatures only, as a file of other option orders: `max_error` defers, tasks report `automated: null`, answer sets
  hold every option and every answer is marked `"calibration": "unvalidated"` (`--strict-calibration` still refuses
  it). Two Hugging Face snapshots are compared by their whole repository ID, so `OrgA/basal-x` no longer matches
  `OrgB/basal-x`; a local copy still matches by its directory name. `basal-calibrate --from-rows` now applies the
  same orders and layout rule as basal-serve to the file it compares with (it ignored the layout).
  [#127](https://github.com/rkinas/basal/pull/127).
- **Certified thresholds come from a true fixed-sequence test** (`basal-calibrate`, decision types and tasks): the scan
  went on past failing confidence levels until one passed, so a type whose error was just above the target was
  certified far more often than 5% of the time (seeded simulation, 800 decisions at 5.1% error and a 5% target: 19.6%;
  at 1.05% and 1%: 9.5%). The levels are now tested from the most confident down and the test stops at the first
  level that fails (4.3% and 4.5% in the same simulation). The first level tested is set by the counts alone: enough
  decisions to meet the bound with one error (93 at 5%, 473 at 1%) when the type has at least twice that many, else
  without an error (59 / 299). A type with errors among its most confident decisions can now get no threshold where it
  got one before; the reason names the first level tested. The docs no longer say that a temperature keeps the order
  of choice and score confidences (it does for yes/no only). The scan is fast on large sets: the bound is a binomial
  tail instead of a bisection, the log-factorial table is no longer copied for every level, and a level that adds no
  error needs no bound (a type or task with 50,000 decisions took about a minute, now under a second). Each
  certificate holds for one type at one target error, as the docs now say. Shipped calibration files are unchanged; a
  refit can certify less. Applied to the basal-omni-1.0 models' own calibration data, the corrected test would not
  issue 4 of their 18 per-type certificates (basal-omni-1.0-max: yes/no at 1% and score at 5%; basal-omni-1.0-mini:
  yes/no at 1%; basal-omni-1.0-ultra: score at 5%). The shipped files keep these thresholds: all four still hold on
  the held-out test data (error rates at or below their targets). [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-calibrate` warns when decisions share a group** (`basal-calibrate`): the Clopper-Pearson bound of a threshold
  counts every decision as independent, so when a type or task has more FIT decisions than groups (the claims of one
  document, the fields of one form, several questions about one state) and they share their errors, the certified
  threshold is optimistic. The report now names the decisions per group of each type and task (`fit_groups` in the
  report and in `task_gates`), and the docs state the assumption. No threshold changes.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-calibrate` input and rows are checked before the fit** (`basal-calibrate`): a labelled question with
  `ask_if` / `depends_on` could be answered null and crash the run after the whole inference; such conditions are now
  dropped (every labelled question is asked) and a missing answer is reported as a failed row. A `"group": null` or
  `"id": null` no longer puts every such line into one group "None" (one huge FIT or CERT cluster). An integer `gold` of
  a score question is always the level index, and is refused when a numeric criteria key names another level (it
  silently picked the key before). Rows with non-finite probabilities or a gold out of range, from the engine or a
  `--from-rows` file, are left out of the fit and reported; one NaN row made every temperature 0.25 before.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-finetune` keeps a shared group on one side of the split** (`basal-finetune`): a line went with the group of
  its first question only, so a per-question `group` shared by lines with other first groups (one customer asked about
  in several records) could land in both the training part and the held-out part, and the calibration fitted on
  `heldout.jsonl` then saw decisions the model trained on. Lines that share a group on any question now go to the same
  part; a line that shares no group keeps the side it had. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-selfcheck` sees bucket temperatures** (`basal-selfcheck`): a server was taken as uncalibrated when it
  reported no per-type temperatures, even with format-2 option-count bucket temperatures in use, so
  `--make-reference` could write tempered probabilities as the reference. It now checks every temperature, as
  `basal-calibrate --url` does (all 1.0, or none, is raw). [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-agree` scores decisions in the orders the server answers with** (`basal-agree`, `basal-agree --identity`):
  the decision agreement and the accuracy averaged both option orders for every model, while `basal-serve` answers
  prompt-format-2 models in the given order alone by default. Format-2 models are now scored on that order; format-1
  models keep the average of both. The readout rows and the gate are unchanged.
  [#127](https://github.com/rkinas/basal/pull/127).
- **A rank question's `prior` must be finite** (`basal-serve`): an infinite weight (`1e999` in JSON, or an integer
  beyond the largest float) passed the check and the answer failed with HTTP 500 (`inf` scores are no JSON); it now
  answers 422 as a negative weight does. [#127](https://github.com/rkinas/basal/pull/127).
- **`/v1/decisions` takes a deeply nested input** (`basal-serve`): an `input` nested a few hundred levels deep (valid
  JSON) failed with HTTP 500 from a recursive image check; it is now decided like the same state on
  `/v1/systemone`, and an image part at any depth is still refused with 400.
  [#127](https://github.com/rkinas/basal/pull/127).
- **An option key that is NaN or infinite answers 422** (`basal-serve`): a `criteria` list of a choice, multi or act
  question with `NaN` or `1e999` among its keys was decided, then the answer (with that key) failed with HTTP 500
  because it is no JSON; it is now refused before the engine runs. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-router` passes client errors on instead of failing** (`basal-router`): a state with a lone surrogate
  (`\ud800`) or a body nested too deeply for the JSON parser made the router answer 500 (hashing the routing key,
  reading the state), and an API key header with surrounding whitespace (`Authorization: Bearer ` without a token) 502;
  such requests now reach the replica and get its answer. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-interpolate` takes sharded checkpoints from the Hugging Face cache** (`basal-interpolate`): every shard of a
  downloaded repository is a link into the cache's `blobs/` folder, and the check that the index names no file outside
  the model folder followed those links, so any sharded checkpoint given as a repository id (or a snapshot folder) was
  refused as "outside the model folder". The index's paths are now checked as written (still no absolute path and no
  `..`). [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-interpolate --meta-from` another checkpoint is checked** (`basal-interpolate`): the merged model takes its
  config.json and tokenizer.json from `--meta-from`, but only the two interpolated checkpoints were compared, so a third
  checkpoint with another vocabulary or architecture gave a merged model served with the wrong tokenizer or config. It
  is now refused before anything is written unless its architecture and vocabulary are the checkpoints'.
  [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-navigate build` checks the title of a JSONL document** (`basal-navigate`): a `"title"` that was not a
  string (a number, a list) ended the build with a `TypeError` from the parser; the line is now refused with its file
  and line number, as a document without text is. [#127](https://github.com/rkinas/basal/pull/127).
- **`basal-router --ui on` no longer shows the credentials of `--route` URLs** (`basal-router`): the page's option
  list redacts URLs (no user, password, query or fragment), but a `--route SCRIPT=URL[,URL]` value did not parse as a
  URL, so `user:password@` of its first URL was shown on `/ui/state` (and its other URLs were cut off). Each URL of the
  value is now redacted on its own. [#127](https://github.com/rkinas/basal/pull/127).
- **A long first request no longer stalls basal-serve** (`basal-serve`, prompt format 2 most): the token ids of the
  option codes, computed once per server on its first prompt, were read by tokenizing that whole prompt once per code
  (255 codes with prompt format 2, 10 with format 1), so a first request with a long state held the event loop: 0.6 s
  with a 16 KB state, 3-6 s with 64 KB, 1.5-2.5 minutes with 1 MB on basal-2.0 and basal-omni tokenizers, with every
  other client and `/health` waiting. The codes are now read at the prompt's end, where its tokens are those of the
  whole prompt (the same ids on every basal tokenizer). Answers are unchanged.
  [#127](https://github.com/rkinas/basal/pull/127).
- **With the state cache on, MLX answers no longer depend on what an earlier request cached** (`--mode mlx
  --state-cache-gb`): a state computed for one request was reused by another request about the same state although
  it was computed at that request's row counts, so the second request's answers depended on the order of the requests
  (a 20-option question changed its top answer); such a request now computes its state afresh, and answers match the
  cache off within MLX's normal batch variation. [#127](https://github.com/rkinas/basal/pull/127).

# What is new in basal 2.5.3

Released 4 November 2026. Bug fixes, contributed by Dariusz Koryto and Rafal Wiktorowicz (NovaraX), and the fix of
an issue Dariusz reported. Answers to valid requests are byte-identical to 2.5.2 (checked on an H100 with
basal-omni-1.0-mini in `--mode fast`), and the prepared start-up directories shipped for 2.5.0 still load (the
compiled code is the same). Only the preset wording (#97) and `basal-bench`'s timing of llama.cpp and Ollama (#90)
change what a run gives.

- **Windows: `basal-attach` without symlink rights, portable tree ids and served names** (`basal-attach`,
  `basal-navigate build`, `basal-serve`): where symlinks are not allowed (Windows without developer mode),
  `basal-attach` copies directories and hard-links or copies files instead of failing; navigate-tree ids and groups
  use `/` on every platform; the served name and the calibration's model name are read with `pathlib`, so a Windows
  path gives the model's name, and `--model .` is served under the directory's name (it was `.`). The tests are
  portable to Windows. Contributed by Rafal Wiktorowicz (NovaraX), [#85](https://github.com/rkinas/basal/pull/85).
- **`basal-bench` times llama-server and Ollama on prompts they have to compute** (`basal-bench --modes llamacpp
  ollama`): the warm-up and the single-order call ran on the same prompt just before the timed call, so the prompt
  cache of an HTTP engine answered it almost for free, `lat1_ms` and `lat2_ms` were too low and `dec_s` too high.
  Each question of a timed call now carries a random prefix (both option orders share it, so the second order still
  reuses the first); vLLM and SGLang are unchanged, as `cold()` already clears them. Latencies of llama.cpp and Ollama
  runs rise and their throughput falls, so they are no longer comparable with earlier ones. `lat2_p95_ms` is the
  nearest-rank 95th percentile: with a multiple of 20 samples (100 with the default `--lat-n` and 105 or more
  questions) it was one rank higher. Contributed by Rafal Wiktorowicz (NovaraX),
  [#90](https://github.com/rkinas/basal/pull/90).
- **`basal-run --preset` works again** (`basal-run`): in 2.5.0-2.5.2 every line failed with `KeyError: 'q'`, because
  the summary read a preset line (a state only) as a simple line. Contributed by Dariusz Koryto (@dkoryto),
  [#91](https://github.com/rkinas/basal/pull/91).
- **Batch flags measured on a Dell Pro Max with GB10** ([HARDWARE.md](HARDWARE.md#dell-pro-max-with-gb10-batch-flags-with-basal-20)):
  bf16 basal-2.0 with PyTorch 2.11 and 2.13; the defaults are the best choice there, and `--batches compact` and the
  format-1 cascade need PyTorch 2.13 on the GB10. Contributed by Dariusz Koryto (@dkoryto),
  [#94](https://github.com/rkinas/basal/pull/94).
- **Presets pick the Polish wording for short Polish text without diacritics** (`basal-run --preset`,
  `Basal.preset`, `guard`, `route`, the framework adapters): the language of the state is now read from more signs of
  Polish (diacritics, common words, also typed without diacritics) against common English words, so "nie dziala
  logowanie" gets the Polish questions; `Basal(lang=...)` words a preset in the client's language when the call gives
  none. Answers to requests without a preset are unchanged. Reported by Dariusz Koryto (@dkoryto),
  [#92](https://github.com/rkinas/basal/issues/92); [#97](https://github.com/rkinas/basal/pull/97).
- **Tests and CI**: the tests no longer depend on the order they run in (the SDPA backend switches are restored after
  every test, [#87](https://github.com/rkinas/basal/pull/87)), on the GPU class and torch version
  ([#86](https://github.com/rkinas/basal/pull/86)), on the runner's speed
  ([#88](https://github.com/rkinas/basal/pull/88)) or on flash-linear-attention being installed
  ([#98](https://github.com/rkinas/basal/pull/98)); the CI runs the suite on two workers, macOS in about 5 minutes
  instead of 13 ([#89](https://github.com/rkinas/basal/pull/89)). Contributed by Dariusz Koryto (@dkoryto) (#86-#89).

# What is new in basal 2.5.2

Released 3 November 2026. Bug fixes, all contributed by Rafal Wiktorowicz (NovaraX). Answers to valid requests are
byte-identical to 2.5.1 (checked on an H100 with basal-omni-1.0-mini in `--mode fast`), and the prepared start-up
directories shipped for 2.5.0 still load (the compiled code is the same). **One change on the default path:** a
question with an unknown `type` was answered as `choice` and is now refused with HTTP 422 (#84).

- **The start-up 503 answers every HTTP method** (`basal-serve`): while the model loads, every method (PUT, DELETE,
  OPTIONS, PATCH, TRACE, CONNECT, any other) gets the same `503 {"status": "starting"}` with `Retry-After: 5` as GET
  and POST, not the 501 HTML page; HEAD gets the status and the headers without a body.
  Contributed by Rafal Wiktorowicz (NovaraX), [#80](https://github.com/rkinas/basal/pull/80).
- **The config probes of the default mode say why they fell back** (`basal-serve`): when a model's config.json exists
  but cannot be read (permissions, a full disk) or parsed (damaged JSON), `_gemma4`, `_recurrent` and `_gdn` print a
  `basal: warning:` line with the model and the exception instead of silently returning their default; a model
  directory without a config.json stays silent. Contributed by Rafal Wiktorowicz (NovaraX),
  [#81](https://github.com/rkinas/basal/pull/81).
- **`basal-serve` starts on native Windows, and `--quant int8` works** (`basal-serve`): the 503 start-up server called
  `os.register_at_fork`, which Windows does not have, so the server died with `AttributeError` before loading the
  model; the call is now guarded. `--quant int8` was offered by the parser and `--help` for the CUDA graph modes but
  rejected by `validate_quant`; it is accepted now, as `--mode int8` already was. Contributed by Rafal Wiktorowicz
  (NovaraX), [#82](https://github.com/rkinas/basal/pull/82).
- **Calibration files keep their provenance and the flags are honoured** (`basal-serve`, `basal-calibrate`): the
  `CALIBRATION.oN.json` file picked for the served option orders is checked for the layout like the base file;
  `GET /v1/models` reports `temperature_per_bucket` and `basal-calibrate --url` refuses a server that applies bucket
  temperatures; `--from-rows --no-calibration` ignores the baseline; `--save-rows` keeps layout, adapter and revision
  and `--from-rows` writes them to `fitted_on`. Contributed by Rafal Wiktorowicz (NovaraX),
  [#83](https://github.com/rkinas/basal/pull/83).
- **An unknown question `type` answers 422** (`basal-serve`): a question whose `type` is not choice, noul, score, act,
  multi or tool (a typo, for example) was read as `choice` and answered with 200; it is now refused with
  `INVALID_REQUEST`, as `basal-calibrate` already does for labelled data. Requests that relied on the fallback must
  send a valid type. Contributed by Rafal Wiktorowicz (NovaraX), [#84](https://github.com/rkinas/basal/pull/84).

# What is new in basal 2.5.1

Released 2 November 2026. A bug fix; defaults and answers are unchanged.

- **`--prepared auto` loads the start-up kernels shipped in the model repositories:** in 2.5.0 the server's first,
  metadata-only download brought a repository's `prepared/<key>/manifest.json` into the model's snapshot without its
  `inductor.bin`; the server took that directory as found, never fetched the kernels and compiled as on a cold start.
  Now no download takes `prepared/` along, and a prepared directory counts only when every file its manifest lists is
  there, so the server fetches the missing ones (also into snapshots 2.5.0 left incomplete). The directories shipped
  for 2.5.0 load in 2.5.1 (the compiled code is the same). On 2.5.0, download the directory once before the first
  start: `hf download Remek/basal-omni-1.0-mini --include "prepared/*"`. Answers never changed: without the kernels
  the server compiles them as before. Directories written by `basal-prepare` on your machine were not affected.

# What is new in basal 2.5

Released 2 November 2026. Default answers to decision requests are byte-identical to 2.4.1 (checked on an H100:
basal-omni-1.0-mini, basal-omni-1.0-max and basal-omni-pico with `--mode fast`, mini and pico with `--mode eager`); what
is new is opt-in unless a line says otherwise.

- **`rank`: thousands of candidates in one request (experimental):** yes / no screening in shared-context requests of
  50 candidates, then one choice question over the top 20, beyond the 255 options of a choice question (at most
  10,000 candidates per request, `--rank-max-candidates`). The choice reads the screening state again, a state-cache
  hit with `--state-cache-gb`. [NAVIGATE.md](NAVIGATE.md)
- **`basal-navigate`: retrieval by navigating a document tree (experimental):** topics, pages and passages judged level
  by level with `rank` questions, no index; a tree builder for Markdown, HTML, text and JSONL documents, optional
  k-means topics (`basal[navigate]`), budgets, pinned pages and extra candidates from your own retriever. Measured
  with basal-omni-1.0-max on one H100 against a dense 8B embedder: MultiDoc2Dial R@1 44.27 vs 34.70, ConditionalQA
  Hit@1 63.47 vs 44.28; the final choice helped on the first and lowered Hit@1 by 1.48 on the second (`top` 0 turns
  it off); 24-64 s per query (median, 8 concurrent clients). [NAVIGATE.md](NAVIGATE.md#measured-results)
- **`basal-navigate search --split-at N`: very large collections (experimental, off by default):** a level with more
  than N candidates goes out as several requests of at most N, so a tree whose levels exceed basal-serve's
  `--rank-max-candidates` (10,000) is searched without refused requests and without raising the limit; `--per-page`
  sets the last stage's passages per page from the command line. Not faster: on Natural Questions (2.68 million
  paragraphs, page levels of ~11,700 candidates, one H100) 51.6 s per question against 51.4 s with one request per
  level. Scores can differ slightly from one-request runs (at most 0.045); the first passage and the top 10 were the
  same on every measured question. [NAVIGATE.md](NAVIGATE.md#very-large-collections-experimental)
- **Tokenize once (default):** the prompts of a request share the template and the state; the server now tokenizes
  that shared part once and each prompt's own tail after it, cut after a newline where whole-prompt tokenization
  always ends a token, so the engine reads the same ids as before. For the tokenizers of the basal models (Gemma 4,
  Qwen3.5, Bielik v3), checked token for token against whole-prompt tokenization on the release request sets, `rank`
  and `basal-navigate` requests and 12,000 fuzzed state / question splits each; other tokenizers tokenize each prompt
  whole as before. A `rank` request of 300 candidates over a 12,514-token state takes 0.14 s of CPU instead of 5.77 s
  on one thread of an H100 server (0.08 s instead of 3.4 s on an Apple M4 Pro).
- **basal-viz reads Gemma 4 basal-omni text decisions:** the logit lens runs over basal-omni's text decoder with the
  output head's bias and the final logit softcap, so every layer's code distribution ends at the probabilities the
  eager engine serves. Requests with media are refused with a message (basal-viz explains text only). Gemma 4
  inspection is limited to 2,048 tokens per rendered prompt; concurrent HTTP inspections are serialized together
  with their served comparisons so layer hooks cannot capture another request's activations.
  [SERVING.md](SERVING.md#see-how-a-decision-is-made)
  Contributed by Paweł Kiszczak (@pawelkiszczak), [#75](https://github.com/rkinas/basal/pull/75).
- **basal-viz with `"facts": "auto"`:** the explained state carries the computed facts block (dates, gaps, VAT), as
  basal-serve reads it, so the page explains the prompt the served answer came from and the comparison with
  basal-serve's probabilities holds for such requests.
  Contributed by Paweł Kiszczak (@pawelkiszczak), [#73](https://github.com/rkinas/basal/pull/73).
- **basal-viz on the MLX engine (`--mode mlx` / `mlx-q8`):** on a Mac the page reads the layers of the engine basal-serve
  runs there (the `-MLX-8bit` / `-MLX-fp4` exports, bf16 weights, or 8-bit weights made at load with `mlx-q8`), with the
  codes read as that engine reads them, so it shows where a quantised model's decision forms or moves (Llama-architecture
  models; Gemma 4 basal-omni stays on the PyTorch modes). A prompt over the context is refused with HTTP 422 in every mode
  instead of running untruncated. [SERVING.md](SERVING.md#see-how-a-decision-is-made)
  Contributed by Grzegorz Brzezinka (@agentGreg), [#78](https://github.com/rkinas/basal/pull/78).
- **basal-calibrate on a Hugging Face cache snapshot:** `--model <cache>/models--<org>--<name>/snapshots/<commit>`
  records `fitted_on.model` as the repo id and `fitted_on.revision` as the commit, as basal-serve names the model, so
  the file is applied when that snapshot is served (before, the path was recorded and `--strict-calibration` refused
  the file as fitted on another model). The same holds with `--url` and `--model`; repo ids and plain directories are
  recorded as before. Contributed by Paweł Kiszczak (@pawelkiszczak), [#71](https://github.com/rkinas/basal/pull/71).
- **LoRA adapters at load** (`--adapter DIR` on basal-serve, basal-calibrate and basal-bench): an mlx-lm or PEFT LoRA
  adapter (rsLoRA too) is merged into the weights at load, with the arithmetic of PEFT's `merge_and_unload`;
  `--mode vllm` and `sglang` serve a merged copy, and `basal-fuse-adapter` writes the merged checkpoint (for GGUF,
  Ollama or llama.cpp, or to ship it). The answers equal the fused checkpoint's and PEFT's merge's bit for bit
  (Gemma 4 E4B and 31B adapters on an H100 in `fast`, `eager`, `fp8` and `vllm`, E4B in `mlx` on a Mac, and a
  basal-finetune adapter of basal-omni-pico). Calibration files record the adapter
  (`fitted_on.adapter`) and the adapter directory's own file comes first. Refused with a message: GGUF, Ollama and
  llama.cpp, FP8 checkpoints, `fast-exit`, `nvfp4`, `int8`, `vllm` for Qwen3.5 models, DoRA.
  [SERVING.md](SERVING.md#serving-modes),
  [CALIBRATION.md](CALIBRATION.md#which-model-a-file-belongs-to). Contributed by Paweł Kiszczak (@pawelkiszczak),
  [#52](https://github.com/rkinas/basal/pull/52).
- **Tests on Apple M5**: the float32 MLX tests set `MLX_ENABLE_TF32=0` (`tests/conftest.py`), since MLX runs float32
  matmuls in TF32 on an M5's GPU by default; served bf16 models are not affected. Contributed by Grzegorz Brzezinka
  (@agentGreg), [#76](https://github.com/rkinas/basal/pull/76).
- **basal-omni-pico keeps float32 on an Apple M5** (`--mode mlx`): pico's float32 compute (the default; not
  `--mlx-compute bf16`) sets `MLX_ENABLE_TF32=0` at load unless the variable is already set, so an M5's GPU does not
  run its matmuls in TF32. Not yet verified on M5 hardware; on an Apple M4 Pro the answers are byte-identical to before
  (200 prompts, and 2,000 readouts of five questions in two orders over one state).
  [HARDWARE.md](HARDWARE.md#apple-silicon)
- **basal-router: several replicas behind one port.** `basal-router --replicas URL ...`, or `--gpus 0,1` to start one
  basal-serve per GPU (stopped with the router, also when the router is killed). Requests over the same state go to the
  same replica (state-hash routing with bounded load), so its state cache keeps working; a replica that answers 503 or
  not at all gets no requests until it is ready again. On two H100s the router served 1.58x the requests of one GPU
  (twice the clients); scaling is not linear yet. [SERVING.md](SERVING.md#several-gpus-metrics-and-health-25).
- **Cascades in basal-router** (`--escalate URL --escalate-below P`): questions whose top probability is under P are
  asked again of a bigger model, and every answer says which model answered (`answered_by`). Repeat both for ordered
  levels (for example basal-omni-pico -> mini -> ultra), each with its own threshold; with two or more levels every
  answer names its level and model, /metrics counts answers per level, and a level that is down leaves the previous
  answer. On a held-out half, mini -> ultra at 0.95 served about 1.5x the requests of ultra alone on one H100 at the
  same accuracy (within 0.5 pt); at 16 clients its p95 latency is higher than ultra's. `--route SCRIPT=URL` sends states
  mostly in one script (such as Cyrillic) to their own replicas. [RESULTS.md](RESULTS.md#cascade-pico-mini-ultra).
- **`--blend` in basal-router**: the weighted mean of several models' probabilities (`--blend URL ... --blend-weights
  ...`). 0.6 ultra + 0.2 mini + 0.2 pico scored +0.45 pt above ultra alone on a held-out half (95% interval +0.09 to
  +0.81). A quality option, not a speed option: every question goes to every model. Blended answers are not calibrated;
  refit thresholds with basal-calibrate before automating them.
- **LLM fallback in basal-router** (`--fallback URL --fallback-model NAME --fallback-below T`): after the last level, a
  choice question whose top probability is still under T goes to a chat model you serve behind an OpenAI-compatible
  endpoint, which must pick one of the options; its answer (`"answered_by": "fallback"`, `"calibrated": false`) replaces
  the basal one, and the basal one stays when the endpoint fails or is late. With basal-omni-1.0-ultra and, as an
  example, Gemma 4 31B-it with thinking at T = 0.8, on a held-out half: +1.40 pt over ultra alone (95% interval +0.90 to
  +1.89; 8.4% of the questions sent), when no call is cut by the timeout. One call took 54 s at the median and 308 s at
  p95 (one H100, one request at a time); with the default `--fallback-timeout 60`, 46 of 100 calls kept the basal
  answer, about three quarters of the gain on that sample (`--fallback-timeout 600` for offline or review use). Fallback
  answers repeat only with the endpoint settings in [SERVING.md](SERVING.md#several-gpus-metrics-and-health-25)
  (batch-invariant vLLM, no prefix cache, no chunked prefill).
- **A live web page for basal-serve** (`--ui on`, default off): at `/ui`, the server's status, traffic since start
  (requests, failures, rates, p50 / p95 / p99, per endpoint), the state cache, GPU and host telemetry, the configuration
  as parsed and resolved (secrets redacted) and the last 200 requests' metadata, never their text; `--ui full` also
  shows each of those requests and its answer on a click (kept in memory; use `--api-keys` on a shared host). A request
  pays one append to a ring in memory; the rest is computed when a page polls, at most once a second. Open one page at a
  time: on one H100 (basal-omni-1.0-mini, `--mode fast`) the throughput stayed within 1% of `--ui off` with 0, 1 or 2
  pages open, and the p50 latency at 8 clients rose 0.4-2.2% with 1-2 pages and 5.2% with `--ui full` and one page
  (`--ui off`'s own p50 varied by up to 9% between passes); at 1 client the latency stayed within 0.9% and the answers
  byte-identical. A fresh server's first pass at 8 clients is slower with or without the UI. With `--api-keys` the page
  asks for a key. [SERVING.md](SERVING.md#live-web-page-25)
- **One page for basal-router and all its replicas** (`basal-router --ui on`, default off): at the router's `/ui`,
  the replicas, readiness, routing by state and by load, requests in flight, failures, the cascade / blend / fallback
  counters, traffic through the router since start and its last 200 requests (with the replica that answered), next to
  one card per replica with its own status, traffic, state cache and GPU telemetry, read from that replica's `/ui/state`
  (start the replicas with `--ui on`; one without it shows what the router knows). A request pays one append to a ring
  in memory; the replicas are read only while a page polls, at most once a second. On 2 H100 (basal-omni-1.0-mini,
  `--mode fast`, one page open) the answers at 1 client stayed byte-identical to `--ui off`, and the p50 latency at 8
  clients rose 1.3%, within `--ui off`'s own spread between passes.
  [SERVING.md](SERVING.md#one-page-for-basal-router-and-its-replicas)
- **`GET /metrics` (Prometheus) and start-up states**: basal-serve and basal-router export their counters and gauges;
  basal-serve answers HTTP 503 `{"status": "starting"}` while the model loads and warms up, and a failed start-up exits
  instead of hanging. [SERVING.md](SERVING.md#prometheus-metrics).
- **Prepared start-up** (`basal-prepare`, `--prepared auto`): the kernels tuned for this GPU and engine version are
  saved once and loaded at start-up, and the answers are byte-identical to a cold start. The model repositories carry
  `prepared/<key>/` for the H100 (basal-2.0-mini, basal-omni-pico, basal-omni-1.0-mini, basal-omni-1.0-max); `--prepared
  auto` fetches only the directory for your GPU and versions. First start on an H100 with empty caches:
  basal-omni-1.0-mini 290 -> 172 s, basal-omni-1.0-max 259 -> 164 s, basal-omni-pico 105 -> 81 s.
- **basal-omni-pico starts the same every time** on the H100 (default path): fla's kernel configs are pinned, so empty,
  warm and long-used caches give bit-identical answers. 2.4.1's pico fast answers could differ between starts (kernel
  autotuning); 2.5's do not.
- **basal-omni-1.0-ultra on a 48 GB card**: `--quant-load cpu` quantises one layer at a time on the GPU, so ultra in
  `--mode fp8` or `int8` fits a 48 GB card, and `--graph-memory-gb N` sizes the CUDA graphs for N GiB, so every GPU
  given the same N answers the same: on an H100 with 32 GB taken, 1,700 of 1,700 answers bit-identical to the unloaded
  card ([QUANTIZATION.md](QUANTIZATION.md)). Also fixed: with little free GPU memory, a prompt just past the largest
  compact graph no longer fails (HTTP 500).
- **Answer sets and abstain** (per question): `"coverage": 0.9` returns the set of options that holds the right one with
  that probability; with `"max_error"`, a choice, yes/no or score answer gets `"abstain": true` below the certified
  threshold for its type. [API.md](API.md#using-the-confidence).
- **Second read** (`--reread T`): answers below T are read again (the state twice) and the two reads combined;
  `--reread-image` reads an image again at more soft tokens.
- **Two-way models** (trained to read the state in both directions) in the fast engine, and **isolated options**
  (basal.json `"option_isolation"`) for models trained to read the options as a set.
- **Compact rows for basal-omni on Blackwell workstation GPUs** (`--batches compact`; opt-in, off by default: faster,
  but the answers differ from the default rows'): with the flex kernels (sm_120, such as the RTX PRO 6000) compact rows
  run with a flex block mask per prompt in every layer; before, they needed FlashAttention 3. One RTX PRO 6000
  Blackwell Max-Q, 16 clients, one question per request, against the default rows: basal-omni-1.0-mini 1.17-1.20x the
  questions per second, the same top answer on 98.67-99.60% of the readouts and 0-1 changed where the default's margin
  was at least 0.05; basal-omni-1.0-max 1.21-1.27x, 98.00-99.75%, 2-4 such changes (600-2,000 readouts per workload).
  Five questions over a long state are not faster. [OMNI.md](OMNI.md#what-the-engine-does-differently-for-gemma-4)
- **basal-omni-pico in the fast engine with the caches**: the state cache, several questions over one state,
  `--prefix-cache on` and `--batches compact` (with `--readout-layer on`), with answers as close to fp32 as `--mode
  eager`'s (1,700 held-out decisions, H100); compact rows serve 1.11-1.16x the short single questions per second at 16
  clients (no speed-up on long states).
- **`--long-lane` for basal-omni-pico** (`--long-lane-gdn on`; opt-in, off by default: its answers are a little further
  from float32 than `--mode eager`'s): without the option `--long-lane` stays refused for Qwen3.5 models, and the
  message names it. One H100, 1,700 held-out decisions against eager float32: with five questions per state the same
  top answer on 99.39% of 8,500 readouts against eager bf16's 99.51% (0.12 pt fewer); single questions, two option
  orders and both within 0.1 pt of eager bf16's (99.71%, 99.65%, 99.46%). No speed was measured for it.
  [SERVING.md](SERVING.md#serving-modes)
- **basal-omni-pico on a Mac**: `--mode mlx` serves it from its own Hugging Face repository (bf16 weights, computed in
  float32); on 1,700 held-out prompts its answers match CUDA eager float32 (top-1 100%). `--mode mps` stays refused for
  it.
- **basal-omni-pico on a Mac in bf16** (`--mode mlx --mlx-compute bf16`; opt-in, off by default: faster, but further
  from float32 than the default float32 compute): Apple M4 Pro, 1,700 held-out single prompts: 0.136 s per prompt
  against 0.171 s for the GGUF Q8_0 path on the same Mac (1.25x); the same top answer as CUDA eager float32 on 99.41%,
  1 changed where float32's margin was at least 0.05 (the default: 100%, 0); five questions in two option orders
  (17,000 readouts): 99.33%, 8 changed (the default: 99.98%, 0). [QUANTIZATION.md](QUANTIZATION.md#mlx-apple-silicon)
- **basal-omni-1.1-max images and audio through `--mode vllm --media on`**: the same top answer as the eager media path
  on 97.4% of images and 95.8% of clips (every one where eager's margin is at least 0.2), 2.7x / 2.9x the requests per
  second at 8 in flight; `"detail": "high"` stays on `--mode eager`. [OMNI.md](OMNI.md#vllm---mode-vllm).
- **`--mode vllm` against `--mode eager`**: vLLM reads in its own kernels, so its answers are close to eager's, not
  equal: the same top answer on 98.3% of 361 readouts (basal-omni-1.0-mini), 98.3% (basal-omni-pico), 98.6%
  (basal-omni-1.0-max) and 97.6% (basal-omni-1.1-max) on an H100; answers may differ on near-ties, and vLLM's default
  preset varies from run to run. `--vllm-preset deterministic` gives reproducible answers, bit-identical to 2.4.1's on
  four models; it is refused for basal-omni-pico before vLLM starts (vLLM has no batch-invariant kernel for its Gated
  DeltaNet layers).
- **`--vllm-overlap on`** (`--mode vllm`; opt-in, off by default: a little faster, and the answers differ from off's):
  up to four engine calls in flight through vLLM's async engine, batched together by its scheduler. One RTX PRO 6000
  Blackwell Max-Q, 16 clients, basal-omni-1.0-mini and 1.0-max: 1.01-1.07x the questions per second (1.21x for mini on
  2,000 development decisions, one per request), the same top answer as off on 98.17-99.65% of the readouts, 2-6
  changed where off's margin was at least 0.05 (600-2,000 readouts per workload); two runs with off differed about as
  much. With `--media on` it batches requests with media too (off: one call per request): basal-omni-1.1-max on one
  H100 at 8 clients, new images 1.18-1.49x the requests per second; audio clips about the same as off (0.89-1.23x);
  the same requests again 1.35-1.50x. The same top answer as off on 99.68% of 310 images and 99.65-100% of 285 clips
  (no change where off's margin was at least 0.05), accuracy -0.32 / 0.00 to -0.35 points.
  [OMNI.md](OMNI.md#vllm---mode-vllm)
- Experimental `--deterministic --lanes N` (still behind `BASAL_EXPERIMENTAL_LANES`): now exact, not yet faster.
- **Ready question sets and agent frameworks**: presets (triage, moderation, compliance) in `basal-run --preset` and
  `Basal.preset`; `guard_input`, `guard_output` and `route_intent` (Python and TypeScript), strict or permissive, whose
  default thresholds are hand-picked, not certified (with `max_error` they use the served model's own calibration per
  question type); thin LangChain, LlamaIndex and CrewAI tools over the HTTP API (`basal.adapters`).
  [SERVING.md](SERVING.md#agent-frameworks-and-ready-question-sets-25).
- **TypeScript client** (`clients/typescript`, no runtime dependencies): typed questions and answers, answer sets,
  abstain, `ask_if` / `depends_on`, images and errors; build it from the repository (not on npm yet).
- **Other /v1/systemone servers and clients**: the Python client talks to other servers of the same request shape (a
  bearer key, list criteria, noul answers that carry only `noul`); basal-serve takes `ask_if` / `depends_on`, an
  `images` alias and `--error-format openai`. [API.md](API.md#requests-from-other-v1systemone-servers-clients).
- **basal-attach**: serve a chat model that was never trained on basal (Gemma 4, Qwen, ...) as a decision model; it
  starts uncalibrated and basal-calibrate fits it on your labelled requests.
  [SERVING.md](SERVING.md#attach-a-model-that-was-not-trained-on-basal).
- **basal-agree**: any backend against the native engine: top-answer agreement with a 95% interval, |Δp|, paired
  accuracy, and whether each question gets the same answer alone as in a request.
- **basal-finetune**: LoRA on your own labelled decisions ([FINETUNE.md](FINETUNE.md); tested on Apple Silicon with
  basal-omni-pico, other GPUs not yet). **basal-selfcheck** compares your setup with shipped reference answers, and
  [OLD_GPUS.md](OLD_GPUS.md) runs basal-omni-pico on older GPUs (GTX 10xx, RX 480 / 580, Intel Iris Xe) through
  llama.cpp's Vulkan backend.
- **basal as the local backend of your decision code** ([BACKEND.md](BACKEND.md), a one-function example) and a basal
  skill for coding agents (`skills/basal`).
- **Accuracy by document length**: [RESULTS.md](RESULTS.md#accuracy-by-document-length) and each model card show
  accuracy per document-length bucket, with the number of items in each. The calibration report shows the temperatures
  as served.
- **The state cache keeps branches**: cached states that share a history are all kept, and a request continues from the
  longest one it can extend. On branching agent histories (H100) it reused 1.6-1.7x the prefix tokens of the cache
  before it, with answers as close to the uncached ones. Contributed by Marcin Brzeżański (@marcinbrzezanski),
  [#56](https://github.com/rkinas/basal/pull/56).
- **Continuous integration**: every pull request runs ruff and the CPU tests on Linux and macOS. Contributed by Dariusz
  Koryto (@dkoryto), [#53](https://github.com/rkinas/basal/pull/53).
- **`basal-interpolate`: linear weight interpolation of two checkpoints** that share a base model (WiSE-FT, model
  soups), streamed tensor by tensor; quantized or mismatched pairs (tensors, config, tokenizer) are refused before
  anything is written. [INTERPOLATION.md](INTERPOLATION.md). Contributed by Dariusz Koryto (@dkoryto),
  [#60](https://github.com/rkinas/basal/pull/60).
- **API keys, CORS and request IDs for `basal-serve`:** opt-in `--api-keys` protects HTTP and MCP routes (except
  `GET /health`), `--cors-origins` enables browser access from listed origins, and every response carries an
  `x-request-id` header (also without these flags). Contributed by Paweł Kiszczak (@pawelkiszczak),
  [#68](https://github.com/rkinas/basal/pull/68).
- **basal-router passes API keys on:** a client's `Authorization` / `X-API-Key` header goes, as it came, to every
  replica its request reaches (never to `--fallback`), so replicas started with `--api-keys` (the same key file on
  each) check it as when called directly. The router checks no key itself. Requests without a key are sent as before.
  [SERVING.md](SERVING.md#api-access)
- **A Python client for every question type** (`basal.client`): methods for `multi`, `act`, `tool`, `classify`,
  `verify`, `compress` and `extract` next to `choice`, `yes_no` and `score`; `decide` with question builders for several
  questions in one request; `AsyncBasal` for asyncio; the server's status codes as `InvalidRequest` (422),
  `OutOfMemory` (503, retried with `retries=`) and `ServerError` (500), all still a `RuntimeError`; `models()`,
  `health()` and your own httpx client (`http=`). Existing calls are unchanged.
  [INSTALL.md](INSTALL.md#nvidia-gpu-the-basal-engine-recommended). Contributed by Dariusz Koryto (@dkoryto),
  [#58](https://github.com/rkinas/basal/pull/58).
- **MCP model selection:** servers configured with a model list expose `list_models` and optional `model` arguments on
  `decide` and `decide_many`; `basal-mcp --model NAME` forwards that model on each request.
  Contributed by Paweł Kiszczak (@pawelkiszczak), [#66](https://github.com/rkinas/basal/pull/66).
- **`GET /v1/models` reports certified thresholds and context.** Calibration thresholds are listed per question type when
  the calibration matches the served model; context metadata includes its limit, overflow policy and truncation head share.
  Contributed by Paweł Kiszczak (@pawelkiszczak), [#64](https://github.com/rkinas/basal/pull/64).
- **Serving errors:** invalid `max_error` and set bounds are rejected before inference; error responses include a `code`
  (`INVALID_REQUEST`, `OUT_OF_MEMORY` or `INTERNAL_ERROR`) and 422 responses include `detail`.
  Contributed by Paweł Kiszczak (@pawelkiszczak), [#62](https://github.com/rkinas/basal/pull/62).
- **Fix: task questions next to a question named `<task>::<part>`**: such a name is one of the task's expanded
  questions, so the task read that question's answer as its own (a `classify` named `task` answered with the label of a
  `choice` named `task::labels`) and the other answer was dropped. In a request with task questions a name with `::`
  is now refused (HTTP 422), as a task question's own name already was. Reported by Sourcery's review of #58.
  Contributed by Dariusz Koryto (@dkoryto), [#59](https://github.com/rkinas/basal/pull/59).
- **Fix: replicas that basal-router starts listen on 127.0.0.1** (`--gpus`): they took basal-serve's default host,
  0.0.0.0, so the network could reach them past the router (and past its `--host`). A `--host` after `--` still
  applies.
- **Fix: a request with an empty `"questions"` object** is refused with HTTP 422 (`INVALID_REQUEST`, "must name at
  least one question"); before, it reached the engine and failed with HTTP 500 (2.4.1 too).
- **`POST /v1/decisions`: OpenAI's Decisions API on basal-serve.** `client.decisions.create` of the OpenAI Python SDK
  works against basal-serve: predicate, choice and score questions are decided as the System One request they stand
  for (predicate as noul), with the same probabilities as `/v1/systemone`, and answered in OpenAI's shape; errors in
  OpenAI's error shape. [API.md](API.md#openais-decisions-api-post-v1decisions).
- **LM Studio serves basal as a decision model** (GGUF, prompt-format-2 models): `basal-export-gguf --systemone`
  writes llama.cpp's decision metadata into a copy of a `-GGUF` file: basal's prompt as a template and the calibrated
  temperatures; the weights are not touched. LM Studio 0.4.26 or newer then answers choice, yes/no and score questions
  on its own `/v1/systemone` and `/v1/decisions`, up to 26 options, without `basal-serve` in front (`llama-server`
  too). Against `basal-serve --mode gguf` on the same files (Apple M4 Pro, 620 questions per model): the same prompts
  token for token and the same top answer on every question answered, probabilities within 0.0041; LM Studio stops a
  request after 30 s, which 5 long requests of the 4.5B hit (split long states or send fewer questions per request; for
  long documents `basal-serve --mode gguf` has no such limit). `act`, `multi`, `tool`, the certified thresholds and more
  than 26 options stay with `basal-serve`. [INSTALL.md](INSTALL.md#lm-studio-gguf-as-a-decision-model).
- **`--mlx-forward basal` on Apple Silicon** (opt-in; the default `mlx-lm` is unchanged): basal's own forward over
  mlx-lm's layers for Llama and Gemma 4. The layers from the last one with its own keys and values on run at the
  readout rows only, the GPU starts early, and the projections that read one input become one matrix where a check at
  load finds the same bits. basal-omni-1.0-mini-MLX on an Apple M4 Pro: one prompt 225 -> 131 ms, one question in two
  orders 222 -> 179 ms, one prompt over 3,000 tokens 5.3 -> 3.0 s; basal-2.0-mini-MLX-8bit 2-4% faster on short
  prompts. Top answers equal the default path on 184 of 184 readouts per model. Details in
  [QUANTIZATION.md](QUANTIZATION.md#mlx-apple-silicon).
- **basal-omni-1.0-ultra in int8 for GPUs without FP8** (opt-in, ultra only): `--mode int8` uses block FP8's layout
  with int8 values (128 x 128 weight blocks, 128-feature activation tiles, exact int32 sums per block) for Ampere and
  newer, with its own `CALIBRATION.int8.json`. 99.4% of top answers as bf16; the answers accepted at the 1% target
  0.52% wrong (bf16 0.47%). Max failed the same check. Details in
  [QUANTIZATION.md](QUANTIZATION.md#int8-for-gpus-without-fp8-25).
- **`--state-cache-bits 8`** (opt-in, with `--state-cache-gb` / `--prefix-cache`): cached states kept as 8-bit integers
  with a scale per group (keys per channel, values per token), about 1.7x as many states per GB. On
  basal-omni-1.0-max, answers over cached states agree with uncached ones on 99.45% of top answers. The accepted
  answers' error at the 1% target is 0.85%, against 0.81% with the 16-bit cache. 4 bits failed the same check.
- **basal-omni-1.0-ultra in block FP8 or NVFP4** (opt-in, ultra only): `--mode fp8` quantises ultra's bf16 weights as
  they load (128 x 128 block scales, the first and last 2 layers in bf16): one 80 GB H100 at 1.35x the decisions/s of
  bf16 and 53 instead of 74 GB at 16 clients; the state cache is off in block FP8 (`--state-cache-gb` is not used, with
  a warning at start-up; announced for 2.5.1, not delivered yet). `--mode nvfp4` with ultra's calibrated input scales and its own calibration
  file: 2.3x bf16's scoring speed on Blackwell, 2.4% of top answers change. Other basal-omni models are refused in both
  modes; they failed the accuracy check. Details in
  [QUANTIZATION.md](QUANTIZATION.md#basal-omni-10-ultra-quantised-at-load-time-25).
- **Fix: FP8 checkpoints load without a bf16 copy on the GPU** (`-FP8` repositories, `--mode fast` and `--mode fp8`):
  the loader built the whole bf16 model on the GPU before it read the checkpoint, so basal-omni-1.0-ultra-FP8 needed
  about 95 GB and ran out of CUDA memory on an 80 GB H100. The model is now built without its weights and the
  checkpoint's tensors become its parameters: ultra-FP8 serves on one 80 GB H100 in both modes (44.8 GB after
  start-up). Checkpoints that fitted before load the same tensors bit for bit and give the same answers.
- **Fix: edited chat states with the state cache** (`--mode fast --state-cache-gb`): a state whose last turn was
  replaced, continued from a cached one inside a sliding layer's window, could read GPU memory that was never zeroed,
  and the request failed with HTTP 500 ("Out of range float values": NaN answers). On basal-omni-1.0-ultra (one H100,
  `--graph-memory-gb 4 --state-cache-gb 5`) 27 of 1,248 edited-chat requests failed before the fix and 0 after; 2.4.1
  had the same bug (2 of 624). Those buffers are zeros now; at 1 client every other answer is byte-identical to before.
- **Option-order check and averaging** (opt-in): `basal-bench --order-check` measures how often the top answer flips
  when the options are reversed or rotated, and what averaging gains; `basal-serve --order-average K` serves the mean
  over K option orders, every order reading the request's state once. Off by default: answers are unchanged.
  [SERVING.md](SERVING.md#serving-modes).
- **No first-request stalls in `--mode strix`** (AMD Strix Halo): start-up compiles every Triton kernel copy a request
  can need. Triton compiles a kernel once per tile config and per class of each length argument (1, a multiple of 16,
  other); the start-up of 2.4.1 and earlier ran two lengths only, so the first request that needed a new copy waited
  0.2-0.3 s for each (in the request matrix, with an empty Triton cache, the first S request with 1 question took
  1.82 s instead of 0.18 s). basal-2.0-4.5B on the contributor's Radeon 8060S: no kernel compiled during 152 requests of 90-16,000
  tokens (before: 13 copies in 4 requests, 2.7 s), the same probabilities to the bit on 2,362 prompts; start-up about
  5 s longer at the first start on a machine, about the same once Triton's disk cache holds the copies. Details in
  [STRIX_HALO.md](benchmarks/STRIX_HALO.md#what---mode-strix-does). Contributed by Michał Kardyś (@kardysm),
  [#51](https://github.com/rkinas/basal/pull/51); the stall was first seen by @piotrkowski in
  [#21](https://github.com/rkinas/basal/pull/21). `--mode strix` stays community-maintained, not yet verified on our
  hardware ([HARDWARE.md](HARDWARE.md#amd-strix-halo-experimental-community-maintained)).
- **Starts after a reboot reuse the compiled code** (`--mode fast`): torch.compile's cache moves from Inductor's default
  `/tmp/torchinductor_<user>`, which a reboot empties on most systems, to `~/.cache/basal/torchinductor`
  (`TORCHINDUCTOR_CACHE_DIR` still takes precedence), as `--mode tpu` keeps JAX's in `~/.cache/basal/jax`. RTX 4060 Ti,
  the first start after a reboot: basal-2.0-mini 417 -> 238 s, basal-2.0-4.5B 823 -> 519 s; every probability
  bit-identical to a cold start; the cache takes about 55 MB for both models. Contributed by Miłosz Kucharski
  (@Butterski), [#47](https://github.com/rkinas/basal/pull/47).
- **Less host work in the CUDA cascade** (`--mode fast`, basal-2.0): the pass 2 without a CUDA graph runs kernel by
  kernel and waits on the CPU; the cascade (2.3.5) now merges its two attentions in one compiled kernel per layer
  instead of ~15 small ones and calls FlashAttention's op directly, not through torch's `varlen_attn` (a Python
  custom op that also allocated a random-number state per call). A100, basal-2.0-mini, one client, against the dense
  pass: 40 questions over a 1.5k-token state 1.07x -> 1.11x, compress 1.15-1.37x -> 1.19-1.44x; pass 2 alone for 40
  questions 62.4 -> 48.6 ms (basal-2.0-4.5B: 117 -> 99 ms); every probability bit-identical to 2.3.5.
  `fast-nocompile` keeps the merge op by op. Contributed by Miłosz Kucharski (@Butterski),
  [#44](https://github.com/rkinas/basal/pull/44).
- **`--compile-scope layer`** (`--mode fast`, the Llama-based basal-2.0 models; opt-in, off by default: a much shorter
  start-up, but the answers differ from the whole-model compile's): torch.compile compiles one decoder layer, called
  for every layer, instead of the whole model, so start-up compiles a layer instead of 32-60. The same transformers
  layers as the whole-model compile; kernels fuse within a layer only, so probabilities move by bf16 rounding. One
  H100, basal-2.0-mini, cold compile caches, 840 readouts: start-up 47 s against 228 s; the same top answer as a
  whole-model cold start on 98.69% (829) and as another on 98.33% (826), the changed ones near-ties (margins up to
  0.044 against the first, one at 0.058 against the second). Two whole-model cold starts agreed with each other on
  98.3-98.5% there. RTX 4060 Ti (the contributor's measurement): graph warm-up basal-2.0-mini 235 -> 95 s,
  basal-2.0-4.5B 515 -> 251 s, single questions 2-3% slower on mini. bf16 Llama weights only (FP8 / NVFP4, Gemma 4,
  Qwen3.5 and --lean are refused). Contributed by Miłosz Kucharski (@Butterski),
  [#49](https://github.com/rkinas/basal/pull/49).
- **State cache on Apple Silicon** (`--mode mlx`, opt-in): `--state-cache-gb N` and `--prefix-cache on` work on the
  Mac as on the CUDA graph engine, with both `--mlx-forward` paths. A request whose state (or template prefix) is
  cached computes only its questions. The probabilities equal the server without the cache bit for bit: MLX picks its
  matmul and attention kernels by the shape of the call, so the cached path runs its forwards at the uncached
  forward's row and key counts (zero rows and keys added). A state that begins with a cached one (a growing agent
  trace or chat) computes only its new tokens where that keeps the bits (basal-2.0-mini: from about 1,024 tokens on;
  basal-omni: never, it is computed afresh). Apple M4 Pro, basal-2.0-mini-MLX-8bit and basal-omni-1.0-mini-MLX, both
  forwards, 1,032 readouts per run: every probability equal to the cache off. p50 on basal-2.0-mini: five questions
  about a ~1.5k-token state 1.10 -> 0.33 s, one question 0.51 -> 0.09 s.
  [HARDWARE.md](HARDWARE.md#apple-m4-state-cache-on---mode-mlx). Contributed by Grzegorz Stark (@gstark0),
  [#50](https://github.com/rkinas/basal/pull/50).
- **`GET /metrics` additions:** the engine version (`basal_build_info{version,model,mode,layout}`), the state cache's
  evictions and prefix hits, and a cache read that never waits for the engine's lock (the last values and their time
  instead). [SERVING.md](SERVING.md#prometheus-metrics). Contributed by Marcin Brzeżański (@marcinbrzezanski),
  [#48](https://github.com/rkinas/basal/pull/48).
- **Development commands:** `make help` lists them: `make setup`, `make test`, `make serve MODE=...`, `make bench`,
  `make run`, `make loadtest`, and `make check`, read-only pre-commit checks with pinned versions (Python syntax and
  undefined names, merge markers, private keys, TOML / YAML / JSON / JSONL syntax), no Git hook installed.
  [CONTRIBUTING.md](../CONTRIBUTING.md#development-commands). Contributed by Paweł Kiszczak (@pawelkiszczak),
  [#46](https://github.com/rkinas/basal/pull/46).
- **A Triton kernel for basal-omni's 512-wide global layers** (`--global-attn triton`, Hopper; opt-in, off by default:
  faster on long states, but the answers differ from the default FlexAttention path's): single prompts and the states
  of multi-question requests run basal's own causal kernel in the global layers. One H100, five questions over 24k-32k-
  token states at 4 clients, against the default: basal-omni-1.0-mini 1.10x the questions per second, the same top
  answer on 99.67% of 600 readouts, none changed where the default's margin was at least 0.05; basal-omni-1.1-max
  1.16x, 98.33%, 4 changed; basal-omni-1.0-ultra 1.03x, 99.0%, 2 changed (15k-17k tokens: 1.07-1.10x).
  [OMNI.md](OMNI.md#what-the-engine-does-differently-for-gemma-4)
- **Known limit:** repeated requests over long states: with `--mode fast` on one H100, basal-omni-1.0-ultra gives
  bit-identical probabilities for the same 24k-32k-token request sent again (one at a time) in 95 of 100 cases, as 2.4.1
  did; basal-omni-1.0-mini in 100 of 100. Ultra's answers on long states are not guaranteed to be bit-stable.
- **Known limit:** with `--mode fast` and `--state-cache-gb`, a rare race can fail one request with HTTP 500 (an error
  about FX symbolic tracing): about 1 request in 8,000 in our tests; the server recovered and kept serving (retry the
  request). Present since 2.3.1. `--state-cache-lock on` (opt-in) removes it at a cost: on one H100
  (basal-omni-1.0-max, 8 clients, 8,740 requests) 0 failed instead of 1, but 8.19 instead of 8.88 requests/s (-8%) and
  a p50 of 630 instead of 577 ms; the top answers agreed with the uncached ones as without it (99.24% vs 99.25%). A fix
  without that cost was announced for 2.5.1 and is not delivered yet: `--state-cache-lock on` is the way to avoid it.

# What is new in basal 2.4.1

- **Shorter start-up of the graph engine** (`--mode fast`): every CUDA graph is warmed up once before its capture
  instead of three times (pass-2 graphs: twice). torch.compile compiles and cuBLAS and Triton set up at the first
  call; the further calls ran the same kernels again. RTX 4060 Ti 16 GB, the graph warm-up: basal-2.0-mini 468 ->
  323 s, basal-2.0-4.5B 1,094 -> 680 s (with the pass-2 graph budget it needs there); the same GPU memory and speed,
  every probability bit-identical (420 readouts per model). On an H100 with a warm compile cache start-up is 15-40%
  shorter (basal-omni-1.0-max 201 -> 121 s). Contributed by Miłosz Kucharski (@Butterski),
  [#43](https://github.com/rkinas/basal/pull/43).
- **Prompt layouts** (`--layout`, prompt-format-2 models trained on them): besides the
  canonical layout (the state first, shared by a request's questions), `state_twice` reads the state twice and
  `qfirst` puts the question before the state too, one pass per question, for clients who want the state read knowing
  the question rather than the shared state cache. The codes, the prefill and the readout tokens are the same; the
  canonical prompt is bit-identical to 2.3.5. Each layout loads its own `CALIBRATION.<layout>.json` (basal-calibrate
  `--layout` fits one); `--state-cache-gb` and `--prefix-cache` need the canonical layout.

# What is new in basal 2.4

- **Qwen3.5 models in the fast engine** (`--mode fast`, `fast-nocompile`), such as basal-omni-pico (0.8B: 18 Gated
  DeltaNet layers and 6 attention layers). 2.3.2 refused them there: the engine shared a request's state between its
  questions as attention keys and values only, and the Gated DeltaNet layers lost their recurrent state. The port
  (`basal/gdn_graph.py`) keeps the CUDA graphs, batching and readout of the fast engine and carries the state:
  - the state pass writes, for every request state, the recurrent state of each Gated DeltaNet layer (16 heads x 128 x
    128 in fp32, 1 MB per layer) and the last inputs of its short convolution, at the state's last token (rows are
    padded on the right; padding gets no update and no decay, so the padded row ends in the same state);
  - the question pass runs one row per question and option order, each from that state and over the state's keys and
    values: a question's text under its two option orders runs once per order, since one recurrent state cannot
    continue into two branches of one packed row;
  - the Gated DeltaNet layers run fla's kernels (flash-linear-attention, as in the eager reference), their short
    convolution included, at fixed shapes inside the CUDA graphs; `--mode fast` compiles the layer code between them
    (norms, projections, gates, rotary embedding, MLP), and the projections that read one input are one GEMM.
  Checked on one H100 with basal-omni-pico against `--mode eager`, on 1,700 held-out decisions as single questions,
  five questions over one state, two option orders, and both (17,000 prompts): in fp32 the top answer agrees on
  99.94-99.99% (max |dp| 0.009), so the port computes what eager computes. In bf16, as served, `fast` is about as
  close to the fp32 answers as `eager` is (99.44-99.65% against 99.48-99.71%, by shape). `--deterministic` against batched
  serving on the 10,606 decisions of the dev set: the same top answer on 99.83% (`eager`: 99.42%), accuracy as
  `eager`'s (+0.00 points). Speed over HTTP (`eager` in brackets): one question over a 1.5k-token state 13.5 ms at
  one client (47.0), 135 decisions/s at 16 clients (31.7); five questions 26.6 ms (111.4), 400 questions/s (41.1);
  five questions over a 3k-10k-token state 91 ms (926), 94 questions/s (6.4). One question over a long state is
  slower than `--mode vllm` (46 against 39 ms). Details in
  [HARDWARE.md](HARDWARE.md#basal-omni-pico-qwen35-gated-deltanet-on-one-h100).
- **The same probabilities in every start** for basal-omni-pico, with fresh or reused compile caches: its compiled
  layer code runs in Inductor's deterministic mode, as basal-omni's since 2.3.4, so no reduction config is picked by
  timing. On one H100, three starts (empty caches, warm caches, empty again) gave bit-identical probabilities on 300
  single questions and 100 five-question requests with both option orders; the speed is the same within run-to-run
  noise. fla's own Triton kernels still pick their launch configs by timing at their first launch; Triton keeps those
  picks across starts only with `TRITON_CACHE_AUTOTUNING=1`, and such a long-used cache can hold other picks than a
  clean start (in our runs: other probabilities on 282 of 300 single questions with no top answer changed, and on all
  1,000 five-question rows with 9 top answers changed). Recorded fla configs per GPU are planned for 2.5.
- **Without `--mode`** a Qwen3.5 model now runs `fast` on Hopper (H100, where the port passed its gates) when fla is
  installed (`pip install flash-linear-attention`), and `eager` elsewhere.
- **Still refused for Qwen3.5 models** (before loading, each with what to use instead): `fp8`, `nvfp4`, `fast-exit`,
  `mps`, `--batches compact`, `--state-cache-gb`, `--prefix-cache`, `--template-prefix on`, `--readout-layer on`,
  `--lean`, `--long-lane`. Other recurrent models (Qwen3-Next, Mamba and other hybrids) stay refused by every
  shared-prefix engine and run `eager`.
- **Other models are unchanged**: basal-2.0-mini (default and compact rows), basal-2.0-4.5B (compact rows) and
  basal-omni-1.0-mini in `--mode fast` give bit-identical probabilities to
  2.3.5 (4,960 of 4,960 readouts on an H100).

# What is new in basal 2.3.5

- **Compress and many-question requests faster on CUDA** (`--mode fast`, the Llama-based basal-2.0 models, bf16 on
  sm80+ GPUs where torch's varlen attention runs with per-sequence key counts): a pass 2 without a CUDA graph whose
  rows hold 1,024 or more tokens (every `compress` request, dozens of questions over a state) attends to the state's
  keys and values as pass 1 wrote them and, per trie block, to its own ancestors (torch's varlen attention), merged by
  log-sum-exp, instead of one masked call over concatenated and repeated keys; elsewhere the dense pass runs as before.
  Compress over 1.5k-6k-token documents 1.14-1.39x faster (basal-2.0-mini and basal-2.0-4.5B, RTX 4090 and A100), 40
  questions 1.07-1.11x, 2.1-2.5 GB less GPU memory for the largest of them; smaller requests run as before,
  bit-identical. Answers within bf16 rounding: against fp32, mean |Δp| 6.9e-3 (the dense bf16 pass: 7.0e-3).
  Contributed by Milosz (@Butterski), [#39](https://github.com/rkinas/basal/pull/39).
- **basal-2.0-4.5B on 16 GB cards** (`--mode fast`; RTX 4060 Ti 16 GB, 4080, 5060 Ti): the graph engine captures its
  pass-2 graphs (the questions over a state) only while 1.5 GiB of GPU memory stays free after each capture, the
  smallest (commonest) shapes first; every plain graph is captured as before, and a pass 2 without its graph runs
  uncompiled, as for shapes beyond the grid. Each captured graph keeps device memory for its kernels (about 19.5 MB
  per pass-2 graph on the 4.5B), so the 264 of them kept 2.3.3 from starting on 16 GB. RTX 4060 Ti 16 GB: 80 of 264
  pass-2 graphs, 14.4 GB after start-up, 22.6 single questions per second, 9.7 questions per second five at a time
  over 1.5k-token states, no errors; very large `compress` requests (6k-token documents) can still run out of memory
  there without the CUDA cascade. On 24 GB and larger cards every graph is captured as before, the probabilities
  bit-identical (420 of 420, RTX 4090); where graphs are left out, the requests that would have used them change by
  bf16 rounding only (same top answer on 200 of 200, max |Δp| 0.04). Contributed by Miłosz Kucharski (@Butterski),
  [#41](https://github.com/rkinas/basal/pull/41).
- **Checked on one H100** (basal v2.3.4 against 2.3.5, `--mode fast`): every probability bit-identical on the usual
  paths (basal-2.0-mini and 4.5B, default and compact rows, basal-omni-1.0-mini; 5,800 identity readouts), the same
  graphs, GPU memory and start-up time. With torch 2.13 (#39 needs its varlen attention; torch 2.11 keeps the dense
  pass): compress 1.18-1.30x faster on mini and 1.27-1.49x on the 4.5B, 40 questions 0.90x / 1.11x, the same top
  answer on 240 of 240 decisions per model (max |Δp| 0.031). With a 16 GB budget simulated on the H100 the 4.5B kept
  200 of 264 pass-2 graphs (compact rows) and 2.0 GB free, its identity readouts the same as with every graph.

# What is new in basal 2.3.4

- **Less GPU memory for basal-omni in the graph engine** (`--mode fast`): basal-omni's CUDA graphs are now warmed up in
  the usual order (so torch.compile compiles the same kernels) and captured largest first, as basal-2.0's are since
  2.3.3 (#37). The pass-2 graphs over states beyond the largest root graph come last, each captured as it is warmed
  up, so their graph-pool limit still holds. H100 after start-up: basal-omni-1.0-mini 27.8 -> 18.9 GB (graph pool
  10.6 -> 1.7 GiB), basal-omni-1.0-max 45.3 -> 31.3 GB (16.2 -> 2.3 GiB); the same 520 graphs, every probability
  bit-identical (840 identity readouts per model), the same start-up time and throughput (mini: 197-198 against 2.3.3's 201-216 single questions per second
  at 32 clients, which moves this much between runs, 185-189 against 186-187 questions per second five at a time;
  max: 183 against 186, 52.5 against 52.8). Milosz (@Butterski) wrote the same change in
  [#40](https://github.com/rkinas/basal/pull/40), in parallel with ours and 17 minutes earlier, following his own #37;
  his A100 numbers (graph pool 4.5 -> 3.2 GiB with default rows, 420 readouts bit-identical) and his test of the exact
  set of captured graphs add to ours.
- **The same probabilities in every run** (basal-omni, `--mode fast`): Inductor timed some RMSNorm reduction kernels
  at their first launch and kept the faster reduction block (4,096 or 2,048 values per step, timings within 1% of
  each other). The block sets the order of the sum, so two processes could answer differently: on an H100, two runs
  of basal-omni-1.0-mini on fresh compile caches differed in 485 of 840 identity readouts (top answer in 7), a cold
  and a warm cache in 400 (top answer in 4; 2.3.2 and 2.3.3). The Gemma 4 forward now compiles in Inductor's
  deterministic mode, where such a kernel has one config, chosen without timing: two cold runs and a warm one give
  840 of 840 bit-identical readouts. `TORCHINDUCTOR_DETERMINISTIC=0` turns it off. Against 2.3.3 the top answer
  moved in 2-13 of 840 identity readouts, about as much as 2.3.3 moved between its own runs (4-7), with no loss of
  accuracy on 1,700 QD items: basal-omni-1.0-mini 82.47% -> 82.76% (7 newly right, 2 newly wrong, McNemar p 0.18),
  1.0-max 85.12% -> 85.18% (1 newly right). basal-2.0 is unchanged (its compiled kernels have no timed choice that
  changes the numbers): 4,120 of 4,120 readouts bit-identical to 2.3.3.
- **`--deterministic` with basal-omni** still runs one request per forward. Batch-invariant kernels (fixed-tile GEMMs,
  a row-wise RMSNorm, FlashAttention 3 with the window kept) made basal-omni-1.0-mini and 1.0-max bit-identical alone
  and in any batch (840 of 840 readouts each), but batched they served fewer decisions per second than one request
  per forward (H100, mini: 154 instead of 163 single questions per second at 32 clients, p50 15 instead of 9 ms;
  136 instead of 140 questions per second five at a time; start-up 3 minutes longer), so they are not in this
  release; a faster batch-invariant GEMM is future work. `--deterministic` itself serves as in 2.3.3, with the
  smaller graph pool (mini 164 / 138, max 88 / 56; 100 of 100 answers identical alone and under load).

# What is new in basal 2.3.3

- **Less GPU memory for basal-2.0 in the graph engine** (`--mode fast`): the captured CUDA graphs of a family write
  their outputs into one shared buffer (each graph kept its own hidden states in the graph pool: 169 plain graphs on
  basal-2.0-mini), the pass-2 graphs share one mask buffer, the 12 pass-2 graphs that pass 1 can never fill (8 rows over
  roots of 2,304-3,072 tokens) are no longer captured, so the key / value buffer holds 16,384 tokens instead of 24,576,
  and the captures warm up on one stream (each new stream kept its own cuBLAS workspace). RTX 4090 after start-up:
  basal-2.0-mini 12.7 -> 10.0 GB (compact rows 18.7 -> 17.6 GB), basal-2.0-4.5B 24.1 -> 20.5 GB of the card's 24.6;
  every probability bit-identical (420 readouts per model and batching mode), the same decisions per second (128.7 /
  128.4 single questions, 53.4 / 54.5 questions per second five at a time over 1.5k-token states) and start-up time.
  Contributed by Milosz (@Butterski), [#35](https://github.com/rkinas/basal/pull/35).
- **Compact rows on 16 GB and 24 GB cards** (`--batches compact`): the graph engine warms every CUDA graph up in the
  usual order (so torch.compile compiles the same kernels) and then captures them largest first. Captured smallest
  first, each larger graph took new memory in the shared graph pool instead of reusing what the smaller ones had freed
  (basal-2.0-mini with compact rows: 9.0 GiB of graph pool, now 1.0). The compact graphs also share one output buffer.
  basal-2.0-mini with compact rows now starts on an RTX 4060 Ti 16 GB (9.1 GB; out of memory before), with 117.6
  instead of 57.4 decisions per second on single questions; basal-2.0-4.5B with compact rows starts on an RTX 4090
  (18.4 GB; out of memory before), 131.8 instead of 70.0 decisions per second. RTX 4090 after start-up: mini with
  compact rows 17.6 -> 9.4 GB, without 10.0 -> 9.0 GB, 4.5B 20.5 -> 19.3 GB; every probability bit-identical (420
  readouts per model and batching mode), the same decisions per second as before where both start.
  Contributed by Milosz (@Butterski), [#37](https://github.com/rkinas/basal/pull/37).
- **Checked on one H100** (basal v2.3.2 against 2.3.3, `--mode fast`): GPU memory after start-up basal-2.0-mini 10.8 -> 7.1 GB (compact rows 16.6 -> 7.3 GB), basal-2.0-4.5B 20.1 -> 15.2 GB (compact rows 27.3 -> 15.4 GB), so the 4.5B with compact rows now fits a 24 GB card ([#33](https://github.com/rkinas/basal/issues/33)); 10,872 of 10,872 readouts bit-identical (default and compact rows, `--readout-layer on`, `--prefix-cache` with `--state-cache-gb`, basal-omni-1.0-mini), decisions per second within run-to-run noise.
- **Long states on the CPU without dense masks** (`--mode mps --device cpu`): the branch pass attends to the state's
  keys and values as they are and, per trie block, to its own ancestors, merged by log-sum-exp (the softmax over all
  keys, summed in another order), so it needs no `[N, P + N]` mask and no copied keys, and a request with many
  questions is no longer split with the state recomputed per part. basal-2.0-mini fp32, a 3,278-token state, 6 CPU
  cores: 40 questions 105 -> 92 s, 120 questions 313 -> 207 s (the state once instead of 3 times), peak memory -0.5 /
  -0.75 GB (about half the peak memory on many-question requests), the same top answer on 160 of 160 (max |Δp|
  9e-6). On 32 threads of a Xeon 8460Y+ the 40-question case runs at about the same speed (0.94-1.04x), 150 questions
  1.24x faster. Contributed by Milosz (@Butterski),
  [#34](https://github.com/rkinas/basal/pull/34).
- **Windows:** `--batches compact` and `--gemma-attn flex` / `fa3` are refused with the reason where torch is built
  without FlashAttention or Triton is not installed (the Windows wheels), instead of failing at the first request.
  basal reads and writes its text files (calibrations, question and input files, decision logs) as UTF-8 on every
  system; on Windows it used the locale code page before. A file basal wrote on Windows with non-ASCII text (such as
  Polish questions) does not load as UTF-8: convert it once, on the machine that wrote it,
  `python -c "import locale, pathlib, sys; p = pathlib.Path(sys.argv[1]); p.write_text(p.read_text(encoding=locale.getpreferredencoding(False)), encoding='utf-8')" FILE`,
  or write it again ([#38](https://github.com/rkinas/basal/pull/38), @lukaszpodgorski-pl).
- **Docs:** Apple M5 Pro results for basal-2.0 with `--mlx-packed` and the first basal-omni numbers on an M5 (HARDWARE.md, OMNI.md; Kamil, @kamilrosa, [#36](https://github.com/rkinas/basal/issues/36)); basal-omni-pico (0.8B, Qwen3.5) in the README model table; the basal-omni-1.0-ultra `-GGUF` link.

# What is new in basal 2.3.2

- **Models with Gated DeltaNet layers** (Qwen3.5, such as the 0.8B pico): `--mode fast`, `fast-nocompile`,
  `fast-exit`, `fp8`, `nvfp4` and `mps` refuse them before their weights are downloaded or loaded, and without
  `--mode` they run in `eager` (CUDA and Apple Silicon). Those engines share a request's state as attention keys and
  values only, so the recurrent state of the Gated DeltaNet layers was lost: 2.3.1 served the pico in `fast` (the
  CUDA default) with wrong answers and no error. The pico served without `--mode` on an H100: `eager`, top answer as
  the trainer's readout on 99.65% of 1,700 held-out decisions in bf16 (99.94% in fp32, max |dp| 0.005). The fast engine for
  these models comes in 2.4.
- **`--mode gguf` on hybrid and recurrent models** (GGUF architecture `qwen35`, Mamba, RWKV, the others llama.cpp
  flags): one prompt per `llama_decode`. On the CPU, llama.cpp returned non-finite probabilities whenever a decode held
  several prompts of such a model (300 of 300 held-out prompts at 16 per call, every request with several questions). The
  pico's Q8_0 now: no non-finite probability, top answer as eager on 99.0% of 300 held-out decisions on 16 CPU threads,
  99.0% of 1,700 on an H100, 99.0% of 300 on an Apple M4 Pro (Metal); five-question requests answered on all
  three. A request's state is computed once per question and option order for these models.
- **`--mode fp8` below compute capability 8.9** (Ampere: RTX 3090, A100) stops before loading the model and suggests
  `--mode fast`; torchao failed after the load before (#33, @krzysztofkaminski).
- **Facts block** (@agentGreg): amounts with a dot thousands separator ("10.000,00 zł", #31); "roku" after a date is
  not a one-year duration (#32).
- Other models are unchanged: a Qwen3 model (attention only) and basal-omni-1.0-mini still default to `fast`, with the same answers
  as 2.3.1 on 200 held-out decisions (the same probabilities on every item, max |dp| 0).

# What is new in basal 2.3.1

- **basal-omni's fast mode on Blackwell workstation GPUs** (sm_120, such as the RTX PRO 6000): `--gemma-attn auto` is
  FlexAttention there, with tiles for their 99 KB of shared memory per block, and basal-omni without `--mode` runs
  `fast` on them as on Hopper. Gate on an RTX PRO 6000: every path of the fp32 identity check 1.000 (mini, 1.0-max),
  dev v2 port gates pass, automated share at 1% with the shipped calibration within 0.07 points of eager's (mini
  -0.07, 1.0-max -0.05), 2.2-4.1x eager on single questions and 14-22x with five over a long state. vLLM stays faster
  for single 1.0-max questions there (8.9 against 5.0 decisions per second).

- **Incremental states** (`--mode fast` with `--state-cache-gb N`): a request whose state begins with a cached state - a
  growing agent trace or chat history, or an edited one up to the edit - computes only its new tokens over the cached
  keys and values, and the grown state replaces the old entry. Same answers as computing the whole state (fp32: every
  top answer, max |dp| 9e-6; bf16: 1.000 at margin >= 0.2; mini, 1.1-max, basal-2.0-4.5B, edited traces included).
  One H100, an agent loop growing to ~10k tokens: step 12 in 0.19 s instead of 0.39 s on basal-2.0-4.5B and 0.27 s
  instead of 0.79 s on basal-omni-1.1-max (16 traces at once: 1.2-1.3x).
- **Long states in chunks:** a state too long for one forward (half the free GPU memory after start-up) is prefilled in
  2,048-token chunks over the keys and values before them, so basal-omni-1.0-ultra answers 76k- and 82k-token states on
  one 80 GB H100 (2.3.0: out of memory beyond ~32k; 82k with 5 questions: 46 s), also while short requests are being
  served; a forward that runs out of memory anyway is redone in chunks, and the server frees the GPU memory of a
  failed request (before, the next requests failed too).
- **Long states and busy servers in `--mode eager`:** basal-omni-1.0-ultra answers 32k- to 82k-token states in eager
  mode too, on one 80 GB H100 (2.3.0: out of memory from 32k on; 82k with 5 questions: 99 s, also while 16 short
  requests at a time are being served). Above 16k tokens the attention runs in smaller pieces; up to 16k nothing
  changes (dev v2: the same probabilities, bit for bit, on mini, 1.1-max and ultra). Ultra in eager also serves 16
  requests at a time now: 2.04 decisions per second without errors, where 2.3.0 failed 452 of 480 requests. It ran out
  of memory holding keys and values nothing read, and a failed request kept its GPU memory until a garbage collection.
- **Faster `--mode eager` for basal-2.0 and other non-Gemma models on CUDA:** no cuDNN attention in eager, as in the
  fast engine. It built a new plan for every new prompt length (0.5 s a request on an H100). basal-2.0-4.5B: one
  request at a time 52 ms instead of 591 ms (median), 16 at a time 7.35 instead of 4.95 decisions per second; dev v2
  as served: the same top answer on 0.9998 of decisions at margin >= 0.2, accuracy 70.24 -> 70.29%. basal-omni
  (Gemma 4) ran without it already.

- **Questions over long states: no first-use stalls, and faster** (`--mode fast`, basal-omni). The second pass (the
  questions over a state) compiled its attention for a new shape class the first time one came up under load, 1.8-2.4
  s with every request in flight waiting (4-5 times in a first run of five questions over 3k-10k-token states); the
  classes are now compiled at start-up. Questions over 3.5k-8k-token states run as captured CUDA graphs instead of
  kernel by kernel (at most 1 GB more GPU memory; 70 MB on mini). One H100, five questions over 3k-10k tokens: mini
  21.9 -> 33.7 questions per second at 16 in flight in a first run, +5-6% at 1 and 32; 1.1-max 10.3 -> 11.8, +3-4%;
  ultra, single questions and basal-2.0 as before (within run-to-run noise); dev v2 as two runs of 2.3.0 differ
  (0.9994-1.0000 of top answers at margin >= 0.2). The server also keeps its start-up objects out of full garbage
  collections (up to 1.4 s each by the end of start-up; one stalled a request for 2.9 s on basal-2.0-4.5B).
- **Less GPU memory for basal-2.0 in the graph engine:** 8 MB cuBLAS workspaces per captured CUDA graph for every model
  (2.3.0: basal-omni only; `CUBLAS_WORKSPACE_CONFIG` unless you set it): 0.6-0.9 GB less GPU memory, 100 s faster
  start-up on basal-2.0-4.5B (452 s instead of 554 s on an H100), the same speed; dev v2 top answers as two runs of
  2.3.0 differ.
- **Faster sentence splitting for `compress`.** With `unit: "sentence"`, the word before each sentence end was searched
  from the start of the text (and retried at every position of a long token), O(n²) per document; it is now read
  backwards from the sentence end (a 98k-character document: 13 s on the event loop before the 600-unit refusal, now
  4 ms). Same units as before. Contributed by Milosz (@Butterski), [#16](https://github.com/rkinas/basal/pull/16).
- **`--mode gguf` uses every physical core.** llama.cpp in process ran its own default of 4 threads; it now takes
  PyTorch's thread count (the physical cores within the process's CPU affinity, or `OMP_NUM_THREADS` /
  `torch.set_num_threads`). basal-2.0-mini Q8_0 on a 6-core CPU: 1.34× faster on 16 recorded requests, probabilities
  bit-identical (each logit is still one dot product in one thread). Builds with every layer on Metal or CUDA are not
  affected. Contributed by Milosz (@Butterski), [#20](https://github.com/rkinas/basal/pull/20).
- **`--mode mps` on the CPU** (`--device cpu`, the default without Apple Silicon): the packed engine (SOAM) computes a
  request's state once for all its questions and option orders, where `--mode eager` computes it once per prompt.
  basal-2.0-mini, `--dtype float32`, a 6-core Zen 2: three task requests (41, 24 and 10 prompts) 838 s -> 88 s, 9.6x,
  the same top answer on 75 of 75 readouts (max |Δp| 4e-6); single questions as fast as in `eager`. `--device cuda` is
  refused (that is `--mode fast`). Contributed by Milosz (@Butterski), [#26](https://github.com/rkinas/basal/pull/26).
- **Status codes and load for process managers.** basal-serve answered every failed request with HTTP 422; now 422
  means an invalid request, 503 that the GPU ran out of memory (retry later or elsewhere) and 500 any other server
  error, with the same `{"error": ...}` body. `GET /health` also returns the requests in flight as `running` and
  `queued` (waiting for the engine), so a manager can tell when the server is idle ([API.md](API.md)). Suggested by
  @edurdias, [#22](https://github.com/rkinas/basal/issues/22).
- **`basal-calibrate --strict` says when it tested nothing.** The family check needs 30 CERT decisions of a type in a
  family (`--min-family`); with fewer in every family it passed without a test. It still passes, but now prints
  "0 families tested" for each such type on stderr and in the report. Reported by @agentGreg,
  [#19](https://github.com/rkinas/basal/issues/19).
- **`basal-calibrate` says up front when a file is too small for a target.** Before any model readout, it checks
  every question type and task against each `--targets` value. When the FIT decisions could not certify the target
  even if all of them were accepted and correct (1% needs 299 without an error, 5% needs 59), it prints a warning with
  the count, the gap and how many more items to label, and repeats it at the end of the run. A threshold certified on
  FIT whose CERT decisions are too few to confirm it (CERT upper bound above the target) is now flagged in the report
  and on stderr; the threshold is kept. Feedback from BRAUN SI / NovaraX.
- **Apple M5 Pro in HARDWARE.md.** `basal-bench` tables for basal-1.0-4.5B and -1.5B on an M5 Pro (20-core GPU): bf16
  is 2.0-2.5x faster than on the 40-core M4 Max and 4.2-5.5x faster than fp32, so two sentences written for the M4
  Max (latency scaling with the core count, fp32 close to bf16) now say that they do not hold for the M5 chips.
  Measured by Kamil (@kamilrosa), [#7](https://github.com/rkinas/basal/issues/7).
- **`--mlx-packed`: two option orders in one forward on Apple Silicon** (opt-in, `--mode mlx`, basal-1.x and
  basal-2.0). Since 1.5.0 the MLX backend computed the prefix shared by a question's option orders in one forward and
  the option blocks in a second, and every forward reads all the weights. With `--mlx-packed` a group of at most 512
  tokens is one packed row with explicit positions and a block mask, and the rows of several requests share a forward
  (at most 2,048 tokens each). Two orders: basal-1.0-4.5B 118 -> 68 ms on an M5 Max, basal-1.0-1.5B 158 -> 130-136 ms
  on an M4 Pro; the same decisions as the default path at margin >= 0.2. It stays opt-in because the automated share
  at 5% of basal-2.0-4.5B-MLX-8bit's shipped calibration moved by -0.20 pt [-0.60, +0.20] (QUANTIZATION.md).
  Root cause in [#27](https://github.com/rkinas/basal/issues/27), contributed by Grzegorz Brzezinka (@agentGreg),
  [#28](https://github.com/rkinas/basal/pull/28).
- **`--lean on --tree flex` is refused before the model is resolved** also on CUDA GPUs without FlashAttention 3,
  where choosing the default mode resolved the model first (offline: a download error instead of the refusal;
  `tests/test_lean.py` failed on those GPUs). Contributed by Milosz (@Butterski),
  [#30](https://github.com/rkinas/basal/pull/30).
- **Compact rows on any sm80+ GPU** (`--batches compact`; `auto` unchanged): single prompts packed back to back without
  padding ran only with FlashAttention 3 (Hopper); elsewhere they now run through torch's varlen attention (its
  FlashAttention 2), with the template prefix. basal-2.0-mini on an RTX 4060 Ti 16 GB: single questions 66.8 -> 109.4
  decisions/s (+64%), the same top answer on 58 of 58 answers; about 2.4 GB more GPU memory, and five questions over
  ~1.5k tokens (unchanged path) 5.6% slower there with the card full. On an H100 with the kernel forced
  (`--attn fa2`): single questions +16% (basal-2.0-mini and 4.5B), five questions unchanged, 5.8-7.2 GB more GPU
  memory, the same top answer on every dev v2 decision with margin >= 0.2 ([SERVING.md](SERVING.md)); `auto` gave
  bit-identical dev v2 answers there. On a Blackwell RTX PRO 6000 (sm_120, no FlashAttention 3, so `auto` runs no
  compact rows): single questions +18% (mini) and +13% (4.5B), five questions unchanged, the same top answer on 7,632
  of 7,632 and 9,047 of 9,049 dev v2 decisions with margin >= 0.2. The start-up line names the compact kernel.
  Contributed by Milosz (@Butterski), [#29](https://github.com/rkinas/basal/pull/29).
- **Also from the community:** the calibration report's per-type ECE as `basal-serve` applies the temperatures
  ([#24](https://github.com/rkinas/basal/pull/24)), the per-type label count for the 1% target in CALIBRATION.md
  ([#25](https://github.com/rkinas/basal/pull/25)) and the Apple M5 Max benchmark tables in HARDWARE.md
  ([#18](https://github.com/rkinas/basal/pull/18)), by Grzegorz Brzezinka (@agentGreg); `--mode strix` reproduced on a
  second Strix Halo (ROG Flow Z13), bit-identical edge cases and a similar speed-up, by @piotrkowski
  ([#21](https://github.com/rkinas/basal/pull/21)).

# What is new in basal 2.3

- **vLLM: KV-sharing fast prefill for basal-omni-1.0-mini, 1.43x / 1.60x** (`--mode vllm`, on by default for Gemma 4
  E2B / E4B; `--vllm-fast-prefill off` restores 2.2). Its last 18 of 42 layers reuse earlier layers' keys and values,
  so during prefill they run at the answer position only. One H100, against 2.2's vLLM path: 60.8 vs 41.5 decisions/s
  for one question over a ~1.5k-token state, 39.0 vs 24.2 questions/s for five questions over 3k-10k tokens; the same
  top answer as eager on 0.9994 of dev v2 decisions with margin >= 0.2, automation at 1% with the shipped calibration
  within 0.2 points of eager. [OMNI.md](OMNI.md#vllm---mode-vllm)
- **vLLM: images and audio for basal-omni-1.0-mini** (`--mode vllm --media on`): the same prompts and media tokens as
  `--mode eager --media on`, all prompts of a request in one vLLM call. On the omni media check set: 96.5% / 98.3% the
  same top answer as the eager media path (all where eager's margin >= 0.2), 6.0x / 7.9x the requests per second
  (images / audio, 8 in flight). basal-omni-1.1-max is refused (its images and audio did not match the eager path).
- **vLLM: `--vllm-preset deterministic`** for repeatable answers: batch-invariant kernels without the prefix cache and
  chunked prefill; two runs of basal-omni-1.1-max at 32 in flight gave bit-identical probabilities. Costs throughput (1.1-max 0.64x single questions, 0.22x five questions over a long state); automation
  at 1% with each model's shipped calibration within 0.2 points of eager. Presets load `CALIBRATION.vllm.<preset>.json`
  when a model ships one.
- **`basal-loadtest --seed`:** synthetic states from another seed, so a repeated load test does not answer from the
  prefix cache of an earlier one.

- **basal-omni in `--mode eager` computes a request's state once for all its questions.** The eager backend runs
  Gemma 4 through the engine's own forward (`basal/gemma4.py`, transformers' modules and weights): a request's state
  and media run once and every question and option order runs over them, the image and audio encoders once per
  request, and mini's 18 KV-sharing layers only where the answer is read. On one H100 at 16 requests in flight, five
  questions over a 3k-10k-token state: mini 1.6 -> 15.3 questions/s, max 0.7 -> 4.5; one question: mini 10.0 -> 17.2
  decisions/s. Agreement with the 2.2 forward on dev v2: 1.000 (mini) and 0.9997 (max) on decisions with margin >=
  0.2. `--eager-forward hf` keeps the 2.2 path. [OMNI.md](OMNI.md#what-the-engine-does-differently-for-gemma-4)
- **`--eager-attn auto` (opt-in, basal-omni in `--mode eager` on Hopper):** FlashAttention 3 in the sliding-window
  layers and the memory-efficient kernel (keys and values copied per head) in the 512-wide global layers. One H100 at
  16 in flight, against the default math kernel: mini 17.2 -> 24.4 decisions/s and 15.3 -> 19.0 questions/s over long
  states, max 5.0 -> 8.7 and 4.5 -> 7.6. Top answers equal to the 2.2 forward on 0.9995 (mini) and 0.9991 (max) of the
  dev v2 decisions with margin >= 0.2.
- **`--ple-offload on` (basal-omni mini, `--mode eager`):** the 5.6 GB per-layer embedding table stays in host memory
  and only the rows of each forward's tokens go to the GPU: 5.2 GB less GPU memory at about 4% fewer decisions per
  second, the same answers. For mini on smaller GPUs.
- **`--mode eager` avoids a torch attention bug.** Before torch 2.14.1, SDPA's memory-efficient kernel returns wrong
  attention for keys and values expanded from one key / value head at some query lengths (pytorch/pytorch#191937):
  transformers passes such a view with an attention mask, and basal-omni-1.0-max was off by 6.2 in code log-prob on a
  1,857-token prompt. The eager backend now runs every model's transformers forward without that kernel on CUDA with
  older torch (2.2 did so for Gemma 4 only).

- **basal-omni in the CUDA graph engine, 3-6x 2.2's eager** (`--mode fast`; without `--mode`, the default for basal-omni on
  Hopper GPUs with FlashAttention 3; text). Gemma 4 runs
  through the engine's own layer code: SOAM's packed row and two passes over its sliding-window and global layers (the
  window is a condition on positions inside the trie mask), key / value buffers per layer type, E4B's KV-shared layers
  and the last own-key layer at the answer rows only, the fp32 readout with the softcap. On Hopper: FlashAttention 3 in
  the sliding layers, FlexAttention in the 512-wide global ones, merged projections, compact rows, compiled; elsewhere
  the math kernel of `--mode eager` (`--gemma-attn`). One H100, against 2.2's `--mode eager`: 1.1-max 16.2 vs 4.8 decisions
  per second on single questions (vLLM bf16: 16.7) and 10.6 vs 0.72 questions per second with five questions over a long
  state; mini 61.2 vs 10.0 and 21.4 vs 1.6; ultra 6.1 vs 2.0 and 4.8 vs 0.28. Same answers within bf16 rounding (dev
  v2, 10,606 decisions: 0.998-0.999 of the top answers at margin >= 0.2; with the shipped calibration files the
  automated share at 1% within 0.1 points). Without `--mode`, basal-omni runs `eager` on other GPUs (in 2.2 it stopped
  at start-up). On an RTX PRO 6000 Blackwell (`--mode fast --gemma-attn flex`, opt-in until its calibration
  check): mini 23.2 vs 5.6 and 18.4 vs 0.85, 1.0-max 5.0 vs 2.3 and 5.3 vs 0.37 (vLLM is faster there for single max
  questions). [OMNI.md](OMNI.md#what-the-engine-does-differently-for-gemma-4)
- **Less GPU memory for basal-omni in the graph engine:** 8 MB cuBLAS workspaces per captured graph
  (`CUBLAS_WORKSPACE_CONFIG` unless set; 32 MB each by default), no image / audio towers (text only), and long states
  keep only the sliding layers' last window of keys and values (ultra's 10k-token states ran out of memory on 80 GB).

- **Faster preparation of large requests.** The prompt language is detected from the state once per request in task
  expansion and once in question preparation, not once per question: an English state was re-scanned for Polish
  diacritics for every question (a 40k-character `compress` request with 326 questions: 509 ms, now 2 ms; 50 task
  questions: 79 ms, now 2 ms in task expansion). Same languages as before. Contributed by Milosz (@Butterski),
  [#17](https://github.com/rkinas/basal/pull/17).

Release notes: [v2.3.0](https://github.com/rkinas/basal/releases/tag/v2.3.0).

# What is new in basal 2.2

**Engine v2.2.0: calibration on your own data, for every basal model**

Label a few hundred of your own requests, run `basal-calibrate`, and serve the file it writes. The probabilities, and
the `max_error` thresholds that decide what may be automated, are then certified on your data, not ours. A hosted
decision API cannot be recalibrated on your data; a basal model can.

```bash
basal-calibrate my_labelled.jsonl --model Remek/basal-omni-1.0-max --mode eager    # writes CALIBRATION.custom.json
basal-serve --model Remek/basal-omni-1.0-max --mode eager --calibration CALIBRATION.custom.json
```

- **Task thresholds from your labels.** `basal-calibrate` now takes labelled `classify`, `verify` and `extract`
  questions and certifies the `automated` flag of their answers (`task_thresholds`), by the same bound as the decision
  types, on the answers as served. A file with task questions only keeps the decision calibration and adds the task
  thresholds (experimental task types were removed in 3.0.5).
- **`extract` fields report `automated`**, like `classify` and each `verify` claim.
- **A few dozen labels are enough to start.** Below `--min-per-type` decisions, a type's temperature is blended with
  the shipped one in proportion to the labels you have (`--min-blend`, from 10), instead of being left as shipped.
- **Your data, measured as served.** The report shows how the file you would otherwise serve (the shipped one, or
  `--calibration FILE`) does on your held-out decisions: the share it automates at each target and its error, each
  type at the threshold basal-serve applies (2.1 compared the pooled threshold, which basal-serve does not apply to
  prompt-format-2 models). `--report-only` prints the report without writing a file.
- **A file knows its model.** `fitted_on` records the model and its Hugging Face revision; `basal-serve --calibration`
  warns when a file was fitted on another model or revision (and reports it in `GET /v1/models`), and
  `--strict-calibration` refuses it.
- **Measured on a new domain** (basal-omni-1.0-mini on typed-decisions, test split): the shipped file's 1% setting
  would automate 12.6% of decisions at 8.0% error there; calibrated on the train split, the calibration error falls
  from 0.268 / 0.106 / 0.104 to 0.083 / 0.073 / 0.052 (choice / yes-no / score) and nothing is automated above its
  target. [The example](CALIBRATION.md#example-a-new-domain-measured)
- **Fix:** a looser `max_error` target no longer keeps a stricter threshold than a tighter one (the scan could stop
  early at 5% and automate fewer decisions than at 1%); also in the task thresholds.
- **basal-omni on GGUF and MLX (text only).** `--mode gguf --gguf <file>` runs a GGUF conversion of basal-omni-1.0
  through llama.cpp (Metal, CUDA or CPU; llama-cpp-python 0.3.36 or newer) and `--mode mlx` / `mlx-q8` the bf16
  weights through mlx-lm on Apple Silicon. Q8_0 and Q6_K pass the port gate against bf16; Q5_K_M and Q4_K_M do not.
  `--mode gguf` loads `CALIBRATION.gguf.json` when the model ships one. [OMNI.md](OMNI.md#gguf-llamacpp-ollama-and-mlx-text)
- **New model repositories:** `-GGUF` (Q8_0, Q6_K) and `-FP8` (`--mode vllm`) of basal-omni-1.0-mini and -max, each with
  a calibration fitted on the port's own readouts (GGUF: on Q8_0); 8-bit `-MLX` ports (`--mode mlx`,
  `CALIBRATION.mlx.json`) of 1.0-mini, 1.0-max and 1.1-max. `VLLM_BATCH_INVARIANT=1` gives repeatable answers
  in `--mode vllm` ([OMNI.md](OMNI.md#serve)).
- **From the community.** `basal-export-gguf` (Piotr Durlej, #8; extra `basal[gguf-export]`) converts a basal model
  to GGUF, or repairs an existing GGUF file, with the tokenizer fix of the `-GGUF` files, so that llama.cpp and Ollama
  tokenize like the Hugging Face tokenizer ([GGUF.md](GGUF.md#convert-yourself)). Two experimental,
  community-maintained engines for the Llama-architecture models (basal-1.5, basal-2.0), both opt-in: `--mode tpu`
  (Kuba Sołtys, #15; extra `basal[tpu]`) in JAX / XLA on a Google TPU, and `--mode strix` (Michał Kardyś, #14) with
  Triton kernels for AMD Strix Halo. Their numbers in [HARDWARE.md](HARDWARE.md) are the contributors' measurements.
  `basal-viz` (@lukaspoloki, #2) opens a local page that shows every step of a decision, next to the served answer
  ([SERVING.md](SERVING.md#see-how-a-decision-is-made)).
- Every other request takes the same code path as in v2.1.0.

Release notes: [v2.2.0](https://github.com/rkinas/basal/releases/tag/v2.2.0).

# What is new in basal 2.1

**Engine v2.1.0: task types (experimental)**
- Four task types on the same API, for the basal models you already serve (no new model): **`classify`** (labels with
  a rubric each), **`verify`** (is each statement supported, contradicted or not stated by the state), **`compress`**
  (the sentences, lines or paragraphs needed for a question, as shorter text for another model) and **`extract`** (a
  JSON schema filled with values taken exactly from the document, with character offsets).
- Each task is expanded into the decision types over the shared state, so it costs about as much as the decisions it
  asks: no text is generated, and `extract` values are always exact text of the document.
- Measured on public sets the models were not trained on, with basal-omni-1.0-max (formerly documented in TASKS.md;
  experimental task types were removed in 3.0.5). Experimental: the API may change, and the `automated` flag of a task
  answer needs thresholds fitted for that task.
- Every other request takes the same code path as in v2.0.0 (on basal-omni-1.0-max, 23,276 of 23,278 served-check
  answers were the same; the two others were near-ties).

**New models (Hugging Face, Sat 17 Oct, 09:00 CEST)**
- **basal-omni-1.0-ultra** (31B, Gemma 4 31B; text and images): Werdykt 0.879, the highest of the basal models; and
  **basal-omni-1.0-ultra-FP8** for `--mode vllm` (text only).
- **basal-omni-1.1-max** (*experimental*): basal-omni-1.0-max with extra training on the task formats, better on the
  tasks and slightly behind 1.0-max on general decisions; 1.0-max stays the default (formerly in TASKS.md; experimental
  task types were removed in 3.0.5).

Release notes: [v2.1.0](https://github.com/rkinas/basal/releases/tag/v2.1.0).

# What is new in basal-2.0


**Models**
- A family of three: **basal-2.0-mini** (1.5B, fastest), **basal-2.0** (4.5B, main model, with an experimental
  thinking mode) and **basal-2.0-max** (11B, most accurate). Weights in bf16, plus **FP8** (NVIDIA Hopper and
  Blackwell), **GGUF** (Ollama, llama.cpp) and **MLX 8-bit** (Apple Silicon).
- **Prompt format 2**: up to **255 options per question** (basal-1.5: 10), read in one forward pass with **one option
  order** by default (basal-1.5 read two orders). See [FORMATS.md](FORMATS.md).
- On **Werdykt**, the hidden Polish–English decision benchmark, every tier is above its basal-1.5 counterpart (+1.2 /
  +0.7 / +1.1 points for mini / 4.5B / max) with a lower calibration error (0.035 / 0.060 / 0.044 against
  0.086 / 0.068 / 0.074), and faster. Not everything improved: on a panel of 10 public English decision tasks all three
  are below basal-1.5 (−2.1 / −3.6 / −1.8 points). All numbers: [results against basal-1.5](RESULTS.md#results-against-basal-15).
- **Calibration** with a temperature per question type and option-count bucket, fitted on question families the model
  was not trained on. It is cautious on new tasks: the shipped files certify a 5% error target but no 1% target (one
  port file excepted), so `max_error: 0.01` defers every decision ([using the confidence](API.md#using-the-confidence)).
- **Thinking mode** (4.5B, *experimental, off by default*): `--think auto` writes a short reasoning note for uncertain
  questions before deciding. On Werdykt it lowered accuracy and calibration and cut throughput; we recommend leaving it
  off ([thinking mode](THINKING.md#thinking-mode-experimental)).

**basal-omni-1.0 (experimental): images and audio**
- Two models on Google Gemma 4: **basal-omni-1.0-mini** (4B, Gemma 4 E4B) and **basal-omni-1.0-max** (12B). They answer
  the same typed questions over the same API, and with `--media on` a request may also carry **images and audio**
  (`"media"`).
- On Werdykt: 0.769 (mini) and 0.823 (max), against 0.721 for basal-1.5 (4.5B) and 0.773 for basal-1.5-max.
- Trained on text decisions only: Gemma 4's own encoders read the images and audio zero-shot, and media answers use
  the text calibration. `--mode eager` only for now. See [images and audio](INSTALL.md#images-and-audio-basal-omni-experimental)
  and [OMNI.md](OMNI.md).

**Engine v2.0.0**
- **Faster serving on one GPU**: compact batching (single prompts packed into one row with FlashAttention 3 varlen),
  the prompt template computed once at start-up, a scheduler that keeps long requests from delaying short ones,
  merged projections and FlashAttention 3 on Hopper, native ModelOpt FP8 checkpoints in `--mode fp8`.
- **One engine for text and media**: the eager backend serves the basal-omni models (Gemma 4 architecture) and, with `--media on` and
  the `basal[media]` extra, requests with images and audio (`"media"`, `"detail"`, `"lang"`). In every model it now
  reads option codes in fp32, reads left-padded prompts at their own positions and prefills long prompts in
  2,048-token chunks.
- **New question type `tool`**: the next tool (or answer directly / ask the user / no suitable tool) from OpenAI, MCP
  or Anthropic tool definitions, also as a set of tools (*experimental*).
- **MCP for agents** (*experimental*): `basal-serve --mcp on` also serves the decisions as an MCP server at `/mcp`
  (tools `decide` and `decide_many`), and `basal-mcp` connects a running server to agent hosts over stdio
  ([MCP](MCP.md#mcp-basal-as-a-tool-for-agents)).
- **`multi`** gains set objectives (`iou`, `f1`, `exact`) and `exclusive` / `fallback` labels.
- **`basal-calibrate`**: fit the temperatures and certified confidence thresholds on your own labelled requests.
- **`--deterministic`** serving (answers independent of load), **`--orders 1 | 2 | auto`**, long states truncated in
  the middle instead of refused (`--context-overflow`), option-code logits in fp32 in every backend.
- The engine still serves basal-1.5 and basal-1.0 models (prompt format 1) with the same API.

Full list: [release notes](https://github.com/rkinas/basal/releases/tag/v2.0.0). Details of the experimental features:
[FEATURES.md](FEATURES.md).

# Previous releases: basal-1.5 and basal-1.0

**basal-1.5** (October 2026; mini 1.5B, 4.5B, max 11B, with FP8 / NVFP4, MLX 4-bit / 8-bit and GGUF ports) remains
available on Hugging Face ([collection](https://huggingface.co/collections/Remek/basal-15-6ac0de0e9199d121c6adac20))
and is served unchanged by this engine (`--model Remek/basal-1.5-4.5B`; two option orders by default). Its release
README, with the full Werdykt board of that release: [v1.5.0](https://github.com/rkinas/basal/tree/v1.5.0).

**basal-1.0** (September 2026; 4.5B and 1.5B, plus FP8 / NVFP4 ModelOpt checkpoints) remains available on Hugging Face
(`Remek/basal-1.0-4.5B`, `Remek/basal-1.0-1.5B`). Its full tables, methods and limitations are in the
[basal-1.0 technical report](basal-1.pdf) and the [v1.0.1 README](https://github.com/rkinas/basal/tree/v1.0.1).
The engine serves basal-1.0 models unchanged; `fast-exit` and the `vllm` mode with the ModelOpt checkpoints work as
before. The Apple Silicon engine modes (`mps`, `gguf`, `mlx-q8`) and the Apple Silicon engine study were contributed
by Paweł Kiszczak ([#4](https://github.com/rkinas/basal/pull/4)).
