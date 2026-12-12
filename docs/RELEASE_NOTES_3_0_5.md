# basal 3.0.5 release notes

basal 3.0.5 follows 3.0.3 (3.0.4 was an internal build and was not published). It serves the basal-cortex 1.0 looped models, adds chat beside the decisions on one port (experimental), and fixes basal-omni on Apple Silicon and the state cache with `--llama-graph on`. Every other model, and every looped checkpoint from 3.0.3, is served as in 3.0.3, apart from the fixes of the pre-release review: some of them change answers that were wrong, on the engine and in the case each one names. Released [[DAY]] December 2026. [WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-305) lists every change. To upgrade from 3.0.3: `pip install -U "basal-engine[fp8]"`; nothing else is needed, and a few things happen once ([below](#upgrading-from-303)).

## Looped models: basal-cortex 1.0

`basal-cortex` is now basal's main architecture for 12B+ models, launching as a **7-model text-only `v1.0` lineup** (unused multimodal parts of the base model are omitted from the checkpoint files, with zero change to answer probabilities) — three **16-bit** models (**`Remek/basal-cortex-1.0-max`** 12B Dense, **`Remek/basal-cortex-1.0-expert`** 26B-A4B MoE, **`Remek/basal-cortex-1.0-ultra`** 31B Dense) and three **mixed-precision `EDGE` editions** (**`Remek/basal-cortex-1.0-edge`** 12B at `13.27 GiB` ready VRAM, **`Remek/basal-cortex-1.0-expert-edge`** 26B-A4B MoE at `24.4 dec/s` / `35.13 GiB`, and **`Remek/basal-cortex-1.0-ultra-edge`** 31B at `88.13%` Enterprise / `31.17 GiB`), and the pre-packed 4.5-bit **`Remek/basal-cortex-1.0-ultra-compact`** 31B at `87.02%` Enterprise / `20.56 GiB` ready VRAM. These models work exclusively with **`basal-engine >= 3.0.5`** on NVIDIA GPUs, configuring automatically from their own files with **zero environment variables**:

- **Early exit:** `varloop.json` `default_exit_tau` + `core_gate_head.safetensors` let a question the first pass answers with confidence (`0.80` on 12B `max`/`edge`, `0.88` on 26B `expert`/`expert-edge` and 31B `ultra`/`ultra-edge`) skip the second pass.
- **Pass-2 refinement:** `pass2_lora.safetensors` and `pass_embed` refine the later passes while leaving the first pass (`T=1`) bit-for-bit unchanged.
- **Grouped-MoE kernels & mixed-precision Edge quantization (`--mode fp8`):** grouped-MoE kernels serve 16-bit `basal-cortex-1.0-expert` at `18.8 dec/s` Adaptive (`25.3 dec/s` `T=1`), and pre-packed mixed-precision Edge quantization with automatic FP8 routed experts serves `basal-cortex-1.0-expert-edge` at **`24.4 dec/s` (`+29.8%`, `p50` `347.5 ms`)** with **`35.13 GiB` ready / `72.33 GiB` `c=16` post-load VRAM** (`-28%` ready VRAM vs. `48.80 GiB`) and zero environment variables. On dense models (measured on a 96 GB RTX PRO 6000 Blackwell Max-Q), `edge` cuts ready VRAM by **61%** (`34.40 -> 13.27 GiB`, `46.96 GiB` `c=16` post-load) and `ultra-edge` cuts ready VRAM by **63%** (`84.87 -> 31.17 GiB`, `80.50 GiB` `c=16` post-load) while holding `88.13%` vs. `88.02%` on Enterprise Decisions; smaller cards can bound KV/state pools via `--max-len` and `--state-cache-gb`. Each Edge checkpoint ships certified `--mode fp8` calibration (`CALIBRATION.fp8.json`).
- **Four runtime operating options (`--mode fast` and `--mode fp8`):**
  - **Adaptive Loop (default):** zero extra flags (`default_passes=2`, `default_exit_tau=0.80` on 12B / `0.88` on 26B & 31B from `varloop.json`).
  - **Base Mode (`T=1`, single pass):** `--varloop-passes 1` (maximum throughput, zero loop overhead).
  - **Full 2-Pass Loop:** `--varloop-passes 2 --varloop-exit-tau off` (always runs 2 passes).
  - **Optional Contrastive Loop Decoding (`LoopCD`):** `VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1` with `--varloop-contrast-omega 0.10` (contrasts Pass-2 vs. Pass-1 states with zero extra passes; small `< 0.1–0.2 pt` shift: `78.78%` Enterprise / `84.25%` Core / `71.70%` 21-Set on `12B max`, `81.65% / 85.17% / 73.80%` on `26B expert`, `87.96% / 91.37%` on `31B ultra`).
- **Optional V6/V7 controllers:** checkpoints shipping `v6_controller.safetensors`/`v7_controller.safetensors` additionally enable dense pass-2 working sets and contrast/guard defaults.

They need an NVIDIA GPU (the CUDA graph engine, `--mode fast` for 16-bit or `--mode fp8` for Edge). `--varloop-auto off` turns the automatic settings off (the learned weights the checkpoint ships — `pass2_lora`, `pass_embed`, and any V6/V7 controller — still apply), and the inference signature records the settings in effect.

## Chat beside the decisions (experimental)

`--chat sidecar` serves `POST /v1/chat/completions` on the same port as the decisions, answered by vLLM's OpenAI server on the chat model you name. basal-serve starts the chat server, keeps it on 127.0.0.1 and guards its route with its own `--api-keys`. Off by default; [SERVING](SERVING.md#chat-beside-the-decisions-305-experimental) covers the chat models' tool-call and reasoning options.

## Fixes

- **basal-omni mini on Apple Silicon** (`--mode eager` and `--mode mps`, torch before 2.14.1): the answers are now the CPU's. Contributed by Greg Brzezinka (@agentGreg).
- **Looped models on other engines:** `--mode mlx`, the default on a Mac with mlx installed, served a looped model as its base model, without the loop. Every engine without a looped forward now refuses a looped model at start-up.
- **`--mode nvfp4` below Blackwell** (H100, Ada): refused at start-up instead of failing at warm-up after the weights load.
- **`--mlx-forward metal` with a state cache:** a cached state is reused whatever request cached it, so cached requests run faster (116 instead of 178 ms per request on basal-2.0-mini-MLX-8bit). Answers over a cached state equal the uncached ones to rounding, not bit for bit, and over a state that grows from a cached one they can move by up to 0.006 with the order of requests; basal-serve says so at start-up. Without the state cache, or with `--mlx-forward basal`, answers do not depend on request order.
- **The state cache with `--llama-graph on`** (Llama models read one way, `--state-cache-gb`): a cached state continued, or a shared prompt longer than one forward, failed with HTTP 500. It is now read in parts, as on the Gemma 4 engine. The basal-3.0 models read two-way and were not affected. Found and fixed by Miłosz Kucharski (@Butterski).
- **`--mode eager` on Apple Silicon:** memory freed by a long request is given back, so the server no longer grows with each long request until MPS runs out of memory. Reported by @suchysuchar.
- **basal-router:** cascade fallback names the model that produced the replaced answer. Contributed by Paweł Kiszczak (@pawelkiszczak).

## Fixes from the pre-release review

[WHATS_NEW](WHATS_NEW.md#fixes-from-the-pre-release-review) lists every one, with the engine and the case of each that changes answers. The main ones:

- **The Metal forward's data race** (`--mlx-forward metal`, Apple Silicon): requests packed into one engine call of 1,025 to 2,048 tokens with two or more groups got wrong answers at random since 3.0.3. They now get the right ones.
- **Looped Gemma 4 long and chunked roots:** a looped Gemma 4 model without a V6/V7 controller, with prefix sharing or the state cache, read chunked roots, roots longer than the largest CUDA graph and continued cached states with its base model, without the loop (3.0.3 too). They now run the loop.
- **External engines' empty replies:** a vLLM, SGLang, Ollama, llama.cpp or GGUF reply with none of the option codes, or with a NaN or infinite value, is an error naming the engine instead of a uniform or NaN answer.
- **`--mode tpu` in bf16:** every RMSNorm rounds to bf16 as transformers does, so bf16 answers on TPU move by rounding; fp32 is unchanged.
- **Security:** an Origin check on every bind refuses cross-site browser requests that change state (403), and basal-serve warns at start-up when it listens on a network address without `--api-keys`; it now listens on 127.0.0.1 by default.
- **`basal-run`:** it refuses to start when a file it would write is its input (also through a symlink or hard link), and takes a lock per output, so a second run on the same output stops before it writes anything.
- **MLX and Metal on Apple Silicon:** on M3 and later Macs, `--mlx-forward metal` now computes the attention of requests packed into one engine call of 1,025 to 2,048 tokens as M1 and M2 Macs do, so those answers move in the last bits. Short suffix rows that MLX read with unfused bf16 attention now take MLX's full attention kernel, or basal's zero-copy kernel on the Metal forward; no request basal-serve builds reaches that case.
- **Grouped calibration:** new basal-calibrate runs assume that the errors within a group are fully correlated, so one more error never certifies more. Such runs certify the same levels or fewer; decisions whose errors are independent need a `group` of their own per question. The shipped calibration files are unchanged.
- **Decision provenance:** every `--log-decisions` line carries a `request_key` and the server's signature, and basal-feedback joins a label only to the request it was given for, on the weights and settings it was given on.
- **Prepared kernels of a local model folder:** `--prepared auto` loads them only with `BASAL_PREPARED_LOCAL=1` or `--prepared <dir>`, since compiled kernels run as code. Models served by their Hugging Face id are unchanged.
- **Requests and shutdown:** a request body that has not arrived within `--body-timeout` (default 60 s) answers 408 and gives its place back; the new `--shutdown-timeout` (default 25 s) bounds the wait for requests in flight, and SIGHUP stops basal-serve as SIGTERM does. Malformed values that gave HTTP 500 get a 422, and out-of-range flags are refused at start-up.
- **basal-router:** a replica that refuses a connection no longer costs a 502 (another ready replica takes the request), and `--ui on` can no longer be locked by one client's new key headers.

## Upgrading from 3.0.3

`pip install -U "basal-engine[fp8]"`. Nothing else is needed; these happen once, or only where they apply:

- **basal-serve listens on 127.0.0.1 by default** (it listened on every interface): pass `--host 0.0.0.0`, with `--api-keys`, to serve other machines. A local reverse proxy that passes its public Host needs `--allowed-hosts`. The Docker image is unchanged.
- **basal-serve without `--model`, and the Docker image, now load Remek/basal-3.0-mini** (they loaded basal-1.5-4.5B and basal-2.0-4.5B). On an NVIDIA GPU it needs `--llama-graph on --template-prefix off`, which the image's default command gives. basal-bench and basal-viz now need `--model`.
- **`--state-cache-dir` state files are computed again once:** their signature now covers more settings.
- **HTTP 500 bodies carry a request id** ("internal server error (request id …)") instead of the error's text. The server's log keeps the text and the traceback, with the request id.
- **`basal-bench --modes mlx` on a two-way model** (such as basal-3.0-mini-MLX-8bit) needs `--mlx-forward metal`.
- **`--log-decisions`:** every log line now carries `request_key` and the server's inference signature, so basal-feedback counts lines written before 3.0.5 as another serving configuration.
- **A local model folder that ships prepared kernels** compiles at its first start, as with `--prepared off`, unless you set `BASAL_PREPARED_LOCAL=1` or pass `--prepared <dir>`.
- **`--adapter` on a basal-cortex model** serves without the early exit after the first pass: the core gate head was fitted on the base model.
- **The `media` extra** requires Pillow 12.2 or later.
- **Removed `"facts": "auto"`:** the experimental Polish `"facts": "auto"` request option was removed in 3.0.5 so applications compute derived arithmetic and calendar values directly before passing `state` (keeping the inference server leaner). Legacy decision-rule files fitted with `"facts": "off"` normalize cleanly; legacy files fitted with `"facts": "auto"` are rejected at start-up.
- **Removed experimental task types (`classify`, `verify`, `compress`, `extract`):** the experimental server-side task types (`basal/tasks.py`) and their SDK helpers were removed in 3.0.5 to keep the inference engine simpler and cleaner. Requests with those types return HTTP `422`, legacy `task_thresholds` and `task_gates` in shipped calibration files continue to load cleanly (and are ignored), and applications should compose core primitives (`choice`, `noul`, `score`, `act`, `multi`, `tool`, `rank`) directly.
- **Some configurations that ran wrongly are refused at start-up,** each with what to use instead ([WHATS_NEW](WHATS_NEW.md#refused-at-start-up)).

## Launch models

**basal-cortex 1.0** (7 text-only recurrent typed-decision models — 16-bit `--mode fast`, mixed-precision Edge `--mode fp8` and the pre-packed 4.5-bit `ultra-compact`, `basal-engine >= 3.0.5` on NVIDIA GPUs, zero environment variables; raw engine-served results on 1× NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB across 1,848 requests / 13,423 decisions; Enterprise Decision Suite = 6,000 EN+PL business tasks; General Suite = 21 public decision & reasoning benchmarks):

| Model | Base & Precision | Runtime Option | Enterprise (`n=6,000`) | Core 3-Task | 21-Set General | `c=16` dec/s | `c=1` `p50 / p95` | Ready / `c=16` Post-Load VRAM |
|---|---|---|---|---|---|---|---|---|
| [basal-cortex-1.0-max](https://huggingface.co/Remek/basal-cortex-1.0-max) | 12B Dense (`--mode fast`) | Base (`T=1`) | 76.37% | 82.75% | 71.51% | 18.3 | 400.6 / 837.6 ms | 32.40 / 32.40 GiB |
| [basal-cortex-1.0-max](https://huggingface.co/Remek/basal-cortex-1.0-max) | 12B Dense (`--mode fast`) | Adaptive Loop (`T=2, τ=0.80`) | **78.73%** | **84.25%** | **71.63%** | **14.8** | 430.5 / 976.8 ms | 34.40 / 66.88 GiB |
| [basal-cortex-1.0-max](https://huggingface.co/Remek/basal-cortex-1.0-max) | 12B Dense (`--mode fast`) | Adaptive Loop + `LoopCD` *(opt.)* | **78.78%** | **84.25%** | **71.70%** | **14.8** | 430.5 / 976.8 ms | 34.40 / 66.88 GiB |
| [basal-cortex-1.0-edge](https://huggingface.co/Remek/basal-cortex-1.0-edge) | 12B Dense Edge (`--mode fp8`) | Adaptive Loop (`T=2, τ=0.80`) | **78.59%** | **84.07%** | **71.32%** | **11.0** | 610.4 / 1308.0 ms | **13.27 / 46.96 GiB** |
| [basal-cortex-1.0-expert](https://huggingface.co/Remek/basal-cortex-1.0-expert) | 26B-A4B MoE, 3.8B act (`--mode fast`) | Base (`T=1`) | 81.28% | 85.10% | 73.61% | 25.3 | 356.7 / 561.6 ms | 48.80 / 73.90 GiB |
| [basal-cortex-1.0-expert](https://huggingface.co/Remek/basal-cortex-1.0-expert) | 26B-A4B MoE, 3.8B act (`--mode fast`) | Adaptive Loop (`T=2, τ=0.88`) | **81.66%** | **85.15%** | **73.97%** | **18.8** | 566.0 / 859.8 ms | 48.80 / 73.50 GiB |
| [basal-cortex-1.0-expert](https://huggingface.co/Remek/basal-cortex-1.0-expert) | 26B-A4B MoE, 3.8B act (`--mode fast`) | Adaptive Loop + `LoopCD` *(opt.)* | 81.65% | **85.17%** | 73.80% | **18.8** | 566.0 / 859.8 ms | 48.80 / 73.50 GiB |
| [basal-cortex-1.0-expert-edge](https://huggingface.co/Remek/basal-cortex-1.0-expert-edge) | 26B-A4B MoE Edge (`--mode fp8`) | Adaptive Loop (`T=2, τ=0.88`) | **81.27%** | **84.85%** | **73.76%** | **24.4** | **347.5 / 613.8 ms** | **35.13 / 72.33 GiB** |
| [basal-cortex-1.0-ultra](https://huggingface.co/Remek/basal-cortex-1.0-ultra) | 31B Dense (`--mode fast`) | Base (`T=1`) | 87.83% | 91.10% | 76.84% | 6.8 | 1046.7 / 2247.5 ms | 72.80 / 72.80 GiB |
| [basal-cortex-1.0-ultra](https://huggingface.co/Remek/basal-cortex-1.0-ultra) | 31B Dense (`--mode fast`) | Adaptive Loop (`T=2, τ=0.88`) | **88.02%** | **91.42%** | **77.13%** | **5.9** | 1062.3 / 2401.4 ms | 84.87 / 86.98 GiB |
| [basal-cortex-1.0-ultra](https://huggingface.co/Remek/basal-cortex-1.0-ultra) | 31B Dense (`--mode fast`) | Adaptive Loop + `LoopCD` *(opt.)* | 87.96% | 91.37% | **77.28%** | **5.9** | 1062.3 / 2401.4 ms | 84.87 / 86.98 GiB |
| [basal-cortex-1.0-ultra-edge](https://huggingface.co/Remek/basal-cortex-1.0-ultra-edge) | 31B Dense Edge (`--mode fp8`) | Adaptive Loop (`T=2, τ=0.88`) | **88.13%** | **91.24%** | **77.19%** | **4.4** | 1469.6 / 3205.6 ms | **31.17 / 80.50 GiB** |
| [basal-cortex-1.0-ultra-compact](https://huggingface.co/Remek/basal-cortex-1.0-ultra-compact) | 31B Dense Compact (pre-packed 4.5-bit, `--mode fast`) | Adaptive Loop (`T=2, τ=0.88`) | **87.02%** | **90.36%** | **76.39%** | **6.9** | 1038.5 / 2097.8 ms | **20.56 / 30.77 GiB** |

Full 2-pass (`--varloop-passes 2 --varloop-exit-tau off`) throughput in 16-bit BF16: `10.4 dec/s` on `max` (`34.40 / 75.56 GiB`), `15.0 dec/s` on `expert` (`48.80 / 74.20 GiB`), and `4.1 dec/s` on `ultra` (`84.87 / 87.20 GiB`). All VRAM values above are measured on the 96 GB Blackwell benchmark card; smaller cards can bound KV/state pools via `--max-len` and `--state-cache-gb`.

```bash
# Default Adaptive Loop (zero env vars; swap model/mode for 16-bit --mode fast or Edge --mode fp8)
basal-serve --model Remek/basal-cortex-1.0-edge --mode fp8 --port 8000           # 13.27 GiB ready / 46.96 GiB c=16 post-load
basal-serve --model Remek/basal-cortex-1.0-expert-edge --mode fp8 --port 8000    # 24.4 dec/s, 35.13 GiB ready / 72.33 GiB c=16
basal-serve --model Remek/basal-cortex-1.0-ultra-edge --mode fp8 --port 8000     # 88.13% Enterprise, 31.17 GiB ready / 80.50 GiB c=16
basal-serve --model Remek/basal-cortex-1.0-ultra-compact --port 8000             # 31B in 20.56 GiB ready VRAM: one 24 GB GPU

# Optional runtime operating modes (16-bit or Edge):
basal-serve --model Remek/basal-cortex-1.0-max --mode fast --varloop-passes 1 --port 8000                      # Base Mode (T=1)
basal-serve --model Remek/basal-cortex-1.0-max --mode fast --varloop-passes 2 --varloop-exit-tau off --port 8000 # Full 2-Pass Loop
VARLOOP_CD_OUTLIER_THRESH=8.0 VARLOOP_CD_RMS_MATCH=1 \
  basal-serve --model Remek/basal-cortex-1.0-max --mode fast --varloop-contrast-omega 0.10 --port 8000          # Optional LoopCD
```

Compared with prior published single-pass models (`basal-omni-2.0-max` 12B: `77.49%` Enterprise / `71.78%` 21-Set; `basal-omni-1.0-ultra` 31B: `84.70%` Enterprise / `76.17%` 21-Set), `ultra` (`87.83%`) and `expert` (`81.28%` vs 12B) already overtake prior models at `T=1`, while on 12B `max` the default adaptive loop (`76.37% -> 78.73%`, `+2.36 pts`) overtakes `basal-omni-2.0-max` on Enterprise while staying level on the 21-benchmark general suite (`71.63%` vs `71.78%`, with `+3.06 pts` on GPQA-Diamond, `+1.87 pts` on VitaminC, and `+1.77 pts` on JevBench). On `expert` the adaptive loop lifts GPQA-Diamond `+3.57 pts`, HellaSwag `+1.20 pts`, and RAGTruth `+1.12 pts`; on `ultra` it lifts BRIGHT `+5.17 pts` and HLE `+2.19 pts`. Across the Edge editions, `edge` cuts ready VRAM by `61%` (`13.27 GiB` ready / `46.96 GiB` `c=16`, `78.59%` Enterprise / `71.32%` 21-Set), `expert-edge` runs **29.8% faster** than 16-bit `expert` (`24.4 dec/s`, `35.13 GiB` ready / `72.33 GiB` `c=16`, `81.27%` Enterprise / `73.76%` 21-Set, Brier `0.3914`), and `ultra-edge` cuts ready VRAM by `63%` (`31.17 GiB` ready / `80.50 GiB` `c=16`) while holding full 16-bit `ultra` accuracy (`88.13%` vs. `88.02%` Enterprise, `77.19%` vs. `77.13%` 21-Set, Brier `0.3628`).

The basal-3.0 and basal-omni-2.0 models of [3.0.3](RELEASE_NOTES_3_0_3.md#launch-models) are served as before, apart from the fixes above.
