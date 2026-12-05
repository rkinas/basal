# basal 3.0.5 release notes

basal 3.0.5 follows 3.0.3 (3.0.4 was an internal build and was not published). It serves the basal-cortex 1.0 looped models, adds chat beside the decisions on one port (experimental), and fixes basal-omni on Apple Silicon and the state cache with `--llama-graph on`. Every other model, and every looped checkpoint from 3.0.3, is served as in 3.0.3. Released [[DAY]] December 2026. [WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-305) lists every change. Nothing changes when upgrading from 3.0.3: `pip install -U "basal-engine[fp8]"`.

## Looped models: basal-cortex 1.0

basal-cortex-1.0-max and basal-cortex-1.0-edge run their middle layers up to twice per read and decide per question whether the second pass is needed. basal-engine 3.0.5 sets them up from their own files, with no option or environment variable to set:

- **Early exit:** a question the first pass answers with confidence skips the second pass.
- **Second pass:** reads only the end of the prompt and the most salient tokens of the state again.
- **Learned controllers:** change the later passes; the first pass is unchanged.
- **4.5-bit layers (edge):** basal-cortex-1.0-edge starts in 13.46 GiB of GPU memory with `--mode fp8`, against 16.90 GiB for basal-cortex-1.0-max.

They need an NVIDIA GPU (the CUDA graph engine, `--mode fast` or `--mode fp8`). `--varloop-auto off` turns the automatic settings off, and the inference signature records the settings in effect.

## Chat beside the decisions (experimental)

`--chat sidecar` serves `POST /v1/chat/completions` on the same port as the decisions, answered by vLLM's OpenAI server on the chat model you name. basal-serve starts the chat server, keeps it on 127.0.0.1 and guards its route with its own `--api-key`. Off by default; [SERVING](SERVING.md#chat-beside-the-decisions-305-experimental) covers the chat models' tool-call and reasoning options.

## Fixes

- **basal-omni mini on Apple Silicon** (`--mode eager` and `--mode mps`, torch before 2.14.1): the answers are now the CPU's. Contributed by Greg Brzezinka (@agentGreg).
- **Looped models on other engines:** `--mode mlx`, the default on a Mac with mlx installed, served a looped model as its base model, without the loop. Every engine without a looped forward now refuses a looped model at start-up.
- **`--mode nvfp4` below Blackwell** (H100, Ada): refused at start-up instead of failing at warm-up after the weights load.
- **`--mlx-forward metal` with a state cache:** answers over a cached state equal the uncached ones to rounding, not bit for bit; basal-serve says so at start-up.
- **The state cache with `--llama-graph on`** (Llama models read one way, `--state-cache-gb`): a cached state continued, or a shared prompt longer than one forward, failed with HTTP 500. It is now read in parts, as on the Gemma 4 engine. The basal-3.0 models read two-way and were not affected. Found and fixed by Miłosz Kucharski (@Butterski).
- **`--mode eager` on Apple Silicon:** memory freed by a long request is given back, so the server no longer grows with each long request until MPS runs out of memory. Reported by @suchysuchar.
- **basal-router:** cascade fallback names the model that produced the replaced answer. Contributed by Paweł Kiszczak (@pawelkiszczak).
- **Docs:** what `"facts": "auto"` reads, and where a rule with dates or amounts belongs. Contributed by Greg Brzezinka (@agentGreg).

## Launch models

**basal-cortex 1.0**, looped, built on basal-omni-2.0-max:

| Model | Base | Weights | Ports |
|---|---|---|---|
| [basal-cortex-1.0-max](https://huggingface.co/Remek/basal-cortex-1.0-max) | [Remek/basal-omni-2.0-max](https://huggingface.co/Remek/basal-omni-2.0-max) (Gemma 4 12B) | BF16, served in FP8 | no ports |
| [basal-cortex-1.0-edge](https://huggingface.co/Remek/basal-cortex-1.0-edge) | [Remek/basal-omni-2.0-max](https://huggingface.co/Remek/basal-omni-2.0-max) (Gemma 4 12B) | BF16 and packed 4.5-bit layers, served in FP8 + W4A16 | no ports |

The basal-3.0 and basal-omni-2.0 models of [3.0.3](RELEASE_NOTES_3_0_3.md#launch-models) are served as before.
