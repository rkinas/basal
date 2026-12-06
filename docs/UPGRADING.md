# Upgrading from basal 2.x to 3.0

For an **operator** (you run `basal-serve` or `basal-router`) and an **integrator** (your code calls one). The [answers that change](#answers-that-change) section describes known differences in 3.0. No flag is
removed and every 2.8 endpoint and command is still served. Every change in detail: [WHATS_NEW](WHATS_NEW.md).

- [Install: two packages](#install-two-packages) · [Limits and checks](#limits-and-checks) · [The long lane](#the-long-lane)
- [Answers that change](#answers-that-change) · [Dual models](#dual-models) · [New flags, commands and endpoints](#new-flags-commands-and-endpoints)
- [Clients](#clients) · [What else may look different](#what-else-may-look-different) · [Checklist](#checklist)

## Install: two packages

**The server's package is now called `basal-engine`: uninstall `basal` first.** The import name stays `basal` and
every command (`basal-serve`, `basal-router`, `basal-calibrate`, ...) is the same. But 2.x's package `basal` and
`basal-engine` hold the same `basal/` files: installed over 2.x, uv and pip keep both packages and let them share the
files, and uninstalling `basal` afterwards deletes them under the installed `basal-engine` (`import basal` then finds an
empty package). (`basal` on PyPI is an unrelated project.)

```bash
uv pip uninstall basal                     # or: pip uninstall basal
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install "basal-engine[fp8]"
```

**`--mode fast` needs a C compiler on the host**, as in 2.x: Triton builds the launcher of its kernels with it. 3.0
says so at start, before the model downloads, instead of failing inside Triton after the load. Install one with
`sudo apt install gcc libc6-dev`, or, without root, `uv pip install ziglang` with `CC` set to a script that runs
`python -m ziglang cc` ([INSTALL](INSTALL.md#nvidia-gpu-the-basal-engine-recommended)).

When both are installed, `basal-serve`, `basal-router` and `basal-calibrate` say so in one line at start; the fix is
`pip uninstall basal basal-engine` (uv: `uv pip uninstall basal basal-engine`), then installing `basal-engine` again.
The extras keep their names (`basal-engine[fp8]`, `[media]`, `[mlx]`, `[mcp]`, ...), and 3.0 adds `[pdf]`.

**The Python client is its own package, `basal-sdk`** (import `basal_sdk`, httpx only: no torch, no model), for an
application that only calls a server. `basal-engine` installs it at its own version.

| Install | Imports |
|---|---|
| `pip install basal-sdk` | `basal_sdk` |
| `pip install basal-engine` | `basal` and `basal_sdk`; `basal.client`, `basal.presets` and `basal.adapters` are the modules of `basal_sdk` |

Code written for 2.x (`from basal.client import Basal`) runs unchanged where `basal-engine` is installed; an
application that installs `basal-sdk` alone imports `basal_sdk` (`from basal_sdk import Basal`). From a clone,
`uv pip install -e .` installs both; with pip, name both: `pip install -e ./clients/python -e .`
([INSTALL](INSTALL.md#python-client)).

From 3.0.3 each release is published from its tag: `basal-engine` and `basal-sdk` on PyPI, the TypeScript client
`basal-client` on npm, and the `basal-serve` container image as `ghcr.io/rkinas/basal-serve:<version>` (also built
from the repository's `Dockerfile`: [INSTALL](INSTALL.md#nvidia-gpu-in-a-container)).

**Prepared start-up:** a prepared directory belongs to the release whose compiled code it holds, so the directories
`basal-prepare` wrote with 2.x are not loaded by 3.0, and the first start compiles as without them. Run
`basal-prepare` again. A prepared directory must match the model, hardware, compiled-code key and numerical configuration of the deployed engine.

## Limits and checks

2.8 bounded every request before any work, and 3.0 adds the router's own bound and a watch for stalled engine calls.
A 2.5 or 2.6 server had none of these; a 2.8 server has all but the last two rows.

| | Default | Beyond it | Since |
|---|---|---|---|
| `basal-serve --max-requests N`: requests in flight (being read, queued, prepared or in the engine) | 1,024 | 503 `OVERLOADED`, `Retry-After: 1`, before the body is read | 2.8 |
| `--max-prompt-mb MB`: the text of a request's prompts (state, question and options, once per option order) | 512 | 422, before anything is rendered | 2.8 |
| `--max-body-mb MB`: the request body | 256 | 413 `PAYLOAD_TOO_LARGE`, before it is read whole | 2.8 |
| `--max-branches N`: a request's branches (a question counts 1, a `multi` question or a tool set one per label) | 4,096 | 422, before it is rendered | 2.8 |
| The Host check: a server bound to a loopback `--host` without `--api-keys` answers only requests whose `Host` names a loopback host and that no other site's page sent | on | 403, before the request is read | 2.8 |
| `basal-router --max-requests N`: decision requests in flight at the router | 1,024 per replica | 503 `OVERLOADED`, before the body is read | 3.0 |
| `basal-serve --stall-s auto`: an engine call past 20 times its expected time, at least 300 s | on | its requests and those waiting 503 `ENGINE_STALLED`; `GET /health` 503 until it ends | 3.0 |

- **The Host check** is for DNS rebinding: a web page could otherwise reach a loopback server through its own name.
  A harness or a reverse proxy on the same machine that calls the server by another name (nginx with
  `proxy_set_header Host $host`) needs `--allowed-hosts <that name>`; `--allowed-hosts '*'` turns the check off.
  basal-router, bound to 127.0.0.1 by default, checks the same way. `GET /health` stays open to probes.
- **basal-router had no bound before 3.0.** A client that sends more than 1,024 requests per replica at once now gets
  503 beyond them: raise `--max-requests`, or retry (the clients do with `retries` set). With `--api-keys`,
  `--max-requests-per-key` stops one key from taking every place.
- **A stalled engine call** (a hung GPU call) no longer leaves every request waiting with `/health` at "ok"
  ([SERVING](SERVING.md#a-stalled-engine-call-30)). Under a supervisor, `--stall-exit on` exits with status 70 so that
  it starts the server again (the container image sets it). `--stall-s S` keeps its 2.8 meaning for `/health` and fails
  the call at the larger of S and the automatic limit; `--stall-s off` turns the watch off.

## The long lane

**2.8** turned the long lane on (`--long-lane auto`, the default on the CUDA graph engine): a request over
`--long-tokens` (2,048) takes a lane of its own while other requests are in flight, so short requests no longer wait
behind a long document. A request alone on the server, as every request of a sequential client, is answered by the main
lane.

**3.0's `auto` keeps a long request that fits the main lane's graphs in the main lane while no short request waits
there** (8,192 tokens for basal-omni-1.0-mini, 3,072 for Gemma 4 31B), and the scheduler takes at most 4,096 of its
tokens per call. Under concurrent long requests 2.8's rule left the GPU mostly idle: basal-omni-1.0-mini at 8 clients
answered 19.6 decisions/s on an H100 and 7.5 on an RTX PRO 6000; 3.0 answers 33.7 and 27.2. The trade-off: a short
request may wait behind one main-lane call of such a request (0.74 s median on that H100 at 8 clients, 0.02 s before).

- **`--long-lane eager`** (new) keeps 2.8's rule: every long request takes the long lane under load. Choose it where
  short requests must stay fastest next to long ones and the throughput of the long ones matters less.
- `on` sends every long request to the long lane, `off` none, as in 2.8.
- A long request that runs the long lane out of GPU memory is now handed to the main lane instead of failing with 503.
- Which lane answers a long request moves its probabilities in the last digits (and by up to 0.21 on the uncalibrated
  Gemma 4 31B). An evaluation that must be reproducible sends its requests from one client, or serves with
  `--deterministic`. [SERVING](SERVING.md#serving-modes).

## Answers that change

**What was compared.** On 8 November 2026, the 3.0 development tree at 7afc3bf was compared with 2.8.0 on an RTX PRO
6000 Blackwell. basal-omni-1.0-mini in `--mode fast` (also with `--media on` and with the state cache on disk) and
basal-2.0-4.5B in `--mode fast` answered byte for byte as 2.8.0, apart from the changes below. 2.8.1 answers as 2.8.0,
apart from its `-FP8` refusals (an `-FP8` checkpoint is refused in `--mode eager`, `mps`, `mlx`, `strix` and `tpu`).
2.8.0 answered as 2.6.0; from 2.5, 2.6.0 changed some answers, each to fix a bug (images, amounts written with special
spaces, a typeset minus, a truncated Polish state: [WHATS_NEW](WHATS_NEW.md#what-is-new-in-basal-260)). The answer
changes known from 2.8.1, including those made after 7afc3bf:

- **`--mode fp8`** (torchao FP8 on the Llama-based basal-2.0 models): its compiled kernels no longer time their block
  shapes at a start, so every cold start answers the same, on an H100 and on an RTX PRO 6000 Blackwell, and starts
  sooner. Those answers differ from 2.8.0's, which differed from one start to the next anyway (two 2.8 starts of
  basal-2.0-mini agreed on 0 of 36 answers byte for byte). `--mode fast` (bf16), `--mode nvfp4` and the `-FP8`
  checkpoints are unchanged. How far fp8 lands from bf16: [QUANTIZATION](QUANTIZATION.md).
- **A long `rank` list with `"chunk": 0`** is read in requests of 50 candidates once its state is over 16,384 tokens,
  where one shared context is slower (1.4x the time at 17,700 tokens, 6x at 84,000). Each candidate of such a list is
  judged beside the 49 others of its request instead of all of them; the final choice still reads the shortlist
  together. Shorter lists, and `basal-navigate`'s final stage below that size, are read as before.
- **`"think": "off"` holds for an `extract` field's span decision** (servers started with `--think auto`,
  experimental): that second round followed the server's `--think`. Only requests with `"think": "off"` and an
  `extract` text field change.
- **Concurrent long requests under `--long-lane auto`** are answered by the main lane's graphs, the path a single
  client gets ([the long lane](#the-long-lane)): their answers move in the last digits, closer to the one-client
  answers. Requests alone on the server are unchanged.
- **basal-omni on a Mac's GPU** (`--mode eager` and `mps` on Apple Silicon): requests in flight together are no longer
  batched into one engine call, so each is answered as it is alone, byte for byte; batching moved some of them by up
  to 0.013. A request alone is unchanged, and the MLX engine (the default on Apple Silicon) batches as before.
- **`--mode ollama` answers `extract` text and list fields over documents of more than 19 lines**, which were refused
  with HTTP 422. A value can change where a line's candidate spans are now capped at 19. Other engines are unchanged.
- **An `extract` request's `early_exit` holds for its second round too** (`--mode fast-exit`): only `extract`
  requests with `early_exit` and a text or list field change.

## Dual models

3.0 serves two new kinds of models (`--mode eager`, `fast`, `fast-nocompile`); 2.x served neither.

- **Dual models** (basal.json `"dual"`, or `"two_way"` with `"prefix_bidir"`) read a request of one question two-way,
  and a request of several questions with its state prefix read both ways once and every question causally over it,
  in groups of at most 4 questions. `--dual-reading auto` (the default) chooses by the number of questions;
  `--dual-reading two-way` or `prefix` reads every request that way, and a request with images or audio is read
  two-way. An evaluation that compares runs pins the reading it measured.
- **Calibration files:** the prefix reading takes its own file when the model ships one,
  `CALIBRATION[.<engine>].header.json` (its temperatures and its certified, fallback and task thresholds), chosen by
  the main file's rules (the file of the served `--orders` when the model ships one; under `--adapter` the adapter's
  own file first, the base model's for its temperatures only), else the main file serves both readings. The ready
  line at start names the calibration file; how basal-serve picks one: [FORMATS](FORMATS.md#calibration-files).
- **`rank` on a dual model** reads `"chunk": 0` in requests of 50, never as one shared context, which it would read
  again for every group of 4 candidates.
- **Prefix-bidirectional models** (basal.json `"prefix_bidir"`, also with `"layout": "header"`) are served the way
  they were trained. basal-finetune and `basal-export-gguf --systemone` refuse them and dual models.

## New flags, commands and endpoints

Each is off, or keeps 2.8's behaviour, until you use it, except `--stall-s auto` ([limits](#limits-and-checks)) and
the long lane's `auto` ([above](#the-long-lane)).

**basal-serve:**
- `--response-cache-mb MB`, `--response-cache-ttl S` (600): a request whose path and body bytes (a multipart request:
  its parts, with any boundary) were answered before gets the same response bytes from memory, header
  `x-basal-cache: hit` or `miss`. Per key with `--api-keys`; without keys the cache is shared, so a client can tell
  that another sent the same request: keep it off where that matters ([API](API.md#response)).
- `--state-cache-dir DIR`, `--state-cache-disk-gb GB` (20): the state cache on disk too, read back after a restart
  (models read one way, not Qwen3.5). DIR holds data derived from the prompts: keep it on a local disk only the
  server's user can read ([SERVING](SERVING.md#the-state-caches-disk-tier-30)).
- `--chat-classify on`: `POST /v1/chat/completions` answers an LLM gateway's "pick 1..n or 0" chat prompt with one
  calibrated `choice` decision ([API](API.md)).
- `--log-requests`, `--review-sample P`, `--review-secret FILE`: the decision log as calibration input, with an audit
  sample of requests for a person to review ([CALIBRATION](CALIBRATION.md#from-production-reviewed-decisions-as-input-30)).
  `--log-requests` stores every request body (images and audio as their sha256 and size): in most uses personal
  data.
- `--dual-reading auto|two-way|prefix` ([dual models](#dual-models)); `--long-lane eager`; `--stall-s auto`,
  `--stall-exit on`; `--mcp-tree`, `--mcp-navigate` (MCP tools `navigate` and `read_page`, [MCP](MCP.md)).
- `--state-cache-lock` is no longer needed (the rare HTTP 500 with `--mode fast` and the state cache is fixed without
  it) and still accepted.

**basal-router:** `--max-requests`, `--api-keys` (basal-serve's key file, checked at the router before a request is
read), `--max-requests-per-key`, `--prefix-affinity on` and `--state-holders on` (a growing state goes to the replica
that has its beginning cached).

**Commands:**
- `basal-feedback decisions.jsonl labels.jsonl -o labelled.jsonl`: reviewed production decisions as
  `basal-calibrate` input ([CALIBRATION](CALIBRATION.md#from-production-reviewed-decisions-as-input-30)).
- `basal-fold-temperature`: folds a calibrated temperature into a checkpoint, for engines that read the model's
  logits as they are (Llama, Gemma 4 and Qwen3.5 checkpoints; other decoders are refused).
- `basal-navigate build` reads PDF documents (`basal-engine[pdf]`; `--pdf-max-mb`, `--pdf-max-pages`,
  `--pdf-seconds`); `basal-navigate calibrate` fits how many pages to open for a coverage you choose, for
  `basal-navigate search --levels @cutoff.json` ([NAVIGATE](NAVIGATE.md#a-calibrated-cut-off-how-many-pages-to-open-30)).
- `basal-mcp --tree`, `--navigate`; `basal-loadtest --questions-per-request` up to 64.

**API** ([API](API.md)):
- `GET /v1/capabilities` (also `/capabilities`, and through basal-router): what the server takes, before a request
  is sent.
- `"errors": "per_question"`: one invalid question no longer fails a request of many; it is answered with
  `{"error", "code"}` and the others as without it.
- `"trace": true`: per question, the candidates, probabilities, threshold, action and the reason; the answers are the
  same bytes as without it.
- `multipart/form-data` on `/v1/systemone` and `/v1/basal`: images and audio as file parts instead of base64.
- `extract` list fields (experimental): the lines of an invoice or an order, read with decisions, never generated.

## Clients

Both clients (Python `basal-sdk`, TypeScript `basal-client`):
- **A timeout per call**: every method takes `timeout` (the seconds each attempt may take in all, from connecting to
  the reply's last byte; the client's, 60 by default, otherwise). In 2.8 the Python client's `timeout` was httpx's
  limit on each connect, read and write, so a large upload on a slow link could take longer in all: give such a
  call a longer `timeout`.
- **Retries**, with `retries` (0 by default, as before): after HTTP 429, 502, 503 or 504, a timeout, or a connection
  refused or closed before the reply. The n-th retry waits `backoff` x 2^(n-1) seconds, at random between half and all
  of it, plus the server's `Retry-After`; one over 60 s ends the retries. **A Python client with `retries` set retried a
  503 only, after exactly `backoff` x 2^(n-1) seconds; it now also retries the others, after a jittered wait.** The
  TypeScript client did not retry. Decisions change nothing on the server, so a retry is safe.
- **`fail_open` / `failOpen`** (off by default): answers a call that failed on the server's or the network's side,
  once the retries are spent, with the answers it returns instead of raising. A request the server refuses (422,
  401 / 403, other 4xx) still raises.
- `capabilities()`; `trace`, `errors="per_question"` (a `QuestionError` in place of a failed question's answer) and
  `files=` (media as `multipart/form-data`) per call. Without these options a call sends and returns what it did in 2.8.
- The TypeScript client runs in Cloudflare Workers and browsers: a `fetch` given in its options is called as a plain
  function, and it no longer needs `AbortSignal.any` or `AbortSignal.timeout`.

## What else may look different

- Tool outputs carry `null` where 2.8 wrote `NaN` or `Infinity`, and their files are written whole or not at all; a
  bad JSONL line names its file, line and column.
- The decision log (`--log-decisions`) has one line per request, also for `extract`, and every line gains
  `request_id`, `id`, `group`, `serving` and, per question, `review_p`. The file is created 0600, and an existing one
  is made 0600.
- basal-serve refuses a model without a chat template at start-up, where it used to answer every request with HTTP 500.
- `GET /health` answers 503 "stalled" while an engine call is stalled ([limits](#limits-and-checks)).

## Checklist

**Operator:**
1. `uv pip uninstall basal`, then install `basal-engine` (and torch first, from the CUDA index your driver takes).
2. A proxy or harness that calls a loopback server by another name: `--allowed-hosts <name>`.
3. Clients on other machines: `--host 0.0.0.0` with `--api-keys`. From 3.0.5 basal-serve listens on 127.0.0.1 by
   default (the Docker image is unchanged).
4. More than 1,024 requests per replica at a router at once: raise `basal-router --max-requests`.
5. Under a supervisor (systemd, a container's restart policy): `--stall-exit on`.
6. Short requests must stay fastest next to concurrent long ones: `--long-lane eager`.
7. Reproducible evaluations: one client or `--deterministic`; `--mode fp8` answers are new; a dual model's reading
   pinned with `--dual-reading`.
8. `basal-prepare` again for prepared start-up.

**Integrator:**
1. An application that only calls a server: `pip install basal-sdk` and `import basal_sdk` (`basal.client` keeps
   working where `basal-engine` is installed).
2. With `retries` set, expect retries of 429, 502, 504, timeouts and lost connections too, after a jittered wait.
3. Handle 503 `OVERLOADED` and `ENGINE_STALLED` like any 503: retry later, or elsewhere.
4. Read `GET /v1/capabilities` before using `trace`, `errors`, media files or the chat endpoint against a server
   that may be older.
