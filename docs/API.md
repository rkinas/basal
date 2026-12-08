# API

The HTTP API implements the *System One* JSON interface (`POST /v1/systemone`, `GET /v1/models`); responses validate
against the official OpenAPI schema (`tests/test_server.py`). Clients that use this subset work by changing the base
URL (the official SDK was not tested). `POST /v1/basal` is the same endpoint; the extensions below (`multi`, `act`,
`tool`, `evidence`, `facts`, `option_keys`, `think`, `early_exit`, and from 3.0 `errors`, `trace` and media as
`multipart/form-data` parts) are accepted on both.

## Request

`POST /v1/systemone`

```jsonc
{
  "state": "text or JSON",                         // JSON values are serialised compactly into the prompt
  "questions": {
    "<name>": {"type": "choice", "instructions": "...", "criteria": {"<key>": "<description>", ...}},   // or a list of keys
    "<name>": {"type": "noul",   "instructions": "...", "criteria": {"true": "...", "false": "..."}},  // criteria optional
    "<name>": {"type": "score",  "instructions": "...", "criteria": ["level 0", "level 1", ...]},      // lowest first
    "<name>": {"type": "multi",  "instructions": "...", "criteria": {...}, "threshold": 0.5, "min": 1, "max": 3},
    "<name>": {"type": "multi",  "instructions": "...", "criteria": {...}, "objective": "iou", "max": 3,  // or "f1", "exact"
               "exclusive": ["<label>"], "fallback": "<label>", "fallback_threshold": 0.4},              // optional
    "<name>": {"type": "act",    "instructions": "...", "criteria": {...}, "costs": {...}, "max_error": 0.05},
    "<name>": {"type": "tool",   "instructions": "...", "tools": [<OpenAI or MCP tool definitions>],      // instructions optional
               "extra": ["answer_directly", "ask_user", "none"], "rank": 3, "max_error": 0.05,        // all optional
               "description_chars": 300},
    "<name>": {"type": "tool",   "tools": [...], "multi": true, "objective": "f1"},                   // the set of tools
    // optional on every question:
    //   "option_keys": "show" | "hide"   (default "show": options are shown as "key: description")
    //   "evidence": true                 (models with an evidence head, basal-1.5; not for multi; experimental)
    // optional on choice, noul and score questions:
    //   "coverage": 0.9                  (the answer set at this coverage; basal-calibrate --conformal)
    //   "max_error": 0.05                ("abstain" below the threshold certified for this target)
    // optional on noul and score questions (3.0, experimental; see DECISION_RULES.md):
    //   "decision_rule": "<rule id>"     (a rule of --decision-rules, or "builtin:argmax-v1": the answer's "decision")
  },
  "facts": "off" | "auto",                          // optional, default "off" (Polish calendar / money facts)
  "think": "auto" | "off" | "force",                // optional, --think auto servers only (basal-2.0 4.5B)
  "think_text": true,                               // optional, returns the reasoning note
  "early_exit": "off" | "0.999" | "0.995" | "0.99" | "0.98",  // optional, --mode fast-exit only (basal-1.0)
  "media": [{"type": "image" | "audio", "data": "<base64>"}],  // optional, --media on servers only (basal-omni)
  "detail": "default" | "high",                     // optional, image tokens 280 / 1,120 (with media)
  "lang": "pl" | "en",                              // optional, the prompt language when the state text does not show it
  "errors": "request" | "per_question",             // optional (3.0), default "request": see "Errors per question"
  "trace": true                                     // optional (3.0): why each question got its answer, see "Trace"
}
```

**Media as files (3.0).** `/v1/systemone` and `/v1/basal` also take `multipart/form-data`, so images and audio go as
files instead of base64 inside the JSON: a part named `request` is the request as JSON (`Content-Type:
application/json`), and every part named `media` is one item, an image or a clip by its `Content-Type` (`image/...`,
`audio/...`), after any `media` the JSON gives, in order. The parts are read into the same media items as base64, so
the answer, `--max-body-mb` (the whole body, before it is read), the media limits and checks (at most 8 items of 20 MB,
the pixel limit, the EXIF orientation, transparency, animated or multi-page images refused) and the decision log key
are those of the same request sent as JSON. A part of another name, a second `request`, a media part of another type,
`images` with media parts, or a body that is not multipart answers 422 with the reason; `/v1/decisions` takes JSON only
(400). A plain basal-router passes such a request on as it came, routed by load; under `--escalate`, `--blend`,
`--fallback` or `--route`, multipart requests are refused with 422 (send JSON with inline media instead). In Python: `b.decide(state, questions,
files=["photo.jpg"])` (paths, bytes or binary files); in TypeScript: `basal.decide(state, questions, { files: [blob]
})` (`Blob` or `File`) ([INSTALL.md](INSTALL.md), [clients/typescript](../clients/typescript/README.md)).

```bash
curl -s http://127.0.0.1:8000/v1/systemone -F 'media=@photo.jpg;type=image/jpeg' \
  -F 'request={"state": "", "questions": {"receipt": {"type": "noul", "instructions": "A receipt?"}}};type=application/json'
```

`basal-serve` serves HTTP/1.1 without cleartext upgrades: do not send `Upgrade: h2c` (use `curl --http1.1` if your
`curl` defaults to HTTP/2 over cleartext).

2–255 options per question for prompt-format-2 models (basal-2.0), 2–10 for prompt-format-1 models (basal-1.0 to 1.5);
`ollama` mode: at most 20 (see [FORMATS.md](FORMATS.md)). Several questions per request are answered over
one shared state (SOAM); asking them in one request is faster than separate requests and gives the same answers.

## Response

```jsonc
{
  "model": "basal-2.0-4.5B",
  "answers": {
    "<choice>": {"type": "choice", "choice": "<key>", "probabilities": {"<key>": p, ...}, "confidence": p},
    "<noul>":   {"type": "noul", "noul": p_yes, "probabilities": {"true": p, "false": p}, "confidence": p},
    "<score>":  {"type": "score", "score": expected_level, "legend": {"0": "level 0", ...},
                 "probabilities": {"0": p, ...}, "confidence": p},
    "<multi>":  {"type": "multi", "selected": ["<key>", ...], "probabilities": {"<key>": p_applies, ...},
                 "threshold": 0.5, "set_confidence": p},          // with "objective": "objective" and "expected_score"
    "<act>":    {"type": "act", "action": "<action>", "expected_costs": {"<action>": c, ...}, "answer": "<outcome>",
                 "probabilities": {...}, "confidence": p, "calibration": "validated" | "unvalidated"},
                 // with max_error: "deferred" (true: the defer action, "refused" names the automatic one)
    "<tool>":   {"type": "tool", "tool": "<tool name or extra option>", "call": true, "probabilities": {...},
                 "confidence": p, "ranking": [{"tool": "<name>", "probability": p}, ...]},  // ranking with "rank"
                 // with max_error: "deferred" (true: "tool" is null, "refused" names the model's choice)
                 // with "multi": true: "tools": [...] instead of "tool", and the fields of a multi answer
    // with "coverage": L, a choice / noul / score answer also has "answer_set": ["<key>", ...] (most probable
    //   first) and "coverage": L; with "max_error": "abstain": true | false
    // with "decision_rule" (3.0, experimental), a noul / score answer ends with "decision": {"key", "index",
    //   "method", "rule_id", "rules_id", "rules_sha256", "probability", "certification", "experimental": true}
    // with "evidence": true, any of the above (except multi) also has
    //   "evidence": [{"text": "...", "start": 102, "end": 153, "probability": 0.93}, ...]
  },
  "usage": {"input_tokens": n, "output_tokens": 0, "questions": n, "branches": n, "latency_ms": t}
  // "truncated" when the state was cut to the context; with --orders auto also "second_order_branches": n;
  // "skipped": the questions ask_if skipped (null answers); with "errors": "per_question", "errors" (3.0)
  // with "trace": true, beside "answers": "trace": {"<name>": {...}} (3.0, see "Trace")
}
```

- `probabilities` are calibrated (temperatures per question type and option-count bucket from the calibration file);
  `confidence` is the probability of the chosen answer: `confidence = probabilities[choice]`. Every option is listed
  (for `choice`, `noul` and `score` they sum to 1), so the runner-up and its margin are in the answer, and a rule
  such as "accept when the top answer has at least 0.9" is `confidence >= 0.9`; `max_error` gives a certified
  threshold instead ([Using the confidence](#using-the-confidence)).
- `score` is the expected level (0 = first level), for ranking and averaging; `legend` maps level keys to their
  texts. To pick one level, take the most probable one in `probabilities`, the decision `max_error` certifies;
  rounding `score` is not certified.
- **Decision rules (3.0, experimental)**: a `noul` or `score` question with `"decision_rule": "<rule id>"` gets the
  rule's `decision` after its other fields, which stay as without the rule (with `max_error`, a decision no certificate
  covers abstains). A rule is fitted per question on your labelled requests (`basal-fit-decisions`) and served with
  `basal-serve --decision-rules`; `builtin:argmax-v1` needs no file. A refused rule answers 422 with a
  `decision_rules_code` (`no_rules`, `unknown_rule`, `schema_mismatch`, `request_mismatch`, ...); `/v1/decisions`
  refuses a `decision_rule` with 400 (`code` `unsupported_endpoint`). See [DECISION_RULES.md](DECISION_RULES.md).
- **Cached responses (3.0)**: a server started with `--response-cache-mb` may answer a request it answered before
  (the same path and body bytes, or for `multipart/form-data` the same parts with any boundary, within
  `--response-cache-ttl`) from memory: the response is the same bytes as the first, `usage.latency_ms` included,
  and its header `x-basal-cache` says `hit` (else `miss`). With `--api-keys`
  each key has its own entries; without it the cache is shared by every client. A request is refused at
  `--max-requests` whether or not it would be a hit (its place is taken before its body is read); a hit holds it only
  while its body is read and looked up ([SERVING.md](SERVING.md)).
- `branches` counts the question branches of the request: one per question, one per label of a `multi` and one per
  tool of a `tool` question with `"multi": true` (times the option orders).
- Errors return `{"error": "..."}` with a status code (2.3.1; before, every error was 422):
  - **422**: the request is invalid and must be changed (a body that is not a JSON object, a missing `state` or
    `questions`, a wrong field value, too many options, a prompt longer than the context, a field not available in
    the server's mode or model, more branches than `--max-branches`, 4,096 by default, task questions counted as
    the questions they expand to, prompts holding more than `--max-prompt-mb` of text, 512 MiB by default, counted
    before they are rendered; a body over 1 MiB whose JSON values (its commas, arrays and objects outside strings)
    would take more than 8 times its size in memory and more than 64 MiB, refused before it is parsed, as 32 MiB of
    empty arrays; objects and arrays nested more than 256 levels, a string with a lone surrogate
    such as `"\udead"`, a NaN or an infinity among the questions' numbers). Every check that needs no engine work
    runs before any of it (the facts, media decoding, rendering, the queue); the context is checked once the prompts
    are tokenized, before the engine runs;
  - **401**: with `--api-keys`, a request without a valid key (`code` `UNAUTHORIZED`, header `WWW-Authenticate:
    Bearer`), on every route but `GET` / `HEAD /health`; refused before the request is read
    ([SERVING.md](SERVING.md#api-access));
  - **403** (`code` `FORBIDDEN`): `GET /v1/keys` without an admin key, or a request whose `Host` or `Origin` the
    server does not answer (`--allowed-hosts`, `--cors-origins`), refused before it is read;
  - **408**: the request headers were not completed within 30 s (returned at the HTTP layer as `text/plain` with no JSON
    body), or the request body was not received in full within `--body-timeout` seconds after its headers (60 s by
    default; JSON with `code` `REQUEST_TIMEOUT`);
  - **413**: the body is larger than `--max-body-mb` (256 MiB by default; the largest media request, 8 items of 20 MB,
    is about 214 MB in base64), refused before it is read whole (`code` `PAYLOAD_TOO_LARGE`);
  - **431**: the request line, headers or chunked framing/trailers exceed 64 KiB, rejected at the HTTP layer as
    `text/plain` with no JSON body;
  - **503**: the GPU ran out of memory (CUDA, MPS or Metal). The server frees the failed request's memory, so a retry,
    later or on another server, may succeed. Also, with `code` `OVERLOADED` and `Retry-After: 1`, a request beyond
    `--max-requests` in flight (1,024 by default; those whose body is being read count too), refused before its body is
    read; behind basal-router (3.0), also a request beyond the router's `--max-requests` (1,024 per replica by
    default) or beyond `--max-requests-per-key` for its API key;
  - **504**: no answer within `--request-timeout` seconds (off by default; `code` `TIMEOUT`): the request's work
    still queued is dropped, an engine call already running finishes;
  - **500**: any other server error. Its `error` names the request id (`x-request-id`) instead of the error's text,
    which can hold local paths; the server's log has the text and its traceback under that id (3.0.5);
  - **499** (2.6): the client disconnected (a timeout, a closed connection) before its answer. The request is
    cancelled, so its work still waiting for the engine is dropped. Nobody reads this answer (the same body with
    every error format and on `/v1/decisions`); it shows in `--ui` and in the logs of a proxy in front of the server.
  Every JSON error body also has a `code` (the HTTP-layer 408 header-timeout and 431 header-size rejections return
  `text/plain` with no JSON body): `INVALID_REQUEST` (422), `UNAUTHORIZED` (401), `FORBIDDEN` (403),
  `REQUEST_TIMEOUT` (408), `PAYLOAD_TOO_LARGE` (413), `OUT_OF_MEMORY`, `OVERLOADED` or `ENGINE_STALLED` (503; 3.0: an engine call stalled,
  `--stall-s`), `TIMEOUT` (504), `INTERNAL_ERROR` (500) or `CLIENT_DISCONNECTED` (499). The Python and TypeScript clients retry 429, 502, 503 and 504
  with jittered backoff, after the `Retry-After` the server sends, when they are given `retries`
  ([INSTALL.md](INSTALL.md), [clients/typescript](../clients/typescript/README.md)).
  A 422 adds `detail`, a one-item body-location validation error; `error` retains the message.
  `basal-serve --error-format openai` answers route errors as `{"error": {"message": "...", "type":
  "validation_error" | "server_error", "code": 422}}` instead, with the same status codes, for clients of OpenAI-style
  servers; pre-route rejections (401, 403, 408, 413, 431) keep their middleware or HTTP shape.
- **Trace (3.0)**: with `"trace": true` the response gains `"trace": {"<question>": {"candidates", "probabilities",
  "chosen", "threshold", "action", "reason"}}`, one object per question of the request, and its `answers` are the same
  bytes as without it. `candidates` are the options in order and `probabilities` the answer's; `chosen` the option,
  label set, action or tool; `threshold` the confidence `max_error` applied (the threshold certified for the
  question's type at that target; null without `max_error` or without a certificate) or a `multi` question's label
  threshold; `action` one of `answer`, `abstain`, `defer`, `act`, `select`, `skip` (`ask_if`), `error`
  (`"errors": "per_question"`); `reason` says it in a sentence, for example `"confidence 0.8000 is below the
  threshold 0.9500 certified for noul at max_error 0.05: abstain"`. Task and rank answers have an `action` and a
  `reason` only. `trace` must be `true` or `false` (else 422). On `/v1/systemone` and `/v1/basal`, and through
  basal-router, where each trace is that of the answer returned: an answer a `--escalate` level replaced has that
  level's trace, its `reason` followed by why it was escalated (`"...; escalated to level 2 (<model>): level 1's top
  probability 0.6000 is below 0.8"`); a `--blend` answer has its options, probabilities and choice, no `threshold`
  and a `reason` that says which models gave it (and that a blend of several is not calibrated), except that when no
  other model of the blend answered, the first replica's answer comes back unchanged with its own trace, its `reason`
  followed by `"; the only model of the blend that answered"`; a `--fallback` LLM's answer has its options,
  probabilities and choice, no `threshold` (it is not calibrated) and a `reason` that names the LLM; and a question
  the router's `ask_if` over the final answers now skips has a `skip` trace, one it now asks the trace of that answer.
  The Python and TypeScript clients take `trace=True` / `{ trace: true }` per call and give each answer its trace
  under `"trace"`.
- **Review sample (3.0)**: a server started with `--review-sample P` marks `"review": true` on the automated answers
  of a uniform sample of requests (rate P, drawn by a keyed hash of the request's `id` or `X-Request-Id`), for a person
  to check: their labels are what a calibration on production decisions can use
  ([SERVING.md](SERVING.md#serving-modes), `--review-sample`). Deferred answers (`abstain`, a deferred `act`) carry no mark, since a person sees
  them anyway. Without the option no answer has the field.
- **Errors per question (3.0)**: by default one invalid question fails its whole request (422). With `"errors":
  "per_question"`, a question that would fail it is answered with `{"error": "<the message of that 422>", "code":
  "INVALID_REQUEST"}`, the other questions are answered as the same request without it, and the response is 200 with
  `usage.errors` naming the questions answered with an error (in request order; `usage` counts the questions
  answered). A valid request is answered as without the field. Per question are a question's own fields (its type,
  options, task or rank fields, evidence, numbers, text), its `ask_if` / `depends_on` (unknown names, values, a
  question it names that has an error), and a prompt over the context. The request's own checks still fail it as
  before: the body, `state`, `media`, `lang`, `facts`, `early_exit`, an `ask_if` cycle, `--max-branches` and
  `--max-prompt-mb`. `"errors": "request"` is the default; any other value answers 422. On `/v1/systemone` and
  `/v1/basal` (and through basal-router); `/v1/decisions` keeps OpenAI's error shape. A question's error object is
  `{"error", "code"}` under `--error-format openai` too (it is an answer, not the response's error). The Python
  client answers such a question with a `QuestionError` (a dict) for `errors="per_question"`, the TypeScript client
  with an object `isQuestionError()` tells, for `{ errors: "per_question" }`.

  ```jsonc
  // {"state": "...", "errors": "per_question", "questions": {"team": {...}, "x": {"type": "colour"}}}
  {"model": "basal-2.0-mini",
   "answers": {"team": {"type": "choice", "choice": "billing", ...},
               "x": {"error": "question 'x': unknown type 'colour'", "code": "INVALID_REQUEST"}},
   "usage": {"input_tokens": 41, "output_tokens": 0, "questions": 1, "branches": 1, "latency_ms": 12.3,
             "errors": ["x"]}}
  ```
- `GET /v1/models` returns `{"models": [{"name", "description", "release_date", "mode", "early_exit",
  "temperature_per_prim", "certified", "context"}]}`. `certified` maps each `max_error` target to certified confidence
  thresholds by question type (omitted when the calibration does not match); `context` reports the limit, overflow policy
  and truncation head share. `release_date` is the engine's release date, not the model's. `revision` and
  `model_files` (2.8) are the Hugging Face commit the server serves and the digest of its model files
  ([CALIBRATION.md](CALIBRATION.md#which-model-a-file-belongs-to)), what `basal-calibrate --url` records in
  `fitted_on`. They are always present, and null when the model is not a Hugging Face cache snapshot (a local
  directory) or its files cannot be read without opening them (`model_files` only; also null for `--mode gguf`,
  `ollama` and `llamacpp`).
- `GET /v1/capabilities` (3.0; also `GET /capabilities`) says what the server takes, from its own settings, so a
  client can shape a request before sending it: `version`, `model`, `mode`, `endpoints`, `question_types` (and
  `decisions_question_types` for `/v1/decisions`), `options` (`min` and `max` per question: 255 for prompt-format-2
  models, 10 for prompt-format-1, at most 20 in `ollama` mode), `request` (the fields this server and model serve:
  `media` kinds, `detail` and `media_upload` (`base64`, and `multipart` for media as files), `think` modes,
  `early_exit` levels, `evidence`, the `coverage` levels and `max_error` targets its calibration certifies, `facts`,
  `lang`, `trace` and `errors`; an empty list means the server does not take the field) and `limits`
  (`max_branches`, `max_body_bytes`, `max_prompt_bytes`, `max_requests`, `request_timeout_s`, `rank_max_candidates`,
  `context_tokens`, `max_depth`, `decisions_max_questions`, and `response_cache`: `{"max_bytes", "ttl_s"}` with
  `--response-cache-mb`, else null) and `state_cache` (3.0): null without `--state-cache-gb`, else
  `{"budget_bytes", "disk"}`, `disk` being the disk tier's `{"budget_bytes"}` with `--state-cache-dir` and null
  without it (or while another server holds its DIR). It holds no path, key or host name; with `--api-keys` it needs a key like every
  route but `GET /health`. basal-router answers it from a ready replica, as `/v1/models`, and adds `"router"` (3.0):
  its own limits, which apply first, and options (`replicas`, `ready`, `max_requests`, `max_requests_per_key`,
  `max_body_bytes`, `api_keys`, `replica_timeout_s`, `load_factor`, `prefix_affinity`, `state_holders`,
  `cascade_levels`, `blend_models`, `fallback`, `routes`; no URL, path or key). In Python:
  `Basal(url).capabilities()`; in TypeScript: `basal.capabilities()`.

  ```jsonc
  {"version": "3.0.5", "model": "basal-2.0-mini", "mode": "fast",
   "endpoints": ["/v1/systemone", "/v1/basal", "/v1/decisions", "/v1/models", "/v1/capabilities", "/health", "/metrics"],
   "question_types": ["choice", "noul", "score", "act", "multi", "tool", "rank", "classify", "verify", "compress",
                      "extract"],
   "decisions_question_types": ["predicate", "choice", "score"],
   "options": {"min": 2, "max": 255},
   "request": {"facts": ["off", "auto"], "lang": ["pl", "en"], "media": [], "detail": [], "early_exit": [],
               "think": [], "evidence": false, "coverage": [0.9], "max_error": [0.01, 0.05], "trace": [false, true],
               "errors": ["request", "per_question"], "media_upload": []},
   "limits": {"max_branches": 4096, "max_body_bytes": 268435456, "max_prompt_bytes": 536870912, "max_requests": 1024,
              "request_timeout_s": null, "rank_max_candidates": 10000, "context_tokens": 8192, "max_depth": 256,
              "decisions_max_questions": 400, "response_cache": null},
   "state_cache": null}
  ```
- `GET /health` returns `{"status": "ok", "running": R, "queued": Q}` (2.3.1). The counts cover the decision requests
  in flight (`/v1/systemone`, `/v1/basal`, `/v1/decisions`, the chat endpoint of `--chat-classify on` and MCP tool
  calls; not the chat requests of `--chat sidecar`, which it reports as `"chat"`), from the moment the server has read a
  request until its answer or error. `queued` counts those waiting for
  the engine: all their queue entries are still in the server's queue (the main queue, the `--scheduler` backlog or
  the `--long-lane` queue). `running` counts the others: in an
  engine call, or in the server's own work before or after one (a request with a second pass, such as `--orders auto`,
  can be queued again). `running` and `queued` both 0 means that the server is idle. `"reading"` (3.0.5) counts the
  requests whose body is still arriving: they hold a `--max-requests` place too, for at most `--body-timeout` seconds
  (default 60; a body not whole by then answers 408 `REQUEST_TIMEOUT`, on basal-router too). It answers 503 `{"status":
  "stalled", ..., "engine_call_s": T}` while an engine call is stalled (3.0, `--stall-s auto`, the default: past 20
  times its expected time, at least 300 s; its requests and those waiting get 503 `ENGINE_STALLED`), and with
  `basal-serve --stall-s S` also while an engine call (main lane) has run longer than S seconds, so a router stops
  sending it requests until it answers 200 again ([SERVING.md](SERVING.md#a-stalled-engine-call-30)).
  A server with a long lane (`--long-lane auto`, the default on the CUDA graph engine, `eager` or `on`) also returns
  `"long": {"running": R, "queued": Q}` (2.8): the requests among `running` whose work is in a long-lane engine call,
  and among `queued` those waiting in the long lane's queue. The main lane has the rest (`running - long.running`,
  `queued - long.queued`), so a load balancer can see the main lane free while only long states run. `running` and
  `queued` keep their meaning (both lanes together), and a server without a long lane returns no `long`.

## Requests from other `/v1/systemone` servers' clients

The request shape of vLLM's structured-diffusion example (`examples/features/structured_diffusion`) is accepted as
well:

- `"ask_if": {"<question>": ["<answer>", ...]}` on a question: it is answered only when every named question's answer
  is among the values, otherwise its answer is `null` and `usage.skipped` names it. The named question must be a
  `choice` (an option key), `noul` (`yes` / `no`, `true` / `false`) or `score` question (a level key or its text);
  a question named by a skipped one is skipped too.
- `"depends_on": ["<question>", ...]` is checked (known names, no cycle with `ask_if`). basal-serve answers all
  questions over the state in one pass, so an earlier answer is not added to a later question's prompt.
- `"images": ["data:image/png;base64,...", {"content_type": "image/jpeg", "base64": "..."}]` is the same as
  `"media"` with image items (servers with `--media on`); a request gives one of the two.
- `"model"`, `"seed"`, `"alone"` and the example's read options (`samples`, `steps`, ...) are ignored.

A request without these fields is answered as before. The example's own answers differ from basal-serve's in one way
a client sees: its `noul` answer has only `noul`; the Python client (`basal_sdk`) fills in `probabilities` and
`confidence`.

## OpenAI's Decisions API (`POST /v1/decisions`)

`POST /v1/decisions` takes the request shape of OpenAI's Decisions API, so `client.decisions.create` of the OpenAI
Python SDK (checked with 3.40) works against basal-serve with `base_url="http://127.0.0.1:8000/v1"` (any `api_key`).
Each request is decided as the System One request it stands for, with the same probabilities as `/v1/systemone`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
decision = client.decisions.create(model="basal", input="I was charged twice.", questions=[
    {"type": "predicate", "name": "angry", "instructions": "Is the customer angry?"},
    {"type": "choice", "name": "team", "instructions": "Which team?",
     "choices": [{"value": "billing", "description": "payments and invoices"}, {"value": "shipping"}]},
    {"type": "score", "name": "urgency", "instructions": "How urgent?",
     "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high", "description": "today"}]}])
print(decision.answers[0].probability, decision.answers[1].choice)
```

| Decisions API | System One question | answer |
|---|---|---|
| `input` | `state`: the text, or the list of messages / items as JSON (images are refused) | |
| `predicate` | `noul` | `probability`: P(true) |
| `choice` with `choices` `[{"value", "description"}]` | `choice` with `{value: description}` (a boolean value is shown as `true` / `false`) | `choice` and `probabilities` with the typed values, in the order of the choices; `confidence` |
| `score` with `levels` `[{"label", "description"}]` | `score` with the levels `label` or `label: description` | `score` (expected level index), `probabilities` per level (`label`, `value` = index); `confidence` |

Answers come in question order with the question's `name` (null without one); `usage` counts the prompt tokens.
`model` and the prompt-cache fields are accepted and ignored; the served model answers. The engine-level types
(`multi`, `act`, `tool`), `coverage`, `max_error` and `facts` stay on `/v1/systemone`. Errors have OpenAI's shape,
`{"error": {"message", "type", "param", "code"}}`: HTTP 400 `invalid_request_error` for a request to change (the SDK
raises `BadRequestError`), 5xx `server_error` otherwise. So do the errors made before the route (3.0): 401
`authentication_error` (`code` `UNAUTHORIZED`) with `--api-keys`, 403 `permission_error` (`FORBIDDEN`), 413
(`PAYLOAD_TOO_LARGE`), and basal-router's own 503 (`--max-requests`, `--max-requests-per-key`, no replica ready), 502
and 504.

## A gateway's classification prompt (`POST /v1/chat/completions`, 3.0)

LLM gateways route, guard or tag text by asking a chat model to "pick 1..n, or 0 if none fits", a reply the model
has to generate. `basal-serve --chat-classify on` (off by default) answers that call with one calibrated `choice`
decision instead, as an OpenAI chat completion whose message is the chosen number, so the gateway only changes its
base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
reply = client.chat.completions.create(model="basal", messages=[
    {"role": "system", "content": "Route the message.\n1. Billing\n2. Shipping\n3. Technical problem\n"
                                  "Answer with the number only, or 0 if none fits."},
    {"role": "user", "content": "I was charged twice for my order."}])
print(reply.choices[0].message.content)  # "1"
```

What it reads, and nothing else:

- **The options:** the first numbered list of the system messages, else of the last user message: one option per
  line, `1. text`, `1) text`, `(1) text`, `1: text`, `1 - text`, `[1] text` or `1 = text`, numbered from 1 without a
  gap (blank lines between them are fine), at least two and at most what the model takes (255; 10 for
  prompt-format-1 models, 20 in `ollama` mode). A `0.` line in the list is the "none" option. **Put the options in a
  system message:** the user message is also the text to classify, and a numbered list in it (a customer's "1. my
  order is late / 2. I was charged twice") is read as the options when the system messages hold none. A user message
  with two or more lists is refused then (which one is the options is not clear), but one with a single list is
  taken: a template whose only per-line list is the text's own gets the text's options.
- **"0" (none):** also an option when the prompt says to answer 0 for none ("or 0 if none fits", "answer 0 when no
  category applies", "jeśli żadna nie pasuje, odpowiedz 0"), read outside the list (and, when the list is in the system
  messages, not in the text to classify), from whole words ("mother" or "brake" is no "other" or "brak"). `"basal": {"none": true}` or `false` in the request decides it instead.
- **The state** is the last user message (its text parts), **the question** the system messages (`developer` too),
  else "Which numbered option fits the text?" (in Polish for a Polish text).
- **The reply:** `choices[0].message.content` is the number as text (`"0"` for none), `finish_reason` `"stop"`;
  with `"logprobs": true` (and `top_logprobs` up to 20) the logprobs of the number are the logs of the calibrated
  probabilities; `"basal"` gives `probabilities`, `confidence` and the `options` read; `usage` counts the prompt's
  tokens and 1 completion token. `model`, `temperature`, `top_p`, `max_tokens`, `seed`, `stop` and `user` are
  accepted and change nothing: the answer is the decision's most probable option.
- **Refused** with OpenAI's error object (HTTP 400, `invalid_request_error`, `param` naming the field): `stream`,
  `n` other than 1 (null is 1), `tools` / `functions`, a `response_format` other than `{"type": "text"}`, a message
  that is not system / developer / user (one classification turn: no assistant turns or few-shot history), image or
  audio parts, a prompt without such a list, and a user message with several (above). Any other chat request is not a classification prompt and answers 400 the same
  way. The errors made before the route (401, 403, 413, and basal-router's own 502, 503 and 504) have OpenAI's
  shape too, as on `/v1/decisions`.

Each reply has its own `id` and `created`, so `--response-cache-mb` leaves this endpoint out (the same request is
decided again). The decision is the `choice` question it stands for, with the same probabilities as on
`/v1/systemone`; basal-router passes it on to a replica as it came, routed by the text it classifies (the last user
message, its state), as `/v1/decisions` is by its `input`, so `--prefix-affinity` and `--state-holders` apply to it.

## Question types

| type | answer | example |
|---|---|---|
| `choice` | distribution over named options (up to 255) | route a ticket, pick the applicable rule, the intent among 150 |
| `noul` | probability of *yes* (with optional descriptions of both sides) | "was the appeal filed on time?" |
| `score` | distribution over ordered levels + expected level | urgency 0–3, severity, grade of an answer |
| `multi` | independent probability per label + the selected set | "which of these issues does the message raise?" |
| `act` | the action with the lowest expected cost under your cost matrix | approve / reject / send to a person |
| `tool` | the next tool from OpenAI / MCP tool definitions, or answer directly / ask the user / no suitable tool | the next step of an agent |
| `rank` | the candidates in order, thousands of them (experimental) | the passages for a query, the best of 5,000 products |

**`multi`**: each label is asked as a yes/no branch over the shared state ("does label X apply?"). `selected` holds
the labels with probability ≥ `threshold` (default 0.5), at most `max` and at least `min` (with `min` above `max`,
`min` wins: the `min` most probable labels, as since 1.5; a `min` above the number of labels a set can hold, those
that are neither `exclusive` nor `fallback`, is refused with 422 under every objective, 3.0.5); `set_confidence`
estimates that the whole set is exactly
right. With `"objective": "iou"`, `"f1"` or `"exact"` the engine instead returns the set
with the highest expected IoU, F1 or exact-match probability under the label probabilities (`min` / `max` bound its
size) and its `expected_score`. An `exclusive` label is selected only alone; a `fallback` label ("none of these") is
selected only when no other label is. See [FEATURES.md](FEATURES.md#choosing-the-set-objective).

**`act`**: `criteria` are the possible outcomes (`{"true": ..., "false": ...}` for a yes/no question, or named options),
`costs` gives the cost of every action for every outcome (`{"approve": {"true": 0, "false": 1240}, "reject":
{"true": 300, "false": 0}, "human": {"true": 15, "false": 15}}`), or the short form `{"wrong": 99, "defer": 1}`
(answer with any outcome, wrong costs 99; deferring costs 1). The engine returns the action with the minimum expected
cost under the calibrated probabilities. With `"max_error"` it also refuses automatic actions below the confidence
threshold certified for that error and question type (the response then names the `refused` action and says
`"deferred": true`) and needs a `defer` / `human` action (or `"defer_action": "<name>"`). Without a threshold certified
for the type and target, every automatic action is refused. See [FEATURES.md](FEATURES.md#act-cost-aware-actions).

**`tool`** (*experimental*): `tools` takes OpenAI (Chat Completions or Responses), MCP (`inputSchema`) or Anthropic
(`input_schema`) tool definitions. Each tool becomes an option `name(a, b, c?) — description`, where `?` marks an
optional parameter; descriptions are cut at 300 characters (`"description_chars"`, 0 = no cap). The extra options
(`answer_directly`, `ask_user`, `none`; by default all three) follow the tools. `"rank": k` returns the k most probable
options. `"multi": true` returns the set of tools to call, using the `multi` objectives and constraints. `max_error`
defers to a person, as in `act`. See [FEATURES.md](FEATURES.md#tool-which-tool-next), which also shows a
[step of an agent loop](FEATURES.md#a-step-of-an-agent-loop) in one request.

**Answer sets and abstain** (`choice`, `noul`, `score`). `"coverage": 0.9` adds `answer_set`: the keys whose
calibrated probability reaches the type's threshold for that coverage level, the most probable first (and always in).
The set holds the correct answer for at least 90% of requests like the labelled ones the threshold was fitted on
(split conformal prediction). The levels come from a calibration fitted with `basal-calibrate --conformal 0.8,0.9,0.95`.
For a level or type the file does not have, the set is every option and `coverage_note` says why. `"max_error": 0.05`
adds `"abstain": true` when the confidence is below the threshold certified for that error and the question's type,
as `act` defers. Without a certified threshold every answer abstains, and `max_error` in the answer says so. Neither
field changes the answer itself. See [CALIBRATION.md](CALIBRATION.md#answer-sets-coverage).

**Option keys.** By default every described option is shown to the model as `key: description`
(`{"B": "Dispatch office: Krakow"}` → `B: Dispatch office: Krakow`), because only you know whether a key is meaningful
(a service code, a decision name); the server never guesses. If your keys are placeholders (`option_1`, `0`, …) and
the descriptions alone define the options, send `"option_keys": "hide"`: the model then sees the descriptions only.
A key without a description (`"criteria": {"approve": null}` or a list of keys) is shown by itself.

**Evidence** (*experimental*): `"evidence": true` on a question returns up to three spans of the state that support the
answer, with character offsets and a probability. It needs a model that ships `evidence_head.pt` (basal-1.5); the
basal-2.0 models do not ship one, and the server refuses evidence requests for them. See
[FEATURES.md](FEATURES.md#evidence-spans).

**Task types** (*experimental*, 2.1): `classify`, `verify`, `compress` and `extract` (a JSON schema) are accepted as
question types next to the others in the same request. They are expanded into `choice` / `noul` / `multi` decisions over
the shared state and answered in the shapes described in [TASKS.md](TASKS.md). `extract`'s list fields (3.0: arrays of
strings, numbers or objects, such as invoice lines) are **experimental** and often get the items wrong: on the
project's line-items set, basal-omni-1.0-mini (8 November 2026) got 11 of 54 items fully right. Accuracy depends on
the model; check them on your own documents, and when the exact items matter, extract one item at a time or ask
explicit questions ([TASKS.md](TASKS.md#list-fields-line-items-30) has the numbers).

**Rank** (*experimental*, 2.5): `{"type": "rank", "instructions": "Does {candidate} answer the question?",
"candidates": {...} | [...]}` ranks thousands of candidates, more than the 255 options of a choice question: yes / no
screening in shared-context requests of 50 candidates, then one choice question over the top 20. The answer is
`{"type": "rank", "ranking": [{"key", "score", "choice"?}, ...], "top": "<key>", "candidates": n, "requests": n}`. See
[NAVIGATE.md](NAVIGATE.md#rank-thousands-of-candidates), which also covers `basal-navigate`, retrieval by navigating a
document tree with these questions.

**Facts**: `"facts": "auto"` appends a block of computed facts to a Polish state: the weekday of every date and
whether it is a Saturday or a statutory day off, gaps between dates, date + stated durations, net/gross amounts for
a stated VAT rate, euro × a stated exchange rate, budget remainders, quantity × price and list totals, and
comparisons of amounts (as symbols only, never a verdict). Only arithmetic and calendar facts are added, never a rule
or an answer. The facts come from the state only ([FEATURES.md](FEATURES.md#facts-auto)).

## Using the confidence

The server applies the per-type temperatures of the calibration file (for basal-2.0 also per option-count bucket:
2–10, 11–26, 27–255 options). The file also contains confidence thresholds chosen on calibration data, before testing,
for a target error of 1% and 5% among accepted decisions (`thresholds` in `CALIBRATION.json`): accept decisions above
the threshold automatically and route the rest to a person, either in your code or with an `act` / `tool` question and
`"max_error": 0.05`, which defers below the certified threshold of the question's type.

The basal-2.0 calibration was fitted on question families the models were not trained on, so it holds on new tasks
but is cautious. Held out by question family (leave one family out):

| | mini | 4.5B | max |
|---|---|---|---|
| calibration error (ECE) | 0.017 | 0.015 | 0.022 |
| 5% target threshold: share automated (observed error) | 10.5% (2.94%) | 33.2% (2.39%) | 41.9% (2.51%) |
| 1% target threshold in the shipped file | not certified | not certified | not certified |

No 1% threshold is certified in the shipped files, except in `CALIBRATION.ollama.json` of `basal-2.0-max-GGUF`,
which certifies one for `choice` (confidence 0.989), so `"max_error": 0.01` defers every other decision: use 0.05, or
certify your own thresholds on your data. The ports use per-engine files where the card lists one
(`CALIBRATION.<engine>.json`), else the bf16 file, which is not validated for them.

**Calibrate on your own data.** On your own domain, refit the temperatures and thresholds on your labelled requests
with `basal-calibrate`. It runs the engine you serve, refits by the same procedure, and prints coverage and error at
the shipped and the refitted thresholds on a held-out part of your items. A few hundred labelled items usually certify
the 5% target; the 1% target needs at least 299 accepted decisions without an error in the fitting part, per
question type, so in practice about 1,000 items of each type or more. A target that cannot be certified is marked in the file, and `max_error` then
defers every `act` / `tool` decision of that type. Input format and method: [CALIBRATION.md](CALIBRATION.md).

```bash
# labelled.jsonl: one request per line, each question with its correct answer in "gold"
basal-calibrate labelled.jsonl --model Remek/basal-2.0-4.5B --mode fast     # writes CALIBRATION.custom.json
basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off --calibration CALIBRATION.custom.json
```

## How to ask

- **One condition per yes/no question.** "Does the message mention health, finances or home address?" is harder than
  three questions or one `multi` with three labels.
- **Prefer `choice` with described sides** for a binary decision whose two outcomes have names ("approve: the invoice
  matches the order" / "hold: amounts or items differ").
- **Ask in the language of the state.** The prompt language is chosen from the text: Polish when the state or the
  question contains Polish diacritics, English otherwise.
- **Put the facts and rules in the state.** The model decides from what it reads; a small model's world knowledge is
  limited, and legal rules change.
- **Let code compute, let basal decide.** Exact arithmetic and thresholds are a weak spot of one-pass models: compute
  numbers in code (or send `"facts": "auto"` for Polish dates and amounts) and ask the typed question on top.
- **Offer "cannot be determined"** (or "none of the options") when the state may not contain the answer.
- **Use `criteria` descriptions** that say what each option means, not only a label; keep keys stable and send
  `"option_keys": "hide"` when keys are placeholders.

## MCP

Agents can call the same decisions over the Model Context Protocol: [MCP.md](MCP.md).
