# basal-client (TypeScript)

A client for `basal-serve`'s `POST /v1/systemone` ([docs/API.md](https://github.com/rkinas/basal/blob/main/docs/API.md)),
with types for every question type and answer. It covers less than the Python client (basal-sdk, `clients/python`):
`choice()`, `yesNo()` and `score()` ask one question, `decide()` and `request()` ask any (`multi`, `act`, `tool`,
`rank` and the task types included), `preset()`, `guard()` and `route()` ask the ready question sets, and `models()`,
`capabilities()` and `health()` read the server. The Python client's other helpers (a method for each other question
type, `decision()`, a client-wide `lang` and the agent-framework adapters) are not in it.

- Web APIs only, no runtime dependencies: Node >= 18.17, Cloudflare Workers, Deno, Bun and browsers (below).
- Its types (`dist/*.d.ts`) need TypeScript 5.0 or newer: they use `const` type parameters.
- Types for questions, answers (`choice`, `noul`, `score`, `multi`, `act`, `tool`), answer sets, abstain, `ask_if`,
  images, usage and errors. `decide()` returns answers typed by the question's `type`.
- On npm from basal 3.0.0, at the version of the basal release it belongs to:

```bash
npm install basal-client
```

Or build it from this directory:

```bash
cd clients/typescript && npm install && npm run build      # dist/
```

## Use

```ts
import { Basal, imageFromBytes } from "basal-client";

const basal = new Basal({ url: "http://127.0.0.1:8000" });   // apiKey, timeout (s), retries, backoff, failOpen,
                                                              // earlyExit, facts, headers, fetch

// one question
const a = await basal.choice(ticket, "Which department should handle this?", {
  billing: "Billing", tech: "Technical support",
});
a.choice; a.confidence; a.probabilities;                      // typed: ChoiceAnswer

// several questions over one state (one pass on the server)
const r = await basal.decide(ticket, {
  urgency: { type: "score", instructions: "How urgent is this?", criteria: ["low", "medium", "high"] },
  refund: { type: "noul", instructions: "Does the customer ask for a refund?", max_error: 0.05 },
});
r.urgency?.score; r.refund?.abstain;                          // null when the question was skipped (ask_if)

// answer sets and abstain: certified thresholds come from `basal-calibrate` (docs/CALIBRATION.md)
const c = await basal.choice(ticket, "Which team?", ["billing", "tech"], { coverage: 0.9, max_error: 0.05 });
c.answer_set; c.abstain;

// a ready question set, the whole response (usage, skipped questions), images
await basal.preset(ticket, "triage");                         // "triage" | "moderation" | "compliance" | "guard_input" | ...; pl / en
await basal.guard(userText, { kind: "input", policy: "strict", maxError: 0.05 });  // pass | review | block | support
await basal.route(ticket);                                    // the intent, or "human" on low confidence / abstain
const full = await basal.request(ticket, { q: { type: "noul", instructions: "Is it a receipt?" } },
  { images: [imageFromBytes(bytes, "image/png")], detail: "high" });   // servers started with --media on
full.usage.skipped;
```

The presets' thresholds (the guard policies and `route`'s `minConfidence`) are hand-picked defaults, not certified for
a model. For a certified decision pass `maxError` (`preset(state, name, lang, maxError)`, `guard` and `route`): it
uses the model's calibration (`certified` in `GET /v1/models`), which was not fitted on these questions, so check it on
your own labelled data ([SERVING.md](https://github.com/rkinas/basal/blob/main/docs/SERVING.md#guardrails-and-routing-25)).

Per-request fields (`facts`, `think`, `early_exit`, `lang`, `detail`, `media`, `images`, `trace`, `errors`, and any
other field, sent as it is) go in the last argument, with an optional `signal` (`AbortSignal`) to cancel, the call's
own `timeout` and `failOpen` (below), and `files` (media as files, below). Question fields `ask_if`,
`depends_on`, `coverage`, `max_error`, `option_keys` and `evidence` are in the types, as are rank questions
(`{type: "rank", instructions: "Does {candidate} ...?", candidates}`, answered with a `RankAnswer`) and the
answers of basal-router `--fallback` (`answered_by: "fallback"`: probabilities and confidence may be null). `basal.models()` and
`basal.health()` read `GET /v1/models` and `GET /health`; `basal.capabilities()` reads `GET /v1/capabilities` (basal 3.0
servers: question types, options, request fields and limits, typed as `Capabilities`).

## Trace, errors per question and media as files (basal 3.0 servers)

```ts
import { isQuestionError } from "basal-client";

// why each question got its answer
const t = await basal.yesNo(ticket, "Is it urgent?", {}, { max_error: 0.05, trace: true });
t.trace.action; t.trace.reason;          // "abstain", "confidence 0.8000 is below the threshold 0.9500 certified ..."

// a question the server cannot answer does not fail the others
const r = await basal.decide(ticket, questions, { errors: "per_question" });
for (const [name, a] of Object.entries(r))
  if (isQuestionError(a)) console.warn(name, a.error);   // {error, code: "INVALID_REQUEST"}, in the answer's place

// images and audio as files (multipart/form-data) instead of base64 inside the JSON
const photo = await basal.yesNo("", "Is there a receipt in the picture?", {}, { files: [file] });   // Blob or File
```

- `trace: true` gives each answer of `decide()`, `choice()`, `yesNo()` and `score()` its `trace` (`QuestionTrace`:
  `candidates`, `probabilities`, `chosen`, `threshold`, `action`, `reason`); the rest of the answer is the same as
  without it. A question skipped by `ask_if` answers `null`: `request()` returns the response's own `trace` by
  question name, that question's too.
- `errors: "per_question"` answers a question the server cannot answer (its type, options, `ask_if`, a prompt over
  the context) with a `QuestionError` in its place, `{error, code}`, and the others as without it; `isQuestionError()`
  tells it apart, and with the option the types say an answer may be one. Without it one such question fails the call
  with a 422 `BasalError`, as before. `usage.errors` (in `request()`) names them.
- `files` sends each `Blob` or `File` as a `media` part of a `multipart/form-data` request, after any `media` the
  call gives, to a server started with media on. A file's type is its `type` when it is `image/...` or `audio/...`,
  else what its first bytes show (`mediaTypeOf`: PNG, JPEG, GIF, WebP, BMP, TIFF, AVIF, HEIC, HEIF, WAV, FLAC, Ogg, MP3); bytes go as
  `new Blob([bytes], { type: "image/png" })`. The files are read for each attempt, so a retry sends them again, and
  `fetch` sets the `Content-Type` with its boundary. The answer is that of the same request with base64 `media`.
- `basal.capabilities()` says whether the server takes them: `request.trace`, `request.errors` and
  `request.media_upload` (`"multipart"`), and through basal-router its own limits in `router`.

Without these options a call sends and returns what it did before.

## Timeouts, retries and fail-open

```ts
const basal = new Basal({
  url, timeout: 10,                   // seconds each attempt may take, the body included (default 60)
  retries: 2, backoff: 0.5,           // retry 429, 502, 503, 504, timeouts and network errors (default: no retries)
  failOpen: (error, questions) => {   // once the retries are spent: answers instead of an error (default: off)
    console.warn(`basal: ${error.message}`);
    return {};                        // every question unanswered (null), as a skipped one
  },
});
await basal.yesNo(ticket, "Is it urgent?", {}, { timeout: 2 });   // this call's own timeout
await basal.decide(ticket, questions, { failOpen: false });       // this call throws instead
```

- `timeout` is what each attempt may take; a call's own `timeout` (also `models(signal, { timeout })`,
  `capabilities(signal, { timeout })` and `health(signal, { timeout })`) overrides the client's for that call.
- `retries` retries the errors whose `retryable` is true: HTTP 429, 502, 503 (out of GPU memory, a server still
  starting, `--max-requests` in flight: code `OVERLOADED`), 504 (`--request-timeout`: code `TIMEOUT`, or a proxy), a
  timeout and a network error. Decisions change nothing on the server, so a retry is safe. The n-th retry waits
  `backoff` × 2^(n-1) seconds, at random between half and all of it (clients refused together do not come back
  together), plus the server's `Retry-After` (basal-serve sends `Retry-After: 1` with `OVERLOADED` and 5 while it
  starts). A `Retry-After` over 60 seconds ends the retries. Your `signal` also cancels a wait.
- `failOpen(error, questions)` returns the answers by question name for `decide()` and the methods built on it
  (`choice`, `yesNo`, `score`, `preset`, `guard`, `route`; their questions are named `q` for one question). A question
  it leaves out answers `null`. It is called for failures of the server or the network (HTTP 429 and 5xx, a response
  that is not JSON or has no answers, a timeout, a network error); a request the server refuses as it is (422,
  401 / 403 and other 4xx) and a redirect fetch did not follow (3xx) still throw, as do `request()`, `models()`,
  `capabilities()` and `health()`, and so does your own abort. It may be `async`; a call's own `failOpen` replaces the client's, and `false` turns it off for that
  call. The types follow it: with a `failOpen` function (given to `new Basal({ failOpen })` or to the call), `yesNo`,
  `choice`, `score` and `decide()` answer `... | null`, and with `trace: true` their `trace` is optional, since your
  answers have none. A `failOpen` inside an object typed `BasalOptions` is not seen by the types.

## Edge runtimes

The client uses `fetch`, `Response`, `AbortController`, `setTimeout`, `structuredClone` and `btoa` (and `Blob` and
`FormData` for `files`), and nothing of
Node's (no `node:` modules, `process` or `Buffer`), so it runs as it is in Cloudflare Workers, Deno, Bun and browsers
(ES modules: a bundler, or `import` from `dist/`). It needs no `AbortSignal.any` or `AbortSignal.timeout` (Safari
before 17.4 and Firefox before 124 lack them), and a `fetch` you pass is called as a plain function, as the native
`fetch` of browsers and Workers requires (`new Basal({ fetch })` is fine there).

```ts
// a Cloudflare Worker
import { Basal } from "basal-client";
export default {
  async fetch(request: Request, env: { BASAL_URL: string; BASAL_KEY: string }) {
    const basal = new Basal({ url: env.BASAL_URL, apiKey: env.BASAL_KEY, timeout: 5, retries: 1 });
    const a = await basal.yesNo(await request.text(), "Is this message spam?");
    return Response.json({ spam: a.noul, confidence: a.confidence });
  },
};
```

## Errors

Every failure throws a `BasalError` with `kind`, `status`, `detail` (the server's message), `code` (the server's error
code, such as `OUT_OF_MEMORY`, `OVERLOADED` or `ENGINE_STALLED`; undefined without one), `retryable` and `retryAfter`
(seconds, the response's `Retry-After`):

| kind | when | retryable |
|---|---|---|
| `validation` | HTTP 422: the request must change | no |
| `unavailable` | HTTP 503: the GPU ran out of memory (`OUT_OF_MEMORY`), the server is still starting, it has `--max-requests` in flight (`OVERLOADED`; behind basal-router also its own limits, or no replica ready), or an engine call stalled (`ENGINE_STALLED`, basal 3.0; `health()` throws it too, since `/health` answers 503 while it lasts) | yes |
| `server` | HTTP 500 and any other status | only 429, 502 and 504 (a proxy or router in front, `--request-timeout`) |
| `timeout`, `network` | no answer, or the response broke off (`timeout` covers the body too) | yes |

Both error formats (`{"error": "..."}` and `basal-serve --error-format openai`) are read. A request you cancel with
your own `signal` rethrows the abort error.

## Tests

`npm test` builds, type-checks `test/types.check.ts` and runs `node --test` against a real `basal-serve` (its HTTP app
and request handling) on the repo's stub engine, the one the Python tests use (`test/stub_server.py`), so no model or
GPU is needed. Give it a Python environment that has the repo's dependencies:

```bash
BASAL_PYTHON=/path/to/env/bin/python npm test
```

The stub reads the probabilities from weights written at the end of each option (`"first ~0.6"`); the tests use that
to know the answer they expect. `test/retries.test.mjs` runs the timeouts, retries and fail-open against a scripted
`node:http` server (statuses with `Retry-After`, slow answers, connections closed before an answer).
`test/edge.test.mjs` checks that `dist/` imports only its own modules and runs `test/edge_checks.mjs` (every call
path, with no server) in a Node whose own globals throw when the client reads them, in one without
`AbortSignal.any` / `AbortSignal.timeout`, and under Deno and Bun when they are installed (`DENO=...`, `BUN=...` give
their paths). `deno run test/edge_smoke.mjs` and `bun test/edge_smoke.mjs` run the same checks by hand, as does
`node test/edge_smoke.mjs`. `npm test` needs Node 21 or newer (it gives `node --test` a glob); CI runs it on Node 22,
and the edge checks on Node 18.17, the package's floor (its `node --test` cannot run the test files themselves).
`python scripts/ts_presets.py` writes `src/presets.ts` and `test/presets_fixture.json`
from `clients/python/basal_sdk/presets.py`: the fixture holds the Python presets and the answers of its `lang_of`, `guard` and `route` on
shared cases, which these tests compare `langOf`, `guard` and `route` with. A Python test
(`tests/test_ts_presets.py`) fails when a change of `basal_sdk/presets.py` has not been regenerated into both files.
