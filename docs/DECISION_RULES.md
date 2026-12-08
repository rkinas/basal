# Decision rules (experimental)

**3.0, off by default.** A decision rule turns the probabilities of a `noul` or `score` answer into one decision, by a
rule fitted on your own labelled requests: a yes/no threshold other than 0.5, or a score decoder (the most probable
level, or the expected level rounded). `basal-fit-decisions` fits the rules per *answer space* (one exact question,
asked over many states), `basal-serve --decision-rules RULES.json` serves them, and a question asks for one by its id.
Every other field of the answer stays as it is; the answer gains a `decision`.

The rules, the file format and the fields below may change in a later release.

The idea follows the experimental ReAnchor optimizer of DSPy; basal's implementation and its fitting rules are its own.

## Is it worth it?

Gains, when there are any, are **per deployment**: a rule is fitted to one model, served one way, with one
calibration file, on one question's labelled data. It can help one question and do nothing for another, and a rule that
helped on one model can hurt on the next. `basal-fit-decisions` keeps a rule only when it beats the most probable
answer on data it was not fitted on, and reports every rule it kept or rejected with its gain or loss on a final test
part, nulls and losses included. Read that report before you serve the file, and measure again after any change to the
model or the serving. The [worked example](#worked-example-typed-decisions) shows such a report on public data.

A decision that is not the most probable answer has **no certificate**: the calibration's `max_error` thresholds hold
for the most probable answer only (below).

## Fit, then serve

1. **Label requests** in basal-calibrate's input format ([CALIBRATION.md](CALIBRATION.md#input)): each question with
   its `gold` answer, plus `"answer_space": "<id>"`, the id the rule will have. One answer space is one question
   (the same instructions, options and language); give the same id to the same question over different states.
2. **Serve the model the way you will serve it** (every option that changes probabilities: the same model, engine
   and its options, how requests are read, calibration file and engine version) and collect the served
   probabilities:

   ```bash
   basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off --deterministic --port 8000 &
   basal-fit-decisions fit labelled.jsonl --url http://127.0.0.1:8000 --out RULES.json --report REPORT.json
   ```

   The fitter reads the server's inference signature (`GET /v1/models`) before and after collecting, and fails rather
   than drop a row (`--deterministic` makes the collected probabilities reproducible; without it the fitter warns). It
   splits the data by group into fit, gate and final parts, keeps a rule only when it beats the most probable answer on
   the gate part, and reports the final part once. The gate test's p is the larger of a bootstrap of whole groups and
   a sign-flip test over the groups, so a gate part of a few groups cannot keep a rule (with up to four groups, no p
   reaches 0.05). `--test` keeps a file of your own for the final part, and
   `--save-rows` / `--from-rows` fit again without a server.
3. **Serve the rules** with the same setup:

   ```bash
   basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off --decision-rules RULES.json --port 8000
   ```

   At start-up the server compares the file's inference signature with its own `GET /v1/models` entry and refuses to
   start when any field differs (another model, adapter, engine option, layout, option orders, context handling,
   temperatures, calibration file, `--reread` settings, think mode or engine version), naming the fields. Options
   that only change load (batching, lanes, caches filled by earlier requests) or what the server admits and logs are
   not compared. Refit after any change that is, and after a new `basal-calibrate` file. A rules file is refused on
   a server whose weights the signature cannot identify (`unsupported_backend`): `--mode ollama` and `--mode
   llamacpp`, whose weights another server holds; `builtin:argmax-v1` needs no file and works there too.
4. **Ask for a rule** per question:

   ```json
   {"state": "...", "questions": {
     "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?", "decision_rule": "refund-asked"},
     "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high"],
                 "decision_rule": "builtin:argmax-v1"}}}
   ```

   A question without `decision_rule` is answered exactly as on a server without the file: loading the file changes
   nothing by itself, and a request that selects no rule takes the same path, byte for byte.

## Worked example: Typed Decisions

Public data: the Typed Decisions benchmark ([`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions),
Apache-2.0) at revision `cc1a2e795f5160d417d4d7131a71d1ab60ea33ca`. Each case is one state of one of four workflows
with five typed questions about it; `train` has 1,200 cases and `test` 400. Its gold labels are the mean of three
samples of a teacher model, so they measure agreement with that teacher, not correctness.
[`examples/decision_rules/typed_decisions.py`](../examples/decision_rules/typed_decisions.py) turns each split into
labelled requests:

- the noul and score questions only (the choice questions take no rule): 14 answer spaces, one per workflow and
  question (`"<workflow>/<question>"`), with 4,200 decisions in `train` and 1,400 in `test`;
- `gold` is the most probable option of the gold distribution. A tie (about 1% of the questions) goes to the first
  option in the distribution's order, as the dataset's scorer counts accuracy: "no" for noul, the lower level for
  score;
- each case is its own group, its workflow its family.

```bash
pip install datasets   # the converter's one dependency (basal does not need it)
python examples/decision_rules/typed_decisions.py --split train --out typed-decisions/train.jsonl
python examples/decision_rules/typed_decisions.py --split test --out typed-decisions/test.jsonl
basal-serve --model Remek/basal-omni-2.0-mini-preview --revision ecc44b121dc6922a053a59f9ad24c733549f3b72 \
  --deterministic --port 8000 &
basal-fit-decisions fit typed-decisions/train.jsonl --test typed-decisions/test.jsonl --url http://127.0.0.1:8000 \
  --out RULES.json --report REPORT.json --save-rows rows.jsonl
```

With `--test`, the fit and gate parts are 80% and 20% of `train`, and `test` is the final part, reported once on the
frozen file. The run: basal 3.0, model revision `ecc44b121dc6`, the server command as written (no `--mode`: `fast`,
one option order) with `--deterministic`, on an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition.

| answer space | type | rule served | fit and gate | test n | most probable | with the rules | gain, points [95% CI] | wins / losses |
|---|---|---|---|---|---|---|---|---|
| `agent_trace_observability/needs_review` | yes/no | most probable | a threshold, refused on gate with the yes/no bundle | 100 | 83.0% | 83.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `agent_trace_observability/risk` | score | most probable | no change: not better out of fold on fit | 100 | 69.0% | 69.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `agent_trace_observability/urgency` | score | most probable | no change: not better out of fold on fit | 100 | 50.0% | 50.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `customer_service/churn_risk` | score | `round` | kept on gate, with the score bundle | 100 | 75.0% | 77.0% | +2.0 [−2.0, +6.0] | 3 / 1 |
| `customer_service/needs_human` | yes/no | most probable | no change: not better out of fold on fit | 100 | 78.0% | 78.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `customer_service/urgency` | score | most probable | no change: not better out of fold on fit | 100 | 70.0% | 70.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `invoice_processing/discrepancy_severity` | score | most probable | no change: not better out of fold on fit | 100 | 83.0% | 83.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `invoice_processing/duplicate` | yes/no | most probable | no change: not better out of fold on fit | 100 | 94.0% | 94.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `invoice_processing/matches_order` | yes/no | most probable | no change: not better out of fold on fit | 100 | 97.0% | 97.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `invoice_processing/urgency` | score | `round` | kept on gate, with the score bundle | 100 | 64.0% | 72.0% | +8.0 [+2.0, +14.0] | 9 / 1 |
| `security_incidents/credential_compromise` | yes/no | most probable | a threshold, refused on gate with the yes/no bundle | 100 | 67.0% | 67.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `security_incidents/severity` | score | `round` | kept on gate, with the score bundle | 100 | 72.0% | 71.0% | −1.0 [−8.0, +6.0] | 6 / 7 |
| `security_incidents/true_positive` | yes/no | most probable | a threshold, refused on gate with the yes/no bundle | 100 | 84.0% | 84.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| `security_incidents/urgency` | score | most probable | no change: not better out of fold on fit | 100 | 63.0% | 63.0% | 0.0 [0.0, 0.0] | 0 / 0 |
| **total** | | | | 1,400 | 74.9% | 75.6% | **+0.6 [−0.1, +1.4]** | 18 / 9 |

The three score `round` rules were kept together, as one bundle (the default `--retention bundle`); one of them,
`security_incidents/severity`, loses a point on the test part, within its interval, which is why the report must be
read before serving. `--retention per-space` keeps each space only on its own evidence.

Every space is listed, kept or not; "most probable" is the model's own answer (`builtin:argmax-v1`), and the gain
is paired, decision by decision, with its interval from resampled cases. Gains are per deployment: they hold for
this model served this way, and this benchmark's questions are the same in every case of a workflow, the case where
a rule fitted to one exact question can help.

## The answer

```jsonc
{"type": "noul", "noul": 0.41, "probabilities": {"true": 0.41, "false": 0.59}, "confidence": 0.59,
 "decision": {"key": "true", "index": 0, "method": "threshold", "rule_id": "refund-asked",
              "rules_id": "<the file's id>", "rules_sha256": "<the sha256 of the file>", "probability": 0.41,
              "certification": "none", "experimental": true}}
```

- `decision` comes last; every field before it is the answer the question gets without a rule (`probabilities`,
  `confidence`, `noul`, `score`, `answer_set`, ...), except `abstain` under `max_error` (below).
- `key` is the decided option: `"true"` / `"false"` for `noul`, a level's key for `score`; `index` its position;
  `probability` its probability.
- `method`: `threshold` (noul: `"true"` when P(true) ≥ the fitted threshold), `round` (score: the expected level
  rounded half up), `argmax` (the most probable answer: noul `"true"` when P(true) ≥ P(false), score the first most
  probable level), or `baseline` (a rule whose fit was rejected: the most probable answer).
- `builtin:argmax-v1` needs no file and works on every 3.0 server: the most probable answer, as a `decision`.
- The rule is applied once, to the served probabilities (after the option orders' mean and the temperature), never per
  option order.
- `ask_if` reads `decision.key` when the answer has one, so a gate on a question with a rule follows the rule's
  decision.

## Certificates

`max_error` certifies the most probable answer: its thresholds were fitted on whether the most probable answer was
right, at its confidence ([CALIBRATION.md](CALIBRATION.md)). For `score`, too, the certified decision is the most
probable level, not the rounded expected level.

- `"certification": "map"`: the decision is the most probable answer (`builtin:argmax-v1`, `argmax`, `baseline`). With
  `max_error`, `abstain` is what it is without the rule.
- `"certification": "none"`: any other decision (a fitted `threshold` or `round`). With `max_error` the answer gets
  `"abstain": true`, and its `max_error` field says why: no certificate covers that decision.
- `coverage` and `answer_set` do not change: the set is built from the probabilities, as without a rule.

## What a rule applies to

- **One question.** A rule applies only to the exact question it was fitted on: its type, language (as the server
  reads it from the state and the question), instructions, options and `option_keys`. Another question, or the same
  question in another language, is refused (`schema_mismatch`).
- **Requests like the fitted ones.** A rule records the request conditions it was fitted under
  (`{"early_exit": <policy> | null, "media": false, "reading": "two-way" | "prefix" | null}`, where `reading` applies on
  dual models); a request with another `early_exit` policy, reading, or media is refused (`request_mismatch`). Legacy
  rule files written with `"facts": "off"` normalize cleanly without `"facts"`; legacy rule files fitted with
  `"facts": "auto"` are rejected at start-up (`invalid_file`).
- **Text only.** Requests with media are refused (`unsupported_media`).
- **`noul` and `score` only.** Not `choice`, `multi`, `act`, `tool`, `rank` or the task types (`unsupported_type`).
- **Not in think mode.** A rules file needs a server without `--think`: think mode is in the inference signature, so
  a `--think auto` server refuses a file fitted without it at start-up (and `basal-fit-decisions` does not collect
  from a think server). On a `--think auto` server only `builtin:argmax-v1` applies, to a request that sends `"think":
  "off"` (otherwise `unsupported_think`).
- **Not on `/v1/decisions`** (400, `code` `unsupported_endpoint`): its answers have no `decision`.

## Refusals

On `/v1/systemone` and `/v1/basal` a refused rule answers HTTP 422 before any engine work, with `"code":
"INVALID_REQUEST"` and a `decision_rules_code`:

| `decision_rules_code` | why |
|---|---|
| `no_rules` | the server has no `--decision-rules` file (only `builtin:argmax-v1` needs none) |
| `unknown_rule` | the file has no rule of that id |
| `schema_mismatch` | the rule was fitted on another question |
| `request_mismatch` | the rule was fitted on requests with another `early_exit` policy, reading, or media setting |
| `unsupported_type` | not a `noul` or `score` question |
| `invalid_selector` | `decision_rule` is not a non-empty string |
| `unsupported_media` | the request has media |
| `unsupported_think` | `builtin:argmax-v1` on a `--think auto` server, and the request does not send `"think": "off"` |
| `unsupported_routing` | through basal-router with `--blend`, `--escalate` or `--fallback` |
| `rules_mismatch` | through basal-router, whose replicas do not all serve the same rules |

With `"errors": "per_question"` the refused question answers `{"error", "code": "INVALID_REQUEST",
"decision_rules_code"}` and the others are answered. `/v1/decisions` refuses a `decision_rule` as it refuses its other
invalid requests: HTTP 400 in OpenAI's error shape, with `"code": "unsupported_endpoint"`. A file that does not load (`invalid_file`) or was fitted on
another serving (`signature_mismatch`), or loaded on a server whose weights the signature cannot identify
(`unsupported_backend`), stops the server at start-up.

## GET /v1/models

Every 3.0 entry carries every field of the inference signature, with or without a file: `null` where it does not
apply, otherwise the value the server runs with (resolved where the server resolves it, such as the attention kernel;
a file such as a `--gguf` file or exit heads by a digest of its content). They cover the model (`engine_version`,
`model_content`, `model_weights`, `revision`, `model_files`, `adapter`, ...; `model_content` and `model_weights` are
full-file SHA-256 digests over the model files of a local folder, so rules fitted on a checkpoint are refused on one
that differs from it in a single byte or tensor), the engine
and its numerics (`mode`, `quant`, `dtype`, `device`, the kernel and cache options, ...), how a request is read
(`layout`, `soam`, `context`, `orders`, `orders_auto`, `reread`, `early_exit_default`, `think`, ...) and the
calibration (`temperature_per_prim`, `temperature_per_bucket`, `calibration_sha256`, `prefix_calibration_sha256`).
`deterministic` says whether the server runs `--deterministic`, and `serving_numerics` gives the GPU,
`--graph-memory-gb` and the graph shapes the engine resolved (both recorded with a fit, not compared:
`basal-fit-decisions evaluate` warns when they differ).
`"decision_rules"` is `null`, or the file's `id`, `sha256`, `format`, `created`, `basal_version`, `metric` and per rule
its `type`, `method`, `parameters` and `request` conditions, with `"experimental": true`.

## basal-router

A request that selects a rule passes through only when every ready replica reports the same `decision_rules` (the
same file's `id` and `sha256`, or none), so it is decided the same way whichever replica answers it; otherwise 422
`rules_mismatch` (also while a rolling restart serves two files). With `--blend`, `--escalate` or `--fallback`, which
replace an answer's probabilities, it is refused (`unsupported_routing`). A request without a rule is routed as before.

## Clients

```python
from basal_sdk import Basal, BUILTIN_RULE, decision_of, yes_no

b = Basal("http://127.0.0.1:8000")
d = b.decision(state, yes_no("Does the customer ask for a refund?"), "refund-asked")   # a Decision
d.key, d.certification, d.certified                                                     # "true", "none", False
answers = b.decide(state, {"refund": yes_no("Does the customer ask for a refund?", decision_rule=BUILTIN_RULE)})
decision_of(answers["refund"]).key
```

`AsyncBasal.decision` is the same coroutine; a refusal raises `InvalidRequest` with `.decision_rules_code`. In
TypeScript, `decision_rule` is a field of `noul` and `score` questions (and of `yesNo` / `score`'s options), the answer's
`decision` is a `DecisionInfo`, and a refusal is a `BasalError` with `decisionRulesCode`.

## The same threshold with `act`

A yes/no threshold *t* can also be served without a rules file, per request, as an `act` question's cost matrix
`{"true": {"true": 0, "false": t}, "false": {"true": 1 - t, "false": 0}}`; for *t* = 0.3:

```json
{"type": "act", "instructions": "Does the customer ask for a refund?", "criteria": {"true": "yes", "false": "no"},
 "costs": {"true": {"true": 0, "false": 0.3}, "false": {"true": 0.7, "false": 0}}}
```

The action is `"true"` when P(true) > *t* (on a tie, the action listed first). Unlike a decision rule, nothing checks
that *t* was fitted for this question, model or calibration, and `act`'s `max_error` refuses automatic actions by the
certified confidence of the most probable answer.
