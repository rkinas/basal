# Question types

Every basal request has one **state** (the data: text, JSON, and with basal-omni also images and audio) and any number
of named **questions** about it. Each question has a type; the model answers all of them in one pass over the shared
state ([SOAM](SOAM.md)) and returns a typed answer with **calibrated probabilities** — no text is generated.

```json
POST /v1/basal
{"state": "Order 4471, 2 × kettle, delivered damaged on 3 Oct. Customer asks for a refund.",
 "questions": {
   "intent":  {"type": "choice", "instructions": "What does the customer want?",
               "criteria": {"refund": "money back", "replace": "a new item", "info": "information only"}},
   "damaged": {"type": "noul", "instructions": "Was the item damaged?"},
   "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high"]}}}
```

| type | asks | answer | status |
|---|---|---|---|
| [`choice`](#choice) | pick one of 2–255 options | `choice`, a probability per option | stable |
| [`noul`](#noul) | is this statement true? | `noul` = P(true) | stable |
| [`score`](#score) | rate on ordered levels | `score` (expected level), a probability per level | stable |
| [`multi`](#multi) | which labels apply (any number) | `selected`, an independent probability per label | stable |
| [`act`](#act) | which action has the lowest expected cost | `action`, `expected_costs`, defer to a person | experimental |
| [`tool`](#tool) | the next tool of an agent | `tool`, `call`, a probability per tool | experimental |
| [`rank`](#rank) | order thousands of candidates by a yes / no question | `ranking` (best first), `top` | experimental (2.5) |

*Stable* types keep their request and answer shape within a major version. *Experimental* types may change in a minor
release and their measured quality is below what we call production-ready: check them on your own data.

## Common to every type

- **Structured input:** the state, `instructions`, option descriptions and labels may be JSON objects or arrays;
  they are written into the prompt as compact JSON.
- **Language:** Polish and English prompts, chosen from the text (or `"lang": "pl" | "en"`).
- **Calibration:** probabilities are calibrated per question type and number of options (`CALIBRATION.json`). With
  `max_error`, an answer whose confidence is below the threshold certified for that error rate is deferred to a person
  ([API.md](API.md#using-the-confidence)).
- **Options:** `option_keys: "hide"` shows the model only the descriptions (`"show"`, the default, shows `key: description`).
- **Media** (basal-omni with `--media on`): images and audio in `"media"`; every decision type reads them.
- **Optional extras:** `"evidence": true` (supporting spans, models with an evidence head) — see [FEATURES.md](FEATURES.md).

## choice
```json
{"type": "choice", "instructions": "What does the customer want?",
 "criteria": {"refund": "money back", "replace": "a new item", "info": "information only"}}
→ {"type": "choice", "choice": "refund", "probabilities": {"refund": 0.94, "replace": 0.04, "info": 0.02}, "confidence": 0.94}
```
Exactly one option; probabilities sum to 1. Up to 255 options (prompt format 2). `criteria` may be a list of keys.

## noul
```json
{"type": "noul", "instructions": "Was the item damaged?"}
→ {"type": "noul", "noul": 0.97, "probabilities": {"true": 0.97, "false": 0.03}, "confidence": 0.97}
```
Optional `criteria: {"true": "...", "false": "..."}` words the two answers. The most probable side is the decision
`max_error` certifies; `"decision_rule"` (3.0, experimental) adds a fitted rule's `decision`
([DECISION_RULES.md](DECISION_RULES.md)).

## score
```json
{"type": "score", "instructions": "How urgent is this?", "criteria": ["low", "medium", "high"]}
→ {"type": "score", "score": 1.62, "legend": {"0": "low", "1": "medium", "2": "high"},
   "probabilities": {"0": 0.05, "1": 0.28, "2": 0.67}, "confidence": 0.67}
```
Levels lowest first. `score` is the expected level, for ranking and averaging. To pick one level, take the most
probable one in `probabilities`, the decision `max_error` certifies; rounding `score` is not certified.
`"decision_rule"` (3.0, experimental) adds a fitted rule's `decision`: the most probable level or the rounded expected
level, whichever was fitted on your data ([DECISION_RULES.md](DECISION_RULES.md)).

## multi
```json
{"type": "multi", "instructions": "Which issues does the message raise?",
 "criteria": {"damage": "damaged goods", "delay": "late delivery", "billing": "wrong charge"}, "threshold": 0.5}
→ {"type": "multi", "selected": ["damage"], "probabilities": {"damage": 0.96, "delay": 0.08, "billing": 0.03},
   "threshold": 0.5, "set_confidence": 0.86}
```
One yes/no per label; select by `threshold` (with `min` / `max`), or by the set with the best expected `"objective":
"iou" | "f1" | "exact"`; `exclusive` labels and a `fallback` label are optional. Details: [FEATURES.md](FEATURES.md).

## act
```json
{"type": "act", "instructions": "Is the refund due?", "criteria": {"true": "due", "false": "not due"},
 "costs": {"approve": {"true": 0, "false": 1240}, "reject": {"true": 300, "false": 0}, "human": {"true": 15, "false": 15}},
 "max_error": 0.05}
→ {"type": "act", "action": "human", "expected_costs": {"approve": 47.1, "reject": 288.6, "human": 15.0},
   "answer": "true", "probabilities": {...}, "confidence": 0.96, "deferred": true}
```
The action with the lowest expected cost under the calibrated probabilities; with `max_error`, automatic actions
below the certified threshold go to the defer action. Details: [FEATURES.md](FEATURES.md).

## tool
```json
{"type": "tool", "instructions": "What should the agent do next?", "tools": [<OpenAI, MCP or Anthropic tool definitions>],
 "extra": ["answer_directly", "ask_user", "none"]}
→ {"type": "tool", "tool": "refund_order", "call": true, "probabilities": {...}, "confidence": 0.91}
```
Each tool becomes an option (name, parameters, description); `multi: true` returns the set of tools; `rank: k` the top
k. Details: [FEATURES.md](FEATURES.md#tool-which-tool-next).

## rank
```json
{"type": "rank", "instructions": "Does {candidate} answer the question?", "label": "Passage", "top": 20,
 "candidates": [{"key": "visa#3", "text": "Visas take two weeks.", "group": "Visa guide"}, ...]}
→ {"type": "rank", "ranking": [{"key": "visa#3", "score": 0.97, "choice": 0.81}, ...], "top": "visa#3",
   "candidates": 1000, "requests": 21}
```
One yes / no per candidate in shared-context requests of 50, then one choice over the top 20; beyond the 255 options of
a choice question, up to 10,000 candidates per request. `basal-navigate` uses it to search a document tree. Details:
[NAVIGATE.md](NAVIGATE.md).

## What basal does not do

basal does not generate text: it returns calibrated probabilities over the options you supply. The experimental
server-side task types (`classify`, `verify`, `compress`, `extract`) were removed in 3.0.5 (returning HTTP 422);
compose the core primitives above directly in your application instead.
