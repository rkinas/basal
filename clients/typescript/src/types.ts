// Request and response shapes of basal-serve's POST /v1/systemone (docs/API.md), the same as basal_sdk/client.py's.

export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };

/** Options of a choice question: a map key -> description (null: the key is shown alone), or a list of keys. */
export type Criteria = Record<string, string | null> | string[];

export interface QuestionBase {
  instructions?: string;
  /** "show" (default): options are shown as "key: description"; "hide": the descriptions only. */
  option_keys?: "show" | "hide";
  /** Spans of the state that support the answer (models with an evidence head; not for multi; experimental). */
  evidence?: boolean;
  /** Answered only when every named question's answer is among the values; otherwise the answer is null. */
  ask_if?: Record<string, string[]>;
  /** Names of questions this one depends on (checked: known names, no cycle with ask_if). */
  depends_on?: string[];
}

/** Fields of choice, noul and score questions. */
export interface SetAndAbstain {
  /** Adds `answer_set` at this coverage (needs a calibration fitted with basal-calibrate --conformal). */
  coverage?: number;
  /** Adds `abstain` below the confidence threshold certified for this error and question type. */
  max_error?: number;
}

/** Decision rules (experimental, basal 3.0 servers): a noul or score question selects one by its id, and its answer
 *  gains `decision` (DecisionInfo). */
export interface DecisionRuleSelector {
  /** A rule of the server's --decision-rules file, or "builtin:argmax-v1" (the most probable answer; needs no file).
   *  Refused with 422 and a `decision_rules_code` for an unknown rule, a question or request conditions it was not
   *  fitted on, media, and a router's blend, cascade or fallback; a --think auto server serves no rules file and
   *  applies builtin:argmax-v1 only to a request that sends think "off". On /v1/decisions (OpenAI's shape) a
   *  selector is refused with 400 and code `unsupported_endpoint`. */
  decision_rule?: string;
}

export interface ChoiceQuestion extends QuestionBase, SetAndAbstain {
  type: "choice";
  instructions: string;
  criteria: Criteria;
}

export interface NoulQuestion extends QuestionBase, SetAndAbstain, DecisionRuleSelector {
  type: "noul";
  instructions: string;
  /** {true: "...", false: "..."}, optional. */
  criteria?: { true?: string; false?: string } | Record<string, string | null>;
}

export interface ScoreQuestion extends QuestionBase, SetAndAbstain, DecisionRuleSelector {
  type: "score";
  instructions: string;
  /** Level texts, lowest first (or a map level key -> text). */
  criteria: string[] | Record<string, string>;
}

export interface MultiQuestion extends QuestionBase {
  type: "multi";
  instructions: string;
  criteria: Criteria;
  threshold?: number;
  min?: number;
  max?: number;
  /** "threshold" (the default): the labels at or above `threshold`; the others choose the set that maximises it. */
  objective?: "threshold" | "iou" | "f1" | "exact";
  exclusive?: string[];
  fallback?: string;
  fallback_threshold?: number;
}

export interface ActQuestion extends QuestionBase {
  type: "act";
  instructions: string;
  criteria: Criteria;
  /** {action: {outcome: cost}} or the short form {wrong: 99, defer: 1}. */
  costs: Record<string, number | Record<string, number>>;
  max_error?: number;
  defer_action?: string;
}

/** OpenAI (Chat Completions or Responses), MCP (inputSchema) or Anthropic (input_schema) tool definitions. */
export type ToolDefinition = { [key: string]: Json };

export interface ToolQuestion extends QuestionBase {
  type: "tool";
  tools: ToolDefinition[];
  /** Extra options after the tools; by default all three. */
  extra?: Array<"answer_directly" | "ask_user" | "none">;
  rank?: number;
  max_error?: number;
  description_chars?: number;
  /** The set of tools to call, using the multi objectives. */
  multi?: boolean;
  objective?: "threshold" | "iou" | "f1" | "exact";
  threshold?: number;
  min?: number;
  max?: number;
}

/** A candidate of a rank question: its text, or {key?, text, group?} (the key defaults to its index). */
export type RankCandidate = Json | { key?: string | number; text: Json; group?: Json };

/** Ranks up to --rank-max-candidates (10,000) candidates in one request (2.5, experimental; basal/rank.py). Not with
 *  ask_if, depends_on, coverage, max_error or evidence. */
export interface RankQuestion {
  type: "rank";
  /** Names the candidate with {candidate}, e.g. "Does {candidate} answer the question?". */
  instructions: string;
  candidates: Record<string, Json> | RankCandidate[];
  label?: string;
  list_title?: string;
  /** Candidates per screening request (default 50; 0: one request when they fit). */
  chunk?: number;
  /** The final choice over the best `top` (0: none; 1 is refused). */
  top?: number;
  choice_instructions?: string;
  choice_context?: "auto" | "screen" | "shortlist";
  order?: "state_first" | "candidates_first";
  /** {key: weight >= 0}: a candidate's score is its P(yes) times its weight. */
  prior?: Record<string, number>;
  /** The candidates returned in the ranking (default: all). */
  limit?: number;
  ask_if?: never;
  depends_on?: never;
  coverage?: never;
  max_error?: never;
  evidence?: never;
}

export type Question =
  | ChoiceQuestion
  | NoulQuestion
  | ScoreQuestion
  | MultiQuestion
  | ActQuestion
  | ToolQuestion
  | RankQuestion;

export type Questions = Record<string, Question>;

export interface EvidenceSpan {
  text: string;
  start: number;
  end: number;
  probability: number;
}

/** Fields that any answer may carry. */
interface AnswerExtras {
  /** With "coverage": the keys of the answer set, the most probable first. */
  answer_set?: string[];
  coverage?: number;
  /** Why the set is every option (no threshold in the calibration for this level or type). */
  coverage_note?: string;
  /** With "max_error": true when the confidence is below the certified threshold. */
  abstain?: boolean;
  /** Present with "abstain" when no threshold is certified for the target, or for the decision of a decision rule
   *  with certification "none" (a note, not a number). */
  max_error?: string;
  evidence?: EvidenceSpan[];
  /** "unvalidated" when the calibration file does not belong to the served engine or option orders; "text" with
   *  media (the temperatures and thresholds were fitted on text). */
  calibration?: "validated" | "unvalidated" | "text";
  /** basal-router --escalate: the level (1 = the first model) and the model that answered. */
  level?: number;
  model?: string;
  /** basal-router: "first" or "escalated" with --escalate, "fallback" for --fallback's LLM (FallbackChoiceAnswer). */
  answered_by?: "first" | "escalated" | "fallback";
  /** basal-router --blend: the models and weights of the blended probabilities, which are not calibrated. */
  blend?: { models: string[]; weights: number[] };
  calibrated?: false;
  /** --review-sample: an automated answer of a request drawn for review by a person. */
  review?: true;
  /** --reread: an uncertain answer read a second time, with the state twice, and the two readouts combined. */
  reread?: true;
}

export interface ChoiceAnswer extends AnswerExtras {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
  answered_by?: "first" | "escalated";
}

/** A choice answered by basal-router's --fallback LLM (when basal's top probability was below --fallback-below): not
 *  calibrated, and without probabilities when the LLM gives no log-probabilities. Tell it apart by `answered_by`. */
export interface FallbackChoiceAnswer extends AnswerExtras {
  type: "choice";
  choice: string;
  answered_by: "fallback";
  probabilities: Record<string, number> | null;
  confidence: number | null;
  model: string;
  calibrated: false;
  /** basal's own answer. */
  basal: {
    choice?: string;
    confidence: number | null;
    model?: string | null;
    blend?: { models: string[]; weights?: number[] };
  };
}

/** An answer's `decision` (experimental): what its question's decision_rule decided on the answer's probabilities. */
export interface DecisionInfo {
  /** The decided option: "true" / "false" (noul) or a level's key (score). */
  key: string;
  /** Its position among the question's options. */
  index: number;
  method: "threshold" | "argmax" | "round" | "baseline";
  rule_id: string;
  /** The rules file's id and the sha256 of its bytes; null for builtin:argmax-v1. */
  rules_id: string | null;
  rules_sha256: string | null;
  /** The decided option's probability. */
  probability: number;
  /** "map": the most probable answer, which the certified thresholds (max_error) cover; "none": another one, so
   *  with max_error the answer abstains. */
  certification: "map" | "none";
  experimental: true;
}

export interface NoulAnswer extends AnswerExtras {
  type: "noul";
  /** Probability of yes. */
  noul: number;
  probabilities: { true: number; false: number };
  confidence: number;
  /** With `decision_rule`: the rule's decision (last in the answer). */
  decision?: DecisionInfo;
}

export interface ScoreAnswer extends AnswerExtras {
  type: "score";
  /** The expected level (0 = the first). */
  score: number;
  legend: Record<string, string>;
  probabilities: Record<string, number>;
  confidence: number;
  /** With `decision_rule`: the rule's decision, a level (last in the answer). */
  decision?: DecisionInfo;
}

export interface MultiAnswer extends AnswerExtras {
  type: "multi";
  selected: string[];
  probabilities: Record<string, number>;
  /** With objective "threshold" (the default): the threshold applied; with another objective, objective and
   *  expected_score instead. */
  threshold?: number;
  set_confidence: number;
  expected_score?: number;
  objective?: string;
}

export interface ActAnswer extends AnswerExtras {
  type: "act";
  action: string;
  expected_costs: Record<string, number>;
  answer: string;
  probabilities: Record<string, number>;
  confidence: number;
  /** With max_error: true when the action is the defer action. */
  deferred?: boolean;
  /** With max_error: the automatic action that was refused. */
  refused?: string;
}

interface ToolAnswerBase extends AnswerExtras {
  type: "tool";
  /** Whether the answer calls a tool (not an extra option). */
  call: boolean;
  probabilities: Record<string, number>;
  ranking?: Array<{ tool: string; probability: number }>;
}

/** The answer of a tool question: one tool or extra option. */
export interface SingleToolAnswer extends ToolAnswerBase {
  multi?: false;
  /** The tool name or extra option; null when deferred. */
  tool: string | null;
  confidence: number;
  deferred?: boolean;
  refused?: string;
}

/** The answer of a tool question with "multi": true: the set of tools to call, as a multi question's answer (no
 *  `tool` and no `confidence`, which the server does not send for it). */
export interface MultiToolAnswer extends ToolAnswerBase {
  multi: true;
  tools: string[];
  set_confidence: number;
  /** With objective "threshold" (the default): the threshold applied; with another objective, objective and
   *  expected_score instead. */
  threshold?: number;
  expected_score?: number;
  objective?: string;
}

/** A tool question's answer: `multi` tells the two apart (`a.multi === true` narrows it to MultiToolAnswer). */
export type ToolAnswer = SingleToolAnswer | MultiToolAnswer;

export interface RankAnswer extends AnswerExtras {
  type: "rank";
  /** Best first: the score (P(yes) times the prior), the final choice's probability on the shortlisted ones, and the
   *  P(yes) before the prior when there is one. */
  ranking: Array<{ key: string; score: number; choice?: number; yes?: number }>;
  top: string;
  candidates: number;
  requests: number;
  experimental: true;
}

export type Answer =
  | ChoiceAnswer
  | FallbackChoiceAnswer
  | NoulAnswer
  | ScoreAnswer
  | MultiAnswer
  | ActAnswer
  | ToolAnswer
  | RankAnswer;

/** The answer type of a question type. */
export interface AnswerOf {
  /** FallbackChoiceAnswer only through basal-router --fallback. */
  choice: ChoiceAnswer | FallbackChoiceAnswer;
  noul: NoulAnswer;
  score: ScoreAnswer;
  multi: MultiAnswer;
  act: ActAnswer;
  tool: ToolAnswer;
  rank: RankAnswer;
}

export type AnswerFor<Q> = Q extends { type: "tool"; multi: true }
  ? MultiToolAnswer
  : Q extends { type: "tool"; multi?: false | undefined }
    ? SingleToolAnswer
    : Q extends { type: infer T }
      ? T extends keyof AnswerOf
        ? AnswerOf[T]
        : Answer
      : Answer;

/** A question skipped by ask_if has the answer null. */
export type AnswersFor<Q extends Questions> = { [K in keyof Q]: AnswerFor<Q[K]> | null };

/** `trace: true` (basal 3.0 servers): why a question got its answer. Rank answers have an action and a reason
 *  only (the rest null). */
export interface QuestionTrace {
  /** The options in their order. */
  candidates: string[] | null;
  /** The answer's own probabilities. */
  probabilities: Record<string, number> | null;
  /** The option, label set, action or tool the answer gives. */
  chosen: string | string[] | null;
  /** The confidence `max_error` applied (the threshold certified for the question's type at that target; null without
   *  max_error or without a certificate), or a multi question's label threshold. */
  threshold: number | null;
  /** What basal did with the question: "skip" is a question ask_if skipped, "error" a QuestionError. */
  action: "answer" | "abstain" | "defer" | "act" | "select" | "skip" | "error";
  /** It in a sentence, e.g. "confidence 0.8000 is below the threshold 0.9500 certified for noul at max_error 0.05:
   *  abstain". */
  reason: string;
}

/** `errors: "per_question"` (basal 3.0 servers): the answer of a question the server could not answer, in its place
 *  instead of a failed call; `error` is the message of the 422 it would have failed the request with. With `trace:
 *  true` it has its trace too. isQuestionError() tells it from an answer. */
export interface QuestionError {
  error: string;
  /** "INVALID_REQUEST". */
  code: string;
  /** A refused decision_rule: why (no_rules, unknown_rule, schema_mismatch, unsupported_type, ...). */
  decision_rules_code?: string;
  trace?: QuestionTrace;
}

/** An answer A of a call with options O that has `errors: "per_question"`: A or a QuestionError. */
export type PerQuestion<O, A> = O extends { errors: "per_question" } ? A | QuestionError : A;
/** An answer A of decide() (and the methods built on it) with options O that have `trace: true`: an answer that is an
 *  object carries its trace. */
export type Traced<O, A> = O extends { trace: true } ? (A extends object ? A & { trace: QuestionTrace } : A) : A;
/** The answers of decide() with options O: AnswersFor<Q> as `errors` and `trace` shape them (without either, the
 *  same). */
export type AnswersOf<Q extends Questions, O = {}> = { [K in keyof Q]: Shaped<O, AnswerFor<Q[K]>> | null };
/** An answer A of decide() and the methods built on it, as the call's options O shape it (`errors`, `trace`). */
export type Shaped<O, A> = Traced<O, PerQuestion<O, A>>;
/** Whether failOpen may answer a call with options O of a client made with options C: the call's own failOpen
 *  function, else (unless the call gives failOpen: false) the client's. The types see a failOpen given as a
 *  function where the client is made or called; one inside an object typed BasalOptions is not seen. */
export type MayFailOpen<C, O> = O extends { failOpen: false } ? false
  : O extends { failOpen: (...args: never[]) => unknown } ? true
  : C extends { failOpen: (...args: never[]) => unknown } ? true : false;
/** An answer failOpen may have given: the caller's own, so null for a question it leaves out, and without the trace
 *  `trace: true` gives a server's answer (optional here). */
export type FailOpenShaped<O, A> = (O extends { trace: true } ? PerQuestion<O, A> & { trace?: QuestionTrace }
  : PerQuestion<O, A>) | null;
/** The answer of a one-question method (choice, yesNo, score) of a client made with options C, called with O. */
export type CallAnswer<C, O, A> = MayFailOpen<C, O> extends true ? FailOpenShaped<O, A> : Shaped<O, A>;
/** The answers of decide() of a client made with options C, called with O. */
export type DecideAnswersOf<C, Q extends Questions, O = {}> = MayFailOpen<C, O> extends true
  ? { [K in keyof Q]: FailOpenShaped<O, AnswerFor<Q[K]>> } : AnswersOf<Q, O>;
/** The answers in request()'s response with options O (the trace is the response's own `trace`). */
export type ResponseAnswersOf<Q extends Questions, O = {}> = { [K in keyof Q]: PerQuestion<O, AnswerFor<Q[K]>> | null };

/** An image: a "data:image/..." URL, or {content_type, base64} (the form of vLLM's structured-diffusion example). */
export type ImageInput = string | { content_type: string; base64: string };

export interface MediaItem {
  type: "image" | "audio";
  /** Base64 (or a data URL). */
  data: string;
}

/** Request fields next to state and questions. */
export interface RequestOptions {
  think?: "auto" | "off" | "force";
  think_text?: boolean;
  early_exit?: "off" | "0.999" | "0.995" | "0.99" | "0.98";
  /** Image tokens 280 / 1,120 (with media or images). */
  detail?: "default" | "high";
  lang?: "pl" | "en";
  /** Images and audio (--media on servers). A request gives media or images, not both. */
  media?: MediaItem[];
  images?: ImageInput[];
  /** basal 3.0 servers: true adds why each question got its answer (QuestionTrace): decide() gives each answer its
   *  `trace`, request() the response's `trace` by question name. */
  trace?: boolean;
  /** basal 3.0 servers: "per_question" answers a question the server cannot answer with a QuestionError in its place,
   *  and the others as without it; "request" (the server's default) fails the call. */
  errors?: "request" | "per_question";
  /** Any other field, sent as it is. */
  [field: string]: unknown;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  questions: number;
  branches: number;
  latency_ms: number;
  /** Names of the questions skipped by ask_if. */
  skipped?: string[];
  /** --context-overflow truncate: how the state was cut to fit the context. */
  truncated?: { state_tokens: number; head_tokens: number; tail_tokens: number; dropped_tokens: number; head_share: number };
  second_order_branches?: number;
  /** With media or images. */
  media?: { images: number; audio: number; media_tokens: number; detail: string };
  longest_prompt_tokens?: number;
  /** With `errors: "per_question"`: the questions answered with a QuestionError, in request order. */
  errors?: string[];
  [field: string]: unknown;
}

export interface DecisionResponse<A = Record<string, Answer | null>> {
  model: string;
  answers: A;
  /** basal-serve always sends it. */
  usage: Usage;
  /** basal-router --fallback: the questions sent to the fallback LLM and those it answered. */
  fallback?: { below: number; asked: string[]; answered: string[] };
  /** With `trace: true`: every question's trace by name (one skipped by ask_if too). */
  trace?: Record<string, QuestionTrace>;
}

export interface ModelInfo {
  name: string;
  description?: string;
  release_date?: string;
  mode?: string;
  early_exit?: string[];
  temperature_per_prim?: Record<string, number>;
  prompt_format?: number;
  /** Option orders served: a count (1, 2, or --order-average K), "auto", or "2le<N>". */
  orders?: number | "auto" | `2le${number}`;
  /** basal 3.0 servers: the --decision-rules file loaded (experimental), null without one. */
  decision_rules?: DecisionRulesInfo | null;
  /** basal 3.0 servers: the GPU, --graph-memory-gb and the graph shapes the engine resolved (provenance of a decision
   *  rules fit; not in the inference signature). */
  serving_numerics?: { gpu: string | null; graph_memory_gb: number | null; graph_shapes: Record<string, unknown> | null };
  /** basal 3.0 servers: 16 hex digits over the model folder's files (model_content), null without a folder of its own. */
  model_content?: string | null;
  /** basal 3.0.5 servers: 16 hex digits over the model's weights and configuration (the decision rules' and the
   *  calibration's fitted_on.model_weights), null without a folder of its own. */
  model_weights?: string | null;
  /** basal 3.0.5 servers, a looped (VarLoop) model: its passes, early-exit threshold, contrast weight and the non-default
   *  runtime options it serves; null for a model that is not looped or an engine that does not read them. */
  varloop_passes?: number | null;
  varloop_exit_tau?: number | null;
  varloop_contrast_omega?: number | null;
  varloop_options?: Record<string, string | number | boolean> | null;
  [field: string]: unknown;
}

/** GET /v1/models' `decision_rules`: the rules file a server serves (experimental). */
export interface DecisionRulesInfo {
  id: string;
  sha256: string;
  format: string;
  experimental: true;
  created: string;
  basal_version: string;
  metric: string;
  /** Per rule: its question type, method, parameters and the request conditions it was fitted under (a request with
   *  another early-exit policy, reading, or media is refused, `request_mismatch`). */
  rules: Record<string, {
    type: "noul" | "score";
    method: string;
    parameters: { threshold?: number };
    request: { early_exit: string | null; media: false; reading?: "two-way" | "prefix" | null };
  }>;
}

/** GET /health of a basal-serve server that answers 200 ("ok"). */
export interface ServerHealth {
  status: string;
  running: number;
  queued: number;
  /** A server with a long lane (--long-lane, basal 2.8): the requests among running and queued in that lane. */
  long?: { running: number; queued: number };
  /** basal 3.0.5: requests whose body is still arriving (each holds a --max-requests place, at most 60 s). */
  reading?: number;
  ready?: never;
  replicas?: never;
  in_flight?: never;
  pools?: never;
  /** Fields a newer server adds. */
  [field: string]: unknown;
}

/** GET /health of a basal-router that answers 200 ("ok"). */
export interface RouterHealth {
  status: string;
  ready: number;
  replicas: number;
  in_flight: number;
  pools: Record<string, number>;
  running?: never;
  queued?: never;
  long?: never;
  reading?: never;
  /** Fields a newer router adds. */
  [field: string]: unknown;
}

/** GET /health of a server or router that answers 200 ("ok"): health() throws a BasalError "unavailable" for its 503,
 *  while the server starts, while an engine call is stalled ({"status": "stalled", "engine_call_s"}, basal 3.0), or
 *  while a router has no ready replica. */
export type Health = ServerHealth | RouterHealth;

/** GET /v1/capabilities (basal 3.0): what the server takes; an empty list means it does not take that field. */
export interface Capabilities {
  version: string;
  model: string;
  mode: string;
  endpoints: string[];
  question_types: string[];
  decisions_question_types: string[];
  options: { min: number; max: number };
  request: {
    lang: string[];
    media: ("image" | "audio")[];
    detail: string[];
    early_exit: string[];
    think: string[];
    evidence: boolean;
    coverage: number[];
    max_error: number[];
    trace: boolean[];
    errors: ("request" | "per_question")[];
    media_upload: ("base64" | "multipart")[];
    [field: string]: unknown;
  };
  limits: {
    max_branches: number;
    max_body_bytes: number;
    max_prompt_bytes: number;
    max_requests: number;
    request_timeout_s: number | null;
    rank_max_candidates: number;
    context_tokens: number | null;
    max_depth: number;
    decisions_max_questions: number;
    response_cache: { max_bytes: number; ttl_s: number } | null;
    [field: string]: unknown;
  };
  /** The state cache (--state-cache-gb, basal 3.0): its budget, and its disk tier's (--state-cache-dir; null without
   *  one); null when the server runs without a state cache. Optional: a server through basal-router may leave it out. */
  state_cache?: { budget_bytes: number; disk: { budget_bytes: number } | null } | null;
  /** Through basal-router: the router's own limits and options, which apply first. */
  router?: RouterCapabilities;
  [field: string]: unknown;
}

/** The "router" part of GET /v1/capabilities through basal-router (counts and switches: no URL, path or key). */
export interface RouterCapabilities {
  replicas: number;
  ready: number;
  homogeneous?: boolean;
  max_requests: number;
  max_requests_per_key: number | null;
  max_body_bytes: number;
  api_keys: boolean;
  replica_timeout_s: number | null;
  load_factor: number;
  prefix_affinity: boolean;
  state_holders: boolean;
  cascade_levels: number | null;
  blend_models: number | null;
  fallback: boolean;
  routes: string[];
  [field: string]: unknown;
}

/** A guard policy (basal_sdk/presets.py POLICIES): hazard -> action at `act_at`, review from `review_at`, severity levels. */
export interface GuardPolicy {
  act_at: number;
  review_at: number;
  severity: { review: number; block: number };
  hazards: Record<string, GuardAction>;
}

export type GuardAction = "support" | "block" | "review" | "pass";

export interface GuardCheck {
  action: GuardAction;
  p: number | null;
  why?: string;
}

/** The decision over a guard_input / guard_output battery. */
export interface GuardDecision {
  action: GuardAction;
  /** The check that set the action (null for pass). */
  reason: string | null;
  checks: Record<string, GuardCheck>;
  mode: "fixed" | "certified";
}

/** The decision over a route_intent answer pair. */
export interface RouteDecision {
  /** The intent key, or "human". */
  route: string;
  complexity?: string;
  level?: number;
  confidence?: number;
  why?: string;
}
