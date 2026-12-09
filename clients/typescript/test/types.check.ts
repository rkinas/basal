// Compile-time checks (tsc --noEmit -p test/tsconfig.json): answers are typed by the question's type.
import {
  Basal,
  BasalError,
  type ActAnswer,
  type Answer,
  type ChoiceAnswer,
  type ChoiceQuestion,
  type DecisionRulesInfo,
  type DecisionResponse,
  type FailOpen,
  type FallbackChoiceAnswer,
  type Health,
  type ModelInfo,
  type MultiAnswer,
  type MultiToolAnswer,
  type NoulAnswer,
  type QuestionError,
  type QuestionTrace,
  type RankAnswer,
  type RouterHealth,
  type ServerHealth,
  type SingleToolAnswer,
  type ToolAnswer,
  isQuestionError,
} from "../src/index.js";

type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;
const ok = <T extends true>(_?: T) => undefined;

async function check(b: Basal) {
  const r = await b.decide("state", {
    c: { type: "choice", instructions: "?", criteria: ["a", "b"], coverage: 0.9 },
    y: { type: "noul", instructions: "?" },
    m: { type: "multi", instructions: "?", criteria: { a: "A" }, objective: "f1" },
    a: { type: "act", instructions: "?", criteria: { true: "yes" }, costs: { wrong: 99, defer: 1 }, max_error: 0.05 },
  });
  ok<Equal<typeof r.c, ChoiceAnswer | FallbackChoiceAnswer | null>>();
  ok<Equal<typeof r.y, NoulAnswer | null>>();
  ok<Equal<typeof r.m, MultiAnswer | null>>();
  ok<Equal<typeof r.a, ActAnswer | null>>();
  const choice: string | undefined = r.c?.choice;
  const set: string[] | undefined = r.c?.answer_set;
  const p: number | undefined = r.y?.probabilities.true;
  void [choice, set, p];
  // a tool question's answer: one tool, or with multi: true the set (no tool, no confidence), told apart by multi
  const tools = await b.decide("state", {
    one: { type: "tool", tools: [{ name: "f" }] },
    set: { type: "tool", tools: [{ name: "f" }], multi: true, objective: "threshold" },
    labels: { type: "multi", instructions: "?", criteria: { a: "A" }, objective: "threshold" },
  });
  ok<Equal<typeof tools.one, SingleToolAnswer | null>>();
  ok<Equal<typeof tools.set, MultiToolAnswer | null>>();
  const picked: string | null | undefined = tools.one?.tool;
  const chosen: string[] | undefined = tools.set?.tools;
  const sure: number | undefined = tools.set?.set_confidence;
  const either = (a: ToolAnswer): string | null | string[] => (a.multi === true ? a.tools : a.tool);
  void [picked, chosen, sure, either];
  // @ts-expect-error a multi tool answer has no tool
  void tools.set?.tool;
  // the question's own fields of choice(), yesNo() and score() (evidence, ask_if, depends_on) are typed
  const withSpans = await b.yesNo("state", "?", {}, { evidence: true, depends_on: ["x"], lang: "en" });
  void withSpans;
  // the 3.0.5 fields of GET /v1/models are typed: the weights digest and a looped model's settings
  const [listed] = await b.models();
  const weights: string | null | undefined = listed?.model_weights;
  const passes: number | null | undefined = listed?.varloop_passes;
  const omega: number | null | undefined = listed?.varloop_contrast_omega;
  const loopOpts: Record<string, string | number | boolean> | null | undefined = listed?.varloop_options;
  void [weights, passes, omega, loopOpts];
  // ModelInfo.orders accepts numeric counts, "auto", and "2le<N>"; callers must narrow before numeric methods
  ok<Equal<ModelInfo["orders"], number | "auto" | `2le${number}` | undefined>>();
  const modelExamples: ModelInfo[] = [
    { name: "m", orders: 1 },
    { name: "m", orders: 2 },
    { name: "m", orders: "auto" },
    { name: "m", orders: "2le4" },
  ];
  // @ts-expect-error orders may be "auto" or "2le<N>", not always a number
  void listed?.orders?.toFixed();
  // @ts-expect-error only numeric, "auto", or "2le<N>" orders are valid
  const badOrders: ModelInfo = { name: "m", orders: "3le4" };
  if (typeof listed?.orders === "number") {
    const fixedOrders: string = listed.orders.toFixed();
    void fixedOrders;
  }
  void [modelExamples, badOrders];
  // the state cache of GET /v1/capabilities and the bodies still arriving of GET /health are typed (3.0.5)
  const served = await b.capabilities();
  const budget: number | undefined = served.state_cache?.budget_bytes;
  const disk: number | null | undefined = served.state_cache?.disk && served.state_cache.disk.budget_bytes;
  const reading: number | undefined = (await b.health()).reading;
  void [budget, disk, reading];
  // Health is a union of basal-serve's and basal-router's 200 /health shapes
  ok<Equal<Health, ServerHealth | RouterHealth>>();
  const healthExamples: Health[] = [
    { status: "ok", running: 1, queued: 0, reading: 0 },
    { status: "ok", ready: 1, replicas: 1, in_flight: 0, pools: { main: 1 } },
  ];
  const anyHealth = await b.health();
  // @ts-expect-error running is absent on a router health response
  void anyHealth.running.toFixed();
  // @ts-expect-error queued is absent on a router health response
  void anyHealth.queued.toFixed();
  // @ts-expect-error ready is absent on a server health response
  void anyHealth.ready.toFixed();
  if (anyHealth.running !== undefined) {
    const running: number = anyHealth.running;
    const queued: number = anyHealth.queued;
    void [running.toFixed(), queued.toFixed()];
  } else {
    const ready: number = anyHealth.ready;
    const replicas: number = anyHealth.replicas;
    const inFlight: number = anyHealth.in_flight;
    const mainPool: number | undefined = anyHealth.pools["main"];
    void [ready.toFixed(), replicas.toFixed(), inFlight.toFixed(), mainPool];
  }
  void healthExamples;
  // a multi answer has a threshold only with objective "threshold" (else objective and expected_score)
  // @ts-expect-error threshold may be absent
  const th: number = r.m!.threshold;
  const thOrNot: number | undefined = r.m?.threshold;
  void [th, thOrNot];
  if (r.c && r.c.answered_by !== "fallback") {  // basal's own answer: calibrated probabilities
    const conf: number = r.c.confidence;
    const probs: Record<string, number> = r.c.probabilities;
    void [conf, probs];
  }
  // @ts-expect-error a fallback answer may have no probabilities (the LLM gave no log-probabilities)
  const fp: number = (r.c as FallbackChoiceAnswer).confidence;
  void fp;
  // what basal-router and the server add to an answer: --escalate's answered_by, --blend's blend, --review-sample's
  // review, --reread's reread
  if (r.c && (r.c.answered_by === "first" || r.c.answered_by === "escalated")) {
    const level: number | undefined = r.c.level;
    const conf: number = r.c.confidence;
    void [level, conf];
  }
  const blend: { models: string[]; weights: number[] } | undefined = r.y?.blend;
  const flags: [true | undefined, true | undefined, false | undefined] = [r.y?.review, r.y?.reread, r.y?.calibrated];
  void [blend, flags];

  // rank questions (basal/rank.py) and their answers
  const ranked = await b.decide("query", {
    hits: { type: "rank", instructions: "Does {candidate} answer the question?", candidates: ["a", { key: "k", text: "b", group: "g" }],
      top: 5, choice_context: "auto", prior: { k: 2 } },
  });
  ok<Equal<typeof ranked.hits, RankAnswer | null>>();
  const best: string | undefined = ranked.hits?.ranking[0]?.key;
  void best;
  // @ts-expect-error a rank question takes no ask_if
  await b.decide("s", { r: { type: "rank", instructions: "{candidate}?", candidates: ["a"], ask_if: { x: ["y"] } } });

  // the README: the whole response, usage always there
  const full = await b.request("ticket", { q: { type: "noul", instructions: "Is it a receipt?" } }, { detail: "high" });
  const skipped: string[] | undefined = full.usage.skipped;
  const cut: number | undefined = full.usage.truncated?.dropped_tokens;
  void [skipped, cut];

  // timeouts, retries and fail-open: per client and per call
  const failOpen: FailOpen = (error, questions) => {
    const wait: number | undefined = error.retryAfter;
    void wait;
    return Object.fromEntries(Object.keys(questions).map((k) => [k, null]));
  };
  const robust = new Basal({ timeout: 5, retries: 2, backoff: 0.2, failOpen });
  await robust.yesNo("s", "?", {}, { timeout: 1, failOpen: false });
  await robust.decide("s", { q: { type: "noul", instructions: "?" } }, { timeout: 1, failOpen: async () => ({}) });
  await robust.guard("s", { kind: "output", timeout: 1, failOpen: () => ({}) });
  await robust.route("s", { timeout: 1 });
  await robust.preset("s", "triage", "en", undefined, { timeout: 1, failOpen });
  const health = await robust.health(undefined, { timeout: 1 });
  const longRunning: number | undefined = health.long?.running;  // (a server with a long lane)
  const other: unknown = health["engine_call_s"];  // (fields a newer server adds)
  void [longRunning, other];
  await robust.capabilities(undefined, { timeout: 1 });
  // @ts-expect-error failOpen returns the answers by name
  new Basal({ failOpen: () => 5 });
  // with failOpen (the client's or the call's) an answer may be null (a question it leaves out) and has no trace
  const opened = new Basal({ failOpen: () => ({}) });
  const fo = await opened.yesNo("s", "?");
  ok<Equal<typeof fo, NoulAnswer | null>>();
  // @ts-expect-error a fail-open answer may be null
  const foNoul: number = fo.noul;
  const foTraced = await opened.yesNo("s", "?", {}, { trace: true });
  ok<Equal<typeof foTraced, (NoulAnswer & { trace?: QuestionTrace }) | null>>();
  const foChoice = await opened.choice("s", "?", ["a", "b"]);
  ok<Equal<typeof foChoice, ChoiceAnswer | FallbackChoiceAnswer | null>>();
  const callOpened = await b.yesNo("s", "?", {}, { failOpen: () => ({}) });
  ok<Equal<typeof callOpened, NoulAnswer | null>>();
  const notOpened = await opened.yesNo("s", "?", {}, { failOpen: false });
  ok<Equal<typeof notOpened, NoulAnswer>>();
  const foDecide = await opened.decide("s", { y: { type: "noul", instructions: "?" } }, { trace: true });
  ok<Equal<typeof foDecide.y, (NoulAnswer & { trace?: QuestionTrace }) | null>>();
  void foNoul;

  // basal 3.0 servers: trace and errors per question shape the answers' types; files are Blobs; capabilities typed
  const Y = { y: { type: "noul", instructions: "?" } } as const;
  const traced = await b.decide("s", Y, { trace: true });
  ok<Equal<typeof traced.y, (NoulAnswer & { trace: QuestionTrace }) | null>>();
  const reason: string | undefined = traced.y?.trace.reason;
  const perQuestion = await b.decide("s", Y, { errors: "per_question" });
  ok<Equal<typeof perQuestion.y, NoulAnswer | QuestionError | null>>();
  if (perQuestion.y && !isQuestionError(perQuestion.y)) {
    const noul: number = perQuestion.y.noul;
    void noul;
  }
  // @ts-expect-error with errors per question an answer may be a QuestionError
  const unchecked: number | undefined = perQuestion.y?.noul;
  const plainAnswers = await b.decide("s", Y, { errors: "request", timeout: 1, trace: false });
  ok<Equal<(typeof plainAnswers)["y"], NoulAnswer | null>>();
  const both = await b.yesNo("s", "?", {}, { trace: true, errors: "per_question" });
  ok<Equal<typeof both, (NoulAnswer & { trace: QuestionTrace }) | (QuestionError & { trace: QuestionTrace })>>();
  const plainOne = await b.yesNo("s", "?");
  ok<Equal<typeof plainOne, NoulAnswer>>();
  const plainChoice = await b.choice("s", "?", ["a", "b"], { max_error: 0.05 });
  ok<Equal<typeof plainChoice, ChoiceAnswer | FallbackChoiceAnswer>>();
  const whole = await b.request("s", Y, { trace: true, errors: "per_question" });
  ok<Equal<typeof whole.answers.y, NoulAnswer | QuestionError | null>>();
  const why: QuestionTrace | undefined = whole.trace?.["y"];
  const failed: string[] | undefined = whole.usage.errors;
  await b.decide("s", Y, { files: [new Blob([new Uint8Array(1)], { type: "image/png" }), new File([], "a.wav")] });
  // @ts-expect-error files are Blobs or Files (bytes: new Blob([bytes], { type }))
  await b.decide("s", Y, { files: [new Uint8Array(1)] });
  const caps = await b.capabilities();
  const multipart: boolean = caps.request.media_upload.includes("multipart");
  const perKey: number | null | undefined = caps.router?.max_requests_per_key;
  const cache: number | undefined = caps.limits.response_cache?.ttl_s;
  void [reason, unchecked, why, failed, multipart, perKey, cache];

  // decision rules (experimental): a noul or score question selects one; its answer's decision is typed
  const ruled = await b.decide("s", {
    y: { type: "noul", instructions: "?", decision_rule: "builtin:argmax-v1" },
    s: { type: "score", instructions: "?", criteria: ["low", "high"], decision_rule: "refund" },
  });
  const key: string | undefined = ruled.y?.decision?.key;
  const certification: "map" | "none" | undefined = ruled.s?.decision?.certification;
  const rulesId: string | null | undefined = ruled.s?.decision?.rules_id;
  const decided = await b.yesNo("s", "?", {}, { decision_rule: "builtin:argmax-v1" });
  const refused: string | undefined = new BasalError("validation", "?", { status: 422, decisionRulesCode: "no_rules" })
    .decisionRulesCode;
  // @ts-expect-error a choice question selects no decision rule
  const notRuled: ChoiceQuestion = { type: "choice", instructions: "?", criteria: ["a", "b"], decision_rule: "x" };
  void [key, certification, rulesId, decided.decision?.index, refused, notRuled];
  // GET /v1/models' decision_rules: per rule its request conditions too
  const info = (await b.models())[0]?.decision_rules;
  const conditions: { early_exit: string | null; media: false; reading?: "two-way" | "prefix" | null } | undefined =
    info?.rules["refund"]?.request;
  const typed: DecisionRulesInfo | null | undefined = info;
  void [conditions, typed];

  // @ts-expect-error a choice question needs criteria
  await b.decide("s", { q: { type: "choice", instructions: "?" } });
  // @ts-expect-error an unknown question type is not accepted by name
  await b.decide("s", { q: { instructions: "?" } });
  // @ts-expect-error removed experimental task types are not accepted
  await b.decide("s", { q: { type: "classify", labels: ["a", "b"] } });
  // @ts-expect-error removed experimental task types are not accepted
  await b.decide("s", { q: { type: "verify", claims: ["x"] } });
  // @ts-expect-error removed experimental task types are not accepted
  await b.decide("s", { q: { type: "compress", instructions: "?" } });
  // @ts-expect-error removed experimental task types are not accepted
  await b.decide("s", { q: { type: "extract", schema: {} } });
}
void check;

// representative responses: skipped answers, media (calibration "text"), the router's fallback, a rank answer
const responses: DecisionResponse[] = [
  { model: "m", answers: { q: null }, usage: { input_tokens: 1, output_tokens: 0, questions: 1, branches: 0, latency_ms: 1, skipped: ["q"] } },
  { model: "m", answers: { q: { type: "noul", noul: 0.9, probabilities: { true: 0.9, false: 0.1 }, confidence: 0.9, calibration: "text" } },
    usage: { input_tokens: 9, output_tokens: 0, questions: 1, branches: 1, latency_ms: 2,
      media: { images: 1, audio: 0, media_tokens: 280, detail: "default" } } },
  { model: "m", fallback: { below: 0.5, asked: ["c"], answered: ["c"] },
    answers: { c: { type: "choice", choice: "b", probabilities: null, confidence: null, answered_by: "fallback", model: "llm",
      calibrated: false, basal: { choice: "a", confidence: 0.4, model: "m" } } },
    usage: { input_tokens: 9, output_tokens: 0, questions: 1, branches: 2, latency_ms: 3 } },
  { model: "m", answers: { r: { type: "rank", ranking: [{ key: "7", score: 0.9, choice: 0.8 }], top: "7", candidates: 40, requests: 2,
    experimental: true } }, usage: { input_tokens: 9, output_tokens: 0, questions: 1, branches: 41, latency_ms: 9 } },
];
const answer: Answer | null | undefined = responses[0]?.answers["q"];
void answer;
