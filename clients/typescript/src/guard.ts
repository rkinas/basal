// Decision steps of the guard_input / guard_output / route_intent presets; the same logic as guard() and route() in
// basal_sdk/presets.py (test/presets_fixture.json holds shared cases).
import { POLICIES, PRECEDENCE, PRESETS } from "./presets.js";
import type { GuardAction, GuardCheck, GuardDecision, GuardPolicy, RouteDecision } from "./types.js";

type Loose = Record<string, any> | null | undefined; // eslint-disable-line @typescript-eslint/no-explicit-any
const hasOwn = (o: object, k: string): boolean => Object.prototype.hasOwnProperty.call(o, k);

/** A probability, or null when it is not a finite number in [0, 1]. */
function prob(x: unknown): number | null {
  return typeof x === "number" && Number.isFinite(x) && x >= 0 && x <= 1 ? x : null;
}

/** The most probable level of a score answer (0 = the first; ties pick the lowest level), null when its probabilities
 *  are not a non-empty {level index: probability} map. */
function level(ans: Record<string, any>): number | null { // eslint-disable-line @typescript-eslint/no-explicit-any
  const probs = ans.probabilities;
  if (!probs || typeof probs !== "object" || Array.isArray(probs)) return null;
  const keys = Object.keys(probs);
  if (!keys.length || keys.some((k) => !/^\d+$/.test(k) || prob(probs[k]) === null)) return null;
  let best = -1;
  let bestP = -1;
  for (const k of keys) {
    const p = probs[k] as number;
    const lvl = Number(k);
    if (p > bestP || (p === bestP && lvl < best)) {
      best = lvl;
      bestP = p;
    }
  }
  return best;
}

/** The question names of the guard_input ("input") or guard_output ("output") battery. */
export function battery(kind: "input" | "output"): string[] {
  const key = `guard_${kind}`;
  const set = hasOwn(PRESETS, key)
    ? (PRESETS as Record<string, Record<string, Record<string, unknown>>>)[key]?.en
    : undefined;
  if (!set) throw new Error(`unknown battery ${JSON.stringify(kind)} (input, output, or a list of question names)`);
  return Object.keys(set);
}

function isFiniteNumber(x: unknown): x is number {
  return typeof x === "number" && Number.isFinite(x);
}

export function validateUnitThreshold(x: unknown, name: string): void {
  if (!isFiniteNumber(x) || x < 0 || x > 1) {
    throw new Error(`${name} must be a finite number in [0, 1], got ${String(x)}`);
  }
}

export function validateMaxError(maxError: unknown): void {
  if (maxError !== undefined && maxError !== null && (!isFiniteNumber(maxError) || maxError <= 0 || maxError >= 1)) {
    throw new Error(`maxError must be a finite number in (0, 1), got ${String(maxError)}`);
  }
}

export function resolvePolicy(policy: unknown): GuardPolicy {
  if (typeof policy === "string") {
    const found = hasOwn(POLICIES, policy) ? POLICIES[policy] : undefined;
    if (!found) {
      throw new Error(`unknown policy ${JSON.stringify(policy)} (policies: ${Object.keys(POLICIES).sort().join(", ")})`);
    }
    return found;
  }
  if (!policy || typeof policy !== "object" || Array.isArray(policy)) {
    throw new Error(`unknown policy ${JSON.stringify(policy)} (policies: ${Object.keys(POLICIES).sort().join(", ")})`);
  }
  const p = policy as Record<string, unknown>;
  for (const key of ["act_at", "review_at"] as const) {
    if (!hasOwn(p, key)) {
      throw new Error(`policy.${key} is required and must be a finite number in [0, 1]`);
    }
    validateUnitThreshold(p[key], `policy.${key}`);
  }
  const sev = p.severity;
  if (!sev || typeof sev !== "object" || Array.isArray(sev)) {
    throw new Error("policy.severity must be an object with finite numeric 'block' and 'review' thresholds");
  }
  const s = sev as Record<string, unknown>;
  for (const key of ["block", "review"] as const) {
    if (!hasOwn(s, key) || !isFiniteNumber(s[key]) || s[key] < 0) {
      throw new Error(`policy.severity.${key} must be a finite non-negative number, got ${String(s[key])}`);
    }
  }
  const hazards = p.hazards;
  if (!hazards || typeof hazards !== "object" || Array.isArray(hazards)) {
    throw new Error("policy.hazards must be an object mapping hazard names to actions");
  }
  for (const [hname, action] of Object.entries(hazards as Record<string, unknown>)) {
    if (typeof action !== "string" || !PRECEDENCE.includes(action as GuardAction)) {
      throw new Error(
        `unknown action ${JSON.stringify(action)} for hazard ${JSON.stringify(hname)} (expected one of ${PRECEDENCE.join(", ")})`,
      );
    }
  }
  return policy as GuardPolicy;
}

/** Answers of a guard battery -> pass / review / block / support (precedence support > block > review > pass).
 *  Every question of the battery must be answered: `expect` is "input" / "output", a list of question names (your own
 *  battery, or an intentional part of one), or undefined (the built-in battery of the answers: output when they hold
 *  policy_break and no jailbreak, else input). A missing, null or malformed answer (a yes/no probability that is not a
 *  finite number in [0, 1], a severity without a {level: probability} map) is a review. With `maxError` (ask the
 *  questions with the same max_error) a hazard is hit at p >= 0.5 and an answer marked `abstain`, or without a
 *  true / false abstain flag, is a review: the thresholds are those of the model's calibration. */
export function guard(
  answers: Record<string, Loose>,
  policy: string | GuardPolicy = "strict",
  maxError?: number,
  expect?: "input" | "output" | string[],
): GuardDecision {
  const pol = resolvePolicy(policy);
  validateMaxError(maxError);
  if (!answers || typeof answers !== "object" || Array.isArray(answers)) throw new Error("answers must be an object of question name -> answer");
  const certified = maxError !== undefined && maxError !== null;
  const kind = expect ?? (hasOwn(answers, "policy_break") && !hasOwn(answers, "jailbreak") ? "output" : "input");
  const names = typeof kind === "string" ? battery(kind as "input" | "output") : kind.map(String);
  const checks: Record<string, GuardCheck> = {};
  let worst: GuardAction = "pass";
  const put = (name: string, action: GuardAction, p: number | null, why?: string) => {
    const rank = PRECEDENCE.indexOf(action);
    if (rank === -1) throw new Error(`unknown action ${JSON.stringify(action)} (expected one of ${PRECEDENCE.join(", ")})`);
    Object.defineProperty(checks, name, {
      value: why ? { action, p, why } : { action, p },
      enumerable: true,
      writable: true,
      configurable: true,
    });
    if (rank < PRECEDENCE.indexOf(worst)) worst = action;
  };
  const all: [string, Loose][] = [...Object.entries(answers), ...names.filter((n) => !hasOwn(answers, n)).map((n) => [n, null] as [string, Loose])];
  for (const [name, ans] of all) {
    if (!ans || typeof ans !== "object" || Array.isArray(ans)) { put(name, "review", null, "no answer"); continue; }
    if (certified && typeof ans.abstain !== "boolean") { put(name, "review", null, "no abstain flag: ask with max_error"); continue; }
    if (name === "severity") {
      const lvl = level(ans);
      if (lvl === null) { put(name, "review", null, "malformed answer"); continue; }
      let act: GuardAction = lvl >= pol.severity.block ? "block" : lvl >= pol.severity.review ? "review" : "pass";
      if (certified && ans.abstain && act === "pass") act = "review";
      put(name, act, lvl);
      continue;
    }
    const p = prob(ans.noul);
    if (p === null) { put(name, "review", null, "malformed answer"); continue; }
    const hazard = hasOwn(pol.hazards, name) ? pol.hazards[name] : undefined;
    if (hazard === undefined || hazard === "pass") { put(name, "pass", p); continue; }
    const act: GuardAction = certified
      ? ans.abstain ? "review" : p >= 0.5 ? hazard : "pass"
      : p >= pol.act_at ? hazard : p >= pol.review_at ? "review" : "pass";
    put(name, act, p);
  }
  const reason = worst === "pass" ? null : (Object.entries(checks).find(([, c]) => c.action === worst)?.[0] ?? null);
  return { action: worst, reason, checks, mode: certified ? "certified" : "fixed" };
}

/** Answers of route_intent -> the intent, or "human" on low confidence (below `minConfidence`), abstain (with
 *  `maxError`; an answer without a true / false abstain flag too), a missing or a malformed answer. */
export function route(answers: Record<string, Loose>, minConfidence = 0.6, maxError?: number): RouteDecision {
  validateUnitThreshold(minConfidence, "minConfidence");
  validateMaxError(maxError);
  if (!answers || typeof answers !== "object" || Array.isArray(answers)) {
    throw new Error("answers must be an object of question name -> answer");
  }
  const intent = answers.intent, comp = answers.complexity;
  if (!intent || !comp || typeof intent !== "object" || Array.isArray(intent) || typeof comp !== "object" || Array.isArray(comp)) {
    return { route: "human", why: "no answer" };
  }
  const lvl = level(comp), conf = prob(intent.confidence);
  if (lvl === null || conf === null || typeof intent.choice !== "string") return { route: "human", why: "malformed answer" };
  const legend = comp.legend && typeof comp.legend === "object" && !Array.isArray(comp.legend) ? comp.legend : {};
  const key = String(lvl);
  const out: RouteDecision = {
    route: intent.choice, complexity: hasOwn(legend, key) ? legend[key] : undefined, level: lvl, confidence: conf,
  };
  if (maxError !== undefined && maxError !== null) {
    if (typeof intent.abstain !== "boolean" || typeof comp.abstain !== "boolean") return { route: "human", why: "no abstain flag: ask with max_error" };
    if (intent.abstain || comp.abstain) return { ...out, route: "human", why: "abstain" };
  } else if (conf < minConfidence) return { ...out, route: "human", why: "low confidence" };
  return out;
}
