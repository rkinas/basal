// The client where there is no Node: Cloudflare Workers, Deno, Bun, browsers. These checks use only what those have
// (fetch's Response, AbortController / AbortSignal, setTimeout, structuredClone) and no server: each fetch is a
// function of the check. A runtime runs them through edge_smoke.mjs (node, deno, bun) or a Worker's fetch handler.
import { Basal, BasalError, guard, imageFromBytes, langOf, presetQuestions } from "../dist/index.js";

const checks = [];
const check = (name, fn) => checks.push([name, fn]);
const ok = (cond, what) => {
  if (!cond) throw new Error(what);
};

/** A fetch that refuses to be called as a method, as the native fetch of browsers and Workers does ("Illegal
 *  invocation" when its `this` is another object). */
function strictFetch(answer) {
  const seen = [];
  const f = function (input, init) {
    if (this !== undefined && this !== globalThis) throw new TypeError("Illegal invocation");
    seen.push({ url: String(input), init });
    return Promise.resolve(answer(String(input), init, seen.length));
  };
  f.seen = seen;
  return f;
}

const json = (o, status = 200, headers = {}) =>
  new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json", ...headers } });

function answers(init) {
  const body = JSON.parse(init.body);
  return json({ model: "m", usage: { input_tokens: 1, output_tokens: 0, questions: 1, branches: 1, latency_ms: 1 },
    answers: Object.fromEntries(Object.keys(body.questions).map((k) => [k, { type: "noul", noul: 0.75 }])) });
}

/** A fetch that answers only when its signal aborts (then it rejects with the signal's reason). */
const hang = (_url, init) => new Promise((_, reject) => {
  init.signal.addEventListener("abort", () => reject(init.signal.reason), { once: true });
});

check("a decision through a fetch that takes no `this`", async () => {
  const f = strictFetch((_u, init) => answers(init));
  const a = await new Basal({ url: "http://basal/", fetch: f, apiKey: "k" }).yesNo("s", "Late?");
  ok(a.noul === 0.75 && a.confidence === 0.75 && a.probabilities.false === 0.25, JSON.stringify(a));
  ok(f.seen[0].url === "http://basal/v1/systemone", f.seen[0].url);
  ok(f.seen[0].init.headers.authorization === "Bearer k", "the bearer token");
});

check("GET routes: health and capabilities", async () => {
  const f = strictFetch((url) => json(url.endsWith("/health") ? { status: "ok", running: 0, queued: 0 } : { endpoints: [] }));
  const b = new Basal({ url: "http://basal", fetch: f });
  ok((await b.health()).status === "ok", "health");
  ok(Array.isArray((await b.capabilities()).endpoints), "capabilities");
});

check("an error status is a BasalError with its kind", async () => {
  const f = strictFetch(() => json({ error: "bad field" }, 422));
  try {
    await new Basal({ fetch: f }).yesNo("s", "Late?");
    ok(false, "no error");
  } catch (e) {
    ok(e instanceof BasalError && e.kind === "validation" && e.detail === "bad field" && !e.retryable, String(e));
  }
});

check("a 503 with Retry-After is retried", async () => {
  const f = strictFetch((_u, init, n) => n === 1 ? json({ error: "busy", code: "OVERLOADED" }, 503, { "retry-after": "0" })
    : answers(init));
  const a = await new Basal({ fetch: f, retries: 1, backoff: 0 }).yesNo("s", "Late?");
  ok(a.noul === 0.75 && f.seen.length === 2, `attempts ${f.seen.length}`);
});

check("the client's timeout", async () => {
  try {
    await new Basal({ fetch: hang, timeout: 0.05 }).health();
    ok(false, "no error");
  } catch (e) {
    ok(e instanceof BasalError && e.kind === "timeout" && e.retryable, String(e));
  }
});

check("a call's own timeout with the caller's signal", async () => {
  const ac = new AbortController();
  try {
    await new Basal({ fetch: hang }).yesNo("s", "Late?", {}, { signal: ac.signal, timeout: 0.05 });
    ok(false, "no error");
  } catch (e) {
    ok(e instanceof BasalError && e.kind === "timeout", String(e));
  }
});

check("the caller's abort passes through", async () => {
  const ac = new AbortController();
  setTimeout(() => ac.abort(new Error("mine")), 10);
  try {
    await new Basal({ fetch: hang }).health(ac.signal);
    ok(false, "no error");
  } catch (e) {
    ok(!(e instanceof BasalError) && e.message === "mine", String(e));
  }
});

check("fail-open answers a server error", async () => {
  const f = strictFetch(() => json({ error: "boom" }, 500));
  ok(await new Basal({ fetch: f, failOpen: () => ({}) }).yesNo("s", "Late?") === null, "null answer");
});

check("files: a Blob as a multipart/form-data part, the Content-Type left to fetch", async () => {
  const f = strictFetch((_u, init) => init.body instanceof FormData
    ? init.body.get("request").text().then((body) => answers({ body })) : json({ error: "not multipart" }, 422));
  const png = new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])]);  // (no type: its bytes tell it)
  const a = await new Basal({ fetch: f }).yesNo("", "Receipt?", {}, { files: [png] });
  ok(a.noul === 0.75, JSON.stringify(a));
  const media = f.seen[0].init.body.getAll("media");
  ok(media.length === 1 && media[0].type === "image/png", "the media part");
  ok(!Object.keys(f.seen[0].init.headers).some((k) => k.toLowerCase() === "content-type"), "no JSON Content-Type");
});

check("presets, the language guess, guard and images need no server", () => {
  ok(langOf("Klient nie zapłacił faktury") === "pl" && langOf("The customer did not pay") === "en", "langOf");
  ok(presetQuestions("triage", "en").urgency.instructions === "How urgent is this case?", "presetQuestions");
  ok(guard({}).action === "review", "guard");
  ok(imageFromBytes(new Uint8Array([137, 80, 78, 71])) === "data:image/png;base64,iVBORw==", "imageFromBytes");
});

/** Runs every check -> their count; throws "<check>: <why>" at the first that fails. */
export async function run() {
  for (const [name, fn] of checks) {
    try {
      await fn();
    } catch (e) {
      throw new Error(`${name}: ${e && e.message ? e.message : e}`, { cause: e });
    }
  }
  return checks.length;
}
