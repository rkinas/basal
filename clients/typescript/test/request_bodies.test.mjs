// What the client sends (a recording fetch, no server): the headers of every request, the request of preset(),
// guard() and route() (the language of their wording, as basal_sdk sends it), yesNo() without sides, and what
// models() makes of a response without models; the server's error code, a redirect that does not fail open; and the
// package loads with require() too.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { describe, test } from "node:test";

import { Basal, BasalError, langOf, presetQuestions } from "../dist/index.js";

/** A client on a fetch that records each request and answers `reply` (else {n: name} per question). */
function recording(options = {}, reply) {
  const sent = [];
  const fetch = async (url, init) => {
    sent.push({ url, init, headers: new Headers(init.headers) });
    if (reply !== undefined) return new Response(JSON.stringify(reply));
    if (init.body === undefined) return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0 }));
    const body = typeof init.body === "string" ? init.body : await init.body.get("request").text();
    const names = Object.keys(JSON.parse(body).questions);
    return new Response(JSON.stringify({ model: "m", usage: {}, answers: Object.fromEntries(names.map((n) => [n, null])) }));
  };
  return { sent, client: new Basal({ url: "http://basal", fetch, ...options }) };
}

const body = (s) => JSON.parse(s.init.body);

describe("headers", () => {
  test("a header given in another case replaces the client's own, and apiKey replaces an Authorization", async () => {
    const { sent, client } = recording({ apiKey: "k1", headers: {
      Authorization: "Bearer other", "Content-Type": "application/json; charset=utf-8", "X-Request-Id": "r1" } });
    await client.yesNo("s", "Late?");
    await client.health();
    for (const { headers } of sent) {
      assert.equal(headers.get("authorization"), "Bearer k1");
      assert.equal(headers.get("x-request-id"), "r1");
    }
    // a Content-Type with the JSON body only: on a GET it made every browser call a CORS preflight
    assert.equal(sent[0].headers.get("content-type"), "application/json; charset=utf-8");
    assert.equal(sent[1].init.method, "GET");
    assert.equal(sent[1].headers.get("content-type"), null);
  });

  test("without apiKey the Authorization given is sent once; a multipart request leaves Content-Type to fetch", async () => {
    const { sent, client } = recording({ headers: { AUTHORIZATION: "Bearer mine", "Content-Type": "text/plain" } });
    await client.yesNo("s", "Late?");
    const png = new Blob([Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])]);
    await client.yesNo("", "Receipt?", {}, { files: [png] });
    assert.equal(sent[0].headers.get("authorization"), "Bearer mine");
    assert.equal(sent[0].headers.get("content-type"), "text/plain");
    assert.equal(sent[1].headers.get("authorization"), "Bearer mine");
    assert.equal(sent[1].headers.get("content-type"), null);  // (fetch sets multipart/form-data with its boundary)
    assert.ok(sent[1].init.body instanceof FormData);
  });
});

describe("preset(), guard() and route() send the language of their wording", () => {
  const POLISH = "nie dziala logowanie do konta, prosze o pomoc";  // Polish without diacritics: the server would read English

  test("detected from the state, given, or the call's lang", async () => {
    assert.equal(langOf(POLISH), "pl");
    const { sent, client } = recording();
    await client.preset(POLISH, "triage");
    await client.preset(POLISH, "triage", "en");
    await client.preset(POLISH, "triage", undefined, undefined, { lang: "en" });
    await client.preset("The card terminal does not work", "moderation", undefined, 0.05);
    assert.deepEqual(sent.map((s) => body(s).lang), ["pl", "en", "en", "en"]);
    assert.deepEqual(body(sent[0]).questions, presetQuestions("triage", "pl"));
    assert.deepEqual(body(sent[1]).questions, presetQuestions("triage", "en"));
    assert.deepEqual(body(sent[2]).questions, presetQuestions("triage", "en"));
    assert.deepEqual(body(sent[3]).questions, presetQuestions("moderation", "en", "", 0.05));
  });

  test("a structured state is read as its JSON text, as basal_sdk reads it (it threw)", async () => {
    const state = { ticket: POLISH, channel: "email" };
    assert.equal(langOf(state), "pl");
    assert.equal(langOf(["The card does not work"]), "en");
    assert.equal(langOf(null), "en");
    const { sent, client } = recording();
    await client.preset(state, "triage");
    await client.route(state);
    assert.deepEqual(sent.map((s) => body(s).lang), ["pl", "pl"]);
    assert.deepEqual(body(sent[0]).state, state);
  });

  test("guard() and route() too", async () => {
    const { sent, client } = recording();
    await client.guard(POLISH, { kind: "input" });
    await client.route(POLISH);
    await client.route(POLISH, { lang: "en" });
    assert.deepEqual(sent.map((s) => body(s).lang), ["pl", "pl", "en"]);
    assert.deepEqual(body(sent[0]).questions, presetQuestions("guard_input", "pl"));
    assert.deepEqual(body(sent[1]).questions, presetQuestions("route_intent", "pl"));
  });
});

describe("yesNo()", () => {
  test("without sides it sends no criteria (basal_sdk's yes_no); with one side only that side", async () => {
    const { sent, client } = recording();
    await client.yesNo("s", "Late?");
    await client.yesNo("s", "Late?", { yes: "late" });
    assert.deepEqual(body(sent[0]).questions, { q: { type: "noul", instructions: "Late?" } });
    assert.deepEqual(body(sent[1]).questions, { q: { type: "noul", instructions: "Late?", criteria: { true: "late" } } });
  });
});

describe("models() and health()", () => {
  test("a response without a list of models is a BasalError, as a decision response without answers", async () => {
    for (const reply of [{}, null, [], { models: { name: "m" } }, "text"]) {
      await assert.rejects(recording({}, reply).client.models(),
        (e) => e instanceof BasalError && e.kind === "server" && e.status === 200 && /no models/.test(e.message));
    }
    assert.deepEqual(await recording({}, { models: [{ name: "m" }] }).client.models(), [{ name: "m" }]);
  });

  test("models() preserves numeric, auto, and 2le<N> orders values", async () => {
    for (const orders of [1, 2, "auto", "2le4"]) {
      const [m] = await recording({}, { models: [{ name: "m", orders }] }).client.models();
      assert.equal(m.orders, orders);
    }
  });

  test("health() returns both direct server and router health shapes", async () => {
    const serverBody = { status: "ok", running: 2, queued: 1, reading: 0 };
    const routerBody = { status: "ok", ready: 1, replicas: 2, in_flight: 0, pools: { main: 1 } };
    const serverHealth = await recording({}, serverBody).client.health();
    assert.deepEqual(serverHealth, serverBody);
    assert.equal(serverHealth.running, 2);
    assert.equal(serverHealth.ready, undefined);
    const routerHealth = await recording({}, routerBody).client.health();
    assert.deepEqual(routerHealth, routerBody);
    assert.equal(routerHealth.running, undefined);
    assert.equal(routerHealth.queued, undefined);
    assert.equal(routerHealth.pools.main, 1);
  });
});

describe("errors", () => {
  const answering = (status, body) => async () => new Response(body, { status });

  test("a BasalError has the server's code, which tells the 503s apart", async () => {
    for (const code of ["ENGINE_STALLED", "OUT_OF_MEMORY", "OVERLOADED"]) {
      const f = answering(503, JSON.stringify({ error: "no", code }));
      await assert.rejects(new Basal({ fetch: f }).yesNo("s", "Late?"), (e) => e.kind === "unavailable" && e.code === code);
    }
    await assert.rejects(new Basal({ fetch: answering(500, "Internal Server Error") }).health(),
      (e) => e instanceof BasalError && e.code === undefined);
    const openai = answering(422, JSON.stringify({ error: { message: "bad", type: "validation_error", code: 422 } }));
    await assert.rejects(new Basal({ fetch: openai }).health(), (e) => e.kind === "validation" && e.code === undefined);
  });

  test("a redirect fetch did not follow (3xx) throws with failOpen too; a 5xx and a 200 without answers fail open", async () => {
    let opened = 0;
    const failOpen = () => (opened++, { q: null });
    for (const status of [301, 302, 307, 308])
      await assert.rejects(new Basal({ fetch: answering(status, "moved"), failOpen }).yesNo("s", "Late?"),
        (e) => e instanceof BasalError && e.status === status);
    assert.equal(opened, 0);
    assert.equal(await new Basal({ fetch: answering(502, "bad gateway"), failOpen }).yesNo("s", "Late?"), null);
    assert.equal(await new Basal({ fetch: answering(200, "{}"), failOpen }).yesNo("s", "Late?"), null);
    assert.equal(opened, 2);
  });

  test("redirects are never followed; a browser's opaque redirect does not fail open either", async () => {
    const inits = [];
    const opaque = async (url, init) => (inits.push(init),
      { type: "opaqueredirect", status: 0, headers: new Headers(), text: async () => "" });
    let opened = 0;
    await assert.rejects(new Basal({ fetch: opaque, failOpen: () => (opened++, { q: null }) }).yesNo("s", "Late?"),
      (e) => e instanceof BasalError && e.status === 0 && /redirect/.test(e.message) && !e.retryable);
    assert.equal(opened, 0);
    assert.equal(inits[0].redirect, "manual");
  });

  test("a URL that is not http(s) is refused when the client is made, not answered by failOpen", () => {
    for (const url of ["not a url", "127.0.0.1:8000", "ftp://h", "localhost"])
      assert.throws(() => new Basal({ url, failOpen: () => ({}) }), (e) => e instanceof TypeError && /url:/.test(e.message));
    for (const url of ["http://basal", "https://basal.example/api/", "http://[::1]:8000"]) new Basal({ url });
  });

  test("a noul answer whose noul is not a probability is a server error, which failOpen answers", async () => {
    for (const noul of [null, "0.9", true, 1.5, -0.1]) {
      const f = async () => new Response(JSON.stringify({ answers: { q: { type: "noul", noul } } }));
      await assert.rejects(new Basal({ fetch: f }).yesNo("s", "Late?"),
        (e) => e instanceof BasalError && e.kind === "server" && e.status === 200 && /not a probability/.test(e.message));
      assert.equal(await new Basal({ fetch: f, failOpen: () => ({ q: null }) }).yesNo("s", "Late?"), null);
    }
  });
});

describe("the package", () => {
  // (Node 20.19+ and 22.12+ load an ES module with require(); the package's exports must name a file for it)
  test("loads with require() by its name, where Node can require an ES module", { skip: !process.features.require_module }, () => {
    const m = createRequire(import.meta.url)("basal-client");
    assert.equal(typeof m.Basal, "function");
  });
});

describe("choice(), yesNo() and score() put a question's own fields on the question", () => {
  test("evidence, ask_if, depends_on, option_keys, coverage, max_error and decision_rule go into q; the rest stays the request's", async () => {
    // (they went to the request body, where basal-serve does not read them: evidence: true returned no spans)
    const { sent, client } = recording();
    await client.choice("s", "Which?", ["a", "b"], { evidence: true, option_keys: "hide", coverage: 0.9, lang: "en",
      trace: true });
    await client.yesNo("s", "Late?", {}, { evidence: true, max_error: 0.05, decision_rule: "builtin:argmax-v1",
      think: "off" });
    await client.score("s", "How bad?", ["low", "high"], { evidence: true, ask_if: { x: ["a"] }, depends_on: ["x"],
      early_exit: "0.99" });
    const [c, y, s] = sent.map(body);
    assert.deepEqual(c.questions.q, { type: "choice", instructions: "Which?", criteria: ["a", "b"],
      evidence: true, option_keys: "hide", coverage: 0.9 });
    assert.equal(c.lang, "en");
    assert.equal(c.trace, true);
    assert.equal(c.evidence, undefined);
    assert.deepEqual(y.questions.q, { type: "noul", instructions: "Late?", evidence: true, max_error: 0.05,
      decision_rule: "builtin:argmax-v1" });
    assert.equal(y.think, "off");
    assert.equal(y.evidence, undefined);
    assert.deepEqual(s.questions.q, { type: "score", instructions: "How bad?", criteria: ["low", "high"], evidence: true,
      ask_if: { x: ["a"] }, depends_on: ["x"] });
    assert.equal(s.early_exit, "0.99");
    assert.equal(s.ask_if, undefined);
  });
});
