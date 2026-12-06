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
      assert.equal(headers.get("content-type"), "application/json; charset=utf-8");
      assert.equal(headers.get("x-request-id"), "r1");
    }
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

describe("models()", () => {
  test("a response without a list of models is a BasalError, as a decision response without answers", async () => {
    for (const reply of [{}, null, [], { models: { name: "m" } }, "text"]) {
      await assert.rejects(recording({}, reply).client.models(),
        (e) => e instanceof BasalError && e.kind === "server" && e.status === 200 && /no models/.test(e.message));
    }
    assert.deepEqual(await recording({}, { models: [{ name: "m" }] }).client.models(), [{ name: "m" }]);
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
});

describe("the package", () => {
  // (Node 20.19+ and 22.12+ load an ES module with require(); the package's exports must name a file for it)
  test("loads with require() by its name, where Node can require an ES module", { skip: !process.features.require_module }, () => {
    const m = createRequire(import.meta.url)("basal-client");
    assert.equal(typeof m.Basal, "function");
  });
});
