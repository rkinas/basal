import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Basal, BasalError, guard, presetQuestions, route } from "../dist/index.js";

describe("prototype, array, and legend guards in guard/route/presets/trace", () => {
  test("guard() rejects prototype property names as policy and rejects arrays as answers", () => {
    for (const badPolicy of ["toString", "constructor", "__proto__", "valueOf"]) {
      assert.throws(() => guard({}, badPolicy), /unknown policy/);
    }
    assert.throws(() => guard([]), /answers must be an object/);
  });

  test("guard() ignores prototype keys in policy.hazards and missing-name checks", () => {
    const res = guard(
      { toString: { noul: 0.95 }, constructor: { noul: 0.95 } },
      "strict",
      undefined,
      ["toString", "constructor"],
    );
    assert.equal(res.action, "pass");
    assert.equal(res.checks.toString.action, "pass");
    assert.equal(res.checks.constructor.action, "pass");

    const missingProto = guard({}, "strict", undefined, ["toString"]);
    assert.equal(missingProto.action, "review");
    assert.equal(missingProto.checks.toString.why, "no answer");
  });

  test("presetQuestions() rejects prototype property names as preset or language", () => {
    for (const bad of ["toString", "constructor", "__proto__"]) {
      assert.throws(() => presetQuestions(bad), /unknown preset/);
      assert.throws(() => presetQuestions("triage", bad), /has no .* wording/);
    }
  });

  test("route() ignores non-plain-object legend and uses own-property lookup", () => {
    for (const badLegend of [["simple", "moderate"], "simple", 123, true]) {
      const out = route({
        intent: { choice: "billing", confidence: 0.9 },
        complexity: { probabilities: { "0": 0.8, "1": 0.2 }, legend: badLegend },
      });
      assert.deepEqual(out, { route: "billing", complexity: undefined, level: 0, confidence: 0.9 });
    }
    const inherited = Object.create({ "0": "inherited" });
    const out = route({
      intent: { choice: "billing", confidence: 0.9 },
      complexity: { probabilities: { "0": 0.8, "1": 0.2 }, legend: inherited },
    });
    assert.deepEqual(out, { route: "billing", complexity: undefined, level: 0, confidence: 0.9 });
  });

  test("decide() with trace: true does not attach Object.prototype properties as traces", async () => {
    const fetch = async () =>
      new Response(JSON.stringify({
        model: "m",
        answers: { toString: { type: "noul", noul: 0.8, probabilities: { true: 0.8, false: 0.2 }, confidence: 0.8 } },
        trace: {},
      }));
    const c = new Basal({ url: "http://basal", fetch });
    const out = await c.decide("s", { toString: { type: "noul", instructions: "Ok?" } }, { trace: true });
    assert.equal("trace" in out.toString, false);
  });
});

describe("defaults preservation and eager header validation", () => {
  test("per-call undefined fields do not wipe client-wide defaults", async () => {
    const sent = [];
    const fetch = async (_url, init) => {
      sent.push(JSON.parse(init.body));
      return new Response(JSON.stringify({ model: "m", answers: { q: { type: "noul", noul: 0.7 } } }));
    };
    const c = new Basal({ url: "http://basal", fetch, facts: "auto", earlyExit: "balanced" });
    await c.request("s", { q: { type: "noul", instructions: "Ok?" } }, { facts: undefined, early_exit: undefined });
    assert.equal(sent[0].facts, "auto");
    assert.equal(sent[0].early_exit, "balanced");

    await c.decide("s", { q: { type: "noul", instructions: "Ok?" } }, { facts: undefined, early_exit: undefined });
    assert.equal(sent[1].facts, "auto");
    assert.equal(sent[1].early_exit, "balanced");

    await c.request("s", { q: { type: "noul", instructions: "Ok?" } }, { facts: "off" });
    assert.equal(sent[2].facts, "off");
    assert.equal(sent[2].early_exit, "balanced");
  });

  test("constructor validates apiKey and headers eagerly with TypeError", () => {
    assert.throws(() => new Basal({ url: "http://basal", apiKey: "bad\r\nkey" }), TypeError);
    assert.throws(() => new Basal({ url: "http://basal", apiKey: "bad\u0100key" }), TypeError);
    assert.throws(() => new Basal({ url: "http://basal", headers: { "x-test": "a\nb" } }), TypeError);
    assert.throws(() => new Basal({ url: "http://basal", headers: { "bad header": "val" } }), TypeError);
  });
});

describe("missing requested question in HTTP 200 answers triggers failOpen", () => {
  test("decide() throws BasalError(server, 200) and invokes failOpen when a requested question is missing", async () => {
    const fetch = async () =>
      new Response(JSON.stringify({
        model: "m",
        answers: { a: { type: "noul", noul: 0.9 } },
      }));
    const qs = {
      a: { type: "noul", instructions: "First?" },
      b: { type: "noul", instructions: "Second?" },
    };
    await assert.rejects(
      new Basal({ url: "http://basal", fetch }).decide("s", qs),
      (e) => e instanceof BasalError && e.kind === "server" && e.status === 200 && e.message.includes("b"),
    );

    const seen = [];
    const res = await new Basal({
      url: "http://basal",
      fetch,
      failOpen: (e) => {
        seen.push(e);
        return { a: null, b: { type: "noul", noul: 0.5 } };
      },
    }).decide("s", qs);
    assert.equal(seen.length, 1);
    assert.equal(seen[0].kind, "server");
    assert.equal(seen[0].status, 200);
    assert.equal(res.a, null);
    assert.deepEqual(res.b.probabilities, { true: 0.5, false: 0.5 });
  });

  test("choice(), yesNo(), score(), and prototype-named questions reject missing answers and failOpen handles them", async () => {
    const fetch = async () => new Response(JSON.stringify({ model: "m", answers: {} }));
    const c = new Basal({ url: "http://basal", fetch });
    for (const p of [
      c.choice("s", "Pick?", ["x", "y"]),
      c.yesNo("s", "Ok?"),
      c.score("s", "Rate?", ["low", "high"]),
      c.decide("s", { toString: { type: "noul", instructions: "Proto?" } }),
    ]) {
      await assert.rejects(p, (e) => e instanceof BasalError && e.kind === "server" && e.status === 200);
    }

    const cfo = new Basal({ url: "http://basal", fetch, failOpen: () => ({ q: null }) });
    assert.equal(await cfo.choice("s", "Pick?", ["x", "y"]), null);
    assert.equal(await cfo.yesNo("s", "Ok?"), null);
    assert.equal(await cfo.score("s", "Rate?", ["low", "high"]), null);
  });

  test("decide() keeps null answer valid for ask_if-skipped questions without calling failOpen", async () => {
    const fetch = async () => new Response(JSON.stringify({ model: "m", answers: { q: null } }));
    const called = [];
    const c = new Basal({
      url: "http://basal",
      fetch,
      failOpen: (e) => {
        called.push(e);
        return { q: { type: "noul", noul: 0.1 } };
      },
    });
    assert.deepEqual(await c.decide("s", { q: { type: "noul", instructions: "Skipped?" } }), { q: null });
    assert.equal(await c.yesNo("s", "Skipped?"), null);
    assert.equal(called.length, 0);
  });
});
