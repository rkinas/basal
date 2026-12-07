import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Basal, BasalError, guard, route } from "../dist/index.js";
import { retryAfterOf } from "../dist/errors.js";

describe("decide() undefined questions and non-object trace handling", () => {
  test("decide() ignores undefined-valued questions when checking missing answers", async () => {
    const sent = [];
    const fetch = async (_url, init) => {
      const body = JSON.parse(init.body);
      sent.push(body);
      const answers = Object.fromEntries(
        Object.keys(body.questions).map((k) => [k, { type: "noul", noul: 0.9 }]),
      );
      return new Response(JSON.stringify({ model: "m", answers }));
    };
    let opened = 0;
    const c = new Basal({
      url: "http://basal",
      fetch,
      failOpen: () => {
        opened++;
        return { a: null };
      },
    });
    const out = await c.decide("s", { a: { type: "noul", instructions: "A?" }, b: undefined });
    assert.equal(opened, 0);
    assert.deepEqual(Object.keys(sent[0].questions), ["a"]);
    assert.equal(out.a.noul, 0.9);
    assert.equal("b" in out, false);

    // A genuinely missing defined question still throws and triggers failOpen
    const dropFetch = async () => new Response(JSON.stringify({ model: "m", answers: {} }));
    await assert.rejects(
      new Basal({ url: "http://basal", fetch: dropFetch }).decide("s", { a: { type: "noul", instructions: "A?" }, b: undefined }),
      (e) => e instanceof BasalError && e.kind === "server" && e.status === 200 && e.message.includes("a"),
    );
  });

  test("decide() with trace: true ignores array res.trace", async () => {
    const fetch = async () =>
      new Response(JSON.stringify({
        model: "m",
        answers: {
          length: { type: "noul", noul: 0.8, probabilities: { true: 0.8, false: 0.2 }, confidence: 0.8 },
          0: { type: "noul", noul: 0.7, probabilities: { true: 0.7, false: 0.3 }, confidence: 0.7 },
        },
        trace: ["a", "b", "c"],
      }));
    const c = new Basal({ url: "http://basal", fetch });
    const out = await c.decide(
      "s",
      {
        length: { type: "noul", instructions: "Len?" },
        0: { type: "noul", instructions: "Zero?" },
      },
      { trace: true },
    );
    assert.equal("trace" in out.length, false);
    assert.equal("trace" in out["0"], false);
  });
});

describe("constructor headers, missing global Headers, apiKey, and URL credentials", () => {
  test("constructor works without global Headers and still validates headers and apiKey", async () => {
    const origHeaders = globalThis.Headers;
    const seen = [];
    const customFetch = async (_url, init) => {
      seen.push(init);
      return {
        status: 200,
        type: "basic",
        headers: { get: () => null },
        text: async () => JSON.stringify({ model: "m", answers: { q: { type: "noul", noul: 0.6 } } }),
      };
    };
    try {
      globalThis.Headers = undefined;
      const c = new Basal({ url: "http://basal", fetch: customFetch, apiKey: "  my-key\n", headers: { "X-Test": "ok" } });
      const ans = await c.yesNo("s", "Ok?");
      assert.equal(ans.noul, 0.6);
      assert.equal(seen[0].headers.authorization, "Bearer my-key");
      assert.equal(seen[0].headers["x-test"], "ok");

      assert.throws(() => new Basal({ url: "http://basal", fetch: customFetch, headers: { "bad header": "1" } }), TypeError);
      assert.throws(() => new Basal({ url: "http://basal", fetch: customFetch, headers: { "x-test": "a\r\nb" } }), TypeError);
      assert.throws(() => new Basal({ url: "http://basal", fetch: customFetch, headers: { "x-test": "a\x00b" } }), TypeError);
      assert.throws(() => new Basal({ url: "http://basal", fetch: customFetch, headers: { "x-test": "a\u0100b" } }), TypeError);
      assert.throws(
        () => new Basal({ url: "http://basal", fetch: customFetch, apiKey: "secret-no-echo\r\nX-Bad: 1" }),
        (e) => e instanceof TypeError && !e.message.includes("secret-no-echo"),
      );
    } finally {
      globalThis.Headers = origHeaders;
    }
  });

  test("constructor builds null-prototype headers immune to __proto__ bypass and mutation", async () => {
    assert.throws(
      () => new Basal({ url: "http://basal", headers: JSON.parse('{"__proto__": "bad\\r\\nval"}') }),
      TypeError,
    );

    const seen = [];
    const fetch = async (_url, init) => {
      seen.push(init.headers);
      return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0, model: "m", answers: { q: { type: "noul", noul: 0.8 } } }));
    };
    const c = new Basal({ url: "http://basal", fetch, headers: JSON.parse('{"__proto__": {"x-evil": "1"}}') });
    await c.yesNo("s", "Ok?");
    await c.health();
    for (const h of seen) {
      assert.equal(Object.getPrototypeOf(h), null);
      assert.equal(h["x-evil"], undefined);
    }
  });

  test("constructor trims apiKey whitespace and rejects control chars without echoing secret", async () => {
    const seen = [];
    const fetch = async (_url, init) => {
      seen.push(init.headers.authorization);
      return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0 }));
    };
    await new Basal({ url: "http://basal", fetch, apiKey: "  trimmed-key\r\n" }).health();
    await new Basal({ url: "http://basal", fetch, apiKey: "   \n " }).health();
    assert.deepEqual(seen, ["Bearer trimmed-key", undefined]);

    const secret = "tok-secret-never-echo";
    for (const bad of [`${secret}\r\nX-Inject: 1`, `${secret}\nnext`, `${secret}\x00tail`, `${secret}\u0100`]) {
      assert.throws(
        () => new Basal({ url: "http://basal", apiKey: bad }),
        (e) => e instanceof TypeError && !e.message.includes(secret),
      );
    }
  });

  test("checkUrl() refuses embedded credentials without echoing URL or password", () => {
    for (const badUrl of [
      "http://alice:s3cr3t-pw@127.0.0.1:8000",
      "https://alice@example.com",
      "http://:s3cr3t-pw@127.0.0.1:8000",
      "ftp://alice:s3cr3t-pw@127.0.0.1:8000",
      "http://alice:s3cr3t-pw@[::1",
    ]) {
      assert.throws(
        () => new Basal({ url: badUrl, failOpen: () => ({}) }),
        (e) =>
          e instanceof TypeError &&
          /url:/.test(e.message) &&
          !e.message.includes("s3cr3t-pw") &&
          !e.message.includes("alice"),
      );
    }
  });
});

describe("__proto__ safety in guard() and split()", () => {
  test("guard() preserves __proto__ as an own check and reason without mutating prototype", () => {
    const res = guard({}, "strict", undefined, ["__proto__"]);
    assert.equal(res.action, "review");
    assert.equal(res.reason, "__proto__");
    assert.equal(Object.getPrototypeOf(res.checks), Object.prototype);
    assert.equal(Object.prototype.hasOwnProperty.call(res.checks, "__proto__"), true);
    assert.deepEqual(Object.getOwnPropertyDescriptor(res.checks, "__proto__")?.value, {
      action: "review",
      p: null,
      why: "no answer",
    });
    assert.equal(
      JSON.stringify(res),
      '{"action":"review","reason":"__proto__","checks":{"__proto__":{"action":"review","p":null,"why":"no answer"}},"mode":"fixed"}',
    );
  });

  test("choice(), yesNo(), and score() ignore __proto__ in extra and cannot disable failOpen", async () => {
    const failFetch = async () => new Response(JSON.stringify({ error: "boom" }), { status: 500 });
    const opened = [];
    const c = new Basal({
      url: "http://basal",
      fetch: failFetch,
      failOpen: (e) => {
        opened.push(e.status);
        return { q: null };
      },
    });
    const evilExtra = JSON.parse('{"__proto__": {"failOpen": false, "timeout": 0.001}}');
    assert.equal(await c.choice("s", "Pick?", ["a", "b"], evilExtra), null);
    assert.equal(await c.yesNo("s", "Ok?", {}, evilExtra), null);
    assert.equal(await c.score("s", "Rate?", ["low", "high"], evilExtra), null);
    assert.deepEqual(opened, [500, 500, 500]);
  });
});

describe("Retry-After and score-level tie-breaking parity with Python SDK", () => {
  test("retryAfterOf() matches strict HTTP rules", () => {
    for (const rejected of [
      "1e3",
      "1E3",
      "1_000",
      "Sun, 06 Nov 2099 08:49:37",
      "06 Nov 2099 08:49:37",
      "Sun, 06 Nov 2099 08:49",
      "Sun, 31 Feb 2099 08:49:37 GMT",
      "Sun, 06 Nov 2099 08:49:37 +9900",
      "Sun, 06 Nov 2099 08:49:37 +0060",
      "Fri, 31 Dec 2099 23:59:59 EST",
      "foo 2099",
    ]) {
      assert.equal(retryAfterOf(rejected), undefined, rejected);
    }

    const future = new Date(Date.now() + 30_000);
    const imf = future.toUTCString();
    const minusZero = imf.replace(/ GMT$/, " -0000");
    for (const hdr of [imf, minusZero]) {
      const s = retryAfterOf(hdr);
      assert.ok(typeof s === "number" && s >= 25 && s <= 31, `${hdr}: ${s}`);
    }
    assert.equal(retryAfterOf(new Date(Date.now() - 60_000).toUTCString()), 0);
  });

  test("guard() and route() break tied score levels by lowest numeric level", () => {
    for (const probs of [
      { 2: 0.5, 1: 0.5, 0: 0.0 },
      { 1: 0.5, 2: 0.5, 0: 0.0 },
      { "02": 0.5, "01": 0.5 },
    ]) {
      const g = guard({ severity: { probabilities: probs } }, "strict", undefined, ["severity"]);
      assert.equal(g.action, "review");
      assert.equal(g.checks.severity.p, 1);

      const r = route({
        intent: { choice: "question", confidence: 0.9 },
        complexity: { probabilities: probs, legend: { 0: "simple", 1: "moderate", 2: "complex" } },
      });
      assert.deepEqual(r, { route: "question", complexity: "moderate", level: 1, confidence: 0.9 });
    }

    const rHigh = route({
      intent: { choice: "question", confidence: 0.9 },
      complexity: { probabilities: { 10: 0.5, 2: 0.5 } },
    });
    assert.equal(rHigh.level, 2);
  });
});
