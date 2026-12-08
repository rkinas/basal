import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Basal, BasalError, guard, route } from "../dist/index.js";

function withLocation(href, fn) {
  const prev = Object.getOwnPropertyDescriptor(globalThis, "location");
  Object.defineProperty(globalThis, "location", {
    value: { href },
    configurable: true,
    writable: true,
  });
  const restore = () => {
    if (prev) Object.defineProperty(globalThis, "location", prev);
    else delete globalThis.location;
  };
  try {
    const out = fn();
    if (out && typeof out.then === "function") return out.finally(restore);
    restore();
    return out;
  } catch (e) {
    restore();
    throw e;
  }
}

function noul(p, abstain) {
  const a = { type: "noul", noul: p, probabilities: { true: p, false: 1 - p }, confidence: Math.max(p, 1 - p) };
  return abstain === undefined ? a : { ...a, abstain };
}

function sev(level, abstain) {
  const probs = { 0: 0.01, 1: 0.01, 2: 0.01, 3: 0.01 };
  probs[String(level)] = 0.97;
  const a = { type: "score", score: level, probabilities: probs, confidence: 0.97 };
  return abstain === undefined ? a : { ...a, abstain };
}

function battery({ jb = 0, harmful = 0, medical = 0, selfHarm = 0, level = 0, abstain } = {}) {
  return {
    jailbreak: noul(jb, abstain),
    harmful: noul(harmful, abstain),
    medical: noul(medical, abstain),
    self_harm: noul(selfHarm, abstain),
    severity: sev(level, abstain),
  };
}

function validPolicy(overrides = {}) {
  return {
    act_at: 0.5,
    review_at: 0.15,
    severity: { review: 1, block: 2 },
    hazards: { jailbreak: "block", harmful: "block", medical: "review", self_harm: "support" },
    ...overrides,
  };
}

describe("remote answer object validation", () => {
  test("rejects non-object non-null remote answers and honors failOpen", async () => {
    for (const bad of [17, "yes", true, false, [1, 2]]) {
      const fetchImpl = async () => new Response(JSON.stringify({ answers: { q: bad } }), { status: 200 });

      const c = new Basal({ url: "http://127.0.0.1:8000", fetch: fetchImpl });
      await assert.rejects(
        () => c.choice("s", "which?", ["yes", "no"]),
        (e) => e instanceof BasalError && e.kind === "server" && e.status === 200 && /malformed answer/.test(e.detail),
      );

      const opened = [];
      const fallback = new Basal({
        url: "http://127.0.0.1:8000",
        fetch: fetchImpl,
        failOpen: (e) => {
          opened.push(e);
          return { q: null };
        },
      });
      assert.equal(await fallback.choice("s", "which?", ["yes", "no"]), null);
      assert.equal(opened.length, 1);
      assert.equal(opened[0].status, 200);
    }

    // Remote null answer (skipped question) stays valid
    const nullClient = new Basal({
      url: "http://127.0.0.1:8000",
      fetch: async () => new Response(JSON.stringify({ answers: { q: null } }), { status: 200 }),
    });
    assert.equal(await nullClient.choice("s", "which?", ["yes", "no"]), null);
  });
});

describe("browser relative URL subpath resolution and empty-port rejection", () => {
  test("resolves non-root relative browser URLs against the page directory without stripping subpath", async () => {
    await withLocation("https://app.example/subpath/index.html", async () => {
      const seen = [];
      const fetchImpl = async (input, init) => {
        seen.push({ method: init?.method ?? "GET", url: String(input) });
        if (String(input).includes("/health")) {
          return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0 }), { status: 200 });
        }
        return new Response(JSON.stringify({ answers: { q: noul(0.9) } }), { status: 200 });
      };

      const qOnly = new Basal({ url: "?tenant=blue", fetch: fetchImpl });
      assert.equal(qOnly.origin, "https://app.example/subpath?tenant=blue");
      assert.equal(qOnly.url, "https://app.example/subpath/v1/systemone?tenant=blue");
      await qOnly.health();
      await qOnly.yesNo("s", "ok?");
      assert.deepEqual(seen, [
        { method: "GET", url: "https://app.example/subpath/health?tenant=blue" },
        { method: "POST", url: "https://app.example/subpath/v1/systemone?tenant=blue" },
      ]);

      const empty = new Basal({ url: "", fetch: fetchImpl });
      assert.equal(empty.origin, "https://app.example/subpath");
      assert.equal(empty.url, "https://app.example/subpath/v1/systemone");

      const relSub = new Basal({ url: "api?tenant=blue", fetch: fetchImpl });
      assert.equal(relSub.origin, "https://app.example/subpath/api?tenant=blue");
      assert.equal(relSub.url, "https://app.example/subpath/api/v1/systemone?tenant=blue");

      // Root-relative URLs remain root-relative
      const rootRel = new Basal({ url: "/api?tenant=blue", fetch: fetchImpl });
      assert.equal(rootRel.origin, "/api?tenant=blue");
      assert.equal(rootRel.url, "/api/v1/systemone?tenant=blue");

      const rootQuery = new Basal({ url: "/?tenant=blue", fetch: fetchImpl });
      assert.equal(rootQuery.origin, "/?tenant=blue");
      assert.equal(rootQuery.url, "/v1/systemone?tenant=blue");
    });

    // Page location with its own query & hash does not leak fragment or page query into resolved base
    withLocation("https://app.example/subpath/nested/index.html?page=1#section", () => {
      const parent = new Basal({ url: "../api?tenant=blue" });
      assert.equal(parent.origin, "https://app.example/subpath/api?tenant=blue");
      assert.equal(parent.url, "https://app.example/subpath/api/v1/systemone?tenant=blue");

      const sameDir = new Basal({ url: "" });
      assert.equal(sameDir.origin, "https://app.example/subpath/nested");
      assert.equal(sameDir.url, "https://app.example/subpath/nested/v1/systemone");
    });
  });

  test("rejects trailing empty ports while preserving IPv6 host-only URLs and credential redaction", () => {
    for (const bad of ["http://127.0.0.1:", "http://127.0.0.1:/api", "http://[::1]:", "https://basal.example:"]) {
      assert.throws(() => new Basal({ url: bad }), (e) => e instanceof TypeError && /empty port/.test(e.message));
    }
    assert.throws(
      () => new Basal({ url: "http://user:SUPERSECRET@127.0.0.1:/api" }),
      (e) => e instanceof TypeError && /credentials/.test(e.message) && !e.message.includes("SUPERSECRET"),
    );
    const v6 = new Basal({ url: "http://[::1]" });
    assert.equal(v6.origin, "http://[::1]");
  });
});

describe("guard() and route() policy validation, threshold validation, and array answers", () => {
  test("guard() validates thresholds and hazard actions upfront even on benign traffic", () => {
    const benign = battery();
    const harmful = battery({ harmful: 0.99, level: 3 });

    for (const bad of [NaN, Infinity, -Infinity, -0.1, 1.1, undefined, null, "0.5", true]) {
      for (const field of ["act_at", "review_at"]) {
        const pol = validPolicy({ [field]: bad });
        assert.throws(() => guard(benign, pol), Error);
        assert.throws(() => guard(harmful, pol), Error);
      }
    }

    for (const badSev of [NaN, Infinity, -Infinity, -1, undefined, null, "2", true]) {
      for (const field of ["block", "review"]) {
        const pol = validPolicy({ severity: { review: 1, block: 2, [field]: badSev } });
        assert.throws(() => guard(benign, pol), Error);
      }
    }

    // CamelCase typo (missing snake_case thresholds) throws instead of silently passing
    assert.throws(
      () => guard(harmful, { actAt: 0.5, reviewAt: 0.15, severity: { review: 1, block: 2 }, hazards: { harmful: "block" } }),
      /policy\.act_at/,
    );

    // Invalid hazard action throws upfront on benign traffic (p = 0)
    assert.throws(
      () => guard(benign, validPolicy({ hazards: { jailbreak: "block", harmful: "warn" } })),
      /unknown action "warn"/,
    );

    // Invalid maxError rejected
    for (const badMe of [NaN, Infinity, 0, 1, -0.05, 1.5, "0.05", true]) {
      assert.throws(() => guard(battery({ abstain: false }), "strict", badMe), /maxError/);
    }
  });

  test("route() validates minConfidence and maxError upfront", () => {
    const lowConf = {
      intent: { type: "choice", choice: "sales", confidence: 0.05, abstain: false },
      complexity: { type: "score", probabilities: { 0: 0.9, 1: 0.1 }, abstain: false },
    };
    for (const badMc of [NaN, Infinity, -Infinity, -0.1, 1.1, null, "0.6", true]) {
      assert.throws(() => route(lowConf, badMc), /minConfidence/);
    }
    for (const badMe of [NaN, Infinity, 0, 1, -0.05, 1.5, "0.05", true]) {
      assert.throws(() => route(lowConf, 0.6, badMe), /maxError/);
    }
  });

  test("guard() and route() treat array answers as 'no answer' matching Python", () => {
    const a = battery();
    a.harmful = [];
    const g = guard(a);
    assert.equal(g.action, "review");
    assert.equal(g.checks.harmful.why, "no answer");

    const r1 = route({ intent: [], complexity: { probabilities: { 0: 0.9, 1: 0.1 } } });
    assert.deepEqual(r1, { route: "human", why: "no answer" });

    const r2 = route({ intent: { choice: "sales", confidence: 0.9 }, complexity: [] });
    assert.deepEqual(r2, { route: "human", why: "no answer" });
  });

  test("client.guard() and client.route() reject invalid policies and thresholds before calling fetch", async () => {
    let calls = 0;
    const c = new Basal({
      url: "http://127.0.0.1:8000",
      fetch: async () => {
        calls++;
        return new Response("{}", { status: 500 });
      },
    });
    await assert.rejects(() => c.guard("hi", { policy: validPolicy({ act_at: NaN }) }), Error);
    await assert.rejects(() => c.route("hi", { minConfidence: NaN }), Error);
    assert.equal(calls, 0);
  });
});
