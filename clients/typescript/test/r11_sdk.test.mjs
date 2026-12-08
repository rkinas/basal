import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Basal, langOf, presetQuestions } from "../dist/index.js";

function mockFetch(seen) {
  return async (input, init) => {
    const url = String(input);
    seen.push({ method: init?.method ?? "GET", url });
    const path = url.split("?", 1)[0];
    if (path.endsWith("/health")) {
      return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0 }), { status: 200 });
    }
    if (path.endsWith("/v1/models")) {
      return new Response(JSON.stringify({ models: [{ name: "m" }] }), { status: 200 });
    }
    if (path.endsWith("/v1/capabilities")) {
      return new Response(JSON.stringify({ version: "3.0.5" }), { status: 200 });
    }
    if (path.endsWith("/v1/systemone")) {
      return new Response(
        JSON.stringify({ model: "m", answers: { q: { type: "noul", noul: 0.8 } } }),
        { status: 200 },
      );
    }
    return new Response("not found", { status: 404 });
  };
}

describe("URL fragment rejection and query-preserving path joining", () => {
  test("rejects base URLs with #fragment without leaking secrets", () => {
    for (const bad of [
      "http://127.0.0.1:8000#frag",
      "http://127.0.0.1:8000#",
      "http://127.0.0.1:8000/api?tenant=blue#frag",
      "https://basal.example/v1#top",
    ]) {
      assert.throws(
        () => new Basal({ url: bad }),
        (e) => e instanceof TypeError && /^url: /.test(e.message) && /fragment/i.test(e.message),
      );
    }

    assert.throws(
      () => new Basal({ url: "http://user:SUPERSECRET@127.0.0.1:8000#frag" }),
      (e) =>
        e instanceof TypeError &&
        /credentials/.test(e.message) &&
        !e.message.includes("SUPERSECRET") &&
        !e.message.includes("@"),
    );

    const prevLocation = globalThis.location;
    try {
      Object.defineProperty(globalThis, "location", {
        value: { href: "https://app.example/dashboard" },
        configurable: true,
        writable: true,
      });
      assert.throws(
        () => new Basal({ url: "/api#frag" }),
        (e) => e instanceof TypeError && /fragment/i.test(e.message),
      );
    } finally {
      if (prevLocation === undefined) delete globalThis.location;
      else Object.defineProperty(globalThis, "location", { value: prevLocation, configurable: true, writable: true });
    }
  });

  test("joins endpoint paths before ?query and preserves ?query on absolute URLs", async () => {
    for (const [baseUrl, prefix, query] of [
      ["http://127.0.0.1:8000/api?tenant=blue", "http://127.0.0.1:8000/api", "?tenant=blue"],
      ["http://127.0.0.1:8000/api/?tenant=blue", "http://127.0.0.1:8000/api", "?tenant=blue"],
      ["http://127.0.0.1:8000/?tenant=blue", "http://127.0.0.1:8000", "?tenant=blue"],
      ["http://127.0.0.1:8000?tenant=blue&k=1", "http://127.0.0.1:8000", "?tenant=blue&k=1"],
    ]) {
      const seen = [];
      const c = new Basal({ url: baseUrl, fetch: mockFetch(seen) });
      assert.equal(c.url, `${prefix}/v1/systemone${query}`);
      assert.equal((await c.health()).status, "ok");
      assert.deepEqual(await c.models(), [{ name: "m" }]);
      assert.equal((await c.capabilities()).version, "3.0.5");
      assert.equal((await c.yesNo("state", "Ok?")).noul, 0.8);
      assert.deepEqual(seen, [
        { method: "GET", url: `${prefix}/health${query}` },
        { method: "GET", url: `${prefix}/v1/models${query}` },
        { method: "GET", url: `${prefix}/v1/capabilities${query}` },
        { method: "POST", url: `${prefix}/v1/systemone${query}` },
      ]);
    }
  });

  test("joins endpoint paths before ?query on relative browser URLs", async () => {
    const prevLocation = globalThis.location;
    try {
      Object.defineProperty(globalThis, "location", {
        value: { href: "https://app.example/dashboard" },
        configurable: true,
        writable: true,
      });
      const seen = [];
      const c = new Basal({ url: "/api?tenant=blue", fetch: mockFetch(seen) });
      assert.equal(c.url, "/api/v1/systemone?tenant=blue");
      assert.equal((await c.health()).status, "ok");
      assert.equal((await c.yesNo("state", "Ok?")).noul, 0.8);
      assert.deepEqual(seen, [
        { method: "GET", url: "/api/health?tenant=blue" },
        { method: "POST", url: "/api/v1/systemone?tenant=blue" },
      ]);

      const root = new Basal({ url: "/?tenant=blue", fetch: mockFetch([]) });
      assert.equal(root.url, "/v1/systemone?tenant=blue");
    } finally {
      if (prevLocation === undefined) delete globalThis.location;
      else Object.defineProperty(globalThis, "location", { value: prevLocation, configurable: true, writable: true });
    }
  });
});

describe("NFC-normalized Polish language detection", () => {
  test("detects NFD Polish diacritics and picks Polish presets", () => {
    const nfd = "Zgubiono gęś".normalize("NFD");
    assert.notEqual(nfd, "Zgubiono gęś");
    assert.equal(langOf(nfd), "pl");
    assert.equal(langOf({ note: nfd }), "pl");
    const qs = presetQuestions("triage", undefined, nfd);
    assert.match(qs.urgency.instructions.toLowerCase(), /pilna/);
  });
});
