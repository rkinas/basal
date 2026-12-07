import assert from "node:assert/strict";
import http from "node:http";
import { describe, test } from "node:test";

import { Basal } from "../dist/index.js";
import { retryAfterOf } from "../dist/errors.js";

describe("checkUrl() never leaks credentials from malformed URLs", () => {
  test("malformed URLs with embedded credentials never echo username or password", () => {
    const cases = [
      " http://alice:s3cr3t@[::1",
      "http://alice:s3 cr3t@[::1",
      "http://alice:s3/cr3t@[::1",
      "http://alice:s3?cr3t@[::1",
      "http://alice:s3#cr3t@[::1",
      "http:\\\\alice:s3cr3t@:99999",
      "//alice:s3cr3t@example.com",
      "alice:s3cr3t@example.com",
      "http://alice:s3cr3t@example.com:99999",
      "https://alice:s3cr3t@[::1",
    ];
    for (const badUrl of cases) {
      assert.throws(
        () => new Basal({ url: badUrl, failOpen: () => ({}) }),
        (e) =>
          e instanceof TypeError &&
          /url:/.test(e.message) &&
          !e.message.includes("alice") &&
          !e.message.includes("s3cr3t") &&
          !e.message.includes("cr3t") &&
          !e.message.includes("@"),
        `leaked credentials for ${JSON.stringify(badUrl)}`,
      );
    }
  });
});

describe("apiKey and checkHeaders() strict control-char and ASCII validation", () => {
  test("apiKey rejects all C0 controls, DEL, and non-ASCII (including Latin-1) eagerly without echoing secret", () => {
    const secret = "tok-secret-value";
    const badChars = [
      "\x00", "\x01", "\x07", "\x08", "\t", "\n", "\x0b", "\x0c", "\r", "\x1f",
      "\x7f", "\x80", "\xe9", "\xff", "\u0100",
    ];
    for (const ch of badChars) {
      const key = `${secret}${ch}tail`;
      assert.throws(
        () => new Basal({ url: "http://basal", apiKey: key }),
        (e) => e instanceof TypeError && /apiKey:/.test(e.message) && !e.message.includes(secret),
        `accepted bad apiKey char code 0x${ch.charCodeAt(0).toString(16)}`,
      );
    }

    // Without global Headers, constructor still validates identically
    const origHeaders = globalThis.Headers;
    try {
      globalThis.Headers = undefined;
      for (const ch of ["\x01", "\x0b", "\x0c", "\x7f", "\xe9", "\u0100"]) {
        assert.throws(
          () => new Basal({ url: "http://basal", apiKey: `${secret}${ch}x` }),
          (e) => e instanceof TypeError && !e.message.includes(secret),
        );
      }
    } finally {
      globalThis.Headers = origHeaders;
    }
  });

  test("apiKey trims outer whitespace, omits blank keys, and allows valid ASCII keys", async () => {
    const seen = [];
    const fetch = async (_url, init) => {
      seen.push(init.headers.authorization);
      return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0 }));
    };
    await new Basal({ url: "http://basal", fetch, apiKey: "\t valid-key \r\n" }).health();
    await new Basal({ url: "http://basal", fetch, apiKey: " \t\r\n " }).health();
    await new Basal({ url: "http://basal", fetch, apiKey: "key with space" }).health();
    assert.deepEqual(seen, ["Bearer valid-key", undefined, "Bearer key with space"]);
  });

  test("checkHeaders() rejects C0 controls (except HTAB) and DEL eagerly before fetch/failOpen", async () => {
    const badChars = ["\x00", "\x01", "\x08", "\n", "\x0b", "\x0c", "\r", "\x1f", "\x7f", "\u0100"];
    for (const ch of badChars) {
      assert.throws(
        () => new Basal({
          url: "http://basal",
          headers: { "X-Custom": `a${ch}b` },
          retries: 2,
          failOpen: () => ({ q: null }),
        }),
        TypeError,
        `accepted bad header char code 0x${ch.charCodeAt(0).toString(16)}`,
      );
    }

    // Valid headers with HTAB, SP, and Latin-1 work end-to-end against real HTTP server (undici fetch)
    const received = [];
    const srv = http.createServer((req, res) => {
      received.push(req.headers["x-custom"]);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ status: "ok", running: 0, queued: 0 }));
    });
    await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
    try {
      const { port } = srv.address();
      const c = new Basal({
        url: `http://127.0.0.1:${port}`,
        headers: { "X-Custom": "a\tb c" },
      });
      await c.health();
      assert.equal(received[0], "a\tb c");
    } finally {
      await new Promise((resolve) => srv.close(resolve));
    }
  });
});

describe("retryAfterOf() enforces matching HTTP-date separators", () => {
  test("rejects mixed space/hyphen day-month-year separators and keeps consistent dates working", () => {
    for (const mixed of [
      "Sun, 06-Nov 2030 08:49:37 GMT",
      "Sun, 06 Nov-2030 08:49:37 GMT",
      "06-Nov 2030 08:49:37 GMT",
      "06 Nov-2030 08:49:37 GMT",
      "Sunday, 06-Nov 50 08:49:37 GMT",
      "Sunday, 06 Nov-50 08:49:37 GMT",
    ]) {
      assert.equal(retryAfterOf(mixed), undefined, mixed);
    }

    for (const valid of [
      "Sun, 06 Nov 2050 08:49:37 GMT",
      "Sun, 06-Nov-2050 08:49:37 GMT",
      "Sunday, 06-Nov-50 08:49:37 GMT",
      "06 Nov 2050 08:49:37 GMT",
      "06-Nov-2050 08:49:37 GMT",
    ]) {
      const s = retryAfterOf(valid);
      assert.ok(typeof s === "number" && s > 0, `${valid}: ${s}`);
    }

    assert.equal(retryAfterOf("06 Nov 0030 08:49:37 GMT"), 0);
    assert.equal(retryAfterOf("Sun Nov  6 08:49:37 0030"), 0);
    assert.equal(retryAfterOf("29 Feb 0000 08:49:37 GMT"), 0);
  });
});
