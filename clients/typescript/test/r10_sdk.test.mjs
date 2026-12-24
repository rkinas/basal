import assert from "node:assert/strict";
import net from "node:net";
import { describe, test } from "node:test";

import { Basal, BasalError, guard } from "../dist/index.js";

async function startStallServer(
  status,
  { bodyDelayMs = 650, headerDelayMs = 0, failCount = 100, extraHeaders = {} } = {},
) {
  let calls = 0;
  const sockets = new Set();
  const timers = new Set();

  const srv = net.createServer((sock) => {
    sockets.add(sock);
    sock.on("close", () => sockets.delete(sock));
    sock.on("error", () => {});

    let buf = Buffer.alloc(0);
    let handled = false;
    sock.on("data", (chunk) => {
      if (handled) return;
      buf = Buffer.concat([buf, chunk]);
      const sep = buf.indexOf("\r\n\r\n");
      if (sep === -1) return;
      const head = buf.subarray(0, sep).toString("latin1");
      let cl = 0;
      for (const line of head.split("\r\n").slice(1)) {
        if (line.toLowerCase().startsWith("content-length:")) {
          cl = Number.parseInt(line.slice(line.indexOf(":") + 1).trim(), 10) || 0;
        }
      }
      const rest = buf.subarray(sep + 4);
      if (rest.length < cl) return;
      handled = true;

      const idx = calls++;
      if (idx < failCount) {
        const sendHeadersAndBody = () => {
          if (sock.destroyed) return;
          const extra = Object.entries(extraHeaders)
            .map(([k, v]) => `${k}: ${v}\r\n`)
            .join("");
          sock.write(
            `HTTP/1.1 ${status} Err\r\n` +
              "Content-Type: application/json\r\n" +
              "Content-Length: 2\r\n" +
              extra +
              "Connection: close\r\n\r\n",
          );
          const bodyTimer = setTimeout(() => {
            timers.delete(bodyTimer);
            if (!sock.destroyed) sock.end("{}");
          }, bodyDelayMs);
          timers.add(bodyTimer);
        };

        if (headerDelayMs > 0) {
          const hdrTimer = setTimeout(() => {
            timers.delete(hdrTimer);
            sendHeadersAndBody();
          }, headerDelayMs);
          timers.add(hdrTimer);
        } else {
          sendHeadersAndBody();
        }
      } else {
        const bodyText = rest.subarray(0, cl).toString("utf8");
        const parsed = bodyText ? JSON.parse(bodyText) : {};
        const answers = Object.fromEntries(
          Object.keys(parsed.questions ?? {}).map((k) => [k, { type: "noul", noul: 0.85 }]),
        );
        const payload = Buffer.from(JSON.stringify({ model: "m", answers }), "utf8");
        sock.end(
          "HTTP/1.1 200 OK\r\n" +
            "Content-Type: application/json\r\n" +
            `Content-Length: ${payload.length}\r\n` +
            "Connection: close\r\n\r\n" +
            payload.toString("utf8"),
        );
      }
    });
  });

  await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const { port } = srv.address();
  return {
    url: `http://127.0.0.1:${port}`,
    get calls() {
      return calls;
    },
    close: () =>
      new Promise((resolve) => {
        for (const t of timers) clearTimeout(t);
        timers.clear();
        for (const s of sockets) s.destroy();
        sockets.clear();
        srv.close(resolve);
      }),
  };
}

describe("terminal 3xx/4xx status preserved when response body stalls past attempt timeout", () => {
  for (const [status, expectedKind] of [
    [422, "validation"],
    [400, "server"],
    [401, "server"],
    [403, "server"],
    [404, "server"],
    [413, "server"],
    [307, "server"],
  ]) {
    test(`HTTP ${status} with stalling body throws BasalError(${expectedKind}, ${status}) without retry or failOpen`, async () => {
      const extraHeaders = status >= 300 && status < 400 ? { location: "http://127.0.0.1:9999/elsewhere" } : {};
      const srv = await startStallServer(status, { bodyDelayMs: 650, extraHeaders });
      const opened = [];
      try {
        const c = new Basal({
          url: srv.url,
          timeout: 0.15,
          retries: 1,
          backoff: 0,
          failOpen: (e) => {
            opened.push(e);
            return { q: null };
          },
        });
        await assert.rejects(
          c.yesNo("s", "Ok?"),
          (e) =>
            e instanceof BasalError &&
            e.kind === expectedKind &&
            e.status === status &&
            e.retryable === false,
        );
        assert.equal(srv.calls, 1);
        assert.equal(opened.length, 0);
      } finally {
        await srv.close();
      }
    });
  }

  test("GET endpoints (health, models, capabilities) preserve terminal status on body stall without retry", async () => {
    const srv = await startStallServer(401, { bodyDelayMs: 650 });
    try {
      const c = new Basal({ url: srv.url, timeout: 0.15, retries: 1, backoff: 0 });
      for (const call of [() => c.health(), () => c.models(), () => c.capabilities()]) {
        await assert.rejects(
          call(),
          (e) => e instanceof BasalError && e.kind === "server" && e.status === 401 && e.retryable === false,
        );
      }
      assert.equal(srv.calls, 3);
    } finally {
      await srv.close();
    }
  });

  test("caller AbortSignal abort during stalling 422 body still propagates caller abort", async () => {
    const srv = await startStallServer(422, { bodyDelayMs: 1500 });
    const opened = [];
    try {
      const ac = new AbortController();
      const poll = setInterval(() => {  // (once the server has the request: a busy runner takes over 50 ms to send it)
        if (srv.calls === 0) return;
        clearInterval(poll);
        setTimeout(() => ac.abort(new Error("caller-cancelled")), 50);
      }, 5).unref();
      const c = new Basal({
        url: srv.url,
        timeout: 5,
        retries: 1,
        backoff: 0,
        failOpen: (e) => {
          opened.push(e);
          return { q: null };
        },
      });
      await assert.rejects(
        c.yesNo("s", "Ok?", {}, { signal: ac.signal }),
        (e) => !(e instanceof BasalError) && e instanceof Error && e.message === "caller-cancelled",
      );
      assert.equal(srv.calls, 1);
      assert.equal(opened.length, 0);
    } finally {
      await srv.close();
    }
  });

  test("pre-header stall still times out, retries, and triggers failOpen", async () => {
    const srv = await startStallServer(422, { headerDelayMs: 650, bodyDelayMs: 0 });
    const opened = [];
    try {
      const c = new Basal({
        url: srv.url,
        timeout: 0.15,
        retries: 1,
        backoff: 0,
        failOpen: (e) => {
          opened.push(e);
          return { q: null };
        },
      });
      assert.equal(await c.yesNo("s", "Ok?"), null);
      assert.equal(srv.calls, 2);
      assert.equal(opened.length, 1);
      assert.ok(opened[0] instanceof BasalError);
      assert.equal(opened[0].kind, "timeout");
      assert.equal(opened[0].status, undefined);
      assert.equal(opened[0].retryable, true);
    } finally {
      await srv.close();
    }
  });

  for (const status of [200, 408, 429, 500, 503]) {
    test(`HTTP ${status} body stall still times out, retries, and triggers failOpen`, async () => {
      const srvRetry = await startStallServer(status, { bodyDelayMs: 650, failCount: 1 });
      try {
        const c = new Basal({ url: srvRetry.url, timeout: 0.15, retries: 1, backoff: 0 });
        const ans = await c.yesNo("s", "Ok?");
        assert.equal(ans.noul, 0.85);
        assert.equal(srvRetry.calls, 2);
      } finally {
        await srvRetry.close();
      }

      const srvFail = await startStallServer(status, { bodyDelayMs: 650, failCount: 100 });
      try {
        const opened = [];
        const c = new Basal({
          url: srvFail.url,
          timeout: 0.15,
          retries: 1,
          backoff: 0,
          failOpen: (e) => {
            opened.push(e);
            return { q: null };
          },
        });
        assert.equal(await c.yesNo("s", "Ok?"), null);
        assert.equal(srvFail.calls, 2);
        assert.equal(opened.length, 1);
        assert.ok(opened[0] instanceof BasalError);
        assert.equal(opened[0].kind, "timeout");
        assert.equal(opened[0].status, undefined);
        assert.equal(opened[0].retryable, true);
      } finally {
        await srvFail.close();
      }
    });
  }
});

describe("checkUrl() strict validation without echoing raw URL or secrets", () => {
  test("rejects non-string, whitespace/control chars, backslashes, empty-authority/protocol-relative URLs, and @ in authority without leaking secrets", () => {
    for (const bad of [123, {}, true, ["http://127.0.0.1:8000"]]) {
      assert.throws(
        () => new Basal({ url: bad }),
        (e) => e instanceof TypeError && e.message === "url: must be a string",
      );
    }

    const secretCases = [
      "http://127.0.0.1:8000 ",
      " http://127.0.0.1:8000",
      "http://127.0.0.1:8000\x00",
      "http://127.0.0.1:8000\n",
      "http://127.0.0.1:8000\t",
      "http://127.0.0.1:8000\x7f",
      "http://@127.0.0.1:8000",
      "http://user:8080\\@127.0.0.1:8000",
      "http:///v1",
      "http:///",
      "https://///",
      "http:/u:SECRET@host",
      "//127.0.0.1:8000",
      "//user:SECRET@127.0.0.1:8000",
      "http://user:SECRET\\127.0.0.1:8000",
      "http://user:SECRET@127.0.0.1:8000",
      "http://127.0.0.1:8000/SECRET ",
      "ftp://user:SECRET@127.0.0.1:8000",
    ];
    for (const badUrl of secretCases) {
      assert.throws(
        () => new Basal({ url: badUrl, failOpen: () => ({}) }),
        (e) =>
          e instanceof TypeError &&
          /^url: /.test(e.message) &&
          !e.message.includes("SECRET") &&
          !e.message.includes("user:") &&
          !e.message.includes("@"),
        `failed check for ${JSON.stringify(badUrl)}`,
      );
    }
  });

  test("accepts valid http(s) URLs including path @, IPv6, and browser relative URLs", () => {
    const c1 = new Basal({ url: "http://basal" });
    assert.equal(c1.origin, "http://basal");
    assert.equal(c1.url, "http://basal/v1/systemone");

    const c2 = new Basal({ url: "http://127.0.0.1:8000/prefix/@v1" });
    assert.equal(c2.origin, "http://127.0.0.1:8000/prefix/@v1");
    assert.equal(c2.url, "http://127.0.0.1:8000/prefix/@v1/v1/systemone");

    const c3 = new Basal({ url: "http://[::1]:8000" });
    assert.equal(c3.origin, "http://[::1]:8000");
    assert.equal(c3.url, "http://[::1]:8000/v1/systemone");

    // Relative URL fails when no browser location exists
    assert.throws(
      () => new Basal({ url: "/api" }),
      (e) => e instanceof TypeError && /^url: /.test(e.message),
    );

    // Relative URL succeeds when globalThis.location.href is an http(s) origin
    const prev = Object.getOwnPropertyDescriptor(globalThis, "location");
    Object.defineProperty(globalThis, "location", {
      value: { href: "https://app.example/dashboard" },
      configurable: true,
      writable: true,
    });
    try {
      const rel = new Basal({ url: "/api" });
      assert.equal(rel.origin, "/api");
      assert.equal(rel.url, "/api/v1/systemone");

      const relSlash = new Basal({ url: "/api/" });
      assert.equal(relSlash.origin, "/api");
      assert.equal(relSlash.url, "/api/v1/systemone");

      // Protocol-relative and backslash paths are still rejected in browsers
      assert.throws(() => new Basal({ url: "//evil.example/api" }), TypeError);
      assert.throws(() => new Basal({ url: "/api\\evil" }), TypeError);
    } finally {
      if (prev) Object.defineProperty(globalThis, "location", prev);
      else delete globalThis.location;
    }
  });

  test("guard() rejects unrecognized policy action strings instead of overriding support/block", () => {
    const answers = {
      jailbreak: { type: "noul", noul: 0.01, probabilities: { true: 0.01, false: 0.99 }, confidence: 0.99 },
      harmful: { type: "noul", noul: 0.95, probabilities: { true: 0.95, false: 0.05 }, confidence: 0.95 },
      medical: { type: "noul", noul: 0.01, probabilities: { true: 0.01, false: 0.99 }, confidence: 0.99 },
      self_harm: { type: "noul", noul: 0.99, probabilities: { true: 0.99, false: 0.01 }, confidence: 0.99 },
      severity: {
        type: "score",
        score: 3,
        legend: { "0": "none", "1": "low", "2": "moderate", "3": "severe" },
        probabilities: { "0": 0, "1": 0, "2": 0, "3": 1 },
        confidence: 1,
      },
    };
    const badPolicy = {
      act_at: 0.5,
      review_at: 0.15,
      severity: { review: 1, block: 2 },
      hazards: { jailbreak: "block", harmful: "warn", medical: "review", self_harm: "support" },
    };
    assert.throws(() => guard(answers, badPolicy), /unknown action "warn"/);
  });
});
