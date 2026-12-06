// Timeouts, retries and fail-open against a stub HTTP server (node:http on 127.0.0.1 answering a script: a status
// with headers and a body, a slow answer, a connection closed before any answer). The defaults (timeout 60, no
// retries, no fail-open) behave as before.
import assert from "node:assert/strict";
import http from "node:http";
import net from "node:net";
import { after, describe, test } from "node:test";

import { Basal, BasalError } from "../dist/index.js";
import { retryWait } from "../dist/client.js";
import { retryAfterOf } from "../dist/errors.js";

const OVERLOADED = { status: 503, body: { error: "this server has 1 requests in flight", code: "OVERLOADED" }, headers: { "retry-after": "1" } };
const TIMEOUT = { status: 504, body: { error: "no answer in 0.3 s (--request-timeout)", code: "TIMEOUT" } };
const CLOSE = { close: true };  // the connection closed before any answer
const OK = {};

const servers = [];
after(() => servers.forEach((s) => s.close()));

/** A scripted server: request i gets script[i] (the last one repeats); a step {status, body, headers}, {close: true}
 *  or {delay: ms, ...step}. -> {url, seen: [{t, path, body}], gaps()} */
async function stub(...script) {
  const seen = [];
  const timers = new Set();
  const server = http.createServer((req, res) => {
    let data = "";
    req.on("data", (c) => (data += c));
    req.on("end", () => {
      const step = script[Math.min(seen.length, script.length - 1)];
      const body = data ? JSON.parse(data) : undefined;
      seen.push({ t: performance.now(), path: req.url, body });
      const answer = () => {
        timers.delete(timer);
        if (step.close) return req.socket.destroy();
        if (res.destroyed || req.socket.destroyed) return;
        const payload = step.body ?? { model: "m", usage: { input_tokens: 1, output_tokens: 0, questions: 1, branches: 1, latency_ms: 1 },
          answers: Object.fromEntries(Object.keys(body?.questions ?? {}).map((k) => [k, { type: "noul", noul: 0.75 }])) };
        res.writeHead(step.status ?? 200, { "content-type": "application/json", ...(step.headers ?? {}) });
        res.end(typeof payload === "string" ? payload : JSON.stringify(payload));
      };
      const timer = setTimeout(answer, step.delay ?? 0);
      timers.add(timer);
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const s = {
    url: `http://127.0.0.1:${server.address().port}`,
    seen,
    gaps: () => seen.slice(1).map((x, i) => (x.t - seen[i].t) / 1000),
    close: () => {
      timers.forEach(clearTimeout);
      server.closeAllConnections();
      server.close();
    },
  };
  servers.push(s);
  return s;
}

async function closedPort() {
  const s = net.createServer();
  await new Promise((resolve) => s.listen(0, "127.0.0.1", resolve));
  const { port } = s.address();
  await new Promise((resolve) => s.close(resolve));
  return `http://127.0.0.1:${port}`;
}

const rejects = (p, check) => assert.rejects(p, (e) => (check(e), true));

describe("the defaults: as before", () => {
  test("no retry and no fail-open; the error carries the Retry-After", async () => {
    const s = await stub(OVERLOADED, OK);
    await rejects(new Basal({ url: s.url }).yesNo("s", "Late?"), (e) => {
      assert.ok(e instanceof BasalError);
      assert.equal(e.kind, "unavailable");
      assert.equal(e.retryAfter, 1);
      assert.equal(e.retryable, true);
    });
    assert.equal(s.seen.length, 1);
  });
});

describe("retries", () => {
  for (const [name, failure] of [["503", OVERLOADED], ["504", TIMEOUT], ["502", { status: 502, body: "Bad Gateway" }],
    ["429", { status: 429, body: { error: "slow down" } }], ["a closed connection", CLOSE]])
    test(`${name} is retried, the same request again`, async () => {
      const s = await stub(failure, OK);
      const a = await new Basal({ url: s.url, retries: 2, backoff: 0.02 }).yesNo("s", "Late?");
      assert.equal(a.noul, 0.75);
      assert.equal(s.seen.length, 2);
      assert.deepEqual(s.seen[1].body, s.seen[0].body);
      const after = failure === OVERLOADED ? 1 : 0;
      assert.ok(s.gaps()[0] >= after + 0.01 - 0.005, String(s.gaps()));  // Retry-After plus at least half the backoff
    });

  for (const [status, kind] of [[500, "server"], [422, "validation"], [401, "server"], [404, "server"]])
    test(`${status} is not retried`, async () => {
      const s = await stub({ status, body: { error: `status ${status}` } }, OK);
      await rejects(new Basal({ url: s.url, retries: 3 }).yesNo("s", "Late?"), (e) => {
        assert.equal(e.status, status);
        assert.equal(e.kind, kind);
      });
      assert.equal(s.seen.length, 1);
    });

  test("the retries end with the last error; a refused connection too", async () => {
    const s = await stub(TIMEOUT);
    await rejects(new Basal({ url: s.url, retries: 2, backoff: 0.01 }).yesNo("s", "Late?"), (e) => assert.equal(e.status, 504));
    assert.equal(s.seen.length, 3);
    const t = performance.now();
    await rejects(new Basal({ url: await closedPort(), retries: 2, backoff: 0.05 }).health(), (e) => assert.equal(e.kind, "network"));
    assert.ok(performance.now() - t >= (0.025 + 0.05) * 1000 - 5);  // two waits: half of 0.05 s and of 0.1 s at least
  });

  test("the backoff doubles, with jitter; a Retry-After is added; the waits are capped", () => {
    const random = Math.random;
    try {
      Math.random = () => 0;
      assert.deepEqual([0, 1, 2, 3].map((n) => retryWait(n, 1)), [0.5, 1, 2, 4]);  // half of backoff × 2^n
      Math.random = () => 1;
      assert.deepEqual([0, 1, 2, 3].map((n) => retryWait(n, 1)), [1, 2, 4, 8]);  // all of it
      assert.equal(retryWait(0, 1, 1), 2);
      assert.equal(retryWait(100, 1), 60);
      assert.equal(retryWait(5000, 1), 60);
      assert.equal(retryWait(0, 1, 3600), undefined);  // a Retry-After over 60 s: no retry
    } finally {
      Math.random = random;
    }
    const first = Array.from({ length: 200 }, () => retryWait(0, 1));  // clients that failed together come back apart
    assert.ok(Math.min(...first) >= 0.5 && Math.max(...first) <= 1 && new Set(first).size > 190);
    assert.equal(retryWait(3, 0, 2), 2);
  });

  test("the wait honours Retry-After", async () => {
    const s = await stub(OVERLOADED, OK);
    await new Basal({ url: s.url, retries: 1, backoff: 0 }).yesNo("s", "Late?");
    assert.equal(s.seen.length, 2);
    assert.ok(s.gaps()[0] >= 0.99 && s.gaps()[0] < 5, String(s.gaps()));
  });

  test("a Retry-After longer than 60 s ends the retries", async () => {
    const s = await stub({ status: 503, body: { error: "maintenance" }, headers: { "retry-after": "3600" } }, OK);
    await rejects(new Basal({ url: s.url, retries: 3 }).yesNo("s", "Late?"), (e) => assert.equal(e.retryAfter, 3600));
    assert.equal(s.seen.length, 1);
  });

  test("Retry-After in seconds or as an HTTP date", () => {
    for (const [v, s] of [["1", 1], [" 2 ", 2], ["0", 0], ["-5", 0], ["1.5", 1.5], ["soon", undefined], ["", undefined],
      [null, undefined], [undefined, undefined], ["Infinity", undefined]])
      assert.equal(retryAfterOf(v), s, String(v));
    const later = retryAfterOf(new Date(Date.now() + 30000).toUTCString());
    assert.ok(later > 25 && later <= 30, String(later));
    assert.equal(retryAfterOf(new Date(Date.now() - 30000).toUTCString()), 0);
    // (SF-M-06: Date.parse read any text with a year, "foo 2099" a wait of 73 years that ended the retries, and an
    // asctime date in the local zone; basal_sdk reads neither so)
    for (const v of ["foo 2099", "x 1", "Sun, 31 Foo 2099 08:49:37 GMT"]) assert.equal(retryAfterOf(v), undefined, v);
    const t = new Date(Date.now() + 30000);
    const asctime = t.toUTCString().replace(/^(\w{3}), (\d{2}) (\w{3}) (\d{4}) ([\d:]{8}) GMT$/,
      (_, d, day, mon, y, hms) => `${d} ${mon} ${day.replace(/^0/, " ")} ${hms} ${y}`);
    const inAsctime = retryAfterOf(asctime);
    assert.ok(inAsctime > 25 && inAsctime <= 30, `${asctime}: ${inAsctime}`);
    const rfc850 = retryAfterOf(t.toUTCString().replace(/^(\w{3}), (\d{2}) (\w{3}) \d{2}(\d{2})/, "$1day, $2-$3-$4"));
    assert.ok(rfc850 > 25 && rfc850 <= 30, String(rfc850));
  });

  test("the caller's abort ends a backoff wait", async () => {
    const s = await stub(TIMEOUT);
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error("mine")), 100);
    const t = performance.now();
    await rejects(new Basal({ url: s.url, retries: 5, backoff: 30 }).yesNo("s", "Late?", {}, { signal: ac.signal }),
      (e) => assert.equal(e.message, "mine"));
    assert.ok(performance.now() - t < 5000);
    assert.equal(s.seen.length, 1);
  });

  test("retries, backoff and failOpen are checked", () => {
    for (const retries of [-1, 1.5, NaN, Infinity, "2"]) assert.throws(() => new Basal({ retries }), RangeError, String(retries));
    for (const backoff of [-1, NaN, Infinity, "1"]) assert.throws(() => new Basal({ backoff }), RangeError, String(backoff));
    assert.throws(() => new Basal({ failOpen: { q: null } }), TypeError);
  });
});

describe("a call's own timeout", () => {
  test("overrides the client's, both ways; models() and health() take one too", async () => {
    const slow = await stub({ delay: 2000 });
    const t = performance.now();
    await rejects(new Basal({ url: slow.url }).yesNo("s", "Late?", {}, { timeout: 0.2 }), (e) => {
      assert.equal(e.kind, "timeout");
      assert.match(e.detail, /0\.2 s/);
    });
    assert.ok(performance.now() - t < 5000);
    await rejects(new Basal({ url: slow.url }).health(undefined, { timeout: 0.1 }), (e) => assert.equal(e.kind, "timeout"));
    await rejects(new Basal({ url: slow.url }).models(undefined, { timeout: 0.1 }), (e) => assert.equal(e.kind, "timeout"));
    const half = await stub({ delay: 300 });
    const b = new Basal({ url: half.url, timeout: 0.1 });
    assert.equal((await b.decide("s", { late: { type: "noul", instructions: "Late?" } }, { timeout: 5 })).late.noul, 0.75);
    await rejects(b.yesNo("s", "Late?"), (e) => assert.equal(e.kind, "timeout"));  // the client's again
  });

  test("capabilities() takes one and is retried, as models() and health(); it never fails open", async () => {
    const caps = { endpoints: ["/v1/systemone", "/v1/capabilities"], questions: { noul: {} } };
    const slow = await stub({ delay: 2000, body: caps });
    const t = performance.now();
    await rejects(new Basal({ url: slow.url }).capabilities(undefined, { timeout: 0.1 }), (e) => assert.equal(e.kind, "timeout"));
    assert.ok(performance.now() - t < 5000);
    const s = await stub(OVERLOADED, CLOSE, { body: caps });
    assert.deepEqual(await new Basal({ url: s.url, retries: 2, backoff: 0.02 }).capabilities(), caps);
    assert.deepEqual(s.seen.map((x) => x.path), ["/v1/capabilities", "/v1/capabilities", "/v1/capabilities"]);
    assert.ok(s.gaps()[0] >= 1 + 0.01 - 0.005, String(s.gaps()));  // after Retry-After: 1
    const down = await stub(TIMEOUT);
    await rejects(new Basal({ url: down.url, failOpen: () => ({}) }).capabilities(), (e) => assert.equal(e.status, 504));
  });

  test("is not sent to the server, and a timed-out attempt is retried", async () => {
    const s = await stub({ delay: 1000 }, OK);
    assert.equal((await new Basal({ url: s.url, retries: 1, backoff: 0 }).yesNo("s", "Late?", {}, { timeout: 0.2 })).noul, 0.75);
    assert.equal(s.seen.length, 2);
    assert.deepEqual(Object.keys(s.seen[1].body).sort(), ["questions", "state"]);
  });

  test("is checked before any request", async () => {
    const s = await stub(OK);
    for (const timeout of [0, -1, NaN, Infinity, "5", 5e9])
      await assert.rejects(new Basal({ url: s.url }).yesNo("s", "Late?", {}, { timeout }), RangeError, String(timeout));
    assert.equal(s.seen.length, 0);
  });
});

describe("failOpen", () => {
  const noul = (p) => ({ type: "noul", noul: p });

  test("answers once the retries are spent, with the error and the questions", async () => {
    const s = await stub(OVERLOADED);
    const calls = [];
    const failOpen = (error, questions) => {
      calls.push([error, questions]);
      return { q: noul(0) };
    };
    const a = await new Basal({ url: s.url, retries: 1, backoff: 0, failOpen }).yesNo("s", "Late?");
    assert.deepEqual(a, { type: "noul", noul: 0, probabilities: { true: 0, false: 1 }, confidence: 1 });
    assert.equal(s.seen.length, 2);
    const [[error, questions]] = calls;
    assert.ok(error instanceof BasalError && error.status === 503 && error.retryAfter === 1);
    assert.deepEqual(questions, { q: { type: "noul", instructions: "Late?" } });
  });

  test("a request JSON cannot hold throws its own TypeError: no request, no retry, no failOpen", async () => {
    const s = await stub(OK);
    let openings = 0;
    const b = new Basal({ url: s.url, retries: 2, backoff: 0, failOpen: () => (openings++, { q: null }) });
    const circular = {};
    circular.self = circular;
    for (const call of [
      () => b.yesNo(circular, "ok?"),
      () => b.decide({ total: 10n }, { q: { type: "noul", instructions: "ok?" } }),
      () => b.request("s", { q: { type: "noul", instructions: "ok?" } }, { extra: circular }),
      () => b.yesNo(circular, "Receipt?", {}, { files: [new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: "image/png" })] }),
    ])
      await rejects(call(), (e) => assert.ok(e instanceof TypeError && !(e instanceof BasalError), String(e)));
    assert.equal(s.seen.length, 0);
    assert.equal(openings, 0);
    assert.equal((await b.yesNo("s", "ok?")).noul, 0.75);  // (the client still answers what JSON holds)
  });

  test("on no connection, a timeout, a 500, a response that is not JSON; a question left out answers null", async () => {
    const kinds = [];
    const nothing = (error) => {
      kinds.push(error.kind);
      return {};
    };
    const qs = { a: { type: "noul", instructions: "A?" }, b: { type: "score", instructions: "B?", criteria: ["low", "high"] } };
    assert.deepEqual(await new Basal({ url: await closedPort(), failOpen: nothing }).decide("s", qs), { a: null, b: null });
    const slow = await stub({ delay: 2000 });
    assert.equal(await new Basal({ url: slow.url, failOpen: nothing }).yesNo("s", "Late?", {}, { timeout: 0.1 }), null);
    const boom = await stub({ status: 500, body: { error: "boom" } });
    assert.equal(await new Basal({ url: boom.url, failOpen: nothing }).yesNo("s", "Late?"), null);
    const html = await stub({ body: "<html>proxy</html>" });
    assert.equal(await new Basal({ url: html.url, failOpen: nothing }).yesNo("s", "Late?"), null);
    assert.deepEqual(kinds, ["network", "timeout", "server", "server"]);
  });

  test("on a 200 response without answers (a proxy's own JSON), which is not retried", async () => {
    const s = await stub({ body: { status: "ok" } });
    const errors = [];
    const b = new Basal({ url: s.url, retries: 2, backoff: 0, failOpen: (e) => (errors.push(e), {}) });
    assert.equal(await b.yesNo("s", "Late?"), null);
    assert.equal(s.seen.length, 1);
    assert.ok(errors.length === 1 && errors[0].kind === "server" && errors[0].status === 200 && !errors[0].retryable);
  });

  for (const status of [422, 401, 403, 413])
    test(`a request the server refuses as it is (${status}) still throws`, async () => {
      const s = await stub({ status, body: { error: "no" } });
      const called = [];
      await rejects(new Basal({ url: s.url, failOpen: (e) => (called.push(e), {}) }).yesNo("s", "Late?"),
        (e) => assert.equal(e.status, status));
      assert.equal(called.length, 0);
    });

  test("a call's own failOpen overrides the client's; false turns it off; request() and health() throw", async () => {
    const s = await stub(TIMEOUT);
    const b = new Basal({ url: s.url, failOpen: () => ({ q: noul(0.5) }) });
    assert.equal((await b.yesNo("s", "Late?")).noul, 0.5);
    assert.equal((await b.yesNo("s", "Late?", {}, { failOpen: () => ({ q: noul(1) }) })).noul, 1);
    await rejects(b.yesNo("s", "Late?", {}, { failOpen: false }), (e) => assert.equal(e.status, 504));
    assert.equal(await new Basal({ url: s.url }).yesNo("s", "Late?", {}, { failOpen: () => ({}) }), null);
    await rejects(b.request("s", { q: { type: "noul", instructions: "?" } }), (e) => assert.equal(e.status, 504));
    await rejects(b.health(), (e) => assert.equal(e.status, 504));
    await assert.rejects(b.yesNo("s", "Late?", {}, { failOpen: "pass" }), TypeError);
  });

  test("an async failOpen; one that returns no answers is a TypeError", async () => {
    const s = await stub(OVERLOADED);
    const b = new Basal({ url: s.url, failOpen: async (_e, qs) => Object.fromEntries(Object.keys(qs).map((k) => [k, noul(0.25)])) });
    const r = await b.decide("s", { x: { type: "noul", instructions: "X?" } });
    assert.equal(r.x.noul, 0.25);
    assert.equal(r.x.confidence, 0.75);
    await rejects(new Basal({ url: s.url, failOpen: () => null }).yesNo("s", "Late?"), (e) => {
      assert.ok(e instanceof TypeError && /answers by question name/.test(e.message));
      assert.ok(e.cause instanceof BasalError);
    });
  });

  test("reaches preset(), guard() and route()", async () => {
    const s = await stub(TIMEOUT);
    const seen = [];
    const b = new Basal({ url: s.url, failOpen: (_e, qs) => (seen.push(Object.keys(qs)), {}) });
    const p = await b.preset("Hello", "triage", "en");
    assert.ok(Object.keys(p).length > 0 && Object.values(p).every((a) => a === null));
    assert.equal((await b.guard("Hello", { lang: "en" })).action, "review");  // unanswered checks: a person looks
    assert.equal((await b.route("Hello", { lang: "en" })).route, "human");
    assert.equal((await b.guard("Hello", { lang: "en", failOpen: false }).catch((e) => e)).status, 504);
    assert.equal(seen.length, 3);
  });
});

describe("redirects (real sockets: Node's own fetch)", () => {
  test("a 307 to another server is not followed: the state and the key stay here, and failOpen does not answer", async () => {
    const elsewhere = await stub(OK);
    const moved = await stub({ status: 307, headers: { location: `${elsewhere.url}/v1/systemone` }, body: "" });
    let opened = 0;
    const b = new Basal({ url: moved.url, apiKey: "secret-key", headers: { "x-api-key": "secret-key" },
      failOpen: () => (opened++, { q: null }) });
    await assert.rejects(b.yesNo("the state", "Late?"), (e) => e instanceof BasalError && e.status === 307);
    assert.equal(moved.seen.length, 1);
    assert.equal(elsewhere.seen.length, 0);  // (fetch's default re-sent the POST, its state and key, and took the answer)
    assert.equal(opened, 0);
  });
});
