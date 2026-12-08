import assert from "node:assert/strict";
import http from "node:http";
import vm from "node:vm";
import { describe, test } from "node:test";

import { Basal, BasalError } from "../dist/index.js";

async function startGzipRedirectServer(status) {
  let calls = 0;
  const srv = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      calls++;
      const data = Buffer.from("damaged-gzip-payload-bytes");
      res.writeHead(status, {
        location: "http://127.0.0.1:9999/elsewhere",
        "content-type": "application/json",
        "content-encoding": "gzip",
        "content-length": String(data.length),
      });
      res.end(data);
    });
  });
  await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const { port } = srv.address();
  return {
    url: `http://127.0.0.1:${port}`,
    get calls() {
      return calls;
    },
    close: () => new Promise((resolve) => srv.close(resolve)),
  };
}

describe("3xx redirect status preserved on response body decoding failure", () => {
  for (const status of [301, 302, 303, 307, 308]) {
    test(`HTTP ${status} redirect with damaged gzip throws BasalError(server, ${status}) without retry or failOpen`, async () => {
      const srv = await startGzipRedirectServer(status);
      const opened = [];
      try {
        const c = new Basal({
          url: srv.url,
          retries: 2,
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
            e.kind === "server" &&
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

  test("GET health() receiving 307 redirect with damaged gzip throws BasalError(server, 307) without retrying", async () => {
    const srv = await startGzipRedirectServer(307);
    try {
      const c = new Basal({ url: srv.url, retries: 2, backoff: 0 });
      await assert.rejects(
        c.health(),
        (e) => e instanceof BasalError && e.kind === "server" && e.status === 307 && e.retryable === false,
      );
      assert.equal(srv.calls, 1);
    } finally {
      await srv.close();
    }
  });
});

describe("cross-realm and same-realm boxed Number non-finite validation", () => {
  const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);

  test("rejects cross-realm and same-realm boxed Number(NaN/Infinity/-Infinity) in JSON and multipart requests", async () => {
    let fetched = 0;
    let opened = 0;
    const fetch = async () => {
      fetched++;
      return new Response(JSON.stringify({ model: "m", answers: { q: { type: "noul", noul: 0.9 } } }));
    };
    const c = new Basal({
      url: "http://basal",
      fetch,
      retries: 2,
      backoff: 0,
      failOpen: () => {
        opened++;
        return { q: null };
      },
    });
    const file = new Blob([PNG], { type: "image/png" });

    const boxedBad = [
      new Number(Number.NaN),
      new Number(Number.POSITIVE_INFINITY),
      new Number(Number.NEGATIVE_INFINITY),
      vm.runInNewContext("new Number(NaN)"),
      vm.runInNewContext("new Number(Infinity)"),
      vm.runInNewContext("new Number(-Infinity)"),
      Object.assign(new Number(Number.NaN), { [Symbol.toStringTag]: "Custom" }),
      Object.assign(new Number(42), { valueOf: () => Number.NaN }),
      Object.assign(new Number(42), { valueOf: () => Number.POSITIVE_INFINITY }),
      Object.assign(new Number(42), { [Symbol.toPrimitive]: () => Number.NaN }),
      Object.assign(new Number(42), { [Symbol.toPrimitive]: () => Number.NEGATIVE_INFINITY }),
      vm.runInNewContext("Object.assign(new Number(42), { valueOf: () => NaN })"),
      vm.runInNewContext("Object.assign(new Number(42), { [Symbol.toPrimitive]: () => Infinity })"),
    ];

    for (const bad of boxedBad) {
      await assert.rejects(
        c.decide({ nested: [bad] }, { q: { type: "noul", instructions: "Ok?" } }),
        (e) => e instanceof TypeError && /non-finite/i.test(e.message),
      );
      await assert.rejects(
        c.request({ value: bad }, { q: { type: "noul", instructions: "Ok?" } }, { files: [file] }),
        (e) => e instanceof TypeError && /non-finite/i.test(e.message),
      );
    }
    assert.equal(fetched, 0);
    assert.equal(opened, 0);
  });

  test("allows cross-realm finite boxed Number, stateful valueOf once, and spoofed plain objects", async () => {
    const seen = [];
    const fetch = async (_url, init) => {
      seen.push(init.body);
      return new Response(JSON.stringify({ model: "m", answers: { q: { type: "noul", noul: 0.7 } } }));
    };
    const c = new Basal({ url: "http://basal", fetch });

    const crossFinite = vm.runInNewContext("new Number(42)");
    let calls = 0;
    const stateful = Object.assign(new Number(1), {
      valueOf() {
        return calls++ === 0 ? 7 : Number.NaN;
      },
    });
    const spoofedPlain = { [Symbol.toStringTag]: "Number", valueOf: () => Number.NaN, ok: true };
    const ans = await c.decide(
      { n: crossFinite, s: stateful, meta: spoofedPlain },
      { q: { type: "noul", instructions: "Ok?" } },
    );
    assert.equal(ans.q.noul, 0.7);
    assert.equal(seen.length, 1);
    const parsed = JSON.parse(seen[0]);
    assert.equal(parsed.state.n, 42);
    assert.equal(parsed.state.s, 7);
    assert.equal(calls, 1);
    assert.equal(parsed.state.meta.ok, true);
  });
});
