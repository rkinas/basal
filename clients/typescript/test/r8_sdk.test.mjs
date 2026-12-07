import assert from "node:assert/strict";
import http from "node:http";
import zlib from "node:zlib";
import { describe, test } from "node:test";

import { Basal, BasalError } from "../dist/index.js";

async function startGzipServer(status, failCount = 100) {
  let calls = 0;
  const srv = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const idx = calls++;
      const raw = Buffer.concat(chunks).toString("utf8");
      const body = raw ? JSON.parse(raw) : {};
      if (idx < failCount) {
        const data = Buffer.from("damaged-gzip-payload-bytes");
        res.writeHead(status, {
          "content-type": "application/json",
          "content-encoding": "gzip",
          "content-length": String(data.length),
        });
        res.end(data);
        return;
      }
      const answers = Object.fromEntries(
        Object.keys(body.questions ?? {}).map((k) => [k, { type: "noul", noul: 0.8 }]),
      );
      const data = zlib.gzipSync(Buffer.from(JSON.stringify({ model: "m", answers })));
      res.writeHead(200, {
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

describe("terminal 4xx status preserved on response body decoding failure", () => {
  for (const [status, expectedKind] of [
    [422, "validation"],
    [400, "server"],
    [401, "server"],
    [403, "server"],
    [404, "server"],
    [413, "server"],
  ]) {
    test(`HTTP ${status} with damaged gzip throws BasalError(${expectedKind}, ${status}) without retry or failOpen`, async () => {
      const srv = await startGzipServer(status);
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

  test("GET health() receiving 401 with damaged gzip throws BasalError(server, 401) without retrying", async () => {
    const srv = await startGzipServer(401);
    try {
      const c = new Basal({ url: srv.url, retries: 2, backoff: 0 });
      await assert.rejects(
        c.health(),
        (e) => e instanceof BasalError && e.kind === "server" && e.status === 401 && e.retryable === false,
      );
      assert.equal(srv.calls, 1);
    } finally {
      await srv.close();
    }
  });

  for (const status of [200, 408, 429, 500, 503]) {
    test(`HTTP ${status} with damaged gzip still retries and triggers failOpen`, async () => {
      const srvRetry = await startGzipServer(status, 1);
      try {
        const c = new Basal({ url: srvRetry.url, retries: 2, backoff: 0 });
        const ans = await c.yesNo("s", "Ok?");
        assert.equal(ans.noul, 0.8);
        assert.equal(srvRetry.calls, 2);
      } finally {
        await srvRetry.close();
      }

      const srvFail = await startGzipServer(status, 100);
      try {
        const opened = [];
        const c = new Basal({
          url: srvFail.url,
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
        assert.equal(opened[0].kind, "network");
      } finally {
        await srvFail.close();
      }
    });
  }
});

describe("non-finite numbers are rejected before sending JSON or multipart requests", () => {
  const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0]);

  test("yesNo() rejects NaN, Infinity, and -Infinity in JSON bodies without calling fetch or failOpen", async () => {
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

    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      await assert.rejects(
        c.yesNo("s", "Ok?", {}, { max_error: bad }),
        (e) => e instanceof TypeError && /non-finite/i.test(e.message),
      );
      await assert.rejects(
        c.decide({ nested: [bad] }, { q: { type: "noul", instructions: "Ok?" } }),
        (e) => e instanceof TypeError && /non-finite/i.test(e.message),
      );
    }
    assert.equal(fetched, 0);
    assert.equal(opened, 0);
  });

  test("multipart requests reject NaN, Infinity, and -Infinity without calling fetch or failOpen", async () => {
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

    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      await assert.rejects(
        c.yesNo("s", "Ok?", {}, { max_error: bad, files: [file] }),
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

  test("finite numbers continue to work in both JSON and multipart requests", async () => {
    const seen = [];
    const fetch = async (_url, init) => {
      seen.push(init.body);
      return new Response(JSON.stringify({ model: "m", answers: { q: { type: "noul", noul: 0.7 } } }));
    };
    const c = new Basal({ url: "http://basal", fetch });
    const file = new Blob([PNG], { type: "image/png" });

    const a1 = await c.yesNo({ n: 0, m: -0, f: 1.5 }, "Ok?", {}, { max_error: 0.05 });
    assert.equal(a1.noul, 0.7);
    const a2 = await c.yesNo({ n: 42 }, "Ok?", {}, { max_error: 0.05, files: [file] });
    assert.equal(a2.noul, 0.7);
    assert.equal(seen.length, 2);
  });
});
