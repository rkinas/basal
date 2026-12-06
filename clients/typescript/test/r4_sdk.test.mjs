import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { Basal, BasalError, complete } from "../dist/index.js";

describe("choice list criteria and missing noul probability", () => {
  test("choice() sends array criteria unchanged in raw JSON body (preserving integer-like order and duplicates)", async () => {
    const rawBodies = [];
    const fetch = async (_url, init) => {
      rawBodies.push(init.body);
      return new Response(JSON.stringify({ model: "m", answers: { q: { type: "choice", choice: "10", probabilities: { "10": 0.8, "2": 0.1, "1": 0.1 }, confidence: 0.8 } } }));
    };
    const c = new Basal({ url: "http://basal", fetch });
    await c.choice("s", "Order?", ["10", "2", "1"]);
    await c.choice("s", "Dup?", ["a", "a"]);
    assert.ok(rawBodies[0].includes('"criteria":["10","2","1"]'), rawBodies[0]);
    assert.ok(rawBodies[1].includes('"criteria":["a","a"]'), rawBodies[1]);
  });

  test("complete() rejects a noul answer missing both noul and probabilities (and failOpen handles it)", async () => {
    assert.throws(
      () => complete({ type: "noul" }),
      (e) => e instanceof BasalError && e.kind === "server" && e.status === 200,
    );
    const fetch = async () => new Response(JSON.stringify({ model: "m", answers: { q: { type: "noul" } } }));
    await assert.rejects(
      new Basal({ url: "http://basal", fetch }).yesNo("s", "Late?"),
      (e) => e instanceof BasalError && e.kind === "server" && e.status === 200,
    );
    const opened = await new Basal({
      url: "http://basal",
      fetch,
      failOpen: () => ({ q: null }),
    }).yesNo("s", "Late?");
    assert.equal(opened, null);
  });
});
