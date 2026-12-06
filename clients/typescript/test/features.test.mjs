// What basal 3.0 servers add, per call: `trace: true`, `errors: "per_question"` and `files` (media as
// multipart/form-data), against a real basal-serve (the repo's stub engine; see stub_server.py, --media for files), and
// what a call sends without them (a recording fetch).
import assert from "node:assert/strict";
import { after, before, describe, test } from "node:test";

import { Basal, BasalError, isQuestionError, mediaTypeOf } from "../dist/index.js";
import { startServer } from "./helpers.mjs";

let server, media, b, m;
before(async () => {
  [server, media] = await Promise.all([startServer(), startServer(["--media"])]);
  b = new Basal({ url: server.url });
  m = new Basal({ url: media.url });
});
after(() => [server, media].forEach((s) => s?.stop()));

const SIDES = { yes: "yes ~0.97", no: "no ~0.03" };  // the stub reads the weights at the end
const CHOICE = { a: "first ~0.6", b: "second ~0.3", c: "third ~0.1" };
// an 8 x 8 PNG
const PNG = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAFElEQVR4nGM8wcXFgA0wYRUdtBIAse4A7AgtPbsAAAAASUVORK5CYII="),
  (c) => c.charCodeAt(0));
const RECEIPT = { q: { type: "noul", instructions: "Is there a receipt in the picture?", criteria: { true: "yes ~0.97", false: "no ~0.03" } } };

const withoutTrace = ({ trace, ...a }) => a;

/** A client on a fetch that records each request (its body and headers) and answers `reply` (else {n: name} per
 *  question), after the given statuses. */
function recording(statuses = [], reply) {
  const sent = [];
  const fetch = async (url, init) => {
    sent.push(init);
    const status = statuses.shift();
    if (status) return new Response(JSON.stringify({ error: "busy" }), { status });
    let names = [];
    if (typeof init.body === "string") names = Object.keys(JSON.parse(init.body).questions);
    else names = Object.keys(JSON.parse(await init.body.get("request").text()).questions);
    return new Response(JSON.stringify(reply ?? { model: "m", usage: {}, answers: Object.fromEntries(names.map((n) => [n, { n }])) }));
  };
  return { sent, client: new Basal({ url: "http://basal", fetch, backoff: 0, retries: statuses.length }) };
}

describe("without the new options", () => {
  test("a call sends JSON with state and questions only, and the answers are the server's", async () => {
    const { sent, client } = recording();
    const answers = await client.decide("s", { a: { type: "noul", instructions: "Late?" } });
    const one = await client.yesNo("s", "Late?");
    for (const init of sent) {
      assert.equal(init.headers["content-type"], "application/json");
      assert.deepEqual(Object.keys(JSON.parse(init.body)).sort(), ["questions", "state"]);
    }
    assert.deepEqual(answers, { a: { n: "a" } });
    assert.deepEqual(one, { n: "q" });
  });
});

describe("trace", () => {
  test("each answer has its trace; the answers are those without it", async () => {
    const qs = { c: { type: "choice", instructions: "Which?", criteria: CHOICE }, y: { type: "noul", instructions: "Late?", criteria: SIDES } };
    const plain = await b.decide("x", qs);
    const traced = await b.decide("x", qs, { trace: true });
    assert.deepEqual(withoutTrace(traced.c), plain.c);
    assert.deepEqual(withoutTrace(traced.y), plain.y);
    assert.equal(traced.c.trace.chosen, "a");
    assert.deepEqual(traced.c.trace.candidates, ["a", "b", "c"]);
    assert.equal(traced.c.trace.action, "answer");
    assert.deepEqual(traced.y.trace.probabilities, plain.y.probabilities);
    const one = await b.yesNo("x", "Urgent?", SIDES, { trace: true, max_error: 0.05 });
    assert.equal(one.trace.threshold, 0.9);  // (the stub's calibration certifies noul at 0.9 for max_error 0.05)
    assert.match(one.trace.reason, /reaches the threshold 0\.9000 certified for noul at max_error 0\.05/);
  });

  test("a question skipped by ask_if answers null; request() has every question's trace", async () => {
    const qs = {
      c: { type: "choice", instructions: "Which?", criteria: CHOICE },
      pay: { type: "noul", instructions: "Pay?", ask_if: { c: ["b"] } },
    };
    const answers = await b.decide("x", qs, { trace: true });
    assert.equal(answers.pay, null);
    const whole = await b.request("x", qs, { trace: true });
    assert.equal(whole.trace.pay.action, "skip");
    assert.deepEqual(whole.trace.c, answers.c.trace);
    assert.equal(whole.answers.c.trace, undefined);  // (the response as the server sent it)
  });
});

describe("errors per question", () => {
  const qs = { c: { type: "choice", instructions: "Which?", criteria: CHOICE }, x: { type: "colour", instructions: "?" } };

  test("an invalid question answers a QuestionError and the others are answered", async () => {
    await assert.rejects(b.decide("x", qs), (e) => e instanceof BasalError && e.kind === "validation");
    const answers = await b.decide("x", qs, { errors: "per_question" });
    assert.ok(isQuestionError(answers.x) && !isQuestionError(answers.c));
    assert.deepEqual(answers.x, { error: "question 'x': unknown type 'colour'", code: "INVALID_REQUEST" });
    assert.deepEqual(answers.c, (await b.decide("x", { c: qs.c })).c);
    const whole = await b.request("x", qs, { errors: "per_question" });
    assert.deepEqual(whole.usage.errors, ["x"]);
    const traced = await b.decide("x", qs, { errors: "per_question", trace: true });
    assert.equal(traced.x.trace.action, "error");
    const one = await b.choice("x", "Which?", { a: "A" }, { errors: "per_question" });
    assert.ok(isQuestionError(one) && /options/.test(one.error));
  });

  test("isQuestionError tells an error object from answers", () => {
    assert.equal(isQuestionError({ error: "e", code: "INVALID_REQUEST" }), true);
    for (const a of [null, undefined, "e", { type: "noul", noul: 0.5 }, { type: "x", error: "e" }, { error: 5 }])
      assert.equal(isQuestionError(a), false);
  });
});

describe("decision rules (experimental)", () => {
  const BUILTIN = "builtin:argmax-v1";

  test("a question that selects a rule gets its decision, after the answer as without it", async () => {
    const y = { type: "noul", instructions: "Late?", criteria: SIDES };
    const plain = await b.decide("x", { y });
    const ruled = await b.decide("x", { y: { ...y, decision_rule: BUILTIN } });
    const { decision, ...rest } = ruled.y;
    assert.deepEqual(rest, plain.y);
    assert.deepEqual(Object.keys(ruled.y).at(-1), "decision");
    assert.equal(decision.key, "true");
    assert.deepEqual([decision.rule_id, decision.rules_id, decision.method, decision.certification, decision.experimental],
      [BUILTIN, null, "argmax", "map", true]);
    const one = await b.yesNo("x", "Late?", SIDES, { decision_rule: BUILTIN });
    assert.equal(one.decision.key, "true");
    const level = await b.score("x", "How late?", ["on time ~0.1", "late ~0.7", "very late ~0.2"], { decision_rule: BUILTIN });
    assert.deepEqual([level.decision.key, level.decision.index], ["1", 1]);
  });

  test("a refused rule is a validation error with its code, or a QuestionError per question", async () => {
    const qs = { y: { type: "noul", instructions: "Late?", criteria: SIDES, decision_rule: "fitted" },
      c: { type: "choice", instructions: "Which?", criteria: CHOICE } };
    await assert.rejects(b.decide("x", qs),
      (e) => e instanceof BasalError && e.kind === "validation" && e.decisionRulesCode === "no_rules");
    const answers = await b.decide("x", qs, { errors: "per_question" });
    assert.ok(isQuestionError(answers.y) && answers.y.decision_rules_code === "no_rules");
    assert.equal(answers.c.type, "choice");
  });
});

describe("capabilities", () => {
  test("say what the server takes, typed (trace, errors, media upload, response cache)", async () => {
    const plain = await b.capabilities();
    assert.deepEqual(plain.request.trace, [false, true]);
    assert.deepEqual(plain.request.errors, ["request", "per_question"]);
    assert.deepEqual(plain.request.media_upload, []);
    assert.equal(plain.limits.response_cache, null);
    assert.equal(plain.router, undefined);
    const withMedia = await m.capabilities();
    assert.deepEqual(withMedia.request.media_upload, ["base64", "multipart"]);
    assert.deepEqual(withMedia.request.media, ["image", "audio"]);
  });
});

describe("files: media as multipart/form-data", () => {
  test("a Blob, a File and bytes without a type are answered as the same request with base64 media", async () => {
    const asJson = await m.decide("", RECEIPT, { media: [{ type: "image", data: btoa(String.fromCharCode(...PNG)) }] });
    assert.equal(asJson.q.type, "noul");
    assert.ok(Math.abs(asJson.q.noul - 0.97) < 1e-6);
    for (const f of [new Blob([PNG], { type: "image/png" }), new File([PNG], "receipt.png", { type: "image/png" }),
      new Blob([PNG]), new File([PNG], "receipt.bin", { type: "application/octet-stream" })])
      assert.deepEqual(await m.decide("", RECEIPT, { files: [f] }), asJson);
    const whole = await m.request("", RECEIPT, { files: [new Blob([PNG]), new Blob([PNG])] });
    assert.equal(whole.usage.media.images, 2);
  });

  test("a server without media answers 422, as for base64 media", async () => {
    await assert.rejects(b.decide("", RECEIPT, { files: [new Blob([PNG])] }),
      (e) => e instanceof BasalError && e.kind === "validation" && /does not take media/.test(e.message));
  });

  test("the parts sent, without the JSON content type; a retry sends the same files", async () => {
    const { sent, client } = recording([503]);
    await client.decide("s", { a: { type: "noul", instructions: "Receipt?" } }, { files: [new File([PNG], "photo.png")], lang: "en" });
    assert.equal(sent.length, 2);
    for (const init of sent) {
      assert.ok(init.body instanceof FormData);
      assert.equal(Object.keys(init.headers).some((k) => k.toLowerCase() === "content-type"), false);
      const request = init.body.get("request");
      assert.equal(request.type, "application/json");
      assert.deepEqual(JSON.parse(await request.text()), { state: "s", questions: { a: { type: "noul", instructions: "Receipt?" } }, lang: "en" });
      const [file, ...rest] = init.body.getAll("media");
      assert.equal(rest.length, 0);
      assert.equal(file.type, "image/png");
      assert.equal(file.name, "photo.png");
      assert.deepEqual(new Uint8Array(await file.arrayBuffer()), PNG);
    }
  });

  test("a file whose type is not known, or not a Blob, throws before any request", async () => {
    const { sent, client } = recording([], undefined);
    await assert.rejects(client.decide("s", RECEIPT, { files: [new Blob([new Uint8Array([1, 2, 3])])] }),
      (e) => e instanceof TypeError && /its type is not known/.test(e.message));
    await assert.rejects(client.decide("s", RECEIPT, { files: [PNG] }), (e) => e instanceof TypeError && /a Blob or File/.test(e.message));
    await assert.rejects(client.decide("s", RECEIPT, { files: new Blob([PNG]) }), (e) => e instanceof TypeError && /a list/.test(e.message));
    assert.equal(sent.length, 0);
    await client.decide("s", RECEIPT, { files: [] });  // (no files: a JSON request)
    assert.equal(sent[0].headers["content-type"], "application/json");
  });

  test("mediaTypeOf reads the first bytes", () => {
    const of = (...bytes) => mediaTypeOf(new Uint8Array([...bytes, ...new Array(16).fill(0)]));
    assert.equal(mediaTypeOf(PNG), "image/png");
    assert.equal(of(0xff, 0xd8, 0xff), "image/jpeg");
    assert.equal(of(0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50), "image/webp");
    assert.equal(of(0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x41, 0x56, 0x45), "audio/wav");
    assert.equal(of(0x66, 0x4c, 0x61, 0x43), "audio/flac");
    assert.equal(of(0x49, 0x44, 0x33), "audio/mpeg");
    assert.equal(of(0, 0, 0, 0, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50), undefined);  // (WEBP without RIFF)
    assert.equal(of(1, 2, 3), undefined);
    const ftyp = (brand) => of(0, 0, 0, 0x1c, 0x66, 0x74, 0x79, 0x70, ...[...brand].map((c) => c.charCodeAt(0)));
    assert.equal(ftyp("avif"), "image/avif");  // (AVIF and HEIF: the major brand of the "ftyp" box)
    assert.equal(ftyp("heic"), "image/heic");
    assert.equal(ftyp("mif1"), "image/heif");
    assert.equal(ftyp("isom"), undefined);  // (an MP4 video)
    assert.equal(ftyp("crx "), undefined);  // (another brand)
  });
});
