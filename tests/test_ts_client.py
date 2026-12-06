"""Findings in the TypeScript client, reproduced from the Python suite (tests/ts_client.py: compiled with tsc, run with
node; skipped without them). clients/typescript's `npm test` holds the same cases among its own."""
import pytest

from ts_client import run, typecheck

RECORDING = """
const seen = [];
const fetch = async (url, init) => {
  seen.push({ url: String(url), method: init.method, redirect: init.redirect,
              headers: Object.fromEntries(new Headers(init.headers)), body: init.body ? JSON.parse(init.body) : null });
  if (init.body === undefined) return new Response(JSON.stringify({ status: "ok", running: 0, queued: 0 }));
  const names = Object.keys(JSON.parse(init.body).questions);
  return new Response(JSON.stringify({ model: "m", usage: {}, answers: Object.fromEntries(names.map((n) => [n, REPLY])) }));
};
const b = new C.Basal({ url: "http://basal", fetch, retries: 0 });
"""


def recording(reply="null"):
    return RECORDING.replace("REPLY", reply)


def test_mk_m31_a_redirect_is_never_followed():
    """MK-M31: Node's fetch followed a 307 with the state and the key; every call now asks fetch not to follow."""
    assert run(recording() + 'await b.health(); await b.yesNo("s", "?"); out(seen.map((s) => s.redirect));') == \
        ["manual", "manual"]


def test_mk_l44_a_url_that_is_not_http_is_refused_when_the_client_is_made():
    """MK-L44: new Basal({url: "not a url"}) failed every call as a retried network error, which failOpen answered."""
    got = run('try { new C.Basal({ url: "not a url" }); out("made"); } catch (e) { out(e.constructor.name); }')
    assert got == "TypeError"


def test_mk_l45_a_noul_that_is_no_probability_is_a_server_error():
    """MK-L45 (the TypeScript half): an answer of another server with only "noul": Number(null) is 0, so a noul of
    null read as a certain "no"."""
    got = run(recording('{"type": "noul", "noul": null}')
              + 'try { out(await b.yesNo("s", "?")); } catch (e) { out([e instanceof C.BasalError, e.kind]); }')
    assert got == [True, "server"]


def test_mk_l50_a_get_sends_no_content_type():
    """MK-L50 (the TypeScript half): every GET sent content-type: application/json, a CORS preflight per call."""
    got = run(recording() + 'await b.health(); await b.yesNo("s", "?"); out(seen.map((s) => s.headers["content-type"] ?? null));')
    assert got == [None, "application/json"]


def test_mk_l64_the_state_cache_and_the_bodies_still_arriving_are_typed():
    """MK-L64: Capabilities had no state_cache, which the server sends (and Health no reading, from MK-H2)."""
    ok, why = typecheck('import type { Capabilities, Health } from "SRC/types.js";\n'
                        'declare const c: Capabilities; declare const h: Health;\n'
                        'const budget: number | undefined = c.state_cache?.budget_bytes;\n'
                        'const reading: number | undefined = h.reading;\nvoid [budget, reading];\n')
    assert ok, why


def test_r1_cl_02_model_info_declares_the_3_0_5_fields():
    """CL-02 (reopened): ModelInfo did not declare model_weights or a looped model's varloop settings, which GET
    /v1/models sends from 3.0.5 (an index signature typed them unknown)."""
    ok, why = typecheck('import type { ModelInfo } from "SRC/types.js";\ndeclare const m: ModelInfo;\n'
                        'const w: string | null | undefined = m.model_weights;\n'
                        'const c: string | null | undefined = m.model_content;\n'
                        'const p: number | null | undefined = m.varloop_passes;\n'
                        'const t: number | null | undefined = m.varloop_exit_tau;\n'
                        'const o: number | null | undefined = m.varloop_contrast_omega;\n'
                        'const v: Record<string, string | number | boolean> | null | undefined = m.varloop_options;\n'
                        'void [w, c, p, t, o, v];\n')
    assert ok, why


def test_sf_h_17_3_a_multi_tool_answer_is_typed_as_the_set_it_is():
    """SF-H-17.3: ToolAnswer said every tool answer has a tool and a confidence; a multi one has tools and
    set_confidence instead. And objective "threshold", the default, was not accepted on multi or tool questions."""
    ok, why = typecheck(
        'import type { AnswerFor, MultiToolAnswer, SingleToolAnswer, ToolAnswer, MultiQuestion, ToolQuestion } from '
        '"SRC/types.js";\n'
        'type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;\n'
        'const ok = <T extends true>(_?: T) => undefined;\n'
        'ok<Equal<AnswerFor<{ type: "tool"; tools: []; multi: true }>, MultiToolAnswer>>();\n'
        'ok<Equal<AnswerFor<{ type: "tool"; tools: [] }>, SingleToolAnswer>>();\n'
        'const f = (a: ToolAnswer): string | null | string[] => (a.multi === true ? a.tools : a.tool);\n'
        'const m: MultiQuestion = { type: "multi", instructions: "?", criteria: { a: "A" }, objective: "threshold" };\n'
        'const t: ToolQuestion = { type: "tool", tools: [], multi: true, objective: "threshold" };\n'
        'void [f, m, t];\n')
    assert ok, why


@pytest.mark.parametrize("call,kind", [('b.choice("s", "?", ["a", "b"], X)', "choice"), ('b.yesNo("s", "?", {}, X)', "noul"),
                                       ('b.score("s", "?", ["low", "high"], X)', "score")])
def test_sf_h_17_3_choice_yes_no_and_score_put_the_questions_own_fields_on_it(call, kind):
    """SF-H-17.3: evidence, ask_if and depends_on given to choice(), yesNo() or score() went to the request body, where
    basal-serve does not read them (evidence: true returned no spans)."""
    got = run(recording() + "await " + call.replace("X", '{ evidence: true, depends_on: ["x"], lang: "en" }')
              + "; out(seen[0].body);")
    q = got["questions"]["q"]
    assert q["type"] == kind and q["evidence"] is True and q["depends_on"] == ["x"]
    assert "evidence" not in got and "depends_on" not in got and got["lang"] == "en"


def test_sf_m_06_9_an_avif_or_heic_blob_is_known_by_its_bytes():
    """SF-M-06.9 (the TypeScript half): a Blob without a type holding an AVIF or a HEIC photo was refused."""
    got = run('const f = (b) => C.mediaTypeOf(new Uint8Array([0, 0, 0, 0x1c, ...[..."ftyp" + b].map((c) => '
              'c.charCodeAt(0)), 0, 0, 0, 0]));\nout(["avif", "heic", "mif1", "isom"].map(f));')
    assert got == ["image/avif", "image/heic", "image/heif", None]


def test_sf_m_06_9_a_retry_after_that_is_no_date_is_ignored():
    """SF-M-06.9: Date.parse read "foo 2099" as a date 73 years ahead, which ended the retries; basal_sdk reads it as
    no Retry-After."""
    got = run('const later = new Date(Date.now() + 30000).toUTCString();\n'
              'out([E.retryAfterOf("foo 2099") ?? null, E.retryAfterOf("x 1") ?? null, E.retryAfterOf(later) > 25]);')
    assert got == [None, None, True]


def test_sf_l_05_a_structured_state_is_read_as_its_json_text():
    """SF-L-05 (the TypeScript half): langOf, preset(), guard() and route() threw on a state that is an object; the
    Python client reads it as its JSON text."""
    got = run(recording() + 'const s = { ticket: "nie dziala logowanie do konta, prosze o pomoc" };\n'
              'await b.preset(s, "triage"); out([C.langOf(s), seen[0].body.lang]);')
    assert got == ["pl", "pl"]
