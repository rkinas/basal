"""Decision rules in basal-serve (experimental): a noul or score question that gives "decision_rule" gets a "decision"
after its answer's other fields, and every request without one is answered byte for byte as before.

The identity cases compare the bytes of every answer, as the app sends them, with tests/data/decision_rules_identity.json:
the answers of the same requests from basal-serve before decision rules existed (decision_rules_cases.py), with the
feature absent, with a rules file loaded and no question selecting a rule, and in requests where some questions
select one (each answer that selects one is the same bytes plus its "decision"), sent one by one and all at once."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from decision_rules_cases import (ACT, CHOICE, MULTI, NOUL, NOUL_CRIT, ORDERS, REQUESTS, SCORE, SCORE_KEYS, STATE,
                                  STATE_EN, answers_bytes, post_all, server)

from basal import __version__, decision_rules as dr
from basal import server as server_module
from basal.server import (NO_RULE_CERTIFICATE, check_rules_signature, http_app, load_decision_rules, models_entry,
                          parser, to_items)
from basal.think import ThinkServer

REF = json.loads((__import__("pathlib").Path(__file__).parent / "data/decision_rules_identity.json")
                 .read_text(encoding="utf-8"))
BUILTIN = dr.BUILTIN_ARGMAX


def dumps(x):
    """JSON as the app sends it (starlette's JSONResponse)."""
    return json.dumps(x, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":"))


def answers_of(raw):
    """{name: the bytes of its answer} of a response's answers bytes (checked to re-serialize to the same bytes)."""
    answers = json.loads(raw)
    assert dumps(answers).encode() == raw
    return {k: dumps(a) for k, a in answers.items()}


def item(state, name, q):
    """The to_items item of a question as a request over state reads it (its language from the state)."""
    return next(i for i in to_items(state, {name: q}) if i["name"] == name)


# the fitted rules of the tests: noul thresholds and score decoders on the cases' questions, in their states' languages
# (refund-early-exit: fitted with early_exit "off")
FITTED = {"refund": (STATE, NOUL, "threshold", {"threshold": 0.25}),
          "refund-en": (STATE_EN, NOUL_CRIT, "threshold", {"threshold": 0.3}),
          "urgency": (STATE, SCORE, "round", {}),
          "severity": (STATE_EN, SCORE_KEYS, "argmax", {}),
          "refund-early-exit": (STATE, NOUL, "threshold", {"threshold": 0.25}, None, "off")}
PLAIN_REQUEST = {"early_exit": None, "media": False, "reading": None}  # (request_conditions of the cases' requests)


def rules_data(signature=None, fitted=FITTED, rules_id="rules-test"):
    return {"format": dr.FORMAT, "id": rules_id, "experimental": True, "created": "2026-11-14T00:00:00Z",
            "basal_version": __version__, "metric": "accuracy",
            "inference_signature": signature or dict.fromkeys(dr.SIGNATURE_FIELDS),
            "rules": {rid: rule(rid, *spec) for rid, spec in fitted.items()}, "provenance": {}}


def rule(rid, state, q, method, parameters, reading=None, early_exit=None):
    """A rules file's entry for question q over state, fitted on requests with that reading and early-exit mode."""
    return {"answer_space": rid, "type": q["type"], "schema_hash": dr.schema_hash(item(state, "q", q)),
            "method": method, "parameters": parameters,
            "request": dict(PLAIN_REQUEST, reading=reading, early_exit=early_exit), "fit": {}}


@pytest.fixture
def rules(tmp_path):
    path = tmp_path / "RULES.json"
    path.write_text(json.dumps(rules_data()), encoding="utf-8")
    return dr.load(path)


def selected(name, sel):
    """REQUESTS[name] with decision_rule added to the questions in sel {question: rule id}."""
    body = json.loads(json.dumps(REQUESTS[name]))
    for q, rid in sel.items():
        body["questions"][q]["decision_rule"] = rid
    return body


# the selections of the mixed requests: builtin and fitted rules, beside questions that select none (choice, multi,
# act, gated and limited questions); none of them changes an ask_if gate or (with max_error) its certificate
MIXED = {"plain": {"noul": "refund", "score": "urgency", "noul_crit": BUILTIN, "score_keys": BUILTIN},
         "gated": {"noul": BUILTIN, "score": BUILTIN},
         "limits": {"noul": BUILTIN, "score": "severity"},
         "per_question": {"noul": BUILTIN, "score": "severity"}}


def expected_decision(rules, name, q, rid, answer):
    """The decision the rule gives on the reference answer's probabilities (decision_rules.apply)."""
    it = item(REQUESTS[name]["state"], q, REQUESTS[name]["questions"][q])
    return dr.apply(dr.resolve(rules, rid, it, PLAIN_REQUEST), it, json.loads(answer)["probabilities"])


@pytest.mark.parametrize("orders", ORDERS)
def test_answers_byte_identical_without_the_feature(orders):
    """No --decision-rules and no selector: every answer's bytes as before decision rules existed, each request alone and
    all of them at once."""
    names = list(REQUESTS)
    alone = [post_all(server(orders), [REQUESTS[n]])[0] for n in names]
    together = post_all(server(orders), [REQUESTS[n] for n in names])
    for n, a, t in zip(names, alone, together):
        assert answers_bytes(a).decode() == REF[f"{orders}/{n}"]
        assert answers_bytes(t).decode() == REF[f"{orders}/{n}"]


@pytest.mark.parametrize("orders", ORDERS)
def test_answers_byte_identical_with_rules_loaded_and_no_selector(orders, rules):
    """--decision-rules loaded, no question selecting a rule: the same bytes."""
    srv = server(orders)
    srv.decision_rules = rules
    for n, content in zip(REQUESTS, post_all(srv, list(REQUESTS.values()))):
        assert answers_bytes(content).decode() == REF[f"{orders}/{n}"]


@pytest.mark.parametrize("orders", ORDERS)
def test_mixed_requests_keep_every_answer_and_add_the_decision(orders, rules):
    """Requests where some questions select a rule (builtin and fitted), sent with the plain requests at once: a question
    that selects none answers the same bytes; one that selects a rule the same bytes followed by its "decision", the
    rule's on the served probabilities."""
    srv = server(orders)
    srv.decision_rules = rules
    bodies = [selected(n, sel) for n, sel in MIXED.items()] + list(REQUESTS.values())
    contents = post_all(srv, bodies)
    for (n, sel), content in zip(MIXED.items(), contents):
        got, ref = answers_of(answers_bytes(content)), answers_of(REF[f"{orders}/{n}"].encode())
        assert list(got) == list(ref)
        for q, a in got.items():
            if q not in sel:
                assert a == ref[q], (n, q)
                continue
            d = expected_decision(rules, n, q, sel[q], ref[q])
            assert a == ref[q][:-1] + ',"decision":' + dumps(d) + "}", (n, q)
    for n, content in zip(REQUESTS, contents[len(MIXED):]):
        assert answers_bytes(content).decode() == REF[f"{orders}/{n}"]


def test_decision_block_contents(rules):
    """The decision block: the rule's key, its index, method, ids, probability and certification; builtin:argmax-v1
    decides as answer_id (noul P(true) >= P(false), the first top level), a fitted threshold and round otherwise."""
    srv = server(2)
    srv.decision_rules = rules
    body = selected("plain", {"noul": "refund", "score": "urgency", "noul_crit": BUILTIN, "score_keys": BUILTIN})
    a = json.loads(post_all(srv, [body])[0])["answers"]
    assert a["noul"]["decision"] == {"key": "true", "index": 0, "method": "threshold", "rule_id": "refund",
                                     "rules_id": "rules-test", "rules_sha256": rules.sha256,
                                     "probability": a["noul"]["probabilities"]["true"], "certification": "none",
                                     "experimental": True}
    assert a["noul"]["probabilities"]["true"] < 0.5  # (argmax: false; the fitted threshold: true)
    score = a["score"]["probabilities"]
    assert a["score"]["decision"]["key"] == "1" and max(score, key=score.get) == "2"  # round(mu 1.04) vs argmax
    assert a["score"]["decision"]["method"] == "round" and a["score"]["decision"]["certification"] == "none"
    for q in ("noul_crit", "score_keys"):
        d, p = a[q]["decision"], a[q]["probabilities"]
        assert d["key"] == max(p, key=p.get) and d["index"] == list(p).index(d["key"]) and d["probability"] == p[d["key"]]
        assert (d["rule_id"], d["rules_id"], d["rules_sha256"], d["method"], d["certification"]) == \
            (BUILTIN, None, None, "argmax", "map")
        assert list(a[q])[-1] == "decision"


def test_builtin_needs_no_file():
    srv = server(2)
    a = json.loads(post_all(srv, [selected("plain", {"noul": BUILTIN, "score": BUILTIN})])[0])["answers"]
    assert a["noul"]["decision"]["key"] == "false" and a["score"]["decision"]["key"] == "2"


@pytest.mark.parametrize("orders", (1, 2))
def test_max_error_abstains_on_a_decision_without_certificate(orders, rules):
    """max_error: a fitted threshold (certification "none") abstains with its reason; the builtin and score argmax
    ("map") keep today's abstain and fields."""
    srv = server(orders)
    srv.decision_rules = rules
    got = answers_of(answers_bytes(post_all(srv, [selected("limits", {"noul": "refund-en", "score": "severity"})])[0]))
    ref = answers_of(REF[f"{orders}/limits"].encode())
    noul, ref_noul = json.loads(got["noul"]), json.loads(ref["noul"])
    assert ref_noul["abstain"] is False and noul["abstain"] is True and noul["max_error"] == NO_RULE_CERTIFICATE
    assert {k: v for k, v in noul.items() if k not in ("abstain", "max_error", "decision")} == \
        {k: v for k, v in ref_noul.items() if k != "abstain"}
    assert noul["decision"]["certification"] == "none"
    d = expected_decision(rules, "limits", "score", "severity", ref["score"])
    assert d["certification"] == "map" and got["score"] == ref["score"][:-1] + ',"decision":' + dumps(d) + "}"


def test_the_trace_names_the_decision_rule_when_it_abstains_above_the_threshold(rules):
    """A ruled answer whose confidence reaches the certified threshold abstains (its rule has no certificate): the
    trace said "confidence ... reaches the threshold ...: abstain", which contradicts itself; it names the rule."""
    srv = server(2)
    srv.decision_rules = rules
    body = dict(selected("limits", {"noul": "refund-en", "score": "severity"}), trace=True)
    out = json.loads(post_all(srv, [body])[0])
    a, t = out["answers"]["noul"], out["trace"]["noul"]
    assert a["abstain"] is True and a["confidence"] >= t["threshold"]
    assert t["action"] == "abstain" and "reaches the threshold" in t["reason"]
    assert "but the answer is decision rule 'refund-en'" in t["reason"] and "certification is 'none'" in t["reason"]
    assert "decision rule" not in out["trace"]["score"]["reason"]  # (certification "map": the threshold decides)


def test_ask_if_reads_the_decision_key(rules):
    """ask_if reads decision.key when the answer has one: the fitted threshold says yes where the argmax says no."""
    gated = {"after_yes": {"type": "noul", "instructions": "Is it urgent?", "ask_if": {"noul": ["yes"]}},
             "after_no": {"type": "noul", "instructions": "Is it urgent?", "ask_if": {"noul": ["no"]}},
             "after_top": {"type": "noul", "instructions": "Escalate?", "ask_if": {"score": ["2"]}}}
    plain = {"state": STATE, "questions": {"noul": NOUL, "score": SCORE, **gated}}
    ruled = {"state": STATE, "questions": {"noul": dict(NOUL, decision_rule="refund"),
                                           "score": dict(SCORE, decision_rule="urgency"), **gated}}
    srv = server(2)
    srv.decision_rules = rules
    before, after = (json.loads(c) for c in post_all(srv, [plain, ruled]))
    assert before["answers"]["after_yes"] is None and before["answers"]["after_no"] is not None
    assert before["answers"]["after_top"] is not None
    assert after["answers"]["after_yes"] is not None and after["answers"]["after_no"] is None
    assert after["answers"]["after_top"] is None  # (round: level 1; the argmax: level 2)
    assert after["usage"]["skipped"] == ["after_no", "after_top"]


# -- refusals ---------------------------------------------------------------------------------------------------------

def post(srv, body, path="/v1/systemone", error_format="basal"):
    async def run():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            transport = httpx.ASGITransport(app=http_app(srv, "fast", error_format=error_format))
            async with httpx.AsyncClient(transport=transport, base_url="http://basal") as c:
                return await c.post(path, json=body)
        finally:
            worker.cancel()
    return asyncio.run(run())


class Counting:
    """The hash engine, counting its calls: a refusal runs none."""
    policies = {}

    def __init__(self):
        from decision_rules_cases import HashEngine
        self.engine, self.calls = HashEngine(), 0

    def run_shared(self, groups, policy=None):
        self.calls += 1
        return self.engine.run_shared(groups, policy)


def one(q, state=STATE, **fields):
    return {"state": state, "questions": {"q": q}, **fields}


REFUSED = [  # (request, its decision_rules_code)
    (one(dict(NOUL, decision_rule="refund")), "no_rules"),
    (one(dict(NOUL, decision_rule="nope")), "unknown_rule"),
    (one(dict(NOUL, decision_rule="refund-en")), "schema_mismatch"),          # another question
    (one(dict(NOUL_CRIT, decision_rule="refund-en")), "schema_mismatch"),     # the same, in another language
    (one(dict(NOUL, instructions="Czy klient prosi o zwrot?", decision_rule="refund")), "schema_mismatch"),
    (one(dict(SCORE, decision_rule="refund")), "schema_mismatch"),
    (one(dict(CHOICE, decision_rule=BUILTIN)), "unsupported_type"),
    (one(dict(MULTI, decision_rule=BUILTIN)), "unsupported_type"),
    (one(dict(ACT, decision_rule=BUILTIN)), "unsupported_type"),
    (one({"type": "tool", "tools": [{"name": "refund", "description": "Refund the order"}], "decision_rule": BUILTIN}),
     "unsupported_type"),
    (one({"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["a", "b"], "decision_rule": BUILTIN}),
     "unsupported_type"),
    (one({"type": "classify", "labels": ["refund", "other"], "decision_rule": BUILTIN}), "unsupported_type"),
    (one(dict(NOUL, decision_rule="refund-early-exit")), "request_mismatch"),       # fitted with early_exit "off"
    (one(dict(NOUL, decision_rule="")), "invalid_selector"),
    (one(dict(NOUL, decision_rule=["refund"])), "invalid_selector"),
]  # (unsupported_media: on a server that takes media, test_a_media_request_refuses_only_the_questions_that_select_a_rule)


@pytest.mark.parametrize("body, code", REFUSED)
def test_every_refusal_is_a_422_with_its_code_before_the_engine(body, code, rules, request):
    srv = server(2)
    srv.backend = Counting()
    if code != "no_rules":
        srv.decision_rules = rules
    r = post(srv, body)
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "INVALID_REQUEST" and r.json()["decision_rules_code"] == code
    assert srv.backend.calls == 0
    r = post(srv, body, error_format="openai")
    assert r.status_code == 422 and r.json()["error"]["decision_rules_code"] == code


def test_a_rule_fitted_with_prefix_reading_applies_to_prefix_requests(tmp_path):
    dual_fitted = {
        "refund-two-way": (STATE, NOUL, "threshold", {"threshold": 0.25}, "two-way"),
        "refund-prefix": (STATE, NOUL, "threshold", {"threshold": 0.25}, "prefix"),
    }
    dual_sig = dict(dict.fromkeys(dr.SIGNATURE_FIELDS), dual_reading="auto")
    auto_path = tmp_path / "RULES_AUTO.json"
    auto_path.write_text(json.dumps(rules_data(dual_sig, fitted=dual_fitted)), encoding="utf-8")
    auto_rules = dr.load(auto_path)
    srv = server(2)
    srv.dual, srv.dual_reading, srv.prefix_layout = True, "auto", "canonical"
    srv.decision_rules = auto_rules
    # 1-question request runs two-way: refund-prefix is refused with request_mismatch, refund-two-way succeeds
    r_bad = post(srv, one(dict(NOUL, decision_rule="refund-prefix")))
    assert r_bad.status_code == 422 and r_bad.json()["decision_rules_code"] == "request_mismatch"
    a_tw = json.loads(post_all(srv, [one(dict(NOUL, decision_rule="refund-two-way"))])[0])["answers"]["q"]
    assert a_tw["decision"]["rule_id"] == "refund-two-way"

    # --dual-reading prefix: 1-question non-empty-state request runs prefix and applies refund-prefix
    prefix_sig = dict(dict.fromkeys(dr.SIGNATURE_FIELDS), dual_reading="prefix")
    pref_path = tmp_path / "RULES_PREFIX.json"
    pref_path.write_text(json.dumps(rules_data(prefix_sig, fitted=dual_fitted)), encoding="utf-8")
    srv.dual_reading = "prefix"
    srv.decision_rules = dr.load(pref_path)
    a = json.loads(post_all(srv, [one(dict(NOUL, decision_rule="refund-prefix"))])[0])["answers"]["q"]
    assert a["decision"]["rule_id"] == "refund-prefix"


def test_the_no_rules_server_names_the_builtin(rules):
    r = post(server(2), one(dict(NOUL, decision_rule="refund")))
    assert BUILTIN in r.json()["error"]


def test_per_question_errors_carry_the_code_and_the_rest_is_answered(rules):
    """"errors": "per_question": a question whose rule is refused (read before the engine, or at admission) answers its
    error with the code; the others are answered as without it."""
    srv = server(2)
    srv.decision_rules = rules
    body = {"state": STATE, "errors": "per_question", "questions": {
        "noul": dict(NOUL, decision_rule="refund"), "wrong": dict(NOUL_CRIT, decision_rule="refund-en"),
        "choice": dict(CHOICE, decision_rule=BUILTIN), "score": SCORE}}
    out = post(srv, body).json()
    a = out["answers"]
    assert a["wrong"]["code"] == "INVALID_REQUEST" and a["wrong"]["decision_rules_code"] == "schema_mismatch"
    assert a["choice"]["decision_rules_code"] == "unsupported_type"
    assert a["noul"]["decision"]["rule_id"] == "refund" and "decision" not in a["score"]
    assert out["usage"]["errors"] == ["wrong", "choice"]
    alone = json.loads(post_all(server(2), [{"state": STATE, "questions": {"noul": NOUL, "score": SCORE}}])[0])
    assert a["score"] == alone["answers"]["score"]


def test_decisions_endpoint_refuses_a_selector():
    q = {"type": "predicate", "instructions": "Is a refund asked for?", "decision_rule": BUILTIN}
    r = post(server(2), {"input": STATE, "questions": [q]}, path="/v1/decisions")
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "unsupported_endpoint" and err["param"] == "questions[0].decision_rule"


class ThinkApp(ThinkServer):
    """A think server (--think auto) over the cases' app state, without its sidecar."""

    def __init__(self, orders=2):
        srv = server(orders)
        self.__dict__.update(srv.__dict__)
        self.think, self.think_cal, self.think_log, self.log = "auto", {}, None, None


def test_think_refuses_a_selector_unless_the_request_turns_it_off():
    srv = ThinkApp()
    r = post(srv, one(dict(NOUL, decision_rule=BUILTIN)))
    assert r.status_code == 422 and r.json()["decision_rules_code"] == "unsupported_think"
    r = post(srv, one(dict(NOUL, decision_rule=BUILTIN), think="force"))
    assert r.status_code == 422
    a = post(srv, one(dict(NOUL, decision_rule=BUILTIN), think="off")).json()["answers"]["q"]
    assert a["decision"]["rule_id"] == BUILTIN and a["meta"] == {"think": {"used": False, "tokens": 0}}


# -- GET /v1/models and start-up ---------------------------------------------------------------------------------------

def models(srv):
    async def run():
        transport = httpx.ASGITransport(app=http_app(srv, "fast"))
        async with httpx.AsyncClient(transport=transport, base_url="http://basal") as c:
            return (await c.get("/v1/models")).json()["models"][0]
    return asyncio.run(run())


def test_models_entry_has_every_signature_field_and_the_rules_block(rules):
    """Every inference-signature field is in the entry (null when it does not apply), with or without rules; the
    rules block is null without a file, the file's description with one."""
    srv = server(2)
    entry = models(srv)
    assert set(dr.SIGNATURE_FIELDS) - set(entry) <= {"adapter", "layout", "option_isolation", "vllm_preset", "media"}
    assert entry["engine_version"] == __version__ and entry["decision_rules"] is None
    assert (entry["model_content"], entry["quant"], entry["calibration_sha256"], entry["early_exit_default"],
            entry["reread"], entry["deterministic"]) == (None,) * 5 + (False,)
    srv.decision_rules = rules
    with_rules = models(srv)
    assert with_rules["decision_rules"] == rules.describe()
    assert with_rules["decision_rules"]["experimental"] is True
    assert {k: v for k, v in with_rules.items() if k != "decision_rules"} == \
        {k: v for k, v in entry.items() if k != "decision_rules"}
    srv.reread, srv.reread_combine, srv.reread_max, srv.reread_image = 0.8, "mean", 2048, None
    assert models(srv)["reread"] == {"threshold": 0.8, "combine": "mean", "max_tokens": 2048, "image": None}


def test_start_up_checks_the_signature_against_the_servers_own_entry(tmp_path):
    """A file fitted on this serving's entry loads; one fitted on another (a calibration, the engine version) is
    refused at start-up, naming the fields."""
    srv = server(2)
    sig = dr.inference_signature(models_entry(srv, "fast"))
    path = tmp_path / "RULES.json"
    path.write_text(json.dumps(rules_data(sig)), encoding="utf-8")
    rules = load_decision_rules(path)
    check_rules_signature(rules, path, models_entry(srv, "fast"))
    srv.cal_sha256 = "0" * 64
    with pytest.raises(SystemExit, match="signature_mismatch") as e:
        check_rules_signature(rules, path, models_entry(srv, "fast"))
    assert "calibration_sha256" in str(e.value)
    path.write_text(json.dumps(rules_data(dict(sig, engine_version="0.0"))), encoding="utf-8")
    with pytest.raises(SystemExit, match="engine_version"):
        check_rules_signature(load_decision_rules(path), path, models_entry(server(2), "fast"))


def test_an_invalid_file_stops_the_server_before_the_model(tmp_path, monkeypatch):
    bad = tmp_path / "RULES.json"
    bad.write_text("{}", encoding="utf-8")
    a = parser().parse_args(["--model", "m", "--decision-rules", str(bad)])
    assert a.decision_rules == str(bad)
    assert parser().parse_args(["--model", "m"]).decision_rules is None
    monkeypatch.setattr(server_module, "serve_options", lambda a: ("eager", None, False))
    monkeypatch.setattr(server_module, "resolve", lambda *a, **k: pytest.fail("the model was read first"))
    with pytest.raises(SystemExit, match="invalid_file"):
        server_module.Server(a)
    with pytest.raises(SystemExit, match="--decision-rules"):
        load_decision_rules(tmp_path / "missing.json")


def test_selectors_read_nothing_of_a_request_without_one(monkeypatch):
    """A request without a selector never reaches the rules code (the path of before)."""
    for f in ("resolve", "apply"):
        monkeypatch.setattr(dr, f, lambda *a, **k: pytest.fail("decision rules code ran"))
    srv = server(2)
    srv.decision_rules = SimpleNamespace(rules={}, describe=lambda: {})
    for n, content in zip(REQUESTS, post_all(srv, list(REQUESTS.values()))):
        assert answers_bytes(content).decode() == REF[f"2/{n}"]


# -- refusals among other failures, media, and the decision after every decoration ------------------------------------

def test_per_question_errors_recover_from_every_kind_of_failure_at_once():
    """"errors": "per_question" with an invalid question (admission), a refused rule (read with the questions) and a
    prompt over the context in one request: each answers its error, and the rest is answered."""
    srv = server(2)
    srv.context = (500, "the test's context")
    body = {"state": "s", "errors": "per_question", "questions": {
        "bad": {"type": "score", "instructions": "One level?", "criteria": ["only"]},
        "rule": {"type": "noul", "instructions": "Late?", "decision_rule": "missing"},
        "long": {"type": "noul", "instructions": "X" * 1000},
        "ok": {"type": "noul", "instructions": "Late?"}}}
    r = post(srv, body)
    assert r.status_code == 200, r.text
    a = r.json()["answers"]
    assert a["bad"]["code"] == a["rule"]["code"] == a["long"]["code"] == "INVALID_REQUEST"
    assert a["rule"]["decision_rules_code"] == "no_rules"
    assert "decision_rules_code" not in a["bad"] and "decision_rules_code" not in a["long"]
    assert a["ok"]["type"] == "noul" and r.json()["usage"]["errors"] == ["bad", "rule", "long"]


def test_a_media_request_refuses_only_the_questions_that_select_a_rule():
    from test_media import MediaServer, png
    image = [{"type": "image", "data": png()}]
    qs = {"ruled": {"type": "noul", "instructions": "A receipt?", "decision_rule": BUILTIN},
          "plain": {"type": "noul", "instructions": "A receipt?"}}
    out = asyncio.run(MediaServer([0.7, 0.3]).respond({"state": "", "lang": "en", "media": image,
                                                       "errors": "per_question", "questions": qs}))
    a = out["answers"]
    assert a["ruled"]["decision_rules_code"] == "unsupported_media" and a["plain"]["type"] == "noul"
    assert out["usage"]["errors"] == ["ruled"]
    srv = MediaServer([0.7, 0.3])
    with pytest.raises(server_module.DecisionRuleRefused) as e:
        asyncio.run(srv.respond({"state": "", "lang": "en", "media": image, "questions": qs}))
    assert e.value.decision_rules_code == "unsupported_media" and srv.calls == []  # (before the media or engine)


def test_the_decision_comes_after_every_decoration():
    """--review-sample's "review" and a think server's "meta" are added after the answer is built: the decision still
    comes last."""
    from basal import decision_log
    srv = server(2)
    srv.review_rate, srv.review_key = 1.0, decision_log.secret(None)
    a = json.loads(post_all(srv, [one(dict(NOUL, decision_rule=BUILTIN))])[0])["answers"]["q"]
    assert a["review"] is True and list(a)[-1] == "decision"
    think = ThinkApp()
    think.review_rate, think.review_key = 1.0, decision_log.secret(None)
    a = post(think, one(dict(NOUL, decision_rule=BUILTIN), think="off")).json()["answers"]["q"]
    assert "meta" in a and a["review"] is True and list(a)[-1] == "decision"


def test_the_identity_cases_use_no_platform_dependent_float_math(monkeypatch):
    """The reference is the same bytes on every platform only while no answer of the cases goes through torch's float32
    log, exp or softmax (server.temper), whose last digits differ between macOS arm64 and Linux x86: with them refused,
    every case is still answered as recorded."""
    def refused(*_, **__):
        raise AssertionError("platform-dependent float math in the identity cases (a temperature other than 1?)")
    for f in ("log", "exp", "softmax"):
        monkeypatch.setattr(server_module.torch, f, refused)
    for orders in ORDERS:
        for n, content in zip(REQUESTS, post_all(server(orders), list(REQUESTS.values()))):
            assert answers_bytes(content).decode() == REF[f"{orders}/{n}"]
