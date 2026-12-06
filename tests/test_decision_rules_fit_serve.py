"""Decision rules from end to end on CPU: basal-fit-decisions collects from basal-serve's app over HTTP (the cases' hash
engine and calibration), writes its rules file, and the same server loads it (the inference signature it read from GET
/v1/models is the server's own) and applies its rules to the questions that select them; a server with another
calibration refuses the file."""
import json
import socket
import threading
import time

import pytest
from decision_rules_cases import NOUL, NOUL_CRIT, SCORE, SCORE_KEYS, STATE, STATE_EN, post_all, server

from basal import decision_rules as dr
from basal import fit_decisions
from basal.server import check_rules_signature, http_app, load_decision_rules, models_entry
from tests.test_server import Tok

pytest.importorskip("uvicorn")


class Uvicorn:
    """The app on a free local port, in a thread of its own (as basal-serve serves it)."""

    def __init__(self, app):
        import uvicorn
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(500):
            if self.server.started:
                return self
            time.sleep(0.01)
        raise RuntimeError("the server did not start")

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(10)


def labelled(n=80):
    """n labelled requests over different Polish states, a noul and a score question each (one answer space each)."""
    return [{"id": f"r{i}", "group": f"g{i}", "state": f"Zgłoszenie {i}: paczka nr {1000 + 7 * i} dotarła uszkodzona.",
             "questions": {"refund": dict(NOUL, answer_space="refund", gold="yes" if i % 3 else "no"),
                           "urgency": dict(SCORE, answer_space="urgency", gold=i % 3)}} for i in range(n)]


def test_fitted_on_a_server_the_rules_load_on_it_and_apply(tmp_path):
    srv = server(2)
    srv.deterministic = True
    data, rules_path, report = tmp_path / "labelled.jsonl", tmp_path / "RULES.json", tmp_path / "REPORT.json"
    data.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labelled()), encoding="utf-8")
    with Uvicorn(http_app(srv, "fast")) as up:
        fit_decisions.main(["fit", str(data), "--url", up.url, "--out", str(rules_path), "--report", str(report),
                            "--draws", "200"])
    rules = load_decision_rules(rules_path)
    assert set(rules.rules) == {"refund", "urgency"}
    assert rules.signature == dr.inference_signature(models_entry(srv, "fast"))
    check_rules_signature(rules, rules_path, models_entry(srv, "fast"))  # (what --decision-rules checks at start-up)

    srv.decision_rules = rules
    body = {"state": "Zgłoszenie 999: paczka nr 4242 dotarła uszkodzona.",
            "questions": {"refund": dict(NOUL, decision_rule="refund"), "urgency": dict(SCORE, decision_rule="urgency"),
                          "plain": NOUL}}
    a = json.loads(post_all(srv, [body])[0])["answers"]
    for q in ("refund", "urgency"):
        d = a[q]["decision"]
        assert (d["rule_id"], d["rules_id"], d["rules_sha256"]) == (q, rules.id, rules.sha256)
        assert d["method"] == rules.rules[q].method and d["probability"] == a[q]["probabilities"][d["key"]]
    assert "decision" not in a["plain"]

    other = server(2)
    other.cal_sha256 = "f" * 64  # (another calibration file)
    with pytest.raises(SystemExit, match="calibration_sha256"):
        check_rules_signature(rules, rules_path, models_entry(other, "fast"))


# -- the fitter's schema hash and request conditions are the server's ------------------------------------------------
HEAD, MIDDLE = "Ticket 4411. The customer writes about order 1240. " * 30, " Klientka pisze, że paczka dotarła zgnieciona. "
LONG = HEAD + MIDDLE * 3 + HEAD  # (Polish only in the middle, which a truncation to the context drops)
CASES = {  # name: (state, request fields, questions), each question its own answer space
    "pl": (STATE, {}, {"n": NOUL, "s": SCORE}),
    "en": (STATE_EN, {}, {"n": NOUL_CRIT, "s": SCORE_KEYS}),
    "facts": ("Invoice issued 2026-03-03, payment due 2026-03-17, amount 1000 PLN net.", {"facts": "auto"},
              {"n": NOUL_CRIT, "s": SCORE}),
    "lang": (STATE, {"lang": "en"}, {"n": NOUL, "s": SCORE}),
    "truncated": (LONG, {}, {"n": NOUL_CRIT, "s": SCORE}),
    "json": ({"ticket": "Paczka dotarła uszkodzona", "order": 1240}, {}, {"n": NOUL, "s": SCORE_KEYS}),
}


def labelled_cases(tmp_path):
    lines = [{"id": name, "state": state, **fields,
              "questions": {q: dict(v, answer_space=f"{name}-{q}", gold="yes" if v["type"] == "noul" else 1)
                            for q, v in qs.items()}} for name, (state, fields, qs) in CASES.items()]
    path = tmp_path / "labelled.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    return path


class DecodingTok(Tok):
    """The character-level stub tokenizer, with decode (a truncated state is decoded back to text)."""

    def decode(self, ids):
        return "".join(map(chr, ids))


def truncating_server():
    """The cases' server with a context that the long state does not fit (--context-overflow truncate)."""
    srv = server(2)
    srv.tok, srv.context, srv.overflow = DecodingTok(), (2000, "test context"), "truncate"
    return srv


def selecting(body, rule=None):
    """A request body of the fitter with every question selecting a rule (its answer space, or `rule`)."""
    qs = {q: dict(v, decision_rule=rule or f"{body['id_']}-{q}") for q, v in body["questions"].items()}
    return dict({k: v for k, v in body.items() if k != "id_"}, questions=qs)


def test_the_fitters_schema_hash_and_request_conditions_are_the_servers(tmp_path, monkeypatch):
    """For the same labelled requests (Polish and English states, facts, an explicit lang, a state truncated to the
    context, a JSON state), the schema hash and request conditions basal-fit-decisions records for each question are
    the ones basal-serve resolves its rule with: the server reads the questions over the whole state, before any
    truncation, as the fitter does."""
    bodies, decisions = fit_decisions.read_labelled(labelled_cases(tmp_path), "train")
    srv = truncating_server()
    resolve, seen = dr.resolve, {}

    def recording(rules, rule_id, item, request):
        seen[(len(answers), item["name"])] = (dr.schema_hash(item), request, item["lang"])
        return resolve(rules, rule_id, item, request)
    monkeypatch.setattr(dr, "resolve", recording)
    answers = []
    for body in bodies:
        answers.append(json.loads(post_all(srv, [selecting(dict(body, id_=None), dr.BUILTIN_ARGMAX)])[0]))
    names = list(CASES)
    truncated = [names[i] for i, a in enumerate(answers) if a["usage"].get("truncated")]
    assert truncated == ["truncated"]
    errors = []
    rows = fit_decisions.answer_rows(decisions, bodies, answers, models_entry(srv, "fast")["early_exit_default"],
                                     errors)
    assert not errors and len(rows) == len(seen) == 2 * len(CASES)
    for d, r in zip(decisions, rows):
        h, cond, _ = seen[(d["req"], d["question"])]
        assert (r["schema_hash"], r["request"]) == (h, cond), (names[d["req"]], d["question"])
    langs = {(names[i], q): lang for (i, q), (_, _, lang) in seen.items()}
    assert langs[("facts", "n")] == "en" and langs[("lang", "n")] == "en"  # (English state before facts; request lang)
    assert langs[("truncated", "s")] == "pl"  # (the whole state's, which the truncated one would not give)
    assert seen[(names.index("facts"), "n")][1] == {"facts": "auto", "early_exit": None, "media": False}


def test_rules_built_from_the_fitters_rows_apply_on_the_server(tmp_path):
    """A rules file built from those rows (their schema hashes and request conditions) is served without a refusal:
    every question of every case gets its rule's decision."""
    path = labelled_cases(tmp_path)
    bodies, decisions = fit_decisions.read_labelled(path, "train")
    srv = truncating_server()
    answers = [json.loads(c) for c in post_all(srv, bodies)]
    errors = []
    rows = fit_decisions.answer_rows(decisions, bodies, answers, models_entry(srv, "fast")["early_exit_default"],
                                     errors)
    assert not errors
    rules = {r["answer_space"]: {"answer_space": r["answer_space"], "type": r["type"], "schema_hash": r["schema_hash"],
                                 "method": "threshold" if r["type"] == "noul" else "round",
                                 "parameters": {"threshold": 0.4} if r["type"] == "noul" else {},
                                 "request": r["request"], "fit": {}} for r in rows}
    data = {"format": dr.FORMAT, "id": "from-rows", "experimental": True, "created": "2026-11-14T00:00:00Z",
            "basal_version": "test", "metric": "accuracy", "provenance": {},
            "inference_signature": dr.inference_signature(models_entry(srv, "fast")), "rules": rules}
    rules_path = tmp_path / "RULES.json"
    rules_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    srv.decision_rules = load_decision_rules(rules_path)
    check_rules_signature(srv.decision_rules, rules_path, models_entry(srv, "fast"))
    names = list(CASES)
    for i, body in enumerate(bodies):
        a = json.loads(post_all(srv, [selecting(dict(body, id_=names[i]))])[0])["answers"]  # (200, or it raises)
        for q in body["questions"]:
            assert a[q]["decision"]["rule_id"] == f"{names[i]}-{q}"
            assert a[q]["decision"]["method"] in ("threshold", "round")
