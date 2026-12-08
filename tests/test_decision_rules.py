"""basal/decision_rules.py: the schema hash and the inference signature, the rules file's validation, resolve's
refusals and apply's decisions (ties, adjacent floats, monotone thresholds, the MAP decision of answer_id)."""
import copy
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from basal import decision_rules as dr
from basal.decision_rules import (BUILTIN_ARGMAX, FORMAT, DecisionRulesError, apply, check_request,
                                  inference_signature, load, request_conditions, resolve, schema_hash)
from basal.server import answer_id, to_items

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = {
    "late": {"type": "noul", "instructions": "Is the payment late?"},
    "urg": {"type": "score", "instructions": "How urgent is it?", "criteria": ["low", "mid", "high"]},
    "dept": {"type": "choice", "instructions": "Which team?", "criteria": {"a": "returns", "b": "billing"}},
}


def item(name="late", state="The invoice was due on 3 May.", **changes):
    q = dict(QUESTIONS[name], **changes)
    return to_items(state, {name: q})[0]


def entry(**over):
    e = {"name": "m", "release_date": "2026-11-01", "description": "x", "mode": "eager", "early_exit": [],
         "temperature_per_prim": {"noul": 1.2, "score": 0.9}, "temperature_per_bucket": {}, "prompt_format": 2,
         "orders": 2, "revision": None, "model_files": None, "engine_version": "3.0.0", "model_content": "abc",
         "calibration_sha256": "f" * 64}
    e.update(over)
    return e


PLAIN = {"early_exit": None, "media": False, "reading": None}  # the conditions of a request without early exit,
# media or dual reading on a server without an early-exit default


def rules_file(**over):
    d = {"format": FORMAT, "id": "rules-1", "experimental": True, "created": "2026-11-14T12:00:00Z",
         "basal_version": "3.0.0", "inference_signature": inference_signature(entry()), "metric": "accuracy",
         "rules": {"late-pay": {"answer_space": "late-pay", "type": "noul", "schema_hash": schema_hash(item()),
                                "method": "threshold", "parameters": {"threshold": 0.7}, "request": dict(PLAIN),
                                "fit": {"n": 100}},
                   "urgency": {"answer_space": "urgency", "type": "score", "schema_hash": schema_hash(item("urg")),
                               "method": "round", "parameters": {},
                               "request": {"early_exit": "off", "media": False, "reading": None}, "fit": {}},
                   "kept-map": {"answer_space": "kept-map", "type": "score", "schema_hash": schema_hash(item("urg")),
                                "method": "baseline", "parameters": {}, "request": dict(PLAIN),
                                "fit": {"reason": "refused on GATE"}}},
         "provenance": {"tool": "basal-fit-decisions"}}
    d.update(over)
    return d


def write(tmp_path, data, name="RULES.json"):
    p = tmp_path / name
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return p


# -- schema_hash --------------------------------------------------------------------------------------------------
def test_schema_hash_is_the_sha256_of_the_contracts_canonical_json():
    it = item()
    payload = {"v": 1, "type": "noul", "lang": "en", "instructions": "Is the payment late?", "keys": ["true", "false"],
               "options": ["Yes", "No"], "option_keys": "show"}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert schema_hash(it) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    pl = item(instructions="Czy płatność jest spóźniona?", state="Termin minął 3 maja.")
    payload_pl = dict(payload, lang="pl", instructions="Czy płatność jest spóźniona?", options=["Tak", "Nie"])
    text_pl = json.dumps(payload_pl, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert "ł" in text_pl and schema_hash(pl) == hashlib.sha256(text_pl.encode("utf-8")).hexdigest()


def test_schema_hash_keeps_state_name_and_gold_and_rejects_every_schema_change():
    base = schema_hash(item("urg"))
    # kept: another state of the same language, another question name, a gold, limits
    assert schema_hash(item("urg", state="Another English state about a delivery.")) == base
    assert schema_hash(to_items("Some other state.", {"other_name": dict(QUESTIONS["urg"], gold=2)})[0]) == base
    assert schema_hash(item("urg", coverage=0.9)) == base
    # rejected: instructions, an option's text, the order of options, the keys, option_keys, the language, the type
    changed = [item("urg", instructions="How urgent is it? "), item("urg", criteria=["low", "medium", "high"]),
               item("urg", criteria=["mid", "low", "high"]),
               item("urg", criteria={"l": "low", "m": "mid", "h": "high"}, option_keys="hide"),
               item("urg", criteria={"0": "low", "1": "mid", "2": "high"}, option_keys="hide"),
               item("urg", criteria={"0": "low", "1": "mid", "2": "high"}),
               item("urg", state="Stan sprawy: płatność zaległa od maja."),
               to_items("s", {"urg": {"type": "noul", "instructions": "How urgent is it?"}})[0]]
    hashes = [schema_hash(x) for x in changed]
    assert base not in hashes and len(set(hashes)) == len(hashes)
    assert schema_hash(item("late", criteria={"true": "Late", "false": "On time"})) != schema_hash(item("late"))


def test_the_language_forced_by_the_request_is_the_one_hashed():
    en = to_items("Stan po polsku: płatność zaległa.", QUESTIONS, force_lang="en")[0]
    assert en["lang"] == "en" and schema_hash(en) == schema_hash(item())


# -- inference_signature ------------------------------------------------------------------------------------------
def test_inference_signature_takes_the_listed_fields_and_nulls_the_missing_ones():
    e = entry(media=("image",), name="another-name", description="other")
    sig = inference_signature(e)
    assert list(sig) == list(dr.SIGNATURE_FIELDS)
    assert sig["media"] == ["image"] and sig["adapter"] is None and sig["reread"] is None
    assert sig["temperature_per_prim"] == {"noul": 1.2, "score": 0.9} and "name" not in sig
    assert inference_signature(entry(name="renamed", certified={"0.05": {}}, calibration_warning="x")) == \
        inference_signature(entry())  # (fields of the entry that change no probability)
    sig["temperature_per_prim"]["noul"] = 5.0  # a copy: the entry is untouched
    assert e["temperature_per_prim"]["noul"] == 1.2
    with pytest.raises(ValueError):
        inference_signature([e])


# -- load -----------------------------------------------------------------------------------------------------------
def test_load_reads_a_valid_file_frozen(tmp_path):
    p = write(tmp_path, rules_file())
    rules = load(p)
    assert rules.id == "rules-1" and rules.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert rules.signature == inference_signature(entry()) and set(rules.rules) == {"late-pay", "urgency", "kept-map"}
    r = rules.rules["late-pay"]
    assert (r.type, r.method, r.threshold, r.parameters, r.fit) == ("noul", "threshold", 0.7, {"threshold": 0.7},
                                                                     {"n": 100})
    assert (r.rules_id, r.rules_sha256, r.answer_space) == ("rules-1", rules.sha256, "late-pay")
    with pytest.raises(TypeError):
        rules.rules["x"] = r
    with pytest.raises(AttributeError):
        rules.id = "other"
    with pytest.raises(AttributeError):
        r.threshold = 0.1
    rules.signature["mode"] = "fast"  # copies
    r.fit["n"] = 0
    assert rules.signature["mode"] == "eager" and r.fit == {"n": 100}
    assert rules.describe()["rules"]["urgency"] == {"type": "score", "method": "round", "parameters": {},
                                                    "request": {"early_exit": "off", "media": False, "reading": None}}
    assert r.request == PLAIN and dr.BUILTIN.request is None
    assert load(str(p)).sha256 == rules.sha256  # a str path too


def mutate(path, value):
    def f(d):
        target = d
        for k in path[:-1]:
            target = target[k]
        if value is KeyError:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        return d
    return f


INVALID = [
    (mutate(("format",), "basal.decision_rules/2"), "format"),
    (mutate(("id",), ""), "id"),
    (mutate(("id",), " padded"), "id"),
    (mutate(("experimental",), False), "experimental"),
    (mutate(("experimental",), 1), "experimental"),
    (mutate(("created",), 5), "created"),
    (mutate(("metric",), ""), "metric"),
    (mutate(("provenance",), KeyError), "missing provenance"),
    (mutate(("extra",), 1), "unknown extra"),
    (mutate(("inference_signature",), []), "inference_signature"),
    (mutate(("inference_signature", "mode"), KeyError), "lacks mode"),
    (mutate(("provenance",), "x"), "provenance"),
    (mutate(("rules",), {}), "non-empty"),
    (mutate(("rules",), []), "non-empty"),
    (mutate(("rules", "late-pay", "answer_space"), "other"), "answer_space"),
    (mutate(("rules", "late-pay", "type"), "choice"), "type 'choice'"),
    (mutate(("rules", "late-pay", "schema_hash"), "ABC"), "schema_hash"),
    (mutate(("rules", "late-pay", "schema_hash"), "A" * 64), "schema_hash"),
    (mutate(("rules", "late-pay", "method"), "round"), "method 'round'"),
    (mutate(("rules", "urgency", "method"), "threshold"), "method 'threshold'"),
    (mutate(("rules", "late-pay", "parameters"), {}), "threshold"),
    (mutate(("rules", "late-pay", "parameters"), {"threshold": 1.5}), "threshold"),
    (mutate(("rules", "late-pay", "parameters"), {"threshold": -0.1}), "threshold"),
    (mutate(("rules", "late-pay", "parameters"), {"threshold": True}), "threshold"),
    (mutate(("rules", "late-pay", "parameters"), {"threshold": "0.5"}), "threshold"),
    (mutate(("rules", "late-pay", "parameters"), {"threshold": 0.5, "x": 1}), "threshold"),
    (mutate(("rules", "urgency", "parameters"), {"threshold": 0.5}), "parameters must be {}"),
    (mutate(("rules", "late-pay", "fit"), None), "fit"),
    (mutate(("rules", "late-pay", "weights"), {}), "unknown weights"),
    (mutate(("rules", "late-pay", "fit"), KeyError), "missing fit"),
    (mutate(("rules", "late-pay"), "threshold"), "not an object"),
    (mutate(("rules", "late-pay", "request"), KeyError), "missing request"),
    (mutate(("rules", "late-pay", "request"), None), "request must be"),
    (mutate(("rules", "late-pay", "request", "media"), True), "request must be"),
    (mutate(("rules", "late-pay", "request", "media"), 0), "request must be"),
    (mutate(("rules", "late-pay", "request", "reading"), "other"), "request must be"),
    (mutate(("rules", "late-pay", "request", "early_exit"), 3), "request must be"),
    (mutate(("rules", "late-pay", "request", "detail"), "high"), "request must be"),
    (mutate(("rules", "late-pay", "request", "reading"), KeyError), "request must be"),
    (mutate(("rules", "late-pay", "request", "facts"), "auto"), "removed in basal 3.0.5"),
]


@pytest.mark.parametrize("change, why", INVALID)
def test_load_refuses_an_invalid_file(tmp_path, change, why):
    p = write(tmp_path, change(rules_file()))
    with pytest.raises(DecisionRulesError) as e:
        load(p)
    assert e.value.code == "invalid_file" and why in str(e.value) and str(p) in str(e.value)


def test_load_refuses_builtin_ids_duplicates_constants_and_unreadable_files(tmp_path):
    d = rules_file()
    d["rules"][BUILTIN_ARGMAX] = dict(d["rules"]["urgency"], answer_space=BUILTIN_ARGMAX)
    bad = [json.dumps(d),
           json.dumps(rules_file()).replace('"metric": "accuracy"', '"metric": "accuracy", "metric": "other"'),
           json.dumps(rules_file()).replace('"threshold": 0.7', '"threshold": NaN'),
           "{not json", "[]", "﻿" + json.dumps(rules_file())]
    whys = ["engine's own", "duplicate key 'metric'", "NaN is not JSON", "not a JSON file", "not a JSON object",
            "not a JSON file"]
    for i, (text, why) in enumerate(zip(bad, whys)):
        with pytest.raises(DecisionRulesError) as e:
            load(write(tmp_path, text, f"r{i}.json"))
        assert e.value.code == "invalid_file" and why in str(e.value), (i, str(e.value))
    (tmp_path / "latin1.json").write_bytes(json.dumps(rules_file()).replace("rules-1", "régles").encode("latin-1"))
    with pytest.raises(DecisionRulesError, match="not a JSON file"):
        load(tmp_path / "latin1.json")
    with pytest.raises(DecisionRulesError, match="cannot read it") as e:
        load(tmp_path / "missing.json")
    assert e.value.code == "invalid_file"


def test_numbers_out_of_range_anywhere_in_the_file_are_invalid(tmp_path):
    text = json.dumps(rules_file())
    cases = {"fit_inf": text.replace('"fit": {"n": 100}', '"fit": {"n": 1e999}'),
             "fit_neg_inf": text.replace('"fit": {"n": 100}', '"fit": {"n": -1e999}'),
             "threshold_int": json.dumps(mutate(("rules", "late-pay", "parameters"), {"threshold": 10**400})(
                 rules_file())),
             "provenance_int": json.dumps(rules_file(provenance={"rows": -10**400})),
             "signature_inf": text.replace('"orders": 2', '"orders": 1e400')}
    for name, raw in cases.items():
        assert raw != text, name
        with pytest.raises(DecisionRulesError) as e:
            load(write(tmp_path, raw, f"{name}.json"))
        assert e.value.code == "invalid_file" and "out of range" in str(e.value), (name, str(e.value))
    load(write(tmp_path, json.dumps(rules_file(provenance={"big": 10**300, "small": 1e-320})), "fine.json"))


def test_the_error_type_and_its_codes():
    e = DecisionRulesError("no_rules", "m")
    assert isinstance(e, ValueError) and e.code == "no_rules" and e.fields == ()
    assert set(dr.CODES) == {"no_rules", "unknown_rule", "schema_mismatch", "unsupported_type", "request_mismatch",
                             "signature_mismatch", "unsupported_backend", "invalid_file"}
    with pytest.raises(ValueError, match="unknown decision rules error code"):
        DecisionRulesError("other", "m")


# -- check_signature ------------------------------------------------------------------------------------------------
def test_check_signature_names_every_differing_field(tmp_path):
    rules = load(write(tmp_path, rules_file()))
    rules.check_signature(inference_signature(entry()))
    rules.check_signature(inference_signature(entry(name="renamed", description="other")))
    with pytest.raises(DecisionRulesError) as e:
        rules.check_signature(inference_signature(entry(orders=1, temperature_per_prim={"noul": 1.0})))
    assert e.value.code == "signature_mismatch" and e.value.fields == ("orders", "temperature_per_prim")
    assert "orders: fitted 2, served 1" in str(e.value) and "rules-1" in str(e.value)
    with pytest.raises(DecisionRulesError) as e:  # a field the file does not know, set on the server
        rules.check_signature(dict(inference_signature(entry()), future_field="on"))
    assert e.value.fields == ("future_field",)
    rules.check_signature(dict(inference_signature(entry()), future_field=None))  # null = missing
    for a, b in ((1, 1.0), (True, 1), (0, False)):  # exact JSON values: 1 is not 1.0, true is not 1
        with pytest.raises(DecisionRulesError):
            load(write(tmp_path, rules_file(inference_signature=inference_signature(entry(orders=a))))) \
                .check_signature(inference_signature(entry(orders=b)))


def test_every_setting_that_changes_probabilities_is_in_the_signature(tmp_path):
    rules = load(write(tmp_path, rules_file()))
    changes = {"dtype": "float32", "orders_auto": {"tau": 0.5, "band": [0.2, 0.8]}, "dual_reading": "two-way",
               "prefix_calibration_sha256": "e" * 64, "context": {"limit": 8192, "overflow": "truncate",
                                                                   "truncate_head": 0.5},
               "soam": False, "attn": "fa2", "reread": {"threshold": 0.7}, "think": {"mode": "auto"},
               "exit_heads": "0123456789abcdef", "gguf": "0123456789abcdef", "device": "cpu", "batches": "compact", "long_lane": {"mode": "on"}}
    for field, value in changes.items():
        with pytest.raises(DecisionRulesError) as e:
            rules.check_signature(inference_signature(entry(**{field: value})))
        assert e.value.fields == (field,), field


def test_remote_backends_and_unidentified_gguf_files_are_refused(tmp_path):
    """--mode ollama / llamacpp read the weights from another server: the same address can serve other weights under
    the same signature, so no rules file applies there (the builtin does, it needs none). A GGUF file is identified
    by its content, never by its path."""
    rules = load(write(tmp_path, rules_file()))
    for mode in ("ollama", "llamacpp"):
        served = inference_signature(entry(mode=mode, ollama_model="basal:latest" if mode == "ollama" else None))
        with pytest.raises(DecisionRulesError) as e:
            rules.check_signature(served)
        assert e.value.code == "unsupported_backend" and f"--mode {mode}" in str(e.value), mode
        with pytest.raises(DecisionRulesError) as e:  # fitted there, served there: still refused
            load(write(tmp_path, rules_file(inference_signature=served), f"{mode}.json"))
        assert e.value.code == "invalid_file" and f"--mode {mode}" in str(e.value)
        assert resolve(None, BUILTIN_ARGMAX, item(), PLAIN) is dr.BUILTIN  # the builtin needs no file
    digest = "0123456789abcdef"
    gguf = load(write(tmp_path, rules_file(inference_signature=inference_signature(entry(mode="gguf", gguf=digest))),
                      "gguf.json"))
    gguf.check_signature(inference_signature(entry(mode="gguf", gguf=digest)))
    for bad in ("/models/basal-Q8_0.gguf", "basal-Q8_0.gguf", None, "ABCDEF0123456789", "0123"):
        with pytest.raises(DecisionRulesError) as e:
            gguf.check_signature(inference_signature(entry(mode="gguf", gguf=bad)))
        assert e.value.code == "unsupported_backend" and "gguf" in str(e.value), bad
        with pytest.raises(DecisionRulesError) as e:
            load(write(tmp_path, rules_file(inference_signature=inference_signature(entry(mode="gguf", gguf=bad))),
                       "bad.json"))
        assert e.value.code == "invalid_file", bad
    for field in ("nvfp4_amax", "exit_heads"):  # the other file identities: a digest or null
        with pytest.raises(DecisionRulesError) as e:
            rules.check_signature(inference_signature(entry(**{field: "/models/x/" + field})))
        assert e.value.code == "unsupported_backend" and field in str(e.value)


def test_every_basal_serve_option_is_classified():
    """Each option of basal-serve either reaches a signature field or is named as changing no probability a request
    is served with: a new option must be classified before it ships."""
    from basal.server import parser
    options = {a.dest for a in parser()._actions if a.dest != "help"}
    signed, unsigned = set(dr.SERVE_OPTIONS), set(dr.NOT_IN_SIGNATURE)
    assert not signed & unsigned
    assert options == signed | unsigned, (sorted(options - signed - unsigned), sorted((signed | unsigned) - options))
    assert set(dr.SERVE_OPTIONS.values()) <= set(dr.SIGNATURE_FIELDS)
    assert all(isinstance(why, str) and why for why in dr.NOT_IN_SIGNATURE.values())
    assert len(set(dr.SIGNATURE_FIELDS)) == len(dr.SIGNATURE_FIELDS)


# -- resolve --------------------------------------------------------------------------------------------------------
def test_resolve_the_builtin_needs_no_file(tmp_path):
    for it in (item(), item("urg")):
        r = resolve(None, BUILTIN_ARGMAX, it, PLAIN)
        assert (r.rule_id, r.method, r.rules_id, r.rules_sha256, r.certification) == (BUILTIN_ARGMAX, "argmax", None,
                                                                                    None, "map")
    rules = load(write(tmp_path, rules_file()))
    assert resolve(rules, BUILTIN_ARGMAX, item(), PLAIN).rules_id is None
    media = {"early_exit": "fast", "media": True, "reading": "two-way"}  # the builtin applies to any request
    assert resolve(rules, BUILTIN_ARGMAX, item(), media) is dr.BUILTIN


def test_resolve_refusals(tmp_path):
    rules = load(write(tmp_path, rules_file()))
    cases = [(None, "late-pay", item(), "no_rules"),
             (rules, "missing", item(), "unknown_rule"),
             (rules, 5, item(), "unknown_rule"),
             (rules, "", item(), "unknown_rule"),
             (None, None, item(), "unknown_rule"),
             (rules, "late-pay", item(instructions="Is the payment overdue?"), "schema_mismatch"),
             (rules, "late-pay", item(state="Stan: płatność zaległa."), "schema_mismatch"),
             (rules, "late-pay", item("urg"), "schema_mismatch"),
             (rules, "urgency", item(), "schema_mismatch"),
             (rules, "late-pay", item("dept"), "unsupported_type"),
             (None, BUILTIN_ARGMAX, item("dept"), "unsupported_type"),
             (rules, BUILTIN_ARGMAX, to_items("s", {"a": {"type": "act", "criteria": {"true": "y", "false": "n"},
                                                          "costs": {"wrong": 1}}})[0], "unsupported_type"),
             (rules, BUILTIN_ARGMAX, to_items("s", {"m": {"type": "multi", "criteria": ["x", "y"]}})[0],
              "unsupported_type")]
    cases += [(rules, "late-pay", item(), "request_mismatch", dict(PLAIN, reading="prefix")),
              (rules, "late-pay", item(), "request_mismatch", dict(PLAIN, media=True)),
              (rules, "late-pay", item(), "request_mismatch", dict(PLAIN, early_exit="off")),
              (rules, "urgency", item("urg"), "request_mismatch", PLAIN)]
    for rs, rid, it, code, *cond in cases:
        with pytest.raises(DecisionRulesError) as e:
            resolve(rs, rid, it, cond[0] if cond else PLAIN)
        assert e.value.code == code, (rid, it["type"], e.value.code)
        assert f"question {it['name']!r}" in str(e.value)
    with pytest.raises(DecisionRulesError, match="'kept-map', 'late-pay', 'urgency'"):
        resolve(rules, "missing", item(), PLAIN)
    dual_doc = rules_file(
        inference_signature=inference_signature(entry(dual_reading="auto")),
        rules={"urgency": dict(rules_file()["rules"]["urgency"],
                               request={"early_exit": "off", "media": False, "reading": "prefix"})},
    )
    dual_rules = load(write(tmp_path, dual_doc, "dual.json"))
    with pytest.raises(DecisionRulesError) as e:  # every differing condition is named
        resolve(dual_rules, "urgency", item("urg"), {"early_exit": None, "media": False, "reading": "two-way"})
    assert e.value.fields == ("early_exit", "reading")
    assert ('fitted on requests with early_exit "off", reading "prefix"; '
            'this request has early_exit null, reading "two-way"') in str(e.value)
    for bad in (None, {"early_exit": None}, dict(PLAIN, media="no"), dict(PLAIN, reading="bad")):  # the server's fault
        with pytest.raises(ValueError, match="request_conditions"):
            resolve(rules, "late-pay", item(), bad)


def test_resolve_keeps_a_rule_on_another_state_and_question_name(tmp_path):
    rules = load(write(tmp_path, rules_file()))
    it = to_items("A different state, same language.", {"q7": QUESTIONS["late"]})[0]
    assert resolve(rules, "late-pay", it, PLAIN) is rules.rules["late-pay"]
    assert resolve(rules, "urgency", item("urg"), {"early_exit": "off", "media": False, "reading": None}) \
        is rules.rules["urgency"]
    dual_doc = rules_file(
        inference_signature=inference_signature(entry(dual_reading="auto")),
        rules={"urgency": dict(rules_file()["rules"]["urgency"],
                               request={"early_exit": "off", "media": False, "reading": "prefix"})},
    )
    dual_rules = load(write(tmp_path, dual_doc, "dual.json"))
    assert resolve(dual_rules, "urgency", item("urg"), {"early_exit": "off", "media": False, "reading": "prefix"}) \
        is dual_rules.rules["urgency"]


# -- apply ----------------------------------------------------------------------------------------------------------
def noul(p_true, p_false=None):
    return {"true": p_true, "false": 1.0 - p_true if p_false is None else p_false}


def test_apply_returns_the_decision_block(tmp_path):
    rules = load(write(tmp_path, rules_file()))
    d = apply(rules.rules["late-pay"], item(), noul(0.75))
    assert d == {"key": "true", "index": 0, "method": "threshold", "rule_id": "late-pay", "rules_id": "rules-1",
                 "rules_sha256": rules.sha256, "probability": 0.75, "certification": "none", "experimental": True}
    d = apply(rules.rules["late-pay"], item(), noul(0.65))
    assert (d["key"], d["index"], d["probability"]) == ("false", 1, 0.35)
    d = apply(rules.rules["urgency"], item("urg"), {"0": 0.2, "1": 0.3, "2": 0.5})  # mu = 1.3 -> 1
    assert (d["key"], d["index"], d["method"], d["probability"], d["certification"]) == ("1", 1, "round", 0.3, "none")
    d = apply(rules.rules["kept-map"], item("urg"), {"0": 0.2, "1": 0.3, "2": 0.5})
    assert (d["key"], d["method"], d["certification"]) == ("2", "baseline", "map")
    d = apply(resolve(None, BUILTIN_ARGMAX, item(), PLAIN), item(), noul(0.4))
    assert d == {"key": "false", "index": 1, "method": "argmax", "rule_id": BUILTIN_ARGMAX, "rules_id": None,
                 "rules_sha256": None, "probability": 0.6, "certification": "map", "experimental": True}


def test_threshold_ties_and_adjacent_floats():
    for t in (0.5, 0.7, 0.123456789, 1e-300, 1.0, 0.0):
        rule = dr.Rule("s", "noul", "threshold", t, "0" * 64)
        assert apply(rule, item(), noul(t))["key"] == "true"  # p == t: true (answer_id's tie rule)
        below = math.nextafter(t, -math.inf)
        if below >= 0.0:
            assert apply(rule, item(), noul(below))["key"] == "false"
        above = math.nextafter(t, math.inf)
        if above <= 1.0:
            assert apply(rule, item(), noul(above))["key"] == "true"
    zero, one = dr.Rule("s", "noul", "threshold", 0.0, "0" * 64), dr.Rule("s", "noul", "threshold", 1.0, "0" * 64)
    assert apply(zero, item(), noul(0.0))["key"] == "true" and apply(one, item(), noul(1.0))["key"] == "true"
    assert apply(one, item(), noul(math.nextafter(1.0, 0)))["key"] == "false"


def test_thresholds_are_monotone():
    rng = random.Random(7)
    ps = [rng.random() for _ in range(300)] + [0.0, 1.0, 0.5, math.nextafter(0.5, 0), math.nextafter(0.5, 1)]
    ts = sorted({rng.random() for _ in range(40)} | {0.0, 0.5, 1.0, math.nextafter(0.5, 1)})
    prev = None
    for t in ts:
        rule = dr.Rule("s", "noul", "threshold", t, "0" * 64)
        trues = {i for i, p in enumerate(ps) if apply(rule, item(), noul(p))["key"] == "true"}
        assert trues == {i for i, p in enumerate(ps) if p >= t}
        assert prev is None or trues <= prev  # a higher threshold never says true where a lower one said false
        prev = trues


def test_the_map_rules_give_answer_ids_decision_exactly():
    """builtin:argmax-v1 and baseline give the answer answer_id gives (noul: true iff P(true) >= P(false), even where
    P(true) >= 0.5 says otherwise; score: the first most probable level), ties and adjacent floats included."""
    rng = random.Random(11)
    nouls = [noul(0.5, 0.5), noul(0.49999997, 0.49999994), noul(math.nextafter(0.5, 0), 0.5),
             noul(0.5, math.nextafter(0.5, 0)), noul(0.5000001, 0.5000002)] + [noul(rng.random()) for _ in range(200)]
    assert apply(dr.BUILTIN, item(), noul(0.49999997, 0.49999994))["key"] == "true"  # P(true) < 0.5, yet the MAP
    scores = [{"0": 0.4, "1": 0.4, "2": 0.2}, {"0": 0.2, "1": 0.4, "2": 0.4}, {"0": 1 / 3, "1": 1 / 3, "2": 1 / 3}]
    for _ in range(200):
        w = [rng.choice([0.1, 0.2, 0.3, rng.random()]) for _ in range(3)]
        scores.append({str(i): x / sum(w) for i, x in enumerate(w)})
    baseline = {"noul": dr.Rule("s", "noul", "baseline", None, "0" * 64),
                "score": dr.Rule("s", "score", "baseline", None, "0" * 64)}
    argmax = dr.Rule("s", "score", "argmax", None, "0" * 64)
    for name, cases in (("late", nouls), ("urg", scores)):
        it = item(name)
        for p in cases:
            want = answer_id(it, {"probabilities": p, "choice": None})
            got = [apply(r, it, p)["key"] for r in (dr.BUILTIN, baseline[it["type"]])]
            got += [apply(argmax, it, p)["key"]] if name == "urg" else []
            assert set(got) == {want}, (p, got, want)


def test_round_halves_go_up_and_levels_are_clipped():
    it = item("urg")
    rule = dr.Rule("s", "score", "round", None, "0" * 64)
    cases = [({"0": 0.5, "1": 0.5, "2": 0.0}, "1"),  # mu = 0.5 exactly: up
             ({"0": 0.25, "1": 0.5, "2": 0.25}, "1"), ({"0": 0.0, "1": 0.5, "2": 0.5}, "2"),  # mu = 1.5: up
             ({"0": 1.0, "1": 0.0, "2": 0.0}, "0"), ({"0": 0.0, "1": 0.0, "2": 1.0}, "2"),
             ({"0": 0.5000000000000001, "1": 0.49999999999999994, "2": 0.0}, "0"),  # mu just below 0.5
             ({"0": 0.0, "1": 0.0, "2": 1.6}, "2"), ({"0": 0.0, "1": -0.9, "2": 0.0}, "0")]  # (unnormalised: clipped)
    for p, want in cases:
        mu = sum(i * p[k] for i, k in enumerate(("0", "1", "2")))
        assert apply(rule, it, p)["key"] == want, (p, mu)
    ranked = [{"0": 0.0, "1": 1 - x, "2": x} for x in (0.0, 0.2, 0.49, 0.5, 0.51, 1.0)]
    assert [apply(rule, it, p)["key"] for p in ranked] == ["1", "1", "1", "2", "2", "2"]


def test_round_decides_the_half_boundary_in_exact_arithmetic():
    """mu = 0.75 * 0 + 2**-55 * 1 + nextafter(0.25, 0) * 2 is 0.5 - 2**-55 exactly, below the half: level 0. Summed in
    floats it rounds to 0.5, which would give level 1."""
    from fractions import Fraction
    p = [0.75, 2.0**-55, math.nextafter(0.25, 0)]
    assert sum(i * x for i, x in enumerate(p)) == 0.5  # the float sum crosses the boundary
    assert sum(Fraction(i) * Fraction(x) for i, x in enumerate(p)) == Fraction(1, 2) - Fraction(1, 2**55)
    rule = dr.Rule("s", "score", "round", None, "0" * 64)
    assert apply(rule, item("urg"), dict(zip(("0", "1", "2"), p)))["key"] == "0"
    above = [0.75 - 2.0**-54, 2.0**-55, 0.25]  # 0.5 + 2**-55 exactly: level 1
    assert apply(rule, item("urg"), dict(zip(("0", "1", "2"), above)))["key"] == "1"
    assert dr.expected_level(["0", "1", "2"], dict(zip(("0", "1", "2"), p))) == Fraction(1, 2) - Fraction(1, 2**55)


def test_apply_needs_a_finite_probability_for_every_key():
    for p in ({"true": 0.5}, {"true": float("nan"), "false": 0.5}, {"true": None, "false": 1.0},
              {"true": True, "false": False}, {"true": float("inf"), "false": 0.0}):
        with pytest.raises(ValueError, match="no finite probability"):
            apply(dr.BUILTIN, item(), p)
    with pytest.raises(ValueError, match="resolve checks this"):
        apply(dr.Rule("s", "score", "round", None, "0" * 64), item(), noul(0.5))


def test_rules_files_round_trip_through_copies(tmp_path):
    d = rules_file()
    before = copy.deepcopy(d)
    rules = load(write(tmp_path, d))
    assert rules.data == before and d == before


def test_request_conditions_of_a_request_body():
    assert request_conditions({"state": "s", "questions": {}}) == PLAIN
    assert request_conditions({"state": "s", "questions": {}}, "off") == dict(PLAIN, early_exit="off")
    assert request_conditions({"early_exit": "fast"}, "off", reading="prefix") == \
        {"early_exit": "fast", "media": False, "reading": "prefix"}
    assert request_conditions({"early_exit": 2}) == dict(PLAIN, early_exit="2")  # (as the server: text)
    assert request_conditions({"media": [{"type": "image", "data": "x"}]})["media"] is True
    assert request_conditions({"images": ["data:image/png;base64,x"]})["media"] is True
    rule = dr.Rule("s", "noul", "threshold", 0.5, "0" * 64, _request=json.dumps(PLAIN))
    check_request(rule, request_conditions({}))
    with pytest.raises(DecisionRulesError) as e:
        check_request(rule, request_conditions({}, reading="prefix"), item())
    assert e.value.code == "request_mismatch" and e.value.fields == ("reading",) and "question 'late'" in str(e.value)
    check_request(dr.BUILTIN, None)  # the builtin: any request, nothing read


def test_the_module_does_not_import_torch():
    code = ("import sys; import basal.decision_rules; "
            "sys.exit(1 if any(m == 'torch' or m.startswith('torch.') for m in sys.modules) else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
