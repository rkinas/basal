"""Task types (basal/tasks.py) without a model: units, numbers, schema leaves, the four tasks through Server.decide with
a stub backend, and copy-only decoding with a character-level stand-in model."""
import asyncio
import re

import pytest

from basal import tasks
from basal.tasks import join_units, leaves, parse_number, span_candidates, units

from test_server import FakeServer


def by_text(pref):
    """Position probabilities from option texts: every option line "A. text" of the prompt gets pref(text) (default
    1), normalised over the shown options, so both option orders agree on the canonical probabilities."""
    def f(prompt, ids):
        s = "".join(map(chr, prompt))
        opts = re.findall(r"^[A-J]\. (.*)$", s, re.M)[-len(ids):]
        w = [pref(s, o) for o in opts]
        return [x / sum(w) for x in w]
    return f


def run(srv, body):
    return asyncio.run(srv._run(body))


def test_units_sentences_lines_paragraphs():
    t = "Faktura nr 12 z dnia 3.10.2026. Sprzedawca: ACME Sp. z o.o., ul. Długa 5. Termin płatności 14 dni!\n\nUwagi: brak."
    s = [t[a:b] for a, b in units(t)]
    assert s == ["Faktura nr 12 z dnia 3.10.2026.", "Sprzedawca: ACME Sp. z o.o., ul. Długa 5.",
                 "Termin płatności 14 dni!", "Uwagi: brak."]
    assert [t[a:b] for a, b in units(t, "paragraph")] == [t.split("\n\n")[0], "Uwagi: brak."]
    u = "a\n\n b \nc"
    assert [u[a:b] for a, b in units(u, "line")] == ["a", "b", "c"]
    sp = units(t)
    assert join_units(t, [(0, sp[0]), (1, sp[1]), (3, sp[3])]) == "Faktura nr 12 z dnia 3.10.2026. Sprzedawca: ACME Sp. " \
                                                                   "z o.o., ul. Długa 5.\nUwagi: brak."


def test_units_abbreviation_right_after_a_sentence_end():
    # the word before each sentence end is searched only from the previous sentence end on; skipped abbreviations and
    # single letters right after one must still not end a sentence
    t = 'Koniec. Dr. Nowak i prof. Kowalski. „Tak.” A. Mickiewicz napisał. Np. to. Ul. Długa 5! Nr. 7 stoi.'
    assert [t[a:b] for a, b in units(t)] == ["Koniec.", "Dr. Nowak i prof. Kowalski.", "„Tak.”",
                                             "A. Mickiewicz napisał.", "Np. to.", "Ul. Długa 5!", "Nr. 7 stoi."]


# The sentence-end pattern before it was anchored at the start of a punctuation run (same matches, quadratic cost).
OLD_SENT_END = re.compile(r"[.!?…]+[\"”»)\]]*\s+(?=[\"„«(\[]?[A-ZĄĆĘŁŃÓŚŹŻ0-9])")
SENT_TEXTS = [
    "Faktura nr 12 z dnia 3.10.2026. Sprzedawca: ACME Sp. z o.o., ul. Długa 5. Termin płatności 14 dni!\n\nUwagi: brak.",
    'Koniec. Dr. Nowak i prof. Kowalski. „Tak.” A. Mickiewicz napisał. Np. to. Ul. Długa 5! Nr. 7 stoi.',
    'Wait... What?! "Yes." (No.) [See 3.] He said: „Tak…» Dobrze?!… 4. punkt. a.b. C... d?? E!!! „F',
    "x" + "." * 300 + " A" + "!?" * 100 + "\t\n 5" + "…" * 50 + '"”»)]' * 20 + " „Z",
]


def _sent_alphabet_texts(n, seed=0):
    """Random texts over the characters the sentence-end pattern reads (punctuation runs, closing and opening quotes,
    whitespace, capitals, digits, lower-case letters)."""
    import random
    rnd = random.Random(seed)
    alphabet = list(".!?…\"”»)]„«([ \t\nAaŁz5") + ["  ", "..", "!?"]
    return ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 40))) for _ in range(n)]


def test_the_sentence_end_pattern_keeps_its_matches():
    """Anchored at the start of a punctuation run, the pattern finds the same sentence ends as before, so units()
    splits every text as it did."""
    for t in SENT_TEXTS + _sent_alphabet_texts(20_000):
        old = [m.span() for m in OLD_SENT_END.finditer(t)]
        new = [m.span() for m in tasks.SENT_END.finditer(t)]
        assert new == old, repr(t)


@pytest.mark.parametrize("unit", [".", "!?", "…", ". ", '."', "a. ", "A.\n", "1.\t"])
def test_units_splits_a_long_punctuation_run_in_linear_time(unit):
    """A long run of sentence punctuation (a compress state, a document split by basal-navigate) is split in linear
    time: 16 times the text takes far less than 16 x 16 times as long (as test_facts_scaling; CPU time, tests/cpu_time.py).
    A run of 20 000 dots took over 2 s before, with the event loop held."""
    from tests.cpu_time import growth
    small, large = (unit * (n // len(unit)) for n in (2_500, 40_000))
    ratio = growth(lambda: units(small, "sentence"), lambda: units(large, "sentence"), below=64)
    assert ratio < 64, f"{unit!r}: 16 x the text took {ratio:.0f} x as long"


@pytest.mark.parametrize("text,integer,value", [
    ("1 234,56 zł", False, 1234.56), ("1,234.56", False, 1234.56), ("12,5", False, 12.5), ("1.234.567", False, 1234567),
    ("PLN 99", False, 99), ("7 szt.", True, 7), ("2,5", True, None), ("brak", False, None), ("1 000,00", False, 1000)])
def test_parse_number(text, integer, value):
    assert parse_number(text, integer) == value


def test_parse_number_keeps_integers_exact_and_refuses_overflow():
    assert parse_number("9007199254740993") == 9007199254740993                  # a float would give ...992
    assert parse_number("9007199254740993", integer=True) == 9007199254740993
    assert parse_number("-12 345 678 901 234 567 zł", integer=True) == -12345678901234567
    assert parse_number("9" * 400, integer=True) is None                        # beyond a float: no value (no 500)
    assert parse_number("9" * 400 + ".5") is None                               # beyond a float: not a number
    assert parse_number("9" * 5000) is None                                     # beyond int(): not a number
    assert parse_number("2.0", integer=True) == 2 and isinstance(parse_number("2.0", integer=True), int)
    assert parse_number("1 000,50") == 1000.5 and isinstance(parse_number("12"), int)
    from basal.calibrate import field_correct
    assert field_correct("integer", 9007199254740993, 9007199254740993)
    assert not field_correct("integer", 9007199254740993, 9007199254740992)
    assert not field_correct("number", int("9" * 400), 0.5)


def test_schema_leaves():
    schema = {"type": "object", "properties": {
        "number": {"type": "string", "description": "invoice number"},
        "seller": {"type": "object", "properties": {"name": {"type": "string"}, "vat_id": {"type": ["string", "null"]}}},
        "method": {"enum": ["transfer", "card", "cash"]},
        "risk": {"oneOf": [{"const": "low", "description": "routine"}, {"const": "high", "description": "check"}]},
        "paid": {"type": "boolean"}, "total": {"type": "number"},
        "tags": {"type": "array", "items": {"enum": ["urgent", "foreign"]}}}}
    assert [(p, k) for p, k, _ in leaves(schema)] == [
        ("number", "string"), ("seller.name", "string"), ("seller.vat_id", "string"), ("method", "enum"),
        ("risk", "enum"), ("paid", "boolean"), ("total", "number"), ("tags", "enum_list")]
    with pytest.raises(ValueError, match="its items are objects without properties"):
        list(leaves({"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "object"}}}}))


def test_classify_single_and_multi():
    srv = FakeServer(by_text(lambda s, o: 8 if "refund" in o else 1))
    a = run(srv, {"state": "I want my money back for the broken kettle.", "questions": {
        "intent": {"type": "classify", "labels": [{"name": "refund", "rubric": "asks for a refund"},
                                                  {"name": "track", "rubric": "asks where the parcel is"}], "none": True},
        "other": {"type": "noul", "instructions": "Is it polite?"}}})
    c = a["answers"]["intent"]
    assert c["label"] == "refund" and c["top_label"] == "refund" and set(c["scores"]) == {"refund", "track", "none"}
    assert abs(c["scores"]["refund"] - 0.8) < 1e-6 and c["experimental"] and "other" in a["answers"]
    assert c["automated"] == {"0.01": None, "0.05": None}  # no task threshold: no certificate
    srv = FakeServer(by_text(lambda s, o: 8 if "refund" in o else 1),
                     cal={"thresholds": {"0.01": {"per_type": {"choice": {"confidence": 0.5}}}},
                          "task_thresholds": {"classify": {"0.05": 0.75}}})
    c = run(srv, {"state": "Money back please.", "questions": {"i": {"type": "classify", "labels": ["refund", "track"]}}})
    assert c["answers"]["i"]["automated"] == {"0.01": None, "0.05": True}  # the decision type's threshold is not used
    assert a["usage"]["questions"] == 2
    srv = FakeServer(by_text(lambda s, o: (9 if "refund" in s.split("Does this apply")[-1] else 1) if o == "Yes" else 3))
    c = run(srv, {"state": "Refund the kettle.", "questions": {
        "tags": {"type": "classify", "labels": ["refund", "damage"], "multi_label": True}}})["answers"]["tags"]
    assert c["labels"] == ["refund"] and abs(c["scores"]["refund"] - 0.75) < 1e-6


def test_verify_three_way_and_binary():
    def pref(s, o):
        claim = re.search(r"Claim: (.*)", s).group(1)
        good = {"The total is 120 EUR.": "supports", "Payment is due in 30 days.": "does not say"}[claim]
        return 9 if good in o else 1
    srv = FakeServer(by_text(pref))
    v = run(srv, {"state": "Invoice 7: total 120 EUR.", "questions": {
        "check": {"type": "verify", "claims": ["The total is 120 EUR.", "Payment is due in 30 days."]}}})["answers"]["check"]
    assert v["claims"]["0"]["verdict"] == "supported" and v["claims"]["1"]["verdict"] == "not_stated"
    assert v["all_supported"] is False and v["not_supported"] == ["1"]
    srv = FakeServer(by_text(lambda s, o: 9 if o == "Yes" else 1))
    v = run(srv, {"state": "Invoice 7.", "questions": {"c": {"type": "verify", "claims": {"t": "Total 120."},
                                                            "binary": True}}})["answers"]["c"]
    assert v["claims"]["t"]["verdict"] == "supported" and abs(v["claims"]["t"]["probabilities"]["supported"] - 0.9) < 1e-6


def test_compress_threshold_and_keep_ratio():
    state = "The order was placed on Monday. The weather was sunny. The total is 120 EUR. Our office has a cat."
    srv = FakeServer(by_text(lambda s, o: (9 if any(w in s.split("Passage:")[-1].split("answer")[0]
                                                     for w in ("total", "placed")) else 1) if o == "Yes" else 3))
    q = {"type": "compress", "instructions": "When and for how much was the order placed?"}
    c = run(srv, {"state": state, "questions": {"ctx": q}})["answers"]["ctx"]
    assert c["kept"] == [0, 2] and c["compressed"] == "The order was placed on Monday. The total is 120 EUR."
    assert c["original_chars"] == len(state) and len(c["units"]) == 4 and abs(c["units"][0]["probability"] - 0.75) < 1e-6
    c = run(srv, {"state": state, "questions": {"ctx": dict(q, keep_ratio=0.2)}})["answers"]["ctx"]
    assert len(c["kept"]) == 1


@pytest.mark.parametrize("enum", [[], [None], "low"], ids=["empty", "only-null", "not-a-list"])
def test_an_extract_enum_without_values_is_refused(enum):
    """An extract field (or an array's items) with enum [] or only null was read as a free-text field."""
    for field in ({"enum": enum}, {"type": "array", "items": {"enum": enum}}):
        with pytest.raises(ValueError, match="its enum must be a non-empty list of values"):
            leaves({"type": "object", "properties": {"status": field}})


def test_enum_values_whose_json_text_is_another_value_are_three_options():
    """1, "1" and '"1"' were refused as repeating (the JSON text of "1" is the text of '"1"'); enums that worked keep
    their keys."""
    from basal.tasks import enum_keys
    assert enum_keys([1, "1", '"1"']) == ["1", '"1"', '"\\"1\\""']
    assert enum_keys([1, "1", "x"]) == ["1", '"1"', "x"] and enum_keys(["a", 2, None]) == ["a", "2", "None"]


def test_list_items_with_a_property_named_empty_are_refused():
    """An item object with a property named "" was read as items that are one value (its path "" is theirs)."""
    from basal.tasks import item_fields
    rows = {"type": "array", "items": {"type": "object", "properties": {"": {"type": "string"}}}}
    for f in (lambda: item_fields(rows, "rows"), lambda: leaves({"type": "object", "properties": {"rows": rows}})):
        with pytest.raises(ValueError, match='its items have a property named ""'):
            f()
    assert item_fields({"type": "array", "items": {"type": "string"}}, "rows") == [("", "string", {"type": "string"})]


def test_an_answer_without_a_confidence_is_not_automated():
    """A field no second round decided has no confidence: with a certified threshold, _automated raised TypeError."""
    from basal.tasks import _automated
    cal = {"task_thresholds": {"extract": {"0.05": 0.9}}}
    assert _automated(cal, "extract", None, [0.05]) == {"0.05": False}  # (never without review)
    assert _automated(cal, "extract", 0.95, [0.05]) == {"0.05": True}
    assert _automated({}, "extract", None, [0.05]) == {"0.05": None}


@pytest.mark.parametrize("k, v", [("threshold", True), ("threshold", "NaN"), ("threshold", "x"), ("keep_ratio", True),
                                  ("keep_ratio", "nan")])
def test_compress_threshold_and_keep_ratio_must_be_numbers(k, v):
    """compress took threshold and keep_ratio true (read as 1) and "NaN" (threshold: no unit reached it); numbers and
    numeric strings are read as before."""
    from basal.tasks import expand
    state = "First sentence of the contract. Second sentence of the contract."
    with pytest.raises(ValueError, match=f"{k} must be a number"):
        expand({"state": state, "questions": {"c": {"type": "compress", k: v}}})
    _, plans = expand({"state": state, "questions": {"c": {"type": "compress", "threshold": "0.7", "keep_ratio": 0.5}}})
    assert plans["c"]["threshold"] == 0.7 and plans["c"]["keep_ratio"] == 0.5
    with pytest.raises(ValueError, match="keep_ratio must be in"):
        expand({"state": state, "questions": {"c": {"type": "compress", "keep_ratio": 1.5}}})


def test_compress_min_keep_is_at_least_0():
    """min_keep keeps at least that many of the most probable units (0: none beyond the threshold), read with int() as
    in 2.8 (2.0 and "2" are 2). A negative one is refused (422), as are true / false and a value int() cannot read.
    Before, -1 kept every unit but one (order[:-1])."""
    from basal.prompt import RequestError
    state = "The order was placed on Monday. The weather was sunny. The total is 120 EUR. Our office has a cat."
    srv = FakeServer(by_text(lambda s, o: 1 if o == "Yes" else 9))  # (every unit at P(yes) 0.1, below the threshold)
    q = {"type": "compress", "instructions": "When was the order placed?"}

    def kept(**kw):
        return run(srv, {"state": state, "questions": {"c": dict(q, **kw)}})["answers"]["c"]["kept"]
    assert kept(min_keep=0) == [] and len(kept()) == 1  # (the default: 1)
    assert len(kept(min_keep=2)) == len(kept(min_keep=2.0)) == len(kept(min_keep="2")) == 2  # (as 2.8 reads them)
    entries = srv.entries
    for bad, said in ((-1, "min_keep must be at least 0, not -1"),
                      (True, "min_keep must be a number of units, not true"),
                      ("x", 'min_keep must be a number of units, not "x"'),
                      ([1], "min_keep must be a number of units, not [1]")):
        with pytest.raises(RequestError, match=re.escape(said)):
            kept(min_keep=bad)
    assert srv.entries == entries  # (refused before any engine call)


def test_extract_choice_fields():
    schema = {"type": "object", "properties": {"method": {"enum": ["transfer", "card"]}, "paid": {"type": "boolean"},
                                               "number": {"type": "string", "description": "invoice number"}}}

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "method" in q:
            assert "__missing__" not in s
            return 9 if o.startswith("transfer") else 1
        if "paid" in q:
            return 9 if o == "No" else 1
        return 9 if o.startswith("Not stated") else 1  # number: not in the document
    srv = FakeServer(by_text(pref))
    e = run(srv, {"state": "Invoice. Pay by transfer.", "questions": {"x": {"type": "extract", "schema": schema}}})
    x = e["answers"]["x"]
    assert x["data"] == {"method": "transfer", "paid": False, "number": None}
    assert x["fields"]["number"]["present_probability"] < 0.5 and x["fields"]["method"]["source"] == "choice"


def test_span_candidates():
    t = "Seller: ACME Sp. z o.o., NIP 525-123-45-67 | Total: 1 230,00 PLN"
    c = [t[a:b] for a, b in span_candidates(t, 0, len(t))]
    for want in ("ACME Sp. z o.o.", "NIP 525-123-45-67", "525-123-45-67", "1 230,00 PLN", "1 230,00", "PLN"):
        assert want in c
    assert len(c) == len(set(c)) and all(x == x.strip(" ,:|") for x in c)
    assert len(span_candidates(" ".join(["w%d" % i for i in range(400)]), 0, 2289, cap=50)) == 50


def test_extract_text_fields_line_then_span():
    state = "Invoice no: FV/12\nSeller: ACME Ltd\nTotal: 120.50 EUR"
    want = {"number": ("FV/12", "FV/12"), "seller": ("ACME", "ACME Ltd"), "total": ("120.50", "120.50"),
            "iban": (None, None)}

    def pref(s, o):
        q = s.split("<user>")[-1]
        field = re.search(r"field: (\w+)", q).group(1)
        line_kw, value = want[field]
        if "Which line" in q:
            return 9 if (line_kw and line_kw in o) or (line_kw is None and o.startswith("Not stated")) else 1
        return 9 if o == value else 1
    srv = FakeServer(by_text(pref))
    schema = {"type": "object", "properties": {"number": {"type": "string"}, "seller": {"type": "string"},
                                               "total": {"type": "number"}, "iban": {"type": "string"}}}
    x = run(srv, {"state": state, "questions": {"x": {"type": "extract", "schema": schema}}})["answers"]["x"]
    assert x["data"] == {"number": "FV/12", "seller": "ACME Ltd", "total": 120.5, "iban": None}
    f = x["fields"]["seller"]
    assert state[f["start"]:f["end"]] == "ACME Ltd" and f["source"] == "span"
    assert abs(f["confidence"] - f["line_probability"] * f["span_probability"]) < 1e-9
    assert x["fields"]["iban"]["present_probability"] < 0.5


def test_extract_line_without_candidates_is_not_stated():
    state = "Invoice no: FV/12\n---\nTotal: 5"
    schema = {"type": "object", "properties": {"number": {"type": "string"}}}

    def pref(s, o):
        q = s.split("<user>")[-1]
        return 9 if "Which line" in q and o == "---" else 1
    x = run(FakeServer(by_text(pref)), {"state": state, "questions": {"x": {"type": "extract", "schema": schema}}})
    assert x["answers"]["x"]["data"] == {"number": None}


def test_task_name_separator_refused():
    with pytest.raises(ValueError, match="may not contain"):
        tasks.expand({"state": "x", "questions": {"a::b": {"type": "classify", "labels": ["p", "q"]}}})
    # a decision question named like one of a task's expanded questions took its answer: classify "task" read the
    # choice "task::labels" (its label "red") and the choice's own answer was dropped
    with pytest.raises(ValueError, match="may not contain"):
        tasks.expand({"state": "x", "questions": {
            "task": {"type": "classify", "labels": ["invoice", "letter"]},
            "task::labels": {"type": "choice", "instructions": "Which colour?", "criteria": ["red", "blue"]}}})
    # without task questions nothing is expanded, and "::" stays allowed in names
    out = run(FakeServer([0.6, 0.4]), {"state": "x", "questions": {"a::b": {"type": "noul", "instructions": "?"}}})
    assert list(out["answers"]) == ["a::b"]


def test_a_task_name_ending_in_a_colon_is_refused():
    """Task questions "X" and "X:" in that order: "X:"'s parts ("X:::labels") start with "X::", so "X" took them and
    "X:" failed with KeyError 'labels', an HTTP 500. A task question's name ending in ":" is refused (422); then no
    expanded name reads as another task question's part. A decision question may still end in ":"."""
    import json

    from test_calibrate import StubBackend
    from test_http_status import AppServer, on_app
    labels = {"type": "classify", "labels": ["invoice ~0.7", "letter ~0.3"]}
    body = {"state": "Invoice 12.", "questions": {"X": labels, "X:": labels}}
    with pytest.raises(ValueError, match="may not end with ':'.*rename it"):
        tasks.expand(body)

    async def go(c):
        return await c.post("/v1/systemone", content=json.dumps(body).encode(),
                            headers={"content-type": "application/json"})
    r = asyncio.run(on_app(AppServer(StubBackend()), go))
    assert r.status_code == 422 and "may not end with ':'" in r.json()["error"]
    out = run(FakeServer([0.6, 0.4]), {"state": "x", "questions": {"X": {"type": "classify", "labels": ["p", "q"]},
                                                                    "Y:": {"type": "noul", "instructions": "?"}}})
    assert sorted(out["answers"]) == ["X", "Y:"] and out["answers"]["X"]["label"] == "p"


def test_a_number_beyond_the_largest_float_in_a_task_question_is_a_422():
    """A task question's max_error of 10**400 raised OverflowError, which the request readers did not map: an HTTP
    500. It is now the request's fault (HTTP 422): out of max_error's range, and the message does not echo all 401
    digits."""
    from basal.prompt import RequestError
    with pytest.raises(RequestError, match="max_error must be a number between 0 and 1|a number is too large") as e:
        tasks.expand({"state": "x", "questions": {"t": {"type": "classify", "labels": ["a", "b"],
                                                         "max_error": 10**400}}})
    assert len(str(e.value)) < 300


def test_task_language_from_state_then_instructions():
    # a Polish state decides every task question; an English one leaves it to each question's instructions;
    # the request's lang overrides both
    qs = {"a": {"type": "classify", "labels": ["p", "q"], "none": True, "instructions": "Which one?"},
          "b": {"type": "classify", "labels": ["p", "q"], "none": True, "instructions": "Która pasuje?"}}
    none = lambda body: [body["questions"][f"{k}::labels"]["criteria"]["none"] for k in "ab"]
    pl, en = tasks.W["pl"]["none"], tasks.W["en"]["none"]
    assert none(tasks.expand({"state": "Kot śpi.", "questions": qs})[0]) == [pl, pl]
    assert none(tasks.expand({"state": "The cat sleeps.", "questions": qs})[0]) == [en, pl]
    assert none(tasks.expand({"state": "Kot śpi.", "questions": qs, "lang": "en"})[0]) == [en, en]


@pytest.mark.parametrize("labels", [["none", "p"], {"none": "nothing fits", "p": "a parcel"},
                                    [{"name": "none", "rubric": "nothing fits"}, {"name": "p"}]])
def test_classify_none_next_to_a_label_named_none_is_refused(labels):
    """"none": true adds the label "none"; a label of the request's own named "none" had its rubric replaced by "none
    of the labels above" without a word. It is refused, with what to do; without "none": true, or with multi_label
    (which adds no label), the label is kept as it is."""
    q = {"type": "classify", "labels": labels, "instructions": "Which one?"}
    with pytest.raises(ValueError, match="rename that label, or drop"):
        tasks.expand({"state": "x", "questions": {"c": dict(q, none=True)}})
    for ok in (q, dict(q, none=True, multi_label=True)):
        crit = tasks.expand({"state": "x", "questions": {"c": ok}})[0]["questions"]["c::labels"]["criteria"]
        assert crit == tasks._labels(labels, "c")


@pytest.mark.parametrize("integer", [False, True])
def test_a_number_too_large_for_a_float_is_no_value(integer):
    """400 digits in an extract number / integer field are float inf, and int(inf) raised OverflowError: the request
    got a 500. Such a number is no value, as text that is no number."""
    from basal import tasks
    assert tasks.parse_number("9" * 400, integer=integer) is None
    assert tasks.parse_number("12 345", integer=integer) == 12345


def test_the_typeset_minus_is_a_minus():
    """U+2212, the minus of typeset text, was dropped: "−5" read as 5."""
    assert parse_number("Temperatura: \u22125 stopni") == -5
    assert parse_number("\u22123,5") == -3.5


def test_the_ascii_minus_and_a_plain_number_are_unchanged():
    assert parse_number("-5") == -5 and parse_number("5") == 5


def test_extract_number_after_a_typeset_minus_keeps_its_sign():
    """An extract answer: the span chosen is the same source text "−5" as before, and its value is now -5 (it was 5).
    An ASCII "-" was already read."""
    state = "Stacja: Kraków\nTemperatura: \u22125 °C\nZmiana: -2 °C"
    want = {"temp": ("Temperatura", "\u22125"), "change": ("Zmiana", "-2")}

    def pref(s, o):
        q = s.split("<user>")[-1]
        line_kw, value = want[re.search(r"pola: (\w+)", q).group(1)]
        if "W której linii" in q:
            return 9 if line_kw in o else 1
        return 9 if o == value else 1
    schema = {"type": "object", "properties": {"temp": {"type": "number"}, "change": {"type": "integer"}}}
    x = run(FakeServer(by_text(pref)), {"state": state, "questions": {"x": {"type": "extract", "schema": schema}}})
    x = x["answers"]["x"]
    assert x["fields"]["temp"]["text"] == "\u22125" and x["data"] == {"temp": -5, "change": -2}


def test_extract_field_paths_and_enum_values_keep_their_meaning():
    from basal.calibrate import field_correct, field_gold, task_units
    from basal.tasks import _set_path, enum_keys, expand, field_keys
    dotted = {"type": "object", "properties": {"customer.name": {"type": "string"}, "a": {"type": "string"},
                                                "a.b": {"type": "string"}}}
    keys = field_keys(dotted)
    assert keys == {"customer.name": ("customer.name",), "a": ("a",), "a.b": ("a.b",)}
    data = {}
    for path, value in (("customer.name", "Alice"), ("a", "x"), ("a.b", "y")):
        _set_path(data, keys[path], value)
    assert data == {"customer.name": "Alice", "a": "x", "a.b": "y"}           # not customer -> name, no TypeError
    clash = {"type": "object", "properties": {"customer.name": {"type": "string"},
                                               "customer": {"type": "object", "properties": {"name": {"type": "string"}}}}}
    with pytest.raises(ValueError, match="two fields have the path 'customer.name'"):
        expand({"state": "s", "questions": {"e": {"type": "extract", "schema": clash}}})
    # enum values: 1 and "1" are two options, "__missing__" is a value, not "not stated"
    assert enum_keys([1, "1", "__missing__", "x", True]) == ["1", '"1"', '"__missing__"', "x", "True"]
    assert enum_keys(["low", "high"]) == ["low", "high"]                         # the keys as before
    schema = {"type": "object", "properties": {"v": {"enum": [1, "1", "__missing__"]}}}
    body, _ = expand({"state": "s", "questions": {"e": {"type": "extract", "schema": schema}}})
    assert list(body["questions"]["e::f::v"]["criteria"]) == ["1", '"1"', '"__missing__"', "__missing__"]
    with pytest.raises(ValueError, match="enum values repeat"):
        enum_keys([1, 1])
    assert field_gold("v", "enum", schema["properties"]["v"], "1") == "1"
    assert field_gold("v", "enum", schema["properties"]["v"], 1) == 1
    assert not field_correct("enum", True, 1) and field_correct("enum", 1, 1)
    q = {"type": "extract", "schema": {"type": "object", "properties": {"customer.name": {"type": "string"}}}}
    assert task_units("e", q, {"customer.name": "Alice"}, "Customer: Alice") == [("customer.name", ("string", "Alice"))]


@pytest.mark.parametrize("schema", [None, {}, {"type": "string"}, {"type": "integer"}, {"enum": ["a", "b"]}])
def test_extract_with_a_scalar_or_no_schema_answers_its_root_field(schema):
    """A scalar schema (or none) is one field at the root, answered under the key "" as before field paths were
    tuples; their empty tuple failed the answer's assembly with a ValueError (a 500)."""
    from basal.calibrate import _at
    from basal.tasks import field_keys
    q = {"type": "extract"} if schema is None else {"type": "extract", "schema": schema}
    x = run(FakeServer(by_text(lambda s, o: 1)), {"state": "Invoice FV/12\nTotal: 5", "questions": {"x": q}})
    assert list(x["answers"]["x"]["data"]) == [""] and list(x["answers"]["x"]["fields"]) == [""]
    assert field_keys(schema or {}) == {"": ("",)}
    assert _at({"": 5}, field_keys(schema or {})[""]) == (True, 5)  # basal-calibrate reads the gold at the same key


@pytest.mark.parametrize("schema", [
    lambda n: {"type": "object", "properties": {"k": {"enum": [f"v{i}" for i in range(n)]}}},
    lambda n: {"type": "object", "properties": {"k": {"enum": "ab" * (n // 2)}}},   # (a string: its characters)
    lambda n: {"type": "object", "properties": {f"p{i}": {"type": "boolean"} for i in range(n)}},
], ids=["schema0", "schema1", "schema2"])
def test_a_large_extract_schema_is_read_in_linear_time(schema):
    """An extract question is expanded in Server.admit, on the event loop, before any limit: the enum values and the
    fields are read once each (counting each value's text in the list, and a set of the paths built per field, took
    7-10 s here on 20 000 and froze a server for hours on a 1.2 MB enum). 16 times the schema takes far less than
    16 x 16 times as long (CPU time, tests/cpu_time.py)."""
    from basal.tasks import expand
    from tests.cpu_time import growth

    def read(body):
        try:
            expand(body, 255)
        except ValueError:
            pass  # (a string's repeated characters: refused, 422)
    small, large = ({"state": "s", "questions": {"x": {"type": "extract", "schema": schema(n)}}} for n in (1_250, 20_000))
    ratio = growth(lambda: read(small), lambda: read(large), below=64)
    assert ratio < 64, f"16 x the schema took {ratio:.0f} x as long"


def test_extract_answers_map_back_to_typed_enum_values():
    from basal.tasks import expand, finish
    schema = {"type": "object", "properties": {"v": {"enum": [1, "1", "__missing__"]},
                                                "tags": {"type": "array", "items": {"enum": [1, "1"]}}}}
    body = {"state": "s", "questions": {"e": {"type": "extract", "schema": schema}}}
    expanded, plans = expand(body)
    def out(choice, selected):
        return {"answers": {"e::f::v": {"choice": choice, "confidence": 0.8, "probabilities": {
                    "1": 0.1, '"1"': 0.8, '"__missing__"': 0.05, "__missing__": 0.05}},
                "e::f::tags": {"selected": selected, "probabilities": {"1": 0.9, '"1"': 0.9}, "set_confidence": 0.81}},
                "usage": {}}
    res = finish(out('"1"', ["1", '"1"']), body, plans, {})["answers"]["e"]
    assert res["data"]["v"] == "1" and isinstance(res["data"]["v"], str)
    assert res["data"]["tags"] == [1, "1"]
    res = finish(out('"__missing__"', []), body, plans, {})["answers"]["e"]
    assert res["data"]["v"] == "__missing__"                            # a value, not "not stated"
    assert finish(out("__missing__", []), body, plans, {})["answers"]["e"]["data"]["v"] is None


def test_parse_number_reads_a_polish_thousands_dot_and_stops_at_a_list():
    assert parse_number("2.500 zł", lang="pl") == 2500 and parse_number("-1.234", True, "pl") == -1234
    assert parse_number("2.500", lang="en") == 2.5 and parse_number("3.141") == 3.141   # English: a decimal point
    assert parse_number("2,5 zł", lang="pl") == 2.5 and parse_number("1.234.567", lang="en") == 1234567
    assert parse_number("1, 2, 3") is None and parse_number("Rok 2024, 10 osób") is None    # ", " ends the number
    assert parse_number("1 234,56 zł") == 1234.56 and parse_number("1,234.56") == 1234.56
    from basal.calibrate import task_units
    q = {"type": "extract", "schema": {"type": "object", "properties": {"kwota": {"type": "number"}}}}
    state = "Faktura na kwotę 2.500 zł do zapłaty w ciągu 14 dni."
    assert task_units("e", q, {"kwota": "2.500"}, state) == [("kwota", ("number", 2500))]          # read as served
    assert task_units("e", q, {"kwota": "2.500"}, state, "en") == [("kwota", ("number", 2.5))]


def test_an_engine_that_reads_fewer_options_builds_task_questions_within_them():
    """An engine that reads at most max_codes option codes (Ollama: 20): an extract text field groups the lines of the
    state into at most max_codes - 1 regions and caps its spans the same, so a document of more lines is answered
    within the cap instead of refused for its option count; a rank question's top is checked against the cap before
    any engine work. Before, the lines were grouped only above the prompt format's limit and the request got 422."""
    from basal.prompt import RequestError
    state = "\n".join(f"Line {i}: item {i}" for i in range(7)) + "\nInvoice no: FV/12"  # 8 lines
    widths = []

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "Which line" in q:
            return 9 if "FV/12" in o else 1
        return 9 if o == "FV/12" else 1
    stub = by_text(pref)

    def engine(prompt, ids):
        widths.append(len(ids))
        return stub(prompt, ids)
    srv = FakeServer(engine)
    srv.backend.max_codes, srv.backend.max_codes_reason = 5, "a test cap"
    schema = {"type": "object", "properties": {"number": {"type": "string"}}}
    x = run(srv, {"state": state, "questions": {"x": {"type": "extract", "schema": schema}}})["answers"]["x"]
    assert x["data"] == {"number": "FV/12"} and widths and max(widths) <= 5
    rank_q = {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": list("abcdefgh"), "top": 8}
    entries = srv.entries
    with pytest.raises(RequestError, match="top must be an integer from 0 to 5"):
        run(srv, {"state": "Which letter?", "questions": {"r": rank_q}})
    assert srv.entries == entries  # (refused before its requests ran)


@pytest.mark.parametrize("text,lang,value", [
    ("0.125 kg", "pl", 0.125), ("−0,125 kg", "pl", -0.125), ("2.500", "pl", 2500),
    ("2.500", "en", 2.5), ("FV/2024/11", "pl", None), ("12 2024", "pl", None),
    ("2 kg or 3 kg", "en", None), ("1 234 567,89 zł", "pl", 1234567.89),
])
def test_extract_one_unambiguous_number(text, lang, value):
    assert parse_number(text, lang=lang) == value


def test_sole_header_span_offers_missing_as_second_decision():
    from basal.tasks import span_question, MISSING
    state = "Invoice"
    spans, q = span_question({"regions": [(0,len(state))], "lang": "en", "pre": ""}, "due_date", {}, state, "L0")
    assert spans == [(0, len(state))]
    assert list(q["criteria"]) == ["S0", MISSING]


@pytest.mark.parametrize("q", [{"type": "classify", "labels": ["a", "b"], "max_error": [5, -1]},
                               {"type": "classify", "labels": ["a", "b"], "max_error": True},
                               {"type": "verify", "claims": ["c"], "max_error": "nan"},
                               {"type": "extract", "schema": {"type": "string"}, "max_error": [0.05, 10 ** 400]}])
def test_a_task_max_error_outside_0_1_is_refused(q):
    """A task's max_error of 5 or -1 (or true, "nan", a number beyond a float) was taken, and certified nothing; a
    decision question refuses such a max_error already."""
    with pytest.raises(ValueError, match="max_error must be a number between 0 and 1"):
        tasks.expand({"state": "Invoice 12\nTotal 5 EUR", "questions": {"x": q}})
    ok = dict(q, max_error=[0.01, 0.05])
    assert tasks.expand({"state": "Invoice 12\nTotal 5 EUR", "questions": {"x": ok}})[1]["x"]["risks"] == [0.01, 0.05]


@pytest.mark.parametrize("total, lang, value, ambiguous", [("2.500", "en", 2.5, True), ("2.500", "pl", 2500, True),
                                                           ("2,500", "en", 2500, True), ("2,500.50", "en", 2500.5, False),
                                                           ("120.50", "en", 120.5, False), ("0.500", "pl", 0.5, False)])
def test_a_number_whose_separator_the_language_decided_is_marked_and_not_automated(total, lang, value, ambiguous):
    """"2.500" is 2500 in a Polish question and 2.5 in an English one: the value came back with nothing saying so,
    and could be automated. It is marked "ambiguous_separator" and never automated; an unambiguous number as before."""
    state = f"Invoice no: FV/12\nTotal: {total} EUR"

    def pref(s, o):  # (the line of the total, then exactly its number, in either language's prompt)
        return 9 if o == total else 5 if "Total" in o else 1
    srv = FakeServer(by_text(pref))
    srv.cal = dict(srv.cal or {}, task_thresholds={"extract": {"0.05": 0.1}})
    schema = {"type": "object", "properties": {"total": {"type": "number"}}}
    x = run(srv, {"state": state, "lang": lang, "questions": {"x": {"type": "extract", "schema": schema,
                                                                     "max_error": 0.05}}})["answers"]["x"]
    f = x["fields"]["total"]
    assert x["data"] == {"total": value} and f.get("ambiguous_separator", False) is ambiguous
    assert f["automated"] == {"0.05": not ambiguous}, f


def test_extract_list_item_enum_option_limit_fails_at_admission_and_isolates_per_question():
    """A list-item enum exceeding max_options - 1 fails admission before Round 1 runs (never leaking internal expanded
    keys) and isolates cleanly under errors='per_question'."""
    calls = 0

    def spy(prompt, ids):
        nonlocal calls
        calls += 1
        return [1.0 / len(ids)] * len(ids)

    srv = FakeServer(spy)
    srv.max_options = 10
    bad_extract = {
        "type": "extract",
        "schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"cat": {"type": "string", "enum": [f"c{i}" for i in range(10)]}},
                    },
                }
            },
        },
    }
    body = {"state": "Line one\nLine two", "questions": {"ok": {"type": "noul", "instructions": "Valid?"}, "ex": bad_extract}}
    from basal.prompt import RequestError
    with pytest.raises(RequestError, match=r"question 'ex':.*11 options \(supported: 2\.\.10\)"):
        run(srv, body)
    assert calls == 0

    async def run_serve(req):
        srv.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await srv.queue.get()
                srv.entries += 1
                fut.set_result([srv.probs_for(p, i) for p, i in zip(prompts, ids)])

        w = asyncio.get_running_loop().create_task(worker())
        await asyncio.sleep(0)
        try:
            return await srv.serve(req)
        finally:
            w.cancel()

    out = asyncio.run(run_serve({**body, "errors": "per_question"}))
    assert "ok" in out["answers"] and "noul" in out["answers"]["ok"]
    assert out["answers"]["ex"]["code"] == "INVALID_REQUEST"
    assert "items.cat" in out["answers"]["ex"]["error"]
    assert "::i::" not in out["answers"]["ex"]["error"]
    assert out["usage"]["errors"] == ["ex"]
