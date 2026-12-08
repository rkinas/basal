"""Regression tests for task numeric parsing, leading-sign handling, scale suffixes, and second_round keys."""
import asyncio
import re

import pytest

from basal import tasks
from tests.test_server import FakeServer


# ------------------------------------------------------------------ 1. ASCII plus-minus & double signs in parse_number

@pytest.mark.parametrize("raw", [
    "+-5",
    "+-5%",
    "+- 5%",
    "-+5",
    "-+ 5%",
    "--5",
    "-- 5",
    "++5",
    "++ 5",
    "+-0.5",
    "+-.5",
    "+/-5%",
    "+/- 5%",
    "-/+5%",
    "-/+ 5%",
    "+ / - 5%",
    "- / + 5%",
    "+/- .5",
    "+/-.5",
    "+ - 5",
    "- + 5",
    "- - 5",
    "+ + 5",
    "+\u22125",
    "\u2212+5",
    "\u2212\u22125",
    "\u2212-5",
    "-\u22125",
    "+ \u2212 5",
    "+/\u2212 5%",
    "\u2212/+ 5%",
    "+\u20105",
    "+\u20115",
    "+\u20125",
    "+\uff0d5",
    "\uff0b\uff0d５００",
    "\uff0b\uff0f\uff0d５００",
    "\u2011\u2011500",
    "-\u2011500",
    "\u2011-500",
    "+/\u2011 5%",
    "+/-$5",
    "+/- $5",
    "+/- $ 5",
    "$ +/- 5",
    "+/$ -5",
    "+/$-5",
    "+ $ / - 5",
    "+-$5",
    "+ $-5",
    "$ +-5",
    "$-+5",
    "-$ -5",
    "-$ +5",
    "+ $ - 5",
    "- $ + 5",
    "Tolerance: +/- 5%",
    "Tolerance: +-5%",
    "Tolerance: -/+ 5%",
    "Total: --5",
    "Total: - - 5",
    "+/- \u200b 5%",
    "+\u200b/- 5%",
    "+/\u200b- 5%",
    "\u00b1 -5",
    "- \u00b15",
])
def test_parse_number_rejects_ascii_plus_minus_and_double_signs(raw):
    assert tasks.parse_number(raw, integer=False, lang="en") is None, repr(raw)
    assert tasks.parse_number(raw, integer=True, lang="en") is None, repr(raw)
    assert tasks.parse_number(raw, integer=False, lang="pl") is None, repr(raw)


@pytest.mark.parametrize("state, span", [
    ("Tolerance: +/- 5%", "5%"),
    ("Tolerance: +/- 5%", "+/- 5%"),
    ("Tolerance: +-5%", "5%"),
    ("Tolerance: +-5%", "-5%"),
    ("Tolerance: +- 5%", "5%"),
    ("Tolerance: -/+ 5%", "5%"),
    ("Tolerance: -/+ 5%", "-/+ 5%"),
    ("Tolerance: + / - 5%", "5%"),
    ("Tolerance: + / - 5%", "- 5%"),
    ("Tolerance: + / - 5%", "/ - 5%"),
    ("Tolerance: - / + 5%", "5%"),
    ("Tolerance: - / + 5%", "+ 5%"),
    ("Tolerance: - / + 5%", "/ + 5%"),
    ("Total: --5", "5"),
    ("Total: --5", "-5"),
    ("Total: - - 5", "5"),
    ("Total: - - 5", "- 5"),
    ("Total: -+5", "5"),
    ("Total: -+5", "+5"),
    ("Total: ++5", "5"),
    ("Total: + - 5", "5"),
    ("Total: + - 5", "- 5"),
    ("Total: +\u22125", "5"),
    ("Total: +/\u2011 5%", "5%"),
    ("Total: +/- $5", "$5"),
    ("Total: +/- $5", "5"),
    ("Total: +/-$5", "$5"),
    ("Total: +/-$5", "5"),
    ("Total: + $ - 5", "5"),
    ("Total: + $ - 5", "- 5"),
    ("Total: + $ - 5", "$ - 5"),
    ("Total: + $-5", "$-5"),
    ("Total: - $ - 5", "$ - 5"),
    ("Total: - $-5", "$-5"),
    ("Total: + / $ - 5", "/ $ - 5"),
    ("Total: + / $ - 5", "$ - 5"),
    ("Total: + / $ - 5", "- 5"),
    ("Total: + / $ - 5", "5"),
    ("Total: + / $-5", "/ $-5"),
    ("Total: + / $-5", "$-5"),
    ("Total: - / $ + 5", "/ $ + 5"),
    ("Total: - / $ + 5", "$ + 5"),
    ("Total: + / \u20ac - 5", "/ \u20ac - 5"),
    ("Total: + / \u20ac - 5", "\u20ac - 5"),
    ("Total: + / \u00a3 - 5", "/ \u00a3 - 5"),
    ("Total: + / \u00a5 - 5", "\u00a5 - 5"),
    ("Total: + / \u200b $ \u200b - 5", "/ \u200b $ \u200b - 5"),
    ("Total: + / \u200b $ \u200b - 5", "$ \u200b - 5"),
    ("Total: -$ -5", "5"),
    ("Total: -$ -5", "-5"),
    ("Total: \u00b1 5%", "5%"),
    ("Total: \u00b1 $ - 5", "$ - 5"),
    ("Total: \u00b1 / $ - 5", "/ $ - 5"),
    ("Total: \u00b1 / $ - 5", "$ - 5"),
    ("10 +/- 5", "5"),
    ("10 \u00b1 5", "5"),
    ("10 + / $ - 5", "/ $ - 5"),
    ("10 + / $ - 5", "$ - 5"),
    ("10 + $ - 5", "$ - 5"),
    ("10 + $ / - 5", "$ / - 5"),
])
def test_with_leading_sign_preserves_compound_sign_so_parse_number_returns_none(state, span):
    s0 = state.rindex(span)
    combined = tasks._with_leading_sign(state, s0, span)
    assert tasks.parse_number(combined, lang="en") is None, (state, span, repr(combined))
    assert tasks.parse_number(combined, lang="pl") is None, (state, span, repr(combined))


@pytest.mark.parametrize("state", [
    "Tolerance: +/- 5%",
    "Tolerance: +-5%",
    "Tolerance: +- 5%",
    "Tolerance: -/+ 5%",
    "Tolerance: + / - 5%",
    "Total: --5",
    "Total: - - 5",
    "Total: -+5",
    "Total: ++5",
    "Total: +\u22125",
    "Total: +/- $5",
    "Total: + / $ - 5",
    "Total: + / $-5",
    "Total: - / $ + 5",
    "Total: + $ - 5",
    "Total: + $-5",
    "Total: + $ / - 5",
    "Total: + / \u20ac - 5",
])
def test_all_span_candidates_on_compound_sign_line_never_parse(state):
    cands = tasks.span_candidates(state, 0, len(state))
    assert cands
    for s, e in cands:
        span = state[s:e]
        combined = tasks._with_leading_sign(state, s, span)
        assert tasks.parse_number(combined, lang="en") is None, (state, repr(span), repr(combined))


@pytest.mark.parametrize("text, lang, want", [
    ("Item - 5", "en", 5),
    ("10-20", "en", None),
    ("-5", "en", -5),
    ("Items:\n- 5", "en", 5),
    ("Items:\n-5", "en", -5),
    ("Cena \u2013 500 zł", "pl", 500),
    ("Total: - 5", "en", -5),
    ("Total: $-500", "en", -500),
    ("Total: $ - 500", "en", -500),
    ("Total: -$500", "en", -500),
    ("Total: - $ 500", "en", -500),
    ("N/A - 5", "en", 5),
    ("A/-5", "en", -5),
    ("Grade A+: 5", "en", 5),
    ("Profit/Loss: -5", "en", -5),
    ("FV-500", "en", None),
])
def test_normal_prose_ranges_bullets_and_unary_signs_preserved(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want


@pytest.mark.parametrize("state, span, want", [
    ("Item - 5", "5", 5),
    ("Item - 5", "- 5", 5),
    ("10-20", "20", 20),
    ("Items:\n- 5", "5", 5),
    ("Items:\n- 5", "- 5", 5),
    ("Items:\n-5", "5", -5),
    ("10$ - 20$", "20$", 20),
    ("10 - $5", "$5", 5),
    ("Total: $ - 5", "$ - 5", -5),
    ("Total: $-5", "$-5", -5),
    ("Total: -$5", "$5", -5),
    ("Total: A/$-5", "/$-5", -5),
    ("Total: A/$-5", "$-5", -5),
    ("FV-500", "500", 500),
])
def test_with_leading_sign_preserves_normal_prose_ranges_and_bullets(state, span, want):
    s0 = state.rindex(span)
    got = tasks._with_leading_sign(state, s0, span)
    assert tasks.parse_number(got, lang="en") == want


# ------------------------------------------------------------------ 2. Unicode hyphens & fullwidth minus

@pytest.mark.parametrize("raw, lang, want", [
    ("\u2010500", "en", -500),
    ("\u2011500", "en", -500),
    ("\u2012500", "en", -500),
    ("\uff0d500", "en", -500),
    ("\uff0d５００", "en", -500),
    ("Total: \u2010500", "en", -500),
    ("Total: \u2011500", "en", -500),
    ("Total: \u2012500", "en", -500),
    ("Total: \uff0d５００", "en", -500),
    ("Total: \u2010 500", "en", -500),
    ("Total: \u2011 500", "en", -500),
    ("Total: \u2012 500", "en", -500),
    ("Total: \uff0d 500", "en", -500),
    ("Total: \uff0d\u3000５００", "en", -500),
    ("\u2011$500", "en", -500),
    ("$\u2011500", "en", -500),
    ("Total: $ \u2011 500", "en", -500),
    ("Total: \u2011 $ 500", "en", -500),
    ("\uff0d$500", "en", -500),
    ("\u2011.5", "en", -0.5),
    ("\uff0d５００.２５", "en", -500.25),
    ("\u2011500,50 zł", "pl", -500.5),
    ("Items:\n\u2010500", "en", -500),
    ("Items:\n\u2011500", "en", -500),
    ("Items:\n\u2012500", "en", -500),
    ("Items:\n\uff0d５００", "en", -500),
    # Spaced list bullets and prose dashes stay positive (same rules as ASCII "-" and en-dash)
    ("Items:\n\u2010 500", "en", 500),
    ("Items:\n\u2011 500", "en", 500),
    ("Items:\n\u2012 500", "en", 500),
    ("Items:\n\uff0d 500", "en", 500),
    ("Cena \u2011 500 zł", "pl", 500),
    ("Cena \u2012 500 zł", "pl", 500),
    # Hyphenated code stays None
    ("FV\u2011500", "en", None),
])
def test_parse_number_unicode_hyphens_and_fullwidth_minus(raw, lang, want):
    assert tasks.parse_number(raw, lang=lang) == want


@pytest.mark.parametrize("bad", [
    "\u2010\u200b500",
    "\u2011\u200e500",
    "\u2012\u200f500",
    "\uff0d\u200b500",
    "\uff0d\u200e５００",
    "Total: \u2011\u200b$500",
    "Total: \u2011$\u200b500",
])
def test_parse_number_rejects_cf_after_unicode_hyphens_and_fullwidth_minus(bad):
    assert tasks.parse_number(bad, lang="en") is None, repr(bad)


@pytest.mark.parametrize("state, span, want", [
    ("Total: \u2010500", "500", -500),
    ("Total: \u2011500", "500", -500),
    ("Total: \u2012500", "500", -500),
    ("Total: \uff0d５００", "５００", -500),
    ("Total: \u2011 500", "500", -500),
    ("Total: \u2011 500", "\u2011 500", -500),
    ("Total: \uff0d ５００", "５００", -500),
    ("Total: \uff0d ５００", "\uff0d ５００", -500),
    ("Items:\n\u2011 500", "500", 500),
    ("Items:\n\u2011 500", "\u2011 500", 500),
    ("18° \u2011 22°", "22°", 22),
    ("18° \u2011 22°", "\u2011 22°", 22),
    ("FV\u2011500", "500", 500),
    ("Total: \u2011 \u200b 500", "500", None),
])
def test_with_leading_sign_unicode_hyphens_and_fullwidth_minus(state, span, want):
    s0 = state.rindex(span)
    got = tasks._with_leading_sign(state, s0, span)
    assert tasks.parse_number(got, lang="en") == want


# ------------------------------------------------------------------ 3. Financial scale suffixes bn / mn / trn

@pytest.mark.parametrize("raw", [
    "$5bn",
    "$5BN",
    "$5Bn",
    "5 bn",
    "5 BN",
    "2.5 mn EUR",
    "2.5 MN",
    "5 trn USD",
    "5 TRN",
    "10bn.",
    "10mn.",
    "10trn.",
    "10bn. revenue",
    "€3.2mn",
    "€3.2MN",
    "£1.5bn/yr",
    "5\u00a0bn",
    "5\u202fmn",
    "-5bn",
    "$5bn,",
    "$5bn)",
    "5 trn.",
])
def test_parse_number_rejects_financial_scale_suffixes(raw):
    assert tasks.parse_number(raw, integer=False, lang="en") is None, repr(raw)
    assert tasks.parse_number(raw, integer=True, lang="en") is None, repr(raw)
    assert tasks.parse_number(raw, integer=False, lang="pl") is None, repr(raw)


@pytest.mark.parametrize("raw, lang, want", [
    ("5 bnb", "en", 5),
    ("5 bnk", "en", 5),
    ("5 mnemonic", "en", 5),
    ("5 mniejszy", "pl", 5),
    ("5 mnóstwo", "pl", 5),
    ("5 mną", "pl", 5),
    ("5 trna", "en", 5),
    ("5 bn_code", "en", 5),
    ("5 mn_id", "en", 5),
    ("5 trn_x", "en", 5),
    ("5 m", "en", 5),
    ("5 min", "en", 5),
    ("5 ms", "en", 5),
    ("5 mm", "en", 5),
    ("5 mg", "en", 5),
    ("5 ml", "en", 5),
    ("5 t", "pl", 5),
    ("5 TB", "en", 5),
    ("5 MB", "en", 5),
    ("5 GB", "en", 5),
])
def test_parse_number_scale_suffix_word_boundary_preserves_other_words_and_units(raw, lang, want):
    assert tasks.parse_number(raw, lang=lang) == want


# ------------------------------------------------------------------ 4. second_round drops legacy facts key

def test_second_round_does_not_preserve_facts_key():
    body = {
        "state": "Total: 120 EUR",
        "lang": "en",
        "facts": "auto",
        "think": "off",
        "early_exit": False,
        "questions": {"ext": {"type": "extract", "schema": {"type": "object", "properties": {"total": {"type": "string"}}}}},
    }
    _, plans = tasks.expand(body)
    r1 = {"answers": {"ext::f::total": {"choice": "L0", "confidence": 0.9, "probabilities": {"L0": 0.9, "__missing__": 0.1}}}}
    r2 = tasks.second_round(r1, body, plans)
    assert r2 is not None
    assert "facts" not in r2
    assert r2["state"] == body["state"]
    assert r2["lang"] == "en"
    assert r2["think"] == "off"
    assert r2["early_exit"] is False


# ------------------------------------------------------------------ 5. Full expand -> second_round -> finish pipeline

def _by_option_text(pref):
    def f(prompt, ids):
        s = "".join(map(chr, prompt))
        opts = re.findall(r"^[A-Z]\. (.*)$", s, re.M)[-len(ids):]
        w = [pref(s, o) for o in opts]
        return [x / sum(w) for x in w]
    return f


def _run_extract(state, target_span, kind="number"):
    def pref(s, o):
        q = s.split("<user>")[-1]
        if "Which line" in q:
            return 9 if o != "Not stated in the document" else 1
        return 9 if o == target_span else 1

    srv = FakeServer(_by_option_text(pref))
    srv.cal = {"task_thresholds": {"extract": {"0.05": 0.1}}}
    return asyncio.run(srv._run({
        "state": state,
        "lang": "en",
        "questions": {"x": {"type": "extract", "schema": {"type": kind}, "max_error": [0.05]}},
    }))["answers"]["x"]["fields"][""]


@pytest.mark.parametrize("state, target_span", [
    ("Tolerance: +/- 5%", "+/- 5%"),
    ("Tolerance: +/- 5%", "5%"),
    ("Tolerance: +-5%", "+-5%"),
    ("Tolerance: -/+ 5%", "5%"),
    ("Tolerance: + / - 5%", "+ / - 5%"),
    ("Tolerance: + / - 5%", "5%"),
    ("Total: --5", "--5"),
    ("Revenue: $5bn", "$5bn"),
    ("Revenue: 2.5 mn EUR", "2.5 mn EUR"),
    ("Revenue: 5 trn USD", "5 trn USD"),
    ("Revenue: €3.2mn", "€3.2mn"),
    ("Revenue: 10bn.", "10bn."),
])
def test_extract_pipeline_disables_automation_for_compound_signs_and_scale_suffixes(state, target_span):
    field = _run_extract(state, target_span)
    assert field["text"] == target_span
    assert field["value"] is None
    assert field["error"] == "not a number"
    assert field["automated"]["0.05"] is False


@pytest.mark.parametrize("state, target_span", [
    ("Tolerance: + / - 5%", "- 5%"),
    ("Tolerance: + / - 5%", "/ - 5%"),
    ("Tolerance: + / - 5%", "5%"),
    ("Total: + - 5", "- 5"),
    ("Total: - - 5", "- 5"),
    ("Total: + / $ - 5", "/ $ - 5"),
    ("Total: + / $ - 5", "$ - 5"),
    ("Total: + / $-5", "/ $-5"),
    ("Total: + / $-5", "$-5"),
])
def test_extract_second_round_full_candidates_disable_automation_on_subspans(state, target_span):
    body = {
        "state": state,
        "lang": "en",
        "questions": {"x": {"type": "extract", "schema": {"type": "number"}, "max_error": [0.05]}},
    }
    _, plans = tasks.expand(body)
    r1 = {
        "answers": {"x::f::": {"choice": "L0", "confidence": 0.95, "probabilities": {"L0": 0.95, "__missing__": 0.05}}},
        "usage": {},
    }
    r2_req = tasks.second_round(r1, body, plans)
    assert r2_req is not None
    crit = r2_req["questions"]["x::s::"]["criteria"]
    choice = next(k for k, v in crit.items() if v == target_span)
    r2_answers = {"x::s::": {"choice": choice, "confidence": 0.95, "probabilities": {"__missing__": 0.05}}}
    cal = {"task_thresholds": {"extract": {"0.05": 0.1}}}
    field = tasks.finish(r1, body, plans, cal, second=r2_answers)["answers"]["x"]["fields"][""]
    assert field["text"] == target_span
    assert field["value"] is None
    assert field["error"] == "not a number"
    assert field["automated"]["0.05"] is False


@pytest.mark.parametrize("state, target_span, want", [
    ("Balance: \u2011500", "\u2011500", -500),
    ("Balance: \u2010500", "\u2010500", -500),
    ("Balance: \u2012500", "\u2012500", -500),
    ("Balance: \uff0d５００", "\uff0d５００", -500),
    ("Balance: \u2011 500", "500", -500),
    ("Balance: \uff0d ５００", "５００", -500),
])
def test_extract_pipeline_preserves_negative_sign_for_unicode_hyphens_and_fullwidth_minus(state, target_span, want):
    field = _run_extract(state, target_span)
    assert field["text"] == target_span
    assert field["value"] == want
    assert "error" not in field
    assert field["automated"]["0.05"] is True


def test_extract_direct_expand_second_round_finish_for_list_and_scalar():
    state = "Tolerance: +/- 5%\nRevenue: $5bn\nBalance: \u2011500"
    schema = {
        "type": "object",
        "properties": {
            "tol": {"type": "number"},
            "rev": {"type": "number"},
            "bal": {"type": "integer"},
        },
    }
    body = {
        "state": state,
        "lang": "en",
        "questions": {"x": {"type": "extract", "schema": schema, "max_error": [0.05]}},
    }
    _, plans = tasks.expand(body)
    r1 = {
        "answers": {
            "x::f::tol": {"choice": "L0", "confidence": 0.95, "probabilities": {"L0": 0.95, "__missing__": 0.05}},
            "x::f::rev": {"choice": "L1", "confidence": 0.95, "probabilities": {"L1": 0.95, "__missing__": 0.05}},
            "x::f::bal": {"choice": "L2", "confidence": 0.95, "probabilities": {"L2": 0.95, "__missing__": 0.05}},
        },
        "usage": {},
    }
    r2_req = tasks.second_round(r1, body, plans)
    assert r2_req is not None

    def pick_key(q_key, want_text):
        crit = r2_req["questions"][q_key]["criteria"]
        return next(k for k, v in crit.items() if v == want_text)

    r2_answers = {
        "x::s::tol": {"choice": pick_key("x::s::tol", "5%"), "confidence": 0.95, "probabilities": {"__missing__": 0.05}},
        "x::s::rev": {"choice": pick_key("x::s::rev", "$5bn"), "confidence": 0.95, "probabilities": {"__missing__": 0.05}},
        "x::s::bal": {"choice": pick_key("x::s::bal", "\u2011500"), "confidence": 0.95, "probabilities": {"__missing__": 0.05}},
    }
    cal = {"task_thresholds": {"extract": {"0.05": 0.1}}}
    res = tasks.finish(r1, body, plans, cal, second=r2_answers)["answers"]["x"]
    assert res["data"] == {"tol": None, "rev": None, "bal": -500}
    assert res["fields"]["tol"]["automated"]["0.05"] is False
    assert res["fields"]["tol"]["error"] == "not a number"
    assert res["fields"]["rev"]["automated"]["0.05"] is False
    assert res["fields"]["rev"]["error"] == "not a number"
    assert res["fields"]["bal"]["automated"]["0.05"] is True
    assert "error" not in res["fields"]["bal"]


def test_extract_list_items_compound_sign_scale_and_unicode_minus():
    state = "Item A | +/- 5%\nItem B | $5bn\nItem C | \u2011500"
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object", "properties": {"val": {"type": "number"}}},
            }
        },
    }
    body = {"state": state, "lang": "en", "questions": {"x": {"type": "extract", "schema": schema}}}
    _, plans = tasks.expand(body)
    r1 = {
        "answers": {
            "x::l::0::0": {"noul": 0.95},
            "x::l::0::1": {"noul": 0.95},
            "x::l::0::2": {"noul": 0.95},
        },
        "usage": {},
    }
    r2_req = tasks.second_round(r1, body, plans)
    assert r2_req is not None

    def pick_key(q_key, want_text):
        crit = r2_req["questions"][q_key]["criteria"]
        return next(k for k, v in crit.items() if v == want_text)

    r2_answers = {
        "x::i::0::0::0": {"choice": pick_key("x::i::0::0::0", "5%"), "confidence": 0.95, "probabilities": {"__missing__": 0.05}},
        "x::i::0::1::0": {"choice": pick_key("x::i::0::1::0", "$5bn"), "confidence": 0.95, "probabilities": {"__missing__": 0.05}},
        "x::i::0::2::0": {"choice": pick_key("x::i::0::2::0", "\u2011500"), "confidence": 0.95, "probabilities": {"__missing__": 0.05}},
    }
    res = tasks.finish(r1, body, plans, {}, second=r2_answers)["answers"]["x"]
    assert res["data"]["rows"] == [{"val": None}, {"val": None}, {"val": -500}]
    items = res["fields"]["rows"]["items"]
    assert items[0]["fields"]["val"]["error"] == "not a number"
    assert items[1]["fields"]["val"]["error"] == "not a number"
    assert "error" not in items[2]["fields"]["val"]

