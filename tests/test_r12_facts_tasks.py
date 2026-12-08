"""Regression tests for task extraction edge cases."""
import asyncio
import time

import pytest

from basal import tasks
from tests.test_server import FakeServer
from tests.test_tasks import by_text


# ----------------------------------------- 7. basal/tasks: Unicode Zs whitespace with unary signs

@pytest.mark.parametrize("ws", [
    "\u0020", "\u00a0", "\u1680", "\u2000", "\u2001", "\u2002", "\u2003",
    "\u2004", "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a",
    "\u202f", "\u205f", "\u3000",
])
def test_parse_number_unicode_horizontal_spaces_between_sign_and_operand(ws):
    assert tasks.parse_number(f"\u2212{ws}5") == -5
    assert tasks.parse_number(f"Total: -{ws}5") == -5
    assert tasks.parse_number(f"Total: \u2013{ws}5") == -5
    assert tasks.parse_number(f"Total: -{ws}${ws}5") == -5
    assert tasks.parse_number(f"1{ws}000") == 1000
    assert tasks.parse_number(f"1{ws}000,50 zł", lang="pl") == 1000.5
    # Existing list-marker and prose-dash rules are preserved
    assert tasks.parse_number(f"-{ws}5 sztuk") == 5
    assert tasks.parse_number(f"Items:\n-{ws}5 kg") == 5
    assert tasks.parse_number(f"Cena \u2013{ws}500 zł") == 500
    # _with_leading_sign also handles Unicode Zs spaces
    assert tasks._with_leading_sign(f"Total: \u2212{ws}5", 9, "5") == "-5"
    assert tasks._with_leading_sign(f"Total: -{ws}5", 7, f"-{ws}5") == "-5"


def test_parse_number_preserves_linebreak_and_rejects_unconsumed_format_space_minus():
    assert tasks.parse_number("Items:\n- 5 kg") == 5
    assert tasks.parse_number("Items:\n-5 kg") == -5
    assert tasks.parse_number("Items:\n\u2212 5 kg") == -5
    assert tasks.parse_number("\ufeff-5") == -5
    for bad in (
        "\u2212\u200b5",
        "-\u200b5",
        "Total: -\u200b5",
        "\u2013\u200b5",
        "Total: -$\u200b5",
        "Total: -\u200b$5",
        "-\u20605",
    ):
        assert tasks.parse_number(bad) is None, repr(bad)


def test_extract_pipeline_unicode_thin_space_minus_preserves_sign():
    state = "Total: \u2212\u20095"

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "Which line" in q:
            return 9 if "Total:" in o else 1
        return 9 if o == "\u2212\u20095" else 1

    srv = FakeServer(by_text(pref))
    srv.cal = {"task_thresholds": {"extract": {"0.05": 0.1}}}
    ans = asyncio.run(srv._run({
        "state": state, "lang": "en",
        "questions": {"x": {"type": "extract", "schema": {"type": "number"}, "max_error": [0.05]}},
    }))["answers"]["x"]
    field = ans["fields"][""]
    assert field["text"] == "\u2212\u20095"
    assert field["value"] == -5
    assert field["automated"]["0.05"] is True


# ----------------------------------------- 8. basal/tasks: vulgar fractions, division slash, subscripts

@pytest.mark.parametrize("raw", [
    "½ × 100 zł",
    "¼ + 3",
    "100 + ½",
    "100 zł × ¾",
    "⅓ of 90",
    "100 - ⅛",
    "⅟2 + 10",
    "↉ + 5",
    "¹⁄₂ × 100 zł",
    "¹\u2215₂ + 10",
    "100 + ¹/₂",
    "\u0d74 + 10",
    "¹\u22152",
    "1\u2215₂",
    "3 ¹\u2215₂",
    "¹/2",
    "1/₂",
    "¹ / 2",
    "1 / ₂",
    "3 ¹/₂",
    "10₂",
    "₂10",
    "10₀",
    "10₉",
    "3\u22154",
    "1 \u2215 ₂",
    "¹ \u2215 2",
    "10\u207b\u00b2",
    "2\u207b\u00b9",
    "10\u207a\u00b3",
])
def test_parse_number_rejects_vulgar_fractions_division_slash_and_subscripts(raw):
    assert tasks.parse_number(raw, integer=False, lang="en") is None
    assert tasks.parse_number(raw, integer=True, lang="en") is None
    assert tasks.parse_number(raw, integer=False, lang="pl") is None


@pytest.mark.parametrize("raw, want", [
    ("10 m²", 10),
    ("100 m³", 100),
    ("10 m²/s", 10),
    ("100 kg/m³", 100),
    ("10 m\u207b\u00b2", 10),
    ("5 kg\u22c5m\u207b\u00b2", 5),
    ("10 CO₂", 10),
    ("5 H₂O", 5),
    ("100 km/h", 100),
    ("50 zł/szt.", 50),
])
def test_parse_number_preserves_units_with_super_subscripts_and_ascii_slash(raw, want):
    assert tasks.parse_number(raw, integer=True, lang="en") == want
    assert tasks.parse_number(raw, integer=False, lang="en") == want


def test_extract_pipeline_vulgar_fraction_composite_disables_automation():
    state = "Price: ½ × 100 zł"

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "Which line" in q:
            return 9 if "Price:" in o else 1
        return 9 if o == "½ × 100 zł" else 1

    srv = FakeServer(by_text(pref))
    srv.cal = {"task_thresholds": {"extract": {"0.05": 0.1}}}
    ans = asyncio.run(srv._run({
        "state": state, "lang": "en",
        "questions": {"x": {"type": "extract", "schema": {"type": "number"}, "max_error": [0.05]}},
    }))["answers"]["x"]
    field = ans["fields"][""]
    assert field["text"] == "½ × 100 zł"
    assert field["value"] is None
    assert field["error"] == "not a number"
    assert field["automated"]["0.05"] is False


# ----------------------------------------- 9. basal/tasks: schema validation (_consts null & non-dict properties)

def test_extract_consts_filters_null_in_oneof_and_anyof():
    for kw in ("oneOf", "anyOf"):
        body, _ = tasks.expand({
            "state": "Status: a", "lang": "en",
            "questions": {"x": {"type": "extract", "schema": {
                "type": "object",
                "properties": {"k": {kw: [{"const": "a", "description": "alpha"}, {"const": None}]}},
            }}},
        })
        crit = body["questions"]["x::f::k"]["criteria"]
        assert list(crit) == ["a", "__missing__"]
        assert "None" not in crit

        # Falsy non-null constants remain valid
        assert tasks._consts({kw: [{"const": 0}, {"const": False}, {"const": ""}, {"const": None}]}) == [
            (0, None), (False, None), ("", None),
        ]

        # Null-only oneOf/anyOf is rejected like enum: [null]
        with pytest.raises(ValueError, match="non-empty list"):
            tasks.leaves({"type": "object", "properties": {"k": {kw: [{"const": None}]}}})
        with pytest.raises(ValueError, match="non-empty list"):
            tasks.leaves({"type": "array", "items": {kw: [{"const": None}]}})


@pytest.mark.parametrize("bad_props", [
    ["a", "b"],
    "name",
    123,
    True,
])
def test_extract_leaves_rejects_non_dict_properties_with_value_error(bad_props):
    with pytest.raises(ValueError, match="properties must be an object"):
        tasks.leaves({"type": "object", "properties": bad_props})
    with pytest.raises(ValueError, match="properties must be an object"):
        tasks.leaves({"type": "object", "properties": {"nested": {"type": "object", "properties": bad_props}}})
    with pytest.raises(ValueError, match="properties must be an object"):
        tasks.leaves({"type": "array", "items": {"type": "object", "properties": bad_props}})


# ----------------------------------------- 11. basal/tasks: second_round media/images/detail preservation

def test_second_round_preserves_media_images_and_detail():
    media_payload = [{"type": "audio", "data": "AA=="}]
    images_payload = ["data:image/png;base64,iVBORw0KGgo="]
    body = {
        "state": "Total: 120 EUR\nItem A | 50 EUR",
        "lang": "en",
        "think": "off",
        "early_exit": False,
        "media": media_payload,
        "images": images_payload,
        "detail": "high",
        "questions": {
            "ext": {
                "type": "extract",
                "schema": {
                    "type": "object",
                    "properties": {
                        "total": {"type": "string"},
                        "rows": {
                            "type": "array",
                            "items": {"type": "object", "properties": {"name": {"type": "string"}}},
                        },
                    },
                },
            },
        },
    }
    _, plans = tasks.expand(body)
    round1_out = {
        "answers": {
            "ext::f::total": {"choice": "L0", "confidence": 0.9, "probabilities": {"L0": 0.9, "__missing__": 0.1}},
            "ext::l::1::0": {"noul": 0.1},
            "ext::l::1::1": {"noul": 0.9},
        }
    }
    r2 = tasks.second_round(round1_out, body, plans)
    assert r2 is not None
    assert r2["media"] == media_payload
    assert "images" not in r2
    assert r2["detail"] == "high"
    assert r2["state"] == body["state"]
    assert r2["lang"] == "en"
    assert r2["think"] == "off"
    assert r2["early_exit"] is False
    assert "ext::s::total" in r2["questions"]
    assert "ext::i::1::0::0" in r2["questions"]

    body_images_only = {k: v for k, v in body.items() if k != "media"}
    _, plans_img = tasks.expand(body_images_only)
    r2_img = tasks.second_round(round1_out, body_images_only, plans_img)
    assert r2_img is not None
    assert r2_img["images"] == images_payload
    assert r2_img["detail"] == "high"


# ----------------------------------------- 12. basal/tasks: linear-time super/subscripts, subscript signs, half-digits

def test_parse_number_super_subscript_linear_time():
    for n in (30_000, 50_000):
        payload = "²" * n + " 5"
        t0 = time.perf_counter()
        got = tasks.parse_number(payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert got is None
        assert elapsed_ms < 50.0, f"n={n} took {elapsed_ms:.2f}ms"


@pytest.mark.parametrize("raw", [
    "10\u208b\u2082",
    "10\u208a\u2082",
    "\u208b10",
    "\u208a10",
    "\u208b 10",
    "10\u208b",
    "\u0f2b + 10",
    "\u0f2c + 5",
    "\u0f33 + 10",
    "10²",
    "² × 100 zł",
    "100 + ²",
    "100 + ₂",
    "10 + ¹/²",
    "10 + ₁/₂",
    "1/₂",
    "10 m²/₂",
])
def test_parse_number_rejects_subscript_signs_standalone_super_sub_and_half_digits(raw):
    assert tasks.parse_number(raw, integer=False, lang="en") is None
    assert tasks.parse_number(raw, integer=True, lang="en") is None
    assert tasks.parse_number(raw, integer=False, lang="pl") is None


@pytest.mark.parametrize("raw, want", [
    ("10 m²", 10),
    ("10 m\u207b²", 10),
    ("10 m²/s", 10),
    ("10 m²/s²", 10),
    ("5 kg\u22c5m\u207b²", 5),
    ("10 cm³", 10),
    ("CO₂: 400 ppm", 400),
    ("H₂O: 10 ml", 10),
    ("U₂₃₅: 10 g", 10),
])
def test_parse_number_allows_letter_attached_units_and_chemical_formulas(raw, want):
    assert tasks.parse_number(raw, integer=True, lang="en") == want
    assert tasks.parse_number(raw, integer=False, lang="en") == want


# ----------------------------------------- 13. basal/tasks: Unicode Cf format/bidi marks & leading sign guard

@pytest.mark.parametrize("bad", [
    "-\u200e500",
    "\u2212\u200e500",
    "-\u200f500",
    "\u2212\xad500",
    "\u2212\u2066500\u2069",
    "-\u200b \u200b5",
    "\u2212\u200b \u200b5",
    "+\u200e500",
    "\u2013\u200f500",
    "\u00b1\u200e500",
    "\u2213\u200e500",
    "Total: - \u200b $ \u200e 5",
    "Total: $- \u200b5",
])
def test_parse_number_rejects_cf_between_sign_and_digits(bad):
    assert tasks.parse_number(bad) is None, repr(bad)


def test_parse_number_keeps_leading_bom_before_sign():
    assert tasks.parse_number("\ufeff-5") == -5
    assert tasks.parse_number("\ufeff- 5 sztuk") == 5


@pytest.mark.parametrize("state, span", [
    ("Total: \u2212 \u200b500", "\u200b500"),
    ("Total: - \u200b500", "\u200b500"),
    ("Total: - \u200b 500", "500"),
    ("Total: \u2212 \u200e500", "\u200e500"),
])
def test_with_leading_sign_and_extract_pipeline_reject_intervening_cf(state, span):
    s0 = state.rindex(span)
    combined = tasks._with_leading_sign(state, s0, span)
    assert tasks.parse_number(combined) is None, (state, repr(combined))

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "Which line" in q:
            return 9 if "Total:" in o else 1
        return 9 if o == span else 1

    srv = FakeServer(by_text(pref))
    srv.cal = {"task_thresholds": {"extract": {"0.05": 0.1}}}
    ans = asyncio.run(srv._run({
        "state": state, "lang": "en",
        "questions": {"x": {"type": "extract", "schema": {"type": "number"}, "max_error": [0.05]}},
    }))["answers"]["x"]
    field = ans["fields"][""]
    assert field["value"] is None
    assert field["error"] == "not a number"
    assert field["automated"]["0.05"] is False


# ----------------------------------------- 14. basal/tasks: falsy non-dict items/schema & nullable const unions

@pytest.mark.parametrize("bad_items", [[], False, "", 0, ["a"], 123])
def test_extract_rejects_falsy_and_truthy_non_dict_items(bad_items):
    with pytest.raises(ValueError, match="items must be one schema"):
        tasks.leaves({"type": "array", "items": bad_items})
    with pytest.raises(ValueError, match="items must be one schema"):
        tasks.item_fields({"type": "array", "items": bad_items}, "rows")


@pytest.mark.parametrize("bad_schema", [[], False, "", 0, ["a"], "string", 123])
def test_expand_rejects_falsy_and_truthy_non_dict_schema_while_keeping_omitted_and_none(bad_schema):
    with pytest.raises(ValueError, match="schema at 'root' must be an object"):
        tasks.expand({"state": "Hello", "lang": "en", "questions": {"x": {"type": "extract", "schema": bad_schema}}})

    for q in ({"type": "extract"}, {"type": "extract", "schema": None}):
        expanded, plans = tasks.expand({"state": "Hello", "lang": "en", "questions": {"x": q}})
        assert "x::f::" in expanded["questions"]
        assert plans["x"]["keys"] == {"": ("",)}


def test_extract_consts_supports_nullable_type_null_unions():
    for kw in ("anyOf", "oneOf"):
        spec = {kw: [{"const": "a", "description": "alpha"}, {"type": "null"}]}
        assert tasks._consts(spec) == [("a", "alpha")]
        assert [(p, k) for p, k, _ in tasks.leaves(spec)] == [("", "enum")]
        assert [(p, k) for p, k, _ in tasks.leaves({"type": "array", "items": spec})] == [("", "enum_list")]

        expanded, _ = tasks.expand({
            "state": "Status: a", "lang": "en",
            "questions": {"x": {"type": "extract", "schema": {"type": "object", "properties": {"k": spec}}}},
        })
        assert list(expanded["questions"]["x::f::k"]["criteria"]) == ["a", "__missing__"]

        for empty_union in ([{kw: [{"type": "null"}]}], [{kw: [{"const": None}, {"type": "null"}]}]):
            with pytest.raises(ValueError, match="non-empty list"):
                tasks.leaves({"type": "object", "properties": {"k": empty_union[0]}})


# ----------------------------------------- 15. basal/tasks: interleaved Cf and horizontal whitespace candidates

@pytest.mark.parametrize("state", [
    "Total: - \u200b 500",
    "Total: \u2212 \u200b 500",
    "Total: - \u200e 500",
    "Total: \u2212 \u200b \u200e 500",
])
def test_all_span_candidates_with_interleaved_cf_and_hws_never_parse_positive(state):
    cands = tasks.span_candidates(state, 0, len(state))
    assert any(state[s:e].endswith("500") and "\u200b" in state[s:e] or "\u200e" in state[s:e] for s, e in cands)
    for s, e in cands:
        span = state[s:e]
        signed = tasks._with_leading_sign(state, s, span)
        assert tasks.parse_number(signed) is None, (state, repr(span), repr(signed))
