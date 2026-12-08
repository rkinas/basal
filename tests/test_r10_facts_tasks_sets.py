"""Regression tests for defects in basal/facts.py, basal/tasks.py, and basal/sets.py."""
import asyncio
import time

import pytest

from basal import facts, sets, tasks
from tests.test_server import FakeServer
from tests.test_tasks import by_text


# ------------------------------------------------------------------ 1. basal/facts: delta spend subtracted from budget

@pytest.mark.parametrize("text", [
    "Budżet wynosił 5 000 zł. Wydano o 3 000 zł więcej.",
    "Budżet wynosił 5 000 zł. Wydano o 300 zł mniej, niż zakładano.",
    "Budżet wynosi 5 000 zł. Wykorzystano 3 000 zł więcej niż rok temu.",
    "Budżet wynosi 5 000 zł. Wydano 3 000 zł za dużo.",
    "Budżet wynosi 5 000 zł. Wydano 3 000 zł za mało.",
    "Budżet wynosi 5 000 zł. Wydano 3 000 zł ponad plan.",
    "Budżet wynosi 5 000 zł. Wydano o kwotę 3 000 zł więcej.",
    "Budżet wynosi 5 000 zł. Wydano 3 000 zł netto więcej niż zakładano.",
    "Budżet wynosi 5 000 zł. Wydano 3 000 zł (brutto) mniej niż rok temu.",
    "Budżet wynosi 5 000 zł. Wydano więcej o 3 000 zł.",
])
def test_budget_delta_spend_omits_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


# ------------------------------------------------------- 2. basal/facts: recurring and mixed-currency spend in budgets

@pytest.mark.parametrize("text", [
    "Budżet to 1000 zł. Wydano 100 zł miesięcznie przez 3 miesiące.",
    "Budżet to 1000 zł. Wydano 100 zł rocznie.",
    "Budżet to 1000 zł. Wydano 100 zł tygodniowo.",
    "Budżet to 1000 zł. Wydano 100 zł dziennie.",
    "Budżet to 1000 zł. Wydano 100 zł kwartalnie.",
    "Budżet to 1000 zł. Wydano 100 zł co miesiąc.",
    "Budżet to 1000 zł. Wydano 100 zł co tydzień.",
    "Budżet to 1000 zł. Wydano 100 zł co dzień.",
    "Budżet to 1000 zł. Wydano 100 zł co rok.",
    "Budżet to 1000 zł. Co miesiąc wydano 100 zł.",
    "Budżet to 1000 zł. Wydano 100 zł za miesiąc.",
    "Budżet to 1000 zł. Wydano 100 zł za tydzień.",
    "Budżet to 1000 zł. Wydano 100 zł za dzień.",
    "Budżet to 1000 zł. Wydano 100 zł za rok.",
    "Budżet to 1000 zł. Wydano 100 zł za godzinę.",
    "Budżet to 1000 zł. Wydano 100 zł za dobę.",
    "Budżet to 1000 zł. Wydano 100 zł za szt.",
    "Budżet to 1000 zł. Wydano 100 zł za sztukę.",
    "Budżet to 1000 zł. Wydano 100 zł/mies.",
    "Budżet to 1000 zł. Wydano 100 zł/mc.",
    "Budżet to 1000 zł. Wydano 100 zł/h.",
    "Budżet to 1000 zł. Wydano 100 zł/szt.",
    "Budżet to 1000 zł. Wydano 100 zł (za miesiąc).",
    "Budżet to 1000 zł. Wydano 100 EUR i 50 zł.",
    "Budżet to 1000 zł. Wydano 50 zł i 100 EUR.",
    "Budżet to 1000 zł. Wydano 100 euro i 50 zł.",
    "Budżet to 1000 zł. Wydano 100 € i 50 zł.",
    "Budżet to 1000 zł. Wydano $100 i 50 zł.",
    "Budżet to 1000 zł. Wydano 100 USD i 50 zł.",
    "Budżet to 1000 zł. Wydano 100 CHF i 50 zł.",
    "Budżet to 1000 zł. Wydano 100 GBP i 50 zł.",
    "Budżet to 1000 zł. Wydano £50 i 50 zł.",
    "Budżet to 1000 zł i 100 EUR. Wydano 50 zł.",
])
def test_budget_recurring_and_mixed_currency_spend_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text, want", [
    ("Budżet wynosi 5 000 zł. Wydano 3 000 zł w styczniu.",
     "budżet 5 000,00 zł − wydano 3 000,00 zł = 2 000,00 zł"),
    ("Budżet wynosi 5 000 zł. Wydano 3 000 zł.",
     "budżet 5 000,00 zł − wydano 3 000,00 zł = 2 000,00 zł"),
    ("Budżet wynosi 5 000 zł. Wydano 3 000 zł na produkty biurowe.",
     "budżet 5 000,00 zł − wydano 3 000,00 zł = 2 000,00 zł"),
    ("Budżet wynosi 5 000 zł. Wydano 3 000 zł za rok 2025.",
     "budżet 5 000,00 zł − wydano 3 000,00 zł = 2 000,00 zł"),
    ("Budżet wynosi 5 000 zł. Wydano 3 000 zł za miesiąc styczeń.",
     "budżet 5 000,00 zł − wydano 3 000,00 zł = 2 000,00 zł"),
])
def test_budget_plain_spend_still_emits_remainder(text, want):
    out = facts.facts(text)
    assert want in out, out


# ----------------------------------------------------------- 3. basal/facts: non-VAT % joined to VAT rate by + or (

@pytest.mark.parametrize("text", [
    "Cena 1 000 zł. VAT 23% + 5% prowizji.",
    "Cena 1 000 zł. VAT 23% (5% zaliczki).",
    "Cena 1 000 zł. VAT 23% + 8% marży.",
    "Cena 1 000 zł. VAT 23% (+ 5% prowizji).",
    "Cena 1 000 zł. VAT 23% (5% – zaliczka).",
    "Cena 1 000 zł. VAT 23% + 10% prowizji.",
    "Cena 1 000 zł. VAT 23% (10% zaliczki).",
    "Cena 1 000 zł. VAT 23% + 5% jest prowizją.",
])
def test_vat_after_plus_or_paren_non_vat_percentage_excluded(text):
    assert facts._vat_rates(text) == {23}
    out = facts.facts(text)
    assert any("1 000,00 zł × 1,23 = 1 230,00 zł" in line for line in out), out
    assert not any("1,05" in line or "1,08" in line or "1,10" in line for line in out), out


def test_vat_after_valid_joined_rates_and_unsupported_zero_unaffected():
    assert facts._vat_rates("Cena 1 000 zł. VAT 23% i 8%.") == {23, 8}
    assert facts._vat_rates("Cena 1 000 zł. VAT 23% lub 0% (po odliczeniu rabatu).") == set()
    assert facts._vat_rates("Cena 1 000 zł. VAT 23% (8% obniżona).") == {23, 8}


# -------------------------------------------------------------- 4. basal/facts: 3-digit percentage (100%) before VAT

@pytest.mark.parametrize("text, want", [
    ("Kwota 100 zł netto, 100% zaliczki i 23% VAT.", {23}),
    ("Kwota 100 zł netto, 100% rabatu i 23% VAT.", {23}),
    ("Kwota 100 zł netto, 150% kaucji i 8% VAT.", {8}),
    ("Kwota 100 zł netto, 100,5% zaliczki i 23% VAT.", {23}),
    ("Kwota 100 zł netto. 100% zaliczki i 5% (VAT 23%).", {23}),
    ("Kwota 100 zł netto. Stawka VAT 100%.", set()),
])
def test_vat_pct_three_digit_percentage_updates_prev_end(text, want):
    assert facts._vat_rates(text) == want
    out = facts.facts(text)
    if 23 in want:
        assert any("100,00 zł × 1,23 = 123,00 zł" in line for line in out), out
        assert not any("1,05" in line for line in out), out
    elif not want:
        assert out == []


# ------------------------------------------------------------------ 5. basal/facts: delivery fee false order totals

@pytest.mark.parametrize("fee_tail", [
    "Dostawa 15 zł. Przy zamówieniu powyżej 80 zł wysyłka jest bezpłatna.",
    "Dostawa 15 zł.\nPrzy zamówieniu powyżej 80 zł wysyłka jest bezpłatna.",
    "Dostawa 15 zł. Wysyłka od 80 zł gratis.",
    "Przy zamówieniu powyżej 80 zł wysyłka jest bezpłatna. Dostawa 15 zł.",
    "Wysyłka jest wliczona w cenę. Dostawa 15 zł.",
    "Koszt dostawy ponosi sprzedawca. Dostawa 15 zł.",
    "Przy zamówieniu powyżej 80 zł koszt dostawy pokrywa sprzedawca. Dostawa 15 zł.",
    "Wysyłka jest wliczona w cenę.\nDostawa 15 zł.",
    "Dostawa jutro, faktura na 100 zł.",
    "Dostawa w piątek; rachunek 100 zł.",
    "Dostawa towaru o wartości 100 zł.",
    "Wysyłka faktury na 100 zł.",
    "Dostawa 15 zł za każde rozpoczęte 5 kg. Waga 19 kg.",
    "Dostawa 15 zł za każdy rozpoczęty kilogram.",
    "Dostawa 15 zł za każdą rozpoczętą godzinę.",
    "Dostawa 15 zł za każde kolejne 5 kg.",
    "Dostawa 20 zł wliczona w cenę.",
    "Dostawa 20 zł jest w cenie.",
    "Dostawa wliczona w cenę (20 zł).",
    "Koszt dostawy 20 zł ponosi sprzedawca.",
    "Koszt dostawy 20 zł pokrywa sprzedający.",
])
def test_delivery_fee_false_order_totals_suppressed(fee_tail):
    out = facts.facts(f"Zamówiono 2 szt. × 50 zł. {fee_tail}")
    assert "2 × 50,00 zł = 100,00 zł" in out, out
    assert not any(" + " in line for line in out), out


@pytest.mark.parametrize("fee_tail, fee_str, tot_str", [
    ("Dostawa kurierem: 15 zł.", "15,00 zł", "115,00 zł"),
    ("Koszt dostawy wynosi 15 zł.", "15,00 zł", "115,00 zł"),
    ("Koszt dostawy towaru wynosi 15 zł.", "15,00 zł", "115,00 zł"),
    ("Dostawa kosztuje 39,00 zł.", "39,00 zł", "139,00 zł"),
    ("Dostawa za pobraniem: 20 zł.", "20,00 zł", "120,00 zł"),
    ("Koszt dostawy 20 zł ponosi kupujący.", "20,00 zł", "120,00 zł"),
    ("Dostawa 15 zł. Wysyłka w ciągu 2 dni roboczych.", "15,00 zł", "115,00 zł"),
    ("Wysyłka w ciągu 2 dni roboczych. Dostawa 15 zł.", "15,00 zł", "115,00 zł"),
    ("Dostawa w cenie 20 zł.", "20,00 zł", "120,00 zł"),
])
def test_valid_delivery_fee_phrasings_still_added(fee_tail, fee_str, tot_str):
    out = facts.facts(f"Zamówiono 2 szt. × 50 zł. {fee_tail}")
    assert f"100,00 zł + {fee_str} = {tot_str}" in out, out


# ------------------------------------------------------------------ 6. basal/facts: chained quantity multiplication

@pytest.mark.parametrize("text", [
    "Zamówiono 2 kartony × 3 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 op. × 3 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 × 3 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 × 3 × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 x 3 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 * 3 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2×3 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 kartony × 1 szt. × 50 zł. Dostawa 15 zł.",
    "Zamówiono 2 szt. × 50 zł × 3. Dostawa 15 zł.",
])
def test_chained_quantity_multiplication_omitted_from_lines_and_totals(text):
    out = facts.facts(text)
    assert not any(" × " in line or " + " in line for line in out), out


def test_unchained_product_and_multi_item_list_with_delivery_still_work():
    out = facts.facts("Zamówiono 2 szt. × 50 zł. Dostawa 15 zł.")
    assert "2 × 50,00 zł = 100,00 zł" in out and "100,00 zł + 15,00 zł = 115,00 zł" in out, out

    out2 = facts.facts("Zamówiono 2 szt. × 50 zł oraz 3 szt. × 40 zł. Dostawa 15 zł.")
    assert "2 × 50,00 zł = 100,00 zł" in out2
    assert "3 × 40,00 zł = 120,00 zł" in out2
    assert "100,00 zł + 120,00 zł = 220,00 zł" in out2
    assert "220,00 zł + 15,00 zł = 235,00 zł" in out2


# ----------------------------------------------------------- 7. basal/facts: _signed preserves precision on long Decimal

def test_signed_preserves_long_decimal_precision_without_ambient_rounding():
    text = "Saldo: -9 999 999 999 999 999 999 999 999 999,99 zł netto. Stawka VAT wynosi 23%."
    out = facts.facts(text)
    want_operand = "-9 999 999 999 999 999 999 999 999 999,99 zł"
    assert out and out[0].startswith(f"{want_operand} × 1,23 = -12 299 999 999 999 999 999 999 999 999,99 zł"), out
    assert "-10 000 000 000 000 000 000 000 000 000,00 zł" not in " ".join(out), out


# ----------------------------------------------------- 8. basal/tasks: large integral Decimal keeps exact int precision

@pytest.mark.parametrize("raw, lang, want", [
    ("Total: 9007199254740993.00 USD", "en", 9007199254740993),
    ("9007199254740993,00 zł", "pl", 9007199254740993),
    ("-9007199254740993.00", "en", -9007199254740993),
    ("100000000000000000000000000001.00", "en", 100000000000000000000000000001),
    ("0" * 5000 + "9007199254740993.00", "en", 9007199254740993),
])
def test_parse_number_preserves_exact_large_integral_decimal(raw, lang, want):
    got = tasks.parse_number(raw, integer=False, lang=lang)
    assert got == want and isinstance(got, int)
    got_int = tasks.parse_number(raw, integer=True, lang=lang)
    assert got_int == want and isinstance(got_int, int)


def test_parse_number_small_decimal_keeps_float_type_and_overflow_stays_none():
    small = tasks.parse_number("10.00", integer=False, lang="en")
    assert small == 10.0 and isinstance(small, float)
    assert tasks.parse_number("9" * 400 + ".00", integer=False, lang="en") is None
    assert tasks.parse_number("9" * 5000 + ".00", integer=True, lang="en") is None


def test_extract_number_and_line_item_preserve_large_integral_decimal():
    state = "Total: 9007199254740993.00 USD\n1 | Widget | 9007199254740993.00"
    schema = {"type": "object", "properties": {
        "total": {"type": "number"},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "amount": {"type": "number"},
        }}},
    }}

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "one item of the list" in q:
            return 9 if ('Line: "1 | Widget' in q) == (o == "Yes") else 1
        if "Which line" in q:
            return 9 if "Total:" in o else 1
        return 9 if o in ("9007199254740993.00", "9007199254740993.00 USD") else 1

    res = asyncio.run(FakeServer(by_text(pref))._run({
        "state": state, "lang": "en",
        "questions": {"x": {"type": "extract", "schema": schema}},
    }))["answers"]["x"]
    assert res["data"]["total"] == 9007199254740993 and isinstance(res["data"]["total"], int)
    assert res["data"]["items"] == [{"amount": 9007199254740993}]
    assert isinstance(res["data"]["items"][0]["amount"], int)


# ---------------------------------------------- 9. basal/tasks: extract maxItems=0 on lists & maxItems on enum arrays

def test_extract_list_max_items_zero_and_validation():
    item_schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    schema0 = {"type": "object", "properties": {
        "items": {"type": "array", "maxItems": 0, "items": item_schema},
    }}
    body = {"state": "Item A\nItem B\n", "questions": {"x": {"type": "extract", "schema": schema0}}}
    expanded, plans = tasks.expand(body)
    assert plans["x"]["lists"]["items"]["max"] == 0
    assert plans["x"]["later"] == 0

    srv = FakeServer(by_text(lambda s, o: 9 if o == "Yes" else 1))
    res = asyncio.run(srv._run(body))["answers"]["x"]
    assert res["data"]["items"] == []
    assert res["fields"]["items"]["count"] == 0
    assert res["fields"]["items"]["dropped"] == 2

    # Omitted or None falls back to MAX_ITEMS
    assert tasks.max_items({"type": "array", "items": item_schema}) == tasks.MAX_ITEMS
    assert tasks.max_items({"type": "array", "maxItems": None, "items": item_schema}) == tasks.MAX_ITEMS
    assert tasks.max_items({"type": "array", "maxItems": 0, "items": item_schema}) == 0

    for bad in (-1, True, False, 1.5, "2", []):
        with pytest.raises(ValueError, match="maxItems must be a non-negative integer"):
            tasks.expand({"state": "Item A", "questions": {"x": {"type": "extract", "schema": {
                "type": "object", "properties": {"items": {"type": "array", "maxItems": bad, "items": item_schema}},
            }}}})


def test_extract_enum_array_forwards_max_items_including_zero():
    def schema(cap):
        spec = {"type": "array", "items": {"enum": ["a", "b", "c"]}}
        if cap is not None:
            spec["maxItems"] = cap
        return {"type": "object", "properties": {"tags": spec}}

    expanded_omitted, _ = tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(None)}}})
    assert "max" not in expanded_omitted["questions"]["x::f::tags"]

    expanded_1, _ = tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(1)}}})
    assert expanded_1["questions"]["x::f::tags"]["max"] == 1

    expanded_0, _ = tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(0)}}})
    assert expanded_0["questions"]["x::f::tags"]["max"] == 0

    def pref(s, o):
        if o != "Yes":
            return 1
        return 9 if '"a"' in s else 7 if '"b"' in s else 5

    srv = FakeServer(by_text(pref))
    res1 = asyncio.run(srv._run({"state": "Text", "lang": "en", "questions": {
        "x": {"type": "extract", "schema": schema(1)},
    }}))["answers"]["x"]
    assert res1["data"]["tags"] == ["a"]

    res0 = asyncio.run(srv._run({"state": "Text", "lang": "en", "questions": {
        "x": {"type": "extract", "schema": schema(0)},
    }}))["answers"]["x"]
    assert res0["data"]["tags"] == []

    for bad in (-1, True, False, 2.5, "1"):
        with pytest.raises(ValueError, match="maxItems must be a non-negative integer"):
            tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(bad)}}})


# ------------------------------- 10. basal/tasks: classify unhashable/non-finite label keys & typed exclusive/fallback

@pytest.mark.parametrize("bad_labels", [
    [["a"], "b"],
    [{"k": 1}, "b"],
    [{"name": ["a"]}, {"name": "b"}],
    [{"name": {"k": 1}}, {"name": "b"}],
    [{"name": float("nan")}, {"name": "b"}],
    [float("nan"), "b"],
    [float("inf"), "b"],
    [float("-inf"), "b"],
    {float("nan"): "bad", "b": "ok"},
    {float("inf"): "bad", "b": "ok"},
])
def test_classify_rejects_unhashable_and_non_finite_label_keys(bad_labels):
    for multi in (False, True):
        with pytest.raises(ValueError, match="criteria keys must be"):
            tasks.expand({"state": "Text", "questions": {
                "c": {"type": "classify", "labels": bad_labels, "multi_label": multi},
            }})


@pytest.mark.parametrize("q", [
    {"labels": ["true", "false"], "multi_label": True, "fallback": True},
    {"labels": ["true", "false"], "multi_label": True, "exclusive": [True]},
    {"labels": [1, 2, 3], "multi_label": True, "fallback": "1"},
    {"labels": [1, 2, 3], "multi_label": True, "exclusive": ["1"]},
    {"labels": ["1", "2", "3"], "multi_label": True, "fallback": 1},
    {"labels": ["1", "2", "3"], "multi_label": True, "exclusive": [1]},
    {"labels": ["null", "a"], "multi_label": True, "exclusive": [None]},
    {"labels": [None, "a"], "multi_label": True, "exclusive": ["null"]},
    {"labels": [True, False], "multi_label": True, "fallback": "false"},
    {"labels": [{"name": 1, "rubric": "one"}, {"name": 2, "rubric": "two"}], "multi_label": True, "fallback": "1"},
    {"labels": [1, 2], "multi_label": True, "exclusive": [["a"]]},
    {"labels": [1, 2], "multi_label": True, "fallback": ["a"]},
    {"labels": [1, 2], "multi_label": True, "exclusive": [float("nan")]},
])
def test_classify_multi_rejects_mismatched_typed_exclusive_and_fallback(q):
    with pytest.raises(ValueError):
        tasks.expand({"state": "Text", "questions": {"c": dict(type="classify", **q)}})


def test_classify_multi_with_synthesized_none_and_matching_typed_keys_still_valid():
    body, _ = tasks.expand({"state": "Text", "questions": {
        "c": {"type": "classify", "labels": [1, 2], "multi_label": True, "none": True},
    }})
    assert body["questions"]["c::labels"]["fallback"] == "none"
    assert set(body["questions"]["c::labels"]["criteria"]) == {"1", "2", "none"}

    body2, _ = tasks.expand({"state": "Text", "questions": {
        "c": {"type": "classify", "labels": [{"name": 1, "rubric": "one"}, {"name": 2, "rubric": "two"}],
              "multi_label": True, "fallback": 1},
    }})
    assert body2["questions"]["c::labels"]["fallback"] == "1"


# ---------------------------------------------- 11. basal/sets: select coerces legacy string threshold & rejects bool

def test_sets_select_coerces_legacy_string_threshold_and_fallback_threshold():
    probs = {"a": 0.3, "b": 0.1}
    sets.validate("q", "threshold", list(probs), threshold="0.25")
    sel, score, applied = sets.select(probs, threshold="0.25")
    assert sel == ["a"] and score is None and applied is None

    sel_fb, _, app_fb = sets.select({"a": 0.1, "b": 0.3}, fallback="b", threshold="0.25")
    assert sel_fb == ["b"] and app_fb["chosen"] == "fallback"
    assert app_fb["fallback_threshold"] == 0.25 and isinstance(app_fb["fallback_threshold"], float)

    sel_ft, _, app_ft = sets.select({"a": 0.1, "b": 0.2}, fallback="b", threshold="0.5", fallback_threshold="0.15")
    assert sel_ft == ["b"] and app_ft["chosen"] == "fallback"
    assert app_ft["fallback_threshold"] == 0.15 and isinstance(app_ft["fallback_threshold"], float)

    sel_iou, _, app_iou = sets.select({"a": 0.05, "b": 0.2}, objective="iou", fallback="b", fallback_threshold="0.15")
    assert sel_iou == ["b"] and app_iou["chosen"] == "fallback" and app_iou["fallback_threshold"] == 0.15


@pytest.mark.parametrize("kw", [
    {"threshold": True},
    {"threshold": False},
    {"threshold": "nan"},
    {"threshold": "inf"},
    {"threshold": "abc"},
    {"threshold": 10**400},
    {"fallback": "a", "fallback_threshold": True},
    {"fallback": "a", "fallback_threshold": False},
    {"fallback": "a", "fallback_threshold": "nan"},
    {"fallback": "a", "fallback_threshold": "inf"},
    {"fallback": "a", "fallback_threshold": "abc"},
    {"fallback": "a", "fallback_threshold": 10**400},
])
def test_sets_select_rejects_bool_and_invalid_thresholds(kw):
    with pytest.raises(ValueError):
        sets.select({"a": 0.5, "b": 0.2}, **kw)


# --------------------------------------------------------------- Linear-time adversarial checks on new facts regexes

@pytest.mark.parametrize("name, text", [
    ("spend_rel_ws", "Budżet 5 000 zł. Wydano 1 000 zł" + " " * 200_000 + "w styczniu."),
    ("non_pln_digits", "Budżet 5 000 zł. Wydano " + "1 " * 100_000 + "50 zł."),
    ("non_pln_scale_ws", "Budżet 5 000 zł. Wydano 1 tys." + " " * 200_000 + "50 zł."),
    ("spend_recur_co", "Budżet 5 000 zł. Wydano 50 zł " + "co " * 70_000 + "tydzień."),
    ("spend_per_unit_ws", "Budżet 5 000 zł. Wydano 50 zł" + " " * 200_000 + "za sztukę."),
    ("chain_mul_letters", "Zamówiono 2 " + "a " * 100_000 + "3 szt. × 50 zł."),
    ("fee_adj_newlines", "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł." + "\n" * 200_000 + "Koniec."),
    ("fee_per_mod_ws", "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł" + " " * 200_000 + "za każde rozpoczęte 5 kg."),
    ("vat_three_digit", "Kwota 100 zł netto, " + "100% " * 40_000 + "23% VAT."),
    ("vat_plus_non_vat", "Cena 1 000 zł. VAT 23%" + " + 5% prowizji" * 15_000 + "."),
], ids=lambda x: x if isinstance(x, str) and len(x) < 40 else "")
def test_new_facts_regexes_linear_time_on_200k_adversarial_inputs(name, text):
    assert len(text) >= 200_000
    t0 = time.perf_counter()
    facts.facts(text)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"{name}: facts() took {elapsed:.3f}s on {len(text)}-char input"
