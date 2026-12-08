"""Regression tests for defects in basal/tasks.py."""
import asyncio

import pytest

from basal import tasks
from tests.test_server import FakeServer
from tests.test_tasks import by_text


# ----------------------------------------- 4. basal/tasks: Unicode decimal digits in numeric parsing

@pytest.mark.parametrize("raw, lang, want_int, want_num_type", [
    ("１２.００", "en", 12, float),
    ("１２,００ zł", "pl", 12, float),
    ("１２", "en", 12, int),
    ("-１２.００", "en", -12, float),
    ("−１２.００", "en", -12, float),
    ("１,２３４.００", "en", 1234, float),
    ("１ ２３４", "pl", 1234, int),
    ("１’２３４", "en", 1234, int),
    ("١٢.٠٠", "en", 12, float),
    ("١٢", "en", 12, int),
    ("१२.००", "en", 12, float),
    ("1２.0０", "en", 12, float),
    ("９００７１９９２５４７４０９９３.００", "en", 9007199254740993, int),
    ("９００７１９９２５４７４０９９３,００ zł", "pl", 9007199254740993, int),
    ("-９００７１９９２５４７４０９９３.００", "en", -9007199254740993, int),
    ("٩٠٠٧١٩٩٢٥٤٧٤٠٩٩٣.٠٠", "en", 9007199254740993, int),
    ("९००७१९९२५४७४०९९३.००", "en", 9007199254740993, int),
    ("０" * 5000 + "９００７１９９２５４７４０９９３.００", "en", 9007199254740993, int),
])
def test_parse_number_unicode_decimal_digits_exact_integers(raw, lang, want_int, want_num_type):
    got_int = tasks.parse_number(raw, integer=True, lang=lang)
    assert got_int == want_int and isinstance(got_int, int)
    got_num = tasks.parse_number(raw, integer=False, lang=lang)
    assert got_num == want_int and isinstance(got_num, want_num_type)


def test_parse_number_unicode_decimals_leading_zero_and_ambiguous_separator():
    assert tasks.parse_number("０.１２３", integer=False, lang="pl") == 0.123
    assert tasks.parse_number("０.１２３", integer=False, lang="en") == 0.123
    assert tasks.parse_number("０.１２３", integer=True, lang="en") is None
    assert not tasks.ambiguous_separator("０.１２３")

    assert tasks.parse_number("１.２３４", integer=False, lang="pl") == 1234
    assert tasks.parse_number("１.２３４", integer=False, lang="en") == 1.234
    assert tasks.ambiguous_separator("１.２３４")

    assert tasks.parse_number("９" * 400 + ".００", integer=False, lang="en") is None
    assert tasks.parse_number("９" * 5000 + ".００", integer=True, lang="en") is None


@pytest.mark.parametrize("raw", [
    "²",
    "³",
    "¹",
    "12²",
    "１２²",
    "5³",
    "²12",
    "¹⁄₂",
    "1 ¹⁄₂",
])
def test_parse_number_rejects_superscript_digits(raw):
    assert tasks.parse_number(raw, integer=True, lang="en") is None
    assert tasks.parse_number(raw, integer=False, lang="en") is None


def test_parse_number_allows_unit_with_superscript_and_unicode_leading_sign():
    assert tasks.parse_number("10 m²", integer=True, lang="en") == 10
    assert tasks.parse_number("１０ m²", integer=True, lang="en") == 10
    signed = tasks._with_leading_sign("Saldo: - １２.００", 9, "１２.００")
    assert signed == "-１２.００"
    assert tasks.parse_number(signed, integer=True, lang="en") == -12


def test_extract_unicode_decimal_digits_integer_and_large_number():
    state = (
        "Count: １２.００\n"
        "Arabic: ١٢.٠٠\n"
        "Total: ９００７１９９２５４７４０９９３.００ USD\n"
        "Delta: - １２.００"
    )
    schema = {"type": "object", "properties": {
        "count": {"type": "integer"},
        "arabic": {"type": "integer"},
        "total": {"type": "number"},
        "delta": {"type": "integer"},
    }}

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "Which line" in q:
            if "field: count" in q:
                return 9 if "Count:" in o else 1
            if "field: arabic" in q:
                return 9 if "Arabic:" in o else 1
            if "field: total" in q:
                return 9 if "Total:" in o else 1
            if "field: delta" in q:
                return 9 if "Delta:" in o else 1
        if "field: count" in q:
            return 9 if o == "１２.００" else 1
        if "field: arabic" in q:
            return 9 if o == "١٢.٠٠" else 1
        if "field: total" in q:
            return 9 if o == "９００７１９９２５４７４０９９３.００ USD" else 1
        if "field: delta" in q:
            return 9 if o == "１２.００" else 1
        return 1

    res = asyncio.run(FakeServer(by_text(pref))._run({
        "state": state, "lang": "en",
        "questions": {"x": {"type": "extract", "schema": schema}},
    }))["answers"]["x"]
    assert res["data"]["count"] == 12 and isinstance(res["data"]["count"], int)
    assert "error" not in res["fields"]["count"]
    assert res["data"]["arabic"] == 12 and isinstance(res["data"]["arabic"], int)
    assert "error" not in res["fields"]["arabic"]
    assert res["data"]["total"] == 9007199254740993 and isinstance(res["data"]["total"], int)
    assert res["data"]["delta"] == -12 and isinstance(res["data"]["delta"], int)
