"""Regression tests for Round-8 defects in basal/tasks.py."""
import pytest

from basal import tasks


# --------------------------------------------------------------- basal/tasks: leading sign + currency & parse_number

@pytest.mark.parametrize("state, span, want_txt, want_val", [
    ("Refund: -$ 500", "500", "-500", -500),
    ("Refund: \u2212€ 500", "500", "-500", -500),
    ("Balance: - $ 500", "500", "-500", -500),
    ("Saldo: \u2212 € 500", "500", "-500", -500),
    ("Total: -£ 50.25", "50.25", "-50.25", -50.25),
    ("Total: \u2212 ¥ 1000", "1000", "-1000", -1000),
    ("100 - $ 50", "50", "50", 50),
    ("100 \u2212 € 50", "50", "50", 50),
    ("100€ - $ 50", "50", "50", 50),
    ("Items:\n- $ 500", "500", "500", 500),
    ("FV-$ 500", "500", "500", 500),
])
def test_tasks_with_leading_sign_intervening_currency_and_space(state, span, want_txt, want_val):
    s0 = state.rfind(span)
    assert s0 >= 0
    got = tasks._with_leading_sign(state, s0, span)
    assert got == want_txt
    assert tasks.parse_number(got, lang="en") == want_val


@pytest.mark.parametrize("text", [
    "2 tys.",
    "2 tys. zł",
    "2 tysiące zł",
    "5 tysięcy",
    "1,5 mln",
    "1,5 mln zł",
    "2 miliony",
    "3 mld",
    "3 miliardy",
    "5 thousand",
    "2.5 million",
    "1.2 billion",
    "2k",
    "2K",
    "2 k",
    "$1.5M",
    "$1.5 M",
    "3B",
    "3 B",
    "2G",
    "1.5T",
    "3½ kg",
    "3 ½ kg",
    "1¼",
    "2¾",
    "5⅓",
    "3¹⁄₂",
    "3 ¹⁄₂",
    "1⁄2",
    "±5",
    "± 5",
    "±0,5 mm",
    "Tolerancja: ±5%",
    "±$5",
])
def test_parse_number_rejects_scale_words_vulgar_fractions_and_plus_minus(text):
    assert tasks.parse_number(text, lang="pl") is None
    assert tasks.parse_number(text, lang="en") is None


@pytest.mark.parametrize("text, lang, want", [
    ("10 km", "pl", 10),
    ("10 kg", "pl", 10),
    ("5 kW", "en", 5),
    ("100 kWh", "en", 100),
    ("100 MB", "en", 100),
    ("16 GB", "en", 16),
    ("2 TB", "en", 2),
    ("50 ms", "en", 50),
    ("30 min", "en", 30),
    ("5 m", "pl", 5),
    ("100 ml", "pl", 100),
    ("250 mg", "pl", 250),
    ("40 mm", "pl", 40),
    ("30 cm", "pl", 30),
    ("20 °C", "pl", 20),
    ("100 zł", "pl", 100),
    ("100 PLN", "pl", 100),
    ("100 EUR", "en", 100),
    ("100 USD", "en", 100),
    ("100 GBP", "en", 100),
    ("7 szt.", "pl", 7),
    ("80 g", "pl", 80),
    ("5 t", "pl", 5),
    ("100 m²", "pl", 100),
    ("100 T-shirts", "en", 100),
])
def test_parse_number_preserves_units(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want
