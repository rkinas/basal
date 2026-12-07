"""Regression tests for Round-8 defects in basal/facts.py and basal/tasks.py."""
import pytest

from basal import facts, tasks


# ---------------------------------------------------------------------------- basal/facts: VAT linked/NBSP/decimal/neg

@pytest.mark.parametrize("text, bad_factor", [
    ("Cena 1 000 zł netto. VAT 23% i 8% oprocentowania.", "1,08"),
    ("Kwota 2 000 zł netto, VAT 23% oraz 5% rocznie.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% inflacji.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 8% ryczałtu.", "1,08"),
    ("Kwota 1 000 zł netto. VAT 23% i 2% PCC.", "1,02"),
    ("Kwota 1 000 zł netto. VAT 23% i 8% (oprocentowania).", "1,08"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% (rocznie).", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 8% w skali roku.", "1,08"),
])
def test_vat_linked_non_vat_rates_not_parsed_as_vat(text, bad_factor):
    out = facts.facts(text)
    assert any("× 1,23" in line for line in out), out
    assert not any(bad_factor in line for line in out), out


@pytest.mark.parametrize("text, factors", [
    ("Stawka podatku VAT wynosi 23% i 8% dla towarów. Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawki VAT: 23%, 8% i 5% na wybrane towary. Kwota 1 000 zł.", ("1,23", "1,08", "1,05")),
    ("Stawka VAT 23% lub 8% (obniżona). Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawka VAT 23% i 8% według załącznika. Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawka VAT 23% i 8% wg ustawy. Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawka VAT 23% i 8% za usługi. Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawka VAT 23\u00a0% i 8\u00a0%. Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Faktura na 1 000 zł netto: 23\u00a0% VAT.", ("1,23",)),
])
def test_vat_linked_allowlisted_and_nbsp_valid_rates_preserved(text, factors):
    out = facts.facts(text)
    for k in factors:
        assert any(f"× {k}" in line for line in out), (k, out)


@pytest.mark.parametrize("text", [
    "Stawka VAT wynosi 23% i 0% na eksport. Kwota 1 000 zł.",
    "Faktura na 1 000 zł: stawka VAT 23% i 0\u00a0%.",
    "Faktura na 1 000 zł: stawka VAT 23% i 0\u202f%.",
    "Faktura na 1 000 zł: stawka VAT 23% i 7,5%.",
    "Faktura na 1 000 zł: stawka VAT 23% i 7.5%.",
    "Faktura na 1 000 zł: stawka VAT 7,5% i 23%.",
    "Faktura na 1 000 zł: 7,5% VAT.",
    "Faktura na 1 000 zł: 23% i 7,5% VAT.",
])
def test_vat_nbsp_zero_and_decimal_unsupported_rates_suppress_vat(text):
    out = facts.facts(text)
    assert not any("× 1," in line or "÷ 1," in line for line in out), out


@pytest.mark.parametrize("text", [
    "Kwota 1 000 zł netto. Odsetki 8% VAT 23%.",
    "Kwota 1 000 zł netto. Odsetki ustawowe 8% VAT 23%.",
    "Kwota 1 000 zł netto. Prowizja 5% VAT 23%.",
    "Kwota 1 000 zł netto. Prowizja 2,5% (VAT 23%).",
    "Kwota 1 000 zł netto. Kara umowna 5% VAT 23%.",
    "Kwota 1 000 zł netto. Stawka VAT 23% (stawka obniżona 8% nie dotyczy).",
    "Kwota 1 000 zł netto. Stawka VAT 23% i 8% (nie dotyczy).",
    "Kwota 1 000 zł netto. (stawka obniżona 8% VAT nie dotyczy), stawka VAT 23%.",
    "Kwota 1 000 zł netto. Stawka VAT 23% (obniżona 8% nie obowiązuje).",
    "Kwota 1 000 zł netto. Stawka VAT 23% (nie dotyczy stawka obniżona 8%).",
    "Kwota 1 000 zł netto. Stawka 8% VAT nie ma zastosowania, obowiązuje 23% VAT.",
])
def test_vat_before_non_vat_noun_and_negated_clause_refused(text):
    out = facts.facts(text)
    assert any("1 000,00 zł × 1,23 = 1 230,00 zł" in line for line in out), out
    assert not any("1,08" in line or "1,05" in line for line in out), out


@pytest.mark.parametrize("text", [
    "Cena 1 000 zł zawiera 23% VAT.",
    "Opłata 1 000 zł + 23% VAT.",
    "Prowizja 1 000 zł z 23% VAT.",
    "Kwota 1 000 zł netto, stawka VAT 23% (stawka obniżona nie dotyczy).",
])
def test_vat_before_legitimate_contexts_preserved(text):
    out = facts.facts(text)
    assert any("1 000,00 zł × 1,23 = 1 230,00 zł" in line for line in out), out


# ------------------------------------------------------------------ basal/facts: budgets (scaled, nested, non-total)

@pytest.mark.parametrize("text", [
    "Budżet wynosi 5 000 zł i 2 tys. zł rezerwy. Wydano 2 000 zł.",
    "Budżet wynosi 5 000 zł i 1,5 mln zł rezerwy, wydano 2 000 zł.",
    "Budżet: 10 000 zł. Wydano 2 tys. zł, w tym 500 zł na transport.",
    "Budżet projektu wynosi 50 000 zł. Wydano 12 tys. zł na sprzęt i 3 000 zł na szkolenia.",
    "Budżet projektu wynosi 50 000 zł. Wydano 2 000 zł na szkolenia oraz 3 tys. zł na sprzęt.",
    "Budżet: 10 000 zł. Wydano 500 euro, w tym 200 zł na transport.",
    "Budżet: 10 000 zł. Wydano 500 euro, z czego 200 zł na transport.",
    "Budżet: 10 000 zł. Wydano 500 euro, z tego 200 zł na transport.",
    "Budżet wynosi 10 000 zł. Wydano 4 × 1 500 zł.",
    "Budżet wynosi 10 000 zł. Wydano 4 x 1 500 zł.",
    "Budżet wynosi 10 000 zł. Wydano 4 szt. × 1 500 zł.",
    "Budżet wynosi 10 000 zł. Wydano 1 500 zł × 4.",
    "Budżet wynosi 10 000 zł. Wydano po 2 000 zł na dział.",
    "Budżet wynosi 10 000 zł. Wydano 2 000–3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano 2 000-3 000 zł.",
    "Budżet wynosi 5 000–6 000 zł. Wydano 2 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano niecałe 3 000 zł.",
    "Budżet wynosi niecałe 10 000 zł. Wydano 3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano max. 3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano max 3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano maks. 3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano maks 3 000 zł.",
    "Budżet maks. 10 000 zł. Wydano 3 000 zł.",
])
def test_budget_scaled_nested_non_total_and_bounds_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


def test_budget_w_tym_roku_after_verb_still_computes_remainder():
    out = facts.facts("Budżet wynosi 10 000 zł. Wydano w tym roku 3 000 zł.")
    assert out == ["budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"], out


# --------------------------------------------------------------- basal/facts: conditional/per-unit/ranged delivery fees

@pytest.mark.parametrize("text", [
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł tylko przy zamówieniu poniżej 200 zł; powyżej tej kwoty darmowa.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł, darmowa powyżej 500 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł, gratis od 500 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł, powyżej 500 zł bezpłatnie.",
    "Zamówiono 2 szt. × 50 zł. Dostawa kosztuje 39,00 zł, a przy wartości towaru co najmniej 2 000,00 zł jest bezpłatna.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł dla zamówień do 200 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł przy zamówieniu poniżej 200 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł lub 25 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15–20 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15-20 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł – 20 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 2 x 15 zł.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł × 2.",
    "Zamówiono 2 szt. × 50 zł. Transport 100 zł/t.",
    "Zamówiono 2 szt. × 50 zł. Transport 100 zł za tonę.",
    "Zamówiono 2 szt. × 50 zł. Transport 50 zł/m3.",
    "Zamówiono 2 szt. × 50 zł. Transport 50 zł/m².",
    "Zamówiono 2 szt. × 50 zł. Transport 50 zł/m2.",
    "Zamówiono 2 szt. × 50 zł. Transport 80 zł/godz.",
    "Zamówiono 2 szt. × 50 zł. Transport 80 zł za godzinę.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł miesięcznie.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 15 zł/mies.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 100 zł rocznie.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 20 zł tygodniowo.",
    "Zamówiono 2 szt. × 50 zł. Dostawa 10 zł dziennie.",
    "Zamówiono 2 szt. × 50 zł. Transport 40 zł za dobę.",
])
def test_conditional_ranged_multiplied_and_per_unit_delivery_fees_suppressed(text):
    out = facts.facts(text)
    assert not any(" + " in line for line in out), out


def test_unconditional_delivery_fee_still_added():
    out = facts.facts("Zamówiono 2 szt. × 50 zł. Dostawa kosztuje 39,00 zł.")
    assert "100,00 zł + 39,00 zł = 139,00 zł" in out, out


# ------------------------------------------------------- basal/facts: mixed netto/brutto, TIER labels, fractional/po

def test_mixed_netto_brutto_product_list_keeps_lines_but_omits_mixed_total_and_fee():
    out = facts.facts("Faktura: 2 szt. × 100 zł netto i 1 szt. × 123 zł brutto. VAT 23%.")
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert not any("323,00 zł" in line for line in out), out
    assert not any(" + " in line for line in out), out

    out_fee = facts.facts("Faktura: 2 szt. × 100 zł netto i 3 szt. × 123 zł brutto. Dostawa 20 zł.")
    assert "2 × 100,00 zł = 200,00 zł" in out_fee and "3 × 123,00 zł = 369,00 zł" in out_fee, out_fee
    assert not any("569,00 zł" in line or "+ 20,00 zł" in line for line in out_fee), out_fee


def test_tiered_price_list_preserves_netto_brutto_label_for_delivery_fee_check():
    out = facts.facts(
        "Zamówiono 5 szt. Cena: 100 zł netto do 10 szt., 80 zł netto powyżej 10 szt. Dostawa: 20 zł brutto."
    )
    assert "5 ≤ 10; 5 × 100,00 zł = 500,00 zł" in out, out
    assert not any(" + " in line for line in out), out

    out_match = facts.facts(
        "Zamówiono 5 szt. Cena: 100 zł netto do 10 szt., 80 zł netto powyżej 10 szt. Dostawa: 20 zł netto."
    )
    assert "500,00 zł + 20,00 zł = 520,00 zł" in out_match, out_match


@pytest.mark.parametrize("text", [
    "Zamówiono 1/2 szt. × 100 zł.",
    "Zamówiono 1 / 2 szt. × 100 zł.",
    "Cennik: 100 zł poniżej 10 szt., 80 zł od 10 szt. Zamówiono 1/2 szt.",
    "Cennik: 100 zł poniżej 20 szt., 80 zł od 20 szt. Zamówiono 15 opakowań po 10 szt.",
    "Cennik: 100 zł poniżej 20 szt., 80 zł od 20 szt. Zamówiono 15 × 10 szt.",
    "Cennik: 100 zł poniżej 20 szt., 80 zł od 20 szt. Zamówiono 15×10 szt.",
])
def test_fractional_quantities_and_po_or_times_quantities_skipped(text):
    out = facts.facts(text)
    assert not any(" × " in line for line in out), out


# ---------------------------------------------- basal/facts: durations, unspaced binary minus, unnamed currency rate

@pytest.mark.parametrize("text", [
    "Umowa z dnia 1 marca 2025 r. obowiązuje do końca roku.",
    "Umowa z dnia 1 marca 2025 r., płatność każdego miesiąca.",
    "Umowa z dnia 1 marca 2025 r., raport co tydzień.",
    "Umowa z dnia 1 marca 2025 r., płatność co miesiąc.",
    "Umowa z dnia 1 marca 2025 r., przegląd co rok.",
    "Umowa z dnia 1 marca 2025 r., w tym roku bez zmian.",
])
def test_bare_duration_words_in_non_duration_phrases_skipped(text):
    out = facts.facts(text)
    assert out == ["1 marca 2025 r. to sobota"], out


@pytest.mark.parametrize("text, want_sub", [
    ("Umowa z dnia 1 marca 2025 r., odpowiedź w terminie tygodnia.", "+ 1 tydzień"),
    ("Umowa z dnia 1 marca 2025 r., płatność w ciągu miesiąca.", "+ 1 miesiąc"),
    ("Umowa z dnia 1 marca 2025 r. na rok.", "+ 1 rok"),
    ("Umowa z dnia 1 marca 2025 r. przez miesiąc.", "+ 1 miesiąc"),
    ("Umowa z dnia 1 marca 2025 r., zwrot po upływie roku.", "+ 1 rok"),
    ("Umowa z dnia 1 marca 2025 r., przedłużona o rok.", "+ 1 rok"),
])
def test_bare_duration_words_with_duration_context_kept(text, want_sub):
    out = facts.facts(text)
    assert any(want_sub in line for line in out), out


def test_unspaced_binary_minus_after_amount_and_currency_stays_positive():
    out = facts.facts("Cena 500 zł -100 zł rabatu = 400 zł. VAT 23%.")
    assert not any("-100,00 zł" in line for line in out), out
    assert any("100,00 zł × 1,23 = 123,00 zł" in line for line in out), out

    out_netto = facts.facts("Cena 500 zł netto -100 zł rabatu = 400 zł. VAT 23%.")
    assert not any("-100,00 zł" in line for line in out_netto), out_netto

    out_unary = facts.facts("Wpłata 500 zł, -100 zł korekty.")
    assert out_unary == ["500,00 zł > -100,00 zł"], out_unary


@pytest.mark.parametrize("text", [
    "Faktura A: 1 000 USD. Faktura B: 500 euro. Kurs wynosi 3,90 zł.",
    "Faktura A: 1 000 CHF. Faktura B: 500 euro. Kurs wynosi 4,40 zł.",
    "Faktura A: 1 000 GBP. Faktura B: 500 euro. Kurs wynosi 5,10 zł.",
    "Faktura A: 1 000 dolarów. Faktura B: 500 euro. Kurs wynosi 3,90 zł.",
    "Faktura A: 1 000 franków. Faktura B: 500 euro. Kurs wynosi 4,40 zł.",
    "Faktura A: 1 000 funtów. Faktura B: 500 euro. Kurs wynosi 5,10 zł.",
])
def test_unnamed_rate_dropped_when_non_eur_currency_present(text):
    out = facts.facts(text)
    assert not any(" euro × " in line for line in out), out


def test_explicit_eur_rate_still_converts_when_other_currency_present():
    out1 = facts.facts("Faktura A: 1 000 USD. Faktura B: 500 euro. Kurs EUR wynosi 4,30 zł.")
    assert out1 == ["500 euro × 4,30 zł = 2 150,00 zł"], out1

    out2 = facts.facts("Faktura A: 1 000 USD. Faktura B: 500 euro. Kurs wynosi 4,30 zł (EUR/PLN).")
    assert out2 == ["500 euro × 4,30 zł = 2 150,00 zł"], out2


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
