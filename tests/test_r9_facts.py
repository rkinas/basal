"""Regression tests for Round-9 defects in basal/facts.py."""
import time

import pytest

from basal import facts


# ------------------------------------------------------------------ VAT_JOIN_OK: dashes, colons, netto/brutto, verbs

@pytest.mark.parametrize("text", [
    "Kwota 100 zł netto, VAT 23% lub 0% – zależnie od odbiorcy.",
    "Kwota 100 zł netto, VAT 23% lub 0% — zależnie od odbiorcy.",
    "Kwota 100 zł netto, VAT 23% lub 0% - zależnie od odbiorcy.",
    "Kwota 100 zł netto, VAT 23% i 0%: eksport.",
    "Kwota 100 zł netto, VAT 23% i 0% dotyczą odpowiednio kraju i eksportu.",
    "Kwota 100 zł netto, VAT 23% i 7,5% obowiązują w obu krajach.",
    "Kwota 100 zł netto, VAT 23% i 0% stosuje się przy eksporcie.",
    "Kwota 100 zł netto, VAT 23% i 0% mają zastosowanie w handlu międzynarodowym.",
    "Kwota 100 zł netto, VAT 23% lub 0% jest właściwa dla eksportu.",
    "Kwota 100 zł netto, VAT 23% i 0% są właściwe dla obu transakcji.",
    "Kwota 100 zł netto, VAT 23% lub 0% zależnie od odbiorcy.",
    "Kwota 100 zł netto, VAT 23% i 0% odpowiednio dla kraju i eksportu.",
    "Kwota 100 zł netto, VAT 23% i 0% dotyczą zamówień eksportowych.",
])
def test_vat_join_unsupported_rate_with_dash_colon_or_verb_suppresses_vat(text):
    assert facts._vat_rates(text) == set()
    assert facts.facts(text) == []


@pytest.mark.parametrize("text, want", [
    ("Kwota 100 zł netto, VAT 23% i 8% obowiązują od stycznia.", {23, 8}),
    ("Kwota 100 zł netto, VAT 23% lub 8% – w zależności od kategorii.", {23, 8}),
    ("Kwota 100 zł netto, VAT 23% oraz 5% brutto.", {23, 5}),
    ("Kwota 100 zł netto, VAT 23% oraz 5% netto.", {23, 5}),
    ("Kwota 100 zł netto, VAT 23% i 8%: usługi budowlane.", {23, 8}),
])
def test_vat_join_supported_rates_with_dash_verb_or_netto_brutto_preserved(text, want):
    assert facts._vat_rates(text) == want
    out = facts.facts(text)
    for r in want:
        k = f"1,{r:02d}"
        assert any(f"× {k}" in line for line in out), (r, out)


@pytest.mark.parametrize("text", [
    "Cena 1 000 zł netto. VAT 23% i 8% oprocentowania.",
    "Kwota 2 000 zł netto, VAT 23% oraz 5% rocznie.",
    "Kwota 1 000 zł netto. VAT 23% i 5% naliczanej prowizji.",
    "Kwota 1 000 zł netto. VAT 23% i 5% stosowanej marży.",
])
def test_vat_join_non_vat_rates_remain_excluded(text):
    assert facts._vat_rates(text) == {23}
    out = facts.facts(text)
    assert any("× 1,23" in line for line in out), out
    assert not any("1,08" in line or "1,05" in line for line in out), out


# ----------------------------------------------------------- _is_vat_before + pre_seg split on conjunctions

@pytest.mark.parametrize("text", [
    "Kwota 100 zł netto, 5% zaliczki i 23% VAT.",
    "Kwota 100 zł netto, 5% prowizji oraz 23% VAT.",
    "Kwota 100 zł netto, 5% marży i 23% VAT.",
    "Kwota 100 zł netto, 19% PIT oraz 23% VAT.",
    "Kwota 100 zł netto, 10% rabatu i 23% VAT.",
    "Kwota 100 zł netto, 5% zniżki i 23% VAT.",
    "Kwota 100 zł netto, 10% rabatu + 23% VAT.",
    "Kwota 100 zł netto, 5% odsetek lub 23% VAT.",
])
def test_vat_before_explicit_rate_after_joined_non_vat_percentage_kept(text):
    assert facts._vat_rates(text) == {23}
    out = facts.facts(text)
    assert any("100,00 zł × 1,23 = 123,00 zł" in line for line in out), out
    assert not any("1,05" in line or "1,10" in line or "1,19" in line for line in out), out


def test_vat_before_unjoined_non_vat_percentage_still_rejected():
    text = "Kwota 1 000 zł netto. Odsetki 8% VAT 23%."
    assert facts._vat_rates(text) == {23}
    out = facts.facts(text)
    assert any("1 000,00 zł × 1,23 = 1 230,00 zł" in line for line in out), out
    assert not any("1,08" in line for line in out), out


# ------------------------------------------------------------------ _durations: year & month names after DUR_WORD

@pytest.mark.parametrize("text", [
    "Umowa z 10 stycznia 2025 r., obowiązuje do roku 2026.",
    "Umowa z 10 stycznia 2025 r., obowiązuje od roku 2020.",
    "Umowa z 10 stycznia 2025 r., rozliczenie za rok 2025.",
    "Umowa z 10 stycznia 2025 r., zmiana od miesiąca marca.",
    "Umowa z 10 stycznia 2025 r., składka za miesiąc styczeń.",
    "Umowa z 10 stycznia 2025 r., opłata za miesiąc grudzień.",
    "Umowa z 10 stycznia 2025 r., obowiązuje do miesiąca października.",
    "Umowa z 10 stycznia 2025 r., plan na miesiąc luty.",
])
def test_durations_rejects_calendar_year_and_month_after_duration_word(text):
    assert facts._durations(text) == []
    assert facts.facts(text) == ["10 stycznia 2025 r. to piątek"]


@pytest.mark.parametrize("text, want", [
    ("Umowa z 10 stycznia 2025 r., płatność w terminie 1 roku.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r. zawarta na rok.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r., płatność za rok.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r., dostawa w ciągu miesiąca.", [(1, "m")]),
])
def test_durations_valid_unit_phrases_still_detected(text, want):
    assert facts._durations(text) == want
    out = facts.facts(text)
    assert any("+" in line for line in out), out


# ------------------------------------------------------------------ budgets & fees: SPEND_RANGE_AFTER and unspaced xN

@pytest.mark.parametrize("text", [
    "Budżet 5 000 zł × 2. Wydano 3 000 zł.",
    "Budżet 5 000 zł x2. Wydano 3 000 zł.",
    "Budżet 5 000 zł X2. Wydano 3 000 zł.",
    "Budżet 5 000 zł netto × 2. Wydano 3 000 zł.",
    "Budżet 10 000 zł. Wydano 500 zł x3.",
    "Budżet 10 000 zł. Wydano 500 zł X3.",
    "Budżet 10 000 zł. Wydano 500 zł x 3.",
])
def test_budget_and_spending_multipliers_including_unspaced_x_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text", [
    "Zamówiono 2 szt. × 100 zł. Dostawa 15 zł x2.",
    "Zamówiono 2 szt. × 100 zł. Dostawa 15 zł X3.",
    "Zamówiono 2 szt. × 100 zł. Dostawa 15 zł x 2.",
    "Zamówiono 2 szt. × 100 zł netto. Dostawa 15 zł netto x2.",
])
def test_delivery_fee_unspaced_multiplier_suppressed(text):
    out = facts.facts(text)
    assert not any(" + " in line for line in out), out


# ------------------------------------------------------------------ delivery fees: unconditional vs conditional/per-unit

@pytest.mark.parametrize("fee_clause", [
    "Dostawa 15 zł do 2 dni roboczych.",
    "Dostawa 15 zł od 10 marca.",
    "Dostawa 15 zł, wysyłka do 24 godzin.",
    "Dostawa 15 zł, płatność do 14 dni.",
    "Dostawa 15 zł od dnia 10 marca.",
    "Dostawa 15 zł za 2 dni.",
    "Dostawa 15 zł za tydzień.",
    "Dostawa 15 zł za dobrą cenę.",
    "Dostawa 15 zł za dobry produkt.",
    "Dostawa 15 zł za dobrowolne ubezpieczenie.",
])
def test_unconditional_delivery_fees_with_timeframes_dates_or_dobr_words_added(fee_clause):
    out = facts.facts(f"Zamówiono 2 szt. × 100 zł. {fee_clause}")
    assert "200,00 zł + 15,00 zł = 215,00 zł" in out, out


@pytest.mark.parametrize("fee_clause", [
    "Dostawa 15 zł, darmowa powyżej 500 zł.",
    "Dostawa 15 zł, gratis od 500 zł.",
    "Dostawa 15 zł tylko przy zamówieniu poniżej 200 zł.",
    "Dostawa 15 zł za godzinę.",
    "Dostawa 15 zł za tonę.",
    "Dostawa 15 zł/t.",
    "Dostawa 15 zł miesięcznie.",
    "Dostawa 15 zł za 10 kg.",
    "Dostawa 15 zł za dobę.",
    "Dostawa 15 zł za każdy dzień.",
    "Dostawa 15 zł za każdy tydzień.",
    "Dostawa 15 zł za 1 dzień.",
    "Dostawa 15 zł lub 25 zł.",
    "Dostawa 15 zł do 200 zł.",
    "Dostawa 15 zł od 500 PLN.",
    "Dostawa 15 zł do 100 EUR.",
    "Dostawa 15 zł do 100 euro.",
    "Dostawa 15 zł od 10 szt.",
])
def test_conditional_and_per_unit_delivery_fees_still_suppressed(fee_clause):
    out = facts.facts(f"Zamówiono 2 szt. × 100 zł. {fee_clause}")
    assert not any(" + " in line for line in out), out


# ------------------------------------------------------------------ _BIN_MINUS_AMT_CURR: parenthesized (netto)/(brutto)

@pytest.mark.parametrize("text", [
    "Kwota 1 000 zł (brutto) -100 zł.",
    "Kwota 1 000 zł (netto) -100 zł.",
    "Kwota 1 000 zł (brutto) \u2212100 zł.",
    "Kwota 1 000 zł (brutto) \u2013100 zł.",
    "Kwota 1 000 PLN (brutto) -100 PLN.",
])
def test_binary_minus_after_parenthesized_netto_brutto_stays_positive(text):
    out = facts.facts(text)
    assert out == ["1 000,00 zł > 100,00 zł"], out


def test_unary_minus_after_comma_following_parenthesized_brutto_stays_negative():
    out = facts.facts("Kwota 1 000 zł (brutto), -100 zł.")
    assert out == ["1 000,00 zł > -100,00 zł"], out


# ------------------------------------------------------------------ 200k-char linear-time adversarial checks

@pytest.mark.parametrize("name, text", [
    ("vat_join_verbs", "VAT 23%" + " i 8% dotyczą" * 16_000),
    ("vat_pre_seg_conj", "Kwota 100 zł, 5% zaliczki i " * 7_500 + "23% VAT."),
    ("dur_year_after", "Umowa od roku 2020 " * 11_000),
    ("dur_month_after", "Umowa od miesiąca marca " * 9_000),
    ("fee_cond_digits", "Zamówiono 2 szt. × 100 zł. Dostawa 15 zł do " + "111 " * 50_000 + "dni."),
    ("fee_per_unit_ws", "Zamówiono 2 szt. × 100 zł. Dostawa 15 zł" + " " * 200_000 + "za dobrą cenę."),
    ("budget_mul_ws", "Budżet 5 000 zł" + " " * 200_000 + "x2. Wydano 1 000 zł."),
    ("bin_minus_ws", "Kwota 1 000 zł (brutto)" + " " * 200_000 + "-100 zł."),
], ids=lambda x: x if isinstance(x, str) and len(x) < 40 else "")
def test_new_regexes_linear_time_on_200k_adversarial_inputs(name, text):
    assert len(text) >= 200_000
    t0 = time.perf_counter()
    facts.facts(text)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"{name}: facts() took {elapsed:.3f}s on {len(text)}-char input"


# ------------------------------------------------------------------ Pre-submission edge cases (VAT, durations, fees)

@pytest.mark.parametrize("text", [
    "Kwota 100 zł netto, VAT 23% i 10% – prowizja.",
    "Kwota 100 zł netto, VAT 23% i 8% – prowizja.",
    "Kwota 100 zł netto, VAT 23% i 8% - prowizja.",
    "Kwota 100 zł netto, VAT 23% i 8%: marża.",
    "Kwota 100 zł netto, VAT 23% i 8% - odsetki ustawowe.",
    "Kwota 100 zł netto, VAT 23% i 8% – zaliczka.",
    "Kwota 100 zł netto, VAT 23% i 8% – w skali roku.",
    "Kwota 100 zł netto, VAT 23% i 5% jest dodatkową marżą.",
    "Kwota 100 zł netto, VAT 23% i 5% (jest to prowizja).",
    "Kwota 100 zł netto, VAT 23% i 5% jest w skali roku.",
    "Cena 1 000 zł netto, VAT 23% i 10% wyłącznie jako marża.",
    "Cena 1 000 zł netto, VAT 23% i 8% stosowane jako prowizja.",
    "Cena 1 000 zł netto, VAT 23% i 8% netto jako prowizja.",
    "Cena 1 000 zł netto, VAT 23% i 8% wyłącznie w skali roku.",
])
def test_vat_join_dash_colon_or_copula_non_vat_rate_excluded(text):
    assert facts._vat_rates(text) == {23}
    out = facts.facts(text)
    assert any("× 1,23 =" in line for line in out), out
    assert not any("1,08" in line or "1,05" in line or "1,10" in line for line in out), out


@pytest.mark.parametrize("text", [
    "Cena 1 000 zł netto, VAT 23% lub 0% (po odliczeniu rabatu).",
    "Cena 1 000 zł netto, VAT 23% lub 0% (z uwzględnieniem rabatu).",
    "Cena 1 000 zł netto, VAT 23% lub 0% (w przypadku zaliczki).",
    "Cena 1 000 zł netto, VAT 23% lub 0% – po odliczeniu rabatu.",
    "Cena 1 000 zł netto, VAT 23% lub 0% jest naliczane po odliczeniu rabatu.",
])
def test_vat_join_parenthetical_or_dash_qualification_preserves_unsupported_rate_suppression(text):
    assert facts._vat_rates(text) == set()
    assert facts.facts(text) == []


def test_vat_join_supported_copula_sentence_preserved():
    text = "Kwota 100 zł netto, VAT 23% i 8% są stosowane na towary."
    assert facts._vat_rates(text) == {23, 8}


@pytest.mark.parametrize("text, want", [
    ("Kwota 100 zł netto. Rabat na towary i usługi 5% (VAT 23%).", {23}),
    ("Kwota 100 zł netto. Prowizja za kupno i sprzedaż 5% (VAT 23%).", {23}),
    ("Kwota 100 zł netto. Nie dotyczy towarów i usług 8% VAT.", set()),
    ("Kwota 100 zł netto. Nie obowiązuje dla firm i osób 8% VAT.", set()),
    ("Kwota 100 zł netto, 10% marży, prowizja na towary i 5% VAT.", set()),
    ("Kwota 1 000 zł netto. 10% rabatu i 5% (VAT 23%).", {23}),
    ("Kwota 1 000 zł netto. 10% zaliczki i 5% (VAT 23%).", {23}),
    ("Kwota 1 000 zł netto. 10% prowizji oraz 5% (VAT 23%).", {23}),
])
def test_vat_pre_seg_does_not_split_noun_phrase_conjunction(text, want):
    assert facts._vat_rates(text) == want


@pytest.mark.parametrize("text, want", [
    ("Umowa z 10 stycznia 2025 r., czynsz za miesiąc 2500 zł.", [(1, "m")]),
    ("Umowa z 10 stycznia 2025 r., czynsz za miesiąc 2000 zł.", [(1, "m")]),
    ("Umowa z 10 stycznia 2025 r., wynajem na tydzień 1500 zł.", [(1, "w")]),
    ("Umowa z 10 stycznia 2025 r., przez tydzień 2000 osób odwiedziło targi.", [(1, "w")]),
    ("Umowa z 10 stycznia 2025 r., składka za rok 2400 zł.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r., składka za rok 2020 zł.", [(1, "y")]),
    ("Składka za rok 2020,00 zł od 01.01.2026.", [(1, "y")]),
    ("Abonament za rok 1999,99 zł od 01.01.2026.", [(1, "y")]),
    ("Abonament za rok 2000,50 PLN od 01.01.2026.", [(1, "y")]),
    ("Abonament za rok 2000 netto od 01.01.2026.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r., przez rok 3000 uczniów skorzystało z kursu.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r., przez rok 2000 osób skorzystało z kursu.", [(1, "y")]),
    ("Umowa z 10 stycznia 2025 r., w ciągu tygodnia marzec przyniósł wzrost.", [(1, "w")]),
])
def test_durations_preserves_numeric_amounts_and_counts_after_duration_word(text, want):
    assert facts._durations(text) == want
    out = facts.facts(text)
    assert any("+" in line for line in out), out


@pytest.mark.parametrize("fee_clause", [
    "Dostawa 25 zł do 5 kg.",
    "Dostawa 25 zł do 500 g.",
    "Transport 40 zł do 30 km.",
    "Dostawa 25 zł do 10 paczek.",
    "Dostawa 25 zł do 2 palet.",
    "Dostawa 25 zł do 3 opak.",
    "Dostawa 25 zł do 50 m².",
    "Dostawa 25 zł od 100–500 zł.",
    "Dostawa 25 zł od 100 - 500 zł.",
])
def test_delivery_fee_physical_units_and_ranges_suppressed(fee_clause):
    out = facts.facts(f"Zamówiono 2 szt. × 100 zł. {fee_clause}")
    assert not any(" + " in line for line in out), out


def test_delivery_fee_month_abbreviation_still_emitted():
    out = facts.facts("Zamówiono 2 szt. × 100 zł. Dostawa 15 zł do 3 m-cy.")
    assert "200,00 zł + 15,00 zł = 215,00 zł" in out, out
