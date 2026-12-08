"""Regression tests for Polish arithmetic facts and task extraction edge cases."""
import asyncio
import time

import pytest

from basal import facts, tasks
from tests.test_server import FakeServer
from tests.test_tasks import by_text


# ----------------------------------------- 1. basal/facts: subtraction between products

@pytest.mark.parametrize("text", [
    "Koszt to 2 × 100 zł \u2212 3 × 10 zł.",
    "Koszt to 2 × 100 zł - 3 × 10 zł.",
    "Koszt to 2 × 100 zł \u2013 3 × 10 zł.",
    "Koszt to 2 × 100 zł -3 × 10 zł.",
    "Koszt to 2 × 100 zł \u22123 × 10 zł.",
    "Koszt to 2 × 100 zł\u22123 × 10 zł.",
    "Koszt to (2 × 100 zł) \u2212 (3 × 10 zł).",
    "Koszt to 2 × 100 zł \u2212 (3 × 10 zł).",
    "Koszt to 2 × 100 zł netto \u2212 3 × 10 zł netto.",
    "Koszt to 2 × 100 zł (towar) \u2212 3 × 10 zł (rabat).",
    "Koszt to 2 × 100 zł/szt. \u2212 3 × 10 zł/szt.",
    "Koszt to 2 × 100 zł/szt. netto - 3 × 10 zł/szt. netto.",
    "Koszt to 2 × 100 zł za sztukę netto - 3 × 10 zł za sztukę netto.",
    "Koszt to 2 × 100 zł/kg - 3 × 10 zł/kg.",
    "Koszt to 2 × 100 zł/l - 3 × 10 zł/l.",
    "Koszt to 2 × 100 zł/m - 3 × 10 zł/m.",
    "Koszt to 2 × 100 zł/m2 - 3 × 10 zł/m2.",
    "Koszt to 2 × 100 zł/m² - 3 × 10 zł/m².",
    "Koszt to 2 × 100 zł za kg brutto - 3 × 10 zł za kg brutto.",
    "Koszt to 2 × 100 zł netto/kg - 3 × 10 zł netto/kg.",
    "Koszt to 2 × 100 zł minus 3 × 10 zł.",
    "Koszt to 2 × 100 zł odjąć 3 × 10 zł.",
    "Koszt to 2 × 100 zł pomniejszone o 3 × 10 zł.",
    "Koszt to 2 × 100 zł po odjęciu 3 × 10 zł.",
    "Koszt to 2 × 100 zł \u2212 3 × 10 zł. Dostawa 15 zł.",
    "Koszt to 2 × 100 zł \u2212 rabat 3 × 10 zł.",
])
def test_product_subtraction_keeps_lines_but_omits_additive_sum_and_delivery(text):
    out = facts.facts(text)
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert "3 × 10,00 zł = 30,00 zł" in out, out
    assert not any(" + " in line or "230,00 zł" in line for line in out), out


def test_product_subtraction_with_unit_quantity_omits_sum_and_delivery():
    out = facts.facts("Koszt to 2 × 100 zł + 3 × 50 zł \u2212 1 × 10 zł. Dostawa 15 zł.")
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert "3 × 50,00 zł = 150,00 zł" in out, out
    assert not any(" + " in line for line in out), out


@pytest.mark.parametrize("text", [
    "Zamówiono 2 × 100 zł (krzesło-biurowe) oraz 3 × 50 zł (stół-konferencyjny).",
    "Zamówiono 2 × 100 zł \u2013 krzesła, oraz 3 × 50 zł \u2013 stoły.",
    "Pozycja A \u2013 2 × 100 zł, pozycja B \u2013 3 × 50 zł.",
    "Pozycja A-1: 2 × 100 zł, pozycja B-2: 3 × 50 zł.",
    "Zamówiono 2 × 100 zł za e-booki i 3 × 50 zł za audiobooki.",
])
def test_hyphenated_names_and_prose_dashes_still_sum_products(text):
    out = facts.facts(text)
    assert "200,00 zł + 150,00 zł = 350,00 zł" in out, out


def test_bullet_dashed_products_not_misread_as_subtraction():
    out_lines = facts.facts("- 2 × 10 zł\n- 3 × 20 zł")
    assert "2 × 10,00 zł = 20,00 zł" in out_lines and "3 × 20,00 zł = 60,00 zł" in out_lines, out_lines
    out_semi = facts.facts("Pozycje: - 2 × 10 zł; - 3 × 20 zł")
    assert "20,00 zł + 60,00 zł = 80,00 zł" in out_semi, out_semi


# ----------------------------------------- 2. basal/facts: incomplete product lists

@pytest.mark.parametrize("text", [
    "Sprzedaż 2 × 10 zł i 0,5 × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 0,5 × 40 zł i 2 × 10 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 1.5 × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 kg × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 * 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 x 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 3 x 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i ½ × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 2 m² × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 10000 × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 1 000 × 40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 3 × 40,5 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 3 × 40 EUR. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł/szt. × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł za sztukę × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł za szt. × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł/kg × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł/szt. netto × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i $1 000 × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i €1 000 × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 2 × -40 zł. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł, 3 × 20 zł i 0,5 × 40 zł. Dostawa 10 zł.",
])
def test_incomplete_product_list_omits_partial_subtotal_and_delivery(text):
    out = facts.facts(text)
    assert "2 × 10,00 zł = 20,00 zł" in out, out
    assert not any(" + " in line for line in out), out


def test_incomplete_product_list_with_unit_quantity_omits_delivery():
    out = facts.facts("Sprzedaż 1 × 10 zł i 0,5 × 40 zł. Dostawa 10 zł.")
    assert not any(" + " in line for line in out), out


def test_price_first_unaccounted_product_consumes_unit_price():
    for text in (
        "Sprzedaż 2 × 10 zł i 40 zł × 0,5. Limit 30 zł.",
        "Sprzedaż 2 × 10 zł i 40 zł/szt. × 0,5. Limit 30 zł.",
        "Sprzedaż 2 × 10 zł i 40 zł za sztukę × 0,5. Limit 30 zł.",
    ):
        out = facts.facts(text)
        assert "2 × 10,00 zł = 20,00 zł" in out, out
        assert not any("40,00 zł" in line for line in out), (text, out)

    out_vat = facts.facts("Kwoty: 1 zł, 2 zł, 3 zł. Sprzedaż 2 × 10 zł i 40 zł netto × 0,5. Limit 30 zł. VAT 23%.")
    assert "2 × 10,00 zł = 20,00 zł" in out_vat, out_vat
    assert not any("40,00 zł" in line or "49,20 zł" in line for line in out_vat), out_vat


@pytest.mark.parametrize("text, wants", [
    ("Sprzedaż 2 × 10 zł (format 20 × 30 cm) i 3 × 20 zł. Dostawa 10 zł.",
     ["20,00 zł + 60,00 zł = 80,00 zł", "80,00 zł + 10,00 zł = 90,00 zł"]),
    ("Sprzedaż 2 × 10 zł (model X) i 3 × 20 zł. Dostawa 10 zł.",
     ["20,00 zł + 60,00 zł = 80,00 zł", "80,00 zł + 10,00 zł = 90,00 zł"]),
    ("Sprzedaż 2 × 10 zł (opakowanie 2 × 5 szt.). Dostawa 10 zł.",
     ["2 × 10,00 zł = 20,00 zł", "20,00 zł + 10,00 zł = 30,00 zł"]),
])
def test_non_price_multiplications_do_not_suppress_product_totals(text, wants):
    out = facts.facts(text)
    for w in wants:
        assert w in out, (w, out)


# ----------------------------------------- 3. basal/facts: partitive spending

@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Wydano połowę z 200 zł.",
    "Budżet 1000 zł. Wydano 3/4 z kwoty 200 zł.",
    "Budżet 1000 zł. Wydano 3\u20444 z kwoty 200 zł.",
    "Budżet 1000 zł. Wydano 3\u22154 z kwoty 200 zł.",
    "Budżet 1000 zł. Wydano 1/3 z 300 zł.",
    "Budżet 1000 zł. Wydano część z 200 zł.",
    "Budżet 1000 zł. Wydano część kwoty 200 zł.",
    "Budżet 1000 zł. Wydano połowę kwoty 200 zł.",
    "Budżet 1000 zł. Wydano 3/4 kwoty 200 zł.",
    "Budżet 1000 zł. Wydano ½ z 200 zł.",
    "Budżet 1000 zł. Wydano ćwierć z 200 zł.",
    "Budżet 1000 zł. Wydano ułamek z 200 zł.",
    "Budżet 1000 zł. Wydano 50% z 200 zł.",
    "Budżet 1000 zł. Wydano 50 procent z 200 zł.",
    "Budżet 1000 zł. Wydano 25% kwoty 200 zł.",
    "Budżet 1000 zł. Wydano 0,5 z 200 zł.",
    "Budżet 1000 zł. Wydano jedną trzecią z 300 zł.",
    "Budżet 1000 zł. Wydano trzy czwarte z 200 zł.",
    "Budżet 1000 zł. Wydano z 200 zł połowę.",
    "Wydano połowę z 200 zł, a budżet wynosi 1000 zł.",
    "Budżet 1000 zł. Wydano 1/2 kwoty, czyli połowę z 200 zł.",
    "Budżet 1000 zł. Wydano 50% z kwoty VAT 200 zł.",
    "Budżet 1000 zł. Wydano z 23% VAT 50% z 200 zł.",
    "Budżet 1000 zł. Wydano z VAT 23% 50% z 200 zł.",
    "Budżet 1000 zł. Wydano z kwoty VAT 50% z 200 zł.",
])
def test_partitive_spending_omits_budget_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text, want", [
    ("Budżet 1000 zł. Wydano 1/2 kwoty, czyli 500 zł.",
     "budżet 1 000,00 zł \u2212 wydano 500,00 zł = 500,00 zł"),
    ("Budżet 1000 zł. Wydano połowę kwoty, tj. 500 zł.",
     "budżet 1 000,00 zł \u2212 wydano 500,00 zł = 500,00 zł"),
    ("Budżet 1000 zł. Wydano 50% kwoty, czyli 500 zł.",
     "budżet 1 000,00 zł \u2212 wydano 500,00 zł = 500,00 zł"),
    ("Budżet 1000 zł. Wydano na części 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano na część A 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano na fakturę 1/2026 kwotę 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano na fakturę nr 3/12 kwotę 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano w ciągu pół roku 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano (VAT 23%) 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano (23% VAT) 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano z VAT 23% kwotę 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
])
def test_non_partitive_and_appositive_spending_still_emits_remainder(text, want):
    out = facts.facts(text)
    assert want in out, out


# ----------------------------------------- 4. basal/facts: negative tier prices

@pytest.mark.parametrize("text", [
    "Cena 10 zł za sztukę do 9 sztuk, -5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk, \u22125 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk, \u2212 5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk, \u20135 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk, -5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk. Dostawa 15 zł.",
    "-5 zł za sztukę od 10 sztuk. Cena 10 zł za sztukę do 9 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk.\n-5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk oraz \u2212 5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
])
def test_negative_tier_price_is_skipped_and_never_flipped_positive(text):
    out = facts.facts(text)
    assert not any("20 × 5,00 zł" in line or "100,00 zł" in line or " + " in line for line in out), out


def test_non_negative_tier_prices_still_work():
    out = facts.facts("Cena 10 zł za sztukę do 9 sztuk, 5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.")
    assert "20 ≥ 10; 20 × 5,00 zł = 100,00 zł" in out, out

    out_bullet = facts.facts("Cennik:\n- 10 zł za sztukę do 9 sztuk\n- 5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.")
    assert "20 ≥ 10; 20 × 5,00 zł = 100,00 zł" in out_bullet, out_bullet

    out_zero = facts.facts("Cena 10 zł za sztukę do 9 sztuk, 0 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.")
    assert "20 ≥ 10; 20 × 0,00 zł = 0,00 zł" in out_zero, out_zero


# ----------------------------------------- 5. basal/facts: hypothetical conditional spending

@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Gdyby wydano 200 zł, zamówienie zostałoby anulowane.",
    "Budżet 1000 zł. Gdyby na sprzęt wydano 200 zł, zamówienie zostałoby anulowane.",
    "Budżet 1000 zł. Gdyby z budżetu wydano 200 zł, zamówienie zostałoby anulowane.",
    "Budżet 1000 zł. Jeśliby wydano 200 zł, brakłoby środków.",
    "Budżet 1000 zł. Jeżeliby wykorzystano 200 zł, projekt przekroczyłby limit.",
    "Budżet 1000 zł. Jeśli by wydano 200 zł, zamówienie zostałoby anulowane.",
    "Budżet 1000 zł. Jeżeli by wydatkowano 200 zł, zamówienie zostałoby anulowane.",
    "Budżet 1000 zł. Gdyby (mimo zaleceń, bez zgody) wydano 200 zł, limit zostałby przekroczony.",
    "Budżet 1000 zł. W takim przypadku wydano by 200 zł.",
    "Budżet 1000 zł. Gdyby zatwierdzono wniosek, wydano by 200 zł.",
    "Gdyby budżet wynosił 1000 zł, wydano by 200 zł.",
    "Gdyby budżet wynosił 1000 zł i wydano 200 zł, zostałoby 800 zł.",
    "Budżet 1000 zł, a gdyby wydano 200 zł, zabrakłoby środków.",
    "Budżet 1000 zł. Gdyby, jak planowano, wydano 200 zł, zabrakłoby środków.",
    "Budżet 1000 zł. Gdyby jednak, jak ustalono, wydano 200 zł, limit zostałby przekroczony.",
    "Budżet 1000 zł. Jeśliby, mimo zastrzeżeń, wydano 200 zł, brakłoby środków.",
    "Budżet 1000 zł. Wtedy by wydano 200 zł.",
    "Budżet 1000 zł. Gdyby zatwierdzono wniosek, to by wydano 200 zł.",
    "Budżet 1000 zł. Wtedy by, jak planowano, wydano 200 zł.",
])
def test_hypothetical_conditional_spending_omits_budget_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text, want", [
    ("Budżet 1000 zł. Wydano 200 zł (gdyby była potrzeba, zwiększymy budżet).",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Wydano 200 zł, gdyby zabrakło środków, trzeba dopłacić.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Gdyby nie dotacja, projekt upadłby. Budżet 1000 zł. Wydano 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Gdyby zabrakło, trzeba dopłacić. Budżet 1000 zł. Wydano 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Gdyby zabrakło środków, byłby problem; wydano 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. Gdyby zabrakło, trzeba dopłacić, a faktycznie wydano 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
    ("Budżet 1000 zł. By przyspieszyć prace, wydano 200 zł.",
     "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł"),
])
def test_non_conditional_spending_alongside_unrelated_gdyby_still_emits_remainder(text, want):
    out = facts.facts(text)
    assert want in out, out


# ----------------------------------------- 6. basal/facts: table slash separators & negative amounts

@pytest.mark.parametrize("text, wants", [
    ("Umowa z 2026-01-15 / 14 dni na zapłatę.",
     ["15 stycznia 2026 r. to czwartek",
      "15 stycznia 2026 r. + 14 dni (kalendarzowo) = 29 stycznia 2026 r. (czwartek)"]),
    ("2026-01-15 / 3 × 100 zł, 2 × 50 zł.",
     ["3 × 100,00 zł = 300,00 zł", "2 × 50,00 zł = 100,00 zł", "300,00 zł + 100,00 zł = 400,00 zł"]),
    ("Zamówienie FV12/2026 / 50 szt. Cennik: 100 zł od 1 do 40 szt., 80 zł od 41 do 100 szt.",
     ["41 ≤ 50 ≤ 100; 50 × 80,00 zł = 4 000,00 zł"]),
    ("Dziś jest 2026-01-15. Wniosek FV12/2026 / 5 dni temu.",
     ["5 dni przed 15 stycznia 2026 r. to 10 stycznia 2026 r."]),
    ("Pozycja 1/\n14 dni od 2026-01-15.",
     ["15 stycznia 2026 r. + 14 dni (kalendarzowo) = 29 stycznia 2026 r. (czwartek)"]),
])
def test_table_field_slashes_do_not_drop_durations_quantities_or_products(text, wants):
    out = facts.facts(text)
    for w in wants:
        assert w in out, (w, out)


@pytest.mark.parametrize("text", [
    "Data 15 stycznia 2026 r. Termin 1/2 dni.",
    "Data 15 stycznia 2026 r. Termin 1\u20442 dni.",
    "Data 15 stycznia 2026 r. Termin 1\u22152 dni.",
    "Zamówiono 1/2 × 100 zł.",
    "Cennik: 100 zł poniżej 10 szt.; 80 zł od 10 szt. Zamówiono 1/2 szt.",
])
def test_true_fraction_denominators_remain_excluded_in_continues(text):
    out = facts.facts(text)
    assert not any(" + " in line or " × " in line for line in out), out


@pytest.mark.parametrize("text", [
    "Budżet: 5 000,00 zł. Wykorzystano \u20131 000,00 zł.",
    "Budżet: 5 000,00 zł. Wykorzystano -1 000,00 zł.",
    "Budżet: 5 000,00 zł. Wykorzystano \u22121 000,00 zł.",
    "Budżet: 5 000,00 zł. Wykorzystano \u2212 1 000,00 zł.",
    "Budżet: -5 000,00 zł. Wykorzystano 1 000,00 zł.",
    "Budżet: \u20135 000,00 zł. Wykorzystano 1 000,00 zł.",
    "Budżet: 0,00 zł. Wykorzystano 1 000,00 zł.",
])
def test_negative_or_zero_budget_and_negative_spending_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text", [
    "2 × 100,00 zł. Dostawa \u201320,00 zł.",
    "2 × 100,00 zł. Dostawa: -20,00 zł.",
    "2 × 100,00 zł. Dostawa \u221220,00 zł.",
    "2 × 100,00 zł. Dostawa \u2212 20,00 zł.",
])
def test_negative_delivery_fee_omits_delivery_total(text):
    out = facts.facts(text)
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert not any(" + " in line for line in out), out


@pytest.mark.parametrize("text, want", [
    ("- Budżet 5 000,00 zł. Wydano 1 000,00 zł.",
     "budżet 5 000,00 zł \u2212 wydano 1 000,00 zł = 4 000,00 zł"),
    ("Budżet \u2013 5 000,00 zł. Wykorzystano \u2013 1 000,00 zł.",
     "budżet 5 000,00 zł \u2212 wykorzystano 1 000,00 zł = 4 000,00 zł"),
    ("Zamówiono 2 × 100,00 zł.\n- Dostawa 20,00 zł.",
     "200,00 zł + 20,00 zł = 220,00 zł"),
    ("Zamówiono 2 × 100,00 zł. Dostawa \u2013 20,00 zł.",
     "200,00 zł + 20,00 zł = 220,00 zł"),
])
def test_list_and_prose_dashes_still_preserve_positive_budget_and_delivery(text, want):
    out = facts.facts(text)
    assert want in out, out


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


# ----------------------------------------- 10. Linear-time adversarial checks

@pytest.mark.parametrize("name, text", [
    ("product_sub_spaces", "Zamówiono 2 × 100 zł netto" + " " * 200_000 + "oraz 3 × 110 zł."),
    ("product_sub_words", "Zamówiono 2 × 100 zł " + "pomniejszone " * 16_000 + "oraz 3 × 110 zł."),
    ("product_mul_ops", "Zamówiono 2 × 10 zł " + "× " * 100_000 + "koniec."),
    ("cond_spend_long", "Budżet 1000 zł. " + "Gdyby " + "a " * 100_000 + "wydano 200 zł."),
    ("partitive_spend_many", "Budżet 1 000 000 zł. " + "Wydano 10 zł, " * 15_000 + "koniec."),
    ("subj_inf_long", "Budżet 1000 zł. Prosili, żeby " + "kupić " * 35_000 + "wydano 200 zł."),
    ("md_stars_long", "Zamówiono 2 × 50 zł " + "*a " * 70_000 + "koniec."),
    ("sub_tail_minus_long", "Zamówiono 2 × 50 zł " + "minus " * 35_000 + "koniec."),
], ids=lambda x: x if isinstance(x, str) and len(x) < 40 else "")
def test_new_facts_guards_linear_time_on_200k_inputs(name, text):
    assert len(text) >= 200_000
    t0 = time.perf_counter()
    facts.facts(text)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5, f"{name} took {elapsed:.2f}s"


# ----------------------------------------- 11. basal/tasks: second_round media/images/detail preservation

def test_second_round_preserves_media_images_and_detail():
    media_payload = [{"type": "audio", "data": "AA=="}]
    images_payload = ["data:image/png;base64,iVBORw0KGgo="]
    body = {
        "state": "Total: 120 EUR\nItem A | 50 EUR",
        "lang": "en",
        "facts": "off",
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
    assert r2["facts"] == "off"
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


# ----------------------------------------- 15. basal/facts: en-dash fraction denominators & unspaced minus after , / ;

@pytest.mark.parametrize("text", [
    "Kwota \u20131/2 zł. VAT 23%.",
    "Data 15 stycznia 2026 r. Termin \u20131/2 dni.",
    "Zamówiono \u20131/2 × 100 zł.",
    "Kwota \u20131/2 euro, kurs 4,30 zł.",
    "Cennik: 100 zł poniżej 10 szt.; 80 zł od 10 szt. Zamówiono \u20131/2 szt.",
])
def test_en_dash_fraction_denominators_are_excluded(text):
    out = facts.facts(text)
    assert not any("2,00" in x or "200,00" in x or "8,60" in x or " + 2 dni" in x or " × " in x for x in out), out


@pytest.mark.parametrize("text", [
    "Cena 10 zł za sztukę do 9 sztuk,-5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk;-5 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Cena 10 zł za sztukę do 9 sztuk,\u20135 zł za sztukę od 10 sztuk. Zamówiono 20 sztuk.",
    "Budżet,-5000 zł. Wydano 200 zł.",
    "Budżet;-5000 zł. Wydano 200 zł.",
    "Budżet 5000 zł,wydano,-200 zł.",
    "Budżet 5000 zł;wydano;-200 zł.",
    "Budżet 5000 zł. Wydano {-200 zł}.",
    "Budżet 5000 zł. Wydano «-200 zł».",
    "Zamówiono 2 × 100 zł,dostawa,-20 zł.",
    "Zamówiono 2 × 100 zł;dostawa;-200 zł.",
])
def test_unspaced_minus_after_comma_semicolon_brace_or_guillemet_rejected(text):
    out = facts.facts(text)
    assert not any(
        "20 × 5,00" in line or line.startswith("budżet ") or " + " in line
        for line in out
    ), (text, out)


# ----------------------------------------- 16. basal/facts: product discount subtraction & trailing subtracted amount

@pytest.mark.parametrize("text", [
    "2 × 100 zł - rabat 3 × 10 zł.",
    "2 × 100 zł \u2013 rabat 3 × 10 zł.",
    "2 × 100 zł - upust 3 × 10 zł.",
    "2 × 100 zł - zniżka 3 × 10 zł.",
    "2 × 100 zł - zwrot 3 × 10 zł.",
    "2 × 100 zł, odjęto 3 × 10 zł.",
    "2 × 100 zł, odliczono 3 × 10 zł.",
    "2 × 100 zł po odliczeniu 3 × 10 zł.",
])
def test_product_discount_noun_or_odjeto_suppresses_additive_sum(text):
    out = facts.facts(text)
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert "3 × 10,00 zł = 30,00 zł" in out, out
    assert not any(" + " in line or "230,00 zł" in line for line in out), out


@pytest.mark.parametrize("text", [
    "Koszt to 2 × 100 zł \u2212 50 zł. Dostawa 15 zł.",
    "Koszt to 2 × 100 zł - 50 zł. Dostawa 15 zł.",
    "Koszt to 2 × 100 zł \u2013 50 zł. Dostawa 15 zł.",
    "2 × 100 zł + 3 × 10 zł - 50 zł. Dostawa 15 zł.",
    "2 × 100 zł minus 50 zł. Dostawa 15 zł.",
    "2 × 100 zł odjąć 50 zł. Dostawa 15 zł.",
    "2 × 100 zł, odjęto 50 zł. Dostawa 15 zł.",
    "2 × 100 zł pomniejszone o 50 zł. Dostawa 15 zł.",
    "2 × 100 zł po odjęciu 50 zł. Dostawa 15 zł.",
    "2 × 100 zł - rabat 50 zł. Dostawa 15 zł.",
    "1 × 100 zł \u2212 50 zł. Dostawa 15 zł.",
])
def test_trailing_subtracted_money_after_products_omits_subtotal_and_delivery(text):
    out = facts.facts(text)
    assert not any(" + " in line for line in out), (text, out)


@pytest.mark.parametrize("text, want", [
    ("2 × 100 zł netto - rabat nie dotyczy, oraz 3 × 10 zł netto.", "200,00 zł + 30,00 zł = 230,00 zł"),
    ("2 × 100 zł - zestaw A, 3 × 10 zł - zestaw B.", "200,00 zł + 30,00 zł = 230,00 zł"),
    ("Zamówiono 2 × 100 zł, dostawa \u2013 15 zł.", "200,00 zł + 15,00 zł = 215,00 zł"),
])
def test_non_subtraction_product_descriptions_and_delivery_dash_still_sum(text, want):
    out = facts.facts(text)
    assert want in out, (text, out)


# ----------------------------------------- 17. basal/facts: unaccounted multiplications & Markdown emphasis

@pytest.mark.parametrize("text", [
    "Sprzedaż 2 × 10 zł i 3 × 50 gr. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 3 × 50 groszy. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 50 gr × 3. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 × 40 dolarów. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 × 40 funtów. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 × 40 franków. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 × PLN 40. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i PLN 40 × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i EUR 40 × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i USD 40 × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 × (40 zł). Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i (40 zł) × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 40 zł/szt. (netto) × 0,5. Dostawa 10 zł.",
    "Sprzedaż 2 × 10 zł i 0,5 szt. (netto) × 40 zł. Dostawa 10 zł.",
])
def test_extended_unaccounted_multiplications_omit_partial_subtotal_and_delivery(text):
    out = facts.facts(text)
    assert "2 × 10,00 zł = 20,00 zł" in out, out
    assert not any(" + " in line for line in out), (text, out)


@pytest.mark.parametrize("text", [
    "Sprzedaż 0,5 × 40 zł. Limit 30 zł.",
    "Sprzedaż 40 zł × 0,5. Limit 30 zł.",
    "Sprzedaż 0,5 × (40 zł). Limit 30 zł.",
    "Sprzedaż (40 zł) × 0,5. Limit 30 zł.",
    "Sprzedaż 40 zł/szt. (netto) × 0,5. Limit 30 zł.",
    "Kwoty: 1 zł, 2 zł, 3 zł. Sprzedaż 0,5 × 40 zł netto. Limit 30 zł. VAT 23%.",
])
def test_standalone_unaccounted_multiplication_consumes_unit_price_in_any_sentence(text):
    out = facts.facts(text)
    assert not any("40,00 zł" in line or "49,20 zł" in line for line in out), (text, out)


@pytest.mark.parametrize("text, wants", [
    ("Zamówiono 2 × 50 zł daje *100 zł*. Dostawa 10 zł.",
     ["2 × 50,00 zł = 100,00 zł", "100,00 zł + 10,00 zł = 110,00 zł"]),
    ("Zamówiono 2 × 50 zł daje **100 zł**. Dostawa 10 zł.",
     ["2 × 50,00 zł = 100,00 zł", "100,00 zł + 10,00 zł = 110,00 zł"]),
])
def test_markdown_emphasis_around_price_does_not_trigger_unaccounted_multiplication(text, wants):
    out = facts.facts(text)
    for w in wants:
        assert w in out, (w, out)


# ----------------------------------------- 18. basal/facts: partitive spending additions & false-positive exemptions

@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Wydano jedną drugą z 200 zł.",
    "Budżet 1000 zł. Wydano jedną drugą kwoty 200 zł.",
    "Budżet 1000 zł. Wydano 0,5 wartości 200 zł.",
    "Budżet 1000 zł. Wydano 50% wartości 200 zł.",
    "Budżet 1000 zł. Wydano z 200 zł netto (według faktury VAT) połowę.",
])
def test_partitive_spending_jedna_druga_wartosci_and_post_parens_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), (text, out)


@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Wydano (23 proc. VAT) 200 zł.",
    "Budżet 1000 zł. Wydano z VAT 23 proc. kwotę 200 zł.",
    "Budżet 1000 zł. Wydano z rabatem 10% kwotę 200 zł.",
    "Budżet 1000 zł. Wydano z upustem 5% kwotę 200 zł.",
    "Budżet 1000 zł. Wydano ze zniżką 15% kwotę 200 zł.",
    "Budżet 1000 zł. Wydano z marżą 10% kwotę 200 zł.",
    "Budżet 1000 zł. Wydano z prowizją 2% kwotę 200 zł.",
    "Budżet 1000 zł. Wydano na drugą część 200 zł.",
    "Budżet 1000 zł. Wydano na pierwszą część 200 zł.",
    "Budżet 1000 zł. Wydano na pół etatu 200 zł.",
    "Budżet 1000 zł. Wydano na pół roku 200 zł.",
])
def test_non_partitive_vat_proc_discount_pct_and_na_phrases_emit_remainder(text):
    out = facts.facts(text)
    assert "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł" in out, (text, out)


# ----------------------------------------- 19. basal/facts: conditional budgets & irrealis/subjunctive spending

@pytest.mark.parametrize("text", [
    "Gdyby zatwierdzono projekt, budżet wynosiłby 1000 zł. Wydano 200 zł.",
    "Gdyby zwiększono limit, budżet to 1000 zł. Wydano 200 zł.",
    "Jeśliby podpisano aneks, budżet wynosi 1000 zł. Wydano 200 zł.",
    "Budżet wynosiłby 1000 zł. Wydano 200 zł.",
    "Budżet byłby równy 1000 zł. Wydano 200 zł.",
    "Budżet miałby wynosić 1000 zł. Wydano 200 zł.",
    "Wtedy budżet by wynosił 1000 zł. Wydano 200 zł.",
    "Budżet 1000 zł. Prosili, żeby wydano 200 zł.",
    "Budżet 1000 zł. Żeby wydano 200 zł, potrzebna jest zgoda.",
    "Budżet 1000 zł. Chciano, aby wydano 200 zł.",
    "Budżet 1000 zł. Ażeby wydano 200 zł, wymagany jest podpis.",
    "Budżet 1000 zł. Jakby wydano 200 zł, brakłoby środków.",
    "Budżet 1000 zł. Choćby wydano 200 zł, limit wystarczy.",
    "Budżet 1000 zł. Chociażby wydano 200 zł, limit wystarczy.",
    "Budżet 1000 zł. Oby wydano 200 zł.",
    "Budżet 1000 zł. Jakoby wydano 200 zł.",
    "Budżet 1000 zł. Niechby wydano 200 zł.",
])
def test_conditional_budget_and_irrealis_or_subjunctive_spending_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), (text, out)


@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Złożono wniosek, by kupić sprzęt, i wydano 200 zł.",
    "Budżet 1000 zł. Złożono wniosek, żeby kupić sprzęt, i wydano 200 zł.",
    "Budżet 1000 zł. Złożono wniosek, by kupić sprzęt i wydano 200 zł.",
    "Budżet 1000 zł. Złożono wniosek, by pomóc działowi i wydano 200 zł.",
    "Budżet 1000 zł. Wydano 200 zł, aby zdążyć na czas.",
    "Budżet 1000 zł. Aby przyspieszyć prace, wydano 200 zł.",
])
def test_factual_spending_alongside_infinitive_purpose_clauses_emits_remainder(text):
    out = facts.facts(text)
    assert "budżet 1 000,00 zł \u2212 wydano 200,00 zł = 800,00 zł" in out, (text, out)


# ----------------------------------------- 20. Additional linear-time & depth-0 paren / Cf / noun regressions

def test_deeply_nested_parens_after_product_linear_time():
    payload = "Zamówiono 2 × 100 zł " + "(" * 20_000 + ")" * 20_000 + "."
    t0 = time.perf_counter()
    out = facts.facts(payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert "2 × 100,00 zł = 200,00 zł" in out
    assert elapsed_ms < 50.0, f"nested parens took {elapsed_ms:.2f}ms"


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


def test_parenthetical_subtraction_remark_does_not_suppress_product_sum_or_delivery():
    for text in (
        "Zamówiono 2 × 100 zł oraz 3 × 50 zł (korekta \u2212 10 zł nie dotyczy). Dostawa 15 zł.",
        "Zamówiono 2 × 100 zł (korekta \u2212 10 zł nie dotyczy) oraz 3 × 50 zł. Dostawa 15 zł.",
    ):
        out = facts.facts(text)
        assert "200,00 zł + 150,00 zł = 350,00 zł" in out, (text, out)
        assert "350,00 zł + 15,00 zł = 365,00 zł" in out, (text, out)

    out_paren_amt = facts.facts("Koszt to 2 × 100 zł \u2212 (50 zł). Dostawa 15 zł.")
    assert "2 × 100,00 zł = 200,00 zł" in out_paren_amt, out_paren_amt
    assert not any(" + " in line for line in out_paren_amt), out_paren_amt


@pytest.mark.parametrize("text", [
    "Koszt to 2 × 100 zł - 50 zł + 3 × 10 zł. Dostawa 15 zł.",
    "Koszt to 2 × 100 zł \u2212 50 zł + 3 × 10 zł. Dostawa 15 zł.",
    "Koszt to 2 × 100 zł minus 50 zł + 3 × 10 zł. Dostawa 15 zł.",
    "Koszt to 2 × 100 zł - (50 zł) + 3 × 10 zł. Dostawa 15 zł.",
])
def test_inter_product_subtracted_money_suppresses_partial_sum_and_delivery(text):
    out = facts.facts(text)
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert "3 × 10,00 zł = 30,00 zł" in out, out
    assert not any(" + " in line or "230,00 zł" in line or "245,00 zł" in line for line in out), (text, out)


@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Prosili, żeby całość zatwierdzono i wydano 200 zł.",
    "Budżet 1000 zł. Chciano, aby w miesiąc rozliczono etap i wydano 200 zł.",
    "Budżet 1000 zł. Prosili, żeby wartość sprawdzono i wydano 200 zł.",
    "Budżet 1000 zł. Prosili, żeby część środków zabezpieczono i wydano 200 zł.",
    "Budżet 1000 zł. Chciano, aby pod koniec roku rozliczono projekt i wydano 200 zł.",
    "Budżet 1000 zł. Chciano, aby pomoc przyznano i wydano 200 zł.",
    "Budżet 1000 zł. Chciano, aby przez noc sprawdzono wniosek i wydano 200 zł.",
    "Budżet 1000 zł. Chciano, aby co tysiąc sztuk liczono i wydano 200 zł.",
])
def test_polish_nouns_ending_in_c_or_c_acute_do_not_break_subjunctive_clause_guard(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), (text, out)
