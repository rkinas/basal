"""Regression tests for defects in basal/facts.py and basal/tasks.py."""
import asyncio
import time

import pytest

from basal import facts, tasks
from tests.test_server import FakeServer
from tests.test_tasks import by_text


# ------------------------------------------- 1. basal/facts: spending preceding budget in the same sentence

@pytest.mark.parametrize("text", [
    "Co miesiąc wydano 3 000 zł, a budżet wynosi 10 000 zł.",
    "Wydano 3 000 zł oraz 500 EUR, a budżet wynosi 10 000 zł.",
    "Miesięcznie wydano 3 000 zł, a budżet wynosi 10 000 zł.",
    "Wydano 3 000 zł co miesiąc, a budżet wynosi 10 000 zł.",
    "Wydano 3 000 zł co tydzień, a budżet wynosi 10 000 zł.",
    "Wydano 3 000 zł/mies., a budżet wynosi 10 000 zł.",
    "Wydano 3 000 zł (w tym 500 EUR), a budżet wynosi 10 000 zł.",
    "500 EUR oraz 3 000 zł wydano, a budżet wynosi 10 000 zł.",
    "Co miesiąc wydano 3 000 zł z budżetu 10 000 zł.",
    "Projekt 2026. Co miesiąc wydano 3 000 zł, a budżet wynosi 10 000 zł.",
    "Co miesiąc wydano 3 000 zł, a budżet wynosi 10 000 zł, po czym wydano 1 000 zł.",
    "Wydano 3 000 zł, a budżet wynosi 10 000 zł, po czym co miesiąc wydano 1 000 zł.",
    "Wydano 3 000 zł i 2 tys. zł, a budżet wynosi 10 000 zł.",
    "Wydano 3 000 zł, a budżet wynosi 10 000 zł i 500 EUR.",
    "Wydano 3 000 zł co miesiąc, a budżet (odnawiany co rok) wynosi 10 000 zł.",
])
def test_budget_reversed_order_recurring_and_non_pln_spend_omits_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text, want", [
    ("Wydano 3 000 zł, a budżet wynosi 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł z budżetu 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł, a budżet miesięczny wynosi 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł, a budżet wynosi 10 000 zł (aktualizowany co miesiąc).",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł, a budżet (odnawiany co miesiąc) wynosi 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł, a budżet (miesięcznie odnawiany) wynosi 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł z budżetu (odnawianego co miesiąc) 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Co miesiąc aktualizowano raport. Wydano 3 000 zł, a budżet wynosi 10 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł = 7 000,00 zł"),
    ("Wydano 3 000 zł, a budżet wynosi 10 000 zł, po czym wydano 1 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł − wydano 1 000,00 zł = 6 000,00 zł"),
    ("Wydano 3 000 zł, a budżet (odnawiany co miesiąc) wynosi 10 000 zł, po czym wydano 1 000 zł.",
     "budżet 10 000,00 zł − wydano 3 000,00 zł − wydano 1 000,00 zł = 6 000,00 zł"),
])
def test_budget_valid_reversed_order_still_emits_remainder(text, want):
    out = facts.facts(text)
    assert want in out, out


# ----------------------------------------- 2. basal/facts: fraction denominators not read as whole amounts

@pytest.mark.parametrize("text", [
    "Budżet 1000 zł. Wydano 1/2 zł.",
    "Budżet 1000 zł. Wydano 1 / 2 zł.",
    "Budżet 1000 zł. Wydano 1\u00a0/\u00a02 zł.",
    "Budżet 1000 zł. Wydano 1\u20442 zł.",
    "Budżet 1000 zł. Wydano 1\u22152 zł.",
    "Budżet 1000 zł. Wydano 3/4 PLN.",
    "Budżet 1000 zł. Wydano 1/2 zł oraz 300 zł.",
    "Budżet 1000 zł oraz 1/2 zł. Wydano 300 zł.",
    "Budżet 1000 zł. Wydano 1/2 000 zł.",
    "Budżet 1000 zł. Wydano １/２ zł.",
])
def test_fraction_denominator_pln_not_subtracted_from_budget(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out
    assert not any("2,00 zł" in line or "4,00 zł" in line or "2 000,00 zł" in line for line in out), out


@pytest.mark.parametrize("text", [
    "Kwota 1/2 euro. Kurs wynosi 4,30 zł.",
    "Kwota 1 / 2 euro. Kurs wynosi 4,30 zł.",
    "Kwota 3/4 EUR. Kurs wynosi 4,30 zł.",
    "Kwota 1/2 €. Kurs wynosi 4,30 zł.",
    "Kwota 1/2 euro × 4,30 zł.",
    "Kwota 1/2 000 euro. Kurs wynosi 4,30 zł.",
    "Kurs wynosi 1/4,30 zł. Kwota 100 euro.",
    "Kurs 1/4,30 zł za 1 euro. Kwota 100 euro.",
    "1/1 EUR = 4,30 zł. Kwota 100 euro.",
])
def test_fraction_denominator_euro_and_rate_ignored(text):
    out = facts.facts(text)
    assert not any(" euro × " in line for line in out), out


@pytest.mark.parametrize("text", [
    "Kwota 1/2 zł, VAT 23%.",
    "Kwota -1/2 zł, VAT 23%.",
    "Kwota \u22121/2 zł, VAT 23%.",
    "Kwota +1/2 zł, VAT 23%.",
    "Kwota (-1/2 zł), VAT 23%.",
    "-1/2 zł netto, VAT 23%.",
    "Kwota -1/2 euro. Kurs wynosi 4,30 zł.",
    "Kwota 1 000 zł. -1/5% VAT.",
    "Kwota 1 / 2 zł netto, VAT 23%.",
    "Kwota 1\u20442 zł, VAT 23%.",
    "Kwota 1\u22152 zł, VAT 23%.",
    "Kwota 1/2 000 zł, VAT 23%.",
    "Kwota 1/2 PLN, VAT 23%.",
    "Kwota 1 000 zł. 1/5% VAT.",
    "Kwota 1 000 zł. 1\u20445% VAT.",
    "Kwota 1 000 zł. 1\u22155% VAT.",
    "Kwota 1 000 zł. 1 / 23% VAT.",
    "Kwota 1 000 zł. 23% i 1/5% VAT.",
    "Cennik: 1/2 zł poniżej 10 szt.; 1/4 zł od 10 szt. Zamówiono 5 szt.",
    "Zamówiono 2 szt. × 1/2 zł.",
    "Zamówiono 1\u20442 × 100 zł.",
    "Zamówiono 1\u22152 × 100 zł.",
    "Zamówiono 1 \u2044 2 × 100 zł.",
    "Cennik: 100 zł poniżej 10 szt.; 80 zł od 10 szt. Zamówiono 1\u20442 szt.",
    "Cennik: 100 zł poniżej 10 szt.; 80 zł od 10 szt. Zamówiono 1\u22152 szt.",
])
def test_fraction_denominator_vat_tier_and_product_ignored(text):
    out = facts.facts(text)
    assert not any(" × " in line or " ÷ " in line for line in out), out


@pytest.mark.parametrize("text", [
    "Dziś jest 15 stycznia 2026 r. Złożono wniosek 1\u20442 dni temu.",
    "Dziś jest 15 stycznia 2026 r. Złożono wniosek 1\u22152 dni temu.",
    "Data 15 stycznia 2026 r. Termin 1\u20442 miesiące.",
    "Data 15 stycznia 2026 r. Termin 1\u22152 miesiące.",
    "Data 15 stycznia 2026 r. W terminie 1\u20442 miesiąca.",
    "Data 15 stycznia 2026 r. W terminie 1\u22152 roku.",
])
def test_unicode_fraction_slash_durations_and_ago_ignored(text):
    out = facts.facts(text)
    assert not any(" przed " in line or " + " in line for line in out), out


def test_fraction_denominator_delivery_fee_ignored():
    out1 = facts.facts("Zamówiono 2 × 100 zł. Dostawa 1/2 zł.")
    assert out1 == ["2 × 100,00 zł = 200,00 zł"], out1
    assert not any("−" in line for line in facts.facts("Budżet 1000 zł. Wydano -1/2 zł."))
    assert any("100,00 zł × 1,23 = 123,00 zł" in line for line in facts.facts("Kod A-1 / 100 zł netto, VAT 23%."))

    out2 = facts.facts("Zamówiono 2 × 100 zł. Dostawa 10 zł lub 1/2 zł.")
    assert not any(" + " in line for line in out2), out2


@pytest.mark.parametrize("text, want", [
    ("Faktura FV/2026/05: 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Faktura FV/1/2026: 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Faktura nr 12/2026 na kwotę 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Data 2026-01-15 / 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Data 15.01.2026 / 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Faktura 12/2026 / 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Faktura FV12/2026 / 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Faktura FV12 / 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Waga 1,5 / 100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Cena 50 zł/szt., VAT 23%.",
     "50,00 zł × 1,23 = 61,50 zł; 50,00 zł ÷ 1,23 = 40,65 zł"),
    ("Czynsz 100 zł / miesiąc, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
    ("Cena 10 m² / 50 zł, VAT 23%.",
     "50,00 zł × 1,23 = 61,50 zł; 50,00 zł ÷ 1,23 = 40,65 zł"),
    ("Kwota 100 euro. Kurs 4,30 zł/1 euro.",
     "100 euro × 4,30 zł = 430,00 zł"),
    ("Budżet 1000 zł. Wydano 1/2 kwoty, czyli 500 zł.",
     "budżet 1 000,00 zł − wydano 500,00 zł = 500,00 zł"),
    ("Kwota 100 zł / 200 zł.",
     "100,00 zł < 200,00 zł"),
    ("Pozycja 1/\n100 zł netto, VAT 23%.",
     "100,00 zł × 1,23 = 123,00 zł; 100,00 zł ÷ 1,23 = 81,30 zł"),
])
def test_non_fraction_slashes_still_work(text, want):
    out = facts.facts(text)
    assert want in out, out


# ------------------------------------------ 3. basal/facts: alternative product offers & delivery fees

@pytest.mark.parametrize("text", [
    "Dwie alternatywne oferty: 2 × 100 zł albo 3 × 110 zł. Wybrano drugą ofertę.",
    "Oferta 2 × 100 zł lub 3 × 110 zł.",
    "Można wybrać 2 szt. × 100 zł bądź 3 szt. × 110 zł.",
    "Wariant A: 2 × 100 zł lub wariant B: 3 × 110 zł.",
    "2 × 100 zł (lub 3 × 110 zł).",
    "2 × 100 zł (standard) albo 3 × 110 zł (premium).",
    "Dwie alternatywne oferty: 2 × 100 zł; 3 × 110 zł.",
    "Do wyboru: 2 × 100 zł, 3 × 110 zł.",
    "Dwie alternatywne oferty: 2 × 100 zł albo 3 × 110 zł. Dostawa 15 zł.",
    "Wariant A: 2 × 100 zł; wariant B: 3 × 110 zł.",
    "Opcja 1: 2 × 100 zł, opcja 2: 3 × 110 zł.",
    "2 × 100 zł / 3 × 110 zł.",
    "2 × 100 zł/3 × 110 zł.",
    "2 × 100 zł netto / 3 × 110 zł netto.",
    "Zamówiono 2 × 100 zł (kolor biały (mat) lub czarny) albo 3 × 110 zł.",
])
def test_alternative_product_offers_keep_lines_but_omit_combined_sum(text):
    out = facts.facts(text)
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert "3 × 110,00 zł = 330,00 zł" in out, out
    assert not any(" + " in line or "530,00 zł" in line for line in out), out


def test_three_alternative_offers_keep_all_lines_but_omit_sum():
    out = facts.facts("Opcja 1: 2 × 100 zł, opcja 2: 3 × 110 zł lub opcja 3: 4 × 90 zł.")
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert "3 × 110,00 zł = 330,00 zł" in out, out
    assert "4 × 90,00 zł = 360,00 zł" in out, out
    assert not any(" + " in line for line in out), out


@pytest.mark.parametrize("fee_tail", [
    "Dostawa standardowa 10 zł lub ekspresowa 25 zł. Wybrano dostawę ekspresową.",
    "Dostawa standardowa 10 zł albo ekspresowa 25 zł.",
    "Dostawa standardowa 10 zł bądź ekspresowa 25 zł.",
    "Dostawa standardowa 10 zł, ekspresowa 25 zł.",
    "Dostawa standardowa: 10 zł; dostawa ekspresowa: 25 zł.",
    "Dostawa standardowa 10 zł lub dostawa ekspresowa 25 zł.",
    "Dostawa standardowa 10 zł. Dostawa ekspresowa 25 zł. Wybrano dostawę ekspresową.",
    "Dostawa 10 zł. Wysyłka ekspresowa 25 zł lub priorytetowa 30 zł.",
    "Koszt dostawy: 10 zł (ekonomiczna) lub 25 zł (ekspresowa).",
    "Dostawa 10 zł lub odbiór osobisty.",
    "Dostawa 10 zł albo osobisty odbiór.",
    "Dostawa 10 zł lub 5 EUR.",
    "10 zł dostawa standardowa lub 25 zł dostawa ekspresowa.",
    "Odbiór osobisty lub dostawa 10 zł.",
    "Osobisty odbiór albo dostawa 10 zł.",
    "10 zł dostawa standardowa albo dostawa ekspresowa 25 zł.",
    "10 zł za dostawę standardową, dostawa ekspresowa 25 zł.",
    "10 zł dostawa standardowa, dostawa ekspresowa 25 zł.",
    "5 EUR dostawa standardowa lub dostawa ekspresowa 25 zł.",
    "Dostawa 10 zł / ekspresowa 25 zł.",
    "Dostawa 10 zł / 25 zł.",
])
def test_alternative_delivery_fees_omit_delivery_total(fee_tail):
    out = facts.facts(f"Zamówiono 2 × 100 zł. {fee_tail}")
    assert "2 × 100,00 zł = 200,00 zł" in out, out
    assert not any(" + " in line for line in out), out


@pytest.mark.parametrize("text, wants", [
    ("Zamówiono 2 × 100 zł oraz 3 × 110 zł. Dostawa 15 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł", "530,00 zł + 15,00 zł = 545,00 zł"]),
    ("Zamówiono 2 × 100 zł (kolor biały lub czarny) oraz 3 × 110 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Zamówiono 2 × 100 zł (kolor biały (mat) lub czarny) oraz 3 × 110 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Zamówiono 2 × 100 zł (kolor (biały (mat)) lub czarny) oraz 3 × 110 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Zamówiono wariant A: 2 × 100 zł oraz wariant B: 3 × 110 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Wariant podstawowy: 2 × 100 zł, 3 × 110 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Zamówiono 2 × 100 zł/szt. oraz 3 × 110 zł/szt.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Zamówienie telefoniczne lub mailowe: 2 × 100 zł i 3 × 110 zł.",
     ["2 × 100,00 zł = 200,00 zł", "3 × 110,00 zł = 330,00 zł",
      "200,00 zł + 330,00 zł = 530,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa kurierem lub paczkomatem: 15 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł (kurier lub paczkomat).",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Limit 500 zł, zamówiono 2 × 100 zł, dostawa 15 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł, dostawa 15 zł, limit 500 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł, kaucja 50 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł, a faktura na 215 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł. Przy dostawie wpłacono zaliczkę 50 zł, a limit wynosi 500 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł, faktura 12/2026 na 215 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł, płatność kartą lub gotówką, limit 500 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Dostawa 15 zł (kurier lub paczkomat), limit 500 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
    ("Zamówiono 2 × 100 zł. Odbiór osobisty niemożliwy, dostawa 15 zł.",
     ["2 × 100,00 zł = 200,00 zł", "200,00 zł + 15,00 zł = 215,00 zł"]),
])
def test_non_alternative_products_and_single_price_delivery_still_summed(text, wants):
    out = facts.facts(text)
    for w in wants:
        assert w in out, (w, out)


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


# ----------------------------------------- 5. Linear-time adversarial checks on new facts paths

@pytest.mark.parametrize("name, text", [
    ("frac_spaces", "Budżet 1000 zł. Wydano 1" + " " * 100_000 + "/" + " " * 100_000 + "2 zł."),
    ("many_fees_one_sent", "Zamówiono 2 × 100 zł. " + "Dostawa 10 zł, " * 14_000 + "koniec."),
    ("many_fees_limit", "Zamówiono 2 × 100 zł. " + "Dostawa 10 zł, limit 500 zł, " * 7_500 + "koniec."),
    ("many_parens_alt", "Zamówiono 2 × 100 zł " + "(x) " * 50_000 + "oraz 3 × 110 zł."),
    ("nested_parens_alt", "Zamówiono 2 × 100 zł " + "(" * 100_000 + "lub" + ")" * 100_000 + " oraz 3 × 110 zł."),
    ("fee_odbiór_ws", "Zamówiono 2 × 100 zł. Dostawa 15 zł lub" + " " * 200_000 + "odbiór."),
    ("fee_pre_odbiór_ws", "Zamówiono 2 × 100 zł. Odbiór osobisty" + " " * 200_000 + "lub dostawa 15 zł."),
    ("reversed_budget_ws", "Co miesiąc " + "a " * 100_000 + "wydano 3 000 zł, a budżet wynosi 10 000 zł."),
], ids=lambda x: x if isinstance(x, str) and len(x) < 40 else "")
def test_new_facts_guards_linear_time_on_200k_adversarial_inputs(name, text):
    assert len(text) >= 200_000
    t0 = time.perf_counter()
    facts.facts(text)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"{name} took {elapsed:.2f}s"
