"""facts="auto" never injects a wrong number or date. Each case below was read wrong; the fix gives the right value in
the text format the models were trained on (the same phrases and number formatting), or no fact where the text gives no
single number. Inputs that were read right keep their injected text byte for byte (test_facts_parity.py)."""
import pytest

from basal.facts import facts


def test_a_dot_thousands_euro_amount_is_read_whole():
    """2.000.000 euro gave "0 euro × ..." and 14.500 euro "500 euro × ...": the group after the last dot alone. They
    are read as 2 000 000 and 14 500, with the line the space-thousands amount gives."""
    for dot, space in (("2.000.000", "2 000 000"), ("14.500", "14 500"), ("14.500,50", "14 500,50")):
        rate = "(kurs 4,3770 zł)."
        assert facts(f"Kwota {dot} euro {rate}") == facts(f"Kwota {space} euro {rate}")
    assert facts("Kwota 14.500 euro (kurs 4,30 zł).") == ["14 500 euro × 4,30 zł = 62 350,00 zł"]
    for dec in ("14.5", "14.50", "14.5000"):  # a dot before 1, 2 or 4 digits is no thousands separator: no amount
        assert facts(f"Kwota {dec} euro (kurs 4,30 zł).") == []


def test_a_dot_thousands_quantity_or_count_is_not_read_from_its_last_group():
    """1.500 × 10,00 zł gave "500 × 10,00 zł", "zamawia 1.500 szt." the tier of 500, and 2.500 dni "+ 500 dni" (2 500
    dni the same). A count that continues a longer number gives no fact, as a space-thousands quantity already did."""
    assert facts("Zamówiono 1.500 × 10,00 zł.") == facts("Zamówiono 1 500 × 10,00 zł.") == []
    tiers = ("Cennik: 174,00 zł za sztukę przy zamówieniu poniżej 20 szt.; 156,60 zł od 20 do 99 szt.; 139,20 zł od "
             "100 szt. Klient zamawia {} szt.")
    assert facts(tiers.format("1.500")) == facts(tiers.format("1 500"))
    assert not any("500 ≥ 100" in x for x in facts(tiers.format("1.500")))
    assert "98 × 156,60 zł = 15 346,80 zł" in facts(tiers.format("98"))[0]  # (a plain quantity: as before)
    for n in ("2.500", "2 500", "1 000"):
        out = facts(f"Termin {n} dni od 01.01.2025.")
        assert out == ["1 stycznia 2025 r. to środa; dzień ustawowo wolny od pracy (Nowy Rok)"], out
    assert facts("Termin 14 dni od 01.01.2025.")[1] == "1 stycznia 2025 r. + 14 dni (kalendarzowo) = 15 stycznia 2025 r. (środa)"
    ago = facts("Dziś jest 10 marca 2025 r. Wpłata wpłynęła 1.500 dni temu, zwrot 3 dni temu.")
    assert "3 dni przed 10 marca 2025 r. to 7 marca 2025 r." in ago and not any("500 dni przed" in x for x in ago)


def test_a_dot_thousands_tier_price_is_read_whole():
    """A tier price 1.174,00 zł was read as 174,00 zł: the tier fact took the group after the dot."""
    text = ("Cennik: 1.174,00 zł za sztukę przy zamówieniu poniżej 20 szt.; 1.056,60 zł od 20 do 99 szt. "
            "Klient zamawia 25 szt.")
    out = facts(text)
    assert out[0] == "20 ≤ 25 ≤ 99; 25 × 1 056,60 zł = 26 415,00 zł", out
    assert out == facts(text.replace("1.174", "1 174").replace("1.056", "1 056"))


@pytest.mark.parametrize("dur", ["1,5 roku", "2,5 roku", "1.5 roku", "1/2 roku", "pół roku", "Pół roku", "półtora roku",
                                 "1,5 miesiąca", "półtora miesiąca", "1,5 tygodnia", "2,5 dnia", "7,5 dni"])
def test_a_fraction_of_a_duration_is_not_read_as_a_whole_unit(dur):
    """"Umowa na 1,5 roku" gave "+ 1 rok", "2,5 dnia" "+ 5 dni": the unit word or the digits after the comma alone. A
    fraction of a unit gives no duration fact (the date's own line stays)."""
    out = facts(f"Umowa z dnia 1 marca 2025 r. zawarta na {dur}.")
    assert out == ["1 marca 2025 r. to sobota"], out


def test_whole_durations_and_a_year_are_read_as_before():
    out = facts("Umowa z dnia 1 marca 2025 r. na rok, z wypowiedzeniem w terminie 14 dni i karą 2,5% w 2026 roku.")
    assert out[1:] == ["1 marca 2025 r. + 14 dni (kalendarzowo) = 15 marca 2025 r. (sobota)",
                       "1 marca 2025 r. + 1 rok (kalendarzowo) = 1 marca 2026 r. (niedziela)"], out


def test_a_capitalised_spending_verb_is_subtracted_from_the_budget():
    """"Budżet ... 10 000 zł. Wykorzystano 3 000 zł." gave no remainder, and a capitalised "Wydano" next to a lower-case
    one a wrong one (10 000 − 2 000 = 8 000 instead of 5 000). The verb is written in lower case, as before."""
    out = facts("Budżet projektu wynosi 10 000 zł. Wykorzystano 3 000 zł.")
    assert out[0] == "budżet 10 000,00 zł − wykorzystano 3 000,00 zł = 7 000,00 zł", out
    out = facts("Budżet projektu wynosi 10 000 zł, na sprzęt wydano 2 000 zł. Wydano też 3 000 zł na szkolenia.")
    assert out[0] == "budżet 10 000,00 zł − wydano 2 000,00 zł − wydano 3 000,00 zł = 5 000,00 zł", out
    assert facts("Budżet wynosi 10 000 zł, wykorzystano 3 000 zł.")[0] == (  # (lower case: as before)
        "budżet 10 000,00 zł − wykorzystano 3 000,00 zł = 7 000,00 zł")


@pytest.mark.parametrize("third", ["Wydano też 3 000 zł na szkolenia.", "W 2024 wydano 3 000 zł.",
                                   "Wykorzystano też 3 000 zł."], ids=["same-budget", "other-period", "capitalised"])
def test_a_spending_right_after_the_budgets_two_sentences_gives_no_remainder(third):
    """The remainder takes the spending of the budget's sentence and the next one. A spending named in the sentence
    after those may belong to the budget or not, so no remainder is given: 10 000 − 2 000 = 8 000 was given where 5 000
    was left. The amounts are compared as amounts of their own, as when no spending is found."""
    out = facts(f"Budżet projektu wynosi 10 000 zł. Na sprzęt wydano 2 000 zł. {third}")
    assert not any(x.startswith("budżet") for x in out) and "= 8 000,00 zł" not in " ".join(out), out
    assert out == ["10 000,00 zł > 2 000,00 zł", "10 000,00 zł > 3 000,00 zł", "2 000,00 zł < 3 000,00 zł"], out


def test_a_spending_right_after_the_window_also_stops_the_remainder_of_the_budgets_own_sentence():
    """The sentence after the budget's two names a spending, the one between none: no remainder either (8 000 was
    given, whichever budget the 3 000 belonged to)."""
    out = facts("Budżet projektu wynosi 10 000 zł, wydano 2 000 zł. Umowę podpisano w marcu. Wydano 3 000 zł.")
    assert not any(x.startswith("budżet") for x in out), out


def test_a_remainder_of_the_budgets_two_sentences_is_given_as_before():
    """Spending in the budget's sentence and the next one, with no spending named right after: the remainder, byte for
    byte as before; a spending only two sentences after the budget is not read, as before."""
    assert facts("Budżet projektu wynosi 10 000 zł, na sprzęt wydano 2 000 zł. Wydano też 3 000 zł na szkolenia.")[0] == (
        "budżet 10 000,00 zł − wydano 2 000,00 zł − wydano 3 000,00 zł = 5 000,00 zł")
    assert facts("Budżet projektu wynosi 10 000 zł. Na sprzęt wydano 2 000 zł. Umowę podpisano w marcu.") == [
        "budżet 10 000,00 zł − wydano 2 000,00 zł = 8 000,00 zł"]
    out = facts("Budżet projektu wynosi 10 000 zł. Umowę podpisano w marcu. Wydano 3 000 zł.")
    assert not any(x.startswith("budżet") for x in out), out


def test_a_negative_amount_keeps_its_minus_sign():
    """"-500 zł" was read as 500 zł: in the VAT line, in the comparisons ("500,00 zł > 200,00 zł") and in a euro
    conversion. It keeps its sign, written as a negative remainder already was ("-500,00 zł")."""
    assert facts("Korekta faktury: -500 zł netto, stawka VAT 23%.") == [
        "-500,00 zł × 1,23 = -615,00 zł; -500,00 zł ÷ 1,23 = -406,50 zł"]
    assert facts("Saldo konta: -500 zł, a wpłata to 200 zł.") == ["-500,00 zł < 200,00 zł"]
    assert facts("Saldo konta (−500 zł) i wpłata 200 zł.") == ["-500,00 zł < 200,00 zł"]
    assert facts("Korekta -2 000 euro (kurs 4,30 zł).") == ["-2 000 euro × 4,30 zł = -8 600,00 zł"]


@pytest.mark.parametrize("text", ["Cena 100-500 zł, a rabat 200 zł.", "Faktura FV-500 zł, a rabat 200 zł.",
                                  "Pozycje:\n-500 zł, a rabat 200 zł.", "Kwota - 500 zł, a rabat 200 zł."],
                         ids=["range", "name", "line-start-dash", "spaced-dash"])
def test_a_dash_that_is_no_minus_sign_is_read_as_before(text):
    assert facts(text) == ["500,00 zł > 200,00 zł"]


def test_6_january_is_a_day_off_from_2011_and_12_november_2018_once():
    """6 January was reported as a statutory day off in every year (it is one from 2011), and 12 November 2018, a day
    off by its own act, was not. The other holidays and their names are as before."""
    from datetime import date

    from basal.facts import holidays
    assert facts("Spotkanie odbyło się 6 stycznia 2010 r.") == ["6 stycznia 2010 r. to środa"]
    assert facts("Spotkanie odbyło się 6 stycznia 2011 r.") == [
        "6 stycznia 2011 r. to czwartek; dzień ustawowo wolny od pracy (Trzech Króli)"]
    assert facts("Termin mija 12 listopada 2018 r.") == [
        "12 listopada 2018 r. to poniedziałek; dzień ustawowo wolny od pracy (setna rocznica odzyskania niepodległości)"]
    assert date(2019, 11, 12) not in holidays(2019) and date(2017, 11, 12) not in holidays(2017)
    assert dict(holidays(2025)) == {
        date(2025, 1, 1): "Nowy Rok", date(2025, 1, 6): "Trzech Króli", date(2025, 4, 20): "Wielkanoc",
        date(2025, 4, 21): "Poniedziałek Wielkanocny", date(2025, 5, 1): "Święto Pracy",
        date(2025, 5, 3): "Święto Konstytucji 3 Maja", date(2025, 6, 8): "Zielone Świątki",
        date(2025, 6, 19): "Boże Ciało", date(2025, 8, 15): "Wniebowzięcie NMP",
        date(2025, 11, 1): "Wszystkich Świętych", date(2025, 11, 11): "Święto Niepodległości",
        date(2025, 12, 24): "Wigilia Bożego Narodzenia", date(2025, 12, 25): "Boże Narodzenie",
        date(2025, 12, 26): "drugi dzień Bożego Narodzenia"}
