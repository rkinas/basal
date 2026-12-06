"""facts.inject is also the training-time function: a state it read right must keep its injected text byte for byte.

A seeded corpus of realistic Polish snippets (invoices with VAT, net / gross amounts, contracts with durations, dates
in every notation, budgets, euro conversions, product lines, tiered price lists, "N dni temu") is checked against the
text of the reviewed code (3d4aec39): `RIGHT` must give the same text, hash for hash. `CASES` holds the forms that were
read wrong (test_facts_numbers.py): each must give a different text now. The hashes in data/facts_parity_303.json were
written by 3d4aec39's facts.inject from this generator; regenerate them only from that commit's facts.py.

The plural wording of a duration ("+ 6 miesiące", "+ 5 lata") is kept as the models were trained on it; it changes with
the next training (test_duration_plural_wording_is_kept_for_training_parity)."""
import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

from basal.facts import MONTHS, facts, inject

DATA = Path(__file__).parent / "data" / "facts_parity_303.json"
SEED, N_RIGHT = 20261206, 480


def _pl(x, cents=True):
    """12 345,67 (space thousands, comma decimals)."""
    s = f"{x:,.2f}" if cents else f"{x:,.0f}"
    return s.replace(",", " ").replace(".", ",")


def _date(r, lo=2011, hi=2030):
    while True:
        d = date(r.randint(lo, hi), r.randint(1, 12), r.randint(1, 28))
        if (d.month, d.day) != (1, 6) and d != date(2018, 11, 12):  # (the day-off cases: CASES)
            return d


def _show(r, d):
    k = r.randrange(4)
    return (f"{d.day} {MONTHS[d.month - 1]} {d.year} r." if k == 0 else f"{d.day} {MONTHS[d.month - 1]} {d.year}"
            if k == 1 else f"{d.day:02d}.{d.month:02d}.{d.year}" if k == 2 else d.isoformat())


def _amount(r, lo=10, hi=2_000_000):
    return r.randint(lo * 100, hi * 100) / 100


def _right(r):
    """One snippet in a form facts already reads right."""
    k = r.randrange(12)
    d, d2 = _date(r), _date(r)
    a, b = _amount(r), _amount(r)
    if k == 0:
        return (f"Faktura nr {r.randint(1, 999)}/{d.year} z dnia {_show(r, d)} na kwotę {_pl(a)} zł netto, stawka VAT "
                f"{r.choice([23, 8, 5])}%. Termin płatności {r.choice([7, 14, 21, 30, 60])} dni od daty wystawienia.")
    if k == 1:
        n, unit = r.choice([(3, "miesiące"), (6, "miesięcy"), (12, "miesięcy"), (2, "lata"), (5, "lat"), (1, "rok"),
                            (2, "tygodnie"), (14, "dni"), (30, "dni"), (1, "tydzień")])
        return (f"Umowa najmu zawarta dnia {_show(r, d)} na okres {n} {unit}. Strony mogą ją wypowiedzieć z zachowaniem "
                f"{r.choice(['miesięcznego', 'trzymiesięcznego'])} okresu wypowiedzenia, w terminie {r.choice([7, 14, 30])} dni.")
    if k == 2:
        verb = r.choice(["wykorzystano", "wydano", "wydatkowano", "zaangażowano"])
        u = round(a * r.choice([0.1, 0.25, 0.4, 0.75]), 2)
        return (f"Budżet projektu na rok {d.year} wynosi {_pl(a)} zł, z czego do {_show(r, d)} {verb} {_pl(u)} zł. "
                f"Pozostałe środki zostaną przeznaczone na szkolenia.")
    if k == 3:
        e = r.randint(1, 3_000_000)
        rate = f"{r.randint(4, 4)},{r.randint(1000, 9999)}"
        return (f"Wartość zamówienia wynosi {_pl(e, cents=False)} euro. Kurs średni NBP z dnia {_show(r, d)} wynosi "
                f"{rate} zł za 1 euro.")
    if k == 4:
        q1, q2 = r.randint(2, 40), r.randint(2, 40)
        return (f"Zamówiono {q1} szt. × {_pl(_amount(r, 1, 900))} zł oraz {q2} szt. × {_pl(_amount(r, 1, 900))} zł "
                f"(ceny netto). Dostawa {_pl(_amount(r, 10, 99))} zł.")
    if k == 5:
        t1, t2 = r.choice([(10, 49), (20, 99), (50, 199)])
        p1 = _amount(r, 50, 500)
        q = r.randint(1, 400)
        return (f"Cennik: {_pl(p1)} zł za sztukę przy zamówieniu poniżej {t1} szt.; {_pl(p1 * 0.9)} zł od {t1} do {t2} "
                f"szt.; {_pl(p1 * 0.8)} zł od {t2 + 1} szt. Klient zamawia {q} szt. Koszt dostawy {_pl(_amount(r, 10, 60))} zł.")
    if k == 6:
        return (f"Dziś jest {_show(r, d)}. Reklamację złożono {r.randint(1, 120)} dni temu, a odpowiedź wysłano "
                f"{r.randint(1, 30)} dni temu.")
    if k == 7:
        return (f"Oferta A: {_pl(a)} zł brutto, oferta B: {_pl(b)} zł brutto, oferta C: {_pl(_amount(r))} zł netto. "
                f"Wszystkie ceny zawierają podatek VAT 23%.")
    if k == 8:
        h = r.choice([date(d.year, 1, 1), date(d.year, 5, 1), date(d.year, 5, 3), date(d.year, 8, 15),
                      date(d.year, 11, 1), date(d.year, 11, 11), date(d.year, 12, 25), date(d.year, 12, 26)])
        return (f"Termin rozprawy wyznaczono na {_show(r, h)}, a doręczenie nastąpiło {_show(r, d2)}. Pełnomocnik ma "
                f"{r.choice([7, 14, 21])} dni na odpowiedź, w terminie tygodnia od doręczenia.")
    if k == 9:
        dot = f"{int(a):,}".replace(",", ".") + f",{r.randint(0, 99):02d}"
        return f"Kwota zadłużenia wynosi {dot} zł, odsetki {_pl(_amount(r, 1, 9000))} zł (stan na {_show(r, d)})."
    if k == 10:
        start = _date(r, 2019, 2026)
        end = start + timedelta(days=r.randint(1, 400))
        return (f"Okres gwarancji: od {_show(r, start)} do {_show(r, end)}. Wynagrodzenie {_pl(a)} PLN płatne w terminie "
                f"miesiąca, kara umowna 0,5% za każdy dzień zwłoki.")
    nb = _pl(a).replace(" ", " ")
    return (f"Saldo rachunku na dzień {_show(r, d)}: {nb} zł; wpłata z {_show(r, d2)} – {_pl(b)} zł; prowizja 2,5% "
            f"(VAT zw.). Rachunek prowadzony od 3 lat.")


def corpus_right():
    r = random.Random(SEED)
    return [_right(r).replace("r..", "r.") for _ in range(N_RIGHT)]


def corpus_cases():
    """(case, snippet): forms that were read wrong; each gives a different text now (test_facts_numbers.py)."""
    r = random.Random(SEED + 1)
    out = []
    for _ in range(8):
        d = _date(r, 2019, 2026)
        e = r.randint(1000, 999_999)
        dot = f"{e:,}".replace(",", ".")
        out += [
            ("dot-thousands euro", f"Kwota {dot} euro, kurs {r.randint(4, 4)},{r.randint(1000, 9999)} zł z {_show(r, d)}."),
            ("dot-thousands count", f"Termin {r.randint(1, 9)}.{r.randint(100, 999)} dni od {_show(r, d)}."),
            ("fraction of a duration", f"Umowa z {_show(r, d)} na {r.choice(['1,5 roku', 'pół roku', 'półtora roku', '2,5 roku'])}."),
            ("capitalised spending verb", f"Budżet wynosi {_pl(_amount(r, 5000, 90000))} zł. "
                                          f"{r.choice(['Wykorzystano', 'Wydano'])} {_pl(_amount(r, 100, 4000))} zł."),
            ("negative amount", f"Saldo konta: -{_pl(_amount(r, 10, 9000))} zł, wpłata {_pl(_amount(r, 10, 9000))} zł."),
            ("day off before 2011", f"Posiedzenie odbyło się {_show(r, date(r.randint(1995, 2010), 1, 6))}."),
        ]
    out.append(("12 November 2018", "Termin mija 12 listopada 2018 r."))
    return [(c, x.replace("r..", "r.")) for c, x in out]


def _h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_states_read_right_keep_their_injected_text_byte_for_byte():
    want = json.loads(DATA.read_text(encoding="utf-8"))
    right = corpus_right()
    assert len(right) == len(want["right"]) == N_RIGHT and sum(bool(facts(x)) for x in right) == len(right)
    changed = [x for x, h in zip(right, want["right"]) if _h(inject(x)) != h]
    assert not changed, changed[:3]


def test_the_forms_read_wrong_now_give_another_text():
    want = json.loads(DATA.read_text(encoding="utf-8"))
    cases = corpus_cases()
    assert len(cases) == len(want["cases"])
    same = [(c, x) for (c, x), h in zip(cases, want["cases"]) if _h(inject(x)) == h]
    assert not same, same[:3]


def test_duration_plural_wording_is_kept_for_training_parity():
    """"+ 6 miesiące" and "+ 5 lata" are wrong Polish (6 miesięcy, 5 lat), but the numbers are right and the models
    were trained on this wording: it is kept until the next training changes it with them."""
    six = facts("Umowa z dnia 1 marca 2025 r. zawarta na 6 miesięcy.")
    five = facts("Umowa z dnia 1 marca 2025 r. zawarta na 5 lat.")
    assert six[1] == "1 marca 2025 r. + 6 miesiące (kalendarzowo) = 1 września 2025 r. (poniedziałek)"
    assert five[1] == "1 marca 2025 r. + 5 lata (kalendarzowo) = 1 marca 2030 r. (piątek)"
