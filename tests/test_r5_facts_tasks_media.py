"""Regression tests for Round-5 Group 3 defects in facts, tasks, sets, media, navigate, and navcut."""
import asyncio
import io
import json
import re
from datetime import date

import pytest

from basal import facts, media, navcut, navigate, sets, tasks
from tests.test_server import FakeServer


# --------------------------------------------------------------------------------------------- R5-FCT-01: basal/facts

@pytest.mark.parametrize("text", [
    "Kurs wynosi 4,05 zł za 1 USD. Kwota 100 euro.",
    "Kurs średni NBP wynosi 4,50 zł / CHF. Kwota 100 euro.",
    "Kurs wymiany 4,10 zł za dolara. Kwota 100 euro.",
    "Kurs 4,20 zł/GBP. Kwota 100 euro.",
])
def test_r5_fct_non_eur_kurs_rejected(text):
    out = facts.facts(text)
    assert not any(" euro × " in line for line in out), out


def test_r5_fct_eur_kurs_and_zastosowany_still_work():
    out = facts.facts("Kurs średni NBP wynosi 4,3770 zł za 1 euro. Kwota 100 euro.")
    assert "100 euro × 4,3770 zł = 437,70 zł" in out, out
    out2 = facts.facts("Kurs 4,31 zł zastosowany do umowy. Kwota 100 euro.")
    assert "100 euro × 4,31 zł = 431,00 zł" in out2, out2


def test_r5_fct_rates_window_linear_on_repeated_kurs():
    from tests.cpu_time import growth
    small = "kurs 4,31 zł " * 200
    large = "kurs 4,31 zł " * 3_200
    ratio = growth(lambda: facts._rates(small), lambda: facts._rates(large), below=48)
    assert ratio < 48, f"16x input took {ratio:.1f}x CPU time"


@pytest.mark.parametrize("text", [
    "Budżet zasilono kwotą 2 000 zł. Wydano 500 zł.",
    "Budżet powiększono o sumę 2 000 zł. Wydano 500 zł.",
    "Budżet przekroczono o ponad 2 000 zł. Wydano 500 zł.",
    "Budżet pomniejszono kwotą 2 000 zł. Wydano 500 zł.",
])
def test_r5_fct_budget_change_verbs_omit_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


def test_r5_fct_budget_change_verb_with_do_keeps_working():
    out = facts.facts("Budżet zwiększono do 12 000 zł. Wydano 5 000 zł.")
    assert out == ["budżet 12 000,00 zł − wydano 5 000,00 zł = 7 000,00 zł"], out


def test_r5_fct_budget_scoped_to_next_budget_declaration():
    out = facts.facts("Budżet A: 10 000 zł. Budżet B: 5 000 zł, wydano z niego 1 000 zł.")
    assert not any("10 000,00 zł −" in line for line in out), out
    assert "budżet 5 000,00 zł − wydano 1 000,00 zł = 4 000,00 zł" in out, out


@pytest.mark.parametrize("text", [
    "Wydano 1 000 zł. Budżet wynosi 10 000 zł. Wydano 2 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano 2 000 zł. Podpisano umowę. Rozpoczęto prace. Wydano 3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano 2 000 zł na sprzęt. Wydano na odnowienie elewacji budynku mieszkalnego 3 000 zł.",
    "Budżet wynosi 10 000 zł. Wydano 2 000 zł na sprzęt. Wydano 500 euro na transport.",
    "Budżet wynosi 10 000 zł. Wydano 500 euro, a nie 2 000 zł.",
])
def test_r5_fct_budget_outside_window_unbound_or_post_negated_omits_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


@pytest.mark.parametrize("text", [
    "Zamówiono 2 szt. × 50,00 zł. Darmowa dostawa od 200 zł.",
    "Zamówiono 2 szt. × 50,00 zł. Dostawa gratis powyżej 150 zł.",
    "Zamówiono 2 szt. × 50,00 zł. Bezpłatna wysyłka przy zamówieniu za 300 zł.",
    "Zamówiono 2 szt. × 50,00 zł. Nieodpłatna przesyłka dla zamówień 250 zł.",
    "Zamówiono 2 szt. × 50,00 zł. Koszt dostawy nie wynosi 20 zł.",
    "Zamówiono 2 szt. × 50,00 zł. Dostawa poniżej 200 zł jest płatna.",
])
def test_r5_fct_free_delivery_threshold_and_negated_fee_skipped(text):
    out = facts.facts(text)
    assert not any(" + " in line for line in out), out


def test_r5_fct_normal_delivery_fee_still_added():
    out = facts.facts("Zamówiono 2 szt. × 50,00 zł. Dostawa 15,00 zł.")
    assert "100,00 zł + 15,00 zł = 115,00 zł" in out, out


def test_r5_fct_six_item_order_subtotal_includes_all_items():
    text = "Zamówiono 2 × 10 zł, 2 × 20 zł, 2 × 30 zł, 2 × 40 zł, 2 × 50 zł, 2 × 60 zł. Dostawa 10 zł."
    out = facts.facts(text)
    assert any("= 420,00 zł" in line for line in out), out
    assert "420,00 zł + 10,00 zł = 430,00 zł" in out, out
    assert not any("= 300,00 zł" in line or "= 310,00 zł" in line for line in out), out


@pytest.mark.parametrize("text", [
    "Umowa z dnia 1 marca 2025 r., termin 1/2 dnia.",
    "Umowa z dnia 1 marca 2025 r., termin 3 / 4 dnia.",
    "Umowa z dnia 1 marca 2025 r., płatność 10 dnia miesiąca.",
    "Umowa z dnia 1 marca 2025 r., dostawa 2 dnia roboczego.",
    "Umowa z dnia 1 marca 2025 r., 2 rok obowiązywania.",
    "Umowa z dnia 1 marca 2025 r., 3 miesiąc realizacji.",
    "Umowa z dnia 1 marca 2025 r., 2 tydzień prac.",
])
def test_r5_fct_fractional_denominator_and_ordinal_singular_durations_skipped(text):
    out = facts.facts(text)
    assert out == ["1 marca 2025 r. to sobota"], out


def test_r5_fct_fractional_denominator_ago_skipped():
    out = facts.facts("Dziś jest 10 marca 2025 r. Wpłata nastąpiła 1/2 dni temu.")
    assert not any("dni przed" in line for line in out), out


def test_r5_fct_discount_percent_not_read_as_vat_and_unsupported_vat_suppressed():
    out = facts.facts("Cena 1 000,00 zł netto, rabat 5%, stawka VAT 23%.")
    assert any("× 1,23 = 1 230,00 zł" in line for line in out), out
    assert not any("1,05" in line for line in out), out

    out2 = facts.facts("Cena 1 000,00 zł netto, zniżka 8%, VAT 23%.")
    assert any("× 1,23 = 1 230,00 zł" in line for line in out2), out2
    assert not any("1,08" in line for line in out2), out2

    for text in (
        "Cena 1 000,00 zł netto, upust 5%, VAT 0%.",
        "Cena 1 000,00 zł netto, 5% rabatu, VAT 0%.",
        "Faktura VAT na 1 000,00 zł netto, rabat 5%.",
        "Cena 1 000,00 zł netto, stawka VAT 0%.",
        "Cena 1 000,00 zł netto, stawka VAT 0% lub 23%.",
    ):
        out3 = facts.facts(text)
        assert not any("× 1," in line or "÷ 1," in line for line in out3), (text, out3)


def test_r5_fct_historical_polish_holidays():
    assert date(1945, 7, 22) in facts.holidays(1945)
    assert date(1989, 7, 22) in facts.holidays(1989)
    assert date(1944, 7, 22) not in facts.holidays(1944)
    assert date(1990, 7, 22) not in facts.holidays(1990)

    assert date(1960, 1, 6) in facts.holidays(1960)
    assert date(1961, 1, 6) not in facts.holidays(1961)
    assert date(2010, 1, 6) not in facts.holidays(2010)
    assert date(2011, 1, 6) in facts.holidays(2011)


@pytest.mark.parametrize("text", [
    "Kwota 2'500,00 zł, VAT 23%.",
    "Kwota 2\u2019500,00 zł, VAT 23%.",
    "Kwota 2'500,00 zł i 1 000,00 zł.",
])
def test_r5_fct_apostrophe_thousands_does_not_emit_tail_amount(text):
    out = facts.facts(text)
    assert not any("500,00 zł" in line for line in out), out


# --------------------------------------------------------------------------------------------- R5-TSK-01: basal/tasks

@pytest.mark.parametrize("text, lang, want", [
    ("\u2013500,00 zł", "pl", -500.0),
    ("Saldo: \u2013500,00 zł", "pl", -500.0),
    ("Temperatura: \u2212 5 °C", "pl", -5),
    ("Temperatura: \u2013 5 °C", "pl", -5),
    ("Temperatura: - 5 °C", "pl", -5),
    ("\u2212\u00a05 °C", "pl", -5),
    ("10 - 5", "en", None),
    ("10 \u2013 5", "en", None),
    ("10 \u2212 5", "en", None),
])
def test_r5_tsk_parse_number_en_dash_and_spaced_unary_sign(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want


def test_r5_tsk_extract_spaced_unary_minus_and_binary_subtraction():
    def by_text(pref):
        def probs(prompt, ids):
            s = "".join(map(chr, prompt))
            opts = re.findall(r"^[A-Z]\. (.*)$", s, re.M)[-len(ids):]
            w = [pref(s, o) for o in opts]
            return [x / sum(w) for x in w]
        return probs

    state = "Temperatura: \u2212 5 °C\nKorekta: \u2013500,00 zł\nWynik: 10 - 5"
    want = {"temp": ("Temperatura", "5"), "corr": ("Korekta", "\u2013500,00 zł"), "sub": ("Wynik", "5")}

    def pref(s, o):
        q = s.split("<user>")[-1]
        m = re.search(r"pola: (\w+)", q) or re.search(r"field: (\w+)", q)
        line_kw, value = want[m.group(1)]
        if "W której linii" in q or "Which line" in q:
            return 9 if line_kw in o else 1
        return 9 if o == value else 1

    schema = {"type": "object", "properties": {
        "temp": {"type": "integer"}, "corr": {"type": "number"}, "sub": {"type": "integer"},
    }}
    out = asyncio.run(FakeServer(by_text(pref))._run({
        "state": state, "lang": "pl", "questions": {"x": {"type": "extract", "schema": schema}},
    }))["answers"]["x"]
    assert out["data"]["temp"] == -5
    assert out["data"]["corr"] == -500.0
    assert out["data"]["sub"] == 5


# ---------------------------------------------------------------------------------------------- R5-TSK-01: basal/sets

def test_r5_tsk_sets_exact_log_space_no_underflow_with_1200_labels():
    probs = {f"l{i}": 0.49 for i in range(1200)}
    probs["excl"] = 0.9
    sel, score, applied = sets.select(probs, objective="exact", exclusive=["excl"])
    assert sel == ["excl"] and applied["chosen"] == "exclusive"
    assert score == 0.0

    probs_fb = {f"l{i}": 0.49 for i in range(1200)}
    probs_fb["fb"] = 0.6
    sel2, _, applied2 = sets.select(probs_fb, objective="exact", fallback="fb")
    assert sel2 == ["fb"] and applied2["chosen"] == "fallback"

    # Impossible exclusive singleton (p=0.0) must not beat empty set; p=1.0 outside normal set makes singleton impossible
    probs_edge = {f"l{i}": 0.49 for i in range(1200)}
    probs_edge["e0"] = 0.0
    sel3, _, applied3 = sets.select(probs_edge, objective="exact", exclusive=["e0"])
    assert sel3 == [] and applied3["chosen"] == "empty"

    probs_one = {"a": 1.0, "b": 0.4, "excl": 0.9}
    sel4, score4, applied4 = sets.select(probs_one, objective="exact", exclusive=["excl"])
    assert sel4 == ["a"] and applied4["chosen"] == "labels" and abs(score4 - 0.06) < 1e-12


@pytest.mark.parametrize("kw", [
    {"exclusive": 123},
    {"exclusive": [[]]},
    {"fallback": []},
    {"fallback": 123},
])
def test_r5_tsk_sets_validate_bad_exclusive_and_fallback_raise_value_error(kw):
    for keys in (["a", "b"], {"a": "A", "b": "B"}):
        with pytest.raises(ValueError):
            sets.validate("q", "threshold", keys, **kw)


# --------------------------------------------------------------------------------------------- R5-TSK-01: basal/media

def test_r5_tsk_media_animated_includes_avif_and_heif(monkeypatch):
    pytest.importorskip("PIL")
    from PIL import Image
    assert "AVIF" in media.ANIMATED and "HEIF" in media.ANIMATED

    for fmt in ("AVIF", "HEIF"):
        im = Image.new("RGB", (16, 16), (10, 20, 30))
        im.format = fmt
        im.is_animated = True
        monkeypatch.setattr(Image, "open", lambda *a, _im=im, **k: _im)
        with pytest.raises(ValueError, match="frame"):
            media._image(b"fake", 0)


@pytest.mark.parametrize("transparency", [None, 30000])
def test_r5_tsk_media_high_byte_preserves_exif_orientation_for_16bit_png(transparency):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    a = np.full((20, 40), 50000, np.uint16)
    a[:10, :10] = 5000  # dark corner at top-left of stored pixels
    if transparency is not None:
        a[15:, 30:] = transparency
    im = Image.fromarray(a)
    exif = Image.Exif()
    exif[0x0112] = 6  # ROTATE_270 -> size becomes (20, 40), dark corner moves to top-right
    buf = io.BytesIO()
    kw = {"exif": exif.tobytes()}
    if transparency is not None:
        kw["transparency"] = transparency
    im.save(buf, "PNG", **kw)

    out = media._image(buf.getvalue(), 0)
    assert out.size == (20, 40)
    assert out.getpixel((out.size[0] - 2, 2))[0] < 40
    assert out.getpixel((2, 2))[0] > 150


# ------------------------------------------------------------------------------- R5-TSK-01: basal/navigate & navcut

def test_r5_tsk_navigate_parts_refuses_chunk_greater_than_split_at():
    tree = navigate.Tree([
        {"id": "p1", "parent": None, "kind": "page", "text": "Page 1"},
        {"id": "p1#1", "parent": "p1", "kind": "passage", "text": "Passage 1"},
    ])
    nav = navigate.Navigator(None, tree, split_at=10)
    qs = {"page": {"type": "rank", "instructions": "Q {candidate}",
                   "candidates": [{"key": f"k{i}", "text": f"t{i}"} for i in range(25)]}}
    with pytest.raises(navigate.SplitError, match="chunk"):
        nav.parts(qs, chunk=50, top=0)


def test_r5_tsk_parse_number_ignores_line_start_bullet_marker():
    assert tasks.parse_number("- 5 sztuk", lang="pl") == 5
    assert tasks.parse_number("\u2212 5 \u00b0C", lang="pl") == -5
    assert tasks.parse_number("-5", lang="pl") == -5


@pytest.mark.parametrize("bad_rec", [
    {"query": "q", "pages": "p1"},
    {"query": "q", "pages": 123},
    {"query": "q", "pages": [[]]},
    {"query": "q", "pages": [123]},
    {"query": "q", "pages": False, "passages": ["p1#1"]},
    {"query": "q", "passages": "p1#1"},
    {"query": "q", "passages": 123},
    {"query": "q", "passages": {"p1#1": 1}},
])
def test_r5_tsk_navcut_read_labels_validates_pages_and_passages_types(tmp_path, bad_rec):
    tree = navigate.Tree([
        {"id": "p1", "parent": None, "kind": "page", "text": "Page 1"},
        {"id": "p1#1", "parent": "p1", "kind": "passage", "text": "Passage 1"},
    ])
    f = tmp_path / "labels.jsonl"
    f.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    with pytest.raises(navcut.CutoffError, match="must be a list"):
        navcut.read_labels(f, tree)
