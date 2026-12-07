"""Regression tests for facts, tasks, and media defects."""
import io
import time

import pytest

from basal import facts, media, tasks


# ---------------------------------------------------------------------------- basal/facts: binary vs unary Unicode minus

@pytest.mark.parametrize("text, bad_sub, good_sub", [
    ("Różnica: 1 000 zł \u2212 200 zł. VAT 23%.", "-200,00 zł", "200,00 zł × 1,23 = 246,00 zł"),
    ("Do zapłaty: 1 000 zł \u2212 200 zł rabatu.", "-200,00 zł", "1 000,00 zł > 200,00 zł"),
    ("Cena 500 zł \u2212 100 zł = 400 zł.", "-100,00 zł", "500,00 zł > 100,00 zł"),
    ("Razem 100 zł \u2212 3 szt. × 10 zł.", "-3", "3 × 10,00 zł = 30,00 zł"),
    ("Kwota: 100 \u2212 50 zł, wpłata 20 zł.", "-50,00 zł", "50,00 zł > 20,00 zł"),
])
def test_facts_binary_unicode_minus_keeps_positive_right_operand(text, bad_sub, good_sub):
    out = facts.facts(text)
    assert not any(bad_sub in line for line in out), out
    assert any(good_sub in line for line in out), out


@pytest.mark.parametrize("text", [
    "Saldo: \u2212 500 zł, wpłata 200 zł.",
    "\u2212 500 zł, wpłata 200 zł.",
    "Saldo (\u2212 500 zł), wpłata 200 zł.",
    "Kwota = \u2212 500 zł, wpłata 200 zł.",
    "Saldo: 1 000 zł; \u2212 500 zł.",
    "Saldo: 1 000 zł, \u2212 500 zł.",
    "Pozycje:\n\u2212 500 zł, wpłata 200 zł.",
])
def test_facts_unary_spaced_unicode_minus_stays_negative(text):
    out = facts.facts(text)
    assert any("-500,00 zł" in line for line in out), out


# ------------------------------------------------------------------------------------ basal/facts: linked VAT rates scan

@pytest.mark.parametrize("text", [
    "Stawka VAT wynosi 23% i 0% na eksport. Kwota 1 000 zł.",
    "Podatek VAT wynosi 23% oraz 0% przy eksporcie. Kwota 1 000 zł.",
    "Podatek VAT wynosi 23%, 8% i 0% w zależności od towaru. Kwota 1 000 zł.",
])
def test_facts_vat_linked_zero_percent_with_trailing_phrase_suppresses_vat(text):
    out = facts.facts(text)
    assert not any("× 1," in line or "÷ 1," in line for line in out), out


@pytest.mark.parametrize("text, factors", [
    ("Stawka podatku VAT wynosi 23% i 8% dla towarów. Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawki VAT: 23%, 8% i 5% na wybrane towary. Kwota 1 000 zł.", ("1,23", "1,08", "1,05")),
    ("Stawka VAT 23% lub 8% (obniżona). Kwota 1 000 zł.", ("1,23", "1,08")),
    ("Stawka VAT 23% i 8% dla klientów detalicznych. Kwota 1 000 zł.", ("1,23", "1,08")),
])
def test_facts_vat_linked_multi_rates_with_trailing_phrase_preserved(text, factors):
    out = facts.facts(text)
    for k in factors:
        assert any(f"× {k}" in line for line in out), (k, out)


@pytest.mark.parametrize("text, bad_factor", [
    ("Kwota 1 000 zł netto. VAT 23% i 10% rabatu.", "1,10"),
    ("Kwota 1 000 zł netto. VAT 23% i rabat 10%.", "1,10"),
    ("Kwota 1 000 zł netto. VAT 23% oraz zniżka 8%.", "1,08"),
    ("Kwota 1 000 zł netto. VAT 23% oraz 5% zaliczki.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 15% zniżki.", "1,15"),
    ("Kwota 1 000 zł netto. VAT 23% dla 10% klientów.", "1,10"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% prowizji.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% oraz 5% kaucji.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% marży.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% odsetek.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% kary umownej.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% składki.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% akcyzy.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% cła.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% podatku dochodowego.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% bonifikaty.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% narzutu.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% i 5% premii.", "1,05"),
    ("Kwota 1 000 zł netto. VAT 23% oraz 5% dodatkowej opłaty serwisowej.", "1,05"),
])
def test_facts_vat_linked_non_vat_percentage_excluded(text, bad_factor):
    out = facts.facts(text)
    assert any("1 000,00 zł × 1,23 = 1 230,00 zł" in line for line in out), out
    assert not any(bad_factor in line for line in out), out


@pytest.mark.parametrize("text", [
    "VAT 23% " * 50_000,
    "VAT 23%" + " i 5%" * 80_000,
    "VAT \U0001f600 " + "5% " * 133_333,
])
def test_facts_vat_scan_linear_on_400k_adversarial_inputs(text):
    t0 = time.perf_counter()
    facts.facts(text)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"facts() took {elapsed:.3f}s on {len(text)}-char input"


# ------------------------------------------------------------------ basal/facts: scaled sub-budgets, z tego, fee filters

@pytest.mark.parametrize("text", [
    "Budżet główny: 2 mln zł, w tym budżet promocji: 500 000 zł, wydano 600 000 zł.",
    "Budżet A: 100 tys. zł, budżet B: 50 000 zł, wydano 10 000 zł.",
    "Budżet A: 500 000 zł, budżet B: 2 mln zł, wydano 100 000 zł.",
])
def test_facts_scaled_and_unscaled_budget_in_same_sentence_omits_remainder(text):
    out = facts.facts(text)
    assert not any(line.startswith("budżet ") for line in out), out


def test_facts_scaled_budget_in_earlier_sentence_allows_own_sentence_unscaled_budget():
    out = facts.facts("Budżet A: 2 mln zł. Budżet B: 50 000 zł, wydano 10 000 zł.")
    assert "budżet 50 000,00 zł − wydano 10 000,00 zł = 40 000,00 zł" in out, out


def test_facts_nested_z_tego_spending_omits_remainder_but_single_z_tego_works():
    out = facts.facts("Budżet: 10 000 zł. Wydano 4 000 zł, z tego wydano 1 000 zł na transport.")
    assert not any(line.startswith("budżet ") for line in out), out

    out_single = facts.facts("Budżet: 10 000 zł, z tego wydano 4 000 zł.")
    assert out_single == ["budżet 10 000,00 zł − wydano 4 000,00 zł = 6 000,00 zł"], out_single


@pytest.mark.parametrize("text", [
    "3 szt. × 100 zł. Dostawa do kwoty 200 zł kosztuje 25 zł.",
    "3 szt. × 100 zł. Dostawa do sumy 200 zł kosztuje 25 zł.",
    "3 szt. × 100 zł. Dostawa 15 zł za 10 kg.",
    "3 szt. × 100 zł. Dostawa 15 zł za 5 szt.",
    "3 szt. × 100 zł. Dostawa 15 zł/10 kg.",
    "3 szt. × 100 zł. Dostawa 15 zł za każde 5 szt.",
])
def test_facts_delivery_do_kwoty_and_multi_unit_fee_suppressed(text):
    out = facts.facts(text)
    assert not any(" + " in line for line in out), out


def test_facts_normal_delivery_fee_unaffected():
    out = facts.facts("3 szt. × 100 zł. Dostawa 15 zł.")
    assert "300,00 zł + 15,00 zł = 315,00 zł" in out, out


# ---------------------------------------------------------------- basal/tasks: prefix vs postfix currency leading signs

@pytest.mark.parametrize("state, s0, span, want_txt, lang, want_val", [
    ("Total: $-500", 9, "500", "-500", "en", -500),
    ("Total: €-100,50", 9, "100,50", "-100,50", "pl", -100.5),
    ("Total: $ - 500", 11, "500", "-500", "en", -500),
    ("Total: $- 500", 10, "500", "-500", "en", -500),
    ("£-50.25", 2, "50.25", "-50.25", "en", -50.25),
    ("(¥-1000)", 3, "1000", "-1000", "en", -1000),
])
def test_tasks_with_leading_sign_prefix_currency_negative(state, s0, span, want_txt, lang, want_val):
    assert state[s0:s0 + len(span)] == span
    got = tasks._with_leading_sign(state, s0, span)
    assert got == want_txt
    assert tasks.parse_number(got, lang=lang) == want_val


@pytest.mark.parametrize("text, lang, want", [
    ("$ - 500", "en", -500),
    ("$- 500", "en", -500),
    ("€ - 100,50", "pl", -100.5),
    ("Total: $-500", "en", -500),
    ("Total: €-100,50", "pl", -100.5),
    ("Total: $ - 500", "en", -500),
])
def test_tasks_parse_number_prefix_currency_negative(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want


@pytest.mark.parametrize("state, span, want", [
    ("10$ - 20$", "20$", 20),
    ("10$ - 20$", "20", 20),
    ("10$ - 20$", "- 20$", 20),
    ("100€ - 50€", "50€", 50),
    ("100€ - 50€", "50", 50),
    ("100 € - 50 €", "50 €", 50),
    ("100€-50€", "50€", 50),
    ("100 - $50", "$50", 50),
    ("100 - $50", "50", 50),
    ("100 - $50", "- $50", 50),
])
def test_tasks_postfix_currency_ranges_stay_positive(state, span, want):
    s0 = state.rfind(span)
    assert s0 >= 0
    num_txt = tasks._with_leading_sign(state, s0, span)
    assert tasks.parse_number(num_txt, lang="en") == want


# ------------------------------------------------------------------ basal/media: wide float32/int32 TIFF before thumbnail

@pytest.mark.parametrize("val, split_col", [
    (3.4e38, 2048),
    (3.4028235e38, 2100),
])
def test_media_wide_float32_step_edge_does_not_overshoot_to_inf(val, split_col):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    arr = np.empty((4, 4200), dtype=np.float32)
    arr[:, :split_col] = -val
    arr[:, split_col:] = val
    buf = io.BytesIO()
    Image.fromarray(arr, mode="F").save(buf, "TIFF")

    out = media._image(buf.getvalue(), 0)
    assert out.size == (media.MAX_SIDE, 4)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((media.MAX_SIDE - 1, 0)) == (255, 255, 255)


def test_media_wide_float32_nan_and_inf_still_refused():
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    for bad in (np.nan, np.inf, -np.inf):
        arr = np.zeros((4, 4200), dtype=np.float32)
        arr[2, 100] = bad
        buf = io.BytesIO()
        Image.fromarray(arr, mode="F").save(buf, "TIFF")
        with pytest.raises(ValueError, match="NaN or infinite"):
            media._image(buf.getvalue(), 0)


def test_media_wide_int32_step_edge_decodes_cleanly():
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    arr = np.empty((4, 4200), dtype=np.int32)
    arr[:, :2048] = -2**31
    arr[:, 2048:] = 2**31 - 1
    buf = io.BytesIO()
    Image.fromarray(arr, mode="I").save(buf, "TIFF")

    out = media._image(buf.getvalue(), 0)
    assert out.size == (media.MAX_SIDE, 4)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((media.MAX_SIDE - 1, 0)) == (255, 255, 255)


def test_facts_scaled_budget_before_spending_does_not_leak_into_later_budget():
    """A spending after a scaled budget must not be stolen by a later budget via scope_lo = 0."""
    out = facts.facts("Budżet A: 2 mln zł. Wydano 10 000 zł; budżet B: 50 000 zł.")
    assert not any("budżet" in f for f in out), out
