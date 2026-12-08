"""Regression tests for Round-6 defects in tasks, sets, media, and navtree."""
import asyncio
import io
import json
import re

import pytest

from basal import media, navtree, server, sets, tasks
from tests.test_server import FakeServer


# --------------------------------------------------------------------------------------------- basal/tasks: signs/nums

def test_extract_range_upper_bounds_stay_positive():
    def by_text(pref):
        def probs(prompt, ids):
            s = "".join(map(chr, prompt))
            opts = re.findall(r"^[A-Z]\. (.*)$", s, re.M)[-len(ids):]
            w = [pref(s, o) for o in opts]
            return [x / sum(w) for x in w]
        return probs

    state = (
        "Temperatura w ciągu dnia: 18° - 22°.\n"
        "Wilgotność powietrza: 40% - 60%.\n"
        "Do zapłaty: 1 000 zł \u2212 200 zł rabatu."
    )
    want = {
        "tmax": ("Temperatura", "22°."),
        "hmax": ("Wilgotność", "60%."),
        "rabat": ("Do zapłaty", "200"),
    }

    def pref(s, o):
        q = s.split("<user>")[-1]
        m = re.search(r"pola: (\w+)", q) or re.search(r"field: (\w+)", q)
        line_kw, value = want[m.group(1)]
        if "W której linii" in q or "Which line" in q:
            return 9 if line_kw in o else 1
        return 9 if o == value else 1

    schema = {"type": "object", "properties": {
        "tmax": {"type": "integer"},
        "hmax": {"type": "integer"},
        "rabat": {"type": "integer"},
    }}
    out = asyncio.run(FakeServer(by_text(pref))._run({
        "state": state, "lang": "pl", "questions": {"x": {"type": "extract", "schema": schema}},
    }))["answers"]["x"]
    assert out["data"] == {"tmax": 22, "hmax": 60, "rabat": 200}


@pytest.mark.parametrize("state, span, want", [
    ("Temperatura: 18° - 22°", "22°", 22),
    ("Wilgotność: 40% - 60%", "60%", 60),
    ("Stężenie: 1‰ - 5‰", "5‰", 5),
    ("Cena: 10€ - 20€", "20€", 20),
    ("Price: 10$ - 20$", "20$", 20),
    ("Price: 10£ - 20£", "20£", 20),
    ("Price: 10¥ - 20¥", "20¥", 20),
    ("Pkt 1. - 5", "5", 5),
    ("Poz (a) - 5", "5", 5),
    ("Poz [a] - 5", "5", 5),
    ("Poz {a} - 5", "5", 5),
    ("Do zapłaty: 1 000 zł \u2212 200 zł", "200", 200),
    ("Temperatura: \u2212 5 °C", "5", -5),
    ("Temperatura: - 5 °C", "- 5 °C", -5),
    ("Temperatura: - 5 °C", "- 5", -5),
    ("Temperatura: \u2013 5 °C", "\u2013 5 °C", -5),
    ("Temperatura: \u2013 5 °C", "\u2013 5", -5),
    ("Temp = - 5 °C", "- 5 °C", -5),
    ("(- 5 °C)", "- 5 °C", -5),
    ("[- 5 °C]", "- 5 °C", -5),
    ("Items:\n- 5 kg", "- 5 kg", 5),
    ("Cena \u2013 500 zł", "\u2013 500 zł", 500),
    ("Temperatura: 18° - 22°", "- 22°", 22),
    ("Amount: -$500", "$500", -500),
    ("Amount: - $500", "$500", -500),
    ("Amount: - $500", "- $500", -500),
    ("Amount: \u2212$500", "$500", -500),
    ("Kwota: -€100,50", "€100,50", -100.5),
])
def test_with_leading_sign_and_parse_number_cases(state, span, want):
    s0 = state.rfind(span)
    assert s0 >= 0
    num_txt = tasks._with_leading_sign(state, s0, span)
    lang = "pl" if "," in span else "en"
    assert tasks.parse_number(num_txt, lang=lang) == want


@pytest.mark.parametrize("text, lang, want", [
    ("-$500", "en", -500),
    ("-€100,50", "pl", -100.5),
    ("-£50.00", "en", -50.0),
    ("\u2212$500", "en", -500),
    ("-¥1000", "en", -1000),
    ("Total: - $500", "en", -500),
    ("US$500", "en", 500),
    ("- 5 kg", "en", 5),
    ("Items:\n- 5 kg", "en", 5),
    ("Items:\n\u2013 5 kg", "en", 5),
    ("Items:\n-5 kg", "en", -5),
    ("Items:\n\u2212 5 kg", "en", -5),
    ("1234.567", "pl", 1234.567),
    ("1234,567", "en", 1234.567),
])
def test_parse_number_currency_multiline_bullet_and_four_digit_decimal(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want


def test_four_digit_decimal_with_three_fraction_digits_is_unambiguous():
    assert tasks.ambiguous_separator("1234.567") is False
    assert tasks.ambiguous_separator("1234,567") is False
    assert tasks.ambiguous_separator("1,234") is True


# ------------------------------------------------------------------------------------------ basal/tasks: classify keys

def test_classify_multi_typed_keys_exclusive_and_fallback():
    body, _ = tasks.expand({"state": "Item.", "questions": {
        "c": {"type": "classify", "labels": [1, 2, 3], "multi_label": True, "exclusive": [3]},
    }})
    assert body["questions"]["c::labels"]["exclusive"] == ["3"]

    body_fb, _ = tasks.expand({"state": "Item.", "questions": {
        "c": {"type": "classify", "labels": [0, 1], "multi_label": True, "fallback": 0},
    }})
    assert body_fb["questions"]["c::labels"]["fallback"] == "0"

    body_bool, _ = tasks.expand({"state": "Item.", "questions": {
        "c": {"type": "classify", "labels": [True, False], "multi_label": True, "exclusive": [True], "fallback": False},
    }})
    assert body_bool["questions"]["c::labels"]["exclusive"] == ["true"]
    assert body_bool["questions"]["c::labels"]["fallback"] == "false"

    body_null, _ = tasks.expand({"state": "Item.", "questions": {
        "c": {"type": "classify", "labels": [None, "other"], "multi_label": True, "exclusive": [None]},
    }})
    assert body_null["questions"]["c::labels"]["exclusive"] == ["null"]

    # End-to-end through FakeServer
    def probs(prompt, ids):
        s = "".join(map(chr, prompt))
        p = 0.85 if '"3"' in s or "„3”" in s else 0.1
        return [p, 1 - p] if "A. Yes" in s else [1 - p, p]

    ans = asyncio.run(FakeServer(probs)._run({"state": "Item.", "questions": {
        "c": {"type": "classify", "labels": [1, 2, 3], "multi_label": True, "exclusive": [3]},
    }}))["answers"]["c"]
    assert ans["labels"] == ["3"] and ans["constraints_applied"]["chosen"] == "exclusive"

    # Mismatched types (bool/float vs int) must still be refused
    with pytest.raises(ValueError):
        tasks.expand({"state": "Item.", "questions": {
            "c": {"type": "classify", "labels": [1, 2, 3], "multi_label": True, "fallback": True},
        }})
    with pytest.raises(ValueError):
        tasks.expand({"state": "Item.", "questions": {
            "c": {"type": "classify", "labels": [1, 2, 3], "multi_label": True, "exclusive": [1.0]},
        }})


# --------------------------------------------------------------------------------------------------------- basal/sets

@pytest.mark.parametrize("objective", ["threshold", "exact", "iou", "f1"])
def test_sets_exclusive_none_wins_when_fallback_unset(objective):
    probs = {None: 0.99, "ordinary": 0.01}
    sel, _, applied = sets.select(probs, objective=objective, exclusive=[None])
    assert sel == [None]
    assert applied["exclusive"] == [None]
    assert applied["fallback"] is None
    assert applied["chosen"] == "exclusive"

    items = server.to_items("S", {"q": {
        "type": "multi", "instructions": "Pick", "criteria": [None, "ordinary"],
        "objective": objective, "exclusive": [None],
    }})
    ans = server.multi_answer(items[0], [0.99, 0.01])
    assert ans["selected"] == [None]
    assert ans["constraints_applied"]["exclusive"] == [None]
    assert ans["constraints_applied"]["chosen"] == "exclusive"


@pytest.mark.parametrize("fb_key, other_key", [(0, 1), (False, True), ("", "a")])
@pytest.mark.parametrize("objective", ["threshold", "exact", "iou", "f1"])
def test_sets_falsy_fallback_excluded_from_alone_and_selected_as_fallback(fb_key, other_key, objective):
    probs = {fb_key: 0.85, other_key: 0.05}
    sel, _, applied = sets.select(probs, objective=objective, exclusive=[fb_key], fallback=fb_key)
    assert sel == [fb_key]
    assert applied["exclusive"] == []
    assert applied["fallback"] == fb_key and type(applied["fallback"]) is type(fb_key)
    assert applied["chosen"] == "fallback"


@pytest.mark.parametrize("keys, kw", [
    ([1, 2], {"fallback": True}),
    ([1, 2], {"exclusive": [1.0]}),
    ([1, 2], {"exclusive": [1], "fallback": True}),
    ([0, 1], {"fallback": False}),
    ([True, False], {"fallback": 1}),
    ([1, 2], {"exclusive": [float("nan")]}),
    ([1, 2], {"exclusive": [float("inf")]}),
    ([1, 2], {"fallback": float("nan")}),
    ([1, 2], {"fallback": float("-inf")}),
    ([1, 2], {"fallback": 1, "fallback_threshold": float("nan")}),
    ([float("nan"), "a"], {}),
])
def test_sets_validate_rejects_bool_int_float_confusion_and_non_finite(keys, kw):
    with pytest.raises(ValueError):
        sets.validate("q", "threshold", keys, **kw)


def test_sets_select_rejects_type_mismatch_and_non_finite():
    with pytest.raises(ValueError):
        sets.select({1: 0.9, 2: 0.1}, fallback=True)
    with pytest.raises(ValueError):
        sets.select({1: 0.9, 2: 0.1}, exclusive=[1.0])
    with pytest.raises(ValueError):
        sets.select({1: 0.9, 2: 0.1}, exclusive=[1], fallback=True)
    with pytest.raises(ValueError):
        sets.select({"a": float("nan"), "b": 0.5})
    with pytest.raises(ValueError):
        sets.select({"a": float("inf"), "b": 0.5})
    with pytest.raises(ValueError):
        sets.select({float("nan"): 0.5, "b": 0.5})
    with pytest.raises(ValueError):
        sets.select({"a": 0.5, "b": 0.5}, threshold=float("nan"))
    with pytest.raises(ValueError):
        sets.select({"a": 0.5, "b": 0.5}, fallback="a", fallback_threshold=float("inf"))


# -------------------------------------------------------------------------------------------------------- basal/media

@pytest.mark.parametrize("kind", ["xmp", "raw_profile"])
@pytest.mark.parametrize("transparency", [None, 30000])
def test_media_16bit_png_orientation_xmp_and_raw_profile(kind, transparency):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image, PngImagePlugin

    a = np.full((20, 40), 50000, np.uint16)
    a[:10, :10] = 5000  # dark corner at top-left of stored pixels
    if transparency is not None:
        a[15:, 30:] = transparency
    im = Image.fromarray(a)
    pnginfo = PngImagePlugin.PngInfo()
    if kind == "xmp":
        xmp = (
            '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>'
            '</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        pnginfo.add_itxt("XML:com.adobe.xmp", xmp)
    else:
        exif = Image.Exif()
        exif[0x0112] = 6
        raw_exif = exif.tobytes()
        hex_body = raw_exif.hex()
        raw_profile = f"\nexif\n{len(raw_exif):8d}\n" + "\n".join(
            hex_body[i:i + 72] for i in range(0, len(hex_body), 72)
        ) + "\n"
        pnginfo.add_text("Raw profile type exif", raw_profile)

    buf = io.BytesIO()
    kw = {"pnginfo": pnginfo}
    if transparency is not None:
        kw["transparency"] = transparency
    im.save(buf, "PNG", **kw)

    out = media._image(buf.getvalue(), 0)
    assert out.size == (20, 40)
    assert out.getpixel((out.size[0] - 2, 2))[0] < 40
    assert out.getpixel((2, 2))[0] > 150


@pytest.mark.parametrize("vals, want", [
    ([-1e-38, -5e-39, -2.5e-39, 0.0], [0, 128, 191, 255]),
    ([-3e38, 0.0, 1e38, 3e38], [0, 128, 170, 255]),
])
def test_media_ranged_float64_avoids_float32_overflow(vals, want):
    pytest.importorskip("PIL")
    import numpy as np
    from PIL import Image

    arr = np.array([vals], dtype=np.float32)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="F").save(buf, "TIFF")
    out = media._image(buf.getvalue(), 0)
    got = [out.getpixel((x, 0))[0] for x in range(len(vals))]
    assert got == want


# ------------------------------------------------------------------------------------------------------ basal/navtree

@pytest.mark.parametrize("bad_group", [["a"], 123, 0, False, {"k": "v"}])
def test_navtree_rejects_non_string_jsonl_group(tmp_path, bad_group):
    f = tmp_path / "docs.jsonl"
    f.write_text(json.dumps({"id": "d1", "text": "Hello world.", "group": bad_group}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="group must be a string"):
        list(navtree.documents([f]))
    with pytest.raises(ValueError, match="group must be a string"):
        navtree.build([f], group_dirs=True)


def test_navtree_accepts_none_and_string_jsonl_groups(tmp_path):
    f = tmp_path / "docs.jsonl"
    lines = [
        json.dumps({"id": "d1", "text": "Hello world.", "group": None}),
        json.dumps({"id": "d2", "text": "Second doc.", "group": "guides"}),
        json.dumps({"id": "d3", "text": "Third doc.", "group": ""}),
        json.dumps({"id": "d4", "text": "Fourth doc."}),
    ]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    nodes = navtree.build([f], group_dirs=True)
    assert any(n["id"] == "dir:guides" and n["title"] == "guides" for n in nodes)


def test_unicode_minus_span_range_vs_unary():
    # Unicode minus span extracted from a range/subtraction must stay positive, while unary minus stays negative
    s1 = "Temperatura w ciągu dnia: 18° \u2212 22°."
    assert tasks.parse_number(tasks._with_leading_sign(s1, s1.index("\u2212"), "\u2212 22°."), lang="pl") == 22
    s2 = "Do zapłaty: 1 000 zł \u2212 200 zł rabatu."
    assert tasks.parse_number(tasks._with_leading_sign(s2, s2.index("\u2212"), "\u2212 200"), lang="pl") == 200
    s3 = "Temperatura: \u2212 5 °C"
    assert tasks.parse_number(tasks._with_leading_sign(s3, s3.index("\u2212"), "\u2212 5 °C"), lang="pl") == -5
