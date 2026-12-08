"""Regression tests for Round-5 Group 3 defects in tasks, sets, media, navigate, and navcut."""
import asyncio
import io
import json
import re

import pytest

from basal import media, navcut, navigate, sets, tasks
from tests.test_server import FakeServer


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
