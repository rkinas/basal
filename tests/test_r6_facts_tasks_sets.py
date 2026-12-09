"""Regression tests for Round-6 defects in sets, media, and navtree."""
import io
import json

import pytest

from basal import media, navtree, server, sets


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
