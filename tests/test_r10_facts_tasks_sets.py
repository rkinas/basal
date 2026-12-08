"""Regression tests for defects in basal/tasks.py and basal/sets.py."""
import asyncio

import pytest

from basal import sets, tasks
from tests.test_server import FakeServer
from tests.test_tasks import by_text


# ----------------------------------------------------- 8. basal/tasks: large integral Decimal keeps exact int precision

@pytest.mark.parametrize("raw, lang, want", [
    ("Total: 9007199254740993.00 USD", "en", 9007199254740993),
    ("9007199254740993,00 zł", "pl", 9007199254740993),
    ("-9007199254740993.00", "en", -9007199254740993),
    ("100000000000000000000000000001.00", "en", 100000000000000000000000000001),
    ("0" * 5000 + "9007199254740993.00", "en", 9007199254740993),
])
def test_parse_number_preserves_exact_large_integral_decimal(raw, lang, want):
    got = tasks.parse_number(raw, integer=False, lang=lang)
    assert got == want and isinstance(got, int)
    got_int = tasks.parse_number(raw, integer=True, lang=lang)
    assert got_int == want and isinstance(got_int, int)


def test_parse_number_small_decimal_keeps_float_type_and_overflow_stays_none():
    small = tasks.parse_number("10.00", integer=False, lang="en")
    assert small == 10.0 and isinstance(small, float)
    assert tasks.parse_number("9" * 400 + ".00", integer=False, lang="en") is None
    assert tasks.parse_number("9" * 5000 + ".00", integer=True, lang="en") is None


def test_extract_number_and_line_item_preserve_large_integral_decimal():
    state = "Total: 9007199254740993.00 USD\n1 | Widget | 9007199254740993.00"
    schema = {"type": "object", "properties": {
        "total": {"type": "number"},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "amount": {"type": "number"},
        }}},
    }}

    def pref(s, o):
        q = s.split("<user>")[-1]
        if "one item of the list" in q:
            return 9 if ('Line: "1 | Widget' in q) == (o == "Yes") else 1
        if "Which line" in q:
            return 9 if "Total:" in o else 1
        return 9 if o in ("9007199254740993.00", "9007199254740993.00 USD") else 1

    res = asyncio.run(FakeServer(by_text(pref))._run({
        "state": state, "lang": "en",
        "questions": {"x": {"type": "extract", "schema": schema}},
    }))["answers"]["x"]
    assert res["data"]["total"] == 9007199254740993 and isinstance(res["data"]["total"], int)
    assert res["data"]["items"] == [{"amount": 9007199254740993}]
    assert isinstance(res["data"]["items"][0]["amount"], int)


# ---------------------------------------------- 9. basal/tasks: extract maxItems=0 on lists & maxItems on enum arrays

def test_extract_list_max_items_zero_and_validation():
    item_schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    schema0 = {"type": "object", "properties": {
        "items": {"type": "array", "maxItems": 0, "items": item_schema},
    }}
    body = {"state": "Item A\nItem B\n", "questions": {"x": {"type": "extract", "schema": schema0}}}
    expanded, plans = tasks.expand(body)
    assert plans["x"]["lists"]["items"]["max"] == 0
    assert plans["x"]["later"] == 0

    srv = FakeServer(by_text(lambda s, o: 9 if o == "Yes" else 1))
    res = asyncio.run(srv._run(body))["answers"]["x"]
    assert res["data"]["items"] == []
    assert res["fields"]["items"]["count"] == 0
    assert res["fields"]["items"]["dropped"] == 2

    # Omitted or None falls back to MAX_ITEMS
    assert tasks.max_items({"type": "array", "items": item_schema}) == tasks.MAX_ITEMS
    assert tasks.max_items({"type": "array", "maxItems": None, "items": item_schema}) == tasks.MAX_ITEMS
    assert tasks.max_items({"type": "array", "maxItems": 0, "items": item_schema}) == 0

    for bad in (-1, True, False, 1.5, "2", []):
        with pytest.raises(ValueError, match="maxItems must be a non-negative integer"):
            tasks.expand({"state": "Item A", "questions": {"x": {"type": "extract", "schema": {
                "type": "object", "properties": {"items": {"type": "array", "maxItems": bad, "items": item_schema}},
            }}}})


def test_extract_enum_array_forwards_max_items_including_zero():
    def schema(cap):
        spec = {"type": "array", "items": {"enum": ["a", "b", "c"]}}
        if cap is not None:
            spec["maxItems"] = cap
        return {"type": "object", "properties": {"tags": spec}}

    expanded_omitted, _ = tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(None)}}})
    assert "max" not in expanded_omitted["questions"]["x::f::tags"]

    expanded_1, _ = tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(1)}}})
    assert expanded_1["questions"]["x::f::tags"]["max"] == 1

    expanded_0, _ = tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(0)}}})
    assert expanded_0["questions"]["x::f::tags"]["max"] == 0

    def pref(s, o):
        if o != "Yes":
            return 1
        return 9 if '"a"' in s else 7 if '"b"' in s else 5

    srv = FakeServer(by_text(pref))
    res1 = asyncio.run(srv._run({"state": "Text", "lang": "en", "questions": {
        "x": {"type": "extract", "schema": schema(1)},
    }}))["answers"]["x"]
    assert res1["data"]["tags"] == ["a"]

    res0 = asyncio.run(srv._run({"state": "Text", "lang": "en", "questions": {
        "x": {"type": "extract", "schema": schema(0)},
    }}))["answers"]["x"]
    assert res0["data"]["tags"] == []

    for bad in (-1, True, False, 2.5, "1"):
        with pytest.raises(ValueError, match="maxItems must be a non-negative integer"):
            tasks.expand({"state": "Text", "questions": {"x": {"type": "extract", "schema": schema(bad)}}})


# ------------------------------- 10. basal/tasks: classify unhashable/non-finite label keys & typed exclusive/fallback

@pytest.mark.parametrize("bad_labels", [
    [["a"], "b"],
    [{"k": 1}, "b"],
    [{"name": ["a"]}, {"name": "b"}],
    [{"name": {"k": 1}}, {"name": "b"}],
    [{"name": float("nan")}, {"name": "b"}],
    [float("nan"), "b"],
    [float("inf"), "b"],
    [float("-inf"), "b"],
    {float("nan"): "bad", "b": "ok"},
    {float("inf"): "bad", "b": "ok"},
])
def test_classify_rejects_unhashable_and_non_finite_label_keys(bad_labels):
    for multi in (False, True):
        with pytest.raises(ValueError, match="criteria keys must be"):
            tasks.expand({"state": "Text", "questions": {
                "c": {"type": "classify", "labels": bad_labels, "multi_label": multi},
            }})


@pytest.mark.parametrize("q", [
    {"labels": ["true", "false"], "multi_label": True, "fallback": True},
    {"labels": ["true", "false"], "multi_label": True, "exclusive": [True]},
    {"labels": [1, 2, 3], "multi_label": True, "fallback": "1"},
    {"labels": [1, 2, 3], "multi_label": True, "exclusive": ["1"]},
    {"labels": ["1", "2", "3"], "multi_label": True, "fallback": 1},
    {"labels": ["1", "2", "3"], "multi_label": True, "exclusive": [1]},
    {"labels": ["null", "a"], "multi_label": True, "exclusive": [None]},
    {"labels": [None, "a"], "multi_label": True, "exclusive": ["null"]},
    {"labels": [True, False], "multi_label": True, "fallback": "false"},
    {"labels": [{"name": 1, "rubric": "one"}, {"name": 2, "rubric": "two"}], "multi_label": True, "fallback": "1"},
    {"labels": [1, 2], "multi_label": True, "exclusive": [["a"]]},
    {"labels": [1, 2], "multi_label": True, "fallback": ["a"]},
    {"labels": [1, 2], "multi_label": True, "exclusive": [float("nan")]},
])
def test_classify_multi_rejects_mismatched_typed_exclusive_and_fallback(q):
    with pytest.raises(ValueError):
        tasks.expand({"state": "Text", "questions": {"c": dict(type="classify", **q)}})


def test_classify_multi_with_synthesized_none_and_matching_typed_keys_still_valid():
    body, _ = tasks.expand({"state": "Text", "questions": {
        "c": {"type": "classify", "labels": [1, 2], "multi_label": True, "none": True},
    }})
    assert body["questions"]["c::labels"]["fallback"] == "none"
    assert set(body["questions"]["c::labels"]["criteria"]) == {"1", "2", "none"}

    body2, _ = tasks.expand({"state": "Text", "questions": {
        "c": {"type": "classify", "labels": [{"name": 1, "rubric": "one"}, {"name": 2, "rubric": "two"}],
              "multi_label": True, "fallback": 1},
    }})
    assert body2["questions"]["c::labels"]["fallback"] == "1"


# ---------------------------------------------- 11. basal/sets: select coerces legacy string threshold & rejects bool

def test_sets_select_coerces_legacy_string_threshold_and_fallback_threshold():
    probs = {"a": 0.3, "b": 0.1}
    sets.validate("q", "threshold", list(probs), threshold="0.25")
    sel, score, applied = sets.select(probs, threshold="0.25")
    assert sel == ["a"] and score is None and applied is None

    sel_fb, _, app_fb = sets.select({"a": 0.1, "b": 0.3}, fallback="b", threshold="0.25")
    assert sel_fb == ["b"] and app_fb["chosen"] == "fallback"
    assert app_fb["fallback_threshold"] == 0.25 and isinstance(app_fb["fallback_threshold"], float)

    sel_ft, _, app_ft = sets.select({"a": 0.1, "b": 0.2}, fallback="b", threshold="0.5", fallback_threshold="0.15")
    assert sel_ft == ["b"] and app_ft["chosen"] == "fallback"
    assert app_ft["fallback_threshold"] == 0.15 and isinstance(app_ft["fallback_threshold"], float)

    sel_iou, _, app_iou = sets.select({"a": 0.05, "b": 0.2}, objective="iou", fallback="b", fallback_threshold="0.15")
    assert sel_iou == ["b"] and app_iou["chosen"] == "fallback" and app_iou["fallback_threshold"] == 0.15


@pytest.mark.parametrize("kw", [
    {"threshold": True},
    {"threshold": False},
    {"threshold": "nan"},
    {"threshold": "inf"},
    {"threshold": "abc"},
    {"threshold": 10**400},
    {"fallback": "a", "fallback_threshold": True},
    {"fallback": "a", "fallback_threshold": False},
    {"fallback": "a", "fallback_threshold": "nan"},
    {"fallback": "a", "fallback_threshold": "inf"},
    {"fallback": "a", "fallback_threshold": "abc"},
    {"fallback": "a", "fallback_threshold": 10**400},
])
def test_sets_select_rejects_bool_and_invalid_thresholds(kw):
    with pytest.raises(ValueError):
        sets.select({"a": 0.5, "b": 0.2}, **kw)
