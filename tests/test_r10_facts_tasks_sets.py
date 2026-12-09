"""Regression tests for defects in basal/sets.py."""
import pytest

from basal import sets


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
