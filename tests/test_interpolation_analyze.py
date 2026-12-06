"""tools/interpolation/analyze.py: the paired bootstrap of two candidates' macro accuracy."""
import importlib.util
import warnings
from pathlib import Path

spec = importlib.util.spec_from_file_location("interpolation_analyze",
                                              Path(__file__).resolve().parents[1] / "tools/interpolation/analyze.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_two_candidates_with_no_item_in_common_give_no_difference_not_nan():
    """No item answered by both: the means of nothing were NaN, with numpy warnings, printed as "+nan [+nan, +nan]"."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert analyze.boot_diff(["a", "b"], {"a": 1}, {"b": 0}, {"a": 0, "b": 0}, 1, 100, 0) == (None, None, None, 0)
        d, lo, hi, n = analyze.boot_diff(["a", "b"], {"a": 1, "b": 1}, {"a": 0, "b": 1}, {"a": 0, "b": 0}, 1, 100, 0)
    assert (d, n) == (0.5, 2) and lo <= d <= hi
