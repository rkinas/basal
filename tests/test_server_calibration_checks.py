"""basal-serve's start-up checks: the temperatures of a calibration file, a missing --api-keys file."""
import sys

import pytest

from basal import server as S
from basal.server import check_calibration


def refused(cal):
    try:
        check_calibration(cal, 1, "CAL.json")
        return False
    except SystemExit:
        return True


@pytest.mark.parametrize("T", [0, 0.0, -1.0, float("nan"), float("inf"), False, "0", "nan", "inf", "abc", None, [1]])
def test_a_temperature_that_is_not_a_finite_number_above_zero_is_refused_at_start_up(T):
    assert refused({"prompt": 1, "temperature_per_prim": {"choice": T}})
    assert refused({"prompt": 1, "temperature_per_bucket": {"choice": {"2-10": T}}})


@pytest.mark.parametrize("cal", [{"temperature_per_prim": {"choice": 1.5}}, {"temperature_per_prim": {"choice": 2}},
                                 {"temperature_per_bucket": {"choice": {"2-10": 2.0}}},
                                 {"temperature_per_prim": {"choice": "1.2"}},
                                 {"temperature_per_bucket": {"choice": {"2-10": "1.1"}}},
                                 {"temperature_per_prim": {"nobody_asks": 0}}, {}])
def test_a_valid_calibration_is_accepted(cal):
    assert not refused({"prompt": 1, **cal})


def test_the_question_types_of_a_request_are_the_ones_whose_temperatures_are_checked():
    from basal import server
    assert server.QUESTION_TYPES == ("choice", "noul", "score", "act", "multi", "tool")
    with pytest.raises(server.RequestError, match="unknown type"):
        server.to_items("s", {"q": {"type": "nobody_asks", "instructions": "?"}}, 1)


@pytest.mark.parametrize("key", ["choice", "nobody_asks"])
def test_a_bad_bucket_name_is_refused_under_any_key(key):
    assert refused({"prompt": 1, "temperature_per_bucket": {key: {"x": 1.0}}})


def test_a_missing_api_keys_file_is_warned_about_at_start_up(monkeypatch, tmp_path, capsys):
    def stop(*args):
        raise SystemExit("stop after the warning")
    monkeypatch.setattr(S, "exit_on_sigterm", lambda: None)  # no SIGTERM handler in the test process
    monkeypatch.setattr(S, "refuse_lean_flex", stop)
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--api-keys", str(tmp_path / "keys.json")])
    try:
        S.main()
    except SystemExit:
        pass
    assert "no such file" in capsys.readouterr().err


def _gguf_args(calibration=None, off=False):
    from types import SimpleNamespace
    return SimpleNamespace(calibration=calibration, no_calibration=off)


def test_a_gguf_file_served_with_the_bf16_calibration_says_so_at_start(tmp_path):
    """--mode gguf beside a model folder without CALIBRATION.gguf.json applies CALIBRATION.json (bf16 readouts): the
    server says which file and how to fit a GGUF one; answers are unchanged."""
    (tmp_path / "CALIBRATION.json").write_text('{"temperature_per_prim": {"choice": 1.14}}', encoding="utf-8")
    cal = S.calibration_file(tmp_path, "gguf")
    assert cal.name == "CALIBRATION.json"
    note = S.gguf_calibration_note("gguf", _gguf_args(), cal, {"temperature_per_prim": {"choice": 1.14}})
    assert note.startswith("--mode gguf: no CALIBRATION.gguf.json") and "CALIBRATION.json (fitted on bf16 readouts)" in note
    assert "basal-calibrate" in note


@pytest.mark.parametrize("kind, name, args, data", [
    ("gguf", "CALIBRATION.gguf.json", _gguf_args(), {"n": 1}),        # the GGUF file: nothing to say
    ("gguf", "CALIBRATION.gguf.o2.json", _gguf_args(), {"n": 1}),     # (its other-orders file)
    ("gguf", "CALIBRATION.json", _gguf_args("mine.json"), {"n": 1}),  # --calibration: the user's choice
    ("gguf", "CALIBRATION.json", _gguf_args(off=True), {}),           # --no-calibration
    ("gguf", "CALIBRATION.json", _gguf_args(), {}),                   # no file at all
    ("mlx", "CALIBRATION.json", _gguf_args(), {"n": 1}),              # another engine
])
def test_no_gguf_calibration_note_otherwise(tmp_path, kind, name, args, data):
    assert S.gguf_calibration_note(kind, args, tmp_path / name, data) is None
