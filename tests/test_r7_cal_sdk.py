"""Regression tests for GGUF export calibration order validation and output-path collision checks."""
import json
import os

import httpx
import pytest

from basal import calibrate, decision_rules as dr, fit_decisions as fd, gguf_export


# -- basal/gguf_export.py: systemone_temperatures orders validation --------------------------------------------------

def _base_cal(**extra):
    cal = {
        "prompt": 2,
        "temperature_per_prim": {"choice": 1.1, "noul": 1.2, "score": 1.3},
    }
    cal.update(extra)
    return cal


@pytest.mark.parametrize("bad_orders", [
    True,
    False,
    1.5,
    0.5,
    float("inf"),
    float("-inf"),
    float("nan"),
    "1.5",
    "true",
    [1],
    {"orders": 1},
])
def test_gguf_export_rejects_invalid_raw_orders_top_level_and_fitted_on(bad_orders):
    """systemone_temperatures rejects bool, non-integral float, non-finite, and non-integer orders with ValueError."""
    # Top-level orders
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(_base_cal(orders=bad_orders))

    # Nested fitted_on.orders
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(_base_cal(fitted_on={"orders": bad_orders}))

    # Valid fitted_on.orders must not mask invalid top-level orders
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(_base_cal(orders=bad_orders, fitted_on={"orders": 1}))

    # Valid top-level orders must not mask invalid fitted_on.orders
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(_base_cal(orders=1, fitted_on={"orders": bad_orders}))


def test_gguf_export_accepts_valid_orders_and_catches_overflow_error(monkeypatch):
    """Valid integer/integral orders remain accepted; OverflowError from calibration_orders maps to ValueError."""
    for cal in (
        _base_cal(),
        _base_cal(orders=None),
        _base_cal(orders=1),
        _base_cal(orders=1.0),
        _base_cal(orders="1"),
        _base_cal(fitted_on="training summary string", orders=1),
        _base_cal(fitted_on={"orders": 1}),
    ):
        temps = gguf_export.systemone_temperatures(cal)
        assert temps["noul.2"] == pytest.approx(1.2)

    for multi in (2, 2.0, "auto", "2le0.5"):
        with pytest.raises(ValueError):
            gguf_export.systemone_temperatures(_base_cal(orders=multi))

    def boom(_cal):
        raise OverflowError("cannot convert infinity to integer")

    monkeypatch.setattr("basal.server.calibration_orders", boom)
    with pytest.raises(ValueError, match="orders"):
        gguf_export.systemone_temperatures(_base_cal(orders=1))


# -- basal/fit_decisions.py: --save-rows destination collisions ------------------------------------------------------

def _labelled_noul(path):
    path.write_text(
        json.dumps({
            "id": "r1",
            "state": "S",
            "group": "g1",
            "questions": {"q": {"type": "noul", "instructions": "Ok?", "answer_space": "sp", "gold": "yes"}},
        }) + "\n",
        encoding="utf-8",
    )
    return path


def test_fit_decisions_fit_refuses_save_rows_collision_with_out_and_report(tmp_path, monkeypatch):
    """fit refuses --save-rows colliding with --out or --report via exact, relative, symlink, or hard-link paths."""
    data = _labelled_noul(tmp_path / "data.jsonl")
    out = tmp_path / "RULES.json"
    rep = tmp_path / "REPORT.json"
    out.write_text("keep-out", encoding="utf-8")
    rep.write_text("keep-rep", encoding="utf-8")

    monkeypatch.setattr(fd, "collect", lambda *a, **k: pytest.fail("must refuse collision before collecting"))

    sub = tmp_path / "sub"
    sub.mkdir()
    sym_out = tmp_path / "sym_out.jsonl"
    sym_out.symlink_to(out)
    sym_rep = tmp_path / "sym_rep.jsonl"
    sym_rep.symlink_to(rep)
    hard_out = tmp_path / "hard_out.jsonl"
    os.link(out, hard_out)
    hard_rep = tmp_path / "hard_rep.jsonl"
    os.link(rep, hard_rep)

    # Also test dangling symlink (target file does not exist yet)
    new_out = tmp_path / "new_rules.json"
    dangling_sym = tmp_path / "dangling_rows.jsonl"
    dangling_sym.symlink_to(new_out)

    colliding_cases = [
        (out, rep, out),
        (out, rep, sub / ".." / "RULES.json"),
        (out, rep, sym_out),
        (out, rep, hard_out),
        (out, rep, rep),
        (out, rep, sub / ".." / "REPORT.json"),
        (out, rep, sym_rep),
        (out, rep, hard_rep),
        (new_out, rep, dangling_sym),
    ]
    for out_p, rep_p, save_p in colliding_cases:
        with pytest.raises(SystemExit, match="same file"):
            fd.run([
                "fit", str(data), "--url", "http://127.0.0.1:8000",
                "--out", str(out_p), "--report", str(rep_p), "--save-rows", str(save_p),
            ])

    assert out.read_text(encoding="utf-8") == "keep-out"
    assert rep.read_text(encoding="utf-8") == "keep-rep"
    assert not new_out.exists()


def test_fit_decisions_evaluate_refuses_save_rows_collision_with_report(tmp_path, monkeypatch):
    """evaluate refuses --save-rows colliding with --report via exact, relative, symlink, or hard-link paths."""
    data = _labelled_noul(tmp_path / "data.jsonl")
    rules_path = tmp_path / "RULES.json"
    rules_path.write_text("{}", encoding="utf-8")
    rep = tmp_path / "EVAL_REPORT.json"
    rep.write_text("keep-eval-rep", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    sym_rep = tmp_path / "sym_eval.jsonl"
    sym_rep.symlink_to(rep)
    hard_rep = tmp_path / "hard_eval.jsonl"
    os.link(rep, hard_rep)

    monkeypatch.setattr(dr, "load", lambda *a, **k: pytest.fail("must refuse collision before loading rules"))
    monkeypatch.setattr(fd, "collect", lambda *a, **k: pytest.fail("must refuse collision before collecting"))

    for save_p in (rep, sub / ".." / "EVAL_REPORT.json", sym_rep, hard_rep):
        with pytest.raises(SystemExit, match="same file"):
            fd.run([
                "evaluate", str(rules_path), str(data), "--url", "http://127.0.0.1:8000",
                "--report", str(rep), "--save-rows", str(save_p),
            ])

    assert rep.read_text(encoding="utf-8") == "keep-eval-rep"


# -- basal/calibrate.py: --save-rows vs --out collision --------------------------------------------------------------

def test_calibrate_options_refuses_save_rows_out_collision_unless_report_only(tmp_path, monkeypatch):
    """calibrate.options rejects --save-rows colliding with --out (direct, relative, symlink, hard link) unless --report-only."""
    out = tmp_path / "cal.json"
    out.write_text("keep-cal", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    sym = tmp_path / "sym_rows.jsonl"
    sym.symlink_to(out)
    hard = tmp_path / "hard_rows.jsonl"
    os.link(out, hard)
    new_out = tmp_path / "future_cal.json"
    dangling = tmp_path / "dangling_rows.jsonl"
    dangling.symlink_to(new_out)

    for out_p, save_p in (
        (out, out),
        (out, sub / ".." / "cal.json"),
        (out, sym),
        (out, hard),
        (new_out, dangling),
    ):
        with pytest.raises(SystemExit, match="same file"):
            calibrate.options(calibrate.parser().parse_args([
                "in.jsonl", "--out", str(out_p), "--save-rows", str(save_p),
            ]))

    # With --report-only, --out is not written so sharing the path with --save-rows is allowed
    calibrate.options(calibrate.parser().parse_args([
        "in.jsonl", "--report-only", "--out", str(out), "--save-rows", str(out),
    ]))
    calibrate.options(calibrate.parser().parse_args([
        "in.jsonl", "--report-only", "--out", str(out), "--save-rows", str(sym),
    ]))

    # End-to-end through calibrate.main fails before reading input or talking to a server
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("must refuse collision before HTTP"))
    with pytest.raises(SystemExit, match="same file"):
        calibrate.main([
            str(tmp_path / "missing.jsonl"), "--url", "http://127.0.0.1:8000", "--no-calibration",
            "--out", str(out), "--save-rows", str(sym),
        ])
    assert out.read_text(encoding="utf-8") == "keep-cal"
    assert not new_out.exists()
