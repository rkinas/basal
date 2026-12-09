"""Regression tests for calibration, decision-rules, feedback, finetune, run, and GGUF export edge cases."""
import argparse
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from basal import (
    calibrate,
    feedback,
    finetune,
    fit_decisions as fd,
    gguf_export,
    run as run_mod,
)


def _noul_labels(tmp_path, name="labels.jsonl", n=40):
    p = tmp_path / name
    p.write_text(
        "".join(
            json.dumps({
                "state": f"s{i}", "group": f"g{i}",
                "questions": {"q": {"type": "noul", "instructions": "Ok?", "gold": "yes" if i % 2 else "no"}},
            }) + "\n"
            for i in range(n)
        ),
        encoding="utf-8",
    )
    return p


# -- 1. basal/calibrate.py: fp8 (experimental) kind/engine, --mlx-forward conflicts, empty mode in _serve_hint ------

def test_calibrate_http_context_fp8_experimental_sets_graph_kind_and_fp8_engine(tmp_path, monkeypatch):
    """http_context resolves 'fp8 (experimental)' via _base_cli_mode so kind='graph', quant='fp8', engine='fp8'."""
    entry = {
        "name": "m",
        "mode": "fp8 (experimental)",
        "prompt_format": 2,
        "orders": 1,
        "layout": None,
        "temperature_per_prim": {"noul": 1.0},
    }

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", fake_get)

    a = calibrate.parser().parse_args([
        "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--mode", "fp8",
    ])
    c = calibrate.http_context(a)
    assert c.mode == "fp8 (experimental)"
    assert c.kind == "graph"
    assert c.quant == "fp8"
    assert calibrate.engine_name(c.kind, c.quant, c.preset, c.llama_graph, c.mlx_metal) == "fp8"

    # End-to-end calibration file writes engine="fp8", not "unknown"
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"

    async def ok_http(endpoint, bs, *rest):
        return [{"model": "m", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in bs]

    monkeypatch.setattr(calibrate, "over_http", ok_http)
    calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    cal = json.loads(out.read_text(encoding="utf-8"))
    assert cal["engine"] == "fp8"


@pytest.mark.parametrize("entry, cli_args", [
    ({"name": "m", "mode": "mlx.metal", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx.metal.q8", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx", "mlx_forward": "metal", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "eager", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "fast", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "fp8 (experimental)", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx", "mlx_forward": "mlx-lm", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx", "mlx_forward": "basal", "layout": None}, ["--mlx-forward", "metal"]),
    ({"name": "m", "mode": "eager", "layout": None}, ["--mlx-forward", "metal"]),
])
def test_calibrate_http_context_refuses_conflicting_mlx_forward(monkeypatch, entry, cli_args):
    """http_context refuses --mlx-forward basal on metal/non-mlx/mlx-lm servers and metal on non-metal servers."""
    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", fake_get)
    a = calibrate.parser().parse_args([
        "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", *cli_args,
    ])
    with pytest.raises(SystemExit, match="mlx-forward"):
        calibrate.http_context(a)


@pytest.mark.parametrize("entry, cli_args", [
    ({"name": "m", "mode": "mlx", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx-q8", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx", "mlx_forward": "basal", "layout": None}, ["--mlx-forward", "basal"]),
    ({"name": "m", "mode": "mlx.metal", "layout": None}, ["--mlx-forward", "metal"]),
    ({"name": "m", "mode": "eager", "layout": None}, []),
    ({"name": "m", "mode": "mlx.metal", "layout": None}, []),
])
def test_calibrate_http_context_accepts_compatible_mlx_forward(monkeypatch, entry, cli_args):
    """Compatible or default --mlx-forward flags succeed against matching remote servers."""
    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, json=lambda: {"router": None})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", fake_get)
    a = calibrate.parser().parse_args([
        "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", *cli_args,
    ])
    c = calibrate.http_context(a)
    assert c.mode == entry["mode"]


@pytest.mark.parametrize("empty_mode", [None, "", "   "])
def test_calibrate_serve_hint_omits_mode_flag_when_empty(empty_mode):
    """_serve_hint omits '--mode' when _base_cli_mode(c.mode) is empty instead of emitting '--mode  --calibration'."""
    a = argparse.Namespace(model="qwen", out="cal.json", orders=None, order_average=None, layout=None, adapter=None)
    c = argparse.Namespace(mode=empty_mode, mlx_metal=False, llama_graph=False, fmt=2, orders=1,
                           layout="canonical", explicit_layout=False)
    hint = calibrate._serve_hint(a, c)
    assert "--mode" not in hint.split()
    assert "  " not in hint
    assert hint == "basal-serve --model qwen --calibration cal.json"


# -- 2. basal/gguf_export.py: orders whitespace, 2le leading zeros, numpy scalar end-to-end -------------------------

def test_gguf_export_orders_whitespace_and_2le_leading_zero_validation():
    """systemone_temperatures strips whitespace before 'auto'/'2le', rejects leading zeros in 2le, and aligns errors."""
    base = {"prompt": 2, "temperature_per_prim": {"choice": 1.1, "noul": 1.2, "score": 1.3}}

    # Leading-zero 2le strings are rejected even when paired with valid fitted_on.orders=1
    for bad in ("2le02", " 2le02 ", "2le003", "2le0", "2le1", " 2le1 "):
        with pytest.raises(ValueError, match="invalid"):
            gguf_export.systemone_temperatures(dict(base, orders=bad))
        with pytest.raises(ValueError, match="invalid"):
            gguf_export.systemone_temperatures(dict(base, orders=bad, fitted_on={"orders": 1}))
        with pytest.raises(ValueError, match="invalid"):
            gguf_export.systemone_temperatures(dict(base, orders=1, fitted_on={"orders": bad}))

    # Whitespace-padded valid 'auto' and '2le2' are recognized as valid order specs (not 'invalid'):
    # when overridden by fitted_on.orders=1 they succeed; alone they fail with the multi-order message.
    for padded, label in ((" auto ", "auto"), (" 2le2 ", "2le2"), ("\t2le10\n", "2le10")):
        temps = gguf_export.systemone_temperatures(dict(base, orders=padded, fitted_on={"orders": 1}))
        assert temps["noul.2"] == pytest.approx(1.2)
        with pytest.raises(ValueError, match=f"fitted on {label} option orders"):
            gguf_export.systemone_temperatures(dict(base, orders=padded))


@pytest.mark.parametrize("scalar", [np.int64(1), np.int32(1), np.float32(1.0)])
def test_gguf_export_accepts_numpy_scalar_one_end_to_end(scalar):
    """np.int64(1), np.int32(1), and np.float32(1.0) in orders or fitted_on.orders work cleanly end-to-end."""
    base = {"prompt": 2, "temperature_per_prim": {"choice": 1.1, "noul": 1.2, "score": 1.3}}

    cal_top = dict(base, orders=scalar)
    temps_top = gguf_export.systemone_temperatures(cal_top)
    assert temps_top["choice.2"] == pytest.approx(1.1)
    assert temps_top["noul.2"] == pytest.approx(1.2)
    assert temps_top["score.2"] == pytest.approx(1.3)
    # Caller's dict is not mutated
    assert type(cal_top["orders"]) is type(scalar)

    cal_fit = dict(base, fitted_on={"orders": scalar})
    temps_fit = gguf_export.systemone_temperatures(cal_fit)
    assert temps_fit["noul.2"] == pytest.approx(1.2)
    assert type(cal_fit["fitted_on"]["orders"]) is type(scalar)


@pytest.mark.parametrize("scalar", [np.int64(2), np.int32(2), np.float32(2.0)])
def test_gguf_export_rejects_numpy_scalar_multi_order_cleanly(scalar):
    """Numpy integer/float scalars > 1 are parsed cleanly and rejected as multi-order calibrations."""
    base = {"prompt": 2, "temperature_per_prim": {"choice": 1.1, "noul": 1.2, "score": 1.3}}
    with pytest.raises(ValueError, match="fitted on 2 option orders"):
        gguf_export.systemone_temperatures(dict(base, orders=scalar))


# -- 3. basal/run.py: _incomplete_routing for legacy fallback=True and down blend pool ------------------------------

def test_run_incomplete_routing_refuses_legacy_fallback_and_down_blend_pool():
    """_incomplete_routing flags legacy fallback=True and blend pools with models=None, refusing resume."""
    base_rec = {"input": {"size": 10, "sha256": "abc"}, "options": {"preset": None, "lang": None, "early_exit": None}}

    legacy_fallback = {"models": [{"name": "primary"}], "router_models": {"fallback": True}}
    down_blend = {
        "models": [{"name": "primary"}],
        "blend": [
            {"weight": 0.6, "models": [{"name": "primary"}]},
            {"weight": 0.4, "models": None},
        ],
    }
    down_primary_blend = {
        "models": [{"name": "secondary"}],
        "blend": [
            {"weight": 0.0, "models": None},
            {"weight": 1.0, "models": [{"name": "secondary"}]},
        ],
    }

    for incomplete in (legacy_fallback, down_blend, down_primary_blend):
        assert run_mod._incomplete_routing(incomplete) is True
        rec = dict(base_rec, models=incomplete)
        want = dict(base_rec, models=incomplete)
        why = run_mod.resume_refused(rec, want, "out.part")
        assert why is not None and "--restart" in why, (incomplete, why)

    # Complete fallback target dict and healthy blend pools remain resumable
    complete_fallback = {"models": [{"name": "primary"}], "router_models": {"fallback": {"model": "llm-1", "below": 0.5}}}
    complete_blend = {
        "models": [{"name": "primary"}],
        "blend": [
            {"weight": 0.6, "models": [{"name": "primary"}]},
            {"weight": 0.4, "models": [{"name": "secondary"}]},
        ],
    }
    for complete in (complete_fallback, complete_blend):
        assert run_mod._incomplete_routing(complete) is False
        rec = dict(base_rec, models=complete)
        want = dict(base_rec, models=complete)
        assert run_mod.resume_refused(rec, want, "out.part") is None


# -- 4. Path collision helpers across calibrate, fit_decisions, feedback, finetune ----------------------------------

def test_path_helpers_do_not_false_positive_on_unicode_sharp_s(tmp_path, monkeypatch):
    """Unicode 'ß.json' vs 'ss.json' (and 'ß' vs 'ss/sub') are distinct and must not collide via .casefold()."""
    for mod in (calibrate, fd, feedback):
        monkeypatch.setattr(mod, "_dir_case_insensitive", lambda _p: True)
        assert mod.same_destination(tmp_path / "ß.json", tmp_path / "ss.json") is False
        assert mod.same_destination(tmp_path / "ß.json", tmp_path / "SS.json") is False
        assert mod.same_destination(tmp_path / "sub_ß" / "a.json", tmp_path / "sub_ss" / "a.json") is False
        assert mod.same_destination(tmp_path / "\u0130.json", tmp_path / "i\u0307.json") is False

    monkeypatch.setattr(finetune, "_dir_case_insensitive", lambda _p: True)
    assert finetune._paths_overlap(tmp_path / "ß", tmp_path / "ss") is False
    assert finetune._paths_overlap(tmp_path / "ß", tmp_path / "ss" / "sub") is False
    assert finetune._paths_overlap(tmp_path / "sub_ß", tmp_path / "sub_ss" / "nested") is False


def test_path_helpers_detect_missing_parent_subdirs_with_differing_case(tmp_path, monkeypatch):
    """Missing parent subdirectories with differing case collide on case-insensitive ancestors and not on sensitive."""
    for mod in (calibrate, fd, feedback):
        p1 = tmp_path / "nonexistent_sub" / "a.json"
        p2 = tmp_path / "NONEXISTENT_SUB" / "a.json"
        p3 = tmp_path / "nonexistent_sub" / "nested" / "Out.json"
        p4 = tmp_path / "NONEXISTENT_SUB" / "NESTED" / "out.json"
        p_other = tmp_path / "other_sub" / "a.json"

        monkeypatch.setattr(mod, "_dir_case_insensitive", lambda _p: True)
        assert mod.same_destination(p1, p2) is True
        assert mod.same_destination(p3, p4) is True
        assert mod.same_destination(p1, p_other) is False

        monkeypatch.setattr(mod, "_dir_case_insensitive", lambda _p: False)
        assert mod.same_destination(p1, p2) is False
        assert mod.same_destination(p3, p4) is False

    d1 = tmp_path / "newdir"
    d2 = tmp_path / "NEWDIR" / "sub"
    d3 = tmp_path / "NEWDIR"
    d_other = tmp_path / "otherdir" / "sub"

    monkeypatch.setattr(finetune, "_dir_case_insensitive", lambda _p: True)
    assert finetune._paths_overlap(d1, d2) is True
    assert finetune._paths_overlap(d2, d1) is True
    assert finetune._paths_overlap(d1, d3) is True
    assert finetune._paths_overlap(d1, d_other) is False

    monkeypatch.setattr(finetune, "_dir_case_insensitive", lambda _p: False)
    assert finetune._paths_overlap(d1, d2) is False
    assert finetune._paths_overlap(d1, d3) is False


def test_dir_case_insensitive_readonly_fallback_zero_writes(tmp_path, monkeypatch):
    """When os.open fails with EROFS/EACCES, _dir_case_insensitive probes existing entries or parent without writing."""
    nonempty = tmp_path / "ReadOnlyWithEntry"
    nonempty.mkdir()
    (nonempty / "SampleFile.txt").write_text("x", encoding="utf-8")
    empty = tmp_path / "ReadOnlyEmptyDir"
    empty.mkdir()

    # Determine real FS case-insensitivity before blocking writes
    real_ci = calibrate._dir_case_insensitive(tmp_path)

    def deny_open(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(os, "open", deny_open)

    for mod in (calibrate, fd, feedback, finetune):
        assert mod._dir_case_insensitive(nonempty) is real_ci
        assert mod._dir_case_insensitive(empty) is real_ci

    # Verify zero files were created in either directory
    assert [p.name for p in nonempty.iterdir()] == ["SampleFile.txt"]
    assert list(empty.iterdir()) == []

    # Simulated case-insensitive read-only check works even on case-sensitive Linux hosts
    real_samefile = os.path.samefile

    def fake_ci_samefile(a, b):
        pa, pb = Path(a), Path(b)
        if str(pa).lower() == str(pb).lower():
            return True
        return real_samefile(a, b)

    monkeypatch.setattr(os.path, "samefile", fake_ci_samefile)
    for mod in (calibrate, fd, feedback, finetune):
        assert mod._dir_case_insensitive(nonempty) is True
        assert mod._dir_case_insensitive(empty) is True


def test_readonly_system_dir_on_macos():
    """On macOS APFS, read-only /System is detected as case-insensitive for missing-subdir paths without writes."""
    sys_dir = Path("/System")
    if not sys_dir.is_dir():
        pytest.skip("/System not present")
    if not os.path.samefile(sys_dir, Path("/system")):
        pytest.skip("/System is not case-insensitive")

    for mod in (calibrate, fd, feedback):
        assert mod._dir_case_insensitive(sys_dir) is True
        assert mod.same_destination(
            sys_dir / "nonexistent_sub" / "a.json",
            sys_dir / "NONEXISTENT_SUB" / "a.json",
        ) is True
        assert mod.same_destination(
            sys_dir / "ß.json",
            sys_dir / "ss.json",
        ) is False

    assert finetune._dir_case_insensitive(sys_dir) is True
    assert finetune._paths_overlap(sys_dir / "newdir", sys_dir / "NEWDIR" / "sub") is True
    assert finetune._paths_overlap(sys_dir / "ß", sys_dir / "ss" / "sub") is False


def test_dir_case_insensitive_readonly_walks_same_device_ancestors_and_stops_at_mount(tmp_path, monkeypatch):
    """Read-only probe walks up numeric-only ancestors on the same st_dev and stops at mount boundaries."""
    num_dir = tmp_path / "AlphaParent" / "38"
    num_dir.mkdir(parents=True)
    (num_dir / "8514").write_text("x", encoding="utf-8")

    real_ci = calibrate._dir_case_insensitive(tmp_path)

    def deny_open(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(os, "open", deny_open)

    # Same device: walks past numeric '38' (containing only numeric '8514') to 'AlphaParent'
    for mod in (calibrate, fd, feedback, finetune):
        assert mod._dir_case_insensitive(num_dir) is real_ci

    # Simulated case-insensitive mount on same st_dev returns True even on case-sensitive Linux
    real_samefile = os.path.samefile

    def fake_ci_samefile(a, b):
        if str(Path(a)).lower() == str(Path(b)).lower():
            return True
        return real_samefile(a, b)

    monkeypatch.setattr(os.path, "samefile", fake_ci_samefile)
    for mod in (calibrate, fd, feedback, finetune):
        assert mod._dir_case_insensitive(num_dir) is True

    # Mount boundary: num_dir has a different st_dev from AlphaParent -> must NOT cross into AlphaParent!
    real_stat = os.stat
    num_dir_real = os.path.realpath(num_dir)

    def mount_boundary_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        try:
            if os.path.realpath(path) == num_dir_real:
                return SimpleNamespace(st_dev=st.st_dev + 9999)
        except OSError:
            pass
        return st

    monkeypatch.setattr(os, "stat", mount_boundary_stat)
    for mod in (calibrate, fd, feedback, finetune):
        assert mod._dir_case_insensitive(num_dir) is False


def test_readonly_numeric_terminfo_dir_on_macos():
    """On macOS APFS, /usr/share/terminfo/38 (numeric name + numeric entries) still detects case-insensitivity."""
    term_dir = Path("/usr/share/terminfo/38")
    if not term_dir.is_dir():
        pytest.skip("/usr/share/terminfo/38 not present")
    if not os.path.samefile(Path("/usr/share/terminfo"), Path("/usr/share/TERMINFO")):
        pytest.skip("/usr/share/terminfo is not case-insensitive")

    for mod in (calibrate, fd, feedback):
        assert mod._dir_case_insensitive(term_dir) is True
        assert mod.same_destination(term_dir / "foo.json", term_dir / "FOO.json") is True
    assert finetune._dir_case_insensitive(term_dir) is True
    assert finetune._paths_overlap(term_dir / "foo", term_dir / "FOO") is True
