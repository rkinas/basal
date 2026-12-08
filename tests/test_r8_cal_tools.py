"""Regression tests for Round-8 calibration, decision-rules, finetune, feedback, attach, run, GGUF export, loadtest, and selfcheck fixes."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from basal import (
    attach as attach_mod,
    calibrate,
    decision_rules as dr,
    feedback,
    finetune,
    fit_decisions as fd,
    gguf_export,
    loadtest,
    run as run_mod,
    selfcheck,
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


def _fd_labels(tmp_path, name="fd_labels.jsonl", n=6):
    p = tmp_path / name
    p.write_text(
        "".join(
            json.dumps({
                "id": f"r{i}", "state": f"S{i}", "group": f"g{i}",
                "questions": {"q": {"type": "noul", "instructions": "Ok?", "answer_space": "sp",
                                    "gold": "yes" if i % 2 else "no"}},
            }) + "\n"
            for i in range(n)
        ),
        encoding="utf-8",
    )
    return p


def _fd_entry(**extra):
    base = {
        "name": "primary-model", "mode": "eager", "engine_version": "3.0.5", "deterministic": True,
        "temperature_per_prim": {"noul": 1.0}, "early_exit_default": "off",
    }
    base.update(extra)
    return base


def _fd_row(**overrides):
    r = {
        "part": "train", "line": 1, "id": "r1", "question": "q", "answer_space": "sp",
        "type": "noul", "schema_hash": "a" * 64, "keys": ["true", "false"], "gold": 0,
        "group": "g1", "explicit_group": True,
        "request": {"early_exit": "off", "media": False, "reading": None},
        "p": [0.8, 0.2],
    }
    r.update(overrides)
    return r


# -- 1. basal/finetune.py: case-insensitive checkpoint / --out overlap -----------------------------------------------

def test_finetune_paths_overlap_detects_case_insensitive_same_and_descendant(tmp_path, monkeypatch):
    """_paths_overlap detects same dir, non-existent descendants, and ancestors through case-insensitive aliases."""
    sub = tmp_path / "ParentDir"
    base = sub / "BaseModel"
    base.mkdir(parents=True)
    (base / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"weights")
    sibling = sub / "OtherModel"
    sibling.mkdir()

    # Simulated case-insensitive samefile so the check works identically on case-sensitive Linux filesystems too.
    real_samefile = os.path.samefile

    def ci_samefile(a, b):
        pa, pb = Path(a), Path(b)
        if str(pa).casefold() == str(pb).casefold():
            return True
        return real_samefile(a, b)

    real_exists = Path.exists

    def ci_exists(self):
        if real_exists(self):
            return True
        for candidate in (sub, base, sibling):
            if str(self).casefold() == str(candidate).casefold():
                return True
        return False

    monkeypatch.setattr(os.path, "samefile", ci_samefile)
    monkeypatch.setattr(Path, "exists", ci_exists)

    same_case_alias = sub / "basemodel"
    nested_case_alias = sub / "basemodel" / "sub" / "nested"
    parent_case_alias = tmp_path / "parentdir"

    assert finetune._paths_overlap(base, same_case_alias) is True
    assert finetune._paths_overlap(base, nested_case_alias) is True
    assert finetune._paths_overlap(base, parent_case_alias) is True
    assert finetune._paths_overlap(base, sibling) is False
    assert finetune._paths_overlap(base, sibling / "child") is False

    # End-to-end preflight refusal before creating directories, heldout.jsonl, or running clean_stale.
    labels = _noul_labels(tmp_path, n=10)
    for target in (same_case_alias, nested_case_alias, parent_case_alias):
        with pytest.raises(SystemExit, match="overlap"):
            finetune.main([str(labels), "--model", str(base), "--out", str(target), "--force"])

    assert (base / "model.safetensors").read_bytes() == b"weights"
    assert not (base / "heldout.jsonl").exists()
    assert not (base / "sub").exists()


def test_finetune_paths_overlap_real_filesystem_if_case_insensitive(tmp_path):
    """On a real case-insensitive filesystem (e.g. macOS APFS), BaseModel vs basemodel and basemodel/sub are refused."""
    base = tmp_path / "BaseModel"
    base.mkdir()
    alias = tmp_path / "basemodel"
    if not (alias.exists() and os.path.samefile(base, alias)):
        pytest.skip("filesystem is case-sensitive")
    (base / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"real-weights")
    labels = _noul_labels(tmp_path, n=10)

    assert finetune._paths_overlap(base, alias) is True
    assert finetune._paths_overlap(base, alias / "sub") is True

    for target in (alias, alias / "sub"):
        with pytest.raises(SystemExit, match="overlap"):
            finetune.main([str(labels), "--model", str(base), "--out", str(target), "--force"])

    assert (base / "model.safetensors").read_bytes() == b"real-weights"
    assert not (base / "sub").exists()


# -- 2a. basal/calibrate.py & basal/fit_decisions.py: refuse routed / escalated / fallback / script-routed -----------

@pytest.mark.parametrize("router_caps, pattern", [
    ({"blend_models": 2}, "blend"),
    ({"cascade_levels": 2}, "cascade|escalat"),
    ({"fallback": True}, "fallback"),
    ({"routes": ["cyrillic"]}, "route"),
])
def test_calibrate_refuses_routing_features_via_capabilities(tmp_path, monkeypatch, router_caps, pattern):
    """basal-calibrate --url refuses routers advertising blend, cascade, fallback, or script routes."""
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"
    entry = {"name": "primary", "mode": "eager", "prompt_format": 1, "temperature_per_prim": {"noul": 1.0}}

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, json=lambda: {"router": router_caps})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", lambda *a, **k: pytest.fail("must refuse before collecting"))
    with pytest.raises(SystemExit, match=pattern):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("router_caps, pattern", [
    ({"blend_models": 2}, "blend"),
    ({"cascade_levels": 2}, "cascade|escalat"),
    ({"fallback": True}, "fallback"),
    ({"routes": ["cyrillic"]}, "route"),
])
def test_fit_decisions_refuses_routing_features_via_capabilities(monkeypatch, router_caps, pattern):
    """fit_decisions.collect refuses routers advertising blend, cascade, fallback, or script routes."""
    entry = _fd_entry()
    bodies = [{"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}]
    decisions = [dict(_fd_row(), req=0)]

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                                   json=lambda: {"router": router_caps})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(fd, "post_all", lambda *a, **k: pytest.fail("must refuse before POST"))
    with pytest.raises(fd.FitError, match=pattern):
        fd.collect("http://127.0.0.1:8000", {"train": (bodies, decisions)}, 1, None)


def test_plain_router_without_routing_features_remains_allowed(tmp_path, monkeypatch):
    """A plain load-balancing router (no blend, cascade, fallback, or routes) stays allowed in both fitters."""
    plain_caps = {"router": {"replicas": 2, "ready": 2, "blend_models": None, "cascade_levels": None,
                             "fallback": False, "routes": []}}
    entry = _fd_entry()
    bodies = [{"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}]
    decisions = [dict(_fd_row(), req=0)]

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: plain_caps)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"models": [entry]})

    async def ok_post(endpoint, bs, conc, key):
        return [{"model": "primary-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in bs]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(fd, "post_all", ok_post)
    _, rows = fd.collect("http://127.0.0.1:8000", {"train": (bodies, decisions)}, 1, None)
    assert len(rows) == 1

    # calibrate.py too
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"
    cal_entry = {"name": "primary-model", "mode": "eager", "prompt_format": 1, "temperature_per_prim": {"noul": 1.0}}

    def fake_cal_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, json=lambda: plain_caps)
        return SimpleNamespace(status_code=200, json=lambda: {"models": [cal_entry]})

    async def ok_cal_http(endpoint, bs, *rest):
        return [{"model": "primary-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in bs]

    monkeypatch.setattr(httpx, "get", fake_cal_get)
    monkeypatch.setattr(calibrate, "over_http", ok_cal_http)
    calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert out.exists()


@pytest.mark.parametrize("bad_resp", [
    {"model": "primary-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2},
                                                 "answered_by": "escalated"}}},
    {"model": "primary-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2},
                                                 "answered_by": "fallback", "calibrated": False}}},
    {"model": "primary-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2},
                                                 "answered_by": "secondary"}}},
    {"model": "primary-model", "fallback": {"below": 0.5, "asked": ["q"], "answered": ["q"]},
     "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}, "calibrated": False,
                       "basal": {"choice": "true"}}}},
    {"model": "other-replica-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}},
    {"model": "primary-model", "answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2},
                                                 "model": "escalated-big-model"}}},
])
def test_calibrate_and_fit_decisions_refuse_routed_or_mismatched_responses(tmp_path, monkeypatch, bad_resp):
    """Both fitters refuse escalated, fallback, replaced, or mismatched-model answers even without /v1/capabilities."""
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"
    cal_entry = {"name": "primary-model", "mode": "eager", "prompt_format": 1, "temperature_per_prim": {"noul": 1.0}}

    def get_no_caps_cal(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, json=lambda: {})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [cal_entry]})

    async def bad_cal_http(endpoint, bs, *rest):
        return [bad_resp for _ in bs]

    monkeypatch.setattr(httpx, "get", get_no_caps_cal)
    monkeypatch.setattr(calibrate, "over_http", bad_cal_http)
    with pytest.raises(SystemExit):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert not out.exists()

    # fit_decisions too
    fd_entry = _fd_entry()
    bodies = [{"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}]
    decisions = [dict(_fd_row(), req=0)]

    def get_no_caps_fd(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, raise_for_status=lambda: None, json=lambda: {})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"models": [fd_entry]})

    async def bad_fd_post(endpoint, bs, conc, key):
        return [bad_resp for _ in bs]

    monkeypatch.setattr(httpx, "get", get_no_caps_fd)
    monkeypatch.setattr(fd, "post_all", bad_fd_post)
    with pytest.raises(fd.FitError):
        fd.collect("http://127.0.0.1:8000", {"train": (bodies, decisions)}, 1, None)


# -- 2b. basal/calibrate.py: remote --url authoritative layout & mode ------------------------------------------------

def test_calibrate_url_decodes_null_layout_as_canonical_not_local_model_layout(tmp_path, monkeypatch):
    """When /v1/models explicitly includes 'layout': None, --url treats it as canonical even if local basal.json says qfirst."""
    md = tmp_path / "local-model"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "qfirst"}), encoding="utf-8")
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"

    entry = {"name": "local-model", "mode": "vllm", "prompt_format": 2, "orders": 1, "layout": None,
             "temperature_per_prim": {"noul": 1.0}}

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, json=lambda: {})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    async def ok_http(endpoint, bs, *rest):
        return [{"answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in bs]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", ok_http)

    calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--model", str(md), "--no-calibration",
                    "--out", str(out)])
    cal = json.loads(out.read_text(encoding="utf-8"))
    assert cal["engine"] == "vllm"
    assert cal["fitted_on"].get("layout") in (None, "canonical")
    assert "layout" not in cal["fitted_on"]


def test_calibrate_url_refuses_conflicting_cli_mode_or_layout(tmp_path, monkeypatch):
    """Explicit --mode or --layout alongside --url that conflicts with /v1/models is refused with SystemExit."""
    entry_canon = {"name": "m", "mode": "vllm", "prompt_format": 2, "orders": 1, "layout": None,
                   "temperature_per_prim": {"noul": 1.0}}
    entry_qfirst = dict(entry_canon, layout="qfirst")

    def make_get(entry):
        def _get(url, **kw):
            if url.endswith("/v1/capabilities"):
                return SimpleNamespace(status_code=404, json=lambda: {})
            return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})
        return _get

    monkeypatch.setattr(httpx, "get", make_get(entry_canon))
    with pytest.raises(SystemExit, match="mode"):
        calibrate.http_context(calibrate.parser().parse_args([
            "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--mode", "eager",
        ]))

    with pytest.raises(SystemExit, match="layout"):
        calibrate.http_context(calibrate.parser().parse_args([
            "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--layout", "qfirst",
        ]))

    # Matching CLI flags are accepted
    a_ok = calibrate.parser().parse_args([
        "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--mode", "vllm", "--layout", "canonical",
    ])
    c_ok = calibrate.http_context(a_ok)
    assert c_ok.mode == "vllm" and a_ok.layout == "canonical"

    # Server omitting "layout" falls back to local model's basal.json layout
    md = tmp_path / "qfirst-local"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "qfirst"}), encoding="utf-8")
    entry_old = {k: v for k, v in entry_canon.items() if k != "layout"}
    monkeypatch.setattr(httpx, "get", make_get(entry_old))
    a_old = calibrate.parser().parse_args([
        "in.jsonl", "--url", "http://127.0.0.1:8000", "--model", str(md), "--no-calibration",
    ])
    c_old = calibrate.http_context(a_old)
    assert c_old.layout == "qfirst" and a_old.layout == "qfirst"

    # Server reporting qfirst refuses --layout canonical
    monkeypatch.setattr(httpx, "get", make_get(entry_qfirst))
    with pytest.raises(SystemExit, match="layout"):
        calibrate.http_context(calibrate.parser().parse_args([
            "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--layout", "canonical",
        ]))


# -- 2c. APFS absent-file case collision & input/output collision in calibrate.py and fit_decisions.py ----------------

def test_same_destination_absent_case_collision_probe_and_cleanup(tmp_path, monkeypatch):
    """same_destination probes parent case-insensitivity for absent differing-case files and leaves no temp probe."""
    a = tmp_path / "Artifact.json"
    b = tmp_path / "artifact.json"
    assert not a.exists() and not b.exists()

    # Check against real FS behavior
    is_ci = False
    probe_lo = tmp_path / ".check_ci_a"
    probe_hi = tmp_path / ".check_ci_A"
    probe_lo.write_text("", encoding="utf-8")
    try:
        is_ci = probe_hi.exists() and os.path.samefile(probe_lo, probe_hi)
    finally:
        probe_lo.unlink()

    for mod in (calibrate, fd, feedback):
        assert mod.same_destination(a, b) is is_ci
        # No stray probe files left behind
        assert list(tmp_path.iterdir()) == []

    # Force probe True / False via _dir_case_insensitive to test both case-insensitive and case-sensitive paths
    for mod in (calibrate, fd, feedback):
        monkeypatch.setattr(mod, "_dir_case_insensitive", lambda _p: True)
        assert mod.same_destination(a, b) is True
        monkeypatch.setattr(mod, "_dir_case_insensitive", lambda _p: False)
        assert mod.same_destination(a, b) is False


def test_calibrate_and_fit_decisions_refuse_input_output_and_absent_case_collisions(tmp_path, monkeypatch):
    """Both fitters refuse input/output collisions and absent-file case collisions before reading or collecting."""
    cal_in = _noul_labels(tmp_path, "cal_in.jsonl", n=10)
    orig_cal_in = cal_in.read_text(encoding="utf-8")

    # Input colliding with --out or --save-rows
    with pytest.raises(SystemExit, match="same file"):
        calibrate.options(calibrate.parser().parse_args([str(cal_in), "--out", str(cal_in)]))
    with pytest.raises(SystemExit, match="same file"):
        calibrate.options(calibrate.parser().parse_args([
            str(cal_in), "--out", str(tmp_path / "other.json"), "--save-rows", str(cal_in),
        ]))
    assert cal_in.read_text(encoding="utf-8") == orig_cal_in

    # Absent-file case collision between --out and --save-rows
    monkeypatch.setattr(calibrate, "_dir_case_insensitive", lambda _p: True)
    with pytest.raises(SystemExit, match="same file"):
        calibrate.options(calibrate.parser().parse_args([
            str(cal_in), "--out", str(tmp_path / "Artifact.json"), "--save-rows", str(tmp_path / "artifact.json"),
        ]))

    # fit_decisions: data / --test / --from-rows / rules colliding with --out / --report / --save-rows
    train_in = _fd_labels(tmp_path, "train.jsonl")
    test_in = _fd_labels(tmp_path, "test.jsonl")
    rules_in = tmp_path / "rules_in.json"
    rules_in.write_text("{}", encoding="utf-8")
    rows_in = tmp_path / "rows_in.jsonl"
    rows_in.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(fd, "collect", lambda *a, **k: pytest.fail("must refuse collision before collecting"))
    monkeypatch.setattr(dr, "load", lambda *a, **k: pytest.fail("must refuse collision before loading rules"))
    monkeypatch.setattr(fd, "_dir_case_insensitive", lambda _p: True)

    for argv in (
        ["fit", str(train_in), "--url", "http://127.0.0.1:8000", "--out", str(train_in),
         "--report", str(tmp_path / "r.json")],
        ["fit", str(train_in), "--test", str(test_in), "--url", "http://127.0.0.1:8000",
         "--out", str(tmp_path / "o.json"), "--report", str(test_in)],
        ["fit", str(train_in), "--test", str(test_in), "--url", "http://127.0.0.1:8000",
         "--out", str(tmp_path / "o.json"), "--report", str(tmp_path / "r.json"), "--save-rows", str(train_in)],
        ["fit", "--from-rows", str(rows_in), "--out", str(rows_in), "--report", str(tmp_path / "r.json")],
        ["fit", str(train_in), "--url", "http://127.0.0.1:8000",
         "--out", str(tmp_path / "Artifact.json"), "--report", str(tmp_path / "artifact.json")],
        ["evaluate", str(rules_in), str(test_in), "--url", "http://127.0.0.1:8000", "--report", str(test_in)],
        ["evaluate", str(rules_in), str(test_in), "--url", "http://127.0.0.1:8000", "--report", str(rules_in)],
        ["evaluate", str(rules_in), str(test_in), "--url", "http://127.0.0.1:8000", "--save-rows", str(test_in)],
    ):
        with pytest.raises(SystemExit, match="same file"):
            fd.run(argv)


# -- 2d. basal/calibrate.py: task_units classify with True / False / None golds --------------------------------------

def test_calibrate_task_units_classify_typed_bool_and_none_golds(tmp_path):
    """task_units for classify canonicalizes True/False/None golds via json_key to match _labels."""
    q_bool = {"type": "classify", "labels": [True, False]}
    assert calibrate.task_units("cls", q_bool, True, "State") == [(None, "true")]
    assert calibrate.task_units("cls", q_bool, False, "State") == [(None, "false")]

    q_null = {"type": "classify", "labels": [None, "other"]}
    assert calibrate.task_units("cls", q_null, None, "State") == [(None, "null")]

    p = tmp_path / "typed_cls.jsonl"
    p.write_text(
        "\n".join(json.dumps(x) for x in [
            {"state": "S1", "questions": {"c": {"type": "classify", "labels": [True, False], "gold": True}}},
            {"state": "S2", "questions": {"c": {"type": "classify", "labels": [None, "other"], "gold": None}}},
        ]) + "\n",
        encoding="utf-8",
    )
    _, _, _, units = calibrate.read(p)
    assert [u["gold"] for u in units] == ["true", "null"]
    trows, failed = calibrate.task_rows(units, [
        {"answers": {"c": {"label": "true", "confidence": 0.9}}},
        {"answers": {"c": {"label": "null", "confidence": 0.8}}},
    ])
    assert not failed and [r["ok"] for r in trows] == [True, True]


# -- 2e. basal/calibrate.py: printed basal-serve next-step hint ------------------------------------------------------

def test_calibrate_finish_serve_hint_includes_used_options(tmp_path, capsys):
    """finish() prints --mlx-forward metal, --llama-graph on, --orders N, --layout L when used."""
    def run_finish(args_kw, ctx_kw):
        out = tmp_path / "cal.json"
        a_defaults = dict(
            input="labels.jsonl", out=str(out), save_rows=None, report_only=False, strict=False,
            min_family=30, calibration=None, model="my-model", adapter=None, layout="canonical",
            orders=None, order_average=None,
        )
        c_defaults = dict(
            baseline={}, base_file=None, base_why=None, fmt=2, kind="eager", quant=None, preset=None,
            llama_graph=False, mlx_metal=False, model="my-model", engine="eager", revision=None, files=None,
            content=None, weights=None, adapter=None, orders=1, mode="eager", layout="canonical",
        )
        a = argparse.Namespace(**{**a_defaults, **args_kw})
        c = argparse.Namespace(**{**c_defaults, **ctx_kw})
        fitted = dict(rows=[], cal={"prompt": 2, "temperature_per_prim": {}, "thresholds": {}}, report=None, requests=0)
        calibrate.finish(a, c, fitted, [0.05], [], 0, [], 0, [])
        return capsys.readouterr().out

    out1 = run_finish({"orders": 2, "layout": "qfirst"},
                      {"mode": "mlx", "mlx_metal": True, "orders": 2, "layout": "qfirst"})
    assert "--mode mlx" in out1
    assert "--mlx-forward metal" in out1
    assert "--orders 2" in out1
    assert "--layout qfirst" in out1

    out2 = run_finish({}, {"mode": "llamagraph", "llama_graph": True, "orders": 2, "layout": "state_twice"})
    assert "--mode fast" in out2
    assert "--llama-graph on" in out2
    assert "--orders 2" in out2
    assert "--layout state_twice" in out2

    # Default run keeps clean hint without extra flags
    out3 = run_finish({}, {})
    assert "basal-serve --model my-model --mode eager --calibration" in out3
    assert "--mlx-forward" not in out3 and "--llama-graph" not in out3
    assert "--orders" not in out3 and "--layout" not in out3


# -- 2f. basal/fit_decisions.py: help text mentions group sign-flip p-value -----------------------------------------

def test_fit_decisions_help_mentions_sign_flip_p_value():
    """Module help text documents the group sign-flip p-value term alongside the bootstrap p-value."""
    doc = fd.__doc__.lower()
    assert "sign-flip" in doc or "sign flip" in doc
    assert "bootstrap" in doc


# -- 3. basal/feedback.py: destination collisions & clean write error handling ---------------------------------------

def test_feedback_refuses_path_collisions_and_handles_write_errors_cleanly(tmp_path, monkeypatch):
    """feedback.main refuses colliding input/output/report paths (incl. absent case alias) and catches write errors."""
    log_p = tmp_path / "decisions.jsonl"
    labels_p = tmp_path / "labels.jsonl"
    serving = {"model": "m", "mode": "eager", "layout": "canonical", "orders": 2, "calibration_sha256": "abc"}
    log_rec = {
        "ts": 1.0, "model": "m", "request_sha256": "a", "reviewed": None, "answers": {}, "request_id": "r1",
        "serving": serving, "review_sample": {"p": 0.5, "in": True},
        "request": {"state": "S", "questions": {"late": {"type": "noul", "instructions": "Late?"}}},
    }
    log_p.write_text(json.dumps(log_rec) + "\n", encoding="utf-8")
    labels_p.write_text(json.dumps({"id": "r1", "gold": {"late": "yes"}}) + "\n", encoding="utf-8")
    log_before, labels_before = log_p.read_text(encoding="utf-8"), labels_p.read_text(encoding="utf-8")

    # Exact, symlink, and absent-case collisions must be refused BEFORE join()
    sym_log = tmp_path / "sym_log.jsonl"
    sym_log.symlink_to(log_p)
    monkeypatch.setattr(feedback, "_dir_case_insensitive", lambda _p: True)

    for argv in (
        [str(log_p), str(labels_p), "-o", str(log_p)],
        [str(log_p), str(labels_p), "-o", str(labels_p)],
        [str(log_p), str(labels_p), "-o", str(sym_log)],
        [str(log_p), str(labels_p), "-o", str(tmp_path / "ok.jsonl"), "--report", str(log_p)],
        [str(log_p), str(labels_p), "-o", str(tmp_path / "ok.jsonl"), "--report", str(labels_p)],
        [str(log_p), str(labels_p), "-o", str(tmp_path / "Same.jsonl"), "--report", str(tmp_path / "same.jsonl")],
    ):
        with pytest.raises(SystemExit, match="basal-feedback:.*same file"):
            feedback.main(argv)

    assert log_p.read_text(encoding="utf-8") == log_before
    assert labels_p.read_text(encoding="utf-8") == labels_before

    # Write failure (missing parent dir for --out or --report) -> clean SystemExit, no raw OSError traceback
    with pytest.raises(SystemExit, match="basal-feedback:"):
        feedback.main([str(log_p), str(labels_p), "-o", str(tmp_path / "no_such_dir" / "out.jsonl")])
    with pytest.raises(SystemExit, match="basal-feedback:"):
        feedback.main([str(log_p), str(labels_p), "-o", str(tmp_path / "ok_out.jsonl"),
                       "--report", str(tmp_path / "no_such_dir" / "rep.json")])


# -- 4. basal/attach.py: read --chat-template before forget_previous deletes it -------------------------------------

def test_attach_reads_chat_template_before_forget_previous(tmp_path, monkeypatch):
    """--force with --chat-template pointing to out/chat_template.jinja reads it before forget_previous() deletes it."""
    from tests.test_attach import OTHER, qwen, tokenizer

    monkeypatch.setenv("BASAL_DEVICE", "cpu")
    base_a = qwen(tmp_path / "a", tokenizer(template=None))
    base_b = qwen(tmp_path / "b", tokenizer(template=None))
    out = tmp_path / "out"
    tpl = tmp_path / "custom.jinja"
    tpl.write_text(OTHER, encoding="utf-8")

    attach_mod.attach(base_a, out, chat_template=str(tpl))
    in_out_tpl = out / "chat_template.jinja"
    assert in_out_tpl.read_text(encoding="utf-8") == OTHER

    # Re-attaching with --force and --chat-template pointing at out/chat_template.jinja must succeed!
    meta = attach_mod.attach(base_b, out, force=True, chat_template=str(in_out_tpl))
    assert meta["attached"]["chat_template"] == "chat_template.jinja (--chat-template)"
    assert (out / "chat_template.jinja").read_text(encoding="utf-8") == OTHER

    # Missing --chat-template fails cleanly before forget_previous() deletes out/chat_template.jinja
    with pytest.raises(SystemExit, match="--chat-template"):
        attach_mod.attach(base_a, out, force=True, chat_template=str(tmp_path / "missing.jinja"))
    assert (out / "chat_template.jinja").read_text(encoding="utf-8") == OTHER


# -- 5. basal/run.py: R06 cascade/fallback/routes resume, R14 inf/nan, CAL-T1 gold validation, same_file loop -------

def test_run_resume_identity_covers_cascade_fallback_and_routes(tmp_path):
    """served_models + served_identity capture router_models from /v1/capabilities and refuse routing changes on resume."""
    plain_models = {"models": [{"name": "primary", "mode": "fast", "serving_numerics": {"gpu": "A"}}]}
    cascade_a = {
        "cascade": [{"below": 0.8, "models": [{"name": "big-v1", "serving_numerics": {"gpu": "A"}}]}],
    }
    cascade_a_diff_num = {
        "cascade": [{"below": 0.8, "models": [{"name": "big-v1", "serving_numerics": {"gpu": "Z"}}]}],
    }
    cascade_b_model = {
        "cascade": [{"below": 0.8, "models": [{"name": "big-v2", "serving_numerics": {"gpu": "A"}}]}],
    }
    cascade_b_below = {
        "cascade": [{"below": 0.9, "models": [{"name": "big-v1", "serving_numerics": {"gpu": "A"}}]}],
    }
    fallback_a = {"fallback": {"model": "llm-1", "below": 0.5}}
    fallback_b = {"fallback": {"model": "llm-2", "below": 0.5}}
    routes_a = {"routes": {"cyrillic": [{"name": "cyr-1", "serving_numerics": {"gpu": "A"}}]}}
    routes_b = {"routes": {"cyrillic": [{"name": "cyr-2", "serving_numerics": {"gpu": "A"}}]}}

    async def fetch(caps_body):
        def handler(req):
            if req.url.path == "/v1/models":
                return httpx.Response(200, json=plain_models)
            if req.url.path == "/v1/capabilities":
                return httpx.Response(200, json=caps_body)
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await run_mod.served_models(c, "http://basal/v1/systemone")

    # Plain server: exact /v1/models returned unchanged (no router_models attached)
    got_plain = asyncio.run(fetch({"router": {"replicas": 1, "cascade_levels": None, "fallback": False, "routes": []}}))
    assert got_plain == plain_models
    assert run_mod.served_identity(got_plain) == [{"name": "primary", "mode": "fast"}]

    # Cascade router: volatile serving_numerics stripped, model/threshold/plain-vs-cascade mismatches caught
    got_ca = asyncio.run(fetch({"router": {"cascade_levels": 2}, "router_models": cascade_a}))
    got_ca2 = asyncio.run(fetch({"router": {"cascade_levels": 2}, "router_models": cascade_a_diff_num}))
    got_cb_m = asyncio.run(fetch({"router": {"cascade_levels": 2}, "router_models": cascade_b_model}))
    got_cb_b = asyncio.run(fetch({"router": {"cascade_levels": 2}, "router_models": cascade_b_below}))
    assert run_mod.served_identity(got_ca) == run_mod.served_identity(got_ca2)
    assert run_mod.served_identity(got_ca) != run_mod.served_identity(got_cb_m)
    assert run_mod.served_identity(got_ca) != run_mod.served_identity(got_cb_b)
    assert run_mod.served_identity(got_ca) != run_mod.served_identity(got_plain)

    # Fallback & routes
    got_fa = asyncio.run(fetch({"router": {"fallback": True}, "router_models": fallback_a}))
    got_fb = asyncio.run(fetch({"router": {"fallback": True}, "router_models": fallback_b}))
    assert run_mod.served_identity(got_fa) != run_mod.served_identity(got_fb)
    assert run_mod.served_identity(got_fa) != run_mod.served_identity(got_plain)

    got_ra = asyncio.run(fetch({"router": {"routes": ["cyrillic"]}, "router_models": routes_a}))
    got_rb = asyncio.run(fetch({"router": {"routes": ["cyrillic"]}, "router_models": routes_b}))
    assert run_mod.served_identity(got_ra) != run_mod.served_identity(got_rb)
    assert run_mod.served_identity(got_ra) != run_mod.served_identity(got_plain)

    # Older router without router_models but advertising active cascade_levels in router
    got_old_cascade = asyncio.run(fetch({"router": {"cascade_levels": 2, "fallback": False, "routes": []}}))
    assert run_mod.served_identity(got_old_cascade) != run_mod.served_identity(got_plain)

    # Resume check: old .part.json lacking router_models vs active cascade refuses resume
    rec_old = {"input": {"bytes": 1, "sha256": "x"}, "options": {}, "models": got_plain}
    want_cascade = {"input": {"bytes": 1, "sha256": "x"}, "options": {}, "models": got_ca}
    assert run_mod.resume_refused(rec_old, want_cascade, "out.part") is not None

    # End-to-end interrupted batch run against cascade v1 -> refuses resume on cascade v2, succeeds on --restart
    inp = tmp_path / "batch.jsonl"
    out = tmp_path / "batch_out.jsonl"
    inp.write_text(
        "".join(json.dumps({"id": i, "state": f"S{i}", "question": "Q?", "options": ["a", "b"], "gold": 0}) + "\n"
                for i in range(6)),
        encoding="utf-8",
    )

    def make_cascade_server(caps_body, die_at=None):
        posts = []

        def handler(req):
            if req.url.path == "/v1/models":
                return httpx.Response(200, json=plain_models)
            if req.url.path == "/v1/capabilities":
                return httpx.Response(200, json=caps_body)
            posts.append(req.content)
            if die_at is not None and len(posts) == die_at:
                raise RuntimeError("interrupted")
            return httpx.Response(200, json={"model": "primary", "usage": {"latency_ms": 1.0}, "answers": {
                "q": {"type": "choice", "confidence": 0.9, "probabilities": {"0": 0.9, "1": 0.1}}}})

        return handler, posts

    h1, _ = make_cascade_server({"router": {"cascade_levels": 2}, "router_models": cascade_a}, die_at=3)
    a = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                           concurrency=1, early_exit=None, preset=None, lang=None, restart=False)
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(h1)))

    # Resume against switched cascade secondary model -> refused before sending any POST
    h2, posts2 = make_cascade_server({"router": {"cascade_levels": 2}, "router_models": cascade_b_model})
    with pytest.raises(SystemExit, match="another server"):
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(h2)))
    assert posts2 == []

    # Same cascade with changed volatile serving_numerics -> resumes cleanly (4 remaining lines)
    h1_again, posts1 = make_cascade_server({"router": {"cascade_levels": 2}, "router_models": cascade_a_diff_num})
    asyncio.run(run_mod.run(a, transport=httpx.MockTransport(h1_again)))
    assert len(posts1) == 4 and len(out.read_text(encoding="utf-8").splitlines()) == 6


def test_run_unserializable_float_returns_line_error_and_continues(tmp_path):
    """Input lines with 1e309 (inf) or NaN become per-line error objects instead of crashing the batch."""
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text(
        '{"id": "ok1", "state": "S1", "question": "Q?", "options": ["a", "b"], "gold": 0}\n'
        '{"id": "inf_state", "state": 1e309, "questions": {"q": {"type": "noul", "instructions": "?"}}}\n'
        '{"id": "nan_q", "state": "S2", "questions": {"q": {"type": "noul", "instructions": "?", "x": NaN}}}\n'
        '{"id": "ok2", "state": "S3", "question": "Q?", "options": ["a", "b"], "gold": 0}\n',
        encoding="utf-8",
    )

    def handler(r):
        if r.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "m", "mode": "fast"}]})
        body = json.loads(r.content)
        ans = {k: {"type": q.get("type", "choice"), "confidence": 0.9,
                   "probabilities": {"true": 0.9, "false": 0.1} if q.get("type") == "noul" else {"0": 0.9, "1": 0.1}}
               for k, q in body["questions"].items()}
        return httpx.Response(200, json={"model": "m", "usage": {"latency_ms": 1.0}, "answers": ans})

    a = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                           concurrency=2, early_exit=None, preset=None, lang=None)
    asyncio.run(run_mod.run(a, transport=httpx.MockTransport(handler)))

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["ok1", "inf_state", "nan_q", "ok2"]
    assert "error" not in rows[0] and rows[0]["correct"] is True
    assert "error" in rows[1] and "error" in rows[2]
    assert "error" not in rows[3] and rows[3]["correct"] is True


def test_run_gold_validation_and_warning(tmp_path, capsys):
    """Numeric string golds work for choice/score; bool/out-of-range golds omit 'correct' and warn once at end."""
    resp_choice_1 = {"answers": {"q": {"type": "choice", "probabilities": {"0": 0.1, "1": 0.9}, "confidence": 0.9}}}
    resp_score_1 = {"answers": {"q": {"type": "score", "probabilities": {"0": 0.1, "1": 0.9}, "confidence": 0.9}}}
    resp_noul_t = {"answers": {"q": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}, "confidence": 0.9}}}

    # Numeric string "1" accepted for choice and score
    assert run_mod.summarise({"id": "c1", "state": "S", "question": "Q?", "options": ["a", "b"], "gold": "1"},
                             resp_choice_1)["correct"] is True
    assert run_mod.summarise({"id": "s1", "state": "S", "question": "Q?", "type": "score",
                              "options": ["low", "high"], "gold": "1"}, resp_score_1)["correct"] is True

    # noul keeps boolean & text normalization
    for g, want in ((True, True), (False, False), ("yes", True), ("no", False), ("tak", True), ("nie", False),
                    (0, True), (1, False)):
        assert run_mod.summarise({"id": "n", "state": "S", "question": "Q?", "type": "noul",
                                  "options": ["Yes", "No"], "gold": g}, resp_noul_t)["correct"] is want

    # bool on non-noul choice/score, out-of-range int -> omit 'correct'
    for bad_gold in (True, False, -1, 2, "5", "bad"):
        out_c = run_mod.summarise({"id": "bad", "state": "S", "question": "Q?", "options": ["a", "b"],
                                   "gold": bad_gold}, resp_choice_1)
        assert "correct" not in out_c
        out_s = run_mod.summarise({"id": "bad", "state": "S", "question": "Q?", "type": "score",
                                   "options": ["low", "high"], "gold": bad_gold}, resp_score_1)
        assert "correct" not in out_s

    # End-to-end run prints one warning with count and excludes invalid golds from accuracy
    inp = tmp_path / "gold.jsonl"
    out = tmp_path / "gold_out.jsonl"
    items = [
        {"id": "ok", "state": "S", "question": "Q?", "options": ["a", "b"], "gold": "0"},
        {"id": "bad_bool", "state": "S", "question": "Q?", "options": ["a", "b"], "gold": True},
        {"id": "bad_oor", "state": "S", "question": "Q?", "options": ["a", "b"], "gold": 9},
    ]
    inp.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")

    def handler(r):
        if r.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "m", "mode": "fast"}]})
        return httpx.Response(200, json={"model": "m", "usage": {"latency_ms": 1.0}, "answers": {
            "q": {"type": "choice", "confidence": 0.9, "probabilities": {"0": 0.9, "1": 0.1}}}})

    a = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                           concurrency=1, early_exit=None, preset=None, lang=None)
    asyncio.run(run_mod.run(a, transport=httpx.MockTransport(handler)))
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip().splitlines()[-1])
    assert summary["accuracy"] == 1.0  # only the 1 valid gold graded
    assert "2" in captured.err and "gold" in captured.err.lower()
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert written[0]["correct"] is True
    assert "correct" not in written[1] and "_invalid_gold" not in written[1]
    assert "correct" not in written[2] and "_invalid_gold" not in written[2]


def test_run_same_file_handles_symlink_loop(tmp_path, monkeypatch):
    """same_file catches RuntimeError from circular symlink loops without crashing."""
    a = tmp_path / "loop_a"
    b = tmp_path / "loop_b"
    a.symlink_to(b)
    b.symlink_to(a)
    other = tmp_path / "other.jsonl"
    other.write_text("x\n", encoding="utf-8")
    assert run_mod.same_file(a, other) is False
    assert run_mod.same_file(a, a) is True

    # On Python < 3.13, Path.resolve() raises RuntimeError on symlink loops; verify it is caught.
    def boom_resolve(self, *args, **kwargs):
        raise RuntimeError(f"Symlink loop from {self}")

    monkeypatch.setattr(Path, "resolve", boom_resolve)
    assert run_mod.same_file(a, other) is False
    assert run_mod.same_file(a, a) is True


# -- 6. basal/gguf_export.py: tighten 2le... validation --------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_2le",
    ["2le_bad", "2le", "2le-1", "2le3x", "2le.5", "2le3.", "2le0.5", "2le0", "2le1", "2le\u0661", 0, -1, "0", "-1"],
)
def test_gguf_export_rejects_malformed_2le_orders(bad_2le):
    """Malformed 2le... order strings raise ValueError even when paired with valid fitted_on/top-level orders."""
    base = {"prompt": 2, "temperature_per_prim": {"choice": 1.1, "noul": 1.2, "score": 1.3}}
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(dict(base, orders=bad_2le))
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(dict(base, fitted_on={"orders": bad_2le}))
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(dict(base, orders=bad_2le, fitted_on={"orders": 1}))
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(dict(base, orders=1, fitted_on={"orders": bad_2le}))


# -- 7. basal/loadtest.py & basal/selfcheck.py -----------------------------------------------------------------------

def test_loadtest_determinism_non_json_reply_raises_clean_system_exit(monkeypatch):
    """A 200 non-JSON reply in _determinism raises clean SystemExit instead of raw JSONDecodeError traceback."""
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        loadtest.httpx, "AsyncClient",
        lambda **kw: real_client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>proxy error</html>")),
            **kw,
        ),
    )
    bodies = [loadtest.body({"state": "S1", "question": "Q?", "options": ["a", "b"]}),
              loadtest.body({"state": "S2", "question": "Q?", "options": ["a", "b"]})]
    a = argparse.Namespace(url="http://test/v1/systemone", determinism=1, concurrency=1, out=None)
    with pytest.raises(SystemExit, match="basal-loadtest:.*not JSON"):
        asyncio.run(loadtest.determinism(a, bodies))


def test_selfcheck_doc_example_uses_shipped_reference():
    """selfcheck module docstring line 3 names the shipped basal-omni-pico-Q8_0 reference."""
    first_lines = selfcheck.__doc__.splitlines()[:5]
    assert any("--reference basal-omni-pico-Q8_0" in line for line in first_lines)
    assert not any("--reference basal-2.0-mini" in line for line in first_lines)


def test_calibrate_http_context_normalizes_served_modes_and_serve_hint_flags(monkeypatch):
    """http_context accepts matching --mode on Metal/LlamaGraph/fp8-experimental servers, rejects conflicting
    --mlx-forward/--llama-graph flags, and _serve_hint emits --order-average for orders > 2 and --fp8-experimental."""
    cases = [
        ("mlx.metal", "mlx", {"mlx_forward": "metal"}),
        ("mlx.metal.q8", "mlx-q8", {"mlx_forward": "metal"}),
        ("llamagraph", "fast", {"llama_graph": "on"}),
        ("llamagraph.fp8", "fp8", {"llama_graph": "on"}),
        ("fp8 (experimental)", "fp8", {}),
    ]
    for served_mode, cli_mode, extra in cases:
        entry = {"name": "m", "mode": served_mode, "layout": None, "temperature_per_prim": None}

        def _mk_get(e):
            def _get(url, **kw):
                if url.endswith("/v1/capabilities"):
                    return httpx.Response(200, json={"router": None})
                return httpx.Response(200, json={"models": [e]})
            return _get

        monkeypatch.setattr(httpx, "get", _mk_get(entry))
        a = argparse.Namespace(
            url="http://127.0.0.1:8000", model=None, calibration=None, no_calibration=True, api_key=None,
            mode=cli_mode, layout=None, orders=None, order_average=None, out="CAL.json", adapter=None, **extra,
        )
        c = calibrate.http_context(a)
        assert c.mode == served_mode

    # Conflicting --mlx-forward metal or --llama-graph on against eager server must raise SystemExit
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
        200, json={"router": None} if url.endswith("/v1/capabilities")
        else {"models": [{"name": "m", "mode": "eager", "layout": None}]}
    ))
    for bad_kw in ({"mlx_forward": "metal"}, {"llama_graph": "on"}):
        a = argparse.Namespace(
            url="http://127.0.0.1:8000", model=None, calibration=None, no_calibration=True, api_key=None,
            mode="eager", layout=None, **bad_kw,
        )
        with pytest.raises(SystemExit):
            calibrate.http_context(a)

    # _serve_hint uses --order-average K for orders > 2 and --mode fp8 --fp8-experimental on for fp8 (experimental)
    a4 = argparse.Namespace(model="qwen", out="cal.json", orders=None, order_average=4, layout=None, adapter=None)
    c4 = argparse.Namespace(mode="fp8 (experimental)", mlx_metal=False, llama_graph=False, fmt=2, orders=4,
                            layout="canonical", explicit_layout=False)
    hint = calibrate._serve_hint(a4, c4)
    assert "--mode fp8 --fp8-experimental on" in hint
    assert "(experimental)" not in hint
    assert "--order-average 4" in hint and "--orders 4" not in hint


def test_run_resume_refuses_incomplete_cascade_or_route_identity():
    """Active cascade/route without complete member identities (models: None or cascade_levels-only) requires --restart."""
    base_rec = {"input": {"size": 10, "sha256": "abc"}, "options": {"preset": None, "lang": None, "early_exit": None}}
    for bad_rm in (
        {"cascade_levels": 2},
        {"cascade": [{"below": 0.9, "models": None}]},
        {"routes": {"cyrillic": None}},
        {"routes": ["cyrillic"]},
    ):
        models = {"models": [{"name": "primary"}], "router_models": bad_rm}
        rec = dict(base_rec, models=models)
        want = dict(base_rec, models=models)
        why = run_mod.resume_refused(rec, want, "out.part")
        assert why is not None and "--restart" in why, (bad_rm, why)
