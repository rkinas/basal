"""Regression tests for Round-6 calibration, decision-rules fitter, finetune, GGUF export, run, selfcheck, loadtest."""
import argparse
import asyncio
import json
import os
from types import SimpleNamespace

import httpx
import pytest

from basal import calibrate, decision_rules as dr, finetune, fit_decisions as fd, gguf_export, loadtest, run as run_mod, selfcheck
from basal.server import model_content_id, path_digest
from basal.sets import label_set_id

FIT_G = [f"g{i}" for i in range(1200) if not calibrate.is_cert(f"g{i}")]
CERT_G = [f"g{i}" for i in range(1200) if calibrate.is_cert(f"g{i}")]


# -- basal/calibrate.py ----------------------------------------------------------------------------------------------

def _noul_labels(tmp_path, n=40):
    p = tmp_path / "labels.jsonl"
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


def test_calibrate_rejects_active_blend_via_capabilities(tmp_path, monkeypatch):
    """basal-calibrate --url refuses a router advertising active blend_models on /v1/capabilities."""
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"
    entry = {"name": "primary", "mode": "eager", "prompt_format": 1, "temperature_per_prim": {"noul": 1.0}}

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, json=lambda: {"router": {"blend_models": 2, "blend_weights": [0.1, 0.9]}})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", lambda *a, **k: pytest.fail("should refuse before collecting"))
    with pytest.raises(SystemExit, match="blend"):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert not out.exists()


def test_calibrate_rejects_active_blend_via_models_payload(tmp_path, monkeypatch):
    """basal-calibrate --url refuses a router whose /v1/models payload contains a non-empty 'blend' key."""
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"
    entry = {"name": "primary", "mode": "eager", "prompt_format": 1, "temperature_per_prim": {"noul": 1.0}}
    models_body = {
        "models": [entry],
        "blend": [{"weight": 0.1, "models": [entry]}, {"weight": 0.9, "models": [{"name": "secondary"}]}],
    }

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, json=lambda: {"error": "not found"})
        return SimpleNamespace(status_code=200, json=lambda: models_body)

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", lambda *a, **k: pytest.fail("should refuse before collecting"))
    with pytest.raises(SystemExit, match="blend"):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert not out.exists()


def test_calibrate_rejects_blended_answer_fallback(tmp_path, monkeypatch):
    """Even without /v1/capabilities or /v1/models 'blend', any answer carrying 'blend' aborts before writing."""
    labels = _noul_labels(tmp_path)
    out = tmp_path / "cal.json"
    entry = {"name": "primary", "mode": "eager", "prompt_format": 1, "temperature_per_prim": {"noul": 1.0}}

    def fake_get(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, json=lambda: {})
        return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})

    async def blended_readouts(endpoint, bodies, *rest):
        return [
            {"answers": {"q": {
                "probabilities": {"true": 0.9, "false": 0.1},
                "blend": {"models": ["primary", "secondary"], "weights": [0.1, 0.9]},
            }}}
            for _ in bodies
        ]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", blended_readouts)
    with pytest.raises(SystemExit, match="blend"):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert not out.exists()


def test_task_rows_excludes_mandatory_review_extract_fields():
    """Extract fields with ambiguous_separator or candidate_coverage='partial' must never enter task certification."""
    units = [
        dict(line=1, req=0, name="e", task="extract", part="ambig", gold=("number", 2500), group="g0"),
        dict(line=1, req=0, name="e", task="extract", part="partial", gold=("number", 2500), group="g1"),
        dict(line=1, req=0, name="e", task="extract", part="ok_field", gold=("number", 2500), group="g2"),
        dict(line=1, req=0, name="e", task="extract", part="err_field", gold=("number", 2500), group="g3"),
    ]
    responses = [{
        "answers": {
            "e": {
                "fields": {
                    "ambig": {"value": 2500, "confidence": 0.99, "ambiguous_separator": True},
                    "partial": {"value": 2500, "confidence": 0.99, "candidate_coverage": "partial"},
                    "ok_field": {"value": 2500, "confidence": 0.85, "automated": {"0.05": None}},
                    "err_field": {"value": None, "confidence": 0.99, "error": "not a number"},
                }
            }
        }
    }]
    rows, failed = calibrate.task_rows(units, responses)
    assert not failed
    assert rows == [dict(task="extract", group="g2", c=0.85, ok=True)]

    # 500 correct review-only fields plus 1 wrong eligible field in FIT and CERT must NOT certify an extract threshold
    many_units = (
        [dict(line=i + 1, req=i, name="e", task="extract", part="total", gold=("number", 2500), group=FIT_G[i])
         for i in range(350)]
        + [dict(line=351 + i, req=350 + i, name="e", task="extract", part="total", gold=("number", 2500), group=CERT_G[i])
           for i in range(150)]
        + [dict(line=501, req=500, name="e", task="extract", part="total", gold=("number", 100), group=FIT_G[400]),
           dict(line=502, req=501, name="e", task="extract", part="total", gold=("number", 100), group=CERT_G[200])]
    )
    many_resps = (
        [{"answers": {"e": {"fields": {"total": {"value": 2500, "confidence": 0.9, "ambiguous_separator": True}}}}}
         for _ in range(250)]
        + [{"answers": {"e": {"fields": {"total": {"value": 2500, "confidence": 0.9, "candidate_coverage": "partial"}}}}}
           for _ in range(250)]
        + [{"answers": {"e": {"fields": {"total": {"value": 2500, "confidence": 0.95}}}}},
           {"answers": {"e": {"fields": {"total": {"value": 2500, "confidence": 0.95}}}}}]
    )
    trows, _ = calibrate.task_rows(many_units, many_resps)
    assert len(trows) == 2
    thr, _ = calibrate.fit_tasks(trows, [0.05])
    assert thr == {}


def test_integer_gold_exact_comparison_and_validation(tmp_path):
    """Integer fields compare exactly (including .0 float/string golds), reject fractional golds, avoid float rounding."""
    g = calibrate.field_gold("n", "integer", {}, 2000000000.0)
    assert type(g) is int and g == 2000000000

    g_str = calibrate.field_gold("n", "integer", {}, "2000000000.0")
    assert type(g_str) is int and g_str == 2000000000

    g_big = calibrate.field_gold("n", "integer", {}, "9007199254740993.0")
    assert type(g_big) is int and g_big == 9007199254740993

    for bad in (3.5, "3.5", float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            calibrate.field_gold("n", "integer", {}, bad)

    assert calibrate.field_correct("integer", 2000000001, 2000000000.0) is False
    assert calibrate.field_correct("integer", 2000000000, 2000000000.0) is True
    assert calibrate.field_correct("integer", 9007199254740993, 9007199254740992.0) is False
    assert calibrate.field_correct("integer", 3.5, 3) is False

    # End-to-end through calibrate.read + task_rows with JSON 2000000000.0
    p = tmp_path / "int_gold.jsonl"
    p.write_text(json.dumps({
        "state": "Number: 2000000001", "group": "g0",
        "questions": {"e": {
            "type": "extract",
            "schema": {"type": "object", "properties": {"id": {"type": "integer"}}},
            "gold": {"id": 2000000000.0},
        }},
    }) + "\n", encoding="utf-8")
    _, _, _, units = calibrate.read(p)
    assert units[0]["gold"] == ("integer", 2000000000) and type(units[0]["gold"][1]) is int
    rows, _ = calibrate.task_rows(units, [{"answers": {"e": {"fields": {"id": {"value": 2000000001, "confidence": 0.9}}}}}])
    assert rows[0]["ok"] is False


def test_multi_set_probs_metrics_and_fit_fallback_canonicalize_typed_keys():
    """set_probs, set_metrics, and fit_fallback canonicalize raw typed keys (bool/int/None) with json_key."""
    sid = label_set_id([True, "other"], ["true", "other"], True)
    sdict = dict(id=sid, objective="threshold", threshold=0.5, min=None, max=None, exclusive=[], fallback=True)

    # High-probability case: both exceed threshold, gold is ["other"] -> fallback True must be excluded -> IoU 1.0
    hi_row = dict(prim="multi", p=[0.8, 0.8], gold=[1], keys=[True, "other"], group=FIT_G[0], set=sdict)
    sp = calibrate.set_probs(hi_row, 1.0)
    assert set(sp) == {"true", "other"}
    assert calibrate.set_metrics([(hi_row, sp)], None)["iou"] == 1.0

    # Low-probability case: fallback triggers -> fit_fallback must not raise KeyError and must record canonical keys
    rows = (
        [dict(prim="multi", p=[0.2, 0.2], gold=[0], keys=[True, "other"], group=FIT_G[i], set=sdict) for i in range(15)]
        + [dict(prim="multi", p=[0.2, 0.2], gold=[0], keys=[True, "other"], group=CERT_G[i], set=sdict) for i in range(10)]
    )
    res = calibrate.fit_fallback(rows, 1.0, min_per_set=5)
    assert sid in res
    assert res[sid]["fallback"] == "true"
    assert res[sid]["labels"] == ["true", "other"]

    # Also test int and None typed keys
    sid2 = label_set_id([1, None], ["1", "null"], None)
    sdict2 = dict(id=sid2, objective="threshold", threshold=0.5, min=None, max=None, exclusive=[1], fallback=None)
    row2 = dict(prim="multi", p=[0.9, 0.1], gold=[0], keys=[1, None], group=FIT_G[0], set=sdict2)
    sp2 = calibrate.set_probs(row2, 1.0)
    assert set(sp2) == {"1", "null"}
    assert calibrate.set_metrics([(row2, sp2)], None)["iou"] == 1.0


def test_compared_does_not_flag_bf16_fallback_under_gguf_but_still_checks_gguf_cal(tmp_path):
    """Under --mode gguf, bf16 CALIBRATION.json is not compared against the GGUF digest; CALIBRATION.gguf.json is."""
    md = tmp_path / "my-model"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"bf16-weights-bytes")
    gguf_a = tmp_path / "a.gguf"
    gguf_b = tmp_path / "b.gguf"
    gguf_a.write_bytes(b"gguf-version-A")
    gguf_b.write_bytes(b"gguf-version-B")
    bf16_digest = model_content_id(md, "eager")
    gguf_a_digest = path_digest(gguf_a)
    gguf_b_digest = path_digest(gguf_b)
    assert bf16_digest != gguf_a_digest != gguf_b_digest

    bf16_cal = {
        "prompt": 2, "engine": "fast", "temperature_per_prim": {"choice": 1.2, "noul": 1.1},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {"model": str(md), "model_content": bf16_digest, "orders": 1, "tool": "basal-calibrate 3.0.5"},
    }
    (md / "CALIBRATION.json").write_text(json.dumps(bf16_cal), encoding="utf-8")

    # Fallback to bf16 CALIBRATION.json under gguf: NOT falsely flagged, thresholds preserved
    data, base_file, why = calibrate.compared(
        md, "gguf", None, None, 1, False, identity=(str(md), None, None), fmt=2, content=gguf_a_digest,
    )
    assert why is None and base_file == md / "CALIBRATION.json"
    assert "thresholds" in data

    # GGUF-specific calibration matching gguf_a: accepted; against gguf_b: rejected!
    gguf_cal = dict(bf16_cal, engine="gguf",
                    fitted_on=dict(bf16_cal["fitted_on"], model_content=gguf_a_digest))
    (md / "CALIBRATION.gguf.json").write_text(json.dumps(gguf_cal), encoding="utf-8")

    data_ok, _, why_ok = calibrate.compared(
        md, "gguf", None, None, 1, False, identity=(str(md), None, None), fmt=2, content=gguf_a_digest,
    )
    assert why_ok is None and "thresholds" in data_ok

    data_bad, _, why_bad = calibrate.compared(
        md, "gguf", None, None, 1, False, identity=(str(md), None, None), fmt=2, content=gguf_b_digest,
    )
    assert why_bad is not None and "other model files" in why_bad
    assert "thresholds" not in data_bad


def test_warnings_and_table_name_shipped_types_missing_from_per_type():
    """Types present in shipped_per_type but missing from fitted per_type (e.g. media-only or absent) are warned."""
    baseline = {
        "temperature_per_prim": {"choice": 1.1, "score": 1.2},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {
            "choice": {"confidence": 0.9}, "score": {"confidence": 0.85},
        }}},
    }
    # choice has text rows; score has ONLY media rows (so score has no per_type entry)
    rows = (
        [dict(prim="choice", p=[0.95, 0.05], gold=0, group=FIT_G[i], family="f0") for i in range(70)]
        + [dict(prim="choice", p=[0.95, 0.05], gold=0, group=CERT_G[i], family="f0") for i in range(30)]
        + [dict(prim="score", p=[0.9, 0.1], gold=0, group=FIT_G[100 + i], family="f0", media=True) for i in range(60)]
    )
    cal, report = calibrate.fit(rows, baseline, [0.05])
    assert "score" not in cal["thresholds"]["0.05"]["per_type"]
    ws = calibrate.warnings(report, [0.05])
    score_warns = [w for w in ws if "score has no certified threshold" in w]
    assert score_warns and "--keep-shipped score" in score_warns[0]
    tbl = calibrate.table(report)
    assert "score none (defers)" in tbl


def test_options_checks_out_and_save_rows_parent_dirs(tmp_path):
    """options() rejects missing parent directories for --out (unless --report-only) and --save-rows."""
    missing_out = str(tmp_path / "no_such_dir" / "cal.json")
    missing_rows = str(tmp_path / "no_such_dir" / "rows.jsonl")

    with pytest.raises(SystemExit, match="--out"):
        calibrate.options(calibrate.parser().parse_args(["in.jsonl", "--out", missing_out]))

    # --report-only does not write --out, so missing --out parent is fine
    calibrate.options(calibrate.parser().parse_args(["in.jsonl", "--report-only", "--out", missing_out]))

    # --save-rows still writes even with --report-only, so its missing parent is refused
    with pytest.raises(SystemExit, match="--save-rows"):
        calibrate.options(calibrate.parser().parse_args(["in.jsonl", "--report-only", "--save-rows", missing_rows]))


def test_fitted_on_task_requests_counts_non_exception_responses_only(tmp_path):
    """fitted_on.task_requests must count non-Exception task responses, never going negative on multi-claim failures."""
    out_path = tmp_path / "cal.json"
    # 2 task requests: request 0 has 1 valid claim, request 1 has 3 claims whose confidences are invalid (3 tfailed)
    units = [
        dict(line=1, req=0, name="v", task="verify", part="0", gold="supported", group=FIT_G[0]),
        dict(line=2, req=1, name="v", task="verify", part="0", gold="supported", group=FIT_G[1]),
        dict(line=2, req=1, name="v", task="verify", part="1", gold="supported", group=FIT_G[1]),
        dict(line=2, req=1, name="v", task="verify", part="2", gold="supported", group=FIT_G[1]),
        dict(line=3, req=2, name="v", task="verify", part="0", gold="supported", group=FIT_G[2]),
    ]
    task_responses = [
        {"answers": {"v": {"claims": {"0": {"verdict": "supported", "confidence": 0.95}}}}},
        {"answers": {"v": {"claims": {
            "0": {"verdict": "supported", "confidence": float("nan")},
            "1": {"verdict": "supported", "confidence": float("nan")},
            "2": {"verdict": "supported", "confidence": float("nan")},
        }}}},
        RuntimeError("HTTP 500"),
    ]
    args = argparse.Namespace(
        input="labels.jsonl", out=str(out_path), save_rows=None, report_only=False, strict=False,
        min_family=30, calibration=None, model="stub", adapter=None, layout="canonical",
    )
    ctx = argparse.Namespace(
        baseline={}, base_file=None, base_why=None, fmt=1, kind="eager", quant=None, preset=None,
        llama_graph=False, mlx_metal=False, model="stub", engine="eager", revision=None, files=None,
        content=None, weights=None, adapter=None, orders=1, mode="eager",
    )
    fitted = dict(rows=[], cal={"prompt": 1, "temperature_per_prim": {}, "thresholds": {}}, report=None, requests=0)
    calibrate.finish(args, ctx, fitted, [0.05], [], 0, units, len(task_responses), task_responses)
    cal = json.loads(out_path.read_text(encoding="utf-8"))
    # 2 non-Exception responses out of 3 (even though tfailed has 4 entries!)
    assert cal["fitted_on"]["task_requests"] == 2


# -- basal/fit_decisions.py ------------------------------------------------------------------------------------------

def _fd_entry():
    return {
        "name": "m", "mode": "eager", "engine_version": "3.0.5", "deterministic": True,
        "temperature_per_prim": {"noul": 1.0}, "early_exit_default": "off",
    }


def _fd_valid_row(**overrides):
    r = {
        "part": "train", "line": 1, "id": "r1", "question": "q", "answer_space": "sp",
        "type": "noul", "schema_hash": "a" * 64, "keys": ["true", "false"], "gold": 0,
        "group": "g1", "explicit_group": True,
        "request": {"early_exit": "off", "media": False, "reading": None},
        "p": [0.8, 0.2],
    }
    r.update(overrides)
    return r


def test_fit_decisions_rejects_active_blend_all_three_signals(monkeypatch):
    """fit_decisions.collect rejects active router blend via /v1/capabilities, /v1/models 'blend', and answer 'blend'."""
    entry = _fd_entry()
    bodies = [{"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}]
    decisions = [dict(_fd_valid_row(), req=0)]

    # 1. /v1/capabilities reports router.blend_models
    def get_caps(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                                   json=lambda: {"router": {"blend_models": 2}})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"models": [entry]})

    monkeypatch.setattr(httpx, "get", get_caps)
    monkeypatch.setattr(fd, "post_all", lambda *a, **k: pytest.fail("should refuse before POST"))
    with pytest.raises(fd.FitError, match="blend"):
        fd.collect("http://127.0.0.1:8000", {"train": (bodies, decisions)}, 1, None)

    # 2. /v1/models reports non-empty 'blend'
    def get_models_blend(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, raise_for_status=lambda: None, json=lambda: {})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                               json=lambda: {"models": [entry], "blend": [{"weight": 0.5, "models": [entry]}]})

    monkeypatch.setattr(httpx, "get", get_models_blend)
    with pytest.raises(fd.FitError, match="blend"):
        fd.collect("http://127.0.0.1:8000", {"train": (bodies, decisions)}, 1, None)

    # 3. Fallback: observed answer dict contains 'blend'
    def get_plain(url, **kw):
        if url.endswith("/v1/capabilities"):
            return SimpleNamespace(status_code=404, raise_for_status=lambda: None, json=lambda: {})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"models": [entry]})

    async def post_blended(endpoint, bs, conc, key):
        return [{"answers": {"q": {
            "probabilities": {"true": 0.8, "false": 0.2},
            "blend": {"models": ["m1", "m2"], "weights": [0.5, 0.5]},
        }}}]

    monkeypatch.setattr(httpx, "get", get_plain)
    monkeypatch.setattr(fd, "post_all", post_blended)
    with pytest.raises(fd.FitError, match="blend"):
        fd.collect("http://127.0.0.1:8000", {"train": (bodies, decisions)}, 1, None)


def test_fit_decisions_row_problem_rejects_media_true():
    """row_problem must reject rows with request.media == True so invalid rows never enter fitting."""
    assert fd.row_problem(_fd_valid_row()) is None
    bad = _fd_valid_row(request={"early_exit": "off", "media": True, "reading": None})
    assert fd.row_problem(bad) is not None


def test_fit_decisions_validates_before_write_and_refuses_out_report_collision(tmp_path, monkeypatch):
    """cmd_fit validates assembled rules with dr.parse before writing --out, and refuses --out/--report collision."""
    sig = dr.inference_signature(_fd_entry())
    header = {"format": fd.ROWS_FORMAT, "experimental": True, "basal_version": "3.0.5", "inference_signature": sig}
    rows_path = tmp_path / "rows.jsonl"
    rows = [
        _fd_valid_row(line=i + 1, id=f"r{i}", group=f"g{i}", gold=i % 2, p=[0.8, 0.2] if i % 2 == 0 else [0.2, 0.8])
        for i in range(60)
    ]
    rows_path.write_text("\n".join(json.dumps(x) for x in [header] + rows) + "\n", encoding="utf-8")

    # 1. Path collision (--out == --report, including default REPORT.json and resolved alias)
    out_same = tmp_path / "REPORT.json"
    out_same.write_text("existing-content", encoding="utf-8")
    with pytest.raises(SystemExit, match="same file"):
        fd.run(["fit", "--from-rows", str(rows_path), "--out", str(out_same),
                "--report", str(tmp_path / "." / "REPORT.json"), "--draws", "50"])
    assert out_same.read_text(encoding="utf-8") == "existing-content"

    # Hard-link collision too
    hard = tmp_path / "hard.json"
    os.link(out_same, hard)
    with pytest.raises(SystemExit, match="same file"):
        fd.run(["fit", "--from-rows", str(rows_path), "--out", str(out_same), "--report", str(hard), "--draws", "50"])
    assert out_same.read_text(encoding="utf-8") == "existing-content"

    # 2. Invalid assembled rules payload must be rejected by dr.parse BEFORE overwriting existing --out
    rules_out = tmp_path / "RULES.json"
    rules_out.write_text("keep-original-rules", encoding="utf-8")
    orig_rules_data = fd.rules_data

    def bad_rules_data(*a, **k):
        d = orig_rules_data(*a, **k)
        # Corrupt one rule's media flag so dr.parse rejects it
        first_space = next(iter(d["rules"]))
        d["rules"][first_space]["request"]["media"] = True
        return d

    monkeypatch.setattr(fd, "rules_data", bad_rules_data)
    with pytest.raises(SystemExit):
        fd.run(["fit", "--from-rows", str(rows_path), "--out", str(rules_out),
                "--report", str(tmp_path / "REP.json"), "--draws", "50"])
    assert rules_out.read_text(encoding="utf-8") == "keep-original-rules"


# -- basal/finetune.py -----------------------------------------------------------------------------------------------

def test_finetune_copy_side_files_excludes_heldout_and_clean_stale_removes_root_adapter_config(tmp_path):
    """copy_side_files does not overwrite heldout.jsonl; clean_stale deletes root adapter_config.json only."""
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "heldout.jsonl").write_text("OLD-1\nOLD-2\n", encoding="utf-8")
    (src / "tokenizer.json").write_text("{}", encoding="utf-8")
    (out / "heldout.jsonl").write_text("NEW-1\nNEW-2\n", encoding="utf-8")

    finetune.copy_side_files(src, out)
    assert (out / "heldout.jsonl").read_text(encoding="utf-8") == "NEW-1\nNEW-2\n"
    assert (out / "tokenizer.json").exists()

    # Root adapter_config.json is removed by clean_stale, while out/lora/adapter_config.json stays
    (out / "adapter_config.json").write_text("{}", encoding="utf-8")
    (out / "lora").mkdir()
    (out / "lora" / "adapter_config.json").write_text('{"keep": true}', encoding="utf-8")
    finetune.clean_stale(out)
    assert not (out / "adapter_config.json").exists()
    assert (out / "lora" / "adapter_config.json").read_text(encoding="utf-8") == '{"keep": true}'


def test_finetune_rejects_labelled_input_colliding_with_out_heldout(tmp_path):
    """basal-finetune refuses when labelled input is (or links to) out/heldout.jsonl, leaving input intact."""
    src = tmp_path / "base"
    src.mkdir()
    (src / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    heldout = out / "heldout.jsonl"
    original = json.dumps({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}) + "\n"
    heldout.write_text(original, encoding="utf-8")

    # Direct path
    with pytest.raises(SystemExit, match="heldout"):
        finetune.main([str(heldout), "--model", str(src), "--out", str(out), "--force"])
    assert heldout.read_text(encoding="utf-8") == original

    # Symlink alias
    sym = tmp_path / "sym.jsonl"
    sym.symlink_to(heldout)
    with pytest.raises(SystemExit, match="heldout"):
        finetune.main([str(sym), "--model", str(src), "--out", str(out), "--force"])
    assert heldout.read_text(encoding="utf-8") == original

    # Hard-link alias
    hard = tmp_path / "hard.jsonl"
    os.link(heldout, hard)
    with pytest.raises(SystemExit, match="heldout"):
        finetune.main([str(hard), "--model", str(src), "--out", str(out), "--force"])
    assert heldout.read_text(encoding="utf-8") == original


# -- basal/gguf_export.py --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad_cal", [
    {"prompt": 2, "temperature_per_prim": [1.0]},
    {"prompt": 2, "temperature_per_bucket": ["bad"]},
    {"prompt": 2, "temperature_per_bucket": {"choice": [1.0]}},
    {"prompt": 2, "orders": [1]},
    {"prompt": 2, "orders": "bad"},
    {"prompt": 2, "temperature_per_prim": {"choice": True}},
    {"prompt": 2, "temperature_per_bucket": {"choice": {"2-10": False}}},
])
def test_gguf_export_malformed_calibration_raises_value_error(bad_cal):
    """Malformed calibration sections and orders must raise ValueError, never AttributeError or TypeError."""
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(bad_cal)


# -- basal/run.py ----------------------------------------------------------------------------------------------------

def test_run_summarise_uses_authoritative_fallback_choice_with_probabilities():
    """Fallback answers carrying 'choice' must use 'choice' even when probabilities favor another option."""
    item = {"id": "1", "state": "S", "question": "Pick?", "options": ["left", "right"], "gold": 1}
    resp = {"answers": {"q": {
        "type": "choice", "choice": "1", "answered_by": "fallback",
        "probabilities": {"0": 0.7941, "1": 0.2059}, "confidence": 0.2059,
    }}}
    out = run_mod.summarise(item, resp)
    assert out["prediction"] == 1 and out["option"] == "right" and out["correct"] is True
    assert out["confidence"] == pytest.approx(0.2059)

    # Also noul fallback with probabilities favoring true but sampled choice false
    noul_item = {"id": "2", "state": "S", "question": "Ok?", "type": "noul", "options": ["Yes", "No"], "gold": False}
    noul_resp = {"answers": {"q": {
        "type": "noul", "choice": "false", "answered_by": "fallback",
        "probabilities": {"true": 0.8, "false": 0.2}, "confidence": 0.2,
    }}}
    out2 = run_mod.summarise(noul_item, noul_resp)
    assert out2["prediction"] == 1 and out2["option"] == "No" and out2["correct"] is True


def test_run_served_identity_preserves_blend_and_strips_volatile():
    """served_identity keeps list form without blend, preserves blend (stripping VOLATILE) when present."""
    plain = {"models": [{"name": "p", "serving_numerics": {"gpu": "A"}}], "chat": {"requests": 5}}
    assert run_mod.served_identity(plain) == [{"name": "p"}]

    blend_a = {
        "models": [{"name": "p", "serving_numerics": {"gpu": "A"}}],
        "blend": [
            {"weight": 0.9, "models": [{"name": "p", "serving_numerics": {"gpu": "A"}}]},
            {"weight": 0.1, "models": [{"name": "s", "serving_numerics": {"gpu": "B"}}]},
        ],
    }
    blend_a_diff_num = {
        "models": [{"name": "p", "serving_numerics": {"gpu": "X"}}],
        "blend": [
            {"weight": 0.9, "models": [{"name": "p", "serving_numerics": {"gpu": "X"}}]},
            {"weight": 0.1, "models": [{"name": "s", "serving_numerics": {"gpu": "Y"}}]},
        ],
    }
    blend_reversed = {
        "models": [{"name": "p"}],
        "blend": [
            {"weight": 0.1, "models": [{"name": "p"}]},
            {"weight": 0.9, "models": [{"name": "s"}]},
        ],
    }
    assert run_mod.served_identity(blend_a) == run_mod.served_identity(blend_a_diff_num)
    assert run_mod.served_identity(blend_a) != run_mod.served_identity(blend_reversed)
    assert run_mod.served_identity(blend_a) != run_mod.served_identity(plain)

    want_a = {"input": {"bytes": 1, "sha256": "x"}, "options": {}, "models": blend_a}
    rec_a = {"input": {"bytes": 1, "sha256": "x"}, "options": {}, "models": blend_a_diff_num}
    rec_plain = {"input": {"bytes": 1, "sha256": "x"}, "options": {}, "models": plain}
    rec_rev = {"input": {"bytes": 1, "sha256": "x"}, "options": {}, "models": blend_reversed}
    assert run_mod.resume_refused(rec_a, want_a, "out.part") is None
    assert run_mod.resume_refused(rec_plain, want_a, "out.part") is not None
    assert run_mod.resume_refused(rec_rev, want_a, "out.part") is not None


@pytest.mark.parametrize("bad_record", [
    [], "corrupt", 123,
    {"input": {"bytes": 1, "sha256": "x"}, "options": None},
    {"input": {"bytes": 1, "sha256": "x"}, "options": []},
])
def test_run_resume_refused_guards_corrupted_record_and_options(bad_record):
    """Corrupted non-dict record or non-dict options returns a refusal string instead of AttributeError."""
    want = {"input": {"bytes": 1, "sha256": "x"}, "options": {"preset": None}, "models": None}
    why = run_mod.resume_refused(bad_record, want, "out.part")
    assert isinstance(why, str) and why


@pytest.mark.parametrize("gold, pred_true_correct", [
    (True, True), ("yes", True), ("YES", True), ("true", True), ("tak", True), (0, True),
    (False, False), ("no", False), ("false", False), ("nie", False), (1, False),
])
def test_run_summarise_normalizes_noul_gold(gold, pred_true_correct):
    """Simple noul items grade booleans and YES/NO strings consistently with keys=['true', 'false']."""
    item = {"id": "n", "state": "S", "question": "Ok?", "type": "noul", "options": ["Yes", "No"], "gold": gold}
    resp_yes = {"answers": {"q": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}, "confidence": 0.9}}}
    resp_no = {"answers": {"q": {"type": "noul", "probabilities": {"true": 0.1, "false": 0.9}, "confidence": 0.9}}}
    assert run_mod.summarise(item, resp_yes)["correct"] is pred_true_correct
    assert run_mod.summarise(item, resp_no)["correct"] is (not pred_true_correct)


def test_run_validates_input_and_output_dir_before_locking(tmp_path):
    """Missing --input or missing --output parent dir exits cleanly before creating .lock/.part/.part.json."""
    out = tmp_path / "out.jsonl"
    a_missing_in = argparse.Namespace(
        input=str(tmp_path / "does_not_exist.jsonl"), output=str(out),
        url="http://basal/v1/systemone", concurrency=1, early_exit=None, preset=None, lang=None,
    )
    with pytest.raises(SystemExit, match="--input"):
        asyncio.run(run_mod.run(a_missing_in, transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert not any(tmp_path.iterdir())

    inp = tmp_path / "in.jsonl"
    inp.write_text('{"state": "s", "question": "?", "options": ["a", "b"]}\n', encoding="utf-8")
    a_missing_dir = argparse.Namespace(
        input=str(inp), output=str(tmp_path / "missing_dir" / "out.jsonl"),
        url="http://basal/v1/systemone", concurrency=1, early_exit=None, preset=None, lang=None,
    )
    with pytest.raises(SystemExit, match="--output"):
        asyncio.run(run_mod.run(a_missing_dir, transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    assert list(tmp_path.iterdir()) == [inp]


# -- basal/selfcheck.py ----------------------------------------------------------------------------------------------

def test_selfcheck_rejects_out_of_range_probabilities_and_non_dict_ref_probs(tmp_path, monkeypatch):
    """Probabilities outside [0, 1] fail compare() and check(); non-dict truthy ref_p counts as malformed."""
    assert selfcheck.compare({"a": 0.9, "b": 0.1}, {"a": 2.0, "b": -1.0}) == (False, False, 1.0, 2.0, 2)
    assert selfcheck.compare({"a": 2.0, "b": -1.0}, {"a": 0.9, "b": 0.1}) == (False, False, 1.0, 2.0, 2)

    # 1. check() with one valid question + one out-of-range answer must FAIL (exit 1)
    ref = {
        "format": 1, "model": "m", "engine": "eager", "basal": "3.0.5", "note": "",
        "items": [{
            "id": "00", "state": "S",
            "questions": {"q1": {"type": "noul", "instructions": "A?"}, "q2": {"type": "noul", "instructions": "B?"}},
            "answers": {
                "q1": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
                "q2": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
            },
        }],
    }
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(ref), encoding="utf-8")

    def bad_domain_call(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        return {"answers": {
            "q1": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
            "q2": {"type": "noul", "probabilities": {"true": 2.0, "false": -1.0}},
        }}

    monkeypatch.setattr(selfcheck, "call", bad_domain_call)
    assert selfcheck.check("http://x", str(ref_path), 0.98, "") == 1

    # Single-question reference with out-of-range reply must not pass (SystemExit: no readouts compared, 1 malformed)
    ref_one = dict(ref, items=[{
        "id": "00", "state": "S",
        "questions": {"q1": {"type": "noul", "instructions": "A?"}},
        "answers": {"q1": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}}},
    }])
    ref_one_path = tmp_path / "ref_one.json"
    ref_one_path.write_text(json.dumps(ref_one), encoding="utf-8")
    monkeypatch.setattr(selfcheck, "call", lambda u, p, b=None, timeout=300, key=None: (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]} if p == "/v1/models"
        else {"answers": {"q1": {"type": "noul", "probabilities": {"true": 2.0, "false": -1.0}}}}
    ))
    with pytest.raises(SystemExit, match="1 malformed"):
        selfcheck.check("http://x", str(ref_one_path), 0.98, "")

    # 2. Non-dict truthy ref_p (e.g. int 123) must not crash with TypeError
    ref_bad = dict(ref, items=[{
        "id": "00", "state": "S",
        "questions": {"q1": {"type": "noul", "instructions": "A?"}, "q2": {"type": "noul", "instructions": "B?"}},
        "answers": {
            "q1": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
            "q2": {"type": "noul", "probabilities": 123},
        },
    }])
    ref_bad_path = tmp_path / "ref_bad.json"
    ref_bad_path.write_text(json.dumps(ref_bad), encoding="utf-8")
    monkeypatch.setattr(selfcheck, "call", lambda u, p, b=None, timeout=300, key=None: (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]} if p == "/v1/models"
        else {"answers": {
            "q1": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
            "q2": {"type": "noul", "probabilities": {"true": 0.9, "false": 0.1}},
        }}
    ))
    assert selfcheck.check("http://x", str(ref_bad_path), 0.98, "") == 1


# -- basal/loadtest.py -----------------------------------------------------------------------------------------------

def test_loadtest_determinism_detects_choice_flip_incomplete_keys_and_out_of_range(monkeypatch, tmp_path):
    """--determinism compares served choice, validates requested option keys, and enforces [0, 1] finite probabilities."""
    real_client = httpx.AsyncClient
    b0 = loadtest.body({"state": "S1", "question": "Pick?", "options": ["A", "B", "C"]})
    b1 = loadtest.body({"state": "S2", "question": "Pick?", "options": ["A", "B", "C"]})
    bodies = [b0, b1]

    # 1. Identical uniform probabilities, but served 'choice' flips from option_1 alone to option_2 under load
    calls = {"n": 0}

    def choice_flip_handler(req):
        calls["n"] += 1
        choice = "option_1" if calls["n"] == 1 else "option_2"
        return httpx.Response(200, json={"answers": {"q0": {
            "choice": choice,
            "probabilities": {"option_1": 0.3, "option_2": 0.3, "option_3": 0.4},
        }}})

    monkeypatch.setattr(loadtest.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(choice_flip_handler), **kw))
    out1 = tmp_path / "flip.json"
    a1 = argparse.Namespace(determinism=1, url="http://test/v1/systemone", concurrency=2, out=str(out1))
    assert asyncio.run(loadtest.determinism(a1, bodies)) == 1
    d1 = json.loads(out1.read_text(encoding="utf-8"))["determinism"]
    assert d1["decision_flips"] == 1 and d1["identical"] == 0

    # 2. Consistently incomplete option keys (only option_1 returned for 3-option request) -> must FAIL
    def incomplete_handler(req):
        return httpx.Response(200, json={"answers": {"q0": {"probabilities": {"option_1": 1.0}}}})

    monkeypatch.setattr(loadtest.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(incomplete_handler), **kw))
    out2 = tmp_path / "inc.json"
    a2 = argparse.Namespace(determinism=1, url="http://test/v1/systemone", concurrency=2, out=str(out2))
    assert asyncio.run(loadtest.determinism(a2, bodies)) == 1
    d2 = json.loads(out2.read_text(encoding="utf-8"))["determinism"]
    assert d2["identical"] == 0

    # 3. Consistently out-of-range probabilities (>1 / <0) -> must FAIL
    def oor_handler(req):
        return httpx.Response(200, json={"answers": {"q0": {
            "probabilities": {"option_1": 2.0, "option_2": -0.5, "option_3": -0.5},
        }}})

    monkeypatch.setattr(loadtest.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(oor_handler), **kw))
    out3 = tmp_path / "oor.json"
    a3 = argparse.Namespace(determinism=1, url="http://test/v1/systemone", concurrency=2, out=str(out3))
    assert asyncio.run(loadtest.determinism(a3, bodies)) == 1
    d3 = json.loads(out3.read_text(encoding="utf-8"))["determinism"]
    assert d3["identical"] == 0 and d3["max_abs_diff"] == 1.0


def test_loadtest_handles_401_without_api_key_attr(monkeypatch):
    """Namespace lacking api_key attribute raises SystemExit cleanly on 401/403 in both run() and determinism()."""
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        loadtest.httpx, "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(lambda r: httpx.Response(401)), **kw),
    )
    monkeypatch.setattr(loadtest, "questions_or_exit", lambda p, n: [{"state": "s", "question": "q", "options": ["a", "b"]}] * n)

    a_run = argparse.Namespace(
        url="http://test/v1/systemone", questions=[], synthetic=None, long_frac=0.0, seed=0,
        questions_per_request=1, n_seq=1, n_conc=1, concurrency=1, early_exit=None, out=None,
    )
    with pytest.raises(SystemExit, match="basal-loadtest"):
        asyncio.run(loadtest.run(a_run))

    a_det = argparse.Namespace(url="http://test/v1/systemone", determinism=1, concurrency=1, out=None)
    bodies = [loadtest.body({"state": "s", "question": "q", "options": ["a", "b"]})] * 2
    with pytest.raises(SystemExit, match="basal-loadtest"):
        asyncio.run(loadtest.determinism(a_det, bodies))


def test_loadtest_determinism_typed_criteria_and_score_levels(monkeypatch, capsys):
    """loadtest expected_options uses json_key for typed criteria and supports score levels."""
    bodies = [
        {
            "state": "s",
            "questions": {
                "q_bool": {"type": "choice", "criteria": [True, False]},
                "q_null": {"type": "choice", "criteria": [None, "a"]},
                "q_score": {"type": "score", "levels": ["low", "high"]},
            },
        }
    ] * 2

    def handler(req):
        return httpx.Response(200, json={"answers": {
            "q_bool": {"choice": True, "probabilities": {"true": 0.7, "false": 0.3}},
            "q_null": {"choice": None, "probabilities": {"null": 0.6, "a": 0.4}},
            "q_score": {"choice": "0", "probabilities": {"0": 0.8, "1": 0.2}},
        }})

    real = httpx.AsyncClient
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    a = argparse.Namespace(url="http://test/v1/systemone", determinism=1, concurrency=1, out=None)
    assert asyncio.run(loadtest.determinism(a, bodies)) == 0
    rep = json.loads(capsys.readouterr().out)["determinism"]
    assert rep["identical"] == 1 and rep["max_abs_diff"] == 0.0


def test_calibrate_content_for_file_honors_fitted_on_engine():
    """content_for_file and server._is_external_calibration check fitted_on.engine (including CLI args / whitespace)."""
    from basal import server as srv_mod

    for eng in ("gguf", "gguf --gguf m.gguf", "gguf at http://127.0.0.1:8000"):
        cal = {"fitted_on": {"engine": eng}}
        assert calibrate.content_for_file("gguf", cal, "custom.json", "digest") == "digest"
        assert srv_mod._is_external_calibration(cal, "custom.json") is True
    for eng in ("bf16", "   ", ""):
        cal = {"fitted_on": {"engine": eng}}
        assert calibrate.content_for_file("gguf", cal, "CALIBRATION.json", "digest") is None
        assert srv_mod._is_external_calibration(cal, "CALIBRATION.json") is False
