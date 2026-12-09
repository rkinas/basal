"""Regression tests for calibration hardening, task removal cleanup, and offline tool safety checks."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from basal import adapter, agree, calibrate, finetune, fold, selfcheck
from basal.server import temperature as serve_temperature
from basal.sets import label_set_id
from tests.test_adapter import Q, bf16_llama, deltas, write_adapter
from tests.test_engine import tiny as tiny_llama

FIT_G = [g for g in (f"r14-fg-{i}" for i in range(4000)) if not calibrate.is_cert(g)]
CERT_G = [g for g in (f"r14-cg-{i}" for i in range(4000)) if calibrate.is_cert(g)]


def _multi_rows(n_fit=60, n_cert=30, sid=None):
    keys = ["a", "other"]
    if sid is None:
        sid = label_set_id(keys, ["A", "Other"], "other")
    sdict = dict(id=sid, objective="threshold", threshold=0.5, min=0, max=None, exclusive=[], fallback="other")
    return [
        dict(prim="multi", p=[0.1, 0.3], gold=[1], keys=keys, group=g, family="m", set=sdict)
        for g in FIT_G[:n_fit] + CERT_G[:n_cert]
    ]


# -- 1. Removed task types and legacy task_thresholds baseline compatibility ----------------------------------------

@pytest.mark.parametrize("task_type", ["classify", "verify", "compress", "extract"])
def test_calibrate_rejects_removed_task_types(tmp_path, task_type):
    p = tmp_path / f"{task_type}.jsonl"
    p.write_text(
        json.dumps({"state": "S", "group": "g0", "questions": {"t": {"type": task_type, "gold": "x"}}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(calibrate.InputError, match=rf"{task_type!r}.*removed in basal 3\.0\.5"):
        calibrate.read(p)
    with pytest.raises(SystemExit, match=r"removed in basal 3\.0\.5"):
        calibrate.main([str(p), "--no-calibration", "--out", str(tmp_path / "out.json")])


def test_calibrate_loads_legacy_task_thresholds_baseline_cleanly_and_omits_them(tmp_path):
    """Pre-3.0.5 baselines containing task_thresholds / task_gates load without error and never emit them."""
    legacy_base = {
        "prompt": 2,
        "engine": "bf16",
        "temperature_per_prim": {"choice": 1.3, "noul": 1.2, "score": 1.1},
        "thresholds": {"0.05": {"confidence": 0.88, "per_type": {"noul": {"confidence": 0.85}}}},
        "task_thresholds": {"classify": {"0.05": 0.91}, "verify": {"0.05": 0.94}},
        "task_gates": {"classify": {"n": 100}},
        "fitted_on": {"model": "stub", "orders": 1, "layout": "canonical"},
    }
    base_p = tmp_path / "CALIBRATION.json"
    base_p.write_text(json.dumps(legacy_base), encoding="utf-8")

    # Single-decision refit loads legacy baseline cleanly and drops legacy task fields
    rows = [
        dict(prim="noul", p=[0.95, 0.05], gold=0, group=g, family="f", keys=["true", "false"])
        for g in FIT_G[:80] + CERT_G[:30]
    ]
    head = dict(basal_calibrate_rows=1, fmt=2, kind="eager", quant=None, model="stub", engine="eager",
                data="d.jsonl", requests=len(rows), baseline=str(base_p), orders=1, layout="canonical")
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join(json.dumps(x) for x in [head] + rows) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    calibrate.main([str(rp), "--from-rows", "--out", str(out), "--targets", "0.05", "--min-per-type", "10"])
    cal = json.loads(out.read_text(encoding="utf-8"))
    assert "task_thresholds" not in cal and "task_gates" not in cal

    # Multi-only refit also loads legacy baseline cleanly and omits legacy task fields
    mrows = _multi_rows()
    mhead = dict(head, requests=len(mrows))
    mrp = tmp_path / "mrows.jsonl"
    mrp.write_text("\n".join(json.dumps(x) for x in [mhead] + mrows) + "\n", encoding="utf-8")
    mout = tmp_path / "mout.json"
    calibrate.main([str(mrp), "--from-rows", "--out", str(mout), "--targets", "0.05", "--min-per-set", "10"])
    mcal = json.loads(mout.read_text(encoding="utf-8"))
    assert "task_thresholds" not in mcal and "task_gates" not in mcal
    assert mcal["thresholds"] == legacy_base["thresholds"]


# -- 2. Live calibration must never fit post-think probabilities as raw ---------------------------------------------

def test_live_calibration_sends_think_off_and_accepts_non_think_answers(tmp_path, monkeypatch):
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "\n".join(
            json.dumps({
                "state": f"S{i}", "group": f"g{i}", "think": "force",
                "questions": {"q": {"type": "noul", "instructions": "Ok?", "gold": "yes"}},
            })
            for i in range(10)
        ) + "\n",
        encoding="utf-8",
    )
    entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if "/v1/capabilities" in url else (lambda: {"models": [entry]}),
        ),
    )
    seen_bodies = []

    async def fake_over_http(endpoint, bodies, *rest):
        seen_bodies.extend(bodies)
        return [{
            "model": "m",
            "usage": {"think_questions": 0},
            "answers": {"q": {
                "probabilities": {"true": 0.9, "false": 0.1},
                "think": {"skipped": "off"},
                "meta": {"think": {"used": False, "tokens": 0}},
            }},
        } for _ in bodies]

    monkeypatch.setattr(calibrate, "over_http", fake_over_http)
    out = tmp_path / "cal.json"
    calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--min-per-type", "1",
                    "--out", str(out)])
    assert out.is_file()
    assert len(seen_bodies) == 10
    assert all(b.get("think") == "off" for b in seen_bodies)


@pytest.mark.parametrize("bad_reply", [
    {"model": "m", "answers": {"q": {
        "probabilities": {"true": 0.95, "false": 0.05},
        "meta": {"think": {"used": True, "tokens": 42}},
    }}},
    {"model": "m", "answers": {"q": {
        "probabilities": {"true": 0.95, "false": 0.05},
        "think": {"tokens": 12, "ms": 50.0, "no_think": {"probabilities": {"true": 0.6, "false": 0.4}}},
    }}},
    {"model": "m", "answers": {"q": {
        "probabilities": {"true": 0.95, "false": 0.05},
        "think": {"text": "reasoning..."},
    }}},
    {"model": "m", "usage": {"think_questions": 1}, "answers": {"q": {
        "probabilities": {"true": 0.95, "false": 0.05},
    }}},
])
def test_live_calibration_refuses_post_think_responses(tmp_path, monkeypatch, bad_reply):
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"state": "S", "group": "g0", "questions": {"q": {"type": "noul", "instructions": "Ok?", "gold": "yes"}}}) + "\n",
        encoding="utf-8",
    )
    entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if "/v1/capabilities" in url else (lambda: {"models": [entry]}),
        ),
    )

    async def fake_over_http(endpoint, bodies, *rest):
        return [bad_reply for _ in bodies]

    monkeypatch.setattr(calibrate, "over_http", fake_over_http)
    out = tmp_path / "cal.json"
    with pytest.raises(SystemExit, match="reasoned probabilities"):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out)])
    assert not out.exists()


# -- 3. Multi-only carryover compatibility, custom bucket preservation & independent conformal preservation ---------

@pytest.mark.parametrize("baseline_extra", [
    {"thresholds": {"0.05": {"confidence": 0.9, "per_type": {"noul": {"confidence": 0.85}}}}},
    {"thresholds": {}, "conformal": {"method": "split", "levels": {"0.9": {"per_type": {"choice": {"p_min": 0.2}}}}}},
])
def test_multi_only_refit_refuses_incompatible_engine_baseline(tmp_path, baseline_extra):
    """Multi-only --from-rows refit refuses carrying over FP8 thresholds or conformal sets under engine=eager."""
    base = {
        "prompt": 2,
        "engine": "fp8",
        "temperature_per_prim": {"choice": 1.3, "noul": 1.2, "score": 1.1},
        **baseline_extra,
    }
    base_p = tmp_path / "CALIBRATION.fp8.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")
    mrows = _multi_rows()
    head = dict(basal_calibrate_rows=1, fmt=2, kind="eager", quant=None, model="stub", engine="eager",
                data="multi.jsonl", requests=len(mrows), baseline=str(base_p), orders=1, layout="canonical")
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join(json.dumps(x) for x in [head] + mrows) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="holds for the fp8 engine, this run reads the bf16 one"):
        calibrate.main([str(rp), "--from-rows", "--out", str(out), "--targets", "0.05", "--min-per-set", "10"])
    assert not out.exists()


def test_multi_only_live_url_refuses_incompatible_engine_baseline(tmp_path, monkeypatch):
    base = {
        "prompt": 2,
        "engine": "fp8",
        "temperature_per_prim": {"choice": 1.3, "noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"noul": {"confidence": 0.85}}}},
    }
    base_p = tmp_path / "CALIBRATION.fp8.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")
    labels = tmp_path / "multi.jsonl"
    labels.write_text(
        "\n".join(
            json.dumps({
                "state": f"S{i}", "group": g,
                "questions": {"tags": {"type": "multi", "instructions": "Pick?", "criteria": {"a": "A", "other": "Other"},
                                       "fallback": "other", "gold": ["other"]}},
            })
            for i, g in enumerate(FIT_G[:20] + CERT_G[:10])
        ) + "\n",
        encoding="utf-8",
    )
    entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if "/v1/capabilities" in url else (lambda: {"models": [entry]}),
        ),
    )

    async def fake_over_http(endpoint, bodies, *rest):
        return [{"model": "m", "answers": {"tags": {"probabilities": {"a": 0.1, "other": 0.3}}}} for _ in bodies]

    monkeypatch.setattr(calibrate, "over_http", fake_over_http)
    out = tmp_path / "cal.json"
    with pytest.raises(SystemExit, match="holds for the fp8 engine, this run reads the bf16 one"):
        calibrate.main([str(labels), "--url", "http://127.0.0.1:8000", "--calibration", str(base_p), "--out", str(out)])
    assert not out.exists()


def test_multi_only_refit_on_varloop_refuses_unrecorded_varloop_baseline(tmp_path):
    base = {
        "prompt": 2,
        "engine": "bf16",
        "temperature_per_prim": {"choice": 1.3, "noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"noul": {"confidence": 0.85}}}},
        "fitted_on": {"model": "stub", "orders": 1, "layout": "canonical"},
    }
    base_p = tmp_path / "CALIBRATION.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")
    mrows = _multi_rows()
    head = dict(basal_calibrate_rows=1, fmt=2, kind="eager", quant=None, model="stub", engine="eager",
                data="multi.jsonl", requests=len(mrows), baseline=str(base_p), orders=1, layout="canonical",
                varloop_passes=3, varloop_exit_tau=0.88, varloop_contrast_omega=0.0, varloop_options=None)
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join(json.dumps(x) for x in [head] + mrows) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit, match="VarLoop operating point"):
        calibrate.main([str(rp), "--from-rows", "--out", str(out), "--targets", "0.05", "--min-per-set", "10"])
    assert not out.exists()


def test_full_temperature_table_with_custom_buckets_preserved_in_multi_only_and_keep_shipped():
    """Custom temperature_per_bucket ranges (e.g. {'2-2': 3.0}) and non-choice buckets survive both multi-only
    carryover and explicit --keep-shipped, matching basal-serve's temperature() lookup."""
    base = {
        "prompt": 2,
        "engine": "bf16",
        "temperature_per_prim": {"choice": 1.4, "noul": 1.2, "score": 1.1},
        "temperature_per_bucket": {
            "choice": {"2-2": 3.0, "3-10": 1.5},
            "noul": {"2-2": 2.5},
            "score": {"2-3": 1.8},
        },
        "thresholds": {
            "0.05": {
                "confidence": 0.9,
                "per_type": {
                    "choice": {"confidence": 0.9},
                    "noul": {"confidence": 0.85},
                    "score": {"confidence": 0.8},
                },
            }
        },
    }
    # 1. Multi-only carryover preserves the full bucket map (both fmt=2 and fmt=1)
    for fmt in (2, 1):
        cal_m, rep_m = calibrate.fit(_multi_rows(), base, [0.05], fmt=fmt, min_per_set=10)
        assert rep_m["kept_whole"] is True
        assert cal_m["temperature_per_prim"] == base["temperature_per_prim"]
        assert cal_m["temperature_per_bucket"] == base["temperature_per_bucket"]
        for qt, k in (("choice", 2), ("choice", 5), ("choice", 20), ("noul", 2), ("score", 3)):
            assert serve_temperature(cal_m, qt, k) == serve_temperature(base, qt, k)

    # 2. Explicit --keep-shipped preserves custom buckets for kept types even when single rows are present
    rows = [
        dict(prim="choice", p=[0.95, 0.05], gold=0, group=g, family="f")
        for g in FIT_G[:120] + CERT_G[:40]
    ] + [
        dict(prim="noul", p=[0.95, 0.05], gold=0, group=g, family="f")
        for g in FIT_G[:120] + CERT_G[:40]
    ]
    for fmt in (2, 1):
        cal_k, _ = calibrate.fit(rows, base, [0.05], fmt=fmt, min_per_type=20, keep=("choice", "noul"))
        assert cal_k["temperature_per_bucket"]["choice"] == {"2-2": 3.0, "3-10": 1.5}
        assert cal_k["temperature_per_bucket"]["noul"] == {"2-2": 2.5}
        assert cal_k["temperature_per_bucket"]["score"] == {"2-3": 1.8}
        assert serve_temperature(cal_k, "choice", 2) == 3.0
        assert serve_temperature(cal_k, "noul", 2) == 2.5


def test_multi_only_preserves_conformal_independently_of_thresholds(tmp_path):
    """When baseline has conformal sets without thresholds (thresholds={}), multi-only fit/refit preserves conformal."""
    base = {
        "prompt": 2,
        "engine": "bf16",
        "temperature_per_prim": {"choice": 1.3, "noul": 1.2},
        "temperature_per_bucket": {"choice": {"2-2": 3.0}},
        "thresholds": {},
        "conformal": {"method": "split conformal", "levels": {"0.9": {"per_type": {"choice": {"p_min": 0.18}}}}},
    }
    cal, rep = calibrate.fit(_multi_rows(), base, [0.05], fmt=2, min_per_set=10, conformal=[0.9])
    assert rep["kept_whole"] is True
    assert rep["kept_conformal"] is True
    assert rep["kept_thresholds"] is False
    assert cal["conformal"] == base["conformal"]
    assert cal["temperature_per_bucket"] == base["temperature_per_bucket"]

    # End-to-end through --from-rows with compatible engine
    base_p = tmp_path / "CALIBRATION.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")
    mrows = _multi_rows()
    head = dict(basal_calibrate_rows=1, fmt=2, kind="eager", quant=None, model="stub", engine="eager",
                data="multi.jsonl", requests=len(mrows), baseline=str(base_p), orders=1, layout="canonical")
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join(json.dumps(x) for x in [head] + mrows) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    calibrate.main([str(rp), "--from-rows", "--out", str(out), "--targets", "0.05", "--min-per-set", "10",
                    "--conformal", "0.9"])
    refit_cal = json.loads(out.read_text(encoding="utf-8"))
    assert refit_cal["conformal"] == base["conformal"]
    assert refit_cal["temperature_per_bucket"] == base["temperature_per_bucket"]


# -- 4. Redact URL in calibration provenance ------------------------------------------------------------------------

def test_url_redacted_in_calibration_provenance_rows_and_errors(tmp_path, monkeypatch):
    secret_url = "https://alice:s3cr3t@example.com:8443/api?token=topsecret"
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"state": "S", "group": FIT_G[0], "questions": {"q": {"type": "noul", "instructions": "Ok?", "gold": "yes"}}}) + "\n",
        encoding="utf-8",
    )
    entry = {"name": "m", "mode": "eager", "prompt_format": 2, "orders": 1, "temperature_per_prim": {}}
    seen_get_urls = []
    seen_post_urls = []

    def fake_get(url, **kw):
        seen_get_urls.append(url)
        return SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if "/v1/capabilities" in url else (lambda: {"models": [entry]}),
        )

    async def fake_over_http(endpoint, bodies, *rest):
        seen_post_urls.append(endpoint)
        return [{"model": "m", "answers": {"q": {"probabilities": {"true": 0.9, "false": 0.1}}}} for _ in bodies]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(calibrate, "over_http", fake_over_http)

    out = tmp_path / "CALIBRATION.json"
    rows_out = tmp_path / "rows.jsonl"
    calibrate.main([
        str(labels), "--url", secret_url, "--no-calibration", "--min-per-type", "1",
        "--save-rows", str(rows_out), "--out", str(out),
    ])

    # Transport kept the real URL (userinfo + query string preserved)
    assert any("alice:s3cr3t" in u and "token=topsecret" in u for u in seen_get_urls)
    assert seen_post_urls == ["https://alice:s3cr3t@example.com:8443/api/v1/systemone?token=topsecret"]

    # Distributable CALIBRATION.json and saved-rows file MUST NOT leak credentials or query string
    cal_text = out.read_text(encoding="utf-8")
    rows_text = rows_out.read_text(encoding="utf-8")
    for text in (cal_text, rows_text):
        for secret in ("alice", "s3cr3t", "topsecret"):
            assert secret not in text
    assert json.loads(cal_text)["fitted_on"]["engine"] == "eager at https://example.com:8443/api"
    assert json.loads(rows_text.splitlines()[0])["engine"] == "eager at https://example.com:8443/api"

    # Error messages also redact credentials and query string
    bad_entry = dict(entry, temperature_per_prim={"noul": 1.5})
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if "/v1/capabilities" in url else (lambda: {"models": [bad_entry]}),
        ),
    )
    with pytest.raises(SystemExit) as exc:
        calibrate.main([str(labels), "--url", secret_url, "--no-calibration", "--out", str(tmp_path / "bad.json")])
    for secret in ("alice", "s3cr3t", "topsecret"):
        assert secret not in str(exc.value)


# -- 5. Accurate certified_on provenance ----------------------------------------------------------------------------

def test_certified_on_reflects_zero_cert_fit_cert_and_baseline_inheritance(tmp_path):
    # 1. Zero CERT rows -> explicitly states FIT split only with 0 held-out CERT rows
    fit_only = [
        dict(prim="noul", p=[0.95, 0.05], gold=0, group=g, family="f", keys=["true", "false"])
        for g in FIT_G[:80]
    ]
    head = dict(basal_calibrate_rows=1, fmt=1, kind="eager", quant=None, model="stub", engine="eager",
                data="d.jsonl", requests=len(fit_only), baseline=None, orders=1, layout="canonical")
    rp0 = tmp_path / "fit_only.jsonl"
    rp0.write_text("\n".join(json.dumps(x) for x in [head] + fit_only) + "\n", encoding="utf-8")
    out0 = tmp_path / "out0.json"
    calibrate.main([str(rp0), "--from-rows", "--no-calibration", "--out", str(out0), "--targets", "0.05",
                    "--min-per-type", "10"])
    cal0 = json.loads(out0.read_text(encoding="utf-8"))
    assert "0 held-out CERT rows" in cal0["certified_on"]
    assert "30% by group" not in cal0["certified_on"]

    # 2. FIT + CERT rows -> notes both FIT and CERT split counts
    both = fit_only + [
        dict(prim="noul", p=[0.95, 0.05], gold=0, group=g, family="f", keys=["true", "false"])
        for g in CERT_G[:30]
    ]
    rp1 = tmp_path / "both.jsonl"
    rp1.write_text("\n".join(json.dumps(x) for x in [dict(head, requests=len(both))] + both) + "\n", encoding="utf-8")
    out1 = tmp_path / "out1.json"
    calibrate.main([str(rp1), "--from-rows", "--no-calibration", "--out", str(out1), "--targets", "0.05",
                    "--min-per-type", "10"])
    cal1 = json.loads(out1.read_text(encoding="utf-8"))
    assert "FIT split (80 rows)" in cal1["certified_on"]
    assert "CERT split of fitted_on.data (30% by group; 30 rows)" in cal1["certified_on"]

    # 3. Multi-only inheritance -> explicitly notes baseline inheritance
    base = {
        "prompt": 1,
        "engine": "bf16",
        "temperature_per_prim": {"noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.85, "per_type": {"noul": {"confidence": 0.85}}}},
        "certified_on": "CERT split of shipped benchmark",
    }
    base_p = tmp_path / "CALIBRATION.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")
    mrows = _multi_rows()
    rpm = tmp_path / "multi.jsonl"
    rpm.write_text("\n".join(json.dumps(x) for x in [dict(head, requests=len(mrows), baseline=str(base_p))] + mrows) + "\n",
                   encoding="utf-8")
    outm = tmp_path / "outm.json"
    calibrate.main([str(rpm), "--from-rows", "--out", str(outm), "--targets", "0.05", "--min-per-set", "10"])
    calm = json.loads(outm.read_text(encoding="utf-8"))
    assert "inherited from baseline" in calm["certified_on"]
    assert "CERT split of shipped benchmark" in calm["certified_on"]


# -- 6. --keep-shipped + floor_thresholds ---------------------------------------------------------------------------

def test_keep_shipped_does_not_floor_over_missing_target():
    """For --keep-shipped, a looser target where the shipped file had no threshold must stay confidence: None."""
    shipped = {
        "temperature_per_prim": {"choice": 1.1, "noul": 1.4},
        "thresholds": {
            "0.01": {"confidence": 0.95, "per_type": {"noul": {"confidence": 0.95}}},
            "0.05": {"confidence": None, "per_type": {"noul": {"confidence": None}}},
        },
    }
    rows = [
        dict(prim="choice", p=[0.95, 0.05], gold=0, group=g, family="f")
        for g in FIT_G[:120] + CERT_G[:40]
    ] + [
        dict(prim="noul", p=[0.98, 0.02], gold=0, group=g, family="f")
        for g in FIT_G[:40] + CERT_G[:20]
    ]
    cal, _ = calibrate.fit(rows, shipped, [0.01, 0.05, 0.1], min_per_type=20, keep=("noul",))
    e01 = cal["thresholds"]["0.01"]["per_type"]["noul"]
    e05 = cal["thresholds"]["0.05"]["per_type"]["noul"]
    e10 = cal["thresholds"]["0.1"]["per_type"]["noul"]
    assert e01["confidence"] == 0.95 and e01["kept"] == "shipped"
    assert e05["confidence"] is None and e05["kept"] == "shipped" and "floored_from" not in e05
    assert e10["confidence"] is None and e10["kept"] == "shipped" and "floored_from" not in e10


# -- 7. basal-finetune --force symlinked base overlap guard ---------------------------------------------------------

def test_finetune_force_refuses_symlinked_attached_base_and_shard_subdirs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=object, get_peft_model=object))
    base = tmp_path / "base_model"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"base-weights")
    (base / "shards").mkdir()
    (base / "shards" / "part.safetensors").write_bytes(b"shard-weights")

    attached = tmp_path / "attached_model"
    attached.mkdir()
    (attached / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (attached / name).symlink_to(base / name)
    (attached / "shards").symlink_to(base / "shards", target_is_directory=True)

    # Also a second-hop attached folder pointing to `attached`
    attached2 = tmp_path / "attached_hop2"
    attached2.mkdir()
    (attached2 / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    (attached2 / "config.json").symlink_to(attached / "config.json")

    data = Path(finetune.__file__).parent / "examples" / "labelled_tickets.jsonl"
    for bad_out in (base, base / "shards", base / "shards" / "nested", base / "sub", tmp_path):
        with pytest.raises(SystemExit, match="overlap"):
            finetune.main([str(data), "--model", str(attached), "--out", str(bad_out), "--force"])
    # Chained symlink refuses both intermediate and final base dirs
    for bad_out in (attached, base):
        with pytest.raises(SystemExit, match="overlap"):
            finetune.main([str(data), "--model", str(attached2), "--out", str(bad_out), "--force"])

    # Base weights remain intact
    assert (base / "model.safetensors").read_bytes() == b"base-weights"
    assert (base / "shards" / "part.safetensors").read_bytes() == b"shard-weights"


def test_finetune_copy_side_files_skips_samefile_target(tmp_path):
    base = tmp_path / "base"
    src = tmp_path / "attached"
    base.mkdir()
    src.mkdir()
    (base / "tokenizer.json").write_text('{"ok": true}', encoding="utf-8")
    (src / "tokenizer.json").symlink_to(base / "tokenizer.json")
    finetune.copy_side_files(src, base)
    assert (base / "tokenizer.json").read_text(encoding="utf-8") == '{"ok": true}'


# -- 8. basal-agree near-tie forgiveness ----------------------------------------------------------------------------

def test_agree_compare_does_not_forgive_flip_to_far_lower_option():
    # Flip from 0.50 to 0.01 even though top two (0.50 vs 0.49) are close -> NOT a near tie
    bad = agree.compare([[0.50, 0.49, 0.01]], [[0.10, 0.10, 0.80]])
    assert bad["disagreements"] == 1 and bad["near_ties"] == 0

    # Flip between the close top two (0.50 vs 0.49) -> near tie
    ok_tie = agree.compare([[0.50, 0.49, 0.01]], [[0.48, 0.51, 0.01]])
    assert ok_tie["disagreements"] == 1 and ok_tie["near_ties"] == 1

    # Three-way tie (0.34 vs 0.33 vs 0.33) -> near tie
    three_way = agree.compare([[0.34, 0.33, 0.33]], [[0.32, 0.33, 0.35]])
    assert three_way["disagreements"] == 1 and three_way["near_ties"] == 1


# -- 9. basal-fuse-adapter indexed subdirectory shards --------------------------------------------------------------

def test_fuse_adapter_preserves_indexed_subdirectory_shards_and_rejects_traversal(tmp_path):
    md = tmp_path / "model"
    m = bf16_llama(md, max_shard_size="60KB")
    index_path = md / "model.safetensors.index.json"
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    shard_names = sorted(set(idx["weight_map"].values()))
    assert len(shard_names) >= 3

    # Move the last shard (and also pick a shard containing a fused tensor if different) into a `shards/` subdir
    moved = shard_names[-1]
    (md / "shards").mkdir()
    (md / moved).rename(md / "shards" / moved)
    idx["weight_map"] = {k: (f"shards/{v}" if v == moved else v) for k, v in idx["weight_map"].items()}
    # Also move the shard holding Q into `nested/fused/` so BOTH fused and untouched subdir shards are exercised
    q_shard = idx["weight_map"][f"model.{Q}.weight"]
    if not q_shard.startswith("shards/"):
        (md / "nested" / "fused").mkdir(parents=True)
        (md / q_shard).rename(md / "nested" / "fused" / q_shard)
        idx["weight_map"] = {k: (f"nested/fused/{v}" if v == q_shard else v) for k, v in idx["weight_map"].items()}
    index_path.write_text(json.dumps(idx), encoding="utf-8")

    ad = adapter.read(write_adapter(tmp_path / "ad", "peft", deltas()))
    out = tmp_path / "fused"
    assert adapter.fuse_checkpoint(md, ad, out) == 2
    assert (out / "shards" / moved).is_file()
    adapter.merge_torch(m, ad)
    loaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16)
    for k, v in m.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v), k

    # Path traversal and absolute paths in index weight_map are refused before creating out
    for bad_rel in ("../escape.safetensors", "/tmp/abs.safetensors"):
        bad_idx = dict(idx, weight_map={**idx["weight_map"], next(iter(idx["weight_map"])): bad_rel})
        index_path.write_text(json.dumps(bad_idx), encoding="utf-8")
        bad_out = tmp_path / f"bad_{abs(hash(bad_rel))}"
        with pytest.raises(SystemExit, match="outside the model folder"):
            adapter.fuse_checkpoint(md, ad, bad_out)
        assert not bad_out.exists()


# -- 10. basal-fold-temperature overflow check ----------------------------------------------------------------------

def test_fold_temperature_refuses_fp16_overflow_before_publishing_out(tmp_path):
    # Direct unit test on folded_norm for both scale and offset norms
    w_fp16 = torch.tensor([100.0, 200.0], dtype=torch.float16)
    with pytest.raises(ValueError, match="overflows"):
        fold.folded_norm(w_fp16, 1e-4, "scale")
    with pytest.raises(ValueError, match="overflows"):
        fold.folded_norm(w_fp16, 1e-4, "offset")

    # End-to-end fold_checkpoint and CLI on a fp16 Llama checkpoint
    src = tmp_path / "fp16_llama"
    m = tiny_llama().to(torch.float16)
    with torch.no_grad():
        m.model.norm.weight.fill_(100.0)
    m.save_pretrained(src)
    (src / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (src / "CALIBRATION.json").write_text(json.dumps({"prompt": 2, "temperature_per_prim": {"choice": 1.5}}),
                                          encoding="utf-8")

    out_new = tmp_path / "out_new"
    with pytest.raises(ValueError, match="overflows"):
        fold.fold_checkpoint(src, out_new, 1e-4)
    assert not out_new.exists()

    out_empty = tmp_path / "out_empty"
    out_empty.mkdir()
    with pytest.raises(ValueError, match="overflows"):
        fold.main(["--model", str(src), "--out", str(out_empty), "--temperature", "1e-4"])
    assert list(out_empty.iterdir()) == []


# -- 11. basal-selfcheck --make-reference refuses routed/blended/multi-replica servers ------------------------------

@pytest.mark.parametrize("models_resp, caps_resp, match", [
    (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}], "blend": [{"weight": 0.5}]},
        {},
        "router blend",
    ),
    (
        {"models": [
            {"name": "m1", "mode": "eager", "temperature_per_prim": {}},
            {"name": "m2", "mode": "eager", "temperature_per_prim": {}},
        ]},
        {},
        "multiple models",
    ),
    (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]},
        {"router": {"blend_models": 2}},
        "router blend",
    ),
    (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]},
        {"router": {"cascade_levels": 2}},
        "cascade escalation",
    ),
    (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]},
        {"router": {"fallback": True}},
        "LLM fallback",
    ),
    (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]},
        {"router": {"routes": ["en"]}},
        "script routes",
    ),
    (
        {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]},
        {"router": {"replicas": 2}},
        "multi-replica router",
    ),
])
def test_selfcheck_make_reference_refuses_routed_or_blended_servers(tmp_path, monkeypatch, models_resp, caps_resp, match):
    def fake_call(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return models_resp
        if path == "/v1/capabilities":
            return caps_resp
        pytest.fail("must refuse routed/blended server before /v1/systemone")

    monkeypatch.setattr(selfcheck, "call", fake_call)
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match=match):
        selfcheck.make_reference("http://127.0.0.1:8000", str(out))
    assert not out.exists()


def test_selfcheck_make_reference_refuses_routed_answer_marker_and_allows_single_replica(tmp_path, monkeypatch):
    def _valid_answers(body):
        ans = {}
        for k, q in body["questions"].items():
            t = q["type"]
            if t == "noul":
                keys = ["true", "false"]
            elif t == "score" and isinstance(q["criteria"], list):
                keys = [str(i) for i in range(len(q["criteria"]))]
            else:
                keys = list(q["criteria"])
            ans[k] = {"type": t, "probabilities": {opt: 1.0 / len(keys) for opt in keys}}
        return ans

    # Routed/blended answer marker during collection -> refused
    def blended_reply(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        if path == "/v1/capabilities":
            return {}
        ans = _valid_answers(body)
        ans["unit"]["blend"] = {"models": ["m", "m2"], "weights": [0.5, 0.5]}
        return {"model": "m", "answers": ans}

    monkeypatch.setattr(selfcheck, "call", blended_reply)
    out_bad = tmp_path / "bad_ref.json"
    with pytest.raises(SystemExit, match="blend"):
        selfcheck.make_reference("http://127.0.0.1:8000", str(out_bad))
    assert not out_bad.exists()

    # Single-replica router with no blend/cascade/fallback/routes -> allowed
    def single_replica(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        if path == "/v1/capabilities":
            return {"router": {"replicas": 1, "blend_models": None, "cascade_levels": None, "fallback": False, "routes": []}}
        return {"model": "m", "answers": _valid_answers(body)}

    monkeypatch.setattr(selfcheck, "call", single_replica)
    out_ok = tmp_path / "ok_ref.json"
    selfcheck.make_reference("http://127.0.0.1:8000", str(out_ok))
    assert out_ok.is_file()


# -- 12. Calibration floor across kept-shipped None gap, bsource for kept custom buckets, media-only certified_on ----

def test_floor_monotonicity_across_kept_shipped_none_gap():
    entries = {
        "0.01": {"confidence": 0.90, "kept": "shipped"},
        "0.02": {"confidence": None, "kept": "shipped"},
        "0.05": {"confidence": 0.95, "kept": "shipped"},
    }
    moved = calibrate.floor(entries)
    assert moved == {"0.05"}
    assert entries["0.02"] == {"confidence": None, "kept": "shipped"}
    assert entries["0.05"]["confidence"] == 0.90
    assert entries["0.05"]["floored_from"] == "0.01"

    # A trailing kept-shipped None target still remains None and is never overwritten
    entries2 = {
        "0.01": {"confidence": 0.995, "kept": "shipped"},
        "0.05": {"confidence": None, "kept": "shipped"},
    }
    assert calibrate.floor(entries2) == set()
    assert entries2["0.05"] == {"confidence": None, "kept": "shipped"}

    # End-to-end through calibrate.fit with --keep-shipped
    shipped = {
        "temperature_per_prim": {"choice": 1.1, "noul": 1.4},
        "thresholds": {
            "0.01": {"confidence": 0.90, "per_type": {"noul": {"confidence": 0.90}}},
            "0.02": {"confidence": None, "per_type": {"noul": {"confidence": None}}},
            "0.05": {"confidence": 0.95, "per_type": {"noul": {"confidence": 0.95}}},
        },
    }
    rows = [
        dict(prim="choice", p=[0.95, 0.05], gold=0, group=g, family="f")
        for g in FIT_G[:80] + CERT_G[:30]
    ]
    cal, _ = calibrate.fit(rows, shipped, [0.01, 0.02, 0.05], min_per_type=20, keep=("noul",))
    pt = {k: cal["thresholds"][k]["per_type"]["noul"] for k in ("0.01", "0.02", "0.05")}
    assert pt["0.01"]["confidence"] == 0.90
    assert pt["0.02"]["confidence"] is None and "floored_from" not in pt["0.02"]
    assert pt["0.05"]["confidence"] == 0.90 and pt["0.05"]["floored_from"] == "0.01"


def test_fit_temps_bsource_kept_custom_buckets_reports_kept_source():
    shipped_T = {"choice": 1.4, "noul": 1.2}
    shipped_B = {"choice": {"2-2": 3.0, "3-10": 1.5}}
    # 0 choice FIT rows, few choice FIT rows (< min_blend), and many choice FIT rows (>= min_per_type)
    few = [dict(prim="choice", p=[0.9, 0.1], gold=0, group=g, family="f") for g in FIT_G[:3]]
    many = [dict(prim="choice", p=[0.9, 0.1], gold=0, group=g, family="f") for g in FIT_G[:40]]
    for fit_rows in ([], few, many):
        _, _, buckets, bsource = calibrate.fit_temps(
            fit_rows, shipped_T, shipped_B, min_per_type=20, fmt=2, keep=("choice",)
        )
        assert buckets["choice"] == {"2-2": 3.0, "3-10": 1.5}
        assert bsource["2-2"] == calibrate.KEPT_SOURCE
        assert bsource["3-10"] == calibrate.KEPT_SOURCE


def test_certified_on_media_only_rows_with_keep_shipped(tmp_path):
    assert calibrate._certified_on({"n_text_fit": 0, "n_text_cert": 0, "kept": ["noul"]}, "CALIBRATION.json") == (
        "kept from CALIBRATION.json (0 new single-decision rows)"
    )
    assert calibrate._certified_on({"n_text_fit": 0, "n_text_cert": 0, "kept": []}, "CALIBRATION.json") == (
        "none (0 single-decision FIT rows, 0 CERT rows)"
    )

    # End-to-end --from-rows with media-only single-decision rows + --keep-shipped noul
    base = {
        "prompt": 2,
        "engine": "bf16",
        "temperature_per_prim": {"noul": 1.2},
        "thresholds": {"0.05": {"confidence": 0.85, "per_type": {"noul": {"confidence": 0.85}}}},
        "fitted_on": {"model": "stub", "orders": 1, "layout": "canonical"},
    }
    base_p = tmp_path / "CALIBRATION.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")

    media_rows = [
        dict(prim="noul", p=[0.95, 0.05], gold=0, group=g, family="f", media=True)
        for g in FIT_G[:30] + CERT_G[:10]
    ]
    head = dict(basal_calibrate_rows=1, fmt=2, kind="eager", quant=None, model="stub", engine="eager",
                data="media.jsonl", requests=len(media_rows), baseline=str(base_p), orders=1, layout="canonical")
    rp = tmp_path / "media_rows.jsonl"
    rp.write_text("\n".join(json.dumps(x) for x in [head] + media_rows) + "\n", encoding="utf-8")

    out_kept = tmp_path / "out_kept.json"
    calibrate.main([str(rp), "--from-rows", "--out", str(out_kept), "--targets", "0.05",
                    "--keep-shipped", "noul"])
    cal_kept = json.loads(out_kept.read_text(encoding="utf-8"))
    assert cal_kept["certified_on"].startswith("kept from ")
    assert "0 new single-decision rows" in cal_kept["certified_on"]

    out_plain = tmp_path / "out_plain.json"
    calibrate.main([str(rp), "--from-rows", "--out", str(out_plain), "--targets", "0.05"])
    cal_plain = json.loads(out_plain.read_text(encoding="utf-8"))
    assert cal_plain["certified_on"] == "none (0 single-decision FIT rows, 0 CERT rows)"


# -- 13. basal-fold-temperature overflow/underflow checks and non-empty out protection ------------------------------

def test_fold_rescaled_and_checkpoint_reject_overflow_and_underflow_to_zero(tmp_path):
    # rescaled(): overflow & underflow-to-zero on temperature_per_prim, temperature_per_bucket, temperature_folded
    with pytest.raises(ValueError, match="overflows"):
        fold.rescaled({"temperature_per_prim": {"choice": 1e300}}, 1e-20)
    with pytest.raises(ValueError, match="underflows"):
        fold.rescaled({"temperature_per_prim": {"choice": 1e-300}}, 1e30)
    with pytest.raises(ValueError, match="overflows"):
        fold.rescaled({"temperature_per_prim": {"choice": 1.0}, "temperature_per_bucket": {"choice": {"2-10": 1e300}}}, 1e-20)
    with pytest.raises(ValueError, match="underflows"):
        fold.rescaled({"temperature_per_prim": {"choice": 1.0}, "temperature_per_bucket": {"choice": {"2-10": 1e-300}}}, 1e30)
    with pytest.raises(ValueError, match="overflows"):
        fold.rescaled({"temperature_per_prim": {"choice": 1.0}, "temperature_folded": 1e300}, 1e20)
    with pytest.raises(ValueError, match="underflows"):
        fold.rescaled({"temperature_per_prim": {"choice": 1.0}, "temperature_folded": 1e-300}, 1e-30)
    for bad_t in (0.0, -1.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            fold.rescaled({"temperature_per_prim": {"choice": 1.0}}, bad_t)

    # fold_checkpoint(): final_logit_softcapping and temperature_folded overflow & underflow-to-zero
    src = tmp_path / "llama_src"
    m = tiny_llama()
    m.save_pretrained(src)
    (src / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")

    # Softcap overflow (30.0 / 1e-308 -> inf) and underflow-to-zero (1e-300 / 1e30 -> 0.0)
    cfg_p = src / "config.json"
    orig_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_p.write_text(json.dumps({**orig_cfg, "final_logit_softcapping": 1e-300}), encoding="utf-8")
    out_u = tmp_path / "out_cap_underflow"
    with pytest.raises(ValueError, match="final_logit_softcapping"):
        fold.fold_checkpoint(src, out_u, 1e30)
    assert not out_u.exists()

    # Restore clean config, test basal.json temperature_folded overflow & underflow
    cfg_p.write_text(json.dumps(orig_cfg), encoding="utf-8")
    (src / "basal.json").write_text(json.dumps({"prompt": 2, "temperature_folded": 1e300}), encoding="utf-8")
    out_fo = tmp_path / "out_tf_overflow"
    with pytest.raises(ValueError, match="temperature_folded"):
        fold.fold_checkpoint(src, out_fo, 1e20)
    assert not out_fo.exists()

    (src / "basal.json").write_text(json.dumps({"prompt": 2, "temperature_folded": 1e-300}), encoding="utf-8")
    out_fu = tmp_path / "out_tf_underflow"
    with pytest.raises(ValueError, match="temperature_folded"):
        fold.fold_checkpoint(src, out_fu, 1e-30)
    assert not out_fu.exists()


def test_fold_checkpoint_refuses_non_empty_out_and_rolls_back_only_created(tmp_path, monkeypatch):
    src = tmp_path / "llama_src"
    m = tiny_llama()
    m.save_pretrained(src)
    (src / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (src / "README.md").write_text("hello", encoding="utf-8")

    # Non-empty out directory is refused BEFORE doing any work and pre-existing files stay intact
    non_empty = tmp_path / "existing_non_empty"
    non_empty.mkdir()
    sentinel = non_empty / "keep.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists and is not empty"):
        fold.fold_checkpoint(src, non_empty, 1.5)
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"
    assert [p.name for p in non_empty.iterdir()] == ["keep.txt"]

    # Partial failure in a pre-existing empty out cleans up only what fold_checkpoint created
    empty_out = tmp_path / "existing_empty"
    empty_out.mkdir()

    def boom(_src, _dst):
        raise RuntimeError("simulated copy failure")

    monkeypatch.setattr(fold.shutil, "copy2", boom)
    with pytest.raises(RuntimeError, match="simulated copy failure"):
        fold.fold_checkpoint(src, empty_out, 1.5)
    assert empty_out.is_dir() and list(empty_out.iterdir()) == []


# -- 14. Nested symlinks in basal-finetune overlap guard, norm underflow in basal-fold-temperature, think in selfcheck

def test_finetune_nested_symlinks_in_real_subdirs_refuse_base_and_handle_cycles(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=object, get_peft_model=object))
    base = tmp_path / "base_model"
    (base / "shards").mkdir(parents=True)
    (base / "shards" / "model-00001.safetensors").write_bytes(b"shard-01")
    (base / "a" / "b").mkdir(parents=True)
    (base / "a" / "b" / "deep.safetensors").write_bytes(b"deep-01")
    (base / "nested" / "weights").mkdir(parents=True)
    (base / "nested" / "weights" / "part.safetensors").write_bytes(b"nested-01")

    # Checkpoint whose `shards/` is a REAL directory containing a nested symlink into `base/shards/`
    # (no top-level symlinks into `base`).
    ckpt = tmp_path / "ckpt_nested"
    (ckpt / "shards").mkdir(parents=True)
    (ckpt / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    (ckpt / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (ckpt / "shards" / "model-00001.safetensors").symlink_to(base / "shards" / "model-00001.safetensors")

    data = Path(finetune.__file__).parent / "examples" / "labelled_tickets.jsonl"
    for bad_out in (base, base / "shards", base / "shards" / "sub", base / "sub", tmp_path):
        with pytest.raises(SystemExit, match="overlap"):
            finetune.main([str(data), "--model", str(ckpt), "--out", str(bad_out), "--force"])
    # Unrelated sibling output directory is allowed
    finetune._check_checkpoint_overlap(tmp_path / "out", ckpt)

    # Deeper nesting (depth 2) and nested symlinked directory also catch base root and subdirs
    ckpt_deep = tmp_path / "ckpt_deep"
    (ckpt_deep / "a" / "b").mkdir(parents=True)
    (ckpt_deep / "a" / "b" / "deep.safetensors").symlink_to(base / "a" / "b" / "deep.safetensors")
    (ckpt_deep / "nested").mkdir(parents=True)
    (ckpt_deep / "nested" / "weights").symlink_to(base / "nested" / "weights", target_is_directory=True)
    for bad_out in (base, base / "a", base / "a" / "b", base / "nested", base / "nested" / "weights", base / "other"):
        with pytest.raises(SystemExit, match="overlap"):
            finetune._check_checkpoint_overlap(bad_out, ckpt_deep)
    finetune._check_checkpoint_overlap(tmp_path / "out", ckpt_deep)

    # Chained relative nested symlink catches both intermediate checkpoint and final base
    ckpt_hop2 = tmp_path / "ckpt_hop2"
    (ckpt_hop2 / "shards").mkdir(parents=True)
    (ckpt_hop2 / "shards" / "model-00001.safetensors").symlink_to(
        Path("..") / ".." / "ckpt_nested" / "shards" / "model-00001.safetensors"
    )
    for bad_out in (ckpt, ckpt / "sub", ckpt / "shards", base, base / "sub", base / "shards", base / "shards" / "sub"):
        with pytest.raises(SystemExit, match="overlap"):
            finetune._check_checkpoint_overlap(bad_out, ckpt_hop2)
    finetune._check_checkpoint_overlap(tmp_path / "out", ckpt_hop2)

    # Plain non-attached model directory (real subdirs, no symlinks) allows sibling --out
    plain = tmp_path / "run" / "model"
    (plain / "shards").mkdir(parents=True)
    (plain / "shards" / "model-00001.safetensors").write_bytes(b"plain")
    finetune._check_checkpoint_overlap(tmp_path / "run" / "out", plain)

    # Cyclic directory and mutual symlinks never loop and do not false-positive on sibling --out
    cyclic = tmp_path / "cyclic_model"
    (cyclic / "sub").mkdir(parents=True)
    (cyclic / "loop_self").symlink_to(".")
    (cyclic / "sub" / "loop_up").symlink_to("..")
    (cyclic / "sub" / "loop_here").symlink_to(".")
    (cyclic / "sub" / "cyc_a").symlink_to("cyc_b")
    (cyclic / "sub" / "cyc_b").symlink_to("cyc_a")
    finetune._check_checkpoint_overlap(tmp_path / "out", cyclic)
    with pytest.raises(SystemExit, match="overlap"):
        finetune._check_checkpoint_overlap(cyclic / "sub", cyclic)

    # Base weights remain untouched
    assert (base / "shards" / "model-00001.safetensors").read_bytes() == b"shard-01"


def test_fold_norm_rejects_underflow_to_effective_zero_and_allows_normal_temperatures(tmp_path):
    # Normal realistic temperatures pass across fp16, bf16, and fp32 for both scale and offset norms
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        w_scale = torch.tensor([0.8, 1.0, 1.25], dtype=dtype)
        w_offset = torch.tensor([-0.1, 0.0, 0.2], dtype=dtype)
        for T in (0.5, 1.5, 2.0, 10.0):
            out_s = fold.folded_norm(w_scale, T, "scale")
            assert out_s.dtype == dtype and torch.isfinite(out_s).all() and (out_s != 0).all()
            out_o = fold.folded_norm(w_offset, T, "offset")
            assert out_o.dtype == dtype and torch.isfinite(out_o).all() and ((1.0 + out_o.float()) != 0).all()

    # Already-zero channel alongside healthy channels and empty tensor do not false-positive
    w_with_zero = torch.tensor([0.0, 1.0], dtype=torch.float16)
    assert fold.folded_norm(w_with_zero, 1.5, "scale")[0].item() == 0.0
    assert fold.folded_norm(torch.empty(0, dtype=torch.bfloat16), 1000.0, "offset").numel() == 0

    # Qwen3.5 bf16 offset norm at T=1000 underflows to effective zero (-1.0 -> 1 + (-1.0) == 0)
    with pytest.raises(ValueError, match=r"T=1000.*underflows.*bfloat16.*effective zero"):
        fold.folded_norm(torch.zeros(8, dtype=torch.bfloat16), 1000.0, "offset")
    # Partial channel collapse (one non-tiny channel collapses while another survives) is also rejected
    with pytest.raises(ValueError, match=r"T=1000.*underflows.*bfloat16.*effective zero"):
        fold.folded_norm(torch.tensor([0.0, 2.0], dtype=torch.bfloat16), 1000.0, "offset")
    # Llama fp16 scale norm at T=1e8 underflows to zero
    with pytest.raises(ValueError, match=r"T=1e\+08.*underflows.*float16.*effective zero"):
        fold.folded_norm(torch.ones(8, dtype=torch.float16), 1e8, "scale")
    # All-channel collapse of small non-zero channels is also rejected
    with pytest.raises(ValueError, match=r"underflows.*float16.*effective zero"):
        fold.folded_norm(torch.tensor([1e-6, 1e-6], dtype=torch.float16), 1e3, "scale")

    # End-to-end Qwen3.5 bf16 offset checkpoint fails BEFORE creating or writing into out
    qwen_src = tmp_path / "qwen35_bf16"
    qwen_src.mkdir()
    (qwen_src / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}), encoding="utf-8")
    (qwen_src / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")
    (qwen_src / "CALIBRATION.json").write_text(
        json.dumps({"prompt": 2, "temperature_per_prim": {"choice": 1.5}}), encoding="utf-8"
    )
    save_file({"model.norm.weight": torch.zeros(8, dtype=torch.bfloat16)}, str(qwen_src / "model.safetensors"))

    qwen_out = tmp_path / "qwen_out_new"
    with pytest.raises(ValueError, match="underflows"):
        fold.fold_checkpoint(qwen_src, qwen_out, 1000.0)
    assert not qwen_out.exists()

    qwen_empty = tmp_path / "qwen_out_empty"
    qwen_empty.mkdir()
    with pytest.raises(ValueError, match="underflows"):
        fold.main(["--model", str(qwen_src), "--out", str(qwen_empty), "--temperature", "1000"])
    assert list(qwen_empty.iterdir()) == []

    # End-to-end Llama fp16 checkpoint at T=1e8 fails BEFORE creating or writing into out
    llama_src = tmp_path / "llama_fp16"
    m = tiny_llama().to(torch.float16)
    with torch.no_grad():
        m.model.norm.weight.fill_(1.0)
    m.save_pretrained(llama_src)
    (llama_src / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")

    llama_out = tmp_path / "llama_out_new"
    with pytest.raises(ValueError, match="underflows"):
        fold.fold_checkpoint(llama_src, llama_out, 1e8)
    assert not llama_out.exists()

    llama_empty = tmp_path / "llama_out_empty"
    llama_empty.mkdir()
    with pytest.raises(ValueError, match="underflows"):
        fold.main(["--model", str(llama_src), "--out", str(llama_empty), "--temperature", "1e8"])
    assert list(llama_empty.iterdir()) == []


def _uniform_selfcheck_answers(body):
    ans = {}
    for k, q in body["questions"].items():
        t = q["type"]
        if t == "noul":
            keys = ["true", "false"]
        elif t == "score" and isinstance(q["criteria"], list):
            keys = [str(i) for i in range(len(q["criteria"]))]
        else:
            keys = list(q["criteria"])
        ans[k] = {"type": t, "probabilities": {opt: 1.0 / len(keys) for opt in keys}}
    return ans


def test_selfcheck_make_reference_live_think_stub_sends_think_off_and_rejects_reasoned(tmp_path):
    state = {"ignore_think_off": False, "seen_bodies": []}

    class ThinkStubHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send({"models": [{"name": "stub-think", "mode": "eager", "temperature_per_prim": {}}]})
            elif self.path == "/v1/capabilities":
                self._send({"router": None, "think": ["off", "auto", "force"]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/systemone":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            state["seen_bodies"].append(body)
            ans = _uniform_selfcheck_answers(body)
            think_active = state["ignore_think_off"] or body.get("think") != "off"
            if think_active:
                for a in ans.values():
                    a["meta"] = {"think": {"used": True, "tokens": 24}}
                    a["think"] = {"tokens": 24, "ms": 42.0, "no_think": {"probabilities": a["probabilities"]}}
                self._send({"model": "stub-think", "usage": {"think_questions": len(ans)}, "answers": ans})
            else:
                for idx, a in enumerate(ans.values()):
                    a["meta"] = {"think": {"used": False, "tokens": 0}}
                    if idx == 0:
                        a["think"] = {"skipped": "off"}
                self._send({"model": "stub-think", "usage": {"think_questions": 0}, "answers": ans})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ThinkStubHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. Server honoring think="off" (mimicking `basal-serve --no-calibration --think auto`): succeeds
        out_ok = tmp_path / "ref_ok.json"
        selfcheck.make_reference(url, str(out_ok))
        assert out_ok.is_file()
        assert len(state["seen_bodies"]) == len(selfcheck.build_requests())
        assert all(b.get("think") == "off" for b in state["seen_bodies"])
        saved = json.loads(out_ok.read_text(encoding="utf-8"))
        assert all("think" not in it for it in saved["items"])

        # 2. Server ignoring think="off" and returning reasoned probabilities: refused, file not written
        state["ignore_think_off"] = True
        state["seen_bodies"].clear()
        out_bad = tmp_path / "ref_bad.json"
        with pytest.raises(SystemExit, match="reasoned probabilities"):
            selfcheck.make_reference(url, str(out_bad))
        assert not out_bad.exists()
        assert len(state["seen_bodies"]) == 1 and state["seen_bodies"][0].get("think") == "off"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("mutate", [
    lambda res: res.setdefault("usage", {}).update({"think_questions": 1}),
    lambda res: res["answers"]["unit"].update({"meta": {"think": {"used": True, "tokens": 0}}}),
    lambda res: res["answers"]["unit"].update({"meta": {"think": True}}),
    lambda res: res["answers"]["unit"].update({"think": {"used": True}}),
    lambda res: res["answers"]["unit"].update({"think": {"no_think": {"probabilities": {"o0": 0.5}}}}),
    lambda res: res["answers"]["unit"].update({"think": {"tokens": 12}}),
    lambda res: res["answers"]["unit"].update({"think": {"text": "reasoning..."}}),
    lambda res: res["answers"]["unit"].update({"think": True}),
    lambda res: res["answers"]["unit"].update({"think": "step by step"}),
])
def test_selfcheck_make_reference_rejects_all_think_markers(tmp_path, monkeypatch, mutate):
    def fake_call(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        if path == "/v1/capabilities":
            return {"router": None}
        assert body.get("think") == "off"
        res = {"model": "m", "usage": {"think_questions": 0}, "answers": _uniform_selfcheck_answers(body)}
        mutate(res)
        return res

    monkeypatch.setattr(selfcheck, "call", fake_call)
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match="reasoned probabilities"):
        selfcheck.make_reference("http://127.0.0.1:8000", str(out))
    assert not out.exists()
