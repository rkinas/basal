"""Guard tests for shipped edge/quantized calibration metadata hygiene."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    path = ROOT / "tools" / "edge" / "apply_shipped_bound.py"
    spec = importlib.util.spec_from_file_location("apply_shipped_bound", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _sample_ship_cal(certified_on="CERT split of fitted_on.data (30% by group)"):
    return {
        "prompt": 2,
        "engine": "edge",
        "fitted_on": {
            "date": "2026-12-14",
            "model": "basal-omni-2.0-nano",
            "engine": "edge --gguf basal-omni-2.0-nano-edge-Q8.gguf --edge-device cuda",
            "split": "FIT 70% / CERT 30% by group",
            "tool": "basal-calibrate 3.0.6",
            "model_content": "c618bb9ba7f44e90",
            "orders": 1,
        },
        "certified_on": certified_on,
        "temperature_per_prim": {"choice": 1.12, "noul": 1.19, "score": 1.48},
        "temperature_per_bucket": {"choice": {"2-10": 1.09, "11-26": 1.37, "27-255": 1.11}},
        "thresholds": {
            "0.01": {
                "method": "bound-controlled (one-sided 95% Clopper-Pearson on FIT)",
                "per_type": {"choice": {"confidence": 0.99}, "noul": {"confidence": 0.98}},
            },
            "0.05": {
                "method": "bound-controlled (one-sided 95% Clopper-Pearson on FIT)",
                "per_type": {"choice": {"confidence": 0.90}, "score": {"confidence": 0.95}},
            },
        },
        "gates": {
            "automated_at": {"0.01": 0.4, "0.05": 0.7},
            "automated_error": {"0.01": 0.006, "0.05": 0.043},
        },
    }


def test_apply_shipped_bound_normalizes_certified_on_and_preserves_internal(tmp_path):
    mod = _load_module()
    raw_cert = "FIT split (1234 rows), validated on CERT split of fitted_on.data (30% by group; 567 rows)"
    cal = _sample_ship_cal(certified_on=raw_cert)
    ref = _sample_ship_cal()
    del ref["thresholds"]["0.05"]["per_type"]["score"]

    inp = tmp_path / "in.json"
    ref_p = tmp_path / "ref.json"
    out = tmp_path / "out.json"
    internal = tmp_path / "out.internal.json"
    inp.write_text(json.dumps(cal), encoding="utf-8")
    ref_p.write_text(json.dumps(ref), encoding="utf-8")
    internal.write_text(json.dumps(cal), encoding="utf-8")

    rc = mod.main([
        "--reference", str(ref_p),
        "--in", str(inp),
        "--out", str(out),
        "--internal", str(internal),
    ])
    assert rc == 0

    shipped = json.loads(out.read_text(encoding="utf-8"))
    assert shipped["certified_on"] == mod.CANONICAL_CERTIFIED_ON
    assert "score" not in shipped["thresholds"]["0.05"]["per_type"]
    assert "0.05" not in shipped["gates"]["automated_at"]
    assert "0.05" not in shipped["gates"]["automated_error"]
    assert mod.check_ship_cal(shipped, str(out)) == []

    # Internal copy retains full row-count certified_on string and records carryover provenance
    internal_data = json.loads(internal.read_text(encoding="utf-8"))
    assert internal_data["certified_on"] == raw_cert
    assert internal_data["shipped_bound_carryover"]["withdrawn"] == [
        {"target": "0.05", "type": "score", "confidence": 0.95}
    ]


def test_check_ship_cal_fails_when_certified_on_differs():
    mod = _load_module()
    assert mod.check_ship_cal(_sample_ship_cal(), "clean.json") == []

    bad_counts = _sample_ship_cal(
        certified_on="FIT split (1234 rows), validated on CERT split of fitted_on.data (30% by group; 567 rows)"
    )
    probs = mod.check_ship_cal(bad_counts, "dirty.json")
    assert any("certified_on=" in p for p in probs)
    assert any("3+ consecutive digits" in p for p in probs)

    bad_other = _sample_ship_cal(certified_on="CERT split (30%)")
    probs = mod.check_ship_cal(bad_other, "wrong.json")
    assert any("certified_on=" in p for p in probs)


def test_check_ship_cal_catches_leaked_digits_and_words_but_allows_exempt_fields():
    mod = _load_module()
    cal = _sample_ship_cal()
    cal["fitted_on"]["model_content"] = "1234567890abcdef"
    cal["fitted_on"]["model_weights"] = "9999999999abcdef"
    cal["fitted_on"]["date"] = "2026-12-14"
    cal["fitted_on"]["tool"] = "basal-calibrate 3.0.7"
    assert mod.check_ship_cal(cal, "exempt.json") == []

    leaked = _sample_ship_cal()
    leaked["fitted_on"]["data"] = "cal_requests.jsonl"
    probs = mod.check_ship_cal(leaked, "leaked.json")
    assert any("forbidden token" in p for p in probs)

    leaked_num = _sample_ship_cal()
    leaked_num["fitted_on"]["note"] = "9999 items"
    probs = mod.check_ship_cal(leaked_num, "leaked_num.json")
    assert any("3+ consecutive digits" in p for p in probs)


def test_cli_check_mode(tmp_path):
    mod = _load_module()
    clean = tmp_path / "CALIBRATION.edge.test.json"
    clean.write_text(json.dumps(_sample_ship_cal()), encoding="utf-8")
    assert mod.main(["--check", str(tmp_path)]) == 0

    dirty = tmp_path / "CALIBRATION.edge.bad.json"
    dirty.write_text(
        json.dumps(_sample_ship_cal(certified_on="FIT split (1234 rows)")),
        encoding="utf-8",
    )
    assert mod.main(["--check", str(tmp_path)]) == 1
