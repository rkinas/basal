"""Unit tests for tools/edge/parity_ref.py and tools/edge/compare.py."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.edge.compare import check_gate, compare_dumps, format_report, load_dump  # noqa: E402
from tools.edge.parity_ref import save_dump  # noqa: E402


def _make_dump(tmp_path, name, probs_list, hiddens=None, golds=None, slices=None, groups=None, two_ways=None):
    n = len(probs_list)
    items = []
    logits_all = []
    probs_all = []
    for i, p in enumerate(probs_list):
        p_arr = np.asarray(p, dtype=np.float32)
        items.append({
            "id": f"item-{i}",
            "group": groups[i] if groups else f"grp-{i // 2}",
            "slice": slices[i] if slices else ("slice_a" if i % 2 == 0 else "slice_b"),
            "question_type": "choice",
            "token_ids": [2, 10, 20 + i],
            "code_ids": list(range(100, 100 + len(p))),
            "gold": golds[i] if golds is not None else 0,
        })
        logits_all.append(np.log(np.clip(p_arr, 1e-6, 1.0)).astype(np.float32))
        probs_all.append(p_arr)
    tw = two_ways if two_ways is not None else [True] * n
    h = np.asarray(hiddens, dtype=np.float32) if hiddens is not None else None
    out = tmp_path / name
    save_dump(out, {"model": "test", "dtype": "float32"}, items, h, logits_all, probs_all, tw)
    return out


def test_identical_dumps_and_roundtrip(tmp_path):
    probs = [[0.9, 0.1], [0.55, 0.45], [0.1, 0.2, 0.7], [0.8, 0.1, 0.1]]
    h = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, 1.0, 0.0]]
    golds = [0, 0, 2, 0]
    d1 = _make_dump(tmp_path, "ref", probs, hiddens=h, golds=golds)
    d2 = _make_dump(tmp_path, "cand", probs, hiddens=h, golds=golds)

    r = load_dump(d1)
    z = np.load(d1 / "tensors.npz")
    assert z["token_lens"].tolist() == [3, 3, 3, 3]
    assert z["token_offsets"].tolist() == [0, 3, 6, 9, 12]
    assert z["token_ids_packed"][:3].tolist() == [2, 10, 20]
    assert z["code_offsets"].tolist() == [0, 2, 4, 7, 10]
    c = load_dump(d2 / "manifest.jsonl")  # verify loading from .jsonl path as well
    rep = compare_dumps(r, c, n_boot=200, seed=0)
    ov = rep["overall"]
    assert ov["n"] == 4
    assert ov["n_margin"] == 3  # 0.55 vs 0.45 has margin 0.10 < 0.2
    assert ov["same_top_all"] == 1.0
    assert ov["same_top_margin"] == 1.0
    assert ov["mean_dp"] == pytest.approx(0.0, abs=1e-7)
    assert ov["max_dp"] == pytest.approx(0.0, abs=1e-7)
    assert ov["hidden_cosine"]["mean"] == pytest.approx(1.0, abs=1e-6)
    assert ov["hidden_cosine"]["min"] == pytest.approx(1.0, abs=1e-6)
    assert ov["accuracy"]["acc_ref"] == 1.0
    assert ov["accuracy"]["acc_cand"] == 1.0
    assert ov["accuracy"]["delta"] == 0.0
    assert check_gate(rep, "runtime") == (True, [])
    assert check_gate(rep, "quant") == (True, [])
    txt = format_report(rep)
    assert "slice_a" in txt and "slice_b" in txt


def test_perturbation_margin_and_gates(tmp_path):
    ref_p = [[0.90, 0.10], [0.52, 0.48], [0.10, 0.85, 0.05], [0.70, 0.30]]
    # Flip the near-tie (margin 0.04 < 0.2), keep all high-margin items identical.
    cand_p = [[0.89, 0.11], [0.49, 0.51], [0.10, 0.85, 0.05], [0.70, 0.30]]
    h_ref = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    h_cand = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    golds = [0, 0, 1, 0]
    d_ref = _make_dump(tmp_path, "ref", ref_p, hiddens=h_ref, golds=golds)
    d_cand = _make_dump(tmp_path, "cand", cand_p, hiddens=h_cand, golds=golds)

    rep = compare_dumps(load_dump(d_ref), load_dump(d_cand), n_boot=200, seed=1)
    ov = rep["overall"]
    assert ov["same_top_all"] == pytest.approx(0.75)
    assert ov["same_top_margin"] == pytest.approx(1.0)
    assert ov["max_dp"] == pytest.approx(0.03, abs=1e-5)
    assert ov["accuracy"]["acc_ref"] == 1.0
    assert ov["accuracy"]["acc_cand"] == 0.75
    assert ov["accuracy"]["delta"] == pytest.approx(-0.25)

    ok_rt, fails_rt = check_gate(rep, "runtime")
    assert not ok_rt and len(fails_rt) >= 2
    ok_q, fails_q = check_gate(rep, "quant")
    assert not ok_q and any("same_top_all" in f for f in fails_q)


def test_no_hidden_and_nan_handling(tmp_path):
    ref_p = [[0.8, 0.2], [0.3, 0.7]]
    cand_p = [[0.8, 0.2], [float("nan"), 0.7]]
    d_ref = _make_dump(tmp_path, "ref", ref_p, hiddens=None, golds=[0, 1])
    d_cand = _make_dump(tmp_path, "cand", cand_p, hiddens=None, golds=[0, 1])

    rep = compare_dumps(load_dump(d_ref), load_dump(d_cand), n_boot=100, seed=0)
    assert rep["overall"]["hidden_cosine"] is None
    assert rep["overall"]["same_top_all"] == 0.5
    assert rep["overall"]["max_dp"] == 1.0


def test_compare_cli_json(tmp_path):
    probs = [[0.8, 0.2], [0.1, 0.9]]
    h = [[1.0, 2.0], [3.0, 4.0]]
    d1 = _make_dump(tmp_path, "r", probs, hiddens=h, golds=[0, 1], two_ways=[True, False])
    d2 = _make_dump(tmp_path, "c", probs, hiddens=h, golds=[0, 1], two_ways=[True, False])
    out_json = tmp_path / "rep.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/edge/compare.py"), str(d1), str(d2), "--json", str(out_json), "--gate", "runtime"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "GATE (runtime): PASS" in proc.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["overall"]["same_top_all"] == 1.0
    assert data["one_way_only"]["n"] == 1
