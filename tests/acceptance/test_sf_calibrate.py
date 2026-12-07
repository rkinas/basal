"""Acceptance tests, written from the third review's descriptions alone: basal-calibrate's conformal levels and
multi-only data, the GGUF export's temperatures and LM Studio template, and basal-feedback's unlabelled answers."""
import json
import sys
import time

import numpy as np
import pytest

SHIPPED = {"temperature_per_prim": {"choice": 1.04, "noul": 1.56, "score": 1.33},
           "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9},
                                                                    "noul": {"confidence": 0.6}}}}}


def _within(seconds, fn, *args):
    """fn(*args), stopped with TimeoutError once it has run `seconds` (a trace function checks the clock on every line
    of Python it runs), so a pure-Python loop that would run for minutes leaves nothing running behind the test."""
    deadline, before = time.monotonic() + seconds, sys.gettrace()

    def tracer(frame, event, arg):
        if time.monotonic() > deadline:
            raise TimeoutError(f"still running after {seconds} s")
        return tracer
    sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        sys.settrace(before)


# ------------------------------------------------------------------------------------- SF-H-16.1 conformal k = 0, hang

def test_sf_h_16_1__conformal_p_min_tiny_level_takes_the_largest_not_the_smallest():
    """conformal_p_min at a level where (n + 1) * level rounds to 0: k is at least 1, so p_min is the largest p(gold)."""
    from basal.calibrate import conformal_p_min
    assert conformal_p_min([0.9, 0.5, 0.1], 1e-10) == 0.9


def test_sf_h_16_1__conformal_p_min_of_no_decisions_is_none():
    """conformal_p_min([], tiny level) gives None (the set is every option) instead of an IndexError."""
    from basal.calibrate import conformal_p_min
    assert conformal_p_min([], 1e-10) is None


def test_sf_h_16_1__conformal_needed_near_one_does_not_hang():
    """conformal_needed(1 - 1e-9) returns at once (not a 10^9-step Python loop), and its answer is the fewest n."""
    from basal.calibrate import conformal_needed
    level = 1 - 1e-9
    n = _within(2.0, conformal_needed, level)

    from decimal import Decimal
    num, den = Decimal(str(level)).as_integer_ratio()

    def gives(m):
        return ((m + 1) * num + den - 1) // den <= m
    assert gives(n) and not gives(n - 1)


@pytest.mark.parametrize("level", ["1e-10", "0.9999999999"])
def test_sf_h_16_1__conformal_flag_is_bounded(level, tmp_path):
    """--conformal 1e-10 or 0.9999999999 is refused before any readout (the reviewer's bound: 1e-6 .. 1 - 1e-6)."""
    from basal.calibrate import main
    with pytest.raises(SystemExit, match="--conformal"):
        main([str(tmp_path / "rows.jsonl"), "--from-rows", "--conformal", level, "--out", str(tmp_path / "c.json")])


# ----------------------------------------------------------------------------------- SF-H-16.2 multi-only calibration

def _multi_rows(n=120):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        p = rng.uniform(0.01, 0.15, 3)
        j = int(rng.integers(0, 3))
        p[j] = rng.uniform(0.55, 0.99)
        out.append(dict(prim="multi", p=[float(x) for x in p], gold=[j], keys=["a", "b", "g"], group=f"m{i}",
                        family="m", set=dict(id="ls", objective="threshold", threshold=0.5, min=None, max=None,
                                             exclusive=[], fallback="g")))
    return out


def test_sf_h_16_2__multi_only_rows_keep_the_shipped_single_decision_thresholds(tmp_path):
    """A refit on rows that are all multi questions keeps the compared file's choice / noul thresholds and
    temperatures instead of writing "per_type": {} for every target."""
    from basal.calibrate import main
    from basal.server import certified
    baseline, data, out = tmp_path / "shipped.json", tmp_path / "rows.jsonl", tmp_path / "cal.json"
    baseline.write_text(json.dumps(SHIPPED), encoding="utf-8")
    head = dict(basal_calibrate_rows=1, fmt=1, kind="eager", quant=None, model="stub", engine="eager",
                data="labels.jsonl", requests=120, baseline=str(baseline), orders=None)
    data.write_text("".join(json.dumps(x) + "\n" for x in [head] + _multi_rows()), encoding="utf-8")
    main([str(data), "--from-rows", "--targets", "0.05", "--out", str(out)])
    cal = json.loads(out.read_text(encoding="utf-8"))
    assert certified(cal, 0.05, "choice") == 0.9 and certified(cal, 0.05, "noul") == 0.6
    assert cal["temperature_per_prim"] == SHIPPED["temperature_per_prim"]


# ------------------------------------------------------------------------------- SF-H-17.1 GGUF export temperatures

CAL_2 = {"prompt": 2, "temperature_per_prim": {"choice": 1.4983, "noul": 2.9113, "score": 2.4481}}


def test_sf_h_17_1__two_orders_recorded_in_fitted_on_are_refused():
    """A calibration whose fitted_on says orders 2 (where basal-calibrate records it) is refused for llama.cpp."""
    from basal.gguf_export import systemone_temperatures
    with pytest.raises(ValueError):
        systemone_temperatures(dict(CAL_2, fitted_on={"orders": 2, "data": "x.jsonl"}))


def test_sf_h_17_1__non_canonical_layout_recorded_in_fitted_on_is_refused():
    """A calibration fitted in another layout (fitted_on.layout) is refused for the canonical llama.cpp template."""
    from basal.gguf_export import systemone_temperatures
    with pytest.raises(ValueError):
        systemone_temperatures(dict(CAL_2, fitted_on={"orders": 1, "layout": "qfirst", "data": "x.jsonl"}))


# ------------------------------------------------------------------------------------ SF-L-04 LM Studio 1-key options

def test_sf_l_04__one_key_value_and_label_objects_render_as_their_keys():
    """LM Studio's /v1/decisions without descriptions ({"value": "approve"}, {"label": "low"}) renders as basal's
    prompt for those keys without descriptions, not as JSON objects."""
    from basal import gguf_export as G
    from tests.test_systemone_gguf import Tok, basal_prompt
    tok, st = Tok(), "Klient prosi o zwrot."
    t = G.systemone_template(*G.chat_frame(tok))
    oa = {"type": "choice", "instructions": "Decyzja?", "criteria": {"0": {"value": "approve"}, "1": {"value": "deny"}}}
    so = {"type": "choice", "instructions": "Decyzja?", "criteria": {"approve": None, "deny": None}}
    assert G.render_systemone(t, st, oa) == basal_prompt(tok, st, so)
    oa = {"type": "score", "instructions": "How urgent?", "criteria": [{"label": "low"}, {"label": "high"}]}
    so = {"type": "score", "instructions": "How urgent?", "criteria": {"low": None, "high": None}}
    assert G.render_systemone(t, st, oa) == basal_prompt(tok, st, so)


# --------------------------------------------------------------------------------- SF-M-06.7 feedback null labels

SERVING = {"model": "m", "revision": "r1", "adapter": None, "mode": "eager", "layout": "canonical", "orders": 2,
           "calibration_sha256": "abc"}
Q = {"late": {"type": "noul", "instructions": "Late?"}}


def _line(rid, sha, own_id=None):
    return {"ts": 1.0, "model": "m", "request_sha256": sha, "reviewed": None, "answers": {}, "request_id": rid,
            "id": own_id, "serving": SERVING, "review_sample": {"p": 0.5, "in": True},
            "request": {"state": f"state {sha}", "questions": Q, **({"id": own_id} if own_id else {})}}


def _files(tmp_path, log, labels):
    lp, bp = tmp_path / "log.jsonl", tmp_path / "labels.jsonl"
    lp.write_text("".join(json.dumps(x) + "\n" for x in log), encoding="utf-8")
    bp.write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    return lp, bp


def test_sf_m_06_7__unlabelled_null_does_not_conflict_with_a_label_same_id(tmp_path):
    """One reviewer leaves q1 unlabelled (null), another labels it "yes" under the same id: the label is kept."""
    from basal import feedback as F
    labels = [{"id": "r1", "gold": {"late": None}}, {"id": "r1", "gold": {"late": "yes"}}]
    out, rep = F.join(*_files(tmp_path, [_line("r1", "a")], labels))
    assert rep["conflicts"] == []
    assert [{q: v["gold"] for q, v in r["questions"].items()} for r in out] == [{"late": "yes"}]


def test_sf_m_06_7__unlabelled_null_does_not_conflict_with_a_label_two_ids(tmp_path):
    """The null and the "yes" come under the request's two ids (request id, body id): the label is kept."""
    from basal import feedback as F
    labels = [{"id": "http-1", "gold": {"late": None}}, {"id": "body-1", "gold": {"late": "yes"}}]
    out, rep = F.join(*_files(tmp_path, [_line("http-1", "a", own_id="body-1")], labels))
    assert rep["conflicts"] == []
    assert [{q: v["gold"] for q, v in r["questions"].items()} for r in out] == [{"late": "yes"}]
