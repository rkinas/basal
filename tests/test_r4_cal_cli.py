"""Regression tests for calibration, feedback, batch run, verification CLIs, finetune/export/adapter/viz/mcp, and
release-text checks."""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch

from basal import (
    adapter,
    agree,
    attach,
    calibrate,
    feedback,
    finetune,
    gguf_export,
    identity,
    loadtest,
    mcp_server,
    run as run_mod,
    selfcheck,
    synth,
    viz,
)
from basal.prompt import RequestError
from scripts import check_release_text as crt

FIT_G = [g for g in (f"fg-{i}" for i in range(6000)) if not calibrate.is_cert(g)]
CERT_G = [g for g in (f"cg-{i}" for i in range(6000)) if calibrate.is_cert(g)]


# -- Calibration: per-level grouped Kish design effect ---------------------------------------------------------------

def test_per_level_kish_deff_uses_accepted_set_not_all_fit():
    """High-confidence decisions from 100 distinct groups (deff 1 at the top) plus 400 low-confidence decisions
    packed into 2 groups (overall deff > 100): the top level accepts 100 independent decisions and certifies 5%,
    while using the whole-FIT deff discounted the top level by >100x and certified nothing."""
    top_cs = [(0.99, True) for _ in range(100)]
    top_g = [FIT_G[i] for i in range(100)]
    tail_cs = [(0.55, False) for _ in range(400)]
    tail_g = [FIT_G[100 + (i // 200)] for i in range(400)]
    cs = top_cs + tail_cs
    groups = top_g + tail_g
    # Whole-FIT deff is huge (>100), so top 100 gets crushed if whole-FIT deff is used
    assert calibrate.design_effect_of(groups) > 100
    assert calibrate.threshold(cs, 0.05, groups=groups) == 0.99
    # Also through per_type_thresholds and fit_tasks
    rows = [dict(prim="noul", p=[c, 1 - c] if ok else [1 - c, c], gold=0 if ok else 0, group=g, family="f",
                 keys=["true", "false"])
            for (c, ok), g in zip(cs, groups)]
    # Fix rows so top_cs are correct (gold=0, p=[0.99, 0.01]) and tail_cs are wrong (gold=1, p=[0.55, 0.45])
    rows = ([dict(prim="noul", p=[0.99, 0.01], gold=0, group=g, family="f", keys=["true", "false"]) for g in top_g]
            + [dict(prim="noul", p=[0.55, 0.45], gold=1, group=g, family="f", keys=["true", "false"]) for g in tail_g]
            + [dict(prim="noul", p=[0.99, 0.01], gold=0, group=CERT_G[i], family="f", keys=["true", "false"])
               for i in range(60)])
    cal, _ = calibrate.fit(rows, {"temperature_per_prim": {"noul": 1.0}}, [0.05], min_per_type=10 ** 9, min_blend=0)
    assert cal["thresholds"]["0.05"]["per_type"]["noul"]["confidence"] is not None

    task_rows = ([dict(task="verify", group=g, c=0.99, ok=True) for g in top_g]
                 + [dict(task="verify", group=g, c=0.55, ok=False) for g in tail_g]
                 + [dict(task="verify", group=CERT_G[i], c=0.99, ok=True) for i in range(60)])
    t_thr, _ = calibrate.fit_tasks(task_rows, [0.05])
    assert t_thr["verify"]["0.05"] == 0.99


def test_per_level_kish_deff_is_monotone_in_errors():
    """Adding one more error never certifies more decisions under per-level Kish deff."""
    rng = np.random.default_rng(42)
    groups = [f"d{i // 4}" for i in range(600)]
    conf = rng.uniform(0.5, 1.0, 600).round(4).tolist()
    for risk in (0.01, 0.05):
        ok = [True] * 600
        prev = None
        for idx in rng.permutation(600)[:30].tolist():
            ok[idx] = False
            t = calibrate.threshold(list(zip(conf, ok)), risk, groups=groups)
            acc = 0 if t is None else sum(c >= t for c in conf)
            assert prev is None or acc <= prev
            prev = acc


def test_per_level_kish_deff_cert_veto_and_kept_entry_use_accepted_cert_deff():
    """CERT veto uses the Kish deff of the accepted CERT set, not the full CERT set: if accepted CERT errors come
    from 200 distinct groups (deff 1) while rejected CERT decisions sit in 1 giant group of 2000 (overall CERT deff
    ~1600), the veto must still refute a bad threshold."""
    cf = [(0.99, True)] * 100
    gf = FIT_G[:100]
    # Accepted CERT: 80 distinct groups with 20% error (clearly refutes 5%)
    cc = [(0.99, i >= 16) for i in range(80)] + [(0.51, True)] * 2000
    gc = CERT_G[:80] + [CERT_G[80]] * 2000
    entry, _ = calibrate.certify(cf, cc, 0.05, deff=1.0, deff_c=calibrate.design_effect_of(gc),
                                 groups_f=gf, groups_c=gc)
    assert entry["confidence"] is None and entry["refuted"] == 0.99
    # kept_entry too: accepted FIT+CERT are all distinct groups with high error, rejected tail is one giant group
    kept = calibrate.kept_entry(
        [(0.99, i >= 15) for i in range(60)] + [(0.51, True)] * 1000,
        [(0.99, i >= 15) for i in range(60)] + [(0.51, True)] * 1000,
        0.99, 0.05,
        deff_all=calibrate.design_effect_of(FIT_G[:60] + [FIT_G[60]] * 1000 + CERT_G[:60] + [CERT_G[60]] * 1000),
        groups_f=FIT_G[:60] + [FIT_G[60]] * 1000,
        groups_c=CERT_G[:60] + [CERT_G[60]] * 1000,
    )
    assert kept["confidence"] is None and kept["refuted"] == 0.99


# -- Calibration: group-level split conformal ------------------------------------------------------------------------

def test_conformal_is_group_level_using_worst_score_and_group_count():
    """Grouped CERT decisions: 30 decisions in only 3 CERT groups cannot satisfy coverage 0.9 (needs >= 9 groups);
    with 10 CERT groups, p_min is the ceil((10 + 1) * 0.9) = 10th largest group min p(gold)."""
    # 3 CERT groups x 10 decisions = 30 decisions (< 9 groups) -> p_min must be None for 0.9
    few_groups = ([dict(prim="choice", p=[0.9, 0.1], gold=0, group=FIT_G[i], family="f", keys=["a", "b"])
                   for i in range(20)]
                  + [dict(prim="choice", p=[0.9, 0.1], gold=0, group=CERT_G[g], family="f", keys=["a", "b"])
                     for g in range(3) for _ in range(10)])
    cal, _ = calibrate.fit(few_groups, {"temperature_per_prim": {"choice": 1.0}}, [0.05],
                           min_per_type=10 ** 9, min_blend=0, conformal=[0.9])
    e = cal["conformal"]["levels"]["0.9"]["per_type"]["choice"]
    assert e["p_min"] is None and e["n_groups"] == 3 and "groups" in e["reason"]

    # 10 CERT groups, each with one high p(gold)=0.95 and one lower p(gold)=0.1*(g+1) (for g=0..8) and 0.99 (g=9)
    # Group mins are [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95] -> sorted desc, k=ceil(11*0.9)=10 -> 0.1
    p_gold, groups = [], []
    for g in range(10):
        low = 0.95 if g == 9 else round(0.1 * (g + 1), 4)
        p_gold.extend([0.99, low])
        groups.extend([f"g{g}", f"g{g}"])
    assert calibrate.conformal_p_min(p_gold, 0.9, groups=groups) == pytest.approx(0.1)


# -- Calibration: sample_size deff, pooled deff_c, chained floor, kept_whole preservation ----------------------------

def test_sample_size_discounts_by_fit_design_effect():
    """600 FIT decisions in 60 groups (deff 10 -> worth 60 independent): cannot certify 1% (needs 299) or even 5% if
    worth < 59."""
    decisions = [dict(prim="noul", group=FIT_G[i // 10]) for i in range(500)]  # 50 FIT groups x 10 = 500 -> worth 50
    warns = calibrate.sample_size(decisions, [], [0.05])
    assert len(warns) == 1 and "deff 10.00" in warns[0] and "worth 50 independent" in warns[0]


def test_pooled_certify_and_gate_use_cert_deff():
    """Pooled CERT upper95 in thresholds[risk] reflects CERT group clustering (deff_c), not naive ungrouped count."""
    # 100 distinct FIT groups (certifies 5% at 0.99), CERT has 100 decisions in 10 groups of 10 (deff_c = 10 -> n_eff=10)
    rows = ([dict(prim="noul", p=[0.99, 0.01], gold=0, group=FIT_G[i], family="f", keys=["true", "false"])
             for i in range(100)]
            + [dict(prim="noul", p=[0.99, 0.01], gold=0, group=CERT_G[i // 10], family="f", keys=["true", "false"])
               for i in range(100)])
    cal, rep = calibrate.fit(rows, {"temperature_per_prim": {"noul": 1.0}}, [0.05], min_per_type=10 ** 9, min_blend=0)
    # 0 errors in 10 effective CERT decisions -> cp_upper(0, 10) ~ 0.2589, whereas ungrouped cp_upper(0, 100) ~ 0.0295
    assert cal["thresholds"]["0.05"]["cert_upper95"] > 0.20
    assert rep["targets"][0.05]["fitted_cert"]["upper95"] > 0.20


def test_chained_floor_preserves_original_source():
    entries = {
        "0.01": dict(confidence=0.9, fit_error=0.0),
        "0.05": dict(confidence=None, reason="stopped"),
        "0.1": dict(confidence=0.95),
    }
    assert calibrate.floor(entries) == {"0.05", "0.1"}
    assert entries["0.05"]["floored_from"] == "0.01"
    assert entries["0.1"]["floored_from"] == "0.01"


def test_kept_whole_multi_only_preserves_conformal_gates_untouched_multi_and_refit_tasks(tmp_path):
    """A multi-only fit/refit keeps baseline's thresholds, conformal, gates, untouched multi label sets, and
    task_thresholds."""
    base = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.3, "noul": 1.2, "score": 1.1},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"noul": {"confidence": 0.85}}}},
        "conformal": {"method": "split", "levels": {"0.9": {"per_type": {"choice": {"p_min": 0.2}}}}},
        "gates": {"ece_lofo": {"noul": {"mean": 0.04}}, "automated_at": {"0.05": 0.7}},
        "multi": {"existing_set": {"fallback": "other", "fallback_threshold": 0.3}},
        "task_thresholds": {"verify": {"0.05": 0.92}},
    }
    new_sets = [
        dict(prim="multi", p=[0.9, 0.1], gold=[0], group=(FIT_G[i] if i < 60 else CERT_G[i - 60]), family="f",
             keys=["a", "other"], set=dict(id="new_set", objective="threshold", threshold=0.5, min=0, max=None,
                                           exclusive=[], fallback="other"))
        for i in range(90)
    ]
    cal, rep = calibrate.fit(new_sets, base, [0.05], min_per_type=1, min_per_set=10)
    assert rep["kept_whole"] is True
    assert cal["conformal"] == base["conformal"]
    assert cal["gates"] == base["gates"]
    assert "existing_set" in cal["multi"] and "new_set" in cal["multi"]

    # Also through --from-rows refit() preserving task_thresholds
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    head = dict(basal_calibrate_rows=1, fmt=1, kind="eager", quant=None, model="stub", engine="eager",
                data="multi.jsonl", requests=len(new_sets), baseline=str(base_path), orders=1, layout="canonical")
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(x) for x in [head] + new_sets) + "\n", encoding="utf-8")
    out_path = tmp_path / "out.json"
    calibrate.main([str(rows_path), "--from-rows", "--out", str(out_path), "--targets", "0.05", "--min-per-set", "10"])
    refit_cal = json.loads(out_path.read_text(encoding="utf-8"))
    assert refit_cal["task_thresholds"] == base["task_thresholds"]
    assert refit_cal["conformal"] == base["conformal"]
    assert refit_cal["gates"] == base["gates"]
    assert "existing_set" in refit_cal["multi"] and "new_set" in refit_cal["multi"]


# -- Calibration: media decisions for temperatures only, canonical JSON keys, feedback fixes -------------------------

def test_media_decisions_fit_temperatures_only_not_thresholds_or_conformal(tmp_path):
    """Media rows contribute to temperature fitting and fitted_on.media_decisions, but never enter text-only
    thresholds or conformal sets."""
    # 100 media FIT rows (perfect, p=[0.99, 0.01]) + 30 media CERT rows, NO text rows -> cannot certify text thresholds
    media_rows = (
        [dict(prim="noul", p=[0.99, 0.01], gold=0, group=FIT_G[i], family="f", keys=["true", "false"], media=True)
         for i in range(100)]
        + [dict(prim="noul", p=[0.99, 0.01], gold=0, group=CERT_G[i], family="f", keys=["true", "false"], media=True)
           for i in range(30)]
    )
    cal, rep = calibrate.fit(media_rows, {}, [0.05], min_per_type=20, conformal=[0.9])
    assert "noul" in cal["temperature_per_prim"]  # temperature was fitted on media
    assert cal["thresholds"]["0.05"]["per_type"] == {}  # no text thresholds certified from media
    assert cal["conformal"]["levels"]["0.9"]["per_type"] == {}  # no conformal set fitted from media
    assert rep["media_decisions"] == 130

    # read() marks requests carrying "media" or "images" as media=True
    p = tmp_path / "mixed.jsonl"
    p.write_text(
        json.dumps({"state": "text", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}) + "\n"
        + json.dumps({"state": "", "media": [{"type": "image", "data": "AA"}],
                      "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}) + "\n"
        + json.dumps({"state": "", "images": ["data:image/png;base64,AA"],
                      "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}) + "\n",
        encoding="utf-8",
    )
    _, decisions, _, _ = calibrate.read(p)
    assert [bool(d.get("media")) for d in decisions] == [False, True, True]

    # refit records fitted_on.media_decisions
    head = dict(basal_calibrate_rows=1, fmt=1, kind="eager", quant=None, model="stub", engine="eager",
                data="mixed.jsonl", requests=len(media_rows), baseline=None, orders=1, layout="canonical")
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join(json.dumps(x) for x in [head] + media_rows) + "\n", encoding="utf-8")
    out = tmp_path / "cal.json"
    calibrate.main([str(rp), "--from-rows", "--no-calibration", "--out", str(out), "--targets", "0.05",
                    "--min-per-type", "20"])
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["fitted_on"]["media_decisions"] == 130


def test_canonical_json_keys_match_in_process_and_over_http(tmp_path):
    """Non-string list keys ([1, 2], [true, false], [null, 'x']) fit identically in-process and over HTTP."""
    p = tmp_path / "keys.jsonl"
    recs = [
        {"state": "s1", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": [1, 2], "gold": 1}}},
        {"state": "s2", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": [True, False], "gold": True}}},
        {"state": "s3", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": [None, "x"], "gold": None}}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    _, decisions, _, _ = calibrate.read(p)
    assert [d["keys"] for d in decisions] == [["1", "2"], ["true", "false"], ["null", "x"]]
    assert [d["gold"] for d in decisions] == [0, 0, 0]

    in_proc = [
        {"answers": {"q": {"probabilities": {1: 0.8, 2: 0.2}}}},
        {"answers": {"q": {"probabilities": {True: 0.7, False: 0.3}}}},
        {"answers": {"q": {"probabilities": {None: 0.6, "x": 0.4}}}},
    ]
    over_http = [
        {"answers": {"q": {"probabilities": {"1": 0.8, "2": 0.2}}}},
        {"answers": {"q": {"probabilities": {"true": 0.7, "false": 0.3}}}},
        {"answers": {"q": {"probabilities": {"null": 0.6, "x": 0.4}}}},
    ]
    rows_in, fail_in = calibrate.raw_rows(decisions, in_proc)
    rows_http, fail_http = calibrate.raw_rows(decisions, over_http)
    assert not fail_in and not fail_http
    kept_in, drop_in = calibrate.clean_rows(rows_in)
    kept_http, drop_http = calibrate.clean_rows(rows_http)
    assert not drop_in and not drop_http
    assert [r["p"] for r in kept_in] == [r["p"] for r in kept_http] == [[0.8, 0.2], [0.7, 0.3], [0.6, 0.4]]


def test_feedback_strips_decision_rule_guards_non_dict_questions_and_clears_invalid_group():
    line = {
        "request_id": "r1",
        "group": None,
        "request": {
            "state": "s",
            "group": ["invalid-group-list"],
            "questions": {
                "good": {"type": "noul", "instructions": "Late?", "decision_rule": "builtin:argmax-v1"},
                "corrupt": "not-a-dict",
            },
        },
    }
    req, unknown = feedback.labelled(line, {"good": "yes", "corrupt": "yes"}, ident="r1")
    assert "decision_rule" not in req["questions"]["good"]
    assert req["questions"]["good"]["gold"] == "yes"
    assert "corrupt" not in req["questions"] and "corrupt" in unknown
    assert "group" not in req


# -- basal-run: restart ordering, HTTP 200 envelope validation, options list check -----------------------------------

def test_run_restart_clears_part_before_replacing_record_at_both_transitions(tmp_path, monkeypatch):
    """On --restart, <output>.part is cleared before <output>.part.json is replaced: interrupting before or after
    os.replace can never pair a new input's record with old answers."""
    inp_old = tmp_path / "old.jsonl"
    inp_new = tmp_path / "new.jsonl"
    inp_old.write_text(json.dumps({"id": "0", "state": "old", "question": "q", "options": ["a", "b"]}) + "\n",
                       encoding="utf-8")
    inp_new.write_text(json.dumps({"id": "0", "state": "new", "question": "q", "options": ["a", "b"]}) + "\n",
                       encoding="utf-8")
    out = tmp_path / "out.jsonl"
    files = run_mod.run_files(out)
    part, rec = files["the partial output"], files["the record of the run"]

    # Transition 1: interrupt right inside os.replace(tmp, record_path)
    part.write_text(json.dumps({"id": "0", "answers": {"q": {"choice": "OLD"}}}) + "\n", encoding="utf-8")
    rec.write_text(json.dumps({"basal_run": 1, "input": run_mod.fingerprint(inp_old),
                               "options": {"preset": None, "lang": None, "early_exit": None}, "models": None}),
                   encoding="utf-8")

    real_replace = run_mod.os.replace
    seen_part_bytes_at_replace = []

    def boom_on_replace(src, dst):
        if Path(dst) == rec:
            seen_part_bytes_at_replace.append(part.read_bytes())
            raise RuntimeError("simulated kill at replace")
        return real_replace(src, dst)

    monkeypatch.setattr(run_mod.os, "replace", boom_on_replace)
    a = argparse.Namespace(input=str(inp_new), output=str(out), url="http://test/v1/systemone",
                           concurrency=1, early_exit=None, restart=True)
    with pytest.raises(RuntimeError, match="simulated kill"):
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(lambda r: httpx.Response(404))))
    # Part was ALREADY truncated to empty before record_path replacement was attempted!
    assert seen_part_bytes_at_replace == [b""] and part.read_bytes() == b""

    # Transition 2: interrupt right AFTER os.replace(tmp, record_path) (e.g. before writing any new line)
    monkeypatch.setattr(run_mod.os, "replace", real_replace)
    part.write_text(json.dumps({"id": "0", "answers": {"q": {"choice": "OLD"}}}) + "\n", encoding="utf-8")
    sent = []

    def die_on_post(request):
        if request.method == "GET":
            return httpx.Response(404)
        sent.append(json.loads(request.content))
        raise RuntimeError("simulated kill after replace")

    with pytest.raises(RuntimeError, match="simulated kill after replace"):
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(die_on_post)))
    assert part.read_bytes() == b""
    # A subsequent resume (without --restart) sees the new record and 0 kept answers -> sends new input!
    sent.clear()
    a_resume = argparse.Namespace(input=str(inp_new), output=str(out), url="http://test/v1/systemone",
                                  concurrency=1, early_exit=None, restart=False)

    def ok_post(request):
        if request.method == "GET":
            return httpx.Response(404)
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"answers": {"q": {"type": "choice", "choice": "0",
                                                           "probabilities": {"0": 0.9, "1": 0.1}, "confidence": 0.9}}})

    asyncio.run(run_mod.run(a_resume, transport=httpx.MockTransport(ok_post)))
    assert len(sent) == 1 and sent[0]["state"] == "new"


def test_run_validates_200_envelope_and_preserves_per_question_errors_and_gated_none(tmp_path):
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    items = [
        {"id": "ok-mixed", "state": "s", "questions": {
            "q1": {"type": "noul", "instructions": "?"},
            "q2": {"type": "noul", "instructions": "?"},
        }},
        {"id": "no-answers", "state": "s", "questions": {"q1": {"type": "noul", "instructions": "?"}}},
        {"id": "missing-q", "state": "s", "questions": {
            "q1": {"type": "noul", "instructions": "?"},
            "q2": {"type": "noul", "instructions": "?"},
        }},
    ]
    inp.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    replies = iter([
        {"answers": {"q1": {"error": "bad", "code": "INVALID_REQUEST"}, "q2": None}},
        {"model": "m"},
        {"answers": {"q1": {"type": "noul", "noul": 0.9, "probabilities": {"true": 0.9, "false": 0.1}, "confidence": 0.9}}},
    ])

    def handler(request):
        if request.method == "GET":
            return httpx.Response(404)
        return httpx.Response(200, json=next(replies))

    a = argparse.Namespace(input=str(inp), output=str(out), url="http://test/v1/systemone",
                           concurrency=1, early_exit=None, restart=True)
    asyncio.run(run_mod.run(a, transport=httpx.MockTransport(handler)))
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert "error" not in rows[0] and rows[0]["answers"]["q1"]["code"] == "INVALID_REQUEST" and rows[0]["answers"]["q2"] is None
    assert "error" in rows[1] and "answers" in rows[1]["error"]
    assert "error" in rows[2] and "q2" in rows[2]["error"]


def test_run_refuses_string_options():
    with pytest.raises(ValueError, match="options must be a list"):
        run_mod.to_request({"state": "s", "question": "?", "options": "YN", "type": "noul"})
    with pytest.raises(ValueError, match="options must be a list"):
        run_mod.to_request({"state": "s", "question": "?", "options": "AB", "type": "choice"})


# -- Verification CLIs: selfcheck, agree, loadtest -------------------------------------------------------------------

def test_selfcheck_rejects_mismatched_or_empty_option_keys(monkeypatch, tmp_path, capsys):
    with pytest.raises(ValueError, match="option key mismatch"):
        selfcheck.compare({"a": 0.8, "b": 0.2}, {})
    with pytest.raises(ValueError, match="option key mismatch"):
        selfcheck.compare({"a": 0.8, "b": 0.2}, {"a": 0.8})
    with pytest.raises(ValueError, match="option key mismatch"):
        selfcheck.compare({"a": 0.8, "b": 0.2}, {"a": 0.8, "b": 0.2, "c": 0.0})

    items = [
        {"id": "req-0", "state": "s0", "questions": {"q": {}},
         "answers": {"q": {"type": "choice", "probabilities": {"a": 0.9, "b": 0.1}}}},
        {"id": "req-1", "state": "s1", "questions": {"q": {}},
         "answers": {"q": {"type": "choice", "probabilities": {"a": 0.9, "b": 0.1}}}},
    ]
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps({"model": "m", "engine": "e", "basal": "x", "note": "", "items": items}),
                        encoding="utf-8")

    def fake_call(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "x"}]}
        if body["state"] == "s0":
            return {"answers": {"q": {"probabilities": {"a": 0.9, "b": 0.1}}}, "usage": {}}
        return {"answers": {"q": {"probabilities": {"a": 0.9, "extra": 0.1}}}, "usage": {}}

    monkeypatch.setattr(selfcheck, "call", fake_call)
    rc = selfcheck.check("http://x", str(ref_path), 0.98, "")
    cap = capsys.readouterr()
    assert rc == 1
    assert "req-1" in cap.err and "q" in cap.err and "b" in cap.err and "extra" in cap.err
    assert "malformed" in cap.out


def test_agree_detects_shape_mismatch_and_refuses_all_zero_before_loading(monkeypatch):
    single = [[[0.8, 0.2], [0.3, 0.7]]]
    ref = {"single": single, "multi": [], "long": []}
    # Missing group
    row = agree.score(ref, ref, {"single": [], "multi": [], "long": []}, None, gold=[])
    assert row["shape_error"] and "single" in row["shape_error"] and agree.gate(row) == "FAIL"
    assert row["readouts"] == 2
    # Wrong option length
    row2 = agree.score(ref, ref, {"single": [[[0.8, 0.2, 0.0], [0.3, 0.7]]], "multi": [], "long": []}, None, gold=[])
    assert row2["shape_error"] and "options" in row2["shape_error"] and agree.gate(row2) == "FAIL"
    # All-zero counts refused before resolving/loading model
    from basal import engine as eng_mod
    monkeypatch.setattr(eng_mod, "resolve", lambda *a, **k: pytest.fail("model should not be loaded"))
    with pytest.raises(SystemExit, match="nothing to check"):
        agree.main(["--model", "m", "--backends", "eager", "--n-single", "0", "--n-multi", "0", "--n-long", "0"])


def test_loadtest_determinism_compares_by_key_and_positive_flags(monkeypatch, tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            # Alone: keys in order x, y
            return httpx.Response(200, json={"answers": {"q0": {"probabilities": {"x": 0.8, "y": 0.2}}}})
        # Loaded: same probabilities, reversed key order y, x -> must be identical with 0 flips!
        return httpx.Response(200, json={"answers": {"q0": {"probabilities": {"y": 0.2, "x": 0.8}}}})

    real = httpx.AsyncClient
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    bodies = [{"state": "a", "questions": {"q0": {}}}, {"state": "b", "questions": {"q0": {}}}]
    a = argparse.Namespace(determinism=1, url="http://test/v1/systemone", concurrency=1, out=str(tmp_path / "d1.json"))
    assert asyncio.run(loadtest.determinism(a, bodies)) == 0
    d = json.loads((tmp_path / "d1.json").read_text(encoding="utf-8"))["determinism"]
    assert d["identical"] == 1 and d["max_abs_diff"] == 0.0 and d["decision_flips"] == 0

    # Missing question under load -> mismatch + flip + exit 1
    calls["n"] = 0

    def handler_missing(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"answers": {"q0": {"probabilities": {"x": 0.8, "y": 0.2}}}})
        return httpx.Response(200, json={"answers": {}})

    monkeypatch.setattr(loadtest.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler_missing), **kw))
    a2 = argparse.Namespace(determinism=1, url="http://test/v1/systemone", concurrency=1, out=str(tmp_path / "d2.json"))
    assert asyncio.run(loadtest.determinism(a2, bodies)) == 1
    d2 = json.loads((tmp_path / "d2.json").read_text(encoding="utf-8"))["determinism"]
    assert d2["identical"] == 0 and d2["decision_flips"] == 1 and d2["max_abs_diff"] == 1.0

    # --synthetic 0 and --n-seq 0 are refused by cli.positive; --concurrency 0 exits at start
    for flag in ("--synthetic", "--n-seq"):
        monkeypatch.setattr(sys, "argv", ["basal-loadtest", flag, "0"])
        with pytest.raises(SystemExit) as e:
            loadtest.main()
        assert e.value.code == 2
    monkeypatch.setattr(sys, "argv", ["basal-loadtest", "--concurrency", "0"])
    with pytest.raises(SystemExit, match="--concurrency must be at least 1"):
        loadtest.main()


# -- Finetune, Attach, Calibrate GGUF digest, GGUF export ------------------------------------------------------------

def test_finetune_clean_stale_and_attach_forget_previous_remove_stale_artifacts(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("CALIBRATION.json", "CALIBRATION.fp8.json", "chat_template.jinja",
                 "model.safetensors.index.json", "model.safetensors", "NVFP4_AMAX.json", "keep.txt"):
        (out / name).write_text("stale", encoding="utf-8")
    finetune.clean_stale(out)
    assert sorted(f.name for f in out.iterdir()) == ["keep.txt"]

    # attach.forget_previous removes stale CALIBRATION.*.json and *.index.json not in new base
    out2 = tmp_path / "out2"
    out2.mkdir()
    (out2 / "CALIBRATION.fp8.json").write_text("{}", encoding="utf-8")
    (out2 / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (out2 / "user_note.txt").write_text("keep", encoding="utf-8")
    attach.forget_previous(out2, {"config.json"})
    assert sorted(f.name for f in out2.iterdir()) == ["user_note.txt"]


def test_finetune_example_detects_lang_before_facts_injection():
    """English state with an ISO date and facts='auto': inject_facts appends Polish text, but the prompt language
    must remain English (detected before facts injection)."""
    class StubTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **_):
            return "\n".join(f"{m['role']}:{m['content']}" for m in msgs)

        def __call__(self, text, add_special_tokens=False):
            if isinstance(text, list):
                return SimpleNamespace(input_ids=[[ord(c) for c in t] for t in text])
            return SimpleNamespace(input_ids=[ord(c) for c in text])

    seen = []
    real_render = finetune.render

    def spy_render(tok, state, q, opts, lang, fmt, layout):
        seen.append((lang, state))
        return real_render(tok, state, q, opts, lang, fmt, layout)

    old_render = finetune.render
    finetune.render = spy_render
    try:
        body = {
            "state": "Invoice dated 2026-05-01 for 100 EUR.",
            "facts": "auto",
            "questions": {"q": {"type": "noul", "instructions": "Is the invoice overdue?"}},
        }
        d = {"name": "q", "gold": 0}
        orders, why = finetune.example(StubTok(), body, d, fmt=1, layout="canonical", max_len=10000)
        assert why is None and orders is not None
        assert seen and all(lang == "en" for lang, _ in seen)
        assert "Fakty pomocnicze" in seen[0][1]
    finally:
        finetune.render = old_render


def test_calibrate_gguf_records_model_content_digest(tmp_path, monkeypatch):
    gguf_file = tmp_path / "m.gguf"
    gguf_file.write_bytes(b"GGUF-fake-bytes-12345")
    md = tmp_path / "md"
    md.mkdir()
    fake_srv = SimpleNamespace(
        kind="gguf", fmt=2, orders=1, layout="canonical", md=md, backend=SimpleNamespace(), adapter=None,
        llama_graph=False, mlx_metal=False,
    )
    monkeypatch.setattr(calibrate, "Server", lambda *a, **k: fake_srv)
    a = calibrate.parser().parse_args(["in.jsonl", "--model", str(md), "--mode", "gguf", "--gguf", str(gguf_file),
                                       "--no-calibration"])
    _, c = calibrate.local_context(a)
    from basal.server import path_digest
    assert c.content == path_digest(gguf_file)


@pytest.mark.parametrize("bad_temp", [0.0, -1.0, float("nan"), float("inf"), 1e-50, 1e300, True])
def test_gguf_export_rejects_invalid_or_underflowing_float32_temperatures(bad_temp):
    cal = {"prompt": 2, "temperature_per_prim": {"choice": bad_temp, "noul": 1.0, "score": 1.0}}
    with pytest.raises(ValueError):
        gguf_export.systemone_temperatures(cal)


# -- identity, synth, adapter, viz, mcp_server -----------------------------------------------------------------------

def test_identity_refuses_all_zero_before_loading_and_synth_creates_parent(tmp_path, monkeypatch):
    monkeypatch.setattr(identity, "resolve", lambda *a, **k: pytest.fail("should not resolve"))
    with pytest.raises(SystemExit, match="nothing to check"):
        identity.main(["--model", "m", "--n-single", "0", "--n-multi", "0", "--n-long", "0"])

    out = tmp_path / "nested" / "dir" / "synth.jsonl"
    monkeypatch.setattr(sys, "argv", ["basal-synth", "--n", "2", "--tokens", "50", "--out", str(out)])
    synth.main()
    assert out.is_file() and len(out.read_text(encoding="utf-8").splitlines()) == 2

    monkeypatch.setattr(sys, "argv", ["basal-synth", "--n", "0", "--out", str(tmp_path / "zero.jsonl")])
    with pytest.raises(SystemExit) as e:
        synth.main()
    assert e.value.code == 2


@pytest.mark.parametrize("cfg", [
    {"peft_type": "LORA", "r": True, "lora_alpha": 16},
    {"peft_type": "LORA", "r": -4, "lora_alpha": 16},
    {"peft_type": "LORA", "r": 0, "lora_alpha": 16},
    {"peft_type": "LORA", "r": 4, "lora_alpha": float("inf")},
    {"fine_tune_type": "lora", "lora_parameters": ["not", "a", "dict"]},
    {"fine_tune_type": "lora", "lora_parameters": {"scale": float("nan")}},
    {"fine_tune_type": "lora", "lora_parameters": {"scale": True}},
])
def test_adapter_validate_rejects_bad_r_params_and_non_finite_scale(tmp_path, cfg):
    ad_dir = tmp_path / "ad"
    ad_dir.mkdir()
    (ad_dir / adapter.CONFIG).write_text(json.dumps(cfg, allow_nan=True), encoding="utf-8")
    (ad_dir / adapter.PEFT_WEIGHTS).write_bytes(b"")
    (ad_dir / adapter.MLX_WEIGHTS).write_bytes(b"")
    with pytest.raises(SystemExit):
        adapter.validate(ad_dir)


def test_adapter_fuse_checkpoint_prechecks_all_shards_before_writing(tmp_path):
    from safetensors.torch import save_file
    md = tmp_path / "model"
    md.mkdir()
    # Shard 1 is valid bf16; shard 2 has wrong shape for layer 1
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16)},
              str(md / "model-00001-of-00002.safetensors"))
    save_file({"model.layers.1.self_attn.q_proj.weight": torch.zeros((8, 4), dtype=torch.bfloat16)},
              str(md / "model-00002-of-00002.safetensors"))
    ad = adapter.Adapter(
        path=tmp_path / "ad", name="ad", identity="ad@000000000000", scale=1.0, rank=2, fmt="peft",
        deltas={
            "layers.0.self_attn.q_proj": (np.zeros((2, 4), np.float32), np.zeros((4, 2), np.float32)),
            "layers.1.self_attn.q_proj": (np.zeros((2, 4), np.float32), np.zeros((4, 2), np.float32)),  # mismatch!
        },
    )
    out = tmp_path / "fused"
    with pytest.raises(SystemExit, match="layers.1.self_attn.q_proj"):
        adapter.fuse_checkpoint(md, ad, out)
    # Output directory must not have partially copied shard 1
    assert not out.exists() or not any(out.iterdir())


def test_viz_rejects_images_calls_admit_and_validates_port(monkeypatch, capsys):
    ex = object.__new__(viz.Explainer)
    admitted = []
    ex.srv = SimpleNamespace(
        max_options=26,
        admit=lambda body: admitted.append(body) or (_ for _ in ()).throw(RequestError("admit rejected")),
    )
    with pytest.raises(RequestError, match="remove the media"):
        ex.explain({"state": "s", "images": ["data:image/png;base64,AA"],
                    "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert admitted == []
    with pytest.raises(RequestError, match="admit rejected"):
        ex.explain({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert len(admitted) == 1

    # Invalid port refused by _port before loading model
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "m", "--port", "99999"])
    with pytest.raises(SystemExit) as e:
        viz.main()
    assert e.value.code == 2 and "0 to 65535" in capsys.readouterr().err

    # Non-loopback host prints warning on stderr
    import uvicorn
    monkeypatch.setattr(viz, "Explainer", lambda a: SimpleNamespace(name="m", dev="cpu", info={}))
    monkeypatch.setattr(viz, "examples", lambda: [])
    ran = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port, **kw: ran.append((host, port)))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "m", "--host", "0.0.0.0", "--port", "8080"])
    viz.main()
    assert ran == [("0.0.0.0", 8080)]
    assert "warning: --host 0.0.0.0" in capsys.readouterr().err


def test_identity_handles_zero_long_or_single_and_creates_out_parent(tmp_path, monkeypatch):
    """--n-long 0 (empty long_lens / long paths) and --n-single 0 (empty lens / single paths) do not crash, and
    --out in a non-existent nested directory creates its parent."""
    from tests.test_agree import Tok

    class FakeBackend:
        def __init__(self, *a, **k):
            self.tok = Tok()
            self.graphs = []
            self.attn = "math"
            self.fp8_checkpoint = False
            self.merged = False
            self.lean = None
            self.flex = False

        def run_shared(self, groups):
            return [[[0.6, 0.4] for _ in ids] for _, ids in groups]

    md = tmp_path / "m"
    md.mkdir()
    monkeypatch.setattr(identity, "resolve", lambda *a, **k: md)
    monkeypatch.setattr(identity, "identity_refused", lambda *a, **k: None)
    monkeypatch.setattr(identity, "model_format", lambda *a, **k: 1)
    monkeypatch.setattr(identity, "GraphBackend", FakeBackend)
    monkeypatch.setattr(identity, "reference", lambda be, t, x: [0.6, 0.4])
    monkeypatch.setattr(identity.torch.cuda, "synchronize", lambda: None)

    out1 = tmp_path / "nested1" / "id.json"
    rows1 = identity.main(["--model", str(md), "--n-single", "2", "--n-multi", "0", "--n-long", "0", "--out", str(out1)])
    assert out1.is_file() and rows1 and all(r["path"] not in ("long-plain", "long-tree", "soam", "soam-batch") for r in rows1)

    out2 = tmp_path / "nested2" / "id.json"
    rows2 = identity.main(["--model", str(md), "--n-single", "0", "--n-multi", "0", "--n-long", "1", "--out", str(out2)])
    assert out2.is_file() and [r["path"] for r in rows2] == ["long-plain", "long-tree"]


def test_mcp_remote_extracts_openai_error_message():
    def handler(request):
        return httpx.Response(422, json={"error": {"message": "bad option", "type": "validation_error", "code": 422}})
    decide = mcp_server.remote("http://basal:8000", transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="basal server 422: bad option") as exc:
        asyncio.run(decide({"state": "s", "questions": {}}))
    assert "{'message'" not in str(exc.value)


# -- Release text check ----------------------------------------------------------------------------------------------

def test_check_release_text_checks_readme_date_and_requires_release_notes_date(tmp_path):
    from tests.test_check_release_text import write_tree
    # README wrong date
    root_bad_readme = write_tree(tmp_path / "r1", readme="3.0.5 on 9 December 2026.\n")
    found = crt.problems(root_bad_readme)
    assert any("README.md" in p and "2026-12-09" in p for p in found), found

    # RELEASE_NOTES missing any Released <day> <month> <year>
    root_no_date = write_tree(tmp_path / "r2", notes="# basal 3.0.5 release notes\n\nNo release date here.\n")
    found2 = crt.problems(root_no_date)
    assert any("RELEASE_NOTES_3_0_5.md" in p and "Released" in p for p in found2), found2
