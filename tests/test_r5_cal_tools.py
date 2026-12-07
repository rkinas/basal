"""Regression tests for Round-5 Group 4: calibration and offline tools."""
import argparse
import asyncio
import json
from pathlib import Path

import httpx
import pytest
import torch

from basal import agree, attach, calibrate, finetune, fold, loadtest, ordercheck, run as run_mod, selfcheck
from basal.server import to_items
from basal.sets import label_set_id

FIT_G = [f"g{i}" for i in range(600) if not calibrate.is_cert(f"g{i}")]
CERT_G = [f"g{i}" for i in range(600) if calibrate.is_cert(f"g{i}")]


# -- R5-CAL-01: calibrate.py & docs/CALIBRATION.md -------------------------------------------------------------------

def test_media_excluded_from_task_thresholds_and_multi_fallback(tmp_path):
    """Media task and multi requests must carry media=True and never certify text-only task or multi thresholds."""
    p = tmp_path / "media_tasks_multi.jsonl"
    lines = [
        {"state": "text only", "questions": {
            "cls": {"type": "classify", "labels": {"a": "A", "b": "B"}, "gold": "a"},
            "m": {"type": "multi", "instructions": "Tags?", "fallback": "other",
                  "criteria": {"x": "X", "other": "Other"}, "gold": ["x"]},
        }},
        {"state": "", "media": [{"type": "image", "data": "AA"}], "questions": {
            "cls": {"type": "classify", "labels": {"a": "A", "b": "B"}, "gold": "a"},
            "m": {"type": "multi", "instructions": "Tags?", "fallback": "other",
                  "criteria": {"x": "X", "other": "Other"}, "gold": ["x"]},
        }},
        {"state": "", "images": ["AA"], "questions": {
            "cls": {"type": "classify", "labels": {"a": "A", "b": "B"}, "gold": "a"},
        }},
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    _, decisions, _, units = calibrate.read(p)
    assert [bool(u.get("media")) for u in units] == [False, True, True]
    assert [bool(d.get("media")) for d in decisions] == [False, True]

    # task_rows preserves media flag from task units
    responses = [{"answers": {"cls": {"label": "a", "confidence": 0.99}}} for _ in range(3)]
    trows, failed = calibrate.task_rows(units, responses)
    assert not failed
    assert [bool(r.get("media")) for r in trows] == [False, True, True]

    # Media-only task rows must not certify task_thresholds or produce task_gates
    media_trows = (
        [dict(task="classify", group=FIT_G[i], c=0.99, ok=True, media=True) for i in range(100)]
        + [dict(task="classify", group=CERT_G[i], c=0.99, ok=True, media=True) for i in range(30)]
    )
    t_thr, t_rep = calibrate.fit_tasks(media_trows, [0.05])
    assert t_thr == {} and t_rep == {}

    # finish() with media-only task units must not certify task thresholds and must count media_decisions
    fake_units = [
        dict(line=i + 1, req=i, name="cls", task="classify", part=None, gold="a", group=g, media=True)
        for i, g in enumerate(FIT_G[:80] + CERT_G[:25])
    ]
    fake_resps = [{"answers": {"cls": {"label": "a", "confidence": 0.99}}} for _ in fake_units]
    out_path = tmp_path / "CAL_task_media.json"
    args = argparse.Namespace(
        input=str(p), out=str(out_path), save_rows=None, report_only=False, strict=False,
        min_family=30, calibration=None, model="stub", adapter=None, layout="canonical",
    )
    ctx = argparse.Namespace(
        baseline={}, base_file=None, base_why=None, fmt=1, kind="eager", quant=None, preset=None,
        llama_graph=False, mlx_metal=False, model="stub", engine="eager", revision=None, files=None,
        content=None, weights=None, adapter=None, orders=1, mode="eager",
    )
    fitted = dict(rows=[], cal={"prompt": 1, "temperature_per_prim": {}, "thresholds": {}}, report=None, requests=0)
    calibrate.finish(args, ctx, fitted, [0.05], [], 0, fake_units, len(fake_units), fake_resps)
    cal_written = json.loads(out_path.read_text(encoding="utf-8"))
    assert "task_thresholds" not in cal_written and "task_gates" not in cal_written
    assert cal_written["fitted_on"]["media_decisions"] == len(fake_units)

    # Media-only multi rows must not fit multi fallback_threshold and must be counted in media_decisions
    sid = label_set_id(["x", "other"], ["X", "Other"], "other")
    sdict = dict(id=sid, objective="threshold", threshold=0.5, min=None, max=None, exclusive=[], fallback="other")
    media_multi = (
        [dict(prim="multi", p=[0.1, 0.25], gold=[1], keys=["x", "other"], group=FIT_G[i], set=sdict, media=True)
         for i in range(40)]
        + [dict(prim="multi", p=[0.1, 0.25], gold=[1], keys=["x", "other"], group=CERT_G[i], set=sdict, media=True)
           for i in range(20)]
    )
    cal_m, rep_m = calibrate.fit(media_multi, {}, [0.05], min_per_set=10)
    assert "multi" not in cal_m and rep_m["multi"] == {}
    assert rep_m["media_decisions"] == 60
    assert calibrate.fit_fallback(media_multi, 1.0, min_per_set=10) == {}


def test_cp_upper_handles_e_ge_n_without_crashing():
    """cp_upper(e, n) with e == n or e > n must return 1.0 instead of raising."""
    assert calibrate.cp_upper(5, 5) == 1.0
    assert calibrate.cp_upper(7, 5) == 1.0
    assert calibrate.cp_upper(0, 0) == 1.0


def test_gold_index_yes_no_only_for_noul_base():
    """Yes/no synonyms apply only when the item's base type is noul, not for choice/score with true/false keys."""
    q_choice = {"type": "choice", "instructions": "Pick", "criteria": {"true": "Alpha", "false": "Beta"}}
    item_choice = to_items("State.", {"q": q_choice})[0]
    assert calibrate.gold_index(dict(q_choice, gold="true"), item_choice) == 0
    assert calibrate.gold_index(dict(q_choice, gold="Alpha"), item_choice) == 0
    assert calibrate.gold_index(dict(q_choice, gold="Beta"), item_choice) == 1
    with pytest.raises(ValueError):
        calibrate.gold_index(dict(q_choice, gold="yes"), item_choice)
    with pytest.raises(ValueError):
        calibrate.gold_index(dict(q_choice, gold="no"), item_choice)

    q_score = {"type": "score", "instructions": "Rate", "criteria": {"true": "low", "false": "high"}}
    item_score = to_items("State.", {"q": q_score})[0]
    assert calibrate.gold_index(dict(q_score, gold=0), item_score) == 0
    assert calibrate.gold_index(dict(q_score, gold=1), item_score) == 1
    assert calibrate.gold_index(dict(q_score, gold="low"), item_score) == 0
    with pytest.raises(ValueError):
        calibrate.gold_index(dict(q_score, gold="yes"), item_score)

    q_noul = {"type": "noul", "instructions": "Ok?"}
    item_noul = to_items("State.", {"q": q_noul})[0]
    assert calibrate.gold_index(dict(q_noul, gold="yes"), item_noul) == 0
    assert calibrate.gold_index(dict(q_noul, gold="no"), item_noul) == 1
    assert calibrate.gold_index(dict(q_noul, gold=True), item_noul) == 0

    q_act = {"type": "act", "instructions": "Approve?", "costs": {"wrong": 2, "defer": 1}}
    item_act = to_items("State.", {"q": q_act})[0]
    assert item_act["base"] == "noul"
    assert calibrate.gold_index(dict(q_act, gold="yes"), item_act) == 0
    assert calibrate.gold_index(dict(q_act, gold="no"), item_act) == 1


def test_typed_multi_fallback_and_exclusive_canonicalized(tmp_path):
    """Typed multi keys (e.g. ints) preserve raw label_set_id while canonicalizing fallback/exclusive for select_set."""
    p = tmp_path / "typed_multi.jsonl"
    rec = {"state": "S", "questions": {
        "tags": {"type": "multi", "instructions": "Pick", "criteria": [1, 2, 3], "fallback": 3, "gold": [3]}
    }}
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    _, decisions, _, _ = calibrate.read(p)
    d = decisions[0]
    assert d["keys"] == ["1", "2", "3"]
    assert d["set"]["fallback"] == "3"
    assert d["set"]["id"] == label_set_id([1, 2, 3], ["1", "2", "3"], 3)

    # set_metrics also works when fed rows with raw non-string fallback / exclusive defensively
    raw_row = dict(d, p=[0.1, 0.1, 0.3], set=dict(d["set"], fallback=3, exclusive=[2]))
    m = calibrate.set_metrics([(raw_row, calibrate.set_probs(raw_row, 1.0))], 0.2)
    assert m["iou"] == 1.0


def test_multi_only_fit_with_conformal_preserves_baseline_conformal():
    """When kept_whole holds (multi-only fit), baseline['conformal'] is preserved even if --conformal is requested."""
    baseline = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.2, "noul": 1.1, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"noul": {"confidence": 0.9}}}},
        "conformal": {"method": "split conformal", "levels": {"0.9": {"per_type": {"choice": {"p_min": 0.15}}}}},
    }
    sid = label_set_id(["x", "other"], ["X", "Other"], "other")
    sdict = dict(id=sid, objective="threshold", threshold=0.5, min=None, max=None, exclusive=[], fallback="other")
    multi_rows = [
        dict(prim="multi", p=[0.1, 0.3], gold=[1], keys=["x", "other"], group=g, set=sdict)
        for g in FIT_G[:35] + CERT_G[:15]
    ]
    cal, rep = calibrate.fit(multi_rows, baseline, [0.05], min_per_set=10, conformal=[0.9])
    assert rep["kept_whole"] is True
    assert cal["conformal"] == baseline["conformal"]


def test_row_problem_rejects_non_list_keys_and_non_list_multi_gold():
    """row_problem validates keys is a list before len() and rejects non-list gold on multi rows."""
    bad_keys = {"prim": "choice", "p": [0.7, 0.3], "keys": 42, "gold": 0, "group": "g"}
    assert calibrate.row_problem(bad_keys) is not None

    sdict = dict(id="abc", objective="threshold", threshold=0.5, min=None, max=None, exclusive=[], fallback="b")
    bad_multi_gold = {"prim": "multi", "p": [0.7, 0.3], "keys": ["a", "b"], "gold": 0, "group": "g", "set": sdict}
    assert calibrate.row_problem(bad_multi_gold) is not None


def test_implicit_group_collision_avoids_explicit_line_n(tmp_path):
    """Implicit line group names must never collide with explicit 'line N' groups, while keeping same-line items grouped."""
    p = tmp_path / "groups.jsonl"
    q = {"type": "noul", "instructions": "Ok?", "gold": "yes"}
    lines = [
        {"state": "S1", "questions": {"a": q, "b": q}},              # line 1: unnamed
        {"state": "S2", "group": "1", "questions": {"a": q}},         # explicit "1"
        {"state": "S3", "group": "line 1", "questions": {"a": q}},    # explicit "line 1"
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    _, decisions, _, _ = calibrate.read(p)
    g_line1_a, g_line1_b, g_line2, g_line3 = [d["group"] for d in decisions]
    assert g_line1_a == g_line1_b
    assert g_line1_a not in {g_line2, g_line3}
    assert g_line1_a == "line 1 (2)"


def test_conformal_exact_decimal_rank():
    """Exact Decimal rank ensures 0.5000000001 with G=1 needs rank 2 (None / needed=2) while preserving 0.9."""
    assert calibrate.conformal_p_min([0.9], 0.5000000001) is None
    assert calibrate.conformal_needed(0.5000000001) == 2
    assert calibrate.conformal_p_min([0.9, 0.8], 0.5000000001) == 0.8
    assert calibrate.conformal_p_min([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], 0.9) == 0.1
    assert calibrate.conformal_needed(0.9) == 9


def test_conformal_docs_describe_group_level_conformal():
    """Both docs/CALIBRATION.md and basal/calibrate.py docstring must document group-level conformal with G."""
    doc = (Path(__file__).resolve().parents[1] / "docs" / "CALIBRATION.md").read_text(encoding="utf-8")
    cal_doc = calibrate.__doc__ or ""
    assert "(*G* + 1)" in doc and "CERT groups" in doc and "(*n* + 1)" not in doc
    assert "ceil((G + 1)" in cal_doc and "CERT groups" in cal_doc and "ceil((n + 1)" not in cal_doc


# -- R5-TOOL-01: fold, finetune, attach, gguf_export, run, selfcheck, agree, loadtest, ordercheck --------------------

def test_fold_detects_duplicate_norm_across_identical_unindexed_shards(tmp_path):
    """Without an index, two safetensors files holding the exact same tensors must be detected as duplicate norms."""
    from safetensors.torch import save_file

    md = tmp_path / "model"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    tensors = {"model.norm.weight": torch.ones(4)}
    save_file(tensors, str(md / "a.safetensors"))
    save_file(tensors, str(md / "b.safetensors"))
    with pytest.raises(SystemExit, match="final norm model.norm.weight is in 2 files"):
        fold.fold_checkpoint(md, tmp_path / "out", 1.5)

    # Removing the duplicate and adding a stale safetensors file should succeed
    (md / "b.safetensors").unlink()
    save_file(tensors, str(md / "core_gate_head.safetensors"))
    name, _, _ = fold.fold_checkpoint(md, tmp_path / "out_ok", 1.5)
    assert name == "model.norm.weight"


def test_finetune_skips_media_cleans_varloop_and_rejects_file_out(tmp_path):
    """finetune skips media in split/example/dev_pairs, removes varloop.json in clean_stale, refuses non-dir --out."""
    p = tmp_path / "data.jsonl"
    q = {"type": "noul", "instructions": "Ok?", "gold": "yes"}
    lines = [
        {"state": "text line", "group": "g_text", "questions": {"q": q}},
        {"state": "", "group": "g_media", "media": [{"type": "image", "data": "AA"}], "questions": {"q": q}},
        {"state": "", "group": "g_img", "images": ["AA"], "questions": {"q": q}},
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    train, _, skipped = finetune.split(p, holdout=0.0, seed=0)
    assert len(train) == 1
    assert skipped.get("media") == 2

    # example() refuses media/images decisions
    orders, why = finetune.example(None, {"state": "", "media": [{"type": "image"}], "questions": {"q": q}},
                                   {"name": "q", "gold": 0, "media": True}, 1, "canonical", 512)
    assert orders is None and why

    # clean_stale removes stale varloop.json
    out = tmp_path / "out_dir"
    out.mkdir()
    (out / "varloop.json").write_text("{}", encoding="utf-8")
    (out / "keep.txt").write_text("ok", encoding="utf-8")
    finetune.clean_stale(out)
    assert not (out / "varloop.json").exists()
    assert (out / "keep.txt").exists()

    # --out pointing to an existing regular file raises SystemExit cleanly (not NotADirectoryError)
    src = tmp_path / "src_model"
    src.mkdir()
    (src / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    out_file = tmp_path / "not_a_dir"
    out_file.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a directory"):
        finetune.main([str(p), "--model", str(src), "--out", str(out_file)])
    with pytest.raises(SystemExit, match="not a directory"):
        finetune.main([str(p), "--model", str(src), "--out", str(out_file), "--force"])


def test_attach_rejects_regular_file_out(tmp_path):
    """basal-attach refuses --out when it points to an existing regular file instead of crashing with NotADirectoryError."""
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    out_file = tmp_path / "not_a_dir"
    out_file.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a directory"):
        attach.attach(str(base), str(out_file))
    with pytest.raises(SystemExit, match="not a directory"):
        attach.attach(str(base), str(out_file), force=True)


def test_gguf_export_validates_added_tokens_against_gguf_tokens(tmp_path):
    """fix_gguf raises ValueError before writing output when added_tokens ID is out of range or text mismatches."""
    gguf = pytest.importorskip("gguf")
    from basal.gguf_export import fix_gguf

    tokens = ["<s>", "a", "b"]

    def make_raw(d, added):
        d.mkdir(parents=True, exist_ok=True)
        w = gguf.GGUFWriter(str(d / "raw.gguf"), arch="llama")
        w.add_block_count(1)
        w.add_embedding_length(4)
        w.add_tokenizer_model("llama")
        w.add_token_list(tokens)
        w.add_token_scores([0.0] * len(tokens))
        w.add_token_types([1] * len(tokens))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        tj = {"model": {"merges": [], "vocab": {t: i for i, t in enumerate(tokens)}}, "added_tokens": added}
        (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
        return d / "raw.gguf"

    # Case 1: added token text mismatches tokenizer.ggml.tokens[id]
    d1 = tmp_path / "mismatch"
    raw1 = make_raw(d1, [{"id": 1, "content": "<|im_start|>", "special": True}])
    out1 = d1 / "fixed.gguf"
    with pytest.raises(ValueError, match="added token"):
        fix_gguf(raw1, out1, d1)
    assert not out1.exists()

    # Case 2: added token ID out of range
    d2 = tmp_path / "oob"
    raw2 = make_raw(d2, [{"id": 99, "content": "<|extra|>", "special": True}])
    out2 = d2 / "fixed.gguf"
    with pytest.raises(ValueError, match="added token"):
        fix_gguf(raw2, out2, d2)
    assert not out2.exists()


def test_run_preset_sets_effective_lang_and_summarise_handles_fallback_none_probs():
    """to_request with --preset sets lang=eff on body; summarise resolves router fallback choice with probabilities=None."""
    body_pl = run_mod.to_request({"state": "nie dziala logowanie i brak dostepu"}, preset="triage")
    assert body_pl["lang"] == "pl"

    body_item_lang = run_mod.to_request({"state": "hello", "lang": "pl"}, preset="triage")
    assert body_item_lang["lang"] == "pl"

    body_cli_lang = run_mod.to_request({"state": "nie dziala logowanie"}, preset="triage", lang="en")
    assert body_cli_lang["lang"] == "en"

    # Simple choice item answered by router fallback without probabilities
    item_choice = {"id": "c1", "state": "S", "question": "Dept?", "options": ["Billing", "IT"], "gold": 1}
    resp_choice = {"answers": {"q": {
        "type": "choice", "choice": "1", "probabilities": None, "confidence": None, "answered_by": "fallback",
    }}}
    out_c = run_mod.summarise(item_choice, resp_choice)
    assert out_c["prediction"] == 1 and out_c["option"] == "IT"
    assert out_c["confidence"] is None and out_c["correct"] is True

    # Simple noul item answered by router fallback without probabilities
    item_noul = {"id": "n1", "state": "S", "question": "Refund?", "type": "noul", "options": ["Yes", "No"], "gold": 1}
    resp_noul = {"answers": {"q": {
        "type": "choice", "choice": "false", "probabilities": None, "confidence": None, "answered_by": "fallback",
    }}}
    out_n = run_mod.summarise(item_noul, resp_noul)
    assert out_n["prediction"] == 1 and out_n["option"] == "No"
    assert out_n["confidence"] is None and out_n["correct"] is True


def test_selfcheck_validates_every_requested_question_in_make_and_check(tmp_path, monkeypatch):
    """make_reference and check both fail when a requested question is missing from answers."""
    # make_reference must fail if server drops a requested question
    monkeypatch.setattr(selfcheck, "server_info", lambda *a: {"uncalibrated": True, "name": "m", "mode": "eager"})

    def drop_one(url, path, body=None, key=None):
        qs = list(body["questions"])
        return {"answers": {qs[0]: {"type": "choice", "probabilities": {"o0": 0.6, "o1": 0.4}}}}

    monkeypatch.setattr(selfcheck, "call", drop_one)
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match="missing question"):
        selfcheck.make_reference("http://x", str(out))
    assert not out.exists()

    # check() must fail when saved reference omits a question from it["questions"]
    ref = {
        "format": 1, "model": "m", "engine": "eager", "basal": "3.0.5", "note": "",
        "items": [{
            "id": "00", "state": "S",
            "questions": {
                "q1": {"type": "noul", "instructions": "A?"},
                "q2": {"type": "noul", "instructions": "B?"},
            },
            "answers": {
                "q1": {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}},
                # q2 omitted from saved reference!
            },
        }],
    }
    ref_path = tmp_path / "incomplete_ref.json"
    ref_path.write_text(json.dumps(ref), encoding="utf-8")

    def full_reply(url, path, body=None, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        return {"answers": {
            "q1": {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}},
            "q2": {"type": "noul", "probabilities": {"true": 0.7, "false": 0.3}},
        }}

    monkeypatch.setattr(selfcheck, "call", full_reply)
    assert selfcheck.check("http://x", str(ref_path), 0.98, "") == 1


def test_agree_nonfinite_never_matches_option0_and_sets_readouts_multi():
    """NaN/Inf never count as option 0 in agreement_ci or accuracy, and score() sets readouts_multi unconditionally."""
    nan = float("nan")
    inf = float("inf")
    ref = {"single": [[[0.9, 0.1], [0.1, 0.9]], [[0.8, 0.2], [0.2, 0.8]]], "multi": [[[0.9, 0.1], [0.2, 0.8]]], "long": []}
    got_bad = {"single": [[[nan, 0.9], [0.1, 0.9]], [[inf, inf], [0.2, 0.8]]], "multi": [[[0.9, 0.1], [0.2, 0.8]]], "long": []}
    row_bad = agree.score(["single"], ref, got_bad, None, gold=[(0, 0), (1, 0)], orders=1)
    assert row_bad["accuracy"] == 0.0
    assert row_bad["agreement_ci"][1] <= 0.5  # only the two finite reverse-order readouts agree (2/4 = 0.5)

    got_ok = {"single": ref["single"], "multi": ref["multi"], "long": []}
    ind_ok = [[0.9, 0.1], [0.2, 0.8]]
    row_ok = agree.score(["single", "multi"], ref, got_ok, ind_ok, gold=[(0, 0), (1, 0)], orders=1)
    assert row_ok["readouts_multi"] == 2
    assert agree.gate(row_ok) == "pass"


def test_loadtest_determinism_fails_when_requested_question_omitted_in_both_replies(monkeypatch):
    """A requested question omitted from both alone and loaded replies must fail determinism, not report identical."""
    bodies = [
        {"state": "S1", "questions": {"q0": {"type": "noul", "instructions": "A?"},
                                      "q1": {"type": "noul", "instructions": "B?"}}},
        {"state": "S2", "questions": {"q0": {"type": "noul", "instructions": "A?"},
                                      "q1": {"type": "noul", "instructions": "B?"}}},
    ]

    def handler(request):
        # Always omits q1 from answers in both passes
        return httpx.Response(200, json={"answers": {"q0": {"probabilities": {"true": 0.8, "false": 0.2}}}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    a = argparse.Namespace(url="http://basal/v1/systemone", determinism=1, concurrency=2, out=None, api_key=None)
    rc = asyncio.run(loadtest._determinism(a, bodies))
    assert rc == 1


def test_ordercheck_refuses_boolean_gold(tmp_path, monkeypatch):
    """ordercheck.main validates gold with bench.check_gold and refuses boolean gold before loading the model."""
    qfile = tmp_path / "bool_gold.jsonl"
    qfile.write_text(json.dumps({
        "state": "S", "question": "Yes?", "options": ["Yes", "No"], "gold": True,
    }) + "\n", encoding="utf-8")
    md = tmp_path / "model"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    monkeypatch.setattr(ordercheck, "resolve", lambda m: md)
    monkeypatch.setattr("basal.bench.build", lambda *a, **k: pytest.fail("model should not be loaded"))
    with pytest.raises(SystemExit, match="gold True"):
        ordercheck.main(["--model", str(md), "--mode", "eager", "--questions", str(qfile), "--lat-n", "0"])
