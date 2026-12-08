"""Regression tests for path normalization/case safety, checkpoint tools, calibration, feedback, finetune, agree,
selfcheck, GGUF export, batch run, navigate, loadtest, and CLI output preflight checks."""
import argparse
import asyncio
import errno
import gc
import json
import os
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from basal import (
    adapter as adapter_mod,
    agree,
    attach as attach_mod,
    bench as bench_mod,
    calibrate,
    derive,
    feedback,
    finetune,
    fit_decisions as fd,
    fold as fold_mod,
    gguf_export,
    identity as identity_mod,
    interpolate as interp_mod,
    jsonl as jsonl_mod,
    loadtest,
    navigate,
    navtree,
    ordercheck,
    run as run_mod,
    selfcheck,
)


def _noul_labels(tmp_path, name="labels.jsonl", n=40, multi_q=False):
    p = tmp_path / name
    rows = []
    for i in range(n):
        qs = {"q": {"type": "noul", "instructions": "Ok?", "gold": "yes" if i % 2 else "no"}}
        if multi_q:
            qs["q2"] = {"type": "noul", "instructions": "Sure?", "gold": "no" if i % 2 else "yes"}
        rows.append(json.dumps({"state": f"state {i}", "group": f"g{i}", "questions": qs}))
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


# -- 1. Shared path helpers: case-insensitivity + Unicode NFC/NFD normalization --------------------------------------

def test_derive_path_helpers_nfc_nfd_and_case_sensitivity(tmp_path, monkeypatch):
    """Shared path helpers handle NFC/NFD equivalence on normalization-insensitive filesystems, keep them distinct when
    normalization-sensitive, and preserve 1-to-1 case equality without casefold expansions."""
    nfc = tmp_path / "caf\u00e9.json"
    nfd = tmp_path / "cafe\u0301.json"
    upper_nfc = tmp_path / "CAF\u00c9.json"

    # Real filesystem check (macOS APFS is normalization-insensitive)
    real_ni = derive._dir_norm_insensitive(tmp_path)
    assert derive.same_destination(nfc, nfd) is real_ni
    if sys.platform == "darwin":
        assert real_ni is True
        assert derive.same_destination(nfc, nfd) is True
    # No stray probe files left behind
    assert list(tmp_path.iterdir()) == []

    # Normalization-sensitive (Linux ext4 / Windows NTFS): NFC and NFD are distinct
    assert derive.same_destination(nfc, nfd, ci_fn=lambda _: True, ni_fn=lambda _: False) is False
    assert derive.same_destination(nfc, nfd, ci_fn=lambda _: False, ni_fn=lambda _: False) is False
    assert derive.paths_overlap(tmp_path / "caf\u00e9", tmp_path / "cafe\u0301" / "sub",
                                ci_fn=lambda _: True, ni_fn=lambda _: False) is False

    # Case-sensitive APFS (ci=False, ni=True): same-case NFC/NFD collide, different-case do not
    assert derive.same_destination(nfc, nfd, ci_fn=lambda _: False, ni_fn=lambda _: True) is True
    assert derive.same_destination(upper_nfc, nfd, ci_fn=lambda _: False, ni_fn=lambda _: True) is False
    assert derive.paths_overlap(tmp_path / "caf\u00e9", tmp_path / "cafe\u0301" / "sub",
                                ci_fn=lambda _: False, ni_fn=lambda _: True) is True

    # Case-insensitive + normalization-insensitive (default macOS APFS): mixed case + NFC/NFD collide
    assert derive.same_destination(upper_nfc, nfd, ci_fn=lambda _: True, ni_fn=lambda _: True) is True
    # Windows NTFS (ci=True, ni=False): mixed case + NFC/NFD do not collide
    assert derive.same_destination(upper_nfc, nfd, ci_fn=lambda _: True, ni_fn=lambda _: False) is False

    # Sharp-s never expands to 'ss'
    assert derive.same_destination(tmp_path / "\u00df.json", tmp_path / "ss.json",
                                   ci_fn=lambda _: True, ni_fn=lambda _: True) is False

    # Read-only fallback probes existing non-ASCII entry without writing
    ro = tmp_path / "ro_dir"
    ro.mkdir()
    (ro / "caf\u00e9.txt").write_text("x", encoding="utf-8")

    def deny_open(*args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(os, "open", deny_open)
    assert derive._dir_norm_insensitive(ro) is real_ni
    assert [p.name for p in ro.iterdir()] == ["caf\u00e9.txt"]


def test_nfc_nfd_output_collisions_refused_in_cli_tools(tmp_path, monkeypatch):
    """CLI tools refuse NFC vs NFD colliding destinations on normalization-insensitive directories."""
    for mod in (calibrate, fd, feedback, finetune):
        monkeypatch.setattr(mod, "_dir_norm_insensitive", lambda _p: True)

    nfc = tmp_path / "caf\u00e9.json"
    nfd = tmp_path / "cafe\u0301.json"

    with pytest.raises(SystemExit, match="same file"):
        calibrate.options(calibrate.parser().parse_args([
            str(tmp_path / "in.jsonl"), "--out", str(nfc), "--save-rows", str(nfd),
        ]))

    train_in = tmp_path / "train.jsonl"
    train_in.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="same file"):
        fd.run(["fit", str(train_in), "--url", "http://127.0.0.1:8000", "--out", str(nfc), "--report", str(nfd)])

    log_p, labels_p = tmp_path / "log.jsonl", tmp_path / "labels.jsonl"
    log_p.write_text("", encoding="utf-8")
    labels_p.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="same file"):
        feedback.main([str(log_p), str(labels_p), "-o", str(nfc), "--report", str(nfd)])

    assert finetune._paths_overlap(tmp_path / "caf\u00e9", tmp_path / "cafe\u0301" / "sub") is True


# -- 2. basal/attach.py: case-insensitive base/out overlap -----------------------------------------------------------

def test_attach_refuses_case_insensitive_alias_and_nested_out(tmp_path, monkeypatch):
    """attach and check_out refuse case-insensitive aliases of the base directory (same or nested) before writing."""
    base = tmp_path / "BaseModel"
    base.mkdir()
    (base / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"real-weights")

    # Simulate case-insensitive filesystem so this test exercises the guard on Linux and macOS alike
    monkeypatch.setattr(derive, "_dir_case_insensitive", lambda _p: True)
    real_samefile = os.path.samefile
    monkeypatch.setattr(
        os.path, "samefile",
        lambda a, b: True if str(Path(a)).lower() == str(Path(b)).lower() else real_samefile(a, b),
    )

    alias = tmp_path / "basemodel"
    nested = tmp_path / "basemodel" / "attached"

    with pytest.raises(SystemExit, match="base model's own directory"):
        attach_mod.attach(base, alias, force=True)
    with pytest.raises(SystemExit, match="inside the base model's directory"):
        attach_mod.check_out(base, nested)
    with pytest.raises(SystemExit, match="inside the base model's directory"):
        attach_mod.attach(base, nested, force=True)

    assert (base / "model.safetensors").read_bytes() == b"real-weights"
    assert not (base / "model.safetensors").is_symlink()
    assert not (base / "attached").exists()


# -- 3. basal/interpolate.py, basal/fold.py, basal/adapter.py --------------------------------------------------------

def test_interpolate_refuses_source_output_overlap_and_skips_nested_hidden(tmp_path):
    """interpolate refuses --out overlapping old/new/meta_from and skips files inside nested hidden directories."""
    from tests.test_interpolate import make_ckpt

    old, _ = make_ckpt(tmp_path / "OldCkpt", 1)
    new, _ = make_ckpt(tmp_path / "NewCkpt", 2)
    meta, _ = make_ckpt(tmp_path / "MetaCkpt", 3)

    # Nested hidden directory under meta_from must not be copied, while normal nested file is copied
    (meta / "sub" / ".hidden").mkdir(parents=True)
    (meta / "sub" / ".hidden" / "temp.txt").write_text("secret", encoding="utf-8")
    (meta / "sub" / "keep.txt").write_text("ok", encoding="utf-8")

    # Output nested inside old / new / meta_from refused before creating directories or staging folders
    for target in (old / "merged", new / "merged", meta / "merged"):
        with pytest.raises(SystemExit, match="overlaps"):
            interp_mod.interpolate(old, new, 0.5, target, meta_from=meta)
        assert not target.exists()

    # Case-insensitive nested alias on APFS
    if (tmp_path / "oldckpt").exists() and os.path.samefile(old, tmp_path / "oldckpt"):
        with pytest.raises(SystemExit, match="overlaps"):
            interp_mod.interpolate(old, new, 0.5, tmp_path / "oldckpt" / "merged")
        assert not (old / "merged").exists()

    out = interp_mod.interpolate(old, new, 0.5, tmp_path / "merged_ok", meta_from=meta)
    assert (out / "sub" / "keep.txt").read_text(encoding="utf-8") == "ok"
    assert not (out / "sub" / ".hidden").exists()


def test_fold_refuses_source_output_overlap_and_case_insensitive_basal_json_calibration(tmp_path):
    """fold refuses --out overlapping --model and refuses --calibration BASAL.JSON / CONFIG.JSON / case-colliding
    files before writing anything."""
    from tests.test_engine import tiny as tiny_llama
    from tests.test_fold import CAL, save

    src = tmp_path / "SrcModel"
    save(tiny_llama(), src)

    # Overlapping --out inside source directory
    with pytest.raises(SystemExit, match="overlaps"):
        fold_mod.fold_checkpoint(src, src / "folded", 1.5)
    with pytest.raises(SystemExit, match="overlaps"):
        fold_mod.main(["--model", str(src), "--out", str(src / "folded")])
    assert not (src / "folded").exists()

    # Case-insensitive --calibration BASAL.JSON and Config.json refused on all platforms
    cal_dir = tmp_path / "cals"
    cal_dir.mkdir()
    for bad_name in ("BASAL.JSON", "Config.json", "bAsAl.JsOn"):
        bad_cal = cal_dir / bad_name
        bad_cal.write_text(json.dumps(CAL), encoding="utf-8")
        out = tmp_path / f"out_{bad_name}"
        with pytest.raises(SystemExit, match=bad_name):
            fold_mod.main(["--model", str(src), "--out", str(out), "--calibration", str(bad_cal)])
        assert not out.exists()

    # Case-colliding external CALIBRATION.HEADER.json (different contents from src/CALIBRATION.header.json) refused
    # on case-insensitive FS
    if derive._dir_case_insensitive(tmp_path):
        (src / "CALIBRATION.header.json").write_text(json.dumps(CAL), encoding="utf-8")
        diff_header = cal_dir / "CALIBRATION.HEADER.json"
        diff_header.write_text(json.dumps(dict(CAL, temperature_per_prim={"choice": 3.0})), encoding="utf-8")
        out_ci = tmp_path / "out_ci"
        with pytest.raises(SystemExit, match="CALIBRATION.HEADER.json"):
            fold_mod.main(["--model", str(src), "--out", str(out_ci), "--calibration", str(diff_header)])
        assert not out_ci.exists()

    # Lowercase calibration.json writes safely to CALIBRATION.folded.calibration.json without colliding with
    # out/CALIBRATION.json (even on case-insensitive FS)
    lower_cal = cal_dir / "calibration.json"
    lower_cal.write_text(json.dumps(dict(CAL, temperature_per_prim={"choice": 3.0, "noul": 1.2})), encoding="utf-8")
    out_lower = tmp_path / "out_lower"
    fold_mod.main(["--model", str(src), "--out", str(out_lower), "--calibration", str(lower_cal)])
    assert (out_lower / "CALIBRATION.json").is_file()
    assert (out_lower / "CALIBRATION.folded.calibration.json").is_file()
    assert json.loads((out_lower / "CALIBRATION.folded.calibration.json").read_text(encoding="utf-8"))[
        "temperature_per_prim"]["choice"] == pytest.approx(3.0 / 1.5)
    assert json.loads((out_lower / "CALIBRATION.json").read_text(encoding="utf-8"))[
        "temperature_per_prim"]["choice"] == pytest.approx(CAL["temperature_per_prim"]["choice"] / 1.5)


def test_adapter_refuses_out_overlapping_model_or_adapter(tmp_path, monkeypatch):
    """basal-fuse-adapter and fuse_checkpoint refuse --out overlapping --model or --adapter before writing."""
    from tests.test_adapter import bf16_llama, deltas, write_adapter

    md = tmp_path / "BaseModel"
    bf16_llama(md)
    ad_dir = write_adapter(tmp_path / "MyAdapter", "peft", deltas())
    ad = adapter_mod.read(ad_dir)

    for target in (md / "fused", ad_dir / "fused"):
        with pytest.raises(SystemExit, match="overlaps"):
            adapter_mod.fuse_checkpoint(md, ad, target)
        assert not target.exists()

        monkeypatch.setattr(sys, "argv", [
            "basal-fuse-adapter", "--model", str(md), "--adapter", str(ad_dir), "--out", str(target),
        ])
        with pytest.raises(SystemExit, match="overlaps"):
            adapter_mod.main()
        assert not target.exists()


# -- 4. basal/finetune.py: input deletion protection, hf_quant_config, task-group split, negative eval-max -----------

def test_finetune_refuses_labelled_input_colliding_with_stale_or_written_targets(tmp_path):
    """--force refuses labelled input colliding with CALIBRATION*, exit_heads/*, lora/*, hf_quant_config.json,
    basal.json, or case-aliased heldout.jsonl before modifying any file."""
    src = tmp_path / "base"
    src.mkdir()
    (src / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    sample = json.dumps({"state": "s", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}) + "\n"
    cal_in = out / "CALIBRATION_train.jsonl"
    cal_in.write_text(sample, encoding="utf-8")
    hfq_in = out / "hf_quant_config.json"
    hfq_in.write_text(sample, encoding="utf-8")
    (out / "exit_heads").mkdir()
    eh_in = out / "exit_heads" / "data.jsonl"
    eh_in.write_text(sample, encoding="utf-8")
    (out / "lora").mkdir()
    lora_in = out / "lora" / "data.jsonl"
    lora_in.write_text(sample, encoding="utf-8")
    hard_cal = tmp_path / "hard_cal.jsonl"
    os.link(cal_in, hard_cal)

    for inp in (cal_in, hfq_in, eh_in, lora_in, hard_cal):
        with pytest.raises(SystemExit, match="collides"):
            finetune.main([str(inp), "--model", str(src), "--out", str(out), "--force"])

    # Every original file stays untouched
    for p in (cal_in, hfq_in, eh_in, lora_in):
        assert p.read_text(encoding="utf-8") == sample


def test_finetune_clean_stale_removes_hf_quant_config(tmp_path):
    """clean_stale removes stale hf_quant_config.json while derive.stale keeps it for fold/attach on ModelOpt models."""
    assert derive.stale("hf_quant_config.json") is False
    out = tmp_path / "out"
    out.mkdir()
    (out / "hf_quant_config.json").write_text('{"quantization": {"quant_algo": "FP8"}}', encoding="utf-8")
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    finetune.clean_stale(out)
    assert not (out / "hf_quant_config.json").exists()
    assert (out / "keep.txt").exists()


def test_finetune_split_links_task_groups_without_leakage_or_task_only_lines(tmp_path):
    """A task question's group on an eligible line links into the union-find so training and heldout groups stay
    disjoint, while task-only lines remain excluded and split anchors stay preserved."""
    # Pick two groups that hash to opposite sides of holdout=0.25, seed=0
    g_train = next(f"group{i}" for i in range(100) if not finetune.in_holdout(f"group{i}", 0.25, 0))
    g_held = next(f"group{i}" for i in range(100) if finetune.in_holdout(f"group{i}", 0.25, 0))
    g_task_only = "task_only_group"

    noul = {"type": "noul", "instructions": "Ok?", "gold": "yes"}
    cls = {"type": "classify", "labels": ["a", "b"], "gold": "a"}
    lines = [
        # Line 1: noul has g_held, classify has g_train -> linked with Line 2 via g_train, anchored on g_held!
        {"state": "s1", "questions": {"q": dict(noul, group=g_held), "c": dict(cls, group=g_train)}},
        # Line 2: noul has g_train -> must go to the SAME side as Line 1 (heldout)!
        {"state": "s2", "questions": {"q": dict(noul, group=g_train)}},
        # Line 3: task-only -> must stay in neither train nor heldout!
        {"state": "s3", "questions": {"c": dict(cls, group=g_task_only)}},
        # Additional independent lines to ensure both train and heldout are populated
        *[{"state": f"x{i}", "group": f"indep_{i}", "questions": {"q": noul}} for i in range(30)],
    ]
    p = tmp_path / "data.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    train, held, skipped = finetune.split(p, holdout=0.25, seed=0)
    assert skipped == {"task": 2}

    train_groups = {d["group"] for _, d in train}
    held_records = [json.loads(line) for line in held]
    held_groups = set()
    for rec in held_records:
        if rec.get("group") is not None:
            held_groups.add(str(rec["group"]))
        for q in rec["questions"].values():
            if q.get("group") is not None:
                held_groups.add(str(q["group"]))

    # Disjointness across all decision and task groups
    assert not (train_groups & held_groups)
    # Both line 1 and line 2 landed together in heldout (anchored on line 1's first decision group g_held)
    assert g_held in held_groups and g_train in held_groups
    assert g_train not in train_groups
    # Task-only line 3 is in neither side
    assert g_task_only not in held_groups and g_task_only not in train_groups
    assert all(rec["state"] != "s3" for rec in held_records)


def test_finetune_rejects_negative_eval_max(monkeypatch, capsys):
    """Negative --eval-max is rejected at argument parsing while --eval-max 0 is accepted."""
    monkeypatch.setattr(finetune, "resolve", lambda *a, **k: pytest.fail("resolved"))
    with pytest.raises(SystemExit) as e:
        finetune.main(["data.jsonl", "--model", "m", "--out", "o", "--eval-max", "-1"])
    assert e.value.code == 2 and "--eval-max" in capsys.readouterr().err


# -- 5. basal/agree.py: alternate tokenizer validation & freeing previous backend ------------------------------------

def test_agree_validates_alt_tokenizer_rendered_prompts_and_code_ids(tmp_path, monkeypatch):
    """Alternate weights with identical PROBE tokenization but different chat_template or option-code IDs are refused
    before loading any backend, for both --backends and --reference."""
    from transformers import AutoTokenizer
    from tests.test_agree import Tok

    class DifferentTemplateTok(Tok):
        def apply_chat_template(self, msgs, **_):
            return "".join(f"[{m['role']}] {m['content']}\n" for m in msgs)

    class DifferentCodeTok(Tok):
        def _ids(self, text):
            return [200 + ord(t) - 64 if len(t) == 1 and "A" <= t <= "Z" else super()._ids(t)[0]
                    for t in __import__("re").findall(r"[A-Za-z]+|.", text, __import__("re").S)]

    base_tok = Tok()
    diff_tpl = DifferentTemplateTok()
    diff_code = DifferentCodeTok()
    # Both still tokenize PROBE identically!
    assert diff_tpl(agree.PROBE).input_ids == base_tok(agree.PROBE).input_ids
    assert diff_code(agree.PROBE).input_ids == base_tok(agree.PROBE).input_ids

    toks = {"base": base_tok, "diff_tpl": diff_tpl, "diff_code": diff_code, "same": Tok()}
    monkeypatch.setattr("basal.engine.resolve", lambda name: name)
    monkeypatch.setattr(agree, "model_format", lambda md: 1)
    monkeypatch.setattr("basal.server.model_identity", lambda name, md: (name, "rev"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda path: toks[str(path)])
    monkeypatch.setattr(agree, "backend_factory", lambda *a, **k: pytest.fail("must refuse before building backend"))

    for argv in (
        ["--model", "base", "--backends", "eager=diff_tpl", "--n-single", "1", "--n-multi", "0", "--n-long", "0", "--cache", ""],
        ["--model", "base", "--backends", "eager=diff_code", "--n-single", "1", "--n-multi", "0", "--n-long", "0", "--cache", ""],
        ["--model", "base", "--reference", "eager-fp32=diff_tpl", "--backends", "eager", "--n-single", "1", "--n-multi", "0", "--n-long", "0", "--cache", ""],
    ):
        with pytest.raises(SystemExit, match="different tokenizer"):
            agree.main(argv)

    # Matching alternate tokenizer passes validation
    built = []

    class DummyBE:
        def run_shared(self, groups):
            return [[[0.9, 0.1] for _ in ids] for _, ids in groups]

    monkeypatch.setattr(agree, "backend_factory", lambda spec, *a, **k: lambda: built.append(spec) or DummyBE())
    assert agree.main(["--model", "base", "--backends", "eager=same", "--n-single", "1", "--n-multi", "0", "--n-long", "0", "--cache", ""]) == 0
    assert built == ["eager-fp32", "eager=same"]


def test_agree_frees_previous_backend_before_loading_next(monkeypatch):
    """Previous reference and candidate backends (including cyclic objects and .llm handles) are garbage-collected
    before the next backend is constructed."""
    from transformers import AutoTokenizer
    from tests.test_agree import Tok

    refs = {}
    alive_at_build = {}

    class TrackedBE:
        def __init__(self, spec):
            self.spec = spec
            self.llm = object()
            self.cycle = self  # cyclic reference to ensure gc.collect() runs AFTER caller drops reference

        def run_shared(self, groups):
            return [[[0.9, 0.1] for _ in ids] for _, ids in groups]

    def make_factory(spec, md, a, fmt):
        def _build():
            alive_at_build[spec] = {k: (r() is not None) for k, r in refs.items()}
            be = TrackedBE(spec)
            refs[spec] = weakref.ref(be)
            return be
        return _build

    monkeypatch.setattr("basal.engine.resolve", lambda name: name)
    monkeypatch.setattr(agree, "model_format", lambda md: 1)
    monkeypatch.setattr("basal.server.model_identity", lambda name, md: ("m", "rev"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(agree, "backend_factory", make_factory)
    monkeypatch.setattr("basal.bench.reset_memory", lambda: None)

    rc = agree.main([
        "--model", "m", "--reference", "ref", "--backends", "cand1", "cand2",
        "--n-single", "1", "--n-multi", "0", "--n-long", "0", "--cache", "",
    ])
    assert rc == 0
    gc.collect()
    assert alive_at_build["cand1"] == {"ref": False}
    assert alive_at_build["cand2"] == {"ref": False, "cand1": False}
    assert refs["cand2"]() is None


# -- 6. basal/calibrate.py & basal/selfcheck.py ----------------------------------------------------------------------

def test_calibrate_and_selfcheck_uncalibrated_check_prefix_calibration():
    """Both calibrate.uncalibrated and selfcheck.uncalibrated reject non-1.0 prefix temperatures and reject non-null
    prefix_calibration_sha256 when prefix temperatures are unreported."""
    calibrated_entries = [
        {"temperature_per_prim": {"choice": 1.0}, "prefix_temperature_per_prim": {"choice": 1.4}},
        {"temperature_per_prim": {}, "prefix_temperature_per_bucket": {"choice": {"2-10": 1.6}}},
        {"temperature_per_prim": {}, "prefix_calibration_sha256": "a" * 64},
    ]
    for entry in calibrated_entries:
        assert selfcheck.uncalibrated(entry) is False
        with pytest.raises(SystemExit, match="--no-calibration"):
            calibrate.uncalibrated(entry, "http://127.0.0.1:8000")

    raw_entries = [
        {"temperature_per_prim": {}, "prefix_calibration_sha256": None},
        {"temperature_per_prim": {"choice": 1.0}, "prefix_calibration_sha256": "a" * 64,
         "prefix_temperature_per_prim": {"choice": 1.0},
         "prefix_temperature_per_bucket": {"choice": {"2-10": 1.0}}},
        {"temperature_per_prim": {}, "prefix_temperature_per_prim": {}, "prefix_temperature_per_bucket": {}},
    ]
    for entry in raw_entries:
        assert selfcheck.uncalibrated(entry) is True
        assert calibrate.uncalibrated(entry, "http://127.0.0.1:8000") is entry


def test_calibrate_dual_reading_prefix_and_auto_layouts(tmp_path, monkeypatch):
    """Forced prefix dual-reading uses prefix_layout; auto dual-reading records per-row layouts, refuses mixed-layout
    certificates, and records prefix_layout when all requests are multi-question."""
    def install_server(entry):
        def fake_get(url, **kw):
            if url.endswith("/v1/capabilities"):
                return SimpleNamespace(status_code=200, json=lambda: {"router": None})
            return SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})
        monkeypatch.setattr(httpx, "get", fake_get)

    async def ok_http(endpoint, bs, *rest):
        return [{
            "model": "dual-m",
            "answers": {qn: {"probabilities": {"true": 0.8, "false": 0.2}} for qn in b["questions"]},
        } for b in bs]

    monkeypatch.setattr(calibrate, "over_http", ok_http)

    # 1. Forced dual_reading == "prefix"
    prefix_entry = {
        "name": "dual-m", "mode": "eager", "prompt_format": 2, "orders": 1, "layout": None,
        "dual_reading": "prefix", "prefix_layout": "header",
        "temperature_per_prim": {}, "prefix_temperature_per_prim": {},
    }
    install_server(prefix_entry)
    a_ok = calibrate.parser().parse_args(["in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration"])
    c = calibrate.http_context(a_ok)
    assert c.layout == "header" and a_ok.layout == "header"
    with pytest.raises(SystemExit, match="layout"):
        calibrate.http_context(calibrate.parser().parse_args([
            "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--layout", "canonical",
        ]))
    single_labels = _noul_labels(tmp_path, "single.jsonl", n=30, multi_q=False)
    out_prefix = tmp_path / "cal_prefix.json"
    calibrate.main([str(single_labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out_prefix)])
    assert json.loads(out_prefix.read_text(encoding="utf-8"))["fitted_on"]["layout"] == "header"

    # 2. dual_reading == "auto" with prefix_layout="header" vs layout=None ("canonical")
    auto_entry = dict(prefix_entry, dual_reading="auto")
    install_server(auto_entry)

    # All multi-question requests -> records "header"
    multi_labels = _noul_labels(tmp_path, "multi.jsonl", n=30, multi_q=True)
    out_multi = tmp_path / "cal_multi.json"
    rows_multi = tmp_path / "rows_multi.jsonl"
    calibrate.main([str(multi_labels), "--url", "http://127.0.0.1:8000", "--no-calibration",
                    "--save-rows", str(rows_multi), "--out", str(out_multi)])
    assert json.loads(out_multi.read_text(encoding="utf-8"))["fitted_on"]["layout"] == "header"
    saved_lines = [json.loads(x) for x in rows_multi.read_text(encoding="utf-8").splitlines()]
    assert saved_lines[0]["layout"] == "header"
    assert all(r["layout"] == "header" for r in saved_lines[1:])

    # Mixed 1-question and multi-question requests -> refuses certificate; --save-rows still records per-row layouts
    mixed_labels = tmp_path / "mixed.jsonl"
    mixed_labels.write_text(
        "\n".join([
            json.dumps({"state": "s1", "group": "g1", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}),
            json.dumps({"state": "s2", "group": "g2", "questions": {
                "q": {"type": "noul", "instructions": "?", "gold": "yes"},
                "q2": {"type": "noul", "instructions": "?", "gold": "no"},
            }}),
        ]) + "\n",
        encoding="utf-8",
    )
    out_mixed = tmp_path / "cal_mixed.json"
    with pytest.raises(SystemExit, match="--dual-reading two-way or --dual-reading prefix"):
        calibrate.main([str(mixed_labels), "--url", "http://127.0.0.1:8000", "--no-calibration", "--out", str(out_mixed)])
    assert not out_mixed.exists()

    rows_mixed = tmp_path / "rows_mixed.jsonl"
    with pytest.raises(SystemExit, match="--dual-reading two-way or --dual-reading prefix"):
        calibrate.main([str(mixed_labels), "--url", "http://127.0.0.1:8000", "--no-calibration",
                        "--save-rows", str(rows_mixed), "--out", str(out_mixed)])
    assert not out_mixed.exists()
    mixed_saved = [json.loads(x) for x in rows_mixed.read_text(encoding="utf-8").splitlines()]
    assert mixed_saved[0]["layout"] == "mixed"
    assert [r["layout"] for r in mixed_saved[1:]] == ["canonical", "header", "header"]

    # Refitting mixed-layout rows file is also refused
    with pytest.raises(SystemExit, match="mixed layouts"):
        calibrate.main([str(rows_mixed), "--from-rows", "--no-calibration", "--out", str(out_mixed)])
    assert not out_mixed.exists()


def test_calibrate_fp8_experimental_http_local_and_serve_hint(tmp_path, monkeypatch):
    """--fp8-experimental on is tracked in http_context, local_context, and _serve_hint, and conflicts on --url are refused."""
    def install_mode(mode):
        entry = {"name": "m", "mode": mode, "prompt_format": 2, "orders": 1, "layout": None, "temperature_per_prim": {}}
        monkeypatch.setattr(
            httpx, "get",
            lambda url, **kw: SimpleNamespace(
                status_code=200,
                json=(lambda: {"router": None}) if url.endswith("/v1/capabilities") else (lambda: {"models": [entry]}),
            ),
        )

    install_mode("fp8 (experimental)")
    a_ok = calibrate.parser().parse_args([
        "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--fp8-experimental", "on",
    ])
    c_ok = calibrate.http_context(a_ok)
    assert c_ok.fp8_experimental is True
    assert "--fp8-experimental on" in calibrate._serve_hint(a_ok, c_ok)

    install_mode("fp8")
    with pytest.raises(SystemExit, match="--fp8-experimental on"):
        calibrate.http_context(calibrate.parser().parse_args([
            "in.jsonl", "--url", "http://127.0.0.1:8000", "--no-calibration", "--fp8-experimental", "on",
        ]))

    # local_context propagates mode_label and fp8_experimental into c.mode, c.fp8_experimental, c.engine, and _serve_hint
    md = tmp_path / "m"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")

    class FakeServer:
        def __init__(self, args):
            self.kind = "graph"
            self.fmt = 2
            self.orders = 1
            self.backend = SimpleNamespace(preset=None)
            self.llama_graph = False
            self.mlx_metal = False
            self.fp8_experimental = True
            self.mode_label = "fp8 (experimental)"
            self.layout = "canonical"
            self.md = md
            self.adapter = None
            self.dual = False

    monkeypatch.setattr(calibrate, "Server", FakeServer)
    a_loc = calibrate.parser().parse_args([
        "in.jsonl", "--model", str(md), "--mode", "fp8", "--fp8-experimental", "on", "--no-calibration",
    ])
    _, c_loc = calibrate.local_context(a_loc)
    assert c_loc.mode == "fp8 (experimental)"
    assert c_loc.fp8_experimental is True
    assert "--fp8-experimental on" in c_loc.engine
    assert "--fp8-experimental on" in calibrate._serve_hint(a_loc, c_loc)

    # _serve_hint checks fp8_experimental even when c.mode is plain "fp8"
    c_flag = argparse.Namespace(mode="fp8", fp8_experimental=True, mlx_metal=False, llama_graph=False,
                                fmt=2, orders=1, layout="canonical", explicit_layout=False)
    assert "--fp8-experimental on" in calibrate._serve_hint(a_loc, c_flag)


def test_calibrate_sample_size_no_false_impossibility_on_uneven_groups():
    """Uneven group sizes with >= need distinct FIT groups do not emit a categorical impossibility warning when a
    high-confidence subset can certify; < need distinct FIT groups still warn."""
    fit_g = [f"fg{i}" for i in range(400) if not calibrate.is_cert(f"fg{i}")]
    cert_g = [f"cg{i}" for i in range(400) if calibrate.is_cert(f"cg{i}")]

    # 60 distinct FIT groups: 59 singletons (conf 0.99, correct) + 1 large group with 200 low-conf wrong rows + 1 high-conf correct row
    rows = [dict(prim="noul", p=[0.99, 0.01], gold=0, group=fit_g[i], family="f", keys=["true", "false"])
            for i in range(60)]
    rows += [dict(prim="noul", p=[0.55, 0.45], gold=1, group=fit_g[0], family="f", keys=["true", "false"])
             for _ in range(200)]
    rows += [dict(prim="noul", p=[0.99, 0.01], gold=0, group=cert_g[i], family="f", keys=["true", "false"])
             for i in range(30)]

    # Whole-FIT effective count is tiny (<< 59), yet 60 distinct FIT groups CAN certify max_error 0.05
    deff = calibrate.design_effect_of([r["group"] for r in rows if not calibrate.is_cert(r["group"])])
    assert calibrate.effective(260, 0, deff)[0] < calibrate.accepted_needed(0.05)
    assert calibrate.sample_size(rows, [], [0.05]) == []

    cal, _ = calibrate.fit(rows, {"temperature_per_prim": {"noul": 1.0}}, [0.05], min_per_type=10 ** 9, min_blend=0)
    assert cal["thresholds"]["0.05"]["per_type"]["noul"]["confidence"] is not None

    # Truly insufficient distinct FIT groups (50 < 59) still produce the categorical warning
    small_rows = [dict(prim="noul", group=fit_g[i // 10]) for i in range(500)]
    warns = calibrate.sample_size(small_rows, [], [0.05])
    assert len(warns) == 1 and "will not be certified at max_error 0.05" in warns[0]


def test_selfcheck_make_reference_rejects_truncated_response(tmp_path, monkeypatch):
    """make_reference refuses a truncated server response (usage.truncated) naming req['id'] and writes no file."""
    reqs = selfcheck.build_requests()
    target_id = reqs[1]["id"]
    calls = {"n": 0}

    def fake_call(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        idx = calls["n"]
        calls["n"] += 1
        def _keys(q):
            t = q.get("type", "choice")
            if t == "noul":
                return ["true", "false"]
            crit = q.get("criteria")
            if t == "score" and isinstance(crit, list):
                return [str(i) for i in range(len(crit))]
            return list(crit) if isinstance(crit, dict) else [str(x) for x in (crit or ())]

        answers = {
            k: {"type": q["type"], "probabilities": {opt: 1.0 / len(ks) for opt in ks}}
            for k, q in body["questions"].items()
            for ks in [_keys(q)]
        }
        return {"answers": answers, "usage": {"truncated": idx == 1}}

    monkeypatch.setattr(selfcheck, "call", fake_call)
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match=target_id):
        selfcheck.make_reference("http://x", str(out))
    assert not out.exists()


# -- 7. basal/feedback.py: type-preserving JSON equality for label conflicts -----------------------------------------

def test_feedback_json_eq_distinguishes_bool_int_float_and_nested_structures(tmp_path):
    """True != 1, False != 0, and 1 != 1.0 conflict in both single-id and dual-id merges while None remains absent."""
    from tests.test_feedback import files, line

    assert feedback._json_eq(True, 1) is False
    assert feedback._json_eq(False, 0) is False
    assert feedback._json_eq(1, 1.0) is False
    assert feedback._json_eq({"a": True, "b": [1, 2]}, {"b": [1, 2], "a": True}) is True
    assert feedback._json_eq({"a": True}, {"a": 1}) is False
    assert feedback._json_eq([True], [1]) is False

    log = [
        line("http-1", "a", own_id="body-1"),
        line("http-2", "b", own_id="body-2"),
        line("http-3", "c", own_id="body-3"),
    ]
    labels = [
        # Same id: True vs 1 -> conflict!
        {"id": "body-1", "gold": {"late": True, "dept": "tech"}},
        {"id": "body-1", "gold": {"late": 1}},
        # Dual id (request_id vs body id): False vs 0 -> conflict!
        {"id": "http-2", "gold": {"late": False, "dept": "billing"}},
        {"id": "body-2", "gold": {"late": 0}},
        # None remains absent and does not conflict with False
        {"id": "http-3", "gold": {"late": None}},
        {"id": "body-3", "gold": {"late": False}},
    ]
    out, rep = feedback.join(*files(tmp_path, log, labels))
    assert rep["conflicts"] == [("body-1", "late"), ("body-2", "late")]
    got = {r["id"]: {q: v["gold"] for q, v in r["questions"].items()} for r in out}
    assert got == {
        "body-1": {"dept": "tech"},
        "body-2": {"dept": "billing"},
        "body-3": {"late": False},
    }


# -- 8. basal/gguf_export.py: named choice dict with value + description ---------------------------------------------

def test_gguf_systemone_template_keeps_named_choice_value_description_dict_as_json():
    """Named choice dicts with {'value', 'description'} stay JSON matching basal-serve while LM Studio numeric wrappers
    still unwrap cleanly."""
    from tests.test_systemone_gguf import Tok, basal_prompt, template

    tok = Tok()
    t = template(tok)
    state = "Customer asks about a duplicate charge."

    # Native System One choice with named keys and {"value", "description"} dict descriptions
    native = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {
            "billing": {"value": "internal", "description": "invoice problem"},
            "shipping": {"value": "external", "description": "delivery issue"},
        },
    }
    rendered = gguf_export.render_systemone(t, state, native)
    assert rendered == basal_prompt(tok, state, native)
    assert "billing:" in rendered and '"value": "internal"' in rendered

    # Mixed numeric key with wrapper dict + plain string must not unwrap either
    mixed = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"0": {"value": "internal", "description": "inv"}, "1": "shipping"},
    }
    assert gguf_export.render_systemone(t, state, mixed) == basal_prompt(tok, state, mixed)

    # Documented LM Studio numeric-key wrapper continues to unwrap identically
    lmstudio = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {
            "0": {"value": "billing", "description": "invoice problem"},
            "1": {"value": "shipping", "description": "delivery issue"},
        },
    }
    equiv = {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "invoice problem", "shipping": "delivery issue"},
    }
    assert gguf_export.render_systemone(t, state, lmstudio) == basal_prompt(tok, state, equiv)


# -- 9. basal/run.py: lone surrogate in batch id ---------------------------------------------------------------------

def test_run_lone_surrogate_id_writes_valid_jsonl_and_resumes(tmp_path):
    """A lone surrogate in a batch item's id is serialized with ensure_ascii=True so writing succeeds and resume matches."""
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text(
        '{"id": "bad\\ud800id", "state": "S1", "question": "Q?", "options": ["a", "b"], "gold": 0}\n'
        '{"id": "ok2", "state": "S2", "question": "Q?", "options": ["a", "b"], "gold": 0}\n',
        encoding="utf-8",
    )

    calls = {"n": 0}

    def interrupt_on_second(r):
        if r.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "m", "mode": "fast"}]})
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("interrupted")
        return httpx.Response(200, json={"model": "m", "usage": {"latency_ms": 1.0}, "answers": {
            "q": {"type": "choice", "confidence": 0.9, "probabilities": {"0": 0.9, "1": 0.1}}}})

    a = argparse.Namespace(input=str(inp), output=str(out), url="http://basal/v1/systemone",
                           concurrency=1, early_exit=None, preset=None, lang=None, restart=False)
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(interrupt_on_second)))

    # Resume must keep line 1 (with lone-surrogate id) and only send line 2!
    sent = []

    def finish_handler(r):
        if r.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "m", "mode": "fast"}]})
        sent.append(json.loads(r.content))
        return httpx.Response(200, json={"model": "m", "usage": {"latency_ms": 1.0}, "answers": {
            "q": {"type": "choice", "confidence": 0.9, "probabilities": {"0": 0.9, "1": 0.1}}}})

    asyncio.run(run_mod.run(a, transport=httpx.MockTransport(finish_handler)))
    assert len(sent) == 1 and sent[0]["state"] == "S2"
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["bad\ud800id", "ok2"]
    assert all("error" not in r and r["correct"] is True for r in rows)


# -- 10. basal/navtree.py & basal/navigate.py ------------------------------------------------------------------------

def test_navtree_documents_skips_hardlink_and_case_alias(tmp_path):
    """navtree.documents skips output files across hard links and case-insensitive aliases."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nAlpha passage.", encoding="utf-8")
    tree_in_docs = docs / "tree.jsonl"
    tree_in_docs.write_text('{"id": "bad", "text": "Should be skipped."}\n', encoding="utf-8")

    hard = tmp_path / "hard_tree.jsonl"
    os.link(tree_in_docs, hard)
    found = [d[0] for d in navtree.documents([docs], skip=[hard])]
    assert found == ["a"]

    if derive._dir_case_insensitive(docs):
        found_ci = [d[0] for d in navtree.documents([docs], skip=[docs / "TREE.JSONL"])]
        assert found_ci == ["a"]


def test_navigate_refuses_directory_out_and_input_collisions(tmp_path, monkeypatch):
    """navigate refuses existing directories as -o and refuses -o colliding with tree, labels, or build inputs."""
    doc = tmp_path / "doc.md"
    doc.write_text("# Doc\n\nSome text.", encoding="utf-8")
    tree_p = tmp_path / "tree.jsonl"
    navigate.Tree([{"id": "p1", "parent": None, "kind": "page", "text": "Doc"}]).save(tree_p)
    labels_p = tmp_path / "labels.jsonl"
    labels_p.write_text('{"query": "q", "pages": ["p1"]}\n', encoding="utf-8")
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()

    # Existing directory rejected for both build and calibrate
    with pytest.raises(SystemExit, match="is a directory"):
        navigate.main(["build", str(doc), "-o", str(out_dir)])
    with pytest.raises(SystemExit, match="is a directory"):
        navigate.main(["calibrate", str(tree_p), str(labels_p), "-o", str(out_dir)])

    # Input/output collisions refused before modifying inputs
    hard_doc = tmp_path / "hard_doc.md"
    os.link(doc, hard_doc)
    for target in (doc, hard_doc):
        with pytest.raises(SystemExit, match="points to input"):
            navigate.main(["build", str(doc), "-o", str(target)])
    assert doc.read_text(encoding="utf-8") == "# Doc\n\nSome text."

    hard_tree = tmp_path / "hard_tree.jsonl"
    os.link(tree_p, hard_tree)
    for target in (tree_p, hard_tree, labels_p):
        with pytest.raises(SystemExit, match="points to"):
            navigate.main(["calibrate", str(tree_p), str(labels_p), "-o", str(target)])


# -- 11. basal/loadtest.py & CLI pre-flight output checks ------------------------------------------------------------

def test_loadtest_decisions_per_s_scales_with_questions_per_request(monkeypatch, capsys):
    """decisions_per_s counts decisions (len(ok) * questions_per_request / wall) while requests_per_s counts requests."""
    from tests.test_loadtest_errors import args, client

    one = dict(state="s", question="q", options=["a", "b"])
    monkeypatch.setattr(loadtest, "questions_or_exit", lambda path, n: [one] * n)
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client([]))

    asyncio.run(loadtest.run(args(questions_per_request=4, n_seq=3, n_conc=4)))
    out = json.loads(capsys.readouterr().out)
    assert out["questions_per_request"] == 4
    assert out["decisions_per_s"] == pytest.approx(out["questions_per_s"], rel=1e-2)
    assert out["decisions_per_s"] == pytest.approx(4 * out["requests_per_s"], rel=1e-2)


def test_preflight_out_checks_fail_fast_before_model_or_server(tmp_path, monkeypatch):
    """selfcheck, ordercheck, bench, agree, identity, and loadtest fail fast on invalid --out before loading models
    or sending inference requests."""
    existing_dir = tmp_path / "adir"
    existing_dir.mkdir()
    regular_file = tmp_path / "afile"
    regular_file.write_text("x", encoding="utf-8")

    # selfcheck.make_reference: existing dir fails before any call; missing parent fails before /v1/systemone
    monkeypatch.setattr(selfcheck, "call", lambda *a, **k: pytest.fail("must refuse dir before HTTP"))
    with pytest.raises(SystemExit, match="is a directory"):
        selfcheck.make_reference("http://x", str(existing_dir))

    seen_paths = []

    def models_only(url, path, body=None, timeout=300, key=None):
        seen_paths.append(path)
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        pytest.fail("must refuse missing parent before /v1/systemone")

    monkeypatch.setattr(selfcheck, "call", models_only)
    with pytest.raises(SystemExit, match="does not exist"):
        selfcheck.make_reference("http://x", str(tmp_path / "nodir" / "ref.json"))
    assert seen_paths == ["/v1/models"]

    # ordercheck: existing dir refused before resolve
    monkeypatch.setattr(ordercheck, "resolve", lambda *a, **k: pytest.fail("must refuse before resolve"))
    with pytest.raises(SystemExit, match="is a directory"):
        ordercheck.main(["--model", "m", "--out", str(existing_dir)])

    # bench: existing dir & file-as-parent refused before resolve
    monkeypatch.setattr(bench_mod, "resolve", lambda *a, **k: pytest.fail("must refuse before resolve"))
    for bad_out, pat in ((existing_dir, "is a directory"), (regular_file / "out.json", "is not a directory")):
        monkeypatch.setattr(sys, "argv", ["basal-bench", "--model", "m", "--modes", "eager", "--out", str(bad_out)])
        with pytest.raises(SystemExit, match=pat):
            bench_mod.main()

    # agree: existing dir & file-as-parent refused before resolve
    monkeypatch.setattr("basal.engine.resolve", lambda *a, **k: pytest.fail("must refuse before resolve"))
    for bad_out, pat in ((existing_dir, "is a directory"), (regular_file / "out.json", "is not a directory")):
        with pytest.raises(SystemExit, match=pat):
            agree.main(["--model", "m", "--backends", "eager", "--out", str(bad_out)])

    # identity: existing dir & file-as-parent refused before resolve
    monkeypatch.setattr(identity_mod, "resolve", lambda *a, **k: pytest.fail("must refuse before resolve"))
    for bad_out, pat in ((existing_dir, "is a directory"), (regular_file / "out.json", "is not a directory")):
        with pytest.raises(SystemExit, match=pat):
            identity_mod.main(["--model", "m", "--out", str(bad_out)])

    # loadtest: existing dir & file-as-parent refused before run
    monkeypatch.setattr(loadtest, "run", lambda a: pytest.fail("must refuse before run"))
    for bad_out, pat in ((existing_dir, "is a directory"), (regular_file / "out.json", "is not a directory")):
        monkeypatch.setattr(sys, "argv", ["basal-loadtest", "--synthetic", "200", "--out", str(bad_out)])
        with pytest.raises(SystemExit, match=pat):
            loadtest.main()


# -- 12. Unicode singleton tails, attach OWN safety, interpolate meta_from, jsonl write_json, calibrate dual-reading --

def test_derive_tails_match_unicode_singletons_truth_table_and_live_fs(tmp_path):
    """Unicode singletons where both ci-only and ni-only match (Angstrom/A-ring, Kelvin/K, Ohm/Omega) evaluate
    (ci or ni) across all four (ci, ni) combinations and match live filesystem semantics."""
    singletons = [("\u212b", "\u00c5"), ("\u212a", "K"), ("\u2126", "\u03a9")]
    real_ci = derive._dir_case_insensitive(tmp_path)
    real_ni = derive._dir_norm_insensitive(tmp_path)

    for a_ch, b_ch in singletons:
        pa, pb = tmp_path / f"f_{a_ch}.json", tmp_path / f"f_{b_ch}.json"
        da, db = tmp_path / f"d_{a_ch}", tmp_path / f"d_{b_ch}" / "sub"

        # Live filesystem behavior (True on macOS APFS)
        expected_live = real_ci or real_ni
        assert derive.same_destination(pa, pb) is expected_live
        assert derive.paths_overlap(da, db) is expected_live
        if sys.platform == "darwin":
            assert expected_live is True

        # Full mocked (ci, ni) truth table
        for ci in (False, True):
            for ni in (False, True):
                want = ci or ni
                assert derive.same_destination(pa, pb, ci_fn=lambda _, v=ci: v, ni_fn=lambda _, v=ni: v) is want
                assert derive.paths_overlap(da, db, ci_fn=lambda _, v=ci: v, ni_fn=lambda _, v=ni: v) is want

    # Multi-component pairs combining a singleton with a case-only or norm-only difference
    for ci in (False, True):
        for ni in (False, True):
            assert derive.same_destination(
                tmp_path / "\u212b" / "Alpha", tmp_path / "\u00c5" / "alpha",
                ci_fn=lambda _, v=ci: v, ni_fn=lambda _, v=ni: v,
            ) is ci
            assert derive.same_destination(
                tmp_path / "\u212b" / "caf\u00e9", tmp_path / "\u00c5" / "cafe\u0301",
                ci_fn=lambda _, v=ci: v, ni_fn=lambda _, v=ni: v,
            ) is ni


def test_attach_preserves_src_calibration_json_and_unlinks_own_symlinks_under_force(tmp_path, monkeypatch):
    """attach skips base files colliding with OWN/chat_template.jinja on case-insensitive filesystems so
    src/calibration.json is never overwritten, and --force unlinks pre-existing OWN symlinks before writing."""
    from tests.test_attach import qwen, tokenizer

    monkeypatch.setenv("BASAL_DEVICE", "cpu")
    base = qwen(tmp_path / "base", tokenizer())
    (base / "calibration.json").write_text('{"source": "keep"}\n', encoding="utf-8")

    # 1. Fresh attach preserves src/calibration.json (live on APFS; also verify with mocked case-insensitivity)
    out = tmp_path / "attached"
    meta = attach_mod.attach(base, out)
    assert (base / "calibration.json").read_text(encoding="utf-8") == '{"source": "keep"}\n'
    assert not (out / "CALIBRATION.json").is_symlink()
    assert json.loads((out / "CALIBRATION.json").read_text(encoding="utf-8"))["thresholds"] == {}
    if derive._dir_case_insensitive(out):
        assert "calibration.json" not in meta["attached"]["files"]

    # Also verify skipping when case-insensitivity is simulated on any platform
    out_ci = tmp_path / "attached_ci"
    with monkeypatch.context() as mp:
        mp.setattr(derive, "_dir_case_insensitive", lambda _p: True)
        meta_ci = attach_mod.attach(base, out_ci)
        assert "calibration.json" not in meta_ci["attached"]["files"]
    assert (base / "calibration.json").read_text(encoding="utf-8") == '{"source": "keep"}\n'

    # 2. Pre-existing OWN symlinks in out under --force are unlinked rather than followed
    victim_basal = tmp_path / "victim_basal.json"
    victim_cal = tmp_path / "victim_cal.json"
    victim_basal.write_text('{"victim": "basal"}\n', encoding="utf-8")
    victim_cal.write_text('{"victim": "cal"}\n', encoding="utf-8")

    forced = tmp_path / "forced"
    forced.mkdir()
    (forced / "basal.json").symlink_to(victim_basal)
    (forced / "CALIBRATION.json").symlink_to(victim_cal)

    attach_mod.attach(base, forced, force=True)
    assert victim_basal.read_text(encoding="utf-8") == '{"victim": "basal"}\n'
    assert victim_cal.read_text(encoding="utf-8") == '{"victim": "cal"}\n'
    assert not (forced / "basal.json").is_symlink()
    assert not (forced / "CALIBRATION.json").is_symlink()
    assert json.loads((forced / "basal.json").read_text(encoding="utf-8"))["prompt"] == 1
    assert json.loads((forced / "CALIBRATION.json").read_text(encoding="utf-8"))["thresholds"] == {}

    # 3. Case-aliased symlink out/calibration.json -> victim under --force on case-insensitive FS
    if derive._dir_case_insensitive(tmp_path):
        victim_alias = tmp_path / "victim_alias.json"
        victim_alias.write_text('{"victim": "alias"}\n', encoding="utf-8")
        forced_ci = tmp_path / "forced_ci"
        forced_ci.mkdir()
        (forced_ci / "calibration.json").symlink_to(victim_alias)
        attach_mod.attach(base, forced_ci, force=True)
        assert victim_alias.read_text(encoding="utf-8") == '{"victim": "alias"}\n'
        assert (base / "calibration.json").read_text(encoding="utf-8") == '{"source": "keep"}\n'
        assert not (forced_ci / "CALIBRATION.json").is_symlink()


def test_interpolate_refuses_modelopt_and_quantized_meta_from_before_download(tmp_path, monkeypatch):
    """basal-interpolate refuses ModelOpt/quantized --meta-from in main() (before weight download), check_meta(),
    and interpolate(), and excludes hf_quant_config.json via SKIP."""
    import huggingface_hub
    from tests.test_interpolate import make_ckpt

    assert "hf_quant_config.json" in interp_mod.SKIP

    old, _ = make_ckpt(tmp_path / "old", 1)
    new, _ = make_ckpt(tmp_path / "new", 2)

    # Case A: ModelOpt hf_quant_config.json on meta_from (same config.json/tokenizer.json as new)
    meta_hfq, _ = make_ckpt(tmp_path / "meta-FP8", 3)
    (meta_hfq / "hf_quant_config.json").write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}}),
        encoding="utf-8",
    )

    # Case B: ModelOpt quantization_config in config.json
    meta_qcfg, _ = make_ckpt(tmp_path / "meta_qcfg", 4)
    cfg = json.loads((meta_qcfg / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    (meta_qcfg / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Case C: Non-ModelOpt quantization_config / bare hf_quant_config.json
    meta_awq, _ = make_ckpt(tmp_path / "meta_awq", 5)
    cfg_awq = json.loads((meta_awq / "config.json").read_text(encoding="utf-8"))
    cfg_awq["quantization_config"] = {"quant_method": "awq"}
    (meta_awq / "config.json").write_text(json.dumps(cfg_awq), encoding="utf-8")

    meta_bare_hfq, _ = make_ckpt(tmp_path / "meta_bare_hfq", 6)
    (meta_bare_hfq / "hf_quant_config.json").write_text("{}", encoding="utf-8")

    for meta_dir, pat in (
        (meta_hfq, r"ModelOpt FP8"),
        (meta_qcfg, r"ModelOpt NVFP4"),
        (meta_awq, r"quantized \(quantization_config\)"),
        (meta_bare_hfq, r"quantized \(hf_quant_config\.json\)"),
    ):
        out = tmp_path / f"out_{meta_dir.name}"
        with pytest.raises(SystemExit, match=pat):
            interp_mod.check_meta(new, meta_dir)
        with pytest.raises(SystemExit, match=pat):
            interp_mod.interpolate(old, new, 0.5, out, meta_from=meta_dir)
        assert not out.exists()

    # In main(), refusal happens before downloading weights for remote repos
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("must not download weights"))
    monkeypatch.setattr("basal.engine.resolve", lambda m, metadata_only=False: {"old_id": old, "new_id": new,
                                                                               "meta_id": meta_hfq}[m])
    with pytest.raises(SystemExit, match=r"ModelOpt FP8"):
        interp_mod.main(["old_id", "new_id", "--alpha", "0.5", "--out", str(tmp_path / "cli_out"),
                         "--meta-from", "meta_id"])
    assert not list(tmp_path.glob("cli_out-a*"))


def test_jsonl_write_json_rejects_lone_surrogates_and_feedback_report_exits_cleanly(tmp_path):
    """write_json raises JSONLError (not uncaught UnicodeEncodeError) on lone surrogates before opening a temp file,
    and basal-feedback --report exits cleanly when an unmatched label id contains a lone surrogate."""
    from tests.test_feedback import files, line

    target = tmp_path / "doc.json"
    target.write_text('{"keep": true}\n', encoding="utf-8")
    with pytest.raises(jsonl_mod.JSONLError, match=r"doc\.json:"):
        jsonl_mod.write_json(target, {"bad": "x\ud800y"})
    assert target.read_text(encoding="utf-8") == '{"keep": true}\n'
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    # ensure_ascii=True escapes the surrogate and succeeds
    ascii_out = tmp_path / "ascii.json"
    jsonl_mod.write_json(ascii_out, {"ok": "x\ud800y"}, ensure_ascii=True)
    assert json.loads(ascii_out.read_text(encoding="utf-8")) == {"ok": "x\ud800y"}

    # basal-feedback --report with a lone surrogate in an unmatched label id raises SystemExit, not UnicodeEncodeError
    log_p, labels_p = files(
        tmp_path,
        [line("r1", "a", own_id="body-1")],
        [{"id": "body-1", "gold": {"late": "yes"}}],
    )
    with open(labels_p, "a", encoding="utf-8") as f:
        f.write('{"id": "bad\\ud800id", "gold": {"late": "no"}}\n')
    out_p = tmp_path / "labelled.jsonl"
    report_p = tmp_path / "report.json"
    with pytest.raises(SystemExit, match=r"basal-feedback: .*report\.json:"):
        feedback.main([str(log_p), str(labels_p), "-o", str(out_p), "--report", str(report_p)])
    assert not report_p.exists()
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_calibrate_dual_reading_settle_refit_and_local_layout_edge_cases(tmp_path, monkeypatch):
    """Dual-reading layout edge cases:
    1) settle() rejects cli_layout conflicting with surviving auto-dual layout when --save-rows allowed mixed input;
    2) refit() rejects mixed/partial unlabelled rows and header/row layout mismatches while keeping unlabelled files working;
    3) local_context() rejects conflicting --layout under --dual-reading two-way."""
    # 1. settle(): --dual-reading auto + --save-rows + --layout canonical, where all 1-question requests fail
    entry = {
        "name": "dual-m", "mode": "eager", "prompt_format": 2, "orders": 1, "layout": None,
        "dual_reading": "auto", "prefix_layout": "header",
        "temperature_per_prim": {}, "prefix_temperature_per_prim": {},
    }
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: SimpleNamespace(
            status_code=200,
            json=(lambda: {"router": None}) if url.endswith("/v1/capabilities") else (lambda: {"models": [entry]}),
        ),
    )

    async def fail_single_keep_multi(endpoint, bs, *rest):
        out = []
        for b in bs:
            if len(b["questions"]) == 1:
                out.append(RuntimeError("HTTP 500"))
            else:
                out.append({
                    "model": "dual-m",
                    "answers": {qn: {"probabilities": {"true": 0.8, "false": 0.2}} for qn in b["questions"]},
                })
        return out

    monkeypatch.setattr(calibrate, "over_http", fail_single_keep_multi)
    mixed_in = tmp_path / "mixed_in.jsonl"
    mixed_in.write_text(
        "\n".join([
            json.dumps({"state": "s1", "group": "g1", "questions": {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}}),
            json.dumps({"state": "s2", "group": "g2", "questions": {
                "q": {"type": "noul", "instructions": "?", "gold": "yes"},
                "q2": {"type": "noul", "instructions": "?", "gold": "no"},
            }}),
        ]) + "\n",
        encoding="utf-8",
    )
    out_settle = tmp_path / "cal_settle.json"
    with pytest.raises(SystemExit, match=r"--layout canonical conflicts with the layout 'header'"):
        calibrate.main([
            str(mixed_in), "--url", "http://127.0.0.1:8000", "--no-calibration",
            "--layout", "canonical", "--save-rows", str(tmp_path / "rows_settle.jsonl"), "--out", str(out_settle),
        ])
    assert not out_settle.exists()

    # 2. refit(): partial/unlabelled mixed rows and header-vs-row layout mismatch
    base_head = dict(
        basal_calibrate_rows=1, fmt=2, kind="eager", quant=None, model="m", engine="eager",
        data="d.jsonl", requests=20, orders=1,
    )

    def make_rows(layout_fn):
        return [
            {
                "prim": "noul", "p": [0.85, 0.15], "gold": 0 if i % 2 else 1,
                "group": f"g{i}", "family": "f", "keys": ["true", "false"],
                **({"layout": layout_fn(i)} if layout_fn(i) is not None else {}),
            }
            for i in range(20)
        ]

    def write_rows_file(name, head, rows):
        p = tmp_path / name
        p.write_text("\n".join(json.dumps(x) for x in [head, *rows]) + "\n", encoding="utf-8")
        return p

    # 2a. head layout "mixed" with partially unlabelled rows -> refused
    p_mixed_unlab = write_rows_file(
        "mixed_unlab.jsonl", dict(base_head, layout="mixed"), make_rows(lambda i: "header" if i % 2 == 0 else None),
    )
    with pytest.raises(SystemExit, match="mixed layouts"):
        calibrate.main([str(p_mixed_unlab), "--from-rows", "--no-calibration", "--out", str(tmp_path / "c1.json")])

    # 2b. head layout "canonical" with partially unlabelled rows -> refused
    p_partial_unlab = write_rows_file(
        "partial_unlab.jsonl", dict(base_head, layout="canonical"), make_rows(lambda i: "canonical" if i == 0 else None),
    )
    with pytest.raises(SystemExit, match="mixed layouts"):
        calibrate.main([str(p_partial_unlab), "--from-rows", "--no-calibration", "--out", str(tmp_path / "c2.json")])

    # 2c. head layout "canonical" while all rows say "header" -> refused
    p_hdr_conflict = write_rows_file(
        "hdr_conflict.jsonl", dict(base_head, layout="canonical"), make_rows(lambda _i: "header"),
    )
    with pytest.raises(SystemExit, match=r"header layout 'canonical' conflicts with row layout 'header'"):
        calibrate.main([str(p_hdr_conflict), "--from-rows", "--no-calibration", "--out", str(tmp_path / "c3.json")])

    # 2d. Control: legacy unlabelled rows with head layout "canonical" still succeed
    p_legacy = write_rows_file("legacy.jsonl", dict(base_head, layout="canonical"), make_rows(lambda _i: None))
    out_legacy = tmp_path / "c_legacy.json"
    calibrate.main([str(p_legacy), "--from-rows", "--no-calibration", "--min-per-type", "1", "--out", str(out_legacy)])
    assert json.loads(out_legacy.read_text(encoding="utf-8"))["fitted_on"]["layout"] == "canonical"

    # 2e. Control: filtered mixed file where all remaining rows are "header" succeeds with layout "header"
    p_filtered = write_rows_file("filtered.jsonl", dict(base_head, layout="mixed"), make_rows(lambda _i: "header"))
    out_filtered = tmp_path / "c_filtered.json"
    calibrate.main([str(p_filtered), "--from-rows", "--no-calibration", "--min-per-type", "1", "--out", str(out_filtered)])
    assert json.loads(out_filtered.read_text(encoding="utf-8"))["fitted_on"]["layout"] == "header"

    # 3. local_context(): --dual-reading two-way with conflicting --layout -> refused
    md = tmp_path / "dual_local"
    md.mkdir()
    (md / "basal.json").write_text(json.dumps({"prompt": 2}), encoding="utf-8")

    class DualTwoWayServer:
        def __init__(self, args):
            self.kind = "eager"
            self.fmt = 2
            self.orders = 1
            self.backend = SimpleNamespace(preset=None)
            self.llama_graph = False
            self.mlx_metal = False
            self.fp8_experimental = False
            self.mode_label = "eager"
            self.layout = "canonical"
            self.prefix_layout = getattr(args, "layout", None) or "header"
            self.dual = True
            self.dual_reading = getattr(args, "dual_reading", "auto")
            self.md = md
            self.adapter = None

    monkeypatch.setattr(calibrate, "Server", DualTwoWayServer)
    a_bad = calibrate.parser().parse_args([
        "in.jsonl", "--model", str(md), "--mode", "eager",
        "--dual-reading", "two-way", "--layout", "header", "--no-calibration",
    ])
    with pytest.raises(SystemExit, match=r"--layout header conflicts with --dual-reading two-way"):
        calibrate.local_context(a_bad)

    a_good = calibrate.parser().parse_args([
        "in.jsonl", "--model", str(md), "--mode", "eager",
        "--dual-reading", "two-way", "--layout", "canonical", "--no-calibration",
    ])
    _, c_good = calibrate.local_context(a_good)
    assert c_good.layout == "canonical" and a_good.layout == "canonical"
