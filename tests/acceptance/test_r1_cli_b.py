"""Acceptance tests of the first review round's batch and data tool findings CLI-08 to CLI-15, written from the
reviewers' scenarios: basal-calibrate --url and the trace of a decision rule's abstain, basal-fuse-adapter and
basal-export-gguf, the option count of format 1, the state cache's disk tier, prepared kernels, the calibration
tool's smaller defects, the other tools (tasks, basal-loadtest, the triage example, check_jsonl,
check_llama_two_way, the PDF reader, basal-fit-decisions, the holiday table) and basal-navigate's API key."""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "clients" / "python"


def child_env(**extra):
    """The environment of a child Python that imports basal and basal_sdk from this tree (the venv's editable install
    may point at another one)."""
    path = os.pathsep.join(x for x in (str(ROOT), str(SDK), os.environ.get("PYTHONPATH")) if x)
    return dict(os.environ, PYTHONPATH=path, **extra)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- CLI-08: basal-calibrate --url and model_weights; the trace of a decision rule's abstain ------------------------

def _served_folder(tmp_path, monkeypatch):
    """A local model folder served by basal-serve's stub engine -> its GET /v1/models entry."""
    import basal.server as server_module
    from basal.server import Server, http_app, parser
    from tests.test_calibrate import StubBackend
    monkeypatch.setattr(server_module, "EagerBackend", StubBackend)
    md = tmp_path / "model"
    md.mkdir()
    (md / "config.json").write_text('{"layers": 2}', encoding="utf-8")
    (md / "tokenizer.json").write_text('{"vocab": 1}', encoding="utf-8")
    (md / "model.safetensors").write_bytes(b"weights 1")
    srv = Server(parser().parse_args(["--mode", "eager", "--model", str(md), "--no-calibration"]))
    return TestClient(http_app(srv, "eager")).get("/v1/models").json()["models"][0]


def test_r1_cli_08__calibrate_url_records_the_servers_model_weights(tmp_path, monkeypatch):
    """basal-calibrate --url (no --model): fitted_on keeps the server's model_weights next to its model_content, so a
    basal-serve --strict-calibration on a folder without a revision can check the file."""
    import basal.calibrate as calibrate_module
    entry = _served_folder(tmp_path, monkeypatch)
    assert entry.get("model_weights") and entry.get("model_content")
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"state": f"s{i}", "group": f"g{i}", "questions": {"q": {
        "type": "noul", "instructions": "?", "gold": "yes" if i % 3 else "no"}}}) + "\n" for i in range(40)),
        encoding="utf-8")
    reply = SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})
    monkeypatch.setattr(httpx, "get", lambda *a, **k: reply)

    async def readouts(endpoint, bodies, *rest):
        return [{"answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in bodies]
    monkeypatch.setattr(calibrate_module, "over_http", readouts)
    out = tmp_path / "cal.json"
    calibrate_module.main([str(labels), "--url", "http://h", "--no-calibration", "--min-per-type", "1", "--out",
                           str(out)])
    fitted = json.loads(out.read_text(encoding="utf-8"))["fitted_on"]
    assert fitted.get("model_content") == entry["model_content"]
    assert fitted.get("model_weights") == entry["model_weights"]


def test_r1_cli_08__trace_does_not_say_the_threshold_decided_a_rule_abstain():
    """score 0.80 >= threshold 0.50, but the decision rule (certification none) makes the answer abstain: the trace's
    reason must say the rule decided, not "reaches the threshold ...: abstain"."""
    from basal.server import NO_RULE_CERTIFICATE
    from basal.trace import trace
    questions = {"refund": {"type": "noul", "instructions": "Does the customer ask for a refund?", "max_error": 0.1,
                            "decision_rule": "refund-asked"}}
    answers = {"refund": {"type": "noul", "noul": 0.8, "probabilities": {"true": 0.8, "false": 0.2},
                          "confidence": 0.8, "abstain": True, "max_error": NO_RULE_CERTIFICATE,
                          "decision": {"key": "true", "index": 0, "method": "threshold", "rule_id": "refund-asked",
                                       "rules_id": "r", "rules_sha256": "0" * 64, "probability": 0.8,
                                       "certification": "none", "experimental": True}}}
    cal = {"prompt": 2, "thresholds": {"0.1": {"per_type": {"noul": {"confidence": 0.5}}}}}
    t = trace(questions, answers, cal)["refund"]
    assert t["action"] == "abstain"
    assert "decision" in t["reason"].lower() or "refund-asked" in t["reason"], t["reason"]


# --- CLI-09: basal-fuse-adapter, merged copies, basal-export-gguf ---------------------------------------------------

def test_r1_cli_09__fuse_adapter_keeps_model_weights_in_the_fused_calibration(tmp_path, monkeypatch):
    """The calibration basal-fuse-adapter writes for the merged checkpoint records its model_weights (as
    model_content), so basal-serve --strict-calibration accepts the fused folder."""
    from basal import adapter as adapter_module
    from basal.server import model_content_id, model_weights_id
    from tests.test_adapter import bf16_llama, deltas, write_adapter
    from tests.test_calibrate import SHIPPED
    md = tmp_path / "model"
    bf16_llama(md)
    (md / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    ad = write_adapter(tmp_path / "edu", "peft", deltas())
    fitted = {"model_content": model_content_id(md), "model_weights": model_weights_id(md), "model": "Org/basal",
              "adapter": adapter_module.identity(ad), "data": "cal.jsonl"}
    (ad / "CALIBRATION.json").write_text(json.dumps(dict(SHIPPED, fitted_on=fitted)), encoding="utf-8")
    out = tmp_path / "fused"
    monkeypatch.setattr(sys, "argv", ["basal-fuse-adapter", "--model", str(md), "--adapter", str(ad), "--out", str(out)])
    adapter_module.main()
    got = json.loads((out / "CALIBRATION.json").read_text(encoding="utf-8"))["fitted_on"]
    assert got.get("model_weights") == model_weights_id(out) is not None


def test_r1_cli_09__a_crashed_servers_merged_adapter_copy_does_not_stay(tmp_path, monkeypatch):
    """A server that made its merged copy (vLLM / SGLang --adapter) and was killed leaves no copy behind once the next
    one makes its own: the copy is the size of the model's weights, in $TMPDIR."""
    from basal import adapter as adapter_module
    from tests.test_adapter import bf16_llama, deltas, write_adapter
    md = tmp_path / "model"
    bf16_llama(md)
    ad = adapter_module.read(write_adapter(tmp_path / "edu", "peft", deltas()))
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    crash = ("import os, signal, sys\nfrom basal import adapter as A\nA.fused_copy(sys.argv[1], A.read(sys.argv[2]))\n"
             "os.kill(os.getpid(), signal.SIGKILL)\n")
    subprocess.run([sys.executable, "-c", crash, str(md), str(ad.path)], env=child_env(TMPDIR=str(tmpdir)),
                   cwd=ROOT, capture_output=True, timeout=300)
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    monkeypatch.setattr(tempfile, "tempdir", str(tmpdir))
    mine = Path(adapter_module.fused_copy(md, ad))
    left = [p.name for p in tmpdir.glob("basal-adapter-*") if p.resolve() != mine.resolve()]
    assert left == [], f"merged copies left by a killed server: {left}"


def test_r1_cli_09__export_gguf_names_a_current_directory_model():
    """basal-export-gguf . : the GGUF's general.name is the folder's name, not empty."""
    from basal.gguf_export import model_name
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "basal-model"
        folder.mkdir()
        os.chdir(folder)
        try:
            assert model_name(".") == "basal-model"
            assert model_name("./") == "basal-model"
        finally:
            os.chdir(here)


def test_r1_cli_09__a_crashing_converter_is_not_reported_as_an_old_llama_cpp(tmp_path):
    """A model with MTP layers asks the converter for its --help; a converter that crashes is reported as a failed
    converter, not as one without --no-mtp ("update llama.cpp")."""
    from basal.gguf_export import converter_args
    md = tmp_path / "model"
    md.mkdir()
    (md / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "num_nextn_predict_layers": 1}),
                                    encoding="utf-8")
    conv = tmp_path / "convert_hf_to_gguf.py"
    conv.write_text("import sys\nraise ImportError('No module named gguf.constants')\n", encoding="utf-8")
    with pytest.raises(ValueError) as e:
        converter_args(conv, md, "m")
    msg = str(e.value)
    assert "has no --no-mtp" not in msg, msg
    assert re.search(r"fail|crash|exit|error", msg, re.I), msg


def test_r1_cli_09__export_gguf_never_suggests_systemone_for_a_model_it_refuses():
    """The reviewer quotes "pass --systemone for a SystemOne GGUF" for Gemma 4 / Qwen 3.5 and then "--systemone is for
    Llama / Bielik checkpoints, not 'gemma4'". Neither text is in basal-export-gguf: --systemone is refused only by
    the prompt-format / layout / reading check, whatever the architecture."""
    src = (ROOT / "basal" / "gguf_export.py").read_text(encoding="utf-8")
    assert "pass --systemone" not in src and "--systemone is for" not in src


# --- CLI-10: an item with 11 options at prompt format 1 --------------------------------------------------------------

Q11 = {"state": "Some text.", "question": "Which one?", "options": [f"option {i}" for i in range(11)], "gold": 0}
Q2 = {"state": "Some text.", "question": "Yes or no?", "options": ["yes", "no"], "gold": 0}


def _no_index_error(call, keep):
    """call() -> the groups; an item with more options than format 1's codes is left out (or the call is refused with
    a message naming the options), never an IndexError."""
    try:
        groups = call()
    except (SystemExit, ValueError) as e:
        assert "11" in str(e) or "option" in str(e), e
        return
    assert [g[0] for g in groups] == keep


def test_r1_cli_10__bench_groups_skip_an_item_with_11_options_at_format_1():
    from basal import bench
    from tests.test_server import Tok
    _no_index_error(lambda: bench.groups_for(Tok(), [Q11, Q2], fmt=1), [Q2])


def test_r1_cli_10__ordercheck_groups_skip_an_item_with_11_options_at_format_1():
    from basal import ordercheck
    from tests.test_server import Tok
    _no_index_error(lambda: ordercheck.groups_for(Tok(), [Q11, Q2], 2, fmt=1), [Q2])


def test_r1_cli_10__render_refuses_11_options_at_format_1_by_name():
    from basal.prompt import render
    from tests.test_server import Tok
    with pytest.raises(ValueError, match="option"):
        render(Tok(), "Some text.", "Which one?", [f"option {i}" for i in range(11)], fmt=1)


# --- CLI-11: the state cache's disk tier ----------------------------------------------------------------------------

@pytest.fixture
def small_arena(monkeypatch):
    from basal import state_disk
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 16 << 20, raising=False)
    monkeypatch.setattr(state_disk.DiskTier, "LOCK_WAIT", 0.3, raising=False)
    return state_disk


posix = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file owners and modes")


def _tier(state_disk, root, budget, signature="sig"):
    from basal.engine import StateCache
    keyfn = StateCache(1 << 20).key
    return state_disk.DiskTier(root, budget, signature, keyfn, lambda t: [], lambda n, kv: None), keyfn


def _kv(n=8):
    return [(torch.ones(1, n, 4), torch.ones(1, n, 4))]


@posix
def test_r1_cli_11__a_failed_pending_write_keeps_the_file_it_replaces(tmp_path, small_arena):
    """save(k2, replaces=k1) while k2's write is still pending must not remove k1 at once: if k2's write then fails,
    the old checkpoint is still there."""
    d, keyfn = _tier(small_arena, tmp_path / "states", 1 << 30)
    t1, t2 = [1, 2, 3], [1, 2, 3, 4]
    k1, k2 = keyfn(t1), keyfn(t2)
    assert d.save(k1, _kv(3), t1)
    d.flush()
    gate, real = threading.Event(), d._write

    def failing(*a):
        gate.wait(10)
        raise OSError(28, "No space left on device")
    d._write = failing
    try:
        assert d.save(k2, _kv(4), t2)               # queued; the writer waits in it
        d.save(k2, _kv(4), t2, replaces=k1)          # the same state again, now extending k1
    finally:
        gate.set()
    d.flush()
    d._write = real
    assert d.has(k1) and d.load(k1) is not None, "the replaced state was lost with the failed write"
    d.close()


@posix
def test_r1_cli_11__a_state_larger_than_the_whole_budget_is_not_written(tmp_path, small_arena):
    """An entry over --state-cache-disk-gb is not written to disk only to be unlinked by the eviction right after."""
    d, keyfn = _tier(small_arena, tmp_path / "states", 1024)
    t = list(range(1, 200))
    d.save(keyfn(t), _kv(len(t)), t)
    d.flush()
    st = d.stats()
    files = list(d.root.glob("*/*"))
    d.close()
    assert st["disk_writes"] == 0 and st["disk_evictions"] == 0 and not [f for f in files if f.is_file()], f"{st}"


@posix
def test_r1_cli_11__a_header_shape_whose_product_overflows_is_refused_as_damaged(tmp_path, small_arena):
    """A file whose header gives a tensor the shape [2**32, 2**32] (np.prod wraps to 0 in int64, and 0 bytes match its
    empty offsets) is a content error: the file is dropped, not kept as an I/O failure."""
    from tests.test_state_cache_disk import header_of, rewrite
    d, keyfn = _tier(small_arena, tmp_path / "states", 1 << 30)
    t = [1, 2, 3]
    k = keyfn(t)
    assert d.save(k, _kv(3), t)
    d.flush()
    (f,) = [p for p in d.root.glob("*/*") if p.is_file() and p.name != small_arena.LOCK]
    header, data = header_of(f)
    md = header["__metadata__"]
    digests = json.loads(md["digests"])
    digests[0] = small_arena._digest(memoryview(b""))
    md["digests"] = json.dumps(digests)
    header["k.0"]["shape"] = [2 ** 32, 2 ** 32]
    header["k.0"]["data_offsets"] = [0, 0]
    rewrite(f, header, data)
    assert d.load(k) is None
    kept = d.has(k)
    d.close()
    assert not kept, "a header whose shape overflows np.prod was not treated as a damaged file"


@posix
def test_r1_cli_11__other_signatures_files_count_against_the_budget(tmp_path, small_arena):
    """--state-cache-disk-gb bounds the whole DIR: another signature's recent files (not removable for 7 days) are
    counted, so this server keeps fewer of its own and DIR stays within the budget."""
    root = tmp_path / "states"
    a, keyfn = _tier(small_arena, root, 1 << 30, "sig-a")
    for n in (40, 41, 42):
        t = list(range(1, n))
        assert a.save(keyfn(t), _kv(len(t)), t)
    a.flush()
    a.close()
    other = sum(f.stat().st_size for f in root.glob("*/*/*") if f.is_file() and f.name.endswith(small_arena.SUFFIX))
    assert other > 0
    probe, _ = _tier(small_arena, tmp_path / "probe", 1 << 30, "sig-p")
    t = list(range(1, 40))
    probe.save(keyfn(t), _kv(len(t)), t)
    probe.flush()
    one = probe.used
    probe.close()
    budget = other + int(1.5 * one)
    b, _ = _tier(small_arena, root, budget, "sig-b")
    for n in (50, 51, 52):
        t = list(range(1, n))
        b.save(keyfn(t), _kv(39), t)
        b.flush()
    b.close()
    total = sum(f.stat().st_size for f in root.glob("*/*/*") if f.is_file() and f.name.endswith(small_arena.SUFFIX))
    assert total <= budget, f"DIR holds {total} bytes, the budget is {budget}"


@posix
def test_r1_cli_11__flush_after_close_returns(tmp_path, small_arena):
    """DiskTier.flush() after close() returns (the writer is gone): it used to block for ever."""
    d, _ = _tier(small_arena, tmp_path / "states", 1 << 20)
    d.close()
    done = threading.Event()
    th = threading.Thread(target=lambda: (d.flush(), done.set()), daemon=True)
    th.start()
    th.join(3)
    assert done.is_set(), "flush() after close() hangs"


# --- CLI-12: prepared kernels ---------------------------------------------------------------------------------------

FIELDS = {"basal": "3.0.0", "gpu": "test", "architecture": "a" * 64, "mode": "fast"}


def _prepared_dir(d, fields=FIELDS):
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"fields": fields, "files": ["inductor.bin", "manifest.json"]}),
                                     encoding="utf-8")
    (d / "inductor.bin").write_bytes(b"pickled kernels")


def test_r1_cli_12__prepared_kernels_of_a_local_model_folder_are_not_loaded_silently(tmp_path, monkeypatch, capsys):
    """--prepared auto on a local model folder: its prepared/<key>/ (pickled compiled code) is not loaded without the
    trust gate a Hugging Face id gets, or at least not without saying which directory's code runs."""
    from basal import prepared
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    md = tmp_path / "downloaded-model"
    md.mkdir()
    d = md / "prepared" / prepared.key(FIELDS)
    _prepared_dir(d)
    loaded = []
    monkeypatch.setattr(prepared, "load", lambda x: loaded.append(Path(x)) or {"dir": str(x)})
    prepared.startup(md, FIELDS, "auto", model=str(md))
    said = capsys.readouterr()
    text = said.out + said.err
    assert not loaded or (str(d) in text and re.search(r"trust|code|pickle", text, re.I)), \
        f"loaded {loaded} silently: {text!r}"


@pytest.mark.parametrize("manifest", ["{not json", "[]"], ids=["not-json", "not-an-object"])
@pytest.mark.parametrize("where", ["cache", "model"])
def test_r1_cli_12__a_corrupt_prepared_manifest_does_not_stop_the_start(tmp_path, monkeypatch, manifest, where):
    """A broken manifest.json (an interrupted write, a bad download) leaves the start cold, as a missing one."""
    from basal import prepared
    monkeypatch.setenv("BASAL_PREPARED_DIR", str(tmp_path / "cache"))
    md = tmp_path / "model"
    md.mkdir()
    d = (tmp_path / "cache" if where == "cache" else md / "prepared") / prepared.key(FIELDS)
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(manifest, encoding="utf-8")
    monkeypatch.setattr(prepared, "load", lambda x: pytest.fail(f"loaded {x}"))
    assert prepared.startup(md, FIELDS, "auto", model=str(md)) is None


# --- CLI-13: calibration tool minors ---------------------------------------------------------------------------------

def test_r1_cli_13__an_explicit_group_does_not_join_a_line_numbers_group(tmp_path):
    """Line 1 says "group": "2"; line 2 gives no group or id: they are two groups for the FIT / CERT split, not one."""
    from basal.calibrate import read
    q = {"q": {"type": "noul", "instructions": "?", "gold": "yes"}}
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps({"state": "a", "group": "2", "questions": q}) + "\n"
                    + json.dumps({"state": "b", "questions": q}) + "\n", encoding="utf-8")
    _, decisions, _, _ = read(path)
    groups = [d["group"] for d in sorted(decisions, key=lambda d: d["line"])]
    assert len(groups) == 2 and groups[0] != groups[1], groups


def _rows_file(path, rows, **head):
    h = dict(basal_calibrate_rows=1, fmt=1, kind="eager", quant=None, model="Org/basal-x", engine="eager",
             data="labels.jsonl", requests=len(rows), baseline=None, orders=1, layout="canonical")
    h.update(head)
    h = {k: v for k, v in h.items() if v is not ...}
    path.write_text("\n".join(json.dumps(x) for x in [h] + rows) + "\n", encoding="utf-8")
    return path


def test_r1_cli_13__from_rows_with_a_header_missing_keys_is_refused_by_name(tmp_path):
    from basal.calibrate import main
    from tests.test_calibrate_core import noul_rows
    rows = [dict(r, line=i, name="q") for i, r in enumerate(noul_rows(n_fit=120, n_cert=60))]
    path = _rows_file(tmp_path / "rows.jsonl", rows, kind=..., quant=..., fmt=..., data=..., requests=...,
                      engine=..., model=...)
    with pytest.raises(SystemExit) as e:
        main([str(path), "--from-rows", "--report-only", "--targets", "0.05", "--no-calibration",
              "--min-per-type", "10"])
    assert e.value.code not in (0, None)


def test_r1_cli_13__from_rows_with_rows_missing_keys_does_not_traceback(tmp_path):
    from basal.calibrate import main
    from tests.test_calibrate_core import noul_rows
    rows = [dict(r, line=i, name="q") for i, r in enumerate(noul_rows(n_fit=120, n_cert=60))]
    for r in rows[:5]:
        del r["group"]
    path = _rows_file(tmp_path / "rows.jsonl", rows)
    try:
        main([str(path), "--from-rows", "--report-only", "--targets", "0.05", "--no-calibration",
              "--min-per-type", "10"])
    except SystemExit as e:  # a refusal naming what is missing is fine; a KeyError traceback is not
        assert e.code not in (0, None)


def test_r1_cli_13__fitted_on_requests_counts_requests_not_failed_questions(tmp_path, monkeypatch, capsys):
    """40 requests of three questions: one request answers only one of its three questions, one fails whole. 39
    requests answered; the per-question failures are not subtracted as requests."""
    import basal.calibrate as calibrate_module
    entry = _served_folder(tmp_path, monkeypatch)
    labels = tmp_path / "labels.jsonl"
    qs = lambda i: {f"q{j}": {"type": "noul", "instructions": f"question {j}?", "gold": "yes" if (i + j) % 3 else "no"}
                    for j in range(3)}
    labels.write_text("".join(json.dumps({"state": f"s{i}", "group": f"g{i}", "questions": qs(i)}) + "\n"
                              for i in range(40)), encoding="utf-8")
    reply = SimpleNamespace(status_code=200, json=lambda: {"models": [entry]})
    monkeypatch.setattr(httpx, "get", lambda *a, **k: reply)
    ans = {"probabilities": {"true": 0.8, "false": 0.2}}

    async def readouts(endpoint, bodies, *rest):
        out = []
        for i, b in enumerate(bodies):
            if i == 0:
                out.append({"answers": {"q0": ans}})      # q1 and q2: no answer
            elif i == 1:
                out.append(RuntimeError("HTTP 503"))      # the whole request failed
            else:
                out.append({"answers": {f"q{j}": ans for j in range(3)}})
        return out
    monkeypatch.setattr(calibrate_module, "over_http", readouts)
    out = tmp_path / "cal.json"
    calibrate_module.main([str(labels), "--url", "http://h", "--no-calibration", "--min-per-type", "1", "--out",
                           str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["fitted_on"]["requests"] == 39


def test_r1_cli_13__the_unused_in_process_helper_is_gone():
    import basal.calibrate as calibrate_module
    assert not hasattr(calibrate_module, "in_process")


# --- CLI-14: the other tools ----------------------------------------------------------------------------------------

def test_r1_cli_14__classify_none_does_not_overwrite_a_label_named_none():
    """classify with "none": true and a user label named none: the user's label is not silently replaced."""
    from basal.tasks import expand
    body = {"state": "The parcel never arrived.", "questions": {"c": {
        "type": "classify", "labels": {"none": "no complaint at all", "delivery": "a delivery problem"},
        "none": True}}}
    try:
        out, _ = expand(body)
    except ValueError as e:
        assert "none" in str(e)
        return
    crit = [q for q in out["questions"].values() if isinstance(q, dict) and q.get("criteria")][0]["criteria"]
    assert "no complaint at all" in crit.values(), crit


def test_r1_cli_14__extract_without_a_schema_answers_its_root_field():
    """Not a bug: an extract question without a schema is one field at the root, answered under the key "", the
    documented behaviour since 3.0.3 (tests/test_tasks.py pins the answer). Pinned here as the reviewed case: it is
    accepted, not refused, and expanded as that one root field."""
    from basal.tasks import expand
    _, meta = expand({"state": "Invoice 12 of 3 May.", "questions": {"e": {"type": "extract"}}})
    assert [f[0] for f in meta["e"]["fields"]] == [""] and meta["e"]["keys"] == {"": ("",)}


def _loadtest(monkeypatch, tmp_path, handler, *extra):
    from basal import loadtest
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("".join(json.dumps({"state": f"State {i}.", "question": "Which?", "options": ["a", "b"]}) + "\n"
                             for i in range(2)), encoding="utf-8")
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(*a, transport=httpx.MockTransport(handler), **k))
    monkeypatch.setattr(sys, "argv", ["basal-loadtest", "--url", "http://h/v1/systemone", "--questions", str(qfile),
                                      "--n-seq", "3", "--n-conc", "4", "--concurrency", "2", *extra])
    return loadtest.main()


def _ok(req):
    return httpx.Response(200, json={"answers": {"q0": {"type": "choice", "choice": "option_1",
                                                         "probabilities": {"option_1": 0.6, "option_2": 0.4}}}})


def test_r1_cli_14__loadtest_says_when_it_reuses_requests(monkeypatch, tmp_path, capsys):
    """Two items for 17 timed and warm-up requests: the same requests are sent again (a server with a response or
    prefix cache answers them from it), and the run says so."""
    _loadtest(monkeypatch, tmp_path, _ok)
    err = capsys.readouterr().err
    assert re.search(r"reus|repeat|again|distinct|same request", err, re.I), err


def test_r1_cli_14__loadtest_one_503_does_not_abort_the_sequential_phase(monkeypatch, tmp_path, capsys):
    n = [0]

    def handler(req):
        n[0] += 1
        if n[0] == 11:  # the first sequential request
            return httpx.Response(503, headers={"Retry-After": "0"}, json={"error": "overloaded"})
        return _ok(req)
    _loadtest(monkeypatch, tmp_path, handler)
    out = capsys.readouterr().out
    assert "p50_ms" in out


def test_r1_cli_14__loadtest_refuses_concurrency_0(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="concurrency"):
        _loadtest(monkeypatch, tmp_path, _ok, "--concurrency", "0")


def test_r1_cli_14__triage_example_concurrency_0_does_not_hang(tmp_path):
    tickets = tmp_path / "t.jsonl"
    tickets.write_text(json.dumps({"id": "t1", "state": "Nie mogę się zalogować.", "gold": {}}) + "\n",
                       encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, str(ROOT / "examples" / "triage" / "run.py"), "--concurrency", "0",
                            "--url", "http://127.0.0.1:9", "--input", str(tickets)], env=child_env(), cwd=tmp_path,
                           capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        pytest.fail("examples/triage/run.py --concurrency 0 hangs")
    assert r.returncode != 0 and "concurrency" in r.stderr, r.stderr


def test_r1_cli_14__triage_webhook_answers_a_transport_error_with_a_json_error():
    """basal-serve down (a refused connection): the webhook answers a JSON error (502-504), not a 500 traceback."""
    app_mod = load_file("triage_app_under_test", ROOT / "examples" / "triage" / "app.py")

    class Down:
        async def decide(self, *a, **k):
            raise httpx.ConnectError("[Errno 61] Connection refused")
    client = TestClient(app_mod.make_app(basal=Down(), max_error="", lang="pl"), raise_server_exceptions=False)
    r = client.post("/ticket", json={"id": "1", "text": "Pobrano dwa razy 129 zł"})
    assert r.status_code in (502, 503, 504), r.status_code
    assert "error" in r.json()


@pytest.mark.parametrize("codec", ["utf-8-sig", "utf-16"])
def test_r1_cli_14__check_jsonl_accepts_files_basal_run_reads(tmp_path, codec):
    from basal.run import lines
    check = load_file("check_jsonl_under_test", ROOT / "scripts" / "check_jsonl.py")
    f = tmp_path / "in.jsonl"
    f.write_bytes(('{"state": "zażółć", "questions": {}}\n{"state": "b", "questions": {}}\n').encode(codec))
    assert all(isinstance(x, dict) for x in lines(f))   # basal-run reads it
    assert check.main([str(f)]) == 0


TWO_WAY_DRIVER = """
import importlib.util, sys
import torch, transformers
spec = importlib.util.spec_from_file_location("check_llama_two_way", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class Tok:
    def encode(self, text, add_special_tokens=False):
        return [sum(map(ord, w)) % 997 + 3 for w in text.split()]


class Backend:
    def encode(self, prompts):
        return [Tok().encode(p) for p in prompts]

    def run_shared(self, groups):
        return [[[0.25] * 4 for _ in prompts] for prompts, _ in groups]


transformers.AutoTokenizer.from_pretrained = lambda *a, **k: Tok()
mod.backend = lambda d, a: Backend()
mod.reference = lambda m, toks, lids, dtype=None: [([0.25] * 4, [0.25] * 4)] * len(toks)
mod.free = lambda: None
torch.cuda.get_device_name = lambda *a: "stub"
sys.argv = ["check_llama_two_way.py", *sys.argv[2:]]
sys.exit(mod.main())
"""


def _two_way_tool(tmp_path, *extra):
    """tools/check_llama_two_way.py run as its own process, end to end, with its GPU parts stubbed -> (its JSON report,
    its --work folder after the process ended)."""
    md = tmp_path / "model"
    md.mkdir()
    (md / "config.json").write_text("{}", encoding="utf-8")
    work, report = tmp_path / "work", tmp_path / "report.json"
    work.mkdir()
    r = subprocess.run([sys.executable, "-c", TWO_WAY_DRIVER, str(ROOT / "tools" / "check_llama_two_way.py"),
                        "--model", str(md), "--work", str(work), "--out", str(report), *extra], env=child_env(),
                       cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert r.returncode in (0, 1), r.stderr[-2000:]
    return json.loads(report.read_text(encoding="utf-8")), work


def test_r1_cli_14__check_llama_two_way_tol_0_is_kept(tmp_path):
    report, _ = _two_way_tool(tmp_path, "--tol", "0")
    assert report["tol"] == 0


def test_r1_cli_14__check_llama_two_way_leaves_no_temp_folder(tmp_path):
    _, work = _two_way_tool(tmp_path)
    assert not list(work.glob("basal-two-way-*"))


def test_r1_cli_14__pdf_reader_output_is_not_decoded_with_a_strict_locale_codec(tmp_path):
    """The parent runs in an ASCII locale, the isolated child (python -I ignores PYTHONUTF8) in UTF-8 mode: what the
    reader prints (here UTF-8 on stderr as it stops) is still read, and the PDF is refused with a PDFError, not a
    UnicodeDecodeError."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%stub\n")
    script = ("import sys\nimport basal.pdf as p\n"
              "p._CHILD = \"import sys\\nsys.stderr.buffer.write('zażółć gęślą jaźń\\\\n'.encode('utf-8'))\\n"
              "sys.exit(3)\\n\"\n"
              "try:\n    p.read(sys.argv[1])\nexcept p.PDFError as e:\n    print('PDFError', ascii(str(e)))\n")
    env = child_env(LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    r = subprocess.run([sys.executable, "-c", script, str(pdf)], env=env, cwd=ROOT, capture_output=True, timeout=60)
    out = r.stdout.decode("ascii", "replace")
    assert r.returncode == 0 and "PDFError" in out and "exit 3" in out, r.stderr.decode("utf-8", "replace")[-600:]


def test_r1_cli_14__fit_decisions_seed_minus_1_is_refused_or_used(tmp_path, capsys):
    """--seed -1: refused with a message naming --seed, or used; never a numpy traceback after the whole fit."""
    from basal import fit_decisions as fd
    from tests.test_fit_decisions import noul_rows, write_rows
    rows = write_rows(tmp_path / "rows.jsonl", noul_rows(300))
    try:
        fd.run(["fit", "--from-rows", rows, "--out", str(tmp_path / "R.json"), "--report", str(tmp_path / "REP.json"),
                "--draws", "200", "--seed", "-1"])
    except SystemExit as e:
        assert "seed" in (str(e) + capsys.readouterr().err), e


def test_r1_cli_14__epiphany_is_a_day_off_only_from_2011():
    """6 January (Trzech Króli) became a statutory day off again in 2011; before that it was a working day."""
    from basal.facts import holidays
    assert date(2011, 1, 6) in holidays(2011) and date(2026, 1, 6) in holidays(2026)
    assert date(2010, 1, 6) not in holidays(2010)


# --- CLI-15: basal-navigate and $BASAL_API_KEY ----------------------------------------------------------------------

class _Seen(Exception):
    pass


def _navigate_with_env_key(tmp_path, monkeypatch, argv_of):
    import basal_sdk.client as sdk_client
    from basal import navigate
    doc = tmp_path / "doc.md"
    doc.write_text("# Title\n\nFirst passage about refunds. It has two sentences.\n\n## Part\n\nSecond passage.\n",
                   encoding="utf-8")
    tree = tmp_path / "tree.jsonl"
    navigate.main(["build", str(doc), "-o", str(tree)])
    seen = []

    class Basal:
        def __init__(self, url, timeout=None, api_key=None, **k):
            seen.append(api_key)
            raise _Seen()
    monkeypatch.setattr(sdk_client, "Basal", Basal)
    monkeypatch.setenv("BASAL_API_KEY", "sk-from-environment")
    with pytest.raises(_Seen):
        navigate.main(argv_of(tree))
    return seen


def test_r1_cli_15__navigate_search_reads_basal_api_key(tmp_path, monkeypatch):
    seen = _navigate_with_env_key(tmp_path, monkeypatch, lambda tree: ["search", str(tree), "refund?"])
    assert seen == ["sk-from-environment"]


def test_r1_cli_15__navigate_calibrate_reads_basal_api_key(tmp_path, monkeypatch):
    def argv(tree):
        from basal.navigate import Tree
        t = Tree.load(tree)
        page = next(i for i in t.nodes if not t.leaf(i) and all(t.leaf(c) for c in t.children[i]))
        labels = tmp_path / "labels.jsonl"
        labels.write_text(json.dumps({"query": "refund?", "pages": [page]}) + "\n", encoding="utf-8")
        return ["calibrate", str(tree), str(labels), "-o", str(tmp_path / "cut.json")]
    seen = _navigate_with_env_key(tmp_path, monkeypatch, argv)
    assert seen == ["sk-from-environment"]
