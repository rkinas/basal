"""model_weights: a local model folder identified so that an edit of one tensor changes it. Before 3.0, model_content
sampled each file by its first, middle and last MiB, so a checkpoint whose one deep tensor was edited (outside those
MiB) kept the original's model_content: rules fitted on the original loaded on it, and the original's calibration file
was not foreign there. Both now read every model file whole (model_weights is model_content), and a calibration file
written before 3.0, whose model_content cannot be compared, is told to be refitted."""
import json
import shutil
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from test_decision_rules_signature import fitted_on, start  # noqa: F401 (fixture)
from test_local_identity import folder

import basal.calibrate as calibrate_module
from basal import decision_rules as dr
from basal import server as server_module
from basal.fold import rescaled
from basal.server import calibration_mismatch, foreign_calibration, identity_mismatch, model_content_id

safetensors_numpy = pytest.importorskip("safetensors.numpy")
SAMPLE = 2**20  # (the bytes model_content read at a file's start, middle and end before 3.0)


def model_weights_id(md, kind=None):
    return server_module.model_weights_id(md, kind)


def checkpoint(path, layers=16):
    """A model folder whose model.safetensors holds `layers` float32 tensors of 512 KiB (8 MiB in all)."""
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    rng = np.random.default_rng(0)
    tensors = {f"model.layers.{i}.mlp.down_proj.weight": rng.standard_normal((512, 256), dtype=np.float32)
               for i in range(layers)}
    safetensors_numpy.save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
    return path


def deep_tensor(f):
    """(name, byte offset in the file) of a tensor whose bytes lie outside model_content's three sampled MiB."""
    raw = f.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    size, base = len(raw), 8 + n
    sampled = [(0, SAMPLE), (size // 2 - SAMPLE // 2, size // 2 + SAMPLE // 2), (size - SAMPLE, size)]
    for name, t in json.loads(raw[8:base]).items():
        if name == "__metadata__":
            continue
        b, e = base + t["data_offsets"][0], base + t["data_offsets"][1]
        if all(e <= lo or b >= hi for lo, hi in sampled):
            return name, b
    raise AssertionError("no tensor outside the sampled MiB")


def edited(src, dst):
    """A copy of the checkpoint src with one deep tensor's first value changed (an edit of one layer's weights)."""
    shutil.copytree(src, dst)
    f = dst / "model.safetensors"
    name, at = deep_tensor(f)
    raw = bytearray(f.read_bytes())
    raw[at:at + 4] = np.float32(1234.5).tobytes()
    f.write_bytes(bytes(raw))
    return name


def flip(f, at):
    """One byte of file f inverted in place."""
    with open(f, "r+b") as fh:
        fh.seek(at)
        b = fh.read(1)
        fh.seek(at)
        fh.write(bytes([b[0] ^ 0xFF]))


@pytest.fixture
def pair(tmp_path):
    a = checkpoint(tmp_path / "preview")
    b = tmp_path / "edited"
    edited(a, b)
    return a, b


def test_an_edit_of_one_deep_tensor_changes_model_weights_not_model_content(pair, tmp_path):
    a, b = pair
    assert (a / "model.safetensors").stat().st_size > 3 * SAMPLE  # (model_content samples it)
    assert model_content_id(a) != model_content_id(b)  # full contents include the edited tensor
    assert model_weights_id(a) != model_weights_id(b)
    assert model_weights_id(a) == model_weights_id(shutil.copytree(a, tmp_path / "copy"))  # (a copy: the same)
    assert set(server_module.model_weights(a)) == {"config.json", "model.safetensors"}
    assert model_weights_id(a, "gguf") is None


def test_every_tensor_and_a_file_that_is_no_safetensors_are_read_whole(tmp_path):
    a = checkpoint(tmp_path / "a", layers=4)
    f = a / "model.safetensors"
    n = int.from_bytes(f.read_bytes()[:8], "little")
    header = json.loads(f.read_bytes()[8:8 + n])
    first = model_weights_id(a)
    assert first == model_content_id(a)
    for name, t in header.items():  # (each tensor's start, a byte inside and its end, flipped in place and back)
        if name == "__metadata__":
            continue
        lo, hi = 8 + n + t["data_offsets"][0], 8 + n + t["data_offsets"][1]
        for at in (lo, lo + (hi - lo) // 3, hi - 1):
            flip(f, at)
            assert model_weights_id(a) != first, (name, at)
            flip(f, at)
    assert model_weights_id(a) == first
    bad = folder(tmp_path / "bad", b"\x01" * 4096)  # (no safetensors header: read whole too)
    other = folder(tmp_path / "other", b"\x02" * 4096)
    assert model_weights_id(bad) != model_weights_id(other)


def test_a_file_fitted_before_3_0_is_told_to_be_refitted(tmp_path):
    """A calibration file basal-calibrate 2.8 wrote for a local folder holds that version's model_content (samples of
    each file), which never equals this version's for a large file: it is not applied, and the reason says to refit
    it, not that the folder holds other model files."""
    a = checkpoint(tmp_path / "a")
    fitted = {"model": str(a), "model_content": "0123456789abcdef", "tool": "basal-calibrate 2.8.1"}
    why = identity_mismatch({"fitted_on": fitted}, str(a), None, md=a)
    assert "basal-calibrate 2.8.1" in why and "refit with basal-calibrate" in why and "other model files" not in why
    for tool in ("basal-calibrate 3.0.3", None):  # (written since 3.0, or by another tool: as before)
        why = identity_mismatch({"fitted_on": dict(fitted, tool=tool)}, str(a), None, md=a)
        assert "holds other model files" in why


def test_rules_fitted_on_the_original_are_refused_on_the_edited_checkpoint(pair, tmp_path, start):  # noqa: F811
    a, b = pair
    entry = start("--mode", "eager", "--model", str(a))
    rules = fitted_on(tmp_path / "RULES.json", entry)
    with pytest.raises(SystemExit, match="signature_mismatch") as e:
        start("--mode", "eager", "--model", str(b), "--decision-rules", rules)
    assert "model_weights" in str(e.value) and "model_content" in str(e.value)
    assert start("--mode", "eager", "--model", str(a), "--decision-rules", rules)["decision_rules"]["id"] == "r"
    assert entry["model_weights"] == model_weights_id(a) and "model_weights" in dr.SIGNATURE_FIELDS


def test_a_calibration_fitted_on_the_original_is_foreign_on_the_edited_checkpoint(pair):
    a, b = pair
    cal = {"temperature_per_prim": {"noul": 1.2},
           "fitted_on": {"model": str(a), "model_content": model_content_id(a), "model_weights": model_weights_id(a)}}
    assert foreign_calibration(cal, str(b), b) == calibration_mismatch(cal, str(b), b)
    assert "holds other model files" in calibration_mismatch(cal, str(b), b)
    assert foreign_calibration(cal, str(a), a) is None and calibration_mismatch(cal, str(a), a) is None
    old = {"temperature_per_prim": {"noul": 1.2}, "fitted_on": {"model": str(a), "model_content": model_content_id(a)}}
    assert calibration_mismatch(old, str(b), b) is not None  # (a file before model_weights: compared as before)


def test_basal_calibrate_records_model_weights(tmp_path, monkeypatch):
    """basal-calibrate --url with a local --model, and its --from-rows refit, record fitted_on.model_weights."""
    md = checkpoint(tmp_path / "models" / "final")
    (md / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"state": "s", "questions": {"q": {
        "type": "choice", "criteria": ["a", "b"], "gold": "a"}}}) + "\n", encoding="utf-8")
    entry = dict(name="final", mode="eager", prompt_format=1, orders=1, temperature_per_prim={})
    monkeypatch.setattr(httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: {"models": [entry]}))
    monkeypatch.setattr(calibrate_module, "resolve", lambda *a, **k: md)

    async def readouts(*args):
        return [{"answers": {"q": {"probabilities": {"a": 0.8, "b": 0.2}}}}]
    monkeypatch.setattr(calibrate_module, "over_http", readouts)
    rows, first, again = tmp_path / "rows.jsonl", tmp_path / "first.json", tmp_path / "again.json"
    calibrate_module.main([str(labels), "--url", "http://h", "--model", str(md), "--no-calibration", "--save-rows",
                           str(rows), "--out", str(first)])
    calibrate_module.main([str(rows), "--from-rows", "--out", str(again)])
    for out in (first, again):
        fo = json.loads(out.read_text(encoding="utf-8"))["fitted_on"]
        assert (fo["model_content"], fo["model_weights"]) == (model_content_id(md), model_weights_id(md))


def test_a_folded_calibration_names_the_folded_weights(pair):
    a, b = pair
    cal = {"temperature_per_prim": {"noul": 1.2},
           "fitted_on": {"model": "preview", "model_content": model_content_id(a), "model_weights": model_weights_id(a)}}
    out = rescaled(cal, 2.0, b, model_content_id(b), model_weights_id(b))
    assert out["fitted_on"]["model_weights"] == model_weights_id(b)
    assert out["fitted_on"]["folded_from_identity"]["model_weights"] == model_weights_id(a)
    assert calibration_mismatch(out, str(b), b) is None


def test_the_default_path_reads_no_weights_until_asked(tmp_path, monkeypatch):
    """GET /v1/models reads the folder's weights once (then keeps the identity); the answers' path never does."""
    calls = []
    monkeypatch.setattr(server_module, "model_weights", lambda md: calls.append(md) or {"model.safetensors": (1, "x")})
    srv = server_module.Server.__new__(server_module.Server)
    srv.md, srv.kind = tmp_path, "eager"
    assert server_module.weights_of(srv) == server_module.weights_of(srv) and len(calls) == 1


def test_first_model_list_calls_that_come_together_read_the_weights_once(tmp_path, monkeypatch):
    """GET /v1/models calls that come together before the identity is known wait for one read of the model folder:
    each read the whole model in the executor the engine calls run in."""
    import asyncio
    import threading
    import time

    from test_http_status import AppServer, Engine, on_app
    reads, lock = [], threading.Lock()

    def slow(kind):
        def read(md, k=None):
            with lock:
                reads.append(kind)
            time.sleep(0.2)
            return "0123456789abcdef"
        return read
    monkeypatch.setattr(server_module, "model_content_id", slow("content"))
    monkeypatch.setattr(server_module, "model_weights_id", slow("weights"))
    srv = AppServer(Engine())
    srv.md, srv.kind = tmp_path, "eager"
    for k in ("_model_content", "_model_weights"):
        srv.__dict__.pop(k, None)

    async def go(c):
        return await asyncio.gather(*(c.get("/v1/models") for _ in range(6)))
    out = asyncio.run(on_app(srv, go))
    assert all(r.status_code == 200 for r in out)
    assert sorted(reads) == ["content", "weights"]
    assert all(r.json()["models"][0]["model_weights"] == "0123456789abcdef" for r in out)
