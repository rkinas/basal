"""The disk tier's signature (--state-cache-dir) covers what decides a cached state's keys / values: the forward
(--llama-graph), a looped model's resolved settings and settings files, and the FP8 accumulation. A restart with the
same of them reads the states back; with another one it computes its own."""
import json
import os
import random

import pytest

from basal import engine as engine_mod, state_disk
from tests.test_engine import tiny
from tests.test_engine16 import Stub, check
from tests.test_state_cache import requests

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file owners and modes")

LOOP = {"n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1, "rms_eps": 1e-6, "arch": "llama"}


@pytest.fixture(autouse=True)
def small_arena(monkeypatch):
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 64 << 20, raising=False)
    monkeypatch.setattr(state_disk.DiskTier, "LOCK_WAIT", 0.3, raising=False)


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (d / "model.safetensors").write_bytes(bytes(range(256)) * 1024)
    (d / "varloop.json").write_text(json.dumps(LOOP))
    return d


def options(be):
    return be._state_options({"dtype": "float32"})


def test_the_signature_follows_the_forward_the_loop_settings_and_fp8_accumulation(model_dir, monkeypatch):
    """--llama-graph, a looped model's resolved settings (passes, exit, its runtime options) and --fp8-accum full (or
    --deterministic) each give another signature; the same engine gives the same one."""
    monkeypatch.setattr(engine_mod, "FP8_FAST_ACCUM", [True])  # (the default, whatever an earlier test left)
    be = Stub(tiny())
    base = state_disk.state_signature(model_dir, options(be))
    assert base == state_disk.state_signature(model_dir, options(Stub(tiny())))
    be.llama = object()
    assert state_disk.state_signature(model_dir, options(be)) != base
    be = Stub(tiny())
    be.varloop_resolved = lambda: {"varloop_passes": 2, "varloop_exit_tau": None, "varloop_contrast_omega": None,
                                   "varloop_options": {"workset": True}}
    looped = state_disk.state_signature(model_dir, options(be))
    assert looped != base
    be.varloop_resolved = lambda: {"varloop_passes": 3, "varloop_exit_tau": None, "varloop_contrast_omega": None,
                                   "varloop_options": {"workset": True}}
    assert state_disk.state_signature(model_dir, options(be)) not in (base, looped)
    monkeypatch.setattr(engine_mod, "FP8_FAST_ACCUM", [False])
    assert state_disk.state_signature(model_dir, options(Stub(tiny()))) != base


@pytest.mark.parametrize("name", ["varloop.json", "pass2_lora.json", "core_gate_head.json", "u1a16_gauge_meta.json"])
def test_the_signature_follows_a_looped_models_settings_files(model_dir, name):
    """A looped model's settings files are part of its identity (its gates, controllers and LoRA weights are among the
    safetensors already): an rms_eps changed in varloop.json changed the cached keys / values with the same
    signature in 3.0.5."""
    base = state_disk.state_signature(model_dir, {})
    assert base == state_disk.state_signature(model_dir, {})
    f = model_dir / name
    f.write_text(json.dumps(dict(LOOP, rms_eps=1e-3)) if name == "varloop.json" else "{}")
    assert state_disk.state_signature(model_dir, {}) != base


def test_a_restart_with_the_same_settings_reads_the_states_and_another_computes_them(model_dir, tmp_path):
    """Restarts over one directory: the same settings read the state back, another number of passes or another
    varloop.json compute it (the namespace changed; 3.0.5's disk caches are misses for the same reason)."""
    root = tmp_path / "states"
    g = requests(random.Random(7), [1] + [random.Random(7).randrange(3, 50) for _ in range(30)], 1)
    running = []

    def restart(passes=2):
        if running:  # (the old server's writes done and its lock released, as in a restart)
            running.pop().state_cache.close()
        be = Stub(tiny())
        be.varloop_resolved = lambda: {"varloop_passes": passes, "varloop_exit_tau": None,
                                       "varloop_contrast_omega": None, "varloop_options": None}
        be._state_disk(model_dir, root, 1.0, options(be), 1, 16)
        running.append(be)
        check(be, g)
        be.state_cache.disk.flush()
        return be.state_cache.stats()

    try:
        assert restart()["disk_loads"] == 0
        assert restart()["disk_loads"] == 1                     # the same settings: read back
        assert restart(passes=3)["disk_loads"] == 0             # another number of passes: computed
        (model_dir / "varloop.json").write_text(json.dumps(dict(LOOP, rms_eps=1e-3)))
        assert restart()["disk_loads"] == 0                     # another varloop.json: computed
        assert restart()["disk_loads"] == 1
    finally:
        for be in running:
            be.state_cache.close()


@pytest.fixture
def sharded_dir(tmp_path):
    """A model whose shard index names two shards in a subfolder (as test_interpolate's sharded checkpoints)."""
    d = tmp_path / "sharded"
    (d / "weights").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (d / "weights" / "model-00001-of-00002.safetensors").write_bytes(bytes(range(256)) * 512)
    (d / "weights" / "model-00002-of-00002.safetensors").write_bytes(bytes(range(255, -1, -1)) * 512)
    index = {"weight_map": {"a.weight": "weights/model-00001-of-00002.safetensors",
                            "b.weight": "weights/model-00002-of-00002.safetensors"}}
    (d / "model.safetensors.index.json").write_text(json.dumps(index))
    return d


def test_the_signature_follows_a_shard_in_a_subfolder_and_the_shard_index(sharded_dir):
    """The shards a shard index names, in a subfolder too, and the index itself are part of the identity: a tensor
    changed in a nested shard, or a tensor the index maps to the other shard, left the signature as it was."""
    base = state_disk.state_signature(sharded_dir, {})
    assert base == state_disk.state_signature(sharded_dir, {})  # the same checkpoint: the same signature
    shard = sharded_dir / "weights" / "model-00001-of-00002.safetensors"
    data = bytearray(shard.read_bytes())
    data[100] ^= 1
    shard.write_bytes(bytes(data))
    changed = state_disk.state_signature(sharded_dir, {})
    assert changed != base
    index = json.loads((sharded_dir / "model.safetensors.index.json").read_text())
    index["weight_map"]["b.weight"] = "weights/model-00001-of-00002.safetensors"  # both shards still exist
    (sharded_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    assert state_disk.state_signature(sharded_dir, {}) not in (base, changed)


def test_a_restart_over_a_changed_nested_shard_computes_the_states(sharded_dir, tmp_path):
    """Restarts over one directory with a sharded model: the same checkpoint reads the state back; a changed shard in
    the subfolder, or a changed index, computes it."""
    root = tmp_path / "states"
    g = requests(random.Random(7), [1] + [random.Random(7).randrange(3, 50) for _ in range(30)], 1)
    running = []

    def restart():
        if running:  # (the old server's writes done and its lock released, as in a restart)
            running.pop().state_cache.close()
        be = Stub(tiny())
        be._state_disk(sharded_dir, root, 1.0, options(be), 1, 16)
        running.append(be)
        check(be, g)
        be.state_cache.disk.flush()
        return be.state_cache.stats()

    try:
        assert restart()["disk_loads"] == 0
        assert restart()["disk_loads"] == 1                     # the same checkpoint: read back
        shard = sharded_dir / "weights" / "model-00002-of-00002.safetensors"
        shard.write_bytes(shard.read_bytes()[::-1])
        assert restart()["disk_loads"] == 0                     # a changed nested shard: computed
        assert restart()["disk_loads"] == 1
        index = json.loads((sharded_dir / "model.safetensors.index.json").read_text())
        index["weight_map"]["a.weight"] = "weights/model-00002-of-00002.safetensors"
        (sharded_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        assert restart()["disk_loads"] == 0                     # another shard map: computed
    finally:
        for be in running:
            be.state_cache.close()


def test_a_weight_file_edited_in_place_with_its_old_time_gets_a_new_signature(model_dir):
    """The signature hashes every weight file whole (file_identity.verified_file), so a byte changed in place, the
    modification time put back, is noticed at the next start. docs/SERVING.md said such edits went unnoticed and that
    the weights were sampled, and state_disk kept the sampling's constants."""
    from pathlib import Path
    from basal import file_identity
    f = model_dir / "model.safetensors"
    before, st = state_disk.weights_identity(model_dir), f.stat()
    data = bytearray(f.read_bytes())
    data[len(data) // 3] ^= 1  # (a byte no sample of the first, middle or last MiB would read)
    f.write_bytes(bytes(data))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    file_identity._digest.cache_clear()
    assert state_disk.weights_identity(model_dir) != before
    doc = (Path(__file__).parents[1] / "docs" / "SERVING.md").read_text()
    what = doc[doc.index("- **What is not read.**"):]
    what = what[: what.index("\n- **", 1)]
    assert "SHA-256 of its whole content" in what and "sampled" not in what and "not noticed" not in what
    assert not hasattr(state_disk, "SAMPLES")


def test_start_up_reads_each_weight_file_once(model_dir, monkeypatch):
    """Start-up's identities of the model (the calibration check's model_content_id, GET /v1/models' model_weights,
    and the disk tier's signature) each hash the weights in full, through file_identity.verified_file, which keeps a
    file's digest for its identity (device, inode, size, times): the weights are read once per process, not once per
    caller. An edited file is read again (test_a_weight_file_edited_in_place_with_its_old_time_gets_a_new_signature)."""
    import builtins

    from basal import file_identity, server
    w = os.path.realpath(model_dir / "model.safetensors")
    file_identity._digest.cache_clear()
    opened, real = [], builtins.open

    def counting(f, *a, **k):
        if os.path.realpath(str(f)) == w:
            opened.append(f)
        return real(f, *a, **k)
    monkeypatch.setattr(builtins, "open", counting)
    first = server.model_content_id(model_dir), server.model_weights_id(model_dir)
    sig = state_disk.state_signature(model_dir, {"dtype": "float32"})
    again = server.model_content_id(model_dir), server.model_weights_id(model_dir)
    assert len(opened) == 1 and first == again and first[0] is not None
    assert state_disk.state_signature(model_dir, {"dtype": "float32"}) == sig and len(opened) == 1
