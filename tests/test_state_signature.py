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
