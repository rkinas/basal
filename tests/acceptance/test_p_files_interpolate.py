"""Acceptance checks for basal-interpolate's staging: a pre-existing sibling folder named like its staging folder
survives a run (successful or failed), and two writers of the same output never publish a mix of their shards."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import basal.interpolate as interpolate_module
from basal.interpolate import interpolate

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {"architectures": ["LlamaForCausalLM"], "hidden_size": 8,
          "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "dtype": "bfloat16"}


def checkpoint(d, seed):
    """A tiny two-shard checkpoint: a.weight in the first shard, b.weight and pos.ids in the second."""
    d = Path(d)
    d.mkdir(parents=True)
    g = torch.Generator().manual_seed(seed)
    t = {"a.weight": torch.randn(4, 8, generator=g).to(torch.bfloat16),
         "b.weight": torch.randn(3, generator=g).to(torch.bfloat16), "pos.ids": torch.arange(5) + seed}
    f1, f2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({"a.weight": t["a.weight"]}, d / f1)
    save_file({k: v for k, v in t.items() if k != "a.weight"}, d / f2)
    wm = {"a.weight": f1, "b.weight": f2, "pos.ids": f2}
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (d / "config.json").write_text(json.dumps(CONFIG))
    (d / "tokenizer.json").write_text("{}")
    (d / "basal.json").write_text(json.dumps({"name": f"m{seed}", "prompt": 2}))
    return d, t


def load_dir(d):
    out = {}
    for f in Path(d).rglob("*.safetensors"):
        out.update(load_file(f))
    return out


def test_p_h05__a_preexisting_staging_named_sibling_survives_a_successful_run(tmp_path):
    old, _ = checkpoint(tmp_path / "old", 1)
    new, tn = checkpoint(tmp_path / "new", 2)
    sibling = tmp_path / ".result.partial"
    sibling.mkdir()
    (sibling / "marker.txt").write_text("not basal-interpolate's")
    out = interpolate(old, new, 1.0, tmp_path / "result")
    assert (sibling / "marker.txt").is_file(), "the run deleted a folder it did not create"
    assert (sibling / "marker.txt").read_text() == "not basal-interpolate's"
    r = load_dir(out)
    assert set(r) == set(tn) and all(torch.equal(r[k], tn[k]) for k in tn)


def test_p_h05__a_preexisting_staging_named_sibling_survives_a_failed_run(tmp_path, monkeypatch):
    old, _ = checkpoint(tmp_path / "old", 1)
    new, _ = checkpoint(tmp_path / "new", 2)
    sibling = tmp_path / ".result.partial"
    sibling.mkdir()
    (sibling / "marker.txt").write_text("keep")
    real, calls = interpolate_module.save_streamed, []

    def fail_second(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(interpolate_module, "save_streamed", fail_second)
    with pytest.raises(RuntimeError, match="disk full"):
        interpolate(old, new, 0.5, tmp_path / "result")
    assert (sibling / "marker.txt").is_file(), "the failed run's cleanup deleted a folder it did not create"
    assert not (tmp_path / "result").exists()


DRIVER = r'''
import json, sys, time, traceback
from pathlib import Path
cfg = json.loads(sys.argv[1])
sync = Path(cfg["sync"])
import basal.interpolate as ip
real, n = ip.save_streamed, [0]

def wait_any(names, timeout=60):
    end = time.time() + timeout
    while time.time() < end and not any((sync / x).exists() for x in names):
        time.sleep(0.02)

def hooked(*a, **k):
    out = real(*a, **k)
    n[0] += 1
    if n[0] == 1:  # the first shard is written: tell the test, then wait for the other writer's step
        (sync / (cfg["name"] + "-1")).touch()
        wait_any(cfg["wait"])
    return out

ip.save_streamed = hooked
result = {"ok": False}
try:
    ip.interpolate(cfg["old"], cfg["new"], cfg["alpha"], cfg["out"])
    result["ok"] = True
except BaseException as e:
    result["error"] = f"{type(e).__name__}: {e}"
finally:
    (sync / (cfg["name"] + ".json")).write_text(json.dumps(result))
    (sync / (cfg["name"] + "-done")).touch()
'''


def test_p_h05__two_writers_of_one_output_publish_exactly_one_complete_checkpoint(tmp_path):
    """Writer A (alpha 0) writes its first shard and pauses; writer B (alpha 1, same --out) starts, writes its first
    shard and pauses; A finishes and publishes; then B finishes. Exactly one writer succeeds and the published folder
    holds that writer's tensors only."""
    old, to = checkpoint(tmp_path / "old", 1)
    new, tn = checkpoint(tmp_path / "new", 2)
    out = tmp_path / "result"
    sync = tmp_path / "sync"
    sync.mkdir()
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))

    def start(name, alpha, wait):
        cfg = dict(sync=str(sync), name=name, alpha=alpha, wait=wait, old=str(old), new=str(new), out=str(out))
        return subprocess.Popen([sys.executable, str(driver), json.dumps(cfg)], env=env, cwd=str(tmp_path))

    a = start("A", 0.0, ["B-1", "B-done"])
    end = time.time() + 90
    while time.time() < end and not ((sync / "A-1").exists() or (sync / "A-done").exists()):
        time.sleep(0.02)
    b = start("B", 1.0, ["A-done"])
    assert a.wait(timeout=120) == 0 and b.wait(timeout=120) == 0
    res = {n: json.loads((sync / f"{n}.json").read_text()) for n in "AB"}
    winners = [n for n in "AB" if res[n]["ok"]]
    assert len(winners) == 1, f"expected exactly one writer to publish: {res}"
    # alpha 0 gives the old weights, alpha 1 the new ones; tensors that are not floating point (pos.ids) always come
    # from the new checkpoint
    want = dict(to, **{"pos.ids": tn["pos.ids"]}) if winners[0] == "A" else tn
    r = load_dir(out)
    assert set(r) == set(want)
    mixed = sorted(k for k in want if not torch.equal(r[k], want[k]))
    assert not mixed, f"the published checkpoint of writer {winners[0]} holds the other writer's {mixed}"
