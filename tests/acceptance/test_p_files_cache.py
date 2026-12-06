"""Acceptance checks for cache identity: the disk state cache's signature follows the weights a checkpoint actually
serves (nested shards and the shard index included), and an incomplete W4A16 pack cache is repaired once, not on every
start-up."""
import copy
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from basal.state_disk import state_signature

CONFIG = {"architectures": ["LlamaForCausalLM"], "hidden_size": 8, "model_type": "llama"}


def _save(tensors, path):
    """Write a safetensors file through a new inode (a rewrite never reuses the old file's identity)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)


def _nested_checkpoint(d, value=1.0):
    """A sharded checkpoint whose shards sit in a subfolder, found only through model.safetensors.index.json."""
    d = Path(d)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(CONFIG))
    f1, f2 = "weights/model-00001-of-00002.safetensors", "weights/model-00002-of-00002.safetensors"
    _save({"a.weight": torch.full((4, 8), value)}, d / f1)
    _save({"b.weight": torch.ones(3)}, d / f2)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a.weight": f1, "b.weight": f2}}))
    return d, f1


def test_p_h04__a_changed_tensor_in_a_nested_shard_changes_the_state_signature(tmp_path):
    md, f1 = _nested_checkpoint(tmp_path / "m")
    before = state_signature(md, {})
    assert state_signature(md, {}) == before  # an unchanged checkpoint keeps its signature: its cached states hit
    _save({"a.weight": torch.full((4, 8), 2.0)}, md / f1)  # new weights in the nested shard the index names
    assert state_signature(md, {}) != before, "new weights in a nested shard kept the old disk-cache signature"


def test_p_h04__remapping_a_tensor_between_two_existing_shards_changes_the_state_signature(tmp_path):
    md = tmp_path / "m"
    md.mkdir()
    (md / "config.json").write_text(json.dumps(CONFIG))
    s1, s2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    # both shards hold a tensor named a.weight with different values; the index decides which one is served
    _save({"a.weight": torch.full((4, 8), 1.0), "b.weight": torch.ones(3)}, md / s1)
    _save({"a.weight": torch.full((4, 8), 5.0), "c.weight": torch.ones(2)}, md / s2)
    index = md / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a.weight": s1, "b.weight": s1, "c.weight": s2}}))
    before = state_signature(md, {})
    assert state_signature(md, {}) == before
    index.write_text(json.dumps({"weight_map": {"a.weight": s2, "b.weight": s1, "c.weight": s2}}))
    assert state_signature(md, {}) != before, "serving a.weight from the other shard kept the disk-cache signature"


def test_p_l01__an_incomplete_w4a16_cache_is_repaired_once_and_the_next_start_packs_nothing(tmp_path, monkeypatch):
    from basal import u1_a16_triton as u1a
    from basal import varloop_graph as vg
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=53)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("VARLOOP_U1_A16_LAYERS", raising=False)
    ids, ro = torch.tensor([[5, 12, 23, 7, 9]]), torch.tensor([[4]])

    g_ref = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    out_ref = g_ref.forward(ids, ro=ro)
    cache_p = g_ref.u1_a16_stats["cache_file"]
    assert cache_p is not None
    # a structurally valid cache (verified metadata) with one scale tensor missing
    with safe_open(cache_p, framework="pt", device="cpu") as sf:
        meta, tensors = sf.metadata(), {k: sf.get_tensor(k) for k in sf.keys()}
    del tensors["L1.q_proj.s"]
    save_file(tensors, cache_p, metadata=meta)

    real_pack, calls = u1a.pack_u1_had16_a16, []

    def counting_pack(*a, **k):
        calls.append(1)
        return real_pack(*a, **k)

    monkeypatch.setattr(u1a, "pack_u1_had16_a16", counting_pack)
    first = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert len(calls) == 1  # the one projection whose scales are missing is packed again
    assert torch.equal(first.forward(ids, ro=ro), out_ref)
    calls.clear()
    second = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert len(calls) == 0, f"the second start packed {len(calls)} projection(s) again: the repair was not kept"
    assert torch.equal(second.forward(ids, ro=ro), out_ref)
