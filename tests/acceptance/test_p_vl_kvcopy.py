"""Acceptance: the WorkSet second pass copies the selected first-pass keys and values once, not twice.

forward_with_exit's WorkSet path selects the first-pass K / V of the rows that continue with integer (advanced)
indexing, which already makes new storage, and then cloned the result: two allocations and copies of every selected K
and V. When every row continues, the first-pass buffers also stayed alive beside the copy.

The check follows the data: every first-pass K / V tensor the pass-1 cache step stores is tracked, every copying op
(index, index_select, gather, clone, a copy into a new tensor) that reads a tracked tensor makes a tracked tensor one
copy further, and the K / V that the second pass's first layer step receives is looked up. A mixed batch (one row
exits early) and an all-deep batch are both read; their answers must stay those of each row read alone.

Fixture: the dense tiny looped Gemma 4 with a V6 controller and a core gate, a 4 + 4 token working set, three passes.
The same checks run on CUDA where there is one; a peak-VRAM measurement needs launch-size models on a GPU."""
from __future__ import annotations

import copy

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from basal import varloop as vl
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

LIDS = [20, 121]
T = 3
aten = torch.ops.aten
COPIES = {aten.index.Tensor, aten.index_select.default, aten.gather.default, aten.clone.default,
          aten._to_copy.default}


def _key(t):
    return t.untyped_storage().data_ptr()


class _CopyDepth(TorchDispatchMode):
    """How many copies away from a first-pass K / V each tensor is (views share their base's storage and depth)."""

    def __init__(self):
        super().__init__()
        self.depth = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in COPIES and isinstance(out, torch.Tensor) and args and isinstance(args[0], torch.Tensor):
            d = self.depth.get(_key(args[0]))
            if d is not None and _key(out) != _key(args[0]):
                self.depth[_key(out)] = d + 1
        elif func is aten.copy_.default and isinstance(args[1], torch.Tensor):
            d = self.depth.get(_key(args[1]))
            if d is not None and _key(args[0]) != _key(args[1]):
                self.depth[_key(args[0])] = d + 1
        return out


@pytest.fixture(scope="module")
def cortex_dense(tmp_path_factory):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path_factory.mktemp("kvcopy"), n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)  # every row would continue
    return md, model


def _graph(md, model, monkeypatch, device="cpu"):
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model).to(device), md, num_passes=T, merge=True)
    assert g.rt_cfg.workset
    return g


def _rows():
    gen = torch.Generator().manual_seed(9)
    return [torch.randint(2, 100, (n,), generator=gen).tolist() for n in (18, 15)]


def _batch(rows, device):
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows], device=device)
    last = torch.tensor([len(r) - 1 for r in rows], device=device)
    return ids, last[:, None], last


def _traced(g, monkeypatch, rows, deep, device):
    """forward_with_exit on `rows`, the rows marked in `deep` continuing: (probabilities, passes, copy depth of the K and
    V of each Core layer as the second pass's first step receives them)."""
    mode = _CopyDepth()
    seen = {}
    real_p1, real_ws = g._layer_step_pass1_cache, g._layer_step_workset

    def pass1(phys_idx, h, rope_ctx, masks, core_kv_slot, *a, **k):
        out = real_p1(phys_idx, h, rope_ctx, masks, core_kv_slot, *a, **k)
        for t in core_kv_slot:
            mode.depth[_key(t)] = 0
        return out

    def workset(phys_idx, sub_h, sub_rope, sub_pos, twl, core_kv_slot, *a, **k):
        if phys_idx not in seen:
            seen[phys_idx] = tuple(mode.depth.get(_key(t)) for t in core_kv_slot)
        return real_ws(phys_idx, sub_h, sub_rope, sub_pos, twl, core_kv_slot, *a, **k)

    monkeypatch.setattr(g, "_layer_step_pass1_cache", pass1)
    monkeypatch.setattr(g, "_layer_step_workset", workset)
    real_needs = vl.needs_deep
    mask = torch.tensor(deep, device=device)
    monkeypatch.setattr(vl, "needs_deep", lambda pg, tau: mask.clone())
    readout = CodeReadout(g._p_head, softcap=g.softcap)
    ids, ro, twl = _batch(rows, device)
    try:
        with mode:
            _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * len(rows), twl=twl)
    finally:
        monkeypatch.setattr(vl, "needs_deep", real_needs)
        monkeypatch.setattr(g, "_layer_step_pass1_cache", real_p1)
        monkeypatch.setattr(g, "_layer_step_workset", real_ws)
    assert g.last_exit_stats["mode"] == "core_gate_workset"
    assert seen, "the WorkSet second pass did not run"
    return p, passes, seen


def _alone(g, row, deep, device):
    """The row read alone: probabilities and passes, as the serving path reads it."""
    readout = CodeReadout(g._p_head, softcap=g.softcap)
    ids, ro, twl = _batch([row], device)
    tau = 1.0 if deep else 0.0  # (the gate's P(pass 1 correct) is 0.047: tau 1 sends the row deeper, tau 0 exits it)
    _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS], twl=twl, tau=tau)
    return p[0], int(passes[0])


def _setup(cortex_dense, monkeypatch, device):
    md, model = cortex_dense
    g = _graph(md, model, monkeypatch, device)
    g._p_head = copy.deepcopy(model).to(device).get_output_embeddings()
    return g


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_p_m13__mixed_batch_copies_selected_kv_once(cortex_dense, monkeypatch, device):
    g = _setup(cortex_dense, monkeypatch, device)
    rows = _rows()
    p, passes, seen = _traced(g, monkeypatch, rows, [True, False], device)
    assert [int(x) for x in passes] == [T, 1]
    for phys, (dk, dv) in sorted(seen.items()):
        assert dk is not None and dv is not None, f"layer {phys}: K / V do not come from the first pass"
        assert dk <= 1 and dv <= 1, f"layer {phys}: selected K copied {dk}x, V {dv}x"
    for k, deep in ((0, True), (1, False)):
        pa, na = _alone(g, rows[k], deep, device)
        assert int(passes[k]) == na
        assert torch.allclose(p[k].float().cpu(), pa.float().cpu(), atol=1e-5, rtol=0), f"row {k}: {p[k]} vs {pa}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_p_m13__all_deep_batch_reuses_the_first_pass_kv(cortex_dense, monkeypatch, device):
    """Every row continues: the second pass works in the first pass's K / V storage (nothing reads it afterwards), so
    the first-pass buffers are not kept beside a copy; the answers are those of each row alone."""
    g = _setup(cortex_dense, monkeypatch, device)
    rows = _rows()
    p, passes, seen = _traced(g, monkeypatch, rows, [True, True], device)
    assert [int(x) for x in passes] == [T, T]
    for phys, (dk, dv) in sorted(seen.items()):
        assert dk is not None and dv is not None, f"layer {phys}: K / V do not come from the first pass"
        assert dk == 0 and dv == 0, f"layer {phys}: K copied {dk}x, V {dv}x when every row continues"
    for k in (0, 1):
        pa, na = _alone(g, rows[k], True, device)
        assert int(passes[k]) == na == T
        assert torch.allclose(p[k].float().cpu(), pa.float().cpu(), atol=1e-5, rtol=0), f"row {k}: {p[k]} vs {pa}"
