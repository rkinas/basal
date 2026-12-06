"""A V6 / V7 controller layer that updates only one of the MLP's gate and up projections has that update applied.

The graph runs gate and up as one fused `[gate | up]` output, with --merge on and off alike, and adds the controller's
updates through apply_core_gu and apply_coda_gu. Those added them only when the layer held both, so a gate-only or an
up-only overlay was dropped while apply_core and apply_coda, on the separate projections, applied it."""
from __future__ import annotations

import copy

import pytest
import torch

from basal import v6v7_ext as v67
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from tests import test_varloop as tv

D, I, R, K = 64, 64, 4, 4  # hidden size, MLP width (gate and up each), overlay rank, V7 experts
CORE, CODA = 2, 6  # a block-2 Core layer and the first Coda layer of the tiny 8-layer model


def _base_sd(g):
    return {
        "tau_anchor": torch.randn(4, D, generator=g) * 0.2,
        "coda_skip_norm.weight": torch.ones(D),
        "coda_skip_gate.weight": torch.randn(D, D, generator=g) * 0.1,
        "coda_skip_gate.bias": torch.randn(D, generator=g) * 0.05,
        "coda_hist_query": torch.randn(D, generator=g) * 0.2,
        "coda_hist_bias": torch.zeros(4),
    }


def _tau_lora(g, pref, zero=False):
    b = torch.zeros(I, R) if zero else torch.randn(I, R, generator=g) * 0.3
    return {f"{pref}.lora_A": torch.randn(R, D, generator=g) * 0.3, f"{pref}.lora_B": b,
            f"{pref}.tau_gate": torch.randn(4, R, generator=g) * 0.3}


def _mole(g, pref, zero=False):
    b = torch.zeros(K, I, R) if zero else torch.randn(K, I, R, generator=g) * 0.3
    return {f"{pref}.lora_A": torch.randn(K, R, D, generator=g) * 0.3, f"{pref}.lora_B": b,
            f"{pref}.router_w": torch.randn(K, D, generator=g) * 0.3,
            f"{pref}.router_phi": torch.randn(4, K, generator=g) * 0.3}


def _sd(kind, where, halves, zero=(), seed=31):
    """A controller state dict whose `where` layer ("deep", "mole" or "coda") updates the MLP projections in `halves`;
    those in `zero` get a zero lora_B (an update of exactly zero)."""
    g = torch.Generator().manual_seed(seed)
    sd = _base_sd(g)
    for half in ("gate", "up"):
        hg = torch.Generator().manual_seed(seed + (1 if half == "gate" else 2))  # (the same tensors in every subset)
        if half not in halves:
            continue
        if where == "deep":
            sd.update(_tau_lora(hg, f"deep_overlays.core_{CORE}_mlp_{half}_proj", zero=half in zero))
        elif where == "mole":
            sd.update(_mole(hg, f"mole_overlays.mole_{CORE}_mlp_{half}_proj", zero=half in zero))
        else:
            sd.update(_tau_lora(hg, f"coda_overlays.coda_{CODA}_mlp_{half}_proj", zero=half in zero))
    return sd


CASES = [("v6", "deep", 2), ("v6", "deep", 3), ("v7", "mole", 1), ("v7", "mole", 2), ("v6", "coda", 1), ("v7", "coda", 2)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("halves", [("gate",), ("up",), ("gate", "up"), ()])
@pytest.mark.parametrize("kind,where,p", CASES)
def test_fused_update_is_the_separate_projections_update(kind, where, p, halves, dtype):
    """apply_core_gu / apply_coda_gu equal apply_core / apply_coda on each half, bit for bit, for gate only, up only,
    both and neither: V6 deep overlays, V7 mixture-of-experts overlays and the Coda overlays."""
    ctrl = v67.PackedV6V7Controller(kind, _sd(kind, where, halves), device="cpu")
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2, 7, D, generator=g).to(dtype)
    yg, yu = torch.randn(2, 7, I, generator=g).to(dtype), torch.randn(2, 7, I, generator=g).to(dtype)
    gu = torch.cat([yg, yu], dim=-1)
    if where == "coda":
        fused = ctrl.apply_coda_gu(CODA, p, x, gu)
        sep = [ctrl.apply_coda(CODA, s, p, x, y) for s, y in (("gate", yg), ("up", yu))]
    else:
        fused = ctrl.apply_core_gu(CORE, p, x, gu)
        sep = [ctrl.apply_core(CORE, s, p, x, y) for s, y in (("gate", yg), ("up", yu))]
    for s, y, out in zip(("gate", "up"), (yg, yu), sep):
        assert torch.equal(out, y) != (s in halves), f"{s}: the separate projection's update"
    assert torch.equal(fused, torch.cat(sep, dim=-1)), f"{halves}: {(fused - torch.cat(sep, -1)).abs().max()}"


@pytest.fixture(scope="module")
def tiny_cortex(tmp_path_factory):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path_factory.mktemp("gu"), n_layers=8, D=D, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False  # (dense, so the working set runs too)
    return md, model


def _answers(md, model, kind, sd, merge, monkeypatch):
    """The fixed-pass forward (3 passes: full tokens) and the early-exit forward with a working set of 4 + 4 tokens."""
    for f in (v67.V6_CTRL_FILE, v67.V7_CTRL_FILE):
        (md / f).unlink(missing_ok=True)
    from safetensors.torch import save_file
    save_file(sd, str(md / (v67.V7_CTRL_FILE if kind == "v7" else v67.V6_CTRL_FILE)))
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=merge, exit_tau="off")
    assert g.v6v7 is not None and g.v6v7.kind == kind and bool(g.merged) == merge
    gen = torch.Generator().manual_seed(9)
    ids = torch.randint(1, 100, (2, 18), generator=gen)
    ro = torch.tensor([[17], [17]])
    h_full = g.forward(ids, ro=ro)  # 18 > 8: the fixed-pass forward takes the working set when it is on
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    monkeypatch.setenv("VARLOOP_WORKSET", "0")
    g_plain = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=merge, exit_tau="off")
    monkeypatch.delenv("VARLOOP_WORKSET")
    assert not g_plain.rt_cfg.workset and g.rt_cfg.workset
    h_plain = g_plain.forward(ids, ro=ro)
    _, p_ws, _ = g.forward_with_exit(ids, ro, readout, [[20, 121]] * 2)
    assert g.last_exit_stats["mode"] == "workset_guard"
    return h_full, h_plain, p_ws


@pytest.mark.parametrize("merge", [True, False])
@pytest.mark.parametrize("kind,where,half", [("v6", "deep", "gate"), ("v6", "deep", "up"), ("v7", "mole", "gate"),
                                             ("v6", "coda", "up"), ("v7", "coda", "gate")])
def test_graph_applies_a_one_sided_mlp_overlay(tiny_cortex, monkeypatch, merge, kind, where, half):
    """Through the graph (full-token passes, the working-set passes, the Coda), with --merge on and off: a layer with
    only `half` answers as the same layer with both halves where the other half's update is exactly zero (the path
    that always applied), and differently from no overlay."""
    md, model = tiny_cortex
    other = "up" if half == "gate" else "gate"
    one = _answers(md, model, kind, _sd(kind, where, (half,)), merge, monkeypatch)
    both = _answers(md, model, kind, _sd(kind, where, ("gate", "up"), zero=(other,)), merge, monkeypatch)
    none = _answers(md, model, kind, _sd(kind, where, ()), merge, monkeypatch)
    for name, a, b, c in zip(("fixed passes, working set", "fixed passes, every token", "early exit, working set"),
                             one, both, none):
        assert torch.equal(a, b), f"{name}: {(a - b).abs().max()}"
        assert not torch.equal(a, c), f"{name}: the {half}-only overlay was dropped"
