"""Acceptance: a V6 / V7 loop controller whose MLP overlay has only one of gate_proj / up_proj applies that half.

The controller loads its LoRA updates per projection. The graph reads gate and up as one fused [gate | up] output and
asks the controller's fused helpers for their update. A checkpoint whose overlay holds gate_proj alone (or up_proj
alone) must change that half of the fused output exactly as the standalone projection update does, and leave the other
half alone: for V6 deep overlays (pass 2 and later), V7 mixture-of-LoRA-experts overlays (pass 1 and later), and the
Coda entry overlays; with gate / up merged into one projection and kept apart (--merge on / off)."""
from __future__ import annotations

import copy
import math

import pytest
import torch
from safetensors.torch import save_file

from basal import v6v7_ext as v67
from basal import varloop_graph as vg
from tests import test_varloop as tv

D, I, R, K = 64, 64, 4, 4  # hidden, MLP width (the tiny Gemma 4's dense_I), LoRA rank, V7 experts
CORE, CODA = 2, 6          # a Core layer and a Coda layer of the tiny 8-layer looped Gemma 4 (2 + 2 + 2 + 2)
HALVES = {"gate-only": ("gate",), "up-only": ("up",), "both": ("gate", "up"), "neither": ()}
PROJ = {"gate": "gate_proj", "up": "up_proj"}


def _base_sd(g):
    return {
        "tau_anchor": torch.randn(4, D, generator=g) * 0.05,
        "coda_skip_norm.weight": torch.ones(D),
        "coda_skip_gate.weight": torch.zeros(D, D),
        "coda_skip_gate.bias": torch.zeros(D),
        "coda_hist_query": torch.randn(D, generator=g) * 0.1,
        "coda_hist_bias": torch.zeros(4),
    }


def _tau_lora(g, out_dim):
    return {"lora_A": torch.randn(R, D, generator=g) * 0.3, "lora_B": torch.randn(out_dim, R, generator=g) * 0.3,
            "tau_gate": torch.randn(4, R, generator=g) * 0.2}


def _mole(g, out_dim):
    return {"lora_A": torch.randn(K, R, D, generator=g) * 0.3, "lora_B": torch.randn(K, out_dim, R, generator=g) * 0.3,
            "router_w": torch.randn(K, D, generator=g) * 0.5, "router_phi": torch.randn(4, K, generator=g) * 0.5}


def _controller_sd(kind, halves, seed=5, core=CORE, coda=CODA):
    """A controller state dict whose MLP overlays hold `halves` of gate / up: on `core` (V6 deep or V7 MoLE overlays)
    and on `coda` (Coda entry overlays)."""
    g = torch.Generator().manual_seed(seed)
    sd = _base_sd(g)
    for h in halves:
        p = PROJ[h]
        if kind == "v6":
            for k, v in _tau_lora(g, I).items():
                sd[f"deep_overlays.core_{core}_mlp_{p}.{k}"] = v
        else:
            for k, v in _mole(g, I).items():
                sd[f"mole_overlays.mole_{core}_mlp_{p}.{k}"] = v
        for k, v in _tau_lora(g, I).items():
            sd[f"coda_overlays.coda_{coda}_mlp_{p}.{k}"] = v
    return sd


def _independent_core(ctrl, phys, p, x, gu):
    """The fused update as the standalone projections give it: each half through its own projection's update."""
    gate, up = gu[..., :I], gu[..., I:]
    return torch.cat([ctrl.apply_core(phys, "gate", p, x, gate), ctrl.apply_core(phys, "up", p, x, up)], dim=-1)


def _independent_coda(ctrl, phys, cp, x, gu):
    gate, up = gu[..., :I], gu[..., I:]
    return torch.cat([ctrl.apply_coda(phys, "gate", cp, x, gate), ctrl.apply_coda(phys, "up", cp, x, up)], dim=-1)


@pytest.mark.parametrize("kind", ["v6", "v7"])
@pytest.mark.parametrize("case", list(HALVES))
def test_p_h06__fused_core_update_matches_the_independent_projections(kind, case):
    """apply_core_gu (V6 deep / V7 MoLE) against apply_core per half, on passes 1..3."""
    ctrl = v67.PackedV6V7Controller(kind, _controller_sd(kind, HALVES[case]), "cpu")
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 5, D, generator=g)
    gu = torch.randn(2, 5, 2 * I, generator=g)
    for p in (1, 2, 3):
        got = ctrl.apply_core_gu(CORE, p, x, gu)
        want = _independent_core(ctrl, CORE, p, x, gu)
        assert torch.allclose(got, want, atol=1e-6, rtol=0), (
            f"{kind} {case} pass {p}: fused update differs by {float((got - want).abs().max()):.4g}")
        # the standalone update is real where the overlay has the half and the pass reads it
        reads = (kind == "v7") or p >= 2
        for i, h in enumerate(("gate", "up")):
            moved = float((want[..., i * I:(i + 1) * I] - gu[..., i * I:(i + 1) * I]).abs().max())
            assert (moved > 1e-4) == (h in HALVES[case] and reads), f"{kind} {case} pass {p} {h}: {moved}"


@pytest.mark.parametrize("kind", ["v6", "v7"])
@pytest.mark.parametrize("case", list(HALVES))
def test_p_h06__fused_coda_update_matches_the_independent_projections(kind, case):
    """apply_coda_gu against apply_coda per half (the Coda entry overlay is shared by V6 and V7)."""
    ctrl = v67.PackedV6V7Controller(kind, _controller_sd(kind, HALVES[case]), "cpu")
    g = torch.Generator().manual_seed(13)
    x = torch.randn(2, 5, D, generator=g)
    gu = torch.randn(2, 5, 2 * I, generator=g)
    for cp in (1, 2):
        got = ctrl.apply_coda_gu(CODA, cp, x, gu)
        want = _independent_coda(ctrl, CODA, cp, x, gu)
        assert torch.allclose(got, want, atol=1e-6, rtol=0), (
            f"{kind} {case} coda pass {cp}: fused update differs by {float((got - want).abs().max()):.4g}")


# -- the same in the graph, with gate / up merged and unmerged ---------------------------------------------------------

def _reference_gu(self, phys, p, x, gu):
    return _independent_core(self, phys, p, x, gu) if p is not None and p > 0 else gu


def _reference_coda_gu(self, phys, cp, x, gu):
    return _independent_coda(self, phys, cp, x, gu) if cp > 0 else gu


@pytest.fixture(scope="module")
def tiny_looped(tmp_path_factory):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path_factory.mktemp("h06"), n_layers=8, D=D, awaken=True,
                                                    seed=31)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    return md, model


@pytest.mark.parametrize("merge", [True, False], ids=["merge-on", "merge-off"])
@pytest.mark.parametrize("kind", ["v6", "v7"])
@pytest.mark.parametrize("case", ["gate-only", "up-only"])
def test_p_h06__graph_applies_a_one_half_mlp_overlay(tiny_looped, tmp_path, monkeypatch, merge, kind, case):
    """The looped Gemma 4 graph (three passes, so V6 deep overlays are read) answers with a one-half overlay as it does
    when the fused helpers are replaced by the independent per-projection updates."""
    md0, model = tiny_looped
    md = tmp_path / f"{kind}-{case}"
    md.mkdir()
    for f in md0.iterdir():
        (md / f.name).write_bytes(f.read_bytes())
    fname = v67.V6_CTRL_FILE if kind == "v6" else v67.V7_CTRL_FILE
    save_file(_controller_sd(kind, HALVES[case]), str(md / fname))
    ids = torch.tensor([[5, 12, 23, 7, 9, 14, 3]])
    ro = torch.tensor([[6]])

    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=merge)
    assert g.v6v7 is not None and g.v6v7.kind == kind
    got = g.forward(ids, ro=ro)
    monkeypatch.setattr(v67.PackedV6V7Controller, "apply_core_gu", _reference_gu)
    monkeypatch.setattr(v67.PackedV6V7Controller, "apply_coda_gu", _reference_coda_gu)
    want = g.forward(ids, ro=ro)
    diff = float((got - want).abs().max())
    assert math.isfinite(diff) and diff < 1e-4, f"{kind} {case} merge={merge}: hidden state differs by {diff:.4g}"
