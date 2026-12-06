"""Acceptance: with TAPS on, a short prompt's answer does not depend on its batch partner.

The looped Gemma 4 graph reads a batch through the WorkSet path when its padded width exceeds the working set
(VARLOOP_WORKSET_SUFFIX + VARLOOP_WORKSET_TOPK tokens), and through the full-token path otherwise. With VARLOOP_TAPS=1
and three passes, a short prompt alone (full-token path) and the same prompt beside an 18-token prompt (WorkSet path,
all its tokens selected) must answer the same, in either order. With a 4 + 4 token working set the short prompt's
first-option probability was 0.5468 alone and 0.6034 beside the long one. TAPS off is the control.

Refusing VARLOOP_TAPS=1 at start-up, with an error that names it, also closes the defect: then no graph is built that
could answer differently.

Fixture: a dense tiny looped Gemma 4 (2 + 2 + 2 + 2 layers) with a V6 controller and a core gate that sends every row
to the deeper passes."""
from __future__ import annotations

import copy

import pytest
import torch

from basal import varloop_graph as vg
from basal.readout import CodeReadout
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

LIDS = [20, 121]
T = 3


@pytest.fixture(scope="module")
def cortex_dense(tmp_path_factory):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path_factory.mktemp("taps"), n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False  # (the WorkSet path runs on dense models only)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)  # P(pass 1 correct) = 0.047: every row takes the deeper passes
    return md, model


def _rows(n_short):
    g = torch.Generator().manual_seed(5)
    short = torch.randint(2, 100, (n_short,), generator=g).tolist()
    long = torch.randint(2, 100, (18,), generator=g).tolist()
    return short, long


def _batch(rows):
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    last = torch.tensor([len(r) - 1 for r in rows])
    return ids, last[:, None], last


def _graph(md, model, monkeypatch, taps, **kw):
    """The graph, or None when TAPS is refused at start-up (only TAPS may be refused, and by name)."""
    monkeypatch.setenv("VARLOOP_TAPS", "1" if taps else "0")
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    try:
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=T, merge=True, **kw)
    except ValueError as e:
        if taps and "VARLOOP_TAPS" in str(e):
            return None
        raise
    assert g.rt_cfg.workset and g.rt_cfg.taps == taps
    assert (g.rt_cfg.workset_suffix, g.rt_cfg.workset_topk) == (4, 4)
    return g


def _cases(short, long):
    """(name, rows, index of the subject row); the short subject first, alone."""
    return [
        ("short alone", [short], 0),
        ("short beside the 18-token prompt", [short, long], 0),
        ("short after the 18-token prompt", [long, short], 1),
    ], [
        ("long alone", [long], 0),
        ("long beside the short prompt", [long, short], 0),
        ("long after the short prompt", [short, long], 1),
    ]


@pytest.mark.parametrize("taps", [True, False], ids=["taps-on", "taps-off"])
@pytest.mark.parametrize("n_short", [6, 8])
def test_p_m01__short_prompt_answer_independent_of_batch_partner_with_exit(cortex_dense, monkeypatch, taps, n_short):
    """forward_with_exit (the serving path: core gate, WorkSet, pass-1 guard), three passes."""
    md, model = cortex_dense
    g = _graph(md, model, monkeypatch, taps)
    if g is None:
        return
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    for cases in _cases(*_rows(n_short)):
        ref = None
        for name, rows, k in cases:
            ids, ro, twl = _batch(rows)
            _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * len(rows), twl=twl)
            assert int(passes[k]) == T, name
            ref = (name, p[k]) if ref is None else ref
            assert torch.allclose(p[k], ref[1], atol=1e-5, rtol=0), (
                f"taps={taps} {n_short}-token short prompt: {name} {p[k].tolist()} vs {ref[0]} {ref[1].tolist()}")


@pytest.mark.parametrize("taps", [True, False], ids=["taps-on", "taps-off"])
@pytest.mark.parametrize("n_short", [6, 8])
def test_p_m01__short_prompt_answer_independent_of_batch_partner_fixed_passes(cortex_dense, monkeypatch, taps,
                                                                              n_short):
    """forward with every row taking every pass (--varloop-exit-tau off, no pass-1 guard)."""
    md, model = cortex_dense
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    g = _graph(md, model, monkeypatch, taps, exit_tau="off")
    if g is None:
        return
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    for cases in _cases(*_rows(n_short)):
        ref = None
        for name, rows, k in cases:
            ids, ro, twl = _batch(rows)
            h = g.forward(ids, ro=ro, twl=twl)[:, 0]
            rw, ci, pm = readout.rows([LIDS] * len(rows))
            p = CodeReadout.probs_of(readout.logits(h, rw), ci, pm)[k]
            ref = (name, p) if ref is None else ref
            assert torch.allclose(p, ref[1], atol=1e-5, rtol=0), (
                f"taps={taps} {n_short}-token short prompt: {name} {p.tolist()} vs {ref[0]} {ref[1].tolist()}")
