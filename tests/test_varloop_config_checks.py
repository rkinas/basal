"""VarLoop settings a forward would not apply, or would apply in one forward and not the other, are refused when the
forward is built; the settings read at start-up stay in force in every forward."""
from __future__ import annotations

import copy

import pytest
import torch

from basal import varloop_graph as vg
from basal.readout import CodeReadout
from basal.varloop import VarLoopForward
from tests import test_varloop as tv
from tests import test_varloop_workset_batch as wb


def test_workset_coda_refused(tmp_path, monkeypatch):
    """VARLOOP_WORKSET_CODA=1 ran the fixed-pass forward's Coda over the working set only (its answer differed from the
    early-exit forward's, which ran it over every token): refused."""
    monkeypatch.setenv("VARLOOP_WORKSET_CODA", "1")
    with pytest.raises(ValueError, match="VARLOOP_WORKSET_CODA=1 is not supported"):
        vg.parse_varloop_runtime_config(default_v6=True)
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    wb._write_tiny_v6_controller(md, D=64)
    with pytest.raises(ValueError, match="unset VARLOOP_WORKSET_CODA"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    monkeypatch.setenv("VARLOOP_WORKSET_CODA", "0")
    assert vg.parse_varloop_runtime_config(default_v6=True).workset_coda is False


def test_cd_ref_prev_refused_where_not_applied(tmp_path, monkeypatch):
    """VARLOOP_CD_REF=prev contrasts with the previous pass in the Gemma 4 looped graph forward; the eager looped forward
    and the Llama looped graph forward contrasted with pass 1 whatever it said: refused there."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    monkeypatch.setenv("VARLOOP_CD_REF", "prev")
    with pytest.raises(ValueError, match="VARLOOP_CD_REF=prev"):
        VarLoopForward(model, md, num_passes=3, contrast_omega=0.5)
    with pytest.raises(ValueError, match="VARLOOP_CD_REF=prev"):
        vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, contrast_omega=0.5)
    # (the Gemma 4 looped graph forward applies it: its answer at three passes differs from the pass-1 contrast's)
    mdg, mg, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    ids, ro = torch.tensor([[5, 12, 23, 7, 9, 14, 3]]), torch.tensor([[6]])
    h_prev = vg.VarLoopGemma4Graph(copy.deepcopy(mg), mdg, num_passes=3, merge=True, contrast_omega=0.5).forward(ids, ro=ro)
    monkeypatch.setenv("VARLOOP_CD_REF", "first")
    h_first = vg.VarLoopGemma4Graph(copy.deepcopy(mg), mdg, num_passes=3, merge=True, contrast_omega=0.5).forward(ids, ro=ro)
    assert not torch.allclose(h_prev, h_first)
    VarLoopForward(model, md, num_passes=3, contrast_omega=0.5)
    vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, contrast_omega=0.5)


def test_eager_looped_forward_refuses_prefix_bidir(tmp_path):
    """The eager looped forward read a prefix-bidirectional model's state prefix one way (it kept basal.json
    "prefix_bidir" and never used it): refused."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    with pytest.raises(ValueError, match="prefix_bidir"):
        VarLoopForward(model, md, num_passes=2, prefix={"max_prefix": 64})
    VarLoopForward(model, md, num_passes=2, prefix=None)


def test_llama_graph_exit_contrast_uses_the_start_up_settings(tmp_path, monkeypatch):
    """The Llama looped graph's early-exit forward contrasted with the VARLOOP_CD_* values of each call's environment
    (its fixed-pass forward with those of start-up); both now use those read at start-up."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    monkeypatch.setenv("VARLOOP_CD_RMS_MATCH", "1")
    monkeypatch.setenv("VARLOOP_CD_OUTLIER_THRESH", "2.0")
    g = vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, contrast_omega=0.5)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19, 0, 0]]
    ids, ro = torch.tensor(seqs), torch.tensor([[6], [4]])
    readout = CodeReadout(model.get_output_embeddings())
    lids = [[10, 20, 30, 40]] * 2
    h_fixed = g.forward(ids, ro=ro, compiled=False)[:, 0]
    h_exit, _, passes = g.forward_with_exit(ids, ro, readout, lids, tau=1.01, compiled=False)
    assert passes.tolist() == [3, 3]
    assert torch.allclose(h_exit, h_fixed, atol=1e-5, rtol=0)
    monkeypatch.delenv("VARLOOP_CD_RMS_MATCH")
    monkeypatch.delenv("VARLOOP_CD_OUTLIER_THRESH")
    h_after, _, _ = g.forward_with_exit(ids, ro, readout, lids, tau=1.01, compiled=False)
    assert torch.equal(h_after, h_exit)
