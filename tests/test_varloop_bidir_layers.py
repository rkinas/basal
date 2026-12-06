"""A two-way looped model whose basal.json lists the layers that read both ways ("bidir_layers") reads each listed
layer both ways, and every other layer one way, alike in the eager forward (--mode eager) and the graph forwards.

The eager forward built its two-way mask once, through one representative layer (layer 0 on Llama, the first
full-attention layer on Gemma 4), and gated it on that layer's flag: with that layer left out of the list, every
listed layer read one way. A sliding-window layer in the list was read three ways (two-way over the whole prompt by
the dense masks and the eager forward, one way within its window by the mask-free kernels and the working set): it is
refused."""
from __future__ import annotations

import pytest
import torch

from basal.varloop import VarLoopForward
from basal.varloop_graph import VarLoopGemma4Graph, VarLoopLlamaGraph
from tests import test_varloop as tv

SEQS = [[5, 12, 23, 7, 9, 14, 3, 30, 31], [5, 12, 41, 8, 19, 22, 40]]


def _rows():
    S = max(map(len, SEQS))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in SEQS])
    last = torch.tensor([len(s) - 1 for s in SEQS])
    return ids, last[:, None], last


# Llama: 4 layers, layer 0 the representative; Gemma 4: 8 layers, full attention at 1, 3, 5 and 7, layer 1 the
# representative.
@pytest.mark.parametrize("T", [1, 2, 3])
@pytest.mark.parametrize("bidir", [None, [0, 1, 2, 3], [1, 2, 3], [2], [0], []])
def test_llama_eager_reads_the_listed_layers_both_ways_as_the_graph(tmp_path, bidir, T):
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    ids, ro, twl = _rows()
    vf = VarLoopForward(model, md, num_passes=T, bidir_layers=bidir)
    eager, _ = vf.forward_batch(SEQS, two_way=True)
    causal, _ = vf.forward_batch(SEQS, two_way=False)
    g = VarLoopLlamaGraph(model, md, num_passes=T, compile=False, merge=True, bidir_layers=bidir)
    graph = g.forward(ids, ro=ro, twl=twl, compiled=False)[:, 0]
    assert torch.allclose(eager, graph, atol=1e-5, rtol=1e-5), f"{bidir}: {(eager - graph).abs().max()}"
    # (the first rows' last tokens read later tokens of nothing; the earlier tokens do, so two-way differs from causal
    # exactly when some layer reads both ways)
    assert torch.equal(eager, causal) == (bidir == []), f"{bidir}: {(eager - causal).abs().max()}"


@pytest.mark.parametrize("T", [1, 2, 3])
@pytest.mark.parametrize("bidir", [None, [1, 3, 5, 7], [3, 5, 7], [5], [1], []])
def test_gemma4_eager_reads_the_listed_layers_both_ways_as_the_graph(tmp_path, bidir, T):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    ids, ro, twl = _rows()
    vf = VarLoopForward(model, md, num_passes=T, bidir_layers=bidir)
    eager, _ = vf.forward_batch(SEQS, two_way=True)
    causal, _ = vf.forward_batch(SEQS, two_way=False)
    g = VarLoopGemma4Graph(model, md, num_passes=T, merge=True, bidir_layers=bidir)
    graph = g.forward(ids, ro=ro, twl=twl)[:, 0]
    assert torch.allclose(eager, graph, atol=1e-5, rtol=1e-5), f"{bidir}: {(eager - graph).abs().max()}"
    assert torch.equal(eager, causal) == (bidir == []), f"{bidir}: {(eager - causal).abs().max()}"


def test_a_sliding_layer_listed_as_two_way_is_refused(tmp_path):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    for make in (lambda: VarLoopForward(model, md, num_passes=2, bidir_layers=[1, 2, 3]),
                 lambda: VarLoopGemma4Graph(model, md, num_passes=2, merge=True, bidir_layers=[1, 2, 3])):
        with pytest.raises(ValueError, match=r"\"bidir_layers\" lists layer 2, a sliding-window layer"):
            make()
