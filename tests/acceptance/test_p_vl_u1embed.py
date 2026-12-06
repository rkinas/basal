"""Acceptance: VARLOOP_U1_A16_EMBED=1 with a tied output head keeps one copy of the tied weights, read the same way in
and out.

The option packs the input embedding into W4A16. With a head tied to the embedding (one tensor), packing only the input
side left the dense head behind: in a tiny fp32 Gemma 4 (vocabulary 128, width 64) the original 32,768 dense bytes
stayed next to the 4,608 packed ones, and the code readout read the dense rows while the input read the packed ones, so
input and output used different weights. A tied head must either read its rows from the same packed storage, with the
dense tensor released, or the option must be refused at start-up by name. An untied head is the model's own separate
weight and is left as it is (control).

The code-logit reference is the same model served without the option, its embedding (and, when tied, its head) set to
the dequantized packed rows."""
from __future__ import annotations

import copy
import gc

import pytest
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextScaledWordEmbedding

from basal import u1_a16_triton as u1a
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from tests import test_varloop as tv

V, D = 128, 64
LIDS = [[4, 14, 24, 77], [9, 101]]


def _model(tmp_path, tied):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=D, awaken=True, seed=47)
    lm = model.model.language_model
    emb = Gemma4TextScaledWordEmbedding(V, D, 0, embed_scale=D ** 0.5)
    emb.weight.data.copy_(lm.embed_tokens.weight.data)
    lm.embed_tokens = emb
    if tied:
        model.lm_head.weight = emb.weight
    else:
        model.lm_head.weight.data.copy_(torch.randn(V, D, generator=torch.Generator().manual_seed(3)) * 0.05)
    return md, model


def _dense_head_bytes(model):
    """Bytes of dense [vocab, width] floating tensors the output head still holds (each storage once)."""
    head = model.get_output_embeddings()
    seen, total = set(), 0
    for t in [*head.parameters(), *head.buffers()]:
        if t.is_floating_point() and tuple(t.shape) == (V, D) and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total


def _packed_graph(md, model, monkeypatch, tmp_path):
    """The graph with the packed embedding, or None when the option is refused for this model by name."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    try:
        return vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    except ValueError as e:
        if "VARLOOP_U1_A16_EMBED" in str(e):
            return None
        raise


def _probs(g, head, ids, ro):
    h = g.forward(ids, ro=ro)[:, 0]
    return CodeReadout(head, softcap=g.softcap).probs(h, LIDS)


def test_p_m14__tied_head_does_not_keep_the_dense_copy(tmp_path, monkeypatch):
    md, model = _model(tmp_path, tied=True)
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight
    assert _dense_head_bytes(model) == V * D * 4  # 32,768 bytes, one tensor in and out
    g = _packed_graph(md, model, monkeypatch, tmp_path)
    if g is None:
        return  # refused at start-up: no second copy can exist
    gc.collect()
    assert isinstance(g.lm.embed_tokens, u1a.PackedU1A16Embedding)
    left = _dense_head_bytes(model)
    assert left == 0, f"the tied head still holds {left} dense bytes next to the packed embedding"


def test_p_m14__tied_head_reads_the_packed_rows(tmp_path, monkeypatch):
    md, model = _model(tmp_path, tied=True)
    ref_model = copy.deepcopy(model)
    g = _packed_graph(md, model, monkeypatch, tmp_path)
    if g is None:
        return
    p = g.lm.embed_tokens
    w_deq = u1a.dequant_u1_had16_a16_rows(p.qweight, p.scales, p.r_mat, out_dtype=torch.float32)
    ref_model.model.language_model.embed_tokens.weight.data.copy_(w_deq)  # tied: the head is the same tensor
    assert ref_model.lm_head.weight is ref_model.model.language_model.embed_tokens.weight
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "0")
    g_ref = vg.VarLoopGemma4Graph(ref_model, md, num_passes=2, merge=True)
    ids = torch.tensor([[5, 12, 23, 7, 9], [8, 3, 99, 41, 2]])
    ro = torch.tensor([[4], [4]])
    got = _probs(g, model.get_output_embeddings(), ids, ro)
    want = _probs(g_ref, ref_model.get_output_embeddings(), ids, ro)
    for a, b in zip(got, want):
        assert torch.allclose(torch.as_tensor(a), torch.as_tensor(b), atol=1e-4, rtol=0), (
            f"code probabilities {a} vs the dequantized reference {b}")


def test_p_m14__untied_head_is_left_as_it_is(tmp_path, monkeypatch):
    md, model = _model(tmp_path, tied=False)
    head_before = model.lm_head.weight.detach().clone()
    ref_model = copy.deepcopy(model)
    g = _packed_graph(md, model, monkeypatch, tmp_path)
    assert g is not None, "an untied head gives no reason to refuse the packed embedding"
    assert isinstance(g.lm.embed_tokens, u1a.PackedU1A16Embedding)
    assert torch.equal(model.get_output_embeddings().weight, head_before)
    p = g.lm.embed_tokens
    w_deq = u1a.dequant_u1_had16_a16_rows(p.qweight, p.scales, p.r_mat, out_dtype=torch.float32)
    ref_model.model.language_model.embed_tokens.weight.data.copy_(w_deq)
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "0")
    g_ref = vg.VarLoopGemma4Graph(ref_model, md, num_passes=2, merge=True)
    ids = torch.tensor([[5, 12, 23, 7, 9], [8, 3, 99, 41, 2]])
    ro = torch.tensor([[4], [4]])
    got = _probs(g, model.get_output_embeddings(), ids, ro)
    want = _probs(g_ref, ref_model.get_output_embeddings(), ids, ro)
    for a, b in zip(got, want):
        assert torch.allclose(torch.as_tensor(a), torch.as_tensor(b), atol=1e-4, rtol=0), f"{a} vs {b}"


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_p_m14__fixture_is_what_the_finding_describes(tmp_path, tied):
    """Guards the fixture: fp32, vocabulary 128 x width 64 (32,768 dense bytes), and the packed embedding of that size
    takes 4,608 bytes."""
    _, model = _model(tmp_path, tied=tied)
    w = model.model.language_model.embed_tokens.weight
    assert w.dtype == torch.float32 and tuple(w.shape) == (V, D)
    q, s = u1a.pack_u1_had16_a16(w.detach(), u1a.get_had16_3_matrix("cpu", torch.float32))
    assert q.numel() * q.element_size() + s.numel() * s.element_size() == 4608
