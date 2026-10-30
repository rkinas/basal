"""Prefix-bidirectional reading (basal.json "prefix_bidir"): the request's state prefix (the server's state cut)
is read once with the global layers both ways, the questions causally over its keys; one way without a cut or past
max_prefix. The eager forward equals transformers with the block mask, reading each prompt whole."""
import json
from types import SimpleNamespace

import pytest
import torch

from basal.gemma4 import Gemma4Forward
from basal.prompt import PREFIX_BIDIR, model_prefix_bidir
from basal.server import Server
from test_gemma4 import tiny


def test_model_prefix_bidir(tmp_path):
    assert model_prefix_bidir(tmp_path) is None  # no basal.json
    for v, want in ((None, None), (False, None), (True, PREFIX_BIDIR), ({"max_prefix": 100}, {"max_prefix": 100})):
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "prefix_bidir": v}), encoding="utf-8")
        assert model_prefix_bidir(tmp_path) == want


def reference(m, t, P):
    """transformers on one whole prompt: the global layers' block mask (the first P tokens both ways, the rest causal),
    the sliding layers causal within the window."""
    S = len(t)
    i = torch.arange(S)
    d = i[:, None] - i[None, :]
    causal = d >= 0
    block = causal | ((i[:, None] < P) & (i[None, :] < P))
    masks = {"full_attention": block[None, None], "sliding_attention": (causal & (d < m.config.sliding_window))[None, None]}
    with torch.no_grad():
        return m.model(input_ids=torch.tensor([t]), attention_mask=masks).last_hidden_state[0, -1]


def request(seed=3, n=(5, 9, 2), P=20):
    g = torch.Generator().manual_seed(seed)
    pre = torch.randint(1, 56, (P,), generator=g).tolist()
    return P, [pre + torch.randint(1, 56, (k,), generator=g).tolist() for k in n]


@pytest.mark.parametrize("name", ["e4b", "31b"])
def test_prefix_equals_the_block_mask(name):
    m = tiny(name)
    fw = Gemma4Forward(m, prefix={"max_prefix": 32})
    P, toks = request()
    P2, other = request(seed=4, n=(3,), P=12)
    out = fw.hidden([toks, other, [toks[1]]], cuts=[P, P2, P])  # requests batched, one of them a single question
    for grp, cut, hs in zip([toks, other, [toks[1]]], [P, P2, P], out):
        for t, h in zip(grp, hs):
            ref = reference(m, t, cut)
            assert (h - ref).abs().max() <= 1e-4 * ref.abs().max(), (name, len(t))


def test_without_a_cut_or_past_max_prefix_one_way():
    m = tiny("e4b")
    P, toks = request()
    plain = Gemma4Forward(m).hidden([toks])[0]
    for fw, cuts in ((Gemma4Forward(m, prefix={"max_prefix": 32}), [None]),
                     (Gemma4Forward(m, prefix={"max_prefix": 10}), [P])):
        for h, ref in zip(fw.hidden([toks], cuts=cuts)[0], plain):
            assert (h - ref).abs().max() <= 1e-4 * ref.abs().max()
    bi = Gemma4Forward(m, prefix={"max_prefix": 32}).hidden([toks], cuts=[P])[0]
    assert (bi[0] - plain[0]).abs().max() > 1e-4  # with its cut the prefix is read both ways


def test_server_cuts_every_request_of_a_prefix_model():
    ns = SimpleNamespace(prefix_bidir=dict(PREFIX_BIDIR), state_cut=lambda q: 17, backend=SimpleNamespace())
    assert Server.cut_of(ns, {"state": "s"}, []) == 17  # no state cache needed
    ns = SimpleNamespace(prefix_bidir=None, state_cut=lambda q: 17, backend=SimpleNamespace())
    assert Server.cut_of(ns, {"state": "s"}, []) is None  # other models: only with the state cache, as before


def test_header_lists_questions_once_and_at_most_header_k():
    """A request's header: each question's text once (a multi question's label branches are not listed one by one), the
    first HEADER_K in request order, the same list for every question (one shared prefix)."""
    qs = [dict(question=f"q{i}", branches=[(f"q{i} label {j}?", ["Yes", "No"]) for j in range(50)]) for i in range(6)]
    qs.append(dict(question="q1", branches=[("q1", ["a", "b"])]))  # a repeated text is listed once
    ns = SimpleNamespace(layout="header", HEADER_K=Server.HEADER_K)
    Server.set_header(ns, qs)
    assert Server.HEADER_K == 4 and all(q["header"] == ["q0", "q1", "q2", "q3"] for q in qs)
    ns.layout = "canonical"
    fresh = [dict(question="a", branches=[("a", ["x", "y"])])]
    Server.set_header(ns, fresh)
    assert "header" not in fresh[0]
