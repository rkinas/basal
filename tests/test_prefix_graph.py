"""Prefix-bidirectional and dual models in the CUDA graph engine (GraphBackend over gemma4_graph.Gemma4Graph), on CPU:
graphs replayed eagerly from their static buffers. A request's state prefix (the server's cut) is read both ways in the
global layers in pass 1 (or in the plain row of a single prompt), every question causally over its keys in pass 2; the
flex kernel's two-way block mask equals the math kernel's mask. Every readout equals transformers on the whole prompt
with the block mask (the first P tokens both ways in the global layers, causal elsewhere)."""
import pytest
import torch
import torch.nn.functional as F

from basal.engine import GraphBackend, graph_prefix_refused
from basal.gemma4_graph import Gemma4Graph
from test_gemma4_graph import tiny

S_, G_ = "sliding_attention", "full_attention"


class Replay:
    """A captured CUDA graph's stand-in: replay() recomputes the output from the static inputs, in place."""

    def __init__(self, fn, static):
        self.fn, self.static = fn, static
        self.out = fn(*static)

    def replay(self):
        self.out.copy_(self.fn(*self.static))


class GStub(GraphBackend):
    """GraphBackend over a tiny Gemma 4 without loading: plain graphs up to 64 tokens and pass-2 graphs over roots up to
    32 tokens, replayed eagerly; longer units run the uncompiled forwards."""
    LENS, PLAIN_LENS, BATCHES, TOKEN_BUDGET, SUFFIX = [16, 32], [16, 32, 64], [1, 2, 4], 128, 4
    TREE_ROWS, SUFFIX_LENS = [1, 2, 4], [8, 16]

    def __init__(self, model, pb=None, two_way=None, kernels="math"):
        self.model, self.dev, self._wrows, self.graphs = model, torch.device("cpu"), {}, {}
        self.gemma = Gemma4Graph(model, kernels=kernels)
        self.softcap = self.gemma.softcap
        self.fwd, self.fwd_sfx = self.gemma.forward, self.gemma.forward_suffix
        self.flex = all(k != "math" for k in self.gemma.kernels.values())
        self.tok = type("Tok", (), {"pad_token_id": 0})()
        self.shared, self.compact, self.prefix, self.state_cache = True, False, False, None
        self.pb, self.two_way = pb, two_way
        self._alloc_kv()
        for b in self.TREE_ROWS:  # the pass-2 graphs warm() would capture
            for L in self.LENS:
                for S in self.SUFFIX_LENS:
                    self._graph_sfx(b, S, L)

    def encode(self, prompts):
        return prompts

    def _capture(self, key, fn, *static):
        r = Replay(fn, static)
        self.graphs[key] = (r, *static, r.out)
        return self.graphs[key]


def ref_probs(m, t, P, ids, two_way=False):
    """transformers on the whole prompt: the global layers read its first P tokens both ways (all of it: two_way), the
    rest causally; the sliding layers causal within the window. -> softmax over the codes of the softcapped logits."""
    n = len(t)
    i = torch.arange(n)
    d = i[:, None] - i[None, :]
    causal = d >= 0
    full = torch.ones(n, n, dtype=torch.bool) if two_way else causal | ((i[:, None] < P) & (i[None, :] < P))
    masks = {G_: full[None, None], S_: (causal & (d < m.config.sliding_window))[None, None]}
    with torch.no_grad():
        lp = torch.log_softmax(m(input_ids=torch.tensor([t]), attention_mask=masks).logits[0, -1].float(), -1)
    return torch.softmax(lp[ids], -1)


def rnd_tokens(g, n):
    return torch.randint(1, 60, (n,), generator=g).tolist()


def requests(seed=3):
    """(prompts, code ids, cut, how its prefix is read) of a few requests."""
    g = torch.Generator().manual_seed(seed)
    out = []
    pre = rnd_tokens(g, 12)  # longer than the window (5): the sliding layers drop its start
    qs = [rnd_tokens(g, n) for n in (1, 2, 1)]  # short: the last token's window reaches into the prefix
    toks = [pre + q + [40 + o, 41 - o] for q in qs for o in range(2)]  # 3 questions x 2 option orders
    out.append((toks, [[40, 41]] * 6, 12, 12))
    one = rnd_tokens(g, 10)
    out.append(([one + [7, 30, 31]], [[30, 31]], 10, 10))       # a single prompt: one plain row
    long_pre = rnd_tokens(g, 40)
    out.append(([long_pre + [9, 30, 31], long_pre + [8, 30]], [[30, 31], [30, 31]], 40, 0))  # cut past max_prefix
    free = rnd_tokens(g, 9)
    out.append(([free + [5, 30, 31], free + [6, 31, 30]], [[30, 31], [30, 31]], None, 0))  # no cut: one way
    big = rnd_tokens(g, 20)
    out.append(([big + rnd_tokens(g, 50) + [30, 31]], [[30, 31]], 20, 20))  # past the plain graphs: packed at the cut
    return out


def check(be, m, reqs, atol=1e-6):
    groups = [(toks, lids) + ((cut,) if cut else ()) for toks, lids, cut, _ in reqs]
    got = be.run_shared(groups)
    for (toks, lids, _, P), res in zip(reqs, got):
        for t, ids, p in zip(toks, lids, res):
            want = ref_probs(m, t, P, ids)
            assert torch.allclose(torch.tensor(p, dtype=want.dtype), want, atol=atol), (len(t), P)


@pytest.mark.parametrize("kind", ["e4b", "31b"])
def test_graph_prefix_equals_the_block_mask(kind):
    m = tiny(kind, torch.float32)
    be = GStub(m, pb={"max_prefix": 32})
    check(be, m, requests())
    assert any(k[0] == "p" for k in be.graphs)  # plain graphs replayed (pass 1 and the single prompt)


@pytest.mark.parametrize("kind", ["e4b", "31b"])
def test_uncompiled_paths_prefix(kind):
    """Every unit longer than the largest graph (the uncompiled forwards: plain rows, long roots, pass 2)."""
    from test_gemma4_graph import Stub
    m = tiny(kind, torch.float32)
    be = Stub(m)
    be.pb = {"max_prefix": 32}
    check(be, m, requests(4))


def test_prefix_read_both_ways_differs_from_one_way():
    m = tiny("e4b", torch.float32)
    toks, lids, cut, _ = requests()[0]
    both = GStub(m, pb={"max_prefix": 32}).run_shared([(toks, lids, cut)])[0]
    one = GStub(m).run_shared([(toks, lids)])[0]
    assert max(abs(a - b) for x, y in zip(both, one) for a, b in zip(x, y)) > 1e-3


def test_dual_model_reads_requests_with_a_cut_prefix_the_others_two_way():
    """A dual model (two_way and prefix_bidir): a request with a cut is read with its prefix both ways, one without a
    cut two-way (each prompt whole), in one call."""
    m = tiny("e4b", torch.float32)
    be = GStub(m, pb={"max_prefix": 32}, two_way={"max_prompt": 64, "max_record": 256})
    reqs = requests(5)
    multi, single = reqs[0], reqs[1]
    got = be.run_shared([(multi[0], multi[1], multi[2]), (single[0], single[1])])
    for t, ids, p in zip(multi[0], multi[1], got[0]):
        assert torch.allclose(torch.tensor(p), ref_probs(m, t, multi[2], ids), atol=1e-6)
    for t, ids, p in zip(single[0], single[1], got[1]):
        assert torch.allclose(torch.tensor(p), ref_probs(m, t, 0, ids, two_way=True), atol=1e-6)


def test_state_cache_keeps_the_prefix_read_both_ways():
    """With the state cache the root is the prefix read both ways; a second request over the same prefix reads it from
    the cache (pass 2 only) with the same answers; a cached prefix is never continued by a longer one."""
    from basal.engine import StateCache
    m = tiny("e4b", torch.float32)
    be = GStub(m, pb={"max_prefix": 32})
    be.state_cache = StateCache(1 << 24)
    be.state_cache.BLOCK = 4  # (blocks of 4 tokens: a longer state would find this one as its start)
    toks, lids, cut, P = requests()[0]
    first = be.run_shared([(toks, lids, cut)])[0]
    assert be.state_cache.stats()["entries"] == 1
    again = be.run_shared([(toks[2:], lids[2:], cut)])[0]
    for a, b in zip(first[2:], again):
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6
    assert be.state_cache.stats()["hits"] >= 1
    grown = [toks[0][:cut] + [3, 3, 3, 3] + t[cut:] for t in toks]  # the state grew: no continuation of a both-ways one
    res = be.run_shared([(grown, lids, cut + 4)])[0]
    for t, ids, p in zip(grown, lids, res):
        assert torch.allclose(torch.tensor(p), ref_probs(m, t, cut + 4, ids), atol=1e-6)
    assert be.state_cache.stats()["prefix_hits"] == 0  # (not even looked up: no prefix hit counted)


def test_a_state_past_max_prefix_does_not_continue_a_prefix_read_both_ways():
    """Given a cached prefix read both ways (cut within max_prefix), when a later state past max_prefix begins with it
    whole, then that state is read one way, afresh: the entry's keys depend on every token of it, so it is not
    continued, and the answers are transformers' one-way ones. (31b: e4b's last layers reuse keys / values, so its
    answers here do not depend on how the prefix was read.)"""
    from basal.engine import StateCache
    m = tiny("31b", torch.float32)
    be = GStub(m, pb={"max_prefix": 32})
    be.state_cache = StateCache(1 << 24)
    be.state_cache.BLOCK = 4  # (blocks of 4 tokens: the 12-token entry is found as the longer state's start)
    toks, lids, cut, _ = requests()[0]
    be.run_shared([(toks, lids, cut)])
    longer = toks[0][:cut] + rnd_tokens(torch.Generator().manual_seed(7), 28)  # 40 tokens: past max_prefix
    check(be, m, [([longer + t[cut:] for t in toks], lids, len(longer), 0)])


def dense(bm, L, rows):
    """The boolean mask a block mask gives: full blocks visible, partial blocks through mask_mod, others hidden."""
    B = bm.BLOCK_SIZE[0]
    out = torch.zeros(rows, L, L, dtype=torch.bool)
    q, k = torch.arange(L)[:, None], torch.arange(L)[None]
    for b in range(rows):
        bb = min(b, bm.kv_num_blocks.shape[0] - 1)
        allowed = bm.mask_mod(torch.tensor(b), 0, q, k)
        for i in range(-(-L // B)):
            r = slice(i * B, (i + 1) * B)
            for c in range(int(bm.full_kv_num_blocks[bb, 0, i])):
                j = int(bm.full_kv_indices[bb, 0, i, c])
                out[b, r, j * B: (j + 1) * B] = True
            for c in range(int(bm.kv_num_blocks[bb, 0, i])):
                j = int(bm.kv_indices[bb, 0, i, c])
                out[b, r, j * B: (j + 1) * B] = allowed[r, j * B: (j + 1) * B]
    return out


@pytest.mark.parametrize("L", [5, 128, 300, 513])
def test_twoway_block_is_the_two_way_mask(L):
    g = Gemma4Graph(tiny("e4b"))
    twl = torch.tensor([-1, 0, 5, 127, 128, L - 1, min(200, L - 1)])
    bm = g._twoway_block(L, twl)
    q, k = torch.arange(L)[:, None], torch.arange(L)[None]
    want = (k <= q)[None] | (k[None] <= twl[:, None, None])
    assert torch.equal(dense(bm, L, len(twl)), want)
    B = g.BLOCK  # full blocks are entirely visible (no mask evaluated there)
    for b in range(len(twl)):
        for i in range(-(-L // B)):
            for c in range(int(bm.full_kv_num_blocks[b, 0, i])):
                j = int(bm.full_kv_indices[b, 0, i, c])
                assert want[b, i * B: (i + 1) * B, j * B: (j + 1) * B].all()


@pytest.mark.parametrize("kind", ["e4b", "31b"])
def test_flex_two_way_rows_equal_math(kind, monkeypatch):
    """Gemma4Graph's plain rows with twl: the flex kernel's two-way block mask (attended through the dense mask it
    gives, as on CPU compiled flex does not run) equals the math kernel's mask, every row and the readout rows."""
    m = tiny(kind, torch.float32)
    L = 13
    ids = torch.randint(1, 60, (3, L), generator=torch.Generator().manual_seed(2))
    twl = torch.tensor([-1, 4, L - 1])
    ro = torch.tensor([[12], [12], [7]])

    def flex(q, k, v, bm):
        Lq, Lk = q.shape[2], k.shape[2]
        msk = dense(bm, max(Lq, Lk), q.shape[0])[:, None, :Lq, :Lk]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=msk, scale=1.0, enable_gqa=True)
        return o.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

    def flex_ro(bm, R, Lk, rows):  # readout rows' dense block masks: evaluate mask_mod on every pair
        qi, k = torch.arange(R)[:, None], torch.arange(Lk)[None]
        return torch.stack([bm.mask_mod(torch.tensor(b), 0, qi, k) for b in range(rows)])

    def attend(q, k, v, mm):
        if isinstance(mm, torch.Tensor) or isinstance(mm, tuple):
            return orig(q, k, v, mm)
        if q.shape[2] != k.shape[2]:  # the readout rows (a dense block mask)
            msk = flex_ro(mm, q.shape[2], k.shape[2], q.shape[0])[:, None]
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=msk, scale=1.0, enable_gqa=True)
            return o.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)
        return flex(q, k, v, mm)
    orig = Gemma4Graph._attend
    ref = Gemma4Graph(m).forward(ids, ro=ro, compiled=False, twl=twl)
    full_ref = Gemma4Graph(m).forward(ids, compiled=False, twl=twl)
    monkeypatch.setattr(Gemma4Graph, "_attend", staticmethod(attend))
    g = Gemma4Graph(m, kernels={S_: "math", G_: "flex"})
    assert torch.allclose(g.forward(ids, ro=ro, compiled=False, twl=twl), ref, atol=1e-5)
    assert torch.allclose(g.forward(ids, compiled=False, twl=twl), full_ref, atol=1e-5)


def test_graph_prefix_refusals(tmp_path):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert "Gemma 4" in graph_prefix_refused(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4_text"}))
    assert graph_prefix_refused(tmp_path) is None
    why = graph_prefix_refused(tmp_path, prefix=True, batches="compact", global_attn="triton")
    assert "--prefix-cache on, --batches compact" in why and "--global-attn triton" in why


@pytest.mark.parametrize("kind", ["e4b", "31b"])
def test_dual_model_reads_a_prefix_past_max_prefix_one_way(kind):
    """A dual model's request of several questions whose state prefix is longer than max_prefix is read one way (as the
    trainer reads such a prefix + header row), neither both ways nor two-way; eager and the graph engine alike."""
    from basal.gemma4 import Gemma4Forward
    m = tiny(kind, torch.float32)
    caps = dict(pb={"max_prefix": 32}, two_way={"max_prompt": 64, "max_record": 256})
    toks, lids, cut, P = requests()[2]  # cut 40 > 32
    assert cut > 32 and P == 0
    got = GStub(m, **caps).run_shared([(toks, lids, cut)])[0]
    hs = Gemma4Forward(m, two_way=caps["two_way"], prefix=caps["pb"]).hidden([toks], cuts=[cut])[0]
    for t, ids, p, h in zip(toks, lids, got, hs):
        want = ref_probs(m, t, 0, ids)
        assert torch.allclose(torch.tensor(p), want, atol=1e-6)
        z = m.lm_head(h)
        z = torch.tanh(z / m.config.final_logit_softcapping) * m.config.final_logit_softcapping
        assert torch.allclose(torch.softmax(z[ids].float(), -1), want, atol=1e-5)
