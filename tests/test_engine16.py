"""Fast path routing on CPU (graphs replaced by eager replays of the same static buffers): single prompts in plain
graphs or a plain long forward, branched units in masked graphs or the two passes over the root's KV cache, all units
of all groups batched together and read out at once. Every readout equals a separate forward of its own prompt."""
import contextlib
import random

import pytest
import torch

from basal.engine import GraphBackend, causal_sdpa
from tests.test_engine import eager_shared, separate, tiny


class Replay:
    """Stand-in for a captured CUDA graph: replay() recomputes the output from the static inputs, in place. Its output
    is the tensor the function returned at capture, as on the GPU: for Llama graphs a view of the buffer every graph
    of its family writes (_shared_out)."""

    def __init__(self, fn, static):
        self.fn, self.static = fn, static
        self.out = fn(*static)

    def replay(self):
        self.out.copy_(self.fn(*self.static))


class Stub(GraphBackend):
    LENS, PLAIN_LENS, BATCHES, TOKEN_BUDGET, SUFFIX = [16, 32], [16, 32, 48], [1, 2, 3, 4], 96, 4
    TREE_ROWS = [1, 2, 4]

    def __init__(self, model, shared=True):
        self.model, self.dev, self._wrows, self.graphs, self.shared = causal_sdpa(model), torch.device("cpu"), {}, {}, shared
        self.tok = type("T", (), {"pad_token_id": 0})()
        self.fwd, self.fwd_sfx = self._forward, self._forward_suffix
        self._alloc_kv()
        self.replays = []

    def _capture(self, key, fn, *static):
        r = Replay(fn, static)
        self.graphs[key] = (r, *static, r.out)
        return self.graphs[key]

    def _plain_hidden(self, packs, idx):
        self.replays.append(("plain", len(idx), max(len(packs[k][0]) for k in idx)))
        return super()._plain_hidden(packs, idx)

    def _tree_hidden(self, packs, idx, *cache):
        self.replays.append(("tree", len(idx), max(packs[k][2].index(1) for k in idx)))
        return super()._tree_hidden(packs, idx, *cache)


def prompt(rnd, state, n):
    return state + [rnd.randrange(3, 50) for _ in range(n)]


def groups(rnd):
    s_short, s_long = [1] + [rnd.randrange(3, 50) for _ in range(9)], [1] + [rnd.randrange(3, 50) for _ in range(40)]
    g = []
    g.append(([prompt(rnd, s_short, 3)], [[7, 8]]))                                    # plain, short
    g.append(([prompt(rnd, s_long, 2)], [[7, 8, 9]]))                                   # plain, 43 tokens (graph 48)
    g.append(([prompt(rnd, s_long + s_short, 4)], [[7, 8]]))                            # plain, longer than 48: eager
    q = prompt(rnd, s_short, 2)
    g.append(([q + [10, 11], q + [11, 10]], [[10, 11], [10, 11]]))                       # two orders, masked graph
    q1, q2 = prompt(rnd, s_long, 2), prompt(rnd, s_long, 3)
    g.append(([q1 + [10, 11], q1 + [11, 10], q2 + [12, 13, 14], q2 + [14, 13, 12]],      # SOAM row > 32: two passes
              [[10, 11], [10, 11], [12, 13, 14], [12, 13, 14]]))
    g.append(([prompt(rnd, s_short, 1)] * 2, [[7, 8], [7, 8]]))                          # duplicates: one block
    return g


def check(be, gs):
    m = be.model
    res = be.run_shared(gs)
    assert len(res) == len(gs)
    for (toks, lids, *_), got in zip(gs, res):
        assert len(got) == len(toks)
        for r, e, ids in zip(got, separate(m, toks, lids), lids):
            assert len(r) == len(ids) and torch.allclose(torch.tensor(r), e, atol=1e-5)
    return res


def test_routing_and_identity():
    rnd = random.Random(0)
    be = Stub(tiny())
    gs = groups(rnd)
    check(be, gs)
    kinds = [r[0] for r in be.replays]
    assert kinds.count("tree") >= 1 and "plain" in kinds
    assert any(r[0] == "plain" and r[2] > 48 for r in be.replays)  # the 55-token prompt: no graph
    assert all(key[2] <= 48 for key in be.graphs)
    assert any(r[0] == "tree" and r[2] > 16 for r in be.replays)    # the long SOAM root (41 tokens) in a graph


def test_long_root_beyond_the_graphs():
    """A branched unit whose root is longer than the largest graph: pass 1 without a graph, then pass 2."""
    rnd = random.Random(3)
    be = Stub(tiny())
    calls = []
    be.fwd = lambda *a: calls.append(a[0].shape) or be._forward(*a)  # the (compiled) forward of the graphs
    s = [1] + [rnd.randrange(3, 50) for _ in range(60)]
    toks = [s + [10, 11], s + [11, 10], s + [5, 6, 12, 13, 14]]
    check(be, [(toks, [[10, 11], [10, 11], [12, 13, 14]])])
    assert ("tree", 1, 61) in be.replays and all(key[2] <= 48 for key in be.graphs)
    assert all(shape[1] <= 48 for shape in calls)  # the long root runs uncompiled (no recompile on long requests)


def test_many_groups_batch_across_requests():
    rnd = random.Random(1)
    be = Stub(tiny())
    gs = [g for _ in range(5) for g in groups(rnd)]
    check(be, gs)
    plain_rows = [r[1] for r in be.replays if r[0] == "plain"]
    assert max(plain_rows) > 1  # single prompts of different groups share a forward


def test_without_sharing_every_prompt_is_plain():
    rnd = random.Random(2)
    be = Stub(tiny(), shared=False)
    check(be, groups(rnd))
    assert {r[0] for r in be.replays} == {"plain"}


def test_plain_forward_builds_no_mask(monkeypatch):
    """With the basal attention name transformers creates no mask for a plain forward (SDPA is_causal), and a 4D mask
    passes through unchanged."""
    import torch.nn.functional as F
    seen = []
    real = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, is_causal=False, **kw):
        seen.append((attn_mask is None, bool(is_causal)))
        return real(q, k, v, attn_mask=attn_mask, is_causal=is_causal, **kw)
    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    be = Stub(tiny())
    be._forward(torch.tensor([[1, 2, 3, 4]]))
    assert seen and all(s == (True, True) for s in seen)
    seen.clear()
    eager_shared(be, GraphBackend._pack([[1, 2, 3], [1, 2, 4]]), [[5, 6], [5, 6]])
    assert seen and all(s == (False, False) for s in seen)


def test_prompt_that_ends_at_the_root():
    """One prompt is the shared prefix of the others: its readout comes from pass 1."""
    rnd = random.Random(4)
    be = Stub(tiny())
    s = [1] + [rnd.randrange(3, 50) for _ in range(12)]
    toks = [s, s + [10, 11], s + [11, 10]]
    check(be, [(toks, [[7, 8], [10, 11], [10, 11]])])
    assert [r[0] for r in be.replays] == ["tree"]


def ref_varlen(q, k, v, cu_q, cu_k, max_q, max_k, scale, causal=False, used=None):
    """basal.engine._varlen (torch's varlen attention) written out: per packed sequence, grouped-query heads, causal
    aligned at the end, the first used[i] keys of sequence i -> (o [Tq, H, d], lse [Tq, H] fp32)."""
    cu_q, cu_k = cu_q.tolist(), cu_k.tolist()
    used = used.tolist() if used is not None else None
    r = q.shape[1] // k.shape[1]
    o, lse = torch.zeros_like(q), torch.zeros(q.shape[:2])
    for i in range(len(cu_q) - 1):
        a, b, c = cu_q[i], cu_q[i + 1], cu_k[i]
        e = c + used[i] if used is not None else cu_k[i + 1]
        assert b - a <= max_q and e - c <= max_k
        s = torch.einsum("qhd,khd->hqk", q[a:b].float(), k[c:e].float().repeat_interleave(r, 1)) * scale
        if causal:
            s = s.masked_fill(torch.ones(b - a, e - c, dtype=torch.bool).triu(e - c - (b - a) + 1), float("-inf"))
        lse[a:b] = s.logsumexp(-1).transpose(0, 1)
        o[a:b] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v[c:e].float().repeat_interleave(r, 1)).to(q.dtype)
    return o, lse


def test_cascade_pass2_equals_separate(monkeypatch):
    """The CUDA cascade pass 2 (_varlen_tree, _cascade_varlen: the root's keys with per-row key counts, each trie block
    over its ancestors, merged by log-sum-exp) on the CPU, torch's varlen attention written out (ref_varlen): every
    readout equals its prompt run alone. Several units per forward with different root and branch lengths (padding,
    stale buffer keys past each root), nested option orders, readouts inside the root; below CASCADE_TOKENS the dense
    pass 2 runs."""
    import basal.engine as E
    calls = []
    monkeypatch.setattr(E, "_varlen", lambda *a, **k: calls.append(k.get("causal", False)) or ref_varlen(*a, **k))
    be = Stub(tiny())
    be._cascade_why, be.CASCADE_TOKENS = None, 0
    rnd = random.Random(8)
    s = [1] + [rnd.randrange(3, 50) for _ in range(12)]
    gs = groups(rnd) + [([s, s + [10, 11], s + [11, 10]], [[7, 8], [10, 11], [10, 11]])] + groups(rnd)
    check(be, gs)
    assert {True, False} <= set(calls) and any(r[0] == "tree" and r[1] > 1 for r in be.replays)
    calls.clear()
    be.CASCADE_TOKENS = 1 << 30
    check(be, gs)
    assert not calls


def test_per_layer_compiled_forward_equals_the_model_and_compiles_once():
    """--compile-scope layer: _forward_by_layer (the plain forward one decoder layer at a time through the compiled
    _layer_call, each layer's K / V buffers passed alone) gives, at every shape, the transformers forward's hidden
    states and fills the same key / value buffers (pass 2 reads them); backend eager: Dynamo's guards without code
    generation, so exact. The layer function runs once per layer and is traced once for every layer and shape, one row
    apart (size 1 is specialised): start-up then compiles one layer, not the model."""
    import torch._dynamo as dynamo
    from transformers import LlamaConfig, LlamaForCausalLM

    from basal.engine import _layer_call
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256)
    m = LlamaForCausalLM(cfg).eval()
    m.config._attn_implementation = "sdpa"
    be = Stub(m)
    dynamo.reset()
    dynamo.utils.counters.clear()
    compiled, calls = torch.compile(_layer_call, dynamic=True, backend="eager"), []
    be._layer_step = lambda *a: calls.append(1) or compiled(*a)
    shapes = ((1, 16), (2, 16), (3, 32), (2, 64), (4, 24))  # within the stub's 128-token key / value buffer
    for b, L in shapes:
        ids = torch.randint(3, 50, (b, L))
        got = be._forward_by_layer(ids, be._kv_views(b, L))
        kv = [(k.clone(), v.clone()) for k, v in be._kv_views(b, L)]
        ref = be._forward(ids, be._kv_views(b, L))  # the transformers forward rewrites the buffers
        assert torch.equal(got, ref)
        assert all(torch.equal(k, k0) and torch.equal(v, v0) for (k, v), (k0, v0) in zip(kv, be._kv_views(b, L)))
    assert len(calls) == len(shapes) * len(m.model.layers)
    assert 1 <= dynamo.utils.counters["stats"]["unique_graphs"] <= 2 < len(m.model.layers)


def test_per_layer_compile_refused_where_not_measured(tmp_path, monkeypatch):
    """--compile-scope layer is the bf16 Llama forward's: FP8 / NVFP4 weights and --lean are refused before anything
    is loaded."""
    import basal.engine as engine_module
    monkeypatch.setattr(engine_module, "nvfp4_refused", lambda: None)  # a GPU that runs NVFP4 (sm 10.0+)
    for kw, what in ((dict(quant="nvfp4"), "NVFP4"), (dict(lean=True), "--lean")):
        with pytest.raises(ValueError, match=f"compile-scope layer.*{what}"):
            GraphBackend(str(tmp_path), compile="layer", **kw)


def test_per_layer_compile_off_by_default(tmp_path, monkeypatch):
    """--compile-scope model is the default: --mode fast hands the graph engine compile=True (the whole model);
    only --compile-scope layer hands it "layer"."""
    import json

    import basal.server as server_module

    class Built(Exception):
        pass

    def backend(md, dtype, quant, compile=False, **kw):
        raise Built(compile)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: tmp_path)
    monkeypatch.setattr(server_module, "GraphBackend", backend)
    assert server_module.parser().parse_args([]).compile_scope == "model"
    for extra, want in (([], True), (["--compile-scope", "layer"], "layer")):
        with pytest.raises(Built) as e:
            server_module.Server(server_module.parser().parse_args(["--model", "m", "--mode", "fast"] + extra))
        assert e.value.args[0] == want


def test_cascade_why(monkeypatch):
    """The cascade pass 2 needs CUDA, a model with attention layers only and no --lean; the CPU flash op that the CPU
    cascade needs (cascade_ok) plays no part on CUDA."""
    import basal.engine as E
    be = Stub(tiny())
    assert be._cascade_why is not None  # the CPU
    be = Stub(tiny())
    be.dev, be.lean = torch.device("cuda"), object()
    assert "lean" in be._cascade_why

    class NoFlash:
        def __getattr__(self, name):
            raise AttributeError(name)
    varlen = pytest.importorskip("torch.nn.attention.varlen")  # (its first import reads torch.ops.aten)

    def varlen_attn(query, key, value, cu_seq_q, cu_seq_k, max_q, max_k, *, enable_gqa=False, seqused_k=None):
        """The signature of a torch whose varlen_attn takes per-sequence key counts (2.13; 2.11's has no seqused_k)."""
    monkeypatch.setattr(varlen, "varlen_attn", varlen_attn)
    monkeypatch.setattr(E.torch.ops, "aten", NoFlash())
    monkeypatch.setattr(E, "torch_varlen_available", lambda dtype: None)
    be = Stub(tiny())
    be.dev = torch.device("cuda")
    assert be._cascade_why is None and not E.cascade_ok(be.model.config)


def test_pass2_graphs():
    """With the pass-2 graphs captured (warm), short branch rows replay a graph; longer ones run without one."""
    class Warm(Stub):
        SUFFIX_LENS = [8, 16]
    rnd = random.Random(5)
    be = Warm(tiny())
    be.warm()
    used = []
    for key, g in be.graphs.items():
        if key[0] == "x":
            g[0].replay = (lambda r, k: lambda: (used.append(k), Replay.replay(r)))(g[0], key)
    gs = [g for _ in range(3) for g in groups(rnd)]
    s = [1] + [rnd.randrange(3, 50) for _ in range(10)]
    gs.append(([s + list(range(3, 30)), s + list(range(30, 3, -1))], [[7, 8], [7, 8]]))  # 27-token branches: no graph
    check(be, gs)
    assert used and all(k[2] in (8, 16) for k in used)


def test_shared_graph_outputs_keep_every_readout():
    """Llama graphs share one output buffer per family (plain / pass 2) and one pass-2 mask buffer: a unit read out
    both inside its root (pass 1's buffer) and below it (a pass-2 graph's), in one call with plain prompts and other
    units, still reads its own forward's values, and the captured graphs keep no output of their own."""
    class Warm(Stub):
        SUFFIX_LENS = [8, 16]
    rnd = random.Random(6)
    be = Warm(tiny())
    be.warm()
    used = []
    for key, g in be.graphs.items():
        if key[0] == "x":
            g[0].replay = (lambda r, k: lambda: (used.append(k), Replay.replay(r)))(g[0], key)
    s = [1] + [rnd.randrange(3, 50) for _ in range(12)]
    q = prompt(rnd, s, 8)  # rows of 10 tokens below the root: a pass-2 graph of 16 that covers the root's 13
    check(be, [([s, q + [10, 11], q + [11, 10]], [[7, 8], [10, 11], [10, 11]]),  # readouts in the root and below
               ([prompt(rnd, s, 5)], [[7, 8, 9]])])
    assert used == [("x", 1, 16, 16)] and ("tree", 1, 13) in be.replays
    check(be, groups(rnd))
    for fam in "px":
        assert len({g[-1].untyped_storage().data_ptr() for k, g in be.graphs.items() if k[0] == fam}) == 1
    assert len({g[2].untyped_storage().data_ptr() for k, g in be.graphs.items() if k[0] == "x"}) == 1


def test_each_graph_warmed_up_once_before_its_capture(monkeypatch):
    """The engine's _capture / _warm_up (torch.cuda's stream calls as no-ops on the CPU): a graph's function runs once
    before its capture, the first call that compiles and sets up what the capture cannot. 3 calls per plain graph
    (2 per pass-2 graph) cost 414 s of basal-2.0-4.5B's 1,094 s warm-up on an RTX 4060 Ti."""
    class Stream:
        def wait_stream(self, other):
            pass
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    calls, recorded = [], []
    be = GraphBackend.__new__(GraphBackend)
    be._side, be._deferred = None, {}
    be._record = lambda key, fn, static: recorded.append(key)
    for key in (("p", 2, 16), ("x", 1, 8, 16), ("p", 2, 16)):  # the last one waits already: not warmed up again
        GraphBackend._capture(be, key, lambda *s, k=key: calls.append((k, s)), "static")
    assert calls == [(("p", 2, 16), ("static",)), (("x", 1, 8, 16), ("static",))] and not recorded
    be._deferred = None  # outside warm(): warmed up once, then captured
    GraphBackend._capture(be, ("c", 64), lambda *s: calls.append((("c", 64), s)), "static")
    assert calls[2:] == [(("c", 64), ("static",))] and recorded == [("c", 64)]


@pytest.mark.parametrize("prefix", [False, True])
def test_warm_warms_each_familys_first_shapes_then_captures_largest_first(prefix, capsys):
    """warm() (Llama) warms up, in the grid's order (torch.compile compiles there, so the compiled kernels do not
    change), the plain shapes of the first two lengths and the pass-2 shapes of every (rows, branch length) at its
    first root length, before any capture; then captures every graph once (the others without a warm-up call): the
    plain graphs the most tokens first, so each capture can reuse the pool blocks a larger one freed, then the pass-2
    graphs, the smallest first (_capture_deferred's memory budget keeps the commonest); replays still answer as
    separate forwards. With --prefix-cache the two pass-2 families share shapes: each graph is still captured once.
    A start-up line counts the graphs captured without a warm-up call."""
    from basal.engine import _graph_tokens

    class Order(Stub):
        SUFFIX_LENS = PREFIX_SFX = [8, 16]
        PREFIX_ROWS = [1, 2, 4]

        def _capture(self, key, fn, *static):  # the engine's _capture, its two steps observed
            self.events.append(("request", key))
            return GraphBackend._capture(self, key, fn, *static)

        def _warm_up(self, fn, static):
            self.events.append(("warm", self.events[-1][1]))
            fn(*static)

        def _record(self, key, fn, static):
            self.events.append(("capture", key))
            r = Replay(fn, static)
            self.graphs[key] = (r, *static, r.out)
            return self.graphs[key]

    Order.prefix = prefix
    be = Order(tiny())
    be.events = []
    be.warm()
    kinds = [e[0] for e in be.events]
    first = kinds.index("capture")
    caps = [k for kind, k in be.events if kind == "capture"]
    requests = [k for kind, k in be.events if kind == "request"]
    warmed = [k for kind, k in be.events if kind == "warm"]
    assert "warm" not in kinds[first:] and len(caps) == len(set(caps)) == len(set(requests)) > 20
    assert (len(requests) > len(set(requests))) == prefix  # the shared shapes asked for twice
    firsts = {}
    for k in (k for k in dict.fromkeys(requests) if k[0] == "x"):
        firsts.setdefault(k[1:3], k[3])
    want = [k for k in dict.fromkeys(requests) if k[0] == "p" and k[2] in be.PLAIN_LENS[:2] or
            k[0] == "x" and k[3] == firsts[k[1:3]]]
    assert warmed == want and len(warmed) < len(caps)  # the grid's order, each once
    assert be._cold == set(caps) - set(warmed) and be.cold_retries == 0
    out = capsys.readouterr().out
    assert f"basal: {len(caps)} CUDA graphs captured, {len(caps) - len(warmed)} of them without a warm-up call" in out
    assert "fell back" not in out
    plain, pass2 = [k for k in caps if k[0] != "x"], [k for k in caps if k[0] == "x"]
    assert caps == plain + pass2 and plain and pass2
    assert [_graph_tokens(k) for k in plain] == sorted(map(_graph_tokens, plain), reverse=True)
    assert [_graph_tokens(k) for k in pass2] == sorted(map(_graph_tokens, pass2))
    check(be, groups(random.Random(7)))


@pytest.mark.parametrize("prefix", [False, True])
def test_a_failed_cold_capture_falls_back_to_the_warm_up_of_every_shape(prefix, capsys):
    """A shape captured without a warm-up call whose forward would compile again raises inside its capture under
    fail_on_recompile (the stub raises once, for the first cold plain graph of more than one row, as Dynamo does for a
    shape the graphs compiled so far do not cover). The start then falls back to the warm-up of before: the graphs
    captured so far are dropped, every shape not warmed up yet is warmed up in the grid's order before any capture
    (each compiled forward sees its shapes in the order it saw them before, so it compiles where it did: a compile at
    the failing shape gave other kernels on a GPU), then every graph is captured again, in the same order and outside
    fail_on_recompile, and the start-up line says the start fell back. Replays still answer as separate forwards.
    Running out of memory in a cold capture is raised as before, without a warm-up."""
    from torch._dynamo import eval_frame

    from basal.engine import _graph_tokens

    class Fallback(Stub):
        SUFFIX_LENS = PREFIX_SFX = [8, 16]
        PREFIX_ROWS = [1, 2, 4]

        def _capture(self, key, fn, *static):  # the engine's _capture, its steps observed
            self.events.append(("request", key))
            self.key_of[id(static[0])] = key
            return GraphBackend._capture(self, key, fn, *static)

        def _warm_up(self, fn, static):
            self.events.append(("warm", self.key_of[id(static[0])]))
            fn(*static)

        def _record(self, key, fn, static):
            stance = eval_frame._stance.stance
            if stance == "fail_on_recompile" and key[0] == "p" and key[1] > 1 and self.failed is None:
                self.failed = key
                raise RuntimeError("Detected recompile when torch.compile stance is 'fail_on_recompile'")
            self.events.append(("capture", key, stance))
            r = Replay(fn, static)
            self.graphs[key] = (r, *static, r.out)
            return self.graphs[key]

    Fallback.prefix = prefix
    be = Fallback(tiny())
    be.events, be.key_of, be.failed = [], {}, None
    be.warm()
    ev = be.events
    requests = list(dict.fromkeys(e[1] for e in ev if e[0] == "request"))
    cold = [k for k in requests if k in be._cold]
    assert be.failed in cold and be.cold_retries == 1
    first = next(i for i, e in enumerate(ev) if e[0] == "capture")  # (before the failure: the larger graphs)
    late = [i for i, e in enumerate(ev) if e[0] == "warm" and i > first]
    assert [ev[i][1] for i in late] == cold  # every shape not warmed up yet, in the grid's order, once
    assert all(e[0] == "warm" for e in ev[late[0]: late[-1] + 1])  # before any capture
    caps = [e for e in ev[late[-1] + 1:] if e[0] == "capture"]
    keys = [k for _, k, _ in caps]
    assert sorted(keys) == sorted(requests) and set(be.graphs) == set(requests)
    assert {stance for _, _, stance in caps} == {"default"}
    plain, pass2 = [k for k in keys if k[0] != "x"], [k for k in keys if k[0] == "x"]
    assert keys == plain + pass2
    assert [_graph_tokens(k) for k in plain] == sorted(map(_graph_tokens, plain), reverse=True)
    assert [_graph_tokens(k) for k in pass2] == sorted(map(_graph_tokens, pass2))
    out = capsys.readouterr().out
    assert f"graph {be.failed} needed a warm-up call" in out
    assert f"basal: {len(requests)} CUDA graphs captured after the warm-up of every shape" in out and "fell back" in out
    check(be, groups(random.Random(7)))

    calls = []

    def oom(key, fn, static):
        calls.append("oom")
        raise torch.OutOfMemoryError("CUDA out of memory")
    be._record, be._warm_up = oom, lambda fn, static: calls.append("warm")
    with pytest.raises(torch.OutOfMemoryError):
        GraphBackend._record_cold(be, ("p", 1, 64), None, ())
    assert calls == ["oom"]  # no warm-up, no second capture


@pytest.mark.parametrize("card", [24, 1000])
def test_pass2_graphs_captured_while_memory_stays_free(card):
    """With little GPU memory (simulated: every captured graph takes one unit of a `card`-unit GPU, PASS2_RESERVE 10)
    every plain graph is captured, then the pass-2 graphs, the smallest first, while PASS2_RESERVE stays free; a
    pass 2 whose graph was not captured runs without one, and every readout equals its prompt run alone. With room
    for all of them, all are captured."""
    from basal.engine import _graph_tokens

    class Tight(Stub):
        SUFFIX_LENS, PASS2_RESERVE = [8, 16], 10
        _capture = GraphBackend._capture

        def _warm_up(self, fn, static):
            fn(*static)

        def _record(self, key, fn, static):
            r = Replay(fn, static)
            self.graphs[key] = (r, *static, r.out)
            return self.graphs[key]

        def _free_memory(self):
            return card - len(self.graphs)

    be = Tight(tiny())
    be.warm()
    every = [("x", b, S, L) for b in be.TREE_ROWS for L in be.LENS for S in be.SUFFIX_LENS if be._pass2_ok(b, L)]
    plain = [k for k in be.graphs if k[0] == "p"]
    kept = sorted((k for k in be.graphs if k[0] == "x"), key=_graph_tokens)
    assert len(plain) == len(be.grid(be.PLAIN_LENS))
    assert kept == sorted(every, key=_graph_tokens)[: len(kept)]
    assert len(kept) == (card - len(plain) - be.PASS2_RESERVE if card < 100 else len(every))
    assert card - len(be.graphs) >= be.PASS2_RESERVE  # the reserve stays free after the last capture
    rnd = random.Random(9)
    roots = [[1] + [rnd.randrange(3, 50) for _ in range(11)] for _ in range(4)]
    four = [([r + [10, 11], r + [11, 10]], [[10, 11], [10, 11]]) for r in roots]  # 4 units, 4 tokens below 12
    assert (("x", 4, 8, 16) in be.graphs) == (card >= 100)
    check(be, four + groups(rnd))


def test_gemma_long_root_graphs_keep_the_reserve():
    """Gemma 4's pass-2 graphs over roots longer than LENS (_warm_long_sfx) also stop where PASS2_RESERVE would no
    longer stay free (simulated: one unit per graph), not only at PASS2_POOL, which counts the pool and not the
    memory a graph keeps for its kernels."""
    from types import SimpleNamespace

    class Gemma(GraphBackend):
        LENS, PLAIN_LENS, BATCHES, TOKEN_BUDGET = [16, 32], [16, 32, 64], [1, 2, 4], 128
        SUFFIX_LENS, TREE_ROWS, PASS2_RESERVE = [8, 16], [1, 2], 10

    be = Gemma.__new__(Gemma)
    be.gemma, be.compact, be.shared, be.prefix, be.dev = type("G", (), {"host_tables": False})(), False, True, False, torch.device("cpu")
    be.model, be.graphs = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=0)), {}
    be._graph = lambda b, L: be._capture(("p", b, L), lambda: None)
    be._graph_sfx = lambda b, S, L: be._capture(("x", b, S, L), lambda: None)
    be._warm_up = lambda fn, static: None
    be._record = lambda key, fn, static: be.graphs.setdefault(key, key)
    grid = len(be.grid(be.PLAIN_LENS)) + 2 * 2 * 2  # plain (b <= 4) + pass 2 within LENS: all fit on this card
    be._free_memory = lambda: grid + 2 + be.PASS2_RESERVE - len(be.graphs)  # room for two more graphs
    be.warm()
    long = [k for k in be.graphs if k[0] == "x" and k[3] > be.LENS[-1]]
    assert len(be.graphs) == grid + 2 and len(long) == 2
    assert grid + 2 + be.PASS2_RESERVE - len(be.graphs) >= be.PASS2_RESERVE



def test_gemma_warm_captures_largest_first_then_the_long_roots():
    """Gemma 4 (basal-omni): every graph of the grid, compact graphs included, is warmed up first, then the compact
    and plain graphs are captured the largest first and the pass-2 graphs within LENS the smallest first; then the
    pass-2 graphs over roots longer than LENS (_warm_long_sfx), each captured right after its warm-up, so the
    PASS2_POOL budget measures only what they add. The graph builders only record."""
    from types import SimpleNamespace

    from basal.engine import _graph_tokens

    class Gemma(GraphBackend):
        LENS, PLAIN_LENS, BATCHES, TOKEN_BUDGET = [16, 32], [16, 32, 64], [1, 2, 4], 128
        SUFFIX_LENS, TREE_ROWS, COMPACT_LENS = [8, 16], [1, 2], [16, 32, 64, 128]

    be, ev = Gemma.__new__(Gemma), []
    be.gemma, be.compact, be.shared, be.prefix, be.dev = type("G", (), {"host_tables": False})(), True, True, False, torch.device("cpu")
    be.model, be.graphs = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=0)), {}
    be._graph_c = lambda T: be._capture(("c", T), lambda: None)
    be._graph = lambda b, L: be._capture(("p", b, L), lambda: None)
    be._graph_sfx = lambda b, S, L: be._capture(("x", b, S, L), lambda: None)
    be._warm_up = lambda fn, static: ev.append(("warm", None))
    be._record = lambda key, fn, static: ev.append(("capture", key))
    be.warm()
    first = next(i for i, (kind, k) in enumerate(ev) if kind == "capture" and k[0] == "x" and k[3] > be.LENS[-1])
    grid, long = ev[:first - 1], ev[first - 1:]
    caps = [k for kind, k in grid if kind == "capture"]
    assert [kind for kind, _ in grid] == ["warm"] * len(caps) + ["capture"] * len(caps)
    plain, pass2 = [k for k in caps if k[0] != "x"], [k for k in caps if k[0] == "x"]
    assert caps == plain + pass2
    assert [_graph_tokens(k) for k in plain] == sorted(map(_graph_tokens, plain), reverse=True)
    assert [_graph_tokens(k) for k in pass2] == sorted(map(_graph_tokens, pass2))
    want = {("c", T) for T in (16, 32, 64, 128)}  # compact rows: plain graphs of at most TREE_ROWS[-1] rows
    want |= {("p", b, L) for L in (16, 32, 64) for b in (1, 2) if b * L <= 128 or b == 1}
    want |= {("x", b, S, L) for b in (1, 2) for L in (16, 32) for S in (8, 16)}  # rows x root within the budget
    assert len(caps) == len(set(caps)) and set(caps) == want
    assert [kind for kind, _ in long] == ["warm", "capture"] * (len(long) // 2)
    assert {k for kind, k in long if kind == "capture"} == {("x", b, S, 64) for b in (1, 2) for S in (8, 16)}



def test_pass2_graphs_are_the_reachable_shapes():
    """warm() captures pass-2 graphs (rows, root length) exactly for the batches pass 1 can form (_chunks; state-cached
    roots are chunked the same way), and the key / value buffer holds the largest of those, not TREE_ROWS[-1] x
    LENS[-1]. The default grid; the graph builders only record what warm() asks for."""
    from types import SimpleNamespace
    be = GraphBackend.__new__(GraphBackend)
    be.shared, be.model, asked = True, SimpleNamespace(config=SimpleNamespace(max_position_embeddings=0)), set()
    be._graph = lambda b, L: None
    be._graph_sfx = lambda b, S, L: asked.add((b, L))
    be.warm()
    reach = set()
    for L in be.LENS:
        for n in range(1, be.TREE_ROWS[-1] + 1):
            for idx in be._chunks([L] * n, be.PLAIN_LENS, [8] * n, be.TREE_ROWS[-1]):
                reach.add((be._bucket(len(idx), be.TREE_ROWS), L))
    assert asked == reach
    assert be._kv_tokens() == max(be.TOKEN_BUDGET, be.PLAIN_LENS[-1], max(b * L for b, L in reach))
    assert be._kv_tokens() < be.TREE_ROWS[-1] * be.LENS[-1]


def test_layered_forward_is_the_forward():
    """The long lane's forward, one decoder layer at a time, is the plain forward exactly (fp32): the same hidden
    states and the same keys / values written for pass 2."""
    be = Stub(tiny())
    ids = torch.tensor([[1] + [random.Random(5).randrange(3, 50) for _ in range(30)]])
    H, D = be.kv_shape
    kv1 = [(torch.zeros(1, H, 31, D), torch.zeros(1, H, 31, D)) for _ in be._kv]
    kv2 = [(torch.zeros(1, H, 31, D), torch.zeros(1, H, 31, D)) for _ in be._kv]
    seen = []
    assert torch.equal(be._forward_layered(ids, kv1, seen.append), be._forward(ids, kv2))
    assert seen == [0, 1] and all(torch.equal(a, b) for x, y in zip(kv1, kv2) for a, b in zip(x, y))


def test_long_lane_answers_as_the_main_lane():
    """run_long (every unit alone, layered, fresh buffers) gives the answers of run_shared and of separate forwards,
    for plain prompts, two orders and SOAM rows, with and without the state cache (a state stored by one lane is a
    hit for the other)."""
    from basal.engine import StateCache
    from tests.test_state_cache import requests
    rnd = random.Random(4)
    be = Stub(tiny())
    gs = groups(rnd)
    main, long = be.run_shared(gs), be.run_long(gs, between=lambda i: None)
    for (toks, lids, *_), a, b in zip(gs, main, long):
        for x, y, e in zip(a, b, separate(be.model, toks, lids)):
            assert torch.allclose(torch.tensor(y), e, atol=1e-5) and torch.allclose(torch.tensor(x), torch.tensor(y),
                                                                                  atol=1e-5)
    be.state_cache = StateCache(1e9)
    s = [1] + [rnd.randrange(3, 50) for _ in range(60)]                  # a root beyond the graphs
    cached = requests(rnd, s)
    first = be.run_long(cached)                                         # misses: the long lane stores the state
    assert be.state_cache.stats()["entries"] == 1
    for again in (be.run_long(cached), be.run_shared(cached)):          # hits in either lane
        for a, b in zip(first, again):
            assert all(torch.allclose(torch.tensor(x), torch.tensor(y), atol=1e-5) for x, y in zip(a, b))
    assert be.state_cache.stats()["hits"] >= 2


@pytest.mark.parametrize("cache", [False, True])
def test_the_long_lane_runs_pass_1_once_for_the_parts_of_a_split_group(cache):
    """A group split into parts over one root: the long lane ran the root's pass 1 again for every part (7 times for
    2 roots here), the main lane once per root. Now once per root too, with or without the state cache (whose hits
    are looked up before the call), and the answers stay the main lane's, a readout inside the root among them."""
    from basal.engine import StateCache
    rnd = random.Random(12)
    be = Stub(tiny())
    be.BRANCH_TOKENS = 12
    if cache:
        be.state_cache = StateCache(1e9)
    toks, lids = split_group(rnd, roots=2, root_prompt=True)
    assert sum(1 for pk, *_ in be._units([(toks, lids)]) if len(pk[4]) > 1) == 7  # (a part of one prompt is plain)
    seen, real = [], be._forward_layered

    def layered(ids, kv, *a, **k):
        if kv is not None:
            seen.append(ids.shape[1])
        return real(ids, kv, *a, **k)
    be._forward_layered = layered
    (long,) = be.run_long([(toks, lids)])
    assert seen == [60, 60]
    be.state_cache = None
    (main,) = be.run_shared([(toks, lids)])
    for x, y, e in zip(long, main, separate(be.model, toks, lids)):
        assert torch.allclose(torch.tensor(x), torch.tensor(y), atol=1e-5) and torch.allclose(torch.tensor(x), e,
                                                                                             atol=1e-5)


def test_code_logits_in_fp32():
    """The option-code logits are computed in fp32 from the (bf16) hidden state, not rounded to bf16 steps."""
    be = Stub(tiny())
    be.model = be.model.to(torch.bfloat16)
    h = (torch.randn(3, be.model.config.hidden_size) * 4).to(torch.bfloat16)
    lids = [[10, 11], [12, 13, 14], [10, 11]]
    (W, b), _, _ = be._rows(lids)
    assert W.dtype == torch.float32 and b is None  # (the head has no bias)
    got = be._readout(h, lids)
    full = h.float() @ be.model.lm_head.weight.float().T
    for row, ids in zip(range(3), lids):
        want = torch.softmax(full[row, ids], -1)
        assert torch.allclose(torch.tensor(got[row]), want, atol=1e-6)


def test_many_long_branches_are_split():
    """A request with many long questions over one state is split into packed rows of at most BRANCH_TOKENS tokens
    below the root (pass 2's dense masks grow with the square of that), and every readout still equals a separate
    forward of its own prompt."""
    rnd = random.Random(6)
    be = Stub(tiny())
    be.BRANCH_TOKENS = 40
    s = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    toks = [s + [rnd.randrange(3, 50) for _ in range(15)] + [10, 11] for _ in range(6)]   # 6 x 17 tokens below the root
    units = be._units([(toks, [[10, 11]] * 6)])
    assert len(units) > 1
    assert all(len(pk[0]) - pk[2].index(1) <= 40 for pk, *_ in units if 1 in pk[2])
    check(be, [(toks, [[10, 11]] * 6)])


def split_group(rnd, roots=1, root_prompt=False):
    """A group that _units splits into 4 parts per root (be.BRANCH_TOKENS 12): 8 prompts of 6 tokens below each root
    of 60 tokens (beyond Stub's largest graph, 48: one part per forward), roots of one length but other tokens; with
    root_prompt also the first root itself as a prompt (a readout inside the root)."""
    toks = []
    for r in range(roots):
        state = [1 + r] + [rnd.randrange(3, 50) for _ in range(59)]
        toks += [state + [20 + q % 3, 21, 22 + q, 30, 31, 32] for q in range(8)]
    if root_prompt:
        toks.append(list(toks[0][:60]))
    return toks, [[30, 31]] * len(toks)


def root_passes(be, one_forward):
    """be with BRANCH_TOKENS 12 and one_forward set; -> the list its pass-1 forwards of 60-token roots go to (in
    chunks with one_forward 0, _continue; else one forward)."""
    be.BRANCH_TOKENS, be.one_forward, seen = 12, one_forward, []
    cont, fwd = be._continue, be._forward
    if one_forward:
        be._forward = lambda ids, *a, **k: (ids.shape[1] == 60 and seen.append(60)) or fwd(ids, *a, **k)
    else:
        be._continue = lambda t, *a, **k: (not a and seen.append(len(t))) or cont(t, *a, **k)
    return seen


@pytest.mark.parametrize("one_forward", [0, 1000])
@pytest.mark.parametrize("bits", [None, 16, 8])
def test_parts_of_a_split_group_read_their_root_once(one_forward, bits):
    """A group with more than BRANCH_TOKENS below a root beyond the largest graph (a rank stage over hundreds of
    passages in one context, navigate's last stage) is split into parts, one per forward, and each computed the same
    root in pass 1 again (in chunks or in one forward). The first part's keys / values are now read by the others:
    one pass 1 instead of 4, and every probability the same bits as with each part computing its own (the same
    forward of the same tokens). Also with the state cache (cut at the state; 8 bits too: the parts read the
    computed keys, not the quantised entry), whose entries and hits are as before."""
    from basal.engine import StateCache
    m = tiny()
    out = {}
    for share in (False, True):
        be = Stub(m)
        be.SHARE_SPLIT_ROOTS = share
        seen = root_passes(be, one_forward)
        toks, lids = split_group(random.Random(0))
        g = (toks, lids)
        if bits:
            be.state_cache = StateCache(1e9, bits=bits)
            g = (toks, lids, 60)
        assert len(be._units([g])) == 4
        out[share] = (check(be, [g]), len(seen), be.state_cache.stats() if bits else None)
    assert out[False][1] == 4 and out[True][1] == 1
    assert out[True][0] == out[False][0] and out[True][2] == out[False][2]


def test_split_roots_are_shared_only_where_exact():
    """Parts share a root only when it is the same tokens (two roots of one length in one group: one pass 1 each), never
    a part with a readout inside the root (a prompt that is the root itself: it computes its own), and only within
    SPLIT_ROOT_BYTES (0: every part computes its own, as before); a root within the largest graph is not shared (its
    parts run together in a plain graph's rows). Every probability the same bits as without sharing."""
    m = tiny()

    def run(share, toks, lids, **kw):
        be = Stub(m)
        be.SHARE_SPLIT_ROOTS = share
        for k, v in kw.items():
            setattr(be, k, v)
        seen = root_passes(be, 0)
        return check(be, [(toks, lids)]), len(seen)

    for case, want in (({"roots": 2}, 2), ({"root_prompt": True}, 2)):
        toks, lids = split_group(random.Random(1), **case)
        (a, n0), (b, n1) = run(False, toks, lids), run(True, toks, lids)
        assert a == b and n0 > n1 == want, case
    toks, lids = split_group(random.Random(2))
    (a, n0), (b, n1) = run(False, toks, lids), run(True, toks, lids, SPLIT_ROOT_BYTES=0)
    assert a == b and n0 == n1 == 4
    be = Stub(m)
    be.BRANCH_TOKENS = 12
    short = [t[20:] for t in toks]  # 40-token roots: within the largest graph
    assert len(be._units([(short, lids)])) > 1 and be._split_roots(be._units([(short, lids)]), {}) == {}


def test_dual_and_prefix_bidirectional_models_never_share_split_roots():
    """Split-root sharing is for models read one way only: a prefix-bidirectional or dual model (pb) keeps one root
    per part, as before (four pass-1 forwards of the 60-token root, not one), with the same probabilities."""
    m = tiny()
    toks, lids = split_group(random.Random(3))
    out = []
    for pb in (None, {"max_prefix": 4096}):
        be = Stub(m)
        be.pb = pb
        seen = root_passes(be, 0)
        units = be._units([(toks, lids)])
        assert len(units) == 4 and bool(be._split_roots(units, {})) == (pb is None)
        out.append((check(be, [(toks, lids)]), len(seen)))
    assert out[0][1] == 1 and out[1][1] == 4 and out[0][0] == out[1][0]


def test_long_warm_up_runs_after_one_forward_is_set(monkeypatch):
    """warm() sets one_forward from the memory its graphs left before it runs the long shapes, so they warm up the path a
    request of their length takes (one forward, not chunks)."""
    be = Stub(tiny())
    seen = []
    monkeypatch.setattr(Stub, "_one_forward_tokens", lambda self: 1000)
    monkeypatch.setattr(Stub, "_capture_deferred", lambda self: None)
    real = Stub.run_shared

    def spy(self, groups, *a, **kw):
        seen.append(self.one_forward)
        return real(self, groups, *a, **kw)
    monkeypatch.setattr(Stub, "run_shared", spy)
    be.warm()
    assert seen and all(n == 1000 for n in seen)


def test_fp8_compiles_its_llama_forwards_in_inductors_deterministic_mode(monkeypatch):
    """--mode fp8 (torchao's FP8 activations): the compiled Llama forwards also run in Inductor's deterministic mode,
    so the reduction kernels of the activation quantisation (amax per row, fused with the SiLU product and the scale)
    take one config, untimed; timed, each cold start kept other picks and answered differently (RTX PRO 6000,
    basal-2.0-mini: two cold starts 0 of 36 answers identical). The lean layer (--lean) gets the same. bf16 (no
    quantisation) keeps its options, so its kernels and answers are those of before; pointwise autotuning stays off in
    both."""
    import basal.engine as engine
    calls = []
    monkeypatch.setattr(engine.torch, "compile", lambda fn, **kw: (calls.append(kw), fn)[1])
    monkeypatch.delenv("BASAL_POINTWISE_AUTOTUNE", raising=False)
    engine.compile_llama(lambda: 0, dynamic=True)
    engine.compile_llama(lambda: 0, dynamic=True, deterministic=True)
    assert calls[0] == dict(options={"triton.autotune_pointwise": False}, dynamic=True)
    assert calls[1] == dict(options={"triton.autotune_pointwise": False, "deterministic": True,
                                     "coordinate_descent_tuning": False}, dynamic=True)

    asked = []
    monkeypatch.setattr(engine, "compile_llama", lambda fn, **kw: (asked.append(kw.get("deterministic")), fn)[1])
    monkeypatch.setattr(engine, "merge_projections", lambda model: 0)
    monkeypatch.setattr(engine, "quantize", lambda model, quant: None)
    for quant, lean, scope, want in ((None, False, True, [False]), ("fp8", False, True, [True]),
                                     ("fp8", False, "layer", [True]), ("nvfp4", False, True, [False]),
                                     ("fp8", "on", True, [True]), ("fp8", "pass2", True, [True, True]),
                                     (None, "pass2", True, [False, False])):
        be = GraphBackend.__new__(GraphBackend)
        be.model, be.fp8_checkpoint = tiny(), False
        asked.clear()
        GraphBackend._llama_init(be, "off", quant, lean, "dense", scope)
        assert asked == want, (quant, lean, scope, asked)  # (--lean: its layer first, then the forward if it is ours)


def test_basals_other_compiled_functions_time_nothing(monkeypatch):
    """engine.compile_untimed, the torch.compile of basal-omni's (Gemma 4) forward pieces and flex_attention, Qwen3.5's
    layer functions, the block-quantised activations and the FP8 checkpoints' cast: Inductor's deterministic mode,
    pointwise autotuning off and coordinate-descent tuning off, so no kernel is timed at a first launch. With pointwise
    autotuning on (deterministic mode alone), two cold starts of a dual basal-omni model kept other block shapes for 17
    of 36 kernels and answered its long rank requests differently. TORCHINDUCTOR_DETERMINISTIC=0 drops
    deterministic mode only."""
    import basal.engine as engine
    import basal.gemma4_graph as g4
    calls = []
    monkeypatch.setattr(engine.torch, "compile", lambda fn, **kw: (calls.append(kw), fn)[1])
    monkeypatch.delenv("TORCHINDUCTOR_DETERMINISTIC", raising=False)
    untimed = {"triton.autotune_pointwise": False, "coordinate_descent_tuning": False, "deterministic": True}
    engine.compile_untimed(lambda: 0, dynamic=True)
    g4._compile(lambda: 0)
    assert calls == [dict(options=untimed, dynamic=True), dict(options=untimed)]
    monkeypatch.setenv("TORCHINDUCTOR_DETERMINISTIC", "0")
    calls.clear()
    g4._compile(lambda: 0)
    assert calls == [dict(options={**untimed, "deterministic": False})]


def test_every_torch_compile_in_basal_goes_through_its_untimed_wrappers():
    """No compiled function of basal reaches torch.compile except through compile_llama (the Llama forwards: pointwise
    autotuning off; --mode fp8 also deterministic) or compile_untimed (the rest): a bare torch.compile would time its
    kernels at their first launch and could answer differently at every cold start."""
    import ast
    import pathlib

    import basal
    found = []
    for path in sorted(pathlib.Path(basal.__file__).parent.glob("*.py")):
        stack = []

        class Calls(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                stack.append(node.name)
                self.generic_visit(node)
                stack.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Call(self, node):
                f = node.func
                if isinstance(f, ast.Attribute) and f.attr == "compile" and getattr(f.value, "id", None) == "torch":
                    found.append((path.name, stack[0] if stack else "<module>"))
                self.generic_visit(node)
        Calls().visit(ast.parse(path.read_text(encoding="utf-8")))
    assert sorted(set(found)) == [("engine.py", "compile_llama"), ("engine.py", "compile_untimed")], found


def test_fp8_quantisation_leaves_inductors_settings_alone(monkeypatch):
    """--mode fp8: torchao's FP8 config is built with set_inductor_config=False. By default its transform calls torchao's
    recommended_inductor_config_setter, which switched Inductor's coordinate-descent tuning on for the whole process:
    every kernel timed at its first launch, and on an RTX PRO 6000 each cold start kept other pointwise configs and
    landed in one of two answer sets. nvfp4's config (torchao's mx formats) has no such setting and is built as before."""
    import sys
    import types

    import basal.engine as engine
    made, applied = [], []

    class Cfg:
        def __init__(self, **kw):
            made.append((type(self).__name__, kw))

    class Float8DynamicActivationFloat8WeightConfig(Cfg):
        pass

    class NVFP4DynamicActivationNVFP4WeightConfig(Cfg):
        pass

    q = types.ModuleType("torchao.quantization")
    q.quantize_ = lambda model, cfg: applied.append(cfg)
    q.Float8DynamicActivationFloat8WeightConfig, q.PerRow = Float8DynamicActivationFloat8WeightConfig, lambda: "row"
    mx = types.ModuleType("torchao.prototype.mx_formats")
    mx.NVFP4DynamicActivationNVFP4WeightConfig = NVFP4DynamicActivationNVFP4WeightConfig
    for name, mod in (("torchao", types.ModuleType("torchao")), ("torchao.quantization", q),
                      ("torchao.prototype", types.ModuleType("torchao.prototype")), ("torchao.prototype.mx_formats", mx)):
        monkeypatch.setitem(sys.modules, name, mod)
    model = types.SimpleNamespace(model="decoder")
    monkeypatch.setattr(engine, "TORCHAO_VERSION", [])
    engine.quantize(model, "fp8")
    engine.quantize(model, "nvfp4")
    assert made == [("Float8DynamicActivationFloat8WeightConfig", {"granularity": "row", "set_inductor_config": False}),
                    ("NVFP4DynamicActivationNVFP4WeightConfig", {"use_triton_kernel": False})]
    assert len(applied) == 2


def test_nvfp4_warms_up_every_shape_instead_of_a_cold_capture(monkeypatch):
    """--mode nvfp4: torchao's NVFP4 forward compiles again past a family's first shapes (the plain graph (1, 8192) on
    an RTX PRO 6000), so every start failed its cold capture and fell back to the warm-up of every shape after
    capturing for nothing. nvfp4 now takes that warm-up straight away (COLD_CAPTURE off, as for fast-exit and Qwen3.5):
    every shape is warmed up before its capture. bf16 and fp8 keep the cold capture of the shapes past each family's
    first ones."""
    import basal.engine as engine
    monkeypatch.setattr(engine, "compile_llama", lambda fn, **kw: fn)
    monkeypatch.setattr(engine, "merge_projections", lambda model: 0)
    monkeypatch.setattr(engine, "quantize", lambda model, quant: None)
    for quant, lean, cold in ((None, False, True), ("fp8", False, True), ("nvfp4", False, False),
                              ("nvfp4", "on", False), ("nvfp4", "pass2", False)):
        be = GraphBackend.__new__(GraphBackend)
        be.model, be.fp8_checkpoint = tiny(), False
        GraphBackend._llama_init(be, "off", quant, lean, "dense", True)
        assert be.COLD_CAPTURE is cold, (quant, lean)
        be.gemma, be._warmed = None, None
        keys = [("p", b, L) for L in (128, 256, 384) for b in (1, 2, 4)]
        warmed = [k for k in keys if be._needs_warm_up(k)]
        assert warmed == (keys[:6] if cold else keys), (quant, lean, warmed)
    assert GraphBackend.COLD_CAPTURE is True  # (an instance setting, not the class's)
