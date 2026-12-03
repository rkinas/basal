"""Two-way reading (basal.json "two_way"): the global layers of the engine's own Gemma 4 forward read a whole prompt
both ways, the sliding-window layers stay causal, and a prompt over max_prompt tokens or a request over max_record
tokens is read one way. Every readout equals the transformers forward of the whole prompt with the same masks (fp32,
the tiny random models of test_gemma4)."""
import argparse
import json

import pytest
import torch

from basal import engine, gemma4
from basal.engine import EagerBackend
from basal.gemma4 import Gemma4Forward
from basal.prompt import TWO_WAY, model_two_way
from basal.server import add_engine_args, models_payload, two_way_refused
from test_gemma4 import CONFIGS, last_hidden, tiny, varlen_reference

CAPS = {"max_prompt": 40, "max_record": 120}


def ref_masks(m, n, two_way):
    """The masks of one prompt of n tokens, as transformers takes them per layer type (True = attends)."""
    i = torch.arange(n)
    causal = i[None] <= i[:, None]
    sliding = causal & (i[:, None] - i[None] < m.config.sliding_window)
    full = torch.ones(n, n, dtype=torch.bool) if two_way else causal
    return {"full_attention": full[None, None], "sliding_attention": sliding[None, None]}


def two_way_hidden(m, t):
    with torch.no_grad():
        return m.model(input_ids=torch.tensor([t]), attention_mask=ref_masks(m, len(t), True)).last_hidden_state[0, -1]


def close(h, r):
    return (h - r).abs().max() <= 1e-4 * r.abs().max()


def groups_of():
    """A request of three questions over one state (record 69 tokens), a short single, a prompt over max_prompt, a
    group of prefixes, and a request over max_record whose prompts each fit max_prompt."""
    g = torch.Generator().manual_seed(1)
    r = lambda n: torch.randint(1, 56, (n,), generator=g).tolist()  # noqa: E731
    state, long_state = r(30), r(36)
    return [[state + [3, 4, 5], state + [3, 9], state + [7] * 7 + [1]], [r(10)], [r(50)], [[1, 2, 3, 4], [1, 2, 3, 5, 6]],
            [long_state + r(3) for _ in range(30)]]


def test_model_two_way(tmp_path):
    assert model_two_way(tmp_path) is None  # no basal.json
    for tw, want in [({}, None), ({"two_way": False}, None), ({"two_way": True}, TWO_WAY),
                     ({"two_way": {"max_prompt": 2048}}, {"max_prompt": 2048, "max_record": 8192})]:
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, **tw}))
        assert model_two_way(tmp_path) == want
    assert TWO_WAY == {"max_prompt": 4096, "max_record": 8192}
    for bad in ["yes", {"max_tokens": 10}, {"max_prompt": 0}, {"max_prompt": True}, {"max_record": 1.5}]:
        (tmp_path / "basal.json").write_text(json.dumps({"two_way": bad}))
        with pytest.raises(ValueError):
            model_two_way(tmp_path)


def test_two_way_rows():
    g = Gemma4Forward(tiny("e4b"), two_way=CAPS)
    assert g.two_way_rows([[1] * 40]) == [True] and g.two_way_rows([[1] * 41]) == [False]
    state = [5] * 30
    assert g.two_way_rows([state + [1] * 10, state + [2] * 11]) == [True, False]  # per prompt: max_prompt
    assert g.two_way_rows([state + [k] * 9 for k in range(10)]) == [True] * 10  # record 30 + 10 x 9 = 120
    assert g.two_way_rows([state + [k] * 9 for k in range(11)]) == [False] * 11  # 129 > max_record: all one way
    assert Gemma4Forward(tiny("e4b")).two_way_rows([[1] * 4]) == [False]


def test_mask_per_layer_type():
    g = Gemma4Forward(tiny("e4b"), two_way=CAPS)
    pos = torch.arange(6)[None].repeat(2, 1)
    valid = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    for two_way in (False, True):
        for t in ("full_attention", "sliding_attention"):
            m = g._mask(t, pos, None, pos, valid, None, two_way)
            assert m.shape == (2, 1, 6, 6)
            if two_way and t == "full_attention":  # every real token, a padding query itself only
                want = (valid[:, None, :] | torch.eye(6, dtype=torch.bool)[None])[:, None]
            else:
                want = g._mask(t, pos, None, pos, valid, None)
            assert torch.equal(m, want)
    causal = g._mask("full_attention", pos, None, pos, valid, None)
    assert torch.equal(causal[0, 0], torch.ones(6, 6, dtype=torch.bool).tril())


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("answer_rows", [True, False])
def test_two_way_equals_transformers(name, answer_rows):
    m = tiny(name)
    g = Gemma4Forward(m, answer_rows=answer_rows, two_way=CAPS)
    g.CHUNK = 24  # one-way prompts run in parts; two-way prompts are read whole
    groups = groups_of()
    for grp, hs in zip(groups, g.hidden(groups)):
        for t, h, tw in zip(grp, hs, g.two_way_rows(grp)):
            assert close(h, two_way_hidden(m, t) if tw else last_hidden(m, t)), (name, len(t), tw)
    assert [any(g.two_way_rows(grp)) for grp in groups] == [True, True, False, True, False]


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_two_way_with_varlen_kernels(name, monkeypatch):
    """Varlen (flash) kernels are causal only: a two-way forward's global layers take the masked SDPA kernel, its
    sliding-window layers (and every one-way forward) the varlen kernel asked for."""
    monkeypatch.setitem(gemma4.VARLEN_KERNELS, "ref", varlen_reference)
    monkeypatch.setattr(Gemma4Forward, "_kernel", lambda self, t, dtype, blk: self.attn[t])
    m = tiny(name)
    g = Gemma4Forward(m, two_way=CAPS, attn={"sliding_attention": "ref", "full_attention": "ref"})
    g.CHUNK = 24
    groups = groups_of()
    for grp, hs in zip(groups, g.hidden(groups)):
        for t, h, tw in zip(grp, hs, g.two_way_rows(grp)):
            assert close(h, two_way_hidden(m, t) if tw else last_hidden(m, t)), (name, len(t), tw)


def test_two_way_reads_differently():
    m = tiny("e4b")
    t = groups_of()[0][0]
    one = Gemma4Forward(m).hidden([[t]])[0][0]
    two = Gemma4Forward(m, two_way=CAPS).hidden([[t]])[0][0]
    assert close(two, two_way_hidden(m, t)) and not close(two, one)
    # the reference's sliding layers are causal: reading them two-way as well gives another answer
    with torch.no_grad():
        both = m.model(input_ids=torch.tensor([t]), attention_mask={
            k: torch.ones(1, 1, len(t), len(t), dtype=torch.bool) for k in ("full_attention", "sliding_attention")})
    assert not close(two, both.last_hidden_state[0, -1])


def test_one_way_unchanged():
    m = tiny("31b")
    groups = groups_of()
    a = Gemma4Forward(m).hidden(groups)
    b = Gemma4Forward(m, two_way=None).hidden(groups)
    assert all(torch.equal(x, y) for ga, gb in zip(a, b) for x, y in zip(ga, gb))


def test_eager_backend_reads_basal_json(tmp_path, monkeypatch):
    tiny("e4b").save_pretrained(tmp_path)
    tok = type("Tok", (), {"pad_token": "<pad>", "eos_token": "<eos>", "pad_token_id": 0})
    monkeypatch.setattr(engine.AutoTokenizer, "from_pretrained", lambda *_a, **_k: tok())
    assert EagerBackend(tmp_path, "float32", device="cpu").g4.two_way is None
    (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "two_way": True}))
    assert EagerBackend(tmp_path, "float32", device="cpu").g4.two_way == TWO_WAY
    with pytest.raises(SystemExit, match="two-way"):
        EagerBackend(tmp_path, "float32", device="cpu", forward="hf")


def test_server_refusals():
    ap = add_engine_args(argparse.ArgumentParser())
    a = ap.parse_args([])
    assert a.soam is None  # resolved by the server: on, off for a two-way model
    assert two_way_refused("eager", a) is None
    assert "--soam on" in two_way_refused("eager", ap.parse_args(["--soam", "on"]))
    assert "state" in two_way_refused("eager", ap.parse_args(["--state-cache-gb", "4"]))
    assert two_way_refused("graph", ap.parse_args(["--state-cache-gb", "4"])) is None  # the states read one way
    assert "--prefix-cache" in two_way_refused("graph", ap.parse_args(["--prefix-cache", "on"]))
    assert two_way_refused("graph", a) is None  # the graph engine reads two-way since 2.5
    assert "--mode eager, fast" in two_way_refused("exit", a)
    assert "--mode eager, fast" in two_way_refused("vllm", a)
    assert "--long-lane" in two_way_refused("graph", ap.parse_args(["--long-lane", "on"]))
    assert "forward" in two_way_refused("eager", ap.parse_args(["--eager-forward", "hf"]))
    for kind in ("eager", "graph"):
        assert "--reread" in two_way_refused(kind, ap.parse_args(["--reread", "0.7"]))
    entry = models_payload("m", "eager", {}, two_way=TWO_WAY)["models"][0]
    assert entry["two_way"] == TWO_WAY
    assert "two_way" not in models_payload("m", "eager", {})["models"][0]


# -- the CUDA graph engine (GraphBackend over gemma4_graph.Gemma4Graph) ------------------------------------------------

def graph_stub(m, caps):
    """test_gemma4_graph's Stub (no loading, no CUDA graphs: every prompt is longer than its largest graph and runs the
    uncompiled plain forward) of a two-way model."""
    from test_gemma4_graph import Stub
    be = Stub(m)
    be.two_way, be.shared = caps, False
    return be


def test_graph_engine_reads_two_way():
    """The graph engine's plain rows of a two-way model equal transformers' forward with the two-way masks where a
    prompt is within the limits, and the one-way forward elsewhere (a prompt over max_prompt; a request over
    max_record); the global layers take the math kernel."""
    from test_gemma4_graph import tiny as gtiny
    m = gtiny("e4b", torch.float32)
    caps = {"max_prompt": 12, "max_record": 30}
    be = graph_stub(m, caps)
    g = torch.Generator().manual_seed(3)
    r = lambda n: torch.randint(1, 60, (n,), generator=g).tolist()  # noqa: E731
    state = r(8)
    groups = [([state + [20, 21], state + [22, 23, 24]], [[7, 8], [9, 10]]),  # record 13: both two-way
              ([r(14)], [[7, 8]]),                                             # over max_prompt: one way
              ([state + [30 + q] for q in range(5)] + [state + r(6)], [[7, 8]] * 6)]  # record 8 + 5 + 6 = 19:
    # two-way, except the 14-token prompt (over max_prompt)
    big = [state + [40 + q, 41] for q in range(12)]                            # record 8 + 24 = 32 > 30: one way
    groups.append((big, [[7, 8]] * 12))
    got = be.run_shared(groups)
    for (toks, lids), res in zip(groups, got):
        tw = [len(t) <= 12 for t in toks] if toks is not big else [False] * len(toks)
        for t, ids, p, two in zip(toks, lids, res, tw):
            with torch.no_grad():
                kw = {"attention_mask": ref_masks_g(m, len(t))} if two else {}
                lp = torch.log_softmax(m(input_ids=torch.tensor([t]), **kw).logits[0, -1].float(), -1)
            want = torch.softmax(lp[ids], -1)
            assert torch.allclose(torch.tensor(p), want, atol=1e-5), (len(t), two)


def test_graph_engine_shares_the_state_of_prompts_read_one_way():
    """A two-way model's prompts read one way (here: requests over max_record) share their state: one trie per request
    (pass 1 over the state once, pass 2 over every question), each readout still transformers' one-way forward of its
    prompt. Without a key / value buffer (a served two-way model) every root runs alone into fresh buffers, a root
    within the graphs' lengths too."""
    from test_gemma4_graph import tiny as gtiny
    m = gtiny("e4b", torch.float32)
    be = graph_stub(m, {"max_prompt": 12, "max_record": 30})
    g = torch.Generator().manual_seed(3)
    r = lambda n: torch.randint(1, 40, (n,), generator=g).tolist()  # noqa: E731
    groups = [([state + [40 + q, 41] for q in range(12)], [[7, 8]] * 12) for state in (r(8), r(8))]  # 8 + 24 > 30

    def check(got):
        for (toks, lids), res in zip(groups, got, strict=True):  # (every group and readout back)
            for t, ids, p in zip(toks, lids, res, strict=True):
                with torch.no_grad():
                    lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
                assert torch.allclose(torch.tensor(p), torch.softmax(lp[ids], -1), atol=1e-5), t
    units = be._units(groups)
    assert [(u[2], len(u[1]), len(u[0][4])) for u in units] == [(0, 12, 13), (1, 12, 13)]  # a root and 12 branches
    check(be.run_shared(groups))
    be._kv, be.PLAIN_LENS = None, [64]
    be.LENS = be.PLAIN_LENS
    assert be._forwards(be._units(groups)) == [([0], "tree"), ([1], "tree")]
    check(be.run_shared(groups))


def test_warm_up_reads_its_branched_request_one_way(monkeypatch):
    """warm() of a two-way model: its branched request has a root over max_prompt whatever the grid (here the longest
    graph + 64 would be within the limits), so it is read one way and sets up the trie path at start-up."""
    from test_gemma4_graph import tiny as gtiny
    be = graph_stub(gtiny("e4b", torch.float32), {"max_prompt": 100, "max_record": 300})
    be._kv, be.PLAIN_LENS, be.LENS = None, [8, 16], [8]
    calls = []
    for name in ("_graph", "_capture_deferred", "_cold_line"):  # (no CUDA graphs here)
        monkeypatch.setattr(be, name, lambda *a: None)
    monkeypatch.setattr(be, "run_shared", lambda groups, *a, **k: calls.append(groups))
    be.warm()
    branched = [g for g in calls[0] if len(g[0]) == 2]
    assert [(len(u[1]), len(u[0][4])) for u in be._units(branched)] == [(2, 3)]  # one trie: a root, two branches


def test_graph_engine_caches_the_states_of_prompts_read_one_way():
    """--state-cache-gb with a two-way model (no key / value buffer: fresh buffers, roots within the graphs' lengths
    too): the state of a request read one way is computed once and kept, another request over it runs pass 2 only, one
    over a longer state continues it (chunks over the cached keys and values, the sliding layers' window only); a
    request read two-way gets no cache key. Every readout equals transformers' one-way forward of its prompt."""
    from basal.engine import StateCache
    from test_gemma4_graph import tiny as gtiny
    m = gtiny("e4b", torch.float32)
    be = graph_stub(m, {"max_prompt": 12, "max_record": 30})
    be._kv, be.PLAIN_LENS, be.CHUNK, be.gemma.MARGIN = None, [64], 5, 0
    be.LENS = be.PLAIN_LENS
    be.state_cache = StateCache(1 << 30)
    be.state_cache.BLOCK = 4
    g = torch.Generator().manual_seed(4)
    r = lambda n: torch.randint(1, 40, (n,), generator=g).tolist()  # noqa: E731
    state, more = r(14), r(7)
    for toks, cut in (([state + [40 + q, 41] for q in range(2)], 14),  # over max_prompt: computed and kept
                      ([state + [50 + q, 51, 52] for q in range(3)], 14),  # the same state: from the cache
                      ([state + more + [40 + q, 41] for q in range(2)], 21)):  # a longer one: continued
        lids = [[7, 8]] * len(toks)
        for t, ids, p in zip(toks, lids, be.run_shared([(toks, lids, cut)])[0], strict=True):  # (every readout back)
            with torch.no_grad():
                lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
            assert torch.allclose(torch.tensor(p), torch.softmax(lp[ids], -1), atol=1e-5), (cut, t)
    s = be.state_cache.stats()
    assert s["entries"] == 1 and s["hits"] == 1 and s["prefix_hits"] == 1  # (the longer state replaced it)
    two = ([state[:4] + [40 + q] for q in range(2)], [[7, 8]] * 2, 4)  # read two-way
    assert be._cache_keys([two], be._units([two]))[0] == [None, None]


def ref_masks_g(m, n):
    i = torch.arange(n)
    causal = i[None] <= i[:, None]
    return {"full_attention": torch.ones(1, 1, n, n, dtype=torch.bool),
            "sliding_attention": (causal & (i[:, None] - i[None] < m.config.sliding_window))[None, None]}


def test_graph_two_way_needs_math_or_flex_in_global_layers():
    """Two-way rows take a mask in the global layers: the math kernel's, or flex's block mask (test_prefix_graph);
    the causal-only kernels are refused."""
    from test_gemma4_graph import tiny as gtiny
    from basal.gemma4_graph import Gemma4Graph
    gg = Gemma4Graph(gtiny("e4b", torch.float32))
    gg.kernels = {"sliding_attention": "math", "full_attention": "fa3"}
    ids = torch.tensor([[1, 2, 3, 4]])
    with pytest.raises(ValueError, match="math or flex kernel in the global layers"):
        gg.forward(ids, ro=torch.tensor([[3]]), compiled=False, twl=torch.tensor([3]))


def test_graph_two_way_refusals(tmp_path):
    from basal.engine import graph_two_way_refused
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    assert "Gemma 4 and Llama models only" in graph_two_way_refused(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral", "sliding_window": 4096}))
    assert "Gemma 4 and Llama models only" in graph_two_way_refused(tmp_path, llama_graph="on")
    # a Llama model (basal-3.0, Bielik): in the LlamaGraph forward only (--llama-graph on, 3.0.1)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert "--llama-graph on" in graph_two_way_refused(tmp_path)
    assert graph_two_way_refused(tmp_path, llama_graph="on") is None
    why = graph_two_way_refused(tmp_path, state_cache_gb=1, prefix=True, llama_graph="on")
    assert why.startswith("--prefix-cache on:")  # (--state-cache-gb: the states of the prompts read one way)
    assert graph_two_way_refused(tmp_path, state_cache_gb=1, llama_graph="on") is None
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4_text"}))
    assert graph_two_way_refused(tmp_path) is None
    assert graph_two_way_refused(tmp_path, state_cache_gb=1, batches="compact").startswith("--batches compact:")
    (tmp_path / "varloop.json").write_text("{}")  # a VarLoop model keeps no state cache
    assert "VarLoop" in graph_two_way_refused(tmp_path, state_cache_gb=1)
    (tmp_path / "varloop.json").unlink()
    assert "--global-attn triton" in graph_two_way_refused(tmp_path, global_attn="triton")
    assert graph_two_way_refused(tmp_path, global_attn="flex") is None


def padded_masks(m, valid):
    """The per-layer-type masks of a left-padded batch (valid [B, S]) as a fine-tuning run passes them to transformers:
    causal over the real tokens with the window in the sliding layers, every real token in the global layers; a padding
    query sees itself only."""
    i = torch.arange(valid.shape[1])
    d = i[:, None] - i[None, :]
    causal = ((d >= 0)[None] & valid[:, None, :]) | (d == 0)[None]
    return {"sliding_attention": (causal & (d < m.config.sliding_window)[None])[:, None],
            "full_attention": (valid[:, None, :] | (d == 0)[None])[:, None]}


def padded_hidden(m, prompts):
    """Final hidden states at each prompt's last token of one left-padded batch read two-way."""
    S = max(map(len, prompts))
    ids = torch.tensor([[0] * (S - len(t)) + t for t in prompts])
    valid = torch.tensor([[False] * (S - len(t)) + [True] * len(t) for t in prompts])
    pos = (valid.long().cumsum(1) - 1).clamp_min(0)
    with torch.no_grad():
        out = m.model(input_ids=ids, attention_mask=padded_masks(m, valid), position_ids=pos)
    return out.last_hidden_state[:, -1]


def test_two_way_dense_31b_layout():
    """The dense 31B layout (keys = values, 512-wide global heads with partial rotary, one global KV head, no per-layer
    inputs): prompts shorter and longer than the window read two-way by the eager forward equal one left-padded batch
    read with the per-layer-type masks."""
    from test_gemma4 import text_config
    from transformers import Gemma4ForCausalLM
    torch.manual_seed(0)
    m = Gemma4ForCausalLM(text_config(**{**CONFIGS["31b"], "global_head_dim": 512, "num_global_key_value_heads": 1})).eval()
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(30.0)
    W = m.config.sliding_window
    g = torch.Generator().manual_seed(4)
    prompts = [torch.randint(1, 56, (n,), generator=g).tolist() for n in (5, W - 1, W, W + 1, 2 * W + 3, 40)]
    ref = padded_hidden(m, prompts)
    for answer_rows in (True, False):
        hs = Gemma4Forward(m, answer_rows=answer_rows, two_way=CAPS).hidden([[t] for t in prompts])
        for t, h, r in zip(prompts, hs, ref):
            assert close(h[0], r), (len(t), answer_rows)
    one = Gemma4Forward(m).hidden([[prompts[-1]]])[0][0]
    assert not close(one, ref[-1])  # the global layers read both ways


def test_graph_engine_reads_two_way_dense_31b_layout():
    """The graph engine's two-way plain rows on the dense 31B layout (keys = values, one global KV head; window 5)
    equal one left-padded batch read with the per-layer-type masks, prompts shorter and longer than the window."""
    from test_gemma4_graph import tiny as gtiny
    m = gtiny("31b", torch.float32)
    be = graph_stub(m, {"max_prompt": 64, "max_record": 256})
    g = torch.Generator().manual_seed(5)
    prompts = [torch.randint(1, 60, (n,), generator=g).tolist() for n in (5, 6, 9, 17, 31)]
    lids = [7, 8, 9]
    got = be.run_shared([([t], [lids]) for t in prompts])
    with torch.no_grad():
        logits = m.lm_head(padded_hidden(m, prompts))
        logits = torch.tanh(logits / m.config.final_logit_softcapping) * m.config.final_logit_softcapping
    for t, res, lg in zip(prompts, got, logits):
        assert torch.allclose(torch.tensor(res[0]), torch.softmax(lg[lids].float(), -1), atol=1e-5), len(t)
    with torch.no_grad():  # the global layers read both ways: one way gives other answers
        one = m(input_ids=torch.tensor([prompts[-1]])).logits[0, -1, lids].float()
    assert not torch.allclose(torch.tensor(got[-1][0]), torch.softmax(one, -1), atol=1e-3)
