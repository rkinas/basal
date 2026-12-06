"""The CUDA graph engine's paths beside its graphs, on the CPU with the real forwards and stubbed set-up: a looped
Gemma 4 model's chunked and long roots, the long lane with LlamaGraph, and the paths each forward does not take."""
from types import SimpleNamespace

import pytest
import torch

from basal.engine import GraphBackend, _Rows
from basal.llama_graph import LlamaGraph
from basal.varloop_graph import VarLoopGemma4Graph
from test_llama_graph import make_bielik
from test_varloop import _save_varloop_gemma4_files


def _stub(model, eng, **kw):
    """A GraphBackend over `eng` without its __init__: tiny grids, so a short root counts as beyond the largest graph."""
    be = GraphBackend.__new__(GraphBackend)
    be.model, be.tok, be.dev = model, SimpleNamespace(pad_token_id=0), torch.device("cpu")
    be.llama = be.gemma = be.lean = be.varloop_graph = None
    be.graphs, be._staging, be.prefix, be.shared = {}, None, False, True
    be.two_way = be.pb = be.state_cache = None
    be.PLAIN_LENS = be.LENS = be.SUFFIX_LENS = (4,)
    be.TREE_ROWS = be.BATCHES = (1,)
    be.SUFFIX, be.one_forward, be.CHUNK = 4, 1 << 30, 4
    be.kv_shapes = list(eng.kv_shapes)
    be.fwd, be.fwd_sfx = eng.forward, eng.forward_suffix
    for k, v in kw.items():
        setattr(be, k, v)
    return be


def _looped_gemma(tmp_path):
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    vg = VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    return _stub(model, vg, varloop_graph=vg, flex=False), vg


def _alone(vg, t):
    """The looped forward of one prompt alone, read at its last token."""
    return vg.forward(torch.tensor([t]), ro=torch.tensor([[len(t) - 1]]))[0, 0]


def test_looped_gemma_chunks_and_long_roots_run_the_loop(tmp_path):
    """A looped Gemma 4 model without V6/V7 controllers keeps prefix sharing and the state cache. A state prefilled in
    chunks (_continue), a state continued from its cached first tokens, and a shared root beyond the largest graph
    (_tree_hidden pass 1, then pass 2) run its looped forward: in 3.0.5 _forward / _forward_suffix ran the base model
    without the loop there (a stub base model raises)."""
    be, vg = _looped_gemma(tmp_path)
    toks = torch.randint(3, 120, (14,), generator=torch.Generator().manual_seed(5)).tolist()
    ref = _alone(vg, toks)
    _, h = be._continue(toks)
    assert torch.allclose(h, ref, atol=1e-5), (h - ref).abs().max()
    kv6, _ = be._continue(toks[:6])
    _, h2 = be._continue(toks, prefix=kv6, m=6)
    assert torch.allclose(h2, ref, atol=1e-5), (h2 - ref).abs().max()
    root = toks[:9]
    prompts = [root + [40, 41, 42], root + [50, 51], root + [60, 61, 62, 63]]
    got = be._tree_hidden([_Rows(GraphBackend._pack(prompts))], [0])
    for g, p in zip(got, prompts):
        want = _alone(vg, p)
        assert torch.allclose(g, want, atol=1e-5), (g - want).abs().max()


def _llama_backend():
    m = make_bielik("mini")
    lg = LlamaGraph(m, compile=False, merge=True)
    return _stub(m, lg, llama=lg, flex=True), m


def test_long_lane_runs_a_branched_unit_with_llama_graph():
    """The long lane (run_long -> _long_hidden) with LlamaGraph (--llama-graph on): pass 2 takes a TreeMask, as in
    _continue. In 3.0.5 it built a dense mask, which LlamaGraph.forward_suffix refuses: --long-lane on failed the
    request, the default auto turned the long lane off for the rest of the process."""
    be, m = _llama_backend()
    root = torch.randint(3, 61, (9,), generator=torch.Generator().manual_seed(3)).tolist()
    prompts = [root + [40, 41, 42], root + [50, 51], root + [60, 61, 62, 63]]
    got = be._long_hidden(_Rows(GraphBackend._pack(prompts)), between=lambda i: None)
    with torch.no_grad():
        for g, p in zip(got, prompts):
            want = m.model(input_ids=torch.tensor([p])).last_hidden_state[0, -1]
            assert torch.allclose(g, want, atol=1e-5), (g - want).abs().max()


def test_no_cascade_with_llama_graph_or_a_looped_model(monkeypatch, tmp_path):
    """The cascade (_forward_cascade) is the transformers forward with basal's attention, which LlamaGraph and the
    looped graphs do not install: with them it dropped the roots' keys / values (the long lane, 1024+ tokens below the
    root). Its gate now says no for them, and still yes for the transformers Llama forward."""
    from basal import engine
    monkeypatch.setattr(engine, "torch_varlen_available", lambda dt: None)
    be, m = _llama_backend()
    be.dev = torch.device("cuda")  # (the gate's question only: nothing runs)
    assert be._cascade_why is not None and "LlamaGraph" in be._cascade_why
    plain = _stub(m, be.llama, dev=torch.device("cuda"))
    assert plain._cascade_why is None
    looped, _ = _looped_gemma(tmp_path)
    looped.dev = torch.device("cuda")
    assert looped._cascade_why is not None


def test_the_long_lane_leaves_looped_models_out(tmp_path):
    """A looped model has no long lane: its Gemma 4 forward does not give the GPU back between layers (and ran the
    base model there in 3.0.5), and its early exit is the main lane's only. --long-lane on is refused at start-up,
    auto / eager leave the lane out and the ready line says why; run_long itself refuses."""
    from basal.server import Server, long_lane_note, parser
    looped, _ = _looped_gemma(tmp_path)
    assert looped.long_lane_refused == "a looped model (varloop.json)"
    with pytest.raises(ValueError, match="looped"):
        looped.run_long([([[1, 2, 3]], [[4, 5]])])
    be, _ = _llama_backend()
    assert be.long_lane_refused is None
    srv = object.__new__(Server)
    srv.two_way, srv.gdn_graph, srv.backend = None, False, looped
    with pytest.raises(SystemExit, match="looped"):
        srv.long_lane_setup("graph", parser().parse_args(["--long-lane", "on"]))
    srv.long_lane_setup("graph", parser().parse_args([]))
    assert srv.long_tokens is None and long_lane_note(srv) == " no long lane (a looped model (varloop.json))"
    srv.backend = be
    srv.long_lane_setup("graph", parser().parse_args([]))
    assert srv.long_tokens is not None


def test_pass2_padding_near_the_context_limit_stays_in_the_rope_table():
    """Pass 2 pads its rows to a multiple of SUFFIX; the padding's positions continued past the last real one, so a
    request within that distance of the context limit (accepted by the server's context check) indexed past
    LlamaGraph's RoPE table: IndexError on the CPU, a device-side assert on CUDA. They are clamped to the table now;
    the padding is masked, so the real rows are the same bit for bit as with a table long enough for the old
    positions."""
    be, m = _llama_backend()
    be.SUFFIX = 32
    limit = m.config.max_position_embeddings  # 256
    root = torch.randint(3, 61, (limit - 14,), generator=torch.Generator().manual_seed(4)).tolist()
    prompts = [root + [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53], root + [50, 51]]
    assert max(map(len, prompts)) == limit
    packs = [_Rows(GraphBackend._pack(prompts))]
    got = be._tree_hidden(packs, [0])
    with torch.no_grad():
        for g, p in zip(got, prompts):
            want = m.model(input_ids=torch.tensor([p])).last_hidden_state[0, -1]
            assert torch.allclose(g, want, atol=1e-4), (g - want).abs().max()
    lg = be.llama
    cos, sin = lg.cos, lg.sin
    lg.cos, lg.sin = torch.cat([cos, cos[:64]]), torch.cat([sin, sin[:64]])  # rows for the old padding positions
    be._max_pos = limit + 64
    assert torch.equal(be._tree_hidden(packs, [0]), got)


def test_a_lane_keeps_its_backends_one_forward():
    """--lanes N (experimental): every lane prefills a long state the way its backend does. A lane's warm-up computed
    one_forward again from the memory left after the other lanes' graphs, so the same long state ran as one forward
    in one lane and in chunks in another, and its answers depended on the lane."""
    from test_engine import tiny
    from test_engine16 import Stub
    be = Stub(tiny())
    left = iter([500, 300])  # the free memory shrinks with every lane's graphs
    be._one_forward_tokens = lambda: next(left)
    be.warm()
    assert be.one_forward == 500
    new = be._lane_copy()
    new.warm()
    assert new.one_forward == 500


@pytest.mark.parametrize("d, ok", [(64, True), (128, True), (96, False), (80, False), (48, False)])
def test_llama_graph_head_sizes_are_checked_before_the_weights(tmp_path, d, ok):
    """LlamaGraph's Triton attention tiles head sizes 16 / 32 / 64 / 128 only; a Llama model with another (96, 80, 48,
    112: multiples of 16 the old check let through) failed to compile at its first forward. --llama-graph on and a
    looped Llama model (its graph shares those kernels) are refused from config.json now, naming what serves it."""
    import json
    from basal.engine import graph_options
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 8 * d,
                                                      "num_attention_heads": 8}))
    graph_options(str(tmp_path))  # (the transformers forward takes any head size)
    if ok:
        graph_options(str(tmp_path), llama_graph="on")
    else:
        with pytest.raises(ValueError, match=f"head size {d}.*--llama-graph off"):
            graph_options(str(tmp_path), llama_graph="on")
    (tmp_path / "varloop.json").write_text("{}")
    if ok:
        graph_options(str(tmp_path))
    else:
        with pytest.raises(ValueError, match=f"looped Llama model with head size {d}.*--mode eager"):
            graph_options(str(tmp_path))


def test_an_empty_prompt_is_refused_by_name():
    """An empty token list (a library call; basal-serve's prompts always hold their template's tokens) raised an
    IndexError inside the prefix trie; it is a ValueError that says what is wrong now."""
    with pytest.raises(ValueError, match="empty prompt"):
        GraphBackend._pack([[1, 2, 3], []])
    assert GraphBackend._pack([[1, 2, 3]])[0] == [1, 2, 3]


def test_compact_rows_are_refused_for_a_looped_gemma_model(tmp_path):
    """--batches compact with a looped Gemma 4 model ran rows padded to graph lengths without a word (its graph has
    no compact rows); it is refused before any weights load. LlamaGraph's rows, looped or not, are flat (prompts back
    to back) whatever --batches says."""
    import json

    from basal.engine import graph_options
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": {"hidden_size": 64}}))
    (tmp_path / "varloop.json").write_text("{}")
    graph_options(str(tmp_path), batches="auto")
    with pytest.raises(ValueError, match="--batches compact: a looped Gemma 4 model.*--batches auto or default"):
        graph_options(str(tmp_path), batches="compact")


def test_block_fp8_and_int8_refusals_name_every_engine_that_serves_them(tmp_path, monkeypatch):
    """Block FP8 and int8 at load time serve basal-omni, looped models and Llama models with --llama-graph on; their
    refusals for other models said basal-omni only (from before LlamaGraph took them) and named nothing to use."""
    import json

    from basal import engine, int8block
    monkeypatch.setattr(engine, "fp8_refused", lambda: None)
    monkeypatch.setattr(int8block, "int8_refused", lambda: None)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 2048,
                                                      "num_attention_heads": 16}))
    with pytest.raises(ValueError, match="--llama-graph on only; leave --fp8-scaling at auto"):
        engine.graph_options(str(tmp_path), quant="fp8", fp8_scaling="block")
    with pytest.raises(ValueError, match="--llama-graph on; serve this one with --mode fast"):
        engine.graph_options(str(tmp_path), quant="int8")
    engine.graph_options(str(tmp_path), quant="fp8", fp8_scaling="block", llama_graph="on")
