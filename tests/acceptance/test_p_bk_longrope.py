"""LongRoPE checkpoints on the Llama graph paths (LlamaGraph, the lean layer function, the looped Llama graph).

LongRoPE switches its rotary factors when a sequence is longer than the original context
(original_max_position_embeddings): transformers recomputes them per forward. A path that takes one snapshot of
inv_freq at start-up and builds a single table reads every long prompt with the short-context frequencies.

Each path must either refuse such a checkpoint at start-up (graph_options, its capability check or its constructor),
or read every logical sequence as transformers reads that sequence alone: just below, at and above the boundary, alone,
in a mixed-length batch, and as a continuation of a cached shorter state.

Fixture: a two-layer Llama, original context 8 tokens, prompts of 6, 8, 9 and 18 tokens.
"""
import copy
import json
import re

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal.engine import GraphBackend, graph_options
from basal.lean import Lean, supports
from basal.llama_graph import LlamaGraph, flat_plan
from basal.varloop import VarLoopForward
from basal.varloop_graph import VarLoopLlamaGraph

ORIGINAL = 8
LENGTHS = (6, 8, 9, 18)  # below, at, just above and well above the original context
ATOL = 1e-4
TOKENS = torch.randint(3, 60, (18,), generator=torch.Generator().manual_seed(7)).tolist()


def longrope(head_dim, max_pos):
    half = head_dim // 2
    return {"rope_type": "longrope", "rope_theta": 10000.0, "factor": max_pos / ORIGINAL,
            "original_max_position_embeddings": ORIGINAL, "short_factor": [1.0] * half,
            "long_factor": [1.0 + 1.5 * i for i in range(half)]}


def peaky(m):
    """Larger query / key weights, so that positions (the rotary table) matter in the hidden states."""
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(4.0)
    return m


def tiny_longrope_llama(path, fmt="rope_parameters"):
    """fmt: how config.json states the RoPE: transformers 5's rope_parameters, or the older rope_scaling with the
    original context at the top level (as LongRoPE checkpoints saved before transformers 5 do)."""
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=64, attention_bias=True,
                      mlp_bias=True, rope_parameters=longrope(16, 64))
    m = peaky(LlamaForCausalLM(cfg).eval())
    m.save_pretrained(path)
    if fmt == "rope_scaling":
        c = json.loads((path / "config.json").read_text(encoding="utf-8"))
        rp = c.pop("rope_parameters")
        c.update(rope_theta=rp["rope_theta"], original_max_position_embeddings=ORIGINAL,
                 rope_scaling={"type": "longrope", "short_factor": rp["short_factor"], "long_factor": rp["long_factor"]})
        (path / "config.json").write_text(json.dumps(c), encoding="utf-8")
        m = LlamaForCausalLM.from_pretrained(path).eval()
    assert m.model.rotary_emb.rope_type == "longrope"
    return m


def refused_at_start(model_dir, **opts):
    """True when the graph engine's start-up check (graph_options: every check that needs no weights) refuses the
    checkpoint because of its RoPE; a refusal for any other reason is an error of this test's fixture."""
    try:
        graph_options(str(model_dir), **opts)
    except ValueError as e:
        assert re.search(r"rope|rotary", str(e), re.I), f"refused for another reason: {e}"
        return True
    return False


def hf_alone(m, toks):
    """transformers' hidden states [L, D] of one sequence read alone (its LongRoPE factors chosen for its length)."""
    with torch.no_grad():
        return m.model(input_ids=torch.tensor([toks]), use_cache=False).last_hidden_state[0]


def worst(got, ref):
    return (got - ref).abs().max().item()


# --------------------------------------------------------------------------------------------------------------------
# LlamaGraph (--llama-graph on)
# --------------------------------------------------------------------------------------------------------------------
def _llama_graph_or_refused(tmp_path, fmt="rope_parameters"):
    m = tiny_longrope_llama(tmp_path, fmt)
    if refused_at_start(tmp_path, llama_graph="on"):
        return m, None
    try:
        return m, LlamaGraph(m, compile=False, merge=True)
    except (ValueError, NotImplementedError):  # the constructor refuses the checkpoint: a start-up rejection
        return m, None


@pytest.mark.parametrize("fmt", ["rope_parameters", "rope_scaling"])
def test_p_h07__llama_graph_reads_each_length_as_transformers_or_refuses(tmp_path, fmt):
    m, g = _llama_graph_or_refused(tmp_path, fmt)
    if g is None:
        return
    errs = {}
    for n in LENGTHS:  # graph built at start-up (fresh model), then each prompt read alone
        errs[n] = worst(g.forward(torch.tensor([TOKENS[:n]]), compiled=False)[0], hf_alone(m, TOKENS[:n]))
    assert all(e < ATOL for e in errs.values()), f"max |graph - transformers| per prompt length: {errs}"


def test_p_h07__llama_graph_mixed_length_batch_reads_each_row_alone_or_refuses(tmp_path):
    m, g = _llama_graph_or_refused(tmp_path)
    if g is None:
        return
    short, long_ = TOKENS[:6], TOKENS[:18]
    errs = {}
    for rows in ((short, long_), (long_, short)):  # padded batch of one short and one long prompt, both orders
        ids = torch.tensor([r + [0] * (18 - len(r)) for r in rows])
        ro = torch.tensor([[len(r) - 1] for r in rows])
        out = g.forward(ids, ro=ro, compiled=False)[:, 0]
        for k, r in enumerate(rows):
            errs[f"padded {len(rows[0])}+{len(rows[1])} row {k}"] = worst(out[k], hf_alone(m, r)[-1])
    # the single-pass flat batch: both prompts back to back in one row
    packs = [GraphBackend._pack([short]), GraphBackend._pack([long_])]
    host, slots = flat_plan(packs, [0, 1], pad_id=0)
    flat = g.forward_flat(*[torch.from_numpy(x) for x in host[:6]], compiled=False)[slots]
    errs["flat short"] = worst(flat[0], hf_alone(m, short)[-1])
    errs["flat long"] = worst(flat[1], hf_alone(m, long_)[-1])
    assert all(e < ATOL for e in errs.values()), f"max |graph - transformers alone|: {errs}"


def test_p_h07__llama_graph_continuation_across_the_boundary_or_refuses(tmp_path):
    """A cached 6-token state continued to 18 tokens (state caching): the 18-token reading of transformers."""
    from tests.test_llama_graph import _continue_cpu_backend
    m, g = _llama_graph_or_refused(tmp_path)
    if g is None:
        return
    be = _continue_cpu_backend(m)  # built before any transformers forward changes the model's rotary buffer
    be.CHUNK = 64
    kv6, _ = be._continue(TOKENS[:6])
    _, h = be._continue(TOKENS, prefix=kv6, m=6)
    ref = hf_alone(m, TOKENS)[-1]
    assert worst(h, ref) < ATOL, f"continued state vs transformers' 18-token read: {worst(h, ref)}"


# --------------------------------------------------------------------------------------------------------------------
# The lean layer function (--lean on)
# --------------------------------------------------------------------------------------------------------------------
def test_p_h07__lean_forward_reads_each_length_as_transformers_or_refuses(tmp_path):
    m = tiny_longrope_llama(tmp_path)
    if refused_at_start(tmp_path, lean=True) or not supports(m):  # (not supported: the transformers forward runs)
        return
    try:
        lean = Lean(m, compile=False)
    except (ValueError, NotImplementedError):
        return
    errs = {}
    for n in LENGTHS:
        errs[f"alone {n}"] = worst(lean.forward(torch.tensor([TOKENS[:n]]))[0], hf_alone(m, TOKENS[:n]))
    short, long_ = TOKENS[:6], TOKENS[:18]
    out = lean.forward(torch.tensor([short + [0] * 12, long_]))  # right-padded mixed batch: causal rows
    errs["mixed short"] = worst(out[0, 5], hf_alone(m, short)[-1])
    errs["mixed long"] = worst(out[1, 17], hf_alone(m, long_)[-1])
    assert all(e < ATOL for e in errs.values()), f"max |lean - transformers alone|: {errs}"


# --------------------------------------------------------------------------------------------------------------------
# The looped Llama graph (VarLoop Llama on the CUDA graph engine)
# --------------------------------------------------------------------------------------------------------------------
def test_p_h07__looped_llama_graph_reads_each_length_as_the_eager_forward_or_refuses(tmp_path):
    """Reference: the eager looped forward (VarLoopForward), which takes transformers' rotary embedding per forward,
    each prompt read alone."""
    from tests import test_varloop as tv
    md, _, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    cfg.pop("rope_scaling", None)
    cfg["rope_parameters"] = longrope(cfg["hidden_size"] // cfg["num_attention_heads"], cfg["max_position_embeddings"])
    (md / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    model = peaky(LlamaForCausalLM.from_pretrained(md).eval())
    assert model.model.rotary_emb.rope_type == "longrope"
    if refused_at_start(md):
        return
    try:
        g = VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=3, compile=False, merge=True)
    except (ValueError, NotImplementedError):
        return
    toks = [t % 128 for t in TOKENS]
    vf = VarLoopForward(model, md, num_passes=3)

    def eager_alone(seq):
        h, _ = vf.forward_batch([seq])
        return h[0]

    errs = {}
    for n in LENGTHS:
        got = g.forward(torch.tensor([toks[:n]]), ro=torch.tensor([[n - 1]]), compiled=False)[0, 0]
        errs[f"alone {n}"] = worst(got, eager_alone(toks[:n]))
    short, long_ = toks[:6], toks[:18]
    out = g.forward(torch.tensor([short + [0] * 12, long_]), ro=torch.tensor([[5], [17]]), compiled=False)[:, 0]
    errs["mixed short"] = worst(out[0], eager_alone(short))
    errs["mixed long"] = worst(out[1], eager_alone(long_))
    assert all(e < ATOL for e in errs.values()), f"max |looped graph - eager alone|: {errs}"

