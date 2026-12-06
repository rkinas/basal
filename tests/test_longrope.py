"""RoPE whose frequencies depend on the call's length. longrope (Phi-3 style): transformers reads a prompt with its
short factors up to original_max_position_embeddings and with its long ones past it, chosen in each call by the call's
last position. The eager engine reads such a model as one transformers forward of each prompt alone (one prompt per
call, a long prompt's parts with the factors of its whole length); every engine that would read a prompt with the
factors of another length refuses it before any weights load. Dynamic NTK: its base changes only past
max_position_embeddings, which no prompt reaches; the engines that pad rows past it keep the starting frequencies."""
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import basal.server as server_module
from basal import engine, gdn_graph
from basal.engine import EagerBackend, GGUFBackend, MLXBackend, MPSBackend, fix_dynamic_rope, rope_length_refused
from basal.server import Server, parser

LONGROPE = {"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 8,
            "short_factor": [1.0] * 8, "long_factor": [4.0] * 8}
DYNAMIC = {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 4.0}


def longrope_llama(path, rope=LONGROPE):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=64, tie_word_embeddings=False,
                      rope_parameters=dict(rope))
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(8.0)  # peaky attention, so that the rotary frequencies matter
    m.save_pretrained(path)
    return m


def alone(m, toks, lids):
    """The reference: one transformers forward of each prompt alone, the letters' probabilities."""
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
            out.append(torch.softmax(lp[ids], -1))
    return out


@pytest.fixture
def tok(monkeypatch):
    t = SimpleNamespace(pad_token="<pad>", eos_token="</s>", pad_token_id=0)  # (token ids in, no tokenizer files)
    monkeypatch.setattr(engine.AutoTokenizer, "from_pretrained", lambda *a, **k: t)


def test_eager_reads_each_prompt_as_one_forward_alone(tmp_path, tok):
    """Prompts below, at and past the original limit (8) in one call: they were one batch, read with the long factors
    of its longest prompt (a 5-token prompt beside a 20-token one moved). Long prompts in parts (CHUNK 4 here): each
    part read with the factors of its own last position, the short ones for the first parts of a 20-token prompt."""
    m = longrope_llama(tmp_path)
    be = EagerBackend(str(tmp_path), "float32", device="cpu")
    assert be.rope_limit == 8
    g = torch.Generator().manual_seed(1)
    toks = [torch.randint(1, 64, (n,), generator=g).tolist() for n in (5, 8, 9, 20, 7)]
    lids = [[3, 4, 5, 6]] * len(toks)
    ref = alone(m, toks, lids)
    got = be.run(toks, lids)
    for r, x in zip(ref, got):
        assert torch.allclose(torch.as_tensor(x).float(), r, atol=1e-6), (r, x)
    be.CHUNK = 4  # (all but the shortest in parts)
    got = be.run(toks, lids)
    for r, x in zip(ref, got):
        assert torch.allclose(torch.as_tensor(x).float(), r, atol=1e-5), (r, x)
    rotary = m.model.rotary_emb
    assert be.model.model.rotary_emb.rope_type == "longrope" and rotary.rope_type == "longrope"  # (restored)


@pytest.mark.parametrize("rope", [{"rope_type": "default", "rope_theta": 10000.0},
                                  dict(LONGROPE, original_max_position_embeddings=64)])
def test_eager_batches_as_before_without_a_switching_longrope(tmp_path, tok, rope):
    """Other RoPE types, and longrope that never passes its limit within the context: batched as before."""
    longrope_llama(tmp_path, rope)
    assert EagerBackend(str(tmp_path), "float32", device="cpu").rope_limit is None


def folder(path, rope=LONGROPE, model_type="llama", looped=False):
    path.mkdir(parents=True, exist_ok=True)
    cfg = {"model_type": model_type, "hidden_size": 64, "num_attention_heads": 4, "max_position_embeddings": 64,
           "rope_parameters": rope}
    (path / "config.json").write_text(json.dumps(cfg if model_type != "gemma4" else {"model_type": "gemma4",
                                                                                     "text_config": cfg}))
    if looped:
        (path / "varloop.json").write_text("{}")
    return path


def no_load(monkeypatch):
    monkeypatch.setattr(engine.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: pytest.fail("loaded"))


def test_engines_that_read_another_length_refuse_before_loading(tmp_path, monkeypatch):
    """mps (packed rows of one transformers call), mlx (mlx-lm's long factors for every prompt), gguf (llama.cpp's
    choice by its context size), Qwen3.5's graph engine (padded rows) and the eager engine's own looped and Gemma 4
    forwards: refused before anything loads, naming what to use."""
    no_load(monkeypatch)
    md = str(folder(tmp_path / "plain"))
    with pytest.raises(ValueError, match="longrope.*--mode mps reads prompts packed.*serve it with --mode eager"):
        MPSBackend(md, device="cpu")
    with pytest.raises(ValueError, match="longrope.*mlx-lm reads every prompt with the long factors.*--mode eager"):
        MLXBackend(md)
    with pytest.raises(ValueError, match="longrope.*llama.cpp chooses the factors.*--mode eager"):
        GGUFBackend(md, "model.gguf")
    with pytest.raises(ValueError, match="longrope.*the CUDA graph engine.*--mode eager"):
        gdn_graph.GDNGraphBackend(md)
    for looped, kind in ((True, "llama"), (False, "gemma4")):
        own = str(folder(tmp_path / f"{kind}{looped}", model_type=kind, looped=looped))
        with pytest.raises(ValueError, match="longrope.*own looped and Gemma 4 forwards.*no basal engine reads a looped"):
            EagerBackend(own, device="cpu")
        assert "--mode eager" not in rope_length_refused(own, "graph")


def test_mlx_refuses_longrope_that_transformers_never_switches(tmp_path):
    """mlx-lm's SuScaledRoPE always rotates with the long factors; transformers reads a model whose original limit is
    its max_position_embeddings with the short ones."""
    md = str(folder(tmp_path, dict(LONGROPE, original_max_position_embeddings=64)))
    assert rope_length_refused(md, "mlx") and rope_length_refused(md, "graph") is None
    assert rope_length_refused(md, "mps") is None and rope_length_refused(md, "eager") is None


class Downloaded(Exception):
    pass


@pytest.mark.parametrize("mode, refused", [("fast", True), ("mps", True), ("mlx", True), ("eager", False)])
def test_basal_serve_refuses_before_the_download(monkeypatch, tmp_path, mode, refused):
    md = folder(tmp_path / "m")

    def resolve(name, revision=None, metadata_only=False):
        if not metadata_only:
            raise Downloaded(name)
        return str(md)
    monkeypatch.setattr(server_module, "resolve", resolve)
    args = parser().parse_args(["--model", "Org/phi-style", "--mode", mode])
    if refused:
        with pytest.raises(SystemExit, match="Org/phi-style: .*longrope rotary embeddings.*--mode eager"):
            Server(args)
    else:
        with pytest.raises((Downloaded, SystemExit)) as e:  # (past the check: the download, or what is missing here)
            Server(args)
        assert "longrope" not in str(e.value)


def test_rows_padded_past_the_context_keep_dynamic_ntk_at_its_start(tmp_path, tok):
    """mps packs a request into rows padded to the longest of the call: a 68-token unit (a 56-token state, two
    questions) beside a 5-token prompt padded the short row with positions past max_position_embeddings (64), and
    transformers recomputed dynamic NTK's frequencies for every row of the call (and kept them). The engines that pad
    (graph, exit, mps, Qwen3.5's) keep the starting frequencies now, which one forward of any prompt alone reads. The
    eager engine's positions never pass a prompt's own: the same answers, unchanged."""
    m = longrope_llama(tmp_path, DYNAMIC)
    g = torch.Generator().manual_seed(2)
    state = torch.randint(1, 64, (56,), generator=g).tolist()
    q1, q2 = torch.randint(1, 64, (6,), generator=g).tolist(), torch.randint(1, 64, (6,), generator=g).tolist()
    short = torch.randint(1, 64, (5,), generator=g).tolist()
    groups = [([state + q1, state + q2], [[3, 4, 5]] * 2), ([short], [[3, 4, 5]])]
    ref = [alone(m, *grp) for grp in groups]
    for be in (MPSBackend(str(tmp_path), "float32", device="cpu"), EagerBackend(str(tmp_path), "float32", device="cpu")):
        for got, want in zip(be.run_shared(groups), ref):
            for x, r in zip(got, want):
                assert torch.allclose(torch.as_tensor(x).float(), r, atol=1e-6), (type(be).__name__, x, r)


def test_only_dynamic_ntk_is_fixed(tmp_path):
    """fix_dynamic_rope changes the rotary module of a dynamic NTK model only; a 6-token prompt then reads the same
    alone and padded past the context."""
    for rope, n in ((DYNAMIC, 1), ({"rope_type": "default", "rope_theta": 10000.0}, 0), (LONGROPE, 0)):
        m = longrope_llama(tmp_path / rope["rope_type"], rope)
        assert fix_dynamic_rope(m) == n
    ids = torch.randint(1, 64, (1, 6))
    padded = torch.cat([ids, torch.zeros(1, 70, dtype=torch.long)], 1)  # (positions to 75, past 64)
    m = longrope_llama(tmp_path / "again", DYNAMIC)
    fix_dynamic_rope(m)
    with torch.no_grad():
        a = m.model(input_ids=ids, use_cache=False).last_hidden_state
        b = m.model(input_ids=padded, use_cache=False).last_hidden_state[:, :6]
        c = longrope_llama(tmp_path / "fresh", DYNAMIC).model(input_ids=ids, use_cache=False).last_hidden_state
    assert torch.allclose(a, b, atol=1e-6) and torch.equal(a, c)
