"""Regression tests for engine, MLX, Metal, TPU, GDN, Strix, and kernel invariants."""
import importlib
import importlib.util
import json
import shutil
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from basal import (
    engine,
    fp8block,
    gdn_graph,
    gemma4,
    gemma4_graph,
    llama_attn,
    llama_graph,
    llama_kernels,
    tpu,
    urlutil,
    varloop,
    varloop_graph,
    varloop_kernels,
)
from basal.engine import (
    EagerBackend,
    GGUFBackend,
    GraphBackend,
    LlamaCppBackend,
    MLXBackend,
    MPSBackend,
    OllamaBackend,
    Refused,
    SGLangBackend,
    VLLMBackend,
    _HTTPLetters,
    graph_options,
    has_sliding_window,
    mlx_activation_refused,
    mlx_config_overrides,
    mlx_sliding_mistral_refused,
    mlx_sliding_window_refused,
)


def _tiny_tok(d, vocab_size=64):
    """Minimal fast BPE tokenizer saved into directory `d`."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
    for i in range(3, vocab_size):
        vocab[f"t{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
    )
    fast.save_pretrained(d)
    return fast


def _hf_probs(model, ids, answer_ids):
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1, answer_ids].float()
    return torch.softmax(logits, -1).tolist()


def _make_qwen(cls, cfg_cls, d, **overrides):
    torch.manual_seed(74)
    kw = dict(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        initializer_range=0.10,
        pad_token_id=0,
        eos_token_id=1,
    )
    if cfg_cls is Qwen3Config:
        kw["head_dim"] = 16
    kw.update(overrides)
    cfg = cfg_cls(**kw)
    m = cls(cfg).eval()
    d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(d)
    _tiny_tok(d, vocab_size=64)
    return m


def _make_gemma4_text(d, *, bidir=None, softcap=None, sliding_window=16):
    torch.manual_seed(17)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        sliding_window=sliding_window,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        final_logit_softcapping=softcap,
        use_bidirectional_attention=bidir,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        m.model.embed_tokens.weight.div_(30.0)
    d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(d)
    _tiny_tok(d, vocab_size=64)
    return m


def _make_llama(d, *, is_causal=None, tie_word_embeddings=False, max_pos=64, attention_bias=False, mlp_bias=False):
    torch.manual_seed(74)
    kw = dict(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=max_pos,
        tie_word_embeddings=tie_word_embeddings,
        initializer_range=0.10,
        attention_bias=attention_bias,
        mlp_bias=mlp_bias,
        pad_token_id=0,
        eos_token_id=1,
    )
    if is_causal is not None:
        kw["is_causal"] = is_causal
    cfg = LlamaConfig(**kw)
    m = LlamaForCausalLM(cfg).eval()
    d.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(d)
    _tiny_tok(d, vocab_size=64)
    return m


def _require_mlx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Apple Silicon Metal")
    return mx


# ---------------------------------------------------------------------------
# 1. Gemma 4 use_bidirectional_attention="all"
# ---------------------------------------------------------------------------


def test_gemma4_bidirectional_all_uses_hf_forward_in_eager_and_refused_in_causal_backends(tmp_path, monkeypatch):
    """Gemma 4 with use_bidirectional_attention='all' runs whole-prompt HF forward in EagerBackend (including past
    CHUNK) and is cleanly refused by Gemma4Forward, Gemma4Graph, GraphBackend, MPSBackend(shared=True), and MLX."""
    md = tmp_path / "g4_bidir_all"
    m = _make_gemma4_text(md, bidir="all", softcap=None, sliding_window=16)

    toks = list(range(1, 25))
    ans = [30, 34]
    ref = _hf_probs(m, toks, ans)

    be = EagerBackend(str(md), dtype="float32", device="cpu")
    assert be.g4 is None
    got = be.run([toks], [ans])[0]
    assert np.allclose(got, ref, atol=1e-5)

    # Past CHUNK: still whole-prompt HF forward, not chunked causal KV reuse.
    monkeypatch.setattr(be, "CHUNK", 8)
    got_long = be.run([toks], [ans])[0]
    assert np.allclose(got_long, ref, atol=1e-5)

    # Direct causal-only wrappers refuse it.
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        gemma4.Gemma4Forward(m)
    assert gemma4_graph.supports(m) is not None
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        gemma4_graph.Gemma4Graph(m)

    # GraphBackend options, shared MPSBackend, and MLXBackend refuse both flat and nested text_config.
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        graph_options(str(md))
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        MPSBackend(str(md), dtype="float32", shared=True, device="cpu")

    nested = tmp_path / "g4_nested_bidir_all"
    nested.mkdir()
    flat_cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    (nested / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "text_config": flat_cfg}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        graph_options(str(nested))
    assert engine.noncausal_refused(nested, "mlx") is not None

    # Control: use_bidirectional_attention="vision" keeps normal Gemma4Forward and Gemma4Graph support.
    vis_dir = tmp_path / "g4_vision"
    m_vis = _make_gemma4_text(vis_dir, bidir="vision", softcap=None, sliding_window=16)
    be_vis = EagerBackend(str(vis_dir), dtype="float32", device="cpu")
    assert be_vis.g4 is not None and be_vis.g4.bidir is True
    assert gemma4_graph.supports(m_vis) is None
    assert engine.noncausal_refused(vis_dir, "mlx") is None


def test_gemma4_bidirectional_all_refused_by_mlx(tmp_path):
    _require_mlx()
    md = tmp_path / "g4_bidir_mlx"
    _make_gemma4_text(md, bidir="all", softcap=None, sliding_window=16)
    with pytest.raises(Refused, match='use_bidirectional_attention="all"'):
        MLXBackend(str(md))


# ---------------------------------------------------------------------------
# 2. MLX Gemma 4 omitted final_logit_softcapping
# ---------------------------------------------------------------------------


def test_mlx_config_overrides_gemma4_omitted_softcap_flat_and_nested():
    """Omitted Gemma 4 final_logit_softcapping gets explicit None override; explicit numeric caps are preserved."""
    assert mlx_config_overrides({"model_type": "gemma4_text"}) == {"final_logit_softcapping": None}
    assert mlx_config_overrides({"model_type": "gemma4_text", "final_logit_softcapping": 30.0}) == {}
    assert mlx_config_overrides({"model_type": "gemma4_text", "final_logit_softcapping": None}) == {}

    nested = mlx_config_overrides({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}})
    assert nested["text_config"]["final_logit_softcapping"] is None

    nested_no_mt = mlx_config_overrides({"model_type": "gemma4", "text_config": {"hidden_size": 32}})
    assert nested_no_mt["text_config"]["final_logit_softcapping"] is None

    nested_cap = mlx_config_overrides(
        {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "final_logit_softcapping": 15.0}}
    )
    assert nested_cap == {}


@pytest.mark.parametrize("forward", ["mlx-lm", "basal"])
def test_mlx_gemma4_omitted_softcap_matches_hf_uncapped(tmp_path, forward):
    """When config.json omits final_logit_softcapping, MLX matches uncapped HF instead of mlx-lm's 30.0 default."""
    _require_mlx()
    md = tmp_path / f"g4_omitted_{forward}"
    torch.manual_seed(19)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        final_logit_softcapping=None,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = Gemma4ForCausalLM(cfg).eval()
    # Scale embeddings up so logits exceed 30 and any unintended 30.0 softcap causes a huge probability gap.
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(8.0)
    m.save_pretrained(md)
    _tiny_tok(md, vocab_size=64)
    raw = json.loads((md / "config.json").read_text(encoding="utf-8"))
    raw.pop("final_logit_softcapping", None)
    (md / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    reloaded = Gemma4ForCausalLM.from_pretrained(md).eval()
    assert reloaded.config.final_logit_softcapping is None
    toks = list(range(1, 25))
    ans = list(range(30, 60))
    ref = _hf_probs(reloaded, toks, ans)

    be = MLXBackend(str(md), forward=forward)
    assert be.softcap is None
    got = be.run([toks], [ans])[0]
    assert np.allclose(got, ref, atol=2e-4)

    # Explicit numeric softcap is preserved and matches HF.
    capped_dir = tmp_path / f"g4_capped_{forward}"
    capped_dir.mkdir()
    for p in md.iterdir():
        if p.name != "config.json":
            shutil.copy2(p, capped_dir / p.name)
    raw["final_logit_softcapping"] = 12.0
    (capped_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    ref_cap = _hf_probs(Gemma4ForCausalLM.from_pretrained(capped_dir).eval(), toks, ans)
    be_cap = MLXBackend(str(capped_dir), forward=forward)
    assert be_cap.softcap == 12.0
    got_cap = be_cap.run([toks], [ans])[0]
    assert np.allclose(got_cap, ref_cap, atol=2e-4)


# ---------------------------------------------------------------------------
# 3. MLX sliding-window Qwen2, Qwen3, and Mistral
# ---------------------------------------------------------------------------


def test_mlx_sliding_window_guards_qwen2_qwen3_and_mistral_full_layer_types(tmp_path):
    """Mistral positive/omitted sliding_window is refused even with full_attention layer_types; Qwen2/Qwen3 enabled
    sliding windows are refused when any layer uses sliding attention."""
    def check(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return mlx_sliding_window_refused(d)

    # Mistral with extraneous all-full layer_types still uses sliding window in HF -> refused.
    assert check("m_pos_full", {"model_type": "mistral", "sliding_window": 3,
                                "layer_types": ["full_attention", "full_attention"]}) is not None
    assert mlx_sliding_mistral_refused(tmp_path / "m_pos_full") is not None
    assert check("m_omit_full", {"model_type": "mistral",
                                 "layer_types": ["full_attention", "full_attention"]}) is not None
    assert check("m_null", {"model_type": "mistral", "sliding_window": None}) is None

    # Qwen2 / Qwen3 sliding window schedules.
    for mt in ("qwen2", "qwen3"):
        assert check(f"{mt}_sw_on", {"model_type": mt, "num_hidden_layers": 2,
                                     "use_sliding_window": True, "sliding_window": 3,
                                     "max_window_layers": 0}) is not None
        assert check(f"{mt}_sw_omit", {"model_type": mt, "num_hidden_layers": 32,
                                       "use_sliding_window": True, "max_window_layers": 28}) is not None
        assert check(f"{mt}_sw_lt", {"model_type": mt, "num_hidden_layers": 2,
                                     "use_sliding_window": True, "sliding_window": 3,
                                     "layer_types": ["full_attention", "sliding_attention"]}) is not None
        # Controls: disabled or no layer reaches max_window_layers or explicit all-full layer_types.
        assert check(f"{mt}_sw_off", {"model_type": mt, "num_hidden_layers": 2,
                                      "use_sliding_window": False, "sliding_window": 3,
                                      "max_window_layers": 0}) is None
        assert check(f"{mt}_sw_high_max", {"model_type": mt, "num_hidden_layers": 2,
                                           "use_sliding_window": True, "sliding_window": 3,
                                           "max_window_layers": 2}) is None
        assert check(f"{mt}_sw_null", {"model_type": mt, "num_hidden_layers": 2,
                                       "use_sliding_window": True, "sliding_window": None,
                                       "max_window_layers": 0}) is None
        assert check(f"{mt}_sw_full_lt", {"model_type": mt, "num_hidden_layers": 2,
                                          "use_sliding_window": True, "sliding_window": 3,
                                          "max_window_layers": 0,
                                          "layer_types": ["full_attention", "full_attention"]}) is None


def test_mlx_refuses_sliding_qwen2_qwen3_and_mistral_live(tmp_path):
    _require_mlx()
    q2 = tmp_path / "q2_sw"
    _make_qwen(Qwen2ForCausalLM, Qwen2Config, q2, use_sliding_window=True, sliding_window=3, max_window_layers=0)
    with pytest.raises(Refused, match="sliding-window attention"):
        MLXBackend(str(q2))

    q3 = tmp_path / "q3_sw"
    _make_qwen(Qwen3ForCausalLM, Qwen3Config, q3, use_sliding_window=True, sliding_window=3, max_window_layers=0)
    with pytest.raises(Refused, match="sliding-window attention"):
        MLXBackend(str(q3))

    m_dir = tmp_path / "mistral_sw_full_lt"
    torch.manual_seed(74)
    mc = MistralConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=3,
                       max_position_embeddings=128, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1)
    MistralForCausalLM(mc).eval().save_pretrained(m_dir)
    _tiny_tok(m_dir)
    raw = json.loads((m_dir / "config.json").read_text(encoding="utf-8"))
    raw["layer_types"] = ["full_attention", "full_attention"]
    (m_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(Refused, match="mistral"):
        MLXBackend(str(m_dir))


# ---------------------------------------------------------------------------
# 4 & 5. MLX Qwen2/Qwen3 activation guard and Qwen3 implicit tie_word_embeddings
# ---------------------------------------------------------------------------


def test_mlx_activation_guard_covers_qwen2_and_qwen3_and_preserves_qwen35(tmp_path):
    def check(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return mlx_activation_refused(d)

    for mt in ("qwen2", "qwen3"):
        assert check(f"{mt}_silu", {"model_type": mt, "hidden_act": "silu"}) is None
        assert check(f"{mt}_swish", {"model_type": mt, "hidden_act": "swish"}) is None
        assert check(f"{mt}_omit", {"model_type": mt}) is None
        why = check(f"{mt}_relu", {"model_type": mt, "hidden_act": "relu"})
        assert why is not None and f"of a {mt} model" in why

    # qwen3_5 keeps matching qwen3_5 (not qwen3), and unknown qwen3_* subtypes are untouched.
    why35 = check("q35_gelu", {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text",
                                                                        "hidden_act": "gelu"}})
    assert why35 is not None and "of a qwen3_5 model" in why35
    assert check("q3_next", {"model_type": "qwen3_next", "hidden_act": "relu"}) is None


def test_mlx_qwen3_omitted_tie_word_embeddings_and_relu_refusal(tmp_path):
    assert mlx_config_overrides({"model_type": "qwen3"})["tie_word_embeddings"] is False
    assert "tie_word_embeddings" not in mlx_config_overrides({"model_type": "qwen3", "tie_word_embeddings": True})
    assert "tie_word_embeddings" not in mlx_config_overrides({"model_type": "qwen3", "tie_word_embeddings": False})

    _require_mlx()
    q2_relu = tmp_path / "q2_relu"
    _make_qwen(Qwen2ForCausalLM, Qwen2Config, q2_relu, hidden_act="relu")
    with pytest.raises(ValueError, match="hidden_act 'relu'"):
        MLXBackend(str(q2_relu))

    q2_ctrl = tmp_path / "q2_ctrl"
    m_q2 = _make_qwen(Qwen2ForCausalLM, Qwen2Config, q2_ctrl)
    toks = list(range(3, 27))
    ans = list(range(0, 32))
    assert np.allclose(MLXBackend(str(q2_ctrl)).run([toks], [ans])[0], _hf_probs(m_q2, toks, ans), atol=2e-4)

    q3_relu = tmp_path / "q3_relu"
    _make_qwen(Qwen3ForCausalLM, Qwen3Config, q3_relu, hidden_act="relu")
    with pytest.raises(ValueError, match="hidden_act 'relu'"):
        MLXBackend(str(q3_relu))

    q3 = tmp_path / "q3_omit_tie"
    _make_qwen(Qwen3ForCausalLM, Qwen3Config, q3)
    raw = json.loads((q3 / "config.json").read_text(encoding="utf-8"))
    raw.pop("tie_word_embeddings", None)
    (q3 / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    reloaded = Qwen3ForCausalLM.from_pretrained(q3).eval()
    ref = _hf_probs(reloaded, toks, ans)
    be = MLXBackend(str(q3))
    got = be.run([toks], [ans])[0]
    assert np.allclose(got, ref, atol=2e-4)


# ---------------------------------------------------------------------------
# 6. Qwen3.5 compact schedule, all-linear refusal, and corrupt fla_configs.json
# ---------------------------------------------------------------------------


def test_qwen35_is_gdn_compact_schedule_and_requires_both_layer_kinds(tmp_path):
    def mk(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return d

    # Compact schedules (omitted layer_types) with explicit or default full_attention_interval.
    assert gdn_graph.is_gdn(mk("compact_2", {"model_type": "qwen3_5_text", "num_hidden_layers": 4,
                                             "full_attention_interval": 2}))
    assert gdn_graph.is_gdn(mk("compact_def", {"model_type": "qwen3_5_text", "num_hidden_layers": 8}))
    assert gdn_graph.is_gdn(mk("nested_compact", {"model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": 4, "full_attention_interval": 2}}))

    # All-linear or all-full schedules must return False.
    assert not gdn_graph.is_gdn(mk("all_linear_explicit", {
        "model_type": "qwen3_5_text", "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 4}))
    assert not gdn_graph.is_gdn(mk("all_linear_compact", {
        "model_type": "qwen3_5_text", "num_hidden_layers": 2, "full_attention_interval": 4}))
    assert not gdn_graph.is_gdn(mk("all_full_explicit", {
        "model_type": "qwen3_5_text", "num_hidden_layers": 4, "layer_types": ["full_attention"] * 4}))
    assert not gdn_graph.is_gdn(mk("all_full_compact", {
        "model_type": "qwen3_5_text", "num_hidden_layers": 4, "full_attention_interval": 1}))

    # Contradictory explicit schedules remain refused by mlx_config_overrides.
    with pytest.raises(Refused, match="conflicting with layer_types"):
        mlx_config_overrides({
            "model_type": "qwen3_5_text",
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4,
        })


def test_qwen35_graph_refuses_all_linear_and_fla_pin_handles_corrupt_json(tmp_path, monkeypatch):
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_conv_kernel_dim=2,
        layer_types=["linear_attention", "linear_attention"],
    )
    m = Qwen3_5ForCausalLM(cfg).eval()
    with pytest.raises(ValueError, match="both linear_attention and full_attention"):
        gdn_graph.Qwen35Graph(m)

    # Corrupt fla_configs.json falls back cleanly instead of raising.
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    bad_type = tmp_path / "wrong_type.json"
    bad_type.write_text("123", encoding="utf-8")

    fake_triton = types.ModuleType("triton")
    fake_rt = types.ModuleType("triton.runtime")
    fake_at = types.ModuleType("triton.runtime.autotuner")
    fake_at.Config = lambda *a, **k: None
    fake_fla = types.ModuleType("fla")
    fake_fla.__version__ = "0.5.0"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.runtime", fake_rt)
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", fake_at)
    monkeypatch.setitem(sys.modules, "fla", fake_fla)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "FakeGPU")
    monkeypatch.setattr(gdn_graph, "kept_fla_configs", lambda: None)
    monkeypatch.setattr(gdn_graph, "_fla_autotuners", lambda: {})
    assert gdn_graph.fla_pin(bad_json) == 0
    assert gdn_graph.fla_pin(bad_type) == 0


def test_mlx_accepts_compact_qwen35_schedule_and_matches_hf(tmp_path):
    _require_mlx()
    md = tmp_path / "q35_compact"
    torch.manual_seed(7)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_conv_kernel_dim=2,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    Qwen3_5ForCausalLM(cfg).eval().save_pretrained(md)
    _tiny_tok(md, vocab_size=64)
    raw = json.loads((md / "config.json").read_text(encoding="utf-8"))
    raw.pop("layer_types", None)
    raw["full_attention_interval"] = 2
    (md / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    reloaded = Qwen3_5ForCausalLM.from_pretrained(md).eval()
    assert reloaded.config.layer_types == ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    toks = [1, 2, 3]
    ans = [5, 7]
    ref = _hf_probs(reloaded, toks, ans)
    be = MLXBackend(str(md))
    got = be.run([toks], [ans])[0]
    assert np.allclose(got, ref, atol=2e-4)


# ---------------------------------------------------------------------------
# 7. is_causal=False across backends and eager > CHUNK
# ---------------------------------------------------------------------------


@pytest.fixture
def strix_mod(monkeypatch):
    import basal

    try:
        import triton  # noqa: F401
    except ImportError:
        t, tl = types.ModuleType("triton"), types.ModuleType("triton.language")
        t.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
        t.cdiv = lambda a, b: -(-a // b)
        t.next_power_of_2 = lambda n: 1 << max(int(n) - 1, 0).bit_length()
        t.language, tl.constexpr = tl, int
        tl.__getattr__ = lambda name: object()
        monkeypatch.setitem(sys.modules, "triton", t)
        monkeypatch.setitem(sys.modules, "triton.language", tl)
    had = "basal.strix" in sys.modules
    mod = importlib.import_module("basal.strix")
    yield mod
    if not had:
        sys.modules.pop("basal.strix", None)
        if getattr(basal, "strix", None) is mod:
            delattr(basal, "strix")


def test_llama_noncausal_eager_whole_prompt_and_causal_backends_refuse(tmp_path, monkeypatch, strix_mod):
    md = tmp_path / "llama_noncausal"
    m = _make_llama(md, is_causal=False, max_pos=128)

    toks = [1] * 16 + [22] * 12 + [3]
    ans = [11, 22]
    ref = _hf_probs(m, toks, ans)

    # EagerBackend uses whole-prompt forward for batched prompts AND beyond default CHUNK=2048.
    be = EagerBackend(str(md), dtype="float32", device="cpu")
    short_toks = [1, 2, 3, 4, 5, 6]
    got_batch = be.run([toks, short_toks], [ans, ans])
    assert np.allclose(got_batch[0], ref, atol=1e-5)
    assert np.allclose(got_batch[1], _hf_probs(m, short_toks, ans), atol=1e-5)

    monkeypatch.setattr(be, "CHUNK", 8)
    got = be.run([toks], [ans])[0]
    assert np.allclose(got, ref, atol=1e-5)

    # Real >2048-token non-causal prompt with default CHUNK=2048.
    md_long = tmp_path / "llama_noncausal_long"
    m_long = _make_llama(md_long, is_causal=False, max_pos=4096)
    long_toks = [1] * 2048 + [22] * 64 + [3]
    be_long = EagerBackend(str(md_long), dtype="float32", device="cpu")
    assert np.allclose(be_long.run([long_toks], [[47, 51]])[0], _hf_probs(m_long, long_toks, [47, 51]), atol=1e-5)

    # Direct _chunked call also delegates to _whole for non-causal models.
    assert np.allclose(be._chunked(toks, ans), ref, atol=1e-5)

    # LlamaGraph refuses non-causal models.
    assert not llama_graph.is_llama(m)
    with pytest.raises(ValueError, match="is_causal=False"):
        llama_graph.LlamaGraph(m)

    # GraphBackend options and shared MPSBackend refuse is_causal=False.
    with pytest.raises(ValueError, match="is_causal=False"):
        graph_options(str(md))
    with pytest.raises(ValueError, match="is_causal=False"):
        MPSBackend(str(md), dtype="float32", shared=True, device="cpu")

    # TPU config reader refuses is_causal=False.
    with pytest.raises(ValueError, match="is_causal=False"):
        tpu.model_config(md)

    # Strix unsupported check reports is_causal=False even for otherwise valid Strix dimensions.
    strix_cfg = LlamaConfig(
        vocab_size=64, hidden_size=512, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=8, num_key_value_heads=4, head_dim=64, is_causal=False,
    )
    problems = strix_mod.StrixHaloFastBackend.unsupported(strix_cfg)
    assert any("is_causal=False" in p for p in problems)

    # Qwen35Graph also refuses is_causal=False.
    q35_cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_conv_kernel_dim=2,
        layer_types=["linear_attention", "full_attention"],
        is_causal=False,
    )
    with pytest.raises(ValueError, match="is_causal=False"):
        gdn_graph.Qwen35Graph(Qwen3_5ForCausalLM(q35_cfg).eval())


def test_llama_noncausal_refused_by_mlx_and_tpu_backend(tmp_path):
    md = tmp_path / "llama_nc_backends"
    _make_llama(md, is_causal=False, max_pos=64)
    if importlib.util.find_spec("jax") is not None:
        with pytest.raises(ValueError, match="is_causal=False"):
            tpu.TPUBackend(str(md), dtype="float32", platform="cpu", warm=False, max_len=64)
    if importlib.util.find_spec("mlx") is not None:
        with pytest.raises(Refused, match="is_causal=False"):
            MLXBackend(str(md))


# ---------------------------------------------------------------------------
# 8. TPU tie_word_embeddings aliasing and required bias checks
# ---------------------------------------------------------------------------


def test_tpu_tied_embeddings_either_key_and_untied_or_bias_missing_raises(tmp_path, monkeypatch):
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))

    # 1. Tied checkpoint storing ONLY lm_head.weight loads and matches HF logits.
    tied_dir = tmp_path / "llama_tied_lm_head"
    _make_llama(tied_dir, tie_word_embeddings=True, max_pos=64)
    sd = load_file(str(tied_dir / "model.safetensors"))
    emb = sd.pop("model.embed_tokens.weight")
    sd["lm_head.weight"] = emb
    save_file(sd, str(tied_dir / "model.safetensors"))

    c_tied = tpu.model_config(tied_dir)
    assert c_tied["tie_word_embeddings"] is True
    stacked = tpu.stack_params(tpu.checkpoint_tensors(tied_dir), c_tied, dtype="float32")
    assert np.array_equal(stacked["embed"], stacked["lm_head"])

    if importlib.util.find_spec("jax") is not None:
        reloaded = LlamaForCausalLM.from_pretrained(tied_dir).eval()
        ref = _hf_probs(reloaded, [1, 2, 3], [11, 22])
        be = tpu.TPUBackend(str(tied_dir), dtype="float32", platform="cpu", warm=False, max_len=64)
        got = be.run([[1, 2, 3]], [[11, 22]])[0]
        assert np.allclose(got, ref, atol=1e-5)

    # Tied checkpoint storing ONLY model.embed_tokens.weight also aliases both members.
    w_only_emb = tpu.checkpoint_tensors(tied_dir)
    w_only_emb["model.embed_tokens.weight"] = w_only_emb.pop("lm_head.weight")
    stacked_emb = tpu.stack_params(w_only_emb, c_tied, dtype="float32")
    assert np.array_equal(stacked_emb["embed"], stacked_emb["lm_head"])

    # Tied checkpoint storing neither member raises KeyError.
    w_neither = tpu.checkpoint_tensors(tied_dir)
    w_neither.pop("lm_head.weight")
    with pytest.raises(KeyError, match="model.embed_tokens.weight"):
        tpu.stack_params(w_neither, c_tied, dtype="float32")

    # 2. Untied checkpoint missing lm_head.weight raises KeyError instead of silently tying.
    untied_dir = tmp_path / "llama_untied"
    _make_llama(untied_dir, tie_word_embeddings=False, max_pos=64)
    c_untied = tpu.model_config(untied_dir)
    assert c_untied["tie_word_embeddings"] is False
    w_untied = tpu.checkpoint_tensors(untied_dir)
    w_untied.pop("lm_head.weight")
    with pytest.raises(KeyError, match="lm_head.weight"):
        tpu.stack_params(w_untied, c_untied, dtype="float32")

    # 3. Missing required attention or MLP bias raises KeyError instead of silently zero-filling.
    bias_dir = tmp_path / "llama_biased"
    _make_llama(bias_dir, tie_word_embeddings=False, attention_bias=True, mlp_bias=True, max_pos=64)
    c_bias = tpu.model_config(bias_dir)
    w_no_ab = tpu.checkpoint_tensors(bias_dir)
    w_no_ab.pop("model.layers.0.self_attn.o_proj.bias")
    with pytest.raises(KeyError, match="o_proj.bias"):
        tpu.stack_params(w_no_ab, c_bias, dtype="float32")

    w_no_mb = tpu.checkpoint_tensors(bias_dir)
    w_no_mb.pop("model.layers.0.mlp.down_proj.bias")
    with pytest.raises(KeyError, match="down_proj.bias"):
        tpu.stack_params(w_no_mb, c_bias, dtype="float32")


# ---------------------------------------------------------------------------
# 9. CUDA fused Llama RMSNorm mixed-dtype promotion
# ---------------------------------------------------------------------------


def test_llama_rmsnorm_mixed_dtype_promotes_and_bypasses_narrow_cuda_op(monkeypatch):
    """Mixed-dtype RMSNorm promotes outputs instead of narrowing to h.dtype (avoiding fp16 overflow)."""
    h = torch.ones(1, 1, 16, dtype=torch.float16)
    w = torch.full((16,), 100000.0, dtype=torch.float32)
    ho, xo = llama_kernels.add_rmsnorm(h, None, w, 1e-6)
    assert ho.dtype == torch.float16
    assert xo.dtype == torch.float32 and torch.isfinite(xo).all()
    assert torch.allclose(xo, torch.full((1, 1, 16), 100000.0, dtype=torch.float32), atol=1e-1)

    # Simulate a CUDA tensor to verify mixed-dtype bypasses the fused Triton custom op while uniform-dtype uses it.
    class FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    dispatched = []
    fake_basal_ns = SimpleNamespace(
        llama_rmsnorm=lambda hh, ww, eps: dispatched.append("rms") or hh.clone(),
        llama_add_rmsnorm=lambda hh, rr, ww, eps: dispatched.append("add_rms") or (hh + rr, hh.clone()),
        llama_rmsnorm_fp8=lambda hh, ww, eps, xs: dispatched.append("rms_fp8") or hh.to(torch.float8_e4m3fn),
        llama_add_rmsnorm_fp8=lambda hh, rr, ww, eps, xs: dispatched.append("add_rms_fp8")
        or (hh + rr, hh.to(torch.float8_e4m3fn)),
    )
    monkeypatch.setattr(llama_kernels, "prepare", lambda: None)
    monkeypatch.setattr(torch.ops, "basal", fake_basal_ns, raising=False)

    # Mixed h=fp16, w=fp32 -> must NOT invoke narrow CUDA op; must return finite fp32.
    h_cu = h.as_subclass(FakeCuda)
    w_cu = w.as_subclass(FakeCuda)
    _, xo_mix = llama_kernels.add_rmsnorm(h_cu, None, w_cu, 1e-6)
    assert dispatched == []
    assert xo_mix.dtype == torch.float32 and torch.isfinite(xo_mix).all()

    # Mixed residual: h=fp16, res=fp32, w=fp16 -> promoted residual and output, no narrow op.
    res_cu = torch.full((1, 1, 16), 70000.0, dtype=torch.float32).as_subclass(FakeCuda)
    ho_mix, xo_mix2 = llama_kernels.add_rmsnorm(h_cu, res_cu, torch.ones(16, dtype=torch.float16).as_subclass(FakeCuda), 1e-6)
    assert dispatched == []
    assert ho_mix.dtype == torch.float32 and torch.isfinite(ho_mix).all()
    assert xo_mix2.dtype == torch.float32 and torch.isfinite(xo_mix2).all()

    # Uniform fp16 -> dispatches to the fused CUDA op as before.
    w16_cu = torch.ones(16, dtype=torch.float16).as_subclass(FakeCuda)
    llama_kernels.add_rmsnorm(h_cu, None, w16_cu, 1e-6)
    llama_kernels.add_rmsnorm(h_cu, h_cu, w16_cu, 1e-6)
    assert dispatched == ["rms", "add_rms"]

    # Mixed-dtype add_rmsnorm_fp8 also bypasses narrow op while uniform dispatches.
    dispatched.clear()
    xs_cu = torch.tensor(1.0, dtype=torch.float32).as_subclass(FakeCuda)
    ho_fp8, q_fp8 = llama_kernels.add_rmsnorm_fp8(h_cu, res_cu, w16_cu, 1e-6, xs_cu)
    assert dispatched == [] and ho_fp8.dtype == torch.float32 and q_fp8.dtype == torch.float8_e4m3fn
    llama_kernels.add_rmsnorm_fp8(h_cu, None, w16_cu, 1e-6, xs_cu)
    assert dispatched == ["rms_fp8"]


# ---------------------------------------------------------------------------
# 10. GraphBackend._state_check and _usable Gemma 4 sliding k/v checks
# ---------------------------------------------------------------------------


def test_graph_state_check_and_usable_reject_mismatched_kv_and_nonuniform_sliding_lengths():
    gemma = SimpleNamespace(
        window=1024,
        types=["sliding_attention", "sliding_attention", "full_attention"],
        kv_lens=lambda n: [min(n, 1280), min(n, 1280), n],
    )
    be = SimpleNamespace(
        gemma=gemma,
        kv_shapes=[(2, 8), (2, 8), (1, 16)],
        _dtype=torch.float32,
    )
    n = 2000
    k_sw = torch.zeros(2, 1100, 8)
    v_sw_bad = torch.zeros(2, 1280, 8)
    k_sw_1280 = torch.zeros(2, 1280, 8)
    kv_full = torch.zeros(1, n, 16)

    # Mismatched k.shape[1] != v.shape[1] on sliding layer.
    kv_mismatch = [(k_sw, v_sw_bad), (k_sw_1280, k_sw_1280), (kv_full, kv_full)]
    with pytest.raises(ValueError, match="key shape .* != value shape"):
        GraphBackend._state_check(be, n, kv_mismatch)
    assert GraphBackend._usable(be, kv_mismatch, 1950, n) == 0

    # Non-uniform sliding-layer token lengths across two sliding layers.
    kv_nonuniform = [(k_sw, k_sw), (k_sw_1280, k_sw_1280), (kv_full, kv_full)]
    with pytest.raises(ValueError, match="sliding-layer token length"):
        GraphBackend._state_check(be, n, kv_nonuniform)
    assert GraphBackend._usable(be, kv_nonuniform, 1950, n) == 0

    # Valid matched & uniform sliding layers succeed.
    kv_ok = [(k_sw, k_sw), (k_sw, k_sw), (kv_full, kv_full)]
    GraphBackend._state_check(be, n, kv_ok)
    assert GraphBackend._usable(be, kv_ok, 1950, n) == 1950


# ---------------------------------------------------------------------------
# 11. MLXMetalForward and mlx_forward._stacked
# ---------------------------------------------------------------------------


def test_mlx_metal_hidden_flat_ro_idx_past_dtype_alignment_and_stacked_dtype_guard(tmp_path):
    mx = _require_mlx()
    import mlx.nn as nn
    from mlx_lm.models import llama as mlx_llama
    from basal import mlx_forward, mlx_metal

    args = mlx_llama.ModelArgs(
        model_type="llama",
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        vocab_size=64,
        tie_word_embeddings=False,
        attention_bias=True,
        mlp_bias=True,
    )
    lm = mlx_llama.Model(args)
    # Cast model weights to bfloat16 so Metal bf16 kernels are exercised.
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    fwd = mlx_metal.MLXMetalForward.build(lm)
    assert fwd is not None

    # 1. Negative ro_idx in hidden_flat matches positive index exactly; OOB / empty raise ValueError.
    T = 5
    ids = mx.array([2, 3, 4, 5, 6], dtype=mx.int32)
    pos = mx.arange(T, dtype=mx.int32)
    grp = mx.zeros((T,), dtype=mx.int32)
    seg = mx.zeros((T,), dtype=mx.int32)
    out_pos = fwd.hidden_flat(ids, pos, grp, seg, mx.array([T - 1], dtype=mx.int32), None)
    out_neg = fwd.hidden_flat(ids, pos, grp, seg, mx.array([-1], dtype=mx.int32), None)
    mx.eval(out_pos, out_neg)
    assert mx.array_equal(out_pos, out_neg).item()

    # Preallocated grp/seg/pos longer than T work when T <= STEEL_FLAT_TOKENS.
    out_prealloc = fwd.hidden_flat(
        ids,
        mx.arange(T + 4, dtype=mx.int32),
        mx.zeros((T + 4,), dtype=mx.int32),
        mx.zeros((T + 4,), dtype=mx.int32),
        mx.array([-1], dtype=mx.int32),
        None,
    )
    mx.eval(out_prealloc)
    assert mx.array_equal(out_pos, out_prealloc).item()

    for bad_ro in (mx.array([T], dtype=mx.int32), mx.array([-T - 1], dtype=mx.int32), mx.array([], dtype=mx.int32)):
        with pytest.raises(ValueError):
            fwd.hidden_flat(ids, pos, grp, seg, bad_ro, None)
    with pytest.raises(ValueError):
        fwd.hidden_flat(mx.array([], dtype=mx.int32), pos, grp, seg, mx.array([0], dtype=mx.int32), None)

    # 2. hidden_two_way_single validates non-empty 1D ids.
    with pytest.raises(ValueError):
        fwd.hidden_two_way_single(mx.array([], dtype=mx.int32))
    with pytest.raises(ValueError):
        fwd.hidden_two_way_single(mx.array([[1, 2]], dtype=mx.int32))

    # 3. Mixed-dtype past KV (float32 past with bfloat16 model) works in prefix() and _hidden_past_kv()
    #    on the zero-copy past_kv_attn branches (P=6 <= 8, P*H=96 > 32*Hkv=64; and B*S <= 64).
    past_bf16 = fwd.prefix(mx.array([[2, 3, 4, 5]], dtype=mx.int32))
    past_fp32 = [(k.astype(mx.float32), v.astype(mx.float32)) for k, v in past_bf16]
    mx.eval(past_fp32)
    kv_cont = fwd.prefix(mx.array([[6, 7, 8, 9, 10, 11]], dtype=mx.int32), past=past_fp32)
    mx.eval(kv_cont)
    assert kv_cont[0][0].shape[2] == 10

    h_sfx = fwd.hidden(
        mx.array([[6, 7, 8, 9, 10, 11]], dtype=mx.int32),
        mx.array([[5]], dtype=mx.int32),
        past=past_fp32,
    )
    mx.eval(h_sfx)
    assert h_sfx.shape == (1, 1, 128) and bool(mx.all(mx.isfinite(h_sfx)).item())

    # 4. _stacked refuses mismatched parameter dtypes and MLXMetalForward does not mutate original module dtypes.
    lm2 = mlx_llama.Model(args)
    lm2.set_dtype(mx.float16)
    lm2.model.layers[0].mlp.up_proj["bias"] = lm2.model.layers[0].mlp.up_proj["bias"].astype(mx.float32)
    mx.eval(lm2.parameters())
    assert mlx_forward._stacked([lm2.model.layers[0].mlp.gate_proj, lm2.model.layers[0].mlp.up_proj]) is None
    fwd2 = mlx_metal.MLXMetalForward.build(lm2)
    assert fwd2 is not None and fwd2.layers[0].gu_proj is None
    assert lm2.model.layers[0].mlp.gate_proj["bias"].dtype == mx.float16
    assert lm2.model.layers[0].mlp.up_proj["bias"].dtype == mx.float32

    # Mismatched QuantizedLinear attributes also return None from _stacked.
    q1 = nn.QuantizedLinear(64, 64, bias=False, group_size=32, bits=4)
    q2 = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=4)
    assert mlx_forward._stacked([q1, q2]) is None


# ---------------------------------------------------------------------------
# 12. varloop_kernels, fp8block, and llama_attn
# ---------------------------------------------------------------------------


def test_varloop_attn_validates_shapes_and_expands_broadcast_batch_args(monkeypatch):
    """attn512_twoway and workset_gqa_attn validate shapes and expand broadcast qpos/twl before CUDA launch."""
    B, Hq, Hkv, L, M_q, D = 3, 4, 2, 8, 3, 64
    q = torch.randn(B, Hq, L, D, dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16)

    # Validation errors on bad k/v/GQA/twl/qpos shapes.
    with pytest.raises(ValueError, match="multiple of key/value heads"):
        varloop_kernels.attn512_twoway(q, torch.randn(B, 3, L, D, dtype=torch.bfloat16),
                                       torch.randn(B, 3, L, D, dtype=torch.bfloat16), 0.125)
    with pytest.raises(ValueError, match="v shape"):
        varloop_kernels.attn512_twoway(q, k, torch.randn(B, Hkv, L + 1, D, dtype=torch.bfloat16), 0.125)
    with pytest.raises(ValueError, match="twl must have shape"):
        varloop_kernels.attn512_twoway(q, k, v, 0.125, twl=torch.tensor([2, 3]))

    q_ws = torch.randn(B, Hq, M_q, D, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="qpos must have shape"):
        varloop_kernels.workset_gqa_attn(q_ws, k, v, torch.zeros(2, M_q, dtype=torch.int64), 0.125)
    with pytest.raises(ValueError, match="qpos must have shape"):
        varloop_kernels.workset_gqa_attn(q_ws, k, v, torch.zeros(B, M_q + 1, dtype=torch.int64), 0.125)

    # Broadcast qpos [1, M_q] and twl [1] work on CPU reference and are expanded to [B, M_q] / [B] for Triton!
    qpos_b1 = torch.tensor([[1, 3, 5]], dtype=torch.int64)
    twl_b1 = torch.tensor([4], dtype=torch.int64)
    out_tw_ref = varloop_kernels.attn512_twoway(q, k, v, 0.125, twl=twl_b1)
    assert out_tw_ref.shape == q.shape and torch.isfinite(out_tw_ref).all()
    out_ws_ref = varloop_kernels.workset_gqa_attn(q_ws, k, v, qpos_b1, 0.125, twl=twl_b1)
    assert out_ws_ref.shape == q_ws.shape and torch.isfinite(out_ws_ref).all()

    class FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    seen = {}

    def spy_tw(qc, kc, vc, tw_arg, scale, has_tw):
        seen["tw"] = (tuple(tw_arg.shape), tw_arg.is_contiguous(), tw_arg.tolist())
        return torch.zeros_like(qc)

    def spy_ws(qc, kc, vc, qp_arg, tw_arg, scale, window, has_tw):
        seen["ws"] = (tuple(qp_arg.shape), qp_arg.is_contiguous(), tuple(tw_arg.shape), tw_arg.is_contiguous())
        return torch.zeros_like(qc)

    monkeypatch.setattr(varloop_kernels, "prepare", lambda: True)
    monkeypatch.setattr(
        torch.ops,
        "basal",
        SimpleNamespace(varloop_attn512_twoway=spy_tw, varloop_workset_attn=spy_ws),
        raising=False,
    )
    varloop_kernels.attn512_twoway(q.as_subclass(FakeCuda), k.as_subclass(FakeCuda), v.as_subclass(FakeCuda),
                                   0.125, twl=twl_b1)
    varloop_kernels.workset_gqa_attn(q_ws.as_subclass(FakeCuda), k.as_subclass(FakeCuda), v.as_subclass(FakeCuda),
                                     qpos_b1, 0.125, twl=twl_b1)
    assert seen["tw"] == ((B,), True, [4, 4, 4])
    assert seen["ws"] == ((B, M_q), True, (B,), True)


def test_fp8block_sm90_cached_per_device_and_linear_validates_and_contiguous(monkeypatch):
    """fp8block.sm90 caches per CUDA device index, and linear validates shapes & contiguity before SM90 op."""
    monkeypatch.setattr(fp8block, "_SM90", {})
    monkeypatch.setattr(fp8block.FORMAT, "build", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    caps = {0: (9, 0), 1: (8, 9)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: caps[dev])
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/cuda/bin/nvcc")
    fi = types.ModuleType("flashinfer")
    fi.gemm = types.ModuleType("flashinfer.gemm")
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", fi.gemm)

    assert fp8block.sm90(torch.device("cuda:0")) is True
    assert fp8block.sm90(torch.device("cuda:1")) is False
    # Calling again returns independent cached results per device.
    assert fp8block.sm90(0) is True
    assert fp8block.sm90(1) is False

    # Simulate SM90 dispatch via tensor subclass to check _check_sm90 and contiguity.
    class FakeCuda0(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device("cuda:0")

    called = []
    monkeypatch.setattr(
        torch.ops,
        "basal",
        SimpleNamespace(
            fp8_block_linear_sm90=lambda x, w, ws: called.append((x.is_contiguous(), w.is_contiguous(),
                                                                  ws.is_contiguous())) or torch.zeros(x.shape[0], w.shape[0], dtype=x.dtype)
        ),
        raising=False,
    )
    x = torch.randn(4, 256, dtype=torch.bfloat16).as_subclass(FakeCuda0)
    w_nc = torch.zeros(256, 256, dtype=torch.float8_e4m3fn).t()
    ws_nc = torch.ones(2, 2, dtype=torch.float32).t()
    assert not w_nc.is_contiguous() and not ws_nc.is_contiguous()
    y = fp8block.linear(x, w_nc, ws_nc)
    assert y.shape == (4, 256)
    assert called == [(True, True, True)]

    # Mismatched weight scale shape raises ValueError instead of reaching SM90 kernel.
    with pytest.raises(ValueError, match="weight scale shape"):
        fp8block.linear(x, w_nc, torch.ones(2, 1, dtype=torch.float32))


def test_llama_attn_reference_returns_zero_instead_of_nan_for_empty_visibility():
    """Rows with zero visible keys produce exact 0.0 (matching the CUDA kernels) even with non-finite masked V."""
    B, H, Hkv, Mq, Lk, D = 2, 4, 2, 3, 4, 8
    q = torch.randn(B, H, Mq, D)
    k = torch.randn(B, Hkv, Lk, D)
    v = torch.randn(B, Hkv, Lk, D)
    v[1, :, :, :] = float("nan")
    pr = torch.tensor([3, 0], dtype=torch.int64)
    out = llama_attn.reference(q, k, v, scale=D ** -0.5, pr=pr)
    assert out.shape == (B, Mq, H, D)
    assert torch.isfinite(out[0]).all()
    assert torch.equal(out[1], torch.zeros_like(out[1]))


# ---------------------------------------------------------------------------
# 13. _HTTPLetters URL fragment rejection and query/subpath preservation
# ---------------------------------------------------------------------------


def test_http_letters_rejects_fragments_and_preserves_query_and_subpath(monkeypatch):
    class _Tok:
        bos_token = None

        @staticmethod
        def decode(ids):
            return "A"

        def __call__(self, text, add_special_tokens=False):
            return SimpleNamespace(input_ids=[1, 2])

    monkeypatch.setattr(engine, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda d: _Tok()))

    with pytest.raises(ValueError, match="fragment"):
        _HTTPLetters("model-dir", "http://127.0.0.1:11434#bad")
    with pytest.raises(ValueError, match="fragment"):
        OllamaBackend("model-dir", url="http://127.0.0.1:11434/api#frag", model="m")
    with pytest.raises(ValueError, match="fragment"):
        LlamaCppBackend("model-dir", url="http://127.0.0.1:8080/api?k=1#frag")

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(("GET", self.path))
            data = json.dumps({"default_generation_settings": {"n_ctx": 2048}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            self.rfile.read(length)
            seen.append(("POST", self.path))
            if "/api/generate" in self.path:
                out = {"logprobs": [{"token": "A", "logprob": -0.1,
                                     "top_logprobs": [{"token": "A", "logprob": -0.1}]}]}
            else:
                out = {"completion_probabilities": [{"id": 10, "token": "A", "logprob": -0.1,
                                                     "top_logprobs": [{"id": 10, "logprob": -0.1}]}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}/proxy/?tenant=blue/"
        ol = OllamaBackend("model-dir", url=base, model="m")
        try:
            ol.run(["hello"], [[10]])
        finally:
            ol.close()

        lc = LlamaCppBackend("model-dir", url=base)
        try:
            assert lc.context == 2047
            lc.run([[1, 2]], [[10]])
        finally:
            lc.close()
    finally:
        srv.shutdown()

    assert seen == [
        ("POST", "/proxy/api/generate?tenant=blue/"),
        ("GET", "/proxy/props?tenant=blue/"),
        ("POST", "/proxy/completion?tenant=blue/"),
    ]


# ---------------------------------------------------------------------------
# 14. Boolean use_bidirectional_attention=True, VarLoop & external non-causal guards
# ---------------------------------------------------------------------------


def test_noncausal_boolean_use_bidirectional_attention_and_vision_control(tmp_path):
    """Boolean use_bidirectional_attention=True is treated as non-causal everywhere, while 'vision' stays causal."""
    # Dict configs (flat & nested text_config).
    assert engine.noncausal_reason_cfg({"use_bidirectional_attention": True}) == "use_bidirectional_attention=True"
    assert (
        engine.noncausal_reason_cfg({"text_config": {"use_bidirectional_attention": True}})
        == "use_bidirectional_attention=True"
    )
    assert engine.noncausal_reason_cfg({"use_bidirectional_attention": "all"}) == 'use_bidirectional_attention="all"'
    assert engine.noncausal_reason_cfg({"use_bidirectional_attention": "vision"}) is None
    assert engine.noncausal_reason_cfg({"text_config": {"use_bidirectional_attention": "vision"}}) is None
    assert engine.noncausal_reason_cfg({"use_bidirectional_attention": False}) is None
    assert engine.noncausal_reason_cfg({"use_bidirectional_attention": 1}) is None

    # Object configs (direct, text_config attr, and get_text_config method).
    assert engine.noncausal_reason_cfg(SimpleNamespace(use_bidirectional_attention=True)) == (
        "use_bidirectional_attention=True"
    )
    assert engine.noncausal_reason_cfg(SimpleNamespace(use_bidirectional_attention="vision")) is None
    nested_obj = SimpleNamespace(
        use_bidirectional_attention="vision",
        get_text_config=lambda: SimpleNamespace(use_bidirectional_attention=True),
    )
    assert engine.noncausal_reason_cfg(nested_obj) == "use_bidirectional_attention=True"

    # Real HF Gemma 2 / Gemma 3 configs use boolean use_bidirectional_attention=True.
    from transformers import Gemma2Config, Gemma2ForCausalLM, Gemma3TextConfig
    for g_cls in (Gemma2Config, Gemma3TextConfig):
        assert engine.noncausal_reason_cfg(g_cls(num_hidden_layers=2, use_bidirectional_attention=True)) == (
            "use_bidirectional_attention=True"
        )
        assert engine.noncausal_reason_cfg(g_cls(num_hidden_layers=2, use_bidirectional_attention=False)) is None

    g2_dir = tmp_path / "gemma2_bidir_true"
    torch.manual_seed(7)
    g2_cfg = Gemma2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=16,
        max_position_embeddings=64, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1,
        use_bidirectional_attention=True,
    )
    Gemma2ForCausalLM(g2_cfg).eval().save_pretrained(g2_dir)
    _tiny_tok(g2_dir)
    assert engine.noncausal_refused(g2_dir, "fast") is not None
    with pytest.raises(ValueError, match="use_bidirectional_attention=True"):
        graph_options(str(g2_dir))
    with pytest.raises(ValueError, match="use_bidirectional_attention=True"):
        MPSBackend(str(g2_dir), dtype="float32", shared=True, device="cpu")
    be_g2 = EagerBackend(str(g2_dir), dtype="float32", device="cpu")
    assert be_g2._is_noncausal() is True

    # Gemma4Forward, Gemma4Graph, and supports() refuse boolean True while keeping 'vision' causal.
    md = tmp_path / "g4_bool_true"
    m = _make_gemma4_text(md, bidir=None, softcap=None, sliding_window=16)
    object.__setattr__(m.config, "use_bidirectional_attention", True)
    object.__setattr__(m.model.config, "use_bidirectional_attention", True)
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        gemma4.Gemma4Forward(m)
    assert gemma4_graph.supports(m) is not None
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        gemma4_graph.Gemma4Graph(m)


def test_varloop_and_external_causal_backends_refuse_noncausal(tmp_path):
    """VarLoopForward, VarLoopGemma4Graph, VarLoopLlamaGraph, EagerBackend (VarLoop), VLLMBackend, SGLangBackend,
    GGUFBackend, OllamaBackend, and LlamaCppBackend cleanly refuse non-causal models."""
    # VarLoop Llama directory with is_causal=False.
    vl_llama_dir = tmp_path / "vl_llama_nc"
    m_llama = _make_llama(vl_llama_dir, is_causal=False, max_pos=64)
    (vl_llama_dir / "varloop.json").write_text(
        json.dumps({"n_prelude": 0, "n_core": 2, "n_coda": 0, "default_passes": 2, "max_passes": 2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="is_causal=False"):
        varloop.VarLoopForward(m_llama, str(vl_llama_dir))
    with pytest.raises(ValueError, match="is_causal=False"):
        varloop_graph.VarLoopLlamaGraph(m_llama, str(vl_llama_dir))
    with pytest.raises(ValueError, match="is_causal=False"):
        EagerBackend(str(vl_llama_dir), dtype="float32", device="cpu")

    # VarLoop Gemma 4 with use_bidirectional_attention="all", True, and is_causal=False.
    vl_g4_dir = tmp_path / "vl_g4_nc"
    m_g4 = _make_gemma4_text(vl_g4_dir, bidir="all", softcap=None, sliding_window=16)
    (vl_g4_dir / "varloop.json").write_text(
        json.dumps({"n_prelude": 0, "n_core": 2, "n_coda": 0, "default_passes": 2, "max_passes": 2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        varloop.VarLoopForward(m_g4, str(vl_g4_dir))
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        varloop_graph.VarLoopGemma4Graph(m_g4, str(vl_g4_dir))
    with pytest.raises(ValueError, match="use_bidirectional_attention"):
        EagerBackend(str(vl_g4_dir), dtype="float32", device="cpu")

    m_g4_bool = _make_gemma4_text(tmp_path / "vl_g4_bool", bidir=None, softcap=None, sliding_window=16)
    object.__setattr__(m_g4_bool.config, "use_bidirectional_attention", True)
    object.__setattr__(m_g4_bool.model.config, "use_bidirectional_attention", True)
    with pytest.raises(ValueError, match="use_bidirectional_attention=True"):
        varloop.VarLoopForward(m_g4_bool, str(vl_g4_dir))
    with pytest.raises(ValueError, match="use_bidirectional_attention=True"):
        varloop_graph.VarLoopGemma4Graph(m_g4_bool, str(vl_g4_dir))

    m_g4_ic = _make_gemma4_text(tmp_path / "vl_g4_ic", bidir=None, softcap=None, sliding_window=16)
    m_g4_ic.config.is_causal = False
    m_g4_ic.model.config.is_causal = False
    with pytest.raises(ValueError, match="is_causal=False"):
        varloop.VarLoopForward(m_g4_ic, str(vl_g4_dir))
    with pytest.raises(ValueError, match="is_causal=False"):
        varloop_graph.VarLoopGemma4Graph(m_g4_ic, str(vl_g4_dir))

    # External causal backends refuse non-causal checkpoints cleanly before engine/library init.
    nc_dir = tmp_path / "plain_nc"
    nc_dir.mkdir()
    (nc_dir / "config.json").write_text(json.dumps({"model_type": "llama", "is_causal": False}), encoding="utf-8")
    nc_bool_dir = tmp_path / "plain_nc_bool"
    nc_bool_dir.mkdir()
    (nc_bool_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma2", "use_bidirectional_attention": True}), encoding="utf-8"
    )
    for d, pat in ((nc_dir, "is_causal=False"), (nc_bool_dir, "use_bidirectional_attention=True")):
        with pytest.raises(Refused, match=pat):
            VLLMBackend(str(d))
        with pytest.raises(Refused, match=pat):
            SGLangBackend(str(d))
        with pytest.raises(Refused, match=pat):
            GGUFBackend(str(d), "nonexistent.gguf")
        with pytest.raises(Refused, match=pat):
            OllamaBackend(str(d), model="m")
        with pytest.raises(Refused, match=pat):
            LlamaCppBackend(str(d))

    # Missing config.json (e.g. a -GGUF repo directory) returns None cleanly from noncausal_refused.
    no_cfg = tmp_path / "gguf_only"
    no_cfg.mkdir()
    assert engine.noncausal_refused(no_cfg, "gguf") is None
    assert engine.noncausal_refused(tmp_path / "does_not_exist", "gguf") is None


# ---------------------------------------------------------------------------
# 15. has_sliding_window for Mistral extraneous layer_types and Qwen2/Qwen3
# ---------------------------------------------------------------------------


def test_has_sliding_window_mistral_and_qwen_and_mps_shared_refusal(tmp_path, monkeypatch):
    """has_sliding_window ignores extraneous layer_types on Mistral and honors Qwen2/Qwen3 use_sliding_window."""
    # Mistral ignores extraneous all-full layer_types when sliding_window > 0.
    mc_full_lt = MistralConfig(
        num_hidden_layers=2,
        sliding_window=3,
        layer_types=["full_attention", "full_attention"],
    )
    assert has_sliding_window(mc_full_lt) is True
    assert has_sliding_window(MistralConfig(num_hidden_layers=2, sliding_window=None)) is False
    assert has_sliding_window(MistralConfig(num_hidden_layers=2, sliding_window=0)) is False
    assert has_sliding_window(SimpleNamespace(model_type="mistral", sliding_window=True)) is False

    # Qwen2 / Qwen3 configs (real HF configs and stripped namespace configs).
    for cfg_cls, mt in ((Qwen2Config, "qwen2"), (Qwen3Config, "qwen3")):
        assert has_sliding_window(cfg_cls(num_hidden_layers=2, use_sliding_window=True,
                                          sliding_window=3, max_window_layers=0)) is True
        assert has_sliding_window(cfg_cls(num_hidden_layers=2, use_sliding_window=False,
                                          sliding_window=3, max_window_layers=0)) is False
        assert has_sliding_window(cfg_cls(num_hidden_layers=2, use_sliding_window=True,
                                          sliding_window=3, max_window_layers=2)) is False
        assert has_sliding_window(SimpleNamespace(model_type=mt, sliding_window=4096)) is False
        assert has_sliding_window(SimpleNamespace(model_type=mt, use_sliding_window=True,
                                                  sliding_window=4096, num_hidden_layers=4,
                                                  max_window_layers=2)) is True
        assert has_sliding_window(SimpleNamespace(model_type=mt, use_sliding_window=True,
                                                  sliding_window=4096, num_hidden_layers=4,
                                                  max_window_layers=4)) is False

    # MPSBackend(shared=True) refuses a MistralForCausalLM with sliding_window=3 even when layer_types is all full.
    m_dir = tmp_path / "mistral_mps_sw"
    torch.manual_seed(74)
    mc = MistralConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=3,
        max_position_embeddings=64, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1,
        layer_types=["full_attention", "full_attention"],
    )
    m_mistral = MistralForCausalLM(mc).eval()
    m_mistral.save_pretrained(m_dir)
    _tiny_tok(m_dir)
    monkeypatch.setattr(engine.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: m_mistral)
    with pytest.raises(ValueError, match="sliding-window"):
        MPSBackend(str(m_dir), dtype="float32", shared=True, device="cpu")


# ---------------------------------------------------------------------------
# 16. varloop_kernels validation, contiguity in direct ops, and fallback device
# ---------------------------------------------------------------------------


def test_varloop_attn_dtype_device_heads_int_guards_direct_op_contiguity_and_fallback_device(monkeypatch):
    """varloop_kernels rejects mismatched dtype/device, zero heads, non-integer twl/qpos, makes direct ops contiguous
    along dim -1, and moves twl/qpos to q.device on the PyTorch fallback path."""
    B, Hq, Hkv, L, M_q, D = 2, 4, 2, 8, 3, 64
    q = torch.randn(B, Hq, L, D, dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, L, D, dtype=torch.bfloat16)
    q_ws = torch.randn(B, Hq, M_q, D, dtype=torch.bfloat16)
    qpos = torch.tensor([[1, 3, 5]], dtype=torch.int64)

    class FakeCuda(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    dispatched = []
    monkeypatch.setattr(varloop_kernels, "prepare", lambda: True)
    monkeypatch.setattr(
        torch.ops,
        "basal",
        SimpleNamespace(
            varloop_attn512_twoway=lambda *a: dispatched.append("tw") or torch.zeros_like(a[0]),
            varloop_workset_attn=lambda *a: dispatched.append("ws") or torch.zeros_like(a[0]),
        ),
        raising=False,
    )

    # 1. Mismatched dtypes rejected before Triton dispatch.
    k_fp16 = torch.randn(B, Hkv, L, D, dtype=torch.float16)
    with pytest.raises(ValueError, match="same dtype"):
        varloop_kernels.attn512_twoway(q.as_subclass(FakeCuda), k_fp16.as_subclass(FakeCuda), v.as_subclass(FakeCuda), 0.125)
    with pytest.raises(ValueError, match="same dtype"):
        varloop_kernels.workset_gqa_attn(q_ws.as_subclass(FakeCuda), k.as_subclass(FakeCuda), k_fp16.as_subclass(FakeCuda),
                                         qpos, 0.125)
    assert dispatched == []

    # 2. Mismatched devices rejected cleanly before Triton dispatch.
    with pytest.raises(ValueError, match="same device"):
        varloop_kernels.attn512_twoway(q.as_subclass(FakeCuda), k, v.as_subclass(FakeCuda), 0.125)
    with pytest.raises(ValueError, match="same device"):
        varloop_kernels.workset_gqa_attn(q_ws.as_subclass(FakeCuda), k.as_subclass(FakeCuda), v, qpos, 0.125)
    assert dispatched == []

    # 3. Hq <= 0 or Hkv <= 0 rejected.
    with pytest.raises(ValueError, match="positive multiple"):
        varloop_kernels.attn512_twoway(torch.empty(B, 0, L, D, dtype=torch.bfloat16), k, v, 0.125)
    with pytest.raises(ValueError, match="positive multiple"):
        varloop_kernels.workset_gqa_attn(torch.empty(B, 0, M_q, D, dtype=torch.bfloat16), k, v, qpos, 0.125)

    # 4. Non-integer twl / qpos dtypes rejected on both CPU fallback and CUDA paths.
    for bad_twl in (torch.tensor([True]), torch.tensor([2.5]), torch.tensor([2.0], dtype=torch.bfloat16)):
        with pytest.raises(ValueError, match="integer dtype"):
            varloop_kernels.attn512_twoway(q, k, v, 0.125, twl=bad_twl)
        with pytest.raises(ValueError, match="integer dtype"):
            varloop_kernels.workset_gqa_attn(q_ws, k, v, qpos, 0.125, twl=bad_twl)
        with pytest.raises(ValueError, match="integer dtype"):
            varloop_kernels.workset_gqa_attn(q_ws, k, v, qpos, 0.125, window=4, twl=bad_twl)
    for bad_qpos in (torch.tensor([[True, False, True]]), torch.tensor([[1.0, 2.0, 3.0]])):
        with pytest.raises(ValueError, match="integer dtype"):
            varloop_kernels.workset_gqa_attn(q_ws, k, v, bad_qpos, 0.125)

    # 5. Direct op_attn512_twoway and op_workset_attn ensure q/k/v and output o have stride(-1) == 1.
    seen_strides = []
    fake_triton = types.ModuleType("triton")
    fake_tl = types.ModuleType("triton.language")
    fake_triton.jit = lambda fn=None, **kw: (fn if fn is not None else (lambda f: f))
    fake_triton.cdiv = lambda a, b: -(-a // b)
    fake_triton.next_power_of_2 = lambda n: 1 << max(int(n) - 1, 0).bit_length()
    fake_triton.language = fake_tl
    fake_tl.constexpr = int
    fake_tl.__getattr__ = lambda name: object()
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.language", fake_tl)
    monkeypatch.setattr(torch.library, "triton_op", lambda name, **kw: (lambda fn: fn))

    class _FakeWrap:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                if self.fn.__name__ == "_attn512_twoway_k":
                    qq, kk, vv, _twl, oo = args[:5]
                else:
                    qq, kk, vv, _qp, _twl, oo = args[:6]
                seen_strides.append((self.fn.__name__, qq.stride(-1), kk.stride(-1), vv.stride(-1), oo.stride(-1)))
            return call

    monkeypatch.setattr(torch.library, "wrap_triton", _FakeWrap)
    ops = varloop_kernels._build()
    op_tw, op_ws = ops[-2], ops[-1]
    q_nc = torch.randn(B, Hq, D, L, dtype=torch.bfloat16).transpose(2, 3)
    k_nc = torch.randn(B, Hkv, D, L, dtype=torch.bfloat16).transpose(2, 3)
    v_nc = torch.randn(B, Hkv, D, L, dtype=torch.bfloat16).transpose(2, 3)
    assert q_nc.stride(-1) != 1 and k_nc.stride(-1) != 1 and v_nc.stride(-1) != 1
    out_tw = op_tw(q_nc, k_nc, v_nc, torch.tensor([3]), 0.125, True)
    assert out_tw.stride(-1) == 1
    q_ws_nc = torch.randn(B, Hq, D, M_q, dtype=torch.bfloat16).transpose(2, 3)
    out_ws = op_ws(q_ws_nc, k_nc, v_nc, qpos, torch.tensor([3]), 0.125, 0, True)
    assert out_ws.stride(-1) == 1
    assert seen_strides == [
        ("_attn512_twoway_k", 1, 1, 1, 1),
        ("_workset_attn_k", 1, 1, 1, 1),
    ]

    # 6. PyTorch fallback path moves CPU twl / qpos to q.device (tested live on MPS when available, plus device spy).
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        q_m = torch.randn(B, Hq, L, D, dtype=torch.float32, device="mps")
        k_m = torch.randn(B, Hkv, L, D, dtype=torch.float32, device="mps")
        v_m = torch.randn(B, Hkv, L, D, dtype=torch.float32, device="mps")
        out_m = varloop_kernels.attn512_twoway(q_m, k_m, v_m, 0.125, twl=torch.tensor([3], dtype=torch.int64))
        assert out_m.device.type == "mps" and torch.isfinite(out_m).all()
        q_wsm = torch.randn(B, Hq, M_q, D, dtype=torch.float32, device="mps")
        out_wsm = varloop_kernels.workset_gqa_attn(q_wsm, k_m, v_m, qpos, 0.125, twl=torch.tensor([3], dtype=torch.int64))
        assert out_wsm.device.type == "mps" and torch.isfinite(out_wsm).all()


# ---------------------------------------------------------------------------
# 17. fp8block legacy _SM90 list & graph warm-up target CUDA device
# ---------------------------------------------------------------------------


def test_fp8block_legacy_bool_cache_and_graph_warmup_passes_target_device(monkeypatch):
    """fp8block.sm90 handles legacy [True]/[False] cache entries, and graph warm-ups pass target device to sm90()."""
    monkeypatch.setattr(fp8block, "_SM90", [True])
    assert fp8block.sm90() is True
    assert fp8block.sm90(torch.device("cuda:1")) is True

    monkeypatch.setattr(fp8block, "_SM90", [False])
    assert fp8block.sm90() is False
    assert fp8block.sm90(torch.device("cuda:0")) is False

    # Verify all 5 graph warm-up sites pass the layer/model target device to fp8block.sm90(dev).
    seen_devs = []
    monkeypatch.setattr(fp8block, "sm90", lambda dev=None: seen_devs.append(dev) or False)
    monkeypatch.setattr(fp8block.FORMAT, "build", lambda: None)

    target_dev = torch.device("cuda:1")

    class _FakeParam:
        device = target_dev

    class _FakeLayer:
        def parameters(self):
            return iter([_FakeParam()])

    fake_lm = SimpleNamespace(embed_tokens=SimpleNamespace(weight=SimpleNamespace(device=torch.device("cpu"))))

    # 1. Gemma4Graph._fp8_block (even when embed_tokens is still on cpu under --quant-load cpu!)
    g4_stub = SimpleNamespace(layers=[_FakeLayer()], lm=fake_lm, own=[True], qkv={}, gu={})
    gemma4_graph.Gemma4Graph._fp8_block(g4_stub, keep=1, layers=[0], int8=False)

    # 2. LlamaGraph._quant_block
    ll_stub = SimpleNamespace(layers=[_FakeLayer()], lm=fake_lm, last_idx=0, qkv={}, kv_last=None, gu={})
    llama_graph.LlamaGraph._quant_block(ll_stub, keep=1, layers=[0], int8=False)

    # 3. Qwen35Graph._fp8
    q35_stub = SimpleNamespace(m=_FakeLayer(), layers=[], args=[], kinds=[])
    gdn_graph.Qwen35Graph._fp8(q35_stub, keep=0, scaling="block")

    # 4. VarLoopLlamaGraph._quant_block
    vll_stub = SimpleNamespace(layers=[_FakeLayer()], lm=fake_lm, qkv={}, gu={})
    varloop_graph.VarLoopLlamaGraph._quant_block(vll_stub, keep_start=1, coda_start=1, layers=[0], int8=False)

    # 5. VarLoopGemma4Graph._quant_block
    vlg_stub = SimpleNamespace(layers=[_FakeLayer()], dev=torch.device("cpu"), gu={}, fp8_experts={},
                               rt_cfg=SimpleNamespace(fp8_experts=False))
    varloop_graph.VarLoopGemma4Graph._quant_block(vlg_stub, keep_start=1, coda_start=1, int8=False)

    assert seen_devs == [target_dev] * 5


# ---------------------------------------------------------------------------
# 18. gdn_graph & engine malformed JSON, fla_pin _keep, default num_hidden_layers
# ---------------------------------------------------------------------------


def test_gdn_and_mlx_malformed_json_fla_pin_corrupt_entry_and_default_num_layers(tmp_path, monkeypatch):
    """Malformed JSON, unhashable layer_types, omitted Qwen3.5 num_hidden_layers, and corrupt fla_pin entries."""
    def write_cfg(name, text):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(text, encoding="utf-8")
        return d

    # 1. Non-dict JSON in config.json handled cleanly by _decoder_config, is_gdn, and MLX refusal helpers.
    for name, raw in (("json_list", "[1, 2, 3]"), ("json_num", "42"), ("json_str", '"hi"'), ("json_null", "null")):
        d = write_cfg(name, raw)
        assert gdn_graph._decoder_config(d) is None
        assert gdn_graph.is_gdn(d) is False
        assert mlx_sliding_mistral_refused(d) is None
        assert mlx_sliding_window_refused(d) is None
        assert mlx_activation_refused(d) is None

    # Corrupt non-dict text_config does not crash or false-positive.
    bad_tc = write_cfg("bad_tc", json.dumps({"model_type": "qwen3_5", "text_config": "bad"}))
    assert gdn_graph._decoder_config(bad_tc) is None
    assert gdn_graph.is_gdn(bad_tc) is False
    bad_tc_mistral = write_cfg("bad_tc_m", json.dumps({"model_type": "mistral", "sliding_window": 4, "text_config": 99}))
    assert mlx_sliding_mistral_refused(bad_tc_mistral) is not None
    assert mlx_activation_refused(bad_tc_mistral) is None

    # 2. Unhashable elements in layer_types return False without TypeError.
    unhash = write_cfg("unhash_lt", json.dumps({"model_type": "qwen3_5_text", "layer_types": [{"a": 1}, ["b"]]}))
    assert gdn_graph.is_gdn(unhash) is False

    # 3. Bare stub omitting layer_types/num_hidden_layers/full_attention_interval returns (); compact config with
    # full_attention_interval defaults num_hidden_layers to 32 (HF default); explicit invalid values return ().
    bare_stub = write_cfg("q35_bare", json.dumps({"model_type": "qwen3_5_text"}))
    assert gdn_graph._qwen35_layer_types({"model_type": "qwen3_5_text"}) == ()
    assert gdn_graph.is_gdn(bare_stub) is False
    omitted_n = write_cfg("q35_omit_n", json.dumps({"model_type": "qwen3_5_text", "full_attention_interval": 4}))
    assert len(gdn_graph._qwen35_layer_types({"model_type": "qwen3_5_text", "full_attention_interval": 4})) == 32
    assert gdn_graph.is_gdn(omitted_n) is True
    for bad_n in (0, -4, True, "32", None):
        assert gdn_graph._qwen35_layer_types({"model_type": "qwen3_5_text", "num_hidden_layers": bad_n}) == ()
        d_bad = write_cfg(f"q35_bad_n_{type(bad_n).__name__}_{bad_n}",
                          json.dumps({"model_type": "qwen3_5_text", "num_hidden_layers": bad_n}))
        assert gdn_graph.is_gdn(d_bad) is False

    # 4. fla_pin installs _keep when a kept table holds a corrupt non-dict non-None kernel entry.
    keep_path = tmp_path / "kept_fla.json"
    keep_path.write_text(
        json.dumps({"gpu": "FakeGPU", "fla": "0.5.0", "kernels": {"k_str": "corrupt", "k_int": 123, "k_list": []}}),
        encoding="utf-8",
    )
    fake_triton = types.ModuleType("triton")
    fake_rt = types.ModuleType("triton.runtime")
    fake_at = types.ModuleType("triton.runtime.autotuner")
    fake_at.Config = lambda *a, **k: None
    fake_fla = types.ModuleType("fla")
    fake_fla.__version__ = "0.5.0"
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.runtime", fake_rt)
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", fake_at)
    monkeypatch.setitem(sys.modules, "fla", fake_fla)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "FakeGPU")
    monkeypatch.setattr(gdn_graph, "kept_fla_configs", lambda: keep_path)

    tuners = {k: SimpleNamespace(cache={}, run=lambda *a, **kw: None) for k in ("k_str", "k_int", "k_list")}
    monkeypatch.setattr(gdn_graph, "_fla_autotuners", lambda: tuners)
    assert gdn_graph.fla_pin(tmp_path / "missing_shipped.json") == 0
    for name, t in tuners.items():
        assert getattr(t.run, "_basal_keep", False) is True, f"_keep not installed for {name}"


# ---------------------------------------------------------------------------
# 19. mlx_forward._stacked([]) and urlutil.join_url suffix fragment rejection
# ---------------------------------------------------------------------------


def test_mlx_forward_stacked_empty_returns_none():
    _require_mlx()
    from basal import mlx_forward

    assert mlx_forward._stacked([]) is None
    assert mlx_forward._stacked(()) is None


def test_urlutil_join_url_rejects_fragments_in_suffix():
    """urlutil.join_url rejects '#' fragments in suffix as well as base, while preserving valid queries."""
    for bad_suffix in ("/v1/models#frag", "/health?k=1#top", "#only"):
        with pytest.raises(ValueError, match="fragment"):
            urlutil.join_url("http://127.0.0.1:8080/proxy", bad_suffix)
    assert urlutil.join_url("http://127.0.0.1:8080/proxy?a=1", "/v1/models?b=2") == (
        "http://127.0.0.1:8080/proxy/v1/models?a=1&b=2"
    )


# ---------------------------------------------------------------------------
# 20. MPSBackend(shared=False) EagerBackend._eager_forward MRO dispatch & parity
# ---------------------------------------------------------------------------


def test_mps_unshared_noncausal_gemma4_and_llama_short_and_long_match_hf(tmp_path):
    """MPSBackend(..., shared=False) routes EagerBackend's keyword forwards (_batch, _whole) to EagerBackend._forward
    instead of GraphBackend._forward on non-causal Gemma 4 and non-causal Llama, including > 2048 tokens."""
    g4_dir = tmp_path / "g4_bidir_mps_unshared"
    torch.manual_seed(17)
    g4_cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        final_logit_softcapping=15.0,
        use_bidirectional_attention="all",
        max_position_embeddings=4096,
        pad_token_id=0,
        eos_token_id=1,
    )
    m_g4 = Gemma4ForCausalLM(g4_cfg).eval()
    with torch.no_grad():
        m_g4.model.embed_tokens.weight.div_(30.0)
    g4_dir.mkdir(parents=True, exist_ok=True)
    m_g4.save_pretrained(g4_dir)
    _tiny_tok(g4_dir, vocab_size=64)

    be_g4 = MPSBackend(str(g4_dir), dtype="float32", shared=False, device="cpu")
    assert type(be_g4) is MPSBackend and be_g4.g4 is None and be_g4._is_noncausal() is True

    short_a = [3, 7, 11, 15]  # len=4
    short_b = [4, 8, 12, 16, 20, 24, 28]
    long_g4 = [((i * 7) % 58) + 3 for i in range(2100)]  # > CHUNK (2048), exercises _whole
    ans = [30, 34, 41]

    ref_short_a = _hf_probs(m_g4, short_a, ans)
    ref_short_b = _hf_probs(m_g4, short_b, ans)
    ref_long_g4 = _hf_probs(m_g4, long_g4, ans)

    got_run = be_g4.run([short_a, short_b, long_g4], [ans, ans, ans])
    assert np.allclose(got_run[0], ref_short_a, atol=1e-5)
    assert np.allclose(got_run[1], ref_short_b, atol=1e-5)
    assert np.allclose(got_run[2], ref_long_g4, atol=1e-5)

    got_shared = be_g4.run_shared([([short_a, short_b], [ans, ans]), ([long_g4], [ans])])
    assert np.allclose(got_shared[0][0], ref_short_a, atol=1e-5)
    assert np.allclose(got_shared[0][1], ref_short_b, atol=1e-5)
    assert np.allclose(got_shared[1][0], ref_long_g4, atol=1e-5)

    # Non-causal Llama (is_causal=False) also runs via MPSBackend(shared=False) on both run() and run_shared().
    ll_nc_dir = tmp_path / "llama_nc_mps_unshared"
    m_nc = _make_llama(ll_nc_dir, is_causal=False, max_pos=128)
    be_nc = MPSBackend(str(ll_nc_dir), dtype="float32", shared=False, device="cpu")
    toks_nc = [3, 9, 14, 22, 5, 18]
    ref_nc = _hf_probs(m_nc, toks_nc, ans)
    assert np.allclose(be_nc.run([toks_nc], [ans])[0], ref_nc, atol=1e-5)
    assert np.allclose(be_nc.run_shared([([toks_nc], [ans])])[0][0], ref_nc, atol=1e-5)


def test_mps_unshared_qwen35_and_sliding_window_mistral_qwen2_match_hf(tmp_path, monkeypatch):
    """MPSBackend(..., shared=False) runs EagerBackend forwards on Qwen3.5 and sliding-window Mistral/Qwen2."""
    import inspect
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35_mod

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update"):
        if hasattr(q35_mod, name):
            monkeypatch.setattr(q35_mod, name, inspect.unwrap(getattr(q35_mod, name)))

    # 1. Tiny Qwen3.5 (hybrid linear_attention + full_attention), both batched short and > CHUNK (_chunked).
    q35_dir = tmp_path / "tiny_qwen35_mps"
    torch.manual_seed(0)
    q35_cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    m_q35 = Qwen3_5ForCausalLM(q35_cfg).eval()
    q35_dir.mkdir(parents=True, exist_ok=True)
    m_q35.save_pretrained(q35_dir)
    _tiny_tok(q35_dir, vocab_size=64)

    be_q35 = MPSBackend(str(q35_dir), dtype="float32", shared=False, device="cpu")
    assert type(be_q35) is MPSBackend
    p1, p2, p_long = [3, 5, 7, 9], [4, 6, 8, 10, 12, 14], [((i * 5) % 55) + 3 for i in range(25)]
    ans = [40, 41, 42]
    ref_q35 = [_hf_probs(m_q35, p, ans) for p in (p1, p2, p_long)]
    got_q35 = be_q35.run([p1, p2, p_long], [ans, ans, ans])
    for got, ref in zip(got_q35, ref_q35):
        assert np.allclose(got, ref, atol=1e-5)
    got_q35_sh = be_q35.run_shared([([p1, p2], [ans, ans]), ([p_long], [ans])])
    assert np.allclose(got_q35_sh[0][0], ref_q35[0], atol=1e-5)
    assert np.allclose(got_q35_sh[0][1], ref_q35[1], atol=1e-5)
    assert np.allclose(got_q35_sh[1][0], ref_q35[2], atol=1e-5)
    # Also exercise Qwen3.5 _chunked DynamicCache continuation on MPSBackend(shared=False).
    monkeypatch.setattr(be_q35, "CHUNK", 8)
    assert np.allclose(be_q35.run([p_long], [ans])[0], ref_q35[2], atol=1e-5)
    assert np.allclose(be_q35.run_shared([([p_long], [ans])])[0][0], ref_q35[2], atol=1e-5)

    # 2. Sliding-window Mistral and Qwen2 (sliding_window=3).
    m_dir = tmp_path / "mistral_sw3_mps"
    torch.manual_seed(74)
    mc = MistralConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=3,
        max_position_embeddings=128, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1,
    )
    m_mis = MistralForCausalLM(mc).eval()
    m_dir.mkdir(parents=True, exist_ok=True)
    m_mis.save_pretrained(m_dir)
    _tiny_tok(m_dir, vocab_size=64)

    q2_dir = tmp_path / "qwen2_sw3_mps"
    m_q2 = _make_qwen(Qwen2ForCausalLM, Qwen2Config, q2_dir, use_sliding_window=True, sliding_window=3,
                      max_window_layers=0)

    sw_short = [3, 8, 13, 18]
    sw_mid = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36]
    for d, ref_model in ((m_dir, m_mis), (q2_dir, m_q2)):
        be_sw = MPSBackend(str(d), dtype="float32", shared=False, device="cpu")
        r_short = _hf_probs(ref_model, sw_short, ans)
        r_mid = _hf_probs(ref_model, sw_mid, ans)
        got = be_sw.run([sw_short, sw_mid], [ans, ans])
        assert np.allclose(got[0], r_short, atol=1e-5)
        assert np.allclose(got[1], r_mid, atol=1e-5)
        got_sh = be_sw.run_shared([([sw_short, sw_mid], [ans, ans])])
        assert np.allclose(got_sh[0][0], r_short, atol=1e-5)
        assert np.allclose(got_sh[0][1], r_mid, atol=1e-5)


def test_mps_causal_llama_unshared_and_shared_including_over_3072_long_match_hf(tmp_path):
    """Causal Llama matches HF on both MPSBackend(shared=False) (including > 2048 _chunked) and MPSBackend(shared=True)
    (including > 3072 tokens exercising GraphBackend._long -> GraphBackend._forward and _tree_cache)."""
    ll_dir = tmp_path / "llama_causal_mps"
    m_ll = _make_llama(ll_dir, max_pos=4096)

    short_1 = [3, 7, 11, 19]
    short_2 = [3, 7, 11, 23, 29]
    long_root = [((i * 11) % 57) + 3 for i in range(3100)]  # > LENS[-1] (3072) and > CHUNK (2048)
    long_single = long_root + [17, 21]
    long_branch_a = long_root + [17, 21, 25]
    long_branch_b = long_root + [17, 31, 35]
    ans = [11, 22, 33]

    ref_s1 = _hf_probs(m_ll, short_1, ans)
    ref_s2 = _hf_probs(m_ll, short_2, ans)
    ref_ls = _hf_probs(m_ll, long_single, ans)
    ref_ba = _hf_probs(m_ll, long_branch_a, ans)
    ref_bb = _hf_probs(m_ll, long_branch_b, ans)

    # 1. MPSBackend(shared=False): exercises EagerBackend._batch and EagerBackend._chunked (> 2048).
    be_unshared = MPSBackend(str(ll_dir), dtype="float32", shared=False, device="cpu")
    got_u_run = be_unshared.run([short_1, short_2, long_single], [ans, ans, ans])
    assert np.allclose(got_u_run[0], ref_s1, atol=1e-5)
    assert np.allclose(got_u_run[1], ref_s2, atol=1e-5)
    assert np.allclose(got_u_run[2], ref_ls, atol=1e-5)

    got_u_sh = be_unshared.run_shared([([short_1, short_2], [ans, ans]), ([long_branch_a, long_branch_b], [ans, ans])])
    assert np.allclose(got_u_sh[0][0], ref_s1, atol=1e-5)
    assert np.allclose(got_u_sh[0][1], ref_s2, atol=1e-5)
    assert np.allclose(got_u_sh[1][0], ref_ba, atol=1e-5)
    assert np.allclose(got_u_sh[1][1], ref_bb, atol=1e-5)

    # 2. MPSBackend(shared=True): exercises _forward_masked (<= 3072) and _long (> 3072 single + branched).
    be_shared = MPSBackend(str(ll_dir), dtype="float32", shared=True, device="cpu")
    got_s_run = be_shared.run([short_1, long_single], [ans, ans])
    assert np.allclose(got_s_run[0], ref_s1, atol=1e-5)
    assert np.allclose(got_s_run[1], ref_ls, atol=1e-5)

    got_s_sh = be_shared.run_shared([
        ([short_1, short_2], [ans, ans]),
        ([long_single], [ans]),
        ([long_branch_a, long_branch_b], [ans, ans]),
    ])
    assert np.allclose(got_s_sh[0][0], ref_s1, atol=1e-5)
    assert np.allclose(got_s_sh[0][1], ref_s2, atol=1e-5)
    assert np.allclose(got_s_sh[1][0], ref_ls, atol=1e-5)
    assert np.allclose(got_s_sh[2][0], ref_ba, atol=1e-5)
    assert np.allclose(got_s_sh[2][1], ref_bb, atol=1e-5)


def test_eager_forward_honors_instance_monkeypatch_and_subclass_override():
    """_eager_forward honors instance __dict__['_forward'], plain EagerBackend subclass overrides, and routes
    MPSBackend to EagerBackend._forward (including run_media)."""
    # 1. Instance monkeypatch on MPSBackend (e.g. run_media / tests assigning be._forward = spy).
    seen = []
    mps_be = MPSBackend.__new__(MPSBackend)
    mps_be.lock, mps_be.media_lock = threading.Lock(), threading.Lock()
    mps_be.tok = SimpleNamespace(apply_chat_template=lambda msgs, **_: "prompt", pad_token_id=0)
    mps_be.prefill, mps_be.g4, mps_be.dev = "", None, torch.device("cpu")
    mps_be.model = SimpleNamespace(dtype=torch.float32, config=SimpleNamespace())
    mps_be._head_in = torch.zeros(1, 1, 4)
    mps_be._codes = lambda h, lids: [[0.25, 0.75]]
    mps_be._mps_release = lambda: None

    # Without instance override, type(mps_be)._forward is GraphBackend._forward, so _eager_forward calls EagerBackend._forward.
    mps_be.sdpa_kernels = None
    mps_be._is_gemma4_cuda = False
    mps_be.model = lambda **kw: seen.append(("model", sorted(kw))) or SimpleNamespace(past_key_values=None)
    mps_be.model.dtype = torch.float32
    mps_be.model.config = SimpleNamespace()
    mps_be.proc = lambda **_: {"input_ids": torch.tensor([[5, 6]])}
    out = mps_be.run_media([[{"role": "user", "content": "hi"}]], [[1, 2]], None, None, 0)
    assert out == [([0.25, 0.75], 2, 0)]
    assert seen == [("model", ["input_ids", "logits_to_keep"])]

    # With instance override be._forward = spy, _eager_forward calls spy.
    mps_be._forward = lambda **kw: seen.append(("spy", sorted(kw)))
    mps_be.run_media([[{"role": "user", "content": "hi"}]], [[1, 2]], None, None, 0)
    assert seen[-1] == ("spy", ["input_ids", "logits_to_keep"])

    # 2. Plain EagerBackend subclass overriding _forward is called by _eager_forward.
    class CustomEager(EagerBackend):
        def _forward(self, **kw):
            seen.append(("sub", sorted(kw)))
            return "sub_ok"

    sub = CustomEager.__new__(CustomEager)
    assert sub._eager_forward(input_ids=None) == "sub_ok"
    assert seen[-1] == ("sub", ["input_ids"])


