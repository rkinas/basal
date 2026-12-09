"""Regression tests for MLX RoPE frequency resolution, MLX indexed shard discovery, Cohere/Granite output logit
scaling and MLX tied head resolution, Mamba eager long-prompt fallback, NVFP4Linear.part() restored scales,
VarLoop W4A16 canonical layer specs and metadata validation, GraphBackend prefix-bidirectional cache keys, and
TPU RoPE per-op dtype rounding."""
import ast
import copy
import importlib
import json
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import (
    CohereConfig,
    CohereForCausalLM,
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Mamba2Config,
    Mamba2ForCausalLM,
    MambaConfig,
    MambaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from basal import nvfp4
from basal.engine import (
    EagerBackend,
    GraphBackend,
    MLXBackend,
    StateCache,
    _safetensors_shards,
    mlx_config_overrides,
    qwen35_norms,
)
from basal.readout import CodeReadout, logit_scales_of


def _eager_stub(model):
    """Build a CPU EagerBackend around an in-memory HF causal LM without requiring tokenizer files."""
    be = EagerBackend.__new__(EagerBackend)
    be.model = model
    be.dev = torch.device("cpu")
    be.sdpa_kernels = None
    be._is_gemma4_cuda = False
    be.varloop = None
    be.g4 = None
    be.lock = threading.Lock()
    be.tok = SimpleNamespace(pad_token_id=0)
    be.head = model.get_output_embeddings()
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    be.softcap = getattr(cfg, "final_logit_softcapping", None)
    be.logit_scale, be.logits_scaling = logit_scales_of(cfg)
    be._head_in = None
    be.head.register_forward_hook(be._grab)
    be.rope_limit = None
    return be


def _hf_reference(model, toks, lids):
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            logits = model(input_ids=torch.tensor([t])).logits[0, -1, ids].float()
            out.append(torch.softmax(logits, -1).tolist())
    return out


# ---------------------------------------------------------------------------
# 1. MLX RoPE frequency precedence and model-family defaults
# ---------------------------------------------------------------------------


def test_mlx_config_overrides_rope_precedence_and_model_defaults():
    # Nested rope_parameters["rope_theta"] takes precedence over legacy top-level rope_theta.
    ov_llama = mlx_config_overrides({
        "model_type": "llama",
        "tie_word_embeddings": False,
        "rope_theta": 10.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    })
    assert ov_llama["rope_theta"] == 10000.0

    # Omitted RoPE fields resolve Transformers model-family defaults whenever mlx-lm defaults differ.
    ov_qwen2 = mlx_config_overrides({"model_type": "qwen2"})
    assert ov_qwen2["rope_theta"] == 10000.0
    assert ov_qwen2["tie_word_embeddings"] is False

    ov_qwen3 = mlx_config_overrides({"model_type": "qwen3"})
    assert ov_qwen3["rope_theta"] == 10000.0

    ov_cohere = mlx_config_overrides({"model_type": "cohere"})
    assert ov_cohere["rope_theta"] == 500000.0

    ov_cohere2 = mlx_config_overrides({"model_type": "cohere2"})
    assert ov_cohere2["rope_theta"] == 10000.0

    ov_granite = mlx_config_overrides({"model_type": "granite"})
    assert ov_granite["rope_theta"] == 10000.0
    assert ov_granite["tie_word_embeddings"] is False

    ov_q35 = mlx_config_overrides({"model_type": "qwen3_5_text"})
    assert ov_q35["model_type"] == "qwen3_5"
    assert ov_q35["rope_theta"] == 10000.0
    assert ov_q35["rope_parameters"]["rope_theta"] == 10000.0

    # Multimodal wrapper propagates text_config overrides.
    wrapped = mlx_config_overrides({"model_type": "vlm", "text_config": {"model_type": "qwen2"}})
    assert wrapped["text_config"]["rope_theta"] == 10000.0

    # Plain Llama with matching defaults emits no redundant overrides.
    assert mlx_config_overrides({"model_type": "llama", "tie_word_embeddings": False}) == {}


@pytest.mark.parametrize("forward", MLXBackend.FORWARDS)
def test_mlx_llama_nested_rope_theta_beats_legacy_matches_hf(tmp_path, forward):
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model
    from tests.test_mlx import mlx_stub

    torch.manual_seed(101)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" not in name:
                p.mul_(4.0)
    m.save_pretrained(tmp_path)

    cfg_p = tmp_path / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d["rope_theta"] = 10.0  # legacy value that must lose to nested rope_parameters["rope_theta"]
    cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")

    ref_model = LlamaForCausalLM.from_pretrained(tmp_path).eval()
    assert ref_model.config.rope_parameters["rope_theta"] == 10000.0

    toks = [list(range(1, 55)), list(range(5, 61))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(ref_model, toks, lids)

    be = mlx_stub(tmp_path, forward=forward)
    assert float(be.lm.args.rope_theta) == 10000.0
    got = be.run(toks, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (forward, r, g)

    # Guard: loading raw without overrides uses legacy rope_theta=10.0 and diverges materially.
    if forward == "mlx-lm":
        raw_model, _ = load_model(tmp_path)
        assert float(raw_model.args.rope_theta) == 10.0
        be.model = raw_model
        be._wrows = {}
        bad = be.run(toks, lids)
        assert max(abs(a - b) for r, g in zip(ref, bad) for a, b in zip(r, g)) > 1e-2


def test_mlx_qwen2_omitted_rope_theta_uses_hf_default_matches_hf(tmp_path):
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model
    from tests.test_mlx import mlx_stub

    torch.manual_seed(103)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" not in name:
                p.mul_(4.0)
    m.save_pretrained(tmp_path)

    cfg_p = tmp_path / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d.pop("rope_theta", None)
    cfg_d.pop("rope_parameters", None)
    cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")

    ref_model = Qwen2ForCausalLM.from_pretrained(tmp_path).eval()
    assert ref_model.config.rope_parameters["rope_theta"] == 10000.0

    toks = [list(range(1, 55)), list(range(5, 61))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(ref_model, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert float(be.lm.args.rope_theta) == 10000.0
    got = be.run(toks, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (r, g)

    # Guard: raw load_model defaults Qwen2 to rope_theta=1_000_000 and diverges.
    raw_model, _ = load_model(tmp_path, model_config={"tie_word_embeddings": False})
    assert float(raw_model.args.rope_theta) == 1000000.0
    be.model = raw_model
    be._wrows = {}
    bad = be.run(toks, lids)
    assert max(abs(a - b) for r, g in zip(ref, bad) for a, b in zip(r, g)) > 1e-2


# ---------------------------------------------------------------------------
# 2. MLX indexed shard discovery and Qwen3.5 norm inspection
# ---------------------------------------------------------------------------


def _make_indexed_subdir_llama(dst, seed=107):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(4.0)
    m.save_pretrained(dst)
    (dst / "weights").mkdir()
    src_file = dst / "model.safetensors"
    shard_file = dst / "weights" / "shard.safetensors"
    src_file.rename(shard_file)
    sd = m.state_dict()
    index = {"metadata": {}, "weight_map": {k: "weights/shard.safetensors" for k in sd}}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return m, sd


def test_mlx_indexed_subdir_shard_ignores_unindexed_top_level_backup(tmp_path):
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    m, sd = _make_indexed_subdir_llama(tmp_path)
    toks = [list(range(1, 25)), list(range(5, 31))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m, toks, lids)

    # 1. Valid checkpoint with shard under weights/shard.safetensors loads and matches eager HF.
    be = mlx_stub(tmp_path, forward="mlx-lm")
    got = be.run(toks, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # 2. Adding an unindexed top-level model-backup.safetensors with swapped head rows does NOT affect MLX.
    poisoned = {k: v.clone() for k, v in sd.items()}
    poisoned["lm_head.weight"] = poisoned["lm_head.weight"].flip(0)
    save_file(poisoned, str(tmp_path / "model-backup.safetensors"))

    be_with_backup = mlx_stub(tmp_path, forward="mlx-lm")
    got_with_backup = be_with_backup.run(toks, lids)
    for r, g in zip(ref, got_with_backup):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # 3. Lazy loading path (quant="q8") also works on indexed subdir shards.
    be_q8 = mlx_stub(tmp_path, quant="q8", forward="mlx-lm")
    got_q8 = be_q8.run(toks, lids)
    assert len(got_q8) == 2 and all(abs(sum(row) - 1.0) < 1e-5 for row in got_q8)


def test_mlx_indexed_missing_or_malformed_shard_refused_never_falls_back(tmp_path):
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    _, sd = _make_indexed_subdir_llama(tmp_path)
    save_file(sd, str(tmp_path / "model-backup.safetensors"))

    # Remove the indexed shard while keeping a valid top-level backup: must raise, never fall back.
    (tmp_path / "weights" / "shard.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="weights/shard.safetensors"):
        mlx_stub(tmp_path, forward="mlx-lm")

    # Unsafe traversal paths, absolute paths, empty weight_map, and malformed JSON are refused.
    for bad_payload in (
        "{not json",
        json.dumps([]),
        json.dumps({"weight_map": {}}),
        json.dumps({"weight_map": {"model.norm.weight": "../escape.safetensors"}}),
        json.dumps({"weight_map": {"model.norm.weight": "weights/../../escape.safetensors"}}),
        json.dumps({"weight_map": {"model.norm.weight": "/etc/passwd"}}),
        json.dumps({"weight_map": {"model.norm.weight": r"..\escape.safetensors"}}),
    ):
        (tmp_path / "model.safetensors.index.json").write_text(bad_payload, encoding="utf-8")
        with pytest.raises(ValueError):
            _safetensors_shards(tmp_path)


def test_qwen35_norms_respects_safetensors_index_subdirs_and_ignores_backup(tmp_path):
    from tests.test_mlx import tiny_qwen35

    m = tiny_qwen35(tmp_path, torch.bfloat16)
    sd = m.state_dict()
    (tmp_path / "weights").mkdir()
    (tmp_path / "model.safetensors").rename(tmp_path / "weights" / "shard.safetensors")
    index = {"metadata": {}, "weight_map": {k: "weights/shard.safetensors" for k in sd}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    # Add an unindexed top-level backup with transposed conv1d (MLX shape) and poisoned norm weights.
    poisoned = {}
    for k, v in sd.items():
        if "conv1d.weight" in k:
            poisoned[k] = v.transpose(1, 2).contiguous()
        elif k.endswith("norm.weight"):
            poisoned[k] = torch.full_like(v, 99.0)
        else:
            poisoned[k] = v.clone()
    save_file(poisoned, str(tmp_path / "model-backup.safetensors"), metadata={"format": "mlx"})

    got = qwen35_norms(tmp_path)
    assert set(got) == {k for k in sd if k.endswith("norm.weight") and ".linear_attn." not in k}
    for k, v in got.items():
        assert v.dtype == torch.float32 and torch.equal(v, 1.0 + sd[k].float())

    # Removing the indexed shard must fail even with model-backup.safetensors present.
    (tmp_path / "weights" / "shard.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="weights/shard.safetensors"):
        qwen35_norms(tmp_path)


# ---------------------------------------------------------------------------
# 3. Cohere & Granite output logit scaling + Cohere MLX tied head
# ---------------------------------------------------------------------------


def test_code_readout_logit_scale_and_logits_scaling():
    assert logit_scales_of(SimpleNamespace(logit_scale=0.0625)) == (0.0625, None)
    assert logit_scales_of(SimpleNamespace(logit_scale=1.0)) == (None, None)
    assert logit_scales_of(SimpleNamespace(logit_scale=0.0)) == (0.0, None)
    assert logit_scales_of(SimpleNamespace(logits_scaling=8.0)) == (None, 8.0)
    assert logit_scales_of(SimpleNamespace(logits_scaling=1.0)) == (None, None)

    torch.manual_seed(5)
    head = torch.nn.Linear(16, 32, bias=True)
    h = torch.randn(2, 16)
    lids = [[1, 3, 5], [2, 4, 6, 8]]
    full = head(h).float()

    # Multiplier (Cohere)
    rd_mul = CodeReadout(head, logit_scale=0.0625)
    p_mul = rd_mul.probs(h, lids)
    p_mul_each = rd_mul.probs_each(h, lids)
    for row_idx, ids in enumerate(lids):
        want = torch.softmax(full[row_idx, ids] * 0.0625, -1).tolist()
        assert max(abs(a - b) for a, b in zip(want, p_mul[row_idx])) < 1e-6
        assert max(abs(a - b) for a, b in zip(want, p_mul_each[row_idx])) < 1e-6

    # Divisor (Granite)
    rd_div = CodeReadout(head, logits_scaling=8.0)
    p_div = rd_div.probs(h, lids)
    p_div_each = rd_div.probs_each(h, lids)
    for row_idx, ids in enumerate(lids):
        want = torch.softmax(full[row_idx, ids] / 8.0, -1).tolist()
        assert max(abs(a - b) for a, b in zip(want, p_div[row_idx])) < 1e-6
        assert max(abs(a - b) for a, b in zip(want, p_div_each[row_idx])) < 1e-6


def test_cohere_default_logit_scale_and_tied_head_match_hf_eager_and_mlx(tmp_path):
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    torch.manual_seed(201)
    cfg = CohereConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    assert cfg.logit_scale == 0.0625
    m = CohereForCausalLM(cfg).eval()
    with torch.no_grad():
        # Amplify tied embeddings so logit_scale=0.0625 changes probabilities dramatically.
        m.model.embed_tokens.weight.mul_(4.0)
    m.save_pretrained(tmp_path)

    toks = [list(range(1, 25)), list(range(1, 15)) + [20, 21, 22, 23]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m, toks, lids)

    # Eager backend
    eb = _eager_stub(m)
    assert eb.logit_scale == 0.0625 and eb.logits_scaling is None
    for got in (eb.run(toks, lids), eb.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # MLX backend (tied head without args.tie_word_embeddings + both _code_rows and _head paths)
    mb = mlx_stub(tmp_path, forward="mlx-lm")
    assert not hasattr(mb.lm.args, "tie_word_embeddings")
    assert mb._tied_head() is True
    assert mb.logit_scale == 0.0625 and mb.logits_scaling is None
    for got in (mb.run(toks, lids), mb.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # Exercise the fallback _head(h) path (used when head is quantized and _code_rows returns None).
    orig_code_rows = mb._code_rows
    mb._code_rows = lambda _key: None
    try:
        got_head = mb.run(toks, lids)
        for r, g in zip(ref, got_head):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4
    finally:
        mb._code_rows = orig_code_rows

    # Guard: without logit_scale, probabilities diverge strongly.
    mb.logit_scale = None
    unscaled = mb.run(toks, lids)
    assert max(abs(a - b) for r, g in zip(ref, unscaled) for a, b in zip(r, g)) > 0.05


def test_granite_logits_scaling_matches_hf_eager_and_mlx(tmp_path):
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    torch.manual_seed(203)
    cfg = GraniteConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        logits_scaling=8.0,
    )
    m = GraniteForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(4.0)
    m.save_pretrained(tmp_path)

    toks = [list(range(1, 25)), list(range(1, 15)) + [20, 21, 22, 23]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m, toks, lids)

    # Eager backend
    eb = _eager_stub(m)
    assert eb.logit_scale is None and eb.logits_scaling == 8.0
    for got in (eb.run(toks, lids), eb.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # MLX backend (both _code_rows and _head paths)
    mb = mlx_stub(tmp_path, forward="mlx-lm")
    assert mb.logit_scale is None and mb.logits_scaling == 8.0
    for got in (mb.run(toks, lids), mb.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    orig_code_rows = mb._code_rows
    mb._code_rows = lambda _key: None
    try:
        got_head = mb.run(toks, lids)
        for r, g in zip(ref, got_head):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4
    finally:
        mb._code_rows = orig_code_rows

    # Guard: without logits_scaling, probabilities diverge strongly.
    mb.logits_scaling = None
    unscaled = mb.run(toks, lids)
    assert max(abs(a - b) for r, g in zip(ref, unscaled) for a, b in zip(r, g)) > 0.05


# ---------------------------------------------------------------------------
# 4. Mamba eager fallback above 2,048 tokens
# ---------------------------------------------------------------------------


def test_mamba_eager_over_2048_tokens_falls_back_to_whole_and_matches_hf():
    torch.manual_seed(301)
    cfg = MambaConfig(
        vocab_size=64,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=1,
        conv_kernel=4,
        expand=2,
    )
    m = MambaForCausalLM(cfg).eval()
    be = _eager_stub(m)
    assert be._supports_chunked_kv() is False

    prompt = [((i * 7 + 3) % 60) + 1 for i in range(2049)]
    lids = [10, 11, 12, 13]
    ref = _hf_reference(m, [prompt], [lids])[0]

    got_run = be.run([prompt], [lids])[0]
    assert max(abs(a - b) for a, b in zip(ref, got_run)) < 1e-5

    # Calling _chunked directly also routes cleanly to _whole without crashing on past_key_values.
    got_chunked = be._chunked(prompt, lids)
    assert max(abs(a - b) for a, b in zip(ref, got_chunked)) < 1e-5


def test_mamba2_eager_fallback_matches_hf():
    torch.manual_seed(303)
    cfg = Mamba2Config(
        vocab_size=64,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=1,
        conv_kernel=4,
        expand=2,
        num_heads=4,
        head_dim=16,
        n_groups=1,
    )
    m = Mamba2ForCausalLM(cfg).eval()
    be = _eager_stub(m)
    assert be._supports_chunked_kv() is False
    be.CHUNK = 16
    prompt = [((i * 5 + 1) % 60) + 1 for i in range(25)]
    lids = [10, 11, 12, 13]
    ref = _hf_reference(m, [prompt], [lids])[0]
    got = be.run([prompt], [lids])[0]
    assert max(abs(a - b) for a, b in zip(ref, got)) < 1e-5


# ---------------------------------------------------------------------------
# 5. Restored NVFP4Linear.part() scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("assign", [False, True])
def test_nvfp4_linear_part_uses_restored_state_dict_scales(bias, assign):
    torch.manual_seed(401)
    lin_src = torch.nn.Linear(256, 256, bias=bias)
    lin_dst = torch.nn.Linear(256, 256, bias=bias)
    with torch.no_grad():
        lin_src.weight.mul_(3.0)
        lin_dst.weight.mul_(0.1)

    source = nvfp4.NVFP4Linear.of(lin_src, amax=8.0)
    restored = nvfp4.NVFP4Linear.of(lin_dst, amax=0.25)
    assert not torch.equal(restored.alpha, source.alpha)
    assert not torch.equal(restored.inv_g, source.inv_g)

    restored.load_state_dict(source.state_dict(), assign=assign)

    x = torch.randn(17, 256, dtype=torch.bfloat16)
    y_full = restored(x)
    y_part = restored.part(128, 128)(x)
    y_src_part = source.part(128, 128)(x)

    assert torch.equal(y_part, y_src_part)
    assert torch.equal(y_part, y_full[..., 128:256])
    assert torch.equal(restored.part(128, 128).alpha, source.alpha)
    assert torch.equal(restored.part(128, 128).inv_g, source.inv_g)


# ---------------------------------------------------------------------------
# 6. VarLoop canonical layer list and strict metadata validation
# ---------------------------------------------------------------------------


def test_varloop_u1_a16_canonical_layer_spec_and_cache_key(tmp_path, monkeypatch):
    from basal import varloop_graph as vg
    from tests import test_varloop as tv

    xdg = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    for k in ("VARLOOP_FP8_EXPERTS", "VARLOOP_U1_A16_LAYERS", "VARLOOP_U1_A16_EMBED"):
        monkeypatch.delenv(k, raising=False)

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "vl_canon", n_layers=8, D=64, awaken=True, seed=501)

    specs = []
    cache_files = []
    for raw in ("2,1", "1,2", "1, 2, 1", " 2 , 1 , 2 "):
        monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", raw)
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8=None)
        specs.append(g.u1_a16_stats["spec"])
        cache_files.append(g.u1_a16_stats["cache_file"])
        assert g.signature_options()["u1_a16_layers"] == "1,2"

    assert specs == ["1,2", "1,2", "1,2", "1,2"]
    assert len(set(cache_files)) == 1

    # Empty comma/whitespace spec with pack_emb=1 canonicalizes to "none".
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", " , ")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    g_emb = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8=None)
    assert g_emb.u1_a16_stats["spec"] == "none"
    assert g_emb.signature_options()["u1_a16_layers"] == "none"

    # Empty comma/whitespace spec without pack_emb skips quantization cleanly.
    monkeypatch.delenv("VARLOOP_U1_A16_EMBED", raising=False)
    g_none = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8=None)
    assert g_none.u1_a16_stats is None


def test_varloop_u1_a16_canonical_named_sets(tmp_path, monkeypatch):
    from basal import varloop_graph as vg

    outer17 = sorted({1, 2, 3, 4, 6, 7, 8, 9, 10, 37, 38, 39, 40, 42, 43, 44, 45})
    sliding37 = sorted({
        1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
        24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 37, 38, 39, 40, 42, 43, 44, 45,
    })
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    for raw_list, want in ((list(reversed(outer17)), "outer17"), (list(reversed(sliding37)), "sliding37")):
        g = vg.VarLoopGemma4Graph.__new__(vg.VarLoopGemma4Graph)
        layers = [SimpleNamespace(self_attn=SimpleNamespace(), mlp=SimpleNamespace()) for _ in range(48)]
        torch.manual_seed(502)
        layers[1].self_attn.q_proj = torch.nn.Linear(64, 64, bias=False)
        g.layers = layers
        g.gu = {}
        g.lm = SimpleNamespace(norm=SimpleNamespace(weight=torch.zeros(1)))
        g.rt_cfg = SimpleNamespace(
            u1_a16_layers=",".join(map(str, raw_list)),
            u1_a16_embed=False,
            auto_mode="auto",
        )
        stats = g._quant_u1_a16(tmp_path)
        assert stats is not None and stats["spec"] == want


@pytest.mark.parametrize("bad_u1", ["12", [True], [1.5], ["1"], {"0": 1}, 1, [1, False]])
def test_varloop_u1_a16_meta_rejects_malformed_u1_layers(tmp_path, monkeypatch, bad_u1):
    from basal import varloop_graph as vg
    from tests import test_varloop as tv

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for k in ("VARLOOP_FP8_EXPERTS", "VARLOOP_U1_A16_LAYERS", "VARLOOP_U1_A16_EMBED"):
        monkeypatch.delenv(k, raising=False)

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "vl_meta_bad", n_layers=8, D=64, awaken=True, seed=503)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": bad_u1}), encoding="utf-8")

    with pytest.raises(ValueError, match=r"u1a16_gauge_meta\.json.*u1_layers"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8=None)


# ---------------------------------------------------------------------------
# 7. GraphBackend prefix-bidirectional state-cache key isolation
# ---------------------------------------------------------------------------


def test_graph_prefix_bidir_cache_key_isolates_one_way_from_two_way():
    be = GraphBackend.__new__(GraphBackend)
    be.pb = {"max_prefix": 32}
    be.two_way = None
    be.shared = True
    be.state_cache = StateCache(1 << 20)
    be.PLAIN_LENS = [64]
    be.LENS = [64]
    be.BRANCH_TOKENS = 64
    be.MAX_ROOT = 64
    be.TREE_ROWS = [4]
    be._v6v7_op = False

    prefix = list(range(1, 21))  # length 20 <= max_prefix=32
    # Group A: one prompt equals the cut -> _prefix_units reads one-way (pk.bidir == 0) with root == 20.
    grp_one_way = ([prefix, prefix + [40, 41]], [[10, 11], [10, 11]], len(prefix))
    # Group B: all prompts strictly longer than cut with shared prefix -> two-way (pk.bidir == 20) with root == 20.
    grp_two_way = ([prefix + [40, 41], prefix + [42, 43]], [[10, 11], [10, 11]], len(prefix))

    u_one = be._units([grp_one_way])
    u_two = be._units([grp_two_way])
    assert len(u_one) == 1 and u_one[0][0].bidir == 0 and u_one[0][0][2].index(1) == len(prefix)
    assert len(u_two) == 1 and u_two[0][0].bidir == len(prefix) and u_two[0][0][2].index(1) == len(prefix)

    keys_one, hits_one = be._cache_keys([grp_one_way], u_one)
    keys_two, hits_two = be._cache_keys([grp_two_way], u_two)
    assert keys_one[0] is not None and keys_two[0] is not None
    assert keys_one[0] != keys_two[0]
    assert keys_two[0] == be.state_cache.key(prefix)
    assert hits_one == {} and hits_two == {}

    # Store one-way KV under keys_one[0]: two-way lookup MUST miss (never return one-way KV!).
    kv_one = [(torch.ones(1, len(prefix), 4), torch.ones(1, len(prefix), 4))]
    be.state_cache.put(keys_one[0], kv_one, tokens=prefix)
    _, hits_two_after_one = be._cache_keys([grp_two_way], u_two)
    assert hits_two_after_one == {}

    # Store two-way KV under keys_two[0]: two-way lookup hits with two-way KV!
    kv_two = [(torch.full((1, len(prefix), 4), 2.0), torch.full((1, len(prefix), 4), 2.0))]
    be.state_cache.put(keys_two[0], kv_two, tokens=prefix)
    _, hits_two_after_two = be._cache_keys([grp_two_way], u_two)
    assert 0 in hits_two_after_two and torch.equal(hits_two_after_two[0][0][0], kv_two[0][0])

    # Long prefix (> max_prefix): read one-way canonically and keyed by state_cache.key(long_prefix).
    long_prefix = list(range(1, 41))
    grp_long = ([long_prefix + [50], long_prefix + [51]], [[10, 11], [10, 11]], len(long_prefix))
    u_long = be._units([grp_long])
    assert len(u_long) == 1 and u_long[0][0].bidir == 0
    keys_long, _ = be._cache_keys([grp_long], u_long)
    assert keys_long[0] == be.state_cache.key(long_prefix)


# ---------------------------------------------------------------------------
# 8. TPU RoPE per-op dtype rounding
# ---------------------------------------------------------------------------


class _TorchJnpArray:
    """Thin torch-backed array wrapper supporting JAX's `.astype()` for host execution of `tpu_kernels.rope`."""

    def __init__(self, t: torch.Tensor):
        self._t = t

    @property
    def shape(self):
        return self._t.shape

    @property
    def dtype(self):
        return self._t.dtype

    def astype(self, dt):
        return _TorchJnpArray(self._t.to(dt))

    def __getitem__(self, idx):
        if isinstance(idx, _TorchJnpArray):
            idx = idx._t
        return _TorchJnpArray(self._t[idx])

    def __mul__(self, other):
        o = other._t if isinstance(other, _TorchJnpArray) else other
        return _TorchJnpArray(self._t * o)

    def __add__(self, other):
        o = other._t if isinstance(other, _TorchJnpArray) else other
        return _TorchJnpArray(self._t + o)

    def __sub__(self, other):
        o = other._t if isinstance(other, _TorchJnpArray) else other
        return _TorchJnpArray(self._t - o)


def test_tpu_rope_per_op_bf16_rounding_matches_transformers(monkeypatch):
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

    # 1. Static AST verification that tpu_kernels.rope rounds cos/sin and products to x.dtype.
    src_path = Path(__file__).resolve().parents[1] / "basal" / "tpu_kernels.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    rope_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rope")
    astype_calls = [
        n for n in ast.walk(rope_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "astype"
    ]
    assert len(astype_calls) >= 6  # cos, sin, and each product/sum rounded to x.dtype

    # 2. Execute tpu_kernels.rope directly in bfloat16 (using a torch-backed jnp shim when JAX is absent).
    jnp_stub = types.SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        arange=lambda n, dtype=None: _TorchJnpArray(torch.arange(n, dtype=dtype)),
        exp=lambda x: _TorchJnpArray(torch.exp(x._t)),
        cos=lambda x: _TorchJnpArray(torch.cos(x._t)),
        sin=lambda x: _TorchJnpArray(torch.sin(x._t)),
        concatenate=lambda xs, axis=-1: _TorchJnpArray(torch.cat([a._t for a in xs], dim=axis)),
    )
    jax_stub = types.SimpleNamespace(numpy=jnp_stub, lax=SimpleNamespace(Precision=SimpleNamespace(HIGHEST=None)))
    monkeypatch.setitem(sys.modules, "jax", jax_stub)
    monkeypatch.setitem(sys.modules, "jax.numpy", jnp_stub)
    sys.modules.pop("basal.tpu_kernels", None)
    tpu_kernels = importlib.import_module("basal.tpu_kernels")

    torch.manual_seed(601)
    B, L, H, D = 2, 32, 4, 64
    theta = 10000.0
    cfg = LlamaConfig(
        hidden_size=H * D,
        num_attention_heads=H,
        head_dim=D,
        max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": theta},
    )
    rot = LlamaRotaryEmbedding(cfg)

    x_bf16 = torch.randn(B, L, H, D, dtype=torch.bfloat16) * 3.0
    pos = torch.arange(L, dtype=torch.long)[None].expand(B, L).contiguous()

    # HF reference (q has shape [B, H, L, D])
    cos_hf, sin_hf = rot(x_bf16, pos)
    q_hf, _ = apply_rotary_pos_emb(x_bf16.transpose(1, 2), x_bf16.transpose(1, 2), cos_hf, sin_hf)
    ref = q_hf.transpose(1, 2)

    # tpu_kernels.rope with exact fp32 cos/sin table from HF inv_freq (isolating per-op rounding in rope())
    inv = rot.inv_freq.float()
    ang = torch.arange(L, dtype=torch.float32)[:, None] * inv[None]
    cos_fp32, sin_fp32 = _TorchJnpArray(torch.cos(ang)), _TorchJnpArray(torch.sin(ang))

    got = tpu_kernels.rope(_TorchJnpArray(x_bf16), _TorchJnpArray(pos), cos_fp32, sin_fp32)._t
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, ref)

    # Guard: unrounded fp32 arithmetic cast once at the end differs from HF in bf16.
    c32 = cos_fp32._t[pos][:, :, None]
    s32 = sin_fp32._t[pos][:, :, None]
    x1, x2 = x_bf16[..., : D // 2].float(), x_bf16[..., D // 2 :].float()
    old = torch.cat([x1 * c32 - x2 * s32, x1 * s32 + x2 * c32], dim=-1).to(torch.bfloat16)
    assert not torch.equal(old, ref)


# ---------------------------------------------------------------------------
# 9. Multimodal Qwen3.5 RoPE / partial_rotary_factor & GraniteMoEHybrid overrides
# ---------------------------------------------------------------------------


def test_mlx_config_overrides_multimodal_qwen35_partial_rotary_and_granitemoehybrid():
    # Multimodal Qwen3.5 text_config without nested model_type, with explicit rope_theta
    cfg_mm_explicit = {"model_type": "qwen3_5", "text_config": {"hidden_size": 64, "rope_theta": 500000.0}}
    ov_mm_explicit = mlx_config_overrides(cfg_mm_explicit)
    tc_exp = ov_mm_explicit["text_config"]
    assert tc_exp["rope_theta"] == 500000.0
    assert tc_exp["rope_parameters"]["rope_type"] == "default"
    assert tc_exp["rope_parameters"]["rope_theta"] == 500000.0

    # Multimodal Qwen3.5 text_config without nested model_type and omitted rope_theta -> HF default 10000.0
    cfg_mm_default = {"model_type": "qwen3_5", "text_config": {"hidden_size": 64}}
    ov_mm_default = mlx_config_overrides(cfg_mm_default)
    tc_def = ov_mm_default["text_config"]
    assert tc_def["rope_theta"] == 10000.0
    assert tc_def["rope_parameters"]["rope_type"] == "default"
    assert tc_def["rope_parameters"]["rope_theta"] == 10000.0

    # Text-only qwen3_5_text with top-level partial_rotary_factor must preserve it inside rope_parameters
    cfg_prf = {"model_type": "qwen3_5_text", "rope_theta": 500000.0, "partial_rotary_factor": 0.5}
    ov_prf = mlx_config_overrides(cfg_prf)
    assert ov_prf["model_type"] == "qwen3_5"
    assert ov_prf["rope_theta"] == 500000.0
    assert ov_prf["rope_parameters"]["rope_type"] == "default"
    assert ov_prf["rope_parameters"]["rope_theta"] == 500000.0
    assert ov_prf["rope_parameters"]["partial_rotary_factor"] == 0.5

    # Matching rope_parameters["rope_theta"] with top-level partial_rotary_factor also preserves partial_rotary_factor
    cfg_prf_existing_rp = {
        "model_type": "qwen3_5_text",
        "partial_rotary_factor": 0.5,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
    }
    ov_prf_existing_rp = mlx_config_overrides(cfg_prf_existing_rp)
    assert ov_prf_existing_rp["rope_parameters"]["partial_rotary_factor"] == 0.5
    assert ov_prf_existing_rp["rope_parameters"]["rope_theta"] == 500000.0

    # GraniteMoEHybrid defaults tie_word_embeddings to False (matching HF, overriding mlx-lm default True)
    ov_gmh = mlx_config_overrides({"model_type": "granitemoehybrid"})
    assert ov_gmh["tie_word_embeddings"] is False

    # Live mlx_lm ModelArgs / TextModelArgs verification when mlx is available
    pytest.importorskip("mlx.core")
    import mlx_lm.models.granitemoehybrid as mlx_gmh
    import mlx_lm.models.qwen3_5 as mlx_q35

    for cfg, want_theta, want_prf in (
        (cfg_mm_explicit, 500000.0, 0.25),
        (cfg_mm_default, 10000.0, 0.25),
        (cfg_prf, 500000.0, 0.5),
    ):
        merged = {**cfg, **mlx_config_overrides(cfg)}
        args = mlx_q35.ModelArgs.from_dict(merged)
        targs = mlx_q35.TextModelArgs.from_dict(args.text_config)
        assert float(targs.rope_theta) == want_theta
        assert float(targs.partial_rotary_factor) == want_prf

    gmh_full = {
        "model_type": "granitemoehybrid",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 64,
        "logits_scaling": 1.0,
        "attention_multiplier": 0.25,
        "embedding_multiplier": 1.0,
        "residual_multiplier": 1.0,
        "max_position_embeddings": 128,
        "attention_bias": False,
        "mlp_bias": False,
        "layer_types": ["mamba", "attention"],
        "mamba_n_heads": 4,
        "mamba_d_head": 16,
        "mamba_proj_bias": False,
        "mamba_d_state": 8,
        "mamba_d_conv": 4,
        "mamba_n_groups": 1,
        "mamba_conv_bias": True,
        "mamba_expand": 2,
        "num_local_experts": 0,
        "num_experts_per_tok": 0,
        "shared_intermediate_size": 64,
    }
    assert mlx_gmh.ModelArgs.from_dict(gmh_full).tie_word_embeddings is True
    gmh_merged = {**gmh_full, **mlx_config_overrides(gmh_full)}
    assert mlx_gmh.ModelArgs.from_dict(gmh_merged).tie_word_embeddings is False


# ---------------------------------------------------------------------------
# 10. Hybrid Mamba-attention eager fallback
# ---------------------------------------------------------------------------


def test_hybrid_mamba_eager_disables_chunked_kv_and_matches_hf():
    from transformers import BambaConfig, BambaForCausalLM, JambaConfig, JambaForCausalLM

    def _stub_with_cfg(cfg):
        be = EagerBackend.__new__(EagerBackend)
        be.model = SimpleNamespace(config=cfg, forward=lambda input_ids, past_key_values=None: None)
        return be

    for mt in ("mamba", "mamba2", "falcon_mamba", "rwkv", "jamba", "zamba", "zamba2", "bamba"):
        assert _stub_with_cfg(SimpleNamespace(model_type=mt))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="custom_hybrid", layer_types=["mamba", "attention"]))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="custom_hybrid", layer_types=["mamba2_layer", "attention"]))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="llama"))._supports_chunked_kv() is True
    assert _stub_with_cfg(SimpleNamespace(model_type="qwen3_5_text", layer_types=["linear_attention", "full_attention"]))._supports_chunked_kv() is True

    # Live Jamba and Bamba eager runs above CHUNK route cleanly to _whole and match HF reference.
    torch.manual_seed(311)
    jamba_cfg = JambaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        num_experts=1,
        num_experts_per_tok=1,
    )
    bamba_cfg = BambaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_indices=[1],
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_n_groups=1,
    )
    prompt = [((i * 5 + 1) % 60) + 1 for i in range(25)]
    lids = [10, 11, 12, 13]
    for model in (JambaForCausalLM(jamba_cfg).eval(), BambaForCausalLM(bamba_cfg).eval()):
        be = _eager_stub(model)
        assert be._supports_chunked_kv() is False
        be.CHUNK = 16
        ref = _hf_reference(model, [prompt], [lids])[0]
        got_run = be.run([prompt], [lids])[0]
        got_chunked = be._chunked(prompt, lids)
        assert max(abs(a - b) for a, b in zip(ref, got_run)) < 1e-5
        assert max(abs(a - b) for a, b in zip(ref, got_chunked)) < 1e-5


# ---------------------------------------------------------------------------
# 11. Raw-dict Cohere logit_scale default & finetune/identity/viz scaling
# ---------------------------------------------------------------------------


def test_logit_scales_of_raw_dict_cohere_defaults():
    assert logit_scales_of({"model_type": "cohere"}) == (0.0625, None)
    assert logit_scales_of({"model_type": "cohere2"}) == (0.0625, None)
    assert logit_scales_of({"model_type": "vlm", "text_config": {"model_type": "cohere"}}) == (0.0625, None)
    assert logit_scales_of({"model_type": "cohere", "text_config": {"hidden_size": 64}}) == (0.0625, None)
    assert logit_scales_of({"model_type": "cohere", "logit_scale": None}) == (None, None)
    assert logit_scales_of({"model_type": "cohere", "logit_scale": 0.25}) == (0.25, None)
    assert logit_scales_of({"model_type": "cohere", "logit_scale": 1.0}) == (None, None)
    assert logit_scales_of({"model_type": "llama"}) == (None, None)


def test_finetune_identity_and_viz_apply_cohere_and_granite_logit_scaling(tmp_path):
    from basal import finetune, identity, viz

    torch.manual_seed(701)
    cohere = CohereForCausalLM(CohereConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )).eval()
    with torch.no_grad():
        cohere.model.embed_tokens.weight.mul_(4.0)

    granite = GraniteForCausalLM(GraniteConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        logits_scaling=8.0,
    )).eval()
    with torch.no_grad():
        granite.lm_head.weight.mul_(4.0)

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    codes = [10, 11, 12, 13]

    for model in (cohere, granite):
        with torch.no_grad():
            full_logits = model(input_ids=torch.tensor([toks])).logits[0, -1].float()
            ref_code_logits = full_logits[codes]
            ref_code_probs = torch.softmax(ref_code_logits, -1).tolist()
            ref_top = torch.log_softmax(full_logits, -1).topk(5)
            ref_top_pairs = [(int(i), float(p.exp())) for p, i in zip(ref_top.values, ref_top.indices)]

        # 1. finetune.code_logits matches HF scaled code logits (both direct and explicit args)
        with torch.no_grad():
            got_ft = finetune.code_logits(model, toks, codes, None, "cpu")
        assert torch.allclose(got_ft, ref_code_logits, atol=1e-5, rtol=1e-5)

        # 2. identity.reference matches HF scaled code probabilities
        be_stub = SimpleNamespace(model=model, dev=torch.device("cpu"), gemma=None, softcap=None)
        got_id = identity.reference(be_stub, toks, codes)
        assert max(abs(a - b) for a, b in zip(ref_code_probs, got_id)) < 1e-5

        # 3. viz.torch_lens matches HF scaled code probabilities and top-5 full-vocab probabilities
        per_layer, top5 = viz.torch_lens(model, "cpu", toks, codes)
        assert max(abs(a - b) for a, b in zip(ref_code_probs, per_layer[-1])) < 1e-5
        assert [i for i, _ in top5] == [i for i, _ in ref_top_pairs]
        assert max(abs(a - b) for (_, a), (_, b) in zip(ref_top_pairs, top5)) < 1e-5

    # Verify identity.reference applies logit scaling BEFORE softcap (matching CodeReadout.logits)
    torch.manual_seed(703)
    head = torch.nn.Linear(8, 16, bias=False)
    with torch.no_grad():
        head.weight.mul_(5.0)
    h_vec = torch.randn(8)
    stub_model = SimpleNamespace(
        config=SimpleNamespace(logit_scale=0.25, final_logit_softcapping=2.0),
        model=lambda input_ids, use_cache=False: SimpleNamespace(last_hidden_state=h_vec[None, None, :]),
        lm_head=head,
    )
    be_cap = SimpleNamespace(model=stub_model, dev=torch.device("cpu"), gemma=None, softcap=2.0)
    got_cap = identity.reference(be_cap, [1], [0, 1, 2, 3])
    want_cap = CodeReadout(head, softcap=2.0, logit_scale=0.25).probs(h_vec[None], [[0, 1, 2, 3]])[0]
    wrong_order = torch.softmax(torch.tanh(head(h_vec)[[0, 1, 2, 3]] / 2.0) * 2.0 * 0.25, -1).tolist()
    assert max(abs(a - b) for a, b in zip(got_cap, want_cap)) < 1e-6
    assert max(abs(a - b) for a, b in zip(got_cap, wrong_order)) > 1e-3

    # Verify viz.mlx_lens also applies logit scaling on top-5 full-vocab probabilities when MLX is available
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    cohere_dir = tmp_path / "cohere_viz"
    cohere.save_pretrained(cohere_dir)
    mb = mlx_stub(cohere_dir, forward="mlx-lm")
    with torch.no_grad():
        full_logits = cohere(input_ids=torch.tensor([toks])).logits[0, -1].float()
        ref_code_probs = torch.softmax(full_logits[codes], -1).tolist()
        ref_top = torch.log_softmax(full_logits, -1).topk(5)
        ref_top_pairs = [(int(i), float(p.exp())) for p, i in zip(ref_top.values, ref_top.indices)]
    mlx_layers, mlx_top5 = viz.mlx_lens(mb, toks, codes)
    assert max(abs(a - b) for a, b in zip(ref_code_probs, mlx_layers[-1])) < 1e-4
    assert [i for i, _ in mlx_top5] == [i for i, _ in ref_top_pairs]
    assert max(abs(a - b) for (_, a), (_, b) in zip(ref_top_pairs, mlx_top5)) < 1e-4


# ---------------------------------------------------------------------------
# 12. Multimodal Qwen3.5 without inner text_config.model_type
# ---------------------------------------------------------------------------


def test_multimodal_qwen35_missing_text_model_type_is_gdn_and_matches_hf_mlx(tmp_path):
    pytest.importorskip("mlx.core")
    from transformers import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
        Qwen3_5VisionConfig,
    )
    from basal import gdn_graph
    from tests.test_mlx import mlx_stub

    torch.manual_seed(801)
    tcfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    vcfg = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=32,
        patch_size=4,
        spatial_merge_size=1,
        temporal_patch_size=1,
        num_position_embeddings=16,
    )
    m = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=tcfg, vision_config=vcfg)).to(torch.bfloat16).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(4.0)
    m.save_pretrained(tmp_path)

    cfg_p = tmp_path / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d["text_config"].pop("model_type", None)
    cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")

    assert gdn_graph._decoder_config(tmp_path)["model_type"] == "qwen3_5"
    assert gdn_graph.is_gdn(tmp_path) is True

    # Non-GDN parent (e.g., qwen3_5_moe) without inner model_type stays False.
    moe_dir = tmp_path / "moe_no_inner_mt"
    moe_dir.mkdir()
    (moe_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe", "text_config": {"layer_types": ["linear_attention", "full_attention"]}}),
        encoding="utf-8",
    )
    assert gdn_graph.is_gdn(moe_dir) is False

    ref_model = Qwen3_5ForConditionalGeneration.from_pretrained(tmp_path, dtype=torch.float32).eval()
    toks = [list(range(1, 15)), list(range(1, 10)) + [20, 21, 22]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(ref_model, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    for got in (be.run(toks, lids), be.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4


# ---------------------------------------------------------------------------
# 13. Unindexed model.safetensors + backup files, broken index symlink, dupes
# ---------------------------------------------------------------------------


def test_unindexed_model_safetensors_ignores_backups_and_broken_index_symlink_fails_closed(tmp_path):
    pytest.importorskip("mlx.core")
    from basal.engine import _load_mlx_model
    from tests.test_mlx import mlx_stub, tiny_qwen35

    toks = [list(range(1, 17)), list(range(1, 10)) + [20, 21, 22, 23]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]

    # 1. Llama: unindexed model.safetensors beside zeroed model-backup.safetensors & model_backup.safetensors
    llama_dir = tmp_path / "llama_unindexed"
    torch.manual_seed(805)
    lcfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    lm = LlamaForCausalLM(lcfg).eval()
    with torch.no_grad():
        lm.lm_head.weight.mul_(4.0)
    lm.save_pretrained(llama_dir)
    zero_llama = {k: torch.zeros_like(v) for k, v in lm.state_dict().items()}
    save_file(zero_llama, str(llama_dir / "model-backup.safetensors"))
    save_file(zero_llama, str(llama_dir / "model_backup.safetensors"))

    assert _safetensors_shards(llama_dir) == ([llama_dir / "model.safetensors"], None)
    ref_llama = _hf_reference(lm, toks, lids)
    be_llama = mlx_stub(llama_dir, forward="mlx-lm")
    for r, g in zip(ref_llama, be_llama.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # 2. Qwen3.5: unindexed model.safetensors beside zeroed backups (including MLX-metadata backup)
    q35_dir = tmp_path / "q35_unindexed"
    qm = tiny_qwen35(q35_dir, torch.bfloat16)
    zero_q35 = {k: torch.zeros_like(v) for k, v in qm.state_dict().items()}
    save_file(zero_q35, str(q35_dir / "model-backup.safetensors"), metadata={"format": "mlx"})
    save_file(zero_q35, str(q35_dir / "model_backup.safetensors"))

    assert _safetensors_shards(q35_dir) == ([q35_dir / "model.safetensors"], None)
    ref_q35 = _hf_reference(qm.float(), toks, lids)
    be_q35 = mlx_stub(q35_dir, forward="mlx-lm")
    for r, g in zip(ref_q35, be_q35.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # 3. Canonical model.safetensors wins over a broken index symlink; once absent, broken index fails closed
    broken_idx = llama_dir / "model.safetensors.index.json"
    broken_idx.symlink_to(llama_dir / "does_not_exist.json")
    assert _safetensors_shards(llama_dir) == ([llama_dir / "model.safetensors"], None)
    (llama_dir / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        _safetensors_shards(llama_dir)
    with pytest.raises(FileNotFoundError):
        mlx_stub(llama_dir, forward="mlx-lm")
    broken_idx.unlink()

    # 4. Broken model.safetensors symlink beside backup also fails closed
    (llama_dir / "model.safetensors").symlink_to(llama_dir / "missing_weights.safetensors")
    with pytest.raises(FileNotFoundError):
        _safetensors_shards(llama_dir)
    (llama_dir / "model.safetensors").unlink()

    # 5. Unindexed multi-shard duplicate tensor keys are refused instead of silently overwriting
    with pytest.raises(ValueError, match="duplicate tensor key"):
        _load_mlx_model(llama_dir)


# ---------------------------------------------------------------------------
# 14. Gemma 3, Gemma 2, Qwen3.5 rope_scaling, Gemma 4 global_head_dim, Cohere/Cohere2
# ---------------------------------------------------------------------------


def test_mlx_gemma3_rope_softcap_and_layer_types_match_hf_and_guard_invalid(tmp_path):
    pytest.importorskip("mlx.core")
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    from basal.engine import Refused
    from tests.test_mlx import mlx_stub

    torch.manual_seed(811)
    cfg = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=2.0,
        rope_parameters={
            "full_attention": {"rope_type": "linear", "factor": 2.0, "rope_theta": 500000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 5000.0},
        },
    )
    m = Gemma3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" not in name:
                p.mul_(3.0)
        m.model.embed_tokens.weight.mul_(4.0)
    m.save_pretrained(tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "sliding_window_pattern" not in saved
    ov = mlx_config_overrides(saved)
    assert ov["sliding_window_pattern"] == 2
    assert ov["rope_theta"] == 500000.0
    assert ov["rope_local_base_freq"] == 5000.0
    assert ov["rope_scaling"]["rope_type"] == "linear" and ov["rope_scaling"]["factor"] == 2.0

    toks = [list(range(1, 21)), list(range(1, 13)) + [25, 26, 27, 28]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert be.softcap == 2.0
    for got in (be.run(toks, lids), be.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # Guard: dropping final_logit_softcapping diverges materially.
    be.softcap = None
    uncapped = be.run(toks, lids)
    assert max(abs(a - b) for r, g in zip(ref, uncapped) for a, b in zip(r, g)) > 1e-2

    # Non-periodic layer_types, all-sliding, and num_hidden_layers < sliding_window_pattern are refused.
    for bad_cfg in (
        {"model_type": "gemma3_text", "num_hidden_layers": 3,
         "layer_types": ["full_attention", "sliding_attention", "full_attention"]},
        {"model_type": "gemma3_text", "num_hidden_layers": 2,
         "layer_types": ["sliding_attention", "sliding_attention"]},
        {"model_type": "gemma3_text", "num_hidden_layers": 2},
        {"model_type": "gemma3_text", "num_hidden_layers": 4, "sliding_window_pattern": 6},
    ):
        with pytest.raises(Refused, match="--mode eager"):
            mlx_config_overrides(bad_cfg)


def test_mlx_gemma2_sliding_window_refused(tmp_path):
    from transformers import Gemma2Config, Gemma2ForCausalLM
    from basal.engine import Refused, mlx_sliding_window_refused

    def check(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return mlx_sliding_window_refused(d)

    assert check("g2_default", {"model_type": "gemma2"}) is not None
    assert check("g2_pos", {"model_type": "gemma2", "sliding_window": 4, "num_hidden_layers": 2}) is not None
    assert check("g2_lt", {"model_type": "gemma2", "sliding_window": 4,
                           "layer_types": ["full_attention", "sliding_attention"]}) is not None
    assert check("g2_null", {"model_type": "gemma2", "sliding_window": None}) is None
    assert check("g2_zero", {"model_type": "gemma2", "sliding_window": 0}) is None
    assert check("g2_all_full", {"model_type": "gemma2", "sliding_window": 4,
                                 "layer_types": ["full_attention", "full_attention"]}) is None

    # Live Gemma2 checkpoint with sliding_window=4 is refused by MLXBackend._load.
    live_dir = tmp_path / "g2_live"
    Gemma2ForCausalLM(Gemma2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=4,
    )).save_pretrained(live_dir)
    be = MLXBackend.__new__(MLXBackend)
    be.state_cache = None
    with pytest.raises(Refused, match="gemma2.*--mode eager"):
        be._load(live_dir)


def test_mlx_qwen35_rope_scaling_beats_default_rope_parameters_and_matches_hf(tmp_path):
    pytest.importorskip("mlx.core")
    import mlx_lm.models.qwen3_5 as mlx_q35
    from transformers import Qwen3_5ForCausalLM
    from tests.test_mlx import mlx_stub, tiny_qwen35

    qm = tiny_qwen35(tmp_path, torch.bfloat16)
    with torch.no_grad():
        for name, p in qm.named_parameters():
            if "norm" not in name and "A_log" not in name and "dt_bias" not in name:
                p.mul_(2.5)
    qm.save_pretrained(tmp_path)

    cfg_p = tmp_path / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d["rope_scaling"] = {"rope_type": "linear", "factor": 4.0}
    cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")

    ov = mlx_config_overrides(cfg_d)
    assert ov["rope_parameters"]["rope_type"] == "linear"
    assert ov["rope_parameters"]["factor"] == 4.0
    assert ov["rope_parameters"]["rope_theta"] == 10000.0

    # Verify yarn scaling via rope_scaling also survives TextModelArgs.__post_init__.
    yarn_cfg = {
        **cfg_d,
        "rope_parameters": {"type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        "rope_scaling": {"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 64},
    }
    yarn_ov = mlx_config_overrides(yarn_cfg)
    yarn_args = mlx_q35.TextModelArgs.from_dict(mlx_q35.ModelArgs.from_dict({**yarn_cfg, **yarn_ov}).text_config)
    assert yarn_args.rope_scaling["type"] == "yarn" and yarn_args.rope_scaling["factor"] == 2.0

    ref_model = Qwen3_5ForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    assert ref_model.config.rope_parameters["rope_type"] == "linear"
    toks = [list(range(1, 25)), list(range(5, 31))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(ref_model, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert be.lm.args.rope_scaling["type"] == "linear" and be.lm.args.rope_scaling["factor"] == 4.0
    for r, g in zip(ref, be.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4


def test_mlx_gemma4_equal_global_head_dim_override_and_live_match_hf(tmp_path):
    pytest.importorskip("mlx.core")
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from tests.test_mlx import mlx_stub

    torch.manual_seed(817)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        sliding_window=8,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        layer_types=["sliding_attention", "full_attention"],
    )
    m = Gemma4ForCausalLM(cfg).eval()
    m.save_pretrained(tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "global_head_dim" not in saved
    assert mlx_config_overrides(saved)["global_head_dim"] == 16

    toks = [list(range(1, 17)), list(range(1, 11)) + [20, 21, 22]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert be.lm.args.global_head_dim == 16
    for r, g in zip(ref, be.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4


def test_mlx_cohere_rope_guard_and_cohere2_layer_types(tmp_path):
    pytest.importorskip("mlx.core")
    from transformers import Cohere2Config, Cohere2ForCausalLM
    from basal.engine import Refused
    from tests.test_mlx import mlx_stub

    # 1. Cohere with non-default rope_scaling / rope_parameters is refused; default is allowed.
    for bad in (
        {"model_type": "cohere", "rope_scaling": {"rope_type": "linear", "factor": 2.0}},
        {"model_type": "cohere", "rope_scaling": {"type": "yarn", "factor": 2.0}},
        {"model_type": "cohere", "rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 500000.0}},
    ):
        with pytest.raises(Refused, match="--mode eager"):
            mlx_config_overrides(bad)
    assert mlx_config_overrides({"model_type": "cohere", "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0}}) == {
        "rope_theta": 500000.0
    }

    # 2. Cohere2 periodic layer_types without sliding_window_pattern derives pattern and matches HF live.
    torch.manual_seed(821)
    c2_cfg = Cohere2Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    c2 = Cohere2ForCausalLM(c2_cfg).eval()
    with torch.no_grad():
        c2.model.embed_tokens.weight.mul_(4.0)
    c2.save_pretrained(tmp_path)

    saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "sliding_window_pattern" not in saved
    assert mlx_config_overrides(saved)["sliding_window_pattern"] == 2

    toks = [list(range(1, 21)), list(range(1, 13)) + [25, 26, 27]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(c2, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert be.lm.args.sliding_window_pattern == 2
    for got in (be.run(toks, lids), be.run_shared([(toks, lids)])[0]):
        for r, g in zip(ref, got):
            assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # 3. Cohere2 non-periodic, all-sliding, and num_hidden_layers < sliding_window_pattern are refused.
    for bad in (
        {"model_type": "cohere2", "num_hidden_layers": 3,
         "layer_types": ["full_attention", "sliding_attention", "full_attention"]},
        {"model_type": "cohere2", "num_hidden_layers": 2,
         "layer_types": ["sliding_attention", "sliding_attention"]},
        {"model_type": "cohere2", "num_hidden_layers": 2},
    ):
        with pytest.raises(Refused, match="--mode eager"):
            mlx_config_overrides(bad)


# ---------------------------------------------------------------------------
# 15. FalconH1, Lfm2, all-Mamba GraniteMoeHybrid eager > 2,048 tokens
# ---------------------------------------------------------------------------


def test_falcon_h1_lfm2_and_all_mamba_granite_moe_hybrid_over_2048_tokens_match_hf():
    from transformers import (
        FalconH1Config,
        FalconH1ForCausalLM,
        GraniteMoeHybridConfig,
        GraniteMoeHybridForCausalLM,
        Lfm2Config,
        Lfm2ForCausalLM,
    )

    def _stub_with_cfg(cfg):
        be = EagerBackend.__new__(EagerBackend)
        be.model = SimpleNamespace(config=cfg, forward=lambda input_ids, past_key_values=None: None)
        return be

    for mt in ("falcon_h1", "lfm2", "lfm2_moe"):
        assert _stub_with_cfg(SimpleNamespace(model_type=mt))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="custom", layer_types=["hybrid", "full_attention"]))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="custom", layer_types=["conv", "full_attention"]))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="granitemoehybrid", layer_types=["linear_attention", "linear_attention"]))._supports_chunked_kv() is False
    assert _stub_with_cfg(SimpleNamespace(model_type="granitemoehybrid", layer_types=["linear_attention", "full_attention"]))._supports_chunked_kv() is True

    torch.manual_seed(831)
    gmh = GraniteMoeHybridForCausalLM(GraniteMoeHybridConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        shared_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["mamba", "mamba"],
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_n_groups=1,
        mamba_expand=2,
        num_local_experts=0,
        num_experts_per_tok=0,
    )).eval()
    fh1 = FalconH1ForCausalLM(FalconH1Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mamba_d_ssm=32,
        mamba_n_heads=4,
        mamba_d_head=8,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_n_groups=1,
        mamba_chunk_size=16,
    )).eval()
    lfm = Lfm2ForCausalLM(Lfm2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["conv", "full_attention"],
    )).eval()

    prompt = [((i * 7 + 3) % 60) + 1 for i in range(2049)]
    short_prompt = prompt[:16]
    lids = [10, 11, 12, 13]
    for model in (gmh, fh1, lfm):
        be = _eager_stub(model)
        assert be._supports_chunked_kv() is False
        assert len(prompt) > be.CHUNK
        with torch.no_grad():
            ref_long = torch.softmax(model(input_ids=torch.tensor([prompt]), use_cache=False).logits[0, -1, lids].float(), -1).tolist()
            ref_short = torch.softmax(model(input_ids=torch.tensor([short_prompt]), use_cache=False).logits[0, -1, lids].float(), -1).tolist()
        got_run = be.run([prompt], [lids])[0]
        got_chunked = be._chunked(prompt, lids)
        got_short = be.run([short_prompt], [lids])[0]
        assert max(abs(a - b) for a, b in zip(ref_long, got_run)) < 1e-5
        assert max(abs(a - b) for a, b in zip(ref_long, got_chunked)) < 1e-5
        assert max(abs(a - b) for a, b in zip(ref_short, got_short)) < 1e-5


# ---------------------------------------------------------------------------
# 16. viz.lens_parts softcap, NVFP4Linear.part(n <= 0), VarLoop .strip() & specs
# ---------------------------------------------------------------------------


def test_viz_lens_parts_reads_softcap_for_all_models():
    from transformers import Gemma2Config, Gemma2ForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig
    from basal import viz

    torch.manual_seed(841)
    g2 = Gemma2ForCausalLM(Gemma2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=16,
        final_logit_softcapping=12.0,
    )).eval()
    g3 = Gemma3ForCausalLM(Gemma3TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=16,
        layer_types=["sliding_attention", "full_attention"], final_logit_softcapping=15.0,
    )).eval()
    for m, want_cap in ((g2, 12.0), (g3, 15.0)):
        with torch.no_grad():
            m.model.embed_tokens.weight.mul_(4.0)
        _, _, cap = viz.lens_parts(m)
        assert cap == want_cap

        toks = [1, 2, 3, 4, 5, 6]
        codes = [10, 11, 12, 13]
        with torch.no_grad():
            full = m(input_ids=torch.tensor([toks])).logits[0, -1].float()
            ref_probs = torch.softmax(full[codes], -1).tolist()
            ref_top = torch.log_softmax(full, -1).topk(5)
            ref_top_pairs = [(int(i), float(p.exp())) for p, i in zip(ref_top.values, ref_top.indices)]

        per_layer, top5 = viz.torch_lens(m, "cpu", toks, codes)
        assert max(abs(a - b) for a, b in zip(ref_probs, per_layer[-1])) < 1e-5
        assert [i for i, _ in top5] == [i for i, _ in ref_top_pairs]
        assert max(abs(a - b) for (_, a), (_, b) in zip(ref_top_pairs, top5)) < 1e-5

    # Multimodal wrapper with text_config.final_logit_softcapping is also read.
    mm_stub = SimpleNamespace(
        model="dec",
        lm_head="head",
        config=SimpleNamespace(text_config=SimpleNamespace(final_logit_softcapping=9.5)),
    )
    assert viz.lens_parts(mm_stub) == ("dec", "head", 9.5)


def test_nvfp4_part_rejects_zero_and_negative_width():
    torch.manual_seed(845)
    nf = nvfp4.NVFP4Linear.of(torch.nn.Linear(128, 256, bias=False), amax=2.0)
    for o, n in ((0, 0), (128, 0), (256, 0), (0, -128)):
        with pytest.raises(ValueError, match="out of range"):
            nf.part(o, n)


def test_varloop_u1_a16_direct_rt_cfg_strip_and_matches_server_norm(tmp_path, monkeypatch):
    from basal import server as srv_mod
    from basal import varloop_graph as vg

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    def _run_spec(raw, pack_emb=False, n_layers=48):
        g = vg.VarLoopGemma4Graph.__new__(vg.VarLoopGemma4Graph)
        layers = [SimpleNamespace(self_attn=SimpleNamespace(), mlp=SimpleNamespace()) for _ in range(n_layers)]
        torch.manual_seed(851)
        layers[0].self_attn.q_proj = torch.nn.Linear(64, 64, bias=False)
        layers[1].self_attn.q_proj = torch.nn.Linear(64, 64, bias=False)
        g.layers = layers
        g.gu = {}
        g.cfg = SimpleNamespace(hidden_size=64)
        emb = torch.nn.Embedding(16, 64)
        g.lm = SimpleNamespace(norm=SimpleNamespace(weight=torch.zeros(1)), embed_tokens=emb)
        g.rt_cfg = vg.VarLoopRuntimeConfig(
            u1_a16_layers=raw,
            u1_a16_embed=pack_emb,
            auto_mode="off",
        )
        stats = g._quant_u1_a16(tmp_path)
        return None if stats is None else stats["spec"]

    assert _run_spec(" outer17 ", pack_emb=False) == "outer17"
    assert _run_spec(" SLIDING37 ", pack_emb=False) == "sliding37"
    assert _run_spec(" 0 ", pack_emb=False) == "0"
    assert _run_spec("0", pack_emb=False) == "0"

    for raw in ("", " ", "off", " OFF ", "false", " FALSE ", "none", " NONE ", " , "):
        for pack_emb in (False, True):
            got = _run_spec(raw, pack_emb=pack_emb)
            want = srv_mod._vl_norm_u1_layers(raw, embed=pack_emb)
            assert got == want, (raw, pack_emb, got, want)
            assert got == ("none" if pack_emb else None)
