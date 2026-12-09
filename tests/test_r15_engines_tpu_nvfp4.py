"""Regression tests for canonical model.safetensors precedence (MLX and TPU), Gemma 3 MLX sliding-layer RoPE and
activation guards, Eager recurrent same-length batching, TPU RoPE precedence, Gemma 4 MLX global_head_dim fallback,
and NVFP4 activation amax validation."""
import json
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MambaConfig,
    MambaForCausalLM,
    RwkvConfig,
    RwkvForCausalLM,
)

from basal import nvfp4, tpu
from basal.engine import (
    EagerBackend,
    Refused,
    _safetensors_shards,
    mlx_activation_refused,
    mlx_config_overrides,
    qwen35_norms,
)
from basal.gemma4_graph import load_nvfp4_amax
from basal.readout import logit_scales_of


def _eager_stub(model):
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
            logits = model(input_ids=torch.tensor([t]), use_cache=False).logits[0, -1, ids].float()
            out.append(torch.softmax(logits, -1).tolist())
    return out


def _host_tpu(monkeypatch):
    import importlib.util

    monkeypatch.setitem(sys.modules, "jax", types.SimpleNamespace(device_put=lambda x, device=None: x))
    if importlib.util.find_spec("ml_dtypes") is None:
        monkeypatch.setitem(sys.modules, "ml_dtypes", types.SimpleNamespace(bfloat16=np.float16))


# ---------------------------------------------------------------------------
# 1. Canonical single-file model.safetensors precedence in MLX and TPU
# ---------------------------------------------------------------------------


def test_canonical_model_safetensors_precedence_eager_mlx_and_tpu(tmp_path, monkeypatch):
    from tests.test_mlx import tiny_llama

    _host_tpu(monkeypatch)
    d = tmp_path / "dual_saved"
    m = tiny_llama(d)
    with torch.no_grad():
        # Make rows 3 and 7 strongly distinct so swapping them flips the winner cleanly.
        m.lm_head.weight[3].fill_(2.0)
        m.lm_head.weight[7].fill_(-2.0)
    m.save_pretrained(d)
    orig_head = m.lm_head.weight.detach().clone()

    # Swap rows 3 and 7 and save sharded into the same directory (leaves canonical model.safetensors in place).
    with torch.no_grad():
        m.lm_head.weight[[3, 7]] = m.lm_head.weight[[7, 3]].clone()
    m.save_pretrained(d, max_shard_size="16KB")

    assert (d / "model.safetensors").is_file()
    assert (d / "model.safetensors.index.json").is_file()

    # Eager / Transformers selects model.safetensors (original rows 3 and 7).
    reloaded = LlamaForCausalLM.from_pretrained(d).eval()
    assert torch.equal(reloaded.lm_head.weight.detach(), orig_head)

    toks = [list(range(1, 21)), list(range(5, 29))]
    lids = [[3, 7], [3, 7]]
    eager_be = _eager_stub(reloaded)
    eager_probs = eager_be.run(toks, lids)
    swapped_probs = _hf_reference(m, toks, lids)
    assert (eager_probs[0][0] > eager_probs[0][1]) != (swapped_probs[0][0] > swapped_probs[0][1])

    # TPU shard resolver selects model.safetensors and matches Eager exactly.
    tpu_tensors = tpu.checkpoint_tensors(d)
    assert np.array_equal(np.asarray(tpu_tensors["lm_head.weight"]), orig_head.numpy())
    _, tpu_params = tpu.load_params(d, "float32")
    assert np.array_equal(tpu_params["lm_head"], orig_head.numpy())

    # MLX shard resolver and live MLXBackend select model.safetensors and match Eager identically.
    assert _safetensors_shards(d) == ([d / "model.safetensors"], None)
    if pytest.importorskip("mlx.core"):
        from tests.test_mlx import mlx_stub

        for forward in ("mlx-lm", "basal"):
            mb = mlx_stub(d, forward=forward)
            got = mb.run(toks, lids)
            for r, g in zip(eager_probs, got):
                assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (forward, r, g)
                assert (g[0] > g[1]) == (r[0] > r[1])


def test_canonical_safetensors_broken_symlinks_fail_closed_in_mlx_and_tpu(tmp_path, monkeypatch):
    from tests.test_mlx import tiny_llama, tiny_qwen35

    _host_tpu(monkeypatch)
    d = tmp_path / "broken_single"
    m = tiny_llama(d)
    m.save_pretrained(d, max_shard_size="16KB")
    assert (d / "model.safetensors.index.json").is_file()

    # Broken model.safetensors symlink must fail closed even when a valid index exists beside it.
    (d / "model.safetensors").unlink()
    (d / "model.safetensors").symlink_to(d / "missing_canonical.safetensors")
    with pytest.raises(FileNotFoundError, match="broken safetensors symlink"):
        _safetensors_shards(d)
    with pytest.raises(FileNotFoundError, match="broken safetensors symlink"):
        tpu.checkpoint_tensors(d)

    # Removing the broken single symlink lets the valid index resolve cleanly.
    (d / "model.safetensors").unlink()
    shards, shard_keys = _safetensors_shards(d)
    assert shard_keys is not None and len(shards) > 1
    assert "lm_head.weight" in tpu.checkpoint_tensors(d)

    # Broken index symlink without model.safetensors fails closed in both MLX and TPU.
    (d / "model.safetensors.index.json").unlink()
    (d / "model.safetensors.index.json").symlink_to(d / "missing_index.json")
    with pytest.raises(FileNotFoundError, match="broken safetensors index symlink"):
        _safetensors_shards(d)
    with pytest.raises(FileNotFoundError, match="broken safetensors index symlink"):
        tpu.checkpoint_tensors(d)

    # Qwen3.5 norm inspection also prefers canonical model.safetensors over index shards.
    qdir = tmp_path / "q35_dual"
    qm = tiny_qwen35(qdir, torch.bfloat16)
    orig_norm = qm.model.norm.weight.detach().clone()
    with torch.no_grad():
        qm.model.norm.weight.fill_(11.0)
    qm.save_pretrained(qdir, max_shard_size="16KB")
    assert (qdir / "model.safetensors").is_file() and (qdir / "model.safetensors.index.json").is_file()
    got_norms = qwen35_norms(qdir)
    assert torch.equal(got_norms["model.norm.weight"], 1.0 + orig_norm.float())


# ---------------------------------------------------------------------------
# 2. Gemma 3 MLX sliding-layer local RoPE scaling guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "local_rp",
    [
        {"rope_type": "linear", "factor": 8.0, "rope_theta": 10000.0},
        {"type": "linear", "factor": 2.0, "rope_theta": 10000.0},
        {"rope_type": "yarn", "factor": 2.0, "rope_theta": 10000.0},
        {"rope_type": "linear", "factor": 1.0, "rope_theta": 10000.0},
        {"rope_type": "default", "factor": 8.0, "rope_theta": 10000.0},
        {"factor": 4.0, "rope_theta": 10000.0},
        {"factor": True, "rope_theta": 10000.0},
    ],
)
def test_mlx_gemma3_non_identity_sliding_rope_refused(local_rp):
    base = {
        "model_type": "gemma3_text",
        "num_hidden_layers": 4,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": 1000000.0},
            "sliding_attention": local_rp,
        },
    }
    with pytest.raises(Refused, match="--mode eager"):
        mlx_config_overrides(base)
    wrapped = {"model_type": "gemma3", "text_config": base}
    with pytest.raises(Refused, match="--mode eager"):
        mlx_config_overrides(wrapped)


def test_mlx_gemma3_sliding_rope_live_refusal_and_identity_match(tmp_path):
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    # Identity sliding RoPE configs pass mlx_config_overrides.
    for ident in (
        {"rope_type": "default", "rope_theta": 5000.0},
        {"rope_theta": 5000.0},
        {"rope_type": "default", "factor": 1.0, "rope_theta": 5000.0},
        {"factor": 1, "rope_theta": 5000.0},
    ):
        ov = mlx_config_overrides({
            "model_type": "gemma3_text",
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
                "sliding_attention": ident,
            },
        })
        assert ov["rope_local_base_freq"] == 5000.0

    # Live 4-layer Gemma 3 text with linear sliding RoPE scaling is refused on MLX load.
    torch.manual_seed(901)
    bad_dir = tmp_path / "g3_bad_local_rope"
    bad_cfg = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
            "sliding_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 10000.0},
        },
    )
    Gemma3ForCausalLM(bad_cfg).eval().save_pretrained(bad_dir)
    with pytest.raises(Refused, match="--mode eager"):
        mlx_stub(bad_dir, forward="mlx-lm")

    # Live 4-layer Gemma 3 text with identity sliding RoPE scaling loads and matches HF Eager.
    ok_dir = tmp_path / "g3_identity_local_rope"
    ok_cfg = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 5000.0},
        },
    )
    m = Gemma3ForCausalLM(ok_cfg).eval()
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(4.0)
    m.save_pretrained(ok_dir)
    # Inject explicit identity factor=1.0 in config.json to verify identity scaling passes live.
    cfg_p = ok_dir / "config.json"
    cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_d["rope_parameters"]["sliding_attention"]["factor"] = 1.0
    cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")

    toks = [list(range(1, 21)), list(range(5, 29))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m, toks, lids)
    be = mlx_stub(ok_dir, forward="mlx-lm")
    for r, g in zip(ref, be.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4


# ---------------------------------------------------------------------------
# 3. Gemma 3 MLX hidden_activation guard
# ---------------------------------------------------------------------------


def test_mlx_gemma3_hidden_activation_guard_and_live_match(tmp_path):
    def check(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return mlx_activation_refused(d)

    for mt in ("gemma3", "gemma3_text"):
        assert check(f"{mt}_ok", {"model_type": mt, "hidden_activation": "gelu_pytorch_tanh"}) is None
        assert check(f"{mt}_omit", {"model_type": mt}) is None
        assert check(f"{mt}_none", {"model_type": mt, "hidden_activation": None}) is None
        for bad_act in ("relu", "gelu", "silu"):
            why = check(f"{mt}_{bad_act}", {"model_type": mt, "hidden_activation": bad_act})
            assert why is not None and bad_act in why and "--mode eager" in why

    wrapped_bad = check(
        "gemma3_wrapped_relu",
        {"model_type": "gemma3", "text_config": {"model_type": "gemma3_text", "hidden_activation": "relu"}},
    )
    assert wrapped_bad is not None and "relu" in wrapped_bad and "--mode eager" in wrapped_bad
    assert check(
        "gemma3_wrapped_ok",
        {"model_type": "gemma3", "text_config": {"model_type": "gemma3_text", "hidden_activation": "gelu_pytorch_tanh"}},
    ) is None

    # Live 4-layer Gemma 3 text: relu refused on MLX load; gelu_pytorch_tanh loads and matches HF Eager < 1e-5.
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    torch.manual_seed(905)
    common = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    relu_dir = tmp_path / "g3_relu_live"
    Gemma3ForCausalLM(Gemma3TextConfig(**common, hidden_activation="relu")).eval().save_pretrained(relu_dir)
    with pytest.raises(ValueError, match="hidden_activation 'relu'.*--mode eager"):
        mlx_stub(relu_dir, forward="mlx-lm")

    gelu_dir = tmp_path / "g3_gelu_live"
    m_ok = Gemma3ForCausalLM(Gemma3TextConfig(**common, hidden_activation="gelu_pytorch_tanh")).eval()
    with torch.no_grad():
        m_ok.model.embed_tokens.weight.mul_(4.0)
    m_ok.save_pretrained(gelu_dir)

    toks = [list(range(1, 21)), list(range(3, 19))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _hf_reference(m_ok, toks, lids)
    be = mlx_stub(gelu_dir, forward="mlx-lm")
    for r, g in zip(ref, be.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-5


# ---------------------------------------------------------------------------
# 4. Eager RWKV (and biased Mamba) same-length batching
# ---------------------------------------------------------------------------


def test_eager_rwkv_same_length_batching_matches_single_prompt():
    torch.manual_seed(911)
    cfg = RwkvConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=3,
        attention_hidden_size=32,
        intermediate_size=64,
    )
    m = RwkvForCausalLM(cfg).eval()
    be = _eager_stub(m)
    assert be._supports_chunked_kv() is False

    short_a = [2, 5, 7]
    short_b = [9, 10, 11]
    long_p = list(range(1, 21))
    lids = [10, 11, 12, 13]

    # Guard: raw left-padding contaminates RWKV state and shifts probabilities dramatically.
    L = len(long_p)
    raw_ids = torch.tensor([[0] * (L - len(short_a)) + short_a, long_p])
    raw_att = torch.tensor([[0] * (L - len(short_a)) + [1] * len(short_a), [1] * L])
    with torch.no_grad():
        raw_alone = torch.softmax(m(input_ids=torch.tensor([short_a]), use_cache=False).logits[0, -1, lids].float(), -1)
        raw_padded = torch.softmax(
            m(input_ids=raw_ids, attention_mask=raw_att, use_cache=False).logits[0, -1, lids].float(), -1
        )
    assert (raw_alone - raw_padded).abs().max().item() > 0.05

    # EagerBackend: [2, 5, 7] gives identical probabilities alone and batched beside [1..20].
    alone = be.run([short_a], [lids])[0]
    ref_b = be.run([short_b], [lids])[0]
    ref_long = be.run([long_p], [lids])[0]

    calls = []
    orig_fwd = be._forward

    def tracked(**kw):
        calls.append(tuple(kw["input_ids"].shape))
        return orig_fwd(**kw)

    be._forward = tracked
    got_run = be.run([short_a, long_p, short_b], [lids, lids, lids])
    assert max(abs(a - b) for a, b in zip(alone, got_run[0])) < 1e-6
    assert max(abs(a - b) for a, b in zip(ref_long, got_run[1])) < 1e-6
    assert max(abs(a - b) for a, b in zip(ref_b, got_run[2])) < 1e-6
    # Equal-length prompts [2, 5, 7] and [9, 10, 11] still batch together in one forward; long_p runs separately.
    assert sorted(calls) == [(1, 20), (2, 3)]

    # Direct _batch call with unequal lengths also isolates by exact length cleanly.
    got_direct = be._batch([short_a, long_p], [lids, lids])
    assert max(abs(a - b) for a, b in zip(alone, got_direct[0])) < 1e-6
    assert max(abs(a - b) for a, b in zip(ref_long, got_direct[1])) < 1e-6


def test_eager_mamba_with_bias_same_length_batching_matches_single_prompt():
    torch.manual_seed(913)
    cfg = MambaConfig(
        vocab_size=64,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=2,
        conv_kernel=4,
        expand=2,
        use_bias=True,
    )
    m = MambaForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "bias" in name:
                p.normal_(0, 0.5)
            elif "norm" not in name and "A_log" not in name:
                p.mul_(2.0)

    short_p = [2, 5, 7]
    long_p = list(range(1, 21))
    lids = [10, 11, 12, 13]
    L = len(long_p)
    raw_ids = torch.tensor([[0] * (L - len(short_p)) + short_p, long_p])
    raw_att = torch.tensor([[0] * (L - len(short_p)) + [1] * len(short_p), [1] * L])
    with torch.no_grad():
        raw_alone = torch.softmax(m(input_ids=torch.tensor([short_p]), use_cache=False).logits[0, -1, lids].float(), -1)
        raw_padded = torch.softmax(
            m(input_ids=raw_ids, attention_mask=raw_att, use_cache=False).logits[0, -1, lids].float(), -1
        )
    assert (raw_alone - raw_padded).abs().max().item() > 0.05

    be = _eager_stub(m)
    alone = be.run([short_p], [lids])[0]
    batched = be.run([short_p, long_p], [lids, lids])[0]
    assert max(abs(a - b) for a, b in zip(alone, batched)) < 1e-6


# ---------------------------------------------------------------------------
# 5. TPU RoPE precedence
# ---------------------------------------------------------------------------


def test_tpu_model_config_rope_precedence_matches_transformers(tmp_path):
    base = {
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "max_position_embeddings": 128,
    }

    def resolve(name, extra):
        d = tmp_path / name
        d.mkdir()
        cfg = {**base, **extra}
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return tpu.model_config(d), LlamaConfig.from_dict(cfg)

    # Non-empty rope_scaling beats rope_parameters (matching Transformers' modeling_rope_utils).
    tc, hc = resolve(
        "scaling_beats_params",
        {
            "rope_scaling": {"rope_type": "default", "rope_theta": 10000.0},
            "rope_parameters": {"rope_type": "default", "rope_theta": 4.0},
        },
    )
    assert tc["theta"] == 10000.0 == float(hc.rope_parameters["rope_theta"])

    # Default rope_scaling shadows a stale non-default rope_parameters without spurious rejection.
    tc2, hc2 = resolve(
        "scaling_shadows_stale_linear",
        {
            "rope_scaling": {"rope_type": "default", "rope_theta": 50000.0},
            "rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": 4.0},
        },
    )
    assert tc2["theta"] == 50000.0 == float(hc2.rope_parameters["rope_theta"])

    # Non-empty rope_scaling without rope_theta falls back to top-level rope_theta (not rope_parameters).
    tc3, hc3 = resolve(
        "scaling_no_theta_falls_to_top",
        {
            "rope_scaling": {"rope_type": "default"},
            "rope_parameters": {"rope_type": "default", "rope_theta": 4.0},
            "rope_theta": 500000.0,
        },
    )
    assert tc3["theta"] == 500000.0 == float(hc3.rope_parameters["rope_theta"])

    # Empty / None rope_scaling falls back to rope_parameters.
    for tag, empty in (("empty_dict", {}), ("none_val", None)):
        tc4, hc4 = resolve(
            f"empty_scaling_{tag}",
            {
                "rope_scaling": empty,
                "rope_parameters": {"rope_type": "default", "rope_theta": 42000.0},
                "rope_theta": 500000.0,
            },
        )
        assert tc4["theta"] == 42000.0 == float(hc4.rope_parameters["rope_theta"])

    # Non-default effective rope_scaling is still refused even when rope_parameters is default.
    bad_d = tmp_path / "bad_scaling"
    bad_d.mkdir()
    (bad_d / "config.json").write_text(
        json.dumps({
            **base,
            "rope_scaling": {"rope_type": "linear", "factor": 2.0},
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="default RoPE only"):
        tpu.model_config(bad_d)


# ---------------------------------------------------------------------------
# 6. Gemma 4 MLX global_head_dim fallback
# ---------------------------------------------------------------------------


def test_mlx_gemma4_global_head_dim_with_and_without_per_layer_config(tmp_path):
    # Config with per_layer_config present and omitting global head_dim -> falls back to head_dim.
    ov_with = mlx_config_overrides({"model_type": "gemma4_text", "head_dim": 16, "per_layer_config": {}})
    assert ov_with["global_head_dim"] == 16

    # Config omitting BOTH global_head_dim AND per_layer_config -> preserves Transformers' 512 default.
    ov_without = mlx_config_overrides({"model_type": "gemma4_text", "head_dim": 16})
    assert "global_head_dim" not in ov_without

    ov_wrapped_without = mlx_config_overrides({"model_type": "gemma4", "text_config": {"head_dim": 16}})
    assert "global_head_dim" not in ov_wrapped_without.get("text_config", {})

    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub

    toks = [list(range(1, 17)), list(range(1, 11)) + [20, 21, 22]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]

    # Live case 1: Gemma4ForCausalLM(head_dim=16, global_head_dim=16) serializes per_layer_config: {}.
    torch.manual_seed(921)
    d_eq = tmp_path / "g4_eq"
    cfg_eq = Gemma4TextConfig(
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
    m_eq = Gemma4ForCausalLM(cfg_eq).eval()
    m_eq.save_pretrained(d_eq)
    saved_eq = json.loads((d_eq / "config.json").read_text(encoding="utf-8"))
    assert saved_eq.get("per_layer_config") == {} and "global_head_dim" not in saved_eq
    be_eq = mlx_stub(d_eq, forward="mlx-lm")
    assert be_eq.lm.args.global_head_dim == 16
    for r, g in zip(_hf_reference(m_eq, toks, lids), be_eq.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4

    # Live case 2: Gemma4ForCausalLM(head_dim=16) (default global_head_dim=512) with per_layer_config removed.
    torch.manual_seed(923)
    d_def = tmp_path / "g4_default_512"
    cfg_def = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=8,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        layer_types=["sliding_attention", "full_attention"],
    )
    m_def = Gemma4ForCausalLM(cfg_def).eval()
    m_def.save_pretrained(d_def)
    cfg_p = d_def / "config.json"
    saved_def = json.loads(cfg_p.read_text(encoding="utf-8"))
    saved_def.pop("per_layer_config", None)
    saved_def.pop("global_head_dim", None)
    cfg_p.write_text(json.dumps(saved_def), encoding="utf-8")

    ref_def = Gemma4ForCausalLM.from_pretrained(d_def).eval()
    be_def = mlx_stub(d_def, forward="mlx-lm")
    assert be_def.lm.args.global_head_dim == 512
    for r, g in zip(_hf_reference(ref_def, toks, lids), be_def.run(toks, lids)):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4


# ---------------------------------------------------------------------------
# 7. NVFP4 activation amax validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_val",
    [-1, -1e-9, 1e39, 1e100, float("nan"), float("inf"), float("-inf"), True, False, "1.0", None, [1.0]],
)
def test_nvfp4_amax_validation_rejects_invalid_values(tmp_path, bad_val):
    # Wrapped dict names the offending projection.
    with pytest.raises(ValueError, match=r"0\.q_proj"):
        load_nvfp4_amax({"amax": {"0.q_proj": bad_val}})

    # Unwrapped dict names the offending projection even when sibling projections are valid.
    with pytest.raises(ValueError, match=r"0\.q_proj"):
        load_nvfp4_amax({"0.q_proj": bad_val, "0.k_proj": 2.0, "0.v_proj": 2.0})

    # Direct validator and NVFP4Linear.of also reject every invalid value.
    with pytest.raises(ValueError, match=r"0\.q_proj"):
        nvfp4.validate_amax(bad_val, name="0.q_proj")

    lin = torch.nn.Linear(64, 128, bias=False)
    with pytest.raises(ValueError):
        nvfp4.NVFP4Linear.of(lin, bad_val)

    # JSON file inputs (when JSON-serializable) are also rejected naming the projection.
    if not isinstance(bad_val, float) or (bad_val == bad_val and abs(bad_val) != float("inf")):
        p = tmp_path / "bad.json"
        p.write_text(json.dumps({"amax": {"0.q_proj": bad_val}}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"0\.q_proj"):
            load_nvfp4_amax(str(p))


def test_nvfp4_linear_direct_init_validates_scales_and_accepts_valid_amax():
    from basal.gemma4_graph import Gemma4Graph

    torch.manual_seed(931)
    lin = torch.nn.Linear(64, 128, bias=False)
    q, s, wg = nvfp4.quantize(lin.weight.detach())

    # Direct NVFP4Linear.__init__ refuses non-positive, non-finite, or overflowing scales.
    for bad_xg in (
        torch.tensor([0.0]),
        torch.tensor([-1.0]),
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
    ):
        with pytest.raises(ValueError):
            nvfp4.NVFP4Linear(q, s, wg, bad_xg)

    # Overflow alpha = wg * xg in float32 even when wg and xg are individually finite.
    with pytest.raises(ValueError, match="alpha"):
        nvfp4.NVFP4Linear(q, s, torch.tensor([1e10]), torch.tensor([1e35]))

    # Gemma4Graph._nvfp4 validates every per-projection amax BEFORE taking max() over merged projections.
    g = Gemma4Graph.__new__(Gemma4Graph)
    attn = SimpleNamespace(
        q_proj=torch.nn.Linear(64, 128, bias=False),
        k_proj=torch.nn.Linear(64, 128, bias=False),
        v_proj=torch.nn.Linear(64, 128, bias=False),
        o_proj=torch.nn.Linear(128, 64, bias=False),
    )
    mlp = SimpleNamespace(
        gate_proj=torch.nn.Linear(64, 128, bias=False),
        up_proj=torch.nn.Linear(64, 128, bias=False),
        down_proj=torch.nn.Linear(128, 64, bias=False),
    )
    g.layers = [SimpleNamespace(self_attn=attn, mlp=mlp)]
    g.own = [True]
    g.qkv = {0: (torch.nn.Linear(64, 384, bias=False), [128, 128, 128])}
    g.gu = {0: (torch.nn.Linear(64, 256, bias=False), [128, 128])}

    bad_merged = {
        "amax": {
            "0.q_proj": -1,
            "0.k_proj": 2.0,
            "0.v_proj": 2.0,
            "0.o_proj": 2.0,
            "0.gate_proj": 2.0,
            "0.up_proj": 2.0,
            "0.down_proj": 2.0,
        }
    }
    with pytest.raises(ValueError, match=r"0\.q_proj"):
        g._nvfp4(bad_merged, keep=0, scope="all")

    bad_huge = {**bad_merged["amax"], "0.q_proj": 1e100}
    with pytest.raises(ValueError, match=r"0\.q_proj"):
        g._nvfp4({"amax": bad_huge}, keep=0, scope="all")

    good_all = {k: 2.0 for k in bad_merged["amax"]}
    assert g._nvfp4({"amax": good_all}, keep=0, scope="all") == 4
    assert isinstance(attn.q_proj, nvfp4.NVFP4Linear)

    # Valid calibration maxima pass load_nvfp4_amax, validate_amax, and NVFP4Linear.of cleanly.
    valid = {"0.q_proj": 0.0, "0.k_proj": 1.0, "0.v_proj": 100.0, "0.o_proj": 1e4}
    loaded = load_nvfp4_amax({"amax": valid})
    assert loaded == valid

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    for val in (0.0, 1.0, 100.0, 1e4, torch.tensor(4.0)):
        mod = nvfp4.NVFP4Linear.of(lin, val)
        y = mod(x)
        assert torch.isfinite(mod.alpha).all() and (mod.alpha > 0).all()
        assert torch.isfinite(mod.inv_g).all() and (mod.inv_g > 0).all()
        assert torch.isfinite(y).all()

    # Huge Python integer (400 digits) raises ValueError naming projection instead of uncaught OverflowError.
    with pytest.raises(ValueError, match=r"0\.q_proj"):
        load_nvfp4_amax({"amax": {"0.q_proj": 10**400}})

    # NVFP4Linear.__init__ rejects boolean tensors and numpy bool scalars.
    import numpy as np
    q, s, wg = nvfp4.quantize(lin.weight.data)
    with pytest.raises(ValueError, match="bool"):
        nvfp4.NVFP4Linear(q, s, wg, torch.tensor([True]))
    with pytest.raises(ValueError, match="bool"):
        nvfp4.NVFP4Linear(q, s, torch.tensor([True]), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="bool"):
        nvfp4.NVFP4Linear(q, s, wg, np.bool_(True))


def test_gemma4_per_layer_config_head_dim_not_clobbered_when_layer_types_omitted():
    """When layer_types is omitted and per_layer_config sets head_dim on a layer, mlx_config_overrides must not
    clobber it by falling back to local head_dim; multimodal gemma4 also propagates resized text_config.vocab_size."""
    cfg = {
        "model_type": "gemma4_text",
        "head_dim": 16,
        "per_layer_config": {"1": {"head_dim": 512}},
    }
    ov = mlx_config_overrides(cfg)
    assert "global_head_dim" not in ov

    mm_cfg = {
        "model_type": "gemma4",
        "text_config": {"model_type": "gemma4_text", "vocab_size": 256, "head_dim": 64},
    }
    mm_ov = mlx_config_overrides(mm_cfg)
    assert mm_ov.get("vocab_size") == 256
