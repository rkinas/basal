"""Regression tests for MLX Llama config overrides, Qwen3.5 bf16 compute casting,
Metal mixed-dtype promotion, VarLoop default_exit_tau='off' and Gemma 4 activation guard,
DiskTier ancestor/root checks, and Llama row-FP8 wrapper dtype guard."""
from __future__ import annotations

import copy
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from basal import llama_kernels as lk
from basal import state_disk
from basal import varloop as vl
from basal import varloop_graph as vg
from basal.engine import QWEN35_NORMS, MLXBackend, mlx_config_overrides, mlx_sliding_mistral_refused, qwen35_norms


def _tiny_tok(path: Path, vocab_size: int = 64):
    vocab = {f"t{i}": i for i in range(vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)


def _torch_probs(model, prompts, lids):
    out = []
    with torch.no_grad():
        for toks, ids in zip(prompts, lids):
            logits = model(input_ids=torch.tensor([toks])).logits[0, -1, ids].float()
            out.append(torch.softmax(logits, dim=-1).tolist())
    return out


# ---------------------------------------------------------------------------
# 1. MLX Llama default tie_word_embeddings matches HF LlamaConfig (False)
# ---------------------------------------------------------------------------


def test_mlx_config_overrides_llama_tie_word_embeddings_default_and_explicit():
    for mt in ("llama", "mistral", "qwen2"):
        assert mlx_config_overrides({"model_type": mt})["tie_word_embeddings"] is False
        assert "tie_word_embeddings" not in mlx_config_overrides({"model_type": mt, "tie_word_embeddings": True})
        assert "tie_word_embeddings" not in mlx_config_overrides({"model_type": mt, "tie_word_embeddings": False})
        wrapped = mlx_config_overrides({"model_type": "vlm", "text_config": {"model_type": mt}})
        assert wrapped["text_config"]["tie_word_embeddings"] is False


@pytest.mark.parametrize("family", ["mistral", "qwen2"])
def test_mlx_mistral_and_qwen2_omitted_tie_word_embeddings_match_cpu_eager(tmp_path, family):
    """Untied Mistral / Qwen2 checkpoints omitting tie_word_embeddings use lm_head.weight, matching PyTorch."""
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model
    from tests.test_mlx import mlx_stub, reference

    torch.manual_seed(17 if family == "mistral" else 19)
    if family == "mistral":
        cfg = MistralConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=None,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        )
        m = MistralForCausalLM(cfg).eval()
    else:
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        )
        m = Qwen2ForCausalLM(cfg).eval()

    with torch.no_grad():
        m.lm_head.weight.copy_(torch.randn_like(m.lm_head.weight) * 4.0)
    m.save_pretrained(tmp_path)

    cfg_path = tmp_path / "config.json"
    cfg_d = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_d.pop("tie_word_embeddings", None)
    cfg_path.write_text(json.dumps(cfg_d), encoding="utf-8")

    toks = [list(range(1, 25)), list(range(5, 30))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = reference(m, toks, lids)

    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert be.lm.args.tie_word_embeddings is False
    got = be.run(toks, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 2e-4, (family, r, g)

    # Guard: raw load_model without overrides silently ties embeddings and diverges from PyTorch.
    raw_model, _ = load_model(tmp_path)
    assert raw_model.args.tie_word_embeddings is True
    be.model = raw_model
    be._wrows = {}
    bad = be.run(toks, lids)
    assert max(abs(a - b) for r, g in zip(ref, bad) for a, b in zip(r, g)) > 0.05


@pytest.mark.parametrize("forward", MLXBackend.FORWARDS)
def test_mlx_llama_omitted_tie_word_embeddings_matches_cpu_eager(tmp_path, forward):
    """Untied Llama checkpoint omitting tie_word_embeddings from config.json uses lm_head.weight, matching PyTorch."""
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model
    from tests.test_mlx import mlx_stub, reference, tiny_llama

    m = tiny_llama(tmp_path)
    with torch.no_grad():
        # Make lm_head strongly distinct from embed_tokens so tying produces very different readouts.
        m.lm_head.weight.copy_(torch.randn_like(m.lm_head.weight) * 4.0)
    m.save_pretrained(tmp_path)

    cfg_path = tmp_path / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("tie_word_embeddings", None)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    toks = [list(range(1, 25)), list(range(5, 30))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = reference(m, toks, lids)

    be = mlx_stub(tmp_path, forward=forward)
    assert be.lm.args.tie_word_embeddings is False
    got = be.run(toks, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 2e-4, (r, g)

    # Guard: raw load_model without overrides silently ties embeddings and diverges from PyTorch.
    if forward == "mlx-lm":
        raw_model, _ = load_model(tmp_path)
        assert raw_model.args.tie_word_embeddings is True
        be.model = raw_model
        be._wrows = {}
        bad = be.run(toks, lids)
        assert max(abs(a - b) for r, g in zip(ref, bad) for a, b in zip(r, g)) > 0.05


def test_mlx_llama_explicit_tied_embeddings_honored(tmp_path):
    """A tied Llama checkpoint with explicit tie_word_embeddings=True stays tied and matches PyTorch."""
    pytest.importorskip("mlx.core")
    from tests.test_mlx import mlx_stub, reference

    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    m = LlamaForCausalLM(cfg).eval()
    m.save_pretrained(tmp_path)

    toks = [list(range(1, 20))]
    lids = [[10, 11, 12, 13]]
    ref = reference(m, toks, lids)
    be = mlx_stub(tmp_path, forward="mlx-lm")
    assert be.lm.args.tie_word_embeddings is True
    got = be.run(toks, lids)
    assert max(abs(a - b) for a, b in zip(ref[0], got[0])) < 2e-4


# ---------------------------------------------------------------------------
# 2. MLX HF Llama normalizes sliding_window / layer_types to full attention
# ---------------------------------------------------------------------------


def test_mlx_config_overrides_llama_ignores_sliding_window_and_preserves_other_families(tmp_path):
    ov = mlx_config_overrides({
        "model_type": "llama",
        "layer_types": ["full_attention", "sliding_attention"],
        "sliding_window": 4,
    })
    assert ov["layer_types"] is None
    assert ov["sliding_window"] is None
    assert ov["tie_word_embeddings"] is False

    # Normal Llama without sliding_window/layer_types does not add unnecessary keys.
    plain_ov = mlx_config_overrides({"model_type": "llama", "tie_word_embeddings": False})
    assert plain_ov == {}

    # Mistral sliding-window check and refusal stay intact.
    mistral_dir = tmp_path / "mistral_sw"
    mistral_dir.mkdir()
    mcfg = {"model_type": "mistral", "sliding_window": 4, "layer_types": ["sliding_attention"]}
    (mistral_dir / "config.json").write_text(json.dumps(mcfg), encoding="utf-8")
    assert "layer_types" not in mlx_config_overrides(mcfg)
    assert "sliding_window" not in mlx_config_overrides(mcfg)
    assert mlx_sliding_mistral_refused(mistral_dir) is not None

    # Gemma 4 and Qwen3.5 layer_types / sliding_window stay untouched.
    g4_ov = mlx_config_overrides({
        "model_type": "gemma4_text",
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 16,
    })
    assert "layer_types" not in g4_ov and "sliding_window" not in g4_ov
    q35_ov = mlx_config_overrides({
        "model_type": "qwen3_5_text",
        "layer_types": ["linear_attention", "full_attention"],
    })
    assert "layer_types" not in q35_ov and q35_ov["full_attention_interval"] == 2


@pytest.mark.parametrize("forward", MLXBackend.FORWARDS)
def test_mlx_llama_with_sliding_window_and_layer_types_matches_hf_full_attention(tmp_path, forward):
    """HF LlamaForCausalLM ignores sliding_window/layer_types; MLXBackend normalizes them so mlx-lm does too."""
    pytest.importorskip("mlx.core")
    from mlx_lm.utils import load_model

    torch.manual_seed(11)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=256,
        attention_bias=True,
        mlp_bias=True,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(6.0)
        m.lm_head.weight.mul_(4.0)
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    cfg_path = tmp_path / "config.json"
    cfg_d = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_d["layer_types"] = ["full_attention", "sliding_attention"]
    cfg_d["sliding_window"] = 4
    cfg_path.write_text(json.dumps(cfg_d), encoding="utf-8")

    # Reload via HF Transformers to confirm HF ignores sliding_window/layer_types.
    hf_reloaded = LlamaForCausalLM.from_pretrained(tmp_path).eval()
    prompts = [list(range(2, 42)), list(range(10, 50))]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref = _torch_probs(hf_reloaded, prompts, lids)

    be = MLXBackend(tmp_path, forward=forward)
    assert be.lm.model.swa_idx is None
    assert all(not ly.use_sliding for ly in be.lm.model.layers)
    if forward == "metal":
        assert be._metal
    got = be.run(prompts, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 3e-4, (forward, r, g)

    # Guard: raw load_model without overrides enables sliding attention on layer 1 and diverges from HF.
    if forward == "mlx-lm":
        raw_model, _ = load_model(tmp_path)
        assert raw_model.model.swa_idx == 1
        assert raw_model.model.layers[1].use_sliding is True
        be.model = raw_model
        bad = be.run(prompts, lids)
        assert max(abs(a - b) for r, g in zip(ref, bad) for a, b in zip(r, g)) > 1e-2


# ---------------------------------------------------------------------------
# 3. MLX Qwen3.5 --mlx-compute bf16 casts FP32 checkpoints to bfloat16
# ---------------------------------------------------------------------------


def test_mlx_qwen35_fp32_checkpoint_with_compute_bf16_actually_runs_in_bfloat16(tmp_path):
    """FP32 Qwen3.5 checkpoint loaded with compute='bf16' casts embeddings/linear weights and hidden states to
    bfloat16 while preserving exact float32 precision on A_log, dt_bias, linear_attn.norm.weight, and RMSNorms."""
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten
    from safetensors.torch import load_file, save_file
    from tests.test_mlx import LIDS, TOKS, mlx_stub, reference, tiny_qwen35

    fp32_dir = tmp_path / "q35_fp32"
    bf16_dir = tmp_path / "q35_bf16"
    m_fp32 = tiny_qwen35(fp32_dir, dtype=torch.float32)
    # Give A_log, dt_bias, and linear_attn.norm.weight non-bf16-representable float32 values to prove exact retention.
    with torch.no_grad():
        for n, p in m_fp32.named_parameters():
            if n.endswith(".dt_bias"):
                p.add_(0.00123456)
            elif n.endswith(".A_log"):
                p.add_(0.00076543)
            elif n.endswith(".linear_attn.norm.weight"):
                p.add_(0.00098765)
    m_fp32.save_pretrained(fp32_dir)

    m_bf16 = tiny_qwen35(bf16_dir, dtype=torch.bfloat16)
    with torch.no_grad():
        for n, p in m_bf16.named_parameters():
            if n.endswith(".dt_bias"):
                p.copy_(m_fp32.state_dict()[n].to(torch.bfloat16))
            elif n.endswith(".A_log"):
                p.copy_(m_fp32.state_dict()[n].to(torch.bfloat16))
            elif n.endswith(".linear_attn.norm.weight"):
                p.copy_(m_fp32.state_dict()[n].to(torch.bfloat16))
    m_bf16.save_pretrained(bf16_dir)

    be_bf16 = mlx_stub(fp32_dir, compute="bf16")
    assert be_bf16.compute == "bfloat16"
    assert be_bf16.lm.model.embed_tokens.weight.dtype == mx.bfloat16

    protected = (".A_log", ".dt_bias", ".linear_attn.norm.weight") + QWEN35_NORMS
    params = dict(tree_flatten(be_bf16.model.parameters()))
    gdn_keys = [k for k in params if k.endswith((".A_log", ".dt_bias", ".linear_attn.norm.weight"))]
    norm_keys = [k for k in params if k.endswith(QWEN35_NORMS)]
    other_keys = [k for k in params if not k.endswith(protected)]
    assert any(k.endswith(".A_log") for k in gdn_keys)
    assert any(k.endswith(".dt_bias") for k in gdn_keys)
    assert any(k.endswith(".linear_attn.norm.weight") for k in gdn_keys)
    assert norm_keys and other_keys
    assert {params[k].dtype for k in gdn_keys} == {mx.float32}, {k: params[k].dtype for k in gdn_keys}
    assert {params[k].dtype for k in norm_keys} == {mx.float32}, {k: params[k].dtype for k in norm_keys}
    assert {params[k].dtype for k in other_keys} == {mx.bfloat16}, {k: params[k].dtype for k in other_keys}

    # Verify Gated DeltaNet protected parameters retain bit-exact float32 values (never downcast through bf16).
    sd_fp32 = m_fp32.state_dict()
    for k in gdn_keys:
        hf_key = k.removeprefix("language_model.")
        arr = np.array(params[k])
        ref_arr = sd_fp32[hf_key].numpy()
        assert np.array_equal(arr, ref_arr), k
        bf16_rt = np.array(params[k].astype(mx.bfloat16).astype(mx.float32))
        assert not np.array_equal(arr, bf16_rt), f"{k} lost float32 precision"

    # Hidden states produced by _forward are genuinely bfloat16, while compute='auto' stays float32.
    h_bf16 = be_bf16.pool.submit(be_bf16._forward, [[1, 2, 3, 4]]).result()
    assert h_bf16.dtype == mx.bfloat16

    be_auto = mlx_stub(fp32_dir, compute="auto")
    assert be_auto.compute == "float32"
    h_fp32 = be_auto.pool.submit(be_auto._forward, [[1, 2, 3, 4]]).result()
    assert h_fp32.dtype == mx.float32

    # MLX-export style FP32 checkpoint (transposed conv1d so qwen35_norms returns {}): protected float32 params stay
    # exact float32 while embeddings and linear weights become bfloat16.
    mlx_exp_dir = tmp_path / "q35_mlx_export_fp32"
    mlx_exp_dir.mkdir()
    (mlx_exp_dir / "config.json").write_text((fp32_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    raw_tensors = load_file(str(fp32_dir / "model.safetensors"))
    exp_tensors = {}
    for k, v in raw_tensors.items():
        if "conv1d.weight" in k:
            exp_tensors[k] = v.movedim(2, 1).contiguous()
        elif k.endswith(QWEN35_NORMS):
            exp_tensors[k] = (1.0 + v.float()).contiguous()
        else:
            exp_tensors[k] = v
    save_file(exp_tensors, str(mlx_exp_dir / "model.safetensors"))
    assert qwen35_norms(mlx_exp_dir) == {}
    be_exp = mlx_stub(mlx_exp_dir, compute="bf16")
    exp_params = dict(tree_flatten(be_exp.model.parameters()))
    gdn_fp32 = (".A_log", ".dt_bias", ".linear_attn.norm.weight")
    assert {v.dtype for k, v in exp_params.items() if k.endswith(gdn_fp32)} == {mx.float32}
    assert {v.dtype for k, v in exp_params.items() if not k.endswith(gdn_fp32)} == {mx.bfloat16}
    assert be_exp.pool.submit(be_exp._forward, [[1, 2, 3, 4]]).result().dtype == mx.bfloat16

    # Readouts from FP32+compute='bf16' match BF16+compute='bf16' closely and reflect bf16 rounding vs FP32.
    be_bf16_ckpt = mlx_stub(bf16_dir, compute="bf16")
    got_fp32_as_bf16 = be_bf16.run_shared([(TOKS, LIDS)])[0]
    got_bf16_ckpt = be_bf16_ckpt.run_shared([(TOKS, LIDS)])[0]
    ref_fp32 = reference(m_fp32, TOKS, LIDS)
    for a, b in zip(got_fp32_as_bf16, got_bf16_ckpt):
        assert max(abs(x - y) for x, y in zip(a, b)) < 2e-3
    dp_vs_fp32 = [max(abs(x - y) for x, y in zip(r, g)) for r, g in zip(ref_fp32, got_fp32_as_bf16)]
    assert 2e-4 < max(dp_vs_fp32) < 0.05


# ---------------------------------------------------------------------------
# 4. Metal kernel mixed-dtype promotion across all 6 kernels and _is_fp32_proj
# ---------------------------------------------------------------------------


def test_metal_kernels_mixed_dtype_promotion_and_pure_dtype_exact_parity():
    """All 6 Metal kernel wrappers promote mixed dtypes via mx.result_type without overflow or narrowing,
    and keep bit-exact parity on pure float16 and bfloat16."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    act = pytest.importorskip("mlx_lm.models.activations")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_kernels as mk
    from basal.mlx_metal import _is_fp32_proj

    # _is_fp32_proj checks mx.result_type for every pair.
    for r_dt, b_dt, want in (
        (mx.float32, None, True),
        (mx.float32, mx.float16, True),
        (mx.float16, mx.float32, True),
        (mx.bfloat16, mx.float32, True),
        (mx.float16, mx.bfloat16, True),
        (mx.bfloat16, mx.float16, True),
        (mx.float16, mx.float16, False),
        (mx.float16, None, False),
        (mx.bfloat16, mx.bfloat16, False),
        (mx.bfloat16, None, False),
    ):
        raw = mx.zeros((2, 4), dtype=r_dt)
        bias = mx.zeros((4,), dtype=b_dt) if b_dt is not None else None
        assert _is_fp32_proj(raw, bias) is want, (r_dt, b_dt)

    D = 64
    eps = 1e-5

    # (a) add_rmsnorm: float16 + bfloat16 (>65504 overflow test) and bfloat16 + float32 (no narrowing)
    h_f16 = mx.full((2, D), 50000.0, dtype=mx.float16)
    r_bf16 = mx.full((2, D), 50000.0, dtype=mx.bfloat16)
    w_f16 = mx.ones((D,), dtype=mx.float16)
    ho, xo = mk.add_rmsnorm(h_f16, r_bf16, w_f16, eps)
    mx.eval(ho, xo)
    assert ho.dtype == mx.float32 and xo.dtype == mx.float32
    assert mx.all(mx.isfinite(ho)).item() and mx.all(mx.isfinite(xo)).item()
    ref_h = h_f16 + r_bf16
    ref_x = mx.fast.rms_norm(ref_h, w_f16, eps)
    np.testing.assert_allclose(np.array(ho), np.array(ref_h), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(xo), np.array(ref_x), rtol=1e-5, atol=1e-5)

    # add_rmsnorm: fp16 h + fp16 r + bf16 bias > 65504
    r_f16_big = mx.full((2, D), 50000.0, dtype=mx.float16)
    b_bf16_big = mx.full((D,), 50000.0, dtype=mx.bfloat16)
    ho2, xo2 = mk.add_rmsnorm(mx.zeros((2, D), dtype=mx.float16), r_f16_big, w_f16, eps, bias=b_bf16_big)
    mx.eval(ho2, xo2)
    assert ho2.dtype == mx.float32 and xo2.dtype == mx.float32
    assert mx.all(mx.isfinite(ho2)).item() and float(ho2[0, 0].item()) == pytest.approx(100000.0, rel=1e-3)

    # add_rmsnorm: bf16 + fp32 residual/bias/weight must promote to fp32 (never narrow back to bf16)
    h_bf = mx.full((2, D), 1024.0, dtype=mx.bfloat16)
    r_bf = mx.zeros((2, D), dtype=mx.bfloat16)
    w_bf = mx.ones((D,), dtype=mx.bfloat16)
    b_f32 = mx.full((D,), 0.5, dtype=mx.float32)  # bf16 ULP at 1024 is 8.0, so narrowing loses +0.5!
    ho3, xo3 = mk.add_rmsnorm(h_bf, r_bf, w_bf, eps, bias=b_f32)
    mx.eval(ho3, xo3)
    assert ho3.dtype == mx.float32 and xo3.dtype == mx.float32
    assert float(ho3[0, 0].item()) == pytest.approx(1024.5, abs=1e-5)

    w_f32 = mx.full((D,), 1.0009765625, dtype=mx.float32)
    ho4, xo4 = mk.add_rmsnorm(h_bf, r_bf, w_f32, eps)
    mx.eval(ho4, xo4)
    assert ho4.dtype == mx.bfloat16 and xo4.dtype == mx.float32

    # add_rmsnorm: 0-row preserves promoted dtypes
    h0, x0 = mk.add_rmsnorm(mx.zeros((0, D), dtype=mx.float16), mx.zeros((0, D), dtype=mx.bfloat16), w_f16, eps)
    assert h0.dtype == mx.float32 and x0.dtype == mx.float32
    h0b, x0b = mk.add_rmsnorm(mx.zeros((0, D), dtype=mx.bfloat16), mx.zeros((0, D), dtype=mx.bfloat16), w_f32, eps)
    assert h0b.dtype == mx.bfloat16 and x0b.dtype == mx.float32

    # (b) swiglu: fp16 + bf16 bias (>65504) and bf16 + fp32 bias
    I = 32
    gu_f16 = mx.full((2, 2 * I), 50000.0, dtype=mx.float16)
    b_bf16 = mx.full((2 * I,), 50000.0, dtype=mx.bfloat16)
    sw1 = mk.swiglu(gu_f16, bias=b_bf16)
    ref_sw1 = act.swiglu(gu_f16[:, :I] + b_bf16[:I], gu_f16[:, I:] + b_bf16[I:])
    mx.eval(sw1, ref_sw1)
    assert sw1.dtype == mx.float32 and mx.all(mx.isfinite(sw1)).item()
    np.testing.assert_allclose(np.array(sw1), np.array(ref_sw1), rtol=1e-5, atol=1e-3)

    gu_bf = mx.concatenate([mx.full((2, I), 1024.0, dtype=mx.bfloat16), mx.ones((2, I), dtype=mx.bfloat16)], axis=-1)
    b_f32_gu = mx.concatenate([mx.full((I,), 0.5, dtype=mx.float32), mx.zeros((I,), dtype=mx.float32)], axis=-1)
    sw2 = mk.swiglu(gu_bf, bias=b_f32_gu)
    ref_sw2 = act.swiglu(gu_bf[:, :I] + b_f32_gu[:I], gu_bf[:, I:] + b_f32_gu[I:])
    mx.eval(sw2, ref_sw2)
    assert sw2.dtype == mx.float32
    np.testing.assert_allclose(np.array(sw2), np.array(ref_sw2), rtol=1e-6, atol=1e-5)
    assert mk.swiglu(mx.zeros((0, 2 * I), dtype=mx.float16), bias=b_bf16).dtype == mx.float32

    # (c) swiglu_sep: fp16 g + bf16 u, bf16 g + fp32 u_bias, fp16 g + bf16 g_bias
    g_f16 = mx.full((2, I), 300.0, dtype=mx.float16)
    u_bf16 = mx.full((2, I), 300.0, dtype=mx.bfloat16)  # 300 * 300 = 90000 > 65504!
    ss1 = mk.swiglu_sep(g_f16, u_bf16)
    ref_ss1 = act.swiglu(g_f16, u_bf16)
    mx.eval(ss1, ref_ss1)
    assert ss1.dtype == mx.float32 and mx.all(mx.isfinite(ss1)).item()
    np.testing.assert_allclose(np.array(ss1), np.array(ref_ss1), rtol=1e-5, atol=1e-2)

    g_bf_in = mx.full((2, I), 1024.0, dtype=mx.bfloat16)
    u_bf_in = mx.ones((2, I), dtype=mx.bfloat16)
    ss2 = mk.swiglu_sep(g_bf_in, u_bf_in, g_bias=mx.full((I,), 0.5, dtype=mx.float32))
    ref_ss2 = act.swiglu(g_bf_in + mx.full((I,), 0.5, dtype=mx.float32), u_bf_in)
    mx.eval(ss2, ref_ss2)
    assert ss2.dtype == mx.float32
    np.testing.assert_allclose(np.array(ss2), np.array(ref_ss2), rtol=1e-6, atol=1e-5)
    assert mk.swiglu_sep(mx.zeros((0, I), dtype=mx.float16), mx.zeros((0, I), dtype=mx.bfloat16)).dtype == mx.float32

    # (d) qkv_rope, kv_rope, q_rope: fp16 + bf16 bias (>65504) and bf16 + fp32 bias
    T, H, Hkv, Dh = 3, 2, 1, 64
    rope = nn.RoPE(Dh, traditional=False, base=1000000.0)
    inv_f, trad = mk.rope_inv_freq(rope)
    pos = mx.array([0, 1, 2], dtype=mx.int32)

    for x_dt, b_dt, x_val, b_val in (
        (mx.float16, mx.bfloat16, 50000.0, 50000.0),
        (mx.bfloat16, mx.float32, 1024.0, 0.5),
        (mx.float16, mx.float32, 50000.0, 50000.0),
    ):
        qkv = mx.full((T, (H + 2 * Hkv) * Dh), x_val, dtype=x_dt)
        qb = mx.full(((H + 2 * Hkv) * Dh,), b_val, dtype=b_dt)
        q0, k0, v0 = mx.split(qkv + qb, [H * Dh, (H + Hkv) * Dh], axis=-1)
        qr = rope(q0.reshape(T, H, 1, Dh), offset=pos).reshape(T, H, Dh)
        kr = rope(k0.reshape(T, Hkv, 1, Dh), offset=pos).reshape(T, Hkv, Dh)
        vr = v0.reshape(T, Hkv, Dh)

        qo, ko, vo = mk.qkv_rope(qkv, pos, inv_f, H, Hkv, Dh, trad, bias=qb, bhd=False)
        kv_k, kv_v = mk.kv_rope(qkv[:, H * Dh:], pos, inv_f, Hkv, Dh, trad, bias=qb[H * Dh:], bhd=False)
        q_only = mk.q_rope(qkv[:, : H * Dh], pos, inv_f, H, Dh, trad, bias=qb[: H * Dh], bhd=False)
        mx.eval(qo, ko, vo, kv_k, kv_v, q_only, qr, kr, vr)

        for arr, ref_arr in ((qo, qr), (ko, kr), (vo, vr), (kv_k, kr), (kv_v, vr), (q_only, qr)):
            assert arr.dtype == mx.float32
            assert mx.all(mx.isfinite(arr)).item()
            np.testing.assert_allclose(np.array(arr), np.array(ref_arr), rtol=1e-4, atol=1e-2)

    # (e) Pure float16 and pure bfloat16: zero bit diffs vs MLX reference
    for dt in (mx.float16, mx.bfloat16):
        h_p = mx.random.normal((4, D), key=mx.random.key(10)).astype(dt)
        r_p = mx.random.normal((4, D), key=mx.random.key(11)).astype(dt)
        w_p = (mx.ones((D,)) + 0.1 * mx.random.normal((D,), key=mx.random.key(12))).astype(dt)
        b_p = (0.1 * mx.random.normal((D,), key=mx.random.key(13))).astype(dt)
        hp, xp = mk.add_rmsnorm(h_p, r_p, w_p, eps, bias=b_p)
        hp_ref = h_p + (r_p + b_p)
        xp_ref = mx.fast.rms_norm(hp_ref, w_p, eps)
        mx.eval(hp, xp, hp_ref, xp_ref)
        assert hp.dtype == dt and xp.dtype == dt
        assert bool(mx.array_equal(hp, hp_ref).item())
        np.testing.assert_allclose(np.array(xp.astype(mx.float32)), np.array(xp_ref.astype(mx.float32)), rtol=2e-2, atol=1e-3)

        gu_p = mx.random.normal((4, 2 * I), key=mx.random.key(14)).astype(dt)
        gb_p = (0.1 * mx.random.normal((2 * I,), key=mx.random.key(15))).astype(dt)
        sw_p = mk.swiglu(gu_p, bias=gb_p)
        ss_p = mk.swiglu_sep(gu_p[:, :I], gu_p[:, I:], g_bias=gb_p[:I], u_bias=gb_p[I:])
        sw_ref = act.swiglu(gu_p[:, :I] + gb_p[:I], gu_p[:, I:] + gb_p[I:])
        mx.eval(sw_p, ss_p, sw_ref)
        assert sw_p.dtype == dt and ss_p.dtype == dt
        assert bool(mx.array_equal(sw_p, sw_ref).item())
        assert bool(mx.array_equal(ss_p, sw_ref).item())

        qkv_p = mx.random.normal((T, (H + 2 * Hkv) * Dh), key=mx.random.key(16)).astype(dt)
        qb_p = (0.1 * mx.random.normal(((H + 2 * Hkv) * Dh,), key=mx.random.key(17))).astype(dt)
        q0p, k0p, v0p = mx.split(qkv_p + qb_p, [H * Dh, (H + Hkv) * Dh], axis=-1)
        qr_p = rope(q0p.reshape(T, H, 1, Dh), offset=pos).reshape(T, H, Dh)
        kr_p = rope(k0p.reshape(T, Hkv, 1, Dh), offset=pos).reshape(T, Hkv, Dh)
        vr_p = v0p.reshape(T, Hkv, Dh)
        qo_p, ko_p, vo_p = mk.qkv_rope(qkv_p, pos, inv_f, H, Hkv, Dh, trad, bias=qb_p, bhd=False)
        kv_kp, kv_vp = mk.kv_rope(qkv_p[:, H * Dh:], pos, inv_f, Hkv, Dh, trad, bias=qb_p[H * Dh:], bhd=False)
        q_only_p = mk.q_rope(qkv_p[:, : H * Dh], pos, inv_f, H, Dh, trad, bias=qb_p[: H * Dh], bhd=False)
        mx.eval(qo_p, ko_p, vo_p, kv_kp, kv_vp, q_only_p, qr_p, kr_p, vr_p)
        assert bool(mx.array_equal(qo_p, qr_p).item())
        assert bool(mx.array_equal(ko_p, kr_p).item())
        assert bool(mx.array_equal(vo_p, vr_p).item())
        assert bool(mx.array_equal(kv_kp, kr_p).item())
        assert bool(mx.array_equal(kv_vp, vr_p).item())
        assert bool(mx.array_equal(q_only_p, qr_p).item())


def test_metal_forward_mixed_fp16_bf16_biases_matches_basal_and_mlx_lm(tmp_path):
    """End-to-end MLXMetalForward on FP16 weights with BF16 biases (GQA-6, S<=8) promotes to FP32 and matches MLX."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    torch.manual_seed(5)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=384,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=1,
        head_dim=64,
        attention_bias=True,
        mlp_bias=True,
        rms_norm_eps=1e-5,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    m = LlamaForCausalLM(cfg).eval().to(torch.float16)
    with torch.no_grad():
        for ly in m.model.layers:
            for proj in (ly.self_attn.q_proj, ly.self_attn.k_proj, ly.self_attn.v_proj, ly.self_attn.o_proj,
                         ly.mlp.gate_proj, ly.mlp.up_proj, ly.mlp.down_proj):
                proj.bias = torch.nn.Parameter(torch.randn(proj.bias.shape, dtype=torch.bfloat16) * 0.1)
    m.save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    be_lm = MLXBackend(tmp_path, forward="mlx-lm")
    be_basal = MLXBackend(tmp_path, forward="basal")
    be_metal = MLXBackend(tmp_path, forward="metal")
    assert be_metal._metal

    # S=6 with H=6, Hkv=1 -> S*H = 36 > 32*Hkv: exercises _is_fp32_proj routing on fp16+bf16 bias!
    rows = [[2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 8, 9]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    p_lm = be_lm.run_shared([(rows, lids)])[0]
    p_basal = be_basal.run_shared([(rows, lids)])[0]
    p_metal = be_metal.run_shared([(rows, lids)])[0]
    for r_lm, r_b, g in zip(p_lm, p_basal, p_metal):
        assert all(np.isfinite(v) for v in g)
        assert max(abs(a - b) for a, b in zip(r_lm, g)) < 5e-3
        assert max(abs(a - b) for a, b in zip(r_b, g)) < 5e-3


# ---------------------------------------------------------------------------
# 5. VarLoop default_exit_tau='off' suppresses V6/V7 0.88 fallback
# ---------------------------------------------------------------------------


def test_varloop_default_exit_tau_off_suppresses_v6v7_fallback(tmp_path, monkeypatch):
    """Explicit default_exit_tau='off' in varloop.json must keep exit_tau=None even with V6/V7 + core_gate."""
    from tests.test_varloop import _save_varloop_gemma4_files
    from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    for k in ("VARLOOP_WORKSET", "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD",
              "VARLOOP_FP8_EXPERTS", "VARLOOP_FAST_KERNELS", "VARLOOP_SKIP_PAD"):
        monkeypatch.delenv(k, raising=False)

    base = {"n_prelude": 2, "n_block2": 2, "n_block3": 2, "n_coda": 2, "default_passes": 2, "max_passes": 4}
    assert vl.VarLoopConfig.from_dict(base).default_exit_tau_off is False
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": None}).default_exit_tau_off is False
    assert vl.VarLoopConfig.from_dict({**base, "default_exit_tau": 0.8}).default_exit_tau_off is False
    c_off = vl.VarLoopConfig.from_dict({**base, "default_exit_tau": "off"})
    assert c_off.default_exit_tau is None and c_off.default_exit_tau_off is True
    c_off_ws = vl.VarLoopConfig.from_dict({**base, "default_exit_tau": " OFF "})
    assert c_off_ws.default_exit_tau is None and c_off_ws.default_exit_tau_off is True

    md, model, _, _ = _save_varloop_gemma4_files(tmp_path / "g4_v6_off", n_layers=8, D=64, awaken=True, seed=77)
    _write_tiny_core_gate(md, D=64, bias_logit=2.0)
    _write_tiny_v6_controller(md, D=64)

    cfg_path = md / "varloop.json"
    cfg_d = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_d["default_passes"] = 2

    # Explicit "off" (and mixed-case whitespace " OFF ") disables the 0.88 fallback.
    for val in ("off", " OFF "):
        cfg_d["default_exit_tau"] = val
        cfg_path.write_text(json.dumps(cfg_d), encoding="utf-8")
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True)
        assert g.v6v7 is not None and g.core_gate is not None
        assert g.exit_tau is None
        # Explicit caller override still works.
        assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, exit_tau=0.75, merge=True).exit_tau == 0.75

    # Omitted or null keeps the 0.88 V6/V7 fallback.
    cfg_d["default_exit_tau"] = None
    cfg_path.write_text(json.dumps(cfg_d), encoding="utf-8")
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True).exit_tau == 0.88
    del cfg_d["default_exit_tau"]
    cfg_path.write_text(json.dumps(cfg_d), encoding="utf-8")
    assert vg.VarLoopGemma4Graph(copy.deepcopy(model), md, merge=True).exit_tau == 0.88


# ---------------------------------------------------------------------------
# 6. Gemma 4 VarLoop activation guard (graph rejects non-tanh-GELU; eager MoE honors act_fn)
# ---------------------------------------------------------------------------


def _save_tiny_varloop_gemma4_act(tmp_dir: Path, *, hidden_activation: str, enable_moe: bool, seed: int = 13):
    from safetensors.torch import save_file
    from tests.test_varloop import _make_gate_state_dict

    torch.manual_seed(seed)
    n_layers = 4
    D = 32
    R = 8
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=D,
        intermediate_size=64,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        enable_moe_block=enable_moe,
        num_experts=4 if enable_moe else None,
        top_k_experts=2 if enable_moe else None,
        moe_intermediate_size=32 if enable_moe else None,
        hidden_activation=hidden_activation,
        final_logit_softcapping=30.0,
        max_position_embeddings=128,
        rope_parameters={
            "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.5, "rope_theta": 10000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
    )
    model = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate_up_proj" in name or "down_proj" in name:
                p.normal_(0.0, 0.3)
        model.model.embed_tokens.weight.normal_(0.0, 1.0)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    vl_cfg = {
        "n_prelude": 1,
        "n_block2": 1,
        "n_block3": 1,
        "n_coda": 1,
        "gate_rank": R,
        "default_passes": 2,
        "max_passes": 3,
        "rms_eps": 1e-6,
        "arch": "gemma4",
    }
    (tmp_dir / vl.VARLOOP_CONFIG_FILE).write_text(json.dumps(vl_cfg), encoding="utf-8")
    _, gates = _make_gate_state_dict(n_core=2, hidden_size=D, rank=R, awaken=True, seed=seed + 1)
    save_file(gates, str(tmp_dir / vl.VARLOOP_GATES_FILE))
    return model


@pytest.mark.parametrize("enable_moe", [False, True])
def test_varloop_gemma4_graph_rejects_non_gelu_pytorch_tanh_activation(tmp_path, enable_moe):
    """VarLoopGemma4Graph must reject hidden_activation != 'gelu_pytorch_tanh' and direct callers to --mode eager."""
    md = tmp_path / f"g4_relu_moe_{int(enable_moe)}"
    model = _save_tiny_varloop_gemma4_act(md, hidden_activation="relu", enable_moe=enable_moe)
    with pytest.raises(ValueError, match="gelu_pytorch_tanh.*--mode eager"):
        vg.VarLoopGemma4Graph(model, md)


def test_varloop_forward_gemma4_moe_honors_configured_hidden_activation(tmp_path):
    """Eager VarLoopForward evaluates Gemma 4 MoE experts with layer.experts.act_fn (e.g. relu),
    matching HF Gemma4ForCausalLM on 1 pass and diverging from tanh-GELU on both 1 and 2 passes."""
    md_relu = tmp_path / "g4_moe_relu"
    model_relu = _save_tiny_varloop_gemma4_act(md_relu, hidden_activation="relu", enable_moe=True, seed=29)

    toks = [[1, 5, 9, 13, 17], [2, 6, 10, 14, 18, 22]]
    lids = [[10, 11, 12, 13], [14, 15, 16, 17]]
    ref_hf = _torch_probs(model_relu, toks, lids)

    vf_1 = vl.VarLoopForward(model_relu, md_relu, num_passes=1)
    got_1 = vf_1.run_groups([(toks, lids)])[0]
    for r, g in zip(ref_hf, got_1):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-5, (r, g)

    # Multi-pass gated path also honors relu (distinct from forcing gelu_pytorch_tanh on the same weights).
    vf_2_relu = vl.VarLoopForward(model_relu, md_relu, num_passes=2)
    got_2_relu = vf_2_relu.run_groups([(toks, lids)])[0]
    vf_2_tanh = vl.VarLoopForward(model_relu, md_relu, num_passes=2)
    vf_2_tanh._gemma4_tanh_gelu = True
    got_2_tanh = vf_2_tanh.run_groups([(toks, lids)])[0]
    assert max(abs(a - b) for r, g in zip(got_2_relu, got_2_tanh) for a, b in zip(r, g)) > 1e-3


# ---------------------------------------------------------------------------
# 7. DiskTier security & root-path fixes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file owners and modes")
def test_disk_tier_and_preflight_reject_filesystem_root(tmp_path, monkeypatch):
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 4 << 20, raising=False)
    for root in ("/", "///", "/.."):
        with pytest.raises(ValueError, match="filesystem root"):
            state_disk.preflight(root)
        for quiet in (False, True):
            with pytest.raises(ValueError, match="filesystem root"):
                state_disk.DiskTier(root, 1 << 20, "sig", lambda t: b"k", lambda t: [], lambda n, kv: None, quiet=quiet)


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file owners and modes")
@pytest.mark.parametrize("quiet", [False, True])
def test_disk_tier_checks_ancestors_before_mkdir_even_when_quiet(tmp_path, monkeypatch, capsys, quiet):
    """DiskTier must refuse a 0o777 ancestor BEFORE creating missing parents, even when quiet=True;
    for a 0o775 ancestor, quiet=True suppresses printing warnings to stderr."""
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 4 << 20, raising=False)
    monkeypatch.setattr(state_disk.DiskTier, "LOCK_WAIT", 0.1, raising=False)

    world = tmp_path / "world777"
    world.mkdir()
    os.chmod(world, 0o777)

    # Nested non-existent path under 0o777 parent: must fail without creating any child directory.
    nested = world / "a" / "b" / "states"
    with pytest.raises(ValueError, match="writable by all users"):
        state_disk.DiskTier(nested, 1 << 20, "sig", lambda t: b"k", lambda t: [], lambda n, kv: None, quiet=quiet)
    assert not (world / "a").exists()

    # Direct child (missing and existing 0o700) under 0o777 parent: must also fail even when quiet=True.
    direct = world / "direct_states"
    with pytest.raises(ValueError, match="writable by all users"):
        state_disk.DiskTier(direct, 1 << 20, "sig", lambda t: b"k", lambda t: [], lambda n, kv: None, quiet=quiet)
    assert not direct.exists()

    direct.mkdir(mode=0o700)
    os.chmod(direct, 0o700)
    with pytest.raises(ValueError, match="writable by all users"):
        state_disk.DiskTier(direct, 1 << 20, "sig", lambda t: b"k", lambda t: [], lambda n, kv: None, quiet=quiet)

    # Group-writable (0o775) parent succeeds; quiet=True suppresses stderr warnings while quiet=False prints them.
    grp = tmp_path / f"grp775_{int(quiet)}"
    grp.mkdir()
    os.chmod(grp, 0o775)
    capsys.readouterr()
    tier = state_disk.DiskTier(grp / "sub" / "states", 1 << 20, "sig", lambda t: b"k", lambda t: [],
                               lambda n, kv: None, quiet=quiet)
    try:
        err = capsys.readouterr().err
        if quiet:
            assert err == ""
        else:
            assert "writable by its group" in err
    finally:
        tier.close()


# ---------------------------------------------------------------------------
# 8. Llama row-FP8 chunk wrapper delegates any non-BF16 output_dtype to torchao
# ---------------------------------------------------------------------------


def test_llama_fp8_row_chunks_wrapper_delegates_all_non_bf16_output_dtypes(monkeypatch):
    """install_fp8_row_chunks's wrapper routes only output_dtype==bfloat16 to _llama_scaled_mm_rows;
    float32 and float16 (with or without bias) delegate to torchao's original function."""
    calls = []
    f8 = types.ModuleType("float8_tensor")
    f8.addmm_float8_unwrapped_inference = lambda *a, **k: calls.append(("orig", a[4], k.get("bias") is not None))
    names = [
        "torchao",
        "torchao.quantization",
        "torchao.quantization.quantize_",
        "torchao.quantization.quantize_.workflows",
        "torchao.quantization.quantize_.workflows.float8",
    ]
    for n in names:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    sys.modules[names[-1]].float8_tensor = f8
    monkeypatch.setitem(sys.modules, names[-1] + ".float8_tensor", f8)
    monkeypatch.setattr(lk, "_FP8_ROWS_ORIG", [])
    monkeypatch.setattr(lk, "_FP8_ROWS_L2", [0])
    monkeypatch.delenv("BASAL_FP8_ROWS", raising=False)
    monkeypatch.setattr(lk, "_llama_scaled_mm_rows", lambda *a: calls.append(("rows", a[5], a[4] is not None)))

    K, N = 4096, 4096
    assert lk.install_fp8_row_chunks((12, 1), 1 << 20, [(K, N)])
    rows = lk._fp8_rows_for(K, N)
    M = rows * 2
    a = torch.zeros(M, K)
    b = torch.zeros(K, N)
    sa = torch.ones(M, 1)
    sb = torch.ones(1, N)

    for dt, expect in (
        (torch.bfloat16, "rows"),
        (torch.float32, "orig"),
        (torch.float16, "orig"),
    ):
        for with_bias in (False, True):
            bias = torch.zeros(N, dtype=dt) if with_bias else None
            calls.clear()
            f8.addmm_float8_unwrapped_inference(a, sa, b, sb, dt, bias=bias)
            assert calls == [(expect, dt, with_bias)], (dt, with_bias, calls)
