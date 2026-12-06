"""Regression tests for MLXBackend loading bugs (R4-MTL-05/H2, R4-MTL-06/H4, R4-MTL-07/M1, R4-MTL-08/M2)
on real Apple Silicon MLX."""
from __future__ import annotations

import json
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from basal.engine import MLXBackend, Refused, mlx_config_overrides, qwen35_norms

mx = pytest.importorskip("mlx.core")


def tiny_tok(path):
    vocab = {f"t{i}": i for i in range(64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)


def _save_tiny_qwen35(path, *, conv_kernel_dim=1, full_attention_interval=2, num_hidden_layers=4, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=conv_kernel_dim,
        full_attention_interval=full_attention_interval,
        tie_word_embeddings=True,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = Qwen3_5ForCausalLM(cfg).eval()
    # Give RMSNorms non-zero weights so missing (1 + w) vs double (2 + w) causes a huge difference!
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.uniform_(-0.3, 0.3)
    model.save_pretrained(path)
    tiny_tok(path)
    return model


def _torch_probs(model, prompts, lids):
    out = []
    with torch.no_grad():
        for toks, ids in zip(prompts, lids):
            logits = model(input_ids=torch.tensor([toks])).logits[0, -1, ids].float()
            out.append(torch.softmax(logits, dim=-1).tolist())
    return out


# ---------------------------------------------------------------------------
# H2 (R4-MTL-05): Sliding-window Mistral must be refused at MLX load naming --mode eager
# ---------------------------------------------------------------------------
def test_h2__sliding_window_mistral_refused_in_mlx(tmp_path):
    torch.manual_seed(0)
    cfg = MistralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=4,
        pad_token_id=0,
        eos_token_id=1,
    )
    MistralForCausalLM(cfg).eval().save_pretrained(tmp_path)
    tiny_tok(tmp_path)
    with pytest.raises(Refused, match="--mode eager"):
        MLXBackend(tmp_path)


# ---------------------------------------------------------------------------
# H4 (R4-MTL-06): Qwen3.5 linear_conv_kernel_dim == 1 gets (1 + w) RMSNorm ONCE (never twice on format=mlx)
# ---------------------------------------------------------------------------
def test_h4__qwen35_conv_kernel_dim_1_norm_conversion_exact_once(tmp_path):
    hf_dir = tmp_path / "hf_k1"
    model = _save_tiny_qwen35(hf_dir, conv_kernel_dim=1, full_attention_interval=2, num_hidden_layers=4, seed=7)

    # Raw HF checkpoint: qwen35_norms must return non-empty dict
    norms_hf = qwen35_norms(hf_dir)
    assert norms_hf, "raw HF Qwen3.5 checkpoint at linear_conv_kernel_dim=1 must trigger 1+w norm conversion"

    # Real MLX forward must match PyTorch Qwen3_5ForCausalLM!
    prompts = [[3, 5, 7, 9, 11, 13], [4, 8, 12, 16, 20]]
    lids = [[10, 11, 12, 13], [10, 11, 12, 13]]
    ref = _torch_probs(model, prompts, lids)
    be = MLXBackend(hf_dir)
    got = be.run(prompts, lids)
    for r, g in zip(ref, got):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (r, g)

    # Export via mlx_lm.utils.save_model (format=mlx): qwen35_norms must return {} so 1+w is NOT applied twice!
    from mlx_lm.utils import save_model
    mlx_dir = tmp_path / "mlx_k1"
    mlx_dir.mkdir()
    save_model(mlx_dir, be.model)
    (mlx_dir / "config.json").write_text((hf_dir / "config.json").read_text())
    tiny_tok(mlx_dir)
    assert qwen35_norms(mlx_dir) == {}, "format=mlx export must NOT apply 1+w a second time"
    be2 = MLXBackend(mlx_dir)
    got2 = be2.run(prompts, lids)
    for r, g in zip(ref, got2):
        assert max(abs(a - b) for a, b in zip(r, g)) < 1e-4, (r, g)


# ---------------------------------------------------------------------------
# M1 (R4-MTL-07): Qwen3.5 layer_types without full_attention_interval
# ---------------------------------------------------------------------------
def test_m1__qwen35_derives_periodic_interval_and_refuses_nonperiodic(tmp_path):
    # Real Transformers-saved Qwen3_5TextConfig(full_attention_interval=2) omits full_attention_interval in config.json!
    hf_dir = tmp_path / "periodic"
    model = _save_tiny_qwen35(hf_dir, conv_kernel_dim=4, full_attention_interval=2, num_hidden_layers=4, seed=11)
    cfg = json.loads((hf_dir / "config.json").read_text())
    assert "full_attention_interval" not in cfg
    assert cfg["layer_types"] == ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    ov = mlx_config_overrides(cfg)
    assert ov["full_attention_interval"] == 2

    # Loads cleanly and matches PyTorch
    prompts = [[2, 4, 6, 8, 10, 12]]
    lids = [[10, 11, 12, 13]]
    ref = _torch_probs(model, prompts, lids)
    be = MLXBackend(hf_dir)
    got = be.run(prompts, lids)
    assert max(abs(a - b) for a, b in zip(ref[0], got[0])) < 1e-4

    # Nonperiodic layer_types must raise Refused BEFORE loading weights
    nonp = tmp_path / "nonperiodic"
    nonp.mkdir()
    bad_cfg = dict(cfg, layer_types=["full_attention", "linear_attention", "linear_attention", "full_attention"])
    (nonp / "config.json").write_text(json.dumps(bad_cfg))
    tiny_tok(nonp)
    with pytest.raises(Refused, match="nonperiodic|layer_types"):
        MLXBackend(nonp)


# ---------------------------------------------------------------------------
# M2 (R4-MTL-08): Shared-prefix Qwen3.5 conv tail at width 1 and width 4
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_dim", [1, 4])
def test_m2__qwen35_shared_prefix_matches_independent_forwards(tmp_path, kernel_dim):
    hf_dir = tmp_path / f"q35_k{kernel_dim}"
    model = _save_tiny_qwen35(hf_dir, conv_kernel_dim=kernel_dim, full_attention_interval=2, num_hidden_layers=4,
                              seed=19 + kernel_dim)
    prefix = [3, 6, 9, 12, 15, 18, 21, 24]
    group = [prefix + [30, 31, 32], prefix + [40, 41], prefix + [50, 51, 52, 53]]
    lids = [[10, 11, 12, 13]] * len(group)
    ref = _torch_probs(model, group, lids)

    be = MLXBackend(hf_dir)
    indep = be.run(group, lids)
    shared = be.run_shared([(group, lids)])[0]
    for r, ind, sh in zip(ref, indep, shared):
        assert max(abs(a - b) for a, b in zip(r, ind)) < 1e-4, (r, ind)
        assert max(abs(a - b) for a, b in zip(ind, sh)) < 1e-4, (ind, sh)
