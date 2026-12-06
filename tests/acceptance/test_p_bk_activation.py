"""Llama checkpoints whose MLP activation is not SiLU (config.json "hidden_act": "relu") on --mode mlx and --mode tpu.

The MLX forwards (mlx-lm's, basal's and the Metal one) and the TPU forward compute a SwiGLU MLP whatever the
checkpoint says. A ReLU checkpoint must either be read as transformers reads it (fp32 reference, same weights) or be
refused when the backend starts; a SiLU checkpoint of the same shape (the positive control) loads and matches.

Fixture: a two-layer Llama with head size 64 (so the Metal forward takes it), random biases, untied head.
"""
import json
import re
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal.engine import MLXBackend

ACT_REFUSAL = re.compile(r"relu|activation|hidden_act", re.I)
PROMPTS = [list(range(1, 40)), list(range(5, 60)), [9, 8, 7, 6, 5, 4, 3, 2]]
LIDS = [[10, 11], [12, 13, 14], [10, 15]]
TOL = {"mlx-lm": 2e-4, "basal": 2e-4, "metal": 1e-3}


def tiny_llama(path: Path, act: str):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=64, max_position_embeddings=256, attention_bias=True,
                      mlp_bias=True, tie_word_embeddings=False, hidden_act=act,
                      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.1)
            elif n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(4.0)
    path.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(path)
    assert json.loads((path / "config.json").read_text(encoding="utf-8"))["hidden_act"] == act
    _write_tokenizer(path)
    return m


def _write_tokenizer(path):
    """A word-level tokenizer over the 64 ids (offline), so that the backend starts as basal-serve starts it."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}, unk_token="t1"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1", unk_token="t1").save_pretrained(path)


def reference(m, toks, lids):
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
            out.append(torch.softmax(lp[ids], -1).tolist())
    return out


def worst(ref, got):
    return max(abs(x - y) for r, g in zip(ref, got) for x, y in zip(r, g))


def start_mlx(path, forward):
    """MLXBackend as basal-serve --mode mlx --mlx-forward <forward> starts it -> (backend, None) or (None, refusal)."""
    try:
        return MLXBackend(str(path), forward=forward), None
    except (ValueError, SystemExit, NotImplementedError) as e:
        return None, str(e)


@pytest.mark.xfail(strict=True, reason="H08: not fixed: --mode mlx loads a hidden_act='relu' Llama and computes SwiGLU "
                                      "on every MLX forward (only the TPU config reader refuses it)")
@pytest.mark.parametrize("forward", ["mlx-lm", "basal", "metal"])
def test_p_h08__mlx_reads_a_relu_llama_as_transformers_or_refuses_it(tmp_path, forward):
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    # positive control: the SiLU checkpoint loads on this forward and matches transformers
    silu = tiny_llama(tmp_path / "silu", "silu")
    be, why = start_mlx(tmp_path / "silu", forward)
    assert be is not None, f"the SiLU control was refused: {why}"
    if forward == "metal":
        assert be._metal, be.forward
    assert worst(reference(silu, PROMPTS, LIDS), be.run(PROMPTS, LIDS)) < TOL[forward]
    # ReLU: same shape and seed, only hidden_act differs
    relu = tiny_llama(tmp_path / "relu", "relu")
    be, why = start_mlx(tmp_path / "relu", forward)
    if be is None:
        assert ACT_REFUSAL.search(why), f"refused, but not for its activation: {why}"
        return
    err = worst(reference(relu, PROMPTS, LIDS), be.run(PROMPTS, LIDS))
    assert err < TOL[forward], (f"--mlx-forward {forward} ({be.forward}) loaded a ReLU checkpoint and its option "
                                f"probabilities differ from transformers' by {err:.4f}")


def test_p_h08__tpu_config_reader_refuses_a_relu_llama(tmp_path):
    """The TPU forward always computes SwiGLU: its config reader must refuse the ReLU checkpoint (or record the
    activation, for a forward that applies it), and still accept the SiLU control."""
    from basal.tpu import model_config
    tiny_llama(tmp_path / "silu", "silu")
    tiny_llama(tmp_path / "relu", "relu")
    model_config(tmp_path / "silu")  # positive control
    try:
        c = model_config(tmp_path / "relu")
    except ValueError as e:
        assert ACT_REFUSAL.search(str(e)), f"refused, but not for its activation: {e}"
        return
    assert "relu" in {str(v).lower() for v in c.values()}, (
        f"the TPU config reader accepted hidden_act='relu' and does not pass it to the forward: {c}")
    pytest.importorskip("jax", reason="a TPU forward that applies ReLU needs jax to be checked")
    pytest.fail("the TPU config records ReLU: add a parity check of its forward against transformers")
