"""--mlx-forward metal start-up memory: merging q / k / v and gate / up must not hold every layer's original and merged
projections at the same time.

MLXMetalForward built every layer's merged projections before it pointed the original weights at views of them, so
the start-up peak held the original projections and all merged copies at once (12-layer fp32 fixture: 102 MiB active
before, 167 MiB at the peak, 102 MiB after). Built and rebound one layer at a time, the peak stays within a few layers'
merged projections of the weights, the memory after start-up is the same, and the readout does not change.

Fixture: a 12-layer fp32 Llama with head size 64 (so the Metal forward takes it), started as basal-serve --mode mlx
--mlx-forward metal starts it.
"""
import gc

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal.engine import MLXBackend

MiB = 2 ** 20
PROMPTS = [list(range(1, 40)), list(range(5, 60)), [9, 8, 7, 6, 5, 4, 3, 2]]
LIDS = [[10, 11], [12, 13, 14], [10, 15]]


def tiny_llama_12(path):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=256, intermediate_size=1024, num_hidden_layers=12,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=256,
                      attention_bias=True, mlp_bias=True, tie_word_embeddings=False,
                      rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.1)
    m.save_pretrained(path)
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}, unk_token="t1"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1", unk_token="t1").save_pretrained(path)
    return m


def merged_bytes(m):
    """Bytes of every merged projection the Metal forward builds: q / k / v (k / v in the last layer) and gate / up,
    weights and biases (fp32)."""
    n, total = len(m.model.layers), 0
    for i, layer in enumerate(m.model.layers):
        a, mlp = layer.self_attn, layer.mlp
        mods = ([a.k_proj, a.v_proj] if i == n - 1 else [a.q_proj, a.k_proj, a.v_proj]) + [mlp.gate_proj, mlp.up_proj]
        total += sum(p.numel() * p.element_size() for mod in mods for p in mod.parameters())
    return total


def reference(m, toks, lids):
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
            out.append(torch.softmax(lp[ids], -1).tolist())
    return out


@pytest.mark.xfail(strict=True, reason="M12: not fixed: MLXMetalForward still builds every layer's merged "
                                      "projections before it rebinds the originals to views")
def test_p_m12__metal_start_up_peak_holds_at_most_a_few_layers_of_merged_projections(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs MLX with Metal (Apple silicon)")
    from basal import mlx_metal
    m = tiny_llama_12(tmp_path)
    merged = merged_bytes(m)
    seen = {}
    build = mlx_metal.MLXMetalForward.build.__func__

    def measured_build(cls, lm):
        mx.eval(lm.parameters())
        gc.collect()
        seen["before"] = mx.get_active_memory()
        mx.reset_peak_memory()
        out = build(cls, lm)
        mx.eval(lm.parameters())
        gc.collect()
        seen["peak"], seen["after"] = mx.get_peak_memory(), mx.get_active_memory()
        return out

    monkeypatch.setattr(mlx_metal.MLXMetalForward, "build", classmethod(measured_build))
    be = MLXBackend(str(tmp_path), forward="metal")
    assert be._metal and "gate/up=merged" in be.forward, be.forward  # the projections are still merged
    extra_peak = seen["peak"] - seen["before"]
    extra_after = seen["after"] - seen["before"]
    report = (f"active before {seen['before'] / MiB:.1f} MiB, peak {seen['peak'] / MiB:.1f} MiB, after "
              f"{seen['after'] / MiB:.1f} MiB; all merged projections {merged / MiB:.1f} MiB")
    # one layer at a time: about 1/12 of the merged projections above the weights; all at once: all of them
    assert extra_peak <= 0.25 * merged, f"start-up peak holds originals and merged copies together: {report}"
    assert extra_after <= 0.05 * merged, f"memory after start-up grew: {report}"
    # the readout is unchanged: fp32 transformers reference (the Metal forward's tolerance)
    got = be.run(PROMPTS, LIDS)
    err = max(abs(x - y) for r, g in zip(reference(m, PROMPTS, LIDS), got) for x, y in zip(r, g))
    assert err < 1e-3, err
