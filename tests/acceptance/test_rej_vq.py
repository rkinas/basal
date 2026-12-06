"""Rejected review items on the looped models' quantisation and MoE kernels, checked against the code: the reason given
for each is pinned here, or was shown not to hold and its fix is pinned.

- Row FP8 on a looped Llama quantises the Coda layers before the last --fp8-bf16-layers, as 3.0.3 and the looped
  Gemma 4 graph do (kept for bit parity with 3.0.3).
- The MoE's expert indices come from the router's torch.topk: int64, never int32.
- The PyTorch reference of the row kernels broadcasts a smaller operand as PyTorch does (the CUDA kernels refuse it).
- Row FP8 quantisation of a row wider than one 65,536 tile (CUDA only).
- The W4A16 cache file: its mode, and one file per weights / layer set / packer.
"""
import copy
import json
import os
import stat

import pytest
import torch

from basal import varloop_graph as vg
from basal import varloop_kernels as vk
from basal.varloop_graph import VarLoopLlamaGraph


# ------------------------------------------------------------------------------------------------ VQ-05: Coda row FP8

@pytest.mark.parametrize("keep", [1, 2, 3])
def test_rej_vq_05__row_fp8_quantises_the_coda_layers_before_the_last_n_as_3_0_3(tmp_path, keep):
    """--mode fp8 (row scaling) on a looped Llama of 8 layers, 2 of them Coda (6, 7): the first and the last `keep`
    layers stay bf16 and every layer between them is row FP8, a Coda layer included when keep < 2. That is 3.0.3's
    rule (row_end = n - keep) and the looped Gemma 4 graph's; only keep = 0 changed (the readout layer stays bf16)."""
    from tests.test_varloop import _save_varloop_llama

    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=8, hidden=128, inter=256, heads=4, kv_heads=2,
                                          rank=16, awaken=True, bias=True, seed=37)
    cfg = json.loads((md / "varloop.json").read_text())
    n = 8
    assert cfg["n_coda"] == 2 and n - cfg["n_coda"] == 6  # the fixture has two Coda layers: 6 and 7
    g = VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=2, compile=False, merge=True, fp8="row",
                          fp8_bf16_layers=keep)
    got = [type(layer.self_attn.o_proj).__name__ for layer in g.layers]
    want = ["RowFP8Linear" if keep <= i < n - keep else "Linear" for i in range(n)]
    assert got == want
    down = [type(layer.mlp.down_proj).__name__ for layer in g.layers]
    assert down == want
    out = g.forward(torch.tensor([[2, 3, 4, 5, 6]]), ro=torch.tensor([[4]]), compiled=False)
    assert torch.isfinite(out).all()


# ------------------------------------------------------------------------------------ VQ-08: int64 expert indices

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rej_vq_08__the_moe_router_gives_int64_expert_indices(dtype):
    """Every MoE forward of the looped Gemma 4 model (graph engine: P["router"] = layer.router; eager: layer.router)
    takes its expert indices from transformers' Gemma4TextRouter, whose torch.topk returns int64: an int32 index
    never reaches the grouped path's scatter_add_ / argsort."""
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

    cfg = Gemma4TextConfig(hidden_size=32, num_experts=8, top_k_experts=2, moe_intermediate_size=16,
                           enable_moe_block=True, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, intermediate_size=64, vocab_size=64)
    torch.manual_seed(0)
    router = Gemma4TextRouter(cfg).to(dtype)
    _, w, idx = router(torch.randn(5, 32, dtype=dtype))
    assert idx.dtype == torch.int64 and idx.shape == (5, 2)
    assert ((idx >= 0) & (idx < 8)).all()


# ------------------------------------------------------------------------------ VQ-11: CPU reference broadcasting

def test_rej_vq_11__the_cpu_reference_broadcasts_a_smaller_anchor_as_pytorch_does():
    """The PyTorch references of the row kernels broadcast (h - anchor), so a smaller operand gives the answer of the
    expanded one on the CPU; only the CUDA kernels, which read [M, D] rows, refuse it (tests/test_varloop.py::
    test_row_kernels_refuse_operands_they_would_read_past)."""
    torch.manual_seed(0)
    h, anchor = torch.randn(4, 64), torch.randn(1, 64)
    assert torch.equal(vk.varloop_delta_rms_unit(h, anchor), vk.varloop_delta_rms_unit(h, anchor.expand_as(h)))
    res, w = torch.randn(1, 64), torch.rand(64) + 0.5
    a = vk.add_rmsnorm_rowfp8(h, res, w, 1e-6)
    b = vk.add_rmsnorm_rowfp8(h, res.expand_as(h).contiguous(), w, 1e-6)
    assert all(torch.equal(x.float(), y.float()) for x, y in zip(a, b))


# --------------------------------------------------------------------------------- VQ-13: rows over 65,536 (CUDA)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rej_vq_13__row_fp8_quantises_a_row_wider_than_65536_as_the_reference():
    """No looped checkpoint is refused for its width, so a row wider than 65,536 (one tile of 131,072) reaches the
    kernel if a checkpoint has one. It must give the reference's scales and codes (or the model must be refused at
    start-up)."""
    torch.manual_seed(0)
    D = 69632
    x = (torch.randn(3, D, device="cuda") * torch.tensor([[0.01], [1.0], [300.0]], device="cuda")).bfloat16()
    q, s = vk.quant_rowfp8(x)
    s_ref = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0
    q_ref = (x.float() / s_ref).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    torch.testing.assert_close(s[:3].float(), s_ref, rtol=0, atol=0)
    assert torch.equal(q[:3].float(), q_ref.float())


# ---------------------------------------------------------------------------------------- VQ-16: the W4A16 cache

def _u1_start(md, model):
    return vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)


@pytest.fixture
def u1_model(tmp_path, monkeypatch):
    from tests import test_varloop as tv

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=31)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": [1]}))
    monkeypatch.delenv("VARLOOP_U1_A16_LAYERS", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    return md, model, tmp_path / "xdg" / "basal" / "u1_a16"


def test_rej_vq_16__one_cache_file_per_weights_layer_set_and_packer(u1_model):
    """No eviction, by design (docs/WHATS_NEW.md: about 2 GB per variant, which nothing deletes): the file is keyed by
    the weights' fingerprint, the layer set and the packer, so a second start with the same weights reuses it and
    writes no other file."""
    md, model, cache = u1_model
    g1 = _u1_start(md, model)
    first = sorted(p.name for p in cache.glob("*.safetensors"))
    g2 = _u1_start(md, model)
    assert len(first) == 1 and sorted(p.name for p in cache.glob("*.safetensors")) == first
    assert g1.u1_a16_stats["weight_fingerprint"] == g2.u1_a16_stats["weight_fingerprint"]
    assert g1.u1_a16_stats["weight_fingerprint"] in first[0]


def test_rej_vq_16__the_cache_file_mode_follows_the_umask(u1_model):
    """The reason given for 0o644 (a 0o600 file would break a shared cache) is not what following the umask gives:
    under the usual umask 022 a new file is 0o644 anyway, as a shared cache needs. Under umask 077, though, a user asks
    for private files, and every other file basal writes follows that (decision logs 0o600, jsonl's new files the
    umask's mode); the W4A16 cache, packed from the served weights (a private model's too), is made world-readable.
    Here its folder already exists, readable by others (made at an earlier start under umask 022)."""
    md, model, cache = u1_model
    cache.mkdir(parents=True)
    for d in (cache, cache.parent, cache.parent.parent):
        d.chmod(0o755)
    old = os.umask(0o077)
    try:
        _u1_start(md, model)
    finally:
        os.umask(old)
    files = list(cache.glob("*.safetensors"))
    assert len(files) == 1
    mode = stat.S_IMODE(files[0].stat().st_mode)
    assert mode & 0o077 == 0, f"cache file mode {oct(mode)} under umask 077, in a folder others can read"
