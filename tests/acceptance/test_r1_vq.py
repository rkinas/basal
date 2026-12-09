"""Acceptance tests for the round-1 review findings VQ-01 .. VQ-16: VarLoop quantisation (W4A16 packing and its
cache, row FP8, NVFP4 on looped models) and the VarLoop kernels' wrappers.

Each test follows the reviewer's scenario on the repository's tiny looped fixtures (tests/test_varloop.py). The Triton
and CUDA kernels themselves cannot run on a CPU-only host: their tests are skipped without CUDA, and the CPU tests
check what a CPU can see (the torch fallbacks, the wrappers before a kernel launch, the arguments a kernel gets)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
import torch

from basal import engine
from basal import u1_a16_triton as u1a
from basal import varloop_graph as vg
from basal import varloop_kernels as vk
from tests import test_varloop as tv

CUDA = torch.cuda.is_available()
try:
    import triton  # noqa: F401
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
needs_cuda_triton = pytest.mark.skipif(not (CUDA and HAS_TRITON), reason="needs a CUDA GPU with Triton")


class _FakeCuda(torch.Tensor):
    """A CPU tensor that answers is_cuda=True: drives a wrapper's CUDA branch on a host without a GPU."""

    @property
    def is_cuda(self):
        return True


def _fake_cuda(t):
    return torch.Tensor._make_subclass(_FakeCuda, t)


def _gemma(tmp_path, seed=17):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=seed)
    return md, model


def _u1_cache(monkeypatch, tmp_path, md, layers=(1,)):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for k in ("VARLOOP_U1_A16_LAYERS", "VARLOOP_U1_A16_EMBED", "VARLOOP_AUTO"):
        monkeypatch.delenv(k, raising=False)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps({"u1_layers": list(layers)}))
    return tmp_path / "xdg" / "basal" / "u1_a16"


def _r():
    return u1a.get_had16_3_matrix("cpu", torch.float32)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-01: the W4A16 cache fingerprint (chunk sums + 64 sampled words) accepts a pack made for other weights
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_vq_01__swapped_unsampled_weights_do_not_reuse_the_old_pack(tmp_path, monkeypatch):
    """The reviewer's case: swap flattened entries 1 and 2 of layer 1's q projection (same chunk sum, neither entry
    sampled). The warm start must not load the pack of the unmodified weights: the packed bytes must equal a fresh
    pack of the live weights, byte for byte."""
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    g_old = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert g_old.u1_a16_stats is not None and g_old.u1_a16_stats["cache_file"]

    m2 = copy.deepcopy(model)
    w = m2.model.language_model.layers[1].self_attn.q_proj.weight
    with torch.no_grad():
        f = w.view(-1)
        a, b = float(f[1]), float(f[2])
        assert a != b
        f[1], f[2] = b, a
    live = w.detach().clone()
    q_fresh, s_fresh = u1a.pack_u1_had16_a16(live, _r())
    q_stale, _ = u1a.pack_u1_had16_a16(model.model.language_model.layers[1].self_attn.q_proj.weight.detach(), _r())
    assert not torch.equal(q_fresh, q_stale), "the fixture must change the packed bytes"

    g_new = vg.VarLoopGemma4Graph(m2, md, num_passes=2, merge=True)
    assert g_new.u1_a16_stats["weight_fingerprint"] != g_old.u1_a16_stats["weight_fingerprint"]
    pk = g_new.layers[1].self_attn.q_proj
    assert torch.equal(pk.qweight.cpu(), q_fresh), "a warm start served the pack of other weights"
    assert torch.equal(pk.scales.cpu(), s_fresh)


def test_r1_vq_01__warm_load_of_the_same_weights_is_byte_identical_to_a_fresh_pack(tmp_path, monkeypatch):
    """The other half of the reviewer's check: a legitimate warm load still hits the cache and holds the same bytes as
    a fresh pack."""
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    g1 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    g2 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert g2.u1_a16_stats["cache_file"] == g1.u1_a16_stats["cache_file"]
    w1 = model.model.language_model.layers[1].self_attn.q_proj.weight.detach()
    q_fresh, s_fresh = u1a.pack_u1_had16_a16(w1, _r())
    assert torch.equal(g2.layers[1].self_attn.q_proj.qweight.cpu(), q_fresh)
    assert torch.equal(g2.layers[1].self_attn.q_proj.scales.cpu(), s_fresh)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-02: VARLOOP_U1_A16_EMBED=1: the packed embedding has no .weight, bf16 output on fp32, tied head not freed
# ---------------------------------------------------------------------------------------------------------------------
def _embed_graph(tmp_path, monkeypatch, model=None):
    md, base = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    m = copy.deepcopy(base) if model is None else model(base)
    g = vg.VarLoopGemma4Graph(m, md, num_passes=2, merge=True)
    assert g.u1_a16_stats is not None and g.u1_a16_stats["pack_emb"]
    return md, m, g


def test_r1_vq_02__packed_embedding_keeps_the_graph_dtype_accessors_working(tmp_path, monkeypatch):
    """Both dtype accessors the reviewers name (the graph's fast-attention dtype check and GraphBackend._dtype, which
    KV setup reads) must work on the packed embedding and report the model's activation dtype (fp32 here)."""
    from basal.engine import GraphBackend
    _, _, g = _embed_graph(tmp_path, monkeypatch)
    assert g._dtype_fast_fa2() is False  # an fp32 model: not the bf16 / fp16 fast path
    be = object.__new__(GraphBackend)
    be.gemma, be.varloop_graph, be.llama = None, g, None
    assert be._dtype == torch.float32


def test_r1_vq_02__packed_embedding_scores_an_fp32_prompt(tmp_path, monkeypatch):
    """The fp32 (CPU) forward with a packed embedding: the embedding must come out in the model's dtype and the graph
    must score the prompt (the reviewers saw a bf16 != float matmul error at layer 0)."""
    _, _, g = _embed_graph(tmp_path, monkeypatch)
    ids = torch.tensor([[5, 12, 23, 7, 9]])
    assert g.lm.embed_tokens(ids).dtype == torch.float32
    out = g.forward(ids, ro=torch.tensor([[4]]))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_r1_vq_02__packed_embedding_end_to_end_through_the_graph_backend(tmp_path, monkeypatch):
    """Start the graph engine with packed embeddings and score a prompt through GraphBackend.run_shared."""
    from basal.engine import GraphBackend
    _, model, g = _embed_graph(tmp_path, monkeypatch)
    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=False)
    be.model, be.varloop_graph, be.llama, be.gemma = model, g, None, None
    be.llama_flat, be.pb, be.stream, be.softcap = False, None, None, g.softcap
    be.head = model.get_output_embeddings().weight.detach()
    be._v6v7_op = g.uses_v6v7_operating_point
    be.prefix, be.state_cache = False, None
    be.PLAIN_LENS, be.BATCHES, be.TOKEN_BUDGET, be.SHARE_SPLIT_ROOTS = (32, 64), (1, 2, 4), 1024, False
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()
    probs = be.run_shared([([[5, 12, 23, 7, 9, 14, 3, 21]], [[4, 14, 24]])])[0][0]
    p = torch.tensor(probs)
    assert torch.isfinite(p).all() and abs(float(p.sum()) - 1.0) < 1e-4


def test_r1_vq_02__a_tied_output_head_does_not_keep_the_dense_embedding_alive(tmp_path, monkeypatch):
    """A tied checkpoint: packing the embedding must not leave the dense [vocab, D] table alive through the output
    head (the reviewers: `del old_emb` freed nothing), and the head's code rows must be the packed rows the input reads
    (or the combination must be refused with a clear error)."""
    import gc
    import weakref
    dense = []

    def tie(base):
        m = copy.deepcopy(base)
        m.lm_head.weight = m.model.language_model.embed_tokens.weight
        dense.append(weakref.ref(m.lm_head.weight))
        return m
    try:
        _, m, g = _embed_graph(tmp_path, monkeypatch, model=tie)
    except (ValueError, SystemExit) as e:
        assert "embed" in str(e).lower() or "tied" in str(e).lower()
        return
    gc.collect()
    assert dense[0]() is None, "the tied head still holds the dense embedding table"
    emb = g.lm.embed_tokens
    ids = torch.tensor([4, 14, 24, 100])
    rows = m.get_output_embeddings().weight.index_select(0, ids)
    packed = u1a.dequant_u1_had16_a16_rows(emb.qweight.index_select(0, ids), emb.scales.index_select(0, ids),
                                           emb.r_mat, out_dtype=torch.float32)
    torch.testing.assert_close(rows.float(), packed)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-03: --mode nvfp4 on a looped model (Blackwell) quantises nothing yet reports nvfp4
# ---------------------------------------------------------------------------------------------------------------------
def _blackwell(monkeypatch):
    """The capability checks stubbed as the reviewer did: a CUDA GPU of compute capability 10.0."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "stub sm_100")


def test_r1_vq_03__nvfp4_on_a_looped_gemma_is_refused_before_weights_load(tmp_path, monkeypatch):
    md, _ = _gemma(tmp_path)
    (md / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": {
        "model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 8}}))
    _blackwell(monkeypatch)
    with pytest.raises((ValueError, SystemExit), match="(?i)nvfp4|loop"):
        engine.graph_options(str(md), quant="nvfp4")


def test_r1_vq_03__nvfp4_on_a_looped_llama_is_refused_before_weights_load(tmp_path, monkeypatch):
    md, _, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4)
    _blackwell(monkeypatch)
    with pytest.raises((ValueError, SystemExit), match="(?i)nvfp4|loop"):
        engine.graph_options(str(md), quant="nvfp4")


# ---------------------------------------------------------------------------------------------------------------------
# VQ-04: merge=False leaves gate/up unquantised (W4A16, row FP8, block)
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_vq_04__w4a16_unmerged_packs_gate_and_up(tmp_path, monkeypatch):
    """The reviewer's case: on the same W4A16 target layer merge=True packs 5 modules (q, k, o, down and the fused
    gate/up); merge=False packed 4 and left both MLP projections dense."""
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=False)
    mlp = g.layers[1].mlp
    for name in ("gate_proj", "up_proj"):
        mod = getattr(mlp, name)
        assert type(mod) is not torch.nn.Linear, f"merge=False left {name} dense on a W4A16 layer"
    assert g.u1_a16_stats["n_u1_modules"] >= 5


def test_r1_vq_04__row_fp8_unmerged_quantises_gate_and_up(tmp_path, monkeypatch):
    md, model = _gemma(tmp_path)
    for k in ("VARLOOP_U1_A16_LAYERS", "VARLOOP_U1_A16_EMBED"):
        monkeypatch.delenv(k, raising=False)
    merged = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, fp8="row")
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=False, fp8="row")
    mlp = g.layers[3].mlp  # a Core layer inside the quantised range
    for name in ("gate_proj", "up_proj"):
        assert type(getattr(mlp, name)) is not torch.nn.Linear, f"merge=False left {name} in bf16 under row FP8"
    assert g.fp8 >= merged.fp8


# ---------------------------------------------------------------------------------------------------------------------
# VQ-05: VarLoopLlamaGraph row FP8 quantises Coda layers; --fp8-bf16-layers 0 crashes
# ---------------------------------------------------------------------------------------------------------------------
def _kinds(g, i):
    P, _ = g.args[i]
    return {k: (v[0] if isinstance(v, tuple) and v and isinstance(v[0], str) else "bf16")
            for k, v in P.items() if k not in ("ln1", "ln2")}


@pytest.mark.parametrize("bf16_layers", [0, 1, 2])
def test_r1_vq_05__row_fp8_coda_layers_stay_as_in_3_0_3(tmp_path, bf16_layers):
    """Decided, not a bug: row FP8 quantises the Coda layers before the last --fp8-bf16-layers (the last layer always
    stays bf16), as VarLoopGemma4Graph does, for bit parity with 3.0.3; the docstring now says so. Pinned on 8 layers
    (2 prelude + 2 + 2 core + 2 coda): Coda layers before min(n - N, n - 1) are row FP8, the rest bf16."""
    md, model, cfg, _ = tv._save_varloop_llama(tmp_path, n_layers=8)
    g = vg.VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True, fp8="row",
                             fp8_bf16_layers=bf16_layers)
    coda_start, n = cfg.n_prelude + cfg.n_core, cfg.n_total
    row_end = min(n - bf16_layers, n - 1)
    for i in range(coda_start, n):
        want = {"rfp8"} if i < row_end else {"bf16"}
        assert set(_kinds(g, i).values()) == want, (i, _kinds(g, i))
    assert g.fp8 > 0  # the body is still quantised


def test_r1_vq_05__fp8_bf16_layers_zero_reads_without_crashing(tmp_path):
    """The reviewer's crash: --mode fp8 --fp8-bf16-layers 0 on VarLoopLlamaGraph ("rfp8" tuple read as a static FP8
    input scale, AttributeError 'str' object has no attribute 'float')."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4)
    g = vg.VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True, fp8="row", fp8_bf16_layers=0)
    out = g.forward(torch.tensor([[5, 12, 23, 7, 9]]), ro=torch.tensor([[4]]), compiled=False)
    assert out.shape[-1] == 64 and torch.isfinite(out).all()


# ---------------------------------------------------------------------------------------------------------------------
# VQ-06: W4A16 GEMM / skinny kernels compute offsets in int32 (overflow at large M x N)
# ---------------------------------------------------------------------------------------------------------------------
@needs_cuda_triton
def test_r1_vq_06__w4a16_gemm_rows_past_int32_offsets_are_right():
    """N = 262,144 (Gemma 4's vocabulary) and M = 8,256 rows: offs_m * stride_om passes 2**31 at M = 8,192. The rows
    beyond it must equal the fallback's maths."""
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 2**30:
        pytest.skip("needs about 12 GiB of free GPU memory")
    torch.manual_seed(0)
    N, K, M = 262_144, 32, 8_256
    w = torch.randn(N, K) * 0.05
    q, s = u1a.pack_u1_had16_a16(w, _r())
    x = torch.randn(M, K, dtype=torch.bfloat16)
    out = u1a.u1_had16_w4a16_linear(x.cuda(), q.cuda(), s.cuda(), _r().cuda())
    tail = slice(M - 64, M)
    ref = u1a.u1_had16_w4a16_linear(x[tail], q, s, _r())  # CPU fallback
    torch.testing.assert_close(out[tail].float().cpu(), ref.float(), rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-07: W4A16 skinny (m <= 8) and GEMM (m > 8) round differently: logits depend on row count
# ---------------------------------------------------------------------------------------------------------------------
@needs_cuda_triton
def test_r1_vq_07__w4a16_logits_do_not_depend_on_the_row_count():
    torch.manual_seed(0)
    N, K = 1024, 256
    w = torch.randn(N, K) * 0.05
    q, s = u1a.pack_u1_had16_a16(w, _r())
    q, s, r = q.cuda(), s.cuda(), _r().cuda()
    x = torch.randn(16, K, dtype=torch.bfloat16, device="cuda")
    alone = torch.cat([u1a.u1_had16_w4a16_linear(x[i:i + 1], q, s, r) for i in range(16)])
    batched = u1a.u1_had16_w4a16_linear(x, q, s, r)
    # the same weight rounding in both kernels: at most the fp32 summation order may differ, i.e. a rare one-ulp change
    # of the bf16 output (with the two roundings ~40% of the outputs differed, by up to thousands of ulps)
    a, b = alone.float(), batched.float()
    ulp = torch.maximum(a.abs(), b.abs()).clamp(min=1e-30) * 2.0 ** -7
    assert bool(((a - b).abs() <= ulp).all()), f"max diff {(a - b).abs().max()}"
    assert float((a != b).float().mean()) < 1e-3


# ---------------------------------------------------------------------------------------------------------------------
# VQ-08: --deterministic crashes MoE index_add_ (CUDA / MPS); int32 scatter_add_; bf16 sum of experts
# ---------------------------------------------------------------------------------------------------------------------
def _moe_inputs(M=6, D=32, E=4, K=2, I=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, D, generator=g)
    idx = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(M)])
    w = torch.rand(M, K, generator=g)
    gu = torch.randn(E, 2 * I, D, generator=g) * 0.1
    dn = torch.randn(E, D, I, generator=g) * 0.1
    return x, idx, w, gu, dn


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU (MPS)")
def test_r1_vq_08__moe_forward_runs_under_deterministic_algorithms_on_mps():
    """--deterministic turns on torch's deterministic algorithms; the MoE expert sum used index_add_, which MPS (and
    CUDA) refuse there. It must run and give the CPU answer."""
    x, idx, w, gu, dn = _moe_inputs()
    ref = vk.grouped_moe_forward(x, idx, w, gu, dn)
    torch.use_deterministic_algorithms(True)  # restored by tests/conftest.py
    out = vk.grouped_moe_forward(*(t.to("mps") for t in (x, idx, w, gu, dn)))
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-5)


def test_r1_vq_08__expert_sum_in_bf16_matches_transformers_gemma4_experts():
    """Decided, not a bug: the MoE adds its experts' rows in the activation dtype (bf16), as transformers'
    Gemma4TextExperts does, not in float32. Pinned bit for bit against it on CPU (a float32 sum gives other bits)."""
    from transformers import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
    cfg = Gemma4TextConfig(num_experts=4, hidden_size=32, moe_intermediate_size=16,
                           hidden_activation="gelu_pytorch_tanh")
    cfg._experts_implementation = "eager"
    x, idx, w, gu, dn = _moe_inputs(M=16, D=32, E=4, K=2, I=16)
    ex = Gemma4TextExperts(cfg)
    with torch.no_grad():
        ex.gate_up_proj.copy_(gu)
        ex.down_proj.copy_(dn)
        want = ex.to(torch.bfloat16)(x.bfloat16(), idx, w.bfloat16())
    got = vk.grouped_moe_forward(x.bfloat16(), idx, w.bfloat16(), gu.bfloat16(), dn.bfloat16())
    assert got.dtype == torch.bfloat16 and torch.equal(got, want), (got.float() - want.float()).abs().max()
    assert not torch.equal(got, vk.grouped_moe_forward(x, idx, w, gu, dn).bfloat16())  # the pin can tell the two apart


_HOPPER = CUDA and hasattr(torch, "_grouped_mm") and torch.cuda.get_device_capability() >= (9, 0)


def _cuda_moe_args():
    x, idx, w, gu, dn = _moe_inputs(M=64, D=64, E=8, K=2, I=64)
    ref = vk.grouped_moe_forward(x, idx, w, gu, dn).cuda()
    args = [t.cuda() for t in (x, idx, w, gu, dn)]
    args[0], args[3], args[4] = args[0].bfloat16(), args[3].bfloat16(), args[4].bfloat16()
    return ref, args


@pytest.mark.skipif(not _HOPPER, reason="needs a Hopper or newer GPU")
def test_r1_vq_08__grouped_moe_runs_under_deterministic_algorithms_on_cuda():
    ref, args = _cuda_moe_args()
    torch.use_deterministic_algorithms(True)
    out = vk.grouped_moe_forward(*args)
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(vk.grouped_moe_forward(*args), out, rtol=0, atol=0)


def test_r1_vq_08__expert_indices_that_reach_the_moe_are_int64(tmp_path, monkeypatch):
    """Decided, not a bug: an int32 expert index would reach scatter_add_ on the grouped CUDA path, but none can. The
    looped Gemma 4 graph passes its layer's router output (torch.topk: int64, values below the expert count) straight
    to the MoE, and the int32 counts and offsets stay far below 2**31 for any routed rows a GPU holds. Pinned end to
    end: in a CPU forward of the looped fixture, every index the MoE receives is int64 and names a real expert."""
    md, model = _gemma(tmp_path)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    seen, real = [], vk.grouped_moe_forward

    def spy(x, top_k_index, top_k_weights, gu, dn):
        seen.append((top_k_index.dtype, int(top_k_index.min()), int(top_k_index.max()), int(gu.shape[0])))
        return real(x, top_k_index, top_k_weights, gu, dn)
    monkeypatch.setattr(vk, "grouped_moe_forward", spy)
    out = g.forward(torch.tensor([[5, 12, 23, 7, 9]]), ro=torch.tensor([[4]]))
    assert torch.isfinite(out).all() and seen, "the forward never reached the MoE"
    for dtype, lo, hi, n_experts in seen:
        assert dtype == torch.int64 and 0 <= lo and hi < n_experts, (dtype, lo, hi, n_experts)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-09: rowfp8_mm hard-codes use_fast_accum=True, ignoring --fp8-accum full
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fast", [False, True])
def test_r1_vq_09__rowfp8_gemm_follows_the_fp8_accumulation_setting(monkeypatch, fast):
    """--fp8-accum full (and --deterministic) turn FP8 fast accumulation off for the process (set_fp8_fast_accum); the
    row-FP8 GEMM of the looped models must pass that setting to cuBLAS, as every other FP8 GEMM does."""
    seen = {}

    def fake_scaled_mm(a, b, *args, **kw):
        seen["use_fast_accum"] = kw.get("use_fast_accum", args[5] if len(args) > 5 else None)
        return torch.zeros(a.shape[0], b.shape[1], dtype=kw.get("out_dtype", torch.bfloat16))
    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)
    engine.set_fp8_fast_accum(fast)  # restored by tests/conftest.py
    x = torch.randn(16, 32)
    q, s = vk.quant_rowfp8(x)
    lin = vk.RowFP8Linear.of(torch.nn.Linear(32, 16, bias=False))
    vk.rowfp8_mm(_fake_cuda(q), _fake_cuda(s), _fake_cuda(lin.weight), _fake_cuda(lin.weight_scale), None,
                 torch.bfloat16, 16, (16, 16))
    assert seen.get("use_fast_accum") is fast


# ---------------------------------------------------------------------------------------------------------------------
# VQ-10: VarLoop kernels import Triton unconditionally on CUDA
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(HAS_TRITON, reason="checks a CUDA host without Triton (Triton is installed here)")
def test_r1_vq_10__wrappers_fall_back_to_torch_on_a_cuda_host_without_triton(monkeypatch):
    """Triton is not a declared dependency and every wrapper has an exact torch fallback: on a CUDA host without
    Triton the wrappers (and prepare(), which the graph calls at start) must use it, not raise ImportError."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    vk.prepare()
    x = torch.randn(4, 32)
    got = vk.varloop_rms_unit(_fake_cuda(x), 1e-6)
    torch.testing.assert_close(got.as_subclass(torch.Tensor), vk._rms_unit_ref(x, 1e-6))
    g = torch.randn(4, 64)
    got = vk.gemma_gelu_mul(_fake_cuda(g))
    torch.testing.assert_close(got.as_subclass(torch.Tensor), vk.gemma_gelu_mul(g))


# ---------------------------------------------------------------------------------------------------------------------
# VQ-11: row kernels trust operand shapes (a broadcast anchor reads out of bounds on CUDA)
# ---------------------------------------------------------------------------------------------------------------------
def _spy_kernel(monkeypatch, name):
    """The wrapper's CUDA branch on a CPU host: the ops count as built and the kernel is a spy recording a launch."""
    launched = []
    monkeypatch.setattr(vk, "prepare", lambda: True)
    monkeypatch.setattr(torch.ops.basal, name, lambda *a, **k: launched.append(a), raising=False)
    return launched


def test_r1_vq_11__row_wrapper_does_not_launch_with_a_broadcast_anchor(monkeypatch):
    """A broadcastable anchor [1, D] against h [M, D] works on CPU (the reference broadcasts) and reads past the anchor
    in the CUDA kernel. The wrapper's CUDA branch must refuse the shapes before it launches the kernel."""
    launched = _spy_kernel(monkeypatch, "varloop_delta_rms_unit")
    h, anchor = _fake_cuda(torch.randn(4, 32)), _fake_cuda(torch.randn(1, 32))
    with pytest.raises((ValueError, AssertionError)):
        vk.varloop_delta_rms_unit(h, anchor, 1e-6)
    assert not launched


def test_r1_vq_11__qkv_prep_does_not_launch_with_mismatched_loop_states(monkeypatch):
    launched = _spy_kernel(monkeypatch, "varloop_prep_qkv")
    x, v2, v3 = (_fake_cuda(torch.randn(*s)) for s in ((4, 32), (1, 32), (4, 32)))
    with pytest.raises((ValueError, AssertionError)):
        vk.varloop_prep_qkv(x, v2, v3, _fake_cuda(torch.randn(4, 3, 2)), 1e-6)
    assert not launched


def test_r1_vq_11__row_wrapper_still_launches_with_matching_shapes(monkeypatch):
    """The check must not refuse legitimate full-row operands."""
    launched = _spy_kernel(monkeypatch, "varloop_delta_rms_unit")
    vk.varloop_delta_rms_unit(_fake_cuda(torch.randn(4, 32)), _fake_cuda(torch.randn(4, 32)), 1e-6)
    assert len(launched) == 1


@needs_cuda_triton
def test_r1_vq_11__cuda_row_kernel_refuses_a_broadcast_anchor():
    h, anchor = torch.randn(4, 64, device="cuda"), torch.randn(1, 64, device="cuda")
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        vk.varloop_delta_rms_unit(h, anchor, 1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-12: head offsets in int32 in attn512 / varloop_kernels (very long contexts)
# ---------------------------------------------------------------------------------------------------------------------
@needs_cuda_triton
def test_r1_vq_12__two_way_512_attention_past_int32_head_offsets():
    """L = 135,500, D = 512, 32 query heads: h * sq_h passes 2**31 for the last heads. Their rows must equal SDPA."""
    free, _ = torch.cuda.mem_get_info()
    if free < 24 * 2**30:
        pytest.skip("needs about 24 GiB of free GPU memory")
    torch.manual_seed(0)
    L, D, H = 135_500, 512, 32
    q = torch.randn(1, H, L, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, 1, L, D, device="cuda", dtype=torch.bfloat16) * 0.1
    out = vk.attn512_twoway(q, k, k, D ** -0.5)
    rows = torch.arange(L - 4, L, device="cuda")
    qh = q[:, H - 1:, rows].float()
    i = rows[:, None]
    j = torch.arange(L, device="cuda")[None, :]
    ref = torch.nn.functional.scaled_dot_product_attention(qh, k.float(), k.float(), attn_mask=(j <= i)[None, None],
                                                           scale=D ** -0.5)
    torch.testing.assert_close(out[:, H - 1:, rows].float(), ref, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-13: _quant_rowfp8_k unchunked on wide rows (spills; compile failure above 65k)
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_vq_13__row_fp8_wider_than_the_kernel_takes_is_refused_at_load():
    """The one-tile row FP8 quantiser holds a whole row (BLOCK_D = next power of two of the width): it spills on wide
    rows and cannot compile past 65,536. What a CPU can see: a row FP8 linear of 131,072 inputs (the reviewer's "above
    65k") is refused clearly at load, naming the width, instead of being accepted for a kernel that cannot take it.
    (A chunked kernel would be the other fix; its numerics are checked by the GPU test below.)"""
    w = torch.randn(4, 131_072).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError) as e:
        vk.RowFP8Linear(w, torch.ones(4))
    assert "131072" in str(e.value).replace(",", "")


def test_r1_vq_13__row_fp8_at_the_widest_shipped_row_still_loads():
    """Control: the widest row FP8 input of the basal models (15,360) still loads as row FP8."""
    lin = vk.RowFP8Linear(torch.randn(4, 15_360).to(torch.float8_e4m3fn), torch.ones(4))
    assert lin.in_features == 15_360


@needs_cuda_triton
def test_r1_vq_13__row_fp8_quantisation_of_a_very_wide_row():
    """On a GPU: a 131,072-wide row through quant_rowfp8 equals the torch reference (the kernel, or the reference the
    wrapper falls back to past the kernel's width). E4M3 has 3 mantissa bits, so a 1-ULP rounding boundary flip on a
    float32 scale tie is up to 1/8 = 12.5% relative."""
    torch.manual_seed(0)
    x = torch.randn(16, 131_072, dtype=torch.bfloat16)
    q, s = vk.quant_rowfp8(x.cuda())
    q_ref, s_ref = vk.quant_rowfp8(x)
    torch.testing.assert_close(s[:16].cpu(), s_ref[:16], rtol=1e-3, atol=0)
    torch.testing.assert_close(q[:16].float().cpu(), q_ref[:16].float(), rtol=0.13, atol=0.02)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-14: VARLOOP_U1_A16_LAYERS negative / out of range accepted; the cache load checks .q but not .s
# ---------------------------------------------------------------------------------------------------------------------
def test_r1_vq_14__negative_layer_index_does_not_pack_the_last_coda_layer(tmp_path, monkeypatch):
    """VARLOOP_U1_A16_LAYERS=-1 slipped past the "0 = off" check and Python's negative index packed the last (Coda)
    layer. It must be refused, or read as off."""
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "-1")
    try:
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    except ValueError as e:
        assert "VARLOOP_U1_A16_LAYERS" in str(e)
        return
    assert type(g.layers[-1].self_attn.q_proj) is torch.nn.Linear, "-1 packed the last layer"
    assert g.u1_a16_stats is None


def test_r1_vq_14__out_of_range_layer_index_is_refused(tmp_path, monkeypatch):
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "99")
    with pytest.raises(ValueError, match="VARLOOP_U1_A16_LAYERS"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)


def test_r1_vq_14__cache_with_a_missing_scale_tensor_is_repacked(tmp_path, monkeypatch):
    """A cache file whose metadata matches but that lacks one projection's scales (`.s`): the start must not crash with
    KeyError; it repacks that projection from the live weights."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    g1 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    path = Path(g1.u1_a16_stats["cache_file"])
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    del tensors["L1.q_proj.s"]
    save_file(tensors, str(path), metadata=meta)
    g2 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    w1 = model.model.language_model.layers[1].self_attn.q_proj.weight.detach()
    q_fresh, s_fresh = u1a.pack_u1_had16_a16(w1, _r())
    assert torch.equal(g2.layers[1].self_attn.q_proj.qweight.cpu(), q_fresh)
    assert torch.equal(g2.layers[1].self_attn.q_proj.scales.cpu(), s_fresh)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-15: block FP8 uses 4 stages everywhere; int8 derives stages from shared memory
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (CUDA and HAS_TRITON and torch.cuda.get_device_capability() >= (8, 9)),
                    reason="needs a CUDA GPU of compute capability 8.9 or newer with Triton")
def test_r1_vq_15__block_fp8_gemm_builds_and_runs_on_this_gpu():
    """Block FP8 launches its Triton GEMM with 4 pipeline stages on every GPU; int8, with the same tiles and 1-byte
    values, derives 2 stages on 99 KB GPUs (sm_86 / sm_89) from their shared memory. Run on such a GPU (an Ada card or
    an sm_120 workstation card), the FP8 GEMM must build and match its reference maths."""
    from basal import blockquant, fp8block
    torch.manual_seed(0)
    M, K, N = 256, 512, 384
    w = torch.randn(N, K, device="cuda") * 0.05
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    wq, ws = fp8block.quantize(w)
    xq, xs = fp8block.act_quant(x)
    out = fp8block.gemm(xq, xs, wq, ws, torch.bfloat16)
    ref = blockquant.reference(xq, xs, wq, ws, torch.float32)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------------------------------------------------
# VQ-16: the W4A16 fallback dequantises the whole weight per forward; the cache has no eviction and writes 0o644
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="VQ-16: for 3.1: the CPU / MPS / no-Triton fallback still dequantises the "
                   "whole weight per forward (performance)")
def test_r1_vq_16__cpu_fallback_does_not_dequantise_the_whole_weight_on_every_forward(monkeypatch):
    """On CPU / MPS / CUDA without Triton every forward of a packed linear dequantised all of its weight. After the
    first forward, a second one must not dequantise the whole [N, K] weight again (cached), or must do it in row
    chunks (bounded memory), as the reviewer proposed."""
    torch.manual_seed(0)
    N, K = 4096, 64
    q, s = u1a.pack_u1_had16_a16(torch.randn(N, K) * 0.05, _r())
    lin = u1a.PackedU1A16Linear(q, s, _r())
    rows = []
    real = u1a.dequant_u1_had16_a16_rows

    def counting(q_u8, *a, **k):
        rows.append(int(q_u8.reshape(-1, q_u8.shape[-1]).shape[0]))
        return real(q_u8, *a, **k)
    monkeypatch.setattr(u1a, "dequant_u1_had16_a16_rows", counting)
    x = torch.randn(2, K)
    y1 = lin(x)
    rows.clear()
    y2 = lin(x)
    torch.testing.assert_close(y1, y2)
    assert sum(rows) == 0 or max(rows) < N, f"the second forward dequantised {rows} rows of {N}"


def test_r1_vq_16__w4a16_cache_file_mode_follows_the_umask(tmp_path, monkeypatch):
    """The cache was chmod-ed to 0o644 whatever the umask: under umask 077 the packed weights must not be readable by
    other users."""
    md, model = _gemma(tmp_path)
    _u1_cache(monkeypatch, tmp_path, md)
    old = os.umask(0o077)
    try:
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    finally:
        os.umask(old)
    mode = Path(g.u1_a16_stats["cache_file"]).stat().st_mode & 0o777
    assert mode & 0o077 == 0, f"cache file mode {oct(mode)} under umask 077"


@pytest.mark.xfail(strict=True, reason="VQ-16: for 3.1: the W4A16 cache has no eviction; INSTALL.md says how to "
                   "clear it now")
def test_r1_vq_16__w4a16_cache_does_not_grow_without_bound(tmp_path, monkeypatch):
    """Every new set of weights (an adapter, a derived model) wrote another pack and none was ever removed. Packing
    several different weight sets must not keep every older pack of the same layer spec."""
    md, model = _gemma(tmp_path)
    root = _u1_cache(monkeypatch, tmp_path, md)
    n = 6
    for i in range(n):
        m = copy.deepcopy(model)
        with torch.no_grad():
            m.model.language_model.layers[1].self_attn.q_proj.weight.add_(0.01 * (i + 1))
        vg.VarLoopGemma4Graph(m, md, num_passes=2, merge=True)
    files = list(root.glob("*.safetensors"))
    assert len(files) < n, f"{len(files)} packs kept for {n} weight sets"
