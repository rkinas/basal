"""Regression tests for CUDA / Triton / TPU / Strix kernel and quantization defects."""
import ast
import inspect
import json
import sys
import threading
import types
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal import attn512, blockquant, fp8block, int8block, llama_attn, llama_graph, llama_kernels, nvfp4, tpu
from basal import u1_a16_triton as u1
from basal import varloop_kernels as vk

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _extract_fn_source(mod_or_fn, inner_name):
    src = inspect.getsource(mod_or_fn)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == inner_name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"function {inner_name!r} not found")


class _FakeKernel:
    def __init__(self, fn=None):
        self.fn, self.launches = fn, []

    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.launches.append((grid, args, kw))
        return launch


@pytest.fixture
def strix_mod(monkeypatch):
    import importlib

    import basal
    try:
        import triton  # noqa: F401
    except ImportError:
        t, tl = types.ModuleType("triton"), types.ModuleType("triton.language")
        t.jit = lambda fn=None, **kw: _FakeKernel(fn) if fn is not None else _FakeKernel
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


# ---- 1. RoPE second-half cos/sin loading in llama_kernels ----

def test_rope_kernels_load_second_half_cos_and_sin():
    qkv_src = _extract_fn_source(llama_kernels._build, "_qkv_rope_k")
    q_src = _extract_fn_source(llama_kernels._build, "_q_rope_k")
    assert qkv_src.count("COS_ptr + row * D + HALF + offs") == 2
    assert qkv_src.count("SIN_ptr + row * D + HALF + offs") == 2
    assert "x2 * c2 + x1 * s2" in qkv_src
    assert "COS_ptr + row * D + HALF + offs" in q_src
    assert "SIN_ptr + row * D + HALF + offs" in q_src
    assert "x2 * c2 + x1 * s2" in q_src


@CUDA
def test_rope_kernels_asymmetric_cos_sin_cuda():
    B, L, H, Hkv, D = 2, 8, 4, 2, 64
    torch.manual_seed(0)
    qkv = torch.randn(B, L, (H + 2 * Hkv) * D, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(B, L, D, device="cuda", dtype=torch.bfloat16)
    q, k, v = llama_kernels.qkv_rope(qkv, cos, sin, H, Hkv, D)
    qr, kr, vr = llama_kernels.qkv_rope(qkv.cpu().float(), cos.cpu().float(), sin.cpu().float(), H, Hkv, D)
    torch.testing.assert_close(q.cpu().float(), qr, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k.cpu().float(), kr, rtol=2e-2, atol=2e-2)
    assert torch.equal(v.cpu(), vr.to(torch.bfloat16))
    qo = llama_kernels.q_rope(qkv[..., : H * D].contiguous(), cos, sin, H, D)
    torch.testing.assert_close(qo.cpu().float(), qr, rtol=2e-2, atol=2e-2)


# ---- 2. Operand validation and empty-grid guards in llama_kernels ----

def test_llama_kernels_rope_operand_validation():
    B, L, H, Hkv, D = 1, 4, 4, 2, 16
    cos = torch.ones(1, L, D)
    sin = torch.zeros(1, L, D)
    with pytest.raises(ValueError):
        llama_kernels.qkv_rope(torch.randn(B, L, (H + 2 * Hkv) * D - 4), cos, sin, H, Hkv, D)
    with pytest.raises(ValueError):
        llama_kernels.kv_rope(torch.randn(B, L, 2 * Hkv * D - 4), cos, sin, Hkv, D)
    with pytest.raises(ValueError):
        llama_kernels.q_rope(torch.randn(B, L, H * D - 4), cos, sin, H, D)
    with pytest.raises(ValueError):
        llama_kernels.q_rope(torch.randn(B, L, 0), torch.ones(1, L, 0), torch.zeros(1, L, 0), H, 0)
    with pytest.raises(ValueError):
        llama_kernels.q_rope(torch.randn(L, H * D), cos, sin, H, D)
    with pytest.raises(ValueError):
        llama_kernels.q_rope(torch.randn(B, L, H * D), torch.ones(1, L, D // 2), sin, H, D)


def test_llama_kernels_rms_and_swiglu_validation():
    h = torch.randn(2, 4, 16)
    w = torch.ones(16)
    with pytest.raises(ValueError):
        llama_kernels.add_rmsnorm(h, None, torch.ones(8), 1e-5)
    with pytest.raises(ValueError):
        llama_kernels.add_rmsnorm(h, torch.randn(2, 3, 16), w, 1e-5)
    with pytest.raises(ValueError):
        llama_kernels.add_rmsnorm_fp8(h, None, w, 1e-5, torch.ones(2))
    with pytest.raises(ValueError):
        llama_kernels.swiglu(torch.randn(2, 4, 15))
    with pytest.raises(ValueError):
        llama_kernels.swiglu_fp8(torch.randn(2, 4, 15), torch.tensor(1.0))
    with pytest.raises(ValueError):
        llama_kernels.swiglu_fp8(torch.randn(2, 4, 16), torch.ones(2))
    with pytest.raises(ValueError):
        llama_kernels.swiglu_fp8_block(torch.randn(2, 4, 15))


def test_llama_kernels_d_ge_2_and_empty_guards_in_source():
    for fn in (llama_kernels.qkv_rope, llama_kernels.kv_rope, llama_kernels.q_rope):
        src = inspect.getsource(fn)
        assert "D >= 2" in src
    for name in ("op_swiglu", "op_swiglu_fp8", "op_swiglu_fp8_blk"):
        src = _extract_fn_source(llama_kernels._build, name)
        assert "if M and I:" in src


# ---- 3. BlockFormat.gemm and reference shape / alignment validation ----

def test_blockquant_rejects_unaligned_k_and_bad_shapes():
    w, ws = int8block.quantize(torch.randn(128, 256))
    q, s = int8block.act_quant(torch.randn(16, 256))
    with pytest.raises(ValueError):
        int8block.gemm(q[:, :192], s, w[:, :192], ws, torch.float32)
    with pytest.raises(ValueError):
        blockquant.reference(q[:, :192], s, w[:, :192], ws, torch.float32)
    with pytest.raises(ValueError):
        int8block.gemm(q, s[:, :1], w, ws, torch.float32)
    with pytest.raises(ValueError):
        int8block.gemm(q, s, w[:64], ws, torch.float32)
    with pytest.raises(ValueError):
        int8block.gemm(q, s, w, ws[:, :1], torch.float32)
    assert "ALIGNED=aligned(K, N)" in inspect.getsource(blockquant.BlockFormat._build)


# ---- 4. BlockLinear registers bias as a buffer ----

@pytest.mark.parametrize("cls", [fp8block.BlockFP8Linear, int8block.Int8BlockLinear])
def test_block_linear_registers_bias_in_state_dict_and_to(cls):
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 256, bias=True)
    m = cls.of(lin)
    sd = m.state_dict()
    assert "bias" in sd and torch.equal(sd["bias"], lin.bias.detach())
    m2 = cls.of(torch.nn.Linear(128, 256, bias=True))
    assert not torch.equal(m2.bias, m.bias)
    m2.load_state_dict(sd)
    assert torch.equal(m2.bias, m.bias)
    m_bf16 = m.to(dtype=torch.bfloat16)
    assert m_bf16.bias.dtype == torch.bfloat16
    part = m.part(128, 128)
    assert "bias" in part.state_dict()
    assert part.bias.data_ptr() == m.bias[128:].data_ptr()
    # Unbiased layer: bias is None, omitted from state_dict, loads legacy state_dict cleanly
    m_nb = cls.of(torch.nn.Linear(128, 256, bias=False))
    assert m_nb.bias is None and "bias" not in m_nb.state_dict()
    m_nb.load_state_dict({"weight": m_nb.weight.clone(), "weight_scale": m_nb.weight_scale.clone()})


# ---- 5 & 6. VarLoop row-FP8 div_rn and NaN propagation ----

def test_varloop_gemma_gelu_mul_rowfp8_uses_div_rn():
    src = _extract_fn_source(vk._build, "_gemma_gelu_mul_rowfp8_k")
    assert "tl.math.div_rn(y, scale)" in src
    assert "inv_s" not in src


@pytest.mark.parametrize("kname", [
    "_quant_rowfp8_k",
    "_add_rms_rowfp8_k",
    "_swiglu_rowfp8_k",
    "_mix_rmsnorm_qkv_rowfp8_k",
    "_mix_rmsnorm_mlp_rowfp8_k",
    "_gemma_gelu_mul_rowfp8_k",
])
def test_varloop_rowfp8_kernels_propagate_nan(kname):
    src = _extract_fn_source(vk._build, kname)
    assert 'float("nan")' in src
    assert "tl.where(v != v, v," in src


# ---- 7. Grouped FP8 FAST accum, deterministic MoE scatter, _same_rows, u1 ValueError ----

def test_grouped_fp8_mm_respects_fast_accum():
    k_src = _extract_fn_source(vk._build, "_grouped_fp8_mm_k")
    assert "FAST: tl.constexpr" in k_src
    assert "max_num_imprecise_acc=None if FAST else BK" in k_src
    op_src = _extract_fn_source(vk._build, "op_grouped_fp8_mm")
    assert "FAST=" in op_src
    fwd_src = inspect.getsource(vk.grouped_moe_forward_fp8)
    assert "FP8_FAST_ACCUM" in fwd_src


def _attr_names(fn):
    tree = ast.parse(inspect.getsource(fn))
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def test_grouped_moe_uses_deterministic_scatter_not_index_add(monkeypatch):
    assert "index_add_" not in _attr_names(vk.grouped_moe_forward)
    assert "index_add_" not in _attr_names(vk.grouped_moe_forward_fp8)
    # Exercise grouped path logic on CPU by mocking _can_grouped_mm and torch._grouped_mm
    torch.manual_seed(0)
    M, D, inter, E, K = 5, 16, 16, 4, 2
    x = torch.randn(M, D)
    idx = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2]])
    w = torch.softmax(torch.randn(M, K), -1)
    gu = torch.randn(E, 2 * inter, D) * 0.1
    dn = torch.randn(E, D, inter) * 0.1
    ref = vk.grouped_moe_forward(x, idx, w, gu, dn)

    def fake_grouped_mm(a, b, offs):
        outs, prev = [], 0
        for e, end in enumerate(offs.tolist()):
            if end > prev:
                outs.append(a[prev:end] @ b[e])
            prev = end
        return torch.cat(outs, dim=0)

    monkeypatch.setattr(vk, "_can_grouped_mm", lambda *a: True)
    monkeypatch.setattr(torch, "_grouped_mm", fake_grouped_mm, raising=False)
    got = vk.grouped_moe_forward(x, idx, w, gu, dn)
    assert torch.allclose(got, ref, atol=1e-6)
    assert vk.grouped_moe_forward(x[:0], idx[:0], w[:0], gu, dn).shape == (0, D)


def test_varloop_same_rows_checks_last_dim():
    x = torch.zeros(2, 8)
    bad = torch.zeros(4, 4)  # same numel (16), different D (4 vs 8)
    with pytest.raises(ValueError):
        vk._same_rows(x, (bad,))


def test_u1_a16_raises_value_error_not_assertion():
    r = u1.get_had16_3_matrix("cpu")
    with pytest.raises(ValueError):
        u1.pack_u1_had16_a16(torch.randn(4, 48), r)
    qw, sc = u1.pack_u1_had16_a16(torch.randn(4, 64), r)
    with pytest.raises(ValueError):
        u1.u1_had16_w4a16_linear(torch.randn(2, 48), qw, sc, r)
    with pytest.raises(ValueError):
        u1.u1_had16_w4a16_linear(torch.randn(2, 96), qw, sc, r)


# ---- 8. llama_attn HP cap, head divisibility, FLAT bounds, CPU pr/nr ----

def test_llama_attn_config_caps_hp_to_block_m():
    for group in (16, 32, 64):
        cf = llama_attn.config("readout", 128, group, smem=99 * 1024)
        assert cf["BLOCK_M"] == 16
        assert cf["HP"] <= cf["BLOCK_M"]
        assert cf["BLOCK_M"] % cf["HP"] == 0


def test_llama_attn_validates_head_divisibility():
    q = torch.randn(1, 5, 4, 16)
    k = torch.randn(1, 2, 4, 16)
    with pytest.raises(ValueError):
        llama_attn.attention(q, k, k)
    with pytest.raises(ValueError):
        llama_attn.reference(q, k, k)


def test_llama_attn_cpu_flat_passes_pr_and_nr():
    torch.manual_seed(0)
    B, H, Hkv, Lk, D = 1, 4, 2, 8, 16
    q = torch.randn(B, H, Lk, D)
    k = torch.randn(B, Hkv, Lk, D)
    v = torch.randn(B, Hkv, Lk, D)
    # nr = 4 restricts keys to [0..3]; keys 4..7 hold huge values that must not be read when nr=4
    v[:, :, 4:] = 1e4
    se = torch.full((Lk,), Lk, dtype=torch.long)
    pr = torch.full((Lk,), 2, dtype=torch.long)
    got = llama_attn.attention(q, k, v, scale=0.25, pr=pr, se=se, nr=4)
    want = llama_attn.reference(q, k, v, scale=0.25, pr=pr, se=se, nr=4)
    assert torch.allclose(got, want)
    assert got.abs().max() < 100.0


def test_llama_attn_kernels_flat_bounds_clamped():
    src = inspect.getsource(llama_attn)
    assert "pr=pr" in src.split("if not q.is_cuda:", 1)[1].split("return reference", 1)[0]
    k_path = llama_attn.__file__.replace("llama_attn.py", "llama_attn_kernels.py")
    with open(k_path, encoding="utf-8") as f:
        k_src = f.read()
    assert k_src.count("tl.maximum(hi, lo)") >= 2
    assert k_src.count("tl.minimum(qi + 1, NR)") >= 2


# ---- 9. Empty m==0, non-bf16 rowwise _scaled_mm, nvfp4/blockquant part bounds, llama_graph ----

def test_lossless_merged_fp8_and_linear_q_fp8_m0_and_non_bf16(monkeypatch):
    from basal.engine import FP8Linear
    w = torch.randn(16, 32)
    ws = w.abs().amax() / 448.0
    lin = FP8Linear((w / ws).to(torch.float8_e4m3fn), ws, torch.tensor(0.05), bias=torch.randn(16))
    merged = llama_kernels.LosslessMergedFP8Linear.from_fp8_linears([lin])
    q0 = torch.empty((1, 0, 32), dtype=torch.float8_e4m3fn)
    out = merged.forward_quantized(q0, torch.float32)
    assert out.shape == (1, 0, 16) and out.dtype == torch.float32
    p = llama_graph._params(merged)
    out2 = llama_graph._linear_q_fp8(q0, p, torch.float16)
    assert out2.shape == (1, 0, 16) and out2.dtype == torch.float16
    p_single = llama_graph._params(lin)
    out3 = llama_graph._linear_q_fp8(q0, p_single, torch.bfloat16)
    assert out3.shape == (1, 0, 16) and out3.dtype == torch.bfloat16
    # Verify non-bf16 CUDA rowwise path computes in bfloat16 and casts back
    src_lk = inspect.getsource(llama_kernels.LosslessMergedFP8Linear.forward_quantized)
    src_lg = inspect.getsource(llama_graph._linear_mfp8_q)
    assert "torch.bfloat16" in src_lk and "m == 0" in src_lk
    assert "torch.bfloat16" in src_lg and "m == 0" in src_lg


def test_nvfp4_and_blockquant_validation():
    with pytest.raises(ValueError):
        nvfp4.act_quant(torch.randn(4, 48), torch.tensor(1.0))
    assert "x = x.contiguous()" in inspect.getsource(nvfp4.act_quant)
    lin = torch.nn.Linear(128, 256, bias=False)
    nf = nvfp4.NVFP4Linear.of(lin, torch.tensor(1.0))
    for o, n in [(-128, 128), (0, -128), (128, 256), (64, 128)]:
        with pytest.raises(ValueError):
            nf.part(o, n)
    bf = fp8block.BlockFP8Linear.of(lin)
    for o, n in [(-128, 128), (0, -128), (128, 256), (64, 128)]:
        with pytest.raises(ValueError):
            bf.part(o, n)


def test_llama_graph_quant_block_unmerged_last_kv_and_forward_length():
    cfg = LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, head_dim=32, max_position_embeddings=32)
    m = LlamaForCausalLM(cfg).eval()
    g = llama_graph.LlamaGraph(m, compile=False, merge=False, fp8="block", fp8_bf16_layers=0)
    last = g.layers[-1].self_attn
    assert isinstance(last.k_proj, fp8block.BlockFP8Linear)
    assert isinstance(last.v_proj, fp8block.BlockFP8Linear)
    with pytest.raises(ValueError):
        g.forward(torch.zeros((1, 33), dtype=torch.long), compiled=False)


# ---- 10. Online softmax -inf guard, attn512 validation, thread-safe prepare/build ----

def test_online_softmax_neg_inf_guards(strix_mod):
    a512_src = _extract_fn_source(attn512._build, "kernel")
    assert a512_src.count('tl.where(m_new == float("-inf"), 0.0, m_new)') == 2
    assert "tl.where(l_i > 0, l_i, 1.0)" in a512_src
    assert "if B and Hq and L:" in _extract_fn_source(attn512._build, "op")

    tw_src = _extract_fn_source(vk._build, "_attn512_twoway_k")
    assert 'tl.where(m_new == float("-inf"), 0.0, m_new)' in tw_src
    assert "tl.where(l_i > 0, l_i, 1.0)" in tw_src

    k_path = llama_attn.__file__.replace("llama_attn.py", "llama_attn_kernels.py")
    with open(k_path, encoding="utf-8") as f:
        lak_src = f.read()
    step_tree = ast.parse(lak_src)
    step_src = next(ast.get_source_segment(lak_src, n) for n in ast.walk(step_tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "_step")
    assert "m_use = m_new" not in step_src
    assert 'm_use = tl.where(m_new == float("-inf"), 0.0, m_new)' in step_src

    strix_src = inspect.getsource(strix_mod)
    assert "acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]" in strix_src


def test_attn512_input_validation():
    q = torch.randn(1, 2, 8, 512, dtype=torch.bfloat16)
    k_short = torch.randn(1, 2, 4, 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        attn512.attention(q, k_short, k_short)
    with pytest.raises(ValueError):
        attn512._check_cuda_inputs(torch.randn(1, 2, 8, 512, dtype=torch.float32), q, q)
    with pytest.raises(ValueError):
        attn512._check_cuda_inputs(torch.randn(1, 2, 8, 128, dtype=torch.bfloat16), q, q)


def test_prepare_and_build_are_thread_safe_and_cache_errors(monkeypatch):
    # llama_kernels.prepare
    monkeypatch.setattr(llama_kernels, "_OPS", [])
    monkeypatch.setattr(llama_kernels, "_BUILD_ERROR", [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []
    barrier = threading.Barrier(2)

    def fake_build_fail():
        calls.append(1)
        raise RuntimeError("boom-lk")

    monkeypatch.setattr(llama_kernels, "_build", fake_build_fail)
    with pytest.raises(RuntimeError, match="boom-lk"):
        llama_kernels.prepare()
    with pytest.raises(RuntimeError, match="failed to build"):
        llama_kernels.prepare()
    assert len(calls) == 1

    # Concurrent success runs _build only once
    monkeypatch.setattr(llama_kernels, "_OPS", [])
    monkeypatch.setattr(llama_kernels, "_BUILD_ERROR", [])
    calls.clear()

    def slow_build():
        calls.append(1)
        threading.Event().wait(0.05)
        return ("op",)

    monkeypatch.setattr(llama_kernels, "_build", slow_build)
    ts = [threading.Thread(target=lambda: (barrier.wait(), llama_kernels.prepare())) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert len(calls) == 1

    # llama_attn.prepare
    monkeypatch.setattr(llama_attn, "_KERNEL", [])
    monkeypatch.setattr(llama_attn, "_SPLITK", [])
    monkeypatch.setattr(llama_attn, "_BUILD_ERROR", [])
    la_calls = []
    monkeypatch.setattr(llama_attn, "_build", lambda: (la_calls.append(1), (_ for _ in ()).throw(RuntimeError("boom-la"))))
    with pytest.raises(RuntimeError, match="boom-la"):
        llama_attn.prepare()
    with pytest.raises(RuntimeError, match="failed to build"):
        llama_attn.prepare()
    assert len(la_calls) == 1

    # blockquant.BlockFormat.build
    fmt = blockquant.BlockFormat("test_op_r4", torch.int8, 127.0, True, 2)
    bq_calls = []
    monkeypatch.setattr(fmt, "_build", lambda: (bq_calls.append(1), (_ for _ in ()).throw(RuntimeError("boom-bq"))))
    with pytest.raises(RuntimeError, match="boom-bq"):
        fmt.build()
    with pytest.raises(RuntimeError, match="failed to build"):
        fmt.build()
    assert len(bq_calls) == 1


# ---- 11. TPU and Strix fixes ----

def test_tpu_config_rope_and_empty_safetensors(tmp_path, monkeypatch):
    base = dict(model_type="llama", num_hidden_layers=1, hidden_size=32, intermediate_size=64,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    # Accept rope_scaling with default rope_type
    d1 = tmp_path / "default_scaling"
    d1.mkdir()
    (d1 / "config.json").write_text(json.dumps({**base, "rope_scaling": {"rope_type": "default"}}))
    assert tpu.model_config(d1)["layers"] == 1
    # Refuse rope_parameters with non-default "type": "linear"
    d2 = tmp_path / "linear_param"
    d2.mkdir()
    (d2 / "config.json").write_text(json.dumps({**base, "rope_parameters": {"type": "linear", "factor": 2.0}}))
    with pytest.raises(ValueError, match="default RoPE"):
        tpu.model_config(d2)
    # Empty / too-short safetensors fails cleanly before np.memmap
    monkeypatch.setitem(sys.modules, "ml_dtypes", SimpleNamespace(bfloat16=torch.float16))
    empty = tmp_path / "empty.safetensors"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="truncated or not a safetensors file"):
        tpu.load_safetensors(empty)
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="truncated or not a safetensors file"):
        tpu.load_safetensors(short)


def test_tpu_forward_rope_cache_sized_to_max_pos():
    src = inspect.getsource(tpu.forward)
    assert 'max(L, c["max_pos"] or L)' in src


def test_tpu_run_shared_serializes_concurrent_calls():
    be = tpu.TPUBackend.__new__(tpu.TPUBackend)
    be._calls = threading.RLock()
    be.max_len = 128
    be.LENS, be.BATCHES = [16], [1]
    be.slots, be._lids = {1: 0, 2: 1}, object()
    be._units = lambda groups: [(([1, 2], [0, 1], [0, 0], [1], [-1]), [[1, 2]], 0, 0)]
    be._chunks = lambda lens: [[0]]
    be._letter_slots = lambda xs: {1: 0, 2: 1}
    now, peak, lock = [0], [0], threading.Lock()

    def fwd_rows(*a):
        import numpy as np
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        threading.Event().wait(0.05)
        with lock:
            now[0] -= 1
        return np.zeros((1, 2), dtype=np.float32)

    be._forward_rows = fwd_rows
    errors = []
    ts = [threading.Thread(target=lambda: be.run_shared([([[1, 2]], [[1, 2]])])) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert not errors and peak[0] == 1


def test_strix_offsets_fit_checks_tile_rounded_rows(strix_mod):
    # 986895 * 2176 < 2^31, but tile-rounded to BM=128 (986944) exceeds 2^31
    with pytest.raises(ValueError, match="32 bits"):
        strix_mod._offsets_fit("test", bm=128, output=(986895, 2176, 2176))
    # Exact multiple of 128 at 2^31 - 1 still fits
    strix_mod._offsets_fit("test", bm=128, output=(2 ** 20, 2048, 2048))


def test_strix_unsupported_checks_rope_type_and_type(strix_mod):
    B = strix_mod.StrixHaloFastBackend
    base = LlamaConfig(hidden_size=2048, intermediate_size=11008, num_attention_heads=16,
                       num_key_value_heads=2, head_dim=128, num_hidden_layers=1, vocab_size=64).to_dict()
    for extra in (
        {"rope_scaling": {"type": "su", "short_factor": [1.0], "long_factor": [1.0]}},
        {"rope_scaling": {"type": "longrope", "short_factor": [1.0], "long_factor": [1.0]}},
        {"rope_parameters": {"type": "su"}},
    ):
        why = B.unsupported(SimpleNamespace(**{**base, **extra}))
        assert any("RoPE type" in p for p in why), (extra, why)


def test_strix_run_and_run_shared_signature_done_and_one_call(strix_mod):
    B = strix_mod.StrixHaloFastBackend
    be = B.__new__(B)
    be._calls = threading.RLock()
    be.dev = torch.device("cpu")
    be.cos = torch.zeros(32, 4)
    be._units = lambda groups: [(([1, 2], [0, 1], [0, 0], [1], [-1]), [[1, 2]], g, 0) for g in range(len(groups))]
    be._chunks_tok = lambda units: [[k] for k in range(len(units))]
    now, peak, lock = [0], [0], threading.Lock()

    def fwd(*a):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        threading.Event().wait(0.05)
        with lock:
            now[0] -= 1
        return torch.zeros(1, 4)

    be.forward = fwd
    be._wait = lambda: None
    be._readout = lambda h, lids: [[0.5, 0.5] for _ in lids]

    seen = {}
    out = be.run_shared([([[1, 2]], [[1, 2]]), ([[1, 2]], [[1, 2]])], policy="p",
                        done=lambda k, r: seen.setdefault(k, r))
    assert seen == {0: out[0], 1: out[1]}
    assert be.run([[1, 2]], [[1, 2]], policy="p") == [[0.5, 0.5]]

    # Concurrent calls must serialize
    peak[0] = 0
    ts = [threading.Thread(target=lambda: be.run_shared([([[1, 2]], [[1, 2]])])) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert peak[0] == 1


def test_strix_partial_qkv_bias_merge(strix_mod, monkeypatch):
    cfg = LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=64,
                      attention_bias=False, mlp_bias=False)
    m = LlamaForCausalLM(cfg).eval()
    # Give ONLY k_proj a non-zero bias (partial QKV bias!)
    k_bias = torch.arange(64, dtype=torch.bfloat16) * 0.1
    m.model.layers[0].self_attn.k_proj.bias = torch.nn.Parameter(k_bias.clone(), requires_grad=False)
    monkeypatch.setattr(torch.version, "hip", "6.4.0")
    monkeypatch.setattr(strix_mod, "refuse_looped", lambda *a: None)
    monkeypatch.setattr(strix_mod, "one_way_refused", lambda *a: None)
    monkeypatch.setattr(strix_mod, "modelopt_refused", lambda *a: None)
    monkeypatch.setattr(strix_mod.AutoTokenizer, "from_pretrained",
                        lambda *a: SimpleNamespace(pad_token="<p>", eos_token="</s>", pad_token_id=0))
    monkeypatch.setattr(strix_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: m.to(kw["dtype"]))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **kw: self)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    be = strix_mod.StrixHaloFastBackend("tiny", warm=False)
    bqkv = be.layers[0][2]
    assert bqkv.shape == (256,)
    assert torch.equal(bqkv[:128], torch.zeros(128, dtype=torch.bfloat16))
    assert torch.equal(bqkv[128:192], k_bias)
    assert torch.equal(bqkv[192:], torch.zeros(64, dtype=torch.bfloat16))
