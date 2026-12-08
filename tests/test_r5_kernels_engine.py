"""Regression tests for Round-5 Group 2 defects (CUDA / Triton / Metal / Engine / VarLoop / GDN / NVFP4 / StateCache)."""
from __future__ import annotations

import ast
import gc
import inspect
import json
import threading
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    PreTrainedTokenizerFast,
)

from basal import attn512, gdn_graph, lean, llama_attn, llama_kernels, nvfp4, state_disk
from basal import varloop as vl
from basal import varloop_kernels as vk
from basal.engine import FP8Linear, GraphBackend, MLXBackend, Refused, StateCache, mlx_sliding_mistral_refused

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _extract_fn_source(mod_or_fn, inner_name):
    src = inspect.getsource(mod_or_fn)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == inner_name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"function {inner_name!r} not found")


def _tiny_tok(path: Path):
    vocab = {f"t{i}": i for i in range(64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed Tensor subclass that reports is_cuda=True for exercising CUDA dispatch logic without a GPU."""

    @staticmethod
    def __new__(cls, data):
        with torch._C.DisableTorchFunctionSubclass():
            plain = data.as_subclass(torch.Tensor).detach()
        return torch.Tensor._make_subclass(cls, plain, require_grad=False)

    @property
    def is_cuda(self):
        return True

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch._scaled_mm:
            return func(*args, **kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            unwrap = lambda x: x.as_subclass(torch.Tensor) if isinstance(x, cls) else x  # noqa: E731
            u_args = tuple(unwrap(a) for a in args)
            u_kw = {k: unwrap(v) for k, v in kwargs.items()}
            out = func(*u_args, **u_kw)
        if isinstance(out, torch.Tensor):
            return cls(out)
        return out


# ---------------------------------------------------------------------------
# 1. R5-ENG-01: GraphBackend._attach_disk raises RuntimeError (not ValueError)
#    when the backend has been GC'd, preserving valid .state files on disk.
# ---------------------------------------------------------------------------


def test_r5_eng_01__attach_disk_dead_backend_preserves_state_files(tmp_path):
    cache = StateCache(1 << 20)
    sig = "r5-eng-01-sig"
    root = tmp_path / "disk"

    class _DummyBackend:
        def _state_check(self, n, kv):
            return None

    be = _DummyBackend()
    check_ref = weakref.WeakMethod(be._state_check)
    GraphBackend._attach_disk(cache, root, 0.1, sig, check_ref, torch.device("cpu"))
    assert cache.disk is not None
    tier = cache.disk

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 2.0))]
    assert tier.save(key, kv, toks)
    tier.flush()
    assert tier.has(key)
    state_files = list(root.rglob("*.state"))
    assert len(state_files) == 1

    # Drop the backend so check_ref() returns None while tier.load() runs.
    del be
    gc.collect()
    assert check_ref() is None

    # load() must return None AND preserve the valid file on disk (not delete it as a content-check ValueError).
    assert tier.load(key) is None
    tier.flush()
    assert tier.has(key), "valid .state entry was forgotten on backend close"
    assert state_files[0].exists(), "valid .state file on disk was deleted on backend close"
    cache.close()


# ---------------------------------------------------------------------------
# 2. R5-ENG-02: mlx_sliding_mistral_refused distinguishes omitted sliding_window
#    (Transformers default 4096) from explicit sliding_window: null.
# ---------------------------------------------------------------------------


def test_r5_eng_02__mistral_omitted_sliding_window_refused_and_explicit_null_allowed(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Apple GPU (Metal)")

    # Checkpoint 1: config.json omits "sliding_window" -> Transformers resolves MistralConfig().sliding_window == 4096
    omitted_dir = tmp_path / "mistral_omitted"
    torch.manual_seed(0)
    cfg = MistralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    MistralForCausalLM(cfg).eval().save_pretrained(omitted_dir)
    _tiny_tok(omitted_dir)
    raw_cfg = json.loads((omitted_dir / "config.json").read_text(encoding="utf-8"))
    raw_cfg.pop("sliding_window", None)
    (omitted_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    # Confirm Transformers itself defaults omitted sliding_window to 4096
    assert MistralConfig.from_pretrained(omitted_dir).sliding_window == 4096
    why = mlx_sliding_mistral_refused(omitted_dir)
    assert why is not None and "--mode eager" in why
    with pytest.raises(Refused, match="--mode eager"):
        MLXBackend(omitted_dir)

    # Checkpoint 2 (control): config.json sets "sliding_window": null -> full attention, allowed on MLX!
    null_dir = tmp_path / "mistral_null"
    torch.manual_seed(0)
    cfg_null = MistralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=None,
        pad_token_id=0,
        eos_token_id=1,
    )
    MistralForCausalLM(cfg_null).eval().save_pretrained(null_dir)
    _tiny_tok(null_dir)
    raw_null = json.loads((null_dir / "config.json").read_text(encoding="utf-8"))
    assert "sliding_window" in raw_null and raw_null["sliding_window"] is None
    assert mlx_sliding_mistral_refused(null_dir) is None
    be = MLXBackend(null_dir)
    probs = be.run([[2, 3, 4, 5]], [[10, 11, 12]])
    assert len(probs) == 1 and abs(sum(probs[0]) - 1.0) < 1e-5

    # Control: explicit sliding_window=0 -> allowed; extraneous all-full layer_types still refused
    # because HF Mistral ignores layer_types and applies its sliding window.
    zero_dir = tmp_path / "mistral_zero"
    zero_dir.mkdir()
    (zero_dir / "config.json").write_text(json.dumps({**raw_cfg, "sliding_window": 0}), encoding="utf-8")
    assert mlx_sliding_mistral_refused(zero_dir) is None

    full_lt_dir = tmp_path / "mistral_full_lt"
    full_lt_dir.mkdir()
    (full_lt_dir / "config.json").write_text(
        json.dumps({**raw_cfg, "layer_types": ["full_attention", "full_attention"]}), encoding="utf-8"
    )
    assert mlx_sliding_mistral_refused(full_lt_dir) is not None


# ---------------------------------------------------------------------------
# 3. R5-ENG-03: StateCache.put() and DiskTier.save() snapshot caller token IDs
#    into an owned read-only int64 numpy array.
# ---------------------------------------------------------------------------


def test_r5_eng_03__state_cache_put_snapshots_caller_tokens():
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    toks = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.ones(2, 8, 4))]
    cache.put(key, kv, tokens=toks)

    # Mutate caller's array after put()
    toks[:] = 999

    own = cache.entries[key][2]
    assert isinstance(own, np.ndarray) and own.dtype == np.int64
    assert not own.flags.writeable
    np.testing.assert_array_equal(own, np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64))

    found = cache.longest([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert found is not None and found[0] == key and found[2] == 8


@pytest.mark.parametrize("oversize", [False, True])
def test_r5_eng_03__disk_tier_save_snapshots_caller_tokens_before_async_write(tmp_path, monkeypatch, oversize):
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / f"disk_{oversize}",
        1 << 20,
        f"sig-{oversize}",
        cache.key,
        cache._blocks,
        lambda n, kv: None,
        torch.device("cpu"),
    )
    if oversize:
        tier.arena = torch.empty(1, dtype=torch.uint8)

    entered = threading.Event()
    release = threading.Event()
    orig_write = tier._write

    def slow_write(d, name, kv, tokens):
        entered.set()
        release.wait(timeout=5.0)
        return orig_write(d, name, kv, tokens)

    monkeypatch.setattr(tier, "_write", slow_write)

    toks = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int64)
    expected = toks.copy()
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 3.0))]
    assert tier.save(key, kv, toks)

    # Mutate caller's array immediately after save() returns, before writer finishes.
    toks[:] = 777
    release.set()
    tier.flush()

    assert tier.has(key)
    loaded = tier.load(key)
    assert loaded is not None
    _, loaded_tokens = loaded
    np.testing.assert_array_equal(loaded_tokens, expected)
    assert not tier.entries[key][1].flags.writeable
    tier.close()


# ---------------------------------------------------------------------------
# 4. R5-KRN-01: llama_attn_kernel & readout_splitk_kernel with FLAT and not HAS_PR
# ---------------------------------------------------------------------------


def _read_llama_attn_kernels_src():
    p = Path(llama_attn.__file__).with_name("llama_attn_kernels.py")
    return p.read_text(encoding="utf-8")


def _extract_func_from_src(src: str, name: str) -> str:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} not found")


@pytest.mark.parametrize("fn_name", ["llama_attn_kernel", "readout_splitk_kernel"])
def test_r5_krn_01__flat_without_pr_sets_root_hi_from_tw_or_zero(fn_name):
    src = _extract_func_from_src(_read_llama_attn_kernels_src(), fn_name)
    assert "FLAT and not HAS_PR" in src
    assert "tl.minimum(tl.load(TW + qi, mask=qv, other=0), NR) if HAS_TW else tl.zeros_like(qi)" in src


@CUDA
@pytest.mark.parametrize("use_tw", [False, True])
@pytest.mark.parametrize("splitk", [False, True])
def test_r5_krn_01__flat_without_pr_cuda_matches_reference(use_tw, splitk):
    torch.manual_seed(0)
    B, H, Hkv, D = 1, 8, 2, 64
    Lk = 1024 if splitk else 32
    q_all = torch.randn(B, H, Lk, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, Hkv, Lk, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, Hkv, Lk, D, device="cuda", dtype=torch.float32)
    # Two sibling branches after root [0, 8): branch A = [8, 16), branch B = [16, Lk)
    se = torch.full((Lk,), Lk, device="cuda", dtype=torch.int64)
    se[8:16] = 16  # branch A ends at 16, invisible to branch B queries >= 16!
    tw = torch.full((Lk,), 8, device="cuda", dtype=torch.int64) if use_tw else None
    qi = torch.tensor([[Lk - 1]], device="cuda", dtype=torch.int64) if splitk else None
    q = q_all[:, :, -1:, :].contiguous() if splitk else q_all

    got = llama_attn.attention(q, k, v, scale=D ** -0.5, qi=qi, pr=None, se=se, tw=tw, splitk=splitk)
    ref = llama_attn.reference(q, k, v, scale=D ** -0.5, qi=qi, pr=None, se=se, tw=tw)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. R5-KRN-02: CUDA split-KV readout stores m_part & l_part separately
# ---------------------------------------------------------------------------


def test_r5_krn_02__splitk_stores_m_and_l_separately():
    raw = _read_llama_attn_kernels_src()
    k_src = _extract_func_from_src(raw, "readout_splitk_kernel")
    r_src = _extract_func_from_src(raw, "readout_splitk_reduce")
    b_src = inspect.getsource(llama_attn._build_splitk)

    # Kernel must take OP, MP, LP and NOT compress via log2(l_i)
    assert "def readout_splitk_kernel(Q, K, V, OP, MP, LP," in k_src
    assert "tl.math.log2" not in k_src
    assert "tl.store(MP + base_l" in k_src
    assert "tl.store(LP + base_l" in k_src

    # Reducer must take OP, MP, LP and combine via ls * exp2(ms - m_use)
    assert "def readout_splitk_reduce(OP, MP, LP, O," in r_src
    assert "tl.load(MP + base + offs_s)" in r_src
    assert "tl.load(LP + base + offs_s)" in r_src
    assert "tl.math.exp2(ms -" in r_src

    # Scratch allocator in llama_attn._build_splitk must allocate both mp_buf and lp_buf
    assert "mp_buf" in b_src and "lp_buf" in b_src


@CUDA
def test_r5_krn_02__splitk_large_tied_scores_cuda():
    B, H, Hkv, D, Lk = 1, 8, 2, 64, 1024
    q = torch.zeros(B, H, 1, D, device="cuda", dtype=torch.float32)
    k = torch.zeros(B, Hkv, Lk, D, device="cuda", dtype=torch.float32)
    v = torch.zeros(B, Hkv, Lk, D, device="cuda", dtype=torch.float32)
    q[:, :, :, 0] = 1.0
    for idx in (0, 1, 2):
        k[:, :, idx, 0] = 1e8
        v[:, :, idx, :] = 2.0
    k[:, :, Lk - 1, 0] = 1e8
    v[:, :, Lk - 1, :] = -2.0
    qi = torch.tensor([[Lk - 1]], device="cuda", dtype=torch.int64)
    got = llama_attn.attention(q, k, v, scale=D ** -0.5, qi=qi, splitk=True)
    # 3 keys at +2.0 and 1 key at -2.0 -> (6 - 2) / 4 = 1.0 (not 0.0 from dropped log2(3))
    torch.testing.assert_close(got, torch.ones_like(got), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 6. R5-KRN-03: rowfp8_mm / _linr / FP8Linear / lean.linear m==0 & dtype/bias
#    guards, and tl.math.div_rn(amax, 448.0) in all 7 Triton kernels.
# ---------------------------------------------------------------------------


def _make_fake_scaled_mm(calls, *, rowwise=False):
    def fake_scaled_mm(a, b, *, scale_a, scale_b, bias=None, out_dtype=torch.bfloat16, use_fast_accum=False):
        calls.append(dict(m=a.shape[0], out_dtype=out_dtype, has_bias=bias is not None))
        if a.shape[0] == 0:
            raise RuntimeError("torch._scaled_mm called with M == 0")
        if rowwise and out_dtype != torch.bfloat16:
            raise RuntimeError(f"row-wise _scaled_mm only supports bfloat16, got {out_dtype}")
        if out_dtype == torch.float32 and bias is not None:
            raise RuntimeError("cuBLAS _scaled_mm does not support bias with float32 out_dtype")
        with torch._C.DisableTorchFunctionSubclass():
            a_cpu = a.as_subclass(torch.Tensor)
            b_cpu = b.as_subclass(torch.Tensor)
            sa = scale_a.as_subclass(torch.Tensor)
            sb = scale_b.as_subclass(torch.Tensor)
            out = (a_cpu.float() * sa.float()) @ (b_cpu.float() * sb.float())
            if bias is not None:
                out = out + bias.as_subclass(torch.Tensor).float()
            out = out.to(out_dtype)
        return _FakeCudaTensor(out)

    return fake_scaled_mm


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_r5_krn_03__rowfp8_mm_cuda_m0_and_out_dtypes(monkeypatch, out_dtype, with_bias):
    calls = []
    monkeypatch.setattr(torch, "_scaled_mm", _make_fake_scaled_mm(calls, rowwise=True))

    N, K = 16, 16
    w_q = _FakeCudaTensor(torch.ones(N, K, dtype=torch.float8_e4m3fn))
    w_s = _FakeCudaTensor(torch.ones(1, N, dtype=torch.float32))
    bias = _FakeCudaTensor(torch.full((N,), 0.5, dtype=torch.float32)) if with_bias else None

    # m_orig == 0 must return empty tensor without calling torch._scaled_mm
    q0 = _FakeCudaTensor(torch.empty(0, K, dtype=torch.float8_e4m3fn))
    s0 = _FakeCudaTensor(torch.empty(0, 1, dtype=torch.float32))
    y0 = vk.rowfp8_mm(q0, s0, w_q, w_s, bias, out_dtype, 0, (0, N))
    assert tuple(y0.shape) == (0, N) and y0.dtype == out_dtype
    assert calls == []

    # Non-empty m_orig: bfloat16 uses _scaled_mm; float16/float32 uses exact FP32 matmul + bias epilogue
    q = _FakeCudaTensor(torch.ones(16, K, dtype=torch.float8_e4m3fn))
    s = _FakeCudaTensor(torch.ones(16, 1, dtype=torch.float32))
    y = vk.rowfp8_mm(q, s, w_q, w_s, bias, out_dtype, 5, (5, N))
    assert tuple(y.shape) == (5, N) and y.dtype == out_dtype
    expected = torch.full((5, N), 16.5 if with_bias else 16.0, dtype=out_dtype)
    torch.testing.assert_close(torch.Tensor._make_subclass(torch.Tensor, y), expected)
    if out_dtype == torch.bfloat16:
        assert len(calls) == 1 and calls[0]["out_dtype"] == torch.bfloat16
    else:
        assert calls == []


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32])
def test_r5_krn_03__gdn_linr_m0_and_cuda_out_dtypes(monkeypatch, dt):
    calls = []
    monkeypatch.setattr(torch, "_scaled_mm", _make_fake_scaled_mm(calls, rowwise=True))

    N, K = 16, 16
    wq, sw = gdn_graph.row_quantize(torch.ones(N, K))
    w_cpu = (wq, sw)
    w_cuda = (_FakeCudaTensor(wq), _FakeCudaTensor(sw))

    # CPU m == 0
    y0_cpu = gdn_graph._linr(torch.empty(2, 0, K, dtype=dt), w_cpu)
    assert tuple(y0_cpu.shape) == (2, 0, N) and y0_cpu.dtype == dt

    # Mocked CUDA m == 0
    y0_cuda = gdn_graph._linr(_FakeCudaTensor(torch.empty(0, K, dtype=dt)), w_cuda)
    assert tuple(y0_cuda.shape) == (0, N) and y0_cuda.dtype == dt
    assert calls == []

    # Mocked CUDA non-empty: bfloat16 uses _scaled_mm; float16/float32 uses exact FP32 matmul
    x = _FakeCudaTensor(torch.ones(3, K, dtype=dt))
    y = gdn_graph._linr(x, w_cuda)
    assert tuple(y.shape) == (3, N) and y.dtype == dt
    if dt == torch.bfloat16:
        assert len(calls) == 1 and calls[0]["out_dtype"] == torch.bfloat16
    else:
        assert calls == []


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_r5_krn_03__fp8linear_and_lean_linear_m0_and_fp32_bias(monkeypatch, dt, with_bias):
    import basal.engine as eng

    calls = []
    monkeypatch.setattr(torch, "_scaled_mm", _make_fake_scaled_mm(calls, rowwise=False))
    monkeypatch.setattr(eng, "fp8_cast", eng._fp8_cast_ops)

    N, K = 16, 16
    w = _FakeCudaTensor(torch.ones(N, K, dtype=torch.float8_e4m3fn))
    ws = _FakeCudaTensor(torch.tensor(1.0))
    xs = _FakeCudaTensor(torch.tensor(1.0))
    b = _FakeCudaTensor(torch.full((N,), 0.25)) if with_bias else None

    mod = FP8Linear(w, ws, xs, bias=None)
    mod.weight = w
    mod.weight_scale = ws
    mod.input_scale = xs
    mod.bias = b
    params = (w, ws, xs, b)

    # m == 0 must not call torch._scaled_mm
    x0 = _FakeCudaTensor(torch.empty(0, K, dtype=dt))
    y0_mod = mod(x0)
    y0_lean = lean.linear(x0, params)
    assert tuple(y0_mod.shape) == (0, N) and y0_mod.dtype == dt
    assert tuple(y0_lean.shape) == (0, N) and y0_lean.dtype == dt
    assert calls == []

    # Non-empty m with fp32 + bias must omit bias in _scaled_mm and add it after
    x = _FakeCudaTensor(torch.ones(5, K, dtype=dt))
    y_mod = mod(x)
    y_lean = lean.linear(x, params)
    expected = torch.full((5, N), 16.25 if with_bias else 16.0, dtype=dt)
    torch.testing.assert_close(torch.Tensor._make_subclass(torch.Tensor, y_mod), expected)
    torch.testing.assert_close(torch.Tensor._make_subclass(torch.Tensor, y_lean), expected)
    assert len(calls) == 2
    if dt == torch.float32:
        assert all(not c["has_bias"] for c in calls)
    elif with_bias:
        assert all(c["has_bias"] for c in calls)


@pytest.mark.parametrize("mod_fn,kname", [
    (vk._build, "_quant_rowfp8_k"),
    (vk._build, "_add_rms_rowfp8_k"),
    (vk._build, "_swiglu_rowfp8_k"),
    (vk._build, "_mix_rmsnorm_qkv_rowfp8_k"),
    (vk._build, "_mix_rmsnorm_mlp_rowfp8_k"),
    (vk._build, "_gemma_gelu_mul_rowfp8_k"),
    (llama_kernels._build, "_swiglu_fp8_blk_k"),
])
def test_r5_krn_03__rowfp8_triton_kernels_use_div_rn_for_448(mod_fn, kname):
    src = _extract_fn_source(mod_fn, kname)
    assert "/ 448.0" not in src
    assert "tl.math.div_rn(" in src and ", 448.0)" in src


# ---------------------------------------------------------------------------
# 7. R5-KRN-04: NVFP4Linear buffers, attn512 validation, VarLoopForward.signature_options
# ---------------------------------------------------------------------------


def test_r5_krn_04__nvfp4_linear_registers_wg_xg_and_bias_as_buffers():
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 256, bias=True)
    m = nvfp4.NVFP4Linear.of(lin, 4.0)

    bufs = dict(m.named_buffers())
    assert "wg" in bufs and "xg" in bufs and "bias" in bufs
    sd = m.state_dict()
    assert "bias" in sd and torch.equal(sd["bias"], lin.bias.detach())
    assert "wg" not in sd and "xg" not in sd

    # load_state_dict restores bias
    m2 = nvfp4.NVFP4Linear.of(torch.nn.Linear(128, 256, bias=True), 4.0)
    assert not torch.equal(m2.bias, m.bias)
    m2.load_state_dict(sd)
    assert torch.equal(m2.bias, m.bias)

    # .to(device="meta") moves wg, xg, bias along with weight/weight_scale/alpha/inv_g
    m_meta = nvfp4.NVFP4Linear.of(lin, 4.0).to(device="meta")
    assert m_meta.wg.device.type == "meta"
    assert m_meta.xg.device.type == "meta"
    assert m_meta.bias.device.type == "meta"
    part_meta = m_meta.part(128, 128)
    assert part_meta.alpha.device.type == "meta" and part_meta.bias.device.type == "meta"

    # Unbiased layer keeps bias=None and omits it from state_dict
    m_nb = nvfp4.NVFP4Linear.of(torch.nn.Linear(128, 256, bias=False), 4.0)
    assert m_nb.bias is None and "bias" not in m_nb.state_dict()


def test_r5_krn_04__attn512_validates_heads_and_exact_lengths():
    q = torch.randn(1, 4, 8, 512, dtype=torch.bfloat16)
    k_ok = torch.randn(1, 2, 8, 512, dtype=torch.bfloat16)

    bad_cases = [
        (q, torch.randn(1, 0, 8, 512, dtype=torch.bfloat16), torch.randn(1, 0, 8, 512, dtype=torch.bfloat16)),
        (q, k_ok, torch.randn(1, 1, 8, 512, dtype=torch.bfloat16)),
        (torch.randn(1, 5, 8, 512, dtype=torch.bfloat16), k_ok, k_ok),
        (q, torch.randn(1, 2, 12, 512, dtype=torch.bfloat16), torch.randn(1, 2, 12, 512, dtype=torch.bfloat16)),
        (q, k_ok, torch.randn(1, 2, 12, 512, dtype=torch.bfloat16)),
        (q, torch.randn(1, 2, 4, 512, dtype=torch.bfloat16), torch.randn(1, 2, 4, 512, dtype=torch.bfloat16)),
    ]
    for qx, kx, vx in bad_cases:
        with pytest.raises(ValueError):
            attn512._check_cuda_inputs(qx, kx, vx)
        with pytest.raises(ValueError):
            attn512.reference(qx, kx, vx)
        with pytest.raises(ValueError):
            attn512.attention(qx, kx, vx)


def test_r5_krn_04__varloop_forward_signature_options_inactive_returns_none():
    fwd = vl.VarLoopForward.__new__(vl.VarLoopForward)
    fwd._cd_kw = {"cd_ref": "prev", "outlier_thresh": 1.5, "rms_match": True}

    fwd.contrast_omega, fwd.num_passes = 0.0, 2
    assert fwd.signature_options() is None

    fwd.contrast_omega, fwd.num_passes = 0.5, 1
    assert fwd.signature_options() is None

    fwd.contrast_omega, fwd.num_passes = 0.5, 2
    assert fwd.signature_options() == {"cd_ref": "prev", "cd_outlier_thresh": 1.5, "cd_rms_match": True}


# ---------------------------------------------------------------------------
# 8. R5-MTL-01: MLXMetalForward (hidden_flat, hybrid, hidden_two_way_single) &
#    MLXForward (--mlx-forward basal) packed readout rows avoid unfused bf16 SDPA
# ---------------------------------------------------------------------------


def _mlx_llama_bf16(H=16, Hkv=2, D=64, layers=2, qk_scale=6.0):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models import llama

    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=H * D,
        num_hidden_layers=layers,
        intermediate_size=2 * H * D,
        num_attention_heads=H,
        rms_norm_eps=1e-5,
        vocab_size=64,
        head_dim=D,
        num_key_value_heads=Hkv,
        rope_theta=1e6,
        tie_word_embeddings=False,
    )
    mx.random.seed(0)
    m = llama.Model(args)
    for ly in m.model.layers:
        ly.self_attn.q_proj.weight = ly.self_attn.q_proj.weight * qk_scale
        ly.self_attn.k_proj.weight = ly.self_attn.k_proj.weight * qk_scale
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    return m


def test_r5_mtl_01__metal_hidden_flat_hybrid_and_twoway_avoid_unfused_bf16_sdpa(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Apple GPU (Metal)")
    from basal import mlx_attn_kernels as ma
    from basal import mlx_metal
    from basal.mlx_metal import MLXMetalForward

    m = _mlx_llama_bf16(H=16, Hkv=2, D=64, layers=2, qk_scale=6.0)
    fwd = MLXMetalForward.build(m)

    unfused = []
    orig_sdpa = mlx_metal.scaled_dot_product_attention

    def sdpa_spy(q, k, v, *a, **kw):
        if q.dtype != mx.float32 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] > 32 * k.shape[1]:
            unfused.append(tuple(q.shape))
        return orig_sdpa(q, k, v, *a, **kw)

    monkeypatch.setattr(mlx_metal, "scaled_dot_product_attention", sdpa_spy)

    # 1. hidden_flat with T = 6 (<= 8, 6 * 16 > 32 * 2) and blk_bounds=None, both causal and two_way
    for tw in (False, True):
        unfused.clear()
        ids = mx.array([2, 3, 4, 5, 6, 7], dtype=mx.int32)
        pos = mx.arange(6, dtype=mx.int32)
        grp = mx.zeros((6,), dtype=mx.int32)
        seg = mx.zeros((6,), dtype=mx.int32)
        ro = mx.array([5], dtype=mx.int32)
        out = fwd.hidden_flat(ids, pos, grp, seg, ro, None, two_way=tw)
        mx.eval(out)
        assert unfused == [], f"hidden_flat(T=6, two_way={tw}) hit unfused bf16 SDPA: {unfused}"
        assert mx.all(mx.isfinite(out.astype(mx.float32))).item()

    # 2. hidden_flat use_hybrid with P = 6 (<= 8, 6 * 16 > 32 * 2)
    unfused.clear()
    monkeypatch.setattr(fwd, "STEEL_FLAT_TOKENS", 4)
    P, T = 6, 14
    ids = mx.arange(2, 2 + T, dtype=mx.int32)
    pos = mx.array(list(range(P)) + [6, 7, 8, 9] + [6, 7, 8, 9], dtype=mx.int32)
    grp = mx.zeros((T,), dtype=mx.int32)
    seg = mx.array([0] * P + [1] * 4 + [2] * 4, dtype=mx.int32)
    ro = mx.array([P + 3, T - 1], dtype=mx.int32)
    sfx_bstart = mx.array([P] * 4 + [P + 4] * 4, dtype=mx.int32)
    bb = ma.compute_block_bounds(grp.tolist(), seg.tolist(), two_way=False)
    out_h = fwd.hidden_flat(ids, pos, grp, seg, ro, bb, single_group_p=P, sfx_bstart=sfx_bstart)
    mx.eval(out_h)
    assert unfused == [], f"hidden_flat(use_hybrid, P=6) hit unfused bf16 SDPA: {unfused}"
    assert mx.all(mx.isfinite(out_h.astype(mx.float32))).item()

    # 3. hidden_two_way_single with L = 6
    unfused.clear()
    out_tw = fwd.hidden_two_way_single(mx.array([2, 3, 4, 5, 6, 7], dtype=mx.int32))
    mx.eval(out_tw)
    assert unfused == [], f"hidden_two_way_single(L=6) hit unfused bf16 SDPA: {unfused}"
    assert mx.all(mx.isfinite(out_tw.astype(mx.float32))).item()


def test_r5_mtl_01__mlx_forward_packed_readouts_avoid_unfused_bf16_sdpa(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Apple GPU (Metal)")
    from basal import mlx_forward
    from basal.mlx_forward import MLXForward

    # Part A: direct MLXForward.hidden on packed rows with R = 6 readouts (GQA-8, bf16)
    m = _mlx_llama_bf16(H=16, Hkv=2, D=64, layers=2, qk_scale=8.0)
    fwd = MLXForward(m, merge=False)

    unfused = []
    orig_sdpa = mlx_forward.scaled_dot_product_attention

    def sdpa_spy(q, k, v, *a, **kw):
        if q.dtype != mx.float32 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] > 32 * k.shape[1]:
            unfused.append(tuple(q.shape))
        return orig_sdpa(q, k, v, *a, **kw)

    monkeypatch.setattr(mlx_forward, "scaled_dot_product_attention", sdpa_spy)

    L, R = 60, 6
    ids = mx.random.randint(0, 64, (1, L), key=mx.random.key(1))
    pos = mx.arange(L, dtype=mx.int32)[None]
    mask = mx.tril(mx.ones((1, 1, L, L), dtype=mx.bool_))
    ro = mx.arange(L - R, L, dtype=mx.int32)[None]

    h_full = fwd.hidden(ids, ro, pos=pos, mask=mask, full=True)
    unfused.clear()
    h_ro = fwd.hidden(ids, ro, pos=pos, mask=mask, full=False)
    mx.eval(h_full, h_ro)
    assert unfused == [], f"MLXForward readout layer hit unfused bf16 SDPA: {unfused}"
    diff = float(mx.max(mx.abs(h_full.astype(mx.float32) - h_ro.astype(mx.float32))).item())
    assert diff <= 0.02, f"readout layer drifted from full forward (max diff={diff:.4f})"

    # Also test short packed row L = 6, R = 5
    unfused.clear()
    ids6 = mx.random.randint(0, 64, (1, 6), key=mx.random.key(2))
    pos6 = mx.arange(6, dtype=mx.int32)[None]
    mask6 = mx.tril(mx.ones((1, 1, 6, 6), dtype=mx.bool_))
    ro5 = mx.arange(1, 6, dtype=mx.int32)[None]
    h6 = fwd.hidden(ids6, ro5, pos=pos6, mask=mask6, full=False)
    mx.eval(h6)
    assert unfused == [], f"MLXForward short packed row hit unfused bf16 SDPA: {unfused}"

    # Control: R = 4 (4 * 16 <= 32 * 2 -> MLX vector kernel) and float32 are NOT padded to 9
    seen_q = []

    def shape_spy(q, k, v, *a, **kw):
        seen_q.append(q.shape[2])
        return orig_sdpa(q, k, v, *a, **kw)

    monkeypatch.setattr(mlx_forward, "scaled_dot_product_attention", shape_spy)
    ro4 = mx.arange(L - 4, L, dtype=mx.int32)[None]
    mx.eval(fwd.hidden(ids, ro4, pos=pos, mask=mask, full=False))
    assert seen_q == [L, 4], f"expected [L, 4] without padding for vector kernel, got {seen_q}"

    m_fp32 = _mlx_llama_bf16(H=16, Hkv=2, D=64, layers=2, qk_scale=1.0)
    m_fp32.set_dtype(mx.float32)
    mx.eval(m_fp32.parameters())
    fwd_fp32 = MLXForward(m_fp32, merge=False)
    seen_q.clear()
    mx.eval(fwd_fp32.hidden(ids, ro, pos=pos, mask=mask, full=False))
    assert seen_q == [L, R], f"expected [L, R] without padding for float32, got {seen_q}"

    # Part B: end-to-end MLXBackend(forward='basal', packed=True) with 6 branches
    monkeypatch.setattr(mlx_forward, "scaled_dot_product_attention", sdpa_spy)
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16 * 64,
        intermediate_size=2 * 16 * 64,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-5,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    tm = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for ly in tm.model.layers:
            ly.self_attn.q_proj.weight.mul_(6.0)
            ly.self_attn.k_proj.weight.mul_(6.0)
    tm.to(torch.bfloat16).save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    be_basal = MLXBackend(tmp_path, forward="basal", packed=True)
    be_mlxlm = MLXBackend(tmp_path, forward="mlx-lm", packed=True)
    prefix = list(range(2, 42))
    group = [prefix + [42 + i, 50 + (i % 4)] for i in range(6)]
    lids = [[10, 11, 12, 13]] * 6

    unfused.clear()
    got_basal = be_basal.run_shared([(group, lids)])[0]
    assert unfused == [], f"MLXBackend(forward='basal', packed=True) hit unfused bf16 SDPA: {unfused}"
    got_mlxlm = be_mlxlm.run_shared([(group, lids)])[0]
    max_pdiff = max(abs(a - b) for r, g in zip(got_basal, got_mlxlm) for a, b in zip(r, g))
    assert max_pdiff < 1e-2, f"basal packed drifted from mlx-lm packed: {max_pdiff:.4f}"
