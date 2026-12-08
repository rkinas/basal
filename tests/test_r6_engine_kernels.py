"""Regression tests for engine lifecycle, disk tier concurrency, prepared path confinement,
CUDA row-wise FP8 float16 bias handling, and Apple Silicon Metal/MLX numerical paths."""
from __future__ import annotations

import atexit
import math
import os
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from basal import llama_kernels, prepared, state_disk
from basal import varloop_kernels as vk
from basal.engine import GraphBackend, MLXBackend, StateCache


def _tiny_tok(path: Path):
    vocab = {f"t{i}": i for i in range(64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="t0", eos_token="t1").save_pretrained(path)


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed Tensor subclass reporting is_cuda=True for exercising CUDA dispatch logic without a GPU."""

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
# 1. StateCache & GraphBackend lifecycle (disk snapshot, has() after close, atexit sync)
# ---------------------------------------------------------------------------


def test_state_cache_has_returns_false_after_close_while_keeping_disk_metadata(tmp_path):
    """StateCache.has() returns False once closed (disk-only and in-memory), while cache.disk stays readable."""
    toks_a = [1, 2, 3, 4, 5, 6, 7, 8]
    toks_b = [9, 10, 11, 12, 13, 14, 15, 16]
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 2.0))]
    entry_bytes = sum(k.nbytes + v.nbytes for k, v in kv)

    # Budget fits only one entry in memory so toks_a becomes disk-only after toks_b is stored.
    cache = StateCache(entry_bytes)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk", 1 << 20, "sig-has-close", cache.key, cache._blocks, lambda n, x: None, torch.device("cpu")
    )
    cache.disk = tier

    key_a = cache.key(toks_a)
    key_b = cache.key(toks_b)
    cache.put(key_a, kv, tokens=toks_a)
    cache.put(key_b, kv, tokens=toks_b)
    tier.flush()

    assert not cache._in_memory(key_a) and cache.has(key_a)  # disk-only entry
    assert cache._in_memory(key_b) and cache.has(key_b)  # in-memory entry

    expected_root = cache.disk.root
    expected_sig = cache.disk.signature
    cache.close()

    assert cache.closed is True
    assert cache.has(key_a) is False
    assert cache.has(key_b) is False
    assert tier.has(key_a) is False
    # Existing tests read disk.root / disk.signature after calling StateCache.close() directly.
    assert cache.disk is not None
    assert cache.disk.root == expected_root
    assert cache.disk.signature == expected_sig


def test_state_cache_methods_tolerate_concurrent_disk_clear(tmp_path):
    """Snapshotting self.disk once per method prevents AttributeError if cache.disk becomes None mid-call."""
    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    kv = [(torch.ones(2, 8, 4), torch.ones(2, 8, 4))]

    # 1. put(): save() raises while cache.disk is cleared concurrently -> warn runs on snapshot, entry kept in memory.
    warned = []

    class _FlakyDisk:
        def __init__(self, cache):
            self.cache = cache
            self.lock = threading.Lock()
            self.prefix_loads = 0

        def save(self, key, kv_, own, replaces):
            self.cache.disk = None
            raise OSError("simulated disk write failure")

        def warn(self, what, err):
            warned.append((what, type(err).__name__))

        def best(self, t, blocks, skip):
            self.cache.disk = None
            return (self.cache.key(toks), len(toks))

        def load(self, key):
            self.cache.disk = None
            return (kv, np.array(toks, dtype=np.int64))

        def has(self, key):
            self.cache.disk = None
            return True

        def stats(self, blocking=True):
            self.cache.disk = None
            return {"disk_entries": 1}

        def close(self):
            pass

    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    key = cache.key(toks)
    cache.disk = _FlakyDisk(cache)

    cache.put(key, kv, tokens=toks)
    assert warned == [("queued for writing", "OSError")]
    assert cache._in_memory(key), "state must still be stored in memory when disk.save fails and disk clears"

    # 2. longest(), get(), has(), stats() when cache.disk is cleared during disk call.
    for op in ("longest", "get", "has", "stats"):
        c = StateCache(1 << 20)
        c.BLOCK = 4
        c.disk = _FlakyDisk(c)
        if op == "longest":
            got = c.longest(toks)
            assert got is not None and got[0] == c.key(toks)
        elif op == "get":
            assert c.get(c.key(toks)) is not None
        elif op == "has":
            assert c.has(c.key(toks)) is True
        elif op == "stats":
            st = c.stats()
            assert st["disk_entries"] == 1


def test_attach_disk_synchronized_with_graph_backend_close_no_atexit_leak(tmp_path, monkeypatch):
    """_attach_disk never publishes cache.disk or leaks atexit registration when GraphBackend.close() races with it."""
    registered = []

    def fake_register(fn, *a, **kw):
        registered.append(fn)
        return fn

    def fake_unregister(fn):
        registered[:] = [x for x in registered if x != fn]

    monkeypatch.setattr(atexit, "register", fake_register)
    monkeypatch.setattr(atexit, "unregister", fake_unregister)

    class _StubBackend(GraphBackend):
        def _state_check(self, n, kv):
            return None

    be = _StubBackend.__new__(_StubBackend)
    be.dev = torch.device("cpu")
    cache = StateCache(1 << 20)
    be.state_cache = cache

    entered = threading.Event()
    proceed = threading.Event()
    created_tiers = []
    real_disk_tier = state_disk.DiskTier

    def slow_disk_tier(*args, **kwargs):
        entered.set()
        proceed.wait(timeout=5.0)
        t = real_disk_tier(*args, **kwargs)
        created_tiers.append(t)
        return t

    monkeypatch.setattr(state_disk, "DiskTier", slow_disk_tier)

    check_ref = weakref.WeakMethod(be._state_check)
    th = threading.Thread(
        target=GraphBackend._attach_disk,
        args=(cache, tmp_path / "disk", 0.1, "sig-attach-race", check_ref, torch.device("cpu")),
    )
    th.start()
    assert entered.wait(timeout=5.0)

    # Close backend while _attach_disk is constructing DiskTier; track if cache.disk is ever seen non-None afterwards.
    be.close()
    assert cache.closed is True and cache.disk is None

    seen_non_none = []
    orig_tier_close = real_disk_tier.close

    def spy_tier_close(self):
        if cache.disk is not None:
            seen_non_none.append(cache.disk)
        return orig_tier_close(self)

    monkeypatch.setattr(real_disk_tier, "close", spy_tier_close)
    proceed.set()
    th.join(timeout=5.0)
    assert not th.is_alive()

    assert len(created_tiers) == 1
    assert created_tiers[0].closed is True
    assert cache.disk is None
    assert seen_non_none == [], "cache.disk must not be transiently published after close()"
    assert cache.close not in registered, "atexit registration leaked after GraphBackend.close()"

    # Second scenario: GraphBackend.close() races right after _attach_disk constructs DiskTier and registers atexit.
    be2 = _StubBackend.__new__(_StubBackend)
    be2.dev = torch.device("cpu")
    cache2 = StateCache(1 << 20)
    be2.state_cache = cache2
    monkeypatch.setattr(state_disk, "DiskTier", real_disk_tier)
    monkeypatch.setattr(real_disk_tier, "close", orig_tier_close)

    reg_hit = threading.Event()
    close_started = threading.Event()

    def slow_register(fn, *a, **kw):
        reg_hit.set()
        close_started.wait(timeout=2.0)
        time.sleep(0.02)
        return fake_register(fn, *a, **kw)

    monkeypatch.setattr(atexit, "register", slow_register)
    t_attach = threading.Thread(
        target=GraphBackend._attach_disk,
        args=(cache2, tmp_path / "disk2", 0.1, "sig-attach-race-2", weakref.WeakMethod(be2._state_check),
              torch.device("cpu")),
    )
    t_attach.start()
    assert reg_hit.wait(timeout=5.0)
    t_close = threading.Thread(target=lambda: (close_started.set(), be2.close()))
    t_close.start()
    t_attach.join(timeout=5.0)
    t_close.join(timeout=5.0)
    assert not t_attach.is_alive() and not t_close.is_alive()
    assert cache2.closed is True and cache2.disk is None
    assert cache2.close not in registered, "atexit registration leaked when close() raced with register()"


def test_state_cache_concurrent_ops_with_graph_backend_close_stress(tmp_path):
    """Concurrent get/put/longest/has/stats alongside GraphBackend.close() produce zero AttributeErrors."""
    be = GraphBackend.__new__(GraphBackend)
    be.dev = torch.device("cpu")
    be._state_check = lambda n, kv: None
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    cache.disk = state_disk.DiskTier(
        tmp_path / "disk", 1 << 20, "sig-stress", cache.key, cache._blocks, be._state_check, torch.device("cpu")
    )
    be.state_cache = cache

    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    kv = [(torch.ones(2, 8, 4), torch.ones(2, 8, 4))]
    key = cache.key(toks)
    cache.put(key, kv, tokens=toks)
    cache.disk.flush()

    stop = threading.Event()
    errors = []

    def worker(idx):
        try:
            k_i = cache.key([idx + 10, 2, 3, 4, 5, 6, 7, 8])
            while not stop.is_set():
                cache.has(key)
                cache.get(key)
                cache.longest(toks)
                cache.stats(blocking=False)
                cache.put(k_i, kv, tokens=[idx + 10, 2, 3, 4, 5, 6, 7, 8])
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    be.close()
    time.sleep(0.03)
    stop.set()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert errors == [], f"unexpected errors during concurrent close: {errors}"
    assert cache.closed is True and cache.disk is None


# ---------------------------------------------------------------------------
# 2. DiskTier.load() vs DiskTier.close() reader synchronization
# ---------------------------------------------------------------------------


def test_disk_tier_close_waits_for_inflight_load_without_ebadf_or_none_callback(tmp_path, monkeypatch):
    """DiskTier.close() waits for active load() readers before closing directory FDs and clearing callbacks."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    tier = state_disk.DiskTier(
        tmp_path / "disk", 1 << 20, "sig-read-close", cache.key, cache._blocks, lambda n, x: None, torch.device("cpu")
    )
    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 3.0))]
    assert tier.save(key, kv, toks)
    tier.flush()

    in_read = threading.Event()
    release_read = threading.Event()
    orig_read = tier._read

    def paused_read(k, own):
        in_read.set()
        release_read.wait(timeout=5.0)
        return orig_read(k, own)

    monkeypatch.setattr(tier, "_read", paused_read)

    load_out = []
    t_load = threading.Thread(target=lambda: load_out.append(tier.load(key)))
    t_load.start()
    assert in_read.wait(timeout=5.0)

    # Start close() while load() is paused inside _read (before opening the file FD or invoking keyfn/check).
    close_done = threading.Event()
    t_close = threading.Thread(target=lambda: (tier.close(), close_done.set()))
    t_close.start()

    # close() must NOT finish while load() is still active!
    assert not close_done.wait(timeout=0.15), "DiskTier.close() closed FDs / cleared callbacks while load() was active"
    assert tier.fds, "directory FDs were closed while load() was still in flight"
    assert tier.keyfn is not None and tier.check is not None

    # Allow load() to proceed through _open, _verify (keyfn), and check().
    release_read.set()
    t_load.join(timeout=5.0)
    t_close.join(timeout=5.0)
    assert not t_load.is_alive() and not t_close.is_alive()

    assert len(load_out) == 1 and load_out[0] is not None
    loaded_kv, loaded_toks = load_out[0]
    np.testing.assert_array_equal(loaded_toks, np.array(toks, dtype=np.int64))
    assert torch.equal(loaded_kv[0][1], kv[0][1])
    assert tier.errors == 0 and tier.warned == set()

    # Now close() has finished: FDs closed, arena and callbacks cleared, idempotent, and post-close load returns None.
    assert tier.fds == []
    assert tier.arena is None and tier.keyfn is None and tier.blocksfn is None and tier.check is None
    assert tier.load(key) is None
    tier.close()  # idempotent


def test_disk_tier_load_vs_close_stress(tmp_path):
    """Repeated concurrent load() + close() races never log EBADF or NoneType callback errors."""
    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    toks = [1, 2, 3, 4, 5, 6, 7, 8]
    key = cache.key(toks)
    kv = [(torch.ones(2, 8, 4), torch.full((2, 8, 4), 2.5))]

    for i in range(6):
        tier = state_disk.DiskTier(
            tmp_path / f"disk_{i}", 1 << 20, f"sig-s-{i}", cache.key, cache._blocks, lambda n, x: None,
            torch.device("cpu"),
        )
        assert tier.save(key, kv, toks)
        tier.flush()

        start_barrier = threading.Barrier(4)
        errs = []

        def reader(t=tier):
            try:
                start_barrier.wait(timeout=5.0)
                for _ in range(10):
                    t.load(key)
            except Exception as e:
                errs.append(e)

        def closer(t=tier):
            try:
                start_barrier.wait(timeout=5.0)
                t.close()
            except Exception as e:
                errs.append(e)

        ts = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=closer)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert errs == []
        assert tier.errors == 0 and tier.warned == set(), f"iteration {i}: errors={tier.errors}, warned={tier.warned}"


# ---------------------------------------------------------------------------
# 3. prepared._under() path confinement for depth-1 / root / double-slash paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("foreign,expected_tail", [
    ("/evil.py", ("evil.py",)),
    ("/etc", ("etc",)),
    ("/", ()),
    ("//evil.py", ("evil.py",)),
    ("//", ()),
])
def test_prepared_under_never_escapes_root(tmp_path, foreign, expected_tail):
    """prepared._under confines depth-1 absolute paths, root '/', and leading double slashes strictly under root."""
    own = str(tmp_path / "inductor_cache")
    r = os.path.abspath(own)
    got = prepared._under(foreign, own)
    want = os.path.join(r, *expected_tail) if expected_tail else r
    assert got == want
    assert got == r or got.startswith(r + os.sep), f"escaped root {r}: {got}"

    # Parent traversal outside own is also relocated strictly inside root.
    trav = prepared._under(f"{own}/../../evil.py", own)
    assert trav == r or trav.startswith(r + os.sep)


# ---------------------------------------------------------------------------
# 4. CUDA row-wise FP8 float16 biased GEMM cancelling overflow
# ---------------------------------------------------------------------------


def _exact_rowwise_scaled_mm(calls):
    def fake_scaled_mm(a, b, *, scale_a, scale_b, bias=None, out_dtype=torch.bfloat16, use_fast_accum=False):
        calls.append(dict(out_dtype=out_dtype, has_bias=bias is not None))
        if out_dtype != torch.bfloat16:
            raise RuntimeError(f"row-wise _scaled_mm only supports bfloat16, got {out_dtype}")
        with torch._C.DisableTorchFunctionSubclass():
            a_cpu = a.as_subclass(torch.Tensor).float()
            b_cpu = b.as_subclass(torch.Tensor).float()
            sa = scale_a.as_subclass(torch.Tensor).float()
            sb = scale_b.as_subclass(torch.Tensor).float()
            out = (a_cpu * sa) @ (b_cpu * sb)
            if bias is not None:
                out = out + bias.as_subclass(torch.Tensor).float()
            out = out.to(out_dtype)
        return _FakeCudaTensor(out)

    return fake_scaled_mm


def test_cuda_rowfp8_and_lossless_merged_fp8_biased_fp16_no_premature_overflow(monkeypatch):
    """Biased FP16 row-wise FP8 linears add cancelling bias in FP32 before narrowing to FP16 (65536 - 32768 = 32768)."""
    calls = []
    monkeypatch.setattr(torch, "_scaled_mm", _exact_rowwise_scaled_mm(calls))

    M = N = K = 16
    act = torch.zeros((M, K), dtype=torch.float32)
    act[:, 0] = 256.0
    act[:, 1] = 448.0
    w = torch.zeros((N, K), dtype=torch.float32)
    w[:, 0] = 256.0
    w[:, 2] = 448.0

    q_cpu = act.to(torch.float8_e4m3fn)
    wq_cpu = w.to(torch.float8_e4m3fn)
    sa_cpu = torch.ones((M, 1), dtype=torch.float32)
    ws_cpu = torch.ones((1, N), dtype=torch.float32)
    bias_cpu = torch.full((N,), -32768.0, dtype=torch.float16)

    # CPU references (exact 32768.0)
    ref_vk = vk.rowfp8_mm(q_cpu, sa_cpu, wq_cpu, ws_cpu, bias_cpu, torch.float16, M, (M, N))
    assert torch.equal(ref_vk, torch.full((M, N), 32768.0, dtype=torch.float16))

    # 1. varloop_kernels.rowfp8_mm on CUDA dispatch
    got_vk = vk.rowfp8_mm(
        _FakeCudaTensor(q_cpu),
        _FakeCudaTensor(sa_cpu),
        _FakeCudaTensor(wq_cpu),
        _FakeCudaTensor(ws_cpu),
        _FakeCudaTensor(bias_cpu),
        torch.float16,
        M,
        (M, N),
    )
    got_vk_plain = torch.Tensor._make_subclass(torch.Tensor, got_vk)
    assert got_vk_plain.dtype == torch.float16
    assert torch.isfinite(got_vk_plain).all(), f"rowfp8_mm overflowed to non-finite: {got_vk_plain[0, :4]}"
    assert torch.equal(got_vk_plain, ref_vk)

    # 2. llama_kernels.LosslessMergedFP8Linear.forward_quantized on CUDA dispatch
    merged = llama_kernels.LosslessMergedFP8Linear(wq_cpu, ws_cpu, torch.tensor(1.0), bias=bias_cpu)
    merged.weight = _FakeCudaTensor(wq_cpu)
    merged.weight_scale_col = _FakeCudaTensor(ws_cpu)
    merged.input_scale = _FakeCudaTensor(torch.tensor(1.0))
    merged.bias = torch.nn.Parameter(_FakeCudaTensor(bias_cpu), requires_grad=False)

    got_lk = merged.forward_quantized(_FakeCudaTensor(q_cpu), torch.float16)
    got_lk_plain = torch.Tensor._make_subclass(torch.Tensor, got_lk)
    assert got_lk_plain.dtype == torch.float16
    assert torch.isfinite(got_lk_plain).all(), f"LosslessMergedFP8Linear overflowed: {got_lk_plain[0, :4]}"
    assert torch.equal(got_lk_plain, ref_vk)

    # 3. llama_graph._linear_mfp8_q on CUDA dispatch
    from basal import llama_graph

    got_lg = llama_graph._linear_mfp8_q(
        _FakeCudaTensor(q_cpu),
        _FakeCudaTensor(wq_cpu),
        _FakeCudaTensor(ws_cpu),
        _FakeCudaTensor(torch.tensor(1.0)),
        _FakeCudaTensor(bias_cpu),
        torch.float16,
        (M, K),
        False,
    )
    got_lg_plain = torch.Tensor._make_subclass(torch.Tensor, got_lg)
    assert got_lg_plain.dtype == torch.float16
    assert torch.isfinite(got_lg_plain).all(), f"_linear_mfp8_q overflowed: {got_lg_plain[0, :4]}"
    assert torch.equal(got_lg_plain, ref_vk)

    # Non-BF16 float16 uses exact FP32 product + bias epilogue rather than narrowing through BF16 _scaled_mm
    assert calls == []


# ---------------------------------------------------------------------------
# 5. Apple Silicon Metal mixed-precision FP16 embeddings + FP32 Layer-0 RMSNorm
# ---------------------------------------------------------------------------


def test_metal_fp16_embeddings_with_fp32_layer0_norm_stay_finite(tmp_path):
    """FP16 embeddings + FP32 Layer-0 RMSNorm weight preserve FP32 through Layer-0 Q/K/V on all 5 Metal entry points."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_attn_kernels as ma
    from basal.mlx_metal import MLXMetalForward

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-5,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        pad_token_id=0,
        eos_token_id=1,
    )
    tm = LlamaForCausalLM(cfg).eval().to(torch.float16)
    with torch.no_grad():
        ly0 = tm.model.layers[0]
        ly0.input_layernorm.weight = torch.nn.Parameter(torch.full((128,), 100000.0, dtype=torch.float32))
        ly0.self_attn.q_proj.weight.mul_(0.0001)
        ly0.self_attn.k_proj.weight.mul_(0.0001)
        ly0.self_attn.v_proj.weight.mul_(0.0001)
    tm.save_pretrained(tmp_path)
    _tiny_tok(tmp_path)

    # End-to-end MLXBackend run_shared: metal must be finite and match basal closely.
    be_basal = MLXBackend(tmp_path, forward="basal")
    be_metal = MLXBackend(tmp_path, forward="metal")
    assert be_metal._metal

    rows = [[1, 2, 3], [1, 2, 4]]
    lids = [[5, 6], [5, 6]]
    ref = be_basal.run_shared([(rows, lids)])[0]
    got = be_metal.run_shared([(rows, lids)])[0]
    for r, g in zip(ref, got):
        assert all(math.isfinite(v) for v in g), f"Metal returned non-finite probabilities: {g} (ref={r})"
        assert max(abs(a - b) for a, b in zip(r, g)) < 5e-3, (r, g)

    # Exercise all 5 entry points of MLXMetalForward directly.
    fwd = be_metal.fwd
    assert isinstance(fwd, MLXMetalForward)

    # 1. prefix()
    kv = fwd.prefix(mx.array([[1, 2]]))
    mx.eval(kv)
    assert all(mx.all(mx.isfinite(t.astype(mx.float32))).item() for k, v in kv for t in (k, v))

    # 2. _hidden_past_kv()
    out_past = fwd.hidden(mx.array([[3], [4]]), mx.array([[0], [0]]), past=kv)
    mx.eval(out_past)
    assert mx.all(mx.isfinite(out_past.astype(mx.float32))).item()

    # 3. _hidden_batched_causal()
    out_causal = fwd.hidden(mx.array([[1, 2, 3], [1, 2, 4]]), mx.array([[2], [2]]))
    mx.eval(out_causal)
    assert mx.all(mx.isfinite(out_causal.astype(mx.float32))).item()

    # 4. hidden_flat()
    ids_flat = mx.array([1, 2, 3, 4], dtype=mx.int32)
    pos_flat = mx.array([0, 1, 2, 2], dtype=mx.int32)
    grp = mx.zeros((4,), dtype=mx.int32)
    seg = mx.array([0, 0, 1, 2], dtype=mx.int32)
    ro_flat = mx.array([2, 3], dtype=mx.int32)
    bb = ma.compute_block_bounds(grp.tolist(), seg.tolist())
    out_flat = fwd.hidden_flat(ids_flat, pos_flat, grp, seg, ro_flat, bb)
    mx.eval(out_flat)
    assert mx.all(mx.isfinite(out_flat.astype(mx.float32))).item()

    # 5. hidden_two_way_single()
    out_tw = fwd.hidden_two_way_single(mx.array([1, 2, 3], dtype=mx.int32))
    mx.eval(out_tw)
    assert mx.all(mx.isfinite(out_tw.astype(mx.float32))).item()


# ---------------------------------------------------------------------------
# 6. MLXForward live causal SDPA padding & MLXBackend unprefixed S <= 8 -> 9
# ---------------------------------------------------------------------------


def test_mlx_forward_causal_sdpa_and_unprefixed_short_prompt_padding(tmp_path, monkeypatch):
    """MLXForward._layer runs _sdpa on causal masks (outside _uncut), and MLXBackend pads unprefixed S <= 8."""
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("needs an Apple GPU (Metal)")

    from basal import mlx_forward
    from basal.mlx_forward import MLXForward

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

    # Part A: direct MLXForward causal paths (prefix, cached suffix, unprefixed short hidden) avoid unfused bf16 SDPA.
    be_basal = MLXBackend(tmp_path, forward="basal", packed=False)
    fwd = be_basal.fwd
    assert isinstance(fwd, MLXForward)

    unfused = []
    seen_q = []
    orig_sdpa = mlx_forward.scaled_dot_product_attention

    def sdpa_spy(q, k, v, *a, mask=None, **kw):
        seen_q.append((q.shape[2], mask if isinstance(mask, str) else type(mask).__name__))
        if q.dtype != mx.float32 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] > 32 * k.shape[1]:
            unfused.append((tuple(q.shape), mask if isinstance(mask, str) else type(mask).__name__))
        return orig_sdpa(q, k, v, *a, mask=mask, **kw)

    monkeypatch.setattr(mlx_forward, "scaled_dot_product_attention", sdpa_spy)

    # 1. Cached suffix of length 6 (mask == "causal") over a 40-token prefix: must NOT hit unfused SDPA and must
    #    match the uncached full-prompt hidden state closely.
    pref_ids = mx.array([list(range(2, 42))], dtype=mx.int32)
    suf_ids = mx.array([[42, 43, 44, 45, 46, 47]], dtype=mx.int32)
    whole_ids = mx.concatenate([pref_ids, suf_ids], axis=1)
    past = fwd.prefix(pref_ids)
    mx.eval(past)

    unfused.clear()
    h_cached = fwd.hidden(suf_ids, mx.array([[5]], dtype=mx.int32), past=past, full=False)
    mx.eval(h_cached)
    assert unfused == [], f"MLXForward.hidden(past=..., S=6) hit unfused bf16 SDPA: {unfused}"

    h_whole = fwd.hidden(whole_ids, mx.array([[45]], dtype=mx.int32), full=False)
    mx.eval(h_whole)
    drift = float(mx.max(mx.abs(h_cached.astype(mx.float32) - h_whole.astype(mx.float32))).item())
    assert drift < 0.02, f"cached vs uncached hidden-state drift too large: {drift:.6f}"

    # 2. MLXForward.prefix() with 6 tokens (with and without past) must NOT hit unfused SDPA.
    unfused.clear()
    kv6 = fwd.prefix(suf_ids)
    mx.eval(kv6)
    assert unfused == [], f"MLXForward.prefix(S=6) hit unfused bf16 SDPA: {unfused}"

    unfused.clear()
    kv6_cont = fwd.prefix(suf_ids, past=past)
    mx.eval(kv6_cont)
    assert unfused == [], f"MLXForward.prefix(S=6, past=past) hit unfused bf16 SDPA: {unfused}"

    # 3. _in_uncut=True (managed by MLXBackend._uncut) keeps _layer calling SDPA at exact q.shape[2] == rows.
    seen_q.clear()
    with be_basal._uncut(6, 12):
        assert getattr(fwd, "_in_uncut", False) is True
        # Direct call inside _uncut: layer 0 must pass Q=6 (not padded to 9 by _sdpa) so _uncut's hook sees Q==rows.
        mx.eval(fwd.prefix(suf_ids))
    assert getattr(fwd, "_in_uncut", False) is False
    assert any(qlen == 6 and m == "causal" for qlen, m in seen_q), f"_uncut did not bypass _sdpa: {seen_q}"

    # Part B: MLXBackend._forward with prefix=None pads S <= 8 -> 9 on both mlx-lm and basal forwards.
    for forward in ("mlx-lm", "basal"):
        be = MLXBackend(tmp_path, forward=forward, packed=False)
        assert be._pads_to_full_kernel(None, 6) is True
        assert be._pads_to_full_kernel(None, 3) is False  # 3 * 16 = 48 <= 32 * 2 = 64 -> vector kernel

        # Spy on mx.fast.scaled_dot_product_attention to catch mlx-lm's internal SDPA too.
        unfused_fast = []
        orig_fast_sdpa = mx.fast.scaled_dot_product_attention

        def fast_sdpa_spy(q, k, v, *a, **kw):
            if q.dtype != mx.float32 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] > 32 * k.shape[1]:
                unfused_fast.append(tuple(q.shape))
            return orig_fast_sdpa(q, k, v, *a, **kw)

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", fast_sdpa_spy)
        short_rows = [[2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]]
        p_short = be._letters(be._forward(short_rows, prefix=None), [[10, 11, 12]] * 2)
        assert unfused_fast == [], f"MLXBackend(forward={forward!r}) unprefixed S=6 hit unfused SDPA: {unfused_fast}"

        # Compare against the same rows padded beside a 9-token row in the same batch.
        p_with_9 = be._letters(be._forward(short_rows + [[5] * 9], prefix=None), [[10, 11, 12]] * 3)[:2]
        assert max(abs(x - y) for r, g in zip(p_short, p_with_9) for x, y in zip(r, g)) < 1e-6

        monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", orig_fast_sdpa)

    # Control: float32 model and non-SDPA_FULL_DIMS model are NOT padded when prefix is None.
    be_fp32 = MLXBackend.__new__(MLXBackend)
    be_fp32.mx = mx
    be_fp32.model = SimpleNamespace(
        args=SimpleNamespace(num_attention_heads=16, num_key_value_heads=2),
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=mx.zeros((4, 16), dtype=mx.float32)),
            layers=[SimpleNamespace(self_attn=SimpleNamespace(n_heads=16, n_kv_heads=2, head_dim=64))],
        ),
    )
    assert be_fp32._pads_to_full_kernel(None, 6) is False
