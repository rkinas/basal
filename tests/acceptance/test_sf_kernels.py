"""Acceptance tests for the CUDA / Triton / ROCm / TPU kernel findings of the third 3.0.5 review: positions past the
RoPE tables, 32-bit stride products, empty launches, MHA on --mode strix, the FP8 row-chunk wrapper, attn512 on
float32, pipeline stages on small-shared-memory GPUs, the flat plan's subtree ends, llama_attn's CPU reference and
guards, the TPU config and loader, and shape checks. Written from the reviewer's scenarios. Kernel launches that
need a GPU are skipped without one; the host-side parts run on any machine (Triton or JAX replaced by stand-ins where
only the host code is under test)."""
import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal import attn512, blockquant, fp8block, llama_attn, llama_kernels, tpu
from basal.engine import GraphBackend
from basal.llama_graph import flat_plan, is_llama

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
ROCM = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="needs a ROCm GPU")


def _cap():
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)


class _Kernel:
    """Stand-in for a Triton kernel: records its launches (grid, args, kwargs) and runs nothing."""

    def __init__(self, fn=None):
        self.fn, self.launches = fn, []

    def __getitem__(self, grid):
        def launch(*args, **kw):
            self.launches.append((grid, args, kw))
        return launch


def _fake_triton():
    """Minimal `triton` / `triton.language` modules: enough to import a module of @triton.jit kernels (host code only)."""
    t, tl = types.ModuleType("triton"), types.ModuleType("triton.language")
    t.jit = lambda fn=None, **kw: _Kernel(fn) if fn is not None else _Kernel
    t.cdiv = lambda a, b: -(-a // b)
    t.next_power_of_2 = lambda n: 1 << max(int(n) - 1, 0).bit_length()
    t.language = tl
    tl.constexpr = int
    tl.__getattr__ = lambda name: object()
    return t, tl


@pytest.fixture
def fake_triton(monkeypatch):
    """`import triton` succeeds (the real one where installed, else the stand-in) for host-side code paths."""
    try:
        import triton  # noqa: F401
    except ImportError:
        t, tl = _fake_triton()
        monkeypatch.setitem(sys.modules, "triton", t)
        monkeypatch.setitem(sys.modules, "triton.language", tl)


@pytest.fixture
def strix(fake_triton):
    """basal.strix, imported over the stand-in Triton where none is installed; removed again afterwards then."""
    import importlib

    import basal
    had = "basal.strix" in sys.modules
    mod = importlib.import_module("basal.strix")
    yield mod
    if not had:
        sys.modules.pop("basal.strix", None)
        if getattr(basal, "strix", None) is mod:
            delattr(basal, "strix")


def _llama_cfg(**kw):
    """basal-1.5 / basal-2.0 4.5B shapes (the Strix and TPU backends' Llama)."""
    base = dict(hidden_size=2048, intermediate_size=11008, num_attention_heads=16, num_key_value_heads=2,
                head_dim=128, num_hidden_layers=1, vocab_size=64, max_position_embeddings=4096)
    return LlamaConfig(**{**base, **kw})


# ---- SF-H-11.1: positions past the RoPE tables ---------------------------------------------------------------------

_MAX_POS, _PROMPTS, _PROMPT_LEN = 300, 28, 299  # 8372 tokens: the 8704 bucket, 332 padding positions (0..331)


def _short_context_packs():
    """28 single prompts of 299 tokens each (positions 0..298) for a model with 300 positions: 8372 tokens, which the
    engine runs in the 8704-token row of COMPACT_LENS (buckets 512 apart there)."""
    t = list(range(1, _PROMPT_LEN + 1))
    return [(t, list(range(_PROMPT_LEN)), [0] * _PROMPT_LEN, [_PROMPT_LEN - 1], [-1]) for _ in range(_PROMPTS)]


class _Static:
    """A captured graph's static input: records what is copied in."""

    def copy_(self, x, non_blocking=False):
        self.x = x


def test_sf_h_11_1__flat_row_padding_positions_stay_within_the_context():
    """Flat-row padding positions stay below max_position_embeddings (300 positions, 28 x 299 tokens)."""
    # 8372 tokens run in the 8704-token row: arange(T - A) gives padding positions 0..331, past the 300-row RoPE table
    # (self.cos[pos], a CUDA device-side assert). The padding is at most one bucket gap (511): 512+ positions never reach it.
    packs = _short_context_packs()
    lens = GraphBackend.COMPACT_LENS
    probe = SimpleNamespace(dev=torch.device("cuda"), COMPACT_LENS=lens, LLAMA_FLAT_READS=GraphBackend.LLAMA_FLAT_READS)
    key = GraphBackend._llama_flat_key(probe, _PROMPTS * _PROMPT_LEN, _PROMPTS)
    assert key[1] == 8704
    static = [_Static() for _ in range(6)]
    replays = []
    stub = SimpleNamespace(
        dev=torch.device("cpu"), COMPACT_LENS=lens, LLAMA_FLAT_READS=GraphBackend.LLAMA_FLAT_READS, two_way=False,
        pb=False, tok=SimpleNamespace(pad_token_id=0), _staging=None, _max_pos=_MAX_POS,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=_MAX_POS)),
        graphs={key: (SimpleNamespace(replay=lambda: replays.append(1)), *static, torch.zeros(key[2], 4))})
    stub._llama_flat_key = lambda n, r: key
    stub._to_dev = lambda x: torch.from_numpy(x) if isinstance(x, np.ndarray) else x
    GraphBackend._llama_flat_hidden(stub, packs, list(range(_PROMPTS)))
    assert replays
    top = int(torch.as_tensor(static[1].x).max())
    assert top < _MAX_POS, f"positions reach {top} of a {_MAX_POS}-row RoPE table"


def test_sf_h_11_1__compact_row_padding_positions_stay_within_the_context():
    """Compact-row padding positions stay below max_position_embeddings (300 positions, 28 x 299 tokens)."""
    # h_pos[o:] = arange(T - o) writes padding positions 0..331 into the 8704-token row of a 300-position model.
    T = GraphBackend._bucket(None, _PROMPTS * _PROMPT_LEN, GraphBackend.COMPACT_LENS)
    assert T == 8704
    seen = {}

    class G:
        def replay(self):
            seen["pos"] = pos.clone()

    ids, pos, cu = torch.zeros(1, T, dtype=torch.long), torch.zeros(1, T, dtype=torch.long), torch.zeros(34)
    out = torch.zeros(1, T, 4)
    stub = SimpleNamespace(
        template=None, readout_layer=False, tok=SimpleNamespace(pad_token_id=0), COMPACT_LENS=GraphBackend.COMPACT_LENS,
        COMPACT_SEQS=GraphBackend.COMPACT_SEQS, _max_pos=_MAX_POS, dev=torch.device("cpu"), _staging=None,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=_MAX_POS)))
    stub._bucket = lambda n, xs: GraphBackend._bucket(stub, n, xs)
    stub._graph_c = lambda T_: (G(), ids, pos, cu, out)
    stub._to_dev = lambda x: torch.from_numpy(x) if isinstance(x, np.ndarray) else x
    GraphBackend._compact_hidden(stub, _short_context_packs(), list(range(_PROMPTS)))
    top = int(seen["pos"].max())
    assert top < _MAX_POS, f"positions reach {top} of a {_MAX_POS}-row RoPE table"


def _longrope_dir(tmp_path):
    d = tmp_path / "longrope"
    half = 4
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=4096,
                      rope_parameters={"rope_type": "longrope", "rope_theta": 10000.0, "short_factor": [1.0] * half,
                                       "long_factor": [4.0] * half, "original_max_position_embeddings": 1024})
    m = LlamaForCausalLM(cfg).eval()
    m.save_pretrained(d)
    return d, m


def test_sf_h_11_1__a_longrope_llama_is_not_served_by_the_one_table_graph(tmp_path):
    """A longrope Llama (long factors past 1024 of 4096 positions) is refused by the CUDA graph engine's checks."""
    from basal.engine import graph_options
    d, m = _longrope_dir(tmp_path)
    if not is_llama(m):
        return
    with pytest.raises(ValueError):
        graph_options(d)


# ---- SF-H-11.2: 32-bit products of 16-element strides (CUDA) -------------------------------------------------------

@CUDA
def test_sf_h_11_2__query_batch_stride_past_2_pow_31_elements():
    """llama_attn over a query batch stride of 2^31 + 16 elements equals the same attention on a compact copy."""
    B, H, Hkv, L, D = 2, 4, 2, 64, 64
    s0 = 2 ** 31 + 16
    store = torch.empty(s0 + H * L * D, device="cuda", dtype=torch.bfloat16)
    q = store.as_strided((B, H, L, D), (s0, L * D, D, 1))
    q.copy_(torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16))
    k = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16)
    got = llama_attn.attention(q, k, v, D ** -0.5)
    torch.cuda.synchronize()
    want = llama_attn.attention(q.contiguous(), k, v, D ** -0.5)
    assert torch.equal(got, want)


@CUDA
def test_sf_h_11_2__key_head_stride_past_2_pow_31_elements():
    """llama_attn over key / value head strides of 2^31 + 16 elements equals the same attention on compact copies."""
    B, H, Hkv, L, D = 1, 4, 2, 64, 64
    sh = 2 ** 31 + 16
    store = torch.empty(sh + L * D, device="cuda", dtype=torch.bfloat16)
    k = store.as_strided((B, Hkv, L, D), (Hkv * sh, sh, D, 1))
    k.copy_(torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16))
    q = torch.randn(B, H, L, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, L, D, device="cuda", dtype=torch.bfloat16)
    got = llama_attn.attention(q, k, v, D ** -0.5)
    torch.cuda.synchronize()
    want = llama_attn.attention(q, k.contiguous(), v, D ** -0.5)
    assert torch.equal(got, want)


# ---- SF-H-11.3: empty (M == 0) launches (CUDA) --------------------------------------------------------------------

@CUDA
@pytest.mark.parametrize("shape", [(0, 128), (2, 0, 128)])
def test_sf_h_11_3__w4a16_linear_of_no_rows(shape):
    """u1_had16_w4a16_linear of no rows returns an empty [..., N] output instead of an empty-grid launch."""
    from basal import u1_a16_triton as u1
    r = u1.get_had16_3_matrix("cuda")
    q, s = u1.pack_u1_had16_a16(torch.randn(256, 128, device="cuda"), r)
    out = u1.u1_had16_w4a16_linear(torch.empty(shape, device="cuda", dtype=torch.bfloat16), q, s, r)
    torch.cuda.synchronize()
    assert out.shape == (*shape[:-1], 256)


@CUDA
@pytest.mark.skipif(_cap() < (10, 0), reason="NVFP4 GEMMs need compute capability 10.0+")
def test_sf_h_11_3__nvfp4_linear_of_no_rows():
    """nvfp4.linear of no rows returns [0, N] instead of calling the block-scaled GEMM with M == 0."""
    from basal import nvfp4
    lin = torch.nn.Linear(512, 256, bias=False)
    f = nvfp4.NVFP4Linear.of(lin, torch.tensor(4.0)).cuda()
    out = f(torch.empty(0, 512, device="cuda", dtype=torch.bfloat16))
    torch.cuda.synchronize()
    assert out.shape == (0, 256)


# ---- SF-H-11.4: MHA (H == KV) on --mode strix ----------------------------------------------------------------------

def test_sf_h_11_4__strix_mha_attention_launches_dot_tiles_of_16_rows(strix, monkeypatch):
    """--mode strix refuses an MHA Llama, or launches its attention with at least 16 query rows per program."""
    B = strix.StrixHaloFastBackend
    cfg = SimpleNamespace(**{**_llama_cfg(num_key_value_heads=16).to_dict(), "model_type": "llama"})
    if B.unsupported(cfg):
        return
    rec = _Kernel()
    monkeypatch.setattr(strix, "_attn_fwd", rec)
    H, L, D = 16, 40, 128
    q, k = torch.zeros(H, L, D, dtype=torch.bfloat16), torch.zeros(16, L, D, dtype=torch.bfloat16)
    sub = torch.full((L,), L, dtype=torch.int32)
    B._attention(SimpleNamespace(ATTN=dict(B.ATTN), KV=16), q, k, k, sub, sub[:2], sub[:2])
    (_, _, kw), = rec.launches
    assert kw["BT"] * kw["HPG"] >= 16, kw


@ROCM
def test_sf_h_11_4__strix_mha_attention_matches_the_reference(strix):
    """On a ROCm GPU the Strix attention kernel over an MHA layout matches causal softmax attention."""
    B = strix.StrixHaloFastBackend
    H, L, D = 4, 64, 64
    q, k, v = (torch.randn(H, L, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    sub = torch.full((L,), L, device="cuda", dtype=torch.int32)
    stub = SimpleNamespace(ATTN=dict(B.ATTN), KV=H)
    kmin, kmax = B._key_bounds(stub, sub)
    o = B._attention(stub, q, k, v, sub, kmin, kmax)
    ref = torch.nn.functional.scaled_dot_product_attention(q[None].float(), k[None].float(), v[None].float(),
                                                           is_causal=True)[0]
    assert torch.allclose(o.view(L, H, D).transpose(0, 1).float(), ref, atol=3e-2)


# ---- SF-M-03.1: the FP8 row-chunk wrapper and tensorwise (1, 1) scales ---------------------------------------------

def test_sf_m_03_1__row_chunk_wrapper_leaves_tensorwise_scales_to_torchao(monkeypatch):
    """The FP8 row-chunk wrapper leaves (1, 1)-scaled tensorwise GEMMs to torchao (1024 rows, 640-row chunks)."""
    # torchao is a stand-in: before, scale_a[i:j] of a one-row scale was empty for the second chunk (ValueError).
    calls = []

    def addmm(a_data, a_scale, b_data, b_scale, output_dtype, output_scale=None, bias=None, use_fast_accum=False):
        calls.append(tuple(a_scale.shape))
        return torch._scaled_mm(a_data, b_data, scale_a=a_scale, scale_b=b_scale, bias=bias, out_dtype=output_dtype,
                                use_fast_accum=use_fast_accum)

    ft = types.ModuleType("float8_tensor")
    ft.addmm_float8_unwrapped_inference = addmm
    names = ["torchao", "torchao.quantization", "torchao.quantization.quantize_",
             "torchao.quantization.quantize_.workflows", "torchao.quantization.quantize_.workflows.float8"]
    for n in names:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setattr(sys.modules[names[-1]], "float8_tensor", ft, raising=False)
    monkeypatch.setitem(sys.modules, names[-1] + ".float8_tensor", ft)
    monkeypatch.setattr(llama_kernels, "_FP8_ROWS_ORIG", [])
    monkeypatch.setattr(llama_kernels, "_FP8_ROWS_L2", [0])
    monkeypatch.delenv("BASAL_FP8_ROWS", raising=False)
    K, N, M, l2 = 128, 1024, 1024, 128 * 1024  # K * N above 0.7 * L2: chunks of 640 rows, so 1024 rows split in two
    assert llama_kernels.install_fp8_row_chunks((12, 1), l2, [(K, N)])
    torch.manual_seed(0)
    a = torch.randn(M, K).to(torch.float8_e4m3fn)
    b = torch.randn(N, K).to(torch.float8_e4m3fn).t()
    one = torch.ones(1, 1)
    want = torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    got = ft.addmm_float8_unwrapped_inference(a, one, b, one, torch.bfloat16)
    assert torch.equal(got, want)


# ---- SF-M-03.2: attn512 and float32 ------------------------------------------------------------------------------

def _tiny_gemma_512(dtype):
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    S_, G_ = "sliding_attention", "full_attention"
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=512,
                           sliding_window=5, layer_types=[S_, G_], max_position_embeddings=256,
                           hidden_size_per_layer_input=0, attention_k_eq_v=True, num_global_key_value_heads=1)
    m = Gemma4ForCausalLM(cfg).eval()
    m.config._attn_implementation = "sdpa"
    return m.to(dtype)


def test_sf_m_03_2__global_attn_triton_is_not_taken_by_float32_global_layers(monkeypatch):
    """--global-attn triton with float32 global layers is refused or not routed to attn512."""
    from basal.gemma4_graph import Gemma4Graph
    monkeypatch.setattr(attn512, "available", lambda *a, **kw: None)
    monkeypatch.setattr(attn512, "prepare", lambda *a, **kw: None)
    m = _tiny_gemma_512(torch.float32)
    try:
        g = Gemma4Graph(m, kernels="flex", global_attn="triton")
    except ValueError:
        return
    G_ = "full_attention"
    g.kernels = {"sliding_attention": "math", G_: "flex"}
    masks, _ = g._masks(g.kernels, 13, torch.arange(13)[None].expand(2, 13), None, None, None, {})
    assert masks[G_] != ("t512",), "float32 global layers routed to the bf16 / fp16-only attn512 kernel"


def test_sf_m_03_2__attn512_available_reads_the_given_device(monkeypatch, fake_triton):
    """attn512.available(device) reports on the given device, not the current one."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def cap(device=None):
        index = device.index if isinstance(device, torch.device) else device
        return (8, 9) if index == 1 else (9, 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", cap)
    assert attn512.available(torch.device("cuda", 0)) is None
    assert attn512.available(torch.device("cuda", 1)) is not None


# ---- SF-M-03.3: fp8block pipeline stages on 99 KB GPUs -----------------------------------------------------------

_NF_STAGES = pytest.mark.xfail(strict=True, reason="SF-M-03.3: rejected: block FP8 is served only on compute capability "
                                                   "8.9 or newer, and its 4-stage kernel runs on the 99 KB GPUs of that "
                                                   "range (the CUDA test below checks the GPU it runs on)")


@pytest.mark.parametrize("smem_kb, want", [pytest.param(99, 2, marks=_NF_STAGES), (227, 4)])
def test_sf_m_03_3__fp8block_stages_follow_the_gpus_shared_memory(monkeypatch, smem_kb, want):
    """fp8block's GEMM pipeline stages follow the GPU's shared memory (2 at 99 KB, 4 at 227 KB)."""
    props = SimpleNamespace(shared_memory_per_block_optin=smem_kb * 1024)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **kw: props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    st = fp8block.FORMAT.stages
    assert (st() if callable(st) else st) == want
    assert fp8block.CONFIG["num_stages"] == 4


@CUDA
def test_sf_m_03_3__block_fp8_gemm_runs_within_this_gpus_shared_memory():
    """The block FP8 GEMM (fp8block, 4 stages, 128 x 128 x 128 tiles) launches on this GPU and equals its CPU maths:
    on a GPU of compute capability 8.9 or newer with 99 KB of shared memory per block (RTX 4090, RTX 6000 Ada, RTX
    PRO 6000 Blackwell) this is the reviewer's case."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("block FP8 is served on compute capability 8.9 or newer only")
    torch.manual_seed(0)
    M, K, N = 300, 512, 384
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 16
    q, s = fp8block.act_quant(x)
    wq, ws = fp8block.quantize(w)
    got = fp8block.gemm(q, s, wq, ws, torch.bfloat16)
    want = fp8block.gemm(q.cpu(), s.cpu(), wq.cpu(), ws.cpu(), torch.float32)
    assert torch.allclose(got.float().cpu(), want, atol=2e-2, rtol=2e-2)


# ---- SF-M-03.4: flat_plan's subtree ends with several roots -------------------------------------------------------

def test_sf_m_03_4__flat_plan_subtree_ends_of_a_multi_root_pack():
    """flat_plan's subtree ends for a two-root pack (par -1 twice) are those of the trie."""
    # sub[par[b]] with par[b] == -1 writes sub[-1], which already holds the largest end: the reviewer's case is a no-op.
    t, sg = list(range(1, 9)), [0, 0, 1, 1, 2, 2, 3, 3]
    packs = [(t, [0, 1, 2, 3, 0, 1, 2, 3], sg, [3, 7], [-1, 0, -1, 2])]
    (_, _, start, prq, se, _), _ = flat_plan(packs, [0], 0)
    assert se.tolist() == [4, 4, 4, 4, 8, 8, 8, 8]
    assert start.tolist()[4:] == [4, 4, 4, 4]


# ---- SF-M-03.5: llama_attn's guards and CPU reference -------------------------------------------------------------

def test_sf_m_03_5__llama_attn_availability_never_passes_rocm(monkeypatch, fake_triton):
    """llama_attn.available(), dead code that never checked ROCm: it is gone, or it reports the kernel unavailable on
    ROCm. (The kernel's tiles follow the device's own shared memory, llama_attn.device_properties.)"""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **kw: (9, 0))
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    available = getattr(llama_attn, "available", None)
    assert available is None or available() is not None


def _flat_mask(B, Mq, Lk, start, se):
    i, j = np.arange(Mq)[:, None], np.arange(Lk)[None]
    lo = start[np.arange(Mq)][:, None] if start is not None else 0
    return np.broadcast_to((j >= lo) & (j <= i) & (i < se[None, :Lk]), (B, Mq, Lk))


def test_sf_m_03_5__cpu_reference_flat_rows_without_start():
    """The CPU reference of flat rows given se but no start reads keys from 0 instead of crashing."""
    torch.manual_seed(0)
    B, H, Hkv, L, D = 1, 4, 2, 6, 8
    q, k, v = torch.randn(B, H, L, D), torch.randn(B, Hkv, L, D), torch.randn(B, Hkv, L, D)
    se = torch.tensor([6, 6, 4, 4, 6, 6])
    got = llama_attn.attention(q, k, v, 0.5, se=se)
    vis = torch.from_numpy(_flat_mask(B, L, L, None, se.numpy()).copy())
    s = (q @ k.repeat_interleave(H // Hkv, 1).transpose(-1, -2)) * 0.5
    want = (torch.softmax(s.masked_fill(~vis[:, None], float("-inf")), -1) @ v.repeat_interleave(H // Hkv, 1))
    assert torch.allclose(got, want.transpose(1, 2), atol=1e-6)


def test_sf_m_03_5__cpu_reference_flat_rows_read_pr_as_the_kernel_does():
    """The CPU mask of flat rows equals the kernel's (root keys up to pr, branch keys by se) on flat_plan metadata."""
    # With flat_plan's metadata the root keys' se always covers every query of their tree, so ignoring pr changes nothing.
    t, sg = list(range(1, 11)), [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]
    packs = [(t, list(range(10)), sg, [4, 6, 9], [-1, 0, 0, -1])]
    (_, _, start, prq, se, _), _ = flat_plan(packs, [0], 0)
    T = len(t)
    want = np.zeros((T, T), dtype=bool)
    for i in range(T):
        hi = min(i + 1, T, prq[i])
        want[i, start[i]: hi] = True
        if i >= hi:
            for kk in range(hi, i + 1):
                want[i, kk] = i < se[kk]
    got = llama_attn.visible(1, T, T, start=torch.from_numpy(start), pr=torch.from_numpy(prq), se=torch.from_numpy(se))
    assert np.array_equal(got[0].numpy(), want)


@CUDA
def test_sf_m_03_5__tree_rows_with_a_non_contiguous_uint8_ancestor_matrix():
    """llama_attn over tree rows with a non-contiguous uint8 ancestor matrix equals the reference."""
    torch.manual_seed(0)
    B, H, Hkv, D, nr, S = 1, 4, 2, 64, 32, 8
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, nr + S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, nr + S, D, device="cuda", dtype=torch.bfloat16)
    sb = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3]], device="cuda")
    anc = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]], dtype=torch.uint8, device="cuda")
    wide = torch.zeros(B, 4, 8, dtype=torch.uint8, device="cuda")
    wide[:, :, ::2] = anc
    anc_nc = wide[:, :, ::2]
    assert not anc_nc.is_contiguous()
    got = llama_attn.attention(q, k, v, D ** -0.5, sb=sb, anc=anc_nc, nr=nr)
    want = llama_attn.reference(q.float(), k.float(), v.float(), D ** -0.5, sb=sb, anc=anc[None], nr=nr)
    assert torch.allclose(got.float(), want.float(), atol=3e-2)


# ---- SF-M-03.6: the TPU backend's config and loader; strix and sliding windows ------------------------------------

def _write_llama(d, **kw):
    d.mkdir(parents=True, exist_ok=True)
    cfg = dict(model_type="llama", num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=4,
               num_key_value_heads=2, head_dim=8, max_position_embeddings=4096, hidden_act="silu", vocab_size=64)
    cfg.update(kw)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


@pytest.mark.parametrize("extra", [{"hidden_act": "gelu"}], ids=["gelu"])
def test_sf_m_03_6__tpu_model_config_refuses_what_its_forward_does_not_run(tmp_path, extra):
    """tpu.model_config refuses a non-SiLU activation, which tpu.forward does not run."""
    d = _write_llama(tmp_path / "m", **extra)
    with pytest.raises(ValueError):
        tpu.model_config(d)


def test_sf_m_03_6__transformers_llama_ignores_a_sliding_window():
    """The reason a sliding window is not refused: transformers' Llama gives the same logits with and without
    sliding_window in its config (2 tokens here, over 12), so a backend that ignores it answers as transformers."""
    torch.manual_seed(0)
    cfg = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               num_hidden_layers=2, vocab_size=64, max_position_embeddings=64)
    a = LlamaForCausalLM(LlamaConfig(**cfg)).eval()
    b = LlamaForCausalLM(LlamaConfig(**{**cfg, "sliding_window": 2})).eval()
    b.load_state_dict(a.state_dict())
    ids = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(a(ids).logits, b(ids).logits)


def test_sf_m_03_6__tpu_takes_a_sliding_window_as_transformers_llama_does(tmp_path):
    """tpu.model_config takes a Llama config with sliding_window, which transformers' Llama ignores too."""
    tpu.model_config(_write_llama(tmp_path / "m", sliding_window=1024))


def test_sf_m_03_6__tpu_load_params_reads_the_index_not_every_safetensors_file(tmp_path, monkeypatch):
    """tpu.load_params reads the files the index lists, not an auxiliary U8 safetensors file beside them."""
    # JAX and ml_dtypes are stand-ins (float32 weights); the U8 file sits beside model.safetensors and its index.
    from safetensors.numpy import save_file
    d = _write_llama(tmp_path / "m")
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(**json.loads((d / "config.json").read_text()))).eval()
    weights = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
    save_file(weights, str(d / "model.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors"
                                                                               for k in weights}}))
    save_file({"codes": np.zeros((4, 4), dtype=np.uint8)}, str(d / "w4a16-cache.safetensors"))
    jax = types.ModuleType("jax")
    jax.device_put = lambda tree, device=None: tree
    mld = types.ModuleType("ml_dtypes")
    mld.bfloat16 = np.float16
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "ml_dtypes", mld)
    c, params = tpu.load_params(d, dtype="float32")
    assert params["layers"]["wqkv"].shape == (1, 32, 64)


def test_sf_m_03_6__strix_takes_a_sliding_window_as_transformers_llama_does(strix):
    """StrixHaloFastBackend.unsupported() takes a Llama config with sliding_window, which transformers' Llama ignores
    too."""
    cfg = _llama_cfg().to_dict()
    assert strix.StrixHaloFastBackend.unsupported(SimpleNamespace(**cfg)) == []
    assert strix.StrixHaloFastBackend.unsupported(SimpleNamespace(**{**cfg, "sliding_window": 4096})) == []


# ---- SF-L-01: Strix offsets, div_rn, shape checks -----------------------------------------------------------------

class _Launches:
    """Stand-in for a Triton kernel: records its launches, runs nothing."""

    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        return lambda *a, **k: self.grids.append(grid)


def test_sf_l_01_1__strix_ffn_launch_past_2_pow_31_elements_is_refused_on_the_host(strix, monkeypatch):
    """The Strix FFN kernel computes element offsets in 32 bits: 2^20 + 1 rows x 2048 columns put the last row at
    2^31 (the first shape that wraps; at 2^20 rows the last element is 2^31 - 1, which fits). That launch must be
    refused before it runs, or run with 64-bit offsets (the ROCm test below); 2^20 rows still launch. Host code only:
    meta tensors, the kernel a recorder."""
    k = _Launches()
    monkeypatch.setattr(strix, "_swiglu_mm", k)
    be = strix.StrixHaloFastBackend.__new__(strix.StrixHaloFastBackend)
    meta = lambda *shape: torch.empty(*shape, device="meta", dtype=torch.bfloat16)  # noqa: E731
    w, b = meta(2048, 64), meta(2048)
    with pytest.raises(ValueError, match="32 bits"):
        be._ffn_in(meta(2 ** 20 + 1, 64), w, b, w, b)
    assert k.grids == [], "the launch that wraps its offsets ran"
    be._ffn_in(meta(2 ** 20, 64), w, b, w, b)
    assert len(k.grids) == 1


@ROCM
def test_sf_l_01_1__strix_ffn_rows_times_width_past_2_pow_31(strix):
    """The Strix FFN kernel over 2^20 + 1 rows x 2048 columns (the last row at element 2^31, the first shape whose
    32-bit offsets wrap) gets the last row right, or refuses the launch with the reason."""
    B = strix.StrixHaloFastBackend
    M, K, N = 2 ** 20 + 1, 64, 2048
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    wg, wu = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 8 for _ in range(2))
    bg, bu = (torch.zeros(N, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    try:
        o = B.__new__(B)._ffn_in(x, wg, bg, wu, bu)
    except ValueError as e:
        assert "32 bits" in str(e)
        return
    xl = x[-1:].float()
    g, u = (xl @ wg.float().t()).bfloat16().float(), (xl @ wu.float().t()).bfloat16().float()
    ref = (torch.nn.functional.silu(g).bfloat16().float() * u)
    assert torch.allclose(o[-1:].float(), ref, atol=3e-2, rtol=2e-2)


@CUDA
def test_sf_l_01_2__gemma_gelu_mul_rowfp8_rounds_y_over_scale():
    """The fused GELU * up + row-FP8 kernel rounds y / scale as the CPU path does, not y * (1 / scale)."""
    # gate 16 (GELU(16) = 16), up [51, 0.298828125 * 2^k]: scale 816 / 448 and y / scale = 0.1640625 * 2^k, e4m3 ties that
    # round to even (0.15625 * 2^k) while y * fl(1 / scale) lies just above them (0.171875 * 2^k).
    from basal import varloop_kernels as vk
    ups = [51.0] + [0.298828125 * 2.0 ** k for k in range(-7, 8)]
    gu = torch.tensor([[16.0] * len(ups) + ups], dtype=torch.bfloat16)
    q_cpu, s_cpu = vk.gemma_gelu_mul_rowfp8(gu)
    y = 16.0 * torch.tensor(ups)
    assert float(s_cpu[0]) == float(torch.tensor(816.0) / 448.0)
    assert not torch.equal((y * (1.0 / s_cpu[0])).to(torch.float8_e4m3fn).view(torch.uint8), q_cpu[0].view(torch.uint8))
    q, s = vk.gemma_gelu_mul_rowfp8(gu.cuda())
    assert torch.equal(q.cpu().view(torch.uint8), q_cpu.view(torch.uint8))


@CUDA
@pytest.mark.parametrize("which", ["qkv", "kv", "q"])
def test_sf_l_01_3__llama_rope_ops_refuse_a_mismatched_width(which):
    """llama_kernels' fused RoPE ops refuse a qkv / kv / q width other than the heads times D."""
    B, L, H, Hkv, D = 1, 4, 4, 2, 64
    cos = torch.ones(1, L, D, device="cuda")
    sin = torch.zeros(1, L, D, device="cuda")
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        if which == "qkv":
            llama_kernels.qkv_rope(torch.randn(B, L, (H + 2 * Hkv) * D - 64, device="cuda"), cos, sin, H, Hkv, D)
        elif which == "kv":
            llama_kernels.kv_rope(torch.randn(B, L, 2 * Hkv * D - 64, device="cuda"), cos, sin, Hkv, D)
        else:
            llama_kernels.q_rope(torch.randn(B, L, H * D - 64, device="cuda"), cos, sin, H, D)
        torch.cuda.synchronize()


@pytest.mark.parametrize("o, n", [(64, 128), (128, 64)])
def test_sf_l_01_3__block_linear_part_refuses_a_cut_inside_a_scale_block(o, n):
    """BlockLinear.part refuses a cut inside a 128-row scale block of a 256 x 256 block-FP8 layer."""
    lin = torch.nn.Linear(256, 256)
    f = fp8block.BlockFP8Linear.of(lin)
    assert blockquant.BLOCK == 128
    with pytest.raises((AssertionError, ValueError)):
        f.part(o, n)
