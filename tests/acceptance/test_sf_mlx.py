"""Acceptance tests for the Apple Silicon (MLX / Metal) findings of the third 3.0.5 review: the shared-prefix attention
path of --mlx-forward metal, empty prompts, the load-time memory of the Metal forward, the launch grids of the layer
kernels, the state cache under --mlx-forward metal, the attention kernels' guards and --strict-calibration. Each test
is written from the reviewer's scenario; skipped where MLX is not installed."""
import json
import re
import sys

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")

from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import llama  # noqa: E402

from basal import mlx_attn_kernels as ma  # noqa: E402
from basal import mlx_kernels as mk  # noqa: E402
from basal import mlx_metal  # noqa: E402
from basal.mlx_metal import MLXMetalForward  # noqa: E402
from tests.test_mlx_metal import _stub, _tiny_llama  # noqa: E402


class _Launched(Exception):
    """A kernel was launched (or a forward ran) where the code should have refused its inputs first."""


def _mlx_llama(H=16, Hkv=2, D=128, layers=2, inter=None, qk_scale=1.0, dtype=None):
    """A random mlx-lm Llama decoder (no checkpoint on disk); q / k projections scaled by qk_scale (sharper attention)."""
    args = llama.ModelArgs(model_type="llama", hidden_size=H * D, num_hidden_layers=layers,
                           intermediate_size=inter or 2 * H * D, num_attention_heads=H, rms_norm_eps=1e-5,
                           vocab_size=64, head_dim=D, num_key_value_heads=Hkv, rope_theta=1e6,
                           tie_word_embeddings=False)
    mx.random.seed(0)
    m = llama.Model(args)
    if qk_scale != 1.0:
        for layer in m.model.layers:
            layer.self_attn.q_proj.weight = layer.self_attn.q_proj.weight * qk_scale
            layer.self_attn.k_proj.weight = layer.self_attn.k_proj.weight * qk_scale
    m.set_dtype(dtype or mx.bfloat16)
    mx.eval(m.parameters())
    return m


def _attention_fp32(q, k, v, pk, pv, scale, B, S, H, Hkv, D):
    """Exact fp32 attention of B suffix rows [T, H, D] (causal among their own S tokens) over a shared prefix
    pk / pv [1, Hkv, P, D] -> [T, H * D]."""
    P = pk.shape[2]
    f32 = mx.float32
    qf = q.reshape(B, S, H, D).transpose(0, 2, 1, 3).astype(f32)
    kc = k.reshape(B, S, Hkv, D).transpose(0, 2, 1, 3).astype(f32)
    vc = v.reshape(B, S, Hkv, D).transpose(0, 2, 1, 3).astype(f32)
    ka = mx.concatenate([mx.broadcast_to(pk.astype(f32), (B, Hkv, P, D)), kc], axis=2)
    va = mx.concatenate([mx.broadcast_to(pv.astype(f32), (B, Hkv, P, D)), vc], axis=2)
    ka, va = mx.repeat(ka, H // Hkv, axis=1), mx.repeat(va, H // Hkv, axis=1)
    s = (qf @ ka.transpose(0, 1, 3, 2)) * scale
    i, j = mx.arange(S)[:, None] + P, mx.arange(P + S)[None]
    s = mx.where(j <= i, s, -mx.inf)
    return (mx.softmax(s, axis=-1) @ va).transpose(0, 2, 1, 3).reshape(B * S, H * D)


# ---- SF-C-01: shared-prefix suffix rows of B=16, S=6 must not take MLX's BF16 small-query attention -----------------

def test_sf_c_01__suffix_rows_b16_s6_take_the_zero_copy_past_kv_kernel(monkeypatch):
    """B=16 suffix rows of S=6 over a shared prefix take the zero-copy past_kv_attn kernel, not bf16 SDPA."""
    m = _mlx_llama()
    fwd = MLXMetalForward.build(m)
    B, S, P = 16, 6, 4096
    past = fwd.prefix(mx.random.randint(0, 64, (1, P), key=mx.random.key(1)))
    ids = mx.random.randint(0, 64, (B, S), key=mx.random.key(2))
    zero_copy, small_q = [], []
    orig_pk, orig_sdpa = ma.past_kv_attn, mlx_metal.scaled_dot_product_attention

    def pk_spy(q, *a, **kw):
        zero_copy.append(tuple(q.shape))
        return orig_pk(q, *a, **kw)

    def sdpa_spy(q, k, v, *a, **kw):
        # MLX's vector kernel: a bf16 query length <= 8 with more than 32 query rows per key head
        if q.dtype == mx.bfloat16 and q.shape[2] <= 8 and q.shape[2] * q.shape[1] // k.shape[1] > 32:
            small_q.append(tuple(q.shape))
        return orig_sdpa(q, k, v, *a, **kw)

    monkeypatch.setattr(ma, "past_kv_attn", pk_spy)
    monkeypatch.setattr(mlx_metal, "scaled_dot_product_attention", sdpa_spy)
    mx.eval(fwd.hidden(ids, mx.full((B, 1), S - 1, dtype=mx.int32), past=past))
    assert small_q == []
    assert zero_copy == [(B, S, 16, 128)] * (len(m.model.layers) - 1)


def test_sf_c_01__suffix_rows_b16_s6_attention_stays_within_a_bf16_ulp(monkeypatch):
    """Layer-0 attention of B=16, S=6 suffix rows stays within one bf16 ulp of fp32 attention."""
    m = _mlx_llama(qk_scale=4.0)
    fwd = MLXMetalForward.build(m)
    B, S, P = 16, 6, 4096
    past = fwd.prefix(mx.random.randint(0, 64, (1, P), key=mx.random.key(1)))
    ids = mx.random.randint(0, 64, (B, S), key=mx.random.key(2))
    rec = {}
    orig_rope = mk.qkv_rope

    def rope_spy(*a, **kw):
        out = orig_rope(*a, **kw)
        rec.setdefault("qkv", out)  # layer 0's q / k / v [T, heads, D]
        return out

    ly = fwd.layers[0]
    inner = ly.o_proj

    class _ORec:  # layer 0's attention output, as its o projection reads it
        bias, is_q = inner.bias, inner.is_q

        def __call__(self, x):
            rec.setdefault("o", x)
            return inner(x)

    monkeypatch.setattr(mlx_metal.mk, "qkv_rope", rope_spy)
    monkeypatch.setattr(ly, "o_proj", _ORec())
    mx.eval(fwd.hidden(ids, mx.full((B, 1), S - 1, dtype=mx.int32), past=past))
    q, k, v = rec["qkv"]
    ref = _attention_fp32(q, k, v, *past[0], ly.scale, B, S, ly.H, ly.Hkv, ly.D)
    err = mx.max(mx.abs(rec["o"].astype(mx.float32) - ref)).item()
    ulp = mx.max(mx.abs(ref)).item() * 2.0 ** -7  # one bf16 ulp at the largest output
    assert err <= ulp, f"attention error {err:.4f} > one bf16 ulp {ulp:.4f}"


# ---- SF-H-12.1: empty prompts ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_llama")
    _tiny_llama(d, H=4, Hkv=2, D=64)
    return d


@pytest.mark.parametrize("forward", ["mlx-lm", "basal"])
def test_sf_h_12_1__empty_prompt_is_refused_not_read_from_padding(tiny_dir, forward):
    """An empty prompt next to a real one is refused with ValueError, not read from a padding position."""
    be = _stub(tiny_dir, forward=forward)
    with pytest.raises(ValueError):
        be.run([[], [5, 6, 7]], [[10, 11], [10, 11]])


@pytest.mark.parametrize("forward", ["mlx-lm", "basal"])
def test_sf_h_12_1__empty_prompt_in_a_group_is_refused_clearly(tiny_dir, forward):
    """A group holding an empty prompt is refused by the backend's own ValueError, not an MLX gather error."""
    be = _stub(tiny_dir, forward=forward)
    with pytest.raises(ValueError) as e:
        be.run_shared([([[1, 2, 3], [1, 2]], [[10, 11], [10, 11]]), ([[]], [[10, 11]])])
    assert "[gather]" not in str(e.value)


def test_sf_h_12_1__empty_prompt_never_reaches_the_metal_kernels(tiny_dir, monkeypatch):
    """--mlx-forward metal refuses an empty prompt with ValueError before any Metal forward runs."""
    be = _stub(tiny_dir, forward="metal")
    assert be._metal

    def launched(*a, **kw):
        raise _Launched("a Metal forward ran on an empty prompt")

    for name in ("hidden", "hidden_flat", "prefix"):
        monkeypatch.setattr(be.fwd, name, launched)
    with pytest.raises(ValueError):
        be.run([[], [5, 6, 7]], [[10, 11], [10, 11]])
    with pytest.raises(ValueError):
        be.run_shared([([[1, 2, 3], []], [[10, 11], [10, 11]])])


# ---- SF-H-12.2: load-time memory of MLXMetalForward ---------------------------------------------------------------

def test_sf_h_12_2__building_the_metal_forward_holds_one_layer_of_merged_copies_at_most():
    """Building MLXMetalForward peaks at most two layers' merged projections above the loaded weights."""
    import gc
    m = _mlx_llama(H=8, Hkv=2, D=64, layers=8, inter=2048)
    weights = sum(v.nbytes for _, v in tree_flatten(m.parameters()))
    a, f = m.model.layers[0].self_attn, m.model.layers[0].mlp
    per_layer = sum(x.weight.nbytes for x in (a.q_proj, a.k_proj, a.v_proj, f.gate_proj, f.up_proj))
    gc.collect()
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    fwd = MLXMetalForward.build(m)
    assert fwd is not None
    over = mx.get_peak_memory() - before
    assert over <= 2 * per_layer, (f"peak {over / 2**20:.1f} MiB above the loaded weights ({weights / 2**20:.1f} MiB); "
                                   f"one layer's merged projections are {per_layer / 2**20:.1f} MiB")


# ---- SF-H-12.3: launch grids of swiglu / swiglu_sep / add_rmsnorm -------------------------------------------------

class _GridRecorder:
    """Stands in for a compiled Metal kernel: records the launch grid and returns lazy outputs (nothing is evaluated,
    so shapes of billions of elements cost no memory)."""

    def __init__(self):
        self.grids = []

    def __call__(self, *, grid, output_shapes, output_dtypes, **kw):
        self.grids.append(tuple(grid))
        return [mx.zeros(s, dtype=d) for s, d in zip(output_shapes, output_dtypes)]


INT32_MAX = 2 ** 31 - 1


@pytest.mark.parametrize("which", ["swiglu", "swiglu_sep"])
def test_sf_h_12_3__swiglu_grid_fits_int32_at_rows_times_i_2_pow_31(monkeypatch, which):
    """swiglu / swiglu_sep over rows * I = 2^31 outputs launch no grid dimension past int32."""
    rec = _GridRecorder()
    rows, inter = 2 ** 19, 4096
    if which == "swiglu":
        monkeypatch.setattr(mk, "_swiglu_kernel", lambda: rec)
        mk.swiglu(mx.zeros((rows, 2 * inter), dtype=mx.bfloat16))
    else:
        monkeypatch.setattr(mk, "_swiglu_sep_kernel", lambda: rec)
        g = mx.zeros((rows, inter), dtype=mx.bfloat16)
        mk.swiglu_sep(g, g)
    assert rec.grids and all(max(g) <= INT32_MAX for g in rec.grids), rec.grids


def test_sf_h_12_3__add_rmsnorm_grid_fits_int32_at_2_pow_23_rows(monkeypatch):
    """add_rmsnorm over 2^23 rows launches no grid dimension past int32."""
    rec = _GridRecorder()
    monkeypatch.setattr(mk, "_add_rmsnorm_kernel", lambda: rec)
    h = mx.zeros((2 ** 23, 64), dtype=mx.bfloat16)
    mk.add_rmsnorm(h, h, mx.ones((64,), dtype=mx.bfloat16), 1e-5)
    assert rec.grids and all(max(g) <= INT32_MAX for g in rec.grids), rec.grids


# ---- SF-M-01: --mlx-forward metal and the state cache --------------------------------------------------------------

def test_sf_m_01__metal_state_cache_keeps_one_entry_per_state_on_q8(tmp_path):
    """--mlx-forward metal on q8 keeps one state-cache entry per state and computes the state once (the reviewer's
    remedy, which the author chose): groups of 2, 2 and 1 rows share the state the first group cached."""
    _tiny_llama(tmp_path, H=12, Hkv=2, D=64)
    be = _stub(tmp_path, quant="q8", forward="metal", state_cache_gb=0.25)
    assert be._metal
    state = list(range(10, 50)) * 2
    cut = len(state)
    roots = []
    orig_prefix = be.fwd.prefix

    def prefix_spy(ids, past=None):
        if past is None and int(ids.shape[1]) >= cut:
            roots.append(int(ids.shape[1]))  # a forward over the whole state from position 0
        return orig_prefix(ids, past=past)

    be.fwd.prefix = prefix_spy
    for g in (([state + [5, 6, 10, 11], state + [5, 6, 11, 10]], [[10, 11], [10, 11]], cut),
              ([state + [7, 8, 9, 3, 4, 10, 11, 12, 13], state + [7, 8, 9, 3, 4, 10, 11, 12, 14]],
               [[10, 11], [10, 11]], cut),
              ([state + list(range(1, 16))], [[10, 11]], cut)):
        be.run_shared([g])
    assert len(be.state_cache.entries) == 1
    assert len(roots) == 1, f"the state was computed from scratch {len(roots)} times"


# ---- SF-M-02.1: Metal attention kernels ----------------------------------------------------------------------------

def _rand(shape, key, amp=1.0, positive=False):
    x = mx.random.normal(shape, key=mx.random.key(key)) * amp
    return (mx.abs(x) + 0.1 if positive else x).astype(mx.bfloat16)


def _softmax_ref(q, k, v, scale, valid):
    """fp32 attention of q [H, D] over keys k / v [L, Hkv, D] where valid [L]; -> [H, D]."""
    H, Hkv = q.shape[0], k.shape[1]
    kk = mx.repeat(k.astype(mx.float32), H // Hkv, axis=1).transpose(1, 0, 2)  # [H, L, D]
    vv = mx.repeat(v.astype(mx.float32), H // Hkv, axis=1).transpose(1, 0, 2)
    s = (kk @ q.astype(mx.float32)[:, :, None])[..., 0] * scale  # [H, L]
    s = mx.where(valid[None], s, -mx.inf)
    return (mx.softmax(s, axis=-1)[:, None, :] @ vv)[:, 0]


def test_sf_m_02_1__past_kv_attn_skips_a_minus_inf_score_instead_of_nan():
    """past_kv_attn with a -inf first-key score stays finite and equals attention over the other keys."""
    B, S, H, Hkv, D, P = 1, 2, 4, 2, 64, 16
    q = _rand((B, S, H, D), 1, positive=True)
    k, v = _rand((B, S, Hkv, D), 2), _rand((B, S, Hkv, D), 3)
    pk, pv = _rand((1, Hkv, P, D), 4), _rand((1, Hkv, P, D), 5)
    pk[:, :, 0, :] = -mx.inf
    out = ma.past_kv_attn(q, k, v, pk, pv, D ** -0.5)
    assert mx.all(mx.isfinite(out.astype(mx.float32))).item()
    keys = mx.concatenate([pk[0].transpose(1, 0, 2), k[0]], axis=0)  # [P + S, Hkv, D]
    vals = mx.concatenate([pv[0].transpose(1, 0, 2), v[0]], axis=0)
    for s in range(S):
        valid = (mx.arange(P + S) > 0) & (mx.arange(P + S) <= P + s)
        ref = _softmax_ref(q[0, s], keys, vals, D ** -0.5, valid)
        assert mx.max(mx.abs(out[0, s].astype(mx.float32) - ref)).item() < 2e-2


def test_sf_m_02_1__past_kv_readout_attn_skips_a_minus_inf_score_instead_of_nan():
    """past_kv_readout_attn with a -inf first-key score stays finite and equals attention over the other keys."""
    B, S, H, Hkv, D, P = 2, 3, 4, 2, 64, 40
    q = _rand((B, H, D), 6, positive=True)
    k, v = _rand((B, S, Hkv, D), 7), _rand((B, S, Hkv, D), 8)
    pk, pv = _rand((1, Hkv, P, D), 9), _rand((1, Hkv, P, D), 10)
    pk[:, :, 0, :] = -mx.inf
    ro = mx.array([S - 1, 1], dtype=mx.int32)
    out = ma.past_kv_readout_attn(q, k, v, pk, pv, ro, D ** -0.5)
    assert mx.all(mx.isfinite(out.astype(mx.float32))).item()
    for b in range(B):
        keys = mx.concatenate([pk[0].transpose(1, 0, 2), k[b]], axis=0)
        vals = mx.concatenate([pv[0].transpose(1, 0, 2), v[b]], axis=0)
        n = P + int(ro[b].item()) + 1
        valid = (mx.arange(P + S) > 0) & (mx.arange(P + S) < n)
        assert mx.max(mx.abs(out[b].astype(mx.float32) - _softmax_ref(q[b], keys, vals, D ** -0.5, valid))).item() < 2e-2


def test_sf_m_02_1__readout_attn_skips_a_minus_inf_score_instead_of_nan():
    """readout_attn with a -inf first-key score stays finite and equals attention over the other keys."""
    T, H, Hkv, D = 20, 4, 2, 64
    q = _rand((1, H, D), 11, positive=True)
    k, v = _rand((T, Hkv, D), 12), _rand((T, Hkv, D), 13)
    k[0] = -mx.inf
    zeros = mx.zeros((T,), dtype=mx.int32)
    out = ma.readout_attn(q, k, v, mx.array([T - 1], dtype=mx.int32), zeros, zeros, D ** -0.5)
    assert mx.all(mx.isfinite(out.astype(mx.float32))).item()
    valid = mx.arange(T) > 0
    assert mx.max(mx.abs(out[0].astype(mx.float32) - _softmax_ref(q[0], k, v, D ** -0.5, valid))).item() < 2e-2


def _refuse_launch(monkeypatch, *names):
    def kernel():
        def launch(**kw):
            raise _Launched("the Metal kernel was launched with shapes its wrapper should refuse")
        return launch
    for n in names:
        monkeypatch.setattr(ma, n, kernel)


@pytest.mark.parametrize("case", ["past_k_batch_2", "head_size_48", "heads_6_over_4"])
def test_sf_m_02_1__past_kv_attn_refuses_shapes_its_kernel_cannot_read(monkeypatch, case):
    """past_kv_attn refuses shapes its kernel cannot read (past_k batch 2, head size 48, 6 heads over 4)."""
    _refuse_launch(monkeypatch, "_past_kv_attn_kernel")
    B, S, H, Hkv, D, P = 1, 2, 4, 2, 64, 8
    if case == "head_size_48":
        D = 48
    if case == "heads_6_over_4":
        H, Hkv = 6, 4
    pb = 2 if case == "past_k_batch_2" else 1
    q, k = mx.zeros((B, S, H, D), dtype=mx.bfloat16), mx.zeros((B, S, Hkv, D), dtype=mx.bfloat16)
    pk = mx.zeros((pb, Hkv, P, D), dtype=mx.bfloat16)
    with pytest.raises((AssertionError, ValueError)):
        ma.past_kv_attn(q, k, k, pk, pk, 0.125)


@pytest.mark.parametrize("case", ["past_k_batch_2", "head_size_48", "heads_6_over_4"])
def test_sf_m_02_1__past_kv_readout_attn_refuses_shapes_its_kernel_cannot_read(monkeypatch, case):
    """past_kv_readout_attn refuses shapes its kernel cannot read (past_k batch 2, head size 48, 6 heads over 4)."""
    _refuse_launch(monkeypatch, "_past_kv_readout_splitk_kernel", "_readout_reduce_kernel")
    B, S, H, Hkv, D, P = 1, 2, 4, 2, 64, 8
    if case == "head_size_48":
        D = 48
    if case == "heads_6_over_4":
        H, Hkv = 6, 4
    pb = 2 if case == "past_k_batch_2" else 1
    q, k = mx.zeros((B, H, D), dtype=mx.bfloat16), mx.zeros((B, S, Hkv, D), dtype=mx.bfloat16)
    pk = mx.zeros((pb, Hkv, P, D), dtype=mx.bfloat16)
    with pytest.raises((AssertionError, ValueError)):
        ma.past_kv_readout_attn(q, k, k, pk, pk, mx.array([S - 1], dtype=mx.int32), 0.125)


_OFFSET_SOURCES = ("_FLAT_SOAM_ATTN_SRC", "_READOUT_SPLITK_SRC", "_SUFFIX_SOAM_SRC", "_PAST_KV_ATTN_SRC",
                   "_PAST_KV_READOUT_SPLITK_SRC")


_DEVICE_OFFSETS = ("q_base", "kv_base", "kv_off", "out_base", "pk_head_base", "off")


@pytest.mark.parametrize("name", _OFFSET_SOURCES)
def test_sf_m_02_1__attention_kernel_offsets_times_d_are_64_bit(name):
    """The Metal attention kernels compute offsets times D in 64 bits, not as 32-bit uint."""
    src = getattr(ma, name)
    narrow = re.findall(r"\buint\s+(?:%s)\s*=\s*[^;]*\*\s*D\b[^;]*;" % "|".join(_DEVICE_OFFSETS), src)
    narrow += re.findall(r"\[\s*out_idx\s*\*\s*D\b", src)  # out_idx is a uint index
    narrow += re.findall(r"\[\s*\(\s*\w+\s*\*\s*H\w*\s*\+\s*\w+\s*\)\s*\*\s*D\b", src)  # [(qi * H + hq) * D + d]
    assert narrow == [], f"{name}: 32-bit offsets {narrow}"


# ---- SF-M-02.2: MLXMetalForward.build / hidden guards -------------------------------------------------------------

def test_sf_m_02_2__build_refuses_or_serves_correctly_a_qqlinear_projection():
    """build refuses an nn.QQLinear projection, or serves it with the decoder's own hidden states."""
    H, Hkv, D = 4, 2, 64
    m = _mlx_llama(H=H, Hkv=Hkv, D=D, layers=2, dtype=mx.float32)
    a = m.model.layers[0].self_attn
    a.q_proj = nn.QQLinear(H * D, H * D)
    mx.eval(m.parameters())
    fwd = MLXMetalForward.build(m)
    if fwd is None:
        return
    ids = mx.array([[1, 2, 3, 4, 5, 6]])
    want = m.model(ids)[:, -1].astype(mx.float32)
    got = fwd.hidden(ids, mx.array([[5]]))[:, 0].astype(mx.float32)
    assert mx.max(mx.abs(got - want)).item() <= 1e-3 * mx.max(mx.abs(want)).item()  # float32 model


def test_sf_m_02_2__hidden_refuses_a_readout_count_other_than_the_rows():
    """MLXMetalForward.hidden refuses a readout array whose row count differs from the prompt rows."""
    m = _mlx_llama(H=4, Hkv=2, D=64, layers=2, dtype=mx.float32)
    fwd = MLXMetalForward.build(m)
    ids = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    with pytest.raises((NotImplementedError, ValueError, AssertionError)):
        mx.eval(fwd.hidden(ids, mx.array([[3]])))


# ---- SF-M-02.3: --strict-calibration under --mlx-forward metal ----------------------------------------------------

def test_sf_m_02_3__strict_calibration_refuses_the_plain_mlx_file_under_metal(tmp_path, monkeypatch):
    """--strict-calibration refuses the plain-MLX calibration file under --mlx-forward metal."""
    import basal.server as server_module
    from tests.test_server import Tok

    md = tmp_path / "m"
    md.mkdir()
    cal = {"engine": "mlx", "temperature_per_prim": {"choice": 1.04, "noul": 1.56, "score": 1.33},
           "thresholds": {"0.05": {"confidence": 0.76}}}
    (md / "CALIBRATION.mlx.json").write_text(json.dumps(cal), encoding="utf-8")

    class MetalStub:
        _metal = True
        policies = {}

        def __init__(self, *a, **kw):
            self.tok = Tok()

    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: md)
    monkeypatch.setattr(server_module, "MLXBackend", MetalStub)
    monkeypatch.setattr(sys, "platform", "darwin")
    args = server_module.parser().parse_args(["--mode", "mlx", "--mlx-forward", "metal", "--model", "m",
                                              "--strict-calibration"])
    with pytest.raises(SystemExit, match="strict-calibration"):
        server_module.Server(args)
