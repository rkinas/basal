"""Acceptance tests for minor engine findings of the 3.0.5 review: the MPS cache release of media requests, the K/V
buffer of a looped Gemma 4 model, the VarLoop contrast step and two-way sliding layers, the Riccati step under graph
capture, re-entrant kernel builds, the bounds guard of the Gemma 4 RMSNorm kernel and NaN in the fused FP8
quantisation kernels.

Each test is written from the reviewer's scenario; the CUDA / Triton ones are skipped without a GPU."""
from __future__ import annotations

import copy
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch

from basal import attn512
from basal import varloop_graph as vg
from basal import varloop_kernels as vk
from basal.engine import EagerBackend, GraphBackend
from basal.readout import CodeReadout
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

CUDA = torch.cuda.is_available()
LIDS = [20, 121]


# -- MK-L14: run_media gives the MPS allocator's cache back also when a forward raises -------------------------------
def _media_backend(g4):
    """An EagerBackend with just what run_media reads: a processor that gives three tokens and a forward that raises."""
    be = EagerBackend.__new__(EagerBackend)
    be.lock, be.media_lock = threading.Lock(), threading.Lock()
    be.tok = SimpleNamespace(apply_chat_template=lambda msgs, **_: "text")
    be.prefill = ""
    be.proc = lambda **_: {"input_ids": torch.tensor([[5, 6, 7]])}
    be.model = SimpleNamespace(dtype=torch.float32)
    be.dev = torch.device("cpu")
    be.g4 = g4

    def fail(*_, **__):
        raise RuntimeError("forward failed")
    be._forward = fail
    if g4 is not None:
        g4.media_features = lambda enc: None
        g4.hidden = fail
    return be


@pytest.mark.parametrize("gemma4", [False, True], ids=["transformers forward", "gemma4 forward"])
def test_mk_l14__run_media_releases_the_mps_cache_when_the_forward_raises(gemma4):
    be = _media_backend(SimpleNamespace() if gemma4 else None)
    calls = []
    be._mps_release = lambda: calls.append(1)
    with pytest.raises(RuntimeError, match="forward failed"):
        be.run_media([[{"role": "user", "content": "hi"}]], [LIDS], images=None, audio=None, max_soft_tokens=0)
    assert calls, "run_media did not release the MPS cache after a forward that raised (run() does, in finally)"


# -- MK-L15: the K/V buffer of a looped Gemma 4 model is sized by the Gemma 4 rule -----------------------------------
def _graph_backend(**kw):
    be = GraphBackend.__new__(GraphBackend)
    be.dev, be.graph_memory, be.shared = torch.device("cpu"), None, True
    for k, v in kw.items():
        setattr(be, k, v)
    return be


def test_mk_l15__looped_gemma4_kv_buffer_holds_the_gemma4_token_count_on_the_default_grid():
    """_fit_grid sizes a looped Gemma 4 model's grid by the Gemma 4 rule; its K/V buffer must follow the same rule:
    max(TOKEN_BUDGET, PLAIN_LENS[-1]) = 12,288 tokens on the default grid, not the Llama rule's 16,384."""
    gemma = SimpleNamespace(kv_shapes=[(1, 1)], host_tables=False, lm=SimpleNamespace(
        embed_tokens=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32))))
    plain = _graph_backend(gemma=gemma)
    plain._alloc_kv()
    looped = _graph_backend(varloop_graph=SimpleNamespace(kv_shapes=[(1, 1)], dtype=torch.float32))
    looped._alloc_kv()
    assert plain._kv[0][0].numel() == 12288
    assert looped._kv[0][0].numel() == 12288, (
        f"looped Gemma 4 K/V buffer holds {looped._kv[0][0].numel()} tokens, Gemma 4 rule gives 12,288")


# -- MK-L16 / MK-L17: the tiny dense two-way looped Gemma 4 with WorkSet v2 -------------------------------------------
@pytest.fixture(scope="module")
def cortex(tmp_path_factory):
    """A dense, two-way tiny looped Gemma 4 (8 layers, sliding / full alternating, window 4) with a V6 controller (so
    WorkSet v2 is on) and a core gate that sends every row to the deeper passes."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path_factory.mktemp("cortex"), n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False  # (WorkSet runs on dense models only)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    return md, model


def _rows(*lens):
    g = torch.Generator().manual_seed(411)
    return [torch.randint(1, 100, (n,), generator=g).tolist() for n in lens]


def _batch(rows):
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    last = torch.tensor([len(r) - 1 for r in rows])
    return ids, last[:, None], last


def _forward_and_exit_probs(g, model, rows):
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    ids, ro, twl = _batch(rows)
    _, p_exit, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * len(rows), twl=twl)
    h = g.forward(ids, ro=ro, twl=twl)[:, 0]
    rw, ci, pm = readout.rows([LIDS] * len(rows))
    return CodeReadout.probs_of(readout.logits(h, rw), ci, pm), p_exit, passes


def test_mk_l16__contrast_step_is_the_same_in_forward_and_forward_with_exit(cortex, monkeypatch):
    """WorkSet v2, contrast omega > 0, T = 3, every row taking every pass, the core gate deciding who exits: forward and
    forward_with_exit must apply the contrast step to the same tokens. Where the gate decides, the early-exit forward
    also scales the step by (1 - p_gate), as --varloop-contrast-omega's help says; that scale is taken out here (the
    step is applied unscaled on both paths), so only the token sets are compared."""
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    real = vg.vl.apply_loopcd_hidden
    monkeypatch.setattr(vg.vl, "apply_loopcd_hidden", lambda *a, p_gate=None, **k: real(*a, **k))
    md, model = cortex
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=True, contrast_omega=0.5)
    assert g.rt_cfg.workset and g.rt_cfg.workset_v2 and g.exit_tau is not None
    p_fwd, p_exit, passes = _forward_and_exit_probs(g, model, _rows(540, 632))
    assert passes.tolist() == [3, 3] and g.last_exit_stats["mode"] == "core_gate_workset"
    diff = float((p_fwd - p_exit).abs().max())
    assert diff <= 1e-5, f"forward and forward_with_exit differ by {diff:.4f} with the contrast step on"


def test_mk_l16__contrast_step_is_the_same_without_an_exit_tau(cortex):
    """The same with the exit tau off (the pass-1 guard's working set, the gate deciding nothing): no scale on either
    path, so the two forwards must agree as they are."""
    md, model = cortex
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, exit_tau="off", merge=True, contrast_omega=0.5)
    assert g.exit_tau is None
    p_fwd, p_exit, passes = _forward_and_exit_probs(g, model, _rows(540, 632))
    assert passes.tolist() == [3, 3] and g.last_exit_stats["mode"] == "workset_guard"
    diff = float((p_fwd - p_exit).abs().max())
    assert diff <= 1e-5, f"forward and forward_with_exit differ by {diff:.4f} with the contrast step on"


def test_mk_l17__sliding_layer_in_bidir_layers_is_refused_or_read_one_way(cortex):
    """A sliding layer named in bidir_layers (layer 2 here): either refused when the engine is built, or read the same
    way by the dense-mask path (a short row alone) and the mask-free WorkSet path (the same row beside a longer one,
    all its tokens selected), which agree to rounding without it."""
    md, model = cortex
    bidir = [1, 2, 3, 5, 7]  # the full-attention layers 1, 3, 5, 7 and the sliding layer 2
    try:
        g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, bidir_layers=bidir)
    except (ValueError, SystemExit):
        return  # refused at init: the layout is never served
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    short, long_row = _rows(300, 632)
    ids, ro, twl = _batch([short])
    _, alone, _ = g.forward_with_exit(ids, ro, readout, [LIDS], twl=twl)
    assert g.last_exit_stats["mode"] == "core_gate"
    ids, ro, twl = _batch([short, long_row])
    _, beside, _ = g.forward_with_exit(ids, ro, readout, [LIDS] * 2, twl=twl)
    assert g.last_exit_stats["mode"] == "core_gate_workset"
    diff = float((beside[0] - alone[0]).abs().max())
    assert diff <= 1e-5, f"the sliding two-way layer is read differently by the two paths (answers differ by {diff:.4f})"


# -- MK-L18: the Riccati step reads nothing back to the host ----------------------------------------------------------
def _riccati_inputs(device="cpu", capped=True):
    g = torch.Generator().manual_seed(0)
    h_prev = torch.randn(2, 3, 64, generator=g) * 10
    d_prev = torch.randn(2, 3, 64, generator=g)
    step = torch.randn(2, 3, 64, generator=g)
    step[0] *= 0.01                   # row 0: a small step, under the cap
    step[1] *= 100 if capped else 0.01  # row 1: over rho * |d_prev| when capped
    return tuple(x.to(device) for x in (h_prev + step, h_prev, d_prev))


def test_mk_l18__riccati_step_has_no_host_sync_or_data_dependent_branch():
    """GraphBackend captures this step (VARLOOP_RICCATI_RHO > 0, T >= 3): it must not read a value back (.item()) nor
    branch on it. Meta tensors hold no data, so any such read raises."""
    out, d = vg._riccati_step(*_riccati_inputs("meta"), rho=0.5)
    assert out.shape == (2, 3, 64) and d.shape == (2, 3, 64)


@pytest.mark.skipif(not CUDA, reason="needs CUDA (graph capture)")
def test_mk_l18__riccati_step_captured_in_a_cuda_graph_follows_its_inputs():
    """Captured with every row under the cap, replayed with one row over it: the replay matches the eager step."""
    h, p, d = (x.clone() for x in _riccati_inputs("cuda", capped=False))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        vg._riccati_step(h, p, d, rho=0.5)  # warm-up
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(graph):
        out, _ = vg._riccati_step(h, p, d, rho=0.5)
    for dst, src in zip((h, p, d), _riccati_inputs("cuda", capped=True)):
        dst.copy_(src)
    graph.replay()
    want, _ = vg._riccati_step(*_riccati_inputs("cuda", capped=True), rho=0.5)
    torch.testing.assert_close(out, want)


# -- MK-L19: prepare() is re-entrant and a failed build keeps its own error --------------------------------------------
@pytest.fixture
def restore_module_state():
    """Puts back every module-level value of the kernel modules after the test (a stubbed build may leave state)."""
    mods = (vk, attn512)
    saved = []
    for m in mods:
        snap = {k: (v, copy.copy(v) if isinstance(v, (list, dict, set)) else None) for k, v in vars(m).items()}
        saved.append((m, snap))
        for attr in ("_OPS", "_KERNEL", "_BUILD_ERROR"):
            val = getattr(m, attr, None)
            if isinstance(val, list):
                val.clear()
    yield
    for m, snap in saved:
        for k in [k for k in vars(m) if k not in snap]:
            delattr(m, k)
        for k, (v, contents) in snap.items():
            if contents is not None:
                if isinstance(v, list):
                    v[:] = contents
                else:
                    v.clear()
                    v.update(contents)
            setattr(m, k, v)


def _cuda_and_triton(monkeypatch):
    """varloop_kernels.prepare builds only on a CUDA machine with Triton: both are made to look present."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if "triton" not in sys.modules:
        try:
            import triton  # noqa: F401
        except ImportError:
            monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))


def _failing_build():
    """As the real build: the ops it registered before failing stay registered, so building again raises "already
    registered" (torch.library) instead of the first error."""
    state = {"registered": False}

    def build():
        if state["registered"]:
            raise RuntimeError("Tried to register an operator (basal::op) with the same name and overload name "
                               "multiple times: already registered")
        state["registered"] = True
        raise RuntimeError("original build error: ptxas failed")
    return build


def _error_chain(e):
    out = []
    while e is not None and len(out) < 10:
        out.append(str(e))
        e = e.__cause__ or e.__context__
    return " | ".join(out)


@pytest.mark.parametrize("module", ["varloop_kernels", "attn512"])
def test_mk_l19__a_failed_build_keeps_its_own_error_on_later_calls(module, monkeypatch, restore_module_state):
    mod = {"varloop_kernels": vk, "attn512": attn512}[module]
    _cuda_and_triton(monkeypatch)
    monkeypatch.setattr(mod, "_build", _failing_build())
    with pytest.raises(RuntimeError, match="original build error"):
        mod.prepare()
    try:
        mod.prepare()
    except Exception as e:  # noqa: BLE001
        chain = _error_chain(e)
        assert "original build error" in chain, f"the second prepare() hides the build error: {chain}"


@pytest.mark.parametrize("module", ["varloop_kernels", "attn512"])
def test_mk_l19__concurrent_prepare_builds_the_ops_once(module, monkeypatch, restore_module_state):
    mod = {"varloop_kernels": vk, "attn512": attn512}[module]
    _cuda_and_triton(monkeypatch)
    builds = []

    def slow_build():
        builds.append(1)
        time.sleep(0.3)
        return (lambda *a: None,) if mod is vk else (lambda *a: None)
    monkeypatch.setattr(mod, "_build", slow_build)
    errors = []

    def call():
        try:
            mod.prepare()
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors, errors
    assert len(builds) == 1, f"prepare() built the ops {len(builds)} times from two threads"


# -- MK-L20: gemma4_rms refuses a weight it would read past -----------------------------------------------------------
class _CudaLike(torch.Tensor):
    """A CPU tensor that reports is_cuda: the wrappers check their operands before the op runs."""
    @property
    def is_cuda(self):
        return True


def test_mk_l20__gemma4_rms_refuses_a_weight_shorter_than_the_rows(monkeypatch):
    monkeypatch.setattr(vk, "prepare", lambda: True)
    x = torch.randn(4, 64).as_subclass(_CudaLike)
    with pytest.raises(ValueError):
        vk.gemma4_rms(x, torch.ones(32).as_subclass(_CudaLike), 1e-6)


# -- MK-L21: the fused FP8 quantisation kernels keep NaN ---------------------------------------------------------------
@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
def test_mk_l21__fused_fp8_quantisation_keeps_nan_as_the_reference_does():
    pytest.importorskip("triton")
    from basal import llama_kernels as lk
    torch.manual_seed(0)
    xs = torch.tensor(0.05, device="cuda")
    gu = torch.randn(4, 2 * 256, device="cuda", dtype=torch.bfloat16)
    gu[1, 3] = float("nan")       # a gate
    gu[2, 256 + 7] = float("nan")  # an up
    got = lk.swiglu_fp8(gu, xs).float()
    g, u = gu.float().cpu().chunk(2, -1)
    want = (torch.nn.functional.silu(g) * u / xs.cpu()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    assert torch.equal(got.isnan().cpu(), want.isnan()), "swiglu_fp8 turned a NaN activation into a finite code"
    h = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    h[2, 5] = float("nan")
    w = torch.ones(256, device="cuda", dtype=torch.bfloat16)
    _, q = lk.add_rmsnorm_fp8(h, None, w, 1e-6, xs)
    _, q_ref = lk.add_rmsnorm_fp8(h.cpu(), None, w.cpu(), 1e-6, xs.cpu())
    assert torch.equal(q.float().isnan().cpu(), q_ref.float().isnan()), "add_rmsnorm_fp8 lost a NaN"
    qb, sb = lk.swiglu_fp8_block(gu)
    assert qb.float()[1].isnan().any() or sb[1].isnan().any(), "swiglu_fp8_block lost a NaN"
