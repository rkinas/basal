"""Acceptance tests, written from the review's description alone: basal-serve --lanes (GraphBackend.lane) and the MoE
experts' reduction (varloop_kernels.grouped_moe_forward / grouped_moe_forward_fp8) under --deterministic."""
import itertools
import threading
from types import SimpleNamespace

import pytest
import torch

from basal import varloop_kernels as vk
from basal.engine import GraphBackend

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class LaneEngine(GraphBackend):
    """The graph engine's lane state without a model or CUDA graphs."""

    def __init__(self, dev="cpu", varloop_graph=None):
        self.model, self.dev, self._wrows, self.graphs = None, torch.device(dev), {}, {}
        self.varloop_graph, self.llama = varloop_graph, None


@pytest.fixture(scope="module")
def looped_gemma(tmp_path_factory):
    """A tiny looped Gemma 4 MoE (VarLoopGemma4Graph, Coda-Lens early exit) on CPU, and one batch for it."""
    from basal.readout import CodeReadout
    from basal.varloop_graph import VarLoopGemma4Graph
    from tests.test_varloop import _save_varloop_gemma4_files
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path_factory.mktemp("vl"), n_layers=8, awaken=True)
    vg = VarLoopGemma4Graph(model, md, num_passes=2, exit_tau=0.5)
    toks = [[3, 6, 9, 12, 15, 18, 30, 31, 32], [3, 6, 9, 12, 15, 18, 50, 51]]
    width = max(map(len, toks))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in toks])
    ro = torch.tensor([[len(s) - 1] for s in toks], dtype=torch.long)
    readout = CodeReadout(model.get_output_embeddings(), softcap=vg.softcap)
    return vg, (ids, ro, readout, [[4, 14, 24]] * len(toks))


def cpu_lanes(monkeypatch):
    """lane() on a CPU-only machine: the CUDA objects it makes are stand-ins, and its key / value buffers are not
    allocated (the backend under test says dev "cuda", a descriptor only)."""
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 0))
    handles = itertools.count(1)  # (a distinct handle per stream, as CUDA gives)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: SimpleNamespace(cuda_stream=next(handles), device=a))
    monkeypatch.setattr(GraphBackend, "_kv_buffers", lambda self: None)


# --- C-03: --lanes ---

@needs_cuda
@pytest.mark.xfail(strict=True, reason="SF-C-03.1: not fixed: lane() still takes its streams from torch's stream pool")
def test_sf_c_03_1__lane_streams_are_not_drawn_from_torchs_stream_pool(monkeypatch):
    """--lanes: a lane's capture and replay streams (and the first lane's replay stream) must be streams of their own,
    never handles of torch's 32-stream round-robin pool that the other lanes' captures and eager work draw from."""
    pool = {torch.cuda.Stream().cuda_stream for _ in range(96)}  # (every handle torch's pool hands out)
    monkeypatch.setattr(GraphBackend, "_kv_buffers", lambda self: None)
    monkeypatch.setattr(GraphBackend, "warm", lambda self: None)
    be = LaneEngine("cuda")
    new = be.lane()
    handles = [new._capture_stream.cuda_stream, new.stream.cuda_stream, be.stream.cuda_stream]
    assert len(set(handles)) == 3
    assert not set(handles) & pool, "a lane stream is one of torch's pool streams"


def _lane_warm_check(be):
    warmed = []

    def warm(self):
        warmed.append(self)
        raise RuntimeError("operation not permitted when stream is capturing")  # (a looped Gemma 4 forward's .item())
    return warmed, warm


def test_sf_c_03_2__a_lane_of_a_looped_gemma_backend_is_not_warmed_up(monkeypatch, looped_gemma):
    """GraphBackend.__init__ skips warm() for a looped Gemma 4 model (varloop_graph set, llama None); lane() must not
    call it either (its captures crash on the looped model's host syncs): the lane is made without warm-up, or refused
    with a clear error."""
    cpu_lanes(monkeypatch)
    be = LaneEngine("cuda", varloop_graph=looped_gemma[0])
    warmed, warm = _lane_warm_check(be)
    monkeypatch.setattr(GraphBackend, "warm", warm)
    try:
        new = be.lane()
    except (ValueError, SystemExit) as e:  # (refused before any capture)
        assert "warm" not in str(e)
    else:
        assert new is not be and new.varloop_graph is not None
    assert warmed == [], "lane() warmed up (captured) a looped Gemma 4 backend"


@needs_cuda
def test_sf_c_03_2__cuda_lane_of_a_looped_gemma_backend_is_not_warmed_up(monkeypatch, looped_gemma):
    """The same on a CUDA GPU (real streams and graph pools)."""
    monkeypatch.setattr(GraphBackend, "_kv_buffers", lambda self: None)
    be = LaneEngine("cuda", varloop_graph=looped_gemma[0])
    warmed, warm = _lane_warm_check(be)
    monkeypatch.setattr(GraphBackend, "warm", warm)
    try:
        be.lane()
    except (ValueError, SystemExit) as e:
        assert "warm" not in str(e)
    assert warmed == []


class _ReadThenMeet(dict):
    """A looped model's exit counters where reading "calls" waits (up to 0.5 s) for a second reader, as two lanes do
    when their threads run the same `exit_totals["calls"] += 1` at once: both then write back the same value."""

    def __init__(self, *a, meet):
        super().__init__(*a)
        self.meet = meet

    def __getitem__(self, k):
        v = super().__getitem__(k)
        if k == "calls":
            try:
                self.meet.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
        return v


def test_sf_c_03_3__lanes_running_at_once_lose_no_exit_counts(monkeypatch, looped_gemma):
    """Two lanes of one looped model run their early-exit forwards at the same time, 4 calls each: the exit counters
    (summed over the distinct graph objects the lanes hold) must count all 8 calls; a shared dict updated without a
    lock loses the increments that overlap."""
    vg, (ids, ro, readout, lids) = looped_gemma
    vg.exit_totals = _ReadThenMeet({"exited": 0, "deep": 0, "calls": 0}, meet=threading.Barrier(2))
    cpu_lanes(monkeypatch)
    monkeypatch.setattr(GraphBackend, "warm", lambda self: None)  # (C-03.2 is tested above)
    be = LaneEngine("cuda", varloop_graph=vg)
    lanes = [be, be.lane()]
    errors = []

    def run(lane):
        try:
            for _ in range(4):
                lane.varloop_graph.forward_with_exit(ids, ro, readout, lids, tau=0.5)
        except BaseException as e:  # (reported below)
            errors.append(e)
    threads = [threading.Thread(target=run, args=(lane,)) for lane in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors, errors
    graphs = {id(lane.varloop_graph): lane.varloop_graph for lane in lanes}
    assert sum(g.exit_totals.get("calls") for g in graphs.values()) == 8


def test_sf_c_03_3__one_eager_looped_model_run_from_two_threads_loses_no_exit_counts(tmp_path):
    """One eager looped model (VarLoopForward) run from two threads at once, 4 early-exit calls each: exit_totals must
    count all 8 calls and every row of each, and each thread gets the one-thread answers; counters updated without a
    lock lose the increments that overlap."""
    from basal.varloop import VarLoopForward
    from tests.test_varloop import _save_varloop_llama
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    vf = VarLoopForward(model, md, num_passes=3)
    seqs = [[3, 8, 13, 5, 6, 7], [3, 8, 99, 100], [3, 40, 41, 42, 43], [12, 13]]
    lids = [[10, 20, 30, 40]] * len(seqs)
    want = vf.forward_batch(seqs, lids, num_passes=3, exit_tau=0.5)[1]
    assert vf.last_exit_stats is not None  # (the early-exit path ran)
    vf.exit_totals = _ReadThenMeet({"exited": 0, "deep": 0, "calls": 0}, meet=threading.Barrier(2))
    got, errors = [], []

    def run():
        try:
            for _ in range(4):
                got.append(vf.forward_batch(seqs, lids, num_passes=3, exit_tau=0.5)[1])
        except BaseException as e:  # (reported below)
            errors.append(e)
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert len(got) == 8 and all(p == want for p in got)
    tot = dict(vf.exit_totals)
    assert (tot["calls"], tot["exited"] + tot["deep"]) == (8, 8 * len(seqs)), tot


# --- C-04: the MoE reduction under --deterministic ---

def _moe(device, dtype, M=37, D=64, inter=32, E=16, K=4):
    torch.manual_seed(3)
    x = torch.randn(M, D).to(device, dtype)
    idx = torch.stack([torch.randperm(E)[:K] for _ in range(M)]).to(device)
    w = torch.softmax(torch.randn(M, K), -1).to(device, dtype)
    experts = SimpleNamespace(gate_up_proj=(torch.randn(E, 2 * inter, D) * 0.1).to(device, dtype),
                              down_proj=(torch.randn(E, D, inter) * 0.1).to(device, dtype))
    return x, idx, w, experts


def _deterministic(fn):
    was, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        return fn()
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn)


@needs_cuda
def test_sf_c_04_1__cuda_moe_paths_run_under_deterministic():
    """--deterministic on CUDA (bf16, 128 experts, K = 8): grouped_moe_forward and grouped_moe_forward_fp8 (their
    grouped GEMM paths where the GPU has them) must run under torch.use_deterministic_algorithms(True) and give the
    same bits on every call."""
    torch.manual_seed(99)
    M, D, inter, E, K = 45, 256, 128, 128, 8
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
    gu = torch.randn(E, 2 * inter, D, device="cuda", dtype=torch.bfloat16) * 0.05
    dn = torch.randn(E, D, inter, device="cuda", dtype=torch.bfloat16) * 0.05
    w, idx = torch.topk(torch.softmax(torch.randn(M, E, device="cuda"), -1), k=K, dim=-1)
    w = (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
    fp8 = vk.FP8Experts.of(SimpleNamespace(gate_up_proj=gu, down_proj=dn))
    for fn in (lambda: vk.grouped_moe_forward(x, idx, w, gu, dn), lambda: vk.grouped_moe_forward_fp8(x, idx, w, fp8)):
        first = _deterministic(fn)
        for _ in range(5):
            assert torch.equal(_deterministic(fn), first)


def test_sf_c_04_2__fp8_moe_fallback_on_cpu_under_deterministic_equals_the_loop():
    """grouped_moe_forward_fp8's fallback on the CPU under torch.use_deterministic_algorithms(True): it runs and
    equals its result without it."""
    x, idx, w, experts = _moe("cpu", torch.bfloat16)
    fp8 = vk.FP8Experts.of(experts)
    assert torch.equal(_deterministic(lambda: vk.grouped_moe_forward_fp8(x, idx, w, fp8)),
                       vk.grouped_moe_forward_fp8(x, idx, w, fp8))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the Apple GPU (MPS)")
def test_sf_c_04_2__fp8_moe_fallback_on_the_apple_gpu_under_deterministic():
    """The fallback on the Apple GPU under --deterministic, where index_add_ raises: it must run. Skipped while torch
    cannot hold FP8 tensors on MPS (the fallback cannot run there at all); the test runs once torch can."""
    x, idx, w, experts = _moe("mps", torch.bfloat16)
    try:
        fp8 = vk.FP8Experts.of(experts)
    except (RuntimeError, TypeError) as e:
        pytest.skip(f"FP8 tensors on MPS: {e}")
    free = vk.grouped_moe_forward_fp8(x, idx, w, fp8)
    assert torch.equal(_deterministic(lambda: vk.grouped_moe_forward_fp8(x, idx, w, fp8)), free)


@needs_cuda
def test_sf_c_04_2__fp8_moe_fallback_on_cuda_under_deterministic():
    """The fallback on CUDA (float32 activations take it on any GPU) under --deterministic: it runs and gives the bits
    it gives without --deterministic."""
    x, idx, w, experts = _moe("cuda", torch.float32)
    fp8 = vk.FP8Experts.of(experts)
    free = vk.grouped_moe_forward_fp8(x, idx, w, fp8)
    assert torch.equal(_deterministic(lambda: vk.grouped_moe_forward_fp8(x, idx, w, fp8)), free)


@needs_cuda
def test_sf_c_04_3__cuda_bf16_moe_reduction_is_bit_identical_without_deterministic():
    """Without --deterministic, the K = 8 expert outputs of a token are still summed in a fixed order: 20 runs of the
    bf16 grouped path (many tokens, 128 experts) give the same bits."""
    torch.manual_seed(5)
    M, D, inter, E, K = 512, 256, 128, 128, 8
    x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
    gu = torch.randn(E, 2 * inter, D, device="cuda", dtype=torch.bfloat16) * 0.05
    dn = torch.randn(E, D, inter, device="cuda", dtype=torch.bfloat16) * 0.05
    w, idx = torch.topk(torch.softmax(torch.randn(M, E, device="cuda"), -1), k=K, dim=-1)
    w = (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
    fp8 = vk.FP8Experts.of(SimpleNamespace(gate_up_proj=gu, down_proj=dn))
    for fn in (lambda: vk.grouped_moe_forward(x, idx, w, gu, dn), lambda: vk.grouped_moe_forward_fp8(x, idx, w, fp8)):
        first = fn()
        for _ in range(20):
            assert torch.equal(fn(), first)
