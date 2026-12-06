"""Acceptance tests for the round-1 review findings GB-01 .. GB-18 (the CUDA graph engine, the Llama graph and its
attention, the quantisation helpers and the state-cache identity), written from the reviewers' scenarios.

Each test reproduces a reviewer's scenario on the CPU where it can run here (stub engines over tiny models, as the
repository's own tests build them) and checks the behaviour the review asks for: the right answer, or a clear refusal,
never a silent wrong path. Scenarios that only a CUDA GPU can run are CUDA tests, skipped without one."""
import json
import threading
import types
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from basal import engine, state_disk
from basal.engine import GraphBackend
from tests import test_varloop as tv
from tests.test_llama_graph import _continue_cpu_backend, make_bielik

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
_STATE_SIGNATURE = state_disk.state_signature


class _BaseModelUsed(Exception):
    """The transformers base model (the forward without the loop) was reached."""


class _BaseModelSpy:
    """Stands in for model.model: any use of it means the engine ran the plain transformers forward."""

    def __getattr__(self, name):
        raise _BaseModelUsed(name)

    def __call__(self, *a, **k):
        raise _BaseModelUsed("call")


class _Outer:
    """model of a stub GraphBackend: the real parameters (masks read their dtype), the spy as model.model."""

    def __init__(self, real):
        self._real, self.model, self.config = real, _BaseModelSpy(), real.config

    def parameters(self):
        return self._real.parameters()


def _looped_gemma(tmp_path, seed=81):
    from basal import varloop_graph as vg
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g", n_layers=8, D=64, awaken=True, seed=seed)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert not g.uses_v6v7_operating_point  # a looped Gemma 4 outside the V6/V7 serving policy: sharing stays on
    return md, model, g


def _looped_gemma_backend(model, g):
    """A CPU GraphBackend over a looped Gemma 4 graph as _varloop_graph_init leaves it (gemma and llama None)."""
    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=True)
    be.model, be.varloop_graph, be.gemma, be.llama, be.lean = _Outer(model), g, None, None, None
    be.flex, be.pb, be.two_way, be.state_cache, be.prefix = False, None, None, None, False
    be.fwd, be.fwd_sfx = g.forward, g.forward_suffix
    be.kv_shapes = list(g.kv_shapes)
    be.tok = SimpleNamespace(pad_token_id=0)
    be.PLAIN_LENS = be.LENS = (4,)
    be.SUFFIX_LENS, be.TREE_ROWS, be.BATCHES = (4,), (1,), (1,)
    be.SUFFIX, be.one_forward, be.CHUNK = 32, 1 << 30, 4
    return be


def _dense_suffix_mask(P, S):
    m = torch.zeros(1, 1, S, P + S)
    m[..., P:] = torch.triu(torch.full((S, S), float("-inf")), 1)
    return m


def _dispatch_or_refuse(call, want):
    """call() must give the looped forward's result `want`, or refuse clearly; never run the base model."""
    try:
        got = call()
    except _BaseModelUsed as e:
        pytest.fail(f"the transformers base model ran without the loop ({e})")
    except (NotImplementedError, ValueError, RuntimeError) as e:  # a clear refusal is acceptable
        assert str(e), "a refusal without a reason"
        return
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


# -- GB-01: looped Gemma 4 falls through to the base model -------------------------------------------------------------
def test_r1_gb_01__forward_dispatch_on_looped_gemma_never_runs_the_base_model(tmp_path):
    """_forward and _forward_suffix of a GraphBackend over VarLoopGemma4Graph (gemma and llama both None): each runs
    the looped forward (or refuses), never self.model.model, the base model without the loop."""
    _, model, g = _looped_gemma(tmp_path)
    be = _looped_gemma_backend(model, g)
    root, sfx = [5, 12, 23, 7, 9, 14], [3, 21, 8]
    P, S = len(root), len(sfx)
    ids = torch.tensor([root + sfx])
    _dispatch_or_refuse(lambda: be._forward(ids), g.forward(ids, compiled=False))
    kv = [(torch.zeros(1, H, P, D), torch.zeros(1, H, P, D)) for H, D in g.kv_shapes]
    g.forward(torch.tensor([root]), kv=kv, compiled=False)
    mask, pos = _dense_suffix_mask(P, S), torch.arange(P, P + S)[None]
    want = g.forward_suffix(torch.tensor([sfx]), mask, pos, kv, compiled=False)
    _dispatch_or_refuse(lambda: be._forward_suffix(torch.tensor([sfx]), mask, pos, kv), want)


def test_r1_gb_01__shared_root_beyond_the_largest_graph_reads_the_loop(tmp_path):
    """The reviewer's reach: a branched unit whose root is longer than PLAIN_LENS[-1] runs pass 1 through _forward.
    Its readouts must equal the looped forward of each whole prompt (or the engine must refuse), not the base model."""
    _, model, g = _looped_gemma(tmp_path)
    be = _looped_gemma_backend(model, g)
    root = [5, 12, 23, 7, 9, 14, 3, 21]
    prompts = [root + [31, 42], root + [11, 17, 19]]
    pack = GraphBackend._pack(prompts)
    try:
        out = be._tree_hidden([pack], [0])
    except _BaseModelUsed as e:
        pytest.fail(f"pass 1 ran the transformers base model without the loop ({e})")
    except (NotImplementedError, ValueError) as e:
        assert str(e)
        return
    for j, p in enumerate(prompts):
        want = g.forward(torch.tensor([p]), compiled=False)[0, -1]
        assert torch.allclose(out[j], want, atol=1e-4), (j, (out[j] - want).abs().max())


def test_r1_gb_01__long_lane_on_looped_gemma_never_runs_the_base_model(tmp_path):
    """The long lane (run_long, one decoder layer at a time through _forward_layered) on a looped Gemma 4: it answers
    with the loop or refuses clearly; it must not run the transformers base model."""
    _, model, g = _looped_gemma(tmp_path)
    be = _looped_gemma_backend(model, g)
    be.TOKEN_BUDGET, be.SHARE_SPLIT_ROOTS, be.llama_flat, be.stream = 1024, False, False, None
    be.encode = lambda ps: [list(p) for p in ps]
    prompt = [5, 12, 23, 7, 9, 14, 3, 21, 8]
    try:
        be.run_long([([prompt], [[10, 11]])])
    except _BaseModelUsed as e:
        pytest.fail(f"the long lane ran the transformers base model without the loop ({e})")
    except (NotImplementedError, ValueError, SystemExit) as e:
        assert str(e)


# -- GB-02: the long lane and the cascade with LlamaGraph ---------------------------------------------------------------
def test_r1_gb_02__long_lane_branched_unit_with_llama_graph(tmp_path):
    """--llama-graph on, a branched unit on the long lane: _long_hidden's pass 2 gives LlamaGraph a TreeMask (it takes
    no dense mask) and every readout equals one forward of its own prompt."""
    m = make_bielik("mini")
    be = _continue_cpu_backend(m)
    be.CHUNK = 4
    root = [1, 5, 9, 12, 3, 7]
    prompts = [root + [10, 11, 20], root + [10, 11, 21, 22], root + [30, 31]]
    with torch.no_grad():
        refs = [m.model(input_ids=torch.tensor([p])).last_hidden_state[0, -1] for p in prompts]
    out = be._long_hidden(GraphBackend._pack(prompts))
    for j, ref in enumerate(refs):
        assert torch.allclose(out[j], ref, atol=1e-5), (j, (out[j] - ref).abs().max())


def test_r1_gb_02__cascade_is_refused_for_llama_graph(monkeypatch):
    """_cascade_why must object when LlamaGraph (or a looped Llama graph, which is self.llama too) serves: the cascade
    runs the transformers forward, which drops basal_prefix / basal_tree there. On a CUDA build where torch's varlen
    attention runs, it returned None (cascade allowed)."""
    from transformers import LlamaConfig
    monkeypatch.setattr(engine, "torch_varlen_available", lambda dtype: None)
    be = GraphBackend.__new__(GraphBackend)
    be.dev, be.gemma, be.lean, be.varloop_graph = torch.device("cuda"), None, None, None
    be.llama = object()  # LlamaGraph (or VarLoopLlamaGraph) in use
    emb = SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16))
    be.model = SimpleNamespace(config=LlamaConfig(), model=SimpleNamespace(embed_tokens=emb))
    assert be._cascade_why is not None


# -- GB-03: the disk state signature -----------------------------------------------------------------------------------
class _Signed(Exception):
    """Raised by the recording state_signature: GraphBackend.__init__ stops once its disk signature is known."""


def _disk_signature(monkeypatch, model_dir, tmp_path, **kw):
    """The --state-cache-dir signature GraphBackend.__init__ builds for model_dir with options kw: __init__ runs on the
    CPU (no CUDA: .cuda() is the identity, no tokenizer files: a stub) until it asks state_disk.state_signature."""
    got = []

    def recording(md, options, device=None):
        got.append(_STATE_SIGNATURE(md, options, None))
        raise _Signed

    monkeypatch.setattr(state_disk, "state_signature", recording)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>", pad_token_id=0)
    monkeypatch.setattr(engine, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tok))
    with pytest.raises(_Signed):
        GraphBackend(str(model_dir), dtype="float32", state_cache_gb=1, state_cache_dir=str(tmp_path / "states"),
                     warm=False, **kw)
    return got[0]


def test_r1_gb_03__varloop_json_change_changes_the_disk_signature(monkeypatch, tmp_path):
    """The reviewer's scenario: a one-way looped Llama, only varloop.json's rms_eps changed to 0.001 (the cached keys
    and values differ by up to 0.21): the disk signature must change, so the old files are not continued."""
    md, *_ = tv._save_varloop_llama(tmp_path, n_layers=4)
    before = _disk_signature(monkeypatch, md, tmp_path)
    cfg = json.loads((md / "varloop.json").read_text())
    cfg["rms_eps"] = 0.001
    (md / "varloop.json").write_text(json.dumps(cfg))
    assert _disk_signature(monkeypatch, md, tmp_path) != before


@pytest.mark.parametrize("name", ["varloop.json", "pass2_lora.json", "core_gate_head.json"])
def test_r1_gb_03__weights_identity_covers_the_loop_side_files(tmp_path, name):
    """weights_identity binds disk entries to the files that shape the cached tensors: a looped checkpoint's JSON side
    files (the loop configuration, the pass-2 LoRA's and the core gate head's settings) are part of it."""
    md, *_ = tv._save_varloop_llama(tmp_path, n_layers=4)
    f = md / name
    if not f.exists():
        f.write_text(json.dumps({"rank": 4, "alpha": 8.0}))
    before = state_disk.weights_identity(md)
    f.write_text(f.read_text().replace("}", ', "x": 1}', 1))
    assert state_disk.weights_identity(md) != before


def _plain_llama(path):
    """A tiny one-way Llama with a head size LlamaGraph's Triton attention takes (16)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=256, pad_token_id=0)
    LlamaForCausalLM(cfg).eval().save_pretrained(path)
    return path


def test_r1_gb_03__llama_graph_choice_changes_the_disk_signature(monkeypatch, tmp_path):
    """--llama-graph on stores keys / values in its own layout; a restart with the other choice must not read them."""
    _plain_llama(tmp_path / "plain")
    on = _disk_signature(monkeypatch, tmp_path / "plain", tmp_path, llama_graph="on")
    off = _disk_signature(monkeypatch, tmp_path / "plain", tmp_path, llama_graph="off")
    assert on != off


def test_r1_gb_03__loop_settings_change_the_disk_signature(monkeypatch, tmp_path):
    """The resolved loop settings (here the pass count) change the cached keys and values: part of the signature."""
    md, *_ = tv._save_varloop_llama(tmp_path, n_layers=4)
    assert _disk_signature(monkeypatch, md, tmp_path, varloop_passes=2) != \
        _disk_signature(monkeypatch, md, tmp_path, varloop_passes=3)


def test_r1_gb_03__fp8_accumulation_changes_the_disk_signature(monkeypatch, tmp_path):
    """--fp8-accum fast / full (engine.FP8_FAST_ACCUM) changes the FP8 GEMMs' sums: part of the signature."""
    _plain_llama(tmp_path / "plain")
    engine.FP8_FAST_ACCUM[0] = True  # (the conftest restores the process-wide value after the test)
    fast = _disk_signature(monkeypatch, tmp_path / "plain", tmp_path, llama_graph="on")
    engine.FP8_FAST_ACCUM[0] = False
    full = _disk_signature(monkeypatch, tmp_path / "plain", tmp_path, llama_graph="on")
    assert fast != full


# -- GB-04: pass-2 padding positions near the context limit -------------------------------------------------------------
def _near_limit_unit(max_pos):
    """A branched unit whose prompts end 12 tokens before max_position_embeddings (check_context accepts them): pass
    2 pads its rows to a multiple of 32, past the RoPE table if padding takes positions after the last token."""
    g = torch.Generator().manual_seed(5)
    root = torch.randint(3, 60, (max_pos - 16,), generator=g).tolist()
    return [root + [10, 11, 12, 13], root + [20, 21, 22]]


def test_r1_gb_04__pass2_near_the_context_limit_with_llama_graph():
    """--llama-graph on, two passes (a root beyond the largest graph): prompts within the padding distance of the
    context limit answer as one forward each; no IndexError (CPU) / device-side assert (CUDA) from the RoPE table."""
    m = make_bielik("mini")
    be = _continue_cpu_backend(m)
    be.SUFFIX, be.prefix, be.state_cache = 32, False, None
    prompts = _near_limit_unit(m.config.max_position_embeddings)
    with torch.no_grad():
        refs = [m.model(input_ids=torch.tensor([p])).last_hidden_state[0, -1] for p in prompts]
    out = be._tree_hidden([GraphBackend._pack(prompts)], [0])
    for j, ref in enumerate(refs):
        assert torch.allclose(out[j], ref, atol=1e-4), (j, (out[j] - ref).abs().max())


def test_r1_gb_04__pass2_near_the_context_limit_with_a_looped_llama_graph(tmp_path):
    """The same on a looped Llama (VarLoopLlamaGraph, its own RoPE table): the readouts equal its forward of each whole
    prompt."""
    from basal.varloop_graph import VarLoopLlamaGraph
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4)
    lg = VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True)
    be = _continue_cpu_backend(model)
    be.llama, be.varloop_graph, be.kv_shapes = lg, lg, list(lg.kv_shapes)
    be.fwd, be.fwd_sfx = lg.forward, lg.forward_suffix
    be.SUFFIX, be.prefix, be.state_cache = 32, False, None
    prompts = _near_limit_unit(model.config.max_position_embeddings)
    out = be._tree_hidden([GraphBackend._pack(prompts)], [0])
    for j, p in enumerate(prompts):
        want = lg.forward(torch.tensor([p]), ro=torch.tensor([[len(p) - 1]]), compiled=False)[0, 0]
        assert torch.allclose(out[j], want, atol=1e-4), (j, (out[j] - want).abs().max())


# -- GB-05: --lanes N ----------------------------------------------------------------------------------------------------
def test_r1_gb_05__gated_deltanet_backend_refuses_lanes():
    """GDNGraphBackend inherits GraphBackend.lane(); its recurrent state buffers would be shared by the lanes' threads.
    Asked for a lane (as basal-serve's --lanes does, or a library caller), it refuses with a reason naming the model
    kind, before any CUDA work. (A CUDA device is pretended: lane() checks the device type first.)"""
    from basal.gdn_graph import GDNGraphBackend
    be = GDNGraphBackend.__new__(GDNGraphBackend)
    be.dev = torch.device("cuda")
    with pytest.raises((ValueError, SystemExit, NotImplementedError),
                       match=r"(?i)gated|deltanet|qwen|recurrent|gdn"):
        be.lane()


@CUDA
def test_r1_gb_05__a_lane_captures_its_first_gemm_on_its_own_stream():
    """A lane captures on its own capture stream; cuBLAS must be ready on that stream before its first capture (the
    review: warmed on the side stream instead, so a lane's first capture of a GEMM failed). The capture of a GEMM that
    has never run on the lane's stream succeeds and replays the eager product."""
    class Engine(GraphBackend):
        def __init__(self):
            self.model, self.dev, self._wrows, self.graphs = None, torch.device("cuda"), {}, {}

    base = Engine()
    base.pool = torch.cuda.graph_pool_handle()
    lane = base._lane_copy()
    lane.pool, lane._capture_stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
    w = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16) / 64
    x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
    g = lane._capture(("p", 16, 4096), lambda t: t @ w.t(), x)
    g[0].replay()
    torch.cuda.synchronize()
    assert torch.equal(g[-1], x @ w.t())


# -- GB-06: --quant-load cpu ---------------------------------------------------------------------------------------------
def _gemma4_config_dir(md):
    """config.json of a Gemma 4 text model next to a looped fixture's files (graph_options reads only metadata)."""
    types_ = ["sliding_attention", "full_attention"] * 4
    text = dict(model_type="gemma4_text", hidden_size=64, intermediate_size=64, num_hidden_layers=8,
                num_attention_heads=4, num_key_value_heads=2, head_dim=16, layer_types=types_, sliding_window=4,
                max_position_embeddings=256, vocab_size=128)
    (md / "config.json").write_text(json.dumps(dict(model_type="gemma4", architectures=["Gemma4ForCausalLM"],
                                                    text_config=text)))
    return md


def test_r1_gb_06__quant_load_cpu_on_a_looped_gemma_is_refused_or_kept_on_the_host(monkeypatch, tmp_path):
    """--quant-load cpu promises the bf16 weights stay in host memory and are quantised layer by layer; a looped Gemma
    4 moved the whole model to the GPU first. Preflight (graph_options, before any weights) must refuse the
    combination, as the review proposes, unless the engine keeps the promise."""
    monkeypatch.setattr(engine, "fp8_refused", lambda: None)  # (a capable GPU)
    md, _, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g", n_layers=8, D=64)
    _gemma4_config_dir(md)
    with pytest.raises(ValueError, match="quant-load"):
        engine.graph_options(str(md), quant="fp8", fp8_scaling="block", quant_load="cpu")


def test_r1_gb_06__llama_graph_nvfp4_quant_load_cpu_is_refused(monkeypatch, tmp_path):
    """--llama-graph on --mode nvfp4 --quant-load cpu: LlamaGraph's NVFP4 quantisation ran before the weights reached
    the GPU and crashed at start-up. Preflight refuses it (the CPU-visible half; a working combination needs a
    Blackwell GPU to check)."""
    monkeypatch.setattr(engine, "nvfp4_refused", lambda: None)  # (a Blackwell GPU)
    md = _plain_llama(tmp_path / "plain")
    amax = tmp_path / "amax.json"
    amax.write_text("{}")
    with pytest.raises(ValueError, match="quant-load"):
        engine.graph_options(str(md), quant="nvfp4", nvfp4_amax=str(amax), quant_load="cpu", llama_graph="on")


# -- GB-07: Llama attention head sizes and broadcast RoPE tables ---------------------------------------------------------
@pytest.mark.parametrize("D", [48, 96])
def test_r1_gb_07__llama_graph_refuses_head_sizes_its_kernels_cannot_compile(monkeypatch, tmp_path, D):
    """A Llama with head size 48 or 96 under --llama-graph on: the Triton kernels issue tl.arange(0, D), which needs a
    power of two. Model admission refuses it with a reason (ValueError naming the head size) before any kernel; on
    the reviewed code the engine was built and the first CUDA call failed (here: the CUDA graph pool)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=64, hidden_size=2 * D, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=D, max_position_embeddings=128)
    LlamaForCausalLM(cfg).eval().save_pretrained(tmp_path / "m")
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>", pad_token_id=0)
    monkeypatch.setattr(engine, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tok))
    with pytest.raises(ValueError, match=r"(?i)head"):
        GraphBackend(str(tmp_path / "m"), dtype="float32", warm=False, llama_graph="on")


@CUDA
def test_r1_gb_07__llama_attention_at_head_size_96_on_cuda():
    """At D=96 the CUDA attention either refuses (ValueError) or equals the CPU reference; it must not fail to compile."""
    from basal import llama_attn
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, h, 40, 96, device="cuda", dtype=torch.bfloat16) for h in (4, 2, 2))
    try:
        got = llama_attn.attention(q, k, v, scale=96 ** -0.5)
    except ValueError:
        return
    want = llama_attn.attention(q.cpu().float(), k.cpu().float(), v.cpu().float(), scale=96 ** -0.5)
    assert torch.allclose(got.float().cpu(), want, atol=3e-2)


@CUDA
def test_r1_gb_07__rope_kernels_with_a_broadcast_table_for_several_rows():
    """cos / sin of shape [1, L, D] for B=2 rows: the CUDA kernels give the reference's rotation for every row (the
    reviewed kernels indexed row * D past the one-row table)."""
    from basal import llama_kernels
    B, L, H, Hkv, D = 2, 24, 4, 2, 64
    qkv = torch.randn(B, L, (H + 2 * Hkv) * D, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(1, L, D, device="cuda")
    cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
    got = llama_kernels.qkv_rope(qkv, cos, sin, H, Hkv, D)
    want = llama_kernels.qkv_rope(qkv.cpu().float(), cos.cpu().float(), sin.cpu().float(), H, Hkv, D)
    for a, b in zip(got, want):
        assert torch.allclose(a.float().cpu(), b, atol=3e-2)


# -- GB-08: --attn cudnn and the process-wide SDPA switches --------------------------------------------------------------
def test_r1_gb_08__cudnn_attention_from_two_threads_leaves_the_sdpa_switches_as_they_were(monkeypatch):
    """--attn cudnn: two calls in flight (the graph engine runs two) entering and leaving in the order A in, B in, A
    out, B out. sdpa_kernel's switches are process-wide, so B restored A's 'cuDNN only' and flash / memory-efficient /
    math attention stayed off. After both calls every switch must be as before."""
    run = engine._direct_attention("cudnn")
    flags = ("flash", "mem_efficient", "math", "cudnn")
    for f, on in zip(flags, (True, True, True, False)):
        getattr(torch.backends.cuda, f"enable_{f}_sdp")(on)  # (the conftest restores them after the test)
    before = {f: getattr(torch.backends.cuda, f"{f}_sdp_enabled")() for f in flags}
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()

    def sdpa(q, k, v, **kw):
        if threading.current_thread().name == "A":
            a_in.set()
            b_in.wait(1.0)  # (a fix that serialises the calls makes this time out: B cannot enter yet)
        else:
            b_in.set()
            a_out.wait(2.0)
        return q

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa)
    x = torch.zeros(1, 2, 4, 8)
    errors = []

    def call(done=None):
        try:
            run(x, x, x, 1.0)
        except Exception as e:  # (a fix that calls the cuDNN op directly cannot run it on this CPU: no switch moves)
            errors.append(e)
        if done is not None:
            done.set()

    ta = threading.Thread(target=call, args=(a_out,), name="A")
    tb = threading.Thread(target=call, name="B")
    ta.start()
    a_in.wait(2.0)
    tb.start()
    ta.join(5)
    tb.join(5)
    after = {f: getattr(torch.backends.cuda, f"{f}_sdp_enabled")() for f in flags}
    assert after == before


# -- GB-09: lanes and one_forward ----------------------------------------------------------------------------------------
def test_r1_gb_09__a_lane_keeps_the_parents_one_forward(monkeypatch):
    """A lane must chunk a long state as the main lane does: lane() kept recomputing one_forward from the memory left
    after the earlier lanes' graphs, so lanes chunked the same state differently (different rounding per lane). Here
    the memory left shrinks with every call; the lane's one_forward must stay the parent's."""
    class Engine(GraphBackend):
        def __init__(self):
            self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1 << 20))
            self.dev, self._wrows, self.graphs = torch.device("cuda"), {}, {}
            self.tok = SimpleNamespace(pad_token_id=0)

    left = iter([5000, 3000, 1000, 500])
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: object())
    # (a lane's streams come from GraphBackend._own_stream where it exists; a stand-in here, no CUDA on this host)
    monkeypatch.setattr(GraphBackend, "_own_stream", lambda self: object(), raising=False)
    for name in ("_kv_buffers", "_graph", "_graph_sfx", "_graph_c", "_capture_deferred", "_cold_line", "run_shared",
                 "_graph_llama_flat", "_warm_cascade"):
        monkeypatch.setattr(Engine, name, lambda self, *a, **k: None)
    monkeypatch.setattr(Engine, "_one_forward_tokens", lambda self: next(left))
    be = Engine()
    be.PLAIN_LENS = be.LENS = (64,)
    be.BATCHES, be.TOKEN_BUDGET = (1,), 1024
    be.llama_flat = be.compact = be.shared = False
    be.one_forward = 8000
    lane = be.lane()
    assert lane.one_forward == be.one_forward == 8000


# -- GB-10: state-cache hits on entries that are not used ----------------------------------------------------------------
def _cached_entry(cache, tokens, heads=2, d=4):
    kv = [(torch.zeros(heads, len(tokens), d), torch.zeros(heads, len(tokens), d))]
    cache.put(cache.key(tokens), kv, tokens=tokens)
    return kv


def test_r1_gb_10__prefix_hit_counted_only_when_the_entry_is_used():
    """GraphBackend._extend_states: a cached state that the new root does not continue (here the cached state covers
    the whole root and more) must not count as a prefix hit; prefix_hits counts what was used."""
    from basal.engine import StateCache
    cache = StateCache(1 << 30)
    stored = list(range(3, 603))
    _cached_entry(cache, stored)
    root = stored[:400]
    be = GraphBackend.__new__(GraphBackend)
    be.state_cache, be.state_cache_match, be.gemma, be.pb = cache, "prefix", None, None
    be.state_cache_lock, be._launch = False, threading.Lock()
    be._continue = lambda tokens, prefix=None, m=0: ([(torch.zeros(2, len(tokens), 4),) * 2], None)
    units = [(GraphBackend._pack([root + [700], root + [701]]), [[1, 2], [1, 2]], None, None)]
    hits = {}
    be._extend_states(units, [cache.key(root)], hits)
    assert cache.prefix_hits == len(hits)


def test_r1_gb_10__gated_deltanet_extension_counts_no_unused_prefix_hit():
    """GDNGraphBackend._extend_states continues only a whole cached state (a recurrent state cannot be cut inside it):
    an entry that shares the first 300 tokens and then differs is not used, so it is not a prefix hit."""
    from basal.engine import StateCache
    from basal.gdn_graph import GDNGraphBackend
    cache = StateCache(1 << 30)
    stored = list(range(3, 603))
    _cached_entry(cache, stored)
    root = stored[:300] + list(range(900, 1000))
    be = GDNGraphBackend.__new__(GDNGraphBackend)
    be.state_cache, be.kv_shapes, be._launch = cache, [(2, 4)], threading.Lock()
    units = [(GraphBackend._pack([root + [700], root + [701]]), [[1, 2], [1, 2]], None, None)]
    hits = {}
    be._extend_states(units, [cache.key(root)], hits)
    assert hits == {} and cache.prefix_hits == 0


def test_r1_gb_10__gated_deltanet_whole_entry_is_not_hidden_by_a_longer_partial_one():
    """GDNGraphBackend._extend_states asked the cache for its longest match without the 'whole entry' filter: a longer
    entry that shares more tokens but then differs (unusable: a recurrent state cannot be cut) hid a shorter entry the
    request continues whole, so the state ran again from zero instead of continuing the usable entry."""
    from basal.engine import StateCache
    from basal.gdn_graph import GDNGraphBackend
    cache = StateCache(1 << 30)
    base = list(range(3, 523))  # (520 tokens: the cache indexes whole 256-token blocks)
    whole = base[:300]
    cache.put(cache.key(whole), [(torch.zeros(2, 300, 4), torch.zeros(2, 300, 4)), (torch.zeros(2, 2), torch.zeros(2, 2))],
              tokens=whole)
    longer = base + list(range(1000, 1080))
    cache.put(cache.key(longer), [(torch.zeros(2, 600, 4), torch.zeros(2, 600, 4)), (torch.zeros(2, 2), torch.zeros(2, 2))],
              tokens=longer)
    root = base + list(range(2000, 2100))
    be = GDNGraphBackend.__new__(GDNGraphBackend)
    be.state_cache, be.kv_shapes, be._launch = cache, [(2, 4)], threading.Lock()
    be.gemma = be.varloop_graph = None
    be.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=torch.nn.Embedding(4, 4)))  # (_dtype: float32)
    be.dev, be.CONTINUE_MAX = torch.device("cpu"), 1 << 20
    be._to_dev = lambda t: t
    be.net = SimpleNamespace(state_shape=(2,), tail_shape=(2,), n_gdn=1, forward_continue=lambda *a, **k: None)
    units = [(GraphBackend._pack([root + [700], root + [701]]), [[1, 2], [1, 2]], None, None)]
    hits = {}
    be._extend_states(units, [cache.key(root)], hits)
    assert 0 in hits, "the whole 300-token entry was not continued"


# -- GB-11: capability checks ---------------------------------------------------------------------------------------------
def test_r1_gb_11__int8_block_gemm_takes_the_stages_of_the_tensors_gpu(monkeypatch):
    """int8block derived its GEMM's pipeline stages from the current device's shared memory, once: on a host with a
    GPU of another kind, a layer on that GPU got the current one's stages. Two GPUs stood in for (device 0: 227 KB of
    shared memory, 4 stages; device 1: 99 KB, 2 stages, as on sm86 / sm89): the stages a GEMM on device 1 launches with
    follow device 1, and device 0 keeps 4."""
    from basal import int8block
    smem = {0: 232_448, 1: 101_376}
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda d=None: SimpleNamespace(shared_memory_per_block_optin=smem[0 if d is None else int(
                            d.index if isinstance(d, torch.device) else d)]))
    fmt = int8block.FORMAT
    per_device = getattr(fmt, "stages_per_device", None)
    if per_device is not None:
        stages = per_device()
    else:  # one value for every device: what each launch then used
        one = fmt.stages() if callable(fmt.stages) else fmt.stages
        stages = [one, one]
    assert stages[0] == 4 and stages[1] == 2, stages


def test_r1_gb_11__no_option_picks_a_cuda_device_index():
    """Decided, not a bug (the device-index half): the capability checks read the current CUDA device, and no path
    serves on another one; basal-serve's --device names a device type only, and the graph engine places the model on
    the current device. Pinned: --device takes cuda, mps or cpu, and cuda:1 is refused by the parser."""
    from basal import server
    ap = server.parser()
    assert ap.parse_args(["--device", "cuda"]).device == "cuda"
    with pytest.raises(SystemExit):
        ap.parse_args(["--device", "cuda:1"])


def test_r1_gb_11__sm90_path_still_builds_the_triton_block_fp8_kernel(monkeypatch):
    """fp8block.sm90() on a Hopper GPU with flashinfer: fp8block.linear still takes the Triton kernel for inputs that
    are not bf16, so that kernel must be built here, before any layer is compiled (the review: sm90() skipped
    FORMAT.build() when the SM90 path was chosen, and the op was registered inside torch.compile)."""
    import shutil
    import sys
    from basal import fp8block
    built = []
    monkeypatch.setattr(fp8block, "_SM90", [])
    monkeypatch.setattr(fp8block.FORMAT, "build", lambda: built.append(1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    fi = types.ModuleType("flashinfer")
    fi.gemm = types.ModuleType("flashinfer.gemm")
    monkeypatch.setitem(sys.modules, "flashinfer", fi)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", fi.gemm)
    monkeypatch.setattr(shutil, "which", lambda name: "/opt/cuda/bin/nvcc")
    assert fp8block.sm90() is True
    assert built, "the Triton block-FP8 kernel was not built on the SM90 path"


# -- GB-12: engine edge cases ---------------------------------------------------------------------------------------------
def _put_get_beyond_fp16(bits):
    """A state with a key at 1e5 and values at -2e5 through the quantised state cache -> what comes back (or None)."""
    from basal.engine import StateCache
    cache = StateCache(1 << 30, bits=bits)
    g = torch.Generator().manual_seed(0)
    k = torch.randn(2, 64, 8, generator=g)
    k[0, 3, 1] = 1e5
    v = torch.randn(2, 64, 8, generator=g)
    v[1, 5, :] = -2e5
    toks = list(range(64))
    cache.put(cache.key(toks), [(k, v)], tokens=toks)
    return cache.get(cache.key(toks))


@pytest.mark.parametrize("bits", [8, 4])
def test_r1_gb_12__quantised_state_cache_never_returns_nan_beyond_the_fp16_range(bits):
    """--state-cache-bits 8 / 4: a key or value beyond +-65504 (fp16's range, the type of the stored low value and step)
    cached a NaN state. What comes back (if anything) is finite."""
    got = _put_get_beyond_fp16(bits)
    if got is not None:  # (not stored: a miss, recomputed)
        (gk, gv), = got
        assert torch.isfinite(gk).all() and torch.isfinite(gv).all()


def test_r1_gb_12__empty_prompt_is_refused_clearly():
    """An empty prompt raised IndexError in the prefix-trie packer; it must be a clear ValueError (or be served)."""
    try:
        GraphBackend._pack([[]])
    except ValueError as e:
        assert str(e)
    except IndexError as e:
        pytest.fail(f"an empty prompt: IndexError ({e})")


def test_r1_gb_12__oversized_state_is_not_dropped_silently(capsys, caplog):
    """A state larger than the whole --state-cache-gb budget was dropped without any signal (no counter, no message):
    put() must leave a trace (a counter in stats() or a message)."""
    from basal.engine import StateCache
    cache = StateCache(1024)
    before = cache.stats()
    toks = list(range(300))
    cache.put(cache.key(toks), [(torch.zeros(2, 300, 8), torch.zeros(2, 300, 8))], tokens=toks)
    out = capsys.readouterr()
    assert cache.stats() != before or out.out or out.err or caplog.records


def test_r1_gb_12__inductor_cache_setup_survives_a_missing_private_torch_module(monkeypatch):
    """_persist_inductor_cache imported torch._inductor's private cache_dir_utils outside its guard: a torch without
    it stopped start-up. It must leave the cache directory alone instead."""
    import sys
    monkeypatch.setitem(sys.modules, "torch._inductor.runtime.cache_dir_utils", None)  # (import raises ImportError)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    engine._persist_inductor_cache()


@CUDA
def test_r1_gb_12__varlen_log_sum_exp_when_tokens_equal_heads():
    """_varlen guessed the log-sum-exp layout by shape: with as many tokens as heads the guess is ambiguous. Against
    an explicit reference, the returned [tokens, heads] log-sum-exp is right for Tq == H."""
    T, H, d = 8, 8, 64
    q, k, v = (torch.randn(T, H, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)
    _, lse = engine._varlen(q, k, v, cu, cu, T, T, d ** -0.5)
    s = torch.einsum("thd,shd->hts", q.float(), k.float()) * d ** -0.5
    assert torch.allclose(lse, torch.logsumexp(s, -1).t(), atol=2e-2)


# -- GB-13: bidir_layers and the flat plan ---------------------------------------------------------------------------------
def test_r1_gb_13__an_unreadable_basal_json_stops_the_graph_engine_before_any_weights(tmp_path):
    """The serving path: graph_options reads basal.json (two_way, prefix_bidir) before LlamaGraph asks bidir_layers_of,
    so an unreadable file stops the engine there. (Already so in the reviewed code: no answer used the helper's None.)"""
    _plain_llama(tmp_path / "m")
    (tmp_path / "m" / "basal.json").write_text('{"two_way": {"max_prompt": 64}, "bidir_layers": [1')
    with pytest.raises(ValueError):
        engine.graph_options(str(tmp_path / "m"), llama_graph="on")


def test_r1_gb_13__unreadable_basal_json_is_not_read_as_all_layers_two_way(tmp_path):
    """bidir_layers_of turned an unreadable basal.json into None, which means 'every layer two-way'. It must refuse
    the file (a clear error) instead."""
    from basal.llama_graph import bidir_layers_of
    (tmp_path / "basal.json").write_text('{"two_way": {"max_prompt": 64}, "bidir_layers": [1')
    with pytest.raises((ValueError, OSError, SystemExit)):
        bidir_layers_of(tmp_path)


def test_r1_gb_13__flat_plan_of_a_multi_root_pack_matches_separate_prompts():
    """flat_plan of a pack whose prompts do not share a first token (two roots): every readout equals a separate
    forward of its prompt, or the plan refuses the pack."""
    from basal.llama_graph import LlamaGraph, flat_plan
    m = make_bielik("mini")
    g = LlamaGraph(m, compile=False, merge=True)
    prompts = [[1, 5, 9, 12, 3], [2, 4, 6, 8, 14, 15]]
    pack = GraphBackend._pack(prompts)
    assert pack[4].count(-1) == 2  # two roots
    try:
        host, slots = flat_plan([pack], [0], pad_id=0)
    except (ValueError, AssertionError):
        return
    out = g.forward_flat(*[torch.from_numpy(x) for x in host[:6]], compiled=False)[slots]
    with torch.no_grad():
        for j, p in enumerate(prompts):
            ref = m.model(input_ids=torch.tensor([p])).last_hidden_state[0, -1]
            assert torch.allclose(out[j], ref, atol=1e-5), (j, (out[j] - ref).abs().max())


@CUDA
def test_r1_gb_13__flat_plan_of_a_multi_root_pack_on_cuda():
    """The same multi-root pack through the CUDA kernels of forward_flat (the CPU reference agrees with separate
    prompts; the review saw the plan disagree with it)."""
    from basal.llama_graph import LlamaGraph, flat_plan
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    m = LlamaForCausalLM(cfg).to("cuda", torch.bfloat16).eval()
    g = LlamaGraph(m, compile=False, merge=True)
    prompts = [[2, 4, 6, 8, 14, 15, 20], [2, 4, 6, 8, 14, 15, 21], [1, 5, 9], [3, 7]]
    host, slots = flat_plan([GraphBackend._pack(prompts)], [0], pad_id=0)
    out = g.forward_flat(*[torch.from_numpy(x).cuda() for x in host[:6]], compiled=False)[slots]
    with torch.no_grad():
        for j, p in enumerate(prompts):
            ref = m.model(input_ids=torch.tensor([p], device="cuda")).last_hidden_state[0, -1]
            assert torch.allclose(out[j], ref, atol=5e-2), (j, (out[j] - ref).abs().max())


# -- GB-14: options dropped silently, FP8 merges and loaders ------------------------------------------------------------
class _Built(Exception):
    pass


def _built_until_graph_pool(monkeypatch, *a, **kw):
    """GraphBackend(*a, **kw) on the CPU up to its CUDA graph pool (every option is applied by then) -> the backend."""
    import sys
    seen = []

    def pool():
        seen.append(sys._getframe(1).f_locals["self"])
        raise _Built

    monkeypatch.setattr(torch.cuda, "graph_pool_handle", pool)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>", pad_token_id=0)
    monkeypatch.setattr(engine, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tok))
    with pytest.raises(_Built):
        GraphBackend(*a, **kw)
    return seen[0]


@pytest.mark.parametrize("kind", ["llama_graph", "looped_llama"])
def test_r1_gb_14__compact_rows_with_a_llama_graph_pack_prompts_back_to_back(monkeypatch, tmp_path, kind):
    """--batches compact with LlamaGraph (plain or looped): the engine runs no compact rows of its own but packs every
    prompt back to back into one row (flat_plan), which is what compact rows ask for; or it refuses the option. (This
    already held in the reviewed code: the LlamaGraph half of the finding is not a silent drop.)"""
    monkeypatch.setattr(engine, "torch_varlen_available", lambda dtype: None)
    if kind == "llama_graph":
        md, kw = _plain_llama(tmp_path / "m"), dict(llama_graph="on")
    else:
        md, kw = tv._save_varloop_llama(tmp_path, n_layers=4)[0], {}
    try:
        be = _built_until_graph_pool(monkeypatch, str(md), dtype="float32", warm=False, batches="compact", **kw)
    except ValueError as e:
        assert "compact" in str(e)
        return
    assert be.compact or be.llama_flat


def test_r1_gb_14__compact_rows_on_a_looped_gemma_are_refused_before_the_weights(monkeypatch, tmp_path):
    """--batches compact on a looped Gemma 4 where FlashAttention 3 runs: the engine pads its rows to graph lengths (no
    compact rows, no flat rows), so preflight must refuse the option instead of accepting it without a word."""
    monkeypatch.setattr(engine, "torch_varlen_available", lambda dtype: None)
    monkeypatch.setattr(engine, "resolve_attention", lambda *a, **k: "fa3")  # (Hopper with FlashAttention 3)
    md, _, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g", n_layers=8, D=64)
    _gemma4_config_dir(md)
    with pytest.raises(ValueError, match="compact"):
        engine.graph_options(str(md), batches="compact")


def _fp8_linear(w, input_scale, bias=None):
    from basal.engine import FP8Linear
    ws = w.abs().max() / 448.0
    return FP8Linear((w / ws).to(torch.float8_e4m3fn), ws, torch.tensor(input_scale), bias)


def test_r1_gb_14__fp8_merge_of_unequal_input_scales_is_refused_or_exact():
    """merged_linear of FP8 projections took the largest input scale without checking the scales are equal: the
    projection calibrated on the smaller scale then reads its input 1000x more coarsely. Unequal scales are refused,
    or the merged layer gives what the separate layers give (as close as a merge of equal scales does)."""
    g = torch.Generator().manual_seed(0)
    wa, wb = torch.randn(32, 64, generator=g), torch.randn(32, 64, generator=g)
    x = torch.rand(8, 64, generator=g) * 0.4

    def gap(sa, sb):
        a, b = _fp8_linear(wa, sa), _fp8_linear(wb, sb)
        try:
            m = engine.merged_linear([a, b])
        except ValueError:
            return None
        if m is None:
            return None
        with torch.no_grad():
            return float((m(x) - torch.cat([a(x), b(x)], -1)).abs().max())
    equal = gap(1e-3, 1e-3)
    unequal = gap(1e-3, 1.0)
    assert unequal is None or unequal <= 2 * (equal or 0) + 1e-6, (unequal, equal)


def test_r1_gb_14__modelopt_loader_reads_the_indexed_files_only(tmp_path):
    """load_modelopt_fp8 globbed every *.safetensors in the folder: a side file that the checkpoint's index does not
    name (another component's weights) made a valid checkpoint fail to load."""
    from safetensors.torch import load_file, save_file
    from basal.engine import load_modelopt_fp8
    from tests.test_fp8 import fp8_checkpoint
    fp8_checkpoint(tmp_path)
    keys = load_file(str(tmp_path / "model.safetensors")).keys()
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model.safetensors" for k in keys}}))
    save_file({"projector.weight": torch.zeros(4, 4)}, str(tmp_path / "vision_projector.safetensors"))
    m = load_modelopt_fp8(tmp_path, "cpu", torch.float32)
    assert m is not None


def test_r1_gb_14__modelopt_loader_names_a_missing_input_scale(tmp_path):
    """A third-party FP8 export without input scales: a clear ValueError, not a bare KeyError."""
    from safetensors.torch import load_file, save_file
    from basal.engine import load_modelopt_fp8
    from tests.test_fp8 import fp8_checkpoint
    fp8_checkpoint(tmp_path)
    sd = {k: v for k, v in load_file(str(tmp_path / "model.safetensors")).items() if not k.endswith("input_scale")}
    save_file(sd, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError):
        load_modelopt_fp8(tmp_path, "cpu", torch.float32)


def test_r1_gb_14__exit_heads_load_with_weights_only(monkeypatch, tmp_path):
    """--mode fast-exit loads exit_heads/heads.pt with torch.load: weights_only=True is passed explicitly (safe on the
    pinned torch by default, not on an older one)."""
    from basal.engine import ExitGraphBackend
    seen = {}

    class Stop(Exception):
        pass

    def load(f, *a, **k):
        seen.update(k)
        raise Stop

    monkeypatch.setattr(GraphBackend, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(Stop):
        ExitGraphBackend(str(tmp_path), heads_dir=str(tmp_path))
    assert seen.get("weights_only") is True


# -- GB-15: NVFP4 activations ---------------------------------------------------------------------------------------------
def test_r1_gb_15__nvfp4_activation_quantiser_keeps_inf_non_finite():
    """The NVFP4 activation quantiser clamped an inf block amax to 448, so inf became the largest finite code (other
    formats propagate non-finite values). Through the CPU reference of an NVFP4 linear, an inf input gives a
    non-finite output, not a finite answer."""
    from basal import nvfp4
    g = torch.Generator().manual_seed(0)
    w = torch.randn(128, 64, generator=g)
    codes, scales, gw = nvfp4.quantize(w)
    x = torch.randn(1, 64, generator=g)
    x[0, 3] = float("inf")
    y = nvfp4.linear(x, codes, scales, gw, torch.tensor(1.0))
    assert not torch.isfinite(y).all()


# -- GB-16: block quantisation guards --------------------------------------------------------------------------------------
def test_r1_gb_16__block_linear_part_must_be_block_aligned():
    """BlockLinear.part(o, n) slices weight rows and the scale rows o // 128 .. (o + n) // 128: a part that does not
    start and end on a 128-row block takes the wrong scales. It must refuse it."""
    from basal.int8block import Int8BlockLinear
    lin = torch.nn.Linear(128, 256, bias=False)
    blk = Int8BlockLinear.of(lin)
    with pytest.raises((ValueError, AssertionError)):
        blk.part(64, 128)


def test_r1_gb_16__merged_fp8_keeps_a_bias_of_any_projection():
    """LosslessMergedFP8Linear.from_fp8_linears checked only the first projection's bias: q without a bias and k with
    one merged into a layer without any bias. The merge keeps every bias (or is not made)."""
    from basal.llama_kernels import LosslessMergedFP8Linear
    g = torch.Generator().manual_seed(1)
    a = _fp8_linear(torch.randn(16, 32, generator=g), 0.05)
    b = _fp8_linear(torch.randn(16, 32, generator=g), 0.05, bias=torch.randn(16, generator=g))
    m = LosslessMergedFP8Linear.from_fp8_linears([a, b])
    if m is None:
        return
    x = torch.randn(4, 32, generator=g)
    with torch.no_grad():
        assert torch.allclose(m(x), torch.cat([a(x), b(x)], -1), atol=1e-4)


def test_r1_gb_16__block_quant_linear_takes_a_non_contiguous_input():
    """blockquant's activation quantiser viewed its input as [M, K / 128, 128] without making it contiguous: a
    transposed (non-contiguous) input failed. The block FP8 linear gives the contiguous input's result."""
    from basal import fp8block
    g = torch.Generator().manual_seed(2)
    w, ws = fp8block.quantize(torch.randn(128, 256, generator=g))
    x = torch.randn(256, 6, generator=g).t()  # [6, 256], not contiguous
    assert not x.is_contiguous()
    assert torch.equal(fp8block.linear(x, w, ws), fp8block.linear(x.contiguous(), w, ws))


def test_r1_gb_16__nvfp4_linear_of_zero_rows():
    """M == 0 (no rows) through the NVFP4 linear: an empty [0, N] result, not a reshape error."""
    from basal import nvfp4
    codes, scales, gw = nvfp4.quantize(torch.randn(128, 64, generator=torch.Generator().manual_seed(3)))
    y = nvfp4.linear(torch.zeros(0, 64), codes, scales, gw, torch.tensor(1.0))
    assert y.shape == (0, 128)


@pytest.mark.parametrize("fmt", ["int8block", "fp8block"])
def test_r1_gb_16__block_quantised_weight_is_row_major(fmt):
    """The block GEMM reads row r of the weight at r * K: a transposed (non-contiguous) bf16 weight kept its layout
    through quantize, and the CUDA kernel then read the wrong elements. quantize returns row-major values."""
    import importlib
    mod = importlib.import_module(f"basal.{fmt}")
    wt = torch.randn(256, 128, generator=torch.Generator().manual_seed(4)).t()  # [128, 256], not contiguous
    q, sc = mod.quantize(wt)
    assert q.is_contiguous() and sc.is_contiguous()


def _block_dequant(q, s, rows_per_scale):
    """Block-scaled values [R, K] with scales [R / rows_per_scale, K / 128] (or [R, K / 128]) -> fp32 [R, K]."""
    full = s.float().repeat_interleave(128, 1)[:, : q.shape[1]]
    if rows_per_scale > 1:
        full = full.repeat_interleave(rows_per_scale, 0)[: q.shape[0]]
    return q.float() * full


@CUDA
def test_r1_gb_16__block_gemm_takes_non_contiguous_operands_on_cuda():
    """On CUDA the block GEMM with a transposed or sliced operand gives the row-major operand's result."""
    from basal import int8block
    w, ws = int8block.quantize(torch.randn(128, 256, device="cuda"))
    x = torch.randn(256, 16, device="cuda").t()  # [16, 256], not contiguous
    q, s = int8block.act_quant(x)
    want = int8block.gemm(q.contiguous(), s.contiguous(), w, ws, torch.float32)
    got = int8block.gemm(q, s, w, ws, torch.float32)
    assert torch.allclose(got, want)


@CUDA
def test_r1_gb_16__block_gemm_with_k_not_a_multiple_of_128():
    """The non-aligned K branch of the block GEMM dropped the last K % 128 columns: on CUDA a K of 192 matches the
    dequantised product (or is refused)."""
    from basal import int8block
    w, ws = int8block.quantize(torch.randn(128, 256, device="cuda"))
    q, s = int8block.act_quant(torch.randn(16, 256, device="cuda"))
    q, s, w, ws = q[:, :192].contiguous(), s.contiguous(), w[:, :192].contiguous(), ws.contiguous()
    try:
        got = int8block.gemm(q, s, w, ws, torch.float32)
    except (ValueError, AssertionError):
        return
    want = _block_dequant(q, s, 1) @ _block_dequant(w, ws, 128).t()
    assert torch.allclose(got.float(), want, rtol=1e-3, atol=1e-2)


@CUDA
def test_r1_gb_16__zero_row_inputs_on_cuda():
    """M == 0 (an empty batch of rows) through the W4A16 linear gives an empty result, not a launch error."""
    from basal import u1_a16_triton as u1
    if not u1.HAS_TRITON:
        pytest.skip("needs Triton")
    r = u1.get_had16_3_matrix("cuda")
    qw, sc = u1.pack_u1_had16_a16(torch.randn(64, 128, device="cuda"), r)
    y = u1.u1_had16_w4a16_linear(torch.zeros(0, 128, device="cuda", dtype=torch.bfloat16), qw, sc, r)
    assert y.shape == (0, 64)


# -- GB-17: documentation ----------------------------------------------------------------------------------------------------
def test_r1_gb_17__llama_graph_docstring_names_files_that_exist():
    """The module docstring of basal/llama_graph.py named basal/attn_meta.py, which does not exist."""
    import re
    from pathlib import Path
    from basal import llama_graph
    root = Path(llama_graph.__file__).resolve().parent.parent
    named = re.findall(r"basal/[\w/]+\.py", llama_graph.__doc__)
    assert named and all((root / f).exists() for f in named), [f for f in named if not (root / f).exists()]


def test_r1_gb_17__llama_kernels_docstring_names_ops_that_exist():
    """The module docstring of basal/llama_kernels.py listed add_rmsnorm_fp8_block, which the module does not have."""
    import re
    from basal import llama_kernels
    listed = re.findall(r"^- (\w+)\(", llama_kernels.__doc__, re.M)
    assert listed and all(hasattr(llama_kernels, n) for n in listed), [n for n in listed if not hasattr(llama_kernels, n)]


def test_r1_gb_17__fused_fp8_swiglu_documents_its_rounding():
    """The fused FP8 SwiGLU quantises the fp32 product, the unfused path and its CPU fallback round through bf16 first;
    the difference is deliberate and must be written down where the op is documented."""
    import re
    from basal import llama_kernels
    doc = (llama_kernels.swiglu_fp8.__doc__ or "") + (llama_kernels.__doc__ or "")
    assert re.search(r"(?i)\b(fp32|float32)\b.*\b(round|bf16)|\b(round|bf16)\b.*\b(fp32|float32)", doc, re.S), doc


# -- GB-18: backends that rely on the caller's exclusion; the media memo ----------------------------------------------------
class _Overlap:
    """A forward that notes whether two calls ran at the same time."""

    def __init__(self, result):
        self.now = self.max = 0
        self.lock, self.result = threading.Lock(), result

    def __call__(self, *a, **k):
        with self.lock:
            self.now += 1
            self.max = max(self.max, self.now)
        threading.Event().wait(0.1)
        with self.lock:
            self.now -= 1
        return self.result(*a)


def _at_once(fn, n=2):
    """fn in n threads at once -> the exceptions they raised (none expected)."""
    errors = []

    def run():
        try:
            fn()
        except Exception as e:  # noqa: BLE001 (reported by the test)
            errors.append(e)

    ts = [threading.Thread(target=run) for _ in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    return errors


_ONE = [([[1, 2]], [[1, 2]])]  # one group: one prompt, two letters


def test_r1_gb_18__mps_backend_calls_do_not_overlap():
    """MPSBackend.run_shared (the shared-prefix Llama path) relied on its caller for one call at a time; two calls at
    once ran their forwards together over the backend's shared state. The backend serialises its own calls."""
    from basal.engine import MPSBackend
    be = MPSBackend.__new__(MPSBackend)
    be._init_packing(torch.device("cpu"), shared=True)
    be.g4, be.LENS = None, (64,)
    unit = (GraphBackend._pack([[1, 2]]), [[1, 2]], None, None)
    be._units = lambda groups: [unit]
    be._chunks = lambda lens, *a, **k: [[0]]
    be._host_rows = lambda packs, idx, b, L: (torch.zeros(1, 2, dtype=torch.long),) * 3 + ([0], [1], [[-1]])
    be._mask_from_seg = lambda seg, parents: seg
    fwd = _Overlap(lambda ids, mask, pos: torch.zeros(1, 2, 4))
    be._forward_masked = fwd
    be._readout = lambda h, lids: [[0.5, 0.5]]
    be._assemble = lambda groups, units, probs: probs
    be._mps_release = lambda: None
    assert _at_once(lambda: be.run_shared(_ONE)) == []
    assert fwd.max == 1


def test_r1_gb_18__gguf_backend_calls_do_not_overlap():
    """GGUFBackend.run_shared (llama.cpp's one context) relied on its caller for one call at a time; two calls at once
    decoded into the same context together. The backend serialises its own calls."""
    from basal.engine import GGUFBackend
    be = GGUFBackend.__new__(GGUFBackend)
    be._init_packing(torch.device("cpu"), shared=True)
    be._units = lambda groups: [(GraphBackend._pack([[1, 2]]), [[1, 2]], None, None)]
    be._decode_chunks = lambda units: [[0]]
    dec = _Overlap(lambda packs, idx: np.zeros((1, 8)))
    be._decode = dec
    be._assemble = lambda groups, units, probs: probs
    assert _at_once(lambda: be.run_shared(_ONE)) == []
    assert dec.max == 1


class _Graph:
    def __init__(self, overlap):
        self.replay = overlap


def test_r1_gb_18__exit_backend_calls_do_not_overlap(monkeypatch):
    """ExitGraphBackend.run_shared (--mode fast-exit) fills the shared graph inputs and replays the graphs; it relied on
    its caller for one call at a time. Two calls at once must not replay together."""
    from basal.engine import ExitGraphBackend
    monkeypatch.setattr(engine, "compile_apply", lambda: None)
    be = ExitGraphBackend.__new__(ExitGraphBackend)
    be._init_packing(torch.device("cpu"), shared=True)
    be.policies, be.default_policy, be.stats = {"p": {}}, "p", {}
    be.LENS, be.BATCHES, be.exits, be.bounds, be.heads = (64,), (1,), [], [4], {}
    be._units = lambda groups: [(GraphBackend._pack([[1, 2]]), [[1, 2]], None, None)]
    be._chunks = lambda lens, *a, **k: [[0]]
    rep = _Overlap(lambda: None)
    be._graph_exit = lambda b, L: ([_Graph(rep)], None, None, None, [torch.zeros(1, 64, 4)])
    be._fill = lambda packs, idx, b, L, ids, mask, pos: ([0], [1])
    be._rows = lambda lids: (None, None, None)
    be._code_logits = lambda h, W: h
    be._letters = lambda z, cols, pad, lids: [[0.5, 0.5]]
    be._assemble = lambda groups, units, probs: probs
    assert _at_once(lambda: be.run_shared(_ONE)) == []
    assert rep.max == 1


def test_r1_gb_18__media_memo_does_not_keep_the_last_request_alive():
    """The processor's media memo kept the last request's images until the next media request. After run_media
    returns, the request's images are no longer held by the backend."""
    from basal.engine import EagerBackend, _memo_media

    class Image:
        pass

    class Proc:
        image_token_id, audio_token_id = 99, None

        def _process_images(self, x, **kw):
            return [len(x)]

        def __call__(self, text, images=None, **kw):
            self._process_images(images[0] if images else [])
            return {"input_ids": torch.tensor([[5, 99, 6]])}

    be = EagerBackend.__new__(EagerBackend)
    be.proc = _memo_media(Proc())
    be.tok = SimpleNamespace(apply_chat_template=lambda *a, **k: "prompt")
    be.prefill, be.g4, be.dev = "", None, torch.device("cpu")
    be.model = SimpleNamespace(dtype=torch.float32)
    be._head_in = torch.zeros(1, 1, 4)
    be._forward = lambda **k: None
    be._codes = lambda h, lids: [[0.5, 0.5]]
    be._mps_release = lambda: None
    img = Image()
    ref = weakref.ref(img)
    be.run_media([[{"role": "user", "content": "x"}]], [[1, 2]], [img], None, 280)
    del img
    import gc
    gc.collect()
    assert ref() is None, "the media memo still holds the last request's image"
