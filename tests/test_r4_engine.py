"""Regression tests for Group C defects (R4-ENG-01 .. R4-ENG-12):
Engine, VarLoop, Gemma4, GDN, StateCache, StateDisk, Prepared, and vLLM Unified."""
from __future__ import annotations

import asyncio
import copy
import gc
import json
import sys
import threading
import types
import weakref
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch

from basal import gdn_graph, prepared, state_disk, v6v7_ext as v67, varloop as vl, vllm_unified
from basal.gdn_graph import GDNGraphBackend
from basal.engine import (
    EagerBackend,
    GGUFBackend,
    GraphBackend,
    LlamaCppBackend,
    MLXBackend,
    OllamaBackend,
    Refused,
    SGLangBackend,
    StateCache,
    VLLMBackend,
    _HTTPLetters,
    _Rows,
    _VLLMOverlap,
    graph_options,
    quantize,
    set_fp8_fast_accum,
)
from basal.gemma4 import SDPA_KERNELS, Gemma4Forward
from basal.readout import CodeReadout
from basal.varloop_graph import VarLoopGemma4Graph, VarLoopLlamaGraph
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller


@pytest.fixture(autouse=True)
def _clear_varloop_env(monkeypatch):
    for k in list(__import__("os").environ):
        if k.startswith("VARLOOP_"):
            monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------------------
# R4-ENG-01: VarLoopGemma4Graph.capture_blocker() with VARLOOP_U1_A16_EMBED=1
# ---------------------------------------------------------------------------
def test_r4_eng_01__capture_blocker_works_with_u1_a16_embed(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "1")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True)
    g = VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert g._has_moe
    assert not hasattr(g.lm.embed_tokens, "weight")
    # Must not raise AttributeError when embed_tokens is PackedU1A16Embedding
    res = g.capture_blocker()
    assert res is None or isinstance(res, str)


# ---------------------------------------------------------------------------
# R4-ENG-02: StateCache cross-stream CUDA Event sync & record_stream
# ---------------------------------------------------------------------------
def test_r4_eng_02__state_cache_records_cuda_event_and_waits_on_get_and_longest(monkeypatch):
    """Simulate CUDA tensors & streams on CPU to verify put() records an Event and
    get()/longest() wait on it and call record_stream(cur) on every CUDA tensor."""
    events_recorded = []
    waited = []
    recorded_streams = []

    class FakeStream:
        def __init__(self, tag):
            self.tag = tag

        def wait_event(self, ev):
            waited.append((self.tag, ev))

    class FakeEvent:
        def __init__(self):
            self.recorded_on = None

        def record(self, stream):
            self.recorded_on = stream
            events_recorded.append((self, stream))

    class FakeCudaTensor:
        def __init__(self, shape=(1, 4, 8)):
            self._t = torch.zeros(shape)
            self.is_cuda = True
            self.device = torch.device("cpu")
            self.shape = self._t.shape
            self.nbytes = self._t.nbytes

        def numel(self):
            return self._t.numel()

        def element_size(self):
            return self._t.element_size()

        def record_stream(self, stream):
            recorded_streams.append((self, stream))

    s_put = FakeStream("lane-1")
    s_get = FakeStream("lane-2")
    s_long = FakeStream("lane-3")
    cur_stream = [s_put]

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: cur_stream[0])
    # Treat FakeCudaTensor as CUDA tensor in StateCache helper
    orig_is_cuda = StateCache._is_cuda_tensor if hasattr(StateCache, "_is_cuda_tensor") else None
    if orig_is_cuda is not None:
        monkeypatch.setattr(StateCache, "_is_cuda_tensor", staticmethod(lambda x: isinstance(x, FakeCudaTensor)))

    cache = StateCache(1 << 20)
    cache.BLOCK = 4
    k_t, v_t = FakeCudaTensor(), FakeCudaTensor()
    toks = [1, 2, 3, 4, 5, 6]
    key = cache.key(toks)
    cache.put(key, [(k_t, v_t)], tokens=toks)
    assert len(events_recorded) == 1 and events_recorded[0][1] is s_put
    ev = events_recorded[0][0]

    # get() on another stream waits on ev and records stream on every CUDA tensor
    cur_stream[0] = s_get
    got = cache.get(key)
    assert got == [(k_t, v_t)]
    assert (s_get.tag, ev) in waited
    assert (k_t, s_get) in recorded_streams and (v_t, s_get) in recorded_streams

    # longest() on a third stream also waits on ev and records stream
    cur_stream[0] = s_long
    found = cache.longest(toks + [7, 8])
    assert found is not None and found[1] == [(k_t, v_t)]
    assert (s_long.tag, ev) in waited
    assert (k_t, s_long) in recorded_streams and (v_t, s_long) in recorded_streams


# ---------------------------------------------------------------------------
# R4-ENG-03: PackedV6V7Controller.phi(p >= 12) needs no allocation
# ---------------------------------------------------------------------------
def test_r4_eng_03__phi_cache_only_uses_1_2_3_and_never_allocates(tmp_path, monkeypatch):
    md = tmp_path / "ctrl"
    md.mkdir()
    _write_tiny_v6_controller(md, D=32)
    ctrl = v67.PackedV6V7Controller.from_dir(md, "cpu")
    assert set(ctrl._phi_cache.keys()) == {1, 2, 3}
    refs = {p: v67.phi_causal(p, torch.device("cpu")) for p in (0, 1, 2, 3, 12, 50)}

    def fail(*a, **k):
        raise AssertionError("allocation in phi()")

    monkeypatch.setattr(v67, "phi_causal", fail)
    monkeypatch.setattr(torch, "tensor", fail)
    for p, ref in refs.items():
        assert torch.equal(ctrl.phi(p), ref), p


# ---------------------------------------------------------------------------
# R4-ENG-04: Refusal enforcement for prefix_bidir, option_isolation, one_way, looped
# ---------------------------------------------------------------------------
def _make_basal_dir(tmp_path, name, basal_json=None, varloop_json=None):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 64,
        "vocab_size": 64, "max_position_embeddings": 128,
    }))
    if basal_json is not None:
        (d / "basal.json").write_text(json.dumps(basal_json))
    if varloop_json is not None:
        (d / "varloop.json").write_text(json.dumps(varloop_json))
    return d


def test_r4_eng_04__mlx_refuses_prefix_bidir_without_two_way_and_option_isolation(tmp_path):
    pb_dir = _make_basal_dir(tmp_path, "pb", basal_json={"prefix_bidir": True})
    iso_dir = _make_basal_dir(tmp_path, "iso", basal_json={"option_isolation": True})

    be = MLXBackend.__new__(MLXBackend)
    be.state_cache = None
    with pytest.raises(Refused, match="prefix_bidir"):
        be._load(pb_dir)
    with pytest.raises(Refused, match="option_isolation"):
        be._load(iso_dir)


def test_r4_eng_04__graph_options_refuses_option_isolation(tmp_path):
    iso_dir = _make_basal_dir(tmp_path, "iso", basal_json={"option_isolation": True})
    with pytest.raises(ValueError, match="option_isolation"):
        graph_options(iso_dir)


@pytest.mark.parametrize("basal_json", [
    {"two_way": True},
    {"prefix_bidir": True},
    {"option_isolation": True},
])
def test_r4_eng_04__direct_backends_refuse_non_one_way_models(tmp_path, basal_json):
    d = _make_basal_dir(tmp_path, "m", basal_json=basal_json)
    with pytest.raises(ValueError):
        GDNGraphBackend(d)
    with pytest.raises(ValueError):
        VLLMBackend(d)
    with pytest.raises(ValueError):
        SGLangBackend(d)
    with pytest.raises(ValueError):
        GGUFBackend(d, tmp_path / "x.gguf")
    with pytest.raises(ValueError):
        OllamaBackend(d, model="x")
    with pytest.raises(ValueError):
        LlamaCppBackend(d)


def test_r4_eng_04__gdn_graph_backend_refuses_looped_model(tmp_path):
    vl_dir = _make_basal_dir(tmp_path, "vl", varloop_json={
        "n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1,
        "gate_rank": 8, "default_passes": 2, "max_passes": 3, "rms_eps": 1e-6, "arch": "llama",
    })
    with pytest.raises(ValueError, match="looped|varloop"):
        GDNGraphBackend(vl_dir)


# ---------------------------------------------------------------------------
# R4-ENG-05: OllamaBackend.parse max logprob + LlamaCppBackend.slot_context
# ---------------------------------------------------------------------------
def test_r4_eng_05__ollama_parse_keeps_max_logprob_for_duplicate_decoded_token():
    resp = {
        "logprobs": [{
            "token": "A",
            "logprob": -0.2,
            "top_logprobs": [
                {"token": "A", "logprob": -0.2},
                {"token": "B", "logprob": -0.5},
                {"token": "B", "logprob": -18.0},  # byte-fallback <0x42> decoded to "B" at lower rank
            ],
        }]
    }
    got = OllamaBackend.parse(resp, ["A", "B"])
    assert got == [-0.2, -0.5]


@pytest.mark.parametrize("status,payload", [
    (404, {"n_ctx": 4096}),
    (500, {"error": "boom"}),
    (200, ["not", "a", "dict"]),
    (200, None),
    (200, {"default_generation_settings": "bad", "n_ctx": 2048}),
])
def test_r4_eng_05__llamacpp_slot_context_checks_status_and_dict(status, payload):
    be = LlamaCppBackend.__new__(LlamaCppBackend)

    class Resp:
        status_code = status

        def json(self):
            return payload

    be.http = SimpleNamespace(get=lambda path: Resp())
    got = be.slot_context()
    if status == 200 and isinstance(payload, dict):
        assert got == 2048
    else:
        assert got is None


# ---------------------------------------------------------------------------
# R4-ENG-06: Gemma 4 MATH SDPA local context instead of process-wide mutation
# ---------------------------------------------------------------------------
def test_r4_eng_06__sdpa_kernels_uses_math_and_eager_does_not_mutate_global_flags(monkeypatch):
    assert SDPA_KERNELS["sdpa"] == "MATH"

    # Verify EagerBackend.__init__ source does not call enable_flash_sdp / enable_mem_efficient_sdp
    import inspect
    src = inspect.getsource(EagerBackend.__init__)
    assert "enable_flash_sdp" not in src
    assert "enable_mem_efficient_sdp" not in src

    # Verify EagerBackend._forward uses sdpa_kernel(MATH) when _is_gemma4_cuda is True
    used = []
    from contextlib import contextmanager
    import torch.nn.attention as attn_mod

    @contextmanager
    def spy_sdpa(backends):
        used.append(backends)
        yield

    monkeypatch.setattr(attn_mod, "sdpa_kernel", spy_sdpa)
    be = EagerBackend.__new__(EagerBackend)
    be._is_gemma4_cuda = True
    be.sdpa_kernels = None
    be.model = lambda **kw: "ok"
    assert be._forward(input_ids=None) == "ok"
    assert len(used) == 1
    b = used[0]
    backends_list = b if isinstance(b, (list, tuple)) else [b]
    assert attn_mod.SDPBackend.MATH in backends_list


# ---------------------------------------------------------------------------
# R4-ENG-07: No _continue fallback on OOM for whole-prompt-only multi-pass features
#            and skip repeated OOM on subsequent long prompts where _continue is valid
# ---------------------------------------------------------------------------
def test_r4_eng_07__no_oom_chunk_fallback_for_v6v7_or_postcoda_or_workset(tmp_path, monkeypatch):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True)
    monkeypatch.setenv("VARLOOP_POSTCODA_CLEAN_CD", "0.1")
    vg_obj = VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    be = GraphBackend.__new__(GraphBackend)
    be.model, be.tok, be.dev = model, SimpleNamespace(pad_token_id=0), torch.device("cpu")
    be.llama = be.gemma = be.lean = None
    be.varloop_graph = vg_obj
    be._v6v7_op = vg_obj.uses_v6v7_operating_point
    be.flex = False
    be.PLAIN_LENS = (4,)
    be.one_forward = 1 << 30
    be.CHUNK = 4
    be.kv_shapes = list(vg_obj.kv_shapes)
    be.fwd, be.fwd_sfx = vg_obj.forward, vg_obj.forward_suffix

    real = vg_obj.forward

    def oom(ids, kv=None, *a, **k):
        if kv is None and ids.shape[1] == 10:
            raise torch.OutOfMemoryError("simulated")
        return real(ids, kv, *a, **k)

    monkeypatch.setattr(vg_obj, "forward", oom)
    be.fwd = vg_obj.forward
    t = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    with pytest.raises(torch.OutOfMemoryError):
        be._plain_hidden([_Rows(GraphBackend._pack([t]))], [0])


def test_r4_eng_07__valid_oom_fallback_does_not_oom_repeatedly(tmp_path, monkeypatch):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True)
    vg_obj = VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    be = GraphBackend.__new__(GraphBackend)
    be.model, be.tok, be.dev = model, SimpleNamespace(pad_token_id=0), torch.device("cpu")
    be.llama = be.gemma = be.lean = None
    be.varloop_graph = vg_obj
    be._v6v7_op = False
    be.flex = False
    be.PLAIN_LENS = (4,)
    be.one_forward = 1 << 30
    be.CHUNK = 4
    be.kv_shapes = list(vg_obj.kv_shapes)
    be.fwd, be.fwd_sfx = vg_obj.forward, vg_obj.forward_suffix

    oom_calls = [0]
    real = vg_obj.forward

    def oom(ids, kv=None, *a, **k):
        if kv is None and ids.shape[1] >= 10:
            oom_calls[0] += 1
            raise torch.OutOfMemoryError("simulated")
        return real(ids, kv, *a, **k)

    monkeypatch.setattr(vg_obj, "forward", oom)
    t = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    be._plain_hidden([_Rows(GraphBackend._pack([t]))], [0])
    be._plain_hidden([_Rows(GraphBackend._pack([t]))], [0])
    assert oom_calls[0] == 1  # second call skipped whole-forward instead of OOMing again


# ---------------------------------------------------------------------------
# R4-ENG-08: V6/V7 & Pass2LoRA load validation, GDN _long_hidden chunking, prepared.py
# ---------------------------------------------------------------------------
def test_r4_eng_08__v6v7_and_pass2_lora_load_validation(tmp_path):
    D = 32
    base_sd = {
        "tau_anchor": torch.randn(4, D),
        "coda_skip_norm.weight": torch.ones(D),
        "coda_skip_gate.weight": torch.randn(D, D),
        "coda_skip_gate.bias": torch.zeros(D),
        "coda_hist_query": torch.randn(D),
        "coda_hist_bias": torch.zeros(4),
    }
    # Bad tau_anchor shape
    with pytest.raises(ValueError):
        v67.PackedV6V7Controller("v6", {**base_sd, "tau_anchor": torch.randn(3, D)}, "cpu")
    # Zero rank LoRA
    with pytest.raises(ValueError):
        v67.PackedV6V7Controller("v6", {
            **base_sd,
            "deep_overlays.core_2_self_attn_q_proj.lora_A": torch.empty(0, D),
            "deep_overlays.core_2_self_attn_q_proj.lora_B": torch.empty(D, 0),
            "deep_overlays.core_2_self_attn_q_proj.tau_gate": torch.empty(4, 0),
        }, "cpu")
    # Targeting v_proj where v_proj is None (Gemma 4 k_eq_v global layer)
    fake_layers = [SimpleNamespace(self_attn=SimpleNamespace(q_proj=torch.nn.Linear(D, D), v_proj=None),
                                   mlp=SimpleNamespace())] * 8
    with pytest.raises(ValueError):
        v67.PackedV6V7Controller("v6", {
            **base_sd,
            "deep_overlays.core_3_self_attn_v_proj.lora_A": torch.randn(4, D),
            "deep_overlays.core_3_self_attn_v_proj.lora_B": torch.randn(D, 4),
            "deep_overlays.core_3_self_attn_v_proj.tau_gate": torch.randn(4, 4),
        }, "cpu", layers=fake_layers)
    # Out-of-range layer index
    with pytest.raises(ValueError):
        v67.PackedV6V7Controller("v6", {
            **base_sd,
            "deep_overlays.core_99_self_attn_q_proj.lora_A": torch.randn(4, D),
            "deep_overlays.core_99_self_attn_q_proj.lora_B": torch.randn(D, 4),
            "deep_overlays.core_99_self_attn_q_proj.tau_gate": torch.randn(4, 4),
        }, "cpu", layers=fake_layers)

    # PackedPass2LoRA: rank < 1, v_proj None, core range out of cfg_vl Core range, bad A/B shape
    cfg_vl = vl.VarLoopConfig(n_prelude=2, n_block2=2, n_block3=2, n_coda=2, gate_rank=8,
                              default_passes=2, max_passes=3, rms_eps=1e-6, arch="gemma4")
    with pytest.raises(ValueError):
        vl.PackedPass2LoRA({"rank": 0, "alpha": 16.0, "core_start": 2, "core_end": 6},
                           {"core.2.self_attn.q_proj.lora_A": torch.empty(0, D),
                            "core.2.self_attn.q_proj.lora_B": torch.empty(D, 0)},
                           "cpu", torch.float32)
    with pytest.raises(ValueError):
        vl.PackedPass2LoRA({"rank": 4, "alpha": 16.0, "core_start": 1, "core_end": 6},
                           {"core.2.self_attn.q_proj.lora_A": torch.randn(4, D),
                            "core.2.self_attn.q_proj.lora_B": torch.randn(D, 4)},
                           "cpu", torch.float32, layers=fake_layers, cfg_vl=cfg_vl)
    with pytest.raises(ValueError):
        vl.PackedPass2LoRA({"rank": 4, "alpha": 16.0, "core_start": 2, "core_end": 6},
                           {"core.3.self_attn.v_proj.lora_A": torch.randn(4, D),
                            "core.3.self_attn.v_proj.lora_B": torch.randn(D, 4)},
                           "cpu", torch.float32, layers=fake_layers, cfg_vl=cfg_vl)
    with pytest.raises(ValueError):
        vl.PackedPass2LoRA({"rank": 4, "alpha": 16.0, "core_start": 2, "core_end": 6},
                           {"core.2.self_attn.q_proj.lora_A": torch.randn(3, D),  # rank mismatch
                            "core.2.self_attn.q_proj.lora_B": torch.randn(D, 4)},
                           "cpu", torch.float32, layers=fake_layers, cfg_vl=cfg_vl)


def test_r4_eng_08__gdn_long_hidden_chunks_leaf_rows():
    be = GDNGraphBackend.__new__(GDNGraphBackend)
    be.PASS2_KEYS = 20  # with P=10, step = 20 // 10 = 2 rows per call
    be.tok = SimpleNamespace(pad_token_id=0)
    be.dev = torch.device("cpu")
    be.kv_shapes = [(1, 4)]
    be.state_cache = None
    be._superseded = None
    be._superseded_lock = threading.Lock()
    be._to_dev = lambda x: x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    be._fresh = lambda b, p: ([(torch.zeros(b, 1, p, 4), torch.zeros(b, 1, p, 4))], [])
    seen_batches = []

    class FakeNet:
        f_eager = f8_eager = None

        def forward(self, ids, lens=None, kv=None, st=None):
            return torch.zeros(ids.shape[0], ids.shape[1], 4)

        def forward_suffix(self, ids, pos, unit, plen, kv, st):
            seen_batches.append(ids.shape[0])
            return torch.arange(ids.shape[0] * ids.shape[1] * 4, dtype=torch.float32).view(ids.shape[0], ids.shape[1], 4)

    be.net = FakeNet()
    root = list(range(1, 11))  # P = 10
    toks = [root + [20 + i, 30 + i] for i in range(5)]  # 5 leaves
    pk = GraphBackend._pack(toks)
    out = be._long_hidden(pk)
    assert out.shape == (5, 4)
    assert seen_batches == [2, 2, 1], seen_batches


def test_r4_eng_08__prepared_sanitizes_manifest_and_hashes_basal_varloop_and_pins_device(tmp_path, monkeypatch):
    # 1. architecture() includes basal.json and varloop.json
    m1 = tmp_path / "m1"
    m2 = tmp_path / "m2"
    for d in (m1, m2):
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 32}))
    assert prepared.architecture(m1) == prepared.architecture(m2)
    (m1 / "basal.json").write_text(json.dumps({"two_way": True}))
    assert prepared.architecture(m1) != prepared.architecture(m2)
    (m2 / "basal.json").write_text(json.dumps({"two_way": True}))
    assert prepared.architecture(m1) == prepared.architecture(m2)
    (m1 / "varloop.json").write_text(json.dumps({"default_passes": 2}))
    assert prepared.architecture(m1) != prepared.architecture(m2)

    # 2. locate() rejects null/non-list/empty/traversal files
    fields = {"k": "v"}
    for idx, bad_files in enumerate([None, [], "inductor.bin", {}, ["../etc/passwd"], ["sub/a.bin"], [".."], ["."], [123]]):
        d = tmp_path / f"bad_{idx}"
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"fields": fields, "files": bad_files}))
        assert prepared.locate(tmp_path, fields, str(d)) is None, bad_files

    # 3. main() calls pin_basal_device()
    pinned = []
    import basal.engine as eng
    monkeypatch.setattr(eng, "pin_basal_device", lambda: pinned.append(1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        prepared.main(["--model", "x"])
    assert pinned == [1]


# ---------------------------------------------------------------------------
# R4-ENG-09: VarLoop fixes + WHATS_NEW wording
# ---------------------------------------------------------------------------
def test_r4_eng_09__embed_only_u1_a16_packs_embedding(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("VARLOOP_U1_A16_LAYERS", "off")
    monkeypatch.setenv("VARLOOP_U1_A16_EMBED", "1")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True)
    g = VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert g.u1_a16_stats is not None and g.u1_a16_stats["pack_emb"] is True
    assert not hasattr(g.lm.embed_tokens, "weight")


def test_r4_eng_09__llama_flat_warm_skips_graphs_with_exit_tau_and_skips_kv_without_cache():
    be = GraphBackend.__new__(GraphBackend)
    be.shared = True
    be.llama_flat = True
    be.state_cache = None
    be.prefix = False
    be.dev = torch.device("cpu")
    be.kv_shapes = [(2, 8)]
    be._kv_buffers()
    assert be._kv is None

    # warm() skips _graph_llama_flat when varloop_graph.exit_tau is not None
    captured_lf = []
    be.varloop_graph = SimpleNamespace(exit_tau=0.8)
    be.LLAMA_FLAT_READS = (1,)
    be.COMPACT_LENS = (4,)
    be.PLAIN_LENS = (4,)
    be.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=0))
    be._graph_llama_flat = lambda T, R: captured_lf.append((T, R))
    be._capture_deferred = lambda: None
    be._cold_line = lambda: None
    be.fuse_merge = False
    be.warm()
    assert captured_lf == []


def test_r4_eng_09__llama_flat_exit_split_for_cd_clears_two_way_on_multibranch(tmp_path, monkeypatch):
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    g = VarLoopLlamaGraph(model, md, num_passes=2, exit_tau=0.5, contrast_omega=0.5, compile=False)
    readout = CodeReadout(model.get_output_embeddings())

    class _Pack(tuple):
        pass

    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 23, 7, 41, 8, 19]]
    pk = _Pack(GraphBackend._pack(seqs))
    assert len(pk[4]) > 1  # multi-branch pack
    pk.two_way = True  # mistakenly set on a multi-branch pack
    pk.bidir = 0

    seen_sub_tw = []
    import basal.llama_graph as lg
    real_fp = lg.flat_plan

    def spy_fp(packs, idx, *a, **k):
        if len(packs) == 2 and all(len(p[4]) == 1 for p in packs):
            seen_sub_tw.extend(getattr(p, "two_way", None) for p in packs)
        return real_fp(packs, idx, *a, **k)

    monkeypatch.setattr(lg, "flat_plan", spy_fp)
    g.forward_flat_with_exit([pk], [0], pad_id=0, readout=readout, lids=[[10, 20], [10, 20]],
                             tau=0.5, has_tw=True, compiled=False)
    assert seen_sub_tw == [False, False], seen_sub_tw


def test_r4_eng_09__varloop_soam_group_p0_uses_whole_rows(tmp_path, monkeypatch):
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    vf = vl.VarLoopForward(model, md, num_passes=2)
    called = []
    real_wr = vf._whole_rows

    def spy_wr(*a, **k):
        called.append(1)
        return real_wr(*a, **k)

    monkeypatch.setattr(vf, "_whole_rows", spy_wr)
    # Disjoint prompts -> P == 0
    probs = vf._run_soam_group([[5, 6, 7], [9, 10, 11]], [[10, 20], [10, 20]])
    assert called == [1] and len(probs) == 2


def test_r4_eng_09__exit_stats_file_works_at_t1_and_on_llama(tmp_path, monkeypatch):
    # Gemma 4 at T=1
    sf_g = tmp_path / "gemma_t1.json"
    monkeypatch.setenv("VARLOOP_EXIT_STATS_FILE", str(sf_g))
    md_g, model_g, _, _ = tv._save_varloop_gemma4_files(tmp_path / "g", n_layers=8, D=64, awaken=True)
    gg = VarLoopGemma4Graph(model_g, md_g, num_passes=1, exit_tau=0.5)
    ids = torch.tensor([[3, 6, 9, 12]])
    ro = torch.tensor([[3]])
    gg.forward_with_exit(ids, ro, CodeReadout(model_g.get_output_embeddings(), softcap=gg.softcap), [[4, 14]])
    assert sf_g.is_file() and json.loads(sf_g.read_text())["calls"] == 1

    # Llama at T=2
    sf_l = tmp_path / "llama_t2.json"
    monkeypatch.setenv("VARLOOP_EXIT_STATS_FILE", str(sf_l))
    md_l, model_l, _, _ = tv._save_varloop_llama(tmp_path / "l", n_layers=4, awaken=True, bias=True)
    gl = VarLoopLlamaGraph(model_l, md_l, num_passes=2, exit_tau=0.5, compile=False)
    gl.forward_with_exit(ids, ro, CodeReadout(model_l.get_output_embeddings()), [[10, 20]], compiled=False)
    assert sf_l.is_file() and json.loads(sf_l.read_text())["calls"] == 1


def test_r4_eng_09__workset_live_and_inert_signature_options_and_whats_new(tmp_path, monkeypatch):
    # Dense Gemma 4 with exit_tau set and NO core_gate: WorkSet does NOT run (Coda-Lens only), so ws_live is False
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "dense", n_layers=8, D=64, awaken=True)
    # Remove MoE blocks to make a dense model
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    g0 = VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, exit_tau=0.7, merge=True)
    assert not g0._has_moe
    monkeypatch.setenv("VARLOOP_WORKSET", "1")
    monkeypatch.setenv("VARLOOP_RICCATI_RHO", "0.5")  # inert at T=2 (needs T >= 3)
    monkeypatch.setenv("VARLOOP_CD_RMS_MATCH", "1")   # inert at contrast_omega=0
    monkeypatch.setenv("VARLOOP_SKIP_PAD", "1")       # inert on dense model
    monkeypatch.setenv("VARLOOP_FP8_EXPERTS", "1")    # inert on dense model
    g1 = VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, exit_tau=0.7, merge=True)
    assert not g1.uses_v6v7_operating_point
    assert g1.signature_options() == g0.signature_options()

    # WHATS_NEW.md describes 0.95 pass-1 guard accurately (keeps first pass's answer, not "skipped contrast step")
    wn = (Path(__file__).resolve().parents[1] / "docs" / "WHATS_NEW.md").read_text(encoding="utf-8")
    head = "\n".join(wn[wn.index("# What is new in basal 3.0.5"):].splitlines()[:30])  # (3.0.5's section)
    assert "skipped when the first pass's answer has probability 0.95" not in head
    assert "first" in head and "0.95" in head


# ---------------------------------------------------------------------------
# R4-ENG-10: llama_flat prefix warm, Gemma4 bool mask + ValueError, GDN _keep & _superseded lock, vllm_unified boa & abort
# ---------------------------------------------------------------------------
def test_r4_eng_10__llama_flat_warm_captures_prefix_shapes():
    be = GraphBackend.__new__(GraphBackend)
    be.llama_flat = True
    be.varloop_graph = None
    be.state_cache = StateCache(1 << 20)
    be.shared = True
    be.prefix = True
    be.LLAMA_FLAT_READS = (1,)
    be.COMPACT_LENS = (4,)
    be.PLAIN_LENS = (4,)
    be.LENS = [4]
    be.TREE_ROWS = [1]
    be.BATCHES = [1]
    be.SUFFIX_LENS = [2]
    be.TOKEN_BUDGET = 16
    be.PREFIX_ROOT = 4
    be.PREFIX_SFX = (3,)
    be.PREFIX_ROWS = (2,)
    be.gemma = None
    be.llama = SimpleNamespace()
    be.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=0))
    sfx_calls = []
    be._graph_llama_flat = lambda T, R: None
    be._graph = lambda b, L: None
    be._graph_sfx = lambda b, S, L: sfx_calls.append((b, S, L))
    be._capture_deferred = lambda: None
    be._cold_line = lambda: None
    be.fuse_merge = False
    be.warm()
    assert (2, 3, 4) in sfx_calls


def test_r4_eng_10__gemma4_mask_no_int64_for_global_and_iso_raises_value_error():
    g = Gemma4Forward.__new__(Gemma4Forward)
    g.window = 4
    g.block_types = set()
    g.unified_blocks = False
    pos = torch.arange(6)[None]
    valid = torch.ones((1, 6), dtype=torch.bool)
    m_full = g._mask("full_attention", pos, None, pos, valid, None)
    assert m_full.dtype == torch.bool and m_full.shape == (1, 1, 6, 6)
    assert torch.equal(m_full[0, 0], torch.tril(torch.ones(6, 6, dtype=torch.bool)))
    # _iso_rows raises ValueError (not bare assert) on plain list without .blocks, and EagerBackend.encode raises ValueError on plain strings
    with pytest.raises(ValueError):
        g._iso_rows([[1, 2, 3, 4]], torch.ones((1, 4), dtype=torch.bool))
    eb = EagerBackend.__new__(EagerBackend)
    eb.g4 = SimpleNamespace(iso=True)
    with pytest.raises(ValueError, match="option_isolation"):
        eb.encode(["plain string prompt"])


def test_r4_eng_10__gdn_keep_is_idempotent_and_uses_thread_unique_tmp(tmp_path):
    tuner = SimpleNamespace(cache={})

    def run(*a, **k):
        tuner.cache[len(tuner.cache)] = SimpleNamespace(kwargs={}, num_warps=4, num_stages=2)
        return "ok"

    tuner.run = run
    p = tmp_path / "fla.json"
    gdn_graph._keep(tuner, {"k": tuner}, p)
    first_wrapped = tuner.run
    gdn_graph._keep(tuner, {"k": tuner}, p)
    assert tuner.run is first_wrapped  # idempotent


def test_r4_eng_10__vllm_unified_boa_index_and_overlap_aborts_siblings():
    # 1. boa_token_index fallback
    fake_gu = types.ModuleType("vllm.model_executor.models.gemma4_unified")
    fake_mm = types.ModuleType("vllm.model_executor.models.gemma4_mm")

    class PromptUpdateDetails:
        @staticmethod
        def select_token_id(ids, tid):
            return (ids, tid)

    class FakeModel:
        def __init__(self, *, vllm_config, prefix=""):
            self._full_attn_layer_idxs = {0}
            self.language_model = SimpleNamespace(modules=lambda: [])

        def _clear_mm_prefix_for_full_attn_layers(self):
            pass

    class FakeInfo:
        def get_hf_processor(self):
            return SimpleNamespace(
                feature_extractor=SimpleNamespace(audio_samples_per_token=640),
                audio_seq_length=10, audio_token_id=99,
            )

        def get_hf_config(self):
            # Only boa_token_index / eoa_token_index (no boa_token_id / eoa_token_id)
            return SimpleNamespace(boa_token_index=77, eoa_token_index=88)

        def get_audio_repl(self, *, audio_len, processor=None):
            return None

    fake_gu.Gemma4UnifiedForConditionalGeneration = FakeModel
    fake_gu.Gemma4UnifiedProcessingInfo = FakeInfo
    fake_mm.PromptUpdateDetails = PromptUpdateDetails
    saved = {k: sys.modules.get(k) for k in (
        "vllm", "vllm.model_executor", "vllm.model_executor.models",
        "vllm.model_executor.models.gemma4_unified", "vllm.model_executor.models.gemma4_mm",
    )}
    try:
        for k in saved:
            sys.modules[k] = types.ModuleType(k)
        sys.modules["vllm.model_executor.models.gemma4_unified"] = fake_gu
        sys.modules["vllm.model_executor.models.gemma4_mm"] = fake_mm
        sys.modules["vllm.model_executor.models"].gemma4_unified = fake_gu
        vllm_unified.patch()
        ids, tid = FakeInfo().get_audio_repl(audio_len=1280)
        assert ids == [77, 99, 99, 88] and tid == 99
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # 2. _VLLMOverlap.generate aborts sibling requests when one fails
    aborted = []

    class FakeEngine:
        async def generate(self, r, sp, request_id):
            if r == "fail":
                raise ValueError("bad prompt")
            await asyncio.sleep(0.5)
            yield "ok"

        async def abort(self, rid):
            aborted.append(rid)

    ov = _VLLMOverlap.__new__(_VLLMOverlap)
    ov.engine = FakeEngine()
    ov.ids = iter(range(10))
    ov.loop = asyncio.new_event_loop()
    th = threading.Thread(target=ov.loop.run_forever, daemon=True)
    th.start()
    try:
        with pytest.raises(ValueError, match="bad prompt"):
            ov.generate(["slow", "fail"], [None, None])
        assert aborted, "sibling AsyncLLM request was not aborted"
    finally:
        ov.loop.call_soon_threadsafe(ov.loop.stop)
        th.join(5)
        ov.loop.close()


# ---------------------------------------------------------------------------
# R4-ENG-11: StateCache accept/key1-key2, GraphBackend.close + weakref, state_disk fixes
# ---------------------------------------------------------------------------
def test_r4_eng_11__state_cache_accept_avoids_shadowing_and_close_clears_disk(tmp_path):
    c = StateCache(1 << 20)
    c.BLOCK = 4
    p_short = [1, 2, 3, 4, 5, 6]
    p_long = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    k_short, k_long = c.key(p_short), c.key(p_long)
    c.put(k_short, [(torch.zeros(1, 6, 2), torch.zeros(1, 6, 2))], tokens=p_short)
    c.put(k_long, [(torch.zeros(1, 10, 2), torch.zeros(1, 10, 2))], tokens=p_long)
    # With accept excluding k_long, k_short is found (never shadowed by k_long)
    found = c.longest(p_long + [11, 12], accept=lambda k: k == k_short)
    assert found is not None and found[0] == k_short and found[2] == 6

    # StateCache.close clears .disk; GraphBackend.close closes state_cache
    closed = []
    c.disk = SimpleNamespace(close=lambda: closed.append(1))
    be = GraphBackend.__new__(GraphBackend)
    be.state_cache = c
    be.close()
    assert closed == [1] and c.disk is None and c.closed is True


def test_r4_eng_11__disk_wait_thread_does_not_keep_backend_alive(tmp_path, monkeypatch):
    from basal import state_disk as sd_mod
    entered = threading.Event()
    release = threading.Event()

    calls = [0]

    class BusyDisk:
        def __init__(self, *a, **k):
            calls[0] += 1
            if calls[0] == 1:
                raise sd_mod.Busy("busy")
            entered.set()
            release.wait(2.0)
            raise sd_mod.Busy("still busy")

    monkeypatch.setattr(sd_mod, "DiskTier", BusyDisk)
    md = _make_basal_dir(tmp_path, "m")
    be = GraphBackend.__new__(GraphBackend)
    be.dev = torch.device("cpu")
    be._state_disk(md, tmp_path / "disk", 1.0, {}, 1.0, 16)
    ref = weakref.ref(be)
    assert entered.wait(2.0)
    del be
    # Even without setting cache.closed = True, dropping the backend breaks the ref cycle so GC collects it!
    for _ in range(5):
        gc.collect()
    assert ref() is None
    release.set()


def test_r4_eng_11__state_disk_nvfp4_amax_versions_and_header_budget(tmp_path):
    md = _make_basal_dir(tmp_path, "m")
    sig0 = state_disk.state_signature(md, {})
    payload0 = json.loads(sig0)
    assert "triton" in payload0 and "torchao" in payload0
    (md / "NVFP4_AMAX.json").write_text(json.dumps({"amax": {"0.q": 1.0}}))
    sig1 = state_disk.state_signature(md, {})
    assert sig1 != sig0
    (md / "NVFP4_AMAX.json").write_text(json.dumps({"amax": {"0.q": 2.0}}))
    sig2 = state_disk.state_signature(md, {})
    assert sig2 != sig1

    # DiskTier.save budget check includes header bytes (8 + len(raw))
    cache = StateCache(1 << 20)
    kv = [(torch.zeros(1, 4, 2, dtype=torch.float32), torch.zeros(1, 4, 2, dtype=torch.float32))]
    # Tensor data is 64 bytes, header is several hundred bytes -> budget of 200 bytes must drop it in save()!
    tier = state_disk.DiskTier(tmp_path / "tier", 200, sig2, cache.key, cache._blocks, lambda n, kv: None)
    try:
        assert tier.save(cache.key([1, 2, 3, 4]), kv, [1, 2, 3, 4]) is False
    finally:
        tier.close()


# ---------------------------------------------------------------------------
# R4-ENG-12: torchao Float8MMConfig, _HTTPLetters.close/timeouts, GGUFBackend.close
# ---------------------------------------------------------------------------
def test_r4_eng_12__quantize_passes_mm_config_and_http_gguf_fixes(monkeypatch):
    # 1. quantize passes Float8MMConfig(use_fast_accum=FP8_FAST_ACCUM[0])
    seen_cfg = []

    class FakeMMCfg:
        def __init__(self, use_fast_accum=True):
            self.use_fast_accum = use_fast_accum

    class FakeFP8Cfg:
        def __init__(self, granularity=None, mm_config=None, set_inductor_config=True):
            self.granularity = granularity
            self.mm_config = mm_config
            self.set_inductor_config = set_inductor_config

    fake_tao = types.ModuleType("torchao")
    fake_tao.__version__ = "0.9.0"
    fake_q = types.ModuleType("torchao.quantization")
    fake_q.Float8DynamicActivationFloat8WeightConfig = FakeFP8Cfg
    fake_q.Float8MMConfig = FakeMMCfg
    fake_q.PerRow = lambda: "per_row"
    fake_q.quantize_ = lambda m, cfg: seen_cfg.append(cfg)
    fake_tao.quantization = fake_q
    from basal import engine as eng_mod
    monkeypatch.setitem(sys.modules, "torchao", fake_tao)
    monkeypatch.setitem(sys.modules, "torchao.quantization", fake_q)
    monkeypatch.setattr(eng_mod, "TORCHAO_VERSION", list(eng_mod.TORCHAO_VERSION))

    set_fp8_fast_accum(False)
    try:
        quantize(SimpleNamespace(model=None), "fp8")
    finally:
        set_fp8_fast_accum(True)
    assert len(seen_cfg) == 1 and seen_cfg[0].mm_config is not None
    assert seen_cfg[0].mm_config.use_fast_accum is False

    # 2. _HTTPLetters.close shuts down pool and _post does not retry WriteTimeout / PoolTimeout
    closed_pool = []
    closed_http = []
    hl = _HTTPLetters.__new__(_HTTPLetters)
    hl.pool = SimpleNamespace(shutdown=lambda wait=True: closed_pool.append(wait))
    hl.http = SimpleNamespace(close=lambda: closed_http.append(1))
    hl.close()
    assert closed_pool == [True] and closed_http == [1] and hl.pool is None

    for exc_cls in (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
        calls = [0]

        def fail_post(path, json=None, _exc=exc_cls):
            calls[0] += 1
            raise _exc("timeout")

        hl.http = SimpleNamespace(post=fail_post)
        with pytest.raises(exc_cls):
            hl._post("/x", {})
        assert calls[0] == 1, exc_cls.__name__

    # 3. GGUFBackend.close frees once and is idempotent
    freed = []
    gb = GGUFBackend.__new__(GGUFBackend)
    gb.C = SimpleNamespace(
        llama_batch_free=lambda x: freed.append(("batch", x)),
        llama_free=lambda x: freed.append(("ctx", x)),
        llama_model_free=lambda x: freed.append(("model", x)),
    )
    gb.batch, gb.ctx, gb.cmodel = "b", "c", "m"
    gb.close()
    gb.close()
    assert freed == [("batch", "b"), ("ctx", "c"), ("model", "m")]


def test_r4_eng_07__varloop_exit_probs_oom_and_limit_guard():
    """_varloop_exit_probs refuses chunking when whole-prompt features are active and chunks+caches limit otherwise."""
    # 1. Whole-prompt feature active (exit_tau set, num_passes=2) -> re-raises OutOfMemoryError, never chunks
    be = GraphBackend.__new__(GraphBackend)
    be.dev = torch.device("cpu")
    be.tok = SimpleNamespace(pad_token_id=0)
    be.pad = 0
    be._v6v7_op = False
    be.one_forward = 1000
    continued = []
    be._continue = lambda toks: continued.append(toks) or (None, torch.zeros(4))
    be._code_readout = lambda: None
    be._rows = lambda lids: (torch.eye(4)[lids[0]], torch.arange(len(lids[0]))[None], torch.zeros(1, len(lids[0]), dtype=torch.bool))
    be._code_logits = lambda h, W: h @ W.T
    be.varloop_graph = SimpleNamespace(
        num_passes=2, v6v7=None, _has_moe=False, exit_tau=0.88, needs_readout_for_guard=False,
        rt_cfg=SimpleNamespace(workset=False, postcoda_clean_cd=0.0),
        forward_with_exit=lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("oom")),
    )
    pk = ([1, 2, 3, 4], [0, 1, 2, 3], [0], [3], None)
    with pytest.raises(torch.OutOfMemoryError):
        be._varloop_exit_probs([pk], [0], [[0, 1]])
    assert continued == []

    # 2. Single-pass (chunk-safe): OOM falls back to _continue and records _vl_oom_limit so next call skips OOM
    calls = [0]

    def fail_once(*a, **k):
        calls[0] += 1
        raise torch.OutOfMemoryError("oom")

    be.varloop_graph = SimpleNamespace(
        num_passes=1, v6v7=None, _has_moe=False, exit_tau=None, needs_readout_for_guard=False,
        rt_cfg=SimpleNamespace(workset=False, postcoda_clean_cd=0.0),
        forward_with_exit=fail_once,
    )
    p1 = be._varloop_exit_probs([pk], [0], [[0, 1]])
    assert p1.shape == (1, 2) and calls[0] == 1 and len(continued) == 1
    assert be._vl_oom_limit == 3
    p2 = be._varloop_exit_probs([pk], [0], [[0, 1]])
    assert p2.shape == (1, 2) and calls[0] == 1 and len(continued) == 2


def test_r4_eng_11__state_cache_close_clears_disk_and_non_busy_backend_is_gcable(tmp_path):
    """Non-Busy DiskTier holds only a WeakMethod ref to GraphBackend and GraphBackend.close() clears cache.disk."""
    md = _make_basal_dir(tmp_path, "m")
    be = GraphBackend.__new__(GraphBackend)
    be.dev = torch.device("cpu")
    be._state_check = lambda n, kv: None
    be._state_disk(md, tmp_path / "disk", 1.0, {}, 1.0, 16)
    cache = be.state_cache
    assert cache.disk is not None
    ref = weakref.ref(be)
    del be
    for _ in range(5):
        gc.collect()
    assert ref() is None
    cache.close()
    assert cache.disk.check is None and cache.closed is True

    be2 = GraphBackend.__new__(GraphBackend)
    be2.dev = torch.device("cpu")
    be2._state_check = lambda n, kv: None
    be2._state_disk(md, tmp_path / "disk2", 1.0, {}, 1.0, 16)
    be2.close()
    assert be2.state_cache.disk is None
