"""Packed 4-bit experts (u1a16_gauge_meta.json "expert_format": "had16_int4_g32_v1", basal-cortex-1.0-expert-compact)
and the long-input paths of the compact graph ("quantizer": "had16_mse_int4_g32_v1"), 3.0.6: routing with empty
experts and partial tiles, the checkpoint's validation, the device the kernels launch on, and the checkpoints the new
paths leave as they were (a compact checkpoint without these keys, such as basal-cortex-1.0-ultra-compact, keeps its
3.0.5 path)."""
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from basal import engine
from basal import u1_a16_compact as u1
from basal import varloop_graph_compact as vgc
from basal.compact_experts import PackedExperts

CUDA_TRITON = torch.cuda.is_available() and u1.HAS_TRITON
FORMAT = "had16_int4_g32_v1"


def test_reject_bad_stack():
    mod = SimpleNamespace(gate_up_proj=torch.empty(4, 128, 64))
    sd = {"m.gate_up_proj.qweight": torch.zeros((4, 128, 32), dtype=torch.uint8),
          "m.gate_up_proj.scales": torch.zeros((4, 128, 1), dtype=torch.float16)}
    with pytest.raises(ValueError, match="invalid or missing"):
        PackedExperts.from_checkpoint(mod, "m", sd, torch.eye(16))


# ---------------------------------------------------------------------------------------------------------------------
# The checkpoint: load_u1a16_compact with and without expert_format
# ---------------------------------------------------------------------------------------------------------------------
def _checkpoint(root, *, moe=True, meta=None, drop=(), scales_dtype=torch.float16):
    """A two-layer Gemma 4 text checkpoint in the compact layout: BF16 tensors, a packed linear (as in ultra-compact)
    and each layer's experts as packed stacks (qweight uint8 [E, N, K/2], scales fp16 [E, N, K/32])."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, Gemma4TextConfig
    torch.manual_seed(5)
    cfg = Gemma4TextConfig(vocab_size=256, hidden_size=64, intermediate_size=64, moe_intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                           global_head_dim=32, num_experts=8, top_k_experts=2, enable_moe_block=moe,
                           layer_types=["sliding_attention", "full_attention"], sliding_window=8)
    sd = dict(AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).state_dict())
    sd.pop("lm_head.weight", None)  # (tied to the embedding)
    for k in [k for k in sd if k.endswith(("experts.gate_up_proj", "experts.down_proj"))]:
        e, n, kk = sd.pop(k).shape
        sd[k + ".qweight"] = torch.randint(0, 256, (e, n, kk // 2), dtype=torch.uint8)
        sd[k + ".scales"] = (torch.rand(e, n, kk // 32) * .01).to(scales_dtype)
    q = "model.layers.0.self_attn.q_proj"
    w = sd.pop(q + ".weight")
    sd[q + ".qweight"] = torch.randint(0, 256, (w.shape[0], w.shape[1] // 2), dtype=torch.uint8)
    sd[q + ".scales"] = (torch.rand(w.shape[0], w.shape[1] // 32) * .01).half()
    for k in drop:
        sd.pop(k)
    root.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(root)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(root / "model.safetensors"))
    (root / "u1a16_gauge_meta.json").write_text(json.dumps({"physical_compact": True, **(meta or {})}),
                                                encoding="utf-8")
    return root


def test_a_packed_expert_checkpoint_loads_its_experts_packed(tmp_path):
    model = engine.load_u1a16_compact(_checkpoint(tmp_path / "m", meta={"expert_format": FORMAT}), device="cpu")
    experts = {n: m for n, m in model.named_modules() if n.endswith(".experts")}
    assert len(experts) == 2 and all(isinstance(m, PackedExperts) for m in experts.values())
    ex = next(iter(experts.values()))
    assert (ex.gu_q.shape, ex.gu_s.shape, ex.down_q.shape, ex.down_s.shape) == (
        (8, 128, 32), (8, 128, 2), (8, 64, 32), (8, 64, 2))
    assert ex.gu_q.dtype == torch.uint8 and ex.down_s.dtype == torch.float16
    # (no BF16 copy of the experts is kept: the buffers are the packed ones and nothing else)
    assert dict(ex.named_parameters()) == {} and set(dict(ex.named_buffers())) == {
        "rotation", "gu_q", "gu_s", "down_q", "down_s"}
    with pytest.raises(ValueError, match="require CUDA, Triton and bfloat16"):
        ex(torch.randn(3, 64, dtype=torch.bfloat16), torch.zeros(3, 2, dtype=torch.long), torch.ones(3, 2))
    assert ex(torch.empty(0, 64, dtype=torch.bfloat16), torch.empty(0, 2, dtype=torch.long),
              torch.empty(0, 2)).shape == (0, 64)


@pytest.mark.parametrize("fmt", ["had16_int4_g64_v1", "", "HAD16_INT4_G32_V1", True, 1])
def test_an_unknown_expert_format_is_refused(tmp_path, fmt):
    with pytest.raises(ValueError, match="unsupported packed expert format"):
        engine.load_u1a16_compact(_checkpoint(tmp_path / "m", meta={"expert_format": fmt}), device="cpu")


def test_an_expert_format_on_a_model_without_moe_layers_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unsupported packed expert format.*without MoE layers"):
        engine.load_u1a16_compact(_checkpoint(tmp_path / "m", moe=False, meta={"expert_format": FORMAT}), device="cpu")


def test_packed_experts_without_expert_format_are_refused_not_loaded_as_bf16(tmp_path):
    """A checkpoint with packed experts and no expert_format (or an engine before 3.0.6, which does not read the key)
    stops at the load: its packed tensors are unexpected keys, and the experts' BF16 weights are missing."""
    with pytest.raises(ValueError, match="physical_compact checkpoint mismatch"):
        engine.load_u1a16_compact(_checkpoint(tmp_path / "m"), device="cpu")


@pytest.mark.parametrize("drop", ["model.layers.1.experts.down_proj.scales",
                                  "model.layers.0.experts.gate_up_proj.qweight"])
def test_a_missing_packed_expert_tensor_is_refused(tmp_path, drop):
    with pytest.raises(ValueError, match="invalid or missing packed expert weights"):
        engine.load_u1a16_compact(_checkpoint(tmp_path / "m", meta={"expert_format": FORMAT}, drop=[drop]),
                                  device="cpu")


def test_packed_expert_scales_of_another_dtype_are_refused(tmp_path):
    with pytest.raises(ValueError, match="invalid or missing packed expert weights"):
        engine.load_u1a16_compact(_checkpoint(tmp_path / "m", meta={"expert_format": FORMAT},
                                              scales_dtype=torch.float32), device="cpu")


def test_a_compact_checkpoint_without_expert_format_loads_as_in_3_0_5(tmp_path):
    """ultra-compact's layout: packed linears, no expert_format, no MoE. Nothing of it becomes a PackedExperts."""
    model = engine.load_u1a16_compact(_checkpoint(tmp_path / "m", moe=False), device="cpu")
    q = model.get_submodule("model.layers.0.self_attn.q_proj")
    assert isinstance(q, u1.PackedU1A16Linear)
    assert not any(isinstance(m, PackedExperts) for m in model.modules())


# ---------------------------------------------------------------------------------------------------------------------
# The graph: what the checkpoint's metadata turns on, and what it leaves
# ---------------------------------------------------------------------------------------------------------------------
_ENV = ("VARLOOP_SKIP_PAD", "VARLOOP_FAST_KERNELS", "VARLOOP_WORKSET", "VARLOOP_WORKSET_MIN_LEN",
        "VARLOOP_U1_A16_EMBED", "VARLOOP_P1_CONF_GUARD", "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_FP8_EXPERTS",
        "VARLOOP_U1_A16_LAYERS")


def _graph(tmp_path, monkeypatch, meta, *, packed=False, dense=False, env=None, **kw):
    """The compact graph over the tiny looped Gemma 4 of test_varloop (8 layers, MoE in each), on the CPU. packed: its
    experts replaced by PackedExperts (zero weights: only the dispatch and the signature are read here). dense: every
    layer without its MoE block, as a dense model's layers."""
    from tests import test_varloop as tv
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "m", n_layers=8, D=64, awaken=True, seed=91)
    (md / "u1a16_gauge_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    model = copy.deepcopy(model)
    if packed:
        for layer in model.model.language_model.layers:
            gu, dn = layer.experts.gate_up_proj, layer.experts.down_proj

            def stack(p):
                e, n, k = p.shape
                return (torch.zeros(e, n, k // 2, dtype=torch.uint8), torch.zeros(e, n, max(1, k // 32),
                                                                                  dtype=torch.float16))
            layer.experts = PackedExperts(stack(gu), stack(dn), torch.eye(16))
    g = vgc.VarLoopGemma4Graph(model, md, num_passes=2, merge=True, fp8=None, fp8_bf16_layers=1, **kw)
    if dense:
        g.args = [({k: v for k, v in P.items() if not k.startswith(("experts", "router", "ln_ff1", "ln_ff2",
                                                                    "ln_pre2"))}, C._replace(has_moe=False))
                  for P, C in g.args]
        g._has_moe = False
    return g


COMPACT_MOE = {"physical_compact": True, "compact_format": "basal_u1a16_moe_v1", "quantizer": "had16_mse_int4_g32_v1",
               "expert_format": FORMAT, "skip_pad": True}
ULTRA_COMPACT = {"physical_compact": True, "compact_format": "basal_u1a16_compact_v1", "workset": True}


def test_the_checkpoint_turns_on_skip_pad_and_the_long_input_paths(tmp_path, monkeypatch):
    g = _graph(tmp_path, monkeypatch, COMPACT_MOE, packed=True)
    assert g.chunk_long and g.rt_cfg.skip_pad and g._packed_experts
    sig = g.signature_options()
    assert sig["skip_pad"] is True and sig["expert_format"] == FORMAT
    # (the variable wins over the checkpoint, as for its other keys)
    g_env = _graph(tmp_path / "env", monkeypatch, COMPACT_MOE, packed=True, env={"VARLOOP_SKIP_PAD": "0"})
    assert not g_env.rt_cfg.skip_pad and g_env.signature_options()["skip_pad"] is False


def test_auto_off_reads_none_of_the_checkpoint_s_runtime_keys(tmp_path, monkeypatch):
    g = _graph(tmp_path, monkeypatch, COMPACT_MOE, auto_mode="off")
    assert not g.chunk_long and not g.rt_cfg.skip_pad


def test_ultra_compact_s_metadata_keeps_the_3_0_5_paths(tmp_path, monkeypatch):
    g = _graph(tmp_path, monkeypatch, ULTRA_COMPACT)
    assert not g.chunk_long and not g._packed_experts and not g.rt_cfg.skip_pad
    sig = g.signature_options()
    assert sig is None or "expert_format" not in sig


def test_packed_experts_run_their_own_module_and_name_their_format(tmp_path, monkeypatch):
    g = _graph(tmp_path, monkeypatch, COMPACT_MOE, packed=True)
    moe = [P for P, C in g.args if C.has_moe]
    assert moe and all(isinstance(P["experts_w4"], PackedExperts) and "experts_gu" not in P for P in moe)
    # the packed module picks its experts on the GPU: a CUDA graph can capture it (the per-expert fallback cannot)
    assert g.capture_blocker() is None
    calls = []
    monkeypatch.setattr(PackedExperts, "forward", lambda self, x, i, w: calls.append(self) or torch.zeros_like(x))
    x = torch.randn(5, 64)
    out = g._moe_run(x, torch.zeros(5, 2, dtype=torch.long), torch.ones(5, 2), moe[0])
    assert calls == [moe[0]["experts_w4"]] and out.shape == x.shape
    # without packed experts: no format in the signature
    g_bf16 = _graph(tmp_path / "bf16", monkeypatch, {k: v for k, v in COMPACT_MOE.items() if k != "expert_format"})
    assert not g_bf16._packed_experts and "expert_format" not in g_bf16.signature_options()


def test_packed_experts_alone_still_put_their_format_in_the_signature(tmp_path, monkeypatch):
    """A packed-expert checkpoint whose other options are all off still names expert_format: a calibration fitted on
    the packed experts must not validate on the BF16 ones, or the other way round."""
    g = _graph(tmp_path, monkeypatch, {"physical_compact": True, "expert_format": FORMAT, "fast_kernels": False,
                                       "skip_pad": False}, packed=True)
    assert g.signature_options()["expert_format"] == FORMAT


def _long_inputs(g, S, B=1, seed=0):
    torch.manual_seed(seed)
    h = torch.randn(B, S, 64)
    pos = torch.arange(S)[None].expand(B, S)
    rope = {t: g.lm.rotary_emb(h, pos, t) for t in set(g.types)}
    return h, rope, g._plain_masks(B, S, h.device)


@pytest.mark.parametrize("dense", [True, False])
def test_long_layers_answer_as_the_whole_layer(tmp_path, monkeypatch, dense):
    """Over 4,096 rows the compact graph rotates the query in blocks of 1,024 positions and (dense layers) runs the
    feed-forward in blocks of 2,048 rows: the same answer as the layer at once. A MoE layer keeps its MoE block."""
    g = _graph(tmp_path, monkeypatch, {"physical_compact": True, "quantizer": "had16_mse_int4_g32_v1"}, dense=dense)
    assert g.chunk_long
    S = 4101
    h, rope, masks = _long_inputs(g, S)
    for i in (g.cfg_vl.n_prelude - 1, g.cfg_vl.n_prelude + g.cfg_vl.n_core):  # a prelude layer, a coda layer
        with torch.no_grad():  # (as the graph's forwards run)
            got = g._layer_step(i, i, h, rope, masks, None, None)
            g.chunk_long = False
            want = g._layer_step(i, i, h, rope, masks, None, None)
            g.chunk_long = True
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_the_capture_layer_keeps_only_the_readout_queries(tmp_path, monkeypatch):
    """WorkSet v2 reads the last global Core layer's queries at the readout rows only: over 4,096 positions the
    compact graph keeps those rows (clamped into the document, as score_salience_v2 clamps them), not all of them,
    and the salience is the same."""
    from basal import v6v7_ext as v67
    g = _graph(tmp_path, monkeypatch, {"physical_compact": True, "quantizer": "had16_mse_int4_g32_v1"}, dense=True)
    S, B = 4101, 2
    h, rope, masks = _long_inputs(g, S, B=B, seed=3)
    j = g.cfg_vl.n_prelude + 1
    ro = torch.tensor([[4100, 4099], [17, 9000]])  # (9000: past the end, clamped as score_salience_v2 clamps it)
    with torch.no_grad():  # (as the graph's forwards run)
        h_a, q_a, k_a = g._layer_step_pass1_cache(j, h, rope, masks, [None, None], capture_qk=True, query_rows=ro)
        g.chunk_long = False
        h_b, q_b, k_b = g._layer_step_pass1_cache(j, h, rope, masks, [None, None], capture_qk=True)
        g.chunk_long = True
        plain = g._layer_step_pass1_cache(j, h, rope, masks, [None, None])
    torch.testing.assert_close(h_a, h_b, rtol=1e-5, atol=1e-5)
    assert q_a.shape == (B, q_b.shape[1], 2, q_b.shape[3])
    torch.testing.assert_close(q_a, q_b.gather(2, ro.clamp(0, S - 1)[:, None, :, None].expand(-1, q_b.shape[1], -1,
                                                                                               q_b.shape[3])))
    sal_a = v67.score_salience_v2(q_a, k_a, ro=torch.arange(2)[None].expand(B, -1))
    sal_b = v67.score_salience_v2(q_b, k_b, ro=ro)
    torch.testing.assert_close(sal_a, sal_b)
    # without capture, the layer answers its hidden states only
    torch.testing.assert_close(plain, h_b, rtol=1e-5, atol=1e-5)


def test_long_rotation_preserves_fused_neighbours():
    graph = vgc.VarLoopGemma4Graph.__new__(vgc.VarLoopGemma4Graph)
    graph.rt_cfg = SimpleNamespace(fast_kernels=False)
    graph.chunk_long = True
    fused = torch.randn(2, 4101, 4, 16)
    q = fused[:, :, :2]
    kv = fused[:, :, 2:].clone()
    c, s = torch.randn(2, 4101, 16), torch.randn(2, 4101, 16)
    w = torch.randn(16)
    expected = vgc._gemma4_rot(graph._rms(q, w, 1e-6), c, s)
    torch.testing.assert_close(graph._rotate_q(q, w, 1e-6, c, s), expected)
    torch.testing.assert_close(fused[:, :, 2:], kv, atol=0, rtol=0)


# ---------------------------------------------------------------------------------------------------------------------
# CUDA: the grouped kernel, the one-query readout, the device
# ---------------------------------------------------------------------------------------------------------------------
def _packed_experts(device, e=8, d=256, i=704, seed=24):
    torch.manual_seed(seed)
    rot = u1.get_had16_3_matrix(device, torch.bfloat16)

    def packed(n, k):
        q = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=device)
        s = torch.randn((e, n, k // 32), dtype=torch.float16, device=device) * .005
        return q, s

    gu, dn = packed(2 * i, d), packed(d, i)
    return PackedExperts(gu, dn, rot), gu, dn, rot


def _routing(m, e, d, device, top=3):
    x = torch.randn((m, d), device=device, dtype=torch.bfloat16)
    logits = torch.randn((m, e), device=device)
    logits[:, 1::2] = -torch.inf  # (half the experts get no token)
    weights, ids = logits.topk(top, dim=1)
    return x, ids, weights.softmax(-1)


@pytest.mark.skipif(not CUDA_TRITON, reason="CUDA Triton required")
@pytest.mark.parametrize("m", [0, 1, 21, 107, 367, 4097])
def test_grouped_experts(m):
    # Choose the real down-projection width, including its half-sized last 128 block.
    e, d = 8, 256
    experts, gu, dn, rot = _packed_experts("cuda")
    x, ids, weights = _routing(m, e, d, "cuda")
    got = experts(x, ids, weights)
    ref = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(e):
        rows, choices = torch.where(ids == expert)
        if not len(rows):
            continue

        def project(inp, pair):
            return u1.u1_had16_w4a16_linear(inp, pair[0][expert], pair[1][expert], rot)
        gate, up = project(x[rows], gu).chunk(2, -1)
        y = project(torch.nn.functional.gelu(gate, approximate="tanh") * up, dn)
        ref[rows] += (y * weights[rows, choices, None].bfloat16()).float()
    assert got.shape == (m, d)
    if m:
        assert (got.float() - ref).norm() / ref.norm() < .01


@pytest.mark.skipif(not CUDA_TRITON, reason="CUDA Triton required")
def test_grouped_experts_answer_the_same_in_blocks_and_at_once():
    """4,097 rows run as a block of 4,096 and one of 1: each row's answer is its own (no capacity, no normalization
    across rows), so the rows answer as they do alone."""
    experts, *_ = _packed_experts("cuda")
    x, ids, weights = _routing(4097, 8, 256, "cuda")
    whole = experts(x, ids, weights)
    torch.testing.assert_close(whole[4096:], experts(x[4096:], ids[4096:], weights[4096:]), rtol=0, atol=0)
    torch.testing.assert_close(whole[:7], experts(x[:7], ids[:7], weights[:7]), rtol=.01, atol=.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA math SDPA required")
@pytest.mark.parametrize("packed, n", [(True, 478), (False, 4101)])
def test_one_query_grouped_attention(packed, n):
    graph = vgc.VarLoopGemma4Graph.__new__(vgc.VarLoopGemma4Graph)
    graph.chunk_long, graph._packed_experts = True, packed
    q = torch.randn(2, 8, 1, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, n, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    mask = torch.rand(2, 1, 1, n, device="cuda") < .65
    result = graph._attend(q, k, v, mask, .125)
    graph.chunk_long, graph._packed_experts = False, False
    expected = graph._attend(q, k, v, mask, .125)
    torch.testing.assert_close(result, expected, rtol=.01, atol=.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA math SDPA required")
def test_a_compact_model_without_the_new_keys_reads_as_in_3_0_5(monkeypatch):
    """No packed experts and no long-input quantizer (ultra-compact): the one-query readout still repeats K/V per
    query head and attends at once, as in 3.0.5, bit for bit."""
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    graph = vgc.VarLoopGemma4Graph.__new__(vgc.VarLoopGemma4Graph)
    graph.chunk_long, graph._packed_experts = False, False
    q = torch.randn(2, 8, 1, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, 5000, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    mask = torch.rand(2, 1, 1, 5000, device="cuda") < .65
    with sdpa_kernel([SDPBackend.MATH]):
        want = F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1),
                                              attn_mask=mask, scale=.125)
    assert torch.equal(graph._attend(q, k, v, mask, .125), want)


@pytest.mark.skipif(not CUDA_TRITON or torch.cuda.device_count() < 2, reason="two CUDA GPUs required")
def test_packed_experts_on_the_second_gpu_launch_there():
    """A model on cuda:1 (BASAL_DEVICE=cuda:1) is called from threads whose current device is cuda:0: the kernels
    launch on the activations' device, and the answer is the one cuda:1 gives as the current device."""
    experts, *_ = _packed_experts("cuda:1")
    x, ids, weights = _routing(367, 8, 256, "cuda:1")
    with torch.cuda.device(1):
        want = experts(x, ids, weights)
    with torch.cuda.device(0):
        got = experts(x, ids, weights)
        torch.cuda.synchronize(1)
    assert got.device == x.device and torch.equal(got, want)
    with pytest.raises(ValueError, match="experts are on cuda:1, the activations on cuda:0"):
        experts(x.to("cuda:0"), ids.to("cuda:0"), weights.to("cuda:0"))
