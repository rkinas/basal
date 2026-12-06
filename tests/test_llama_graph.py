"""Comprehensive CPU/FP32 exactness & option-contract tests for basal-engine 3.0.1 pure-Triton LlamaGraph
(basal/llama_graph.py, basal/llama_attn.py, basal/llama_kernels.py).

Covers all three Bielik 3.0 geometries (1.5B nano biased GQA=6, 4.5B mini biased GQA=8, 11B max unbiased GQA=4),
Plain causal, Last-layer readout slicing, Pass-1 kv_only early stop, Pass-2 TreeMask SOAM, Single-Pass Flat SOAM,
Compact varlen, two_way / prefix_bidir / dual (all-layers AND bidir_layers subset), LosslessMergedFP8Linear,
pure-Triton 128x128 Block-FP8 & Block-INT8, GQA=6 tile resolution, and GraphBackend option isolation (off = 3.0.0).
"""
import json
import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from types import SimpleNamespace

from basal import calibrate, engine, fp8block, int8block, llama_attn, server
from basal.engine import FP8Linear, GraphBackend, StateCache, _Rows, causal_sdpa, graph_options
from basal.llama_graph import LlamaGraph, bidir_layers_of, flat_plan, is_llama
from basal.llama_kernels import HostStaging, LosslessMergedFP8Linear
from basal.prompt import TWO_WAY


def make_bielik(tier="mini", layers=3, dtype=torch.float32):
    """Scaled miniature models with the exact GQA ratios and bias flags of Bielik 3.0 nano / mini / max."""
    torch.manual_seed(0)
    if tier == "nano":  # Bielik-1.5B: GQA=6 (non-pow2!), attention_bias & mlp_bias True
        cfg = LlamaConfig(vocab_size=64, hidden_size=48, intermediate_size=64, num_hidden_layers=layers,
                          num_attention_heads=12, num_key_value_heads=2, head_dim=4,
                          attention_bias=True, mlp_bias=True, max_position_embeddings=256, rope_theta=1e6)
    elif tier == "mini":  # Bielik-4.5B: GQA=8, attention_bias & mlp_bias True
        cfg = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=layers,
                          num_attention_heads=16, num_key_value_heads=2, head_dim=4,
                          attention_bias=True, mlp_bias=True, max_position_embeddings=256, rope_theta=1e6)
    elif tier == "max":  # Bielik-11B: GQA=4, biases False
        cfg = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=layers,
                          num_attention_heads=8, num_key_value_heads=2, head_dim=8,
                          attention_bias=False, mlp_bias=False, max_position_embeddings=256, rope_theta=1e6)
    elif tier == "block128":  # Full 128-aligned dims (head_dim=128) for Block-FP8 / Block-INT8 tests
        cfg = LlamaConfig(vocab_size=64, hidden_size=256, intermediate_size=384, num_hidden_layers=4,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=128,
                          attention_bias=True, mlp_bias=True, max_position_embeddings=128, rope_theta=1e6)
    else:
        raise ValueError(tier)
    m = causal_sdpa(LlamaForCausalLM(cfg).eval())
    return m.to(dtype)


def hf_bidir_reference(m, ids, twl=None, bidir_layers=None):
    """Exact HuggingFace forward with explicit 4D additive mask for two_way / prefix_bidir (optional bidir_layers)."""
    B, L = ids.shape
    i = torch.arange(L)
    causal = i[:, None] >= i[None, :]
    if twl is None:
        return m.model(input_ids=ids, use_cache=False).last_hidden_state
    bset = set(range(m.config.num_hidden_layers)) if bidir_layers is None else set(bidir_layers)
    h = m.model.embed_tokens(ids)
    pos = torch.arange(L)[None].expand(B, L)
    pe = m.model.rotary_emb(h, position_ids=pos)
    dt = h.dtype
    neg = torch.finfo(dt).min
    m_causal = torch.where(causal, 0.0, neg).to(dt)[None, None].expand(B, 1, L, L)
    m_bidir = torch.empty((B, 1, L, L), dtype=dt)
    for b in range(B):
        t = int(twl[b])
        allow = causal | ((i[:, None] <= t) & (i[None, :] <= t)) if t >= 0 else causal
        m_bidir[b, 0] = torch.where(allow, 0.0, neg).to(dt)
    with torch.no_grad():
        for li, layer in enumerate(m.model.layers):
            mask = m_bidir if li in bset else m_causal
            h = layer(h, attention_mask=mask, position_embeddings=pe, position_ids=pos, use_cache=False)
        return m.model.norm(h)


def test_bielik_tile_configs_and_gqa6_hp():
    """Verify D=64/128 tile selection across H100, Blackwell sm_100/sm_120, GB10, A100, Ada, and GQA=6 safety."""
    for group, want_hp in ((8, 8), (4, 4), (6, 2), (1, 1)):
        for smem, major, cls_want in ((227 * 1024, 9, "big"), (227 * 1024, 10, "big"),
                                      (99 * 1024, 12, "small"), (163 * 1024, 8, "mid"), (99 * 1024, 8, "small8")):
            assert llama_attn.gpu_class(smem, major) == cls_want
            cf = llama_attn.config("readout", 128, group, smem, fp32=False, major=major)
            assert cf["HP"] == want_hp
            assert cf["BLOCK_M"] % cf["HP"] == 0
            assert group % cf["HP"] == 0
            cf_r = llama_attn.config("rows", 128, group, smem, fp32=False, major=major)
            assert cf_r["BLOCK_M"] in (64, 128) and cf_r["BLOCK_N"] == 64


def test_plain_readout_and_kv_only_all_tiers():
    """Plain forward, last-layer readout slicing, and Pass-1 kv_only early stop match HF fp32 on nano/mini/max."""
    for tier in ("nano", "mini", "max"):
        m = make_bielik(tier)
        assert is_llama(m)
        ids = torch.randint(0, 64, (2, 13))
        with torch.no_grad():
            ref = m.model(input_ids=ids, use_cache=False).last_hidden_state
        g = LlamaGraph(m, compile=False, merge=True)
        assert g.merged == len(m.model.layers)
        # Last layer keeps q_proj separate and merges kv_proj!
        assert g.kv_last is not None and g.last_idx not in g.qkv
        kv = [(torch.zeros(2, g.Hkv, 13, g.d), torch.zeros(2, g.Hkv, 13, g.d)) for _ in g.layers]
        out = g.forward(ids, kv=kv)
        assert torch.allclose(out, ref, atol=1e-5), (tier, (out - ref).abs().max())
        # Readout-only slicing at arbitrary positions
        ro = torch.tensor([[12, 7], [9, 11]])
        out_ro = g.forward(ids, ro=ro)
        ref_ro = ref.gather(1, ro[:, :, None].expand(-1, -1, ref.shape[-1]))
        assert torch.allclose(out_ro, ref_ro, atol=1e-5), (tier, (out_ro - ref_ro).abs().max())
        # Pass-1 kv_only=True produces identical KV buffers and returns None
        kv2 = [(torch.zeros(2, g.Hkv, 13, g.d), torch.zeros(2, g.Hkv, 13, g.d)) for _ in g.layers]
        assert g.forward(ids, kv=kv2, kv_only=True) is None
        assert all(torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)
                   for a, b in zip(kv, kv2))


def test_pass2_treemask_and_flat_soam_match_separate_prompts():
    """Both Pass-2 TreeMask SOAM and Single-Pass Flat SOAM equal separate HF forwards to fp32 precision."""
    for tier in ("nano", "mini", "max"):
        m = make_bielik(tier)
        g = LlamaGraph(m, compile=False, merge=True)
        # Build two heterogeneous groups: a 3-branch trie + a single prompt
        root1 = [1, 5, 9, 12, 3, 7]
        grp1 = [root1 + [10, 11, 20], root1 + [10, 11, 21, 22], root1 + [30, 31]]
        grp2 = [[2, 4, 6, 8, 14, 15, 16]]
        pk1 = GraphBackend._pack(grp1)
        pk2 = GraphBackend._pack(grp2)
        with torch.no_grad():
            refs = [m.model(input_ids=torch.tensor([p]), use_cache=False).last_hidden_state[0, -1]
                    for p in grp1 + grp2]
        # 1. Single-Pass Flat SOAM with both units packed in ONE flat row!
        host, slots = flat_plan([pk1, pk2], [0, 1], pad_id=0)
        dev_t = [torch.from_numpy(x) for x in host]
        flat_out = g.forward_flat(*dev_t[:6], compiled=False)
        got_flat = flat_out[slots]
        for j, ref in enumerate(refs):
            assert torch.allclose(got_flat[j], ref, atol=1e-5), (tier, "flat", j, (got_flat[j] - ref).abs().max())
        # 2. Compact varlen forward on single prompts
        cu = torch.tensor([0, len(grp1[0]), len(grp1[0]) + len(grp2[0])], dtype=torch.int32)
        c_ids = torch.tensor([grp1[0] + grp2[0]])
        c_pos = torch.tensor([list(range(len(grp1[0]))) + list(range(len(grp2[0])))])
        c_ro = torch.tensor([len(grp1[0]) - 1, len(grp1[0]) + len(grp2[0]) - 1])
        got_c = g.forward_compact(c_ids, c_pos, cu, c_ro, compiled=False)
        assert torch.allclose(got_c[0], refs[0], atol=1e-5)
        assert torch.allclose(got_c[1], refs[3], atol=1e-5)
        # 3. Pass-1 kv_only + Pass-2 TreeMask over cached root KV
        P = pk1[2].index(1)
        S = len(pk1[0]) - P
        kv = [(torch.zeros(1, g.Hkv, P, g.d), torch.zeros(1, g.Hkv, P, g.d)) for _ in g.layers]
        g.forward(torch.tensor([pk1[0][:P]]), kv=kv, kv_only=True)
        seg2 = np.array([[x - 1 for x in pk1[2][P:]]], dtype=np.int64)
        par2 = [[-1 if q <= 0 else q - 1 for q in pk1[4][1:]]]
        stub = type("S", (), {"_to_dev": staticmethod(torch.as_tensor),
                              "_ancestors": staticmethod(GraphBackend._ancestors)})()
        tm = GraphBackend._tree_mask(stub, seg2, par2, [P], S)
        ro2 = torch.tensor([[i - P for i in pk1[3]]])
        got_p2 = g.forward_suffix(torch.tensor([pk1[0][P:]]), tm, torch.tensor([pk1[1][P:]]), kv, ro=ro2)[0]
        for j in range(3):
            assert torch.allclose(got_p2[j], refs[j], atol=1e-5), (tier, "pass2", j, (got_p2[j] - refs[j]).abs().max())


def test_two_way_prefix_bidir_and_dual_mixed_flat():
    """two_way, prefix_bidir, and dual (both all-layers and bidir_layers subset) match explicit HF 4D masks."""
    for bidir_layers in (None, [1, 2]):
        m = make_bielik("mini", layers=3)
        g = LlamaGraph(m, compile=False, merge=True, bidir_layers=bidir_layers)
        # Unit 0: two_way single prompt (len 9)
        p_tw = [1, 3, 5, 7, 9, 11, 13, 15, 17]
        pk_tw = _Rows(GraphBackend._pack([p_tw]))
        pk_tw.two_way = True
        # Unit 1: prefix_bidir SOAM unit (prefix len 6 read bidir, 2 causal branches)
        pre = [2, 4, 6, 8, 10, 12]
        p_pb1, p_pb2 = pre + [20, 21, 22], pre + [30, 31]
        pk_pb = _Rows(GraphBackend._pack([p_pb1, p_pb2], cut=6))
        pk_pb.bidir = 6
        # Unit 2: pure causal prompt (len 8)
        p_c = [5, 6, 7, 8, 9, 10, 11, 12]
        pk_c = _Rows(GraphBackend._pack([p_c]))

        ref_tw = hf_bidir_reference(m, torch.tensor([p_tw]), torch.tensor([len(p_tw) - 1]), bidir_layers)[0, -1]
        ref_pb1 = hf_bidir_reference(m, torch.tensor([p_pb1]), torch.tensor([5]), bidir_layers)[0, -1]
        ref_pb2 = hf_bidir_reference(m, torch.tensor([p_pb2]), torch.tensor([5]), bidir_layers)[0, -1]
        ref_c = hf_bidir_reference(m, torch.tensor([p_c]), torch.tensor([-1]), bidir_layers)[0, -1]

        # Plain forward with twl
        got_plain_tw = g.forward(torch.tensor([p_tw]), ro=torch.tensor([[len(p_tw) - 1]]),
                                 twl=torch.tensor([len(p_tw) - 1]))[0, 0]
        assert torch.allclose(got_plain_tw, ref_tw, atol=1e-5)

        # ALL THREE (two_way + prefix_bidir SOAM + causal) packed together in ONE Single-Pass Flat row!
        host, slots = flat_plan([pk_tw, pk_pb, pk_c], [0, 1, 2], pad_id=0, has_tw=True)
        dev_t = [torch.from_numpy(x) for x in host]
        got_flat = g.forward_flat(*dev_t[:6], tw=dev_t[6], compiled=False)[slots]
        for name, got, ref in (("tw", got_flat[0], ref_tw), ("pb1", got_flat[1], ref_pb1),
                               ("pb2", got_flat[2], ref_pb2), ("causal", got_flat[3], ref_c)):
            assert torch.allclose(got, ref, atol=1e-5), (bidir_layers, name, (got - ref).abs().max())
        # Verify bidir actually differs from causal!
        ref_tw_causal = hf_bidir_reference(m, torch.tensor([p_tw]), None)[0, -1]
        assert (ref_tw - ref_tw_causal).abs().max() > 1e-3


def test_lossless_merged_fp8_matches_unmerged_exact():
    """LosslessMergedFP8Linear preserves exact weights, per-projection scales, and biases (zero re-quant error)."""
    torch.manual_seed(7)
    xs = torch.tensor(0.05)
    mods = []
    for out_f, scale_mult in ((64, 0.2), (16, 3.0), (16, 0.05)):  # wildly different dynamic ranges!
        w = torch.randn(out_f, 48) * scale_mult
        ws = (w.abs().amax() / 448.0).clamp_min(1e-12)
        q = (w / ws).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        mods.append(FP8Linear(q, ws, xs, torch.randn(out_f)))
    merged = LosslessMergedFP8Linear.from_fp8_linears(mods)
    assert merged is not None
    x = torch.randn(2, 5, 48)
    ref = torch.cat([m(x) for m in mods], dim=-1)
    got = merged(x)
    assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max()


def test_merged_fp8_keeps_one_copy_of_the_weights():
    """After the merge, the FP8 projections' own weights and biases are views of the merged ones (as blockquant.fuse
    does): each FP8 weight byte was held twice, the originals and the concatenation. The originals still answer as
    before, bit for bit."""
    torch.manual_seed(9)
    xs = torch.tensor(0.05)
    mods = []
    for out_f in (64, 16, 16):
        w = torch.randn(out_f, 48)
        ws = (w.abs().amax() / 448.0).clamp_min(1e-12)
        mods.append(FP8Linear((w / ws).to(torch.float8_e4m3fn), ws, xs, torch.randn(out_f)))
    x = torch.randn(2, 5, 48)
    before = [m(x) for m in mods]
    merged = LosslessMergedFP8Linear.from_fp8_linears(mods)
    store = merged.weight.untyped_storage().data_ptr()
    assert all(m.weight.untyped_storage().data_ptr() == store for m in mods)
    assert all(m.bias.untyped_storage().data_ptr() == merged.bias.untyped_storage().data_ptr() for m in mods)
    assert all(torch.equal(m(x), y) for m, y in zip(mods, before))
    assert torch.allclose(merged(x), torch.cat(before, -1), atol=1e-5)  # (the CPU emulation's fp32 order differs)


def test_merged_fp8_needs_every_part_or_none_with_a_bias():
    """FP8 projections where some have a bias and some not stay unmerged (None, as with different input scales): the
    merged bias followed the first part, so the others' biases were dropped (or the merge failed on None)."""
    torch.manual_seed(8)
    xs = torch.tensor(0.05)
    mods = []
    for out_f, bias in ((32, False), (16, True)):
        w = torch.randn(out_f, 48)
        ws = (w.abs().amax() / 448.0).clamp_min(1e-12)
        mods.append(FP8Linear((w / ws).to(torch.float8_e4m3fn), ws, xs, torch.randn(out_f) if bias else None))
    assert LosslessMergedFP8Linear.from_fp8_linears(mods) is None
    assert LosslessMergedFP8Linear.from_fp8_linears(mods[::-1]) is None


def test_block_fp8_and_int8_on_biased_llama_128():
    """Pure-Triton 128x128 Block-FP8 and Block-INT8 quantize biased Bielik-shaped Llama models cleanly."""
    for mode in ("block", "int8"):
        m = make_bielik("block128", dtype=torch.float64)
        ids = torch.randint(0, 64, (2, 9))
        with torch.no_grad():
            ref = m.model(input_ids=ids, use_cache=False).last_hidden_state
        g = LlamaGraph(m, compile=False, merge=True, fp8=mode, fp8_bf16_layers=1)
        assert g.fp8 > 0
        # Edge layers 0 and 3 remain plain Linear; middle layers 1 and 2 are block-quantized
        cls = int8block.Int8BlockLinear if mode == "int8" else fp8block.BlockFP8Linear
        assert type(m.model.layers[0].mlp.down_proj) is torch.nn.Linear
        assert isinstance(m.model.layers[1].mlp.down_proj, cls)
        assert isinstance(m.model.layers[2].mlp.down_proj, cls)
        assert type(m.model.layers[3].mlp.down_proj) is torch.nn.Linear
        with torch.no_grad():
            hf = m.model(input_ids=ids, use_cache=False).last_hidden_state
        got = g.forward(ids)
        assert torch.allclose(got, hf, atol=1e-4, rtol=1e-4), (mode, (got - hf).abs().max())
        assert torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), 0) > 0.90


def test_graph_options_off_preserves_300_and_on_unlocks_llama(tmp_path):
    """--llama-graph off preserves 100% of 3.0.0 refusals; --llama-graph on unlocks Llama block-FP8/INT8/quant_load cpu
    and two-way reading (basal.json "two_way"), while prefix_bidir / dual stay refused on Llama."""
    orig_res, orig_fp8, orig_i8 = engine.resolve_attention, engine.fp8_refused, int8block.int8_refused
    engine.resolve_attention = lambda choice="auto", fp8=False: "fa2"
    engine.fp8_refused = lambda: None
    int8block.int8_refused = lambda: None
    try:
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 2048}))
        # prefix_bidir / dual remain refused on Llama in 3.0.1 (both off and on)
        (tmp_path / "basal.json").write_text(json.dumps({"two_way": True, "prefix_bidir": True, "bidir_layers": [0, 1]}))
        assert bidir_layers_of(tmp_path) == [0, 1]
        for lg in ("off", "on"):
            with pytest.raises(ValueError, match="Gemma 4 models only"):
                graph_options(str(tmp_path), llama_graph=lg)
        # two_way: refused with --llama-graph off (3.0.0 behaviour, now naming --llama-graph on), served with it on
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "two_way": True}))
        with pytest.raises(ValueError, match="--llama-graph on"):
            graph_options(str(tmp_path))
        for kw in ({}, dict(quant="fp8"), dict(quant="fp8", fp8_scaling="block"), dict(quant="int8")):
            opt = graph_options(str(tmp_path), llama_graph="on", **kw)
            assert opt.two_way == TWO_WAY and opt.pb is None and opt.batches == "default", kw
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "two_way": {"max_prompt": 1024}}))
        assert graph_options(str(tmp_path), llama_graph="on").two_way == {**TWO_WAY, "max_prompt": 1024}
        for kw, what in ((dict(state_cache_gb=2), "--state-cache-gb"), (dict(prefix=True), "--prefix-cache on"),
                         (dict(state_cache_dir="/tmp/x"), "--state-cache-dir")):
            with pytest.raises(ValueError, match=what):
                graph_options(str(tmp_path), llama_graph="on", **kw)
        # One-way Llama: default off refuses block-FP8 and INT8 (3.0.0 behavior)
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2}))
        for kw in (dict(quant="fp8", fp8_scaling="block"), dict(quant="int8")):
            try:
                graph_options(str(tmp_path), **kw)
                raise AssertionError(f"expected ValueError for {kw}")
            except ValueError:
                pass
        # Opt-in on: allows block-FP8 + int8 + quant_load cpu on Llama!
        opt = graph_options(str(tmp_path), state_cache_gb=2, quant="fp8", fp8_scaling="block",
                            quant_load="cpu", llama_graph="on")
        assert opt.fp8_scaling == "block" and opt.two_way is None and opt.pb is None
        opt_i8 = graph_options(str(tmp_path), state_cache_gb=2, quant="int8", quant_load="cpu", llama_graph="on")
        assert opt_i8.two_way is None and opt_i8.pb is None
    finally:
        engine.resolve_attention, engine.fp8_refused, int8block.int8_refused = orig_res, orig_fp8, orig_i8


def test_host_staging_cpu_passthrough():
    st = HostStaging(torch.device("cpu"))
    dst = torch.zeros((2, 4), dtype=torch.long)
    arr = np.arange(8, dtype=np.int64).reshape(2, 4)
    st.copy_to("ids", dst, arr)
    assert torch.equal(dst, torch.from_numpy(arr))


def test_the_models_entry_warns_of_an_unvalidated_calibration_in_the_opt_in_engines():
    """--llama-graph on / --mlx-forward metal with a file fitted on another engine (or other orders / layout): GET
    /v1/models says why, as the start-up log does; the other engines report a model mismatch only, as in 3.0.0."""
    from types import SimpleNamespace as Srv
    why = "CALIBRATION.json was fitted on another engine (not llamagraph.fp8); fit CALIBRATION.llamagraph.fp8.json"
    warn = server.calibration_warning_of
    assert warn(Srv(cal_mismatch=None, llama_graph=True, mlx_metal=False, cal_unvalidated=why)) == why
    assert warn(Srv(cal_mismatch=None, llama_graph=False, mlx_metal=True, cal_unvalidated=why)) == why
    assert warn(Srv(cal_mismatch=None, llama_graph=True, mlx_metal=False, cal_unvalidated=None)) is None
    assert warn(Srv(cal_mismatch=None, llama_graph=False, mlx_metal=False, cal_unvalidated=why)) is None
    assert warn(Srv(cal_mismatch="fitted on m2", llama_graph=True, mlx_metal=False, cal_unvalidated=why)) == "fitted on m2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_host_staging_waits_for_a_queued_copy_before_rewriting_its_buffer():
    """More copies than staging slots queued behind a busy stream: each destination gets its own array. Before
    3.0.2's fix a slot was rewritten at once, so an earlier queued copy read a later array (two-way multi-question
    requests under load: another flat forward's readout positions, a device-side assert)."""
    dev = torch.device("cuda")
    st = HostStaging(dev, slots=3)
    dsts = [torch.full((4096,), -1, dtype=torch.long, device=dev) for _ in range(8)]
    torch.cuda.synchronize()
    torch.cuda._sleep(1_000_000_000)  # hold the stream: the copies queue behind it
    for k, d in enumerate(dsts):
        st.copy_to("ro", d, np.full(4096, k, dtype=np.int64))
    torch.cuda.synchronize()
    assert [sorted(set(d.tolist())) for d in dsts] == [[k] for k in range(8)]


def test_graph_backend_cpu_flat_and_state_cache_and_cli_parser():
    """End-to-end GraphBackend CPU integration: _llama_flat_hidden (causal + dual), _tree_hidden with StateCache
    (miss with Pass-1 kv_only=True -> put -> hit skipping Pass 1), exact probability parity vs HF fp32, and CLI flag."""
    # CLI parser contract: default off, accepts on|off
    args_def = server.parser().parse_args(["--model", "dummy"])
    assert args_def.llama_graph == "off"
    args_on = server.parser().parse_args(["--model", "dummy", "--llama-graph", "on"])
    assert args_on.llama_graph == "on"

    m = make_bielik("mini")
    lg = LlamaGraph(m, compile=False, merge=True)
    be = GraphBackend.__new__(GraphBackend)
    be.model = m
    be.tok = SimpleNamespace(pad_token_id=0)
    be.dev = torch.device("cpu")
    be.llama = lg
    be.gemma = None
    be.gdn = None
    be.lean = None
    be.flex = True
    be.graphs = {}
    be._staging = None
    be.two_way = {"max_prompt": 64, "max_record": 128}
    be.pb = {"max_prefix": 64}
    be.prefix = None
    be.state_cache = StateCache(1024 * 1024)
    be.PLAIN_LENS = (4,)
    be.LENS = (4,)
    be.SUFFIX_LENS = (4,)
    be.TREE_ROWS = (1,)
    be.BATCHES = (1,)
    be.SUFFIX = 4
    be.one_forward = 1 << 30
    be.kv_shapes = [(lg.Hkv, lg.d)] * len(lg.layers)
    be.fwd = lg.forward
    be.fwd_sfx = lg.forward_suffix

    # 1. _llama_flat_hidden with mixed units (causal trie + prefix_bidir trie + two_way single)
    root_a = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    u0 = [root_a + [13, 14], root_a + [15, 16, 17]]
    u1 = [[20, 21, 22, 23, 24, 25]]
    p0 = _Rows(GraphBackend._pack(u0, cut=len(root_a)))
    p0.bidir = len(root_a)
    p1 = _Rows(GraphBackend._pack(u1))
    p1.two_way = True
    h_flat = be._llama_flat_hidden([p0, p1], [0, 1])
    refs = []
    for p in u0:
        refs.append(hf_bidir_reference(m, torch.tensor([p]), twl=torch.tensor([len(root_a) - 1]))[0, -1])
    refs.append(hf_bidir_reference(m, torch.tensor([u1[0]]), twl=torch.tensor([len(u1[0]) - 1]))[0, -1])
    ref_flat = torch.stack(refs)
    assert torch.allclose(h_flat, ref_flat, atol=1e-5), (h_flat - ref_flat).abs().max()
    # Softmax probability parity on a 4-option decision head
    opts = torch.tensor([1, 2, 3, 4])
    p_got = torch.softmax(m.lm_head(h_flat)[:, opts], dim=-1)
    p_ref = torch.softmax(m.lm_head(ref_flat)[:, opts], dim=-1)
    assert (p_got - p_ref).abs().max() < 1e-5
    assert torch.equal(p_got.argmax(-1), p_ref.argmax(-1))

    # 2. _tree_hidden with StateCache: miss (Pass-1 kv_only=True + put) then hit (Pass-1 skipped)
    be.two_way = None
    be.pb = None
    pack_causal = GraphBackend._pack(u0, cut=len(root_a))
    key = tuple(root_a)
    h_miss = be._tree_hidden([pack_causal], [0], keys=[key], hits=[None])
    cached = be.state_cache.get(key)
    assert cached is not None and len(cached) == len(m.model.layers)
    h_hit = be._tree_hidden([pack_causal], [0], keys=[key], hits=[cached])
    ref_causal = torch.stack([m.model(input_ids=torch.tensor([p]), use_cache=False).last_hidden_state[0, -1]
                              for p in u0])
    assert torch.allclose(h_miss, ref_causal, atol=1e-5), (h_miss - ref_causal).abs().max()
    assert torch.allclose(h_hit, ref_causal, atol=1e-5), (h_hit - ref_causal).abs().max()
    assert torch.allclose(h_miss, h_hit, atol=1e-6)


def test_llamagraph_engine_label_and_calibration_file_routing(tmp_path):
    """--llama-graph on gets its own engine label & CALIBRATION.<engine>.json (llamagraph, llamagraph.fp8,
    llamagraph.int8), leaving default --llama-graph off 100% identical to 3.0.0."""
    # Engine labels
    assert server.calibration_name("graph", None, llama_graph=False) is None
    assert server.calibration_name("graph", "fp8", llama_graph=False) == "fp8"
    assert server.calibration_name("graph", None, llama_graph=True) == "llamagraph"
    assert server.calibration_name("graph", "fp8", llama_graph=True) == "llamagraph.fp8"
    assert server.calibration_name("graph", "int8", llama_graph=True) == "llamagraph.int8"
    assert calibrate.engine_name("graph", None, llama_graph=True) == "llamagraph"
    assert calibrate.engine_name("graph", "fp8", llama_graph=True) == "llamagraph.fp8"
    # Family isolation for basal-calibrate --keep-shipped
    assert calibrate.engine_family("llamagraph") == "llamagraph"
    assert calibrate.engine_family("llamagraph.fp8") == "llamagraph.fp8"
    assert calibrate.file_engine({}, tmp_path / "CALIBRATION.llamagraph.json") == "llamagraph"
    assert calibrate.file_engine({}, tmp_path / "CALIBRATION.llamagraph.o2.json") == "llamagraph"
    assert calibrate.file_engine({}, tmp_path / "CALIBRATION.llamagraph.fp8.json") == "llamagraph.fp8"
    assert calibrate.file_engine({}, tmp_path / "CALIBRATION.llamagraph.fp8.header.json") == "llamagraph.fp8"
    assert calibrate.file_engine({}, tmp_path / "CALIBRATION.json") == "bf16"
    # Calibration file lookup order & unvalidated fallback (temperatures only, thresholds stripped!)
    sample = json.dumps({"temperature_per_prim": {"choice": 1.15}, "thresholds": {"0.05": {"choice": 0.9}},
                         "fitted_on": {"orders": 1}})
    (tmp_path / "CALIBRATION.json").write_text(sample)
    (tmp_path / "CALIBRATION.fp8.json").write_text(sample)
    # Without llamagraph files yet: falls back to CALIBRATION.json / CALIBRATION.fp8.json as UNVALIDATED (temps only)
    assert server.calibration_file(tmp_path, "graph", quant=None, llama_graph=True).name == "CALIBRATION.json"
    assert server.calibration_file(tmp_path, "graph", quant="fp8", llama_graph=True).name == "CALIBRATION.fp8.json"
    cal_fb, f_fb, why_fb = server.load_calibration(tmp_path, "graph", None, None, 1, llama_graph=True)
    assert f_fb.name == "CALIBRATION.json" and "not llamagraph" in why_fb
    assert cal_fb.get("temperature_per_prim") == {"choice": 1.15} and "thresholds" not in cal_fb
    cal_fp8_fb, f_fp8_fb, why_fp8_fb = server.load_calibration(tmp_path, "graph", None, "fp8", 1, llama_graph=True)
    assert f_fp8_fb.name == "CALIBRATION.fp8.json" and "not llamagraph.fp8" in why_fp8_fb
    assert cal_fp8_fb.get("temperature_per_prim") == {"choice": 1.15} and "thresholds" not in cal_fp8_fb
    # Default off still loads CALIBRATION[.fp8].json as certified (why is None, thresholds intact)
    cal_off, _, why_off = server.load_calibration(tmp_path, "graph", None, None, 1, llama_graph=False)
    assert why_off is None and "thresholds" in cal_off
    # Once shipped: picks CALIBRATION.llamagraph*.json with certified thresholds intact!
    (tmp_path / "CALIBRATION.llamagraph.json").write_text(sample)
    (tmp_path / "CALIBRATION.llamagraph.header.json").write_text(sample)
    (tmp_path / "CALIBRATION.llamagraph.fp8.json").write_text(sample)
    assert server.calibration_file(tmp_path, "graph", quant=None, llama_graph=True).name == "CALIBRATION.llamagraph.json"
    assert server.calibration_file(tmp_path, "graph", quant=None, layout="header",
                                   llama_graph=True).name == "CALIBRATION.llamagraph.header.json"
    assert server.calibration_file(tmp_path, "graph", quant="fp8", llama_graph=True).name == "CALIBRATION.llamagraph.fp8.json"
    cal_ok, f_ok, why_ok = server.load_calibration(tmp_path, "graph", None, None, 1, llama_graph=True)
    assert f_ok.name == "CALIBRATION.llamagraph.json" and why_ok is None and "thresholds" in cal_ok
    cal_fp8_ok, f_fp8_ok, why_fp8_ok = server.load_calibration(tmp_path, "graph", None, "fp8", 1, llama_graph=True)
    assert f_fp8_ok.name == "CALIBRATION.llamagraph.fp8.json" and why_fp8_ok is None and "thresholds" in cal_fp8_ok
    assert server.calibration_file(tmp_path, "graph", quant=None, llama_graph=False).name == "CALIBRATION.json"
    assert server.calibration_file(tmp_path, "graph", quant="fp8", llama_graph=False).name == "CALIBRATION.fp8.json"


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    tests = [
        test_bielik_tile_configs_and_gqa6_hp,
        test_plain_readout_and_kv_only_all_tiers,
        test_pass2_treemask_and_flat_soam_match_separate_prompts,
        test_two_way_prefix_bidir_and_dual_mixed_flat,
        test_lossless_merged_fp8_matches_unmerged_exact,
        test_block_fp8_and_int8_on_biased_llama_128,
        test_host_staging_cpu_passthrough,
        test_graph_backend_cpu_flat_and_state_cache_and_cli_parser,
    ]
    for fn in tests:
        fn()
        print("PASS:", fn.__name__)
    with tempfile.TemporaryDirectory() as td:
        test_graph_options_off_preserves_300_and_on_unlocks_llama(Path(td))
        print("PASS: test_graph_options_off_preserves_300_and_on_unlocks_llama")
    print("ALL TESTS PASSED")


def _continue_cpu_backend(m):
    """test_graph_backend_cpu_flat_and_state_cache_and_cli_parser's CPU GraphBackend, for _continue and _plain_hidden."""
    lg = LlamaGraph(m, compile=False, merge=True)
    be = GraphBackend.__new__(GraphBackend)
    be.model, be.tok, be.dev = m, SimpleNamespace(pad_token_id=0), torch.device("cpu")
    be.llama, be.gemma, be.gdn, be.lean, be.varloop_graph = lg, None, None, None, None
    be.flex, be.graphs, be._staging, be.prefix = True, {}, None, None
    be.two_way, be.pb, be.state_cache = None, None, None
    be.PLAIN_LENS = be.LENS = be.SUFFIX_LENS = (4,)
    be.TREE_ROWS = be.BATCHES = (1,)
    be.SUFFIX, be.one_forward = 4, 1 << 30
    be.kv_shapes = [(lg.Hkv, lg.d)] * len(lg.layers)
    be.fwd, be.fwd_sfx = lg.forward, lg.forward_suffix
    return be


def test_continue_in_chunks_and_over_a_cached_state():
    """_continue with LlamaGraph (--llama-graph on): a state in chunks of CHUNK tokens, each over the keys / values
    before it, and a state continued from its cached first tokens run pass 2 with a TreeMask (LlamaGraph.forward_suffix
    takes no dense mask: in 3.0.3, with --state-cache-gb on a model read one way, a cached state continued or a shared
    root longer than one_forward raised ValueError, an HTTP 500); the last hidden state equals one forward of the state.
    Found by Butterski (public PR #167)."""
    m = make_bielik("mini")
    be = _continue_cpu_backend(m)
    be.CHUNK = 4
    tokens = torch.randint(3, 61, (14,), generator=torch.Generator().manual_seed(9)).tolist()
    with torch.no_grad():
        ref = m.model(input_ids=torch.tensor([tokens])).last_hidden_state[0, -1]
    _, h = be._continue(tokens)
    assert torch.allclose(h, ref, atol=1e-5), (h - ref).abs().max()
    kv6, _ = be._continue(tokens[:6])
    _, h2 = be._continue(tokens, prefix=kv6, m=6)
    assert torch.allclose(h2, ref, atol=1e-5), (h2 - ref).abs().max()


def test_single_prompt_longer_than_one_forward_runs_in_chunks():
    """A single prompt read one way beyond one_forward through _plain_hidden -> _continue with LlamaGraph: its readout
    equals one forward of the prompt. (Serving runs LlamaGraph's single prompts in flat rows, not here: this keeps the
    chunked path right for any caller.)"""
    m = make_bielik("mini")
    be = _continue_cpu_backend(m)
    be.CHUNK, be.one_forward = 4, 8
    tokens = torch.randint(3, 61, (14,), generator=torch.Generator().manual_seed(11)).tolist()
    with torch.no_grad():
        ref = m.model(input_ids=torch.tensor([tokens])).last_hidden_state[0, -1]
    h = be._plain_hidden([_Rows(GraphBackend._pack([tokens]))], [0])
    assert h.shape[0] == 1 and torch.allclose(h[0], ref, atol=1e-5), (h[0] - ref).abs().max()


def _kernel_visible(start, prq, se, T):
    """[T, T] the keys the Flat SOAM kernel reads for each query (llama_attn_kernels, FLAT without tw): [start,
    min(i + 1, prq)) unchecked, then hi .. i where i < se[key]."""
    vis = np.zeros((T, T), dtype=bool)
    for i in range(T):
        lo, hi = start[i], min(i + 1, prq[i])
        vis[i, lo:hi] = True
        for j in range(max(hi, lo), i + 1):
            vis[i, j] = i < se[j]
    return vis


def test_flat_plan_keeps_a_groups_other_roots_apart():
    """A group whose prompts begin with different tokens packs to a trie of several roots. flat_plan gave every token
    after the first root's block that block as its prefix, which the CUDA kernel reads without the subtree check: the
    second root's prompt saw the first prompt's tokens (the CPU reference, which checks every key, did not). Each
    root's tokens now begin their own interval; a single root's plan is as before."""
    from basal.llama_attn import visible
    groups = [[[1, 5, 9, 12], [2, 4, 6], [1, 5, 7, 8, 3]],          # roots 1 and 2, the first with two branches
              [[2, 4, 6, 8, 14], [3, 9], [2, 4, 1]]]                # a root without children, then two roots
    for grp in groups:
        pk = GraphBackend._pack(grp)
        assert sum(p < 0 for p in pk[4]) > 1
        (_, _, start, prq, se, _), _ = flat_plan([pk], [0], pad_id=0)
        T, sg, par = len(pk[0]), pk[2], pk[4]

        def anc(b):
            out = set()
            while b >= 0:
                out.add(b)
                b = par[b]
            return out
        truth = np.array([[j <= i and sg[j] in anc(sg[i]) for j in range(T)] for i in range(T)])
        assert (_kernel_visible(start, prq, se, T) == truth).all()
        assert (visible(1, T, T, start=torch.from_numpy(start), se=torch.from_numpy(se))[0].numpy() == truth).all()
    single = GraphBackend._pack([[1, 5, 9, 12, 10], [1, 5, 9, 13], [1, 5, 2]])
    (_, _, start, prq, se, _), _ = flat_plan([single], [0], pad_id=0)
    assert start.tolist() == [0] * 7 and prq.tolist() == [1, 2, 2, 2, 2, 2, 2]   # (root [1, 5]: unchecked)


def test_flat_padding_stays_inside_a_short_context():
    """A flat graph's row is padded up to its length T, the padding one more prompt from position 0. Its positions ran
    to the padding's length, past the RoPE table of a model whose context is shorter than the padding (a CUDA
    device-side assert in the graph; IndexError here). They wrap at the context now, and the prompts read as
    unpadded. A context longer than the padding keeps the positions as they were."""
    m = make_bielik("mini")
    m.config.max_position_embeddings = 16
    g = LlamaGraph(m, compile=False, merge=True)
    root = [1, 5, 9, 12, 3, 7]
    pk1, pk2 = GraphBackend._pack([root + [10, 11], root + [20]]), GraphBackend._pack([[2, 4, 6, 8, 14]])
    host, slots = flat_plan([pk1, pk2], [0, 1], pad_id=0)
    A = host[0].shape[1]
    with torch.no_grad():
        want = g.forward_flat(*[torch.from_numpy(x) for x in host[:6]], compiled=False)[slots]
    T, R = A + 40, 8  # (a flat graph of the next length: the padding longer than the context)
    shapes, _ = flat_plan([pk1, pk2], [0, 1], pad_id=0, T=T, R=R)
    static = [torch.zeros(x.shape, dtype=torch.long) for x in shapes]
    out = torch.zeros(R, m.config.hidden_size)

    class Graph:
        def replay(self):
            with torch.no_grad():
                out.copy_(g.forward_flat(*static[:6], compiled=False))
    be = GraphBackend.__new__(GraphBackend)
    be.model, be.llama, be.tok, be.dev = m, g, SimpleNamespace(pad_token_id=0), torch.device("cpu")
    be.graphs, be.two_way, be.pb, be._staging = {("lf", T, R): (Graph(), *static, out)}, None, None, None
    be._llama_flat_key = lambda n, r: ("lf", T, R)
    got = be._llama_flat_hidden([pk1, pk2], [0, 1])
    assert int(static[1].max()) < 16 and torch.allclose(got, want, atol=1e-5)
    m.config.max_position_embeddings = 4096  # (positions only: the graph's replay is not run)
    be.__dict__.pop("_max_pos", None)
    be.graphs[("lf", T, R)] = (SimpleNamespace(replay=lambda: None), *static, out)
    be._llama_flat_hidden([pk1, pk2], [0, 1])
    assert static[1][0, A:].tolist() == list(range(40))


def test_the_llama_modules_say_what_they_do():
    """Their docstrings named unreleased branches, llama_kernels imported a module that is not in the tree (always an
    ImportError, then its own code), and llama_graph's docstring claimed no transpose copies and no key / value
    concatenation in pass 2, which it does."""
    from pathlib import Path
    src = {n: (Path(__file__).parents[1] / "basal" / f"{n}.py").read_text()  # (llama_attn_kernels needs triton)
           for n in ("llama_attn", "llama_attn_kernels", "llama_graph", "llama_kernels")}
    assert not [n for n, s in src.items() if "release/3." in s or "import fp8rows" in s]
    from basal import llama_graph
    assert "zero transpose copies" not in llama_graph.__doc__ and "without KV concat" not in llama_graph.__doc__


def test_fp8_row_chunks_leave_a_per_tensor_scale_to_torchao(monkeypatch):
    """install_fp8_row_chunks wraps torchao's FP8 GEMM for per-row scales: a per-tensor scale stored as [1, 1] passed
    its shape test and was cut by rows (scale_a[i:j], empty past the first row) once a had more rows than a chunk. It
    takes torchao's own GEMM now; per-row scales keep the row chunks."""
    import sys
    import types

    from basal import llama_kernels as lk
    calls = []
    f8 = types.ModuleType("float8_tensor")
    f8.addmm_float8_unwrapped_inference = lambda *a, **k: calls.append("torchao")
    names = ["torchao", "torchao.quantization", "torchao.quantization.quantize_",
             "torchao.quantization.quantize_.workflows", "torchao.quantization.quantize_.workflows.float8"]
    for n in names:
        monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    sys.modules[names[-1]].float8_tensor = f8
    monkeypatch.setitem(sys.modules, names[-1] + ".float8_tensor", f8)
    monkeypatch.setattr(lk, "_FP8_ROWS_ORIG", [])
    monkeypatch.setattr(lk, "_FP8_ROWS_L2", [0])
    monkeypatch.setattr(lk, "_llama_scaled_mm_rows", lambda *a: calls.append("rows"))
    K, N = 4096, 4096
    assert lk.install_fp8_row_chunks((12, 1), 1 << 20, [(K, N)])
    rows = lk._fp8_rows_for(K, N)
    M = rows * 3
    a, b = torch.zeros(M, K), torch.zeros(K, N)
    f8.addmm_float8_unwrapped_inference(a, torch.ones(1, 1), b, torch.ones(1, 1), torch.bfloat16)
    f8.addmm_float8_unwrapped_inference(a, torch.ones(M, 1), b, torch.ones(1, N), torch.bfloat16)
    assert calls == ["torchao", "rows"]


def test_flat_visibility_without_starts_reads_from_key_0():
    """llama_attn.visible (attention()'s CPU reference) for flat rows without starts failed on start[i] (None); the
    kernel reads such rows from key 0. The rows with starts are as before."""
    from basal.llama_attn import visible
    se = torch.tensor([4, 4, 3, 4])
    got = visible(1, 4, 4, se=se)[0]
    want = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]], dtype=torch.bool)
    assert torch.equal(got, want)
    assert torch.equal(visible(1, 4, 4, start=torch.zeros(4, dtype=torch.long), se=se)[0], want)


def test_the_attention_op_gets_its_ancestor_matrix_contiguous(monkeypatch):
    """The kernel reads the ancestor matrix's rows by stride with their entries one byte apart: a uint8 matrix (or a
    bool one, whose cast keeps its strides) that was not contiguous was passed as it was."""
    import types

    from basal import llama_attn
    seen = {}

    def op(q, k, v, qi, pr, start, sb, anc, *a, **kw):
        seen["anc"] = anc
        return q
    monkeypatch.setattr(llama_attn, "prepare", lambda: None)
    monkeypatch.setattr(llama_attn, "device_properties", lambda d: (232448, 9))
    monkeypatch.setattr(torch.ops, "basal", types.SimpleNamespace(llama_attn=op), raising=False)
    q = torch.zeros(1, 2, 3, 16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))  # (else the CPU reference runs)
    for dt in (torch.uint8, torch.bool):
        anc = torch.ones(1, 4, 4, dtype=dt).transpose(1, 2)
        llama_attn.attention(q, q, q, sb=torch.zeros(1, 3, dtype=torch.long), anc=anc, nr=0)
        assert seen["anc"].is_contiguous() and seen["anc"].dtype == torch.uint8


def test_the_llama_modules_name_their_files_ops_and_rounding():
    """llama_graph's docstring named basal/attn_meta.py (the file is llama_attn.py), llama_kernels listed an
    add_rmsnorm_fp8_block op that does not exist and called its CPU fallback exact, though the fused FP8 SwiGLU
    kernels keep the fp32 product; the looped Llama graph's _quant_rowfp8 said every Coda layer stays bf16, while
    its caller passes the row end, so Coda layers before it are row FP8."""
    from pathlib import Path
    src = {n: (Path(__file__).parents[1] / "basal" / f"{n}.py").read_text()
           for n in ("llama_graph", "llama_kernels", "varloop_graph")}
    assert "attn_meta" not in src["llama_graph"] and "add_rmsnorm_fp8_block" not in src["llama_kernels"]
    rowfp8 = src["varloop_graph"].split("def _quant_rowfp8", 1)[1].split('"""')[1]  # (its docstring)
    assert "exact PyTorch fallback" not in src["llama_kernels"] and "ALL Coda layers" not in rowfp8


def test_an_unreadable_basal_json_is_refused_not_read_as_every_layer_two_way(tmp_path):
    """bidir_layers_of read an unreadable basal.json as None, which means every layer two-way. It names the file now
    (the serving path refused it earlier, in graph_options); a missing file is still None."""
    from basal.llama_graph import bidir_layers_of
    assert bidir_layers_of(tmp_path) is None
    (tmp_path / "basal.json").write_text('{"two_way": {"max_prompt": 64}, "bidir_layers": [1')
    with pytest.raises(ValueError, match="basal.json cannot be read"):
        bidir_layers_of(tmp_path)
    (tmp_path / "basal.json").write_text('{"bidir_layers": [0, 2]}')
    assert bidir_layers_of(tmp_path) == [0, 2]
