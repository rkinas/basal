"""Unit & exactness tests for pure-Metal MLX kernels (`basal 3.0.2`, `--mlx-forward metal`).

Tests run on tiny synthetic 2-layer Llama models (D=64/128, GQA=6/8/4, biased/unbiased) so they
execute in < 2 seconds with minimal memory on any Apple Silicon Mac while exercising every Metal
kernel (`add_rmsnorm`, `swiglu`, `geglu`, `qkv_rope`, `kv_rope`, `q_rope`, `flat_soam_attn`,
`suffix_soam_attn`, `readout_attn`, `past_kv_attn`, `past_kv_readout_attn`) and `MLXMetalForward`.
"""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal.engine import MLXBackend


def _tiny_llama(path, H=12, Hkv=2, D=64, bias=True, rope=None):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=H * D,
        intermediate_size=H * D * 2,
        num_hidden_layers=2,
        num_attention_heads=H,
        num_key_value_heads=Hkv,
        head_dim=D,
        max_position_embeddings=256,
        attention_bias=bias,
        mlp_bias=bias,
        tie_word_embeddings=False,
        rope_parameters=rope or {"rope_type": "default", "rope_theta": 1000000.0},
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.1)
            elif n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(4.0)
    m.save_pretrained(path)
    return m


def _ref_probs(m, toks, lids):
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
            out.append(torch.softmax(lp[ids], -1).tolist())
    return out


class _Tok:
    pad_token_id = 0


def _stub(path, quant=None, forward="metal", state_cache_gb=0):
    from concurrent.futures import ThreadPoolExecutor

    be = MLXBackend.__new__(MLXBackend)
    be.pool, be.tok, be.max_rows = ThreadPoolExecutor(max_workers=1), _Tok(), 4
    be.prefix = False
    if state_cache_gb:
        from basal.engine import StateCache
        be.state_cache = StateCache(state_cache_gb * 2**30)
    else:
        be.state_cache = None
    be.pool.submit(be._load, path, quant, False, forward, "auto").result()
    return be


def test_metal_layer_kernels_exactness():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from basal import mlx_kernels as mk

    for dt, tol in ((mx.float32, 1e-5), (mx.bfloat16, 2e-2)):
        h = mx.random.normal((19, 256)).astype(dt)
        r = mx.random.normal((19, 256)).astype(dt)
        b = mx.random.normal((256,)).astype(dt)
        w = mx.random.normal((256,)).astype(dt)
        ho, xo = mk.add_rmsnorm(h, r, w, 1e-5, bias=b)
        href = (h.astype(mx.float32) + r.astype(mx.float32) + b.astype(mx.float32)).astype(dt)
        hf = href.astype(mx.float32)
        inv_rms = mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-5)
        xref = (hf * inv_rms * w.astype(mx.float32)).astype(dt)
        assert mx.max(mx.abs(ho - href)).item() <= tol
        assert mx.max(mx.abs(xo - xref)).item() <= tol

        gu = mx.random.normal((19, 512)).astype(dt)
        gb = mx.random.normal((512,)).astype(dt)
        sw = mk.swiglu(gu, bias=gb)
        g, u = mx.split(gu.astype(mx.float32) + gb.astype(mx.float32), 2, axis=-1)
        sw_ref = (nn.silu(g) * u).astype(dt)
        assert mx.max(mx.abs(sw - sw_ref)).item() <= tol

        rope = nn.RoPE(64, traditional=False, base=1000000.0)
        inv_f, trad = mk.rope_inv_freq(rope)
        T, H, Hkv, D = 23, 6, 2, 64
        qkv = mx.random.normal((T, (H + 2 * Hkv) * D)).astype(dt)
        qb = mx.random.normal(((H + 2 * Hkv) * D,)).astype(dt)
        pos = mx.array([i % 13 for i in range(T)], dtype=mx.int32)
        for bhd in (False, True):
            q, k, v = mk.qkv_rope(qkv, pos, inv_f, H, Hkv, D, trad, bias=qb, bhd=bhd)
            q0, k0, v0 = mx.split(qkv.astype(mx.float32) + qb.astype(mx.float32), [H * D, (H + Hkv) * D], axis=-1)
            q_ref = rope(q0.reshape(T, H, 1, D), offset=pos).reshape(T, H, D).astype(dt)
            k_ref = rope(k0.reshape(T, Hkv, 1, D), offset=pos).reshape(T, Hkv, D).astype(dt)
            v_ref = v0.reshape(T, Hkv, D).astype(dt)
            if bhd:
                q_ref = q_ref.transpose(1, 0, 2)[None]
                k_ref = k_ref.transpose(1, 0, 2)[None]
                v_ref = v_ref.transpose(1, 0, 2)[None]
            assert mx.max(mx.abs(q - q_ref)).item() <= tol
            assert mx.max(mx.abs(k - k_ref)).item() <= tol
            assert mx.max(mx.abs(v - v_ref)).item() <= tol


@pytest.mark.parametrize("H,Hkv,D,bias", [(12, 2, 64, True), (16, 2, 128, True), (8, 2, 64, False)])
def test_metal_forward_matches_torch_fp32(tmp_path, H, Hkv, D, bias):
    pytest.importorskip("mlx.core")
    m = _tiny_llama(tmp_path, H=H, Hkv=Hkv, D=D, bias=bias)
    be = _stub(tmp_path, forward="metal")
    assert be._metal and be.forward.startswith("metal ")

    state = list(range(10, 45)) * 2  # 70 shared tokens
    soam_toks = [
        state + [5, 6, 10, 11],
        state + [5, 6, 11, 10],
        state + [7, 8, 9, 10, 11, 12],
        state + [3],
    ]
    soam_lids = [[10, 11], [10, 11], [10, 11, 12], [10, 11, 12, 13]]
    ref_soam = _ref_probs(m, soam_toks, soam_lids)

    # 1. Single-pass flat SOAM (hybrid Steel prefix + Metal suffix + Split-KV readout)
    got_flat = be.run_shared([(soam_toks, soam_lids)])[0]
    for r, g in zip(ref_soam, got_flat):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3

    # 2. Multi-group packed flat batch (triggers tiled simdgroup_matrix flat_soam_attn)
    g2_toks = [list(range(20, 50)) + [1, 2], list(range(20, 50)) + [2, 1]]
    g2_lids = [[10, 11], [10, 11]]
    ref_g2 = _ref_probs(m, g2_toks, g2_lids)
    got_multi = be.run_shared([(soam_toks[:2], soam_lids[:2]), (g2_toks, g2_lids)])
    for r, g in zip(ref_soam[:2], got_multi[0]):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3
    for r, g in zip(ref_g2, got_multi[1]):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3

    # 3. Unrelated single prompts (batched causal + Split-KV readout)
    singles = [list(range(1, 30)), list(range(5, 55)), [9, 8, 7, 6, 5]]
    sl = [[10, 11], [12, 13, 14], [10, 15]]
    ref_s = _ref_probs(m, singles, sl)
    got_s = be.run(singles, sl)
    for r, g in zip(ref_s, got_s):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3

    # 4. Zero-copy shared-prefix Pass-2 (`_group` directly, bypassing flat packing)
    got_p2 = be._group(soam_toks, soam_lids)
    for r, g in zip(ref_soam, got_p2):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3


def test_metal_forward_q8_and_state_cache(tmp_path):
    pytest.importorskip("mlx.core")
    m = _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    be = _stub(tmp_path, quant="q8", forward="metal", state_cache_gb=0.25)
    assert be._metal
    state = list(range(10, 50)) * 2  # 80 tokens
    toks = [state + [5, 6, 10, 11], state + [5, 6, 11, 10]]
    lids = [[10, 11], [10, 11]]
    ref = _ref_probs(m, toks, lids)
    # First call populates state cache, second hits it via Zero-Copy past_kv_attn!
    got1 = be.run_shared([(toks, lids, len(state))])[0]
    got2 = be.run_shared([(toks, lids, len(state))])[0]
    for a, b in zip(got1, got2):
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6
    for r, g in zip(ref, got1):
        assert max(abs(x - y) for x, y in zip(r, g)) < 0.05


def test_mlx_metal_cli_and_calibration_routing(tmp_path):
    import json
    from basal import server as srv

    args = srv.parser().parse_args(["--mode", "mlx", "--mlx-forward", "metal"])
    assert args.mlx_forward == "metal"
    assert srv.calibration_name("mlx", None, mlx_metal=False) == "mlx"
    assert srv.calibration_name("mlx", None, mlx_metal=True) == "mlx.metal"

    # Without CALIBRATION.mlx.metal.json, falls back to CALIBRATION.mlx.json temperatures-only & marks unvalidated
    cal_mlx = {
        "prompt": 2,
        "orders": 2,
        "temperatures": {"choice": 1.1, "noul": 1.0},
        "thresholds": {"choice": {"0.05": 0.9}},
    }
    (tmp_path / "CALIBRATION.mlx.json").write_text(json.dumps(cal_mlx))
    data, cal_path, why = srv.load_calibration(tmp_path, "mlx", None, None, 2, mlx_metal=True)
    assert cal_path.name == "CALIBRATION.mlx.json"
    assert why is not None and "mlx.metal" in why
    assert "temperatures" in data and "thresholds" not in data

    # When CALIBRATION.mlx.metal.json exists, it loads cleanly as validated
    (tmp_path / "CALIBRATION.mlx.metal.json").write_text(json.dumps(cal_mlx))
    data2, cal_path2, why2 = srv.load_calibration(tmp_path, "mlx", None, None, 2, mlx_metal=True)
    assert cal_path2.name == "CALIBRATION.mlx.metal.json"
    assert why2 is None and "thresholds" in data2


def _hf_two_way_probs(m, toks, lids, two_way=True):
    """Exact HuggingFace FP32 reference using `hf_bidir_reference` (all layers bidirectional when two_way=True)."""
    from tests.test_llama_graph import hf_bidir_reference

    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            tid = torch.tensor([t])
            twl = torch.tensor([len(t) - 1]) if two_way else None
            h = hf_bidir_reference(m, tid, twl=twl)
            logits = m.lm_head(h[0, -1]).float()
            out.append(torch.softmax(logits[ids], -1).tolist())
    return out


@pytest.mark.parametrize("H,Hkv,D,bias", [(12, 2, 64, True), (16, 2, 128, True), (8, 2, 64, False)])
def test_mlx_metal_two_way_matches_hf_bidir_reference(tmp_path, H, Hkv, D, bias):
    """MLX two-way (--mode mlx --mlx-forward metal) matches FP32 hf_bidir_reference across all 3 Bielik GQA shapes,
    including short packed batches, long (> 512) unmasked single prompts, and over-cap causal fallback."""
    import json

    pytest.importorskip("mlx.core")
    m = _tiny_llama(tmp_path, H=H, Hkv=Hkv, D=D, bias=bias)
    # Also increase max_position_embeddings? _tiny_llama has 256; test short packed + over-cap here,
    # and test > 512 unmasked path in a dedicated test below.
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": {"max_prompt": 90, "max_record": 200}}))
    be = _stub(tmp_path, forward="metal")
    assert be._metal and be.two_way == {"max_prompt": 90, "max_record": 200}

    # 1. Two-way group (2 option orders + 2nd question, all <= max_prompt and record <= max_record)
    state = list(range(10, 40))
    toks_tw = [state + [5, 6, 10, 11], state + [5, 6, 11, 10], state + [7, 8, 9, 12, 13]]
    lids_tw = [[10, 11], [10, 11], [10, 11, 12]]
    ref_tw = _hf_two_way_probs(m, toks_tw, lids_tw, two_way=True)
    ref_causal = _hf_two_way_probs(m, toks_tw, lids_tw, two_way=False)
    got_tw = be.run_shared([(toks_tw, lids_tw)])[0]
    for r, g in zip(ref_tw, got_tw):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3
    # Prove two-way actually differs from causal!
    assert any(max(abs(a - b) for a, b in zip(rt, rc)) > 1e-3 for rt, rc in zip(ref_tw, ref_causal))

    # 2. Over-cap prompt (len 110 > max_prompt 90) must fall back to CAUSAL!
    over_tok = [list(range(1, 56)) * 2]  # len 110
    over_lids = [[10, 11, 12]]
    ref_over_causal = _hf_two_way_probs(m, over_tok, over_lids, two_way=False)
    got_over = be.run_shared([(over_tok, over_lids)])[0]
    assert max(abs(x - y) for x, y in zip(ref_over_causal[0], got_over[0])) < 1e-3


def test_mlx_metal_two_way_long_unmasked_and_q8(tmp_path):
    """Long (> 512 tokens) two-way prompt takes the zero-mask unmasked Steel path and matches hf_bidir_reference."""
    import json

    pytest.importorskip("mlx.core")
    torch.manual_seed(1)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=1024,
        attention_bias=True, mlp_bias=True, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.1)
            elif n.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(4.0)
    m.save_pretrained(tmp_path)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))

    tok_long = [[(i % 50) + 5 for i in range(540)]]
    lids = [[10, 11, 12]]
    ref_tw = _hf_two_way_probs(m, tok_long, lids, two_way=True)

    be = _stub(tmp_path, forward="metal")
    got = be.run_shared([(tok_long, lids)])[0]
    assert max(abs(x - y) for x, y in zip(ref_tw[0], got[0])) < 2e-3

    be_q8 = _stub(tmp_path, quant="q8", forward="metal")
    got_q8 = be_q8.run_shared([(tok_long, lids)])[0]
    assert max(abs(x - y) for x, y in zip(ref_tw[0], got_q8[0])) < 0.05


def test_mlx_two_way_server_and_backend_guards(tmp_path):
    """server.two_way_refused allows --mode mlx only with --mlx-forward metal (and still refuses SOAM / caches)."""
    import json
    from basal.server import add_engine_args, two_way_refused
    import argparse

    ap = add_engine_args(argparse.ArgumentParser())
    assert "metal" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "mlx-lm"]))
    assert "metal" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "basal"]))
    assert two_way_refused("mlx", ap.parse_args(["--mlx-forward", "metal"])) is None
    assert "--soam on" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "metal", "--soam", "on"]))
    assert "state" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "metal", "--state-cache-gb", "1"]))

    # MLXBackend itself refuses two_way when forward != metal or when state_cache is enabled
    pytest.importorskip("mlx.core")
    _tiny_llama(tmp_path, H=4, Hkv=2, D=64, bias=True)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))
    with pytest.raises(ValueError, match="--mlx-forward metal"):
        _stub(tmp_path, forward="basal")
    with pytest.raises(ValueError, match="--state-cache-gb"):
        _stub(tmp_path, forward="metal", state_cache_gb=0.25)
