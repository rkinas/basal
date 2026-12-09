"""Unit & exactness tests for pure-Metal MLX kernels (`basal 3.0.1`, `--mlx-forward metal`).

Tests run on tiny synthetic 2-layer Llama models (D=64/128, GQA=6/8/4, biased/unbiased) so they
execute in < 2 seconds with minimal memory on any Apple Silicon Mac while exercising every Metal
kernel (`add_rmsnorm`, `swiglu`, `qkv_rope`, `kv_rope`, `q_rope`, `flat_soam_attn`,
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
        rb = (r.astype(mx.float32) + b.astype(mx.float32)).astype(dt)
        href = (h.astype(mx.float32) + rb.astype(mx.float32)).astype(dt)
        hf = href.astype(mx.float32)
        inv_rms = mx.rsqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-5)
        xref = (hf * inv_rms * w.astype(mx.float32)).astype(dt)
        assert mx.max(mx.abs(ho - href)).item() <= tol
        assert mx.max(mx.abs(xo - xref)).item() <= tol

        gu = mx.random.normal((19, 512)).astype(dt)
        gb = mx.random.normal((512,)).astype(dt)
        sw = mk.swiglu(gu, bias=gb)
        g, u = mx.split(gu + gb, 2, axis=-1)
        sw_ref = nn.silu(g) * u
        assert mx.max(mx.abs(sw - sw_ref)).item() <= tol

        rope = nn.RoPE(64, traditional=False, base=1000000.0)
        inv_f, trad = mk.rope_inv_freq(rope)
        T, H, Hkv, D = 23, 6, 2, 64
        qkv = mx.random.normal((T, (H + 2 * Hkv) * D)).astype(dt)
        qb = mx.random.normal(((H + 2 * Hkv) * D,)).astype(dt)
        pos = mx.array([i % 13 for i in range(T)], dtype=mx.int32)
        for bhd in (False, True):
            q, k, v = mk.qkv_rope(qkv, pos, inv_f, H, Hkv, D, trad, bias=qb, bhd=bhd)
            q0, k0, v0 = mx.split(qkv + qb, [H * D, (H + Hkv) * D], axis=-1)
            q_ref = rope(q0.reshape(T, H, 1, D), offset=pos).reshape(T, H, D)
            k_ref = rope(k0.reshape(T, Hkv, 1, D), offset=pos).reshape(T, Hkv, D)
            v_ref = v0.reshape(T, Hkv, D)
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

    # 1. One group packed into a flat row (up to 1,024 tokens: MLX's attention with a block mask) + Split-KV readout
    got_flat = be.run_shared([(soam_toks, soam_lids)])[0]
    for r, g in zip(ref_soam, got_flat):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3

    # 2. Multi-group packed flat batch (T <= 1024 uses direct-BHD Steel block-diagonal mask)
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
    import argparse
    import json
    from basal import calibrate as cal
    from basal import server as srv
    from basal import ui

    args = srv.parser().parse_args(["--mode", "mlx", "--mlx-forward", "metal"])
    assert args.mlx_forward == "metal"
    assert srv.calibration_name("mlx", None, mlx_metal=False) == "mlx"
    assert srv.calibration_name("mlx", None, mlx_metal=True) == "mlx.metal"
    assert srv.calibration_name("mlx", "q8", mlx_metal=True) == "mlx.metal.q8"

    # Without CALIBRATION.mlx.metal.json, falls back to CALIBRATION.mlx.json temperatures-only & marks unvalidated
    cal_mlx = {
        "prompt": 2,
        "orders": 2,
        "engine": "mlx",
        "temperatures": {"choice": 1.1, "noul": 1.0},
        "thresholds": {"choice": {"0.05": 0.9}},
    }
    (tmp_path / "CALIBRATION.mlx.json").write_text(json.dumps(cal_mlx))
    data, cal_path, why = srv.load_calibration(tmp_path, "mlx", None, None, 2, mlx_metal=True)
    assert cal_path.name == "CALIBRATION.mlx.json"
    assert why is not None and "mlx.metal" in why
    assert "temperatures" in data and "thresholds" not in data

    # basal-calibrate: engine_name, engine_family, file_engine, and --keep-shipped refusal for mlx vs mlx.metal[.q8]
    assert cal.engine_name("mlx", None, mlx_metal=True) == "mlx.metal"
    assert cal.engine_name("mlx", "q8", mlx_metal=True) == "mlx.metal.q8"
    assert cal.engine_family("mlx.metal") == "mlx.metal"
    assert cal.engine_family("mlx.metal.q8") == "mlx.metal.q8"
    assert cal.file_engine({}, tmp_path / "CALIBRATION.mlx.metal.json") == "mlx.metal"
    assert cal.file_engine({}, tmp_path / "CALIBRATION.mlx.metal.q8.json") == "mlx.metal.q8"
    with pytest.raises(SystemExit, match="--keep-shipped"):
        cal.check_keep_engine(("choice",), cal_mlx, tmp_path / "CALIBRATION.mlx.json", "mlx", None, mlx_metal=True)
    with pytest.raises(SystemExit, match="--keep-shipped"):
        cal.check_keep_engine(("choice",), {"engine": "mlx.metal"}, tmp_path / "CALIBRATION.mlx.metal.json",
                              "mlx", "q8", mlx_metal=True)

    # When CALIBRATION.mlx.metal.json exists, it loads cleanly as validated and passes --keep-shipped
    cal_metal = {**cal_mlx, "engine": "mlx.metal"}
    (tmp_path / "CALIBRATION.mlx.metal.json").write_text(json.dumps(cal_metal))
    data2, cal_path2, why2 = srv.load_calibration(tmp_path, "mlx", None, None, 2, mlx_metal=True)
    assert cal_path2.name == "CALIBRATION.mlx.metal.json"
    assert why2 is None and "thresholds" in data2
    cal.check_keep_engine(("choice",), cal_metal, cal_path2, "mlx", None, mlx_metal=True)

    # ui.facts maps mlx.metal and mlx.metal.q8 cleanly
    fake_srv = argparse.Namespace(backend=object(), cal_file=None, cal={}, prepared=None, context=None,
                                  md=None, fmt=2, orders=2, soam=True, layout="canonical", dual=False,
                                  two_way=None, prefix_bidir=None, states_cached=False, evidence=None)
    fake_a = argparse.Namespace(no_calibration=True, quant=None, revision=None)
    f_metal = dict(ui.facts(fake_srv, fake_a, "mlx.metal"))
    assert "(mlx)" in f_metal["engine"] and f_metal.get("quantisation") is None
    f_q8 = dict(ui.facts(fake_srv, fake_a, "mlx.metal.q8"))
    assert "(mlx)" in f_q8["engine"] and f_q8.get("quantisation") == "q8"


def test_mlx_metal_calibrate_http_context(monkeypatch):
    """basal-calibrate --url recognizes mlx.metal and mlx.metal.q8 served modes."""
    import argparse
    import httpx
    from basal import calibrate as cal

    for served_mode, want_quant in (("mlx.metal", None), ("mlx.metal.q8", "q8")):
        class _Resp:
            status_code = 200

            def json(self):
                return {"models": [{"name": "m", "mode": served_mode, "mlx_forward": "metal",
                                    "orders": 2, "prompt_format": 2, "calibration": "none"}]}

        monkeypatch.setattr(httpx, "get", lambda *a, **kw: _Resp())
        a = argparse.Namespace(url="http://127.0.0.1:8000", api_key=None, mode=None, model=None,
                               revision=None, calibration=None, no_calibration=True, layout=None)
        c = cal.http_context(a)
        assert c.kind == "mlx" and c.mlx_metal is True and c.quant == want_quant
        assert cal.engine_name(c.kind, c.quant, c.preset, c.llama_graph, c.mlx_metal) == served_mode


def test_mlx_metal_direct_zero_mask_attention_kernels():
    """Directly verify zero-mask Metal `flat_soam_attn` and `suffix_soam_attn` against exact FP32 reference."""
    mx = pytest.importorskip("mlx.core")
    from basal import mlx_attn_kernels as ma

    H, Hkv, D = 12, 2, 64
    P, slen, nq = 40, 12, 3
    T = P + nq * slen
    grp_l = [0] * T
    seg_l = [0] * P + [s for s in range(1, nq + 1) for _ in range(slen)]
    bstart_l = [P + (s - 1) * slen for s in range(1, nq + 1) for _ in range(slen)]
    grp = mx.array(grp_l, dtype=mx.int32)
    seg = mx.array(seg_l, dtype=mx.int32)
    bstart = mx.array(bstart_l, dtype=mx.int32)
    scale = D ** -0.5

    q = mx.random.normal((T, H, D)).astype(mx.float32)
    k = mx.random.normal((T, Hkv, D)).astype(mx.float32)
    v = mx.random.normal((T, Hkv, D)).astype(mx.float32)

    si, sj = seg[:, None], seg[None, :]
    mask = (mx.tril(mx.ones((T, T), dtype=mx.bool_)) & ((sj == 0) | (sj == si)))[None, None]
    ref = mx.fast.scaled_dot_product_attention(
        q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None],
        scale=scale, mask=mask,
    )[0].transpose(1, 0, 2)

    bb = ma.compute_block_bounds(grp_l, seg_l, two_way=False)
    o_flat = ma.flat_soam_attn(q, k, v, grp, seg, bb, scale, two_way=False)
    o_sfx = ma.suffix_soam_attn(q[P:], k, v, bstart, P, scale)
    assert mx.max(mx.abs(o_flat - ref)).item() < 1e-4
    assert mx.max(mx.abs(o_sfx - ref[P:])).item() < 1e-4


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

    # 2. Over-cap by max_prompt (len 110 > max_prompt 90) must fall back to CAUSAL!
    over_tok = [list(range(1, 56)) * 2]  # len 110
    over_lids = [[10, 11, 12]]
    ref_over_causal = _hf_two_way_probs(m, over_tok, over_lids, two_way=False)
    got_over = be.run_shared([(over_tok, over_lids)])[0]
    assert max(abs(x - y) for x, y in zip(ref_over_causal[0], got_over[0])) < 1e-3

    # 3. Over-cap by max_record (each prompt len 70 <= max_prompt 90, but 4 prompts with shared len 10
    #    have record = 10 + 4 * 60 = 250 > max_record 200) must also fall back to CAUSAL!
    pre = list(range(10, 20))
    rec_toks = [pre + [(i + s) % 50 + 5 for i in range(60)] for s in range(4)]
    rec_lids = [[10, 11]] * 4
    ref_rec_causal = _hf_two_way_probs(m, rec_toks, rec_lids, two_way=False)
    ref_rec_tw = _hf_two_way_probs(m, rec_toks, rec_lids, two_way=True)
    got_rec = be.run_shared([(rec_toks, rec_lids)])[0]
    for rc, g in zip(ref_rec_causal, got_rec):
        assert max(abs(x - y) for x, y in zip(rc, g)) < 1e-3
    assert any(max(abs(a - b) for a, b in zip(rc, rt)) > 1e-3 for rc, rt in zip(ref_rec_causal, ref_rec_tw))


def test_mlx_metal_two_way_long_unmasked_mixed_and_q8(tmp_path):
    """Long (> 512 tokens) two-way prompt takes the zero-mask unmasked Steel path, mixed with a short
    two-way prompt in one call, with a large (> 10x tolerance) causal-vs-two-way gap."""
    import json

    pytest.importorskip("mlx.core")
    torch.manual_seed(7)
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
                p.normal_(0, 0.2)
            elif n.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")):
                p.mul_(5.0)
            elif n.endswith("lm_head.weight"):
                p.mul_(3.0)
    m.save_pretrained(tmp_path)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))

    # Put distinct tokens at the very end so bidirectional attention changes earlier token representations strongly!
    tok_long = [(i % 30) + 5 for i in range(520)] + [55, 56, 57, 58, 59, 60] * 4  # len 544 > 512
    tok_short = [(i % 20) + 5 for i in range(60)] + [55, 56, 57, 58]             # len 64 <= 512
    lids_long = [10, 11, 12]
    lids_short = [10, 11, 12]

    ref_tw = _hf_two_way_probs(m, [tok_long, tok_short], [lids_long, lids_short], two_way=True)
    ref_ca = _hf_two_way_probs(m, [tok_long, tok_short], [lids_long, lids_short], two_way=False)
    gap_long = max(abs(a - b) for a, b in zip(ref_tw[0], ref_ca[0]))
    gap_short = max(abs(a - b) for a, b in zip(ref_tw[1], ref_ca[1]))
    tol = 2e-3
    assert gap_long > 10 * tol, f"expected two-way/causal gap > {10 * tol}, got {gap_long}"
    assert gap_short > 10 * tol, f"expected two-way/causal gap > {10 * tol}, got {gap_short}"

    # Mix short (<= 512) and long (> 512) two-way prompts in ONE run_shared request!
    be = _stub(tmp_path, forward="metal")
    got = be.run_shared([([tok_long, tok_short], [lids_long, lids_short])])[0]
    assert max(abs(x - y) for x, y in zip(ref_tw[0], got[0])) < tol
    assert max(abs(x - y) for x, y in zip(ref_tw[1], got[1])) < tol

    be_q8 = _stub(tmp_path, quant="q8", forward="metal")
    got_q8 = be_q8.run_shared([([tok_long], [lids_long])])[0]
    assert max(abs(x - y) for x, y in zip(ref_tw[0], got_q8[0])) < 0.05


def test_mlx_two_way_server_and_backend_guards(tmp_path, capsys):
    """server.two_way_refused allows --mode mlx only with --mlx-forward metal (and still refuses SOAM / caches);
    MLXBackend raises clean SystemExit for unsupported two-way configs, on every forward: the mlx-lm and basal
    forwards would read a two-way model one way (basal-bench --modes mlx and library use, which the server's check
    does not cover)."""
    import argparse
    import json
    from basal.server import add_engine_args, two_way_refused

    ap = add_engine_args(argparse.ArgumentParser())
    assert "metal" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "mlx-lm"]))
    assert "metal" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "basal"]))
    assert two_way_refused("mlx", ap.parse_args(["--mlx-forward", "metal"])) is None
    assert "--soam on" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "metal", "--soam", "on"]))
    assert "state" in two_way_refused("mlx", ap.parse_args(["--mlx-forward", "metal", "--state-cache-gb", "1"]))

    pytest.importorskip("mlx.core")
    # Unsupported head_dim (D=16, like non-Bielik / Gemma 4 fallback) under --mlx-forward metal -> clean SystemExit
    _tiny_llama(tmp_path, H=4, Hkv=2, D=16, bias=True)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))
    with pytest.raises(SystemExit, match="--mlx-forward metal"):
        _stub(tmp_path, forward="metal")
    # the start-up said that the Metal forward does not run this model, and which forward does
    assert "this model runs --mlx-forward basal instead" in capsys.readouterr().out
    # the other forwards cannot read it two-way: refused, not read one way
    for fwd in ("mlx-lm", "basal"):
        with pytest.raises(SystemExit, match="--mlx-forward metal"):
            _stub(tmp_path, forward=fwd)

    # Supported model with state_cache under --mlx-forward metal -> clean SystemExit
    d64 = tmp_path / "d64"
    d64.mkdir()
    _tiny_llama(d64, H=4, Hkv=2, D=64, bias=True)
    (d64 / "basal.json").write_text(json.dumps({"two_way": True}))
    with pytest.raises(SystemExit, match="--state-cache-gb"):
        _stub(d64, forward="metal", state_cache_gb=0.25)
    for fwd in ("mlx-lm", "basal"):
        with pytest.raises(SystemExit, match="--mlx-forward metal"):
            _stub(d64, forward=fwd)
    assert "this model runs" not in capsys.readouterr().out  # (the Metal forward runs head size 64)

    # two-way in some layers only (basal.json "bidir_layers"): the Metal forward reads every layer two-way, so it is
    # refused (on every forward); a list of every layer is the default and is served
    (d64 / "basal.json").write_text(json.dumps({"two_way": True, "bidir_layers": [1]}))
    for fwd in ("metal", "basal"):
        with pytest.raises(SystemExit, match="bidir_layers"):
            _stub(d64, forward=fwd)
    (d64 / "basal.json").write_text(json.dumps({"two_way": True, "bidir_layers": [0, 1]}))
    be = _stub(d64, forward="metal")
    assert be._metal and be.two_way


@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.bfloat16, 5e-3)])
def test_metal_state_cache_equals_the_uncached_answers_to_rounding(tmp_path, capsys, dtype, tol):
    """--mlx-forward metal with a state cache: the metal forward is built (head_dim 64), the answers over a cached state
    equal the uncached ones to rounding, not bit for bit (other Metal kernels: past keys / values instead of the packed
    row; a 2-layer bf16 model differed by up to 9e-4), and the start-up says so. The basal forward stays bit for bit."""
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    import random
    m = _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    m.to(dtype).save_pretrained(tmp_path)
    random.seed(0)
    state = [random.randrange(3, 64) for _ in range(190)]
    toks = [state + [5, 6, 10, 11], state + [5, 6, 11, 10], state + [7, 8, 9, 10, 11, 12]]
    lids = [[10, 11], [10, 11], [10, 11, 12]]
    for fwd in ("metal", "basal"):
        plain, cached = _stub(tmp_path, forward=fwd), _stub(tmp_path, forward=fwd, state_cache_gb=0.25)
        assert cached._metal == (fwd == "metal")
        notice = "an answer over a cached state can differ from the uncached one by rounding" in capsys.readouterr().out
        assert notice == (fwd == "metal")
        p = plain.run_shared([(toks, lids)])[0]
        for n in range(2):  # cold, then from the cache
            c = cached.run_shared([(toks, lids, len(state))])[0]
            st = cached.state_cache.stats()
            assert (st["entries"], st["misses"], st["hits"]) == (1, 1, n)  # the second request continued the cached state
            assert [len(a) for a in c] == [len(a) for a in p] == [len(x) for x in lids]
            if fwd == "basal":
                assert p == c
            else:
                assert max(abs(x - y) for a, b in zip(p, c) for x, y in zip(a, b)) < tol


def _flat_layout(groups, P, n_sfx, slen):
    """grp / seg lists of a flat pack: per group a P-token prefix (segment 0), then n_sfx suffixes of slen tokens."""
    grp, seg = [], []
    for g in range(groups):
        grp += [g] * P
        seg += [0] * P
        for s in range(1, n_sfx + 1):
            grp += [g] * slen
            seg += [s] * slen
    return grp, seg


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("two_way", [False, True])
def test_flat_soam_attn_repeated_multi_group_parity(dtype, two_way):
    """flat_soam_attn on the packs MLXBackend._packed sends it (1,025 to 2,048 tokens, two or three groups) with
    suffixes long enough to fill whole 32-token key blocks, which the kernel skips: 30 calls on the same inputs all
    equal the first bit for bit and a float32 masked reference. Without the barrier between reading a key block's
    groups and skipping it, the threads that skipped first overwrote that metadata while others still read it, and
    whole query blocks came out wrong (bfloat16: 25-80% of the calls, float32: 1-7%; errors above 30)."""
    mx = pytest.importorskip("mlx.core")
    from basal import mlx_attn_kernels as ma

    dt = getattr(mx, dtype)
    tol = 1e-4 if dtype == "float32" else 3e-2
    H, Hkv, D = 12, 2, 128
    for groups, P, n_sfx, slen in ((2, 500, 4, 72), (3, 300, 3, 96)):
        grp_l, seg_l = _flat_layout(groups, P, n_sfx, slen)
        T = len(grp_l)
        assert 1024 < T <= 2048
        key = mx.random.key(T)
        q, k, v = (mx.random.normal((T, h, D), key=kk).astype(dt) for h, kk in zip((H, Hkv, Hkv), mx.random.split(key, 3)))
        grp, seg = mx.array(grp_l, dtype=mx.int32), mx.array(seg_l, dtype=mx.int32)
        gi, gj, si, sj = grp[:, None], grp[None, :], seg[:, None], seg[None, :]
        causal = mx.tril(mx.ones((T, T), dtype=mx.bool_)) & ((sj == 0) | (sj == si))
        vis = (gj == gi) & ((((si == 0) & (sj == 0)) | causal) if two_way else causal)
        f32 = [x.astype(mx.float32).transpose(1, 0, 2)[None] for x in (q, k, v)]
        ref = mx.fast.scaled_dot_product_attention(*f32, scale=D ** -0.5, mask=vis[None, None])[0].transpose(1, 0, 2)
        bb = ma.compute_block_bounds(grp_l, seg_l, two_way=two_way)
        first = ma.flat_soam_attn(q, k, v, grp, seg, bb, D ** -0.5, two_way=two_way)
        assert mx.max(mx.abs(first.astype(mx.float32) - ref)).item() < tol
        for _ in range(29):
            o = ma.flat_soam_attn(q, k, v, grp, seg, bb, D ** -0.5, two_way=two_way)
            assert mx.array_equal(o, first).item(), f"{groups} groups, T={T}: a repeated call differs"


def test_metal_packed_rows_of_1025_to_2048_tokens_repeat_and_match_basal(tmp_path, monkeypatch):
    """Engine level: groups packed into one forward of 1,025 to 2,048 tokens (the flat_soam_attn path of
    --mlx-forward metal) give the same answers on every call and match --mlx-forward basal. Before the barrier fix,
    7 to 14 of 30 calls of this bfloat16 head-size-128 model moved, by up to 0.15 in probability."""
    pytest.importorskip("mlx.core")
    import random

    from basal import mlx_attn_kernels as ma
    m = _tiny_llama(tmp_path, H=16, Hkv=2, D=128, bias=True)
    m.to(torch.bfloat16).save_pretrained(tmp_path)
    metal, basal = _stub(tmp_path, forward="metal"), _stub(tmp_path, forward="basal")
    calls = []
    flat = ma.flat_soam_attn
    monkeypatch.setattr(ma, "flat_soam_attn", lambda q, *a, **kw: calls.append(q.shape[0]) or flat(q, *a, **kw))
    rnd = random.Random(0)
    for groups, P, n_sfx, slen in ((2, 500, 4, 72), (3, 300, 3, 96)):
        req = []
        for _ in range(groups):
            state = [rnd.randrange(3, 64) for _ in range(P)]
            req.append(([state + [rnd.randrange(3, 64) for _ in range(slen)] for _ in range(n_sfx)], [[10, 11, 12]] * n_sfx))
        calls.clear()
        first = metal.run_shared(req)
        assert calls and all(1024 < t <= 2048 for t in calls)  # one pack, through flat_soam_attn
        ref = basal.run_shared(req)
        assert max(abs(x - y) for a, b in zip(ref, first) for pa, pb in zip(a, b) for x, y in zip(pa, pb)) < 0.06
        for _ in range(29):
            assert metal.run_shared(req) == first


def test_metal_forward_needs_whole_head_rope_in_every_layer():
    """MLXMetalForward.build checks every layer: its RoPE kernels rotate the whole head (inv_freq read at every
    d < D / 2, d paired with d + D / 2), so a RoPE over part of the head in any layer keeps the basal forward (build
    returns None) instead of rotating the wrong channels and reading inv_freq past its end."""
    pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from mlx_lm.models import llama

    from basal.mlx_metal import MLXMetalForward

    def model():
        return llama.Model(llama.ModelArgs(model_type="llama", hidden_size=256, num_hidden_layers=2,
                                           intermediate_size=512, num_attention_heads=4, num_key_value_heads=2,
                                           head_dim=64, rms_norm_eps=1e-5, vocab_size=64))
    assert MLXMetalForward.build(model()) is not None
    lm = model()
    lm.model.layers[1].self_attn.rope = nn.RoPE(32, base=10000.0)  # half the head, in a later layer
    assert MLXMetalForward.build(lm) is None


def test_swiglu_sep_adds_a_one_sided_bias():
    """swiglu_sep adds a gate bias without an up bias (and the reverse), instead of dropping both."""
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    from basal import mlx_kernels as mk
    g, u = mx.random.normal((7, 96), key=mx.random.key(1)), mx.random.normal((7, 96), key=mx.random.key(2))
    b = mx.random.normal((96,), key=mx.random.key(3))
    for gb, ub in ((b, None), (None, b), (b, b), (None, None)):
        want = nn.silu(g + (gb if gb is not None else 0)) * (u + (ub if ub is not None else 0))
        assert mx.max(mx.abs(mk.swiglu_sep(g, u, gb, ub) - want)).item() < 1e-5


def test_metal_hidden_refuses_several_readouts_per_row(tmp_path):
    """MLXMetalForward.hidden reads one readout per row; ro with more columns is refused (it read the first only)."""
    mx = pytest.importorskip("mlx.core")
    _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    be = _stub(tmp_path, forward="metal")
    ids = mx.array([[5, 6, 7, 8, 9]])
    assert be.fwd.hidden(ids, mx.array([[4]])).shape[:2] == (1, 1)
    with pytest.raises(NotImplementedError, match="one readout per row"):
        be.fwd.hidden(ids, mx.array([[2, 4]]))


@pytest.mark.parametrize("forward", ["metal", "basal"])
def test_group_splits_a_suffix_batch_over_the_token_budget(tmp_path, monkeypatch, forward):
    """MLXBackend._group runs a batch of a group's suffixes whose rows x padded length pass TOKEN_BUDGET in several
    forwards (by length, as _singles); a batch within the budget runs in one forward, as before. The answers still
    match the float32 reference prompt by prompt."""
    pytest.importorskip("mlx.core")
    m = _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    be = _stub(tmp_path, forward=forward)
    be.TOKEN_BUDGET = 256
    shapes = []
    fwd = be._forward
    monkeypatch.setattr(be, "_forward", lambda rows, prefix=None: shapes.append((len(rows), max(map(len, rows))))
                        or fwd(rows, prefix))
    state = list(range(10, 45)) * 2
    sfx = [[(7 * i + j) % 50 + 5 for j in range(n)] for i, n in enumerate((20, 120, 30, 100))]
    toks, lids = [state + s for s in sfx], [[10, 11], [10, 11, 12], [10, 11], [12, 13]]
    got = be._group(toks, lids)
    assert sorted(shapes) == [(2, 30), (2, 120)]  # 4 rows x 120 tokens > 256: [20, 30] and [100, 120]
    for r, g in zip(_ref_probs(m, toks, lids), got):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3
    shapes.clear()
    be._group(toks[:3:2], lids[:3:2])  # 2 rows x 30 tokens: one forward, in the request's order
    assert shapes == [(2, 30)]


@pytest.mark.parametrize("forward", ["mlx-lm", "basal", "metal"])
def test_mlx_refuses_a_llama_whose_mlp_activation_it_does_not_compute(tmp_path, forward):
    """Every MLX forward computes a Llama MLP with SiLU (mlx-lm reads no activation from the config): a checkpoint that
    asks for ReLU was served with SwiGLU and answered up to 0.14 away from transformers in probability. It is refused
    from its config.json before any weights are read, with the engines that compute it named; SiLU still serves."""
    pytest.importorskip("mlx.core")
    import json

    toks = [list(range(10, 45)) * 2 + [5, 6, 10, 11], list(range(3, 40)), [9, 8, 7, 6, 5, 4]]
    lids = [[10, 11, 12], [12, 13], [10, 15, 20, 21]]
    m = _tiny_llama(tmp_path / "silu")
    got = _stub(tmp_path / "silu", forward=forward).run(toks, lids)  # the positive control: SiLU, as transformers runs
    for r, g in zip(_ref_probs(m, toks, lids), got):
        assert max(abs(x - y) for x, y in zip(r, g)) < 1e-3
    d = tmp_path / "relu"
    _tiny_llama(d)
    cfg = json.loads((d / "config.json").read_text())
    cfg["hidden_act"] = "relu"
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "model.safetensors").unlink()  # the refusal comes from config.json alone, before the weights are looked for
    with pytest.raises(ValueError, match=r"hidden_act 'relu'.*--mode mlx computes .* with silu.*--mode eager"):
        _stub(d, forward=forward)


def test_mlx_activation_check_reads_the_text_config_of_each_architecture(tmp_path):
    """The check reads a multimodal wrapper's text_config, matches each model type MLX serves by its family, and
    passes the activations transformers computes the same way; an architecture it does not know is left to mlx-lm."""
    import json

    from basal.engine import mlx_activation_refused

    def refused(cfg):
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        return mlx_activation_refused(tmp_path)

    assert refused({"model_type": "llama", "hidden_act": "silu"}) is None
    assert refused({"model_type": "llama", "hidden_act": "swish"}) is None  # (transformers: the same nn.SiLU)
    assert refused({"model_type": "llama"}) is None  # (LlamaConfig's default: silu)
    assert "hidden_act 'gelu'" in refused({"model_type": "llama", "hidden_act": "gelu"})
    assert "hidden_act 'relu'" in refused({"model_type": "mistral", "hidden_act": "relu"})
    assert refused({"model_type": "qwen3_5_text", "hidden_act": "silu"}) is None
    assert "qwen3_5 model" in refused({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text",
                                                                                "hidden_act": "gelu"}})
    g4 = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text",
                                                  "hidden_activation": "gelu_pytorch_tanh"}}
    assert refused(g4) is None
    assert refused({"model_type": "gemma4_unified", "text_config": {"model_type": "gemma4_unified_text"}}) is None
    g4["text_config"]["hidden_activation"] = "gelu"  # (the exact GELU: mlx-lm computes the tanh approximation)
    assert "hidden_activation 'gelu'" in refused(g4)
    assert refused({"model_type": "phi3", "hidden_act": "gelu"}) is None
    (tmp_path / "config.json").write_text("{")
    assert mlx_activation_refused(tmp_path) is None  # (an unreadable config: mlx-lm's own loader reports it)


@pytest.mark.parametrize("quant", [False, True])
def test_metal_start_up_holds_one_layers_merged_copy_at_a_time(quant):
    """MLXMetalForward builds each layer's merged Q/K/V and gate/up arrays and points the original modules at views
    inside them before it builds the next layer, and returns the freed originals to the system: start-up adds at most
    about one layer's merged arrays to MLX's memory, not every layer's (8 layers here: 8 times as much before)."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    import gc

    from mlx_lm.models import llama

    from basal.mlx_metal import MLXMetalForward

    mx.random.seed(0)
    lm = llama.Model(llama.ModelArgs(model_type="llama", hidden_size=512, intermediate_size=1536, num_hidden_layers=8,
                                     num_attention_heads=8, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-5,
                                     vocab_size=64, rope_theta=1e6, attention_bias=True, mlp_bias=True,
                                     tie_word_embeddings=False, max_position_embeddings=256))
    if quant:
        nn.quantize(lm, group_size=64, bits=8, class_predicate=lambda p, m: isinstance(m, nn.Linear)
                    and p.startswith("model.layers."))
    mx.eval(lm.parameters())
    a, mlp = lm.model.layers[0].self_attn, lm.model.layers[0].mlp
    merged = sum(v.nbytes for m in (a.q_proj, a.k_proj, a.v_proj, mlp.gate_proj, mlp.up_proj)
                 for v in m.parameters().values())  # one layer's merged arrays (the same bytes as its originals)
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    fwd = MLXMetalForward.build(lm)
    mx.synchronize()
    assert fwd is not None and fwd.describe().endswith("qkv=merged, kv=merged, gate/up=merged)")
    assert mx.get_peak_memory() - before < 2 * merged
    assert mx.get_active_memory() - before < merged / 4  # (the originals are views: nothing is held twice afterwards)
    assert mx.get_cache_memory() < merged / 4


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("two_way", [False, True])
def test_flat_soam_attn_gives_the_float_tile_bits_on_every_chip(monkeypatch, D, two_way):
    """flat_soam_attn keeps the probabilities in float32 for P @ V: a bfloat16 call on a chip with bfloat simdgroup
    tiles (M3 and later) equals bit for bit the same call with float tiles, which M1 / M2 run. Rounding P to bfloat
    first gave other last bits by chip generation, and about a fifth of the elements were not correctly rounded."""
    mx = pytest.importorskip("mlx.core")
    from basal import mlx_attn_kernels as ma

    grp_l, seg_l = _flat_layout(3, 300, 3, 96)
    T = len(grp_l)
    q, k, v = (mx.random.normal((T, h, D), key=kk).astype(mx.bfloat16)
               for h, kk in zip((16, 2, 2), mx.random.split(mx.random.key(D), 3)))
    grp, seg = mx.array(grp_l, dtype=mx.int32), mx.array(seg_l, dtype=mx.int32)
    bb = ma.compute_block_bounds(grp_l, seg_l, two_way=two_way)
    chip = ma.flat_soam_attn(q, k, v, grp, seg, bb, D ** -0.5, two_way=two_way)
    monkeypatch.setattr(ma, "_mat_dtype", lambda dt: mx.float32)  # (the tiles of M1 / M2)
    tiles_f32 = ma.flat_soam_attn(q, k, v, grp, seg, bb, D ** -0.5, two_way=two_way)
    assert mx.array_equal(chip, tiles_f32).item()


def test_metal_forward_unmerged_fallback_matches_torch(tmp_path, monkeypatch):
    """When the projections of a layer do not stack (_stacked returns None), the Metal forward runs Q, K, V, gate and
    up as separate products (proj_qkv / proj_kv / swiglu_sep with both biases): its answers on single prompts, a
    packed group and the 2-pass prefix path still match float32 transformers."""
    pytest.importorskip("mlx.core")
    from basal import mlx_metal

    m = _tiny_llama(tmp_path, H=12, Hkv=2, D=64, bias=True)
    monkeypatch.setattr(mlx_metal, "_stacked", lambda mods: None)
    be = _stub(tmp_path, forward="metal")
    assert be._metal and be.fwd.describe().endswith("qkv=sep, kv=sep, gate/up=sep)")
    assert all(ly.qkv_proj is None and ly.kv_proj is None and ly.gu_proj is None for ly in be.fwd.layers)
    state = list(range(10, 45)) * 2
    toks = [state + [5, 6, 10, 11], state + [5, 6, 11, 10], state + [7, 8, 9, 10, 11, 12]]
    lids = [[10, 11], [10, 11], [10, 11, 12]]
    ref = _ref_probs(m, toks, lids)
    for got in (be.run(toks, lids), be.run_shared([(toks, lids)])[0], be._group(toks, lids)):
        for r, g in zip(ref, got):
            assert max(abs(x - y) for x, y in zip(r, g)) < 1e-4


def test_metal_past_kv_rows_of_up_to_8_tokens_take_the_zero_copy_kernel_in_any_batch(tmp_path):
    """MLX's fused attention reads up to 8 queries per row with unfused bf16 ops, which lose precision, when the queries
    times the query heads per KV head exceed 32. _hidden_past_kv chose its own zero-copy kernel by B * S <= 64, so 9-16
    suffix rows of up to 8 tokens over a shared prefix went to MLX's attention: the same rows answered 0.02-0.05 apart
    in probability in a batch of 12 and in batches of 8. They now take the zero-copy kernel in any batch."""
    pytest.importorskip("mlx.core")
    import json
    import random

    m = _tiny_llama(tmp_path, H=16, Hkv=2, D=128, bias=True)
    m.to(torch.bfloat16).save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 2048}))
    be = _stub(tmp_path, forward="metal")
    rnd = random.Random(0)
    prefix = [rnd.randrange(3, 64) for _ in range(300)]  # (served through _group above 1,024 tokens, or cut)
    for rows, slen in ((12, 6), (16, 8)):
        toks = [prefix + [rnd.randrange(3, 64) for _ in range(slen)] for _ in range(rows)]
        lids = [[10, 11, 12]] * rows
        be.max_rows = 16
        whole = be._group(toks, lids)
        be.max_rows = 8  # (batches of 8 rows: B * S <= 64, the zero-copy kernel before and after)
        split = be._group(toks, lids)
        assert max(abs(x - y) for a, b in zip(whole, split) for x, y in zip(a, b)) < 5e-3, f"{rows} x {slen}"


@pytest.mark.parametrize("forward", ["mlx-lm", "basal"])
def test_short_suffix_rows_over_a_prefix_are_read_with_mlx_full_attention_kernel(tmp_path, forward):
    """The mlx-lm and basal forwards read a group's suffix rows over its cached prefix with MLX's fused attention,
    which reads up to 8 queries per row with unfused bf16 ops, losing precision, when the queries times the query heads
    per KV head exceed 32. Such rows are now padded to 9 queries (MLX's full kernel): 8 rows of 6 tokens answer the same
    with and without a 9-token row in their batch (before, 0.01-0.05 apart). Rows of float32 keys are not padded."""
    pytest.importorskip("mlx.core")
    import json
    import random

    m = _tiny_llama(tmp_path, H=16, Hkv=2, D=128, bias=True)
    m.to(torch.bfloat16).save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 2048}))
    be = _stub(tmp_path, forward=forward)
    rnd = random.Random(1)
    prefix = be._prefix([rnd.randrange(3, 64) for _ in range(300)])
    sfx = [[rnd.randrange(3, 64) for _ in range(6)] for _ in range(8)]

    def probs(rows):
        return be._letters(be._forward(rows, prefix), [[10, 11, 12]] * len(rows))[:8]

    a, b = probs(sfx), probs(sfx + [[5] * 9])
    assert max(abs(x - y) for r, g in zip(a, b) for x, y in zip(r, g)) < 1e-6
    assert be._pads_to_full_kernel(prefix, 6)
    assert not be._pads_to_full_kernel(prefix, 3)  # (3 queries x 8 heads per KV head: MLX's vector kernel, exact)
    assert not be._pads_to_full_kernel([(k.astype(be.mx.float32), v) for k, v in prefix], 6)


def _mlx_attention_is_unfused(mx, D, H, Hkv, S):
    """Whether MLX's fused attention reads S bf16 queries per row (H query heads over Hkv KV heads of size D) with its
    unfused ops: its output then equals theirs (scaled q, q @ k^T, precise softmax, @ v) bit for bit."""
    q = (4 * mx.random.normal((2, H, S, D), key=mx.random.key(1))).astype(mx.bfloat16)
    k, v = (mx.random.normal((2, Hkv, 96, D), key=mx.random.key(i)).astype(mx.bfloat16) for i in (2, 3))
    got = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5)
    qs = (q * D ** -0.5).reshape(2, Hkv, H // Hkv, S, D)
    p = mx.softmax(qs @ mx.swapaxes(k, -1, -2)[:, :, None], axis=-1, precise=True)
    return mx.array_equal(got, (p @ v[:, :, None]).reshape(2, H, S, D)).item()


def test_short_rows_are_padded_only_where_mlx_full_kernel_replaces_its_unfused_attention():
    """MLX's fused attention reads up to 8 queries per row with its vector kernel while the queries times the query
    heads per KV head stay within 32 (head sizes 64, 96, 128, 256), else with unfused ops that round the scores to bf16;
    9 queries take its full kernel for head sizes 64, 80, 96, 128 only. The mlx-lm and basal forwards pad short rows to
    9 queries exactly when that moves a layer off the unfused ops and none onto them. Gemma 4's head sizes are never
    padded: on basal-omni-1.0-max's layout (sliding layers 8 KV heads of 256, global layers 1 KV head of 512) the pad
    took the sliding layers from the vector kernel to the unfused ops at 3-8 queries, and fixed nothing."""
    mx = pytest.importorskip("mlx.core")
    from types import SimpleNamespace

    from basal.engine import MLXBackend

    be = MLXBackend.__new__(MLXBackend)
    be.mx = mx

    def pads(H, *layers):
        be.model = SimpleNamespace(args=SimpleNamespace(num_attention_heads=H))
        return [be._pads_to_full_kernel([(mx.zeros((1, kv, 4, d), dtype=mx.bfloat16),) * 2 for d, kv in layers], S)
                for S in range(1, 9)]

    for D, H, Hkv in ((128, 12, 2), (128, 16, 2), (128, 32, 8), (64, 16, 2), (80, 16, 8), (256, 16, 2), (256, 8, 1),
                      (512, 16, 1)):
        helps = [_mlx_attention_is_unfused(mx, D, H, Hkv, S) and not _mlx_attention_is_unfused(mx, D, H, Hkv, 9)
                 for S in range(1, 9)]
        assert pads(H, (D, Hkv)) == helps, (D, H, Hkv)
    assert not any(pads(16, (256, 8), (512, 1)))  # (basal-omni-1.0-max's layer layout)
    assert pads(12, (128, 2)) == [False] * 5 + [True] * 3  # (basal-2.0-mini: 6-8 tokens)
    assert pads(16, (128, 2)) == [False] * 4 + [True] * 4  # (the 4.5B models: 5-8 tokens)


def test_metal_past_kv_keeps_mlx_attention_for_rows_its_vector_kernel_reads(tmp_path):
    """The zero-copy kernel takes rows of up to 8 tokens in a large batch only where MLX would read them with its
    unfused bf16 ops. Rows MLX's vector kernel reads exactly (6 queries x 4 query heads per KV head, the 11B shape)
    keep MLX's attention, and the bits they had: a batch of 12 rows of 6 tokens runs no zero-copy past-KV kernel."""
    pytest.importorskip("mlx.core")
    import json
    import random

    from basal import mlx_attn_kernels as ma

    m = _tiny_llama(tmp_path, H=16, Hkv=4, D=64, bias=True)
    m.to(torch.bfloat16).save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 2048}))
    be = _stub(tmp_path, forward="metal")
    be.max_rows = 16
    rnd = random.Random(2)
    prefix = [rnd.randrange(3, 64) for _ in range(300)]
    calls, real = [], ma.past_kv_attn

    def spy(q, *a, **kw):
        calls.append(tuple(q.shape))
        return real(q, *a, **kw)

    ma.past_kv_attn = spy
    try:
        for rows, slen in ((12, 6), (12, 9), (8, 6)):
            calls.clear()
            be._group([prefix + [rnd.randrange(3, 64) for _ in range(slen)] for _ in range(rows)], [[10, 11, 12]] * rows)
            assert bool(calls) == (rows * slen <= 64), (rows, slen, calls)  # (8 x 6 = 48 queries: zero-copy, as before)
    finally:
        ma.past_kv_attn = real


def test_swiglu_kernels_launch_grids_mlx_accepts_at_any_row_count(monkeypatch):
    """MLX takes each grid size of a Metal kernel as a 32-bit int: swiglu and swiglu_sep launched one dimension of
    rows x I threads, which raised a TypeError from 2^31 elements on (150,000 rows of an MLP 14,336 wide). They
    launch (columns, rows) grids now; the launch is recorded here without allocating the arrays."""
    mx = pytest.importorskip("mlx.core")
    from basal import mlx_kernels as mk

    class Big:  # (an array of this shape would take 8 GiB)
        def __init__(self, shape):
            self.shape, self.dtype = shape, mx.bfloat16
            self.size = shape[0] * shape[1]

        def reshape(self, *shape):
            return self

    grids = []

    def kernel(**kw):
        grids.append(kw["grid"])
        return (Big(kw["output_shapes"][0]),)

    monkeypatch.setattr(mk, "_swiglu_kernel", lambda: kernel)
    monkeypatch.setattr(mk, "_swiglu_sep_kernel", lambda: kernel)
    rows, inter = 150_000, 14_336
    mk.swiglu(Big((rows, 2 * inter)))
    mk.swiglu_sep(Big((rows, inter)), Big((rows, inter)))
    assert len(grids) == 2 and all(max(g) < 2**31 for g in grids), grids


def test_add_rmsnorm_launches_a_grid_mlx_accepts_at_any_row_count(monkeypatch):
    """add_rmsnorm launched one dimension of rows x 256 threads (one threadgroup of 256 per row), a TypeError in MLX
    from 2^23 rows on. It launches a (256, rows) grid now, the same threadgroups; recorded without the arrays."""
    mx = pytest.importorskip("mlx.core")
    from basal import mlx_kernels as mk

    class Big:  # (an array of this shape would take 8 GiB)
        def __init__(self, shape):
            self.shape, self.dtype = shape, mx.bfloat16
            self.size = shape[0] * shape[1]

        def reshape(self, *shape):
            return self

    launches = []

    def kernel(**kw):
        launches.append((kw["grid"], kw["threadgroup"]))
        return Big(kw["output_shapes"][0]), Big(kw["output_shapes"][1])

    monkeypatch.setattr(mk, "_add_rmsnorm_kernel", lambda: kernel)
    rows, D = 2**23 + 3, 1024
    h = Big((rows, D))
    mk.add_rmsnorm(h, h, mx.ones((D,), dtype=mx.bfloat16), 1e-5)
    mk.add_rmsnorm(h, h, mx.ones((D,), dtype=mx.bfloat16), 1e-5, bias=mx.zeros((D,), dtype=mx.bfloat16))
    assert launches == [((256, rows, 1), (256, 1, 1))] * 2 and rows * 256 >= 2**31, launches


@pytest.mark.parametrize("forward", ["mlx-lm", "basal", "metal"])
def test_mlx_refuses_an_empty_prompt(tmp_path, forward):
    """An empty prompt has no last token to read: in a batch, every MLX forward answered from a padding position (or
    index -1) instead, and the Metal packed path failed on a shape. It is refused, as GraphBackend refuses it."""
    pytest.importorskip("mlx.core")
    _tiny_llama(tmp_path)
    be = _stub(tmp_path, forward=forward)
    for call in (lambda: be.run([[]], [[10, 11]]), lambda: be.run([[], [5, 6, 7]], [[10, 11], [10, 11]]),
                 lambda: be.run_shared([([[5, 6, 7], []], [[10, 11], [10, 11]])])):
        with pytest.raises(ValueError, match="an empty prompt"):
            call()
    assert len(be.run([[5, 6, 7]], [[10, 11]])[0]) == 2


def test_strict_calibration_refuses_an_unvalidated_file_on_the_metal_forward_as_on_llama_graph(tmp_path, monkeypatch):
    """--mlx-forward metal with only a file fitted on another engine (CALIBRATION.json, not CALIBRATION.mlx.metal.json)
    applies it unvalidated, as --llama-graph on does; with --strict-calibration --llama-graph on refused to start, the
    Metal forward started anyway. Both refuse now; without the flag the Metal forward still starts with the warning."""
    import json

    import basal.server as server_module
    from basal.server import Server, parser
    from tests.test_calibrate import SHIPPED, StubBackend

    class MetalStub(StubBackend):
        _metal = True

    md = tmp_path / "model"
    md.mkdir()
    (md / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: md)
    monkeypatch.setattr(server_module, "MLXBackend", MetalStub)
    args = ["--mode", "mlx", "--mlx-forward", "metal", "--model", str(md)]
    assert "fitted on another engine (not mlx.metal)" in Server(parser().parse_args(args)).cal_unvalidated
    with pytest.raises(SystemExit, match=r"fitted on another engine \(not mlx.metal\).*--strict-calibration"):
        Server(parser().parse_args(args + ["--strict-calibration"]))


def test_metal_forward_leaves_activation_quantised_checkpoints_to_basals_forward(tmp_path, capsys):
    """A checkpoint whose config asks mlx-lm to quantise the activations too ("quantize_activations" with mxfp8 or
    nvfp4 weights) loads as nn.QQLinear layers, which the Metal forward's own products do not compute: its first request
    failed in a matmul. It runs --mlx-forward basal instead, which calls the layers, with mlx-lm's answers."""
    import json

    pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from mlx_lm.utils import load_model, save_model

    src, dst = tmp_path / "src", tmp_path / "qq"
    _tiny_llama(src, bias=False)
    model, _ = load_model(src)
    nn.quantize(model, group_size=32, bits=8, mode="mxfp8",
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and p.startswith("model.layers."))
    dst.mkdir()
    save_model(dst, model)
    cfg = json.loads((src / "config.json").read_text())
    cfg.update(quantization={"group_size": 32, "bits": 8, "mode": "mxfp8"}, quantize_activations=True)
    (dst / "config.json").write_text(json.dumps(cfg))
    prompts, lids = [[5, 6, 7, 8], [9, 10, 11]], [[10, 11, 12], [10, 11, 12]]
    ref = _stub(dst, forward="mlx-lm").run(prompts, lids)
    be = _stub(dst, forward="metal")
    assert any(isinstance(m, nn.QQLinear) for _, m in be.model.named_modules())
    assert not be._metal and be.forward.startswith("basal")
    assert "not quantised activations); this model runs --mlx-forward basal instead" in capsys.readouterr().out
    assert be.run(prompts, lids) == ref


def _groups(rnd, *shapes):
    """(prefix tokens, suffix tokens, prompts) -> run_shared groups: each group's prompts share a random prefix."""
    out = []
    for prefix, sfx, n in shapes:
        pre = [rnd.randrange(3, 64) for _ in range(prefix)]
        out.append(([pre + [rnd.randrange(3, 64) for _ in range(sfx)] for _ in range(n)], [[10, 11]] * n))
    return out


def test_metal_forward_does_not_serve_query_heads_that_are_not_a_multiple_of_kv_heads(tmp_path):
    """The Metal attention kernels map query head h to KV head h / (H / Hkv). With 12 query heads over 5 KV heads, a
    pack of two groups above 1,024 tokens (flat_soam_attn, which no MLX attention call precedes) read past the last KV
    head and returned an answer, while every other forward and path refuses the model at its first request in MLX's
    attention. The Metal forward is not built for it now, so the pack is refused too."""
    import random

    pytest.importorskip("mlx.core")
    _tiny_llama(tmp_path, H=12, Hkv=5, D=64)
    be = _stub(tmp_path, forward="metal")
    be.max_rows = 16
    assert not be._metal
    with pytest.raises(ValueError, match="multiple of n_kv_heads"):
        be.run_shared(_groups(random.Random(0), (500, 50, 2), (500, 50, 2)))


def test_metal_serving_routes_packs_by_length_and_never_takes_the_hybrid_path(tmp_path, monkeypatch):
    """--mlx-forward metal in serving: a pack of up to 1,024 tokens runs MLX's attention with a block mask (no
    mask-free kernel); a pack of 1,025-2,048 tokens of two groups runs flat_soam_attn; one group of more than 1,024
    tokens runs the prefix-KV path (MLXBackend._group). suffix_soam_attn, the single-group hybrid, is never reached
    from serving: it is for direct callers."""
    import random

    pytest.importorskip("mlx.core")
    from basal import mlx_attn_kernels as ma

    _tiny_llama(tmp_path, H=12, Hkv=2, D=64)
    be = _stub(tmp_path, forward="metal")
    be.max_rows = 16
    calls = []
    for name in ("flat_soam_attn", "suffix_soam_attn", "past_kv_attn"):
        monkeypatch.setattr(ma, name, (lambda f, n: lambda *a, **k: (calls.append(n), f(*a, **k))[1])(
            getattr(ma, name), name))
    rnd = random.Random(0)
    for shapes, want in ((((300, 20, 3),), set()),                            # one row of 360 tokens
                         (((500, 50, 2), (500, 50, 2)), {"flat_soam_attn"}),  # one pack of 1,200 tokens
                         (((1100, 10, 3),), {"past_kv_attn"})):               # one group of 1,130 tokens
        calls.clear()
        out = be.run_shared(_groups(rnd, *shapes))
        assert [len(g) for g in out] == [n for _, _, n in shapes]
        assert set(calls) == want, (shapes, calls)


def test_metal_docstrings_say_which_packed_rows_use_a_block_mask():
    """The docstrings said every packed row runs with "zero dense mask" and listed the single-group hybrid among the
    served paths: they now say which rows use a block mask, and that the hybrid serves direct callers only (the
    routing is pinned by test_metal_serving_routes_packs_by_length_and_never_takes_the_hybrid_path)."""
    pytest.importorskip("mlx.core")
    from basal import mlx_metal

    packed = " ".join(MLXBackend._packed.__doc__.split())
    assert "block mask" in packed and "zero dense mask" not in packed
    module = " ".join(mlx_metal.__doc__.split())
    assert "block mask" in module and "for direct callers only" in module


def _state_cache_after_other_questions(tmp_path, forward):
    """A request of three questions about a state, then one of one question about it, on 8-bit weights with the state
    cache: -> (the cache's stats, the second request's answer, its answer alone on a cold cache)."""
    import random

    _tiny_llama(tmp_path, H=12, Hkv=2, D=64)
    rnd = random.Random(0)
    st = [rnd.randrange(3, 64) for _ in range(200)]
    qa, qb = [[5, 6, 10, 11], [5, 6, 11, 10], [7, 8, 9, 10]], [[9, 9, 10, 12, 13, 14, 15]]
    la, lb = [[10, 11]] * 3, [[10, 11]]
    cold = _stub(tmp_path, quant="q8", forward=forward, state_cache_gb=0.25).run_shared(
        [([st + x for x in qb], lb, len(st))])[0]
    be = _stub(tmp_path, quant="q8", forward=forward, state_cache_gb=0.25)
    be.run_shared([([st + x for x in qa], la, len(st))])
    got = be.run_shared([([st + x for x in qb], lb, len(st))])[0]
    return be.state_cache.stats(), got, cold


def test_metal_state_cache_reuses_a_state_at_any_row_count(tmp_path):
    """--mlx-forward metal, 8-bit weights, the state cache (an author decision, for speed): a state cached by a request
    of another row count (three questions, then one) is reused, one entry per state. Before, the row-count keying
    computed it afresh for the second request and kept both entries, so that no answer depended on which request
    cached the state first; on basal-2.0-mini-MLX-8bit that cost 15 misses in 18 cached requests."""
    pytest.importorskip("mlx.core")
    stats, got, cold = _state_cache_after_other_questions(tmp_path, "metal")
    assert (stats["entries"], stats["hits"], stats["misses"]) == (1, 1, 1)
    assert len(got) == 1 and abs(got[0][0] - cold[0][0]) < 1e-2


@pytest.mark.parametrize("forward", ["mlx-lm", "basal"])
def test_other_mlx_forwards_keep_the_state_cache_keyed_by_row_count_bits(tmp_path, forward):
    """The mlx-lm and basal forwards keep the row-count keying: a state cached by a request of another row count is
    computed afresh where the probed kernels give its rows other bits, and both entries are kept, so the answer is the
    one the request gets alone, bit for bit, whichever request cached the state first."""
    pytest.importorskip("mlx.core")
    stats, got, cold = _state_cache_after_other_questions(tmp_path, forward)
    assert (stats["entries"], stats["hits"]) == (2, 0)
    assert got == cold


def test_metal_row_kernels_compute_global_offsets_in_64_bits():
    """A static check of the kernel sources: each row kernel computes its global-memory offsets in 64 bits (ulong),
    so a tensor of 2^32 elements or more is not indexed modulo 2^32. A runtime test would need a tensor of at least
    8 GiB in bf16."""
    pytest.importorskip("mlx.core")
    from basal import mlx_kernels as mk

    for name in ("_ADD_RMSNORM_SRC", "_SWIGLU_SRC", "_SWIGLU_SEP_SRC", "_QKV_ROPE_SRC", "_KV_ROPE_SRC", "_Q_ROPE_SRC"):
        assert "ulong" in getattr(mk, name), name


def test_metal_attention_kernels_compute_tensor_offsets_in_64_bits():
    """A static check of the attention kernel sources: every subscript of a query, key, value, past or output tensor
    is computed in 64 bits, from a ulong cast or a ulong variable. In 32 bits, (token x heads + head) x D wrapped
    from 2^32 elements on (2^20 tokens of 32 heads of 128), and a past of 8 KV heads read row hkv x P x D modulo
    2^32. The token and block index arrays (grp, seg, ...) are subscripted by a token index, which fits 32 bits."""
    pytest.importorskip("mlx.core")
    import re

    from basal import mlx_attn_kernels as ma

    tensors = {"_FLAT_SOAM_ATTN_SRC": ("q", "k", "v", "out"),
               "_READOUT_SPLITK_SRC": ("q", "k", "v", "o_part", "lse_part"),
               "_READOUT_REDUCE_SRC": ("o_part", "lse_part", "out"),
               "_SUFFIX_SOAM_SRC": ("q_sfx", "k_all", "v_all", "out"),
               "_PAST_KV_ATTN_SRC": ("q_cur", "k_cur", "v_cur", "past_k", "past_v", "out"),
               "_PAST_KV_READOUT_SPLITK_SRC": ("q_ro", "k_cur", "v_cur", "past_k", "past_v", "o_part", "lse_part")}
    narrow = []
    for name, bufs in tensors.items():
        src = "\n".join(line.split("//")[0] for line in getattr(ma, name).splitlines())  # (code, not comments)
        wide = set(re.findall(r"\bulong\s+(\w+)\s*=", src))
        subs = re.findall(r"\b(?:%s)\[([^\]]+)\]" % "|".join(bufs), src)
        assert subs, name
        narrow += [f"{name}: [{s}]" for s in subs
                   if "ulong(" not in s and re.match(r"\(*\s*(\w+)", s).group(1) not in wide]
    assert not narrow, narrow


def test_metal_attention_kernels_refuse_inputs_they_would_read_out_of_bounds():
    """Each attention wrapper checks its kernel's preconditions before the launch: a head size of 64 or 128, query
    heads a multiple of the KV heads, keys and values of one shape fitting the queries, past keys and values
    [1, Hkv, P, D]. Before, a direct caller's other shapes ran the kernel and read out of bounds."""
    mx = pytest.importorskip("mlx.core")
    from basal import mlx_attn_kernels as ma

    def r(*shape):
        return mx.random.normal(shape, key=mx.random.key(len(shape))).astype(mx.bfloat16)

    def calls(H, Hkv, D, P=40, v_rows=None, past_heads=None):
        T, B, S = 24, 2, 3
        grp, seg = mx.zeros((T,), mx.int32), mx.zeros((T,), mx.int32)
        bb = ma.compute_block_bounds([0] * T, [0] * T)
        pk, pv = r(1, past_heads or Hkv, P, D), r(1, past_heads or Hkv, P, D)
        return {
            "flat_soam_attn": lambda: ma.flat_soam_attn(r(T, H, D), r(T, Hkv, D), r(v_rows or T, Hkv, D), grp, seg, bb,
                                                        D ** -0.5),
            "readout_attn": lambda: ma.readout_attn(r(2, H, D), r(T, Hkv, D), r(v_rows or T, Hkv, D),
                                                    mx.array([5, 23], mx.int32), grp, seg, D ** -0.5),
            "suffix_soam_attn": lambda: ma.suffix_soam_attn(r(4, H, D), r(T, Hkv, D), r(v_rows or T, Hkv, D),
                                                            mx.array([20, 20, 22, 22], mx.int32), 20, D ** -0.5),
            "past_kv_attn": lambda: ma.past_kv_attn(r(B, S, H, D), r(B, S, Hkv, D), r(B, S, Hkv, D), pk, pv,
                                                    D ** -0.5),
            "past_kv_readout_attn": lambda: ma.past_kv_readout_attn(r(B, H, D), r(B, S, Hkv, D), r(B, S, Hkv, D), pk,
                                                                    pv, mx.array([2, 1], mx.int32), D ** -0.5),
        }

    for name, call in calls(12, 2, 64).items():
        mx.eval(call())  # the shapes the forward passes run
    bad = [calls(12, 2, 96), calls(12, 5, 64), calls(12, 2, 64, v_rows=23)]
    for case in bad:
        for name, call in case.items():
            if name.startswith("past") and case is bad[2]:
                continue  # (the past-KV wrappers take v_cur of q's rows; their past shape is checked below)
            with pytest.raises(ValueError, match=name):
                call()
    for name, call in calls(12, 2, 64, past_heads=3).items():
        if name.startswith("past"):
            with pytest.raises(ValueError, match=name):
                call()


def test_metal_rope_kernels_refuse_an_inv_freq_shorter_than_half_the_head():
    """The RoPE kernels read inv_freq[d] for every d < D / 2: given the 16-value table of a RoPE over 32 of 64
    dimensions, they read past its end. MLXMetalForward.build refuses such a model (rope.dims == D in every layer),
    and the kernels now refuse such a table too; the whole table still runs."""
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from basal import mlx_kernels as mk

    T, H, Hkv, D = 9, 4, 2, 64
    qkv = mx.random.normal((T, (H + 2 * Hkv) * D), key=mx.random.key(3))
    pos = mx.arange(T, dtype=mx.int32)
    full, _ = mk.rope_inv_freq(nn.RoPE(D, base=10000.0))
    short, trad = mk.rope_inv_freq(nn.RoPE(32, base=10000.0))
    assert (full.size, short.size) == (32, 16)
    calls = {"qkv_rope": lambda inv: mk.qkv_rope(qkv, pos, inv, H, Hkv, D, trad),
             "kv_rope": lambda inv: mk.kv_rope(qkv[:, H * D:], pos, inv, Hkv, D, trad),
             "q_rope": lambda inv: mk.q_rope(qkv[:, : H * D], pos, inv, H, D, trad)}
    for name, call in calls.items():
        mx.eval(call(full))
        with pytest.raises(ValueError, match=name):
            call(short)


def test_metal_attention_kernels_give_a_key_scored_minus_infinity_zero_weight():
    """A key whose score q.k overflows float32 to -inf (here q 1e20 and k -1e20 in one dimension) gets zero weight in
    MLX's attention. The online softmax of past_kv_attn, past_kv_readout_attn, readout_attn and suffix_soam_attn
    started each simdgroup at m = -inf, so such a key first in its loop gave exp(-inf - -inf) = NaN and the output was
    NaN. Each kernel now skips the key (flat_soam_attn already did); finite scores are read as before."""
    mx = pytest.importorskip("mlx.core")
    import numpy as np

    from basal import mlx_attn_kernels as ma

    rng = np.random.default_rng(0)
    H, Hkv, D = 4, 2, 64
    r, scale = H // Hkv, D ** -0.5

    def ref(qv, K, V, keep):  # attention of one query over the keys kept (the overflowing key has zero weight)
        K, V = K[keep].astype(np.float64), V[keep].astype(np.float64)
        s = K @ qv.astype(np.float64) * scale
        p = np.exp(s - s.max())
        return (p / p.sum()) @ V

    def close(got, want, what):
        got = np.array(got)
        assert not np.isnan(got).any(), f"{what}: NaN"
        assert np.abs(got - want).max() < 1e-4, what

    # past_kv_attn / past_kv_readout_attn: 2 rows of 3 tokens over 8 past keys; past key `bad` overflows
    B, S, P = 2, 3, 8
    for bad in (0, 3):
        q = rng.normal(size=(B, S, H, D)).astype(np.float32)
        kc, vc = (rng.normal(size=(B, S, Hkv, D)).astype(np.float32) for _ in range(2))
        pk, pv = (rng.normal(size=(1, Hkv, P, D)).astype(np.float32) for _ in range(2))
        q[..., 0], kc[..., 0], pk[..., 0] = 1e20, 0.0, 0.0  # (q's 1e20 meets a zero in every other key)
        pk[0, :, bad, 0] = -1e20
        out = ma.past_kv_attn(*(mx.array(x) for x in (q, kc, vc, pk, pv)), scale)
        ro = ma.past_kv_readout_attn(mx.array(q[:, -1]), mx.array(kc), mx.array(vc), mx.array(pk), mx.array(pv),
                                     mx.array([S - 1] * B, dtype=mx.int32), scale)
        want = np.zeros((B, S, H, D))
        for b in range(B):
            for s in range(S):
                for h in range(H):
                    K = np.concatenate([pk[0, h // r], kc[b, : s + 1, h // r]])
                    V = np.concatenate([pv[0, h // r], vc[b, : s + 1, h // r]])
                    want[b, s, h] = ref(q[b, s, h], K, V, [j for j in range(len(K)) if j != bad])
        close(out, want, f"past_kv_attn, key {bad}")
        close(ro, want[:, -1], f"past_kv_readout_attn, key {bad}")

    # readout_attn / suffix_soam_attn / flat_soam_attn: a 40-token prefix and 3 branches of 12; token 0 overflows
    P, nq, slen = 40, 3, 12
    T = P + nq * slen
    seg_l = [0] * P + [s for s in range(1, nq + 1) for _ in range(slen)]
    bstart_l = [P + (s - 1) * slen for s in range(1, nq + 1) for _ in range(slen)]
    q = rng.normal(size=(T, H, D)).astype(np.float32)
    k, v = (rng.normal(size=(T, Hkv, D)).astype(np.float32) for _ in range(2))
    q[..., 0], k[..., 0] = 1e20, 0.0
    k[0, :, 0] = -1e20
    want = np.zeros((T, H, D))
    for i in range(1, T):  # (token 0 sees only itself: no key with a weight)
        keep = [j for j in range(1, i + 1) if seg_l[j] in (0, seg_l[i])]
        for h in range(H):
            want[i, h] = ref(q[i, h], k[:, h // r], v[:, h // r], keep)
    grp, seg = mx.zeros((T,), dtype=mx.int32), mx.array(seg_l, dtype=mx.int32)
    ro_idx = [P + s * slen - 1 for s in range(1, nq + 1)]
    qa, ka, va = mx.array(q), mx.array(k), mx.array(v)
    close(ma.readout_attn(qa[mx.array(ro_idx)], ka, va, mx.array(ro_idx, dtype=mx.int32), grp, seg, scale),
          want[ro_idx], "readout_attn")
    close(ma.suffix_soam_attn(qa[P:], ka, va, mx.array(bstart_l, dtype=mx.int32), P, scale), want[P:],
          "suffix_soam_attn")
    bb = ma.compute_block_bounds([0] * T, seg_l)
    close(ma.flat_soam_attn(qa, ka, va, grp, seg, bb, scale)[1:], want[1:], "flat_soam_attn")


def test_two_way_packing_follows_the_metal_forward_limit(tmp_path):
    """_two_way_singles runs each two-way prompt in its own forward (no cross-request packing, so answers never shift
    with concurrent traffic) and respects the Metal forward's STEEL_FLAT_TOKENS threshold between single-prompt
    hidden_flat (<= limit // 2) and hidden_two_way_single (> limit // 2)."""
    pytest.importorskip("mlx.core")
    import json

    _tiny_llama(tmp_path, H=4, Hkv=2, D=64)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}))
    be = _stub(tmp_path, forward="metal")
    sizes, singles = [], []
    flat, single = be.fwd.hidden_flat, be.fwd.hidden_two_way_single
    be.fwd.hidden_flat = lambda ids, *a, **kw: sizes.append(int(ids.shape[0])) or flat(ids, *a, **kw)
    be.fwd.hidden_two_way_single = lambda ids: singles.append(int(ids.shape[0])) or single(ids)
    toks = [[(i * 7 + k) % 60 + 3 for i in range(n)] for k, n in enumerate([100] * 6 + [200])]
    lids = [[10, 11]] * len(toks)
    want = be._two_way_singles(toks, lids)
    assert (sizes, singles) == ([100, 100, 100, 100, 100, 100, 200], [])  # one prompt per forward, <= 512 each
    sizes.clear()
    be.fwd.STEEL_FLAT_TOKENS = 256
    got = be._two_way_singles(toks, lids)
    assert (sizes, singles) == ([100, 100, 100, 100, 100, 100], [200])
    assert max(abs(x - y) for a, b in zip(got, want) for x, y in zip(a, b)) < 1e-4
    # Identical copies batched together produce bit-identical probabilities to running one prompt alone.
    alone = be._two_way_singles([toks[0]], [lids[0]])[0]
    batched = be._two_way_singles([toks[0]] * 5 + [toks[6]], [lids[0]] * 6)
    for g in batched[:5]:
        assert g == alone

    # Over-cap causal fallback on a two-way Metal model also runs 1 prompt per forward (bit-identical under load).
    be.two_way = {"max_prompt": 4096, "max_record": 150}
    be.encode = lambda xs: xs
    req_a = ([toks[0], toks[1]], [[10, 11], [10, 11]])
    req_b = ([toks[6], toks[2]], [[12, 13, 14], [12, 13, 14]])
    alone_fb = be._run_shared([req_a])[0]
    batched_fb = be._run_shared([req_a, req_b])[0]
    assert batched_fb == alone_fb
