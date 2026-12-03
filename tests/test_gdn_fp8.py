"""FP8 for Qwen3.5 in the CUDA graph engine (--mode fp8, basal/gdn_graph.py): the projections of the layers quantised
at load time, row-scaled (the default) or to basal-omni's block FP8 (basal/fp8block.py), in_proj's b and a kept bf16 as
in Qwen's own FP8 checkpoints, the edge layers (--fp8-bf16-layers), the norms, the convolution, the recurrent state, the
embeddings and the readout as loaded; served at the gated shapes (GDN_FP8_SHAPES), others with --fp8-experimental on
only, with the model's own calibration. On the CPU the GEMM is the same maths dequantised; the bf16 forward is the one
it was."""
import sys

import pytest
import torch
import torch.nn.functional as F
from test_recurrent import GROUPS, ROOT, gdn_backend, max_dp, write_config
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

import basal.gdn_graph as gdn_module
import basal.server as server_module
from basal import fp8block
from basal.engine import GraphBackend
from basal.gdn_graph import (GDN_FP8_MEASURED, GDN_FP8_SHAPES, Qwen35Graph, _gdn_in, _gdn_in8, _lin8,
                              fp8_experimental_warning, fp8_shape_refused)
from basal.server import Server, parser, served_mode

GDN, ATT = "linear_attention", "full_attention"
LAYERS = (GDN, ATT, GDN, GDN, ATT, GDN)


def tiny(d=None, layers=LAYERS, v_heads=2, dtype=torch.float32):
    """A tiny Qwen3.5 whose projections fit 128 x 128 blocks (in_proj: 384 qkv + 128 z in FP8, 2 b + 2 a bf16), saved
    to d when given."""
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=len(layers), layer_types=list(layers),
        num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=v_heads,
        linear_key_head_dim=64, linear_value_head_dim=64 * 2 // v_heads, max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                         "mrope_section": [6, 5, 5], "mrope_interleaved": True})).eval().to(dtype)
    if d is not None:
        m.save_pretrained(d)
    return m


def ids(T=13, b=2):
    return torch.randint(3, 64, (b, T), generator=torch.Generator().manual_seed(1))


# the shapes

@pytest.mark.parametrize("name, hidden, k_heads, v_heads", [("0.8B", 1024, 16, 16), ("2B", 2048, 16, 16),
                                                            ("4B", 2560, 16, 32), ("9B", 4096, 16, 32)])
def test_in_proj_splits_into_fp8_qkv_z_and_bf16_b_a(name, hidden, k_heads, v_heads):
    """Qwen3.5's merged in_proj (qkv, z, b, a) is never a multiple of 128 rows: b and a have one row per value head.
    qkv and z are whole blocks (8192 rows at 2B, 12288 at 4B and 9B), and b and a stay bf16, as in Qwen's FP8
    checkpoints; a projection that is not in whole blocks is refused at load rather than given unwritten outputs."""
    kd, vd = k_heads * 128, v_heads * 128
    sizes = (2 * kd + vd, vd, v_heads, v_heads)
    assert sum(sizes) % 128 and sum(sizes[:2]) % 128 == 0 and hidden % 128 == 0
    assert sum(sizes[:2]) == {"0.8B": 8192, "2B": 8192, "4B": 12288, "9B": 12288}[name]
    m = tiny(layers=(GDN, ATT, GDN))
    a = m.model.layers[0].linear_attn
    a.in_proj_z = torch.nn.Linear(128, 64, bias=False)  # (z no longer whole blocks)
    with pytest.raises(ValueError, match=r"a \(448, 128\) projection is not in whole 128 x 128 blocks"):
        Qwen35Graph(m, fp8=True, keep=0)


def test_fp8_layers_hold_block_fp8_weights_and_keep_the_rest():
    """Every projection of a layer between the edge layers becomes block FP8 (q / k / v and o, in_proj's qkv and z,
    out_proj, gate / up and down); in_proj's b and a, the norms, the convolution, A_log / dt_bias, the embeddings and the
    head stay as loaded, and the first and last `keep` layers stay bf16."""
    m = tiny()
    a = m.model.layers[2].linear_attn
    ba0 = torch.cat([a.in_proj_b.weight, a.in_proj_a.weight]).clone()
    g = Qwen35Graph(m, fp8=True, keep=1)
    assert g.fp8 == 4 * 4 and [bool(x.get("fp8")) for x in g.args] == [False, True, True, True, True, False]
    x = g.args[2]  # a Gated DeltaNet layer
    q, s, ba = x["w_in"]
    assert q.dtype == torch.float8_e4m3fn and q.shape == (512, 128) and s.shape == (4, 1)
    assert ba.dtype == torch.float32 and torch.equal(ba, ba0)  # b and a as loaded, one weight
    assert type(a.in_proj_qkv) is fp8block.BlockFP8Linear and type(a.in_proj_b) is torch.nn.Linear
    assert a.in_proj_b.weight.data_ptr() == ba.data_ptr()  # (the module's weight a view of it, no second copy)
    assert a.conv1d.weight.dtype == a.A_log.dtype == torch.float32 and type(a.norm.weight) is torch.nn.Parameter
    assert all(type(t) is tuple for t in (x["out"], x["mlp"][1], x["mlp"][2]))
    assert g.args[4]["w_qkv"][0].shape == (384, 128) and type(g.args[4]["o"]) is tuple
    edge = m.model.layers[0]
    assert type(edge.mlp.down_proj) is torch.nn.Linear and "out" not in g.args[0] and g.args[0]["w_in"].dtype == \
        torch.float32
    assert m.model.embed_tokens.weight.dtype == torch.float32 and type(m.lm_head) is torch.nn.Linear
    assert g.f8 is not None and g.f8["conv"] is g.f["conv"] and g.f8["rms"] is g.f["rms"]


# the GEMM

def test_in_proj_gives_the_dequantised_qkv_z_and_the_bf16_b_a():
    """_gdn_in8: qkv and z are the product of the quantised activations and the dequantised FP8 weight, b and a (so beta
    and g) the bf16 product as in _gdn_in, and the outputs split as _gdn_in's."""
    torch.manual_seed(0)
    sizes = (384, 128, 2, 2)
    w, x = torch.randn(516, 128) / 8, torch.randn(1, 5, 128)
    q, s = fp8block.quantize(w[:512])
    nw, A_log, dt_bias = torch.zeros(128), torch.randn(2), torch.randn(2)
    qkv, z, beta, g = _gdn_in8(x, nw, (q, s, w[512:]), A_log, dt_bias, None, 1e-6, sizes)
    xn = gdn_module._rms(x, nw, 1e-6)
    qa, sa = fp8block.act_quant(xn.reshape(5, 128))
    want = fp8block._reference(qa, sa, q, s, torch.float32).view(1, 5, 512)
    assert torch.equal(torch.cat([qkv, z], -1), want)
    _, _, beta0, g0 = _gdn_in(x, nw, w, A_log, dt_bias, None, 1e-6, sizes)
    assert torch.allclose(beta, beta0, atol=1e-6) and torch.allclose(g, g0, atol=1e-6)  # (bf16 / fp32 as before)
    assert qkv.shape == (1, 5, 384) and z.shape == (1, 5, 128) and beta.shape == g.shape == (1, 5, 2)


def test_exact_fp8_values_give_the_exact_product():
    """Weights and activations that e4m3 holds exactly (each block's largest value 448 x a power of two) go through the
    block GEMM unchanged: _lin8 is then exactly x @ w.T."""
    torch.manual_seed(0)
    w = torch.randn(256, 256).clamp(-400, 400).to(torch.float8_e4m3fn).float()
    w[::128, ::128] = 448.0  # every 128 x 128 block holds 448
    w = w * 2.0 ** -6
    x = torch.randn(4, 256).clamp(-400, 400).to(torch.float8_e4m3fn).float()
    x[:, ::128] = 448.0
    x = x * 2.0 ** -3
    assert torch.equal(_lin8(x, fp8block.quantize(w)), x @ w.t())


# the whole forward

def test_exact_row_fp8_values_give_the_exact_product():
    """Row scaling: weights whose rows and activations whose tokens e4m3 holds exactly (each row's largest value 448 x a
    power of two) go through _linr unchanged, so it is exactly x @ w.T; row_quantize gives each row the scale of its
    own amax, so the parts of a merged weight keep their own scales."""
    torch.manual_seed(0)
    w = torch.randn(256, 256).clamp(-400, 400).to(torch.float8_e4m3fn).float()
    w[:, 0] = 448.0
    w = w * 2.0 ** -6
    w[128:] *= 2.0 ** 5  # (the second part of a merged weight, at another scale)
    x = torch.randn(4, 256).clamp(-400, 400).to(torch.float8_e4m3fn).float()
    x[:, 0] = 448.0
    x = x * 2.0 ** -3
    q, s = gdn_module.row_quantize(w)
    assert s.shape == (1, 256) and torch.equal(s[0, :128], torch.full((128,), 2.0 ** -6))
    assert torch.equal(s[0, 128:], torch.full((128,), 2.0 ** -1))
    assert torch.equal(gdn_module._linr(x, (q, s)), x @ w.t())


@pytest.mark.parametrize("scaling", ["block", "row"])
def test_the_fp8_forward_stays_close_to_bf16_and_answers_like_it(scaling):
    """The FP8 graph forward against the unquantised one (float64: no rounding but FP8's): close layer after layer
    (each FP8 product is off by a few percent on random weights), through every pass of the engine too."""
    ref = tiny(dtype=torch.float64)
    with torch.no_grad():
        want = Qwen35Graph(ref).forward(ids())
    got = Qwen35Graph(tiny(dtype=torch.float64), fp8=True, keep=0, scaling=scaling).forward(ids())
    # (measured, block: cosine 0.9965, relative error 0.083 over 6 layers of random weights; a wrong scale or a
    # dropped part would leave neither)
    assert F.cosine_similarity(got.flatten(), want.flatten(), 0) > 0.99 and (got - want).norm() < 0.15 * want.norm()
    assert not torch.equal(got, want)  # (FP8 did run)


def test_row_fp8_layers_keep_their_merges_and_b_a_in_bf16():
    """Row scaling: the same projections as block FP8, merged as in bf16 (every row its own scale), the modules' parts
    RowFP8Linear views of the merged weight, b and a bf16."""
    m = tiny()
    g = Qwen35Graph(m, fp8=True, keep=1, scaling="row")
    assert g.fp8 == 4 * 4 and g.scaling == "row"
    q, s, ba = g.args[2]["w_in"]
    assert q.dtype == torch.float8_e4m3fn and q.shape == (512, 128) and s.shape == (1, 512) and ba.shape == (4, 128)
    a = m.model.layers[2].linear_attn
    assert type(a.in_proj_qkv) is gdn_module.RowFP8Linear and a.in_proj_qkv.weight.data_ptr() == q.data_ptr()
    assert type(a.in_proj_b) is torch.nn.Linear and type(m.model.layers[4].self_attn.k_proj) is gdn_module.RowFP8Linear


@pytest.mark.parametrize("scaling", ["block", "row"])
def test_the_build_and_its_answers_are_deterministic(scaling):
    """Two FP8 builds of the same weights: the same FP8 values and scales, and bit-identical hidden states."""
    a, b = (Qwen35Graph(tiny(), fp8=True, keep=0, scaling=scaling) for _ in range(2))
    for x, y in zip(a.args, b.args):
        for k in ("w_in", "w_qkv", "out", "o"):
            if k in x:
                assert torch.equal(x[k][0].view(torch.uint8), y[k][0].view(torch.uint8)) and torch.equal(x[k][1], y[k][1])
    assert torch.equal(a.forward(ids()), b.forward(ids()))


def test_the_bf16_forward_is_built_as_before():
    """Without fp8 nothing of it is built: no FP8 layer, every layer's weights the model's own tensors (the merged ones
    and the modules' weights), f8 None, and every compiled function called with tensors only, in the order of the bf16
    forward; its hidden states equal those of the bf16 layers of an FP8 build with every layer kept bf16."""
    m = tiny()
    g = Qwen35Graph(m)
    assert g.fp8 == 0 and g.f8 is None and g.f8_eager is None
    assert not any(k in x for x in g.args for k in ("fp8", "out", "o"))
    assert all(type(lay.mlp.down_proj) is torch.nn.Linear for lay in m.model.layers)
    calls = []

    def logged(name, fn):
        def call(*a):
            assert all(t is None or isinstance(t, torch.Tensor) for t in a), (name, [type(t) for t in a])
            calls.append(name)
            return fn(*a)
        return call
    g.f = {k: logged(k, f) for k, f in g.f.items()}
    h = g.forward(ids())
    per = {GDN: ["gdn_in", "conv", "gdn_out", "mlp"], ATT: ["att_in", "att_out", "mlp"]}
    assert calls == [c for k in LAYERS for c in per[k]] + ["rms"]
    kept = Qwen35Graph(tiny(), fp8=True, keep=len(LAYERS))  # (every layer an edge layer: bf16)
    assert kept.fp8 == 0 and torch.equal(kept.forward(ids()), h)


# the engine

@pytest.fixture
def fp8_allowed(monkeypatch):
    """The gate bypass of development runs, and no FP8 GPU check (the CPU)."""
    monkeypatch.setenv("BASAL_EXPERIMENTAL_GDN_FP8", "1")
    monkeypatch.setattr(gdn_module, "fp8_refused", lambda: None)


@pytest.mark.parametrize("scaling", ["auto", "block"])
def test_the_engine_answers_in_fp8_close_to_bf16_with_the_state_cache_and_the_long_lane(monkeypatch, tmp_path,
                                                                                       fp8_allowed, scaling):
    """GraphBackend of a Qwen3.5 model with --mode fp8 (auto: row; block): its two passes, the state cache (a
    cached root answers as the computed one) and the long lane (uncompiled FP8 layers) give the answers of the main
    lane, close to bf16's."""
    tiny(tmp_path / "tiny")
    bf16 = gdn_backend(monkeypatch, tmp_path / "tiny").run_shared(GROUPS)
    be = gdn_backend(monkeypatch, tmp_path / "tiny", quant="fp8", fp8_bf16_layers=0, state_cache_gb=0.01,
                     fp8_scaling=scaling)
    assert be.net.fp8 == 4 * len(LAYERS) and be.fp8_scaling == be.net.scaling == {"auto": "row"}.get(scaling, scaling)
    cut = [len(ROOT), len(ROOT), None, 30]
    groups = [(p, i, c) if c else (p, i) for (p, i), c in zip(GROUPS, cut)]
    first = be.run_shared(groups)
    assert 0 < max_dp(first, bf16) < 0.1
    again = be.run_shared(groups[:2])
    assert be.counts.get("pass1 cached eager") == 1 and max_dp(again, first[:2]) < 1e-6
    calls = []
    long = be.run_long([g + (len(ROOT),) if len(g[0][0]) > len(ROOT) else g for g in GROUPS], None,
                       between=calls.append)
    # (row: each token's activations take their own e4m3 scale, so a last-bit difference of the CPU's fp32 GEMMs
    # between the lanes' batch shapes can move a value by an e4m3 step; on Linux it moved them by up to 0.0027.
    # block: within 1e-5 on Linux and on an M4 Pro, but macOS's BLAS may sum each batch shape in its own order, and on
    # GitHub's macOS runner the lanes differed by 1.7e-4)
    block = 1e-3 if sys.platform == "darwin" else 1e-5
    assert max_dp(long, first) < (block if be.fp8_scaling == "block" else 1e-2) and calls[:3] == [0, 1, 2]


def test_fp8_is_refused_at_shapes_that_did_not_pass_the_gate(monkeypatch, tmp_path):
    """--mode fp8 on Qwen3.5: refused in one line naming the gate and --fp8-experimental, before any weight is read, at
    every shape not in GDN_FP8_SHAPES of its scaling (none yet; auto is row); a gated shape, --fp8-experimental on, or
    BASAL_EXPERIMENTAL_GDN_FP8=1 (the gate's runs) passes."""
    monkeypatch.delenv("BASAL_EXPERIMENTAL_GDN_FP8", raising=False)
    d = write_config(tmp_path / "q", {"model_type": "qwen3_5_text", "layer_types": [GDN, ATT], "hidden_size": 2048,
                                      "num_hidden_layers": 24})
    why = fp8_shape_refused(d)
    assert why == ("--mode fp8 on Qwen3.5 (row FP8 at load time) passed its accuracy gate on no Qwen3.5 model yet; "
                   "this model (hidden size 2048, 24 layers) is refused. Serve it with --mode fast (bf16), or its FP8 "
                   "checkpoint with --mode vllm; --fp8-experimental on serves it anyway, with its measured trade-off "
                   "(docs/QUANTIZATION.md)") and GDN_FP8_SHAPES == {"block": {}, "row": {}}
    assert "(block FP8 at load time) passed its accuracy gate on no Qwen3.5 model yet" in fp8_shape_refused(d, "block")
    for scaling in ("auto", "block"):
        with pytest.raises(ValueError, match="passed its accuracy gate on no Qwen3.5 model yet"):  # (before the load)
            GraphBackend(str(d), quant="fp8", fp8_scaling=scaling)
    assert fp8_shape_refused(d, experimental=True) is None and fp8_shape_refused(d, "block", True) is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # (on a GPU host the load itself would start)
    with pytest.raises(ValueError, match="needs a CUDA GPU"):  # (the engine past the shape gate: --fp8-experimental on)
        GraphBackend(str(d), quant="fp8", fp8_experimental=True)
    monkeypatch.setitem(GDN_FP8_SHAPES["row"], (2048, 24), "basal-omni nano (2B)")
    assert fp8_shape_refused(d) is None and fp8_shape_refused(d, "row") is None
    assert "(block FP8 at load time)" in fp8_shape_refused(d, "block")  # (each scaling its own gate)
    monkeypatch.setattr(gdn_module, "GDN_FP8_SHAPES", {"row": {(4096, 32): "basal-omni max (9B)"}, "block": {}})
    assert "passed its accuracy gate on basal-omni max (9B); this model (hidden size 2048" in fp8_shape_refused(d)
    monkeypatch.setenv("BASAL_EXPERIMENTAL_GDN_FP8", "1")
    assert fp8_shape_refused(d) is None and fp8_shape_refused(d, "block") is None


def test_the_experimental_warning_gives_the_trade_off_measured_at_the_shape(monkeypatch, tmp_path):
    """--fp8-experimental on: the start-up warning names the shape and gives what was measured there against bf16
    (speed, accepted answers, dev-slice accuracy), or that nothing was, and points to QUANTIZATION.md; none at a shape
    that passed."""
    def shape(name, hidden, layers):
        return write_config(tmp_path / name, {"model_type": "qwen3_5_text", "layer_types": [GDN, ATT],
                                              "hidden_size": hidden, "num_hidden_layers": layers})
    four, nine, other = shape("4b", 2560, 32), shape("9b", 4096, 32), shape("2b", 2048, 24)
    model, speed, share, slices, (kind, target, change) = GDN_FP8_MEASURED[("row", 2560, 32, 2)]
    assert fp8_experimental_warning(four) == (
        "--fp8-experimental on: Qwen3.5 in row FP8 at load time has not passed its accuracy gate at this shape (hidden "
        f"size 2560, 32 layers, --fp8-bf16-layers 2); measured on {model} against bf16: speed {speed} bf16's (H100, 1-8 "
        f"clients); answers accepted at the 1 % / 5 % targets {share[0]:+.2f} / {share[1]:+.2f} points ({kind} "
        f"questions at {target} %: {change:+.2f}); dev-slice accuracy {slices[0]:+.2f} to {slices[1]:+.2f} points. Its "
        "answers carry this trade-off: see docs/QUANTIZATION.md (Qwen3.5 in FP8)")
    assert "(yes / no questions at 1 %: -2.21)" in fp8_experimental_warning(four)
    assert "--fp8-bf16-layers 0); measured on Qwen3.5-4B" in fp8_experimental_warning(four, "row", 0)
    assert "in block FP8" in fp8_experimental_warning(four, "block")
    assert "speed not measured" in fp8_experimental_warning(four, "block", 0)
    assert ("measured on Qwen3.5-9B against bf16: speed 1.12-1.16x bf16's (H100, 1-8 clients); accuracy not gated. "
            in fp8_experimental_warning(nine))
    for w in (fp8_experimental_warning(other), fp8_experimental_warning(four, "row", 1)):
        assert w.endswith("its trade-off against bf16 was not measured. See docs/QUANTIZATION.md (Qwen3.5 in FP8)")
    assert "(hidden size 2048, 24 layers, --fp8-bf16-layers 2)" in fp8_experimental_warning(other)
    monkeypatch.setitem(GDN_FP8_SHAPES["row"], (2560, 32), "basal-omni (4B)")
    assert fp8_experimental_warning(four) is None and fp8_experimental_warning(four, "block") is not None


@pytest.mark.parametrize("args, bypass, said", [
    ([], False, "(row FP8 at load time) passed its accuracy gate on no Qwen3.5 model yet"),
    (["--fp8-scaling", "block"], False, "(block FP8 at load time) passed its accuracy gate on no Qwen3.5 model yet"),
    (["--quant-load", "cpu"], True, "--quant-load cpu: basal-omni (Gemma 4) only"),
    (["--quant-load", "cpu", "--fp8-experimental", "on"], False, "--quant-load cpu: basal-omni (Gemma 4) only"),
    (["--fp8-experimental", "on"], False, "needs its own calibration: CALIBRATION.fp8.json"),
])
def test_the_server_refuses_fp8_on_qwen35_before_the_download(monkeypatch, tmp_path, args, bypass, said):
    monkeypatch.delenv("BASAL_EXPERIMENTAL_GDN_FP8", raising=False)
    monkeypatch.setattr(gdn_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gdn_module, "fla_rule", lambda: object())
    d = write_config(tmp_path / "q", {"model_type": "qwen3_5_text", "layer_types": [GDN, ATT], "hidden_size": 2048,
                                      "num_hidden_layers": 24})
    if bypass:
        monkeypatch.setenv("BASAL_EXPERIMENTAL_GDN_FP8", "1")

    def resolve(name, revision=None, metadata_only=False):
        assert metadata_only, "the weights must not be downloaded for a refused model"
        return d
    monkeypatch.setattr(server_module, "resolve", resolve)
    with pytest.raises(SystemExit, match="Remek/basal-omni-nano: ") as e:
        Server(parser().parse_args(["--model", "Remek/basal-omni-nano", "--mode", "fp8"] + args))
    assert said in str(e.value)


def test_fp8_experimental_serves_an_ungated_shape_with_its_warning_and_mode(monkeypatch, tmp_path, capsys):
    """--fp8-experimental on: an ungated shape goes on to the download with its own CALIBRATION.fp8.json, after one
    warning line with its trade-off; the engine is told (fp8_experimental) and /v1/capabilities, /v1/models and /metrics
    name the mode "fp8 (experimental)". At a gated shape the flag changes nothing; without --mode fp8 it is refused."""
    monkeypatch.delenv("BASAL_EXPERIMENTAL_GDN_FP8", raising=False)
    monkeypatch.setattr(gdn_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gdn_module, "fla_rule", lambda: object())
    monkeypatch.setattr(server_module, "fp8_refused", lambda: None)
    d = write_config(tmp_path / "q", {"model_type": "qwen3_5_text", "layer_types": [GDN, ATT], "hidden_size": 2560,
                                      "num_hidden_layers": 32})
    (d / "CALIBRATION.fp8.json").write_text("{}", encoding="utf-8")

    class Downloaded(Exception):
        pass

    def resolve(name, revision=None, metadata_only=False):
        if not metadata_only:
            raise Downloaded
        return d

    def start(args):
        srv = Server.__new__(Server)
        with pytest.raises(Downloaded):
            srv.__init__(parser().parse_args(["--model", "Remek/basal-omni-mini", "--mode", "fp8"] + args))
        return srv, capsys.readouterr().out
    monkeypatch.setattr(server_module, "resolve", resolve)
    srv, out = start(["--fp8-experimental", "on"])
    assert out.count("basal: warning: --fp8-experimental on: Qwen3.5 in row FP8 at load time has not passed") == 1
    assert "measured on Qwen3.5-4B against bf16" in out and "see docs/QUANTIZATION.md" in out
    assert srv.fp8_experimental and srv.mode_label == "fp8 (experimental)"
    assert served_mode(srv, parser().parse_args(["--model", "m", "--mode", "fp8"])) == "fp8 (experimental)"
    srv, out = start(["--fp8-experimental", "on", "--fp8-scaling", "block"])
    assert "Qwen3.5 in block FP8 at load time" in out and srv.mode_label == "fp8 (experimental)"
    monkeypatch.setitem(GDN_FP8_SHAPES["row"], (2560, 32), "basal-omni (4B)")
    srv, out = start(["--fp8-experimental", "on"])
    assert "warning" not in out and not srv.fp8_experimental and srv.mode_label is None
    assert served_mode(srv, parser().parse_args(["--model", "m", "--mode", "fp8"])) == "fp8"
    with pytest.raises(SystemExit, match="--fp8-experimental on: for a Qwen3.5 model in --mode fp8 only"):
        Server(parser().parse_args(["--model", "Remek/basal-omni-mini", "--mode", "fast", "--fp8-experimental", "on"]))


def test_fp8_on_qwen35_needs_its_own_calibration(monkeypatch, tmp_path):
    """A gated shape is served in FP8 only with its own calibration (CALIBRATION.fp8.json, or --calibration): FP8 moves
    the probabilities, so the bf16 file's thresholds do not hold; with one the server goes on to the download."""
    monkeypatch.setattr(gdn_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gdn_module, "fla_rule", lambda: object())
    monkeypatch.setattr(server_module, "fp8_refused", lambda: None)
    monkeypatch.setitem(GDN_FP8_SHAPES["row"], (2048, 24), "basal-omni nano (2B)")
    d = write_config(tmp_path / "q", {"model_type": "qwen3_5_text", "layer_types": [GDN, ATT], "hidden_size": 2048,
                                      "num_hidden_layers": 24})

    class Downloaded(Exception):
        pass

    def resolve(name, revision=None, metadata_only=False):
        if not metadata_only:
            raise Downloaded
        return d
    monkeypatch.setattr(server_module, "resolve", resolve)
    base = ["--model", "Remek/basal-omni-nano", "--mode", "fp8"]
    with pytest.raises(SystemExit, match="needs its own calibration: CALIBRATION.fp8.json"):
        Server(parser().parse_args(base))
    (d / "CALIBRATION.fp8.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Downloaded):
        Server(parser().parse_args(base))
    (d / "CALIBRATION.fp8.json").unlink()
    cal = tmp_path / "cal.json"
    cal.write_text("{}", encoding="utf-8")
    with pytest.raises(Downloaded):
        Server(parser().parse_args(base + ["--calibration", str(cal)]))


def test_other_quantisations_stay_refused_for_qwen35():
    for quant in ("nvfp4", "int8"):
        assert gdn_module.refused(quant, device=False).startswith(f"--mode {quant} is not available for Qwen3.5")
    for scaling in ("auto", "block", "row"):
        assert gdn_module.refused("fp8", device=False, fp8_scaling=scaling) is None
    assert gdn_module.refused(None, device=False) is None
