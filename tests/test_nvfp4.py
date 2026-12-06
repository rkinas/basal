"""NVFP4 (basal/nvfp4.py, --mode nvfp4 --nvfp4-amax on basal-omni): e2m1 values with e4m3 scales per 16 features and
a global scale per tensor, the scales in cuBLAS's 128 x 4 swizzle; on CPU the GEMM's maths dequantised."""
import json
from types import SimpleNamespace

import torch

from basal import nvfp4
from basal.engine import omni_quant_refused
from basal.server import nvfp4_args, nvfp4_calibration_refused


def test_codes_round_to_nearest_ties_to_even():
    u = torch.tensor([0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, -0.75, -5])
    assert nvfp4._values(nvfp4._codes(u)).tolist() == [0, 0, .5, 1, 1, 1, 1.5, 2, 2, 2, 3, 4, 4, 4, 6, 6, -1, -4]


def test_swizzle_round_trip():
    torch.manual_seed(0)
    s = torch.rand(300, 52).mul(400).to(nvfp4.E4M3)
    f = nvfp4.swizzle(s)
    assert f.numel() == 384 * 52
    assert torch.equal(nvfp4.unswizzle(f, 300, 52).view(torch.uint8), s.view(torch.uint8))


def test_weight_scales_by_least_squares_beat_amax_scales():
    torch.manual_seed(0)
    w = torch.randn(256, 512) * 0.02
    c, s, g = nvfp4.quantize(w)
    err = (nvfp4.dequantize(c, s, g, 256, 512) - w).norm() / w.norm()
    keep = nvfp4.CANDIDATES
    try:
        nvfp4.CANDIDATES = (1.0,)
        c1, s1, g1 = nvfp4.quantize(w)
    finally:
        nvfp4.CANDIDATES = keep
    err1 = (nvfp4.dequantize(c1, s1, g1, 256, 512) - w).norm() / w.norm()
    assert err < err1 < 0.12


def test_linear_and_parts():
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 256, bias=False)
    x = torch.randn(37, 512).to(torch.bfloat16)
    f = nvfp4.NVFP4Linear.of(lin, x.float().abs().amax())
    y = f(x).float()
    ref = x.float() @ lin.weight.float().t()
    assert (y - ref).norm() / ref.norm() < 0.2
    assert torch.equal(f.part(128, 128)(x), f(x)[:, 128:])
    # a row's output does not depend on the rows around it (the block scales are per token)
    assert torch.equal(f(x[:1]), f(x)[:1])


def _omni(tmp_path, hidden, layers):
    d = tmp_path / f"omni{hidden}"
    d.mkdir()
    cfg = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "hidden_size": hidden,
                                                   "num_hidden_layers": layers}}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_load_time_quantisation_of_basal_omni_serves_ultra_only(tmp_path):
    ultra, mx = _omni(tmp_path, 5376, 60), _omni(tmp_path, 3840, 48)
    assert omni_quant_refused(ultra, "nvfp4", {"0.q": 1.0}) is None
    assert omni_quant_refused(ultra, "fp8") is None
    for quant in ("fp8", "nvfp4"):
        why = omni_quant_refused(mx, quant, {"0.q": 1.0})
        assert "ultra (31B) only" in why and "hidden size 3840, 48 layers" in why
    assert "--nvfp4-amax" in omni_quant_refused(ultra, "nvfp4")


def test_nvfp4_on_basal_omni_needs_its_own_calibration(tmp_path):
    ultra = _omni(tmp_path, 5376, 60)
    a = SimpleNamespace(calibration=None, no_calibration=False)
    assert "CALIBRATION.nvfp4.json" in nvfp4_calibration_refused(ultra, "graph", "nvfp4", a)
    assert nvfp4_calibration_refused(ultra, "graph", "fp8", a) is None
    assert nvfp4_calibration_refused(ultra, "graph", None, a) is None
    assert nvfp4_calibration_refused(ultra, "graph", "nvfp4", SimpleNamespace(calibration="c.json",
                                                                             no_calibration=False)) is None
    (ultra / "CALIBRATION.nvfp4.json").write_text("{}")
    assert nvfp4_calibration_refused(ultra, "graph", "nvfp4", a) is None
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert nvfp4_calibration_refused(llama, "graph", "nvfp4", a) is None  # torchao NVFP4, as before 2.5


def test_nvfp4_amax_defaults_to_the_model_folder(tmp_path):
    ultra = _omni(tmp_path, 5376, 60)
    a = SimpleNamespace(nvfp4_amax=None, nvfp4_scope="all")
    assert nvfp4_args(a, ultra, "nvfp4") == {}
    (ultra / "NVFP4_AMAX.json").write_text(json.dumps({"amax": {"2.q": 3.5}}))
    assert nvfp4_args(a, ultra, "nvfp4") == {"nvfp4_amax": {"2.q": 3.5}, "nvfp4_scope": "all"}
    assert nvfp4_args(a, ultra, "fp8") == {}  # read only for --mode nvfp4
    own = tmp_path / "own.json"
    own.write_text(json.dumps({"3.up": 1.0}))
    b = SimpleNamespace(nvfp4_amax=str(own), nvfp4_scope="mlp")
    assert nvfp4_args(b, ultra, "nvfp4") == {"nvfp4_amax": {"3.up": 1.0}, "nvfp4_scope": "mlp"}


def test_an_infinite_or_nan_activation_gives_nan_as_in_bf16():
    """The activation quantiser saturated a block's scale, so an inf became the largest finite code and the answer
    stayed finite where bf16 gives inf or NaN. A block with an inf or a NaN gets a NaN scale now; every other row is
    computed as before, bit for bit."""
    torch.manual_seed(1)
    lin = torch.nn.Linear(256, 128, bias=False)
    x = torch.randn(4, 256).to(torch.bfloat16)
    f = nvfp4.NVFP4Linear.of(lin, x.float().abs().amax())
    y0 = f(x)
    x[1, 7], x[2, 200] = float("inf"), float("nan")
    y = f(x)
    assert torch.isnan(y[1]).all() and torch.isnan(y[2]).all()
    assert torch.equal(y[[0, 3]], y0[[0, 3]])
    codes, scales = nvfp4._act_ops(x, f.inv_g)
    assert torch.isnan(scales.float()[1, 0]) and torch.isnan(scales.float()[2, 12])
    assert torch.isfinite(scales.float()[1, 1:]).all()


def test_the_cuda_linear_skips_the_gemm_for_no_rows(monkeypatch):
    """The CUDA op's body (run here on CPU tensors, its kernels replaced): no rows give an empty answer without the
    quantiser or the block-scaled GEMM, which were launched with M = 0."""
    called = []
    monkeypatch.setattr(nvfp4, "act_quant", lambda *a: called.append("quant"))
    monkeypatch.setattr(nvfp4, "_mm", lambda *a: called.append("gemm"))
    body = nvfp4._linear_cuda._init_fn  # (the custom op's Python function)
    y = body(torch.empty(0, 512, dtype=torch.bfloat16), torch.empty(256, 256, dtype=torch.uint8), None, None, None)
    assert y.shape == (0, 256) and called == []


def test_a_linear_over_no_rows_gives_no_rows_on_the_cpu():
    """The NVFP4 linear's reference maths (off CUDA) viewed an empty input as [-1, K / 16, 16] and raised; no rows now
    give an empty [0, N] answer, as on CUDA."""
    w = torch.randn(128, 64, generator=torch.Generator().manual_seed(3))
    codes, scales, gw = nvfp4.quantize(w)
    y = nvfp4.linear(torch.zeros(0, 64), codes, scales, gw, torch.tensor(1.0), bias=torch.ones(128))
    assert y.shape == (0, 128)
