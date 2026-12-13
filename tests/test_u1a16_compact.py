"""Physical W4A16 compact checkpoints (basal-cortex-1.0-ultra-compact, 3.0.5): the checkpoint flag, the engines that
refuse it, the CPU path of the packed linear and its fuse / part views, and the isolation of the compact modules from
the ones every other looped model is served by (their answers must not move with the compact kernels)."""
import json

import pytest

torch = pytest.importorskip("torch")

from basal import engine  # noqa: E402
from basal import u1_a16_compact as u1c  # noqa: E402
from basal import u1_a16_triton as u1t  # noqa: E402
from basal import varloop_graph as vg  # noqa: E402
from basal import varloop_graph_compact as vgc  # noqa: E402


def _meta(tmp_path, body):
    (tmp_path / "u1a16_gauge_meta.json").write_text(body, encoding="utf-8")
    return tmp_path


def test_compact_flag_needs_physical_compact_true(tmp_path):
    assert engine.is_u1a16_compact(_meta(tmp_path, json.dumps({"physical_compact": True, "u1_layers": [1]})))
    assert not engine.is_u1a16_compact(_meta(tmp_path, json.dumps({"physical_compact": "true"})))
    # an Edge checkpoint's gauge metadata names its u1 layers but is not a compact checkpoint
    assert not engine.is_u1a16_compact(_meta(tmp_path, json.dumps({"u1_layers": [1, 2], "spec": "outer17"})))
    assert not engine.is_u1a16_compact(_meta(tmp_path, "[1, 2]"))
    assert not engine.is_u1a16_compact(_meta(tmp_path, "{not json"))
    assert not engine.is_u1a16_compact(tmp_path / "missing")
    # a compact format without the flag would load packed weights as a 16-bit model: refused, not served
    with pytest.raises(ValueError, match="compact_format"):
        engine.is_u1a16_compact(_meta(tmp_path, json.dumps({"compact_format": "basal_u1a16_compact_v1",
                                                            "physical_compact": "true"})))


@pytest.mark.parametrize("kind", ["eager", "mlx", "gguf", "vllm", "sglang"])
def test_compact_checkpoint_refused_by_every_engine_but_graph(tmp_path, kind):
    d = _meta(tmp_path, json.dumps({"physical_compact": True}))
    why = engine.modelopt_refused(d, kind, mode=kind)
    assert why is not None and "physical W4A16 compact" in why and "--mode fast or --mode fp8" in why
    assert engine.modelopt_refused(d, "graph", mode="fast") is None


def test_compact_modules_are_isolated_from_the_six_models_modules():
    # every model but a compact checkpoint is served by varloop_graph + u1_a16_triton, unchanged by the compact kernels
    assert vg.u1a is u1t and vgc.u1a is u1c
    assert u1c.PackedU1A16Linear is not u1t.PackedU1A16Linear
    assert not hasattr(vg.VarLoopGemma4Graph, "_fuse_qkv") and hasattr(vgc.VarLoopGemma4Graph, "_fuse_qkv")
    src = open(engine.__file__, encoding="utf-8").read()
    assert "from . import u1_a16_compact as u1a, varloop_kernels as vk" in src
    assert 'if getattr(self, "u1a16_compact", False):\n            # a physical W4A16 compact checkpoint' in src


def _packed(n, k, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.05
    r = u1c.get_had16_3_matrix("cpu", torch.float32)
    q, s = u1c.pack_u1_had16_a16(w, r)
    return u1c.PackedU1A16Linear(q, s, r), w, r


def test_packed_linear_cpu_matches_its_dequantised_weight():
    lin, w, r = _packed(48, 64, 0)
    assert (lin.in_features, lin.out_features) == (64, 48)
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    deq = u1c.dequant_u1_had16_a16_rows(lin.qweight, lin.scales, r, out_dtype=torch.float32)
    ref = x.float() @ deq.t()
    out = lin(x).float()
    assert out.shape == (3, 48)
    assert torch.allclose(out, ref, atol=3e-2, rtol=3e-2)
    # the 4.5-bit weight stays close to the bf16 one it was packed from
    assert (deq - w).abs().max() < 0.05


def test_fuse_and_part_views_answer_as_the_modules_they_join():
    a, _, _ = _packed(32, 64, 1)
    b, _, _ = _packed(16, 64, 2)
    fused, sizes = u1c.PackedU1A16Linear.fuse([a, b])
    assert sizes == [32, 16] and fused.out_features == 48
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    y = fused(x)
    assert torch.equal(y[:, :32], a(x)) and torch.equal(y[:, 32:], b(x))
    assert torch.equal(fused.part(32, 16)(x), b(x))
    biased = u1c.PackedU1A16Linear(b.qweight, b.scales, b.r_mat, torch.zeros(16))
    with pytest.raises(ValueError, match="biased and unbiased"):
        u1c.PackedU1A16Linear.fuse([a, biased])


@pytest.mark.skipif(not (torch.cuda.is_available() and u1c.HAS_TRITON and torch.cuda.device_count() >= 2),
                    reason="two CUDA GPUs and Triton required")
def test_a_compact_linear_on_the_second_gpu_launches_there():
    """BASAL_DEVICE=cuda:1: server threads call the model with cuda:0 as their current device. The packed linear, its
    fused-norm form and the packed embedding failed there ("cannot be accessed from Triton"); they now launch on the
    tensors' GPU and answer as with cuda:1 current."""
    torch.manual_seed(0)
    n, k = 512, 1024
    rot = u1c.get_had16_3_matrix("cuda:1", torch.bfloat16)
    qw = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda:1")
    sc = (torch.rand(n, k // 32, device="cuda:1") * .01).half()
    lin = u1c.PackedU1A16Linear(qw, sc, rot, None, _keep_views=True)
    emb = u1c.PackedU1A16Embedding(qw, sc, rot, embed_scale=2.0, out_dtype=torch.bfloat16)
    ln = torch.rand(k, device="cuda:1")
    ids = torch.randint(0, n, (2, 9), device="cuda:1")
    for m in (1, 7, 300):
        x = torch.randn(m, k, device="cuda:1", dtype=torch.bfloat16)
        calls = (lambda: lin(x), lambda: u1c.u1_rms_had16_w4a16_linear(x, ln, 1e-6, qw, sc, rot, None),
                 lambda: emb(ids))
        for call in calls:
            with torch.cuda.device(1):
                want = call()
            with torch.cuda.device(0):
                got = call()
            torch.cuda.synchronize(1)
            assert got.device == x.device and torch.equal(got, want)
