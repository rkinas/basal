"""The packed expert path must preserve routing, including empty experts and partial tiles."""
from types import SimpleNamespace

import pytest
import torch

from basal import u1_a16_compact as u1
from basal.compact_experts import PackedExperts


def test_reject_bad_stack():
    mod = SimpleNamespace(gate_up_proj=torch.empty(4, 128, 64))
    sd = {"m.gate_up_proj.qweight": torch.zeros((4, 128, 32), dtype=torch.uint8),
          "m.gate_up_proj.scales": torch.zeros((4, 128, 1), dtype=torch.float16)}
    with pytest.raises(ValueError, match="invalid or missing"):
        PackedExperts.from_checkpoint(mod, "m", sd, torch.eye(16))


@pytest.mark.skipif(not torch.cuda.is_available() or not u1.HAS_TRITON, reason="CUDA Triton required")
@pytest.mark.parametrize("m", [0, 1, 21, 107, 367, 4097])
def test_grouped_experts(m):
    # Choose the real down-projection width, including its half-sized last 128 block.
    torch.manual_seed(24)
    e, d, i = 8, 256, 704
    rot = u1.get_had16_3_matrix("cuda", torch.bfloat16)

    def packed(n, k):
        q = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.randn((e, n, k // 32), dtype=torch.float16, device="cuda") * .005
        return q, s

    gu, dn = packed(2 * i, d), packed(d, i)
    experts = PackedExperts(gu, dn, rot)
    x = torch.randn((m, d), device="cuda", dtype=torch.bfloat16)
    logits = torch.randn((m, e), device="cuda")
    logits[:, 1::2] = -torch.inf
    weights, ids = logits.topk(3, dim=1)
    weights = weights.softmax(-1)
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


def test_long_rotation_preserves_fused_neighbours():
    from basal.varloop_graph_compact import VarLoopGemma4Graph, _gemma4_rot

    graph = VarLoopGemma4Graph.__new__(VarLoopGemma4Graph)
    graph.rt_cfg = SimpleNamespace(fast_kernels=False)
    graph.chunk_long = True
    fused = torch.randn(2, 4101, 4, 16)
    q = fused[:, :, :2]
    kv = fused[:, :, 2:].clone()
    c, s = torch.randn(2, 4101, 16), torch.randn(2, 4101, 16)
    w = torch.randn(16)
    expected = _gemma4_rot(graph._rms(q, w, 1e-6), c, s)
    torch.testing.assert_close(graph._rotate_q(q, w, 1e-6, c, s), expected)
    torch.testing.assert_close(fused[:, :, 2:], kv, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA math SDPA required")
@pytest.mark.parametrize("moe", [False, True])
def test_one_query_grouped_attention(moe):
    from basal.varloop_graph_compact import VarLoopGemma4Graph

    graph = VarLoopGemma4Graph.__new__(VarLoopGemma4Graph)
    graph.chunk_long, graph._has_moe = True, moe
    n = 478 if moe else 4101
    q = torch.randn(2, 8, 1, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, n, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    mask = torch.rand(2, 1, 1, n, device="cuda") < .65
    result = graph._attend(q, k, v, mask, .125)
    graph.chunk_long, graph._has_moe = False, False
    expected = graph._attend(q, k, v, mask, .125)
    torch.testing.assert_close(result, expected, rtol=.01, atol=.001)
