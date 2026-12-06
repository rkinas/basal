"""Acceptance (CUDA): the block FP8 / INT8 GEMM answers right for operands that are not row-major.

The block quantizer keeps its input's memory layout: a transposed activation of shape (3, 128) quantizes to INT8 values
of stride (1, 3), and a transposed weight to values of stride (1, N). The Triton kernel addresses each row as K
consecutive values, and the dispatch made only the activation scales contiguous, so such operands were read as other
numbers. Each format is checked against its dequantized reference (blockquant.reference) for transposed activations,
transposed weights, and contiguous controls: through the GEMM on quantized operands, and through linear() on a
transposed input. The kernel runs only on CUDA."""
from __future__ import annotations

import pytest
import torch

from basal import blockquant as bq

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _formats():
    from basal import fp8block, int8block
    out = []
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability()
        if cc >= (8, 9):
            out.append(pytest.param(fp8block.FORMAT, id="fp8"))
        if cc >= (8, 0):
            out.append(pytest.param(int8block.FORMAT, id="int8"))
    return out or [pytest.param(None, id="none", marks=pytest.mark.skip(reason="no FP8 / INT8 capable GPU"))]


def _operands(layout_x, layout_w, M=3, K=256, N=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, K, generator=g)
    w = torch.randn(N, K, generator=g) * 0.05
    x = x.cuda() if layout_x == "contiguous" else x.t().contiguous().cuda().t()
    w = w.cuda() if layout_w == "contiguous" else w.t().contiguous().cuda().t()
    return x, w


@pytest.mark.parametrize("fmt", _formats())
@pytest.mark.parametrize("layout_x,layout_w", [("contiguous", "contiguous"), ("transposed", "contiguous"),
                                               ("contiguous", "transposed"), ("transposed", "transposed")])
def test_p_m02__block_gemm_matches_reference_for_any_operand_layout(fmt, layout_x, layout_w):
    x, w = _operands(layout_x, layout_w)
    assert x.is_contiguous() == (layout_x == "contiguous") and w.is_contiguous() == (layout_w == "contiguous")
    q, s = fmt.act_quant_ops(x)
    wq, ws = fmt.quantize(w)
    got = fmt.gemm(q, s, wq, ws, torch.float32)
    want = bq.reference(q.contiguous().cpu(), s.cpu(), wq.contiguous().cpu(), ws.cpu(), torch.float32)
    assert torch.allclose(got.cpu(), want, atol=1e-3, rtol=1e-3), (
        f"{layout_x} x, {layout_w} w: max error {float((got.cpu() - want).abs().max()):.4g}")


@pytest.mark.parametrize("fmt", _formats())
def test_p_m02__block_linear_of_a_transposed_input_matches_the_contiguous_one(fmt):
    x, w = _operands("transposed", "contiguous")
    wq, ws = fmt.quantize(w)
    got = fmt.linear(x, wq, ws)
    want = fmt.linear(x.contiguous(), wq, ws)
    assert torch.allclose(got, want, atol=1e-3, rtol=1e-3), float((got - want).abs().max())

