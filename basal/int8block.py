"""Block-scaled int8 linears for the CUDA graph engine (--mode int8; basal-omni, Gemma 4): the layout of
basal/fp8block.py with int8 values. Weights in 128 x 128 blocks and activations in 1 x 128 tiles (a token's 128
consecutive input features), each block with its own fp32 scale (amax / 127, values rounded to the nearest integer);
the GEMM multiplies int8 by int8 into int32 for every 128-deep slice of the reduction (exact), applies both scales and
adds the slices in fp32. For GPUs without FP8 (Ampere, sm80 / sm86): their int8 tensor cores, half the memory of bf16.

  quantize(w)            weight [N, K] -> (int8 [N, K], scales [N / 128, K / 128])
  act_quant(x)           activations [M, K] -> (int8 [M, K], scales [M, K / 128])
  gemm(q, s, w, ws, dt)  the Triton GEMM: [M, N] in dt (CPU: the same maths dequantised)
  linear(x, w, ws, b)    x [..., K] -> [..., N]: act_quant + gemm; the bias
  Int8BlockLinear        a linear layer holding (w, ws, bias) (lean.linear picks the GEMM by the weight's dtype)

The blocks, the Triton GEMM and the layer are basal/blockquant.py's, shared with --mode fp8 (int8: the format FORMAT,
values rounded to the nearest integer within +-127, each 128-deep slice's product in int32).
"""
import torch

from .blockquant import BLOCK, TILES, BlockFormat, BlockLinear, W8A16Op, fits, grid, w8a16_quantize  # noqa: F401  (the shared core)
from .blockquant import reference as _reference, w8a16_reference as _w8a16_reference  # noqa: F401  (tests)

INT8_MAX = 127.0
CONFIG = TILES  # the GEMM's tiles and launch, fixed for every shape as fp8block's; pipeline stages: _stages()


def int8_refused():
    """Why --mode int8 cannot run here, None if it can: sm_80+ runs the Triton int8 tensor-core block GEMM;
    sm_75 (Turing: e.g. RTX 2060 / T4) runs the same 128 x 128 int8 block weights via on-the-fly block dequant."""
    if not torch.cuda.is_available():
        return "--mode int8 needs a CUDA GPU of compute capability 7.5 or newer (Turing and newer)"
    cc = torch.cuda.get_device_capability()
    if tuple(cc) < (7, 5):
        return (f"--mode int8 needs a GPU of compute capability 7.5 or newer (Turing and newer); "
                f"{torch.cuda.get_device_name()} is sm_{cc[0]}{cc[1]}. Serve with --mode fast (bf16) on this GPU")
    return None


def _stages(device=None):
    """Pipeline stages from a GPU's shared memory (32 KB a stage: 4 on A100 / H100, 2 on sm86 / sm89); device: its
    index (BlockFormat.stages_per_device: each GPU of a host its own), the current device by default."""
    smem = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device
                                            ).shared_memory_per_block_optin
    return max(2, min(4, (smem - 8 * 1024) // (32 * 1024)))


def _w8a16_stages(device=None):
    """Pipeline stages for W8A16 (16 KB/stage: 64x64 bf16 + 64x128 int8 -> 4 on sm80/86/89/90, 2 on sm75)."""
    smem = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device
                                            ).shared_memory_per_block_optin
    return max(2, min(4, (smem - 8 * 1024) // (16 * 1024)))


FORMAT = BlockFormat("int8_block_gemm", torch.int8, INT8_MAX, rounded=True, stages=_stages)
quantize, act_quant, gemm, build, linear = FORMAT.quantize, FORMAT.act_quant, FORMAT.gemm, FORMAT.build, FORMAT.linear

W8A16 = W8A16Op("int8_w8a16_gemm", stages=_w8a16_stages)
w8a16_gemm, w8a16_build, w8a16_linear = W8A16.gemm, W8A16.build, W8A16.linear


class Int8BlockLinear(BlockLinear):
    """A linear layer with a block-scaled int8 weight (quantize) and an optional bias (blockquant.BlockLinear)."""

    FORMAT = FORMAT


class Int8W8A16Linear(BlockLinear):
    """Weight-only 1 x 128 row-block int8 linear keeping activations in native bf16 / fp16 (zero activation
    quantization error, 128x finer weight granularity than 128x128 blocks, half the weight memory of bf16; for 6-8 GB
    GPU serving of basal-omni-mini)."""

    FORMAT = FORMAT
    W8A16 = True

    @classmethod
    def of(cls, lin):
        q, s = w8a16_quantize(lin.weight.detach(), INT8_MAX)
        return cls(q, s, None if lin.bias is None else lin.bias.detach())

    def part(self, o, n):
        if o % BLOCK or n % BLOCK:
            raise ValueError(f"a part of a block-quantised weight starts and ends on its {BLOCK}-row blocks, got "
                             f"rows {o} .. {o + n}")
        if o < 0 or n < 0 or o + n > self.out_features:
            raise ValueError(f"Int8W8A16Linear.part rows {o} .. {o + n} out of range for out_features={self.out_features}")
        return type(self)(self.weight[o: o + n], self.weight_scale[o: o + n],
                          None if self.bias is None else self.bias[o: o + n])

    def forward(self, x):
        return w8a16_linear(x, self.weight, self.weight_scale, self.bias)
