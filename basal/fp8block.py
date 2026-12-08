"""Block-scaled FP8 linears for the CUDA graph engine (--mode fp8 --fp8-scaling block; basal-omni, Gemma 4): weights
in 128 x 128 blocks and activations in 1 x 128 tiles (a token's 128 consecutive input features), each block with its
own fp32 scale (amax / 448, e4m3); the GEMM applies both scales to every 128-deep slice of the reduction and adds the
slices in fp32 (the tensor cores' FP8 accumulator never sums more than 128 products). Finer than torchao's per-row
scales (one scale per output row of the weight and per token of the input), which failed the port gate on
basal-omni-1.1-max by 0.0001 (2-10 options at margin >= 0.2, 20 Oct).

The GEMM: on Hopper flashinfer's SM90 block-scaled kernel (DeepGEMM's, compiled with nvcc on first use of a shape; it
quantises the bf16 activations itself) when flashinfer is installed: 1.05-1.7x cuBLAS bf16 at ultra's shapes, the same
bits from one process to the next and a row's output independent of the other rows (flashinfer 0.7.3, H100, 10 Nov).
Elsewhere one Triton kernel with fixed tiles (128 x 128 x 128, no split of the reduction: a row's output does not
depend on the other rows): at ultra's shapes and 1,000 rows or more 0.75-0.95x cuBLAS bf16 on the H100, 1.1-1.45x on an
RTX PRO 6000 Blackwell.

The blocks, the Triton GEMM and the layer are basal/blockquant.py's, shared with --mode int8 (FP8: the format
FORMAT, values saturated to +-448 and cast to e4m3).

  quantize(w)            weight [N, K] -> (FP8 [N, K], scales [N / 128, K / 128])
  act_quant(x)           activations [M, K] -> (FP8 [M, K], scales [M, K / 128])
  gemm(q, s, w, ws, dt)  the Triton GEMM: [M, N] in dt (CPU: the same maths dequantised)
  linear(x, w, ws, b)    x [..., K] -> [..., N]: flashinfer's kernel, or act_quant + gemm; the bias
  BlockFP8Linear         a linear layer holding (w, ws, bias); lean.linear runs its parameters in compiled layers
"""
import torch

from .blockquant import BLOCK, TILES, BlockFormat, BlockLinear, fits, grid  # noqa: F401  (the shared core)
from .blockquant import reference as _reference  # noqa: F401  (tests)

E4M3 = torch.float8_e4m3fn
FP8_MAX = 448.0
CONFIG = dict(TILES, num_stages=4)  # the GEMM's tiles and launch (blockquant.TILES), 4 pipeline stages
FORMAT = BlockFormat("fp8_block_gemm", E4M3, FP8_MAX, rounded=False, stages=CONFIG["num_stages"])
quantize, act_quant, gemm = FORMAT.quantize, FORMAT.act_quant, FORMAT.gemm


_SM90 = {}


def _device_key(device=None):
    if not torch.cuda.is_available():
        return None
    if device is None:
        try:
            return torch.cuda.current_device()
        except Exception:
            return 0
    if isinstance(device, int):
        return device
    d = torch.device(device)
    if d.type != "cuda":
        return None
    if d.index is not None:
        return d.index
    try:
        return torch.cuda.current_device()
    except Exception:
        return 0


def sm90(device=None):
    """True where flashinfer's SM90 block-scaled GEMM runs: a Hopper GPU, flashinfer installed and nvcc, since its
    kernels are compiled at first use with nvcc: when nvcc is not on PATH, CUDA_HOME's or /usr/local/cuda's is added;
    with none of them (the container image's CUDA base) the Triton kernel. Cached per CUDA device index."""
    idx = _device_key(device)
    cache = _SM90
    if isinstance(cache, list):
        if not cache:
            cache.append({})
        elif isinstance(cache[0], bool):
            return cache[0]
        cache = cache[0]
    if idx not in cache:
        ok = False
        if idx is not None:
            cap = torch.cuda.get_device_capability() if device is None else torch.cuda.get_device_capability(idx)
            ok = cap == (9, 0)
        if ok:
            try:
                import flashinfer.gemm  # noqa: F401
            except ImportError:
                ok = False
        if ok:
            import os
            import shutil
            if shutil.which("nvcc") is None:
                for d in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
                    if d and os.path.exists(os.path.join(d, "bin", "nvcc")):
                        os.environ["PATH"] = os.path.join(d, "bin") + os.pathsep + os.environ.get("PATH", "")
                        break
                else:  # (flashinfer would fail at its first GEMM)
                    ok = False
        cache[idx] = ok
        # The Triton kernel, before any layer is compiled: beside flashinfer's as well, which takes bf16 activations
        # only (linear runs any other, fp16 with --dtype float16, through the Triton kernel, which was otherwise built
        # at its first call, inside a compiled layer).
        FORMAT.build()
    return cache[idx]


def _check_sm90(x2, w, ws):
    if x2.ndim != 2 or w.ndim != 2:
        raise ValueError(f"block GEMM: expected 2D q and w, got {tuple(x2.shape)} and {tuple(w.shape)}")
    _, K = x2.shape
    N, Kw = w.shape
    if K % BLOCK != 0 or N % BLOCK != 0:
        raise ValueError(f"block GEMM: K={K} and N={N} must be multiples of {BLOCK}")
    if Kw != K:
        raise ValueError(f"block GEMM: w shape {tuple(w.shape)} does not match K={K}")
    want_ws = (N // BLOCK, K // BLOCK)
    if tuple(ws.shape) != want_ws:
        raise ValueError(f"block GEMM: weight scale shape {tuple(ws.shape)} != expected {want_ws}")


@torch.library.custom_op("basal::fp8_block_linear_sm90", mutates_args=())
def _linear_sm90(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    from flashinfer.gemm import fp8_blockscale_gemm_sm90
    if not x.shape[0]:
        return x.new_empty(0, w.shape[0])
    return fp8_blockscale_gemm_sm90(x, w, None, ws, out_dtype=x.dtype)


@_linear_sm90.register_fake
def _(x, w, ws):
    return x.new_empty(x.shape[0], w.shape[0])


def _sm90_for(device):
    try:
        return sm90(device)
    except TypeError:
        return sm90()


def linear(x, w, ws, bias=None):
    """x [..., K] (bf16) through a block-scaled FP8 weight -> [..., N] in x's dtype."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if bias is None and x.is_cuda and x.dtype == torch.bfloat16 and _sm90_for(x.device):
        _check_sm90(x2, w, ws)
        y = torch.ops.basal.fp8_block_linear_sm90(x2.contiguous(), w.contiguous(), ws.contiguous())
    else:
        q, s = act_quant(x2)
        if bias is not None:
            y = (gemm(q, s, w, ws, torch.float32) + bias.float()).to(x.dtype)
        else:
            y = gemm(q, s, w, ws, x.dtype)
    return y.reshape(*shape[:-1], w.shape[0])


class BlockFP8Linear(BlockLinear):
    """A linear layer with a block-scaled FP8 weight (quantize) and an optional bias (blockquant.BlockLinear: part(o, n)
    a view of output rows o..o + n); forward: linear (flashinfer's kernel on Hopper)."""

    FORMAT = FORMAT

    def forward(self, x):
        return linear(x, self.weight, self.weight_scale, self.bias)
