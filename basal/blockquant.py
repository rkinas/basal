"""The core of the block-scaled linears of the CUDA graph engine: --mode fp8 --fp8-scaling block (basal/fp8block.py,
e4m3 values) and --mode int8 (basal/int8block.py, int8 values) are one format each of this module. Weights in 128 x 128
blocks and activations in 1 x 128 tiles (a token's 128 consecutive input features), each block with its own fp32 scale
(amax / the format's largest value); the GEMM takes the product of every 128-deep slice of the reduction (FP8: the
tensor cores' FP8 product; int8: exact in int32), applies both scales to it and adds the slices in fp32.

  BlockFormat(op, dtype, qmax, rounded, stages)   one format: quantize, act_quant, gemm, linear, build
  grid(M, N, config)                              the GEMM's launch grid (whole BN-wide output tiles)
  BlockLinear                                     a linear layer holding (w, block scales, bias) of a format
  fuse(mods)                                      one weight for the linears of one input, theirs views of it (the
                                                  merged GEMMs of the graph engines; a merged weight's 128 x 128
                                                  blocks are its parts' blocks when every part is a multiple of 128)

The GEMM is one Triton kernel for both formats (the product of a slice is the only line that differs), with fixed
tiles (128 x 128 x 128, no split of the reduction: a row's output does not depend on the other rows), registered as the
torch op basal::<op> (triton_op: Inductor keeps it inside a compiled layer, a CUDA graph captures it like any kernel).
On the CPU the GEMM is the same maths dequantised (tests).
"""
import threading

import torch

BLOCK = 128
# the GEMM's tiles and launch: rows x outputs per program (BN = BLOCK: every N here is a multiple of 128, fits), row
# tiles per group, warps; pipeline stages per format. Fixed for every shape (no autotuning: a CUDA graph replays what
# warm-up chose, and a row's output must not depend on how many rows there are)
TILES = dict(BM=128, BN=128, GROUP_M=8, num_warps=8)
W8A16_TILES = dict(BM=64, BN=128, BK=64, GROUP_M=8, num_warps=4)


def fits(lin):
    """True for a weight a block format can hold: both dimensions multiples of 128 (every Gemma 4 projection)."""
    n, k = lin.weight.shape
    return n % BLOCK == 0 and k % BLOCK == 0


def grid(M, N, config=TILES):
    """The launch grid of the block GEMM for M rows and N outputs: one program per BM x BN tile. N must be a multiple
    of BN: the kernel stores whole BN-wide tiles only, so the outputs past the last one would stay unwritten (fits()
    keeps every weight to multiples of 128)."""
    if N % config["BN"]:
        raise ValueError(f"block GEMM: {N} outputs, not a multiple of {config['BN']}")
    return ((M + config["BM"] - 1) // config["BM"] * (N // config["BN"]),)


def fuse(mods):
    """One weight for several linear layers that read the same input (no bias): their weights concatenated into a new
    tensor, and the layers' own weights become views of it (transformers' forward of the same model still runs, and no
    second copy is kept) -> (weight, output sizes). The Qwen3.5 and Gemma 4 graph engines' merged projections."""
    w = torch.cat([m.weight.detach() for m in mods])
    sizes = [m.weight.shape[0] for m in mods]
    for m, part in zip(mods, w.split(sizes)):
        m.weight = torch.nn.Parameter(part, requires_grad=False)
    return w, sizes


def _check_gemm(q, s, w, ws, *, require_k_aligned=False):
    if q.ndim != 2 or w.ndim != 2:
        raise ValueError(f"block GEMM: expected 2D q and w, got {tuple(q.shape)} and {tuple(w.shape)}")
    M, K = q.shape
    N, Kw = w.shape
    if N % BLOCK != 0 or K < BLOCK or (require_k_aligned and K % BLOCK != 0):
        raise ValueError(f"block GEMM: K={K} and N={N} must be multiples of {BLOCK}")
    if Kw != K:
        raise ValueError(f"block GEMM: w shape {tuple(w.shape)} does not match K={K}")
    want_s = (M, K // BLOCK)
    if tuple(s.shape) != want_s:
        raise ValueError(f"block GEMM: activation scale shape {tuple(s.shape)} != expected {want_s}")
    want_ws = (N // BLOCK, K // BLOCK)
    if tuple(ws.shape) != want_ws:
        raise ValueError(f"block GEMM: weight scale shape {tuple(ws.shape)} != expected {want_ws}")


def reference(q, s, w, ws, dtype):
    """The GEMM's maths without the kernel (CPU, tests): both operands dequantised, fp32 products."""
    _check_gemm(q, s, w, ws, require_k_aligned=True)
    M, K = q.shape
    N = w.shape[0]
    x = (q.contiguous().float().reshape(M, K // BLOCK, BLOCK) * s.contiguous()[..., None]).reshape(M, K)
    y = (w.contiguous().float().reshape(N // BLOCK, BLOCK, K // BLOCK, BLOCK)
         * ws.contiguous()[:, None, :, None]).reshape(N, K)
    return (x @ y.t()).to(dtype)


def aligned(K, N, config=TILES):
    """True when the block GEMM can address its rows as multiples of the tiles (K % 128 == 0 and N % BN == 0: every
    weight fits() keeps): its launches then pass ALIGNED, else the kernel takes K and N as they are. A plain bool
    (inside a compiled layer K can be a symbol: the test is then a guard on its divisibility)."""
    return bool(K % BLOCK == 0) and bool(N % config["BN"] == 0)


def _kernel(do_not_specialize=()):
    """The block GEMM's Triton kernel (one for every format; INT: int8 operands, each slice's product exact in
    int32). do_not_specialize: arguments Triton compiles without knowing their divisibility (tests: as Inductor passes
    a size it holds as a symbol)."""
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=do_not_specialize)
    def kernel(a, a_s, b, b_s, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               GROUP_M: tl.constexpr, INT: tl.constexpr, ALIGNED: tl.constexpr):
        # a [M, K], a_s [M, K / BK]; b [N, K] (both K-major, as Hopper's FP8 MMA takes them), b_s [N / BK, K / BK];
        # c [M, N]. Programs in groups of GROUP_M row tiles (weight tiles reused from L2); rows past M read row
        # (r mod M) and are not stored.
        pid = tl.program_id(0)
        nm, nn = tl.cdiv(M, BM), N // BN
        width = GROUP_M * nn
        first = (pid // width) * GROUP_M
        gm = tl.minimum(nm - first, GROUP_M)
        pm = first + (pid % width) % gm
        pn = (pid % width) // gm
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        ra = (rm % M).to(tl.int64)
        rk = tl.arange(0, BK)
        nk = K // BK
        if ALIGNED:
            # K = nk * BK and N = nn * BN (aligned(), on the host): the row strides as multiples of BK and BN, so Triton
            # knows every row starts 16-byte aligned and moves 16 bytes at a time, also where Inductor passes K or N
            # as a symbol of unknown divisibility (with K itself, that variant loaded every operand byte by byte)
            sk, sn = nk * BK, nn * BN
        else:
            sk, sn = K, N
        ap = a + ra[:, None] * sk + rk[None, :]
        bp = b + rn.to(tl.int64)[None, :] * sk + rk[:, None]
        asp = a_s + ra * nk
        bsp = b_s + (rn // BK) * nk
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(nk):
            x = tl.load(ap)
            y = tl.load(bp)
            if INT:
                acc += tl.dot(x, y, out_dtype=tl.int32).to(tl.float32) * tl.load(asp)[:, None] * tl.load(bsp)[None, :]
            else:
                acc += tl.dot(x, y) * tl.load(asp)[:, None] * tl.load(bsp)[None, :]
            ap += BK
            bp += BK
            asp += 1
            bsp += 1
        cp = c + rm.to(tl.int64)[:, None] * sn + rn[None, :]
        tl.store(cp, acc.to(c.dtype.element_ty), mask=(rm < M)[:, None])

    return kernel


def _w8a16_kernel(do_not_specialize=()):
    """Weight-only 1 x 128 row-block int8 GEMM with native bf16 / fp16 activations: loads int8 weights (1 byte/param),
    casts lossless int8 (-127..127) -> activation dtype in registers, runs two BK=64 tensor-core tl.dot steps per
    128-element scale block, and multiplies by each output row's fp32 block scale [N, K / 128]."""
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=do_not_specialize)
    def kernel(a, b, b_s, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               BLOCK_SZ: tl.constexpr, GROUP_M: tl.constexpr, ALIGNED: tl.constexpr):
        pid = tl.program_id(0)
        nm, nn = tl.cdiv(M, BM), N // BN
        width = GROUP_M * nn
        first = (pid // width) * GROUP_M
        gm = tl.minimum(nm - first, GROUP_M)
        pm = first + (pid % width) % gm
        pn = (pid % width) // gm
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        ra = (rm % M).to(tl.int64)
        rk = tl.arange(0, BK)
        nkb = K // BLOCK_SZ
        if ALIGNED:
            sk, sn = nkb * BLOCK_SZ, nn * BN
        else:
            sk, sn = K, N
        ap = a + ra[:, None] * sk + rk[None, :]
        bp = b + rn.to(tl.int64)[None, :] * sk + rk[:, None]
        bsp = b_s + rn.to(tl.int64) * nkb
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(nkb):
            x0 = tl.load(ap)
            y0 = tl.load(bp).to(x0.dtype)
            dot = tl.dot(x0, y0)
            ap += BK
            bp += BK
            x1 = tl.load(ap)
            y1 = tl.load(bp).to(x1.dtype)
            dot += tl.dot(x1, y1)
            ap += BK
            bp += BK
            s = tl.load(bsp)
            acc += dot * s[None, :]
            bsp += 1
        cp = c + rm.to(tl.int64)[:, None] * sn + rn[None, :]
        tl.store(cp, acc.to(c.dtype.element_ty), mask=(rm < M)[:, None])

    return kernel


@torch.no_grad()
def w8a16_quantize(w, qmax=127.0):
    """[N, K] (bf16 / fp32) -> (int8 [N, K], fp32 scales [N, K / 128]): each 1 x 128 row-block divided by amax / 127."""
    N, K = w.shape
    b = w.float().view(N, K // BLOCK, BLOCK)
    s = b.abs().amax(-1).clamp(min=1e-12) / qmax
    q = (b / s[..., None]).round().clamp(-qmax, qmax).to(torch.int8).view(N, K)
    return q.contiguous(), s.contiguous()


def w8a16_reference(x, w, ws, dtype):
    """Exact fp32 dequantised reference for 1 x 128 row-block int8 weights with unquantised activations."""
    M, K = x.shape
    N = w.shape[0]
    if N % BLOCK != 0 or K < BLOCK or K % BLOCK != 0:
        raise ValueError(f"w8a16 GEMM: K={K} and N={N} must be multiples of {BLOCK}")
    if w.shape[1] != K:
        raise ValueError(f"w8a16 GEMM: w shape {tuple(w.shape)} does not match K={K}")
    want_ws = (N, K // BLOCK)
    if tuple(ws.shape) != want_ws:
        raise ValueError(f"w8a16 GEMM: weight scale shape {tuple(ws.shape)} != expected {want_ws}")
    y = (w.contiguous().float().reshape(N, K // BLOCK, BLOCK) * ws.contiguous()[..., None]).reshape(N, K)
    return (x.contiguous().float() @ y.t()).to(dtype)


class W8A16Op:
    """Triton op wrapper for weight-only 128 x 128 block-int8 GEMM with bf16 / fp16 activations (zero activation
    quantization error, half the weight memory of bf16, capturable in CUDA graphs and torch.compile)."""

    def __init__(self, op, stages):
        self.op, self.stages = op, stages
        self.kernel = []
        self._build_lock = threading.Lock()
        self._build_error = []

    def stages_per_device(self):
        n = torch.cuda.device_count()
        return [self.stages(i) if callable(self.stages) else self.stages for i in range(n)]

    def _build(self):
        from torch.library import triton_op, wrap_triton
        kernel = _w8a16_kernel()
        stages = self.stages_per_device()

        @triton_op(f"basal::{self.op}", mutates_args=())
        def op(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            M, K = x.shape
            N = w.shape[0]
            c = torch.empty((M, N), dtype=dtype, device=x.device)
            if M:
                g = grid(M, N, W8A16_TILES)
                if torch.compiler.is_compiling():
                    wrap_triton(kernel)[g](x, w, ws, c, M, N, K, BLOCK_SZ=BLOCK,
                                           ALIGNED=aligned(K, N, W8A16_TILES),
                                           num_stages=stages[x.device.index], **W8A16_TILES)
                else:
                    with torch.cuda.device(x.device):
                        wrap_triton(kernel)[g](x, w, ws, c, M, N, K, BLOCK_SZ=BLOCK,
                                               ALIGNED=aligned(K, N, W8A16_TILES),
                                               num_stages=stages[x.device.index], **W8A16_TILES)
            return c

        return op

    def build(self):
        if torch.cuda.is_available() and not self.kernel:
            with self._build_lock:
                if self._build_error:
                    raise RuntimeError(
                        f"the {self.op} Triton kernel failed to build: {self._build_error[0]!r} (restart the server "
                        "once the cause is fixed)") from self._build_error[0]
                if not self.kernel:
                    try:
                        self.kernel.append(self._build())
                    except Exception as exc:
                        self._build_error.append(exc)
                        raise

    def gemm(self, x, w, ws, dtype):
        """x [M, K] (bf16/fp16/fp32) x (w [N, K] int8, ws [N/128, K/128] fp32)^T -> [M, N] in dtype."""
        if not x.is_cuda or x.dtype == torch.float32:
            return w8a16_reference(x, w, ws, dtype)
        if torch.cuda.is_available() and torch.cuda.get_device_capability(x.device) < (8, 0):
            # Turing (sm_75): no native bf16 tensor cores; dequant weight row-blocks into fp16 cuBLAS GEMM
            M, K = x.shape
            N = w.shape[0]
            comp = torch.float16 if x.dtype == torch.bfloat16 else x.dtype
            y = (w.contiguous().to(comp).reshape(N, K // BLOCK, BLOCK)
                 * ws.contiguous().to(comp)[..., None]).reshape(N, K)
            return torch.nn.functional.linear(x.contiguous().to(comp), y).to(dtype)
        self.build()
        return getattr(torch.ops.basal, self.op)(x.contiguous(), w.contiguous(), ws.contiguous(), dtype)

    def linear(self, x, w, ws, bias=None):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if bias is not None:
            y = (self.gemm(x2, w, ws, torch.float32) + bias.float()).to(x.dtype)
        else:
            y = self.gemm(x2, w, ws, x.dtype)
        return y.reshape(*shape[:-1], w.shape[0])


class BlockFormat:
    """One block-scaled format: values of `dtype` within +-qmax (rounded to the nearest integer, ties to even, when
    `rounded`; else saturated and cast), its GEMM the torch op basal::<op> with `stages` pipeline stages (an int, or a
    function of a CUDA device index, called for each device when the kernel is built)."""

    def __init__(self, op, dtype, qmax, rounded, stages):
        self.op, self.dtype, self.qmax, self.rounded, self.stages = op, dtype, qmax, rounded, stages
        self.kernel, self._act = [], []
        self._build_lock = threading.Lock()
        self._build_error = []

        def act_quant_ops(x):
            M, K = x.shape
            b = x.float().view(M, K // BLOCK, BLOCK)
            s = b.abs().amax(-1).clamp(min=1e-12) / qmax
            v = b / s[..., None]
            return (v.round() if rounded else v).clamp(-qmax, qmax).to(dtype).view(M, K), s
        self.act_quant_ops = act_quant_ops

    @torch.no_grad()
    def quantize(self, w):
        """[N, K] (bf16 / fp32) -> (values [N, K], fp32 scales [N / 128, K / 128]): each 128 x 128 block divided by its
        amax / qmax."""
        N, K = w.shape
        b = w.float().view(N // BLOCK, BLOCK, K // BLOCK, BLOCK)
        s = b.abs().amax((1, 3)).clamp(min=1e-12) / self.qmax
        v = b / s[:, None, :, None]
        q = (v.round() if self.rounded else v).clamp(-self.qmax, self.qmax).to(self.dtype).view(N, K)
        # (row-major, as the GEMM reads it: a transposed weight kept its layout through the element-wise ops)
        return q.contiguous(), s.contiguous()

    def act_quant(self, x):
        """[M, K] -> (values [M, K], fp32 scales [M, K / 128]): each token's 128-feature tile by its own amax. Inside a
        compiled forward Inductor fuses it with what precedes it; elsewhere on CUDA one compiled kernel (any shape)."""
        if torch.compiler.is_compiling() or not x.is_cuda:
            return self.act_quant_ops(x)
        if not self._act:  # (untimed: nothing Inductor would time at a first launch, engine.compile_untimed)
            from .engine import compile_untimed
            self._act.append(compile_untimed(self.act_quant_ops, dynamic=True))
        return self._act[0](x)

    def _build(self):
        from torch.library import triton_op, wrap_triton
        kernel, integer = _kernel(), not self.dtype.is_floating_point
        stages = self.stages_per_device()

        @triton_op(f"basal::{self.op}", mutates_args=())
        def op(q: torch.Tensor, s: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            M, K = q.shape
            N = w.shape[0]
            c = torch.empty((M, N), dtype=dtype, device=q.device)
            if M:
                if torch.compiler.is_compiling():
                    wrap_triton(kernel)[grid(M, N)](q, s, w, ws, c, M, N, K, BK=BLOCK, INT=integer,
                                                    ALIGNED=aligned(K, N), num_stages=stages[q.device.index], **TILES)
                else:
                    with torch.cuda.device(q.device):
                        wrap_triton(kernel)[grid(M, N)](q, s, w, ws, c, M, N, K, BK=BLOCK, INT=integer,
                                                        ALIGNED=aligned(K, N), num_stages=stages[q.device.index],
                                                        **TILES)
            return c

        return op

    def stages_per_device(self):
        """The GEMM's pipeline stages for each CUDA device index: a callable `stages` takes the device (int8's follow
        each GPU's shared memory), so on a host with mixed GPUs a layer on another GPU than the current one gets its own
        GPU's stages, not the current device's."""
        n = torch.cuda.device_count()
        return [self.stages(i) if callable(self.stages) else self.stages for i in range(n)]

    def build(self):
        """The Triton kernel as the op basal::<op>, built once (before any layer is compiled; CUDA only)."""
        if torch.cuda.is_available() and not self.kernel:
            with self._build_lock:
                if self._build_error:
                    raise RuntimeError(
                        f"the {self.op} Triton kernel failed to build: {self._build_error[0]!r} (restart the server "
                        "once the cause is fixed)") from self._build_error[0]
                if not self.kernel:
                    try:
                        self.kernel.append(self._build())
                    except Exception as exc:
                        self._build_error.append(exc)
                        raise

    def gemm(self, q, s, w, ws, dtype):
        """(q, s) [M, K] x (w, ws) [N, K]^T -> [M, N] in dtype."""
        if not q.is_cuda:
            return reference(q, s, w, ws, dtype)
        if not self.dtype.is_floating_point and torch.cuda.is_available() and torch.cuda.get_device_capability(q.device) < (8, 0):
            # Turing (sm_75): Triton int8 tensor-core MMA requires sm_80+; keep weights compact in int8 on VRAM
            # and dequantize per layer on the fly into fp16/dtype cuBLAS GEMM (same block-int8 maths).
            _check_gemm(q, s, w, ws, require_k_aligned=True)
            M, K = q.shape
            N = w.shape[0]
            comp = torch.float16 if dtype == torch.bfloat16 else dtype
            x = (q.contiguous().to(comp).reshape(M, K // BLOCK, BLOCK) * s.contiguous().to(comp)[..., None]).reshape(M, K)
            y = (w.contiguous().to(comp).reshape(N // BLOCK, BLOCK, K // BLOCK, BLOCK)
                 * ws.contiguous().to(comp)[:, None, :, None]).reshape(N, K)
            return torch.nn.functional.linear(x, y).to(dtype)
        _check_gemm(q, s, w, ws)
        self.build()
        # The kernel reads row r of each operand at r * K (and of the scales at r * K / 128): a transposed or sliced one
        # (act_quant keeps its input's layout) is copied into that layout first; a row-major one passes as it is.
        return getattr(torch.ops.basal, self.op)(q.contiguous(), s.contiguous(), w.contiguous(), ws.contiguous(), dtype)

    def linear(self, x, w, ws, bias=None):
        """x [..., K] through a block-scaled weight of this format -> [..., N] in x's dtype: act_quant + gemm, the
        bias."""
        shape = x.shape
        q, s = self.act_quant(x.reshape(-1, shape[-1]))
        if bias is not None:
            y = (self.gemm(q, s, w, ws, torch.float32) + bias.float()).to(x.dtype)
        else:
            y = self.gemm(q, s, w, ws, x.dtype)
        return y.reshape(*shape[:-1], w.shape[0])


class BlockLinear(torch.nn.Module):
    """A linear layer with a block-scaled weight of a format (the subclass's FORMAT) and an optional bias; part(o, n)
    is a view of output rows o..o + n (multiples of 128): the projections of a merged weight stay modules of their own.
    forward: the subclass's module-level linear (lean.linear runs the same parameters in compiled layers)."""

    FORMAT = None

    def __init__(self, weight, scale, bias=None):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        self.register_buffer("bias", None if bias is None else bias.detach())
        self.out_features, self.in_features = weight.shape

    @classmethod
    def of(cls, lin):
        """The block-scaled version of a torch.nn.Linear (the bf16 weight is not kept)."""
        q, s = cls.FORMAT.quantize(lin.weight.detach())
        return cls(q, s, None if lin.bias is None else lin.bias.detach())

    def part(self, o, n):
        """A view of output rows o .. o + n (a merged weight's projection): whole 128-row blocks only, since each
        block of rows has its own scales (a part off the blocks would read another block's)."""
        if o % BLOCK or n % BLOCK:
            raise ValueError(f"a part of a block-quantised weight starts and ends on its {BLOCK}-row blocks, got "
                             f"rows {o} .. {o + n}")
        if o < 0 or n < 0 or o + n > self.out_features:
            raise ValueError(f"BlockLinear.part rows {o} .. {o + n} out of range for out_features={self.out_features}")
        return type(self)(self.weight[o: o + n], self.weight_scale[o // BLOCK: (o + n) // BLOCK],
                          None if self.bias is None else self.bias[o: o + n])

    def forward(self, x):
        return self.FORMAT.linear(x, self.weight, self.weight_scale, self.bias)
