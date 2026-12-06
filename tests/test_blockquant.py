"""One block-quantisation core (basal/blockquant.py): --mode fp8 --fp8-scaling block and --mode int8 are two formats of
it (one Triton GEMM, one layer class, one launch rule), the graph engines merge their projections with one helper, and
NVFP4's rounding is derived from one e2m1 table that its activation kernel follows too. No GPU needed, but for the
GEMM's reading of transposed operands (skipped without CUDA)."""
import inspect
import re

import pytest
import torch

from basal import blockquant, fp8block, gdn_graph, gemma4_graph, int8block, lean, nvfp4


@pytest.mark.parametrize("mod, cls, dtype, qmax", [(fp8block, fp8block.BlockFP8Linear, torch.float8_e4m3fn, 448.0),
                                                    (int8block, int8block.Int8BlockLinear, torch.int8, 127.0)])
def test_fp8_and_int8_are_formats_of_one_core(mod, cls, dtype, qmax):
    f = mod.FORMAT
    assert isinstance(f, blockquant.BlockFormat) and (f.dtype, f.qmax, f.rounded) == (dtype, qmax, dtype == torch.int8)
    assert mod.quantize.__self__ is f and mod.act_quant.__self__ is f and mod.gemm.__self__ is f
    assert issubclass(cls, blockquant.BlockLinear) and cls.FORMAT is f
    torch.manual_seed(0)
    lin = torch.nn.Linear(256, 384, bias=True)
    m = cls.of(lin)
    assert m.weight.dtype == dtype and m.weight_scale.shape == (3, 2)
    part = m.part(128, 256)
    assert type(part) is cls and torch.equal(part.weight.float(), m.weight[128:].float())
    x = torch.randn(5, 256)
    p = lean._params(m)  # a compiled layer runs the same parameters through the same GEMM
    assert len(p) == 3 and torch.equal(lean.linear(x, p), m(x))
    assert (m(x) - lin(x)).norm() / lin(x).norm() < 0.05


def test_one_gemm_kernel_for_both_formats():
    """The int8 kernel was a copy of the FP8 one but for the product of a slice: one kernel source now, the product
    chosen by a compile-time flag; both ops launch with the same tiles through one grid rule."""
    src = inspect.getsource(blockquant._kernel)
    assert src.count("tl.dot(") == 2 and "if INT:" in src
    assert "def kernel" not in inspect.getsource(fp8block) and "def kernel" not in inspect.getsource(int8block)
    assert fp8block.CONFIG == dict(blockquant.TILES, num_stages=4) and int8block.CONFIG == blockquant.TILES
    assert fp8block.grid is int8block.grid is blockquant.grid


def test_the_block_gemm_addresses_rows_as_multiples_of_the_tiles_only_where_they_divide():
    """The kernel's ALIGNED path takes the row strides as (K // 128) * 128 and (N // BN) * BN, which are K and N only
    where the tiles divide them: the launch passes it from aligned(), and any other K or N keeps the strides as they
    are."""
    assert blockquant.aligned(5376, 16384) and blockquant.aligned(21504, 5376) and blockquant.aligned(128, 128)
    assert not blockquant.aligned(320, 256) and not blockquant.aligned(256, 192) and not blockquant.aligned(64, 128)
    src = inspect.getsource(blockquant.BlockFormat._build)
    assert "ALIGNED=aligned(K, N)" in src


def test_fuse_makes_the_layers_views_of_one_weight():
    torch.manual_seed(0)
    mods = [torch.nn.Linear(16, n, bias=False) for n in (8, 4, 4)]
    before = [m.weight.detach().clone() for m in mods]
    w, sizes = blockquant.fuse(mods)
    assert sizes == [8, 4, 4] and torch.equal(w, torch.cat(before))
    for m, b in zip(mods, before):
        assert torch.equal(m.weight, b) and m.weight.untyped_storage().data_ptr() == w.untyped_storage().data_ptr()
    lin, sizes = gemma4_graph.Gemma4Graph._fuse([torch.nn.Linear(16, 8, bias=False), torch.nn.Linear(16, 8, bias=False)])
    assert sizes == [8, 8] and lin.weight.shape == (16, 16)
    assert not hasattr(gdn_graph, "_merged")  # (the Qwen3.5 engine's copy of it)


def test_e2m1_rounding_comes_from_one_table():
    """The cuts are the midpoints of the e2m1 table with ties to the even code; _codes rounds every value (exact
    midpoints included) to the nearest table value, ties to even, as an argmin over the table does."""
    assert nvfp4.FP4_MAX == nvfp4.E2M1[-1] == 6.0
    assert [t for t, _ in nvfp4.CUTS] == [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    mids = torch.tensor([t for t, _ in nvfp4.CUTS])
    u = torch.cat([torch.linspace(-7, 7, 20001), mids, -mids, torch.tensor([0.0, -0.0, 6.0, 100.0])])
    table = torch.tensor(nvfp4.E2M1)
    d = (u.abs()[:, None] - table[None]).abs()
    best = d.min(-1, keepdim=True).values
    near = (d == best) & ((torch.arange(8)[None] % 2 == 0) | ((d == best).sum(-1, keepdim=True) == 1))
    want = torch.where(u < 0, -table[near.int().argmax(-1)], table[near.int().argmax(-1)])
    got = nvfp4._values(nvfp4._codes(u))
    assert torch.equal(got.abs(), want.abs()) and torch.equal(got[got != 0] < 0, u[got != 0] < 0)


def test_the_activation_kernel_rounds_with_the_same_cuts():
    """The Triton activation quantiser writes the cuts out (a kernel cannot loop over a Python table): they must be the
    table's, comparison by comparison, and its block scale divides by the table's largest value."""
    src = inspect.getsource(nvfp4._build)
    got = re.findall(r"\(a (>=?) ([0-9.]+)\)\.to\(tl\.int32\)", src)
    assert [(op, float(t)) for op, t in got] == [(">=" if odd else ">", t) for t, odd in nvfp4.CUTS]
    assert f"div_rn(amax, {nvfp4.FP4_MAX})" in src


@pytest.mark.parametrize("mod", [fp8block, int8block])
def test_a_transposed_operand_reaches_the_gemm_as_its_values(mod):
    """The quantizers keep their input's layout through the element-wise ops: a transposed [3, 128] activation gave
    values of stride (1, 3) (the review's case; [3, 256] here), while the kernel reads row r at r * K, so it would have read other values. The weights
    come out of quantize row-major now (packed once), and gemm copies any other operand into the kernel's layout (the
    CUDA test below); the values are those of a row-major input either way."""
    f = mod.FORMAT
    torch.manual_seed(0)
    x = torch.randn(256, 3).t()  # [3, 256], stride (1, 3)
    q, s = f.act_quant_ops(x)
    assert q.stride() == (1, 3)
    kernel_rows = torch.as_strided(q, q.shape, (q.shape[1], 1), q.storage_offset())  # the kernel's r * K + k
    assert not torch.equal(kernel_rows.float(), q.float())
    qc, sc = f.act_quant_ops(x.contiguous())
    assert torch.equal(q.float(), qc.float()) and torch.equal(s, sc)
    w = torch.randn(256, 384).t() / 32  # [384, 256], stride (1, 384)
    wq, ws = f.quantize(w)
    wc, wsc = f.quantize(w.contiguous())
    assert wq.is_contiguous() and torch.equal(wq.float(), wc.float()) and torch.equal(ws, wsc)
    assert torch.equal(f.gemm(q, s, wq, ws, torch.float32), f.gemm(qc, sc, wc, wsc, torch.float32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("mod", [fp8block, int8block])
def test_the_gemm_reads_transposed_operands_as_row_major_ones_cuda(mod):
    """The Triton GEMM on transposed activations, transposed weights and transposed scales: bit for bit the result of
    the row-major operands (the contiguous control, itself the reference maths within the MMA's rounding)."""
    from basal.engine import fp8_refused
    why = fp8_refused() if mod is fp8block else int8block.int8_refused()
    if why:
        pytest.skip(why)
    f = mod.FORMAT
    torch.manual_seed(0)
    x = torch.randn(256, 77, device="cuda", dtype=torch.bfloat16).t()  # [77, 256], stride (1, 77)
    q, s = f.act_quant(x)  # (whatever layout the compiled quantizer gives)
    qc, sc = f.act_quant(x.contiguous())
    wc, wsc = f.quantize(torch.randn(384, 256, device="cuda") / 32)
    control = f.gemm(qc, sc, wc, wsc, torch.float32)
    assert torch.allclose(control, blockquant.reference(qc, sc, wc, wsc, torch.float32), rtol=2e-3, atol=2e-3)

    def transposed(t):
        return t.t().contiguous().t()  # the same values, column-major
    assert not transposed(qc).is_contiguous() and not transposed(wc).is_contiguous()
    assert torch.equal(f.gemm(q, s, wc, wsc, torch.float32), control)
    assert torch.equal(f.gemm(transposed(qc), sc, wc, wsc, torch.float32), control)
    assert torch.equal(f.gemm(qc, sc, transposed(wc), wsc, torch.float32), control)
    assert torch.equal(f.gemm(transposed(qc), transposed(sc), transposed(wc), transposed(wsc), torch.float32), control)


@pytest.mark.parametrize("fmt", ["int8block", "fp8block"])
def test_a_part_off_the_128_row_blocks_is_refused(fmt):
    """BlockLinear.part(o, n) takes the scale rows o // 128 .. (o + n) // 128: a part that does not start and end on a
    block read another block's scales. It is refused by name; parts on the blocks are views as before."""
    import importlib
    mod = importlib.import_module(f"basal.{fmt}")
    cls = mod.Int8BlockLinear if fmt == "int8block" else mod.BlockFP8Linear
    blk = cls.of(torch.nn.Linear(128, 256, bias=False))
    with pytest.raises(ValueError, match="128-row blocks"):
        blk.part(64, 128)
    p = blk.part(128, 128)
    assert p.weight.data_ptr() == blk.weight[128:].data_ptr() and p.weight_scale.shape[0] == 1
