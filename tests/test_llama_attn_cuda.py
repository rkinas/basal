"""GPU parity of the Llama / Bielik attention (basal/llama_attn.py): the plain Triton kernel and the split-KV readout
kernel against llama_attn.reference (exact softmax attention over visible()), for the row kinds LlamaGraph passes:
plain causal, two-way / prefix-bidirectional, compact varlen, flat SOAM (with and without two-way units) and pass-2
tree rows, as full rows and as readout rows. Key lengths 512 to 8192, GQA groups 1 / 4 / 6 / 8, head sizes 64 / 128,
bf16. Every call also checks which of the two ops ran. Skipped without a CUDA GPU."""
import numpy as np
import pytest
import torch

from basal import llama_attn
from basal.engine import GraphBackend, _Rows
from basal.llama_graph import flat_plan

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")

DEV = "cuda"
HKV = 2  # key / value heads (Bielik 1.5B / 4.5B); query heads = HKV * group
LENGTHS = (512, 1024, 2048, 4096, 4200)  # 4200: above 4096 and not a multiple of the key tiles
PLAIN = ("plain", None)
# attention()'s split-KV rule for a readout of <= 32 rows: from 1024 keys, 8 splits below 4096 keys, 16 from 4096
SPLIT = {512: PLAIN, 1023: PLAIN, 1024: ("splitk", 8), 2048: ("splitk", 8), 4095: ("splitk", 8),
         4096: ("splitk", 16), 4200: ("splitk", 16), 8192: ("splitk", 16)}
# P is rounded to bf16 before the PV product and the output to bf16 (each <= 2^-8 of |v| or |o|); the fp32 reference
# has neither: 2.5e-2 absolute as in test_varloop_cuda_triton's attention tests, 1e-2 relative for outputs above 1
ATOL, RTOL = 2.5e-2, 1e-2


@pytest.fixture
def ops(monkeypatch):
    """The ops attention() runs, in order: ("plain", None) or ("splitk", nsplits)."""
    llama_attn.prepare()
    calls = []
    plain, split = torch.ops.basal.llama_attn, torch.ops.basal.llama_attn_splitk

    def spy_plain(*a, **kw):
        calls.append(PLAIN)
        return plain(*a, **kw)

    def spy_split(*a, **kw):
        calls.append(("splitk", a[-1]))
        return split(*a, **kw)

    monkeypatch.setattr(torch.ops.basal, "llama_attn", spy_plain)
    monkeypatch.setattr(torch.ops.basal, "llama_attn_splitk", spy_split)
    return calls


def _nhd(B, L, H, D):
    """[B, H, L, D] views of [B, L, H, D] bf16 tensors, the layout LlamaGraph passes (16-aligned strides, zero-copy)."""
    return torch.randn(B, L, H, D, device=DEV, dtype=torch.bfloat16).transpose(1, 2)


def _reference(q, k, v, scale, qi=None, pr=None, start=None, sb=None, anc=None, nr=None, se=None, tw=None):
    """What attention() returns off CUDA (llama_attn.reference, flat rows without pr), in fp32 on the same values."""
    nr = k.shape[2] if nr is None else nr
    meta = dict(qi=qi, start=start, se=se, tw=tw) if se is not None else dict(
        qi=qi, pr=pr, start=start, sb=sb, anc=anc, nr=nr, tw=tw)
    return llama_attn.reference(q.float(), k.float(), v.float(), scale, **meta)


def _check(ops, want, q, k, v, splitk=False, **meta):
    """attention() runs the op `want` and equals the reference."""
    D = q.shape[-1]
    ops.clear()
    got = llama_attn.attention(q, k, v, scale=D ** -0.5, splitk=splitk, **meta)
    assert ops == [want]
    assert got.shape == (q.shape[0], q.shape[2], q.shape[1], D) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), _reference(q, k, v, D ** -0.5, **meta), atol=ATOL, rtol=RTOL)


def _positions(B, R, n, seed):
    """[B, R] readout positions in [0, n): the last and the first token, the others at random, in random order."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(B):
        fixed = torch.tensor([n - 1, 0][:R])
        rest = torch.randperm(n - 2, generator=g)[: R - len(fixed)] + 1
        p = torch.cat([fixed, rest])
        rows.append(p[torch.randperm(R, generator=g)])
    return torch.stack(rows).to(DEV)


def _tokens(rng, n, first=None):
    t = rng.integers(3, 900, n).tolist()
    if first is not None:
        t[0] = first
    return t


def _trie(rng, root, mid, tails):
    """Prompts of one prefix trie, as test_llama_graph builds them: a root, a middle block shared by the first two
    tails, the third tail straight off the root (distinct first tokens keep the blocks apart)."""
    r, m = _tokens(rng, root), _tokens(rng, mid, 1000)
    a, b, c = (_tokens(rng, n, 1100 + j) for j, n in enumerate(tails))
    return [r + m + a, r + m + b, r + c]


def _flat(Lk, two_way):
    """One flat SOAM row of Lk tokens (LlamaGraph.forward_flat, metadata from flat_plan): a three-prompt trie, a single
    prompt, a prompt read two-way and a trie whose prefix is read both ways (with two_way; else both causal), then
    padding. -> (meta, readout positions [R])."""
    rng = np.random.default_rng(Lk)
    n = Lk // 20
    trie = _Rows(GraphBackend._pack(_trie(rng, 8 * n, n, (n, n // 2 + 1, n // 3 + 1))))
    single = _Rows(GraphBackend._pack([_tokens(rng, 3 * n)]))
    whole = _Rows(GraphBackend._pack([_tokens(rng, 2 * n)]))
    pre = _tokens(rng, 2 * n)
    prefixed = _Rows(GraphBackend._pack([pre + _tokens(rng, n // 2 + 1, 1200), pre + _tokens(rng, n // 4 + 1, 1201)],
                                        cut=len(pre)))
    if two_way:
        whole.two_way, prefixed.bidir = True, len(pre)
    host, _ = flat_plan([trie, single, whole, prefixed], [0, 1, 2, 3], pad_id=0, T=Lk, has_tw=two_way)
    t = [torch.from_numpy(a).to(DEV) for a in host]
    meta = dict(start=t[2], pr=t[3], se=t[4])
    if two_way:
        meta["tw"] = t[6]
    return meta, t[5]


_STUB = type("Stub", (), {"_to_dev": staticmethod(torch.as_tensor),
                          "_ancestors": staticmethod(GraphBackend._ancestors)})()


def _tree(Lk):
    """Pass-2 rows over cached root keys (LlamaGraph.forward_suffix), the TreeMask from GraphBackend._tree_mask as
    test_llama_graph builds it: two rows of nr = Lk - S root keys (the second row's root shorter: its last cached keys
    are padding) and up to S branch tokens (the second row's fewer: padding blocks). -> (S, meta, readouts per row)."""
    rng = np.random.default_rng(Lk + 1)
    S = Lk // 8
    nr = Lk - S
    segs, pars, roots, ros = [], [], [], []
    for root, sfx in ((nr, S), (nr - Lk // 16, S - 9)):
        m = sfx // 4
        pk = GraphBackend._pack(_trie(rng, root, m, (m, m, sfx - 3 * m)))
        P = pk[2].index(1)
        segs.append([x - 1 for x in pk[2][P:]])
        pars.append([-1 if p <= 0 else p - 1 for p in pk[4][1:]])
        roots.append(P)
        ros.append([i - P for i in pk[3]])
    seg = np.full((2, S), -1, dtype=np.int64)
    for b, s in enumerate(segs):
        seg[b, : len(s)] = s
    tm = GraphBackend._tree_mask(_STUB, seg, pars, roots, S)
    meta = dict(nr=nr, pr=tm.pr.to(DEV), sb=tm.s.to(DEV), anc=tm.anc.to(DEV))
    return S, meta, [torch.tensor(r) for r in ros], [len(s) for s in segs]


def _rows_of(kind, Lk):
    """-> (B, query rows Mq, metadata, readout positions [B, R]) of one row kind over Lk keys."""
    if kind == "two_way":  # LlamaGraph.forward's tw = twl + 1: prefix-bidirectional, wholly two-way, causal (tw 0)
        return 3, Lk, dict(tw=torch.tensor([Lk // 3 + 5, Lk, 0], device=DEV)), _positions(3, 32, Lk, Lk)
    if kind == "varlen":  # LlamaGraph.forward_compact: three prompts back to back, start = each token's prompt start
        cu = torch.tensor([0, Lk * 3 // 10, Lk * 3 // 4, Lk], device=DEV)
        start = cu[torch.bucketize(torch.arange(Lk, device=DEV), cu[1:], right=True)].long()
        ro = torch.cat([cu[1:] - 1, _positions(1, 29, Lk, Lk)[0]])
        return 1, Lk, dict(start=start), ro[None]
    if kind in ("flat", "flat_two_way"):
        meta, ro = _flat(Lk, kind == "flat_two_way")
        return 1, Lk, meta, torch.cat([ro, _positions(1, 32 - len(ro), Lk, Lk)[0]])[None]
    S, meta, ros, lens = _tree(Lk)
    ro = [torch.cat([r.to(DEV), _positions(1, 16 - len(r), n, Lk + b)[0]]) for b, (r, n) in enumerate(zip(ros, lens))]
    return 2, S, meta, torch.stack(ro)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("group", [1, 4, 6, 8])
@pytest.mark.parametrize("Lk", LENGTHS)
def test_plain_causal_rows(ops, Lk, group, D):
    """Full causal rows (single prompts, pass-1 roots): the plain kernel, every GQA group and head size."""
    torch.manual_seed(Lk + 10 * group + D)
    q, k, v = _nhd(2, Lk, HKV * group, D), _nhd(2, Lk, HKV, D), _nhd(2, Lk, HKV, D)
    _check(ops, PLAIN, q, k, v)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("group", [1, 4, 6, 8])
@pytest.mark.parametrize("Lk", [512, 4200])
def test_readout_rows_every_gqa_group_and_head_size(ops, Lk, group, D):
    """32 readout rows (splitk=True, as LlamaGraph's last layer asks): the plain readout kernel at 512 keys, the
    split-KV kernel at 4200; the head tiles HP = 1 / 4 / 2 / 8 of the four groups."""
    torch.manual_seed(Lk + 10 * group + D)
    q, k, v = _nhd(2, 32, HKV * group, D), _nhd(2, Lk, HKV, D), _nhd(2, Lk, HKV, D)
    _check(ops, SPLIT[Lk], q, k, v, splitk=True, qi=_positions(2, 32, Lk, Lk))


@pytest.mark.parametrize("splitk", [False, True])
@pytest.mark.parametrize("R", [1, 2, 32])
@pytest.mark.parametrize("Lk", LENGTHS)
def test_readout_rows_every_length_and_row_count(ops, Lk, R, splitk):
    """R readout rows over Lk keys with Bielik 1.5B's heads (12 query / 2 key heads, GQA 6): the split-KV kernel
    where attention() takes it (8 or 16 splits), the plain kernel otherwise and with splitk=False."""
    torch.manual_seed(Lk + R)
    q, k, v = _nhd(2, R, 12, 128), _nhd(2, Lk, HKV, 128), _nhd(2, Lk, HKV, 128)
    _check(ops, SPLIT[Lk] if splitk else PLAIN, q, k, v, splitk=splitk, qi=_positions(2, R, Lk, Lk + R))


@pytest.mark.parametrize("readout", [False, True])
@pytest.mark.parametrize("kind", ["two_way", "varlen", "flat", "flat_two_way", "tree"])
@pytest.mark.parametrize("Lk", [512, 1024, 4200])
def test_every_row_kind(ops, Lk, kind, readout):
    """Each metadata kind as full rows (plain kernel) and as readout rows (split-KV from 1024 keys; tree rows take the
    plain kernel, forward_suffix asks for no split), with Bielik 1.5B's heads (GQA 6, head size 128)."""
    torch.manual_seed(Lk + len(kind))
    B, Mq, meta, ro = _rows_of(kind, Lk)
    k, v = _nhd(B, Lk, HKV, 128), _nhd(B, Lk, HKV, 128)
    if not readout:
        _check(ops, PLAIN, _nhd(B, Mq, 12, 128), k, v, **meta)
        return
    split = kind != "tree"
    _check(ops, SPLIT[Lk] if split else PLAIN, _nhd(B, ro.shape[1], 12, 128), k, v, splitk=split, qi=ro, **meta)


@pytest.mark.parametrize("Lk, R", [(1024, 1), (4095, 32), (4096, 2), (8192, 32)])
def test_a_long_readout_takes_the_split_kv_kernel(ops, Lk, R):
    """A readout of at most 32 rows over 1024 keys or more runs llama_attn_splitk (8 splits below 4096 keys, 16 from
    4096), and its result is the reference's."""
    torch.manual_seed(Lk)
    q, k, v = _nhd(2, R, 12, 128), _nhd(2, Lk, HKV, 128), _nhd(2, Lk, HKV, 128)
    _check(ops, SPLIT[Lk], q, k, v, splitk=True, qi=_positions(2, R, Lk, Lk))
    assert ops[0][0] == "splitk"


@pytest.mark.parametrize("Lk, R", [(512, 1), (1023, 32), (2048, 33)])
def test_short_or_wide_readouts_take_the_plain_kernel(ops, Lk, R):
    """Below 1024 keys or above 32 readout rows the plain kernel runs, splitk=True or not."""
    torch.manual_seed(Lk)
    q, k, v = _nhd(2, R, 12, 128), _nhd(2, Lk, HKV, 128), _nhd(2, Lk, HKV, 128)
    _check(ops, PLAIN, q, k, v, splitk=True, qi=_positions(2, R, Lk, Lk))


def test_full_rows_and_tree_readouts_never_split(ops):
    """splitk=True does not apply to full rows (no readout positions) or to pass-2 tree readouts, however long."""
    torch.manual_seed(0)
    k, v = _nhd(2, 4200, HKV, 128), _nhd(2, 4200, HKV, 128)
    _check(ops, PLAIN, _nhd(2, 4200, 12, 128), k, v, splitk=True)
    B, _, meta, ro = _rows_of("tree", 4200)
    _check(ops, PLAIN, _nhd(B, ro.shape[1], 12, 128), k, v, splitk=True, qi=ro, **meta)


def test_a_head_size_the_kernels_cannot_tile_is_refused_by_name():
    """Head sizes 48 / 80 / 96 / 112 passed the old check (a multiple of 16 up to 128) and failed to compile in Triton
    (tl.arange needs a power of two); they are refused with the option to use instead."""
    q = torch.zeros((1, 2, 4, 96), dtype=torch.bfloat16, device=DEV)
    with pytest.raises(ValueError, match="--llama-graph off"):
        llama_attn.attention(q, q[:, :1], q[:, :1])


@pytest.mark.parametrize("fn", ["qkv_rope", "kv_rope", "q_rope"])
def test_rope_kernels_take_a_table_shared_by_the_rows(fn):
    """cos / sin of [1, L, D] (one table for every row, as the reference broadcasts it) with B > 1 rows: the kernels
    read one table row per token and read past a [1, L, D] table; the wrappers expand it now, and a full [B, L, D]
    table goes through unchanged."""
    from basal import llama_kernels as lk
    torch.manual_seed(0)
    B, L, H, Hkv, D = 3, 7, 4, 2, 64
    width = {"qkv_rope": (H + 2 * Hkv) * D, "kv_rope": 2 * Hkv * D, "q_rope": H * D}[fn]
    x = torch.randn((B, L, width), dtype=torch.bfloat16, device=DEV)
    f = torch.randn((1, L, D // 2), device=DEV)
    ang = torch.cat([f, f], -1)  # (as a Llama table: both halves of a row the same, which the kernels rely on)
    cos, sin = ang.cos().bfloat16(), ang.sin().bfloat16()
    args = {"qkv_rope": (H, Hkv, D), "kv_rope": (Hkv, D), "q_rope": (H, D)}[fn]
    got = getattr(lk, fn)(x, cos, sin, *args)
    want = getattr(lk, fn)(x.cpu(), cos.cpu(), sin.cpu(), *args)  # (the reference broadcasts)
    full = getattr(lk, fn)(x, cos.expand(B, L, D).contiguous(), sin.expand(B, L, D).contiguous(), *args)
    for g, w, f in zip(*(t if isinstance(t, tuple) else (t,) for t in (got, want, full))):
        assert torch.allclose(g.float().cpu(), w.float(), atol=2e-2), (g.float().cpu() - w.float()).abs().max()
        assert torch.equal(g, f)


@pytest.mark.parametrize("readout", [False, True])
def test_flat_rows_keep_a_groups_other_roots_apart(ops, readout):
    """A group whose prompts begin with different tokens packs to a trie of several roots: the kernel read the first
    root's block as every later token's prefix without the subtree check, so the second root's prompt saw the first
    one's tokens. flat_plan gives each root its own interval now, and the kernel equals the reference."""
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    root = _tokens(rng, 300, 1300)
    grp = [root + _tokens(rng, 200, 1400), root + _tokens(rng, 150, 1401), _tokens(rng, 400, 1301),
           _tokens(rng, 250, 1302)]
    pk = _Rows(GraphBackend._pack(grp))
    Lk = len(pk[0]) + 7
    host, _ = flat_plan([pk], [0], pad_id=0, T=Lk)
    t = [torch.from_numpy(a).to(DEV) for a in host]
    meta = dict(start=t[2], pr=t[3], se=t[4])
    k, v = _nhd(1, Lk, HKV, 128), _nhd(1, Lk, HKV, 128)
    if not readout:
        _check(ops, PLAIN, _nhd(1, Lk, 12, 128), k, v, **meta)
        return
    ro = torch.cat([t[5], _positions(1, 32 - len(t[5]), Lk, 5)[0]])[None]
    _check(ops, SPLIT[1024], _nhd(1, ro.shape[1], 12, 128), k, v, splitk=True, qi=ro, **meta)


def test_key_value_offsets_past_2_31():
    """The kernels take each stride / 16, which arrives as int32 below 2^31, and multiplied it by 16 in int32: a
    batch stride of 2^31 elements (keys / values in a view of a buffer that large) wrapped to -2^31 and the second
    row read before the buffer. The offsets are int64 now: the view reads the same numbers as a contiguous copy."""
    free, _ = torch.cuda.mem_get_info()
    B, Hkv, H, L, D = 2, 2, 8, 64, 128
    need = (2 ** 31 + Hkv * L * D) * 2
    if free < need + (1 << 30):
        pytest.skip(f"needs {need / 2 ** 30:.1f} GiB free on the GPU")
    flat = torch.empty(2 ** 31 + Hkv * L * D, device=DEV, dtype=torch.bfloat16)
    k = flat.as_strided((B, Hkv, L, D), (2 ** 31, L * D, D, 1))
    k.copy_(torch.randn(B, Hkv, L, D, device=DEV, dtype=torch.bfloat16))
    q = _nhd(B, L, H, D)
    got = llama_attn.attention(q, k, k, scale=D ** -0.5)
    want = llama_attn.attention(q, k.contiguous(), k.contiguous(), scale=D ** -0.5)
    assert torch.equal(got, want)
    del flat, k
