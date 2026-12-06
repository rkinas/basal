"""WorkSet v2 (basal-cortex 1.0's second pass over a prompt of more than 512 tokens) selects the same tokens for a row
alone, right-padded, and batched with rows of other lengths, so its pass count and its answer do not depend on the
padding or on its batch mates; an unpadded row selects what it selected before.

The fixture is a dense, two-way tiny Gemma 4 looped model with a V6 controller and a core gate that sends every row
to the second pass. Its rows of 540 and 632 tokens reproduced the defect: alone the first row's answer was code 20
(0.504552), beside the 632-token row code 121 (code 20 at 0.499159), one selected token exchanged."""
from __future__ import annotations

import copy
import threading

import pytest
import torch
import torch.nn.functional as F

from basal import v6v7_ext as v67
from basal import varloop as vl
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

LIDS = [20, 121]


@pytest.fixture(scope="module")
def cortex_dense(tmp_path_factory):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path_factory.mktemp("ws"), n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False  # (WorkSet runs on dense models only)
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)  # P(pass 1 correct) = 0.047 < 0.88: every row takes pass 2
    return md, model


def _rows():
    g = torch.Generator().manual_seed(411)
    return [torch.randint(1, 100, (n,), generator=g).tolist() for n in (540, 632, 600, 900, 1400)]


def _batch(rows, width=None):
    """Right-padded ids, readouts at each row's last token and two-way limits there (as GraphBackend sends them)."""
    L = width or max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    last = torch.tensor([len(r) - 1 for r in rows])
    return ids, last[:, None], last


def _graph(md, model, T, **kw):
    return vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=T, merge=True, **kw)


class _Spy:
    """Records every working set selected (the indices of each row, per selection)."""

    def __init__(self, monkeypatch):
        self.calls = []
        real = v67.select_w_idx_from_sal

        def spy(*a, **k):
            out = real(*a, **k)
            self.calls.append(out[0].clone())
            return out
        monkeypatch.setattr(v67, "select_w_idx_from_sal", spy)

    def take(self):
        out, self.calls = self.calls, []
        return out


def _cases():
    """(subject, name, rows, width, the subject's row) for two subjects, each alone first: right-padded alone, beside a
    longer row (either order), and in a batch of three lengths. The 540-token row has equal scores across the cut of
    its first selection; the 900-token row, padded far, shows the normalisation of the later selection (three passes)."""
    r1, r2, r3, r4, r5 = _rows()
    return [
        (540, "alone", [r1], None, 0),
        (540, "right-padded", [r1], 632, 0),
        (540, "beside a longer row", [r1, r2], None, 0),
        (540, "after a longer row", [r2, r1], None, 1),
        (540, "three lengths", [r3, r1, r2], None, 1),
        (900, "alone", [r4], None, 0),
        (900, "right-padded", [r4], 1400, 0),
        (900, "beside a longer row", [r4, r5], None, 0),
        (900, "three lengths", [r5, r1, r4], None, 2),
    ]


@pytest.mark.parametrize("T", [2, 3])
def test_workset_row_independent_of_padding_and_batch_mates_with_exit(cortex_dense, monkeypatch, T):
    """forward_with_exit (the serving path: core gate, WorkSet, contrast step, pass-1 guard)."""
    md, model = cortex_dense
    g = _graph(md, model, T)
    assert g.rt_cfg.workset and g.exit_tau == 0.88 and not g._has_moe
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    spy = _Spy(monkeypatch)
    refs = {}
    for subject, name, rows, width, k in _cases():
        ids, ro, twl = _batch(rows, width)
        _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * len(rows), twl=twl)
        sel = [w[k] for w in spy.take()]  # all rows go deep, in order
        assert len(sel) == T - 1  # one selection per pass after the first
        got = (sel, p[k], int(passes[k]))
        ref = refs.setdefault(subject, got)
        name = f"{subject} tokens, {name}"
        for a, b in zip(ref[0], got[0]):
            assert torch.equal(a, b), f"{name}: {sorted(set(a.tolist()) ^ set(b.tolist()))} exchanged"
        assert got[2] == ref[2] == T, name
        assert int(got[1].argmax()) == int(ref[1].argmax()), name
        assert torch.allclose(got[1], ref[1], atol=1e-5, rtol=0), f"{name}: {got[1].tolist()} vs {ref[1].tolist()}"


@pytest.mark.parametrize("T", [2, 3])
def test_workset_row_independent_of_padding_and_batch_mates_fixed_passes(cortex_dense, monkeypatch, T):
    """forward (every row takes every pass: --varloop-exit-tau off without the pass-1 guard)."""
    md, model = cortex_dense
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    g = _graph(md, model, T, exit_tau="off")
    assert g.exit_tau is None and not g.needs_readout_for_guard
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    spy = _Spy(monkeypatch)
    refs = {}
    for subject, name, rows, width, k in _cases():
        ids, ro, twl = _batch(rows, width)
        h = g.forward(ids, ro=ro, twl=twl)[:, 0]
        sel = [w[k] for w in spy.take()]
        assert len(sel) == T - 1
        rw, ci, pm = readout.rows([LIDS] * len(rows))
        p = CodeReadout.probs_of(readout.logits(h, rw), ci, pm)[k]
        ref = refs.setdefault(subject, (sel, p))
        name = f"{subject} tokens, {name}"
        for a, b in zip(ref[0], sel):
            assert torch.equal(a, b), f"{name}: {sorted(set(a.tolist()) ^ set(b.tolist()))} exchanged"
        assert int(p.argmax()) == int(ref[1].argmax()), name
        assert torch.allclose(p, ref[1], atol=1e-5, rtol=0), f"{name}: {p.tolist()} vs {ref[1].tolist()}"


@pytest.mark.parametrize("T", [2, 3])
def test_short_row_beside_a_long_row_takes_all_its_tokens(cortex_dense, T):
    """A row of 512 tokens or fewer reads every token again alone (no working set). Beside a longer row, or padded past
    512, it takes the WorkSet path with all its tokens selected: the same maths through other kernels, so its answer
    agrees to rounding."""
    md, model = cortex_dense
    g = _graph(md, model, T)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    r1, r2 = _rows()[:2]
    short = r1[:300]
    ids, ro, twl = _batch([short])
    _, alone, passes = g.forward_with_exit(ids, ro, readout, [LIDS], twl=twl)
    assert g.last_exit_stats["mode"] == "core_gate" and int(passes[0]) == T
    for rows, width, k in (([short, r2], None, 0), ([short], 632, 0), ([r2, short], None, 1)):
        ids, ro, twl = _batch(rows, width)
        _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * len(rows), twl=twl)
        assert g.last_exit_stats["mode"] == "core_gate_workset" and int(passes[k]) == T
        assert torch.allclose(p[k], alone[0], atol=1e-5, rtol=0), f"{p[k].tolist()} vs {alone[0].tolist()}"


def test_workset_row_independent_of_batch_mates_in_graph_backend(cortex_dense):
    """The served answer of GraphBackend.run_shared, alone and in a request with a longer question."""
    from basal.engine import GraphBackend

    md, model = cortex_dense
    g = _graph(md, model, 2)
    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=False)
    be.model, be.varloop_graph, be.llama, be.gemma, be.llama_flat = model, g, None, None, False
    be.pb, be.stream, be.softcap, be.head = None, None, g.softcap, model.get_output_embeddings().weight.detach()
    be._v6v7_op, be.state_cache = True, None
    be.PLAIN_LENS, be.BATCHES, be.TOKEN_BUDGET, be.SHARE_SPLIT_ROOTS = (1024, 2048), (1, 2, 4), 1 << 20, False
    be.two_way = {"max_record": 1 << 20, "max_prompt": 1 << 20}
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()
    r1, r2 = _rows()[:2]
    alone = torch.tensor(be.run_shared([([r1], [LIDS])])[0][0])
    batched = torch.tensor(be.run_shared([([r1, r2], [LIDS, LIDS])])[0][0])
    assert int(alone.argmax()) == int(batched.argmax()) == 0  # code 20 (0.504552 alone)
    assert torch.allclose(alone, batched, atol=1e-5, rtol=0), f"{alone.tolist()} vs {batched.tolist()}"


# -- an unpadded row selects what it selected before -----------------------------------------------------------------
# The code before the fix, verbatim except for topk: CUDA's topk (the device WorkSet serves on) takes, among the
# scores equal to the k-th value, the first in index order (aten/src/ATen/native/cuda/TensorTopK.cu, gatherTopK and the
# multi-block gather: "we have to choose the first seen set"); _cuda_topk is that rule, written independently of the
# fix. CPU topk settles such ties arbitrarily, so on the CPU an unpadded row's selection changes where the k-th value
# is shared by tokens on both sides of the cut, and only there.

def _cuda_topk(x, k):
    kth = torch.sort(x, dim=-1, descending=True).values[:, k - 1: k]
    gt, eq = x > kth, x == kth
    take = gt | (eq & (eq.cumsum(-1) <= k - gt.sum(-1, keepdim=True)))
    return take.nonzero()[:, 1].view(x.shape[0], k)


def _prefix_score(q_last, k_last, ro=None, span_dilate=True, act_hi=None):
    B, Hq, Lq, D = q_last.shape
    Hkv = k_last.shape[1]
    grp = Hq // Hkv
    if ro is not None:
        ro_q = ro.clamp(0, Lq - 1)
        q_ro = q_last.gather(2, ro_q[:, None, :, None].expand(B, Hq, ro_q.shape[1], D))
    else:
        q_ro = q_last[:, :, -1:, :]
    q_grp = q_ro.view(B, Hkv, grp, q_ro.shape[2], D).float()
    sal = torch.einsum("bhgrd,bhld->bhgrl", q_grp, k_last.float()).amax(dim=(1, 2, 3))
    if span_dilate and sal.shape[1] >= 3:
        sal = F.max_pool1d(sal[:, None, :], kernel_size=3, stride=1, padding=1)[:, 0, :]
    return sal


def _prefix_zscore(sal, act_hi=None):
    return (sal - sal.mean(dim=-1, keepdim=True)) / sal.std(dim=-1, keepdim=True).clamp_min(1e-5)


def _prefix_select(sal, L, w_suffix, k_topk, ro=None, twl=None):
    B = sal.shape[0]
    dev = sal.device
    M_target = min(L, w_suffix + k_topk)
    ro_q = ro.clamp(0, L - 1) if ro is not None else torch.full((B, 1), L - 1, dtype=torch.long, device=dev)
    pos_all = torch.arange(L, device=dev)[None].expand(B, L)
    r_max = ro_q.amax(dim=1, keepdim=True)
    suf_lo = (r_max - w_suffix + 1).clamp(min=0)
    sal_boost = sal.clone()
    act_hi = r_max
    if twl is not None:
        act_hi = torch.maximum(act_hi, twl[:, None].clamp(max=L - 1))
    sal_boost = sal_boost.masked_fill(pos_all > act_hi, -1e30)
    sal_boost = sal_boost.masked_fill((pos_all >= suf_lo) & (pos_all <= r_max), 1e30)
    sal_boost.scatter_(1, ro_q, 1e31)
    w_idx = _cuda_topk(sal_boost, M_target).sort(dim=-1).values
    new_ro = torch.searchsorted(w_idx, ro_q) if ro is not None else None
    return w_idx, new_ro


@pytest.mark.parametrize("T", [2, 3])
def test_workset_unpadded_rows_bit_exact_with_the_code_before_the_fix(cortex_dense, monkeypatch, T):
    md, model = cortex_dense
    g = _graph(md, model, T)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    for row in _rows()[:4]:
        ids, ro, twl = _batch([row])
        new = g.forward_with_exit(ids, ro, readout, [LIDS], twl=twl)
        new_fixed = g.forward(ids, ro=ro, twl=twl)
        with monkeypatch.context() as m:
            m.setattr(v67, "score_salience_v2", _prefix_score)
            m.setattr(v67, "zscore_rows", _prefix_zscore)
            m.setattr(v67, "select_w_idx_from_sal", _prefix_select)
            old = g.forward_with_exit(ids, ro, readout, [LIDS], twl=twl)
            old_fixed = g.forward(ids, ro=ro, twl=twl)
        for a, b in zip(new, old):
            assert torch.equal(a, b), f"{len(row)} tokens: {a} vs {b}"
        assert torch.equal(new_fixed, old_fixed)


def test_top_positions_settles_ties_by_position_as_cuda_topk():
    g = torch.Generator().manual_seed(5)
    for _ in range(50):
        L = int(torch.randint(520, 3000, (1,), generator=g))
        x = torch.randn(3, L, generator=g)
        x = F.max_pool1d(x[:, None], 3, 1, 1)[:, 0]  # (pooling makes runs of equal scores)
        k = int(torch.randint(1, L, (1,), generator=g))
        assert torch.equal(v67.top_positions(x, k), _cuda_topk(x, k))
    x = torch.tensor([[1.0, 3.0, 2.0, 3.0, 3.0, 0.0]])
    assert v67.top_positions(x, 2).tolist() == [[1, 3]]  # the two first of the three 3.0s


def test_salience_and_zscore_of_a_padded_row_equal_the_row_alone():
    torch.manual_seed(7)
    B, Hq, Hkv, L, D, n = 2, 4, 2, 50, 16, 37
    q, k = torch.randn(B, Hq, L, D), torch.randn(B, Hkv, L, D)
    k[0, :, n:] *= 100.0  # padding keys that would outscore every real token
    ro = torch.tensor([[n - 1], [L - 1]])
    hi = v67.active_end(L, ro, torch.tensor([n - 1, L - 1]))
    assert hi.tolist() == [n - 1, L - 1]
    sal = v67.score_salience_v2(q, k, ro=ro, act_hi=hi)
    alone = v67.score_salience_v2(q[:1, :, :n].contiguous(), k[:1, :, :n].contiguous(), ro=ro[:1])
    # the last real token is pooled over its real neighbours only (the einsum's last bits depend on the width)
    assert torch.allclose(sal[0, :n], alone[0], atol=1e-5, rtol=0)
    assert float(v67.score_salience_v2(q, k, ro=ro)[0, n - 1]) > 10 * float(alone[0].max())  # (before)
    assert torch.isinf(sal[0, n + 1:]).all()
    assert torch.equal(sal[1], v67.score_salience_v2(q, k, ro=ro)[1])  # an unpadded row: as before
    # the normalisation of a padded row is that of its slice alone, bit for bit; unpadded rows are as before
    s = torch.randn(3, L)
    hi = torch.tensor([n - 1, L - 1, 20])
    z = v67.zscore_rows(s, hi)
    for b, h in enumerate(hi.tolist()):
        assert torch.equal(z[b, : h + 1], _prefix_zscore(s[b: b + 1, : h + 1].clone())[0])
        assert torch.isinf(z[b, h + 1:]).all()
    assert torch.equal(v67.zscore_rows(s, torch.full((3,), L - 1)), _prefix_zscore(s))


def _save_layout(tmp_path, types):
    """A dense tiny Gemma 4 looped model (2 + (2 + 2) * T + 2 layers) with the given layer types, a V6 controller and a
    core gate that sends every row to the second pass."""
    import json

    from safetensors.torch import save_file

    from basal.varloop import VARLOOP_CONFIG_FILE, VARLOOP_GATES_FILE

    model = tv._TinyGemma4Model(types, D=64, window=4, seed=17).eval()
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _, sd = tv._make_gate_state_dict(4, 64, 16, awaken=True, seed=18)
    md = tmp_path / "layout"
    md.mkdir(parents=True)
    (md / VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": 2, "n_block2": 2, "n_block3": 2, "n_coda": 2, "gate_rank": 16, "default_passes": 2,
        "max_passes": 4, "rms_eps": 1e-6, "arch": "gemma4"}))
    save_file(sd, str(md / VARLOOP_GATES_FILE))
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    return md, model


S_, F_ = "sliding_attention", "full_attention"


@pytest.mark.parametrize("types, last", [
    ([S_, F_, S_, F_, S_, S_, S_, F_], 1),  # the last global Core layer in block 2 (Core = layers 2..5)
    ([S_, F_, S_, S_, S_, S_, S_, F_], 3),  # no global Core layer: the last Core layer (block 3)
    ([S_, F_, S_, F_, S_, F_, S_, F_], 3),  # the shipped layout: the last global Core layer in block 3
])
@pytest.mark.parametrize("T", [2, 3])
def test_workset_salience_from_the_last_global_core_layer_in_either_block(tmp_path, monkeypatch, types, last, T):
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    md, model = _save_layout(tmp_path, types)
    g = _graph(md, model, T)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    captured, real = [], g._layer_step_pass1_cache

    def pass1(phys, *a, capture_qk=False, **k):
        if capture_qk:
            captured.append(phys - 2)
        return real(phys, *a, capture_qk=capture_qk, **k)
    monkeypatch.setattr(g, "_layer_step_pass1_cache", pass1)
    spy = _Spy(monkeypatch)
    ids = torch.randint(1, 100, (1, 20), generator=torch.Generator().manual_seed(3))
    ro = torch.tensor([[19]])
    _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS])
    assert captured == [last] and int(passes[0]) == T
    assert len(spy.take()) == T - 1  # pass 3 re-selects from pass 2's queries of the same layer
    g_fixed = _graph(md, model, T, exit_tau="off")
    monkeypatch.setattr(g_fixed, "_layer_step_pass1_cache", pass1)
    h = g_fixed.forward(ids, ro=ro)[:, 0]
    assert captured == [last, last] and len(spy.take()) == T - 1
    assert torch.isfinite(p).all() and torch.isfinite(h).all()


# -- the working-set passes copy each row's pass-1 K/V at most once ---------------------------------------------------

@pytest.mark.parametrize("T", [2, 3])
@pytest.mark.parametrize("case", ["every row continues", "one row exits"])
def test_workset_passes_copy_the_pass1_kv_at_most_once(tmp_path, monkeypatch, case, T):
    """The early-exit forward's working-set passes write the selected tokens' K/V into a copy of the continuing rows'
    pass-1 K/V. Indexing by rows already copies, and the copy was cloned again; when every row continues, the pass-1
    K/V are not read again and the passes now write into them. (On a 4-row batch of 1,500 to 2,048 tokens of this tiny
    model, the K/V copied went from 25.2 MB to none when every row continued, and from 18.9 MB to 9.4 MB when one row
    exited; the answers, the pass counts and the hidden states stayed identical bit for bit.)"""
    from torch.utils._python_dispatch import TorchDispatchMode

    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _write_tiny_v6_controller(md, D=64)
    # (a gate that reads the hidden state: with this seed and bias, row 0 continues and row 1 exits)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0 if case == "every row continues" else -1.8, non_constant=True,
                          seed=3)
    g = _graph(md, model, T)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    pass1_kv, ws_kv = [], []
    real_p1, real_ws = g._layer_step_pass1_cache, g._layer_step_workset

    def pass1(phys, h, rope, masks, slot, **k):
        out = real_p1(phys, h, rope, masks, slot, **k)
        pass1_kv.extend(slot)
        return out

    def workset(phys, sh, rope, pos, twl, slot, *a, **k):
        ws_kv.extend(slot)
        return real_ws(phys, sh, rope, pos, twl, slot, *a, **k)
    monkeypatch.setattr(g, "_layer_step_pass1_cache", pass1)
    monkeypatch.setattr(g, "_layer_step_workset", workset)

    class Clones(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.overloadpacket.__name__ == "clone" and args[0].dim() == 4:
                Clones.n += 1
            return func(*args, **(kwargs or {}))

    gen = torch.Generator().manual_seed(8)
    ids, ro, twl = _batch([torch.randint(1, 100, (n,), generator=gen).tolist() for n in (20, 18)])
    with Clones():
        _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * 2, twl=twl)
    assert g.last_exit_stats["mode"] == "core_gate_workset"
    assert passes.tolist() == ([T, T] if case == "every row continues" else [T, 1])
    assert Clones.n == 0  # (no K/V buffer, nor anything else of four dimensions, cloned)
    n_ws = len(ws_kv) // (T - 1)
    for kv in ws_kv[:n_ws]:
        same = any(kv is t for t in pass1_kv)
        assert same == (case == "every row continues")
        if not same:
            assert kv.shape[0] == 1 and all(kv.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
                                            for t in pass1_kv)
    assert torch.isfinite(p).all()


# -- the LoopCD step (--varloop-contrast-omega) alike in the fixed-pass and the early-exit forward ----------------------

@pytest.mark.parametrize("T", [2, 3])
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("lens", [(40, 33), (6, 5)])
def test_loopcd_step_alike_in_the_fixed_pass_and_early_exit_forwards(tmp_path, monkeypatch, lens, gate, T):
    """With --varloop-exit-tau off, every row takes every pass in both forwards: the fixed-pass forward (no pass-1
    guard) and the early-exit forward (the guard on, at a level no row reaches) answer alike. The fixed-pass working set
    applied the step to the last working set only, so from the third pass a token of an earlier working set kept its
    state without it (0.083 on this model at 3 passes); and with a core gate, the early-exit forward scaled the step by
    the gate's probability although the gate decided nothing (0.051 at 2 passes). (40 and 33 tokens take the working
    set of 4 + 4 tokens; 6 and 5, every token.)"""
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _write_tiny_v6_controller(md, D=64)
    if gate:
        _write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    gen = torch.Generator().manual_seed(9)
    ids, ro, twl = _batch([torch.randint(1, 100, (n,), generator=gen).tolist() for n in lens])
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    g_fixed = _graph(md, model, T, exit_tau="off", contrast_omega=0.5)
    fixed = g_fixed.forward(ids, ro=ro, twl=twl)[:, 0]
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0.99999")
    g_exit = _graph(md, model, T, exit_tau="off", contrast_omega=0.5)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g_exit.softcap)
    h, _, passes = g_exit.forward_with_exit(ids, ro, readout, [LIDS] * 2, twl=twl)
    assert passes.tolist() == [T, T]
    assert g_exit.last_exit_stats["mode"] == ("workset_guard" if lens[0] > 8 else "full_guard")
    assert torch.allclose(h, fixed, atol=1e-5, rtol=0), f"{(h - fixed).abs().max()}"


@pytest.mark.parametrize("T", [2, 3])
def test_mixed_exit_rows_answer_as_alone(tmp_path, monkeypatch, T):
    """A batch where the core gate sends one row to the working-set passes and lets the other exit after pass 1: each
    row answers as it does alone, with the same pass count (the passes take the continuing rows' copies; the exiting
    row runs the pass-1 Coda by itself)."""
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    _write_tiny_v6_controller(md, D=64)
    _write_tiny_core_gate(md, D=64, bias_logit=-1.8, non_constant=True, seed=3)  # (row 0 continues, row 1 exits)
    g = _graph(md, model, T)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    gen = torch.Generator().manual_seed(8)
    rows = [torch.randint(1, 100, (n,), generator=gen).tolist() for n in (20, 18)]
    ids, ro, twl = _batch(rows)
    _, p, passes = g.forward_with_exit(ids, ro, readout, [LIDS] * 2, twl=twl)
    assert g.last_exit_stats["mode"] == "core_gate_workset" and passes.tolist() == [T, 1]
    for k, r in enumerate(rows):
        ids1, ro1, twl1 = _batch([r])
        _, p1, passes1 = g.forward_with_exit(ids1, ro1, readout, [LIDS], twl=twl1)
        assert int(passes1[0]) == int(passes[k])
        assert torch.allclose(p[k], p1[0], atol=1e-5, rtol=0), f"row {k}: {p[k].tolist()} vs {p1[0].tolist()}"


def test_zscore_of_a_one_position_row_is_zero():
    """A row with one real position (a one-token row beside longer ones, or a batch one token wide) has no spread: the
    sample deviation was 0 / 0 and the score NaN. It is 0 now; every other row is normalised as before, bit for bit.
    (The working set never read the NaN: that position is the row's readout, which it boosts over every score.)"""
    s = torch.randn(3, 6)
    z = v67.zscore_rows(s, torch.tensor([0, 5, 2]))
    assert z[0, 0] == 0.0 and torch.isinf(z[0, 1:]).all()
    assert torch.equal(z[1], _prefix_zscore(s[1:2].clone())[0])
    assert torch.equal(z[2, :3], _prefix_zscore(s[2:3, :3].clone())[0])
    assert torch.equal(v67.zscore_rows(torch.randn(2, 1)), torch.zeros(2, 1))
    assert torch.equal(v67.zscore_rows(s), _prefix_zscore(s))


def test_working_set_keeps_room_for_every_readout(cortex_dense, monkeypatch):
    """With more readouts per row than VARLOOP_WORKSET_SUFFIX + VARLOOP_WORKSET_TOPK, the working set dropped some
    of them, and their index into it pointed past its end (the gather failed) or at another token. The set now grows
    to hold every readout; with fewer readouts it is as before."""
    sal = torch.randn(2, 10)
    ro = torch.tensor([[2, 5, 9], [1, 4, 6]])
    w_idx, new_ro = v67.select_w_idx_from_sal(sal, 10, 1, 1, ro=ro)
    assert torch.equal(w_idx.gather(1, new_ro), ro)
    w2, r2 = v67.select_w_idx_from_sal(sal, 10, 1, 1, ro=ro[:, :1])
    assert w2.shape[1] == 2 and torch.equal(w2.gather(1, r2), ro[:, :1])
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "1")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "1")
    md, model = cortex_dense
    out = _graph(md, model, 2).forward(torch.randint(1, 100, (2, 12)), ro=torch.tensor([[3, 7, 11], [2, 6, 10]]))
    assert out.shape == (2, 3, 64) and torch.isfinite(out).all()


def test_first_working_set_selector_keeps_room_for_every_readout(cortex_dense, monkeypatch):
    """The first working-set selector (VARLOOP_WORKSET_V2=0), as the second one above: with more readouts per row than
    VARLOOP_WORKSET_SUFFIX + VARLOOP_WORKSET_TOPK, it dropped some, and their index into the set pointed at another
    token or past its end. In the graph's forward a dropped readout skipped passes 2..T (its Coda read its pass-1
    state). The set now grows to hold every readout; with fewer readouts it is as before."""
    g = torch.Generator().manual_seed(4)
    q, k = torch.randn(2, 4, 32, 8, generator=g), torch.randn(2, 2, 32, 8, generator=g)
    ro = torch.tensor([[3, 8, 13, 18, 23, 28], [1, 2, 9, 17, 20, 31]])  # six readouts, a set of four
    w_idx, new_ro = vg._select_workset_indices(q, k, 32, 2, 2, ro=ro)
    assert bool((new_ro < w_idx.shape[1]).all()) and torch.equal(w_idx.gather(1, new_ro), ro)
    w1, r1 = vg._select_workset_indices(q, k, 32, 2, 2, ro=ro[:, -1:])
    assert w1.shape[1] == 4 and torch.equal(w1.gather(1, r1), ro[:, -1:])
    monkeypatch.setenv("VARLOOP_WORKSET_V2", "0")
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "1")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "1")
    md, model = cortex_dense
    graph = _graph(md, model, 2)
    assert not graph.rt_cfg.workset_v2
    sets, real = [], vg._select_workset_indices

    def spy(*a, **kw):
        sets.append(real(*a, **kw)[0])
        return sets[-1], None
    monkeypatch.setattr(vg, "_select_workset_indices", spy)
    ids, ro3 = torch.randint(1, 100, (2, 12), generator=g), torch.tensor([[3, 7, 11], [2, 6, 10]])
    out = graph.forward(ids, ro=ro3)
    assert out.shape == (2, 3, 64) and torch.isfinite(out).all()
    assert len(sets) == 1 and torch.isin(ro3[0], sets[0][0]).all() and torch.isin(ro3[1], sets[0][1]).all(), sets


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_working_set_salience_reaches_the_selector_in_float32(cortex_dense, monkeypatch, dtype):
    """The working-set selector marks the readouts and their suffix with 1e30 / 1e31, which do not fit in float16. Every
    caller scores salience in float32 (score_salience_v2 and the first selector multiply in float32), so even a float16
    model hands it float32: in the fixed-pass forward and in the early exit, first pass and later passes alike. Given
    float16 salience directly, it now selects as with the same values in float32, instead of failing."""
    seen, real = [], v67.select_w_idx_from_sal

    def spy(sal, *a, **kw):
        seen.append(sal.dtype)
        return real(sal, *a, **kw)
    monkeypatch.setattr(v67, "select_w_idx_from_sal", spy)
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model = cortex_dense
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model).to(dtype), md, num_passes=3, merge=True, exit_tau=0.5)
    ids = torch.randint(1, 100, (2, 20), generator=torch.Generator().manual_seed(1))
    ro, twl = torch.tensor([[19], [15]]), torch.tensor([19, 15])
    g.forward(ids, ro=ro, twl=twl)
    g.forward_with_exit(ids, ro, CodeReadout(model.get_output_embeddings(), softcap=g.softcap), [[4, 14, 24]] * 2,
                        twl=twl)
    assert g.last_exit_stats["mode"] == "core_gate_workset" and g.dtype == dtype
    assert len(seen) == 4 and set(seen) == {torch.float32}, seen
    monkeypatch.undo()
    sal16 = torch.randn(2, 40, generator=torch.Generator().manual_seed(3)).half()
    ro2, twl2 = torch.tensor([[30], [35]]), torch.tensor([33, 36])
    got = v67.select_w_idx_from_sal(sal16, 40, 4, 4, ro=ro2, twl=twl2)
    want = v67.select_w_idx_from_sal(sal16.float(), 40, 4, 4, ro=ro2, twl=twl2)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_a_repeated_prompt_with_other_codes_decides_its_own_early_exit(tmp_path):
    """With prefix sharing on, GraphBackend packs a request's identical prompts into one plain unit. Under an early exit
    that reads the option codes (Coda-Lens here; the pass-1 guard alike), the unit's one row decided the exit on the
    first prompt's codes, and the others took its hidden state: a prompt whose own codes would continue answered from
    pass 1, or one whose codes would exit answered from pass 2. Each set of codes now gets a row of its own, and
    answers as alone. (Served, an early exit turns sharing off, so one prompt per unit:
    test_looped_exit_decided_by_each_question_codes_for_repeated_prompts.)"""
    from basal.engine import GraphBackend

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True, exit_tau=0.6)
    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=True)
    be.model, be.varloop_graph, be.llama, be.gemma, be.llama_flat = model, g, None, None, False
    be.pb, be.stream, be.softcap, be.head = None, None, g.softcap, model.get_output_embeddings().weight.detach()
    be._v6v7_op, be.state_cache, be.two_way = False, None, None
    be.PLAIN_LENS, be.BATCHES, be.TOKEN_BUDGET, be.SHARE_SPLIT_ROOTS = (1024, 2048), (1, 2, 4), 1 << 20, False
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()
    r = torch.randint(1, 100, (30,), generator=torch.Generator().manual_seed(5)).tolist()
    a, b = [20, 121], [33, 57, 88, 99]  # (at tau 0.6 this prompt exits on a's codes and continues on b's)
    alone = {tuple(x): be.run_shared([([r], [x])])[0][0] for x in (a, b)}
    passes = []
    for x in (a, b):
        g.forward_with_exit(torch.tensor([r]), torch.tensor([[29]]), CodeReadout(model.get_output_embeddings(), softcap=g.softcap), [x])
        passes.append(g.last_exit_stats["exited"])
    assert passes == [1, 0]
    for lids in ([a, b], [b, a], [a, b, a]):
        got = be.run_shared([([r] * len(lids), lids)])[0]
        for x, p in zip(lids, got):
            assert torch.allclose(torch.tensor(p), torch.tensor(alone[tuple(x)]), atol=1e-6, rtol=0), (lids, x, p)


def _guarded_graph(tmp_path, monkeypatch, mode, T=3):
    """A looped Gemma 4 graph whose pass-1 guard keeps about half of 6 rows, in `mode` -> (graph, its batch, the kept
    rows, pass 1's probabilities)."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    if mode == "workset_guard":
        monkeypatch.setenv("VARLOOP_WORKSET", "1")
        monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
        monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    gen = torch.Generator().manual_seed(12)
    rows = [torch.randint(1, 100, (n,), generator=gen).tolist() for n in (20, 18, 15, 12, 19, 16)]
    ids, ro, twl = _batch(rows)
    lids = [[4, 14, 24]] * len(rows)
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    g0 = _graph(md, model, T)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g0.softcap)
    _, p1, _ = g0.forward_with_exit(ids, ro, readout, lids, twl=twl, num_passes=1)
    conf1 = p1.max(dim=-1).values
    guard = float(conf1.median())
    kept = conf1 >= guard
    assert 0 < int(kept.sum()) < len(rows)
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", repr(guard))
    g = _graph(md, model, T, exit_tau=1.0 if mode == "coda_lens" else None)  # (tau 1: every row continues)
    return g, (ids, ro, readout, lids, twl), kept, p1


@pytest.mark.parametrize("mode", ["full_guard", "coda_lens", "workset_guard"])
def test_rows_the_pass1_guard_keeps_report_one_pass_and_count_as_exited(tmp_path, monkeypatch, mode):
    """A row the pass-1 confidence guard keeps answers with pass 1's output, yet it reported T passes and counted as
    deep in last_exit_stats and exit_totals (VARLOOP_EXIT_STATS_FILE). It now reports 1 pass and counts as exited;
    "guarded" counts such rows, which still run the deep passes. The answers are unchanged. All three places the guard
    acts: every pass without a gate (full_guard), Coda-Lens with a tau above the guard, and the working set."""
    T = 3
    g, (ids, ro, readout, lids, twl), kept, p1 = _guarded_graph(tmp_path, monkeypatch, mode, T)
    _, p, passes = g.forward_with_exit(ids, ro, readout, lids, twl=twl)
    st, n_kept = g.last_exit_stats, int(kept.sum())
    assert st["mode"] == mode
    assert passes.tolist() == [1 if k else T for k in kept.tolist()]
    assert (st["exited"], st["deep"], st.get("guarded")) == (n_kept, len(ids) - n_kept, n_kept)
    assert st["mean_passes"] == pytest.approx(float(passes.float().mean()))
    assert (g.exit_totals["exited"], g.exit_totals["deep"], g.exit_totals["guarded"]) == (n_kept, len(ids) - n_kept,
                                                                                         n_kept)
    assert torch.allclose(p[kept], p1[kept], atol=1e-5)


def test_coda_lens_early_exit_writes_the_exit_stats_file(tmp_path, monkeypatch):
    """VARLOOP_EXIT_STATS_FILE was written by the working-set and gate branches of the early exit only: a Coda-Lens
    call (no core gate) counted its rows in exit_totals but left the file as it was, until another branch wrote it.
    Each Coda-Lens call now writes it, with every row exited (tau below every confidence), every row deep (tau 1) or
    the pass-1 guard's rows counted; the answers are those of the same graph without the file."""
    import json

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    gen = torch.Generator().manual_seed(12)
    rows = [torch.randint(1, 100, (n,), generator=gen).tolist() for n in (20, 18, 15, 12)]
    ids, ro, twl = _batch(rows)
    lids = [[4, 14, 24]] * len(rows)
    monkeypatch.delenv("VARLOOP_EXIT_STATS_FILE", raising=False)
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    g0 = _graph(md, model, 3)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g0.softcap)
    conf1 = g0.forward_with_exit(ids, ro, readout, lids, twl=twl, num_passes=1)[1].max(dim=-1).values
    guard = repr(float(conf1.median()))
    kept = int((conf1 >= float(guard)).sum())
    assert 0 < kept < len(rows)
    cases = ((1e-6, "0"), (1.0, "0"), (1.0, guard))
    want = []
    for tau, gd in cases:
        monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", gd)
        want.append(_graph(md, model, 3).forward_with_exit(ids, ro, readout, lids, tau=tau, twl=twl)[1])
    sf = tmp_path / "exit_stats.json"
    monkeypatch.setenv("VARLOOP_EXIT_STATS_FILE", str(sf))
    expect = ((4, 0, 0, 1), (4, 4, 0, 2), (kept, 4 - kept, kept, 1))
    g = None
    for (tau, gd), w, e in zip(cases, want, expect):
        monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", gd)
        if g is None or gd != "0":
            g = _graph(md, model, 3)
        _, p, _ = g.forward_with_exit(ids, ro, readout, lids, tau=tau, twl=twl)
        assert g.last_exit_stats["mode"] == "coda_lens"
        assert torch.equal(p, w)
        got = json.loads(sf.read_text())
        assert (got["exited"], got["deep"], got["guarded"], got["calls"]) == e, (tau, gd, got)


class _ReadThenMeet(dict):
    """exit_totals where reading "calls" waits (up to 0.5 s) for a second reader, as two threads running
    `exit_totals["calls"] += 1` at once do: both then write back the same value."""

    def __init__(self, *a, meet):
        super().__init__(*a)
        self.meet = meet

    def __getitem__(self, k):
        v = super().__getitem__(k)
        if k == "calls":
            try:
                self.meet.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
        return v


@pytest.mark.parametrize("gate", ["coda_lens", "core_gate"])
def test_eager_exit_counts_from_two_threads_lose_none(tmp_path, gate):
    """A library caller runs one eager VarLoopForward from two threads, 4 early-exit calls each (forward_batch and
    the shared-prefix forward, Coda-Lens or core gate): exit_totals counts all 8 calls and every row, and each answer
    is the one-thread answer. The four `exit_totals[k] += n` sites ran outside any lock and lost the increments that
    overlapped (the graphs count under varloop_graph._count_exits)."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    if gate == "core_gate":
        _write_tiny_core_gate(md, D=64, bias_logit=-1.8, non_constant=True, seed=3)
    vf = vl.VarLoopForward(model, md, num_passes=3)
    assert (vf.core_gate is not None) == (gate == "core_gate")
    prefix = [3, 8, 13, 21]
    seqs = [prefix + [5, 6, 7], prefix + [99, 100, 101], prefix + [40, 41, 42, 43], prefix + [12, 13]]
    lids = [[10, 20, 30, 40]] * len(seqs)
    calls = [lambda tau: vf.forward_batch(seqs, lids, num_passes=3, exit_tau=tau)[1],
             lambda tau: vf._run_soam_group(seqs, lids, num_passes=3, exit_tau=tau)]
    conf1 = sorted(max(p) for p in vf.forward_batch(seqs, lids, num_passes=1)[1])
    tau = (conf1[1] + conf1[2]) / 2 if gate == "coda_lens" else 0.5
    want = [c(tau) for c in calls]
    assert vf.last_exit_stats["mode"] == gate
    vf.exit_totals = _ReadThenMeet({"exited": 0, "deep": 0, "calls": 0}, meet=threading.Barrier(2))
    got, errors = [], []

    def run():
        try:
            for k in range(4):
                got.append((k % 2, calls[k % 2](tau)))
        except BaseException as e:  # (reported below)
            errors.append(e)
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert all(p == want[k] for k, p in got) and len(got) == 8
    tot = dict(vf.exit_totals)
    assert (tot["calls"], tot["exited"] + tot["deep"]) == (8, 8 * len(seqs)), tot


class _ReadGuardedThenMeet(_ReadThenMeet):
    def __getitem__(self, k):
        v = dict.__getitem__(self, k)
        if k == "guarded":
            try:
                self.meet.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass
        return v


@pytest.mark.parametrize("mode", ["full_guard", "coda_lens", "workset_guard"])
def test_guarded_rows_counted_from_two_lanes_lose_none(tmp_path, monkeypatch, mode):
    """Lanes share one looped graph and count from their own threads: the rows the pass-1 guard keeps are added to
    exit_totals["guarded"] (and moved from deep to exited) under the lock of _count_exits, so two lanes running 2 calls
    each count all of them; outside it the overlapping additions were lost. The answers are the one-lane answers."""
    g, (ids, ro, readout, lids, twl), kept, _ = _guarded_graph(tmp_path, monkeypatch, mode)
    want = g.forward_with_exit(ids, ro, readout, lids, twl=twl)[1]
    n, n_kept = len(ids), int(kept.sum())
    g.exit_totals = _ReadGuardedThenMeet({"exited": 0, "deep": 0, "calls": 0, "guarded": 0}, meet=threading.Barrier(2))
    got, errors = [], []

    def run():
        try:
            for _ in range(2):
                got.append(g.forward_with_exit(ids, ro, readout, lids, twl=twl)[1])
        except BaseException as e:  # (reported below)
            errors.append(e)
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert len(got) == 4 and all(torch.equal(p, want) for p in got)
    tot = dict(g.exit_totals)
    assert tot == {"exited": 4 * n_kept, "deep": 4 * (n - n_kept), "calls": 4, "guarded": 4 * n_kept}, tot


def test_eager_shared_prefix_forwards_from_two_threads_answer_as_alone(tmp_path):
    """A library caller runs the shared-prefix forward of one eager looped Gemma 4 model from two threads, with 3 and
    2 passes: each answers as it does alone. The set of sliding layers to cut to the window was one attribute on the
    model, rebuilt by every call: a 3-pass call that read it after a 2-pass call had rebuilt it left its third Core
    pass and its last Coda uncut, and failed on keys longer than its mask (the order is forced here: the 2-pass call
    builds its set after the 3-pass call has built its own, and the 3-pass call trims after that)."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    vf = vl.VarLoopForward(model, md, num_passes=3)
    prefix = [3, 6, 9, 12, 15, 18]  # (longer than the window, 4: the trim cuts)
    toks = [prefix + [30, 31, 32], prefix + [50, 51], prefix + [70, 71, 72, 73]]
    lids = [[4, 14, 24]] * len(toks)
    alone = {T: vf._run_soam_group(toks, lids, num_passes=T) for T in (3, 2)}
    assert alone[3] != alone[2]
    trim, first = vf._trim_sliding, set()
    at3, at2 = threading.Event(), threading.Event()

    def meet(*a):
        me = threading.current_thread().name
        if me not in first:
            first.add(me)
            if me == "T3":
                at3.set()
                at2.wait(5)
            else:
                at2.set()
        return trim(*a)
    vf._trim_sliding = meet
    got, errors = {}, []

    def run(T):
        try:
            if T == 2:
                at3.wait(5)
            got[T] = vf._run_soam_group(toks, lids, num_passes=T)
        except BaseException as e:  # (reported below)
            errors.append(e)
    threads = [threading.Thread(target=run, args=(T,), name=f"T{T}") for T in (3, 2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert first == {"T3", "T2"}
    assert got == alone
