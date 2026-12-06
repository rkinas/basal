"""Rejected VarLoop review items, checked again: what each rejection relies on is pinned here where no test pinned it,
and a test showed the one place where it did not hold, and now pins its fix.

The fixture is the repository's tiny dense looped Gemma 4 model with a V6 controller (WorkSet on by default), built on
the CPU; the working set is shrunk to 4 + 4 tokens so prompts of 20-30 tokens take it."""
from __future__ import annotations

import copy

import pytest
import torch

from basal import v6v7_ext as v67
from basal import varloop_graph as vg
from basal.engine import GraphBackend, looped_exit_rows, v6v7_serving_policy
from basal.readout import CodeReadout
from basal.varloop import VarLoopForward
from tests import test_varloop as tv
from tests.test_varloop_cortex import _write_tiny_core_gate, _write_tiny_v6_controller

LIDS = [20, 121]


def _dense(tmp_path, v6=True):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False  # (WorkSet runs on dense models only)
    if v6:
        _write_tiny_v6_controller(md, D=64)
    return md, model


def _graph(md, model, T, **kw):
    return vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=T, merge=True, **kw)


def _rows(*lens, seed=8):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 100, (n,), generator=g).tolist() for n in lens]


def _batch(rows):
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    return ids, torch.tensor([[len(r) - 1] for r in rows])


def _small_working_set(monkeypatch, suffix="4", topk="4"):
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", suffix)
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", topk)


def _cpu_backend(model, g, shared, v6v7_op):
    """GraphBackend's packing and serving path on the CPU (no graphs), as the server builds it for a looped Gemma 4."""
    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=shared)
    be.model, be.varloop_graph, be.llama, be.gemma, be.llama_flat = model, g, None, None, False
    be.pb, be.stream, be.softcap, be.head = None, None, g.softcap, model.get_output_embeddings().weight.detach()
    be._v6v7_op, be.state_cache, be.two_way = v6v7_op, None, None
    be.PLAIN_LENS, be.BATCHES, be.TOKEN_BUDGET, be.SHARE_SPLIT_ROOTS = (64, 128), (1, 2, 4), 1 << 20, False
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()
    return be


# ------------------------------------------------------------------------------------------------------- VL-03


def test_rej_vl_03__the_signature_records_every_working_set_setting_where_the_working_set_acts(tmp_path, monkeypatch):
    """The rejected part of the item: `workset_coda` was said to be missing from the decision-rules signature. It is
    recorded with the other WorkSet settings whenever WorkSet acts, and its only other value is refused at start-up;
    a change of any WorkSet setting that acts changes the signature."""
    md, model = _dense(tmp_path)

    def sig(**env):
        for k in ("VARLOOP_WORKSET_SUFFIX", "VARLOOP_WORKSET_TOPK", "VARLOOP_WORKSET_V2", "VARLOOP_WORKSET_CODA"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return _graph(md, model, 2).signature_options()

    base = sig()
    assert base["workset"] is True and base["workset_coda"] is False  # (a V6 controller turns WorkSet on)
    assert {"workset_suffix", "workset_topk", "workset_v2"} <= set(base)
    for env in ({"VARLOOP_WORKSET_SUFFIX": "7"}, {"VARLOOP_WORKSET_TOPK": "7"}, {"VARLOOP_WORKSET_V2": "0"}):
        assert sig(**env) != base, env
    assert sig(VARLOOP_WORKSET_CODA="0") == base
    with pytest.raises(ValueError, match="VARLOOP_WORKSET_CODA"):
        sig(VARLOOP_WORKSET_CODA="1")


# ------------------------------------------------------------------------------------------------------- VL-11


def _spy_selections(monkeypatch):
    """Every working-set selection: (selected indices, readout indices into them, readouts asked for)."""
    seen = []
    real_v2, real_v1 = v67.select_w_idx_from_sal, vg._select_workset_indices

    def v2(*a, **k):
        w, r = real_v2(*a, **k)
        seen.append((w, r, k.get("ro"), a[0]))
        return w, r

    def v1(*a, **k):
        w, r = real_v1(*a, **k)
        seen.append((w, r, k.get("ro"), None))
        return w, r
    monkeypatch.setattr(v67, "select_w_idx_from_sal", v2)
    monkeypatch.setattr(vg, "_select_workset_indices", v1)
    return seen


@pytest.mark.parametrize("exit_on", [False, True], ids=["fixed-passes", "early-exit"])
def test_rej_vl_11__the_server_reads_one_position_per_working_set_row(tmp_path, monkeypatch, exit_on):
    """The rejection: the server passes one readout per row, so the working set always holds it. A request with
    several questions on one state, a repeated prompt with other codes, and prompts of other lengths, served as the
    server builds the backend for a model where WorkSet acts (prefix sharing off): every selection the working set
    makes reads one position per row, and holds it."""
    _small_working_set(monkeypatch)
    md, model = _dense(tmp_path)
    if exit_on:
        _write_tiny_core_gate(md, D=64, bias_logit=-3.0)  # (every row continues: the working-set passes run)
    else:
        monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")  # (no tau, no guard: the plain fixed-pass rows)
    g = _graph(md, model, 3, **({"exit_tau": 0.88} if exit_on else {}))
    assert g.uses_v6v7_operating_point
    shared = v6v7_serving_policy(True, True, None, False, True, 8, None, "row",
                                 looped_exit=looped_exit_rows(g, False))[0]
    assert shared is False
    be = _cpu_backend(model, g, shared, v6v7_op=True)
    seen = _spy_selections(monkeypatch)
    state = _rows(24, seed=3)[0]
    a, b, c = state + [7, 8], state + [9], state[:20] + [11, 12, 13]
    be.run_shared([([a, b, c, a], [LIDS, [33, 57, 88], LIDS, [5, 77]])])
    assert seen, "the working set did not run"
    for w, r, ro, _ in seen:
        assert ro is not None and ro.shape[1] == 1
        assert torch.equal(w.gather(1, r), ro)


def test_rej_vl_11__the_v1_working_set_keeps_room_for_every_readout(tmp_path, monkeypatch):
    """The item was closed as fixed for callers with more readouts per row than the working set holds (the server
    reads one). VARLOOP_WORKSET_V2=0 selects with the first working-set version, which at that point still sized the
    set to suffix + top-k: with three readouts and a set of 1 + 1, one readout took no deep pass. Every readout must
    have a place in the working set."""
    _small_working_set(monkeypatch, "1", "1")
    monkeypatch.setenv("VARLOOP_WORKSET_V2", "0")
    md, model = _dense(tmp_path)
    seen = _spy_selections(monkeypatch)
    ro = torch.tensor([[3, 7, 11], [2, 6, 10]])
    out = _graph(md, model, 2).forward(torch.randint(1, 100, (2, 12), generator=torch.Generator().manual_seed(0)),
                                       ro=ro)
    assert out.shape == (2, 3, 64) and seen
    for w, r, asked, _ in seen:
        assert int(r.max()) < w.shape[1], f"a readout's index {r.tolist()} points past the working set of {w.shape[1]}"
        assert torch.equal(w.gather(1, r), asked)


# ------------------------------------------------------------------------------------------------------- VL-12


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_rej_vl_12__working_set_scores_are_float32_in_a_half_precision_model(tmp_path, monkeypatch, dtype):
    """The rejection's fp16 part: the 1e30 / 1e31 boosts of the suffix and the readouts would overflow in float16, but
    the scores are float32 whatever the model's dtype. A half-precision model's working set, at three passes (the
    second selection mixes the z-scores of two passes): every score the selection gets is float32, and every row's
    readout and suffix are in its set."""
    _small_working_set(monkeypatch)
    md, model = _dense(tmp_path)
    seen = _spy_selections(monkeypatch)
    g = _graph(md, model.to(dtype), 3)
    ids, ro = _batch(_rows(20, 28))
    out = g.forward(ids, ro=ro)
    assert torch.isfinite(out.float()).all()
    assert len(seen) >= 2  # (pass 2's selection and pass 3's)
    for w, r, asked, sal in seen:
        assert sal.dtype == torch.float32, sal.dtype
        assert torch.equal(w.gather(1, r), asked)
        for row in range(w.shape[0]):  # (the 4-token suffix up to the readout)
            last = int(asked[row, 0])
            assert set(range(last - 3, last + 1)) <= set(w[row].tolist())


# ------------------------------------------------------------------------------------------------------- VL-15


def test_rej_vl_15__the_flat_early_exit_without_tau_runs_every_pass(tmp_path):
    """The fix made no tau mean every pass; the pinning test covers the row forwards. The Llama looped graph's flat
    early-exit forward (the one the server uses for Llama) answers alike: every prompt takes every pass, and the answer
    is the eager forward's at T passes."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    g = vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True)
    assert g.exit_tau is None
    seqs, lids = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]], [[10, 20, 30, 40]] * 2
    readout = CodeReadout(model.get_output_embeddings())
    _, p, passes = g.forward_flat_with_exit([GraphBackend._pack(seqs)], [0], 0, readout, lids, compiled=False)
    assert passes.tolist() == [3, 3]
    _, p_eager = VarLoopForward(model, md, num_passes=3).forward_batch(seqs, lids)
    assert torch.allclose(p, torch.tensor(p_eager), atol=1e-5, rtol=0)


def test_rej_vl_15__the_server_calls_the_early_exit_forward_only_with_a_tau_or_the_guard(tmp_path, monkeypatch):
    """The rejection: the server never calls the early-exit forward without a tau or the pass-1 guard. Served without
    either, it reads the plain rows (and never the early-exit forward); with a tau, every early-exit call has one."""
    md, model = _dense(tmp_path, v6=False)
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    prompts, lids = _rows(12, 15, seed=4), [LIDS, [33, 57, 88]]
    for tau in (None, 0.5):
        g = _graph(md, model, 3, **({"exit_tau": tau} if tau is not None else {}))
        calls = []
        real = g.forward_with_exit

        def spy(*a, _real=real, _g=g, **k):
            calls.append(k.get("tau", _g.exit_tau))
            return _real(*a, **k)
        g.forward_with_exit = spy
        exit_rows = looped_exit_rows(g, False)
        shared = v6v7_serving_policy(False, True, None, False, False, 0, None, "row", looped_exit=exit_rows)[0]
        be = _cpu_backend(model, g, shared, v6v7_op=exit_rows == "plain")
        be.run_shared([([p], [x]) for p, x in zip(prompts, lids)])
        if tau is None:
            assert calls == []
        else:
            assert calls and all(t is not None for t in calls)


# ----------------------------------------------------------------------------------------------------- SF-M-04.1


def test_rej_sf_m_04_1__prev_reaches_every_gemma4_forward_that_contrasts(tmp_path, monkeypatch):
    """The rejection: VARLOOP_CD_REF=prev is refused where it is not applied (the eager and the Llama looped forwards,
    pinned), so it is never silently ignored. The pinning test checks the Gemma 4 graph's fixed-pass forward over every
    token. Its working-set passes and its early-exit forward (working set and every token) apply it too: at three passes
    the answers with prev differ from those with first, in each."""
    _small_working_set(monkeypatch)
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    md, model = _dense(tmp_path)
    _write_tiny_core_gate(md, D=64, bias_logit=-3.0)  # (every row continues)
    readout = CodeReadout(model.get_output_embeddings())
    long_ids, long_ro = _batch(_rows(20, 26))  # (longer than the 8-token working set)
    short_ids, short_ro = _batch(_rows(6, 7))  # (within it: the every-token passes)
    got = {}
    for ref in ("prev", "first"):
        monkeypatch.setenv("VARLOOP_CD_REF", ref)
        g = _graph(md, model, 3, contrast_omega=0.5, exit_tau=0.88)
        got[ref] = {"working-set passes": g.forward(long_ids, ro=long_ro)[:, 0]}
        got[ref]["early exit, working set"] = g.forward_with_exit(long_ids, long_ro, readout, [LIDS] * 2)[0]
        assert g.last_exit_stats["mode"] == "core_gate_workset" and g.last_exit_stats["deep"] == 2
        got[ref]["early exit, every token"] = g.forward_with_exit(short_ids, short_ro, readout, [LIDS] * 2)[0]
        assert g.last_exit_stats["mode"] != "core_gate_workset" and g.last_exit_stats["deep"] == 2
    for path in got["prev"]:
        assert not torch.allclose(got["prev"][path], got["first"][path]), f"{path}: VARLOOP_CD_REF=prev changed nothing"
