"""VarLoop settings a forward would not apply, or would apply in one forward and not the other, are refused when the
forward is built; the settings read at start-up stay in force in every forward."""
from __future__ import annotations

import copy

import pytest
import torch

from basal import varloop as vl
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from basal.varloop import VarLoopForward
from tests import test_varloop as tv
from tests import test_varloop_workset_batch as wb


def test_workset_coda_refused(tmp_path, monkeypatch):
    """VARLOOP_WORKSET_CODA=1 ran the fixed-pass forward's Coda over the working set only (its answer differed from the
    early-exit forward's, which ran it over every token): refused."""
    monkeypatch.setenv("VARLOOP_WORKSET_CODA", "1")
    with pytest.raises(ValueError, match="VARLOOP_WORKSET_CODA=1 is not supported"):
        vg.parse_varloop_runtime_config(default_v6=True)
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    wb._write_tiny_v6_controller(md, D=64)
    with pytest.raises(ValueError, match="unset VARLOOP_WORKSET_CODA"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    monkeypatch.setenv("VARLOOP_WORKSET_CODA", "0")
    assert vg.parse_varloop_runtime_config(default_v6=True).workset_coda is False


def test_taps_refused(tmp_path, monkeypatch):
    """VARLOOP_TAPS=1 damped the third and later passes in the working-set passes only, and a batch takes those when
    its longest prompt is longer than the working set. On this tiny model at three passes, with a working set of 4 + 4
    tokens, an 8-token prompt gave its first option 0.323520 alone and 0.545857 beside an 18-token prompt, in either
    order (with VARLOOP_TAPS off, 0.323520 in all three). Refused when the forward is built."""
    monkeypatch.setenv("VARLOOP_TAPS", "1")
    with pytest.raises(ValueError, match="VARLOOP_TAPS=1 is not supported"):
        vg.parse_varloop_runtime_config(default_v6=True)
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    wb._write_tiny_v6_controller(md, D=64)
    with pytest.raises(ValueError, match="unset VARLOOP_TAPS"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=True)
    monkeypatch.setenv("VARLOOP_TAPS", "0")
    assert vg.parse_varloop_runtime_config(default_v6=True).taps is False


def test_short_prompt_answers_alike_alone_and_beside_a_long_one_at_three_passes(tmp_path, monkeypatch):
    """Without TAPS, the 8-token prompt of test_taps_refused answers alike alone (every token, pass by pass) and beside
    the 18-token prompt (the working-set passes, all its tokens selected), up to rounding."""
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    wb._write_tiny_v6_controller(md, D=64)
    wb._write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=3, merge=True)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    gen = torch.Generator().manual_seed(5)
    short = torch.randint(1, 100, (8,), generator=gen).tolist()
    long_ = torch.randint(1, 100, (18,), generator=gen).tolist()
    got = {}
    for name, rows, k in (("alone", [short], 0), ("first", [short, long_], 0), ("second", [long_, short], 1)):
        ids, ro, twl = wb._batch(rows)
        _, p, passes = g.forward_with_exit(ids, ro, readout, [wb.LIDS] * len(rows), twl=twl)
        assert int(passes[k]) == 3
        got[name] = (g.last_exit_stats["mode"], p[k])
    assert got["alone"][0] == "core_gate" and got["first"][0] == got["second"][0] == "core_gate_workset"
    for name in ("first", "second"):
        assert torch.allclose(got[name][1], got["alone"][1], atol=1e-5, rtol=0), f"{name}: {got[name][1].tolist()}"


def test_cd_ref_prev_refused_where_not_applied(tmp_path, monkeypatch):
    """VARLOOP_CD_REF=prev contrasts with the previous pass in the Gemma 4 looped graph forward; the eager looped forward
    and the Llama looped graph forward contrasted with pass 1 whatever it said: refused there."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    monkeypatch.setenv("VARLOOP_CD_REF", "prev")
    with pytest.raises(ValueError, match="VARLOOP_CD_REF=prev"):
        VarLoopForward(model, md, num_passes=3, contrast_omega=0.5)
    with pytest.raises(ValueError, match="VARLOOP_CD_REF=prev"):
        vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, contrast_omega=0.5)
    # (the Gemma 4 looped graph forward applies it: its answer at three passes differs from the pass-1 contrast's)
    mdg, mg, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    ids, ro = torch.tensor([[5, 12, 23, 7, 9, 14, 3]]), torch.tensor([[6]])
    h_prev = vg.VarLoopGemma4Graph(copy.deepcopy(mg), mdg, num_passes=3, merge=True, contrast_omega=0.5).forward(ids, ro=ro)
    monkeypatch.setenv("VARLOOP_CD_REF", "first")
    h_first = vg.VarLoopGemma4Graph(copy.deepcopy(mg), mdg, num_passes=3, merge=True, contrast_omega=0.5).forward(ids, ro=ro)
    assert not torch.allclose(h_prev, h_first)
    VarLoopForward(model, md, num_passes=3, contrast_omega=0.5)
    vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, contrast_omega=0.5)


def test_eager_looped_forward_refuses_prefix_bidir(tmp_path):
    """The eager looped forward read a prefix-bidirectional model's state prefix one way (it kept basal.json
    "prefix_bidir" and never used it): refused."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    with pytest.raises(ValueError, match="prefix_bidir"):
        VarLoopForward(model, md, num_passes=2, prefix={"max_prefix": 64})
    VarLoopForward(model, md, num_passes=2, prefix=None)


def test_llama_graph_exit_contrast_uses_the_start_up_settings(tmp_path, monkeypatch):
    """The Llama looped graph's early-exit forward contrasted with the VARLOOP_CD_* values of each call's environment
    (its fixed-pass forward with those of start-up); both now use those read at start-up."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    monkeypatch.setenv("VARLOOP_CD_RMS_MATCH", "1")
    monkeypatch.setenv("VARLOOP_CD_OUTLIER_THRESH", "2.0")
    g = vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, contrast_omega=0.5)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19, 0, 0]]
    ids, ro = torch.tensor(seqs), torch.tensor([[6], [4]])
    readout = CodeReadout(model.get_output_embeddings())
    lids = [[10, 20, 30, 40]] * 2
    h_fixed = g.forward(ids, ro=ro, compiled=False)[:, 0]
    h_exit, _, passes = g.forward_with_exit(ids, ro, readout, lids, tau=1.01, compiled=False)
    assert passes.tolist() == [3, 3]
    assert torch.allclose(h_exit, h_fixed, atol=1e-5, rtol=0)
    monkeypatch.delenv("VARLOOP_CD_RMS_MATCH")
    monkeypatch.delenv("VARLOOP_CD_OUTLIER_THRESH")
    h_after, _, _ = g.forward_with_exit(ids, ro, readout, lids, tau=1.01, compiled=False)
    assert torch.equal(h_after, h_exit)


def _graph_backend(model, g, shared, v6v7_op):
    from basal.engine import GraphBackend

    be = object.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=shared)
    be.model, be.varloop_graph, be.llama, be.gemma, be.llama_flat = model, g, None, None, False
    be.pb, be.stream, be.softcap, be.head = None, None, g.softcap, model.get_output_embeddings().weight.detach()
    be._v6v7_op, be.state_cache = v6v7_op, None
    be.PLAIN_LENS, be.BATCHES, be.TOKEN_BUDGET, be.SHARE_SPLIT_ROOTS = (64, 128), (1, 2, 4), 1 << 20, False
    be.encode = lambda ps: [list(p) for p in ps]
    be.tok = type("T", (), {"pad_token_id": 0})()
    return be


def test_looped_early_exit_served_on_the_rows_that_apply_it(tmp_path, monkeypatch):
    """--varloop-exit-tau on a looped model without a V6/V7 controller: the questions of a request sharing a prefix
    ran as one shared row, every pass, while a question alone could exit after pass 1. The Gemma 4 looped graph now
    serves every question on its own plain row (as a V6/V7 operating point); the Llama looped graph keeps sharing (its
    flat rows exit per question) and turns off the caches, whose rows run every pass."""
    from basal.engine import looped_exit_rows, v6v7_serving_policy

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    assert looped_exit_rows(vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True), False) is None
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, exit_tau=0.5)
    assert not g.uses_v6v7_operating_point and g.core_gate is None
    assert looped_exit_rows(g, False) == "plain"
    mdl, ml, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    assert looped_exit_rows(vg.VarLoopLlamaGraph(ml, mdl, num_passes=3, compile=False, exit_tau=0.5), True) == "flat"

    shared, prefix, used, notes = v6v7_serving_policy(False, True, None, False, True, 8, None, "row",
                                                      state_cache_dir="/x", looped_exit="plain")
    assert (shared, prefix, used) == (False, False, 0)
    assert notes == ["basal: note: VarLoop early exit (--varloop-exit-tau) disables prefix sharing, --prefix-cache, "
                     "--state-cache-gb, --state-cache-dir so every question runs through the same plain path"]
    shared, prefix, used, notes = v6v7_serving_policy(False, True, None, False, True, 8, None, "row",
                                                      state_cache_dir="/x", looped_exit="flat")
    assert (shared, prefix, used) == (True, False, 0) and "--state-cache-gb" in notes[0]
    assert v6v7_serving_policy(False, True, None, False, False, 0, None, "row", looped_exit="flat")[3] == []
    assert v6v7_serving_policy(False, True, None, False, False, 0, None, "row")[0] is True  # (no early exit: as before)

    # A request of two questions on one prefix, served with the policy's flags: each question is answered on its own
    # row by the early-exit forward, as it is alone
    prefix_ids = list(range(3, 40))
    qs = [prefix_ids + [50, 51, 52], prefix_ids + [60, 61]]
    lids = [[4, 14, 24], [4, 14, 24]]
    be = _graph_backend(model, g, shared=False, v6v7_op=True)
    units = be._units([(qs, lids)])
    assert [len(u[1]) for u in units] == [1, 1] and {kind for _, kind in be._forwards(units)} == {"plain"}
    calls = []
    real = g.forward_with_exit
    monkeypatch.setattr(g, "forward_with_exit", lambda *a, **k: calls.append(1) or real(*a, **k))
    both = be.run_shared([(qs, lids)])[0]
    alone = [be.run_shared([([q], [x])])[0][0] for q, x in zip(qs, lids)]
    assert len(calls) == 3
    for a, b in zip(both, alone):
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5, rtol=0)
    # (before: shared, the two questions formed one branched row, which runs every pass without an exit decision)
    be_shared = _graph_backend(model, g, shared=True, v6v7_op=False)
    assert {kind for _, kind in be_shared._forwards(be_shared._units([(qs, lids)]))} == {"tree"}


def test_eager_looped_whole_rows_batched_within_the_eager_memory_bounds(tmp_path, monkeypatch):
    """The eager looped forward ran all of a request's whole rows (two-way questions) in one batch; it now batches
    them as the eager engine does: a prompt longer than CHUNK alone, the others by length within MAX_BATCH_TOKENS
    padded tokens. A request that fits runs in one batch, as before."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    vf = VarLoopForward(model, md, num_passes=2, two_way={"max_record": 1 << 20, "max_prompt": 1 << 20})
    g = torch.Generator().manual_seed(9)
    toks = [torch.randint(2, 120, (n,), generator=g).tolist() for n in (12, 30, 7, 18, 9, 25)]
    lids = [[10, 20, 30, 40]] * len(toks)
    calls = []
    real = vf.forward_batch

    def spy(seqs, *a, **k):
        calls.append((len(seqs), max(map(len, seqs))))
        return real(seqs, *a, **k)
    monkeypatch.setattr(vf, "forward_batch", spy)
    whole = vf.run_groups([(toks, lids)])[0]
    assert calls == [(6, 30)]
    calls.clear()
    vf.CHUNK, vf.MAX_BATCH_TOKENS = 20, 40
    split = vf.run_groups([(toks, lids)])[0]
    assert sorted(calls) == sorted([(3, 12), (1, 18), (1, 25), (1, 30)])  # 7, 9, 12 | 18 | 25 and 30 alone
    for n, m in calls:
        assert m > vf.CHUNK and n == 1 or n * m <= vf.MAX_BATCH_TOKENS
    for a, b in zip(whole, split):
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5, rtol=0)
    calls.clear()
    vf.run_groups([([toks[1]], [lids[1]])])  # one prompt longer than CHUNK: alone, as before
    assert calls == [(1, 30)]


def _lora_dir(tmp_path, sd, meta=True, st=True):
    import json

    from safetensors.torch import save_file

    from basal import varloop as vl

    d = tmp_path / f"lora{len(list(tmp_path.iterdir()))}"
    d.mkdir()
    if meta:
        (d / vl.PASS2_LORA_CONFIG).write_text(json.dumps({"rank": 4, "alpha": 16.0, "core_start": 2, "core_end": 4}))
    if st:
        save_file({k: v.clone() for k, v in sd.items()}, str(d / vl.PASS2_LORA_FILE))
    return d


def test_pass2_lora_incomplete_or_unmatched_is_refused(tmp_path):
    """A pass-2 LoRA with one of its two files, a lora_A without its lora_B, or tensors no Core projection reads was
    dropped (in part or whole) without a word: refused, naming what to do."""
    from basal import varloop as vl

    D, R = 16, 4
    a, b = torch.full((R, D), 0.1), torch.full((D, R), 0.1)
    ok = {"core.2.self_attn.q_proj.lora_A": a, "core.2.self_attn.q_proj.lora_B": b}
    assert vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, ok), "cpu", torch.float32).has_layer(2)
    assert vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, ok, meta=False, st=False), "cpu", torch.float32) is None
    with pytest.raises(ValueError, match="pass2_lora.safetensors without pass2_lora.json"):
        vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, ok, meta=False), "cpu", torch.float32)
    with pytest.raises(ValueError, match="pass2_lora.json without pass2_lora.safetensors"):
        vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, ok, st=False), "cpu", torch.float32)
    with pytest.raises(ValueError, match="core.3.mlp.down_proj.lora_A has no lora_B"):
        vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, {**ok, "core.3.mlp.down_proj.lora_A": a}), "cpu", torch.float32)
    with pytest.raises(ValueError, match=r"2 LoRA tensors match no Core projection \(core.7.self_attn.q_proj"):
        vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, {**ok, "core.7.self_attn.q_proj.lora_A": a,
                                                         "core.7.self_attn.q_proj.lora_B": b}), "cpu", torch.float32)
    with pytest.raises(ValueError, match=r"2 LoRA tensors match no Core projection \(model.layers.2.q"):
        vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, {"model.layers.2.q.lora_A": a, "model.layers.2.q.lora_B": b}),
                                    "cpu", torch.float32)
    with pytest.raises(ValueError, match="no LoRA tensor matches a Core projection of layers 2..3"):
        vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, {"scale": a}), "cpu", torch.float32)


def test_pass2_lora_gate_or_up_alone_applied_by_the_fused_projection(tmp_path):
    """The graph forwards apply the gate and up LoRA on the fused gate-up projection; with only one of the two, it was
    skipped there (the eager forward applied it). Each half now gets its own."""
    from basal import varloop as vl

    D, R, inter = 16, 4, 24
    g = torch.Generator().manual_seed(4)
    sd = {"core.2.mlp.gate_proj.lora_A": torch.randn(R, D, generator=g),
          "core.2.mlp.gate_proj.lora_B": torch.randn(inter, R, generator=g)}
    p2 = vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, sd), "cpu", torch.float32)
    x, gu = torch.randn(1, 3, D, generator=g), torch.randn(1, 3, 2 * inter, generator=g)
    out = p2.apply_gu(2, x, gu)
    assert torch.equal(out[..., :inter], p2.apply(2, "gate", x, gu[..., :inter]))
    assert torch.equal(out[..., inter:], gu[..., inter:]) and not torch.equal(out, gu)
    sd_up = {k.replace("gate_proj", "up_proj"): v.clone() for k, v in sd.items()}
    p2u = vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, sd_up), "cpu", torch.float32)
    out = p2u.apply_gu(2, x, gu)
    assert torch.equal(out[..., :inter], gu[..., :inter])
    assert torch.equal(out[..., inter:], p2u.apply(2, "up", x, gu[..., inter:]))
    both = vl.PackedPass2LoRA.from_dir(_lora_dir(tmp_path, {**sd, **sd_up}), "cpu", torch.float32)
    assert torch.allclose(both.apply_gu(2, x, gu), torch.cat([p2.apply_gu(2, x, gu)[..., :inter],
                                                              p2u.apply_gu(2, x, gu)[..., inter:]], -1), atol=1e-6)


def _ref_attention(q, k, v, scale, window):
    """fp32 reference: causal attention within the last `window` keys (grouped-query heads repeated)."""
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1).float(), v.repeat_interleave(g, 1).float()
    s = (q.float() @ k.transpose(-1, -2)) * scale
    i = torch.arange(q.shape[2], device=q.device)[:, None] + (k.shape[2] - q.shape[2])
    d = i - torch.arange(k.shape[2], device=q.device)[None]
    s = s.masked_fill(~((d >= 0) & (d < window)), float("-inf"))
    return s.softmax(-1) @ v


def test_attention_without_a_mask_keeps_the_sliding_window(tmp_path):
    """A sliding layer given no mask (the CUDA fast path's FlashAttention-2 window) attended without its window where
    FlashAttention-2 does not run (head size over 256, or no such op): causal on CUDA, every key elsewhere. The window
    is now applied as a mask there (tests/test_varloop_cuda_triton.py checks the CUDA fallback)."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    gen = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(2, h, 20, 32, generator=gen) for h in (4, 2, 2))
    o = g._attend(q, k, v, None, 0.2, is_causal_plain=True, sliding_window=5)
    assert torch.allclose(o, _ref_attention(q, k, v, 0.2, 5), atol=1e-5)
    o = g._attend(q, k, v, None, 0.2, is_causal_plain=True, sliding_window=None)  # (global layers: causal, as before)
    assert torch.allclose(o, _ref_attention(q, k, v, 0.2, 10 ** 6), atol=1e-5)


def test_attention_takes_sdpa_where_flash_attention_cannot_run(tmp_path, monkeypatch):
    """The CUDA fast path called torch's FlashAttention-2 op wherever its name existed, which is in every build: on a
    torch built without it (native Windows wheels) or a GPU before sm80 every request failed. It now runs only where
    engine.torch_varlen_available says it can, and SDPA serves the rest. (A tensor that reports is_cuda stands in for a
    CUDA one on a machine where FlashAttention-2 cannot run: the op has no CPU kernel and raised.)"""
    import basal.engine as eng_mod

    class CudaLike(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setattr(eng_mod, "torch_varlen_available", lambda *a, **k: "no flash-attention")
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    gen = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(2, h, 20, 32, generator=gen, dtype=torch.bfloat16) for h in (4, 2, 2))
    for window in (5, None):
        o = g._attend(*(t.as_subclass(CudaLike) for t in (q, k, v)), None, 0.2, is_causal_plain=True,
                      sliding_window=window).as_subclass(torch.Tensor)
        ref = _ref_attention(q, k, v, 0.2, window or 10 ** 6)
        assert torch.allclose(o.float(), ref, atol=2e-2), f"{window}: {(o.float() - ref).abs().max()}"
    assert g._fa2_ok is False


def test_plain_masks_build_no_square_tensor_for_flash_attention(tmp_path, monkeypatch):
    """On CUDA in bf16 / fp16 with the fast kernels off and no two-way limit, _plain_masks built [L, L] position
    differences and a causal mask that nothing read (9 GiB at 32k tokens); it now returns before building them."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert not g.rt_cfg.fast_kernels
    monkeypatch.setattr(g, "_dtype_fast_fa2", lambda: True)

    class _NoTensors:  # a "cuda" device on which no tensor can be made
        type = "cuda"
    assert g._plain_masks(2, 32768, _NoTensors()) == {"sliding_attention": None, "twl": None, "full_attention": None}
    m = g._plain_masks(2, 12, torch.device("cpu"), twl=torch.tensor([5, 7]))  # (a two-way limit: masks as before)
    assert m["full_bidir"].shape == (2, 1, 12, 12)


def test_exit_stats_file_written_through_a_private_temporary_file_and_failures_reported(tmp_path, capsys):
    """VARLOOP_EXIT_STATS_FILE was written through one fixed "<file>.tmp" (two writers could replace each other's
    half-written file) and a failure was dropped without a word; the temporary file is now this process and thread's,
    and a failure is reported once."""
    import json
    import os
    import threading
    from types import SimpleNamespace

    sf = tmp_path / "stats.json"
    norm = SimpleNamespace(weight=torch.zeros(1))
    g = SimpleNamespace(rt_cfg=SimpleNamespace(exit_stats_file=str(sf)), lm=SimpleNamespace(norm=norm),
                        exit_totals={"exited": 1, "deep": 2})
    seen = []
    real = os.replace
    try:
        os.replace = lambda a, b: seen.append(a) or real(a, b)
        vg._dump_exit_stats(g)
    finally:
        os.replace = real
    assert seen == [f"{sf}.{os.getpid()}.{threading.get_ident()}.tmp"]
    assert json.loads(sf.read_text())["deep"] == 2
    g.rt_cfg.exit_stats_file = str(tmp_path / "missing" / "stats.json")
    vg._dump_exit_stats(g)
    vg._dump_exit_stats(g)
    err = capsys.readouterr().err
    assert err.count("could not write VARLOOP_EXIT_STATS_FILE") == 1 and "answers are not affected" in err


def test_exit_without_tau_runs_every_pass(tmp_path, monkeypatch):
    """forward_with_exit without a tau (and without the pass-1 guard) returned pass 1's answer on a T-pass model,
    where forward and the eager forward run every pass; every row now takes every pass."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19, 0, 0]]
    ids, ro = torch.tensor(seqs), torch.tensor([[6], [4]])
    lids = [[10, 20, 30, 40]] * 2
    readout = CodeReadout(model.get_output_embeddings())
    g = vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True)
    assert g.exit_tau is None
    h, _, passes = g.forward_with_exit(ids, ro, readout, lids, compiled=False)
    assert passes.tolist() == [3, 3]
    assert torch.allclose(h, g.forward(ids, ro=ro, compiled=False)[:, 0], atol=1e-5, rtol=0)
    _, p_eager = VarLoopForward(model, md, num_passes=3).forward_batch([seqs[0], seqs[1][:5]], lids)
    rw, ci, pm = readout.rows(lids)
    assert torch.allclose(CodeReadout.probs_of(readout.logits(h, rw), ci, pm), torch.tensor(p_eager), atol=1e-5)

    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    mdg, mg, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    gg = vg.VarLoopGemma4Graph(copy.deepcopy(mg), mdg, num_passes=3, merge=True)
    assert gg.exit_tau is None and not gg.needs_readout_for_guard
    hg, _, pg = gg.forward_with_exit(ids, ro, CodeReadout(mg.get_output_embeddings(), softcap=gg.softcap), lids)
    assert pg.tolist() == [3, 3]
    assert torch.allclose(hg, gg.forward(ids, ro=ro)[:, 0], atol=1e-5, rtol=0)


def test_exit_decision_the_same_in_every_engine_and_a_nan_gate_runs_every_pass(tmp_path):
    """The eager forward compared the gate's probability with tau in double precision, the graph forwards in float32
    (a probability equal to tau in float32 went deep in one and exited in the other), and a NaN probability exited
    after pass 1 in both. Every engine now compares in float32, and a NaN runs every pass."""
    import math

    from basal import varloop as vl

    v = float(torch.tensor(0.88, dtype=torch.float32))  # 0.8799999952316284
    tau = math.nextafter(v, 1.0)  # above v in double, v in float32
    assert torch.tensor(tau, dtype=torch.float32).item() == v
    assert vl.needs_deep([v, 0.5, float("nan"), 0.95], tau).tolist() == [False, True, True, False]

    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]]
    ids = torch.tensor([s + [0] * (7 - len(s)) for s in seqs])
    ro = torch.tensor([[len(s) - 1] for s in seqs])
    lids = [[10, 20, 30, 40]] * 2
    readout = CodeReadout(model.get_output_embeddings())
    for bias, want in ((math.log(v / (1 - v)), 1), (float("nan"), 3)):
        wb._write_tiny_core_gate(md, D=64, bias_logit=0.0)
        gate = vl.CoreGateProbe.from_dir(md, "cpu")
        gate.fc1_w.zero_()
        gate.fc2_w.zero_()
        gate.fc2_b.fill_(bias)  # P(pass 1 correct) = v (float32) for every row, or NaN
        if want == 1:
            assert torch.equal(gate.prob(torch.randn(2, 64)), torch.full((2,), v))
        vf = VarLoopForward(model, md, num_passes=3)
        g = vg.VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True)
        vf.core_gate = g.core_gate = gate
        vf.forward_batch(seqs, lids, exit_tau=tau)
        assert vf.last_exit_stats["deep"] == (0 if want == 1 else 2)
        _, _, passes = g.forward_with_exit(ids, ro, readout, lids, tau=tau, compiled=False)
        assert passes.tolist() == [want, want]


def test_eager_looped_forward_refuses_coda_and_core_layers_of_other_types(tmp_path):
    """Under shared prefixes the eager looped forward keeps Coda pass 1's keys in the slots of Core pass 2 and trims
    the sliding ones; where a Coda layer and the Core layer at its offset differ in type, a full-attention layer's keys
    were trimmed to the window (the request failed). Such a layout is refused at load; a matching one is served."""
    S, F = "sliding_attention", "full_attention"
    md, model = wb._save_layout(tmp_path / "odd", [S, F, S, S, S, F, F, S])  # Coda 6 (full) vs Core 2 (sliding)
    for f in list(md.glob("v6*")) + [md / "core_gate_head.safetensors"]:
        f.unlink()
    with pytest.raises(ValueError, match="Coda layer 6 and Core layer 2 differ in attention type"):
        VarLoopForward(model, md, num_passes=2)
    md, model = wb._save_layout(tmp_path / "even", [S, F, S, F, S, S, S, F])
    for f in list(md.glob("v6*")) + [md / "core_gate_head.safetensors"]:
        f.unlink()
    vf = VarLoopForward(model, md, num_passes=2)
    pre = torch.randint(2, 100, (30,), generator=torch.Generator().manual_seed(1)).tolist()  # (longer than the window)
    toks, lids = [pre + [7, 8, 9], pre + [11, 12]], [[20, 21, 22]] * 2
    whole = vf.forward_batch(toks, lids, num_passes=1)[1]
    shared = vf._run_soam_group(toks, lids, num_passes=2, exit_tau=0.0)  # every question exits after pass 1
    assert torch.allclose(torch.tensor(whole), torch.tensor(shared), atol=1e-5)


def test_inert_varloop_settings_turn_neither_the_serving_policy_nor_the_signature(tmp_path, monkeypatch):
    """VARLOOP_WORKSET on a MoE model, or WorkSet / PostCoda Clean CD / the pass-1 guard with one pass, do nothing; they
    still made the model a V6/V7 operating point (prefix sharing and the caches off) and entered the signature."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)  # (a MoE model)
    monkeypatch.setenv("VARLOOP_WORKSET", "1")
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    assert g._has_moe and not g.uses_v6v7_operating_point and g.signature_options() is None
    dense = copy.deepcopy(model)
    for layer in dense.model.language_model.layers:
        layer.enable_moe_block = False
    g = vg.VarLoopGemma4Graph(copy.deepcopy(dense), md, num_passes=2, merge=True)
    assert g.uses_v6v7_operating_point and g.signature_options()["workset"] is True  # (dense: WorkSet acts)
    for env in ("VARLOOP_WORKSET", "VARLOOP_POSTCODA_CLEAN_CD", "VARLOOP_P1_CONF_GUARD"):
        monkeypatch.delenv("VARLOOP_WORKSET", raising=False)
        monkeypatch.setenv(env, "1" if env == "VARLOOP_WORKSET" else "0.5")
        g1 = vg.VarLoopGemma4Graph(copy.deepcopy(dense), md, num_passes=1, merge=True)
        assert not g1.uses_v6v7_operating_point and g1.signature_options() is None, env
        assert vg.VarLoopGemma4Graph(copy.deepcopy(dense), md, num_passes=2, merge=True).uses_v6v7_operating_point, env
        monkeypatch.delenv(env)
    wb._write_tiny_v6_controller(md, D=64)  # (a V6 controller: the operating point at any pass count)
    assert vg.VarLoopGemma4Graph(copy.deepcopy(dense), md, num_passes=1, merge=True).uses_v6v7_operating_point


def test_varloop_json_validated():
    """varloop.json's numbers were taken as int() / float() of whatever was there (12.7 layers read as 12, a Coda of
    no layers, default_passes above max_passes, a NaN or negative rms_eps); such a file is now refused with what is
    wrong. The shipped files' values load as before; other keys stay metadata."""
    from basal.varloop import VarLoopConfig

    ok = {"n_prelude": 12, "n_block2": 12, "n_block3": 12, "n_coda": 12, "gate_rank": 128, "default_passes": 2,
          "max_passes": 4, "rms_eps": 1e-06, "arch": "gemma4", "use_pass_embed": True, "version": "6"}
    c = VarLoopConfig.from_dict(ok)
    assert (c.n_core, c.n_total, c.default_passes, c.rms_eps) == (24, 48, 2, 1e-06)
    assert VarLoopConfig.from_dict({"n_prelude": 1, "n_block2": 1, "n_block3": 1, "n_coda": 1}).max_passes == 5
    for bad, msg in (({"n_coda": 0}, "n_coda must be a whole number >= 1"),
                     ({"n_block2": 12.7}, "n_block2 must be a whole number"),
                     ({"n_prelude": -1}, "n_prelude must be a whole number >= 0"),
                     ({"max_passes": True}, "max_passes must be a whole number"),
                     ({"default_passes": 5}, "default_passes 5 is above max_passes 4"),
                     ({"rms_eps": float("nan")}, "rms_eps must be a finite number > 0"),
                     ({"rms_eps": -1e-6}, "rms_eps must be a finite number > 0"),
                     ({"gate_rank": 0}, "gate_rank must be a whole number >= 1")):
        with pytest.raises(ValueError, match=msg):
            VarLoopConfig.from_dict({**ok, **bad})
    with pytest.raises(ValueError, match="n_block3 is missing"):
        VarLoopConfig.from_dict({k: v for k, v in ok.items() if k != "n_block3"})


def test_looped_exit_decided_by_each_question_codes_for_repeated_prompts(tmp_path):
    """Two questions with one prompt and different codes were packed as one row (prefix sharing), and the early exit of
    both was decided on the first question's codes; each is now its own row and decides on its own codes."""
    from basal.engine import looped_exit_rows, v6v7_serving_policy

    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    prompt, lids = list(range(3, 30)), [[4, 14, 24], [5, 77]]
    g1 = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, exit_tau=0.0)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g1.softcap)
    ids, ro = torch.tensor([prompt, prompt]), torch.tensor([[26], [26]])
    _, p1, _ = g1.forward_with_exit(ids, ro, readout, lids)
    conf = [float(p1[0].max()), float(p1[1, :2].max())]
    assert abs(conf[0] - conf[1]) > 1e-3
    tau = sum(conf) / 2  # one question exits after pass 1, the other runs both passes
    g = vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True, exit_tau=tau)
    shared = v6v7_serving_policy(False, True, None, False, False, 0, None, "row", looped_exit=looped_exit_rows(g, False))[0]
    be = _graph_backend(model, g, shared=shared, v6v7_op=True)
    units = be._units([([prompt, prompt], lids)])
    assert [len(u[1]) for u in units] == [1, 1]
    both = be.run_shared([([prompt, prompt], lids)])[0]
    for q, x in zip(both, lids):
        alone = be.run_shared([([prompt], [x])])[0][0]
        assert torch.allclose(torch.tensor(q), torch.tensor(alone), atol=1e-5, rtol=0)
    old = _graph_backend(model, g, shared=True, v6v7_op=False)  # (before: one row, the first question's codes decide)
    assert [len(u[1]) for u in old._units([([prompt, prompt], lids)])] == [2]


def _rewrite(path, edit):
    from safetensors.torch import load_file, save_file
    sd = load_file(str(path))
    edit(sd)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path))


@pytest.mark.parametrize("edit,msg", [
    (lambda sd: [sd.__setitem__(k, sd[k][..., :-1].clone()) for k in list(sd) if k.endswith(".reader")],
     r"0\.q\.reader has shape \(63,\), expected \(64,\)"),
    (lambda sd: sd.__setitem__("1.mlp.keep.weight", sd["1.mlp.keep.weight"][:32].clone()),
     r"1\.mlp\.keep\.weight has shape"),
    (lambda sd: sd.__setitem__("2.q.reader", sd["0.q.reader"].clone()),
     r"gates for Core layer 2, and varloop\.json has 2 Core layers"),
    (lambda sd: sd.pop("1.v.gain.weight"), r"no 1\.v\.gain\.weight"),
], ids=["another hidden size", "a projection of another width", "gates for more Core layers", "a missing tensor"])
def test_cross_loop_gates_checked_at_load(tmp_path, edit, msg):
    """varloop_gates.safetensors is checked against the model and varloop.json when it loads: a file for another model
    loaded and failed only at pass 2 or later (with early exit, on a request's hard items only), and gates for layers
    the Core does not have were left out."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True)
    VarLoopForward(model, md, num_passes=2)  # (the file as written loads)
    _rewrite(md / vl.VARLOOP_GATES_FILE, edit)
    for make in (lambda: VarLoopForward(model, md, num_passes=2),
                 lambda: vg.VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True)):
        with pytest.raises(ValueError, match=msg):
            make()


def test_core_gate_head_checked_at_load(tmp_path):
    """core_gate_head.safetensors is checked against the model's hidden size when it loads (a head for another model
    failed at the first request that reached the gate), and a first-layer bias, which the probe does not add, is
    refused unless it is zero."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    wb._write_tiny_core_gate(md, D=64, non_constant=True)
    assert vl.CoreGateProbe.from_dir(md, "cpu", hidden_size=64) is not None  # (with a zero fc1.bias)
    wb._write_tiny_core_gate(md, D=32, non_constant=True)
    with pytest.raises(ValueError, match=r"norm\.weight has shape \(32,\), expected \(64,\)"):
        VarLoopForward(model, md, num_passes=2)
    with pytest.raises(ValueError, match=r"norm\.weight has shape \(32,\), expected \(64,\)"):
        vg.VarLoopGemma4Graph(copy.deepcopy(model), md, num_passes=2, merge=True)
    wb._write_tiny_core_gate(md, D=64, non_constant=True)
    _rewrite(md / vl.CORE_GATE_HEAD_FILE, lambda sd: sd["fc1.bias"].fill_(0.5))
    with pytest.raises(ValueError, match="fc1.bias is not zero"):
        vl.CoreGateProbe.from_dir(md, "cpu", hidden_size=64)


def _save_long_coda(tmp_path, types, layout):
    """A tiny Gemma 4 looped model with the given layer types and (prelude, block 2, block 3, Coda) layout."""
    import json

    from safetensors.torch import save_file

    model = tv._TinyGemma4Model(types, D=64, window=4, seed=17).eval()
    _, sd = tv._make_gate_state_dict(layout[1] + layout[2], 64, 16, awaken=True, seed=18)
    md = tmp_path / "long_coda"
    md.mkdir(parents=True)
    (md / vl.VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": layout[0], "n_block2": layout[1], "n_block3": layout[2], "n_coda": layout[3], "gate_rank": 16,
        "default_passes": 2, "max_passes": 4, "rms_eps": 1e-6, "arch": "gemma4"}))
    save_file(sd, str(md / vl.VARLOOP_GATES_FILE))
    return md, model


def test_a_coda_longer_than_the_core_is_refused_where_its_shared_slots_differ_in_type(tmp_path):
    """Shared prefixes keep Coda pass 1's keys in the logical slots after Core pass 1: with a Coda longer than the Core,
    past Core pass 2's, in those of later passes or of the last Coda. Where those layers differ in attention type, the
    eager forward cut a full layer's keys to the window and failed at the first shared-prefix request; it is refused
    at load, as a Coda layer and its Core layer of different types are. Where they agree, it serves shared prefixes
    as whole prompts."""
    S, F = "sliding_attention", "full_attention"
    md, model = _save_long_coda(tmp_path / "odd", [S, F, S, F, S, S, S, F, F], (1, 1, 1, 6))
    with pytest.raises(ValueError, match="Coda layer 5 and Coda layer 3 differ in attention type"):
        VarLoopForward(model, md, num_passes=2)
    md, model = _save_long_coda(tmp_path / "even", [S, F, S, F, S, F, S], (1, 1, 1, 4))
    prefix = [4, 15, 29, 31, 42, 51]
    toks, lids = [prefix + [60, 61, 62], prefix + [70, 71]], [[10, 20, 30]] * 2
    for T in (2, 3):
        vf = VarLoopForward(model, md, num_passes=T, exit_tau=0.0)
        _, whole = vf.forward_batch(toks, lids, two_way=False)
        assert torch.allclose(torch.tensor(vf._run_soam_group(toks, lids)), torch.tensor(whole), atol=1e-5)


def test_riccati_step_reads_nothing_on_the_host_and_settles_each_token_alone(monkeypatch):
    """VARLOOP_RICCATI_RHO's step read the batch's smallest scale on the host (.item(), which a captured CUDA graph
    cannot run: GraphBackend captures a looped Gemma 4 model's shared-prompt forwards) and branched on it for the whole
    batch, so a token within its cap went through the mixing (equal up to rounding) whenever any token of any row was
    past its cap. It now settles each token by its own scale, on the device."""
    gen = torch.Generator().manual_seed(4)
    h_prev = torch.randn(2, 5, 16, generator=gen)
    d_prev = torch.randn(2, 5, 16, generator=gen) * 0.1
    h_cand = h_prev + torch.randn(2, 5, 16, generator=gen) * 0.01  # (row 0: within its cap)
    h_cand[1] = h_prev[1] + torch.randn(5, 16, generator=gen) * 5.0  # (row 1: far past it)

    def no_host_read(self):
        raise AssertionError("a host read in the Riccati step")
    monkeypatch.setattr(torch.Tensor, "item", no_host_read)
    out, d = vg._riccati_step(h_cand, h_prev, d_prev, rho=1.0)
    alone, d_alone = vg._riccati_step(h_cand[:1], h_prev[:1], d_prev[:1], rho=1.0)
    monkeypatch.undo()
    assert torch.equal(out[0], h_cand[0]) and torch.equal(alone[0], h_cand[0])
    assert torch.equal(d[0], d_alone[0]) and torch.equal(d[0], h_cand[0] - h_prev[0])
    assert not torch.equal(out[1], h_cand[1])  # (row 1 is damped, as before)


def test_looped_gemma4_forwards_that_read_on_the_host_say_so(tmp_path, monkeypatch):
    """GraphBackend captures a looped Gemma 4 model's fixed-pass forwards on first use when prefix sharing is on (no
    V6/V7 controller): the pass-2 suffix graphs and the shared roots. Its MoE layers' per-expert fallback (a GPU before
    sm90, or FP8 experts before sm89) picks the experts on the host (torch.unique, .item()), which a capture cannot
    run, and the first such request failed. The graph says why (capture_blocker), and GraphBackend runs those forwards
    without a graph. (On the CPU every MoE layer runs the fallback; a dense model has none.)"""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "moe", n_layers=8, D=64, awaken=True)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    assert "per-expert fallback" in g.capture_blocker()
    monkeypatch.setattr(vg.vk, "_can_grouped_mm", lambda *a: True)
    assert g.capture_blocker() is None
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path / "dense", n_layers=8, D=64, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    monkeypatch.setattr(vg.vk, "_can_grouped_mm", lambda *a: False)
    assert vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True).capture_blocker() is None


def test_graph_backend_runs_a_forward_it_cannot_capture_without_a_graph():
    """GraphBackend._capture with a capture_blocker: the forward runs eagerly and is kept for its shape (as on a
    serving lane), instead of a capture that fails on the forward's host read."""
    from basal.engine import GraphBackend, _EagerGraph

    be = object.__new__(GraphBackend)
    be._deferred, be.frozen, be.graphs = None, False, {}
    be.capture_blocker = "its MoE layers run the per-expert fallback here"
    x = torch.arange(4.0)
    calls = []

    def fn(t):
        calls.append(1)
        return t * 2
    g, static, out = be._capture(("p", 1, 4), fn, x)
    assert isinstance(g, _EagerGraph) and torch.equal(out, x * 2)
    x += 1
    g.replay()
    assert torch.equal(out, x * 2) and len(calls) == 2


def test_unused_gemma4_graph_names_are_gone(tmp_path):
    """Dead code in the Gemma 4 looped graph: `_gemma4_rms` (no caller; `_rms` picks the kernel or the reference) and
    `VarLoopGemma4Graph.logical_types` (no reader) are gone."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, D=64, awaken=True)
    assert not hasattr(vg, "_gemma4_rms")
    assert not hasattr(vg.VarLoopGemma4Graph(model, md, num_passes=2, merge=True), "logical_types")


def test_llama_gated_step_takes_no_unread_gate_rank():
    """The Llama graph's pass-2+ gated layer step took the gate rank and never read it: the parameter is gone, and the
    gated forwards (eager and through the step) still run (the rest of this file and tests/test_varloop.py)."""
    import inspect

    params = list(inspect.signature(vg._llama_gated_layer_step).parameters)
    assert "gates_rank" not in params
    assert params[params.index("meta") + 1] == "gate_eps"


def test_unread_shared_kv_setting_is_gone(monkeypatch):
    """VARLOOP_SHARED_KV was parsed into the runtime settings and never read; the field is gone, and setting it changes
    nothing (the decision-rules signature is unchanged: tests/test_decision_rules_signature.py)."""
    import dataclasses

    monkeypatch.setenv("VARLOOP_SHARED_KV", "1")
    assert "shared_kv" not in {f.name for f in dataclasses.fields(vg.VarLoopRuntimeConfig)}
    assert len(vg._workset_cfg(default_v6=False)) == 5  # (workset, suffix, top-k, workset_coda, taps)
