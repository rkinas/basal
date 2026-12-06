"""Acceptance tests for review findings on the engines: the looped (VarLoop) forwards, the V6/V7 controller, the FP8
lossless merge and the long lane. Each test is written from the finding's scenario and runs on CPU stubs or the tiny
models of tests/test_varloop.py, unless it says it needs CUDA."""
import pytest
import torch

from basal.varloop import VarLoopForward
from basal.varloop_graph import VarLoopGemma4Graph, VarLoopLlamaGraph
from tests.test_varloop import _save_varloop_gemma4_files, _save_varloop_llama

LLAMA_SEQS = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]]
GEMMA_SEQS = [[2, 5, 8, 11, 14, 17, 20, 23, 26], [2, 5, 8, 11, 40, 41, 42]]



def _padded(seqs):
    S = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (S - len(s)) for s in seqs])
    lens = [len(s) for s in seqs]
    ro = torch.tensor([[n - 1] for n in lens], dtype=torch.long)
    twl = torch.tensor([n - 1 for n in lens], dtype=torch.long)
    return ids, ro, twl


# ---------------------------------------------------------------------------
# H4: the eager looped forward must read two-way on the layers bidir_layers names, also when bidir_layers leaves out
# the representative layer through which the two-way mask is built (layer 0 on Llama, the first full layer on Gemma 4)
# ---------------------------------------------------------------------------
def test_mk_h4__llama_eager_two_way_matches_graph_when_bidir_layers_omit_layer_0(tmp_path):
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    bidir = [1, 2, 3]
    vf = VarLoopForward(model, md, num_passes=3, bidir_layers=bidir)
    eager_tw, _ = vf.forward_batch(LLAMA_SEQS, two_way=True)
    eager_causal, _ = vf.forward_batch(LLAMA_SEQS, two_way=False)
    # the reviewer's symptom: the "two-way" read equals the causal one exactly
    assert (eager_tw - eager_causal).abs().max() > 1e-3, "eager two-way read is the causal read"
    ids, ro, twl = _padded(LLAMA_SEQS)
    vg = VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True, bidir_layers=bidir)
    graph_tw = vg.forward(ids, ro=ro, twl=twl, compiled=False)[:, 0]
    assert torch.allclose(eager_tw, graph_tw, atol=1e-5, rtol=1e-5), \
        f"eager vs graph max diff {(eager_tw - graph_tw).abs().max()}"


def test_mk_h4__llama_eager_and_graph_agree_over_bidir_layer_subsets(tmp_path):
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    ids, ro, twl = _padded(LLAMA_SEQS)
    for bidir in ([1, 2, 3], [2], [0, 3], [0, 1, 2, 3], None):
        vf = VarLoopForward(model, md, num_passes=2, bidir_layers=bidir)
        eager_tw, _ = vf.forward_batch(LLAMA_SEQS, two_way=True)
        vg = VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True, bidir_layers=bidir)
        graph_tw = vg.forward(ids, ro=ro, twl=twl, compiled=False)[:, 0]
        assert torch.allclose(eager_tw, graph_tw, atol=1e-5, rtol=1e-5), \
            f"bidir_layers={bidir}: eager vs graph max diff {(eager_tw - graph_tw).abs().max()}"


def test_mk_h4__gemma4_eager_two_way_matches_graph_when_bidir_layers_omit_the_first_full_layer(tmp_path):
    # layer types alternate sliding / full: layer 1 is the first full_attention layer, left out here
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    bidir = [3, 5, 7]
    vf = VarLoopForward(model, md, num_passes=2, bidir_layers=bidir)
    eager_tw, _ = vf.forward_batch(GEMMA_SEQS, two_way=True)
    eager_causal, _ = vf.forward_batch(GEMMA_SEQS, two_way=False)
    assert (eager_tw - eager_causal).abs().max() > 1e-3, "eager two-way read is the causal read"
    ids, ro, twl = _padded(GEMMA_SEQS)
    vg = VarLoopGemma4Graph(model, md, num_passes=2, merge=True, bidir_layers=bidir)
    graph_tw = vg.forward(ids, ro=ro, twl=twl)[:, 0]
    assert torch.allclose(eager_tw, graph_tw, atol=1e-5, rtol=1e-5), \
        f"eager vs graph max diff {(eager_tw - graph_tw).abs().max()}"


# ---------------------------------------------------------------------------
# M18: the looped Gemma 4 attention must not call torch's FlashAttention-2 op where torch has none (a CUDA build
# without FlashAttention, pre-sm80 GPUs): the SDPA fallback serves it. Simulated on CPU: the tensors report CUDA, the
# op exists (as in every build) but has no kernel for them, as on a build without FlashAttention.
# ---------------------------------------------------------------------------
class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _plain(t):
    return t.as_subclass(torch.Tensor)


def test_mk_m18__looped_gemma4_attention_falls_back_to_sdpa_without_flash_attention(tmp_path, monkeypatch):
    import torch.nn.functional as F

    from basal import engine
    monkeypatch.setattr(engine, "torch_varlen_available", lambda dtype: "this torch is built without FlashAttention")
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    vg = VarLoopGemma4Graph(model, md, num_passes=2, merge=True)
    g = torch.Generator().manual_seed(3)
    q, k, v = (torch.randn(1, h, 9, 16, generator=g).to(torch.bfloat16) for h in (4, 2, 2))
    scale = 16 ** -0.5
    kr, vr = k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
    for window in (None, 4):
        qc, kc, vc = (t.as_subclass(_ReportsCuda) for t in (q, k, v))
        got = _plain(vg._attend(qc, kc, vc, None, scale, is_causal_plain=True, sliding_window=window))
        i = torch.arange(9)
        allowed = (i[:, None] >= i[None, :]) & ((i[:, None] - i[None, :]) < (window or 9))
        want = F.scaled_dot_product_attention(q.float(), kr.float(), vr.float(), attn_mask=allowed, scale=scale)
        assert torch.allclose(got.float(), want, atol=2e-2), f"window={window}: {(got.float() - want).abs().max()}"


# ---------------------------------------------------------------------------
# M19: rows kept at their pass-1 answer by the pass-1 confidence guard must not pay for the deep passes, and must not
# be counted as deep (passes used, exit statistics)
# ---------------------------------------------------------------------------
GUARD_ROWS = [[2, 5, 8, 11, 14, 17, 20, 23, 26], [2, 5, 8, 11, 40, 41, 42], [9, 3, 30, 31, 7, 6], [12, 44, 13, 2, 50]]
GUARD_LIDS = [4, 14, 24]


def _guarded_run(tmp_path, monkeypatch):
    """The tiny looped Gemma 4 with the pass-1 guard at the median pass-1 confidence of GUARD_ROWS (no tau): the rows
    it keeps, the forward's passes and stats, the row counts of the deep passes' layer steps, and the reference
    answers (pass 1 alone, every row deep)."""
    from basal.readout import CodeReadout
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    ids, ro, twl = _padded(GUARD_ROWS)
    lids = [GUARD_LIDS] * len(GUARD_ROWS)
    T = 3
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", "0")
    g0 = VarLoopGemma4Graph(model, md, num_passes=T, merge=True)
    readout = CodeReadout(model.get_output_embeddings(), softcap=g0.softcap)
    _, p1, _ = g0.forward_with_exit(ids, ro, readout, lids, twl=twl, num_passes=1)
    _, p_deep, _ = g0.forward_with_exit(ids, ro, readout, lids, twl=twl)  # no guard, no tau: every row deep
    conf1 = p1.max(dim=-1).values
    guard = float(conf1.median())
    kept = conf1 >= guard
    assert 0 < int(kept.sum()) < len(GUARD_ROWS), conf1
    monkeypatch.setenv("VARLOOP_P1_CONF_GUARD", repr(guard))
    g = VarLoopGemma4Graph(model, md, num_passes=T, merge=True)
    assert g.rt_cfg.p1_conf_guard == guard and g.exit_tau is None
    deep_rows = []
    real = g._layer_step

    def spy(*a, **kw):
        if (kw.get("pass_idx") or 0) >= 1:
            deep_rows.append(int(a[2].shape[0]))
        return real(*a, **kw)
    monkeypatch.setattr(g, "_layer_step", spy)
    _, p, passes = g.forward_with_exit(ids, ro, readout, lids, twl=twl)
    return dict(T=T, kept=kept, passes=passes, stats=g.last_exit_stats, deep_rows=deep_rows, p=p, p1=p1,
                p_deep=p_deep)


def test_mk_m19__rows_kept_by_the_pass1_guard_are_not_counted_deep(tmp_path, monkeypatch):
    """Rows the guard keeps are answered from pass 1: they must report one pass and not count as deep in the stats,
    and every row keeps its answer (pass 1 for the kept rows, the deep passes for the others)."""
    r = _guarded_run(tmp_path, monkeypatch)
    kept, T = r["kept"], r["T"]
    assert r["passes"].tolist() == [1 if k else T for k in kept.tolist()], (r["passes"].tolist(), kept.tolist())
    assert r["stats"]["deep"] == int((~kept).sum()), r["stats"]
    assert torch.allclose(r["p"][kept], r["p1"][kept], atol=1e-5)
    assert torch.allclose(r["p"][~kept], r["p_deep"][~kept], atol=1e-5)


@pytest.mark.xfail(strict=True, reason="MK-M19: for 3.1: skipping the deep passes is not bit-preserving")
def test_mk_m19__rows_kept_by_the_pass1_guard_skip_the_deep_passes(tmp_path, monkeypatch):
    """The review's waste: guarded rows paid for passes 2..T before being replaced by their pass-1 answer. The deep
    passes must run on the rows the guard does not keep only. Left for 3.1: running the guard first changes which
    rows share the deep-pass batch, and so the rounding of a multi-row request."""
    r = _guarded_run(tmp_path, monkeypatch)
    n_deep = int((~r["kept"]).sum())
    assert r["deep_rows"] and max(r["deep_rows"]) == n_deep, \
        f"deep passes ran on {max(r['deep_rows'])} rows, {n_deep} need them"


# ---------------------------------------------------------------------------
# M20: a gate-only or up-only overlay of a V6 / V7 controller must be applied on the fused gate-up path (each half as
# the single-projection path applies it), or refused at load; it must not load cleanly and be dropped
# ---------------------------------------------------------------------------
D_G4 = 64


def _ctrl_base(g, D):
    return {
        "tau_anchor": torch.randn(4, D, generator=g) * 0.2,
        "coda_skip_norm.weight": torch.ones(D),
        "coda_skip_gate.weight": torch.randn(D, D, generator=g) * 0.1,
        "coda_skip_gate.bias": torch.randn(D, generator=g) * 0.05,
        "coda_hist_query": torch.randn(D, generator=g) * 0.2,
        "coda_hist_bias": torch.zeros(4),
    }


def _tau_lora(g, pref, D, out, R=4):
    return {f"{pref}.lora_A": torch.randn(R, D, generator=g) * 0.3,
            f"{pref}.lora_B": torch.randn(out, R, generator=g) * 0.3,
            f"{pref}.tau_gate": torch.randn(4, R, generator=g) * 0.2}


def _mole(g, pref, D, out, K=4, R=4):
    return {f"{pref}.lora_A": torch.randn(K, R, D, generator=g) * 0.3,
            f"{pref}.lora_B": torch.randn(K, out, R, generator=g) * 0.3,
            f"{pref}.router_w": torch.randn(K, D, generator=g) * 0.3,
            f"{pref}.router_phi": torch.randn(4, K, generator=g) * 0.3}


def _load_or_refused(md):
    """The controller of md; refused at load (an accepted outcome, the projection named), the test is skipped."""
    from basal import v6v7_ext as v67
    try:
        return v67.PackedV6V7Controller.from_dir(md, "cpu")
    except ValueError as e:
        assert "gate" in str(e) or "up" in str(e), e
        pytest.skip(f"refused at load: {e}")


def _split_reference(apply_one, x, gu):
    half = gu.shape[-1] // 2
    return torch.cat([apply_one("gate", gu[..., :half]), apply_one("up", gu[..., half:])], dim=-1)


def test_mk_m20__v6_gate_only_deep_overlay_is_applied_on_the_fused_gate_up(tmp_path):
    from safetensors.torch import save_file

    from basal import v6v7_ext as v67
    D, inter, g = 32, 48, torch.Generator().manual_seed(5)
    sd = _ctrl_base(g, D) | _tau_lora(g, "deep_overlays.core_3_mlp_gate_proj", D, inter)
    save_file(sd, str(tmp_path / v67.V6_CTRL_FILE))
    ctrl = _load_or_refused(tmp_path)
    x, gu = torch.randn(5, D, generator=g), torch.randn(5, 2 * inter, generator=g)
    out = ctrl.apply_core_gu(3, 2, x, gu)
    want = _split_reference(lambda s, y: ctrl.apply_core(3, s, 2, x, y), x, gu)
    assert not torch.equal(want, gu)  # the overlay does change the gate half
    assert torch.allclose(out, want, atol=1e-6), "the gate-only overlay was dropped on the fused gate-up path"


def test_mk_m20__v7_up_only_mole_overlay_is_applied_on_the_fused_gate_up(tmp_path):
    from safetensors.torch import save_file

    from basal import v6v7_ext as v67
    D, inter, g = 32, 48, torch.Generator().manual_seed(6)
    sd = _ctrl_base(g, D) | _mole(g, "mole_overlays.mole_2_mlp_up_proj", D, inter)
    save_file(sd, str(tmp_path / v67.V7_CTRL_FILE))
    ctrl = _load_or_refused(tmp_path)
    x, gu = torch.randn(5, D, generator=g), torch.randn(5, 2 * inter, generator=g)
    out = ctrl.apply_core_gu(2, 1, x, gu)
    want = _split_reference(lambda s, y: ctrl.apply_core(2, s, 1, x, y), x, gu)
    assert not torch.equal(want, gu)
    assert torch.allclose(out, want, atol=1e-6), "the up-only overlay was dropped on the fused gate-up path"


def test_mk_m20__gate_only_coda_overlay_is_applied_on_the_fused_gate_up(tmp_path):
    from safetensors.torch import save_file

    from basal import v6v7_ext as v67
    D, inter, g = 32, 48, torch.Generator().manual_seed(7)
    sd = _ctrl_base(g, D) | _tau_lora(g, "coda_overlays.coda_6_mlp_gate_proj", D, inter)
    save_file(sd, str(tmp_path / v67.V6_CTRL_FILE))
    ctrl = _load_or_refused(tmp_path)
    x, gu = torch.randn(5, D, generator=g), torch.randn(5, 2 * inter, generator=g)
    out = ctrl.apply_coda_gu(6, 2, x, gu)
    want = _split_reference(lambda s, y: ctrl.apply_coda(6, s, 2, x, y), x, gu)
    assert not torch.equal(want, gu)
    assert torch.allclose(out, want, atol=1e-6), "the gate-only Coda overlay was dropped on the fused gate-up path"


def test_mk_m20__a_gate_only_overlay_changes_the_looped_gemma4_answer(tmp_path):
    """End to end: the looped Gemma 4 graph (fused gate-up) with a V6 controller whose only Core overlay is on
    gate_proj reads otherwise than with the same controller without it."""
    import shutil

    from safetensors.torch import save_file

    from basal import v6v7_ext as v67
    md, model, _, _ = _save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    inter = model.model.language_model.layers[3].mlp.gate_proj.out_features
    g = torch.Generator().manual_seed(8)
    base = _ctrl_base(g, D_G4)
    overlay = _tau_lora(g, "deep_overlays.core_3_mlp_gate_proj", D_G4, inter)
    md_plain = tmp_path / "plain"
    shutil.copytree(md, md_plain)
    save_file(base, str(md_plain / v67.V6_CTRL_FILE))
    save_file(base | overlay, str(md / v67.V6_CTRL_FILE))
    ids, ro, twl = _padded(GEMMA_SEQS)
    try:
        g_over = VarLoopGemma4Graph(model, md, num_passes=3, merge=True)
    except ValueError as e:  # refused at load: accepted
        assert "gate" in str(e) or "up" in str(e), e
        return
    h_over = g_over.forward(ids, ro=ro, twl=twl)[:, 0]
    h_plain = VarLoopGemma4Graph(model, md_plain, num_passes=3, merge=True).forward(ids, ro=ro, twl=twl)[:, 0]
    assert (h_over - h_plain).abs().max() > 1e-4, "the gate-only overlay loaded and was never applied"


# ---------------------------------------------------------------------------
# M21: varloop_gates.safetensors and core_gate_head.safetensors are shape-checked at load: a file that does not fit
# the model is refused with the file named, not failed on pass 2 of the hard items only
# ---------------------------------------------------------------------------
def _write_gates(md, n_core, hidden, rank=16):
    from safetensors.torch import save_file

    from basal.varloop import VARLOOP_GATES_FILE
    from tests.test_varloop import _make_gate_state_dict
    _, sd = _make_gate_state_dict(n_core, hidden, rank, awaken=True, seed=99)
    save_file(sd, str(md / VARLOOP_GATES_FILE))


def test_mk_m21__gates_file_for_another_hidden_size_is_refused_at_load(tmp_path):
    md, model, cfg, _ = _save_varloop_llama(tmp_path, n_layers=4, hidden=64, awaken=True)
    _write_gates(md, cfg.n_core, hidden=32)
    with pytest.raises(ValueError, match="varloop_gates"):
        VarLoopForward(model, md, num_passes=3)
    with pytest.raises(ValueError, match="varloop_gates"):
        VarLoopLlamaGraph(model, md, num_passes=3, compile=False, merge=True)


def test_mk_m21__gates_file_with_extra_layers_is_refused_at_load(tmp_path):
    md, model, cfg, _ = _save_varloop_llama(tmp_path, n_layers=4, hidden=64, awaken=True)
    _write_gates(md, cfg.n_core + 1, hidden=64)
    with pytest.raises(ValueError, match="varloop_gates"):
        VarLoopForward(model, md, num_passes=3)


def test_mk_m21__core_gate_head_for_another_hidden_size_is_refused_at_load(tmp_path):
    from tests.test_varloop_cortex import _write_tiny_core_gate
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, hidden=64, awaken=True)
    _write_tiny_core_gate(md, D=32, non_constant=True)
    with pytest.raises(ValueError, match="core_gate_head"):
        VarLoopForward(model, md, num_passes=3, exit_tau=0.5)


# ---------------------------------------------------------------------------
# M22: the lossless FP8 merge (ModelOpt FP8 checkpoint, q/k/v and gate/up) does not keep every FP8 weight twice
# ---------------------------------------------------------------------------
def _fp8_bytes(*modules):
    seen = {}
    for mod in modules:
        for t in list(mod.buffers()) + list(mod.parameters()):
            if t.dtype == torch.float8_e4m3fn:
                s = t.untyped_storage()
                seen[s.data_ptr()] = s.nbytes()
    return sum(seen.values())


def _merged_modules(g):
    out = [m for m, _ in list(g.qkv.values()) + list(g.gu.values())]
    return out + ([g.kv_last[0]] if g.kv_last is not None else [])


def test_mk_m22__lossless_fp8_merge_keeps_each_fp8_weight_once(tmp_path):
    from basal.engine import load_modelopt_fp8
    from basal.llama_graph import LlamaGraph
    from basal.llama_kernels import LosslessMergedFP8Linear
    from tests.test_fp8 import fp8_checkpoint
    fp8_checkpoint(tmp_path)
    m = load_modelopt_fp8(tmp_path, "cpu", torch.float32)
    before = _fp8_bytes(m)
    ids = torch.randint(3, 60, (2, 11))
    with torch.no_grad():
        ref = m.model(input_ids=ids, use_cache=False).last_hidden_state
    g = LlamaGraph(m, compile=False, merge=True)
    merged = _merged_modules(g)
    assert merged and all(isinstance(x, LosslessMergedFP8Linear) for x in merged)
    after = _fp8_bytes(m, *merged)
    assert after <= before, f"FP8 weight bytes {before} -> {after} ({after / before:.2f}x) after the merge"
    with torch.no_grad():
        assert torch.allclose(g.forward(ids), ref, atol=1e-4)
        assert torch.allclose(m.model(input_ids=ids, use_cache=False).last_hidden_state, ref, atol=1e-5)


def test_mk_m22__looped_llama_lossless_fp8_merge_keeps_each_fp8_weight_once(tmp_path):
    from basal.engine import FP8Linear
    md, model, _, _ = _save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers."):
            w = mod.weight.detach().float()
            ws = w.abs().max() / 448.0
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child,
                    FP8Linear((w / ws).to(torch.float8_e4m3fn), ws, torch.tensor(0.05), mod.bias.detach().clone()))
    before = _fp8_bytes(model)
    vg = VarLoopLlamaGraph(model, md, num_passes=2, compile=False, merge=True)
    merged = _merged_modules(vg)
    assert merged
    after = _fp8_bytes(model, *merged)
    assert after <= before, f"FP8 weight bytes {before} -> {after} ({after / before:.2f}x) after the merge"


# ---------------------------------------------------------------------------
# M23: the long lane runs pass 1 of a root once per call, also when the group was split into parts (units), as the
# main lane does, not once per part
# ---------------------------------------------------------------------------
def test_mk_m23__long_lane_runs_pass1_of_a_split_root_once(tmp_path):
    import random

    from tests.test_engine import tiny
    from tests.test_engine16 import Stub

    class Split(Stub):
        BRANCH_TOKENS = 10  # two questions of five tokens per part: 16 questions are 8 parts over one root

    rnd = random.Random(23)
    root = [1] + [rnd.randrange(3, 50) for _ in range(59)]  # 60 tokens, beyond the largest graph (48)
    prompts = [root + [rnd.randrange(3, 50) for _ in range(5)] for _ in range(16)]
    lids = [[7, 8]] * 16
    be = Split(tiny())
    groups = [(prompts, lids)]
    assert len(be._units(groups)) == 8
    embedded = []
    hook = be.model.model.embed_tokens.register_forward_hook(lambda mod, inp, out: embedded.append(inp[0].numel()))
    try:
        long = be.run_long(groups, between=lambda i: None)
    finally:
        hook.remove()
    main = be.run_shared(groups)
    for a, b in zip(main[0], long[0]):
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5)
    branch_tokens = sum(len(p) - len(root) for p in prompts)
    assert sum(embedded) <= len(root) + branch_tokens, \
        f"{sum(embedded)} tokens forwarded: the root's {len(root)} tokens {(sum(embedded) - branch_tokens) / len(root):.0f} times"
