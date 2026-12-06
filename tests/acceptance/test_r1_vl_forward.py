"""Acceptance tests for the VarLoop forward-logic findings VL-01 .. VL-10 of the first 3.0.5 review round.

Each test is written from the reviewer's scenario (tiny seeded fixtures of tests/test_varloop.py and
tests/test_varloop_cortex.py, CPU only unless marked) and checks what the reviewer found, not how it was fixed."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch.overrides import TorchFunctionMode

from basal import varloop as vl
from basal import varloop_graph as vg
from basal.readout import CodeReadout
from tests import test_varloop as tv
from tests import test_varloop_cortex as tvc

S, F = "sliding_attention", "full_attention"


@pytest.fixture(autouse=True)
def _clean_varloop_env(monkeypatch, tmp_path):
    """Every VARLOOP_* variable unset (each test sets only the ones of its scenario); caches in the test's folder."""
    for k in list(os.environ):
        if k.startswith("VARLOOP_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))


def _dense(model):
    """The reviewer's dense fixture: the tiny Gemma 4 model with MoE switched off on every layer."""
    for layer in model.model.language_model.layers:
        layer.enable_moe_block = False
    return model


def _gemma_dir(tmp_path: Path, types, seed=17):
    """_save_varloop_gemma4_files with chosen layer types (8 layers: 2 prelude, 2 + 2 core, 2 coda)."""
    model = tv._TinyGemma4Model(types, D=64, window=4, softcap=30.0, seed=seed).eval()
    _, sd = tv._make_gate_state_dict(4, 64, 16, awaken=True, seed=seed + 1)
    md = tmp_path / f"vl_gemma4_{seed}"
    md.mkdir(parents=True, exist_ok=True)
    (md / vl.VARLOOP_CONFIG_FILE).write_text(json.dumps({
        "n_prelude": 2, "n_block2": 2, "n_block3": 2, "n_coda": 2, "gate_rank": 16,
        "default_passes": 2, "max_passes": 4, "rms_eps": 1e-6, "arch": "gemma4",
    }), encoding="utf-8")
    save_file(sd, str(md / vl.VARLOOP_GATES_FILE))
    return md, model


def _rows(rows, L=None):
    """Right-padded ids [B, L] (pad 0) and the last-token readout [B, 1] of each row."""
    L = L or max(len(r) for r in rows)
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.as_tensor(r)
    ro = torch.tensor([[len(r) - 1] for r in rows])
    return ids, ro


# ---------------------------------------------------------------------------------------------------------------
# VL-01: WorkSet selection depends on the batch's padded width
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [2, 3])
def test_r1_vl_01__workset_answer_does_not_depend_on_padding_or_batch_mates(tmp_path, T):
    """The reviewer's fixture: _save_varloop_gemma4_files (default seed) with MoE off, the tiny V6 controller and a
    core gate of bias -3 (every row goes deep), V6 defaults (WorkSet 256 + 256, exit 0.88), two-way rows. A 540-token
    row alone, right-padded to 632, and batched with a 632-token row (consecutive torch.randint(1, 100) draws of
    generator seed 411) must give the same answer, probabilities and pass count. Reported: code 20's probability went
    from 0.504552 alone to 0.499159 next to the longer row, which flipped the winner to code 121."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path)
    _dense(model)
    tvc._write_tiny_v6_controller(md, D=64)
    tvc._write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=T, merge=True)
    assert g.exit_tau == 0.88 and g.rt_cfg.workset and not g._has_moe
    assert (g.rt_cfg.workset_suffix, g.rt_cfg.workset_topk) == (256, 256)
    gen = torch.Generator().manual_seed(411)
    r1 = torch.randint(1, 100, (540,), generator=gen)
    r2 = torch.randint(1, 100, (632,), generator=gen)
    rd = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    lids = [20, 121]

    def run(rows, L=None):
        ids, ro = _rows(rows, L)
        twl = ro[:, 0].clone()  # two-way rows: read both ways up to their last token
        return g.forward_with_exit(ids, ro, rd, [lids] * len(rows), twl=twl)

    h_a, p_a, n_a = run([r1])
    h_p, p_p, n_p = run([r1], L=632)
    h_b, p_b, n_b = run([r1, r2])
    assert int(n_a[0]) == int(n_p[0]) == int(n_b[0]) == T
    for name, p in (("right-padded", p_p[0]), ("batched with a 632-token row", p_b[0])):
        assert torch.allclose(p, p_a[0], atol=1e-4), f"{name}: {p.tolist()} vs alone {p_a[0].tolist()}"
        assert int(p.argmax()) == int(p_a[0].argmax()), f"{name}: the winning code changed"
    assert torch.allclose(h_b[0], h_a[0], atol=1e-3, rtol=1e-3), (h_b[0] - h_a[0]).abs().max()


# ---------------------------------------------------------------------------------------------------------------
# VL-02: no salience captured when the last global Core layer is in block 2
# ---------------------------------------------------------------------------------------------------------------
def test_r1_vl_02__workset_runs_when_last_global_core_layer_is_in_block_2(tmp_path, monkeypatch):
    """Core = layers 2..5, block 2 = layers 2-3, block 3 = layers 4-5. With layer 3 the last global Core layer
    (block 3 all sliding), the fixed WorkSet forward raised AttributeError and the adaptive one TypeError."""
    monkeypatch.setenv("VARLOOP_WORKSET", "1")
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    md, model = _gemma_dir(tmp_path, [S, F, S, F, S, S, S, F])
    _dense(model)
    tvc._write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    g = vg.VarLoopGemma4Graph(model, md, num_passes=2, exit_tau=0.88, merge=True)
    assert g.rt_cfg.workset and not g._has_moe
    ids = torch.arange(1, 17).unsqueeze(0)  # L = 16 > 4 + 4: the WorkSet path
    ro = torch.tensor([[15]])
    fixed = g.forward(ids, ro=ro)[:, 0]
    rd = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    h, p, n = g.forward_with_exit(ids, ro, rd, [[4, 14, 24]])
    assert int(n[0]) == 2
    assert torch.isfinite(fixed).all() and torch.isfinite(h).all() and torch.isfinite(p).all()
    # every row deep: the fixed and the adaptive forward compute the same thing
    assert torch.allclose(fixed, h, atol=1e-4, rtol=1e-4), (fixed - h).abs().max()


# ---------------------------------------------------------------------------------------------------------------
# VL-03: VARLOOP_WORKSET_CODA read by the fixed forward only
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("coda", ["0", "1"])
def test_r1_vl_03__fixed_and_adaptive_workset_agree_on_workset_coda(tmp_path, monkeypatch, coda):
    """With every row on the deep path, the fixed-pass and the adaptive WorkSet forward must give the same hidden
    state whatever VARLOOP_WORKSET_CODA says (reported: toggling it moved fixed-pass values by up to 0.6952 and the
    adaptive ones by exactly zero), and the signature must record the effective setting. A clear refusal of
    VARLOOP_WORKSET_CODA=1 at start-up also removes the disagreement."""
    monkeypatch.setenv("VARLOOP_WORKSET", "1")
    monkeypatch.setenv("VARLOOP_WORKSET_SUFFIX", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_TOPK", "4")
    monkeypatch.setenv("VARLOOP_WORKSET_CODA", coda)
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path)
    _dense(model)
    tvc._write_tiny_core_gate(md, D=64, bias_logit=-3.0)
    try:
        g = vg.VarLoopGemma4Graph(model, md, num_passes=2, exit_tau=0.88, merge=True)
    except ValueError as e:  # refusing the setting one of the two forwards ignores is a fix too
        assert coda == "1" and "VARLOOP_WORKSET_CODA" in str(e), e
        return
    gen = torch.Generator().manual_seed(5)
    ids = torch.randint(1, 100, (1, 20), generator=gen)
    ro = torch.tensor([[19]])
    fixed = g.forward(ids, ro=ro)[:, 0]
    rd = CodeReadout(model.get_output_embeddings(), softcap=g.softcap)
    h, _, n = g.forward_with_exit(ids, ro, rd, [[4, 14, 24]])
    assert int(n[0]) == 2
    assert torch.allclose(fixed, h, atol=1e-4, rtol=1e-4), f"VARLOOP_WORKSET_CODA={coda}: {(fixed - h).abs().max()}"
    sig = g.signature_options() or {}
    assert sig.get("workset_coda", False) == (coda == "1")


# ---------------------------------------------------------------------------------------------------------------
# VL-04: VARLOOP_CD_REF=prev changes the signature but not the eager / Llama graph numerics
# ---------------------------------------------------------------------------------------------------------------
def _cd_ref_outputs(build, run, monkeypatch):
    out, sig = {}, {}
    for ref in ("first", "prev"):
        monkeypatch.setenv("VARLOOP_CD_REF", ref)
        try:
            eng = build()
        except (ValueError, SystemExit) as e:  # a clear refusal of "prev" where it is not implemented is a fix
            assert ref == "prev" and "prev" in str(e).lower(), e
            return None, None
        out[ref], sig[ref] = run(eng), eng.signature_options()
    return out, sig


def test_r1_vl_04__cd_ref_prev_is_applied_or_refused_in_eager_forward(tmp_path, monkeypatch):
    """Three passes with LoopCD (omega 0.5): pass 1 and the previous pass differ, so VARLOOP_CD_REF=prev must change
    the eager VarLoopForward's hidden state (or be refused), not only its signature."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    seqs = [[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19]]
    out, sig = _cd_ref_outputs(lambda: vl.VarLoopForward(copy.deepcopy(model), md, num_passes=3, contrast_omega=0.5),
                               lambda e: e.forward_batch(seqs)[0], monkeypatch)
    if out is None:
        return
    assert sig["first"] != sig["prev"]
    assert (out["first"] - out["prev"]).abs().max() > 1e-5, "VARLOOP_CD_REF=prev changed the signature only"


def test_r1_vl_04__cd_ref_prev_is_applied_or_refused_in_llama_graph(tmp_path, monkeypatch):
    """The same for VarLoopLlamaGraph (plain forward, three passes, LoopCD omega 0.5)."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    ids = torch.tensor([[5, 12, 23, 7, 9, 14, 3], [5, 12, 41, 8, 19, 0, 0]])
    ro = torch.tensor([[6], [4]])
    out, sig = _cd_ref_outputs(
        lambda: vg.VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=3, compile=False, merge=True,
                                     contrast_omega=0.5),
        lambda e: e.forward(ids, ro=ro, compiled=False)[:, 0], monkeypatch)
    if out is None:
        return
    assert sig["first"] != sig["prev"]
    assert (out["first"] - out["prev"]).abs().max() > 1e-5, "VARLOOP_CD_REF=prev changed the signature only"


# ---------------------------------------------------------------------------------------------------------------
# VL-05: early exit only on plain units
# ---------------------------------------------------------------------------------------------------------------
def _llama_graph_backend(model, vlg, state_cache_gb):
    """A CPU GraphBackend around a VarLoopLlamaGraph (as tests/test_llama_graph.py builds one for LlamaGraph), its
    prefix sharing and state cache resolved by the start-up policy GraphBackend.__init__ applies (v6v7_serving_policy,
    with the looped early-exit rows where the engine passes them)."""
    import inspect
    from basal import engine
    from basal.engine import GraphBackend, StateCache
    kw = {}
    if "looped_exit" in inspect.signature(engine.v6v7_serving_policy).parameters:
        kw["looped_exit"] = engine.looped_exit_rows(vlg, flat=True)
    v6v7_op = bool(getattr(vlg, "uses_v6v7_operating_point", False))
    shared, prefix, used_gb, _ = engine.v6v7_serving_policy(
        v6v7_op, True, None, False, False, state_cache_gb, None, "row", state_cache_dir=None, **kw)
    be = GraphBackend.__new__(GraphBackend)
    be._init_packing(torch.device("cpu"), shared=shared)
    be.model, be.tok = model, SimpleNamespace(pad_token_id=0)
    be.llama = be.varloop_graph = vlg
    be.gemma = be.gdn = be.lean = None
    be.llama_flat, be.flex, be._staging, be.stream = True, True, None, None
    be.pb, be.prefix = None, prefix
    be.state_cache = StateCache(used_gb * 2**30) if used_gb else None
    be.PLAIN_LENS = be.LENS = be.SUFFIX_LENS = (4,)
    be.TREE_ROWS = be.BATCHES = (1,)
    be.SUFFIX, be.one_forward = 4, 1 << 30
    be.TOKEN_BUDGET = 1024
    be.SHARE_SPLIT_ROOTS = False
    be.kv_shapes = list(vlg.kv_shapes)
    be.fwd, be.fwd_sfx = vlg.forward, vlg.forward_suffix
    be.softcap = None
    be.head = model.get_output_embeddings().weight.detach()
    be.encode = lambda ps: [list(p) for p in ps]
    return be


def test_r1_vl_05__exit_tau_applies_to_tree_and_cached_units(tmp_path):
    """A non-V6 looped Llama served with exit_tau (0: every row exits at pass 1) and --state-cache-gb 8: a question
    asked alone decides its early exit; the same question grouped with another over a state cut ran as a tree unit
    and, asked again, from the state cache, every pass and no exit decision. Its probabilities must not depend on
    that (the engine may also turn the cache off at start-up so that every question decides its own exit)."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True, seed=11)
    vlg = vg.VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=3, exit_tau=0.0, compile=False, merge=True)
    be = _llama_graph_backend(model, vlg, state_cache_gb=8)
    root = [5, 12, 23, 7, 9, 14, 3, 21]
    p1, p2 = root + [31, 42], root + [44, 51, 60]
    l1, l2 = [4, 14, 24], [8, 18, 28]
    alone = torch.tensor(be.run_shared([([p1], [l1])])[0][0])
    grouped = torch.tensor(be.run_shared([([p1, p2], [l1, l2], len(root))])[0][0])  # cache on: a tree unit
    again = torch.tensor(be.run_shared([([p1, p2], [l1, l2], len(root))])[0][0])  # cache on: a cached unit
    assert torch.allclose(grouped, alone, atol=1e-5), f"grouped {grouped.tolist()} vs alone {alone.tolist()}"
    assert torch.allclose(again, alone, atol=1e-5), f"asked again {again.tolist()} vs alone {alone.tolist()}"


# ---------------------------------------------------------------------------------------------------------------
# VL-06: the eager looped forward reads a prefix_bidir model causally
# ---------------------------------------------------------------------------------------------------------------
def _with_tokenizer(md):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {f"t{i}": i for i in range(128)}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1").save_pretrained(md)


def test_r1_vl_06__eager_looped_forward_reads_prefix_both_ways_or_refuses(tmp_path):
    """A looped checkpoint whose basal.json sets "prefix_bidir": the eager engine must either refuse it at start-up
    or read the state prefix both ways. Reported: it was accepted and the prefix silently read one way, so a request
    with a state cut gave exactly the answer of a request without one."""
    from basal.engine import EagerBackend
    md, _, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, seed=33)
    _with_tokenizer(md)
    (md / "basal.json").write_text(json.dumps({"prompt": 2, "prefix_bidir": {"max_prefix": 64}}), encoding="utf-8")
    try:
        be = EagerBackend(str(md), dtype="float32", device="cpu", varloop_passes=2)
    except (ValueError, SystemExit) as e:
        assert "prefix" in str(e).lower(), e
        return
    root = [5, 6, 7, 8, 9, 10, 11, 12]
    toks = [root + [20, 21], root + [30, 31, 32]]
    lids = [[40, 41, 42], [40, 41, 42]]
    causal = torch.tensor(be.run_shared([(toks, lids)])[0])
    cut = torch.tensor(be.run_shared([(toks, lids, len(root))])[0])
    assert (cut - causal).abs().max() > 1e-6, "prefix_bidir accepted but the state prefix was read one way"


# ---------------------------------------------------------------------------------------------------------------
# VL-07: the eager looped forward ignores CHUNK / MAX_BATCH_TOKENS
# ---------------------------------------------------------------------------------------------------------------
def _tokens_per_forward(model):
    """Padded tokens of every key projection call (one per layer and forward): [B * S, ...]."""
    seen, hooks = [], []
    for layer in model.model.layers:
        hooks.append(layer.self_attn.k_proj.register_forward_hook(
            lambda m, args, out: seen.append(args[0].shape[0] * args[0].shape[1])))
    return seen, hooks


def test_r1_vl_07__two_way_rows_split_within_max_batch_tokens(tmp_path, monkeypatch):
    """Twelve 12-token questions read two-way (whole rows, one forward each batch): with MAX_BATCH_TOKENS lowered to
    48, no forward may hold more than 48 padded tokens, and the answers stay the same."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    vf = vl.VarLoopForward(copy.deepcopy(model), md, num_passes=2, two_way={"max_prompt": 64, "max_record": 4096})
    gen = torch.Generator().manual_seed(6)
    toks = [torch.randint(2, 120, (12,), generator=gen).tolist() for _ in range(12)]
    lids = [[4, 14, 24]] * len(toks)
    ref = torch.tensor(vf.run_groups([(toks, lids)])[0])
    monkeypatch.setattr(vl.VarLoopForward, "MAX_BATCH_TOKENS", 48)
    seen, hooks = _tokens_per_forward(vf.model)
    try:
        got = torch.tensor(vf.run_groups([(toks, lids)])[0])
    finally:
        for h in hooks:
            h.remove()
    assert max(seen) <= 48, f"a forward held {max(seen)} padded tokens with MAX_BATCH_TOKENS = 48"
    assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max()


@pytest.mark.xfail(strict=True, reason="VL-07: for 3.1: the eager one-way looped forward still runs "
                   "shared-prefix questions as one batch beyond MAX_BATCH_TOKENS; no launch "
                   "model reaches it (both cortex checkpoints ship a V6 controller, which "
                   "VarLoopForward refuses at load)")
def test_r1_vl_07__questions_split_within_max_batch_tokens(tmp_path, monkeypatch):
    """Twelve questions over a short shared state: with MAX_BATCH_TOKENS lowered to 16, no forward of the looped eager
    engine may hold more than 16 padded tokens (the plain eager path splits there), and the answers stay the same."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    vf = vl.VarLoopForward(copy.deepcopy(model), md, num_passes=2)
    root = [5, 12, 23, 7, 9, 14, 3, 21]
    gen = torch.Generator().manual_seed(7)
    toks = [root + torch.randint(30, 120, (4,), generator=gen).tolist() for _ in range(12)]
    lids = [[4, 14, 24]] * len(toks)
    ref = torch.tensor(vf.run_groups([(toks, lids)])[0])
    monkeypatch.setattr(vl.VarLoopForward, "MAX_BATCH_TOKENS", 16)
    seen, hooks = _tokens_per_forward(vf.model)
    try:
        got = torch.tensor(vf.run_groups([(toks, lids)])[0])
    finally:
        for h in hooks:
            h.remove()
    assert max(seen) <= 16, f"a forward held {max(seen)} padded tokens with MAX_BATCH_TOKENS = 16"
    assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max()


@pytest.mark.xfail(strict=True, reason="VL-07: for 3.1: the eager one-way looped forward still prefills a state "
                   "longer than CHUNK in one forward; no launch model reaches it, and "
                   "chunking would change long-state rounding")
def test_r1_vl_07__long_state_prefilled_in_chunk_parts(tmp_path, monkeypatch):
    """A 40-token state with two questions: with CHUNK lowered to 16, the looped eager engine must prefill it in parts
    of at most 16 tokens (the plain eager path's CHUNK), with the same answers."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    vf = vl.VarLoopForward(copy.deepcopy(model), md, num_passes=2)
    gen = torch.Generator().manual_seed(8)
    root = torch.randint(30, 120, (40,), generator=gen).tolist()
    toks = [root + [20, 21], root + [30, 31, 32]]
    lids = [[4, 14, 24]] * len(toks)
    ref = torch.tensor(vf.run_groups([(toks, lids)])[0])
    monkeypatch.setattr(vl.VarLoopForward, "CHUNK", 16)
    seen, hooks = _tokens_per_forward(vf.model)
    try:
        got = torch.tensor(vf.run_groups([(toks, lids)])[0])
    finally:
        for h in hooks:
            h.remove()
    assert max(seen) <= 16, f"a forward held {max(seen)} tokens with CHUNK = 16"
    assert torch.allclose(got, ref, atol=1e-4), (got - ref).abs().max()


# ---------------------------------------------------------------------------------------------------------------
# VL-08: a partial pass-2 LoRA is dropped silently
# ---------------------------------------------------------------------------------------------------------------
def _pass2_lora(md, D, layers, files=("json", "st")):
    R = 4
    g = torch.Generator().manual_seed(3)
    if "json" in files:
        (md / vl.PASS2_LORA_CONFIG).write_text(json.dumps({
            "rank": R, "alpha": 16.0, "rslora": True, "core_start": 1, "core_end": 3}), encoding="utf-8")
    if "st" in files:
        sd = {}
        for li in layers:
            sd[f"core.{li}.self_attn.q_proj.lora_A"] = torch.randn(R, D, generator=g) * 0.1
            sd[f"core.{li}.self_attn.q_proj.lora_B"] = torch.randn(D, R, generator=g) * 0.1
        save_file(sd, str(md / vl.PASS2_LORA_FILE))


def _refused(build):
    try:
        build()
    except (ValueError, SystemExit, RuntimeError, KeyError, FileNotFoundError) as e:
        assert "lora" in str(e).lower() or "pass2" in str(e).lower() or "pass-2" in str(e).lower(), e
        return True
    return False


@pytest.mark.parametrize("case", ["safetensors_only", "json_only", "keys_match_no_layer"])
def test_r1_vl_08__partial_or_unmatched_pass2_lora_is_refused(tmp_path, case):
    """A pass-2 LoRA with one of its two files, or whose keys name no Core layer, must not load silently as no LoRA
    at all, in the eager forward or in the Llama graph."""
    md, model, _, _ = tv._save_varloop_llama(tmp_path, n_layers=4, awaken=True, bias=True)
    D = model.config.hidden_size
    if case == "safetensors_only":
        _pass2_lora(md, D, (1, 2), files=("st",))
    elif case == "json_only":
        _pass2_lora(md, D, (1, 2), files=("json",))
    else:
        _pass2_lora(md, D, (7, 9))  # the Core is layers 1..2: these keys match nothing
    assert _refused(lambda: vl.VarLoopForward(copy.deepcopy(model), md, num_passes=2)), "eager: dropped silently"
    assert _refused(lambda: vg.VarLoopLlamaGraph(copy.deepcopy(model), md, num_passes=2, compile=False, merge=True)), \
        "Llama graph: dropped silently"


# ---------------------------------------------------------------------------------------------------------------
# VL-09: the CUDA attention fallback drops the sliding window
# ---------------------------------------------------------------------------------------------------------------
class _AsCuda(torch.Tensor):
    """A CPU tensor that reports is_cuda, to run the CUDA branch of the attention in Python on the CPU (as the
    reviewer did): the branch's own torch calls run on CPU data."""

    @property
    def is_cuda(self):
        return True


def _six_rows(D, dtype, device="cpu"):
    q = torch.zeros(1, 1, 6, D, dtype=dtype, device=device)
    k = torch.zeros(1, 1, 6, D, dtype=dtype, device=device)
    v = torch.arange(6, dtype=dtype, device=device)[None, None, :, None].expand(1, 1, 6, D).contiguous()
    return q, k, v


def _graph(tmp_path):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path)
    return vg.VarLoopGemma4Graph(_dense(model), md, num_passes=2, merge=True)


@pytest.mark.parametrize("dtype,D", [(torch.float32, 16), (torch.bfloat16, 288)])
def test_r1_vl_09__cuda_fallback_attention_keeps_the_sliding_window(tmp_path, dtype, D):
    """Six value rows 0..5 with uniform attention and a two-token window: query i reads rows i-1 and i, so the last
    query must give 4.5. The fallback taken when FlashAttention 2 is ineligible (float32, or a head above 256) gave
    2.5 (full causal attention, no window)."""
    g = _graph(tmp_path)
    q, k, v = (x.as_subclass(_AsCuda) for x in _six_rows(D, dtype))
    try:
        o = g._attend(q, k, v, None, 1.0, is_causal_plain=True, sliding_window=2)
    except (ValueError, NotImplementedError) as e:  # refusing the windowed fallback is a fix too
        assert "window" in str(e).lower(), e
        return
    got = o.float().as_subclass(torch.Tensor)[0, 0, :, 0]
    want = torch.tensor([0.0, 0.5, 1.5, 2.5, 3.5, 4.5])
    assert torch.allclose(got, want, atol=2e-2), f"{got.tolist()} (want {want.tolist()})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype,D", [(torch.float32, 64), (torch.bfloat16, 288)])
def test_r1_vl_09__cuda_fallback_attention_keeps_the_sliding_window_on_gpu(tmp_path, dtype, D):
    """The same on a CUDA device, against explicit masked attention."""
    g = _graph(tmp_path)
    q, k, v = _six_rows(D, dtype, "cuda")
    o = g._attend(q, k, v, None, 1.0, is_causal_plain=True, sliding_window=2)
    got = o.float()[0, 0, :, 0].cpu()
    assert torch.allclose(got, torch.tensor([0.0, 0.5, 1.5, 2.5, 3.5, 4.5]), atol=2e-2), got.tolist()


# ---------------------------------------------------------------------------------------------------------------
# VL-10: _plain_masks builds an unused L x L mask
# ---------------------------------------------------------------------------------------------------------------
class _CudaOnCpu(TorchFunctionMode):
    """Runs factory calls for a CUDA device on the CPU and records the largest tensor any torch call returns."""

    def __init__(self):
        super().__init__()
        self.largest = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        d = kwargs.get("device")
        if d is not None and torch.device(d).type == "cuda":
            kwargs["device"] = "cpu"
        out = func(*args, **kwargs)
        if isinstance(out, torch.Tensor):
            self.largest = max(self.largest, out.numel())
        return out


def test_r1_vl_10__mask_free_plain_masks_build_no_quadratic_tensor(tmp_path):
    """Causal reading on a half-precision CUDA model with the fast kernels off: _plain_masks returns no attention mask
    for either layer type (the FlashAttention / causal path), so it must not build the L x L position difference and
    causal matrix first (9 GiB at L = 32,768). Run on the CPU with the device reported as CUDA."""
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path)
    g = vg.VarLoopGemma4Graph(_dense(model).to(torch.bfloat16), md, num_passes=2, merge=True)
    assert not g.rt_cfg.fast_kernels
    L = 1024
    mode = _CudaOnCpu()
    with mode:
        masks = g._plain_masks(1, L, torch.device("cuda"), twl=None)
    assert masks.get("sliding_attention") is None and masks.get("full_attention") is None
    assert mode.largest < L * L, f"built a tensor of {mode.largest} elements for masks it does not return"
