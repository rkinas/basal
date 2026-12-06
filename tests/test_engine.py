"""Shared-prefix packing is exactly equivalent to separate forward passes (tiny random model, CPU)."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from basal.engine import GraphBackend, MPSBackend, _block_plan, cascade_ok


class Stub(GraphBackend):
    def __init__(self, model):  # no loading, no CUDA graphs
        self.model, self.dev, self._wrows = model, torch.device("cpu"), {}


class MPSStub(MPSBackend):
    def __init__(self, model):  # the real __init__ minus loading, on the CPU (--mode mps --device cpu)
        self.model, self.dev, self._wrows, self.shared = model, torch.device("cpu"), {}, True
        self.tok = type("Tok", (), {"pad_token_id": 0})()


def tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128)
    m = LlamaForCausalLM(cfg).eval()
    m.config._attn_implementation = "sdpa"
    return m


def eager_shared(be, pack, lids):
    """Readout of one packed row in a single eager masked forward (the reference for the masked graphs)."""
    t, pp, sg, last, par = pack
    h = be._forward_masked(torch.tensor([t], device=be.dev), be._mask_from_seg(torch.tensor([sg], device=be.dev), [par]),
                           torch.tensor([pp], device=be.dev))[0, last]
    return be._readout(h, lids)


def separate(m, toks, lids):
    """Reference: one forward per prompt, full log-softmax over the vocabulary, softmax over the letters."""
    out = []
    with torch.no_grad():
        for t, ids in zip(toks, lids):
            lp = torch.log_softmax(m(input_ids=torch.tensor([t])).logits[0, -1].float(), -1)
            out.append(torch.softmax(lp[ids], -1))
    return out


def test_pack():
    ids, pos, seg, last, par = GraphBackend._pack([[1, 2, 3, 4, 5], [1, 2, 3, 7, 8, 9]])
    assert ids == [1, 2, 3, 4, 5, 7, 8, 9] and pos == [0, 1, 2, 3, 4, 3, 4, 5]
    assert seg == [0, 0, 0, 1, 1, 2, 2, 2] and last == [4, 7] and par == [-1, 0, 0]


def test_pack_cut_of_zero_is_no_cut():
    """A cut of 0 tokens packs as no cut (as in 2.5.3), not as an empty root block."""
    toks = [[1, 2, 3, 4, 5], [1, 2, 3, 7, 8, 9]]
    assert GraphBackend._pack(toks, cut=0) == GraphBackend._pack(toks) == GraphBackend._pack(toks, cut=None)


def test_pack_trie_shares_nested_prefixes():
    """state | question 1 (two orders) | question 2 (two orders): the question text is shared by its orders."""
    s, q1, q2 = [1, 2, 3], [10, 11], [20, 21]
    toks = [s + q1 + [4, 5], s + q1 + [5, 4], s + q2 + [4, 5], s + q2 + [5, 4]]
    ids, pos, seg, last, par = GraphBackend._pack(toks)
    assert len(ids) == 3 + 2 * (2 + 2 * 2) and par == [-1, 0, 1, 1, 0, 4, 4]
    for m, tk in enumerate(toks):  # each readout's visible tokens (ancestors + own block) are exactly its prompt
        chain, b = [], seg[last[m]]
        while b >= 0:
            chain.append(b); b = par[b]
        seen = [ids[i] for i in range(last[m] + 1) if seg[i] in chain]
        assert seen == tk and pos[last[m]] == len(tk) - 1


def test_shared_equals_separate():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    m = LlamaForCausalLM(cfg).eval()
    m.config._attn_implementation = "sdpa"
    be = Stub(m)
    a, b = [1, 5, 9, 11, 3, 4, 6], [1, 5, 9, 11, 3, 8, 2, 7]
    ids, pos, seg, last, par = GraphBackend._pack([a, b])
    h = be._forward_masked(torch.tensor([ids + [0] * 3]), be._mask_from_seg(torch.tensor([seg + [-1] * 3]), [par]),
                           torch.tensor([pos + [0] * 3]))
    with torch.no_grad():
        ha = m.model(input_ids=torch.tensor([a])).last_hidden_state[0, -1]
        hb = m.model(input_ids=torch.tensor([b])).last_hidden_state[0, -1]
    assert torch.allclose(h[0, last[0]], ha, atol=1e-4) and torch.allclose(h[0, last[1]], hb, atol=1e-4)


def test_soam_many_branches_equal_separate():
    """Every question x option order of a request packed into one row over the state (SOAM) equals separate prompts,
    with the row-only readout, including a row bisected because it exceeds the largest length."""
    m = tiny()
    be = Stub(m)
    state = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14]
    toks = [state + [20 + q, 21, 30 + o, 31 - o, 40 + q, 41] for q in range(5) for o in range(2)]
    toks.append(list(toks[0]))  # a duplicate prompt reads out at the same position
    lids = [[7, 8, 9] if q % 2 else [7, 8] for q in range(5) for o in range(2)] + [[7, 8]]
    ref = separate(m, toks, lids)
    for lens in ([64], [24]):  # 24 < packed length: the two passes over the root's KV cache
        be.LENS = lens
        units = be._units([(toks, lids)])
        assert len(units) == 1
        probs = [eager_shared(be, pk, ul) if lens == [64] else be._long(pk, ul) for pk, ul, k, a in units]
        res = GraphBackend._assemble([(toks, lids)], units, probs)[0]
        for r, e in zip(res, ref):
            assert torch.allclose(torch.tensor(r), e, atol=1e-5)
    # prompts without a common first token have no root to share: a long group is bisected
    be.LENS = [24]
    other = [[2] + t[1:] for t in toks[:4]]
    units = be._units([(toks[:4] + other, lids[:4] * 2)])
    assert len(units) > 1 and all(pk[4].count(-1) == 1 or len(pk[0]) <= 24 for pk, *_ in units)
    res = GraphBackend._assemble([(toks[:4] + other, lids[:4] * 2)], units, [be._long(pk, ul) for pk, ul, *_ in units])[0]
    for r, e in zip(res, separate(m, toks[:4] + other, lids[:4] * 2)):
        assert torch.allclose(torch.tensor(r), e, atol=1e-5)


def test_mps_backend_on_cpu_equals_separate():
    """The packed engine without CUDA graphs (MPSBackend) run on the CPU: several requests in one call, rows padded on
    the right to the longest, each request's state shared by its questions and option orders, and a request over the
    largest length through the long path; every readout equals its prompt run alone."""
    m = tiny()
    be = MPSStub(m)
    s1, s2 = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14], [2, 7, 8, 10, 15, 16]
    g1 = ([s1 + [20 + q, 21, 30 + o, 31 - o, 40 + q] for q in range(3) for o in range(2)], [[7, 8]] * 6)
    g2 = ([s2 + [22, 23, 24], s2 + [25, 26]], [[7, 8, 9], [7, 8]])
    g3 = ([[3, 4, 5]], [[7, 8]])
    groups = [g1, g2, g3]
    for lens in ([64], [12]):  # 12: g1's packed row (34 tokens) is over the largest length and takes the long path
        be.LENS = lens
        out = be.run_shared(groups)
        assert [len(r) for r in out] == [len(t) for t, _ in groups], lens  # every request, every readout
        for (toks, lids), res in zip(groups, out):
            for r, e, ids in zip(res, separate(m, toks, lids), lids):
                assert len(r) == len(ids) and torch.allclose(torch.tensor(r), e, atol=1e-5), lens


def test_mps_cpu_branch_pass_cascade_root_once():
    """On the CPU the long path's branch pass attends to the root and to each block's ancestors separately, merged by
    log-sum-exp (_cascade): a request with more tokens below its root than BRANCH_TOKENS stays one unit (the root runs
    once), its branch pass runs in parts of whole questions, and every readout equals its prompt run alone: 6 query
    heads per key / value head, questions in two option orders (nested blocks), a duplicate prompt and a prompt that
    ends at the root."""
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=12, num_key_value_heads=2, head_dim=8,
                                     max_position_embeddings=256)).eval()
    m.config._attn_implementation = "sdpa"
    be = MPSStub(m)
    be.LENS, be.BRANCH_TOKENS = [16], 24  # every unit through the long path; parts of at most 24 tokens below the root
    state = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14, 2, 7]
    toks = [state + [20 + q, 21, 22 + q, 30 + o, 31 - o] for q in range(4) for o in range(2)]  # 4 x 7 tokens below
    toks += [list(toks[0]), list(state)]  # a duplicate, and a prompt that ends at the root (read out in pass 1)
    lids = [[7, 8, 9] if k % 3 else [7, 8] for k in range(len(toks))]
    assert len(be._units([(toks, lids)])) == 1  # 28 tokens below the root > BRANCH_TOKENS: not split
    out = be.run_shared([(toks, lids)])[0]
    assert len(out) == len(toks)
    for r, e, ids in zip(out, separate(m, toks, lids), lids):
        assert len(r) == len(ids) and torch.allclose(torch.tensor(r), e, atol=1e-5)


def test_mps_cpu_cascade_large_question_split_and_padding_bound():
    """A question whose own block (with its option orders) holds more than BRANCH_TOKENS tokens is split from the
    others, so its shared block becomes a root and nothing is quadratic in a long branch; and _block_plan's batches,
    padded to their longest block, stay within `waste` x the real query-key pairs (many one-token blocks next to one
    long one)."""
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=60, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=12, num_key_value_heads=2, head_dim=8,
                                     max_position_embeddings=256)).eval()
    m.config._attn_implementation = "sdpa"
    be = MPSStub(m)
    be.LENS, be.BRANCH_TOKENS = [16], 24
    state = [1, 5, 9, 11, 3, 4, 6, 12]
    long_q = list(range(30, 58))  # 28 tokens: more than BRANCH_TOKENS in one block
    toks = [state + long_q + [20 + o, 21 - o] for o in range(2)] + [state + [40 + q, 41] for q in range(3)]
    lids = [[7, 8]] * len(toks)
    units = be._units([(toks, lids)])
    assert len(units) > 1 and all(pk[4].count(-1) == 1 for pk, *_ in units)
    for r, e in zip(be.run_shared([(toks, lids)])[0], separate(m, toks, lids)):
        assert torch.allclose(torch.tensor(r), e, atol=1e-5)
    seg = [0] * 20 + list(range(1, 41))  # one 20-token block, then 40 one-token blocks under it
    parents = [-1] + [0] * 40
    plan = _block_plan(seg, parents)
    real = 20 * 20 + 40 * 21  # query-key pairs: the long block causally, each short block over 20 ancestors + itself
    padded = sum(qi.shape[0] * qi.shape[1] * ki.shape[1] for qi, ki, _ in plan)
    assert sorted(i for qi, _, _ in plan for i in qi.flatten().tolist() if i < len(seg)) == list(range(len(seg)))
    assert padded <= 1.5 * real


def test_cascade_only_for_attention_only_models():
    """Sliding-window and linear-attention layers need more than the root's keys / values and the block's ancestors:
    those models keep the dense branch pass over the transformers cache."""
    from transformers import Gemma4TextConfig, MistralConfig, Qwen3_5TextConfig
    assert cascade_ok(LlamaConfig()) and cascade_ok(MistralConfig(sliding_window=None))
    assert not cascade_ok(MistralConfig()) and not cascade_ok(Gemma4TextConfig())
    assert not cascade_ok(Qwen3_5TextConfig())  # Gated DeltaNet (linear attention) and attention layers


def test_cascade_needs_the_cpu_flash_kernel(monkeypatch):
    """A torch without the private CPU flash op that _attention_lse calls keeps the dense branch pass."""
    import basal.engine as engine_module

    class NoFlash:
        def __getattr__(self, name):
            raise AttributeError(name)
    monkeypatch.setattr(engine_module.torch.ops, "aten", NoFlash())
    assert not cascade_ok(LlamaConfig())


def test_row_only_readout_equals_full_softmax():
    m = tiny()
    be = Stub(m)
    h = torch.randn(3, 32)
    lids = [[3, 4], [4, 5, 6], [10, 3]]
    got = be._readout(h, lids)
    lp = torch.log_softmax(m.lm_head(h).float(), -1)
    for g, ids, row in zip(got, lids, lp):
        assert len(g) == len(ids) and torch.allclose(torch.tensor(g), torch.softmax(row[ids], -1), atol=1e-6)


def test_default_device_env_override(monkeypatch):
    from basal.engine import default_device
    monkeypatch.setenv("BASAL_DEVICE", "cpu")
    assert default_device() == "cpu"
    from basal.server import parser
    assert parser().parse_args(["--mode", "eager", "--device", "mps"]).device == "mps"


def test_sglang_letter_readout_parsing_and_equivalence():
    """1.5: the SGLang backend reads the option letters' log-probabilities; their softmax equals the letter readout."""
    import torch
    from basal.engine import SGLangBackend
    logits = torch.tensor([2.0, -1.0, 0.5, 3.0, 0.0])
    lsm = torch.log_softmax(logits, -1)
    ids = [3, 0, 2]
    meta = {"output_token_ids_logprobs": [[(float(lsm[i]), i, None) for i in (0, 2, 3)]]}  # any order
    got = torch.softmax(torch.tensor(SGLangBackend._letters(meta, ids)), -1)
    ref = torch.softmax(logits[ids], -1)
    assert torch.allclose(got, ref, atol=1e-6)
    meta = {"output_token_ids_logprobs": [[(float(lsm[3]), 3, None)]]}  # a missing letter gets no mass
    assert SGLangBackend._letters(meta, [3, 1])[1] == -1e9


def test_graph_engine_sets_the_small_cublas_workspace_unless_set(monkeypatch, tmp_path):
    """Every model in the graph engine gets 8 MB cuBLAS workspaces per captured graph (CUBLAS_WORKSPACE_CONFIG,
    :4096:2) before any GEMM; a value already set (the user's, or --deterministic's :4096:8) is kept."""
    import os

    from basal.engine import GraphBackend
    for preset, want in ((None, ":4096:2"), (":4096:8", ":4096:8")):
        if preset is None:
            monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
        else:
            monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", preset)
        try:
            GraphBackend(str(tmp_path))  # no model there: it stops after the environment is set
        except Exception:
            pass
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == want


def test_graph_engine_keeps_the_compile_cache_across_reboots_unless_set(monkeypatch, tmp_path):
    """A compiling graph engine moves torch.compile's cache to ~/.cache/basal/torchinductor (Inductor's default under
    /tmp is emptied by a reboot) before anything compiles, Inductor's memoised paths with it: also when
    TORCHINDUCTOR_CACHE_DIR holds Inductor's default, which Inductor writes there itself on import (basal-serve's case).
    Kept: a value given before basal was imported (Inductor's default too), another directory set since, everything
    without compile, and the old value when the cache directory is not writable."""
    import os

    from torch._inductor.codecache import CacheBase
    from torch._inductor.runtime.cache_dir_utils import cache_dir, default_cache_dir
    from torch._inductor.utils import clear_caches

    import basal
    from basal.engine import GraphBackend
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    mine, tmp_default = tmp_path / "mine", default_cache_dir()
    default = tmp_path / "home" / ".cache" / "basal" / "torchinductor"
    for given, preset, compile, want in ((False, None, True, default), (False, tmp_default, True, default),
                                         (True, tmp_default, True, tmp_default), (False, mine, True, mine),
                                         (False, tmp_default, False, tmp_default)):
        monkeypatch.setattr(basal, "INDUCTOR_CACHE_DIR_GIVEN", given)
        if preset is None:
            monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        else:
            monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(preset))
        clear_caches()  # as in a new process: Inductor's paths memoised under the value before
        CacheBase.get_local_cache_path()
        try:
            GraphBackend(str(tmp_path), compile=compile)  # no model there: it stops after the environment is set
        except Exception:
            pass
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(want) and cache_dir() == str(want)
        assert CacheBase.get_local_cache_path().is_relative_to(want)
    if hasattr(os, "geteuid") and os.geteuid() != 0:  # root writes anywhere (POSIX directory modes)
        monkeypatch.setenv("HOME", str(tmp_path / "ro"))
        (tmp_path / "ro" / ".cache" / "basal" / "torchinductor").mkdir(parents=True, mode=0o500)
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", tmp_default)
        try:
            GraphBackend(str(tmp_path), compile=True)
        except Exception:
            pass
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == tmp_default


def test_triton_cache_follows_the_compile_cache(monkeypatch, tmp_path):
    """The compiling engine names Triton's cache directory before anything compiles: <Inductor's cache>/triton/<device>,
    where Inductor puts it only in a start that compiles one of its kernels. Before, the Triton kernels basal and fla
    launch themselves went there in a cold start and to ~/.triton/cache in every start whose graphs came from a cache
    (a restart, a prepared start), which therefore compiled them all again. A TRITON_CACHE_DIR given is kept, and
    Inductor's own kernels go to the same directory."""
    import os

    from torch._inductor.runtime.cache_dir_utils import default_cache_dir, triton_cache_dir
    from torch._inductor.utils import clear_caches

    import basal
    from basal import engine
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    dev = str(torch.cuda.current_device()) if torch.cuda.is_available() else "0"
    mine = tmp_path / "mine"
    default = tmp_path / "home" / ".cache" / "basal" / "torchinductor"
    for given, preset, triton, want in ((False, default_cache_dir(), None, default / "triton" / dev),
                                        (True, mine, None, mine / "triton" / dev),
                                        (False, default_cache_dir(), tmp_path / "t", tmp_path / "t")):
        monkeypatch.setattr(basal, "INDUCTOR_CACHE_DIR_GIVEN", given)
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(preset))
        if triton is None:
            monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
        else:
            monkeypatch.setenv("TRITON_CACHE_DIR", str(triton))
        clear_caches()
        engine.persist_compile_cache()
        assert os.environ["TRITON_CACHE_DIR"] == str(want)
        assert triton_cache_dir(int(dev)) == str(want)  # (Inductor's kernels: the same directory)
    monkeypatch.undo()
    clear_caches()


def test_backends_split_flat_readouts_with_one_helper():
    """Every backend that reads groups as one flat list splits it with engine._split (one implementation), and the
    engine keeps no test-only reference path."""
    import inspect

    import basal.engine as eng
    src = inspect.getsource(eng)
    assert src.count("out.append(flat[j: j + len(g[0])])") == 1  # in _split only
    assert not hasattr(eng.GraphBackend, "_eager_shared")
    assert eng._split([1, 2, 3, 4, 5], [([0, 0], None), ([0], None), ([0, 0], None)]) == [[1, 2], [3], [4, 5]]


def test_mps_backend_gemma4_reads_the_sliding_window():
    """--mode mps of a Gemma 4 model (basal-omni): states longer than the sliding window are read with the window in
    the sliding layers (the engine's own Gemma 4 forward, as --mode eager), so every readout equals the model's own
    forward of the prompt alone; a 4D trie mask through the transformers forward would let the sliding layers see the
    whole state."""
    import threading

    from basal.gemma4 import Gemma4Forward
    from test_gemma4_graph import tiny as gtiny
    m = gtiny("e4b", torch.float32)  # window 5
    be = MPSStub(m)
    be.g4, be.lock = Gemma4Forward(m), threading.Lock()
    be.head, be.softcap = m.lm_head, m.config.final_logit_softcapping
    state = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14, 15, 16]
    g1 = ([state + [20 + q, 21, 30 + o, 31 - o] for q in range(2) for o in range(2)], [[7, 8]] * 4)
    g2 = ([state + [22, 23]], [[7, 8, 9]])
    out = be.run_shared([g1, g2])
    for (toks, lids), res in zip([g1, g2], out):
        for r, e in zip(res, separate(m, toks, lids)):
            assert torch.allclose(torch.tensor(r), e.float(), atol=1e-5)


def test_code_rows_kept_within_their_budget(monkeypatch):
    """The fp32 code rows of each option-code set are cached in least-recently-used order within WROWS_BYTES (every set
    was kept for good), and the readouts are the same with a cache too small for one set."""
    import basal.readout as eng
    m = tiny()
    be = Stub(m)
    be.tok = type("Tok", (), {"pad_token_id": 0})()
    sets = [list(range(3, 3 + k)) for k in range(2, 12)]
    full = [be._readout(torch.randn(1, m.config.hidden_size, generator=torch.Generator().manual_seed(k)), [ids])
            for k, ids in enumerate(sets)]
    assert len(be._wrows) == len(sets)  # the default budget holds them all here
    monkeypatch.setattr(eng, "WROWS_BYTES", 4 * m.config.hidden_size * 6)  # room for a set of at most 6 rows
    be._wrows.clear()
    for k, ids in enumerate(sets):
        got = be._readout(torch.randn(1, m.config.hidden_size, generator=torch.Generator().manual_seed(k)), [ids])
        assert got == full[k]
        assert sum(int(w[0].nbytes) for w in be._wrows.values()) <= max(eng.WROWS_BYTES, 4 * m.config.hidden_size * len(ids))
    assert list(be._wrows) == [tuple(sets[-1])]  # the latest set; the older ones made room


def test_eager_codes_read_back_once():
    """The eager readout reads all prompts' code probabilities back at once (one copy to the host, not one per prompt),
    each with the values of the prompt read alone; prompts with other code sets and counts in one call."""
    import basal.engine as eng
    m = tiny()
    be = eng.EagerBackend.__new__(eng.EagerBackend)
    be.head, be.softcap = m.lm_head, None
    g = torch.Generator().manual_seed(0)
    h = torch.randn(5, m.config.hidden_size, generator=g)
    ids = [[3, 4], [3, 4], [5, 6, 7], [3, 4], [9, 10, 11, 12]]
    calls, real = [], torch.Tensor.tolist
    try:
        torch.Tensor.tolist = lambda self: calls.append(1) or real(self)
        got = be._codes(h, ids)
    finally:
        torch.Tensor.tolist = real
    assert len(calls) == 1
    for b, lid in enumerate(ids):
        want = torch.softmax(h[b] @ m.lm_head.weight[lid].float().T, -1).tolist()
        assert got[b] == want  # the prompt read alone, bit for bit


def test_backend_capabilities_come_from_one_table():
    """Every engine kind of server.MODES has its capabilities in engine.KIND_CAPS, every backend class names its kind,
    and streams / inflight are read from there (vLLM's overlapping calls as its own)."""
    import importlib
    import re
    from pathlib import Path

    import basal.engine as eng
    from basal import tpu
    from basal.gdn_graph import GDNGraphBackend, GDNMPSBackend
    from basal.server import MODES
    assert {k for k, _, _ in MODES.values()} == set(eng.KIND_CAPS)
    classes = [eng.EagerBackend, eng.GraphBackend, eng.ExitGraphBackend, eng.MPSBackend, eng.GGUFBackend,
               eng.VLLMBackend, eng.SGLangBackend, eng.MLXBackend, eng.OllamaBackend, eng.LlamaCppBackend,
               tpu.TPUBackend, GDNGraphBackend, GDNMPSBackend]
    try:  # (basal/strix.py imports Triton at load)
        classes.append(importlib.import_module("basal.strix").StrixHaloFastBackend)
    except ImportError:
        src = (Path(eng.__file__).parent / "strix.py").read_text()
        assert re.search(r'class StrixHaloFastBackend\(GraphBackend\):(.|\n)*?\n    KIND = "strix"', src)
    for cls in classes:
        be = cls.__new__(cls)
        caps = eng.KIND_CAPS[cls.KIND]
        assert (be.streams, be.inflight) == (caps.streams, caps.inflight), cls.__name__
    assert (eng.GraphBackend.__new__(eng.GraphBackend).inflight, GDNMPSBackend.__new__(GDNMPSBackend).inflight) == (2, 1)


def test_mps_refuses_shared_prefixes_through_the_transformers_forward_of_a_sliding_model(monkeypatch):
    """The C1 class: --mode mps sharing prefixes through one mask of the transformers forward (the engine's own Gemma 4
    forward off) would read sliding-window layers whole: refused at construction; without sliding layers it builds."""
    import pytest

    import basal.engine as eng
    from test_gemma4_graph import tiny as gtiny

    def init(self, model_dir, *a, **kw):
        self.model, self.g4 = (gtiny("e4b", torch.float32) if model_dir == "gemma" else tiny()), None
    monkeypatch.setattr(eng.EagerBackend, "__init__", init)
    with pytest.raises(ValueError, match="sliding-window layers would read whole states"):
        eng.MPSBackend("gemma", device="cpu")
    be = eng.MPSBackend("llama", device="cpu")
    assert be.shared and be.state_cache is None and be.dev.type == "cpu"
    assert eng.MPSBackend("gemma", device="cpu", shared=False).shared is False  # (eager forwards: whole prompts)


def test_mps_run_shared_gives_the_allocator_cache_back_after_each_call(monkeypatch):
    """--mode mps: the shared path never returned the MPS allocator's freed blocks (EagerBackend's calls do: _mps_release),
    so the cache grew with the longest request seen; now after every call, also one that fails."""
    import pytest
    be = MPSStub(tiny())
    calls = []
    monkeypatch.setattr(be, "_mps_release", lambda: calls.append(1))
    be.run_shared([([[1, 2, 3, 4], [1, 2, 3, 5]], [[7, 8], [7, 8]])])
    assert calls == [1]
    monkeypatch.setattr(be, "_units", lambda groups: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        be.run_shared([([[1, 2, 3]], [[7, 8]])])
    assert calls == [1, 1]


def test_eager_run_shared_of_no_groups_is_no_answers():
    """EagerBackend.run_shared([]) of a Gemma 4 model raised in torch.stack of no states (GraphBackend's returns no
    answers); the transformers forward of other models returned none already."""
    from basal.engine import EagerBackend
    from basal.gemma4 import Gemma4Forward
    from test_gemma4_graph import tiny as gtiny
    m = gtiny("e4b", torch.float32)
    be = EagerBackend.__new__(EagerBackend)
    be.model, be.dev, be.g4 = m, torch.device("cpu"), Gemma4Forward(m)
    assert be.run_shared([]) == []
    be.model, be.g4 = tiny(), None
    assert be.run_shared([]) == []


def test_a_media_prompt_tokenised_with_special_tokens_has_one_bos_on_gemma4():
    """run_media gives the processor the rendered chat template, which already starts with <bos>, and the processor
    tokenises it with the tokenizer's special tokens: the Gemma 4 tokenizer adds none, so there is one BOS, not two
    (read offline from the local Hugging Face cache, else skipped)."""
    from transformers import AutoTokenizer
    for repo in ("google/gemma-4-E4B-it", "google/gemma-4-26B-A4B-it", "google/gemma-4-12b-it"):
        try:
            tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
            break
        except (OSError, ValueError):  # not in the cache (CI), or only part of it
            continue
    else:
        pytest.skip("no Gemma 4 tokenizer in the local Hugging Face cache")
    text = tok.apply_chat_template([{"role": "user", "content": "Czy to pilne?"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text)["input_ids"]
    assert text.startswith(tok.bos_token) and ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
    assert tok(text, add_special_tokens=False)["input_ids"] == ids  # (run_media passes it now: the same ids on Gemma 4)


@pytest.mark.parametrize("adds_bos", [True, False], ids=["adds-bos-like-gemma3", "adds-none-like-gemma4"])
def test_a_media_prompt_has_one_bos_when_the_tokenizer_adds_one(tmp_path, monkeypatch, adds_bos):
    """A media model whose tokenizer adds BOS itself (Gemma 3's: add_bos_token) got the rendered template, which starts
    with BOS, tokenised with special tokens: two BOS. The processor gets add_special_tokens=False, as the text path's
    tokenizer calls do. A tokenizer that adds none (Gemma 4's, Qwen3.5's) gives the very ids it gave before, the ids
    of the default call (CI's stand-in for the Gemma 4 pin, which needs the cached tokenizer)."""
    import json
    from types import SimpleNamespace

    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    from basal.engine import EagerBackend
    m = LlamaForCausalLM(LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))
    m.save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "vision_config": {"hidden_size": 8}}))
    tk = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(50)}, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    if adds_bos:  # (the tokenizer's own special tokens: BOS before every text, as Gemma 3's)
        tk.post_processor = processors.TemplateProcessing(single="t2 $A", special_tokens=[("t2", 2)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="t0", eos_token="t1", bos_token="t2")
    tok.chat_template = "t2 {% for m in messages %}{{ m['content'] }}{% endfor %}"
    tok.save_pretrained(tmp_path)
    seen = []

    class Proc:  # a Hugging Face processor's text side: the tokenizer, with the special-token setting it was given
        image_token_id, audio_token_id = 9, None

        def __call__(self, text, images=None, images_kwargs=None, return_tensors=None, **text_kwargs):
            ids = tok(text[0], **text_kwargs).input_ids
            seen.append(ids)
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    monkeypatch.setattr(transformers, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **k: Proc()))
    monkeypatch.setattr(transformers, "AutoModelForImageTextToText", transformers.AutoModelForCausalLM)
    be = EagerBackend(str(tmp_path), "float32", device="cpu", media=True)
    (p, n, _), = be.run_media([[{"role": "user", "content": "t5 t6 t7"}]], [[20, 21]], ["img"], [], 280)
    (ids,) = seen
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1 and n == len(ids)
    if not adds_bos:  # the ids the processor's default call gives (the code before): unchanged
        assert ids == tok(tok.apply_chat_template([{"role": "user", "content": "t5 t6 t7"}], tokenize=False,
                                                  add_generation_prompt=True) + be.prefill).input_ids


@pytest.mark.parametrize("kind", ["ExitGraphBackend", "MPSBackend", "GGUFBackend"])
def test_one_call_at_a_time_backends_serialise_their_own_calls(kind, monkeypatch):
    """The kinds KIND_CAPS runs one call at a time (exit, mps, gguf) share state across a call (graph inputs,
    llama.cpp's context, the MPS buffers) and relied on the server's semaphore: a library caller's threads ran their
    calls together. Each backend now takes its own lock, so calls from three threads never overlap."""
    import threading
    import time

    from basal import engine as eng
    monkeypatch.setattr(eng, "compile_apply", lambda: None)
    cls = getattr(eng, kind)
    be = cls.__new__(cls)
    be._init_packing(torch.device("cpu"), shared=True)
    be.g4, be.policies, be.default_policy, be._mps_release = None, {"p": {}}, "p", lambda: None
    live, peak, guard = [0], [0], threading.Lock()

    class Stop(Exception):
        pass

    def units(groups):
        with guard:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with guard:
            live[0] -= 1
        raise Stop
    be._units = units

    def call():
        try:
            be.run_shared([([[1, 2]], [[1, 2]])])
        except Stop:
            pass
    ts = [threading.Thread(target=call) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert peak[0] == 1


def test_the_media_memo_lets_a_requests_media_go_when_it_ends():
    """The processor's media memo prepares a request's images once for all its prompts; it kept the last request's
    images alive until the next media request. It still prepares them once per request, and lets them go when the
    request ends (EagerBackend.run_media)."""
    import gc
    import weakref

    from basal.engine import _media_request, _memo_media

    class Image:
        pass

    class Proc:
        calls = 0

        def _process_images(self, x, **kw):
            Proc.calls += 1
            return len(x)
    proc = _memo_media(Proc())
    img = Image()
    ref = weakref.ref(img)
    with _media_request(proc):
        assert proc._process_images([img]) == proc._process_images([img]) == 1 and Proc.calls == 1
    del img
    gc.collect()
    assert ref() is None


def test_the_inductor_cache_setup_leaves_the_directory_alone_without_torchs_private_module(monkeypatch):
    """_persist_inductor_cache imported torch._inductor's private cache_dir_utils before its guard: a torch without
    that module stopped start-up. The cache directory is now left as it is."""
    import os
    import sys

    from basal import engine as eng
    monkeypatch.setitem(sys.modules, "torch._inductor.runtime.cache_dir_utils", None)  # (its import raises)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    eng._persist_inductor_cache()
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ


def test_an_eager_engine_on_a_numbered_gpu_makes_it_the_current_device(monkeypatch):
    """The capability checks (attention kernels, GEMM formats) read the current CUDA device. BASAL_DEVICE=cuda:1 put
    the eager engine on GPU 1 while they read GPU 0, wrong on a host with mixed GPUs. A numbered CUDA device is now
    made the current device; "cuda", cpu and mps are left as they are."""
    import inspect

    from basal import engine as eng
    made = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: made.append(torch.device(d).index))
    assert eng.serve_on("cuda:1") == "cuda:1" and made == [1]
    for d in ("cuda", "cuda:0", "cpu", "mps"):
        assert eng.serve_on(d) == d
    assert made == [1]
    src = inspect.getsource(eng.EagerBackend.__init__)
    assert "serve_on(device or default_device())" in src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_a_numbered_gpu_is_the_one_the_capability_checks_read_cuda():
    """On each GPU of the host (a host with mixed GPUs is the case that matters), serve_on makes it current, so the
    capability checks read that GPU's compute capability."""
    from basal import engine as eng
    before = torch.cuda.current_device()
    try:
        for i in range(torch.cuda.device_count()):
            eng.serve_on(f"cuda:{i}")
            assert torch.cuda.current_device() == i
            assert torch.cuda.get_device_capability() == torch.cuda.get_device_capability(i)
    finally:
        torch.cuda.set_device(before)


def test_basal_device_naming_a_numbered_gpu_is_made_current_at_start_up_and_one_beyond_the_gpus_refused(monkeypatch):
    """BASAL_DEVICE=cuda:1 gave the eager engine a device index while the CUDA graph engines (which place the model on
    the current device) and the capability checks read GPU 0. basal-serve now makes that GPU current at start-up,
    before anything reads a GPU (Server too, for a library caller); an index beyond the host's GPUs is refused with a
    message. Unset, "cuda", "cpu" or "mps", nothing changes."""
    from types import SimpleNamespace

    from basal import cli
    from basal import engine as eng
    from basal import server
    made = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: made.append(torch.device(d).index))
    for d in (None, "cuda", "cuda:0", "cpu", "mps"):
        if d is None:
            monkeypatch.delenv("BASAL_DEVICE", raising=False)
        else:
            monkeypatch.setenv("BASAL_DEVICE", d)
        eng.pin_basal_device()
    assert made == []

    class Stop(Exception):
        pass

    def stop(*a):
        raise Stop
    monkeypatch.setattr(cli, "warn_mixed_install", lambda: None)
    monkeypatch.setattr(server, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(server, "parse_cli", lambda: SimpleNamespace(api_keys=None, lean=None, tree=None))
    monkeypatch.setattr(server, "refuse_lean_flex", stop)  # (the first check after the device: main stops there)
    monkeypatch.setenv("BASAL_DEVICE", "cuda:1")
    with pytest.raises(Stop):
        server.main()
    assert made == [1]
    monkeypatch.setenv("BASAL_DEVICE", "cuda:2")
    with pytest.raises(SystemExit, match=r"BASAL_DEVICE=cuda:2: .*this host has 2 CUDA GPUs \(cuda:0 .. cuda:1\)"):
        server.main()
    with pytest.raises(SystemExit, match="BASAL_DEVICE=cuda:2"):
        server.Server(SimpleNamespace())
    assert made == [1]
