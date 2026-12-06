"""Acceptance tests for review findings on the CUDA graph engine's paths beside its graphs, the prepared start-up and
the eager Gemma 4 scheduler: the long lane of a Gemma 4 model, fla configs and fetched prepared directories, duplicate
prompts with other option codes under early exit, the looped Gemma 4 model's key / value grid, long roots and long
single prompts, and shared prefixes with a long suffix or a long image.

Each test was written from the review's description of the scenario; the engine runs on the CPU with stubbed set-up
(tiny random-weight models), the prepared start-up with torch's cache calls and the Hub stubbed."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from basal import gdn_graph, prepared
from basal.engine import GraphBackend, StateCache, _Rows
from basal.gemma4 import Gemma4Forward
from basal.lean import TreeMask
from basal.readout import CodeReadout
from basal.varloop_graph import VarLoopGemma4Graph
from tests import test_varloop as tv
from tests.test_gemma4_graph import Stub as GemmaStub
from tests.test_gemma4_graph import separate, tiny


def _looped_stub(model, eng, **kw):
    """A GraphBackend over a looped Gemma 4 graph without its __init__: tiny grids, so a short root or prompt counts as
    beyond the largest graph."""
    be = GraphBackend.__new__(GraphBackend)
    be.model, be.tok, be.dev = model, SimpleNamespace(pad_token_id=0), torch.device("cpu")
    be.llama = be.gemma = be.lean = None
    be.varloop_graph = eng
    be.graphs, be._staging, be.prefix, be.shared, be.flex = {}, None, False, True, False
    be.two_way = be.pb = be.state_cache = None
    be.PLAIN_LENS = be.LENS = be.SUFFIX_LENS = (4,)
    be.TREE_ROWS = be.BATCHES = (1,)
    be.SUFFIX, be.one_forward, be.CHUNK = 4, 1 << 30, 4
    be.kv_shapes = list(eng.kv_shapes)
    be.fwd, be.fwd_sfx = eng.forward, eng.forward_suffix
    be._wrows, be.softcap = {}, eng.softcap
    for k, v in kw.items():
        setattr(be, k, v)
    return be


def _looped(tmp_path, **kw):
    md, model, _, _ = tv._save_varloop_gemma4_files(tmp_path, n_layers=8, awaken=True)
    vg = VarLoopGemma4Graph(model, md, num_passes=2, merge=True, **kw)
    return model, vg


def _alone(vg, t):
    return vg.forward(torch.tensor([t]), ro=torch.tensor([[len(t) - 1]]))[0, 0]


# --- SF-M-04.2: the long lane of a Gemma 4 model --------------------------------------------------------------------

class _Stop(Exception):
    pass


@pytest.mark.xfail(strict=True, reason="SF-M-04.2: for 3.1: the long lane's Gemma 4 pass 2 runs dense and uncompiled, as the main lane's uncaptured shapes do (same answers; speed)")
def test_sf_m_04_2__gemma4_long_lane_pass2_takes_the_tree_mask_with_flex():
    """Gemma 4 with flex attention, a branched unit in the long lane (_long_hidden): pass 2 takes a TreeMask (flex), not
    a dense 4D mask on the MATH SDPA backend."""
    be = GemmaStub(tiny("31b", torch.float32))
    be.flex = True
    seen = []

    def spy(ids, mask, pos, prefix, ro=None, **kw):
        seen.append(mask)
        raise _Stop
    be.gemma.forward_suffix = spy
    root = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14, 15, 16]
    prompts = [root + [20, 21, 30], root + [40, 41]]
    with pytest.raises(_Stop):
        be._long_hidden(_Rows(GraphBackend._pack(prompts)), between=lambda i: None)
    assert len(seen) == 1 and isinstance(seen[0], TreeMask), type(seen[0])


@pytest.mark.xfail(strict=True, reason="SF-M-04.2: for 3.1: the long lane's state continuation without between() pacing is latency, not answers")
def test_sf_m_04_2__long_lane_state_extension_gives_the_gpu_back_between_layers():
    """A long-lane request whose state continues a cached one (_extend_states -> _continue): the continuation calls
    between(i) as it goes (the long lane's pacing), and the answers equal separate prompts."""
    m = tiny("31b", torch.float32)
    be = GemmaStub(m)
    be.CHUNK, be.gemma.MARGIN = 5, 0
    be.state_cache = StateCache(1 << 30)
    be.state_cache.BLOCK = 4
    state = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14, 15, 16, 17, 18]
    lids = [[7, 8], [7, 8]]
    first = [state + [20, 21, 30 + o, 31 - o] for o in range(2)]
    be.run_long([(first, lids, len(state))], between=lambda i: None)

    inside, paced, ran = [False], [], []
    real = be._continue

    def continue_spy(*a, **k):
        inside[0] = True
        ran.append(1)
        try:
            return real(*a, **k)
        finally:
            inside[0] = False
    be._continue = continue_spy
    grown = state + [19, 20, 21, 22, 23, 24, 25]
    toks = [grown + [20, 21, 30 + o, 31 - o] for o in range(2)]
    res = be.run_long([(toks, lids, len(grown))], between=lambda i: paced.append(inside[0]))
    for r, e in zip(res[0], separate(m, toks, lids)):
        assert torch.allclose(torch.tensor(r), e, atol=1e-5)
    assert be.state_cache.stats()["prefix_hits"] == 1
    assert ran and any(paced), "the continuation of the cached state ran without between()"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.xfail(strict=True, reason="SF-M-04.2: for 3.1: empty_cache() beside graph replays is not a correctness issue (graph pools are private)")
def test_sf_m_04_2__long_lane_state_extension_does_not_empty_the_cuda_cache(monkeypatch):
    """On CUDA, the long lane's continuation of a cached state longer than CHUNK does not call
    torch.cuda.empty_cache() (the main lane's graphs replay beside it)."""
    class CudaStub(GemmaStub):
        def __init__(self, model):
            super().__init__(model)
            self.dev = torch.device("cuda")
            self._alloc_kv()

    m = tiny("31b", torch.float32).cuda()
    be = CudaStub(m)
    be.CHUNK, be.gemma.MARGIN = 5, 0
    be.state_cache = StateCache(1 << 30)
    be.state_cache.BLOCK = 4
    state = [1, 5, 9, 11, 3, 4, 6, 12, 13, 14, 15, 16, 17, 18]
    lids = [[7, 8], [7, 8]]
    be.run_long([([state + [20, 21, 30 + o, 31 - o] for o in range(2)], lids, len(state))])
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    grown = state + list(range(30, 42))  # 12 new tokens > CHUNK 5
    be.run_long([([grown + [20, 21, 30 + o, 31 - o] for o in range(2)], lids, len(grown))])
    assert be.state_cache.stats()["prefix_hits"] == 1
    assert not calls


# --- SF-M-04.3: prepared start-up ---------------------------------------------------------------------------------

ENV = dict(basal="3.0.0", torch="2.11.0", cuda="12.8", python="3.13", triton="3.5.0", fla="0.5.2", gpu="NVIDIA H100",
           capability=[9, 0])
FIELDS = dict(ENV, architecture="a", mode="fast", dtype="bfloat16", attn="auto")


def _fla_table(*names):
    return dict(gpu="NVIDIA H100", fla="0.5.2",
                kernels={n: dict(default=dict(kwargs={"BT": 64}, num_warps=4), keys=[[[1], {"kwargs": {"BT": 64}}]])
                         for n in names})


def test_sf_m_04_3__fla_configs_of_two_flag_sets_are_merged(tmp_path, monkeypatch):
    """Preparing a Qwen3.5 model twice into one directory with other engine flags: fla_configs.json keeps the kernels
    of both flag sets instead of the second replacing the first."""
    tables = iter([_fla_table("fla.ops.a"), _fla_table("fla.ops.b")])
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: None)
    monkeypatch.setattr(gdn_graph, "_fla_autotuners", lambda: {})
    monkeypatch.setattr(gdn_graph, "_table", lambda tuners: next(tables))
    d = tmp_path / "p"
    prepared.save(d, FIELDS, fla=True)
    prepared.save(d, FIELDS, fla=True, flags={"batches": "compact"})
    data = json.loads((d / "fla_configs.json").read_text(encoding="utf-8"))
    tables_ = data if isinstance(data, list) else [data]
    kernels = {k for t in tables_ for k in t.get("kernels", {})}
    assert kernels == {"fla.ops.a", "fla.ops.b"}, kernels


@pytest.mark.xfail(strict=True, reason="SF-M-04.3: rejected: one prepared model per process; load() setting the process-wide FLA_CONFIGS is by design")
def test_sf_m_04_3__loading_a_directory_without_fla_configs_leaves_no_stale_table(tmp_path, monkeypatch):
    """load() of a prepared directory with fla_configs.json, then of one without: the process-wide FLA_CONFIGS is not
    left pointing at the first directory's table."""
    from basal import engine
    default = gdn_graph.FLA_CONFIGS
    monkeypatch.setattr(gdn_graph, "FLA_CONFIGS", default)  # restored after the test
    monkeypatch.setattr(engine, "persist_compile_cache", lambda: None)
    monkeypatch.setattr(prepared, "own_autotune_cache", lambda: False)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "fla_configs.json").write_text(json.dumps(_fla_table("fla.ops.a")))
    prepared.load(a)
    prepared.load(b)
    assert gdn_graph.FLA_CONFIGS == default, gdn_graph.FLA_CONFIGS


def test_sf_m_04_3__a_failed_inductor_download_is_fetched_again_next_time(tmp_path, monkeypatch):
    """fetch() whose manifest lists inductor.bin, the download of inductor.bin failing once: the next fetch asks for
    inductor.bin again and returns a directory that holds it, so one failed transfer never sticks. (Returning the
    incomplete directory for that one start, which then compiles as without it, was judged not a bug.)"""
    import huggingface_hub
    k = prepared.key(FIELDS)
    snap = tmp_path / "snap"
    man = json.dumps(dict(fields=FIELDS, key=k, files=["inductor.bin", "manifest.json"]))
    down, asked = [True], []

    def download(repo, filename, revision=None):
        asked.append(filename)
        if filename.endswith("inductor.bin") and down[0]:
            raise OSError("connection reset")
        p = snap / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("kernels" if filename.endswith("inductor.bin") else man)
        return str(p)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    prepared.fetch("Remek/x", "main", FIELDS)
    down[0] = False
    asked.clear()
    d = prepared.fetch("Remek/x", "main", FIELDS)
    assert any(f.endswith("inductor.bin") for f in asked), asked
    assert d is not None and (d / "inductor.bin").read_text() == "kernels"


# --- SF-M-04.4: duplicate prompts with other option codes under early exit -------------------------------------------

def test_sf_m_04_4__duplicate_prompts_take_their_own_option_codes_for_the_exit(tmp_path):
    """Two identical prompts with other option codes in one unit, Coda-Lens exit at tau 0.7 (the first set's pass-1
    confidence 0.85 exits, the second's 0.51 goes deep): each prompt answers as it does alone."""
    model, vg = _looped(tmp_path, exit_tau=0.7)
    be = _looped_stub(model, vg)
    p = [3, 6, 9, 12, 15, 18, 21, 30, 31, 32]
    lids = [[4, 14], [5, 6]]
    got = be.run_shared([([p, p], lids)])[0]
    readout = CodeReadout(model.get_output_embeddings(), softcap=vg.softcap)
    ids, ro = torch.tensor([p]), torch.tensor([[len(p) - 1]])
    passes = []
    for g, x in zip(got, lids):
        _, want, n = vg.forward_with_exit(ids, ro, readout, [x])
        passes.append(int(n[0]))
        assert torch.allclose(torch.tensor(g), want[0], atol=1e-5), (x, g, want[0].tolist())
    assert passes == [1, 2]  # the scenario: one option set exits at pass 1, the other goes deep


# --- SF-M-04.5: the looped Gemma 4 model's key / value grid, long roots and long single prompts -----------------------

def test_sf_m_04_5__looped_gemma4_kv_buffer_stays_within_the_token_budget(tmp_path):
    """A looped Gemma 4 engine (varloop_graph, no llama): its key / value buffer and pass-2 graphs follow the Gemma 4
    rule (rows x root within TOKEN_BUDGET, which _fit_grid caps), not the Llama rule that exceeds it."""
    model, vg = _looped(tmp_path)
    be = _looped_stub(model, vg, TOKEN_BUDGET=64, PLAIN_LENS=[16, 32], LENS=[16, 20], TREE_ROWS=[1, 2, 4],
                      BATCHES=[1, 2, 3, 4])
    assert be._kv_tokens() <= max(be.TOKEN_BUDGET, be.PLAIN_LENS[-1]), be._kv_tokens()
    assert not be._pass2_ok(4, 20)  # 4 rows x 20 = 80 > 64


@pytest.mark.xfail(strict=True, reason="SF-M-04.5: for 3.1: pass 1 of a long root without kv_only costs time only (the readout index is right)")
def test_sf_m_04_5__looped_gemma4_long_root_pass1_fills_the_keys_only(tmp_path, monkeypatch):
    """A branched unit whose root is beyond the largest graph, no readout inside the root (_tree_hidden): pass 1 of the
    looped Gemma 4 model fills the keys / values only (kv_only, or a readout at the root's last token), not every
    hidden state; the readouts equal the prompts alone."""
    model, vg = _looped(tmp_path)
    be = _looped_stub(model, vg)
    calls = []
    real = vg.forward

    def spy(ids, kv=None, ro=None, *a, **k):
        calls.append((kv is not None, ro, k.get("kv_only", False)))
        return real(ids, kv, ro, *a, **k)
    monkeypatch.setattr(vg, "forward", spy)
    root = torch.randint(3, 120, (9,), generator=torch.Generator().manual_seed(5)).tolist()
    prompts = [root + [40, 41, 42], root + [50, 51]]
    got = be._tree_hidden([_Rows(GraphBackend._pack(prompts))], [0])
    monkeypatch.undo()
    for g, p in zip(got, prompts):
        want = _alone(vg, p)
        assert torch.allclose(g, want, atol=1e-5), (g - want).abs().max()
    pass1 = [c for c in calls if c[0]]
    assert pass1 and all(kv_only or ro is not None for _, ro, kv_only in pass1), pass1


@pytest.mark.xfail(strict=True, reason="SF-M-04.5: rejected: a looped Gemma 4 prompt is chunked only after an out-of-memory error; prompts that fit keep their bit-identical answers, chunking ahead of time would move them")
def test_sf_m_04_5__looped_gemma4_long_prompt_runs_in_chunks_beyond_one_forward(tmp_path):
    """A single prompt of 14 tokens with one_forward 8 (_plain_hidden): the looped Gemma 4 model runs it in chunks
    (_continue), as every other engine, and the readout equals the prompt alone."""
    model, vg = _looped(tmp_path)
    be = _looped_stub(model, vg, one_forward=8)
    ran = []
    real = be._continue
    be._continue = lambda *a, **k: (ran.append(1), real(*a, **k))[1]
    t = torch.randint(3, 120, (14,), generator=torch.Generator().manual_seed(6)).tolist()
    h = be._plain_hidden([_Rows(GraphBackend._pack([t]))], [0])
    assert ran, "the prompt beyond one_forward ran as one forward"
    assert torch.allclose(h[0], _alone(vg, t), atol=1e-5)


def test_sf_m_04_5__looped_gemma4_long_prompt_out_of_memory_falls_back_to_chunks(tmp_path, monkeypatch):
    """A single prompt beyond the largest graph whose whole forward runs out of memory (_plain_hidden): the looped
    Gemma 4 model retries it in chunks, as every other engine, instead of failing the request."""
    model, vg = _looped(tmp_path)
    be = _looped_stub(model, vg)
    t = torch.randint(3, 120, (14,), generator=torch.Generator().manual_seed(6)).tolist()
    want = _alone(vg, t)
    real = vg.forward

    def oom(ids, kv=None, *a, **k):
        if kv is None and ids.shape[1] == len(t):
            raise torch.OutOfMemoryError("simulated")
        return real(ids, kv, *a, **k)
    monkeypatch.setattr(vg, "forward", oom)
    for _ in range(2):  # (the reviewer's symptom: every retry failed again)
        h = be._plain_hidden([_Rows(GraphBackend._pack([t]))], [0])
        assert torch.allclose(h[0], want, atol=1e-5)


# --- SF-M-04.6: the eager Gemma 4 scheduler (Gemma4Forward._one_way) ---------------------------------------------------

def _scheduler(chunk=16):
    """A Gemma4Forward with its scheduling attributes only: _shared and _singles record what they are given."""
    g = Gemma4Forward.__new__(Gemma4Forward)
    g.CHUNK, g.MAX_BATCH_TOKENS, g.ATTN_PAIRS = chunk, 1 << 20, 1 << 30
    g.bidir, g.media_ids = True, {"image": 99}
    g.lm = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros(1)))
    g.jobs, g.singles = [], []
    g._shared = lambda jobs, groups, out, media=None, **k: g.jobs.extend(jobs)
    g._singles = lambda items, groups, out, media=None, **k: g.singles.extend(items)
    return g


@pytest.mark.xfail(strict=True, reason="SF-M-04.6: for 3.1: each prompt runs alone when a suffix exceeds CHUNK; the answers are each prompt's alone, sharing the prefix would move their bits (speed)")
def test_sf_m_04_6__shared_prefix_kept_when_one_suffix_exceeds_chunk():
    """A group of two prompts over a 20-token prefix, suffixes of 3 and 20 tokens (CHUNK 16): the prefix is still
    shared (a shared job reads it for the short prompt), not every prompt recomputed alone."""
    g = _scheduler()
    prefix = list(range(1, 21))
    toks = [prefix + [30, 31, 32], prefix + list(range(40, 60))]
    g._one_way([toks])
    assert any(gi == 0 and 0 in js and P >= len(prefix) for gi, js, P in g.jobs), (g.jobs, g.singles)


def test_sf_m_04_6__long_prompt_with_an_image_across_the_cut_is_split():
    """A prompt longer than CHUNK runs in parts also when an image lies across the cut. The reviewer's case (an image
    from token 0, longer than CHUNK) cannot occur: an image is at most DETAIL["high"] soft tokens, fewer than CHUNK,
    and a prompt starts with its template's tokens. Here (CHUNK 16) a 33-token prompt: one template token, 10 text
    tokens, a 12-token image over positions 11..22, then text."""
    from basal.media import DETAIL
    assert max(DETAIL.values()) < Gemma4Forward.CHUNK
    g = _scheduler()
    t = [2] + list(range(30, 40)) + [99] * 12 + list(range(40, 50))
    g._one_way([[t]])
    assert all(len([t][j]) <= g.CHUNK for _, j in g.singles), g.singles
    assert any(gi == 0 and js == [0] and P > 0 for gi, js, P in g.jobs), g.jobs
