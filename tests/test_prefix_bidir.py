"""Prefix-bidirectional reading (basal.json "prefix_bidir"): the request's state prefix (the server's state cut)
is read once with the global layers both ways, the questions causally over its keys; one way without a cut or past
max_prefix. The eager forward equals transformers with the block mask, reading each prompt whole."""
import json
from types import SimpleNamespace

import pytest
import torch

from basal.gemma4 import Gemma4Forward
from basal.prompt import PREFIX_BIDIR, model_prefix_bidir
from basal.server import Server
from test_gemma4 import tiny


def test_model_prefix_bidir(tmp_path):
    assert model_prefix_bidir(tmp_path) is None  # no basal.json
    for v, want in ((None, None), (False, None), (True, PREFIX_BIDIR), ({"max_prefix": 100}, {"max_prefix": 100})):
        (tmp_path / "basal.json").write_text(json.dumps({"prompt": 2, "prefix_bidir": v}), encoding="utf-8")
        assert model_prefix_bidir(tmp_path) == want


def reference(m, t, P):
    """transformers on one whole prompt: the global layers' block mask (the first P tokens both ways, the rest causal),
    the sliding layers causal within the window."""
    S = len(t)
    i = torch.arange(S)
    d = i[:, None] - i[None, :]
    causal = d >= 0
    block = causal | ((i[:, None] < P) & (i[None, :] < P))
    masks = {"full_attention": block[None, None], "sliding_attention": (causal & (d < m.config.sliding_window))[None, None]}
    with torch.no_grad():
        return m.model(input_ids=torch.tensor([t]), attention_mask=masks).last_hidden_state[0, -1]


def request(seed=3, n=(5, 9, 2), P=20):
    g = torch.Generator().manual_seed(seed)
    pre = torch.randint(1, 56, (P,), generator=g).tolist()
    return P, [pre + torch.randint(1, 56, (k,), generator=g).tolist() for k in n]


@pytest.mark.parametrize("name", ["e4b", "31b"])
def test_prefix_equals_the_block_mask(name):
    m = tiny(name)
    fw = Gemma4Forward(m, prefix={"max_prefix": 32})
    P, toks = request()
    P2, other = request(seed=4, n=(3,), P=12)
    out = fw.hidden([toks, other, [toks[1]]], cuts=[P, P2, P])  # requests batched, one of them a single question
    for grp, cut, hs in zip([toks, other, [toks[1]]], [P, P2, P], out):
        for t, h in zip(grp, hs):
            ref = reference(m, t, cut)
            assert (h - ref).abs().max() <= 1e-4 * ref.abs().max(), (name, len(t))


def test_without_a_cut_or_past_max_prefix_one_way():
    m = tiny("e4b")
    P, toks = request()
    plain = Gemma4Forward(m).hidden([toks])[0]
    for fw, cuts in ((Gemma4Forward(m, prefix={"max_prefix": 32}), [None]),
                     (Gemma4Forward(m, prefix={"max_prefix": 10}), [P])):
        for h, ref in zip(fw.hidden([toks], cuts=cuts)[0], plain):
            assert (h - ref).abs().max() <= 1e-4 * ref.abs().max()
    bi = Gemma4Forward(m, prefix={"max_prefix": 32}).hidden([toks], cuts=[P])[0]
    assert (bi[0] - plain[0]).abs().max() > 1e-4  # with its cut the prefix is read both ways


def test_server_cuts_every_request_of_a_prefix_model():
    ns = SimpleNamespace(prefix_bidir=dict(PREFIX_BIDIR), state_cut=lambda q: 17, backend=SimpleNamespace())
    assert Server.cut_of(ns, {"state": "s"}, []) == 17  # no state cache needed
    ns = SimpleNamespace(prefix_bidir=None, state_cut=lambda q: 17, backend=SimpleNamespace())
    assert Server.cut_of(ns, {"state": "s"}, []) is None  # other models: only with the state cache, as before


def test_header_lists_questions_once_and_at_most_header_k():
    """A request's header: each question's text once (a multi question's label branches are not listed one by one), the
    first HEADER_K in request order, the same list for every question (one shared prefix)."""
    qs = [dict(question=f"q{i}", branches=[(f"q{i} label {j}?", ["Yes", "No"]) for j in range(50)]) for i in range(6)]
    qs.append(dict(question="q1", branches=[("q1", ["a", "b"])]))  # a repeated text is listed once
    ns = SimpleNamespace(layout="header", HEADER_K=Server.HEADER_K)
    Server.set_header(ns, qs)
    assert Server.HEADER_K == 4 and all(q["header"] == ["q0", "q1", "q2", "q3"] for q in qs)
    ns.layout = "canonical"
    fresh = [dict(question="a", branches=[("a", ["x", "y"])])]
    Server.set_header(ns, fresh)
    assert "header" not in fresh[0]


# -- dual models (basal.json "two_way" and "prefix_bidir"): the reading per request -----------------------------------

def dual_server(reading="auto", soam=True):
    """FakeServer of a dual model: format 2, two-way limits, prefix_bidir, the header layout for prefix reading; what
    each request sends to the engine is kept in srv.sent: (its prompts, its cut)."""
    from tests.test_server import FakeServer
    srv = FakeServer(lambda p, ids: [1.0 / len(ids)] * len(ids), soam=soam)
    srv.fmt, srv.max_options, srv.orders = 2, 255, 1
    srv.two_way, srv.prefix_bidir, srv.dual = {"max_prompt": 4096, "max_record": 8192}, dict(PREFIX_BIDIR), True
    srv.layout, srv.prefix_layout, srv.reading = "canonical", "header", reading
    srv.sent = []
    ask = srv.ask

    async def keep(branches, pol, cut=None, lane="main"):
        srv.sent.append(([p if isinstance(p, str) else "".join(map(chr, p)) for b in branches for p in b[3]], cut))
        return await ask(branches, pol, cut, lane)
    srv.ask = keep
    return srv


def run_dual(srv, names):
    import asyncio
    state = "Paczka dotarła uszkodzona, klient żąda zwrotu pieniędzy albo wymiany."
    qs = {"dept": {"type": "choice", "instructions": "Dział?", "criteria": {"z": "Zwroty", "i": "IT", "h": "HR"}},
          "dmg": {"type": "noul", "instructions": "Czy paczka jest uszkodzona?"}}
    asyncio.run(srv._run({"state": state, "questions": {n: qs[n] for n in names}}))
    return srv.sent


@pytest.mark.parametrize("reading", ["auto", "two-way", "prefix"])
def test_dual_reading_per_request(reading):
    """auto: one question -> two-way in the canonical layout, no cut (nothing cached, each prompt whole); two questions
    -> the header layout and the state cut (the prefix read both ways once). --dual-reading forces either."""
    for names in (["dmg"], ["dept", "dmg"]):
        srv = dual_server(reading)
        sent = run_dual(srv, names)
        prefix = reading == "prefix" or reading == "auto" and len(names) > 1
        assert len(sent) == 1 and srv.entries == 1  # one engine entry per request in both readings
        prompts, cut = sent[0]
        assert all(("Pytania:" in p) == prefix for p in prompts), (reading, names)
        assert (cut is not None) == prefix
        if prefix:  # the cut ends after the state: every prompt starts with the same prefix of that length
            assert cut > 0 and len({p[:cut] for p in prompts}) == 1 and prompts[0][:cut].endswith("wymiany.")


def test_dual_prepare_media_and_empty_state_read_two_way():
    srv = dual_server()
    qs = [dict(question="a?", state="s", lang="pl", options=["x", "y"], branches=[("a?", ["x", "y"])]),
          dict(question="b?", state="s", lang="pl", options=["x", "y"], branches=[("b?", ["x", "y"])])]
    srv.prepare(qs, media=True)
    assert all(q["mode"] == "two-way" and q["layout"] == "canonical" and "header" not in q for q in qs)
    srv.prepare(qs)
    assert all(q["mode"] == "prefix" and q["layout"] == "header" and q["header"] == ["a?", "b?"] for q in qs)
    for q in qs:
        q["state"] = ""  # no state to cut at: two-way
    srv.prepare(qs)
    assert all(q["mode"] == "two-way" and "header" not in q for q in qs)
    assert Server.cut_of(srv, qs[0], []) is None


def test_prefix_refusals():
    from basal.server import prefix_refused
    ok = SimpleNamespace(soam=None, state_cache_gb=4, prefix_cache="off", eager_forward=None, reread=None, media="off",
                         long_lane="on")
    assert prefix_refused("graph", ok) is None and prefix_refused("eager", ok) is None
    for kw, kind, dual, want in ((dict(prefix_cache="on"), "graph", False, "--prefix-cache"),
                                 ({}, "vllm", False, "--mode eager, fast"),
                                 (dict(eager_forward="hf"), "eager", False, "--eager-forward basal"),
                                 (dict(reread=0.6), "graph", False, "--reread"),
                                 (dict(media="on"), "eager", False, "--media on")):
        a = SimpleNamespace(**{**vars(ok), **kw})
        assert want in prefix_refused(kind, a, dual)
    assert prefix_refused("eager", SimpleNamespace(**{**vars(ok), "media": "on"}), dual=True) is None


def test_dual_reading_flag():
    from basal.server import parser
    assert parser().parse_args([]).dual_reading == "auto"
    assert parser().parse_args(["--dual-reading", "prefix"]).dual_reading == "prefix"


@pytest.mark.parametrize("name", ["e4b", "31b"])
def test_eager_dual_reads_each_group_its_way(name):
    """The eager forward of a dual model: a group with a cut (a request of several questions) reads its prefix both
    ways and its questions over it; a group without one (a request of one question) is read two-way, whole."""
    m = tiny(name)
    fw = Gemma4Forward(m, two_way={"max_prompt": 64, "max_record": 256}, prefix={"max_prefix": 32})
    P, toks = request()
    out = fw.hidden([[toks[1]], toks], cuts=[None, P])
    for t, h in zip(toks, out[1]):
        ref = reference(m, t, P)
        assert (h - ref).abs().max() <= 1e-4 * ref.abs().max()
    ref = reference(m, toks[1], len(toks[1]))  # two-way: every token both ways in the global layers
    assert (out[0][0] - ref).abs().max() <= 1e-4 * ref.abs().max()


def test_dual_prefix_reading_takes_its_own_temperatures():
    """A dual model's requests read with the prefix (several questions) take the temperatures of its layout's file
    (cal_prefix, CALIBRATION.header.json), the two-way ones (one question) the main file's."""
    srv = dual_server()
    srv.cal = {"temperature_per_prim": {"noul": 2.0}}
    srv.cal_prefix = {"temperature_per_prim": {"noul": 0.5}}
    perms, outs = [[0, 1]], [[0.7, 0.3]]
    two = srv.canonical("noul", perms, outs, {"mode": "two-way"})
    pre = srv.canonical("noul", perms, outs, {"mode": "prefix"})
    assert two[0] < 0.7 < pre[0]  # T 2.0 flattens, T 0.5 sharpens
    assert srv.canonical("noul", perms, outs) == two  # no question: the main file
    srv.cal_prefix = None
    assert srv.canonical("noul", perms, outs, {"mode": "prefix"}) == two


def test_dual_server_loads_the_prefix_layouts_calibration(tmp_path):
    from basal.server import calibration_file
    (tmp_path / "CALIBRATION.json").write_text("{}")
    assert calibration_file(tmp_path, "graph", layout="header") == tmp_path / "CALIBRATION.json"  # none of its own
    (tmp_path / "CALIBRATION.header.json").write_text("{}")
    assert calibration_file(tmp_path, "graph", layout="header") == tmp_path / "CALIBRATION.header.json"
