"""Prefix-bidirectional reading (basal.json "prefix_bidir"): the request's state prefix (the server's state cut)
is read once with the global layers both ways, the questions causally over its keys; one way without a cut or past
max_prefix. The eager forward equals transformers with the block mask, reading each prompt whole."""
import json
from types import SimpleNamespace

import pytest
import torch

from basal.gemma4 import Gemma4Forward
from basal.prompt import PREFIX_BIDIR, RequestError, model_prefix_bidir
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


def test_header_groups_of_header_k_questions():
    """A request's questions in groups of HEADER_K in request order: each group's header lists its questions (each text
    once, a multi question's label branches not one by one), so every question sees its own text in its header."""
    qs = [dict(question=f"q{i}", branches=[(f"q{i} label {j}?", ["Yes", "No"]) for j in range(50)]) for i in range(6)]
    qs.append(dict(question="q1", branches=[("q1", ["a", "b"])]))  # a repeated text: once in its group's header
    ns = SimpleNamespace(layout="header", HEADER_K=Server.HEADER_K)
    Server.set_header(ns, qs)
    assert Server.HEADER_K == 4
    assert all(q["header"] == ["q0", "q1", "q2", "q3"] for q in qs[:4])
    assert all(q["header"] == ["q4", "q5", "q1"] for q in qs[4:])
    assert all(q["question"] in q["header"] for q in qs)
    ns.layout = "canonical"
    fresh = [dict(question="a", branches=[("a", ["x", "y"])])]
    Server.set_header(ns, fresh)
    assert "header" not in fresh[0]


def test_header_cuts_one_per_group():
    qs = [dict(question=f"q{i}", header=["h"]) for i in range(9)]
    ns = SimpleNamespace(HEADER_K=4, cut_of=lambda q, b: 100 + int(q["question"][1:]))
    assert Server.header_cuts(ns, qs, []) == {0: 100, 1: 104, 2: 108}
    assert Server.header_cuts(ns, qs[:4], []) == 100  # up to HEADER_K questions: one prefix


# -- dual models (basal.json "two_way" and "prefix_bidir"): the reading per request -----------------------------------

def dual_server(reading="auto", soam=True):
    """FakeServer of a dual model: format 2, two-way limits, prefix_bidir, the header layout for prefix reading; what
    each request sends to the engine is kept in srv.sent: (its prompts, its cut)."""
    from tests.test_server import FakeServer
    srv = FakeServer(lambda p, ids: [1.0 / len(ids)] * len(ids), soam=soam)
    srv.fmt, srv.max_options, srv.orders = 2, 255, 1
    srv.two_way, srv.prefix_bidir, srv.dual = {"max_prompt": 4096, "max_record": 8192}, dict(PREFIX_BIDIR), True
    srv.layout, srv.prefix_layout, srv.dual_reading = "canonical", "header", reading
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
def test_a_prefix_group_reads_the_same_with_other_groups(name):
    """The eager forward of a prefix-bidirectional or dual model reads each group's prefix job on its own: a group's
    hidden states are the same, bit for bit, read alone or with other groups in the same call. Which groups share an
    engine call depends on timing (a rank request's concurrent sub-requests), and forwards padded to other shapes moved
    the numbers (on a GPU, a rank request sent alone answered two ways)."""
    m = tiny(name)
    PA, A = request(seed=3, n=(5, 9, 2), P=20)
    PB, B = request(seed=4, n=(3, 7), P=28)
    PC, C = request(seed=5, n=(4,), P=12)
    for fw in (Gemma4Forward(m, two_way={"max_prompt": 64, "max_record": 256}, prefix={"max_prefix": 32}),
               Gemma4Forward(m, prefix={"max_prefix": 32})):
        alone = fw.hidden([A], cuts=[PA])[0]
        for others, cuts in (([B], [PB]), ([C, B], [PC, PB]), ([B, C], [PB, PC])):
            together = fw.hidden([A] + others, cuts=[PA] + cuts)[0]
            assert all(torch.equal(x, y) for x, y in zip(alone, together)), (name, len(others))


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


def test_dual_prefix_reading_takes_its_own_certificates():
    """The prefix reading's certified thresholds, fitted fallback and task thresholds and trace are its file's, as its
    temperatures are: max_error, act, multi and task questions of a request of several questions read cal_prefix, a
    request of one question the main file. They used to read the main file's (here 0.4: a confidence of 0.5 answered and acted
    on where the prefix reading's 0.95 abstains and defers)."""
    import asyncio

    from basal.sets import label_set_id
    from basal.server import to_items
    from tests.test_http_status import AppServer, Engine, Q, on_app
    s = AppServer(Engine())
    s.dual, s.dual_reading, s.prefix_layout, s.prefix_bidir = True, "auto", "canonical", {"max_prefix": 4096}
    crit = {"d": "Damage", "g": "General"}
    sid = label_set_id(*[to_items("x", {"t": {"type": "multi", "criteria": crit, "fallback": "g"}})[0][k]
                         for k in ("keys", "labels", "fallback")])

    def cal(t, fb):
        return {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": t}}}},
                "multi": {sid: {"fallback": "g", "fallback_threshold": fb}},
                "task_thresholds": {"classify": {"0.05": t}}}
    s.cal, s.cal_prefix = cal(0.4, 0.3), cal(0.95, 0.6)
    act = dict(Q, type="act", costs={"go": {"a": 0, "b": 1}, "human": {"a": 1.5, "b": 1.5}}, defer="human",
               max_error=0.05)
    qs = {"q": dict(Q, max_error=0.05), "q2": dict(Q, max_error=0.05), "act": act,
          "m": {"type": "multi", "instructions": "Which?", "criteria": crit, "fallback": "g"},
          "i": {"type": "classify", "labels": ["refund", "track"]}}

    async def go(c, questions):
        r = await c.post("/v1/systemone", json={"state": "s", "questions": questions, "trace": True})
        assert r.status_code == 200, r.text
        return r.json()
    out = asyncio.run(on_app(s, lambda c: go(c, qs)))
    a, tr = out["answers"], out["trace"]
    assert a["q"]["confidence"] == a["q2"]["confidence"] == 0.5
    assert a["q"]["abstain"] is a["q2"]["abstain"] is True
    assert tr["q"]["threshold"] == tr["q2"]["threshold"] == 0.95 and tr["q"]["action"] == "abstain"
    assert a["act"]["action"] == "human" and a["act"]["refused"] == "go"
    assert a["m"]["constraints_applied"]["fallback_threshold"] == 0.6
    assert a["i"]["confidence"] == 0.5 and a["i"]["automated"]["0.05"] is False
    one = asyncio.run(on_app(s, lambda c: go(c, {"q": dict(Q, max_error=0.05)})))  # (two-way: the main file)
    assert one["answers"]["q"]["abstain"] is False and one["trace"]["q"]["threshold"] == 0.4
    one = asyncio.run(on_app(s, lambda c: go(c, {"act": act})))
    assert one["answers"]["act"]["action"] == "go"


def test_dual_server_loads_the_prefix_layouts_calibration(tmp_path):
    from basal.server import calibration_file
    (tmp_path / "CALIBRATION.json").write_text("{}")
    assert calibration_file(tmp_path, "graph", layout="header") == tmp_path / "CALIBRATION.json"  # none of its own
    (tmp_path / "CALIBRATION.header.json").write_text("{}")
    assert calibration_file(tmp_path, "graph", layout="header") == tmp_path / "CALIBRATION.header.json"


@pytest.mark.parametrize("n", [4, 5, 16])
@pytest.mark.parametrize("soam", [True, False])
def test_dual_request_of_n_questions_in_header_groups(n, soam):
    """A prefix + header request of n questions goes to the engine as ceil(n / 4) groups, each with its own header and
    state cut; every prompt lists its own question; the answers come back in
    the request's order."""
    import asyncio
    srv = dual_server(soam=soam)
    srv.sent = []
    state = "Paczka dotarła uszkodzona, klient żąda zwrotu pieniędzy albo wymiany."
    qs = {f"q{i}": {"type": "noul", "instructions": f"Czy pytanie {i} dotyczy paczki?"} for i in range(n)}
    seen = []

    def probs_for(p, ids):  # P(first option) = 0.5 + 0.01 x the question's number, read from the prompt itself
        p = p if isinstance(p, str) else "".join(map(chr, p))
        seen.append(p)
        i = int(p.split("Pytanie: Czy pytanie ")[1].split()[0])
        return [0.5 + 0.01 * i, 0.5 - 0.01 * i]
    srv.probs_for = probs_for
    out = asyncio.wait_for(srv._run({"state": state, "questions": qs}), 30)
    out = asyncio.run(out)
    groups = -(-n // 4)
    assert len(srv.sent) == 1 and isinstance(srv.sent[0][1], dict) == (n > 4)
    assert srv.entries == groups  # (a dual model: one entry per group with --soam off too, as a two-way model)
    for p in seen:
        own = p.split("Pytanie: ")[-1].split("\n")[0]
        header = p.split("Pytania:\n")[1].split("\n\n")[0]
        assert f"- {own}" in header.split("\n") and len(header.split("\n")) <= 4
    for i in range(n):  # answers in order, each from its own prompt
        assert abs(list(out["answers"][f"q{i}"]["probabilities"].values())[0] - (0.5 + 0.01 * i)) < 1e-6


def test_prefix_model_soam_off_sends_each_branch_with_its_groups_cut():
    import asyncio
    srv = dual_server(soam=False)
    srv.two_way, srv.dual, srv.layout = None, False, "header"  # a prefix + header model (not dual)
    cuts = []
    ask = Server.ask

    async def spy(self, branches, pol, cut=None, lane="main"):
        cuts.append(cut)
        return await ask(self, branches, pol, cut, lane)
    srv.ask = spy.__get__(srv)
    qs = {f"q{i}": {"type": "noul", "instructions": f"Pytanie numer {i}?"} for i in range(6)}
    asyncio.run(srv._run({"state": "Stan zgłoszenia klienta.", "questions": qs}))
    assert srv.entries == 6 and isinstance(cuts[0], dict) and set(cuts[0]) == {0, 1}
    assert cuts[0][0] != cuts[0][1]  # the second group's header is shorter: another prefix


def test_model_dual_reads_the_trainers_basal_json(tmp_path):
    """The trainer's form: two-way at the top level (the default an engine without dual reading serves), both readings
    under "dual"; prefix_bidir, the layout and header_k come from modes.prefix_header."""
    from basal.prompt import model_dual, model_layout, model_two_way
    meta = {"prompt": 2, "two_way": {"max_prompt": 4096, "max_record": 8192},
            "dual": {"default": "two_way", "share_prefix_header": 0.5, "seed": 0,
                     "modes": {"two_way": {"two_way": {"max_prompt": 4096, "max_record": 8192}},
                               "prefix_header": {"prefix_bidir": {"max_prefix": 4096}, "layout": "header",
                                                 "header_k": 4}}}}
    (tmp_path / "basal.json").write_text(json.dumps(meta), encoding="utf-8")
    assert model_dual(tmp_path) == {"layout": "header", "header_k": 4}
    assert model_prefix_bidir(tmp_path) == {"max_prefix": 4096}
    assert model_two_way(tmp_path) == {"max_prompt": 4096, "max_record": 8192}
    assert model_layout(tmp_path) == "canonical"
    meta["dual"]["modes"]["prefix_header"].pop("prefix_bidir")
    (tmp_path / "basal.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="prefix_bidir"):
        model_dual(tmp_path)


def test_prompt_text_limit_counts_the_header():
    """--max-prompt-mb counts a header-layout prompt's question list too: every prompt of a group lists the group's
    questions before the state."""
    qs = [dict(state="s" * 10, question=f"{'q' * 300}{i}", branches=[(f"{'q' * 300}{i}", ["a", "b"])],
               header=[f"{'q' * 300}{j}" for j in range(4)]) for i in range(4)]
    ns = SimpleNamespace(orders=1, max_prompt=10**9)
    assert Server.check_prompts(ns, qs) == 4 * (10 + 301 + 2 + 4 * 301)
    ns.max_prompt = 4 * (10 + 301 + 2) + 1  # the prompts without their headers would fit
    with pytest.raises(RequestError, match="--max-prompt-mb"):
        Server.check_prompts(ns, qs)


def test_dual_prefix_calibration_follows_the_served_orders_and_the_adapter(tmp_path):
    """A dual model's prefix-reading calibration is chosen by load_calibration's rules: the file of the served option
    orders (CALIBRATION.header.o<orders>.json), and under --adapter the base model's file is kept for its temperatures
    only, unvalidated; no file of its own: None (CALIBRATION.json serves both readings)."""
    from basal.server import prefix_calibration
    (tmp_path / "CALIBRATION.json").write_text(json.dumps({"layout": "canonical", "orders": 1}))
    assert prefix_calibration(tmp_path, "graph", None, 1, None, "header", None) == (None, None, None)
    two = {"layout": "header", "orders": 2, "temperature": {"choice": 1.5}, "thresholds": {"choice": 0.9}}
    one = {"layout": "header", "orders": 1, "temperature": {"choice": 1.2}, "thresholds": {"choice": 0.8}}
    (tmp_path / "CALIBRATION.header.json").write_text(json.dumps(two))
    (tmp_path / "CALIBRATION.header.o1.json").write_text(json.dumps(one))
    data, path, why = prefix_calibration(tmp_path, "graph", None, 1, None, "header", None)
    assert path == tmp_path / "CALIBRATION.header.o1.json" and data == one and why is None
    data, path, why = prefix_calibration(tmp_path, "graph", None, 2, None, "header", None)
    assert path == tmp_path / "CALIBRATION.header.json" and data == two and why is None
    ad = SimpleNamespace(path=tmp_path / "adapter", name="ad")
    ad.path.mkdir()
    data, path, why = prefix_calibration(tmp_path, "graph", None, 2, None, "header", ad)
    assert path == tmp_path / "CALIBRATION.header.json" and "thresholds" not in data and "base model" in why
