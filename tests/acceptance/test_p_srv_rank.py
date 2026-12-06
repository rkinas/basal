"""Acceptance tests, written from the review's scenarios: the rank question's own requests.

- H12: at a fixed parallelism, the host memory a rank request holds while screening does not grow with the number of
  chunks times the document's size (each chunk's state is the whole document plus its list); the ranking, its stable
  ties and the usage stay as the single-chunk path gives them.
- M04: the screening (and choice) reads of a rank question never reason on a think server, whatever the request's
  think; its ordinary questions keep the request's think, and their reasoning tokens are in the usage.
"""
import asyncio
import json
import re
import tracemalloc

import pytest

from basal import rank
from basal import server as S
from basal import think as T
from basal.server import parser
from tests.test_calibrate import engine  # noqa: F401 (fixture)
from tests.test_server import FakeServer

INSTR = "Does {candidate} answer the question?"


# -- H12 ---------------------------------------------------------------------------------------------------------------

def weight(text):
    """A candidate's P(yes): the number in its text, tenths ("c7" -> 0.7)."""
    return int(re.search(r"\d+", text).group()) / 10


def answered(body):
    """A sub-request's response without the engine: each yes / no question answers its candidate's weight, a choice
    question in proportion to its options' weights; the usage counts the state's characters as its tokens."""
    state = body["state"]
    texts = dict(re.findall(r"^(\w+ \d+): (.*)$", state, re.M))
    answers = {}
    for name, q in body["questions"].items():
        if q["type"] == "noul":
            label = re.search(r"(\w+ \d+)", q["instructions"]).group(1)
            p = weight(texts[label])
            answers[name] = {"type": "noul", "noul": p, "probabilities": {"true": p, "false": 1 - p},
                             "confidence": max(p, 1 - p)}
        else:
            w = {k: weight(texts[v]) for k, v in q["criteria"].items()}
            probs = {k: x / sum(w.values()) for k, x in w.items()}
            answers[name] = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs,
                             "confidence": max(probs.values())}
    return {"model": "stub", "answers": answers,
            "usage": {"input_tokens": len(state), "output_tokens": 0, "questions": len(answers),
                      "branches": len(answers), "longest_prompt_tokens": len(state)}}


def stub_server(max_requests=4):
    """A server whose rank sub-requests are answered by `answered` (no prompt is rendered): what is measured is the rank
    request's own work. max_requests 4: at most 2 of its requests at once (rank.parallel)."""
    srv = FakeServer(lambda p, ids: [1 / len(ids)] * len(ids))
    srv.max_requests, srv.subs = max_requests, []
    decide = srv.decide

    async def spy(body, **kw):
        if any(rank.is_rank(q) for q in body["questions"].values()):
            return await decide(body, **kw)
        await asyncio.sleep(0)  # (the others run meanwhile, up to the bound)
        out = answered(body)
        srv.subs.append(out["usage"]["input_tokens"])
        return out
    srv.decide = spy
    return srv


def rank_body(doc, n, chunk, top=0):
    cands = [f"c{i % 10}" for i in range(n)]
    return {"state": doc, "questions": {"r": {"type": "rank", "instructions": INSTR, "candidates": cands,
                                              "chunk": chunk, "top": top}}}


def peak(doc, n):
    """The peak traced allocation of a rank request of n one-candidate chunks over the document doc."""
    srv = stub_server()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        out = asyncio.run(srv._run(rank_body(doc, n, 1)))
        top = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert len(out["answers"]["r"]["ranking"]) == n and len(srv.subs) == n
    return top


def test_p_h12__ranking_ties_and_usage_match_the_single_chunk_path_and_memory_does_not_grow_with_chunks():
    doc = "The contract renews every year unless cancelled. " * 4000  # (about 200 kB)
    # parity first: chunks of 1 against one chunk, with ties (ten candidates of each weight 0.0 .. 0.9 twice)
    for top in (0, 4):
        one, many = stub_server(), stub_server()
        a = asyncio.run(one._run(rank_body("Which clause?", 20, 0, top)))
        b = asyncio.run(many._run(rank_body("Which clause?", 20, 1, top)))
        ra, rb = a["answers"]["r"]["ranking"], b["answers"]["r"]["ranking"]
        assert [e["key"] for e in ra] == [e["key"] for e in rb]
        if top == 0:  # stable ties: equal scores keep the candidates' order
            assert [e["key"] for e in ra] == [str(i) for w in range(9, -1, -1) for i in (w, w + 10)]
        for out, srv in ((a, one), (b, many)):
            assert out["usage"]["requests"] == len(srv.subs) == out["answers"]["r"]["requests"]
            assert out["usage"]["input_tokens"] == sum(srv.subs)
    # memory: 25 and 100 chunks of one candidate over the same document, at most 2 requests at once
    small, large = peak(doc, 25), peak(doc, 100)
    size = len(doc)
    assert large < 10 * size, f"peak {large / 1e6:.1f} MB for 100 chunks of a {size / 1e3:.0f} kB document"
    assert large - small < 3 * size, f"75 more chunks took {(large - small) / 1e6:.1f} MB more"


# -- M04 ---------------------------------------------------------------------------------------------------------------

YES = {"type": "noul", "instructions": "Covered?", "criteria": {"true": "Yes ~0.6", "false": "No ~0.4"}}
RANK = {"type": "rank", "instructions": "Is {candidate} relevant?", "candidates": ["apple", "banana", "cherry"],
        "top": 0}


class Thinking(T.ThinkServer):
    """A think server over the stub engine without its vLLM sidecar: each reasoning read spends 7 tokens and is
    counted."""

    def __init__(self, a):
        super().__init__(a)  # (--think off: the server alone; think mode is switched on below, as ThinkServer does)
        self.think, self.think_cal, self.think_cal_name, self.think_tokens = "auto", {}, "off", 8
        self.think_log, self.log = self.log, None
        self.thought = []

    async def think_one(self, q):
        self.thought.append(q["question"])
        k = len(q["options"])
        return ([0.9] + [0.1 / (k - 1)] * (k - 1), "notes", 7, 0.0), None


def thinking(monkeypatch):
    from tests.test_trace import Backend  # (the stub engine that reads options without weights: the yes / no screen)
    monkeypatch.setattr(S, "EagerBackend", Backend)
    return Thinking(parser().parse_args(["--mode", "eager", "--model", "stub"]))


def decide(srv, body):
    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return await srv.decide(body)
        finally:
            w.cancel()
    return asyncio.run(go())


@pytest.mark.parametrize("think", ["force", "auto"])
def test_p_m04__a_pure_rank_request_makes_no_reasoning_calls(engine, monkeypatch, think):  # noqa: F811
    """think force (and auto, whose uncertain candidates would be routed): three candidates, no shortlist; the internal
    yes / no reads are not reasoned over, and the usage reports what ran (no reasoning tokens)."""
    srv = thinking(monkeypatch)
    out = decide(srv, {"state": "Which fruit is red?", "think": think, "questions": {"r": RANK}})
    assert srv.thought == [], f"{len(srv.thought)} reasoning calls for the rank question's own reads"
    assert out["usage"]["output_tokens"] == 0 and len(out["answers"]["r"]["ranking"]) == 3


def test_p_m04__a_mixed_request_keeps_think_for_its_ordinary_question_and_counts_its_tokens(engine, monkeypatch):  # noqa: F811
    """think force with a rank question and an ordinary one: only the ordinary question reasons (one call, 7 tokens), and
    the request's usage sums those tokens."""
    srv = thinking(monkeypatch)
    out = decide(srv, {"state": "Which fruit is red?", "think": "force", "questions": {"r": RANK, "covered": YES}})
    assert srv.thought == ["Covered?"], srv.thought
    assert out["answers"]["covered"]["think"]["tokens"] == 7
    assert out["usage"]["output_tokens"] == 7, json.dumps(out["usage"])
