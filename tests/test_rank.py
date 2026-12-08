"""The rank question type (basal/rank.py) through Server.decide with a stub backend: requests of `chunk` candidates
over one shared state each, groups kept together, the prior, the final choice over the shortlist (in the screening
state or in its own), the answer, the usage and the refusals."""
import asyncio
import re

import pytest

from basal import rank
from basal.prompt import RequestError

from test_server import FakeServer


def relevance(weight):
    """Position probabilities from the candidates' texts: a yes / no question about "<Label> n" answers yes with
    weight(text) / (weight(text) + 1); a choice over "<Label> n" options picks in proportion to weight(text)."""
    def f(prompt, ids):
        s = "".join(map(chr, prompt))
        state = re.split(r"(?:State|Stan):\n", s, maxsplit=1)[1]
        state = re.split(r"\n\n(?:Question|Pytanie): ", state, maxsplit=1)[0]
        texts = dict(re.findall(r"^(\w+ \d+): (.*)$", state, re.M))
        q = re.split(r"(?:Question|Pytanie): ", s)[-1].split("\nOp", 1)[0]
        opts = re.findall(r"^[A-J]\. (.*)$", s, re.M)[-len(ids):]
        if set(opts) in ({"Yes", "No"}, {"Tak", "Nie"}):
            name = re.search(r"(\w+ \d+)", q)
            p = weight(texts[name.group(1)]) / (weight(texts[name.group(1)]) + 1) if name else 0.5
            return [p if o in ("Yes", "Tak") else 1 - p for o in opts]
        w = [weight(texts[o]) for o in opts]
        return [x / sum(w) for x in w]
    return f


def run(srv, body):
    return asyncio.run(srv._run(body))


def server(weight):
    srv = FakeServer(relevance(weight))
    srv.calls = []
    decide = srv.decide

    async def spy(body, **kw):  # (kw: the client request's review draw, the rank part)
        if not any(rank.is_rank(q) for q in body["questions"].values()):
            srv.calls.append(body)
        return await decide(body, **kw)
    srv.decide = spy
    return srv


def scores(text):
    return float(re.search(r"\d+", text).group()) if re.search(r"\d+", text) else 0.5


INSTR = "Does {candidate} answer the question?"


def test_rank_more_candidates_than_options_in_requests_of_chunk():
    srv = server(scores)
    cands = [f"doc {i % 37}" for i in range(300)]  # 300 candidates, more than any choice question takes
    out = run(srv, {"state": "Which document?", "questions": {"r": {
        "type": "rank", "instructions": INSTR, "candidates": cands, "label": "Doc", "chunk": 50, "top": 5}}})
    a = out["answers"]["r"]
    assert a["type"] == "rank" and a["candidates"] == 300 and a["experimental"]
    screens = [b for b in srv.calls if "choice" not in b["questions"]]
    assert len(screens) == 6 and all(len(b["questions"]) == 50 for b in screens)
    assert all(q["type"] == "noul" for b in screens for q in b["questions"].values())
    assert screens[0]["state"].startswith("Which document?\n\nDoc 1: doc 0\nDoc 2: doc 1")
    assert screens[1]["questions"]["0"]["instructions"] == "Does Doc 1 answer the question?"
    assert len(a["ranking"]) == 300 and a["requests"] == 7 and out["usage"]["requests"] == 7
    top = [e["key"] for e in a["ranking"][:5]]
    assert {cands[int(k)] for k in top} == {"doc 36"} and all("choice" in e for e in a["ranking"][:5])
    rest = [e["score"] for e in a["ranking"][5:]]
    assert rest == sorted(rest, reverse=True) and "choice" not in a["ranking"][5]
    assert out["usage"]["branches"] == 301  # one per question: 300 yes / no and the choice


def test_rank_groups_stay_in_one_request_and_are_shown():
    srv = server(lambda t: 9 if "tax" in t else 1)
    cands = [{"key": f"p{g}.{i}", "text": f"page {g} part {i}" + (" tax" if (g, i) == (2, 1) else ""),
              "group": f"Page {g}"} for g in range(4) for i in range(3)]
    out = run(srv, {"state": "How do I pay the tax?", "questions": {"r": {
        "type": "rank", "instructions": INSTR, "candidates": cands, "label": "Passage", "list_title": "Passages",
        "chunk": 7, "top": 0}}})
    screens = srv.calls
    assert [len(b["questions"]) for b in screens] == [6, 6]  # 3 + 3 per request: a group is not split
    assert "Passages:\n[Page 0]\nPassage 1: page 0 part 0" in screens[0]["state"]
    assert "[Page 2]\nPassage 1: page 2 part 0" in screens[1]["state"]
    a = out["answers"]["r"]
    assert a["top"] == "p2.1" and a["requests"] == 2 and "choice" not in a["ranking"][0]
    assert rank.chunks([("a", "x", "g")] * 5, 2) == [[0, 1], [2, 3], [4]]  # a group larger than a request is split


def test_rank_choice_in_the_screening_state_or_a_shortlist():
    srv = server(scores)
    cands = {f"k{i}": f"item {i}" for i in range(12)}
    q = {"type": "rank", "instructions": INSTR, "candidates": cands, "chunk": 0, "top": 3}
    out = run(srv, {"state": "Pick one.", "questions": {"r": q}})
    screen, choice = srv.calls
    assert choice["state"] == screen["state"]  # one request held every candidate: the choice reads the same state
    c = choice["questions"]["choice"]
    assert c["option_keys"] == "hide" and list(c["criteria"].values()) == ["Candidate 10", "Candidate 11",
                                                                           "Candidate 12"]
    assert c["instructions"] == "Which candidate is the best match?"
    a = out["answers"]["r"]
    assert [e["key"] for e in a["ranking"][:3]] == ["k11", "k10", "k9"] and a["top"] == "k11"
    assert abs(sum(e["choice"] for e in a["ranking"][:3]) - 1) < 1e-6
    srv = server(scores)
    run(srv, {"state": "Pick one.", "questions": {"r": dict(q, choice_context="shortlist")}})
    assert srv.calls[1]["state"] == "Pick one.\n\nCandidate 1: item 9\nCandidate 2: item 10\nCandidate 3: item 11"
    srv = server(scores)
    run(srv, {"state": "Pick one.", "questions": {"r": dict(q, chunk=5)}})  # auto with 3 requests: a shortlist
    assert len(srv.calls) == 4 and srv.calls[3]["state"].endswith("Candidate 3: item 11")
    with pytest.raises(RequestError, match="screen needs every candidate in one request"):
        run(server(scores), {"state": "Pick one.", "questions": {"r": dict(q, chunk=5, choice_context="screen")}})


def test_rank_prior_candidates_first_limit_and_other_questions():
    srv = server(lambda t: 2.0)
    cands = {"a": "alpha", "b": "beta", "c": "gamma"}
    out = run(srv, {"state": "Q?", "questions": {
        "first": {"type": "noul", "instructions": "Is it a question?"},
        "r": {"type": "rank", "instructions": INSTR, "candidates": cands, "prior": {"b": 0.5, "c": 1.5}, "top": 0,
              "order": "candidates_first", "limit": 2}}})
    assert list(out["answers"]) == ["first", "r"] and out["answers"]["first"]["type"] == "noul"
    a = out["answers"]["r"]
    assert [e["key"] for e in a["ranking"]] == ["c", "a"] and abs(a["ranking"][0]["yes"] - 2 / 3) < 1e-6
    assert abs(a["ranking"][0]["score"] - 1.0) < 1e-6
    screen = next(b for b in srv.calls if "0" in b["questions"])
    assert screen["state"] == "Candidate 1: alpha\nCandidate 2: beta\nCandidate 3: gamma\n\nQ?"
    assert out["usage"]["questions"] == 2 and out["usage"]["requests"] == 2


def test_rank_chunk_zero_falls_back_to_requests_of_50_beyond_the_context():
    srv = server(lambda t: 1.0)
    srv.context = (3000, "the model's context")
    run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 0,
                                                 "candidates": [f"candidate text number {i}" for i in range(120)]}}})
    assert [len(b["questions"]) for b in srv.calls] == [50, 50, 20]
    srv = server(lambda t: 1.0)
    srv.context = (20000, "the model's context")
    run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 0,
                                                 "candidates": [f"candidate text number {i}" for i in range(120)]}}})
    assert [len(b["questions"]) for b in srv.calls] == [120]


CANDS = [f"candidate text number {i}" for i in range(120)]


def test_rank_chunk_zero_falls_back_to_requests_of_50_beyond_max_prompt():
    """A list that fits the context but not --max-prompt-mb as one shared context (every prompt holds the state):
    answered in requests of 50, not refused. basal-navigate's final stage (chunk 0, one shared context of its
    passages) was refused with 422 on basal-serve's defaults."""
    srv = server(lambda t: 1.0)
    srv.context, srv.max_prompt = (20000, "the model's context"), 400 * 1024  # (2 orders) 120: ~1 MiB; 50: ~190 KB
    out = run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 0,
                                                       "candidates": CANDS}}})
    assert [len(b["questions"]) for b in srv.calls] == [50, 50, 20]
    assert len(out["answers"]["r"]["ranking"]) == 120


def test_rank_chunk_zero_keeps_one_shared_context_within_max_prompt():
    srv = server(lambda t: 1.0)
    srv.context, srv.max_prompt = (20000, "the model's context"), 4 * 2**20
    run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 0,
                                                 "candidates": CANDS}}})
    assert [len(b["questions"]) for b in srv.calls] == [120]


@pytest.mark.parametrize("shared,sizes", [(3000, [50, 50, 20]), (10000, [120])])
def test_rank_chunk_zero_reads_one_shared_context_up_to_shared_tokens(monkeypatch, shared, sizes):
    """One shared context (chunk 0) only while its state has at most SHARED_TOKENS tokens: every question of the
    request reads the whole state, so past that size requests of 50 answer the same list several times faster (a
    one-way model in --mode fast). The 120 candidates here are ~4,600 tokens (the stand-in's tokenizer: a token per
    character), within the context and --max-prompt-mb."""
    monkeypatch.setattr(rank, "SHARED_TOKENS", shared)
    srv = server(lambda t: 1.0)
    srv.context, srv.max_prompt = (20000, "the model's context"), 4 * 2**20
    out = run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 0,
                                                       "candidates": CANDS}}})
    assert [len(b["questions"]) for b in srv.calls] == sizes and len(out["answers"]["r"]["ranking"]) == 120


@pytest.mark.parametrize("chunk,sizes", [(0, [50, 50, 20]), (None, [50, 50, 20]), (80, [80, 40]), (120, [120])])
def test_rank_on_a_dual_model_never_reads_one_shared_context(chunk, sizes):
    """A dual model reads a request of several questions in header groups of at most 4, each re-reading the whole
    state (its trained reading), so one shared context of a long list costs a read of it per 4 candidates: chunk 0
    reads requests of 50 there (as the default does), a chunk the client sets is kept. One-way models: the tests
    above (chunk 0 within the context and --max-prompt-mb: one request)."""
    srv = server(lambda t: 1.0)
    srv.context, srv.dual = (20000, "the model's context"), True
    srv.prefix_layout = "canonical"  # (the stand-in's prompts stay readable by relevance(); rank reads srv.dual)
    q = {"type": "rank", "instructions": INSTR, "top": 0, "candidates": CANDS}
    if chunk is not None:
        q["chunk"] = chunk
    out = run(srv, {"state": "Q?", "questions": {"r": q}})
    assert [len(b["questions"]) for b in srv.calls] == sizes and len(out["answers"]["r"]["ranking"]) == 120


def test_rank_in_flight_counts_its_requests():
    srv = server(lambda t: 1.0)
    seen = []
    decide = srv.decide

    async def spy(body, **kw):  # (kw: the client request's review draw, the rank part)
        seen.append((srv.in_flight, srv.queued))
        return await decide(body, **kw)
    srv.decide = spy
    run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 2, "chunk": 2,
                                                 "candidates": ["a", "b", "c", "d"]}}})
    assert srv.in_flight == 0 and all(f >= q for f, q in seen) and max(f for f, _ in seen) >= 2


@pytest.mark.parametrize("cap, most", [(None, rank.PARALLEL), (8, 4)])
def test_rank_runs_a_bounded_number_of_its_requests_at_once(cap, most):
    """A list in small chunks (600 requests at chunk 1) has at most PARALLEL requests in flight, and at most half of
    --max-requests: started all at once, they filled the cap and every other client got 503 until the list was done."""
    srv = server(lambda t: 1.0)
    if cap:
        srv.max_requests = cap
    seen, refused = [], []
    decide = srv.decide

    async def spy(body, **kw):  # (kw: the client request's review draw, the rank part)
        if not any(rank.is_rank(q) for q in body["questions"].values()):
            seen.append(srv.in_flight)
            try:
                srv.overloaded()  # (as another client's request is admitted)
            except Exception as e:  # noqa: BLE001
                refused.append(e)
        return await decide(body, **kw)
    srv.decide = spy
    out = run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 1,
                                                       "candidates": [f"c{i}" for i in range(600)]}}})
    assert len(seen) == 600 and max(seen) == most and not refused and srv.in_flight == 0
    assert len(out["answers"]["r"]["ranking"]) == 600 and out["answers"]["r"]["requests"] == 600


def test_rank_builds_a_requests_state_only_when_it_starts(monkeypatch):
    """Each screening request's body holds the whole state: they were all built before the bound on requests in flight
    applied, so a large state in small chunks held one copy per chunk at once (1,600 chunks of a 1 MiB state: 1.6 GB).
    Now a body is built when its request starts: at most the bound's number of states are alive. The ranking and the
    requests are as before."""
    srv = server(lambda t: 1.0)
    srv.max_requests = 8  # (4 requests in flight)
    built, seen = [0], []  # (seen: the bodies built when each screening request started)
    compose = rank.compose

    def counted(*a):
        built[0] += 1
        return compose(*a)
    monkeypatch.setattr(rank, "compose", counted)
    decide = srv.decide

    async def spy(body, **kw):
        if not any(rank.is_rank(q) for q in body["questions"].values()):
            seen.append(built[0])
        return await decide(body, **kw)
    srv.decide = spy
    out = run(srv, {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 1,
                                                       "candidates": [f"c{i}" for i in range(200)]}}})
    assert built[0] == 200 and seen[0] <= 4  # (built up front: all 200 before the first request started)
    assert len(out["answers"]["r"]["ranking"]) == 200


def test_rank_questions_of_one_request_share_the_bound():
    """Three rank questions of 200 requests each: PARALLEL in flight for the request, not for each question (three
    times as many would fill --max-requests again)."""
    srv = server(lambda t: 1.0)
    seen = []
    decide = srv.decide

    async def spy(body, **kw):  # (kw: the client request's review draw, the rank part)
        if not any(rank.is_rank(q) for q in body["questions"].values()):
            seen.append(srv.in_flight)
        return await decide(body, **kw)
    srv.decide = spy
    q = {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 1, "candidates": [f"c{i}" for i in range(200)]}
    out = run(srv, {"state": "Q?", "questions": {"a": q, "b": q, "c": q}})
    assert len(seen) == 600 and max(seen) == rank.PARALLEL and srv.in_flight == 0
    assert all(len(out["answers"][k]["ranking"]) == 200 for k in "abc")


def test_rank_chunk_zero_falls_back_to_requests_of_50_beyond_max_branches():
    """A list that fits the context and --max-prompt-mb but has more candidates (a question each) than --max-branches:
    answered in requests of 50, not sent as one request that the server then refuses."""
    q = {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 0, "candidates": CANDS}
    srv = server(lambda t: 1.0)
    srv.max_branches = 119
    out = run(srv, {"state": "Q?", "questions": {"r": q}})
    assert [len(b["questions"]) for b in srv.calls] == [50, 50, 20] and out["answers"]["r"]["candidates"] == 120
    srv = server(lambda t: 1.0)
    srv.max_branches = 120
    run(srv, {"state": "Q?", "questions": {"r": q}})
    assert [len(b["questions"]) for b in srv.calls] == [120]


@pytest.mark.parametrize("others", [False, True])
def test_a_failed_rank_request_cancels_its_other_requests(others):
    """One failed sub-request fails the rank request, and the others are cancelled: their work (being prepared, queued)
    is dropped, never run for nobody after the client got its error (a server answering the next clients behind
    it)."""
    srv = server(lambda t: 1.0)
    started, finished = [], []
    decide = srv.decide

    async def spy(body, **kw):  # (kw: the client request's review draw, the rank part)
        if any(rank.is_rank(q) for q in body["questions"].values()):
            return await decide(body, **kw)
        i = len(started)
        started.append(i)
        if i == 0:
            raise RequestError("the first chunk is longer than the context")
        await asyncio.sleep(0.3)  # (a long preparation)
        finished.append(i)
        return await decide(body, **kw)
    srv.decide = spy
    body = {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 2,
                                               "candidates": list("abcdefgh")}}}
    if others:
        body["questions"]["q"] = {"type": "noul", "instructions": "Other?"}

    async def go():
        with pytest.raises(RequestError, match="first chunk"):
            await srv._run(body)
        await asyncio.sleep(0.6)  # the others would have finished by now
    asyncio.run(go())
    assert len(started) == 4 + others and finished == [] and srv.in_flight == 0


@pytest.mark.parametrize("q, msg", [
    ({"instructions": "Is it relevant?", "candidates": ["a", "b"]}, "{candidate}"),
    ({"candidates": "a b"}, "candidates must be"),
    ({"candidates": []}, "no candidates"),
    ({"candidates": {"a": "x"}, "top": 1}, "top must be 0"),
    ({"candidates": ["a", "b"], "top": 11}, "top must be an integer from 0 to 10"),
    ({"candidates": ["a", "b"], "chunk": -1}, "chunk must be"),
    ({"candidates": ["a", "b"], "choice_context": "all"}, "choice_context"),
    ({"candidates": ["a", "b"], "order": "last"}, "order must be"),
    ({"candidates": ["a", "b"], "prior": {"7": 1}}, "unknown candidates"),
    ({"candidates": ["a", "b"], "prior": {"0": -1}}, "prior must be"),
    ({"candidates": ["a", "b"], "prior": {"0": float("inf")}}, "not a finite number"),  # (the request's check)
    ({"candidates": ["a", "b"], "prior": {"0": float("nan")}}, "not a finite number"),
    ({"candidates": ["a", "b"], "prior": {"0": 10**400}}, "prior must be"),
    ({"candidates": [{"key": "a", "text": "x"}, {"key": "a", "text": "y"}]}, "unique"),
    ({"candidates": [{"key": "a"}]}, "has no text"),
    ({"candidates": ["a", "b"], "max_error": 0.05}, "max_error is not available"),
    ({"candidates": ["a", "b"], "label": ""}, "label must be"),
])
def test_rank_refusals(q, msg):
    body = {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, **q}}}
    with pytest.raises(RequestError, match=re.escape(msg)):
        run(server(lambda t: 1.0), body)


@pytest.mark.parametrize("q, msg", [
    pytest.param({"label": None}, "label must be", id="label-null"),  # (not "None 1", "Which none is the best match?")
    pytest.param({"choice_instructions": None}, "choice_instructions must be", id="choice-null"),  # (failed after
    pytest.param({"prior": []}, "prior must be", id="prior-list"),  # every screening request) (not read as no prior)
])
def test_rank_null_label_or_question_and_a_list_prior_are_refused(q, msg):
    body = {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "candidates": ["a", "b"], **q}}}
    with pytest.raises(RequestError, match=re.escape(msg)):
        run(server(lambda t: 1.0), body)


def test_rank_null_title_and_prior_stay_none():
    """A null list_title is no heading and a null prior no prior, as before; only label, choice_instructions and a
    prior that is no object are refused (test_rank_refusals)."""
    spec = rank.parse("r", {"instructions": INSTR, "candidates": ["a", "b"], "list_title": None, "prior": None}, 255,
                      "en")
    assert spec["title"] is None and spec["prior"] == {} and spec["label"] == "Candidate"
    assert spec["choice"] == "Which candidate is the best match?"


def test_rank_media_refused_and_polish_defaults():
    with pytest.raises(RequestError, match="media"):
        run(server(lambda t: 1.0), {"state": "Q?", "media": [], "questions": {"r": {
            "type": "rank", "instructions": INSTR, "candidates": ["a", "b"]}}})
    spec = rank.parse("r", {"instructions": "Czy {candidate} pasuje?", "candidates": ["a", "b"]}, 255, "pl")
    assert spec["label"] == "Kandydat" and spec["choice"] == "Która pozycja najlepiej pasuje?" and spec["top"] == 20
    assert rank.parse("r", {"instructions": INSTR, "candidates": ["a", "b"]}, 10, "en")["top"] == 10


def test_rank_candidates_per_request_capped():
    """Every 50 candidates are one engine request through the queue all clients share: a server takes at most
    --rank-max-candidates (default 10,000) per request, all its rank questions together."""
    from basal.server import parser
    assert parser().parse_args([]).rank_max_candidates == rank.MAX_CANDIDATES == 10_000
    srv = server(lambda t: 1.0)
    srv.rank_max = 100
    q = {"type": "rank", "instructions": INSTR, "top": 0}
    with pytest.raises(RequestError, match="101 candidates, more than the 100 this server takes per request"):
        run(srv, {"state": "Q?", "questions": {"r": dict(q, candidates=["x"] * 101)}})
    with pytest.raises(RequestError, match="120 rank candidates in this request, more than the 100"):
        run(srv, {"state": "Q?", "questions": {"a": dict(q, candidates=["x"] * 60), "b": dict(q, candidates=["y"] * 60)}})
    assert srv.calls == []  # refused before any engine request
    out = run(srv, {"state": "Q?", "questions": {"r": dict(q, candidates=["x"] * 100)}})
    assert out["answers"]["r"]["candidates"] == 100 and out["usage"]["requests"] == 2


def test_rank_requests_never_fill_the_cap_other_clients_are_admitted_under():
    """--max-requests 8: each rank request's own requests (up to half the cap) were counted against the cap, so two
    rank requests in flight (2 + 4 + 4) refused a third client's request with 503, though three client requests were
    in flight. The cap counts the clients' requests; rank's own requests share one bound on the server, half the cap,
    so the two rank requests together never have more than 4 of them in flight."""
    srv = server(lambda t: 1.0)
    srv.max_requests = 8
    seen, refused = [], []
    decide = srv.decide

    async def spy(body, **kw):
        if not any(rank.is_rank(q) for q in body["questions"].values()):
            seen.append(srv.in_flight)  # (the rank requests' own requests in flight: decide is called directly)
            await asyncio.sleep(0.001)
            try:
                srv.overloaded()  # (as a third client's request is admitted)
            except Exception as e:  # noqa: BLE001
                refused.append(e)
        return await decide(body, **kw)
    srv.decide = spy
    body = {"state": "Q?", "questions": {"r": {"type": "rank", "instructions": INSTR, "top": 0, "chunk": 1,
                                                "candidates": [f"c{i}" for i in range(40)]}}}

    async def go():
        srv.clients = 2  # (the two rank requests, as Server.serve counts them)
        try:
            return await asyncio.gather(srv._run(body), srv.decide(body))
        finally:
            srv.clients = 0
    a, b = asyncio.run(go())
    assert not refused and max(seen) == 4 and srv.in_flight == 0
    assert a["answers"]["r"]["requests"] == b["answers"]["r"]["requests"] == 40


def test_rank_choice_context_screen_multichunk_fails_before_engine_and_isolates_per_question(monkeypatch):
    """Multi-chunk rank with choice_context='screen' fails at admission with zero engine calls (both explicit chunk > 0
    and chunk == 0 when fits() is False), and isolates cleanly under errors='per_question' alongside sibling errors."""
    calls = 0

    def spy(prompt, ids):
        nonlocal calls
        calls += 1
        return [1.0 / len(ids)] * len(ids)

    srv = FakeServer(spy)
    bad_rank = {
        "type": "rank",
        "instructions": "Is {candidate} relevant?",
        "candidates": ["a", "b", "c", "d", "e"],
        "chunk": 2,
        "top": 2,
        "choice_context": "screen",
    }
    body = {
        "state": "Pick the best candidate.",
        "questions": {
            "ok": {"type": "noul", "instructions": "Valid?"},
            "r": bad_rank,
        },
    }
    with pytest.raises(RequestError, match="choice_context screen needs every candidate in one request"):
        asyncio.run(srv._run(body))
    assert calls == 0

    async def run_serve(req):
        srv.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await srv.queue.get()
                srv.entries += 1
                fut.set_result([srv.probs_for(p, i) for p, i in zip(prompts, ids)])

        w = asyncio.get_running_loop().create_task(worker())
        await asyncio.sleep(0)
        try:
            return await srv.serve(req)
        finally:
            w.cancel()

    # errors='per_question' isolates both the invalid rank question and another invalid sibling while answering 'ok'
    out = asyncio.run(run_serve({
        "state": "Pick the best candidate.",
        "errors": "per_question",
        "questions": {
            "ok": {"type": "noul", "instructions": "Valid?"},
            "r": bad_rank,
            "bad_choice": {"type": "choice", "instructions": "Only one?", "criteria": {"only": "one"}},
        },
    }))
    assert "noul" in out["answers"]["ok"]
    assert out["answers"]["r"]["code"] == "INVALID_REQUEST"
    assert out["answers"]["bad_choice"]["code"] == "INVALID_REQUEST"
    assert sorted(out["usage"]["errors"]) == ["bad_choice", "r"]

    # chunk == 0 when fits() is False also fails before any screening engine call
    calls = 0
    monkeypatch.setattr(rank, "fits", lambda *a, **kw: False)
    body_c0 = {
        "state": "Pick the best candidate.",
        "questions": {
            "ok": {"type": "noul", "instructions": "Valid?"},
            "r0": {
                "type": "rank",
                "instructions": "Is {candidate} relevant?",
                "candidates": [f"c{i}" for i in range(rank.CHUNK + 1)],
                "chunk": 0,
                "top": 2,
                "choice_context": "screen",
            },
        },
    }
    with pytest.raises(RequestError, match="choice_context screen needs every candidate in one request"):
        asyncio.run(srv._run(body_c0))
    assert calls == 0
    out0 = asyncio.run(run_serve({**body_c0, "errors": "per_question"}))
    assert "noul" in out0["answers"]["ok"]
    assert out0["answers"]["r0"]["code"] == "INVALID_REQUEST"
    assert out0["usage"]["errors"] == ["r0"]
