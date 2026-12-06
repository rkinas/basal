""""errors": "per_question": a question that would fail its request with a 422 is answered with that 422's message
and code, and the other questions are answered as the same request without it (HTTP 200, usage.errors); a valid
request is answered as without the field, and the request's own checks and limits still fail it. Through basal-serve's
app on the stub engine (the probabilities are the weights written in the options, "... ~0.7")."""
import asyncio
import json

import httpx
import pytest
from test_calibrate import StubBackend
from test_http_status import AppServer, on_app

from basal import router as R

CHOICE = {"type": "choice", "instructions": "Which team?", "criteria": {"a": "billing ~0.6", "b": "shipping ~0.3",
                                                                         "c": "other ~0.1"}}
NOUL = {"type": "noul", "instructions": "Is it urgent?", "criteria": {"true": "Yes ~0.8", "false": "No ~0.2"}}
SCORE = {"type": "score", "instructions": "How angry?", "criteria": ["calm ~0.2", "annoyed ~0.5", "furious ~0.3"]}
GOOD = {"team": CHOICE, "urgent": NOUL, "anger": SCORE}
STATE = "I was charged twice for order 1240 and nobody answers."

# a question that fails its request today (HTTP 422), each for another reason
BAD = {
    "unknown_type": {"type": "colour", "instructions": "Which?"},
    "too_many_options": {"type": "choice", "instructions": "Which?", "criteria": [f"o{i}" for i in range(11)]},
    "nan_option": {"type": "choice", "instructions": "Which?", "criteria": ["ok", float("nan")]},
    "not_an_object": "a question",
    "bad_task": {"type": "verify", "claims": []},
    "bad_rank": {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": []},
    "ask_if_unknown": dict(NOUL, ask_if={"nowhere": ["yes"]}),
    "ask_if_bad_value": dict(NOUL, ask_if={"team": ["z"]}),
    "evidence": dict(NOUL, evidence=True),
    "lone_surrogate": {"type": "noul", "instructions": "Is it \udead?"},
}


def server(**kw):
    srv = AppServer(StubBackend())
    for k, v in kw.items():
        setattr(srv, k, v)
    return srv


def post(srv, body):
    async def go(c):
        # (allow_nan: a NaN among the options, as a client may send it)
        return await c.post("/v1/systemone", content=json.dumps(body, allow_nan=True).encode(),
                            headers={"content-type": "application/json"})
    return asyncio.run(on_app(srv, go))


def answers_of(r):
    assert r.status_code == 200, r.text
    return r.json()["answers"]


def test_a_valid_request_is_answered_as_without_the_field():
    srv = server()
    plain = post(srv, {"state": STATE, "questions": GOOD}).json()
    for mode in ("per_question", "request"):
        each = post(srv, {"state": STATE, "questions": GOOD, "errors": mode}).json()
        assert each["answers"] == plain["answers"] and "errors" not in each["usage"]
        assert {k: v for k, v in each["usage"].items() if k != "latency_ms"} == \
            {k: v for k, v in plain["usage"].items() if k != "latency_ms"}


@pytest.mark.parametrize("bad", list(BAD))
def test_a_bad_question_gets_its_422_and_the_others_their_answers(bad):
    srv = server()
    body = {"state": STATE, "questions": {"team": CHOICE, bad: BAD[bad], "urgent": NOUL, "anger": SCORE}}
    today = post(srv, body)
    assert today.status_code == 422  # (as before without the field)
    r = post(srv, dict(body, errors="per_question"))
    got = answers_of(r)
    assert list(got) == ["team", bad, "urgent", "anger"]  # (the request's order)
    assert got[bad] == {"error": today.json()["error"], "code": "INVALID_REQUEST"}
    without = answers_of(post(srv, {"state": STATE, "questions": GOOD}))
    assert {k: v for k, v in got.items() if k != bad} == without
    assert r.json()["usage"]["errors"] == [bad]


def test_several_bad_questions_and_one_gated_on_a_bad_one():
    srv = server()
    qs = {"team": CHOICE, "x": BAD["unknown_type"], "follow": dict(NOUL, ask_if={"x": ["a"]}),
          "urgent": NOUL, "y": BAD["too_many_options"], "anger": SCORE,
          "if_billing": dict(NOUL, instructions="Refund?", ask_if={"team": ["a"]})}
    got = answers_of(post(srv, {"state": STATE, "questions": qs, "errors": "per_question"}))
    assert got["follow"] == {"error": "question 'follow': depends on question 'x', which has an error",
                             "code": "INVALID_REQUEST"}
    assert got["x"]["code"] == got["y"]["code"] == "INVALID_REQUEST"
    left = {k: q for k, q in qs.items() if k not in ("x", "y", "follow")}  # (ask_if over a good question: as before)
    assert {k: got[k] for k in left} == answers_of(post(srv, {"state": STATE, "questions": left}))


def test_every_question_bad():
    r = post(server(), {"state": STATE, "questions": {"x": BAD["unknown_type"], "y": BAD["not_an_object"]},
                        "errors": "per_question"})
    assert r.status_code == 200 and r.json()["usage"]["errors"] == ["x", "y"]
    assert all(a["code"] == "INVALID_REQUEST" for a in r.json()["answers"].values())


def test_a_prompt_over_the_context_is_that_questions_error():
    srv = server(context=(400, "the model's context"))
    long = {"type": "choice", "instructions": "Which?", "criteria": {"a": "x" * 500 + " ~0.5", "b": "y ~0.5"}}
    body = {"state": STATE, "questions": {"team": CHOICE, "long": long, "urgent": NOUL}}
    today = post(srv, body)
    assert today.status_code == 422 and "question 'long': the prompt is" in today.json()["error"]
    got = answers_of(post(srv, dict(body, errors="per_question")))
    assert got["long"] == {"error": today.json()["error"], "code": "INVALID_REQUEST"}
    assert {k: got[k] for k in ("team", "urgent")} == \
        answers_of(post(srv, {"state": STATE, "questions": {"team": CHOICE, "urgent": NOUL}}))


@pytest.mark.parametrize("extra,said", [
    ({"lang": "de"}, "lang must be"),
    ({"facts": "maybe"}, "facts must be"),
    ({"early_exit": "0.99"}, "early_exit"),
    ({"media": [{"type": "image", "data": "AAAA"}]}, "does not take media"),
    ({"state": "\ud800"}, "lone surrogate"),
    ({"state": None, "drop": "state"}, "missing field 'state'"),
])
def test_the_requests_own_checks_still_fail_it(extra, said):
    srv = server()
    body = dict({"state": STATE, "questions": {"team": CHOICE, "x": BAD["unknown_type"]}, "errors": "per_question"},
                **extra)
    body.pop(body.pop("drop", "drop"), None)
    r = post(srv, body)
    assert r.status_code == 422 and said in r.json()["error"]


def test_limits_of_the_whole_request_still_fail_it():
    qs = {"team": CHOICE, "x": BAD["unknown_type"], "urgent": NOUL, "anger": SCORE}
    r = post(server(max_branches=2), {"state": STATE, "questions": qs, "errors": "per_question"})
    assert r.status_code == 422 and "--max-branches 2" in r.json()["error"]
    r = post(server(max_prompt=200), {"state": STATE * 4, "questions": qs, "errors": "per_question"})
    assert r.status_code == 422
    cycle = dict(qs, a=dict(NOUL, ask_if={"b": ["yes"]}), b=dict(NOUL, ask_if={"a": ["yes"]}))  # (between questions)
    r = post(server(), {"state": STATE, "questions": cycle, "errors": "per_question"})
    assert r.status_code == 422 and "cycle" in r.json()["error"]


def test_errors_takes_two_values():
    r = post(server(), {"state": STATE, "questions": GOOD, "errors": "ignore"})
    assert r.status_code == 422 and "errors must be" in r.json()["error"]
    r = post(server(), {"state": STATE, "questions": {"x": BAD["unknown_type"]}, "errors": "request"})
    assert r.status_code == 422 and "unknown type" in r.json()["error"]


def test_the_router_keeps_the_error_answers_through_its_cascade_and_gates():
    """basal-router --escalate: an error answer is not escalated, keeps its shape, and a question gated on another
    keeps its error (the router's ask_if pass does not turn it into a skipped null)."""
    err = {"error": "question 'x': unknown type 'colour'", "code": "INVALID_REQUEST"}
    gated = {"error": "question 'g': depends on question 'x', which has an error", "code": "INVALID_REQUEST"}

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        ans = {q: {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}, "confidence": 0.6}
               for q in qs if q not in ("x", "g")}
        if "x" in qs:
            ans["x"], ans["g"] = err, gated
        return httpx.Response(200, json={"model": "m", "answers": ans, "usage": {"errors": ["x", "g"]}})
    rt = R.Router(["http://a"], transport=httpx.MockTransport(handler), escalate=["http://big"], below=0.8)
    body = {"state": "s", "errors": "per_question",
            "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}, "x": {"type": "colour"},
                          "g": {"type": "noul", "ask_if": {"x": ["a"]}}}}

    async def go():
        app = R.app(rt, poll_s=60)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://router") as c:
            await rt.poll()
            return await c.post("/v1/systemone", json=body)
    out = asyncio.run(go()).json()
    assert out["answers"]["x"] == err and out["answers"]["g"] == gated
    assert "skipped" not in out["usage"] and out["usage"]["errors"] == ["x", "g"]


def test_the_per_question_checks_read_the_whole_state_a_fixed_number_of_times(monkeypatch):
    """After the request fails, each question is checked without the engine; a question that reads no text of the state
    (not a task, not rank) is checked over an empty one. Each check walked the whole state on the event loop before:
    a 1 MB body of 40 000 small objects and 560 questions, one invalid, held it for over 9 s."""
    import basal.server as server_module
    state = [{"k": i, "v": "x"} for i in range(200)]
    walks = []
    real = server_module.check_json

    def counting(body, *a, **kw):
        if isinstance(body, dict) and body.get("state") == state:  # (the request's state, as the server parsed it)
            walks.append(1)
        return real(body, *a, **kw)
    monkeypatch.setattr(server_module, "check_json", counting)
    counts = []
    for n in (4, 40):
        walks.clear()
        qs = dict({f"q{i}": dict(NOUL, instructions=f"Is it urgent {i}?") for i in range(n)}, bad=BAD["unknown_type"],
                  gated=dict(NOUL, ask_if={"q0": ["yes"]}))
        got = answers_of(post(server(), {"state": state, "questions": qs, "errors": "per_question"}))
        assert got["bad"]["code"] == "INVALID_REQUEST" and got["q0"]["type"] == "noul"
        counts.append(len(walks))
    assert counts[0] == counts[1], counts


def test_a_task_question_is_still_checked_over_the_state():
    """A task question reads the state's text (compress splits it), so its check keeps the state: over a blank state
    it fails as that state makes it fail (over an empty one it would say that compress needs a text state)."""
    qs = {"team": CHOICE, "x": BAD["unknown_type"], "short": {"type": "compress", "instructions": "Keep the facts."}}
    body = {"state": "   ", "questions": qs}
    today = post(server(), dict(body, questions={"team": CHOICE, "short": qs["short"]}))
    assert today.status_code == 422 and today.json()["error"] == "question 'short': the state has no text to compress"
    got = answers_of(post(server(), dict(body, errors="per_question")))
    assert got["short"] == {"error": today.json()["error"], "code": "INVALID_REQUEST"}
    assert got["x"]["code"] == "INVALID_REQUEST" and got["team"]["type"] == "choice"


def _each(srv, body):
    """srv.respond(body) with FakeServer's stand-in worker on the text queue."""
    async def go():
        srv.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await srv.queue.get()
                fut.set_result([srv.probs_for(p, i) for p, i in zip(prompts, ids)])
        w = asyncio.get_running_loop().create_task(worker())
        try:
            return await srv.respond(body)
        finally:
            w.cancel()
    return asyncio.run(go())


@pytest.mark.parametrize("name,q,said", [
    ("ev", {"type": "noul", "instructions": "Is it a receipt?", "evidence": True}, "evidence is not available with media"),
    ("best", {"type": "rank", "instructions": "Does {candidate} fit?", "candidates": ["a", "b"]},
     "rank questions do not take media"),
])
def test_a_question_that_takes_no_media_fails_alone_in_a_request_with_media(name, q, said):
    """A request with media and one question that cannot read it (evidence, rank): that question gets the request's
    error, and the others are answered over the media (the whole request failed before)."""
    from test_media import MediaServer, png
    from basal.prompt import RequestError
    srv = MediaServer([0.8, 0.2])
    noul = {"type": "noul", "instructions": "Is there a receipt in the picture?"}
    body = {"state": "", "lang": "en", "media": [{"type": "image", "data": png()}], "questions": {"q": noul, name: q}}
    with pytest.raises(RequestError, match=said):
        _each(srv, body)
    out = _each(srv, dict(body, errors="per_question"))
    assert out["answers"][name] == {"error": said, "code": "INVALID_REQUEST"} and out["usage"]["errors"] == [name]
    alone = _each(srv, dict(body, questions={"q": noul}))
    assert out["answers"]["q"] == alone["answers"]["q"]


def test_evidence_over_a_truncated_state_fails_only_its_question():
    """--context-overflow truncate cut the state, and one question asks for evidence: it gets the error, the others are
    answered over the cut state (the whole request failed before); without "errors" the request fails as before."""
    from types import SimpleNamespace

    from basal.prompt import RequestError
    from test_server import FakeServer
    from test_server_truncate import _DecTok
    srv = FakeServer([0.7, 0.3])
    srv.tok, srv.overflow, srv.trunc_head = _DecTok(), "truncate", 0.5
    srv.context, srv.evidence = (400, "the test's context"), SimpleNamespace(available=True)
    noul = {"type": "noul", "instructions": "Is it urgent?"}
    body = {"state": "The customer writes about a card. " * 40, "questions": {"q": noul, "ev": dict(noul, evidence=True)}}
    with pytest.raises(RequestError, match="^evidence is not available for a state truncated"):
        _each(srv, body)
    out = _each(srv, dict(body, errors="per_question"))
    assert out["answers"]["ev"] == {"error": "question 'ev': evidence is not available for a state truncated to the "
                                             "context (shorten the state)", "code": "INVALID_REQUEST"}
    alone = _each(srv, dict(body, questions={"q": noul}))
    assert alone["usage"]["truncated"] and out["answers"]["q"] == alone["answers"]["q"]


def test_a_chain_of_questions_gated_on_a_bad_one_is_failed_in_linear_time(monkeypatch):
    """A question gated on one that failed fails too, transitively. That was found in passes over every question until
    none changed, so a chain named in reverse order took a pass per link: 4,096 questions, each depending on the next
    and the last invalid, held the event loop for 4.1 s. The questions' gates are now read a number of times linear
    in the questions (counted, as a timing would be noisy)."""
    import basal.server as server_module
    calls, real = [0], server_module.gate_names

    def counting(q):
        calls[0] += 1
        return real(q)
    monkeypatch.setattr(server_module, "gate_names", counting)
    counts = []
    for n in (64, 512):
        qs = {f"q{i}": dict(NOUL, depends_on=[f"q{i + 1}"]) for i in range(n - 1)}
        qs[f"q{n - 1}"] = BAD["unknown_type"]
        calls[0] = 0
        got = answers_of(post(server(), {"state": STATE, "questions": qs, "errors": "per_question"}))
        assert all(a["code"] == "INVALID_REQUEST" for a in got.values())
        assert got["q0"]["error"] == "question 'q0': depends on question 'q1', which has an error"
        counts.append(calls[0])
    assert counts[1] < 12 * counts[0], counts  # (8 x the questions; a pass per link: about 64 x)


def _gated_as_before(questions, bad):
    """The passes of 3.0.5's first candidate: over the questions in order until none changes, each naming the first of
    its names that had failed when its pass reached it."""
    from basal.server import gate_names
    bad, changed = dict(bad), True
    while changed:
        changed = False
        for name, q in questions.items():
            x = None if name in bad else next((x for x in gate_names(q) if x in bad), None)
            if x is not None:
                bad[name] = f"question {name!r}: depends on question {x!r}, which has an error"
                changed = True
    return bad


def test_questions_gated_on_bad_ones_get_the_messages_they_got_before():
    """Random acyclic gates in any request order, over random invalid questions: the same questions fail, each with
    the name it gave before."""
    import random
    rnd = random.Random(1)
    for _ in range(150):
        n = rnd.randint(2, 12)
        rank_of = rnd.sample(range(n), n)  # (a question names only lower ranked ones: no cycle)
        qs, bad = {}, {}
        for i in range(n):
            names = [f"q{j}" for j in range(n) if rank_of[j] < rank_of[i] and rnd.random() < 0.35]
            rnd.shuffle(names)
            if rnd.random() < 0.2:
                qs[f"q{i}"] = dict(BAD["unknown_type"], depends_on=names) if names else BAD["unknown_type"]
                bad[f"q{i}"] = None
            else:
                ask = {x: ["yes"] for x in names[:1] if rnd.random() < 0.5}
                q = dict(NOUL, instructions=f"Is it urgent {i}?")
                q.update(({"ask_if": ask} if ask else {}), **({"depends_on": names[len(ask):]} if names[len(ask):]
                                                             else {}))
                qs[f"q{i}"] = q
        if not bad:
            continue
        got = answers_of(post(server(), {"state": STATE, "questions": qs, "errors": "per_question"}))
        want = _gated_as_before(qs, bad)
        assert {n for n, a in got.items() if "error" in a} == set(want)
        assert {n: got[n]["error"] for n in want if want[n]} == {n: m for n, m in want.items() if m}
