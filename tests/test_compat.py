"""The request shape of vLLM's structured-diffusion /v1/systemone on basal-serve: depends_on / ask_if (a post-filter:
a skipped question is answered null), the "images" alias of media and --error-format openai. Without these fields and
the flag, requests and answers are as before."""
import asyncio

import httpx
import pytest

from basal.server import Server, error_body, http_app, images_as_media, parser
from tests.test_calibrate import engine  # noqa: F401  (a pytest fixture: the stub engine behind --mode eager)
from tests.test_http_status import AppServer, Engine
from tests.test_server import FakeServer


def noul(p, **kw):
    return dict(type="noul", instructions="Is it?", criteria={"true": f"Yes ~{p}", "false": f"No ~{1 - p}"}, **kw)


CHOICE = dict(type="choice", instructions="Which team?", option_keys="hide",
              criteria={"billing": "Billing ~0.2", "tech": "Tech ~0.8"})
SCORE = dict(type="score", instructions="Tone?", criteria=["calm ~0.1", "annoyed ~0.7", "furious ~0.2"])


@pytest.fixture
def ask(engine):  # noqa: F811
    srv = Server(parser().parse_args(["--mode", "eager"]))

    def run(questions, **body):
        async def go():
            w = asyncio.get_running_loop().create_task(srv.worker())
            try:
                return await srv.decide({"state": "x", "questions": questions, **body})
            finally:
                w.cancel()
        return asyncio.run(go())
    return run


def test_ask_if_answers_null_when_the_condition_fails(ask):
    out = ask({"urgent": noul(0.9), "team": dict(CHOICE, ask_if={"urgent": ["yes"]}),
               "tone": dict(SCORE, ask_if={"team": ["billing"]}),
               "late": dict(noul(0.6), ask_if={"tone": ["annoyed ~0.7"], "urgent": [True]})})
    a = out["answers"]
    assert a["team"]["choice"] == "tech" and a["tone"] is None and a["late"] is None   # late: tone was skipped
    assert out["usage"]["skipped"] == ["tone", "late"]
    out = ask({"urgent": noul(0.2), "team": dict(CHOICE, ask_if={"urgent": ["yes", "true"]}),
               "tone": dict(SCORE, ask_if={"urgent": ["no"]}), "lvl": dict(SCORE, ask_if={"tone": ["1"]})})
    assert out["answers"]["team"] is None and out["answers"]["tone"]["probabilities"]["1"] > 0.5
    assert out["answers"]["lvl"] is not None and out["usage"]["skipped"] == ["team"]  # a level key or its text


def test_without_the_fields_nothing_changes(ask):
    plain = ask({"urgent": noul(0.9), "team": CHOICE})
    assert "skipped" not in plain["usage"]
    dep = ask({"urgent": noul(0.9), "team": dict(CHOICE, depends_on=["urgent"])})   # depends_on only orders
    for out in (plain, dep):
        out["usage"].pop("latency_ms")
    assert dep == plain


@pytest.mark.parametrize("questions,message", [
    ({"a": noul(0.9, ask_if={"b": ["yes"]})}, "depends on unknown question 'b'"),
    ({"a": noul(0.9, depends_on=["a"])}, "depends on unknown question 'a'"),
    ({"a": noul(0.9, depends_on="b"), "b": noul(0.5)}, "depends_on must be a list"),
    ({"a": noul(0.9, ask_if={"b": []}), "b": noul(0.5)}, "non-empty list"),
    ({"a": noul(0.9, ask_if={"b": ["maybe"]}), "b": noul(0.5)}, "ask_if values ['maybe'] for 'b'"),
    ({"a": noul(0.9, ask_if={"b": ["sales"]}), "b": CHOICE}, "must be among ['billing', 'tech']"),
    ({"a": noul(0.9, depends_on=["b"]), "b": noul(0.5, ask_if={"a": ["no"]})}, "a cycle among ['a', 'b']"),
    ({"a": noul(0.9, ask_if={"b": ["defer"]}),
      "b": {"type": "act", "instructions": "?", "criteria": {"true": "y", "false": "n"},
            "costs": {"wrong": 2, "defer": 1}}}, "not a choice, noul or score question"),
])
def test_ask_if_refusals(ask, questions, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        ask(questions)


def _old_order(questions):
    """ask_gates' order (and cycle) before it counted each question down: every layer rescanned every question."""
    deps = {n: set(q.get("depends_on") or []) | set(q.get("ask_if") or {}) for n, q in questions.items()}
    order, done = [], set()
    while len(done) < len(deps):
        ready = [n for n in deps if n not in done and deps[n] <= done]
        if not ready:
            return f"a cycle among {sorted(set(deps) - done)}"
        done.update(ready)
        order += [n for n in ready if questions[n].get("ask_if")]
    return order


def test_ask_if_order_and_cycles_are_as_before():
    """The questions with an ask_if come in the same order as before (each after every question it names, layer by
    layer in the request's order), and a cycle names the same questions."""
    import random

    from basal.prompt import RequestError
    from basal.server import ask_gates, to_items
    rnd = random.Random(0)
    for trial in range(400):
        n = rnd.randint(1, 12)
        names = [f"q{i}" for i in rnd.sample(range(50), n)]
        qs = {}
        for i, name in enumerate(names):
            q = noul(0.5)
            pool = names if trial % 3 == 0 else names[:i]  # (a third may hold cycles)
            pick = [x for x in pool if x != name and rnd.random() < 0.3]
            if pick and rnd.random() < 0.7:
                q["ask_if"] = {x: ["yes"] for x in pick[:2]}
            if len(pick) > 2:
                q["depends_on"] = pick[2:]
            qs[name] = q
        want = _old_order(qs)
        try:
            got = [name for name, _ in ask_gates(qs, to_items("", qs))]
        except RequestError as e:
            got = str(e).removeprefix("depends_on / ask_if: ")
        assert got == want, qs


def test_a_long_ask_if_chain_is_ordered_in_linear_time():
    """4 096 questions, each gated on the one before (the --max-branches default): 16 times the chain takes far less
    than 256 times as long (the layers rescanned every question: 0.4 s, twice per request, on the event loop)."""
    import time

    from basal.server import ask_gates, to_items

    def chain(n):
        qs = {"q0": noul(0.5)}
        qs.update({f"q{i}": noul(0.5, ask_if={f"q{i - 1}": ["yes"]}) for i in range(1, n)})
        return qs, to_items("", qs)

    def best(qs, items, reps):
        out = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            ask_gates(qs, items)
            out = min(out, time.perf_counter() - t)
        return out
    small, large = chain(256), chain(4096)
    best(*small, 1)
    ratio = best(*large, 2) / max(best(*small, 5), 1e-4)
    assert ratio < 64, f"16 x the chain took {ratio:.0f} x as long"


def test_images_alias():
    assert images_as_media(["data:image/png;base64,iVBO", {"content_type": "image/jpeg", "base64": "/9j/"}]) == [
        {"type": "image", "data": "data:image/png;base64,iVBO"}, {"type": "image", "data": "/9j/"}]
    for bad in ([], "x", ["http://a/b.png"], [{"content_type": "text/plain", "base64": "QQ=="}]):
        with pytest.raises(ValueError, match="images"):
            images_as_media(bad)
    run = lambda body: asyncio.run(FakeServer([0.5, 0.5])._run({"state": "x", "questions": {"q": noul(0.5)}, **body}))
    for body in ({"images": ["data:image/png;base64,iVBO"]}, {"media": [{"type": "image", "data": "iVBO"}]}):
        with pytest.raises(ValueError, match="this server does not take media"):   # the alias reaches media
            run(body)
    with pytest.raises(ValueError, match="media or images, not both"):
        run({"images": ["data:image/png;base64,iVBO"], "media": [{"type": "image", "data": "iVBO"}]})


def test_error_format():
    from basal.prompt import RequestError
    e = RequestError("missing field 'state'")
    assert error_body(e) == ({"error": "missing field 'state'", "code": "INVALID_REQUEST",
                              "detail": [{"loc": ["body"], "msg": "missing field 'state'", "type": "value_error"}]}, 422)
    assert error_body(RuntimeError("boom")) == ({"error": "internal server error: the server's log has its cause",
                                                 "code": "INTERNAL_ERROR"}, 500)  # #62's code, no detail, no text
    assert error_body(e, "openai") == ({"error": {"message": "missing field 'state'", "type": "validation_error",
                                                  "code": 422}}, 422)
    assert error_body(RuntimeError("boom"), "openai")[0]["error"]["type"] == "server_error"
    assert parser().parse_args([]).error_format == "basal"

    async def go(fmt):
        srv = AppServer(Engine())
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            app = http_app(srv, "fast") if fmt is None else http_app(srv, "fast", error_format=fmt)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://basal") as c:
                return await c.post("/v1/systemone", json={"questions": {}})
        finally:
            w.cancel()
    default, basal, openai = (asyncio.run(go(f)) for f in (None, "basal", "openai"))
    assert default.status_code == basal.status_code == openai.status_code == 422
    assert default.content == basal.content
    assert basal.json()["error"] == "missing field 'state'" and basal.json()["code"] == "INVALID_REQUEST"  # #62
    assert openai.json()["error"]["message"] == "missing field 'state'"


def test_ask_if_names_a_choice_key_given_as_a_number_or_null_by_its_json_text():
    """A choice whose options are a list of keys, some not text (1, null): ask_if on it answered HTTP 500 (its message
    sorted the keys, and text and numbers do not sort together), and such a key could not be named at all. It is named
    by its JSON text, as the answer writes it ("1", "null"); an unknown value is refused with the keys listed."""
    from basal.server import ask_gates, to_items
    choice = {"type": "choice", "instructions": "Which?", "criteria": [1, "b", None]}

    def gates(ask_if):
        questions = {"c": choice, "d": dict(noul(0.5), ask_if=ask_if)}
        return ask_gates(questions, to_items("x", questions))
    assert gates({"c": ["1", "null"]}) == [("d", {"c": {1, None}})]
    with pytest.raises(ValueError, match=r"ask_if values \['z'\] for 'c' must be among \['1', 'b', 'null'\]"):
        gates({"c": ["z"]})
    srv = FakeServer([0.7, 0.2, 0.1])
    srv.orders = 1
    out = asyncio.run(srv._run({"state": "x", "questions": {"c": choice, "d": dict(noul(0.5), ask_if={"c": ["1"]}),
                                                            "e": dict(noul(0.5), ask_if={"c": ["null"]})}}))
    assert out["answers"]["c"]["choice"] == 1 and out["answers"]["d"] is not None and out["answers"]["e"] is None


def test_option_keys_given_as_null_or_true_are_shown_to_the_model_as_the_answer_writes_them():
    """A list of option keys without descriptions: a key that is not text was shown to the model as Python writes it
    (None, True), while the answer's keys are JSON (null, true). It is shown as JSON text, for choice options and for
    multi labels; text and numbers are shown as before."""
    from basal.server import to_items
    crit = [None, True, 2.5, 1e16, "x"]
    choice = to_items("s", {"c": {"type": "choice", "instructions": "Which?", "criteria": crit}})[0]
    assert choice["branches"][0][1] == ["null", "true", "2.5", "1e+16", "x"]
    multi = to_items("s", {"m": {"type": "multi", "instructions": "Which?", "criteria": crit}})[0]
    assert multi["labels"] == ["null", "true", "2.5", "1e+16", "x"]


def test_the_ask_if_gates_are_read_once_per_request(ask, monkeypatch):
    """ask_gates (the order, the cycle check and the values of ask_if) ran twice per request: in admit, then again in
    decide on the same questions. decide takes admit's gates; the answers and the skipped questions are as before."""
    from basal import server as S
    calls = []
    real = S.ask_gates
    monkeypatch.setattr(S, "ask_gates", lambda *a, **k: calls.append(1) or real(*a, **k))
    questions = {"urgent": noul(0.2), "team": dict(CHOICE, ask_if={"urgent": ["yes"]}),
                 "tone": dict(SCORE, ask_if={"urgent": ["no"]})}
    out = ask(questions)
    assert len(calls) == 1
    assert out["answers"]["team"] is None and out["answers"]["tone"] is not None and out["usage"]["skipped"] == ["team"]


def test_ask_if_names_a_numeric_choice_key_by_a_number_too_and_an_object_key_is_refused_with_a_message():
    """A choice over the list [1, 2]: ask_if {"q1": [1]} was refused (only text was taken) though the answer's choice
    is 1. A number names the key of the same JSON text, as "1" does; a number that is no key is refused with the keys
    listed. An object or a list as an option key failed with "unhashable type: 'dict'"; the message now says to give
    the description as {key: description}."""
    from basal.server import ask_gates, to_items
    choice = {"type": "choice", "instructions": "Which?", "criteria": [1, 2]}

    def gates(ask_if):
        questions = {"q1": choice, "q2": dict(noul(0.5), ask_if=ask_if)}
        return ask_gates(questions, to_items("x", questions))
    assert gates({"q1": [1]}) == gates({"q1": ["1"]}) == [("q2", {"q1": {1}})]
    with pytest.raises(ValueError, match=r"ask_if values \['3'\] for 'q1' must be among \['1', '2'\]"):
        gates({"q1": [3]})
    with pytest.raises(ValueError, match=r"not an object or a list; give an option's description as criteria"):
        to_items("x", {"q1": {"type": "choice", "instructions": "Which?", "criteria": [{}, "a"]}})
