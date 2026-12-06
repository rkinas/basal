"""--log-decisions: the request key covers the media and the language of a request, every line is strict JSON, and a
request is one line (a task's second round of decisions goes on it)."""
import asyncio
import json
import math
import re

import pytest

from basal import think as T
from basal.server import Server, parser
from tests.test_calibrate import engine  # noqa: F401 (fixture)
from tests.test_server import FakeServer


class Log:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


OUT = {"answers": {"q": {"type": "noul", "probabilities": [0.5, 0.5]}}}
Q = {"q": {"type": "noul", "question": "ok?"}}


def logged(body, out=OUT):
    srv = Server.__new__(Server)
    srv.name, srv.log = "m", Log()
    srv.log_decision(body, out)
    return srv.log.lines[-1]


def key(body):
    return json.loads(logged(body))["request_sha256"]


def test_two_images_with_the_same_text_have_different_keys():
    a = key({"state": "same", "questions": Q, "media": [{"type": "image", "data": "AAAA"}]})
    b = key({"state": "same", "questions": Q, "media": [{"type": "image", "data": "BBBB"}]})
    assert a != b


def test_a_different_language_is_a_different_key():
    assert key({"state": "same", "questions": Q, "lang": "pl"}) != key({"state": "same", "questions": Q, "lang": "en"})


def test_a_nan_probability_is_logged_as_strict_json():
    nan = {"answers": {"q": {"type": "noul", "probabilities": [math.nan, 1.0]}}}
    json.loads(logged({"state": "s", "questions": Q}, nan), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_a_request_without_media_or_language_keeps_its_key():
    assert key({"state": "s", "questions": Q}) == key({"state": "s", "questions": Q})


def refuse(token):
    raise ValueError(f"not strict JSON: {token}")


def test_a_request_without_media_or_language_keeps_the_key_of_2_6():
    """Decision logs of earlier releases still join by key for these requests (the key of basal 2.6 for this one)."""
    body = {"state": "Umowa z 3 maja.", "questions": Q}
    old = "266f86a1117e3da1a22996ab78541cf37b1e973325f55f897424ff18673b8896"
    assert key(body) == key(dict(body, lang=None)) == old
    assert key(dict(body, lang="pl")) != old and key(dict(body, media=[{"type": "image", "data": "AAAA"}])) != old


def test_the_images_alias_is_keyed_as_the_media_it_stands_for():
    """The think server logs the request as it came, with its "images" alias: an image sent as a {content_type,
    base64} object is keyed by its data, as the media item decide() turns it into, not as an empty one."""
    def img(data):
        return key({"state": "s", "questions": Q, "images": [{"content_type": "image/png", "base64": data}]})

    def media(data):
        return key({"state": "s", "questions": Q, "media": [{"type": "image", "data": data}]})
    assert img("AAAA") != img("BBBB") and img("AAAA") == media("AAAA")
    url = "data:image/png;base64,AAAA"
    assert key({"state": "s", "questions": Q, "images": [url]}) == media(url)


def test_nan_and_inf_are_logged_as_null():
    out = {"answers": {"q": {"type": "noul", "probabilities": [math.nan, math.inf], "confidence": -math.inf},
                       "r": {"type": "choice", "choice": "a", "probabilities": (0.25, 0.75), "confidence": 0.75}}}
    rec = json.loads(logged({"state": "s", "questions": Q}, out), parse_constant=refuse)
    assert rec["answers"]["q"] == {"type": "noul", "probabilities": [None, None], "confidence": None, "review_p": 0.0}
    assert rec["answers"]["r"] == {"type": "choice", "choice": "a", "probabilities": [0.25, 0.75], "confidence": 0.75,
                                   "review_p": 0.0}


def test_a_served_request_is_logged_with_its_language(tmp_path, engine):  # noqa: F811
    log = tmp_path / "decisions.jsonl"
    srv = Server(parser().parse_args(["--mode", "eager", "--model", "stub", "--log-decisions", str(log)]))
    noul = {"type": "noul", "instructions": "Covered?", "criteria": {"true": "Yes ~0.9", "false": "No ~0.1"}}
    body = {"state": "The policy covers fire.", "questions": {"q": noul}}

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            for b in (body, dict(body, lang="pl"), dict(body, lang="en"), body):
                await srv.decide(b)
        finally:
            w.cancel()
    asyncio.run(go())
    keys = [json.loads(line, parse_constant=refuse)["request_sha256"]
            for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(keys) == 4 and len(set(keys[:3])) == 3 and keys[3] == keys[0]


STATE = "Invoice no: FV/12\nSeller: ACME Ltd\nTotal: 120.50 EUR"
EXTRACT = {"x": {"type": "extract", "schema": {"type": "object", "properties": {"seller": {"type": "string"}}}}}


def seller(prompt, ids):
    """Position probabilities that pick the seller's line, then "ACME Ltd" among its spans (an extract text field: a
    line decision, then a second round of span decisions over that line)."""
    s = "".join(map(chr, prompt))
    opts = re.findall(r"^[A-J]\. (.*)$", s, re.M)[-len(ids):]
    line = "Which line" in s.split("<user>")[-1]
    w = [9 if (line and "ACME" in o) or (not line and o == "ACME Ltd") else 1 for o in opts]
    return [x / sum(w) for x in w]


def test_a_task_request_with_a_second_round_is_one_line():
    """The client's request is one line of the log: its second round (the span decisions of an extract text field)
    adds its decisions to that line, not a line of its own."""
    srv = FakeServer(seller)
    srv.log = Log()
    out = asyncio.run(srv._run({"state": STATE, "questions": EXTRACT}))
    assert out["answers"]["x"]["data"] == {"seller": "ACME Ltd"}  # (the second round ran)
    assert len(srv.log.lines) == 1
    rec = json.loads(srv.log.lines[0], parse_constant=refuse)
    assert list(rec["answers"]) == ["x::f::seller", "x::s::seller"]  # the line decision, then the span decision
    assert rec["answers"]["x::s::seller"]["type"] == "choice" and rec["answers"]["x::s::seller"]["probabilities"]


def test_a_task_requests_line_is_keyed_by_the_request_as_sent():
    """request_sha256 is the sha256 of the request's state and questions (docs/SERVING.md). A task request's line was
    keyed by the decisions its questions were expanded into, so a client could not find its line by the request it
    sent, and the key was not the one its audit draw used (nor the one --think auto logged). It is the key of the
    request as sent; a request without task questions keeps its key."""
    for body, probs in (({"state": STATE, "questions": EXTRACT}, seller),
                        ({"state": "s", "questions": {"t": {"type": "classify", "labels": ["a", "b"]}}}, [0.6, 0.4]),
                        ({"state": "s", "questions": {"q": {"type": "noul", "instructions": "ok?"}}}, [0.6, 0.4])):
        srv = FakeServer(probs)
        srv.orders, srv.log = 1, Log()
        asyncio.run(srv._run(json.loads(json.dumps(body))))
        assert json.loads(srv.log.lines[0], parse_constant=refuse)["request_sha256"] == Server.request_sha256(body)


def test_a_think_server_logs_a_task_request_once():
    """--think auto logs the served answers of the request as it came: one line, not one more for the second round."""
    class Probe(T.ThinkServer, FakeServer):
        def __init__(self):
            FakeServer.__init__(self, seller)
            self.think, self.think_cal, self.think_cal_name, self.think_log = "auto", {}, "off", Log()

        async def think_one(self, q):
            return None, "context"  # (readout 1's answers stay)
    srv = Probe()
    out = asyncio.run(srv._run({"state": STATE, "questions": EXTRACT}))
    assert out["answers"]["x"]["data"] == {"seller": "ACME Ltd"} and len(srv.think_log.lines) == 1
    assert list(json.loads(srv.think_log.lines[0], parse_constant=refuse)["answers"]) == ["x"]


PARENT = {"type": "noul", "instructions": "Urgent?"}
CHILD = {"type": "choice", "instructions": "Which team?", "criteria": ["billing", "tech"], "ask_if": {"parent": ["yes"]}}
RANKED = {"type": "rank", "instructions": "Is {candidate} relevant?", "candidates": ["apple", "banana", "cherry"],
          "top": 0, "chunk": 2}


class Thinking(T.ThinkServer, FakeServer):
    """--think auto over FakeServer's engine (readout 2 skips every question: readout 1's answers stay)."""

    def __init__(self, probs):
        FakeServer.__init__(self, probs)
        self.think, self.think_cal, self.think_cal_name, self.think_log = "auto", {}, "off", Log()
        self.in_flight, self.orders = 0, 1

    async def think_one(self, q):
        return None, "context"


def _lines(srv):
    return [json.loads(x, parse_constant=refuse) for x in (srv.think_log or srv.log).lines]


def _plain():
    srv = FakeServer([0.2, 0.8])  # (one order, P(true) 0.2: the parent is "no", so the child is skipped)
    srv.log, srv.in_flight, srv.think_log, srv.orders = Log(), 0, None, 1
    return srv


@pytest.mark.parametrize("make", [_plain, lambda: Thinking([0.2, 0.8])], ids=["plain", "think"])
def test_a_question_skipped_by_ask_if_is_logged_null_as_the_client_got_it(make):
    """The log was written before ask_if decided, so a child the client got as null was logged with its choice and
    probabilities; it is logged null, as served."""
    srv = make()
    out = asyncio.run(srv._run({"state": "The invoice was paid twice.", "questions": {"parent": PARENT,
                                                                                    "child": CHILD}}))
    assert out["answers"]["child"] is None and out["usage"]["skipped"] == ["child"]
    (line,) = _lines(srv)
    assert line["answers"]["child"] is None and line["answers"]["parent"]["probabilities"]


@pytest.mark.parametrize("make", [_plain, lambda: Thinking([0.2, 0.8])], ids=["plain", "think"])
def test_a_rank_questions_requests_keep_the_client_requests_ids_and_name_their_part(make):
    """The think server logged a rank question's requests without the client request's draw and ids, and without the
    marker that names their part of the rank question: as basal-serve without --think, they keep both."""
    srv = make()
    asyncio.run(srv._run({"state": "Find the fruit.", "id": "client-7", "questions": {"r": RANKED, "parent": PARENT}}))
    lines = _lines(srv)
    assert len(lines) == 3 and len({x["request_id"] for x in lines}) == 1 and {x["id"] for x in lines} == {"client-7"}
    assert sorted((x["rank"]["step"], x["rank"]["chunk"]) for x in lines if "rank" in x) == [("screen", 0),
                                                                                            ("screen", 1)]


def test_a_think_log_write_that_fails_leaves_no_log_set_for_the_next_requests():
    """The think server writes its line by setting self.log to its think log for the write. A write that raised left
    it set, and every later request was logged twice (once by the base server, once by the think pass)."""
    srv = Thinking([0.2, 0.8])

    class Failing(Log):
        def write(self, text):
            if not self.lines and not getattr(self, "failed", False):
                self.failed = True
                raise OSError("disk full")
            super().write(text)
    srv.think_log = Failing()
    body = {"state": "The invoice was paid twice.", "questions": {"parent": PARENT}}
    with pytest.raises(OSError):
        asyncio.run(srv._run(body))
    assert srv.log is None
    asyncio.run(srv._run(body))
    assert len(srv.think_log.lines) == 1
