"""Acceptance tests, written from the review's scenarios: the decision log and basal-feedback keep requests apart when
their answers can differ, and record what the client was served.

- H09: two requests whose score levels are in the opposite order, or that differ only in a reading setting (facts,
  think, early_exit), are two requests to basal-feedback; a genuine retry of one request is still one.
- H11: two starts of a local model under the same name with other weights in its folder are two serving
  configurations; selecting the latest keeps only the second run's decisions.
- M05: a question skipped by ask_if (null for the client) is not logged as a served choice, and on the think path a
  rank question's own requests keep the client request's draw and their rank marker.
"""
import asyncio
import json

import pytest

from basal import feedback
from basal import server as S
from basal import think as T
from basal.server import Server, parser
from tests.test_calibrate import StubBackend, engine  # noqa: F401 (fixture)

YES = {"type": "noul", "instructions": "Covered?", "criteria": {"true": "Yes ~0.9", "false": "No ~0.1"}}
LEVELS = {"low": "Low risk ~0.3", "high": "High risk ~0.7"}
LEVELS_REVERSED = {"high": "High risk ~0.7", "low": "Low risk ~0.3"}


def score(levels):
    return {"type": "score", "instructions": "How risky is the order?", "criteria": dict(levels)}


def args(tmp_path, *flags):
    return parser().parse_args(["--mode", "eager", "--model", "stub", "--log-decisions", str(tmp_path / "log.jsonl"),
                                "--log-requests", "--review-sample", "1", *flags])


def decide(srv, *bodies):
    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return [await srv.decide(b) for b in bodies]
        finally:
            w.cancel()
    return asyncio.run(go())


def log_lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def run_feedback(tmp_path, labels, *extra):
    """basal-feedback over the server's log -> (labelled requests by id, report)."""
    lp, out, rep = tmp_path / "labels.jsonl", tmp_path / "labelled.jsonl", tmp_path / "report.json"
    lp.write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    try:
        assert feedback.main([str(tmp_path / "log.jsonl"), str(lp), "-o", str(out), "--report", str(rep), *extra]) == 0
    except SystemExit as e:  # (nothing to write: the report says why, for the assertion's message)
        return {}, {"exit": str(e), **feedback.join(tmp_path / "log.jsonl", lp, *extra[1:])[1]}
    reqs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r for r in reqs}, json.loads(rep.read_text(encoding="utf-8"))


class Thinking(T.ThinkServer):
    """A think server over the stub engine without its vLLM sidecar: readout 2 answers 0.9 for the first option and
    spends 7 reasoning tokens; the questions it reads are counted."""

    def __init__(self, a):
        super().__init__(a)  # (--think off: the server alone; think mode is switched on below, as ThinkServer does)
        self.think, self.think_cal, self.think_cal_name, self.think_tokens = "auto", {}, "off", 8
        self.think_log, self.log = self.log, None
        self.thought = []

    async def think_one(self, q):
        self.thought.append(q["name"])
        k = len(q["options"])
        return ([0.9] + [0.1 / (k - 1)] * (k - 1), "notes", 7, 0.0), None


# -- H09 ---------------------------------------------------------------------------------------------------------------

def test_p_h09__inverted_score_levels_are_two_requests_and_a_retry_is_one(tmp_path, engine):  # noqa: F811
    """Reversing two named score levels changes what the model reads (levels are lowest first): basal-feedback must
    not drop the second request as a repeat of the first, and its labels must attach to its own schema. A genuine
    retry (the same body again) is still one request."""
    srv = Server(args(tmp_path))
    a = {"id": "a", "state": "Order 7 was paid twice.", "questions": {"risk": score(LEVELS)}}
    b = {"id": "b", "state": "Order 7 was paid twice.", "questions": {"risk": score(LEVELS_REVERSED)}}
    outs = decide(srv, a, dict(a), b)
    assert list(outs[0]["answers"]["risk"]["legend"]) == ["low", "high"]
    assert list(outs[2]["answers"]["risk"]["legend"]) == ["high", "low"]  # (the two schemas were served apart)
    got, rep = run_feedback(tmp_path, [{"id": "a", "gold": {"risk": "high"}}, {"id": "b", "gold": {"risk": "low"}}])
    assert set(got) == {"a", "b"}, rep
    assert list(got["a"]["questions"]["risk"]["criteria"]) == ["low", "high"]
    assert list(got["b"]["questions"]["risk"]["criteria"]) == ["high", "low"]
    assert got["b"]["questions"]["risk"]["gold"] == "low" and got["a"]["questions"]["risk"]["gold"] == "high"
    assert rep["dropped"] == {"repeat": 1}  # (the retry of "a" only)


class ExitStub(StubBackend):
    """The stub engine with two early-exit policies, as a fast-exit engine advertises them."""
    policies = {"off": None, "0.99": 0.99}


@pytest.mark.parametrize("setting", ["facts", "early_exit", "think"])
def test_p_h09__requests_that_differ_only_in_a_reading_setting_are_two_requests(tmp_path, engine, monkeypatch,  # noqa: F811
                                                                                setting):
    """facts, early_exit and think change the reading (and so the answer) of the same state and questions: two such
    requests are two requests to basal-feedback, each label on its own request."""
    base = {"state": "The invoice of 12.03.2026 is 1230,00 zł gross.", "questions": {"covered": YES}}
    first, second = {"facts": ("off", "auto"), "early_exit": ("off", "0.99"), "think": ("off", "force")}[setting]
    if setting == "early_exit":
        monkeypatch.setattr(S, "EagerBackend", ExitStub)
    srv = (Thinking if setting == "think" else Server)(args(tmp_path))
    decide(srv, {**base, "id": "a", setting: first}, {**base, "id": "b", setting: second})
    got, rep = run_feedback(tmp_path, [{"id": "a", "gold": {"covered": "yes"}}, {"id": "b", "gold": {"covered": "no"}}])
    assert set(got) == {"a", "b"}, rep
    assert got["a"][setting] == first and got["b"][setting] == second
    assert got["b"]["questions"]["covered"]["gold"] == "no" and "repeat" not in rep["dropped"]


# -- H11 ---------------------------------------------------------------------------------------------------------------

def body(ident):
    """A request of its own per run (another state: not a repeat of another run's request)."""
    return {"id": ident, "state": f"The policy of {ident} covers fire.", "questions": {"covered": YES}}


def test_p_h11__other_local_weights_under_the_same_name_are_another_serving(tmp_path, engine):  # noqa: F811
    """Two starts of the same local folder under the same name and calibration, the weights replaced in between, write
    to one shared log: basal-feedback's latest configuration keeps only the second run's decisions."""
    (engine / "model.safetensors").write_bytes(b"weights of the first run")
    decide(Server(args(tmp_path)), body("run1"))
    (engine / "model.safetensors").write_bytes(b"other weights of the second run")
    decide(Server(args(tmp_path)), body("run2"))
    first, second = log_lines(tmp_path)
    assert first["serving"]["model"] == second["serving"]["model"]  # (the same display name)
    assert first["serving"] != second["serving"]
    got, rep = run_feedback(tmp_path, [{"id": "run1", "gold": {"covered": "yes"}},
                                       {"id": "run2", "gold": {"covered": "no"}}])
    assert set(got) == {"run2"}, rep
    assert rep["dropped"] == {"other_serving": 1} and rep["unmatched"] == ["run1"]


def test_p_h11__the_same_local_weights_restarted_are_one_serving(tmp_path, engine):  # noqa: F811
    """The control of the test above, and its other half: a restart with the weights unchanged is the same
    configuration, so both runs' decisions are kept. The weights are replaced afterwards, so the identity must come
    from the weights served, not from a value of each start."""
    (engine / "model.safetensors").write_bytes(b"the same weights")
    decide(Server(args(tmp_path)), body("run1"))
    decide(Server(args(tmp_path)), body("run2"))
    (engine / "model.safetensors").write_bytes(b"new weights")
    decide(Server(args(tmp_path)), body("run3"))
    got, rep = run_feedback(tmp_path, [{"id": x, "gold": {"covered": "yes"}} for x in ("run1", "run2", "run3")],
                            "--serving", "most")
    assert set(got) == {"run1", "run2"}, rep


# -- M05 ---------------------------------------------------------------------------------------------------------------

PARENT = {"type": "choice", "instructions": "Which team?", "criteria": {"a": "Billing ~0.9", "b": "Shipping ~0.1"}}
CHILD = {"type": "choice", "instructions": "Which carrier?", "criteria": {"x": "Post ~0.7", "y": "Courier ~0.3"},
         "ask_if": {"parent": ["b"]}}


@pytest.mark.parametrize("think", [False, True])
def test_p_m05__a_child_skipped_by_ask_if_is_not_logged_as_served(tmp_path, engine, think):  # noqa: F811
    """The client gets null for a child whose ask_if fails; the stored record must not hold a choice and
    probabilities for it as if it had been served (plain and think-enabled paths)."""
    srv = (Thinking if think else Server)(args(tmp_path))
    out, = decide(srv, {"id": "t-1", "state": "I was charged twice.", "questions": {"parent": PARENT, "child": CHILD}})
    assert out["answers"]["child"] is None and out["answers"]["parent"]["choice"] == "a"
    line, = log_lines(tmp_path)
    assert line["answers"]["parent"]["choice"] == "a"  # (the served answer is logged)
    child = line["answers"].get("child")
    served_like = isinstance(child, dict) and not child.get("skipped") and child.get("served") is not False \
        and ("choice" in child or "probabilities" in child)
    assert not served_like, f"the log records a choice the client saw as skipped: {child}"


RANK = {"type": "rank", "instructions": "Is {candidate} relevant?", "candidates": ["apple", "banana", "cherry", "plum"],
        "chunk": 2, "top": 0}


def test_p_m05__think_path_rank_requests_keep_the_clients_draw_and_their_rank_marker(tmp_path, engine, monkeypatch):  # noqa: F811
    """On a think server the log line is written after readout 2: a rank question's screening requests must still name
    the client's question and their step, and take the client request's audit draw (as on the plain path)."""
    from tests.test_trace import Backend  # (the stub engine that reads options without weights: the yes / no screen)
    monkeypatch.setattr(S, "EagerBackend", Backend)
    a = args(tmp_path)
    a.review_sample = 0.5
    srv = Thinking(a)
    outs = decide(srv, *({"id": f"rank-{i}", "state": f"Find the relevant item {i}.",
                          "questions": {"r": RANK, "covered": YES}} for i in range(12)))
    by_id = {}
    for line in log_lines(tmp_path):
        by_id.setdefault(line["id"], []).append(line)
    for i, out in enumerate(outs):
        drawn = out["answers"]["covered"].get("review") is True
        mine = by_id.get(f"rank-{i}", [])
        assert len(mine) == 3, [x.get("rank") for x in mine]
        parts = sorted((x["rank"]["step"], x["rank"]["chunk"]) for x in mine if "rank" in x)
        assert parts == [("screen", 0), ("screen", 1)]
        assert all(x["rank"]["question"] == "r" and x["rank"]["chunks"] == 2 for x in mine if "rank" in x)
        assert all(x["review_sample"]["in"] is drawn for x in mine)  # (one draw per client request)
