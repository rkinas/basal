"""basal-feedback (basal/feedback.py): the decision log joined with reviewers' labels into basal-calibrate's labelled
input. It keeps the audit sample only, one serving configuration and one line per request (cache hits and repeats
out), matches labels by request id or the body's id, names what it leaves out, and its file goes through
basal-calibrate on the stub engine: the end-to-end path from served decisions to a fitted calibration file."""
import asyncio
import json
import random

import pytest

from basal import feedback as F
from basal.calibrate import main as calibrate
from basal.server import Server, parser
from tests.test_calibrate import engine  # noqa: F401 (fixture)

SERVING = {"model": "m", "revision": "r1", "adapter": None, "mode": "eager", "layout": "canonical", "orders": 2,
           "calibration_sha256": "abc"}
Q = {"late": {"type": "noul", "instructions": "Late?"}, "dept": {"type": "choice", "instructions": "Dept?",
                                                                  "criteria": ["billing", "tech"]}}


def line(rid, sha, *, sampled=True, serving=SERVING, cache=None, request=True, own_id=None, group=None):
    r = {"ts": 1.0, "model": "m", "request_sha256": sha, "reviewed": None, "answers": {}, "request_id": rid,
         "id": own_id, "group": group, "serving": serving, "review_sample": {"p": 0.5, "in": sampled}}
    if request:
        r["request"] = {"state": f"state {sha}", "questions": Q, **({"id": own_id} if own_id else {})}
    if cache:
        r["cache"] = "hit"
    return r


def files(tmp_path, log, labels):
    lp, bp = tmp_path / "log.jsonl", tmp_path / "labels.jsonl"
    lp.write_text("".join(json.dumps(x) + "\n" for x in log), encoding="utf-8")
    bp.write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    return lp, bp


def test_the_join_keeps_the_sample_one_configuration_and_one_line_per_request(tmp_path):
    other = {**SERVING, "calibration_sha256": "zzz"}
    log = [line("r1", "a", own_id="t-1", group="cust-1"), line("r2", "b", sampled=False), line("r3", "c", serving=other),
           line("r4", "a", cache=True), line("r5", "a"), line("r6", "d", request=False), line("r7", "e")]
    labels = [{"id": "t-1", "gold": {"late": "yes", "dept": "tech"}, "reviewer": "ola"},  # by the body's id
              {"id": "r7", "gold": {"late": "no"}},  # by the request id
              {"id": "r2", "gold": {"late": "no"}}, {"id": "r3", "gold": {"late": "no"}},  # left out by the log
              {"id": "r4", "gold": {"late": "yes"}}, {"id": "nobody", "gold": {"late": "no"}}]
    out, rep = F.join(*files(tmp_path, log, labels))
    assert [r["id"] for r in out] == ["t-1", "r7"]
    first = out[0]
    assert first["state"] == "state a" and first["group"] == "cust-1"
    assert first["questions"] == {"late": {**Q["late"], "gold": "yes"}, "dept": {**Q["dept"], "gold": "tech"}}
    assert out[1]["questions"] == {"late": {**Q["late"], "gold": "no"}} and "group" not in out[1]  # only the labelled
    assert rep["dropped"] == {"not_sampled": 1, "other_serving": 1, "cache_hit": 1, "repeat": 1, "no_request": 1}
    assert set(rep["unmatched"]) == {"r2", "r3", "nobody"} and rep["labelled_decisions"] == 3
    assert rep["serving"] == SERVING and len(rep["servings"]) == 2


def test_labels_that_are_ambiguous_conflicting_or_name_other_questions(tmp_path):
    log = [line("r1", "a", own_id="same"), line("r2", "b", own_id="same"), line("r3", "c")]
    labels = [{"id": "same", "gold": {"late": "yes"}},
              {"id": "r3", "gold": {"late": "yes", "dept": "tech", "nope": 1}},
              {"id": "r3", "gold": {"late": "no", "dept": "tech"}}]  # a second reviewer disagrees on late
    out, rep = F.join(*files(tmp_path, log, labels))
    assert rep["ambiguous"] == ["same"] and rep["conflicts"] == [("r3", "late")]
    assert rep["unknown_questions"] == [("r3", "nope")]
    assert [list(r["questions"]) for r in out] == [["dept"]]


def test_labels_of_one_request_by_its_two_ids_are_one_request(tmp_path):
    """A request is named by its request id or its body's id: labels by both are merged into one labelled request,
    and a question they disagree on is a conflict, left out (each label was its own request, twice, with both golds).
    A question two labels of one id disagree on stays out when the other id agrees with one of them."""
    log = [line("http-1", "a", own_id="body-1"), line("http-2", "b", own_id="body-2")]
    labels = [{"id": "http-1", "gold": {"late": "yes"}}, {"id": "body-1", "gold": {"late": "no", "dept": "tech"}},
              {"id": "body-2", "gold": {"late": "yes"}}, {"id": "body-2", "gold": {"late": "no"}},
              {"id": "http-2", "gold": {"late": "yes", "dept": "billing"}}]
    out, rep = F.join(*files(tmp_path, log, labels))
    assert [(r["id"], {q: v["gold"] for q, v in r["questions"].items()}) for r in out] == [
        ("body-1", {"dept": "tech"}), ("body-2", {"dept": "billing"})]
    assert rep["conflicts"] == [("body-1", "late"), ("body-2", "late")]
    assert rep["labelled_requests"] == 2 and rep["labelled_decisions"] == 2
    agree = [{"id": "http-1", "gold": {"late": "yes"}}, {"id": "body-1", "gold": {"late": "yes", "dept": "tech"}}]
    out, rep = F.join(*files(tmp_path, log, agree))
    assert [(r["id"], {q: v["gold"] for q, v in r["questions"].items()}) for r in out] == [
        ("body-1", {"late": "yes", "dept": "tech"})] and rep["conflicts"] == []


def test_a_request_with_media_is_left_out(tmp_path):
    """--log-requests keeps images and audio as their sha256 and size, so such a request cannot be read again:
    basal-feedback leaves it out and says why."""
    media = line("r2", "b")
    media["request"]["media"] = [{"type": "image", "sha256": "0" * 64, "bytes": 10}]
    out, rep = F.join(*files(tmp_path, [line("r1", "a"), media], [{"id": x, "gold": {"late": "yes"}}
                                                                   for x in ("r1", "r2")]))
    assert [r["id"] for r in out] == ["r1"] and rep["dropped"] == {"media": 1} and rep["unmatched"] == ["r2"]
    assert "with images or audio" in F.summary(rep, "x.jsonl")


def test_the_latest_or_the_most_frequent_configuration(tmp_path):
    other = {**SERVING, "model": "m2"}
    log = [line("r1", "a"), line("r2", "b"), line("r3", "c", serving=other)]
    lp, bp = files(tmp_path, log, [{"id": x, "gold": {"late": "yes"}} for x in ("r1", "r2", "r3")])
    assert [r["id"] for r in F.join(lp, bp)[0]] == ["r3"]  # the last line's
    assert [r["id"] for r in F.join(lp, bp, "most")[0]] == ["r1", "r2"]


def test_a_decision_line_without_a_request_id_is_matched_by_its_body_id(tmp_path):
    """A decision line without "request_id" (an older log, another writer) is matched by the body's id and the others
    are joined as before (it raised KeyError and the join stopped); a line with neither id is named by its label."""
    no_rid = line(None, "a", own_id="t-1")
    del no_rid["request_id"]
    neither = line(None, "b")
    del neither["request_id"]
    again = line("r9", "b", cache=True)  # (the same request, served again from the cache with a request id)
    out, rep = F.join(*files(tmp_path, [no_rid, neither, again, line("r2", "c")],
                             [{"id": "t-1", "gold": {"late": "yes"}}, {"id": "r9", "gold": {"late": "no"}},
                              {"id": "r2", "gold": {"late": "no"}}]))
    assert [r["id"] for r in out] == ["t-1", "r9", "r2"] and rep["unmatched"] == []
    assert out[1]["state"] == "state b"


def test_the_cli_writes_the_file_or_says_why_not(tmp_path, capsys):
    lp, bp = files(tmp_path, [line("r1", "a")], [{"id": "r1", "gold": {"late": "yes"}}])
    out = tmp_path / "labelled.jsonl"
    assert F.main([str(lp), str(bp), "-o", str(out), "--report", str(tmp_path / "rep.json")]) == 0
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["r1"]
    assert "1 labelled requests (1 decisions)" in capsys.readouterr().err
    assert json.loads((tmp_path / "rep.json").read_text(encoding="utf-8"))["kept_lines"] == 1
    lp2, bp2 = files(tmp_path, [line("r1", "a", sampled=False)], [{"id": "r1", "gold": {"late": "yes"}}])
    with pytest.raises(SystemExit, match="no labelled request to write"):
        F.main([str(lp2), str(bp2), "-o", str(tmp_path / "none.jsonl")])
    assert "left out: 1 lines not in the audit sample" in capsys.readouterr().err
    assert not (tmp_path / "none.jsonl").exists()
    bp2.write_text('{"id": "r1"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"labels.jsonl:1: a label needs \"gold\""):
        F.main([str(lp2), str(bp2), "-o", str(out)])
    assert F.main([str(lp), str(bp), "-o", str(out), "--serving", "all"]) == 0
    assert '"model": "m"' in capsys.readouterr().out


def test_from_served_decisions_to_a_fitted_calibration(tmp_path, engine):  # noqa: F811
    """basal-serve (the stub engine) with --log-decisions --log-requests --review-sample logs 240 requests; reviewers
    label every one; basal-feedback keeps the sampled ones; basal-calibrate fits them."""
    log, secret = tmp_path / "decisions.jsonl", tmp_path / "secret"
    secret.write_bytes(b"a-review-secret-of-enough-bytes")
    srv = Server(parser().parse_args(["--mode", "eager", "--model", "stub", "--log-decisions", str(log),
                                      "--log-requests", "--review-sample", "0.5", "--review-secret", str(secret)]))
    rnd = random.Random(0)
    bodies, gold = [], {}
    for i in range(240):
        p = rnd.uniform(0.05, 0.95)
        noul = {"type": "noul", "instructions": "Is the invoice late?",
                "criteria": {"true": f"late ~{p:.3f}", "false": f"on time ~{1 - p:.3f}"}}
        bodies.append({"id": f"t-{i}", "group": f"cust-{i // 2}", "state": f"Invoice {i}, due {i % 28 + 1} March.",
                       "questions": {"late": noul}})
        gold[f"t-{i}"] = {"late": "yes" if rnd.random() < p else "no"}

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return [await srv.decide(b) for b in bodies]
        finally:
            w.cancel()
    outs = asyncio.run(go())
    srv.log.close()
    sampled = sum("review" in o["answers"]["late"] for o in outs)  # (no max_error: every answer automated)
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"id": k, "gold": g}) + "\n" for k, g in gold.items()), encoding="utf-8")
    labelled = tmp_path / "labelled.jsonl"
    assert F.main([str(log), str(labels), "-o", str(labelled)]) == 0
    rows = [json.loads(x) for x in labelled.read_text(encoding="utf-8").splitlines()]
    drawn = [json.loads(x)["review_sample"]["in"] for x in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == sum(drawn) == sampled and 60 < len(rows) < 180
    assert all(r["questions"]["late"]["gold"] == gold[r["id"]]["late"] and r["group"].startswith("cust-")
               for r in rows)
    cal = tmp_path / "CALIBRATION.json"
    calibrate([str(labelled), "--mode", "eager", "--model", "stub", "--out", str(cal)])
    fitted = json.loads(cal.read_text(encoding="utf-8"))["fitted_on"]
    assert fitted["decisions"] == len(rows) and fitted["requests"] == len(rows) and fitted["data"] == "labelled.jsonl"


def test_review_on_eligible_duplicate_and_cache_ids_resolves_to_one_request(tmp_path):
    log = [line("original", "a"), line("repeat", "a"), line("hit", "a", cache=True)]
    out, rep = F.join(*files(tmp_path, log, [{"id": i, "gold": {"late": "yes"}} for i in ("repeat", "hit")]))
    assert [r["id"] for r in out] == ["original"]
    assert rep["unmatched"] == [] and rep["labelled_decisions"] == 1


URGENCY = {"type": "score", "instructions": "How urgent?", "criteria": {"low": "Not urgent", "high": "Urgent"}}


def served_log(tmp_path, bodies):
    """The decision log a server writes for these (request id, body) pairs, each request stored and in the audit
    sample (--log-requests --review-sample 1)."""
    from basal.decision_log import secret
    from basal.server import REQUEST_ID
    path = tmp_path / "served.jsonl"
    srv = Server.__new__(Server)
    srv.name, srv.log, srv.log_requests = "m", open(path, "w", encoding="utf-8"), True
    srv.review_rate, srv.review_key, srv.log_serving = 1.0, secret(), SERVING
    for rid, body in bodies:
        token = REQUEST_ID.set(rid)
        try:
            srv.log_decision(body, {"answers": {k: {"type": q["type"], "probabilities": [0.5, 0.5]}
                                                for k, q in body["questions"].items()}})
        finally:
            REQUEST_ID.reset(token)
    srv.log.close()
    return path


def labelled_by_id(tmp_path, log, ids, gold):
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"id": i, "gold": gold}) + "\n" for i in ids), encoding="utf-8")
    out, rep = F.join(log, labels)
    return {r["id"]: r for r in out}, rep


def test_a_label_joins_the_schema_and_the_reading_its_own_request_was_served_with(tmp_path):
    """A score question's levels are read lowest first, and facts, think and early_exit change how a request is read:
    a request whose levels are reversed, or that is read with other settings, is a request of its own in the log, so
    its label joins its own schema and settings (they were one request: the second line was dropped as a repeat and
    its label joined the first request). A genuine retry, the same body under another request id, is still one."""
    base = {"state": "Ticket 7: the printer is on fire.", "questions": {"u": URGENCY}}
    flipped = {**base, "questions": {"u": {**URGENCY, "criteria": {"high": "Urgent", "low": "Not urgent"}}}}
    served = [("r1", base), ("r2", flipped), ("r1-retry", base), ("r-facts", {**base, "facts": "auto"}),
              ("r-think", {**base, "think": "force"}), ("r-exit", {**base, "early_exit": "0.99"})]
    log = served_log(tmp_path, served)
    out, rep = labelled_by_id(tmp_path, log, [rid for rid, _ in served], {"u": "high"})
    assert sorted(out) == ["r-exit", "r-facts", "r-think", "r1", "r2"]
    assert list(out["r1"]["questions"]["u"]["criteria"]) == ["low", "high"]
    assert list(out["r2"]["questions"]["u"]["criteria"]) == ["high", "low"]
    assert (out["r-facts"]["facts"], out["r-think"]["think"], out["r-exit"]["early_exit"]) == ("auto", "force", "0.99")
    assert rep["dropped"] == {"repeat": 1} and rep["unmatched"] == [] and rep["ambiguous"] == []


def test_an_older_log_is_keyed_by_its_stored_requests(tmp_path):
    """A log of an earlier release has no request_key: each line's request is keyed from the request it stored, so
    two lines that share an old request_sha256 but hold other score levels are two requests there too, while a line
    stored without its request is not joined through the old key, which could name another schema."""
    flipped = line("r2", "a")
    flipped["request"]["questions"] = {"u": {**URGENCY, "criteria": {"high": "Urgent", "low": "Not urgent"}}}
    first = line("r1", "a")
    first["request"]["questions"] = {"u": URGENCY}
    bare = line("r3", "a", request=False)
    out, rep = labelled_by_id(tmp_path, files(tmp_path, [first, flipped, bare], [])[0], ["r1", "r2", "r3"],
                              {"u": "low"})
    assert list(out["r1"]["questions"]["u"]["criteria"]) == ["low", "high"]
    assert list(out["r2"]["questions"]["u"]["criteria"]) == ["high", "low"]
    assert sorted(out) == ["r1", "r2"] and rep["unmatched"] == ["r3"] and rep["dropped"] == {"no_request": 1}


def test_a_model_replaced_in_its_folder_starts_another_serving_configuration(tmp_path, engine):  # noqa: F811
    """Two starts of basal-serve under one name append to one log, the second with other weights in the same local
    folder: each start's lines carry its own serving configuration (the folder's content and the inference
    signature), so basal-feedback's latest configuration keeps the second start's requests only (both starts were
    one configuration, and their decisions were pooled). A start with another numerical setting is another one too."""
    log = tmp_path / "decisions.jsonl"
    args = ["--mode", "eager", "--model", "stub", "--log-decisions", str(log), "--log-requests", "--review-sample", "1"]
    noul = {"type": "noul", "instructions": "Late?", "criteria": {"true": "late ~0.7", "false": "on time ~0.3"}}

    def start(ids, *extra):
        srv = Server(parser().parse_args(args + list(extra)))

        async def go():
            w = asyncio.get_running_loop().create_task(srv.worker())
            try:
                for i in ids:
                    await srv.decide({"id": i, "state": f"Invoice {i}.", "questions": {"late": noul}})
            finally:
                w.cancel()
        asyncio.run(go())
        srv.log.close()
    (engine / "model.safetensors").write_bytes(b"the first weights")
    start(["a1", "a2"])
    (engine / "model.safetensors").write_bytes(b"other weights in the same folder")
    start(["b1", "b2"])
    out, rep = labelled_by_id(tmp_path, log, ["a1", "a2", "b1", "b2"], {"late": "yes"})
    assert sorted(out) == ["b1", "b2"] and rep["dropped"] == {"other_serving": 2}
    first, second = (json.loads(x)["serving"] for x in log.read_text(encoding="utf-8").splitlines()[1:3])
    assert first["model"] == second["model"] and first["model_content"] != second["model_content"]
    start(["c1"], "--dtype", "float32")
    out, rep = labelled_by_id(tmp_path, log, ["b1", "c1"], {"late": "yes"})
    assert sorted(out) == ["c1"] and len(rep["servings"]) == 3


def test_a_null_gold_is_not_labelled_and_conflicts_with_no_label(tmp_path):
    """A reviewer who leaves a question null has not labelled it (the labelled request leaves it out), yet the null
    disagreed with another reviewer's label of the question: a conflict, so the label was dropped. By one id or the
    request's two ids, the label is kept now; a label with only nulls labels nothing."""
    log = [line("http-1", "a", own_id="body-1"), line("r2", "b")]
    labels = [{"id": "http-1", "gold": {"late": None, "dept": "tech"}}, {"id": "body-1", "gold": {"late": "yes"}},
              {"id": "r2", "gold": {"late": "no"}}, {"id": "r2", "gold": {"late": None, "dept": None}}]
    out, rep = F.join(*files(tmp_path, log, labels))
    assert rep["conflicts"] == []
    assert [(r["id"], {q: v["gold"] for q, v in r["questions"].items()}) for r in out] == [
        ("body-1", {"late": "yes", "dept": "tech"}), ("r2", {"late": "no"})]
    out, rep = F.join(*files(tmp_path, log, [{"id": "r2", "gold": {"late": None}}]))
    assert out == [] and rep["labels"] == 1 and rep["conflicts"] == []
