"""--log-decisions as calibration input and --review-sample (basal/decision_log.py): every line also names the request
(its X-Request-Id, else the one generated; the body's id and group), the serving configuration and every decision's
review probability; --log-requests adds the request as sent; the file is 0600; the audit sample draws requests by a
keyed hash of their id at the given rate and marks only the drawn requests' automated answers; a response-cache hit
logs its own request id; the options are checked before a model loads. Without the new flags no answer changes."""
import asyncio
import hashlib
import json
import os
import stat

import httpx
import pytest

from basal import decision_log as D
from basal import decision_rules
from basal import server as S
from basal.auth import request_ids
from basal.server import Server, http_app, parser
from tests.test_calibrate import engine  # noqa: F401 (fixture)

YES = {"type": "noul", "instructions": "Covered?", "criteria": {"true": "Yes ~0.9", "false": "No ~0.1"}}
UNSURE = {**YES, "criteria": {"true": "Yes ~0.6", "false": "No ~0.4"}, "max_error": 0.01}  # abstains (0.97 needed)
BODY = {"state": "The policy covers fire.", "questions": {"covered": YES}}


def served(tmp_path, *flags, log=True):
    args = ["--mode", "eager", "--model", "stub", *(["--log-decisions", str(tmp_path / "log.jsonl")] if log else []),
            *flags]
    return Server(parser().parse_args(args))


def decide(srv, *bodies):
    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return [await srv.decide(b) for b in bodies]
        finally:
            w.cancel()
    return asyncio.run(go())


def lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_line_names_the_request_the_configuration_and_the_review_probabilities(tmp_path, engine):  # noqa: F811
    srv = served(tmp_path)
    decide(srv, {**BODY, "id": "t-17", "group": "customer-3", "questions": {"covered": YES, "unsure": UNSURE}}, BODY)
    first, second = lines(tmp_path)
    assert list(first)[:5] == ["ts", "model", "request_sha256", "reviewed", "answers"]  # (the fields of before, first)
    assert first["id"] == "t-17" and first["group"] == "customer-3" and first["request_id"].startswith("req_")
    assert second["id"] is None and second["group"] is None and second["request_id"] != first["request_id"]
    cal = engine / "CALIBRATION.json"
    signature = decision_rules.inference_signature(S.models_entry(srv, "eager"))
    assert first["serving"] == {"v": 2, "model": srv.name, "revision": srv.revision, "model_content": None,
                                "adapter": None, "mode": "eager", "layout": srv.layout, "orders": srv.orders,
                                "calibration_sha256": hashlib.sha256(cal.read_bytes()).hexdigest(),
                                "signature_sha256": D.signature_sha256(signature)}
    assert first["answers"]["covered"]["review_p"] == 0.0 and first["answers"]["unsure"]["review_p"] == 1.0
    assert "request" not in first and "review_sample" not in first  # (--log-requests, --review-sample: off)


def test_log_requests_stores_the_request_as_sent(tmp_path, engine):  # noqa: F811
    srv = served(tmp_path, "--log-requests")
    body = {**BODY, "id": 7, "lang": "en"}
    decide(srv, body)
    assert lines(tmp_path)[0]["request"] == body


def test_log_requests_keeps_media_as_their_sha256_and_size(tmp_path, engine):  # noqa: F811
    """--log-requests stores a request's images and audio as {"type", "sha256", "bytes"} of each file, not its base64
    (up to --max-body-mb per line: every image and recording in a file kept for review), "media" and the "images"
    alias alike; the rest of the request as sent, the request key as before."""
    import base64
    png, wav = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 40, b"RIFF" + b"\x00" * 5000
    body = {**BODY, "media": [{"type": "image", "data": base64.b64encode(png).decode()},
                              {"type": "audio", "data": base64.b64encode(wav).decode()}]}
    alias = {**BODY, "images": ["data:image/png;base64," + base64.b64encode(png).decode(),
                                {"content_type": "image/png", "base64": base64.b64encode(png).decode()}]}
    srv = served(tmp_path, "--log-requests")
    for b in (body, alias):
        srv.log_decision(b, {"answers": {"covered": {"type": "noul", "noul": 0.9}}})
    (tmp_path / "x").mkdir()
    plain = served(tmp_path / "x")  # (without --log-requests)
    plain.log_decision(body, {"answers": {"covered": {"type": "noul", "noul": 0.9}}})
    first, second = lines(tmp_path)[:2]
    image, audio = ({"type": t, "sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for t, d in
                    (("image", png), ("audio", wav)))
    assert first["request"] == {**BODY, "media": [image, audio]}
    assert second["request"] == {**BODY, "images": [image, image]}
    assert "base64" not in json.dumps([first, second]) and "iVBOR" not in json.dumps([first, second])
    other = [json.loads(x) for x in (tmp_path / "x" / "log.jsonl").read_text(encoding="utf-8").splitlines()][0]
    assert first["request_sha256"] == other["request_sha256"]  # (the key: of the request as sent, as before)


def test_a_media_digest_is_of_the_bytes_the_request_reads():
    """Every encoding the request path takes (basal/media.py) names the same file: URL-safe, unpadded, wrapped, and a
    data: URL in any case. Text that is not base64 (which the request's checks refuse) is hashed as it is."""
    import base64
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 3 + b"\xfb\xff\xfe"  # (bytes whose base64 has + and /)
    std = base64.b64encode(png).decode()
    safe = base64.urlsafe_b64encode(png).decode()
    assert "-" in safe or "_" in safe
    want = {"type": "image", "sha256": hashlib.sha256(png).hexdigest(), "bytes": len(png)}
    for data in (std, safe, safe.rstrip("="), "\n".join(std[i:i + 76] for i in range(0, len(std), 76)),
                 "data:image/png;base64," + std, "DATA:image/png;base64," + safe, "Data:image/png;base64," + std):
        assert D.media_digest("image", data) == want, data[:30]
    bad = "not base64 at all!"
    assert D.media_digest("image", bad) == {"type": "image", "sha256": hashlib.sha256(bad.encode()).hexdigest(),
                                            "bytes": len(bad)}


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_the_log_is_private(tmp_path, engine):  # noqa: F811
    served(tmp_path)
    assert stat.S_IMODE(os.stat(tmp_path / "log.jsonl").st_mode) == 0o600
    old = tmp_path / "old.jsonl"
    old.write_text('{"earlier": 1}\n', encoding="utf-8")
    os.chmod(old, 0o644)
    f = D.open_log(old)
    f.write('{"later": 2}\n')
    f.close()
    assert stat.S_IMODE(os.stat(old).st_mode) == 0o600 and old.read_text(encoding="utf-8").count("\n") == 2


def test_the_sample_marks_only_the_drawn_requests_automated_answers(tmp_path, engine):  # noqa: F811
    secret = tmp_path / "secret"
    secret.write_bytes(b"0123456789abcdef-a-fixed-secret")
    srv = served(tmp_path, "--review-sample", "0.5", "--review-secret", str(secret))
    bodies = [{**BODY, "id": f"t-{i}", "questions": {"covered": YES, "unsure": UNSURE}} for i in range(40)]
    outs = decide(srv, *bodies)
    log = lines(tmp_path)
    key = D.secret(str(secret))
    for b, out, line in zip(bodies, outs, log):
        drawn = D.drawn(key, b["id"], 0.5, srv.request_sha256(b))
        assert line["review_sample"] == {"p": 0.5, "in": drawn}
        assert out["answers"]["covered"].get("review") is (True if drawn else None)
        assert "review" not in out["answers"]["unsure"]  # (abstained: a person sees it anyway)
        assert line["answers"]["covered"]["review_p"] == 0.5 and line["answers"]["unsure"]["review_p"] == 1.0
    assert 0 < sum(x["review_sample"]["in"] for x in log) < 40


def test_an_id_seen_left_out_does_not_keep_other_requests_out(tmp_path, engine):  # noqa: F811
    """The draw is of the id and the request's content: a client that found an id its probe was left out with, and
    sends every later request under it, still has about the rate of them drawn."""
    srv = served(tmp_path, "--review-sample", "0.5")
    probe = next(o for o in ({**BODY, "id": f"probe-{i}"} for i in range(200))
                 if not decide(srv, o)[0]["answers"]["covered"].get("review"))
    later = decide(srv, *({**BODY, "id": probe["id"], "state": f"Another policy, number {j}."} for j in range(60)))
    marked = sum(bool(o["answers"]["covered"].get("review")) for o in later)
    assert 10 < marked < 50  # (0 when the id alone was drawn)


def test_a_retry_of_the_same_request_is_drawn_as_its_first_try(tmp_path, engine):  # noqa: F811
    srv = served(tmp_path, "--review-sample", "0.5")
    bodies = [{**BODY, "id": f"t-{i}", "state": f"The policy covers fire, clause {i}."} for i in range(30)]
    first, again = decide(srv, *bodies), decide(srv, *bodies)
    assert [o["answers"]["covered"].get("review") for o in first] == \
        [o["answers"]["covered"].get("review") for o in again]
    log = lines(tmp_path)
    assert [x["review_sample"]["in"] for x in log[:30]] == [x["review_sample"]["in"] for x in log[30:]]
    assert 0 < sum(x["review_sample"]["in"] for x in log[:30]) < 30


def test_the_draw_is_uniform_keyed_and_repeatable():
    a, b = bytes(range(32)), bytes(range(1, 33))  # (fixed keys: a random key failed the 4-sigma band about once in 30,000 runs)
    assert len(D.secret()) == 32 and D.secret() != D.secret()  # (a start without --review-secret draws its own key)
    ids = [f"req_{i}" for i in range(4000)]
    share = sum(D.drawn(a, i, 0.1) for i in ids) / len(ids)
    assert abs(share - 0.1) < 4 * (0.1 * 0.9 / len(ids)) ** 0.5
    assert [D.drawn(a, i, 0.1) for i in ids[:200]] == [D.drawn(a, i, 0.1) for i in ids[:200]]  # the same id, in or out
    assert [D.drawn(a, i, 0.1) for i in ids] != [D.drawn(b, i, 0.1) for i in ids]  # another secret, another sample
    assert all(D.drawn(a, i, 1.0) for i in ids[:50])
    content = hashlib.sha256(b"one request").hexdigest()
    with_content = [D.drawn(a, "the-same-id", 0.1, f"{j:064x}") for j in range(4000)]  # (one id, other contents)
    assert abs(sum(with_content) / 4000 - 0.1) < 4 * (0.1 * 0.9 / 4000) ** 0.5
    assert D.drawn(a, "x", 0.5, content) == D.drawn(a, "x", 0.5, content)


RANK = {"type": "rank", "instructions": "Is {candidate} relevant?", "candidates": ["apple", "banana", "cherry"],
        "top": 0, "chunk": 2}


@pytest.mark.parametrize("rate", ["1", "0.5"])
def test_a_rank_question_takes_its_requests_draw_and_names_itself_on_their_lines(tmp_path, engine, monkeypatch,  # noqa: F811
                                                                                   rate):
    """A drawn request's rank answer is marked like its other automated answers, and the requests the rank question
    sends (two screening chunks here) take the client request's draw and name the client's question and their step."""
    from tests.test_trace import Backend  # (the stub engine that reads options without weights: the yes / no screen)
    monkeypatch.setattr(S, "EagerBackend", Backend)
    srv = served(tmp_path, "--review-sample", rate, "--log-requests")
    outs = decide(srv, *({"id": f"rank-{i}", "state": f"Find the relevant item {i}.",
                          "questions": {"r": RANK, "covered": YES}} for i in range(12)))
    log = lines(tmp_path)
    by_id = {}
    for line in log:
        by_id.setdefault(line["id"], []).append(line)
    for i, out in enumerate(outs):
        drawn = out["answers"]["covered"].get("review") is True
        assert out["answers"]["r"].get("review") is (True if drawn else None)
        mine = by_id[f"rank-{i}"]
        assert len(mine) == 3 and all(x["review_sample"]["in"] is drawn for x in mine)  # (one draw per client request)
        parts = sorted((x["rank"]["step"], x["rank"]["chunk"]) for x in mine if "rank" in x)
        assert parts == [("screen", 0), ("screen", 1)]
        assert all(x["rank"]["question"] == "r" and x["rank"]["chunks"] == 2 for x in mine if "rank" in x)
        assert [list(x["answers"]) for x in mine if "rank" not in x] == [["covered"]]
    if rate == "1":
        assert all(o["answers"]["r"]["review"] is True for o in outs)
    else:
        assert 0 < sum(o["answers"]["r"].get("review") is True for o in outs) < 12


KIND = {"type": "classify", "labels": ["apple ~0.6", "banana ~0.4"]}  # (confidence about 0.6)


def act(wrong, defer):
    return {"type": "act", "instructions": "Act?", "criteria": {"true": "Yes ~0.6", "false": "No ~0.4"},
            "costs": {"wrong": wrong, "defer": defer}}


@pytest.mark.parametrize("thresholds,p", [({"0.01": 0.99, "0.05": 0.99}, 1.0),  # automated at neither target
                                          ({"0.01": 0.99, "0.05": 0.5}, 0.1),   # at 5%: automated there
                                          ({"0.01": 0.5, "0.05": 0.5}, 0.1),
                                          ({"0.01": 0.99}, 1.0),                # false at 1%, null at 5%: deferred
                                          (None, 0.1)])                         # no certificate: null, the client's
def test_a_task_decision_takes_the_review_probability_of_its_task_answer(tmp_path, engine, thresholds, p):  # noqa: F811
    srv = served(tmp_path, "--review-sample", "0.1")
    if thresholds is not None:
        srv.cal["task_thresholds"] = {"classify": thresholds}
    out, = decide(srv, {"state": "s", "questions": {"kind": KIND}})
    assert set(out["answers"]["kind"]["automated"]) == {"0.01", "0.05"}
    assert lines(tmp_path)[0]["answers"]["kind::labels"]["review_p"] == p


def test_an_act_that_picks_its_defer_action_is_deferred_without_max_error(tmp_path, engine):  # noqa: F811
    body = {"state": "s", "questions": {"defers": act(9, 1), "acts": act(1, 9), "covered": YES}}
    out, = decide(served(tmp_path, "--review-sample", "0.1"), body)
    assert out["answers"]["defers"]["action"] == "defer" and "deferred" not in out["answers"]["defers"]  # (as before)
    assert out["answers"]["acts"]["action"] == "true"
    answers = lines(tmp_path)[0]["answers"]
    assert answers["defers"]["review_p"] == 1.0 and answers["acts"]["review_p"] == 0.1 == answers["covered"]["review_p"]
    out, = decide(served(tmp_path, "--review-sample", "1"), body)  # (every request drawn)
    assert "review" not in out["answers"]["defers"]  # (a person sees it anyway)
    assert out["answers"]["acts"]["review"] is True and out["answers"]["covered"]["review"] is True


def test_a_deferred_task_answer_is_not_marked_for_review(tmp_path, engine):  # noqa: F811
    srv = served(tmp_path, "--review-sample", "1")
    srv.cal["task_thresholds"] = {"classify": {"0.01": 0.99, "0.05": 0.99}}
    out, = decide(srv, {"state": "s", "questions": {"kind": KIND, "covered": YES}})
    assert "review" not in out["answers"]["kind"] and out["answers"]["covered"]["review"] is True
    srv.cal["task_thresholds"] = {"classify": {"0.01": 0.5, "0.05": 0.5}}
    out, = decide(srv, {"state": "s", "questions": {"kind": KIND}})
    assert out["answers"]["kind"]["review"] is True


def test_a_task_answer_without_a_certificate_is_marked_and_logged_at_the_rate(tmp_path, engine):  # noqa: F811
    """No task thresholds (most models): automated is null at every target, which sends the answer to no one, so a
    drawn request's task answer is marked for review and its decisions are logged at the sample's rate."""
    srv = served(tmp_path, "--review-sample", "1")
    out, = decide(srv, {"state": "s", "questions": {"kind": KIND}})
    assert out["answers"]["kind"]["automated"] == {"0.01": None, "0.05": None}
    assert out["answers"]["kind"]["review"] is True
    assert lines(tmp_path)[0]["answers"]["kind::labels"]["review_p"] == 1.0  # (the rate: 1 here, every request drawn)
    (tmp_path / "x").mkdir()
    srv = served(tmp_path / "x", "--review-sample", "0.25")
    decide(srv, {"state": "s", "questions": {"kind": KIND}})
    assert lines(tmp_path / "x")[0]["answers"]["kind::labels"]["review_p"] == 0.25


def test_defer_rules():
    assert D.not_automated({"0.01": False, "0.05": None}) and not D.not_automated({"0.01": False, "0.05": True})
    assert D.not_automated({"0.01": False, "0.05": False})
    assert not D.not_automated({"0.01": None, "0.05": None}) and not D.not_automated(None)  # (no certificate)
    assert D.not_automated(False) and not D.not_automated(True) and not D.not_automated({})
    assert D.defer_action({"type": "act", "costs": {"wrong": 1, "defer": 2}}) == "defer"
    assert D.defer_action({"type": "act", "costs": {"a": {}, "human": {}}}) == "human"
    assert D.defer_action({"type": "act", "costs": {"a": {}, "b": {}}, "defer_action": "b"}) == "b"
    assert D.defer_action({"type": "choice"}) is None
    verify = {"type": "verify", "claims": {"x": {"automated": {"0.05": True}}, "y": {"automated": {"0.05": False}}}}
    assert D.deferred(verify) and not D.deferred({"type": "verify", "claims": {"x": {"automated": {"0.05": True}}}})
    assert not D.deferred({"type": "verify", "claims": {"x": {"automated": {"0.05": None}}}})
    assert not D.deferred({"type": "classify", "automated": {"0.01": None, "0.05": None}})
    assert D.deferred({"type": "classify", "automated": {"0.01": False, "0.05": None}})
    assert D.deferred({"type": "extract", "fields": {"total": {"automated": {"0.05": False}}}})
    assert not D.deferred({"type": "compress", "kept": []})


def test_without_the_sample_no_answer_changes(tmp_path, engine):  # noqa: F811
    plain = decide(served(tmp_path, log=False), BODY)[0]
    logged = decide(served(tmp_path), BODY)[0]
    strip = [{k: v for k, v in x.items() if k != "usage"} for x in (plain, logged)]
    assert strip[0] == strip[1] and "review" not in logged["answers"]["covered"]


@pytest.mark.parametrize("missing", [True, False])
def test_an_uncalibrated_server_logs_no_calibration(tmp_path, engine, missing):  # noqa: F811
    """A model without a calibration file (missing) or served with --no-calibration starts with --log-decisions as it
    did in 2.8, and its lines give no calibration: the hash is of the file a server applies, null when it applies
    none (it raised FileNotFoundError at start for a missing file, and named the unused file with
    --no-calibration)."""
    if missing:
        (engine / "CALIBRATION.json").unlink()
    srv = served(tmp_path, *([] if missing else ["--no-calibration"]))
    assert srv.cal == {}
    decide(srv, BODY)
    assert lines(tmp_path)[0]["serving"]["calibration_sha256"] is None


def asgi(srv):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=request_ids(http_app(srv, "eager"))),
                             base_url="http://basal")


def test_over_http_the_line_has_the_request_id_and_a_cache_hit_its_own(tmp_path, engine):  # noqa: F811
    srv = served(tmp_path, "--response-cache-mb", "1")

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with asgi(srv) as c:
                one = await c.post("/v1/systemone", json=BODY, headers={"X-Request-Id": "client-1"})
                two = await c.post("/v1/systemone", json=BODY, headers={"X-Request-Id": "client-2"})
                three = await c.post("/v1/systemone", json={**BODY, "state": "Another."})
                return one, two, three
        finally:
            w.cancel()
    one, two, three = asyncio.run(go())
    assert two.headers["x-basal-cache"] == "hit" and two.content == one.content  # (the response, byte for byte)
    first, hit, third = lines(tmp_path)
    assert first["request_id"] == "client-1" and "cache" not in first
    assert hit["request_id"] == "client-2" and hit["cache"] == "hit" and hit["request_sha256"] == first["request_sha256"]
    assert third["request_id"] == three.headers["x-request-id"] and third["request_id"].startswith("req_")


@pytest.mark.parametrize("flags,why", [
    (["--log-requests"], "--log-requests needs --log-decisions"),
    (["--review-secret", "x"], "--review-secret needs --review-sample"),
    (["--review-sample", "0.1", "--response-cache-mb", "1"], "--review-sample marks a request's answers by its id"),
    (["--review-sample", "0.1", "--review-secret", "SHORT"], "at least 16 bytes"),
])
def test_the_options_are_checked_before_a_model_loads(tmp_path, monkeypatch, flags, why):
    short = tmp_path / "short"
    short.write_bytes(b"too short")
    flags = [str(short) if f == "SHORT" else f for f in flags]
    monkeypatch.setattr(S, "resolve", lambda *_, **__: pytest.fail("must refuse before loading a model"))
    with pytest.raises(SystemExit, match=why):
        S.serve_options(parser().parse_args(["--mode", "eager", *flags]))


@pytest.mark.parametrize("rate", ["0", "-0.1", "1.5", "nan", "half"])
def test_a_sample_rate_outside_0_1_is_refused(rate, capsys):
    with pytest.raises(SystemExit):
        parser().parse_args(["--review-sample", rate])
    assert "a rate above 0 and at most 1" in capsys.readouterr().err


def test_the_help_says_what_log_requests_stores(capsys):
    with pytest.raises(SystemExit):
        parser().parse_args(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "PRIVACY: the log then holds every state in plain text" in out


DUAL = {"prompt": 2, "two_way": True,
        "dual": {"modes": {"prefix_header": {"prefix_bidir": True, "layout": "header", "header_k": 4}}}}


def dual_serving(tmp_path, model, header=None, *flags):
    """The log's serving of a dual model (basal.json DUAL) with this CALIBRATION.header.json (None: none)."""
    from tests.test_calibrate import SHIPPED
    (model / "basal.json").write_text(json.dumps(DUAL), encoding="utf-8")
    f = model / "CALIBRATION.header.json"
    if header is None:
        f.unlink(missing_ok=True)
    else:
        f.write_text(json.dumps(dict(SHIPPED, layout="header", **header)), encoding="utf-8")
    srv = served(tmp_path, *flags)
    assert srv.dual
    return srv.log_serving, (hashlib.sha256(f.read_bytes()).hexdigest() if header is not None else None)


def test_a_dual_models_prefix_calibration_is_in_the_serving_configuration(tmp_path, engine):  # noqa: F811
    """A dual model's requests of several questions take their prefix reading's file (CALIBRATION.header.json): two
    servers that differ only in that file, or in --dual-reading, log different serving configurations, which
    basal-feedback keeps apart; a model that is not dual logs no dual fields."""
    from basal.feedback import serving_key
    plain = served(tmp_path).log_serving
    assert set(plain) == {"v", "model", "revision", "model_content", "adapter", "mode", "layout", "orders",
                          "calibration_sha256", "signature_sha256"}
    (a, ha), (b, hb) = (dual_serving(tmp_path, engine, {"thresholds": {"0.05": {"confidence": c}}}) for c in (0.4, 0.9))
    none, _ = dual_serving(tmp_path, engine)
    pinned, _ = dual_serving(tmp_path, engine, None, "--dual-reading", "two-way")
    assert a["calibration_sha256"] == b["calibration_sha256"] == none["calibration_sha256"]  # (the main file: the same)
    assert (a["prefix_calibration_sha256"], b["prefix_calibration_sha256"]) == (ha, hb) and ha != hb
    assert none["prefix_calibration_sha256"] is None and none["dual_reading"] == "auto"
    assert pinned["dual_reading"] == "two-way"
    assert len({serving_key({"serving": s}) for s in (a, b, none, pinned)}) == 4
