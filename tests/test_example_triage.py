"""examples/triage offline: run.py's questions with and without RULES, the labelled requests for basal-calibrate and
the answers read as gold labels; app.py's routing and its webhook over a mock basal. They live in the engine's suite on
purpose: they need no model and take about 0.1 s, and a change of basal.presets or basal.client that breaks the
example fails here, not in a reader's hands."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("triage_run", ROOT / "examples/triage/run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_rules_replace_the_options_of_every_preset_question():
    for lang in ("pl", "en"):
        plain = run.triage_questions("x", lang)
        ruled = run.triage_questions("x", lang, max_error=0.05, rules=True)
        assert set(ruled) == set(plain) | {"danger"} and set(plain) == set(run.RULES[lang])
        assert ruled["danger"] == run.SAFETY[lang] and "max_error" not in ruled["danger"]  # a filter, never certified
        for name, q in ((n, q) for n, q in ruled.items() if n != "danger"):
            assert q["criteria"] == run.RULES[lang][name] and q["max_error"] == 0.05
            assert q["type"] == plain[name]["type"]
        assert list(ruled["category"]["criteria"]) == list(plain["category"]["criteria"])  # same keys as the preset
        assert len(ruled["urgency"]["criteria"]) == len(plain["urgency"]["criteria"])


def test_calibration_input_carries_the_gold_labels(tmp_path):
    out = tmp_path / "labelled.jsonl"
    run.main(["--calibration-input", str(out), "--rules"])
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    tickets = [json.loads(line) for line in (ROOT / "examples/triage/tickets.jsonl").read_text().splitlines()]
    assert len(lines) == len(tickets) == 300
    forced = tmp_path / "pl.jsonl"
    run.main(["--calibration-input", str(forced), "--rules", "--lang", "pl"])
    assert all(json.loads(line)["questions"]["category"]["criteria"] == run.RULES["pl"]["category"]
               for line in forced.read_text(encoding="utf-8").splitlines())
    for line, t in zip(lines, tickets):
        assert line["id"] == t["id"] and line["state"] == t["state"]
        assert {n: q["gold"] for n, q in line["questions"].items()} == {k: v for k, v in t["gold"].items() if k != "danger"}
        assert line["questions"]["category"]["criteria"] == run.RULES[run.lang_of(t["state"])]["category"]
        assert t["gold"]["category"] in line["questions"]["category"]["criteria"]


def test_both_wordings_share_a_group_and_have_a_family_each(tmp_path):
    out = tmp_path / "both.jsonl"
    run.main(["--calibration-input", str(out), "--rules", "--lang", "both"])
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 600
    pl, en = lines[0], lines[1]
    assert (pl["id"], en["id"], pl["group"], en["group"]) == ("t01/pl", "t01/en", "t01", "t01")
    assert pl["state"] == en["state"]
    assert pl["questions"]["category"]["criteria"] == run.RULES["pl"]["category"]
    assert en["questions"]["category"]["criteria"] == run.RULES["en"]["category"]
    assert en["questions"]["urgency"]["family"] == "urgency/en" and pl["questions"]["urgency"]["gold"] == 1
    try:
        run.main(["--lang", "both"])
        raise AssertionError("--lang both without --calibration-input")
    except SystemExit as e:
        assert e.code == 2


def test_answers_read_as_gold_labels():
    assert run.predicted({"type": "choice", "choice": "billing"}) == "billing"
    assert run.predicted({"type": "score", "score": 1.1, "probabilities": {"0": 0.3, "1": 0.3, "2": 0.4}}) == 2
    assert run.predicted({"type": "noul", "noul": 0.5}) == "yes"
    assert run.predicted({"type": "noul", "noul": 0.49}) == "no"


spec_app = importlib.util.spec_from_file_location("triage_app", ROOT / "examples/triage/app.py")
app_mod = importlib.util.module_from_spec(spec_app)
spec_app.loader.exec_module(app_mod)


def answers(cat_abstain=False, urgency=(0.1, 0.2, 0.7), human=0.8, human_abstain=False):
    return {"category": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.95, "other": 0.05},
                         "confidence": 0.95, "abstain": cat_abstain},
            "urgency": {"type": "score", "score": 1.6, "legend": {"0": "niska", "1": "średnia", "2": "wysoka"},
                        "probabilities": {str(i): p for i, p in enumerate(urgency)}, "abstain": True},
            "needs_human": {"type": "noul", "noul": human, "probabilities": {"true": human, "false": 1 - human},
                            "confidence": max(human, 1 - human), "abstain": human_abstain}}


def test_route_sends_abstained_categories_to_people():
    r = app_mod.route(answers())
    assert r == {"queue": "billing", "priority": "high", "category": "billing", "urgency": "wysoka",
                 "needs_human": True, "automated": False}
    assert app_mod.route(answers(cat_abstain=True))["queue"] == "human"
    assert app_mod.route(answers(urgency=(0.6, 0.3, 0.1)))["priority"] == "normal"
    assert app_mod.route(answers(human_abstain=True))["needs_human"] is None


def test_the_safety_question_sends_a_ticket_to_the_alarm_queue_first():
    a = answers()
    a["danger"] = {"type": "noul", "noul": run.SAFETY_AT, "probabilities": {}}
    r = app_mod.route(a)
    assert r["queue"] == "alarm" and r["priority"] == "urgent" and r["needs_human"] is True
    a["danger"]["noul"] = run.SAFETY_AT - 0.01
    assert app_mod.route(a)["queue"] == "billing"


def test_webhook_asks_basal_with_the_rules_and_returns_the_queue():
    import asyncio

    import httpx

    from basal.client import AsyncBasal
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        ans = answers()
        for qn in body["questions"]:
            ans.setdefault(qn, {"type": "noul", "noul": 0.0, "probabilities": {"true": 0.0, "false": 1.0}})
        return httpx.Response(200, json={"model": "m", "usage": {}, "answers": ans})
    basal = AsyncBasal("http://basal", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    web = app_mod.make_app(basal, max_error=0.05, lang="pl")

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web), base_url="http://app") as c:
            return (await c.post("/ticket", json={"id": "7", "text": "Pobrano dwa razy 129 zł"}),
                    await c.post("/ticket", json={"id": "8", "text": " "}))
    ok, empty = asyncio.run(go())
    assert ok.status_code == 200 and ok.json()["queue"] == "billing" and ok.json()["id"] == "7"
    assert empty.status_code == 422 and len(sent) == 1
    q = sent[0]["questions"]
    assert q["category"]["criteria"] == run.RULES["pl"]["category"] and q["category"]["max_error"] == 0.05


def test_holdout_tickets_are_new_and_labelled():
    """holdout.jsonl: the tickets the rules and the calibration were not written or fitted on."""
    hold = [json.loads(line) for line in (ROOT / "examples/triage/holdout.jsonl").read_text().splitlines()]
    seen = {json.loads(line)["state"] for line in (ROOT / "examples/triage/tickets.jsonl").read_text().splitlines()}
    assert len(hold) == 97 and len({h["id"] for h in hold}) == 97
    assert not seen & {h["state"] for h in hold}
    for h in hold:
        assert h["gold"]["category"] in run.RULES["pl"]["category"] and h["gold"]["urgency"] in (0, 1, 2)
        assert h["gold"]["needs_human"] in ("yes", "no") and h["gold"]["danger"] in ("yes", "no")


def test_safety_tickets_are_a_blind_set_with_labelled_risks():
    """safety.jsonl: the blind test of the danger question (written after it, not used to write it)."""
    safety = [json.loads(line) for line in (ROOT / "examples/triage/safety.jsonl").read_text().splitlines()]
    seen = {json.loads(line)["state"] for name in ("tickets.jsonl", "holdout.jsonl")
            for line in (ROOT / "examples/triage" / name).read_text().splitlines()}
    assert len(safety) == 40 and sum(t["gold"]["danger"] == "yes" for t in safety) == 12
    assert not seen & {t["state"] for t in safety}
    assert all(t["gold"]["urgency"] == 2 for t in safety if t["gold"]["danger"] == "yes")


def test_webhook_answers_422_to_a_body_that_is_no_ticket_and_413_to_a_huge_one():
    """People copy this webhook into production: a body that is not JSON, not an object, or whose text is not a string
    answered 500 (and the body was read whole whatever its size). basal is never asked for any of them."""
    import asyncio

    import httpx

    from basal.client import AsyncBasal
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json={"model": "m", "usage": {}, "answers": answers()})
    basal = AsyncBasal("http://basal", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    web = app_mod.make_app(basal, max_error=0.05, lang="pl")

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web), base_url="http://app") as c:
            bodies = [b"not json", b"[1, 2]", b'{"text": 5}', b'"text"', b"[" * 100_000 + b"]" * 100_000,
                      b'{"text": "' + b"x" * (2 << 20) + b'"}']
            return [(await c.post("/ticket", content=b, headers={"content-type": "application/json"})).status_code
                    for b in bodies]
    assert asyncio.run(go()) == [422, 422, 422, 422, 422, 413] and not sent


def test_webhook_answers_502_when_basal_cannot_be_reached():
    """A refused connection or a timeout to basal raised out of the handler (HTTP 500 with a traceback in the log);
    it is answered 502 as a basal error is."""
    import asyncio

    import httpx

    from basal.client import AsyncBasal

    def handler(request):
        raise httpx.ConnectError("connection refused")
    basal = AsyncBasal("http://basal", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    web = app_mod.make_app(basal, max_error=0.05, lang="pl")

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web), base_url="http://app") as c:
            return await c.post("/ticket", json={"id": "7", "text": "Pobrano dwa razy 129 zł"})
    r = asyncio.run(go())
    assert r.status_code == 502 and "connection refused" in r.json()["error"]


def test_run_refuses_concurrency_zero_and_names_an_unreachable_server(tmp_path, monkeypatch, capsys):
    """--concurrency 0 waited for ever (a semaphore of 0); a server that cannot be reached ended in a traceback."""
    import httpx
    import pytest
    with pytest.raises(SystemExit):
        run.main(["--concurrency", "0"])
    assert "--concurrency must be at least 1" in capsys.readouterr().err

    class Unreachable:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def decide(self, *a, **k):
            raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(run, "AsyncBasal", Unreachable)
    with pytest.raises(SystemExit, match="basal at http://127.0.0.1:1: ConnectError: connection refused"):
        run.main(["--url", "http://127.0.0.1:1"])


def test_a_ticket_with_a_line_separator_in_its_text_is_read_and_an_empty_input_is_named(tmp_path, capsys):
    """JSON keeps U+2028 unescaped (this script writes it so): splitlines() cut such a ticket in two and json.loads
    failed. An input with no ticket ended in an IndexError in the report after the run; it is refused first."""
    import json

    import pytest
    ticket = json.loads((ROOT / "examples/triage/tickets.jsonl").read_text(encoding="utf-8").split("\n")[0])
    ticket["state"] = ticket["state"] + "\u2028second line\x85third"
    tickets = tmp_path / "t.jsonl"
    tickets.write_text(json.dumps(ticket, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "cal.jsonl"
    run.main(["--input", str(tickets), "--calibration-input", str(out)])
    assert "\u2028second line\x85third" in out.read_text(encoding="utf-8")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run.main(["--input", str(empty)])
    assert "no ticket in the file" in capsys.readouterr().err
