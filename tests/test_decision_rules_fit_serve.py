"""Decision rules from end to end on CPU: basal-fit-decisions collects from basal-serve's app over HTTP (the cases' hash
engine and calibration), writes its rules file, and the same server loads it (the inference signature it read from GET
/v1/models is the server's own) and applies its rules to the questions that select them; a server with another
calibration refuses the file."""
import json
import socket
import threading
import time

import pytest
from decision_rules_cases import NOUL, SCORE, post_all, server

from basal import decision_rules as dr
from basal import fit_decisions
from basal.server import check_rules_signature, http_app, load_decision_rules, models_entry

pytest.importorskip("uvicorn")


class Uvicorn:
    """The app on a free local port, in a thread of its own (as basal-serve serves it)."""

    def __init__(self, app):
        import uvicorn
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(500):
            if self.server.started:
                return self
            time.sleep(0.01)
        raise RuntimeError("the server did not start")

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(10)


def labelled(n=80):
    """n labelled requests over different Polish states, a noul and a score question each (one answer space each)."""
    return [{"id": f"r{i}", "group": f"g{i}", "state": f"Zgłoszenie {i}: paczka nr {1000 + 7 * i} dotarła uszkodzona.",
             "questions": {"refund": dict(NOUL, answer_space="refund", gold="yes" if i % 3 else "no"),
                           "urgency": dict(SCORE, answer_space="urgency", gold=i % 3)}} for i in range(n)]


def test_fitted_on_a_server_the_rules_load_on_it_and_apply(tmp_path):
    srv = server(2)
    srv.deterministic = True
    data, rules_path, report = tmp_path / "labelled.jsonl", tmp_path / "RULES.json", tmp_path / "REPORT.json"
    data.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labelled()), encoding="utf-8")
    with Uvicorn(http_app(srv, "fast")) as up:
        fit_decisions.main(["fit", str(data), "--url", up.url, "--out", str(rules_path), "--report", str(report),
                            "--draws", "200"])
    rules = load_decision_rules(rules_path)
    assert set(rules.rules) == {"refund", "urgency"}
    assert rules.signature == dr.inference_signature(models_entry(srv, "fast"))
    check_rules_signature(rules, rules_path, models_entry(srv, "fast"))  # (what --decision-rules checks at start-up)

    srv.decision_rules = rules
    body = {"state": "Zgłoszenie 999: paczka nr 4242 dotarła uszkodzona.",
            "questions": {"refund": dict(NOUL, decision_rule="refund"), "urgency": dict(SCORE, decision_rule="urgency"),
                          "plain": NOUL}}
    a = json.loads(post_all(srv, [body])[0])["answers"]
    for q in ("refund", "urgency"):
        d = a[q]["decision"]
        assert (d["rule_id"], d["rules_id"], d["rules_sha256"]) == (q, rules.id, rules.sha256)
        assert d["method"] == rules.rules[q].method and d["probability"] == a[q]["probabilities"][d["key"]]
    assert "decision" not in a["plain"]

    other = server(2)
    other.cal_sha256 = "f" * 64  # (another calibration file)
    with pytest.raises(SystemExit, match="calibration_sha256"):
        check_rules_signature(rules, rules_path, models_entry(other, "fast"))
