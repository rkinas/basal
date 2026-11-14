"""examples/decision_rules/typed_decisions.py offline: dataset rows (a tiny synthetic fixture of the pinned schema, no
network) become labelled requests basal-fit-decisions reads, with the declared tie rule and every schema deviation
refused."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from basal import fit_decisions as fd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("typed_decisions", ROOT / "examples/decision_rules/typed_decisions.py")
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)

LEVELS = ["None.", "Some.", "A lot."]


def case(rid, workflow="billing", split="train", p_true=0.7, score=(0.2, 0.5, 0.3), plain_noul=None):
    """One row as the dataset holds it: state, questions and gold as JSON text; a choice question, a noul question
    with criteria, a score question, and optionally a noul question without criteria."""
    questions = {
        "route": {"type": "choice", "instructions": "Where does it go?", "criteria": {"a": "Team A.", "b": "Team B."}},
        "late": {"type": "noul", "instructions": "The bill is late.",
                 "criteria": {"false": "It is on time.", "true": "It is past its due date."}},
        "effort": {"type": "score", "instructions": "How much work is it?", "criteria": LEVELS},
    }
    gold = {
        "route": {"type": "choice", "label": "a", "probabilities": {"a": 0.6, "b": 0.4}, "confidence": 0.2},
        "late": {"type": "noul", "label": "true", "noul": p_true,
                 "probabilities": {"false": round(1 - p_true, 6), "true": p_true}},
        "effort": {"type": "score", "label": "1", "score": 1.0,
                   "probabilities": {str(i): p for i, p in enumerate(score)}},
    }
    if plain_noul is not None:
        questions["paid"] = {"type": "noul", "instructions": "The bill was paid."}
        gold["paid"] = {"type": "noul", "label": "true", "probabilities": {"false": 1 - plain_noul, "true": plain_noul}}
    return {"id": rid, "workflow": workflow, "split": split, "state": json.dumps({"amount": 120, "note": "late fee"}),
            "questions": json.dumps(questions), "gold": json.dumps(gold), "factors": "{}", "label_agreement": "{}",
            "n_questions": len(questions)}


def scorer_label(gold):
    """The dataset scorer's argmax: the first maximum in the gold distribution's own key order."""
    opts = list(gold["probabilities"])
    g = [float(gold["probabilities"][o]) for o in opts]
    return opts[g.index(max(g))]


def test_the_revision_and_the_dataset_are_pinned():
    assert td.REPO == "LocalLLaMA/typed-decisions" and td.REVISION == "cc1a2e795f5160d417d4d7131a71d1ab60ea33ca"
    assert td.CONFIG == "all" and td.TYPES == ("noul", "score")


def test_a_row_becomes_one_labelled_request_with_its_noul_and_score_questions():
    line = td.convert_row(case("tr_1", plain_noul=0.2))
    assert (line["id"], line["group"], line["family"]) == ("tr_1", "tr_1", "billing")  # a case is its own group
    assert line["state"] == {"amount": 120, "note": "late fee"}  # the object the dataset's request body holds
    assert set(line["questions"]) == {"late", "effort", "paid"}  # the choice question is left out
    late, effort, paid = (line["questions"][k] for k in ("late", "effort", "paid"))
    assert late == {"type": "noul", "instructions": "The bill is late.",
                    "criteria": {"false": "It is on time.", "true": "It is past its due date."},
                    "answer_space": "billing/late", "gold": "yes"}
    assert effort["criteria"] == LEVELS and effort["answer_space"] == "billing/effort" and effort["gold"] == 1
    assert paid == {"type": "noul", "instructions": "The bill was paid.", "answer_space": "billing/paid", "gold": "no"}


def test_ties_go_to_the_first_option_in_the_golds_order_as_the_datasets_scorer_counts():
    rows = [case("t1", p_true=0.5, score=(0.4, 0.4, 0.2)), case("t2", p_true=0.5000001, score=(0.1, 0.45, 0.45)),
            case("t3", p_true=0.4999999, score=(1 / 3, 1 / 3, 1 / 3)), case("t4", p_true=0.0, score=(0.0, 0.0, 1.0))]
    want = {"t1": ("no", 0), "t2": ("yes", 1), "t3": ("no", 0), "t4": ("no", 2)}
    for row in rows:
        line = td.convert_row(row)
        gold = json.loads(row["gold"])
        assert (line["questions"]["late"]["gold"], line["questions"]["effort"]["gold"]) == want[row["id"]]
        assert {"false": "no", "true": "yes"}[scorer_label(gold["late"])] == line["questions"]["late"]["gold"]
        assert int(scorer_label(gold["effort"])) == line["questions"]["effort"]["gold"]


def test_the_output_is_what_basal_fit_decisions_reads(tmp_path, monkeypatch, capsys):
    rows = [case(f"tr_{i}", workflow=("billing", "support")[i % 2], p_true=i / 10, score=(0.1, 0.2 + i / 100, 0.3))
            for i in range(6)]
    monkeypatch.setattr(td, "load_rows", lambda split, revision=td.REVISION: rows)
    out = tmp_path / "nested" / "train.jsonl"
    td.main(["--split", "train", "--out", str(out)])
    assert "6 cases, 4 answer spaces" in capsys.readouterr().err
    bodies, decisions = fd.read_labelled(str(out), "train")
    assert len(bodies) == 6 and len(decisions) == 12
    assert {d["answer_space"] for d in decisions} == {"billing/late", "billing/effort", "support/late", "support/effort"}
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    for d in decisions:  # the gold index basal reads is the converter's gold
        q = lines[d["line"] - 1]["questions"][d["question"]]
        assert d["gold"] == ({"yes": 0, "no": 1}[q["gold"]] if q["type"] == "noul" else q["gold"])
        assert d["group"] == lines[d["line"] - 1]["id"] and d["explicit_group"]
    assert all(not {"answer_space", "gold"} & set(q) for b in bodies for q in b["questions"].values())


@pytest.mark.parametrize("change, why", [
    (lambda r: dict(r, id=""), "without an id"),
    (lambda r: dict(r, workflow=None), "no workflow"),
    (lambda r: dict(r, questions="{bad"), "questions: not JSON"),
    (lambda r: dict(r, gold=json.dumps({"late": {}})), "the same questions"),
    (lambda r: dict(r, questions=r["questions"].replace('"type": "score"', '"type": "rank"')), "type 'rank'"),
    (lambda r: dict(r, gold=r["gold"].replace('"type": "score"', '"type": "choice"')), "not a score distribution"),
    (lambda r: dict(r, gold=r["gold"].replace('"2": 0.3', '"3": 0.3')), "expected ['0', '1', '2']"),
    (lambda r: dict(r, gold=r["gold"].replace('"true": 0.7', '"yes": 0.7')), "expected ['false', 'true']"),
    (lambda r: dict(r, gold=r["gold"].replace('"true": 0.7', '"true": -0.7')), "the gold gives"),
    (lambda r: dict(r, questions=r["questions"].replace('"criteria": ["None.", "Some.", "A lot."]', '"criteria": {}')),
     "list of levels"),
    (lambda r: dict(r, split="test"), "split 'test', expected 'train'"),
])
def test_rows_off_the_pinned_schema_are_refused(change, why):
    with pytest.raises(td.ConvertError, match=re.escape(why)):
        td.convert([change(case("tr_1"))], "train")


def test_a_case_given_twice_or_no_case_is_refused(monkeypatch):
    with pytest.raises(td.ConvertError, match="given twice"):
        td.convert([case("tr_1"), case("tr_1")], "train")
    with pytest.raises(td.ConvertError, match="no rows"):
        td.convert([], "train")
    only_choice = case("tr_2")
    q = json.loads(only_choice["questions"])
    g = json.loads(only_choice["gold"])
    only_choice.update(questions=json.dumps({"route": q["route"]}), gold=json.dumps({"route": g["route"]}))
    with pytest.raises(td.ConvertError, match="no noul or score question"):
        td.convert([only_choice], "train")
    monkeypatch.setattr(td, "load_rows", lambda split, revision=td.REVISION: [case("te_1", split="train")])
    with pytest.raises(SystemExit, match="split 'train', expected 'test'"):
        td.main(["--split", "test", "--out", "x.jsonl"])


def test_without_the_datasets_package_it_says_how_to_get_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)  # (import datasets then raises ImportError)
    with pytest.raises(SystemExit, match="needs the datasets package"):
        td.load_rows("train")
