"""Typed Decisions -> labelled requests for basal-fit-decisions (docs/DECISION_RULES.md, "Worked example").

The data: the Typed Decisions benchmark (LocalLLaMA/typed-decisions on the Hugging Face Hub, Apache-2.0), read at a
pinned revision. Each case is one state (a JSON object) of one of four workflows with five typed questions about it,
and a gold distribution per question: the mean of three samples of a teacher model, so a gold label measures
agreement with that teacher, not correctness.

  python examples/decision_rules/typed_decisions.py --split train --out typed-decisions/train.jsonl
  python examples/decision_rules/typed_decisions.py --split test --out typed-decisions/test.jsonl

It needs the datasets package (pip install datasets; basal itself does not), or run it with uv, which brings it for
the one run: uv run --no-project --with datasets python examples/decision_rules/typed_decisions.py ...

Each output line is one case as a /v1/systemone request (the state and the questions as the dataset gives them) with
its noul and score questions, the two types decision rules apply to (the choice questions are left out), each with:
  answer_space  "<workflow>/<question>": one question of one workflow, asked over every case of that workflow;
  gold          the most probable option of the gold distribution: noul "yes" / "no", score the level index. A tie
                (about 1% of the questions) goes to the first option in the gold's own order, as the dataset's scorer
                counts accuracy: "no" for noul, the lower level for score.
The line carries the case's id, its group (each case is a group of its own) and its family (the workflow).
"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO = "LocalLLaMA/typed-decisions"
REVISION = "cc1a2e795f5160d417d4d7131a71d1ab60ea33ca"  # the dataset's commit the worked example was run on
CONFIG = "all"  # the four workflows together
SPLITS = ("train", "test")
TYPES = ("noul", "score")  # the question types decision rules apply to; choice questions are left out
SKIPPED = ("choice",)


class ConvertError(ValueError):
    """A row that is not as the pinned revision's schema has it: the conversion stops, nothing is dropped."""


def _json(v, what):
    """A field the dataset holds as JSON text (state, questions, gold) -> its value (a value already parsed as is)."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError as e:
            raise ConvertError(f"{what}: not JSON ({e.msg})") from None
    return v


def gold_answer(q, g, where):
    """A question and its gold distribution -> the gold answer: noul "yes" / "no" (a tie: "no"), score the index of the
    most probable level (a tie: the lower one), the first maximum in the gold's own order as the dataset's scorer
    reads it (noul: false, true; score: 0, 1, ...)."""
    probs = g.get("probabilities")
    if g.get("type") != q["type"] or not isinstance(probs, dict):
        raise ConvertError(f"{where}: the gold is not a {q['type']} distribution")
    if q["type"] == "noul":
        keys = ["false", "true"]
    else:
        keys = [str(i) for i in range(len(q.get("criteria") or []))]
    if sorted(probs) != sorted(keys) or not all(
            isinstance(probs[k], (int, float)) and not isinstance(probs[k], bool) and math.isfinite(probs[k])
            and probs[k] >= 0 for k in keys):
        raise ConvertError(f"{where}: the gold gives probabilities for {sorted(probs)}, expected {keys}")
    vals = [probs[k] for k in keys]
    top = vals.index(max(vals))  # the first maximum
    return ("no", "yes")[top] if q["type"] == "noul" else top


def convert_row(row):
    """One dataset row -> one labelled request (a dict)."""
    rid = row.get("id")
    if not isinstance(rid, str) or not rid:
        raise ConvertError(f"a row without an id: {sorted(row)}")
    workflow = row.get("workflow")
    if not isinstance(workflow, str) or not workflow:
        raise ConvertError(f"case {rid}: no workflow")
    state = _json(row.get("state"), f"case {rid}: state")
    questions = _json(row.get("questions"), f"case {rid}: questions")
    gold = _json(row.get("gold"), f"case {rid}: gold")
    if state is None or not isinstance(questions, dict) or not isinstance(gold, dict) or set(questions) != set(gold):
        raise ConvertError(f"case {rid}: a state, and the same questions in questions and gold")
    out = {}
    for name, q in questions.items():
        where = f"case {rid}, question {name!r}"
        if not isinstance(q, dict) or q.get("type") not in TYPES + SKIPPED:
            raise ConvertError(f"{where}: type {q.get('type') if isinstance(q, dict) else q!r} (expected one of "
                               f"{', '.join(TYPES + SKIPPED)})")
        if q["type"] in SKIPPED:
            continue
        if q["type"] == "score" and (not isinstance(q.get("criteria"), list) or len(q["criteria"]) < 2):
            raise ConvertError(f"{where}: a score question's criteria are its list of levels")
        out[name] = dict(q, answer_space=f"{workflow}/{name}", gold=gold_answer(q, gold[name], where))
    if not out:
        raise ConvertError(f"case {rid}: no noul or score question")
    return {"id": rid, "group": rid, "family": workflow, "state": state, "questions": out}


def convert(rows, split=None):
    """Dataset rows -> labelled requests, in order; ConvertError on a row of another split or an id given twice."""
    lines, seen = [], set()
    for row in rows:
        if split is not None and row.get("split", split) != split:
            raise ConvertError(f"case {row.get('id')}: split {row.get('split')!r}, expected {split!r}")
        line = convert_row(row)
        if line["id"] in seen:
            raise ConvertError(f"case {line['id']} is given twice")
        seen.add(line["id"])
        lines.append(line)
    if not lines:
        raise ConvertError("no rows")
    return lines


def load_rows(split, revision=REVISION):
    """The split's rows of the pinned revision, from the Hugging Face Hub (the datasets package)."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("typed_decisions.py needs the datasets package: pip install datasets (or uv run --no-project "
                         "--with datasets python examples/decision_rules/typed_decisions.py ...)") from None
    return load_dataset(REPO, CONFIG, split=split, revision=revision)


def summary(lines):
    """Counts of a conversion: cases, questions per type, answer spaces."""
    types = Counter(q["type"] for line in lines for q in line["questions"].values())
    spaces = {q["answer_space"] for line in lines for q in line["questions"].values()}
    return {"cases": len(lines), "questions": dict(sorted(types.items())), "answer_spaces": len(spaces)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--out", required=True, help="the labelled JSONL to write")
    ap.add_argument("--revision", default=REVISION, help="the dataset's commit (default: the pinned one)")
    a = ap.parse_args(argv)
    try:
        lines = convert(load_rows(a.split, a.revision), a.split)
    except ConvertError as e:
        raise SystemExit(f"typed_decisions.py: {e}") from None
    text = "".join(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n" for line in lines)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    s = summary(lines)
    print(f"{out}: {s['cases']} cases, {s['answer_spaces']} answer spaces, questions {s['questions']} "
          f"({REPO}@{a.revision[:12]}, {a.split}; sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()})",
          file=sys.stderr)


if __name__ == "__main__":
    main()
