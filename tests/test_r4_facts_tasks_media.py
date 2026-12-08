"""Regression tests for sets, tasks, evidence, media, navigation and PDF defects."""
import asyncio
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from basal import evidence, media, navcut, navigate, navtree, pdf, sets, tasks
from tests.test_server import FakeServer


# --------------------------------------------------------------------------------------------------- R4-REQ-04: tasks

@pytest.mark.parametrize("spec", [
    [{"name": "a", "rubric": "first"}, {"name": "a", "rubric": "second"}],
    ["a", "b", "a"],
])
def test_r4_req_04_duplicate_labels_in_list_refused(spec):
    with pytest.raises(ValueError, match="duplicate label"):
        tasks._labels(spec, "q")


@pytest.mark.parametrize("text, lang, want", [
    ("1 234.500", "pl", 1234.5),
    ("1 234,500", "en", 1234.5),
    ("1'234.500", "pl", 1234.5),
    ("1\u2019234,500", "en", 1234.5),
    ("1\u00a0234.500", "pl", 1234.5),
])
def test_r4_req_04_parse_number_space_and_apostrophe_thousands(text, lang, want):
    assert tasks.parse_number(text, lang=lang) == want


def test_r4_req_04_classify_multi_label_wires_constraints_and_none():
    body, _ = tasks.expand({"state": "Ticket.", "questions": {
        "c": {"type": "classify", "labels": ["a", "b", "g"], "multi_label": True,
              "exclusive": ["g"], "fallback": "b", "fallback_threshold": 0.3}}})
    spec = body["questions"]["c::labels"]
    assert spec["exclusive"] == ["g"] and spec["fallback"] == "b" and spec["fallback_threshold"] == 0.3

    body2, _ = tasks.expand({"state": "Ticket.", "questions": {
        "c": {"type": "classify", "labels": ["a", "b"], "multi_label": True, "none": True}}})
    spec2 = body2["questions"]["c::labels"]
    assert "none" in spec2["criteria"] and spec2["fallback"] == "none"

    with pytest.raises(ValueError):
        tasks.expand({"state": "Ticket.", "questions": {
            "c": {"type": "classify", "labels": ["a", "b"], "multi_label": True, "exclusive": ["missing"]}}})
    with pytest.raises(ValueError):
        tasks.expand({"state": "Ticket.", "questions": {
            "c": {"type": "classify", "labels": ["a", "b"], "multi_label": True, "fallback_threshold": 0.3}}})
    with pytest.raises(ValueError):
        tasks.expand({"state": "Ticket.", "questions": {
            "c": {"type": "classify", "labels": ["a", "b"], "multi_label": True, "none": True, "fallback": "a"}}})

    # End-to-end through FakeServer: exclusive singleton beats lower normal labels
    def probs(prompt, ids):
        s = "".join(map(chr, prompt))
        p = 0.8 if "„g”" in s or '"g"' in s else 0.3
        return [p, 1 - p] if "A. Yes" in s else [1 - p, p]
    out = asyncio.run(FakeServer(probs)._run({"state": "General question.", "questions": {
        "c": {"type": "classify", "labels": ["a", "b", "g"], "multi_label": True, "exclusive": ["g"]}}}))
    ans = out["answers"]["c"]
    assert ans["labels"] == ["g"] and ans["constraints_applied"]["chosen"] == "exclusive"


# ---------------------------------------------------------------------------------------------------- R4-REQ-05: sets

@pytest.mark.parametrize("bad", ["high", [], {}])
def test_r4_req_05_validate_refuses_non_numeric_threshold(bad):
    with pytest.raises(ValueError, match="threshold must be a number"):
        sets.validate("q", "threshold", ["a", "b"], threshold=bad)


def test_r4_req_05_select_min_1_considers_sub_threshold_exclusive_singleton():
    probs = {"a": 0.2, "b": 0.1, "excl": 0.4}
    sel, score, applied = sets.select(probs, objective="threshold", threshold=0.5, min=1, exclusive=["excl"])
    assert sel == ["excl"] and score is None and applied["chosen"] == "exclusive"
    # Higher normal label still wins over lower exclusive label
    sel2, _, applied2 = sets.select({"a": 0.45, "excl": 0.4}, objective="threshold", threshold=0.5, min=1,
                                    exclusive=["excl"])
    assert sel2 == ["a"] and applied2["chosen"] == "labels"


# --------------------------------------------------------------------------------------- R4-REQ-06: media & evidence

@pytest.mark.parametrize("mode, transparent, opaque", [
    ("RGBa", (0, 0, 0, 0), (0, 0, 0, 255)),
    ("La", (0, 0), (0, 255)),
])
def test_r4_req_06_media_premultiplied_alpha_composites_onto_white(monkeypatch, mode, transparent, opaque):
    PIL = pytest.importorskip("PIL")
    from PIL import Image
    im = Image.new(mode, (16, 16), transparent)
    for x in range(8):
        for y in range(16):
            im.putpixel((x, y), opaque)
    monkeypatch.setattr(Image, "open", lambda *a, **k: im)
    out = media._image(b"fake-tiff", 0)
    assert out.mode == "RGB" and out.size == (16, 16)
    assert out.getpixel((2, 2)) == (0, 0, 0)
    assert out.getpixel((12, 2)) == (255, 255, 255)
    assert PIL is not None


def test_r4_req_06_evidence_limit_applied_before_head_and_best_spans():
    orig = "Umowa zawarta 1 marca 2025 r. Termin 14 dni."
    full = orig + "\n\nFakty pomocnicze:\n- 1 marca 2025 r. + 14 dni = 15 marca 2025 r."

    class Tok:
        all_special_tokens = []

        def apply_chat_template(self, messages, **kwargs):
            return messages[1]["content"]

        def __call__(self, text, **kwargs):
            return {"offset_mapping": [(i, i + 1) for i in range(len(text))], "input_ids": [ord(c) for c in text]}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def model(self, input_ids, **kwargs):
            n = input_ids.shape[1]
            # Position index encoded in hidden state so head scores later tokens (the facts block) highest
            pos = torch.arange(n, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
            return SimpleNamespace(last_hidden_state=pos)

    ev = evidence.Evidence.__new__(evidence.Evidence)
    ev.available, ev.model, ev.tok, ev.fmt, ev.lock = True, Model(), Tok(), 2, threading.Lock()
    ev.head = lambda h, q: ((h[:, 0] * 10.0).log_softmax(0), (h[:, 0] * 10.0).log_softmax(0))

    spans = ev.spans(full, "Kiedy mija termin?", ["Tak", "Nie"], "pl", limit=len(orig), top=3)
    assert len(spans) == 3, spans
    for sp in spans:
        assert 0 <= sp["start"] < sp["end"] <= len(orig)
        assert sp["text"] == orig[sp["start"]:sp["end"]]


# ------------------------------------------------------------------------ R4-REQ-07: navtree, navcut, navigate, pdf

def test_r4_req_07_hard_split_runs_in_linear_time():
    from tests.cpu_time import growth
    small = "word " * 4_000
    large = "word " * 64_000
    ratio = growth(lambda: navtree.hard_split(small, 50), lambda: navtree.hard_split(large, 50), below=64)
    assert ratio < 64, f"16x input took {ratio:.1f}x CPU time"


def test_r4_req_07_navcut_validates_turns_and_min_p_sure_bounds(tmp_path):
    tree = navigate.Tree([
        {"id": "p1", "parent": None, "kind": "page", "text": "Page 1"},
        {"id": "p1#1", "parent": "p1", "kind": "passage", "text": "Passage 1"},
    ])
    f = tmp_path / "labels.jsonl"
    for bad_rec in (
        {"turns": [{"role": "user"}], "pages": ["p1"]},
        {"turns": [123], "pages": ["p1"]},
        {"turns": [], "pages": ["p1"]},
        {"turns": "plain", "pages": ["p1"]},
        {"query": ["a", "b"], "pages": ["p1"]},
    ):
        f.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
        with pytest.raises(navcut.CutoffError):
            navcut.read_labels(f, tree)

    for bad_levels in (
        [{"min_p": -0.1}],
        [{"min_p": 1.1}],
        [{"min_p": float("nan")}],
        [{"sure": -0.5}],
        [{"sure": 1.5}],
        [{"sure": float("inf")}],
        [{"keep": None}],
        [{"chunk": None}],
    ):
        with pytest.raises(navcut.CutoffError):
            navcut.check_levels(bad_levels, "--levels")


def test_r4_req_07_navigate_turns_zero_and_negative_bounds(tmp_path):
    assert navigate.query_state(["first", "second", "third"], "en", turns=0) == "Dialogue (the latest turn last):\n"
    assert navigate.query_state(["first", "second", "third"], "en", turns=-1) == "Dialogue (the latest turn last):\n"
    assert "third" in navigate.query_state(["first", "second", "third"], "en", turns=1)

    tree = navigate.Tree([
        {"id": "p1", "parent": None, "kind": "page", "text": "Page 1"},
        {"id": "p1#1", "parent": "p1", "kind": "passage", "text": "Passage 1"},
    ])
    for kw in ({"turns": -1}, {"chunk": -1}, {"split_at": -1}, {"final": {"top": -1}}):
        with pytest.raises(ValueError):
            navigate.Navigator(None, tree, **kw)

    tf = tmp_path / "tree.jsonl"
    tree.save(tf)
    for argv in (
        ["search", str(tf), "q", "--k", "0"],
        ["search", str(tf), "q", "--top", "-1"],
        ["search", str(tf), "q", "--chunk", "-1"],
        ["search", str(tf), "q", "--split-at", "-1"],
        ["search", str(tf), "q", "--timeout", "0"],
        ["build", str(tf), "-o", str(tmp_path / "out.jsonl"), "--split-long", "-1"],
        ["build", str(tf), "-o", str(tmp_path / "out.jsonl"), "--clusters", "-1"],
        ["build", str(tf), "-o", str(tmp_path / "out.jsonl"), "--pdf-max-pages", "0"],
        ["build", str(tf), "-o", str(tmp_path / "out.jsonl"), "--pdf-seconds", "-1"],
    ):
        with pytest.raises(SystemExit):
            navigate.main(argv)


def test_r4_req_07_pdf_child_catches_overflow_error(tmp_path):
    pytest.importorskip("pypdf")
    from tests.pdfs import make_pdf
    p = make_pdf(tmp_path / "ok.pdf", [["Hello world."]])
    args = json.dumps({**pdf.LIMITS, "seconds": 10 ** 20, "memory_mb": 10 ** 20, "outline": pdf.OUTLINE,
                       "path": str(p.resolve())})
    res = subprocess.run([sys.executable, "-I", "-c", pdf._CHILD, args], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["pages"] == ["Hello world."]
