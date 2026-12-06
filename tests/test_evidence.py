"""Evidence output: span selection from start / end log-probabilities and the request flag in the server."""
import asyncio

import pytest
import torch

from basal.evidence import MAX_SPAN, best_spans
from tests.test_server import FakeServer

STATE = "Umowę zawarto 1 marca 2024 r. Okres wypowiedzenia wynosi trzy miesiące. Czynsz płatny do 10. dnia."


def char_rel(state):  # one "token" per character
    return [(i, i + 1) for i in range(len(state))]


def logp(n, peak):
    x = torch.full((n,), -20.0)
    x[peak] = 0.0
    return x.log_softmax(-1)


def test_best_span_is_verbatim_and_ordered():
    a = STATE.index("Okres")
    b = STATE.index("miesiące") + len("miesiące") - 1
    out = best_spans(logp(len(STATE), a), logp(len(STATE), b), char_rel(STATE), STATE)
    assert out[0]["text"] == "Okres wypowiedzenia wynosi trzy miesiące"
    assert STATE[out[0]["start"]:out[0]["end"]] == out[0]["text"]
    assert out[0]["probability"] > 0.99
    assert all(x["probability"] >= y["probability"] for x, y in zip(out, out[1:]))
    for x, y in [(x, y) for i, x in enumerate(out) for y in out[i + 1:]]:   # no overlaps
        assert x["end"] <= y["start"] or y["end"] <= x["start"]


def test_span_never_ends_before_it_starts_or_exceeds_max():
    n = 300
    ls, le = torch.randn(n).log_softmax(-1), torch.randn(n).log_softmax(-1)
    s = "x" * n
    for x in best_spans(ls, le, char_rel(s), s, top=5):
        assert 0 < x["end"] - x["start"] <= MAX_SPAN


class StubEvidence:
    available = True

    def __init__(self):
        self.calls = []

    def spans(self, state, question, options, lang, limit=None, **settings):
        self.calls.append((state, limit))
        i = state.index("trzy miesiące")
        return [dict(text="trzy miesiące", start=i, end=i + 13, probability=0.9)]


def test_request_flag_returns_spans_and_limits_to_the_original_state():
    srv = FakeServer([0.8, 0.2])
    srv.evidence = StubEvidence()
    body = {"state": STATE, "facts": "auto", "questions": {
        "notice": {"type": "noul", "instructions": "Czy okres wypowiedzenia jest dłuższy niż miesiąc?", "evidence": True},
        "other": {"type": "noul", "instructions": "Czy czynsz jest płatny z góry?"}}}
    out = asyncio.run(srv._run(body))
    ev = out["answers"]["notice"]["evidence"]
    assert ev[0]["text"] == "trzy miesiące" and STATE[ev[0]["start"]:ev[0]["end"]] == "trzy miesiące"
    assert "evidence" not in out["answers"]["other"]
    assert srv.evidence.calls[0][1] == len(STATE)          # facts block excluded from the spans


def test_evidence_refused_without_a_head():
    srv = FakeServer([0.8, 0.2])
    srv.evidence = None
    body = {"state": STATE, "questions": {"q": {"type": "noul", "instructions": "Czy?", "evidence": True}}}
    with pytest.raises(ValueError, match="evidence is not available"):
        asyncio.run(srv._run(body))


@pytest.mark.parametrize("layout", ["canonical", "header"])
def test_evidence_anchors_repeated_state_inside_declared_layout(layout):
    from basal.evidence import state_prompt
    from basal.prompt import render
    class Tok:
        all_special_tokens = []
        def apply_chat_template(self, messages, **kwargs):
            return "template header\nInvoice\n" + messages[1]["content"] + "\nend"
    tok = Tok()
    args = (tok, "Invoice", "Which?", ["first", "second"], "en", 2, layout, ["Invoice", "Which?"])
    prompt, shown, pos = state_prompt(*args)
    assert prompt == render(*args) and prompt[pos:pos + len(shown)] == "Invoice"
    assert pos == prompt.index("State:\nInvoice") + len("State:\n")


def test_evidence_waits_for_the_engine_and_matches_the_serial_result(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock
    from types import SimpleNamespace
    from basal.evidence import Evidence

    class Tokenizer:
        all_special_tokens = []

        def apply_chat_template(self, messages, **kwargs):
            return messages[1]["content"]

        def __call__(self, text, **kwargs):
            return {"offset_mapping": char_rel(text), "input_ids": [ord(c) for c in text]}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.entered = Event()

        def model(self, input_ids, **kwargs):
            self.entered.set()
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    class Shared:
        def __init__(self):
            self.lock, self.requested = Lock(), Event()

        def __enter__(self):
            self.requested.set()
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    model, shared = Model(), Shared()
    evidence = Evidence(tmp_path, model, Tokenizer(), 2, shared)
    evidence.head = lambda h, q: (h[:, 0].log_softmax(0), h[:, 0].log_softmax(0))
    args = ("Invoice", "Which?", ["one", "two"], "en")
    expected = evidence.spans(*args)
    shared.requested.clear()
    model.entered.clear()
    with ThreadPoolExecutor(1) as pool:
        with shared.lock:
            future = pool.submit(evidence.spans, *args)
            assert shared.requested.wait(2)
            assert not model.entered.is_set()
        assert future.result(timeout=2) == expected


class _Touch:
    """A pickle that creates a file when it is loaded (code run from the model directory)."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        from pathlib import Path
        return Path.touch, (self.path,)


@pytest.mark.parametrize("force_unsafe", [False, True])
def test_an_evidence_head_is_read_as_weights_only(tmp_path, monkeypatch, force_unsafe):
    """evidence_head.pt was read with torch's default: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD (or a torch before 2.6) made a
    model directory run code at start-up. A real head (tensors and plain values) still loads."""
    from basal.evidence import Evidence, EvidenceHead
    if force_unsafe:
        monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    ran = tmp_path / "ran"
    torch.save(_Touch(ran), tmp_path / "evidence_head.pt")
    with pytest.raises(Exception, match="[Ww]eights only load failed"):
        Evidence(tmp_path, torch.nn.Linear(2, 2), None)
    assert not ran.exists()
    head = EvidenceHead(8, 4)
    torch.save(dict(d=8, k=4, max_span=40, n_train=10, template="t", state_dict=head.state_dict()),
               tmp_path / "evidence_head.pt")
    ev = Evidence(tmp_path, torch.nn.Linear(2, 2), None)
    assert ev.available and torch.equal(ev.head.ws.weight, head.ws.weight)
