"""--context-overflow truncate: the questions rebuilt over the cut state keep the language of the whole request."""
import asyncio

from basal.server import Server, to_items

from test_server import Tok


class _DecTok(Tok):
    def decode(self, ids):
        return "".join(map(chr, ids))


class _CharServer(Server):
    TRUNC_MARK, TRUNC_MARGIN = "\n[...]\n", 8

    def __init__(self):
        self.tok, self.trunc_head, self.cal = _DecTok(), 0.5, {}
        self.context, self.overflow, self.max_options = (300, "context"), "truncate", 10

    def branch(self, i, j, q):
        return (i, 0, j, [ord(c) for c in q["state"] + q["branches"][j][0]])

    def encode(self, branches):
        longest = [len(b[3]) for b in branches]
        return sum(longest), longest

    def check_context(self, *a):
        pass

    def cut_of(self, *a):
        return None

    def lane_of(self, *a):
        return "main"

    async def ask(self, *a):
        return [None] * len(a[0])


def _truncated(force=None):
    srv = _CharServer()
    body = {"state": "x" * 250 + "ą" + "x" * 250,
            "questions": {"n": {"type": "noul", "instructions": "Is it valid?"},
                          "m": {"type": "multi", "criteria": ["red", "blue"], "instructions": "Select labels"}}}
    if force:
        body["lang"] = force
    qs = to_items(body["state"], body["questions"], force_lang=force)
    branches = [srv.branch(i, j, q) for i, q in enumerate(qs) for j in range(len(q["branches"]))]
    out = asyncio.run(srv.ask_text(body, qs, branches, None))
    assert out[5] and "ą" not in out[0][0]["state"]  # it was truncated and the only Polish letter is gone
    return out[0]


def test_truncation_keeps_the_language_of_the_question_branches():
    control = _truncated("pl")
    assert all(q["branches"][0][1] == ["Tak", "Nie"] for q in control)
    for q in _truncated():
        assert q["lang"] == "pl" and q["branches"][0][1] == ["Tak", "Nie"], q["branches"]


def _served(body, cut_middle):
    """Server.decide over the stub backend with --context-overflow truncate and a context that cuts the state's
    middle (cut_middle: the length of its middle) -> (answers, usage, every prompt the engine read)."""
    from test_server import FakeServer
    seen = []

    def probs(prompt, ids):
        seen.append("".join(map(chr, prompt)))
        return [0.7] + [0.3 / (len(ids) - 1)] * (len(ids) - 1)
    srv = FakeServer(probs)
    srv.tok, srv.overflow, srv.trunc_head = _DecTok(), "truncate", 0.5
    if cut_middle:
        longest = max(srv.encode([srv.branch(i, j, q) for i, q in enumerate(to_items(
            body["state"], body["questions"], force_lang=body.get("lang"))) for j in range(len(q["branches"]))])[1])
        srv.context = (longest - cut_middle + srv.TRUNC_MARGIN, "the test's context")
    out = asyncio.run(srv._run(body))
    return out["answers"], out["usage"], seen


def test_a_truncated_request_reads_as_the_same_request_with_its_language_named():
    """The served path: a Polish state whose Polish letters are all in the middle the truncation drops, and
    questions without Polish letters. Every prompt of the cut request is the one of the same request with "lang": "pl"
    (before: noul and multi read the English Yes / No and the English multi text under the Polish prompt)."""
    head, middle = "Klient pisze w sprawie karty. " * 4, "Zgubiłem kartę wczoraj wieczorem. " * 12
    tail = ("Prosze o pilny kontakt dzisiaj. " * 4)[: len(head)]
    qs = {"pilne": {"type": "noul", "instructions": "Czy sprawa jest pilna?"},
          "dzialy": {"type": "multi", "instructions": "Ktore dzialy?", "criteria": ["karty", "kredyty"]},
          "kanal": {"type": "choice", "instructions": "Jaki kanal?", "criteria": ["e-mail", "telefon"]}}
    body = {"state": head + middle + tail, "questions": qs}
    answers, usage, prompts = _served(body, len(middle))
    assert usage["truncated"] and not any("Zgubi" in p for p in prompts)
    named_answers, named_usage, named_prompts = _served(dict(body, lang="pl"), len(middle))
    assert named_usage["truncated"] == usage["truncated"]
    assert prompts == named_prompts and answers == named_answers
    assert sum("A. Tak\nB. Nie" in p or "A. Nie\nB. Tak" in p for p in prompts) >= 3  # noul + the two multi labels
    assert not any("Yes" in p for p in prompts)


def test_an_untruncated_request_is_as_before():
    """The control: the same kind of request in a context it fits is not cut, and a question without Polish letters
    keeps the Polish of its state."""
    body = {"state": "Zgubiłem kartę. Prosze o pilny kontakt.", "questions": {
        "pilne": {"type": "noul", "instructions": "Czy sprawa jest pilna?"}}}
    answers, usage, prompts = _served(body, 0)
    assert not usage.get("truncated") and all("Tak" in p and "Yes" not in p for p in prompts)


def _bpe():
    """A BPE with byte fallback that reads a text as one word (Metaspace without its split), the kind of the served
    models' tokenizers, trained here from a fixed text: offline, the same tokenizer on every run."""
    import random

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    rnd = random.Random(5)
    words = ("umowa sprzedaży zawarta dnia 12.03.2024 pomiędzy stronami kwota 14 500 zł netto VAT 23% termin "
             "płatności 30 dni the contract is signed by both parties invoice").split()
    corpus = " ".join(rnd.choice(words) + rnd.choice(["", "", ".", ",", ".\n", "\n\n"]) for _ in range(24000))
    t = Tokenizer(models.BPE(byte_fallback=True))
    t.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=True)
    t.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="first", split=False)
    alphabet = sorted(set(corpus) | set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz[]…?<>"))
    t.train_from_iterator([corpus], trainers.BpeTrainer(vocab_size=600, show_progress=False, initial_alphabet=alphabet))
    t.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=False)
    tok = PreTrainedTokenizerFast(tokenizer_object=t)
    tok.chat_template = "{% for m in messages %}<{{ m['role'] }}>\n{{ m['content'] }}\n{% endfor %}<assistant>\n"
    return tok, corpus


class _IdsEngine:
    """run_shared whose probabilities follow the prompt's token ids: a response is the same only for the same ids."""
    policies = {}

    def run_shared(self, groups, policy=None):
        import hashlib
        out = []
        for prompts, lids in groups:
            res = []
            for p, ids in zip(prompts, lids):
                h = hashlib.sha256(repr(list(p)).encode()).digest()
                w = [1 + h[k] for k in range(len(ids))]
                res.append([x / sum(w) for x in w])
            out.append(res)
        return out


def test_a_truncated_state_is_tokenized_once_for_both_rounds_and_answers_the_same_bytes():
    """--context-overflow truncate tokenized the whole state in each round (truncate_state), after the prompts:
    three passes over it when a second round ran (32 MiB: 20 s each with a shipped tokenizer). The state's tokens are
    now read once and kept for the second round. The prompts the engine gets and the whole response, usage.truncated
    included, are byte for byte those of the code before, at 1, 2 and 100 times the context, with one round and with
    two (a margin too small for the marker forces the second)."""
    import json as _json

    from basal.server import Server
    from test_http_status import AppServer, on_app
    tok, corpus = _bpe()
    limit = 384
    body_q = {"c": {"type": "choice", "instructions": "Which?", "criteria": {"a": "Pay", "b": "Remind", "c": "Wait"}}}

    class Before(AppServer):  # (truncate_state as it was: every round tokenizes the state again)
        def truncate_state(self, text, excess, ids=None):
            return Server.truncate_state(self, text, excess, None)

    def answer(cls, state, margin):
        srv = cls(_IdsEngine())
        srv.context, srv.overflow, srv.letters = (limit, "context"), "truncate", {}
        if margin is not None:
            srv.TRUNC_MARGIN = margin
        reads = []

        def counting(text, *a, **k):
            if (max(map(len, text), default=0) if isinstance(text, list) else len(text)) >= len(state):
                reads.append(1)  # (a pass over the whole state)
            return tok(text, *a, **k)
        srv.tok = type("T", (), {"__call__": staticmethod(counting), "__getattr__": lambda s, n: getattr(tok, n)})()

        async def go(c):
            # (a running server: an ordinary request first, which reads the answer codes' token ids once)
            assert (await c.post("/v1/systemone", json={"state": "Faktura.", "questions": body_q})).status_code == 200
            reads.clear()
            return await c.post("/v1/systemone", json={"state": state, "questions": body_q})
        r = asyncio.run(on_app(srv, go))
        assert r.status_code == 200, r.text[:300]
        out = r.json()
        out["usage"].pop("latency_ms")
        return out, len(reads)

    for times in (1, 2, 100):
        state = corpus[: limit * times * 4]
        for margin in (None, 1):
            before, passes_before = answer(Before, state, margin)
            now, passes_now = answer(AppServer, state, margin)
            assert _json.dumps(now) == _json.dumps(before), (times, margin)  # (the same bytes, in the same order)
            rounds = 2 if margin == 1 else 1
            assert now["usage"]["truncated"]["head_tokens"] > 0, (times, margin)
            # (passes over the whole state: the prompts once, then the state alone once for every round before,
            # and once for both rounds now)
            assert (passes_before, passes_now) == (1 + rounds, 2), (times, margin, passes_before, passes_now)
