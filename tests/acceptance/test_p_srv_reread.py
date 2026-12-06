"""Acceptance tests, written from the review's scenarios: the second reads of --reread and --reread-image.

- H10: with --orders auto, an image reread at more tokens reads every option order the first pass read (the reversed
  one too), so `--reread-combine second` gives the mean of the two high-resolution orders (0.5 / 0.5 here), not the
  first order alone (0.2 / 0.8); automatic reversal answers as explicit two-order reading does, for both policies.
- M03: the optional text reread (the state twice) is checked against the backend's context: a request whose first
  read is exactly at the limit keeps its first answer, and no prompt over the limit reaches the backend.
"""
import asyncio

import pytest

from tests.test_server import FakeServer

FIRST = {"x": [0.55, 0.45], "sure": [0.95, 0.05], "yn": [0.6, 0.4]}
HIGH = [0.2, 0.8]  # every high-resolution read (position probabilities)

BODY = {"state": "Zamówienie 7 zostało wysłane w poniedziałek.",
        "questions": {"x": {"instructions": "q-x czy wysłano?", "criteria": {"a": "tak, wysłano", "b": "nie"}},
                      "sure": {"instructions": "q-sure kiedy?", "criteria": {"pn": "w poniedziałek", "wt": "we wtorek"}},
                      "yn": {"type": "noul", "instructions": "q-yn czy na czas?"}}}


def run(srv, body=BODY):
    return asyncio.run(srv._run(body))


def text_probs(prompt, ids):
    text = "".join(map(chr, prompt))
    if "ponownie" in text or "(again)" in text:  # (the state_twice layout of the reread)
        return HIGH[: len(ids)]
    for key, p in FIRST.items():
        if f"q-{key}" in text:
            return p[: len(ids)]
    return [1 / len(ids)] * len(ids)


def text_server(reread=None, combine="mean", orders=1, context=None):
    srv = FakeServer(text_probs, soam=True)
    srv.fmt, srv.max_options, srv.orders, srv.layout = 2, 255, orders, "canonical"
    srv.reread, srv.reread_combine, srv.reread_max = reread, combine, 2048
    if context is not None:
        srv.context = (context, "the backend's context")
    srv.seen = []  # (every prompt the backend received: its tokens and text)
    probs = srv.probs_for

    def spy(prompt, ids):
        srv.seen.append((len(prompt), "".join(map(chr, prompt))))
        return probs(prompt, ids)
    srv.probs_for = spy
    return srv


# -- H10 ---------------------------------------------------------------------------------------------------------------

class MediaBackend:
    """run_media stub: the first reads at the request's image budget answer FIRST, every read at 1120 tokens HIGH; each
    call records its image budget and how many prompts it read."""
    media_kinds = ("image",)

    def __init__(self):
        self.calls = []

    def run_media(self, msgs, ids, images, audio, max_soft_tokens, max_tokens=None):
        self.calls.append((max_soft_tokens, len(msgs)))
        out = []
        for msg, lid in zip(msgs, ids):
            text = str(msg)
            p = HIGH if max_soft_tokens >= 1120 else next(
                (v for k, v in FIRST.items() if f"q-{k}" in text), [1 / len(lid)] * len(lid))
            out.append((p[: len(lid)], 100, max_soft_tokens))
        return out


def media_server(orders, combine):
    srv = text_server(0.9, combine, orders)
    srv.reread_image, srv.backend = 1120, MediaBackend()
    srv.media_of = lambda body, pol: dict(images=["img"], audio=[], kinds=["image"], max_soft_tokens=280,
                                          detail="default")
    return srv


def test_p_h10__auto_orders_image_reread_reads_both_orders_at_high_resolution():
    """--orders auto reverses the two uncertain questions (x, yn): two low-resolution calls (3 prompts, then the 2
    reversed ones), then the high-resolution reread must read both orders of both questions (4 prompts); with
    --reread-combine second the answer is the mean of the two high-resolution orders, 0.5 / 0.5."""
    srv = media_server("auto", "second")
    out = run(srv)
    assert srv.backend.calls[:2] == [(280, 3), (280, 2)]
    assert srv.backend.calls[2:] == [(1120, 4)], srv.backend.calls
    a = out["answers"]
    assert a["x"].get("reread") and a["yn"].get("reread") and "reread" not in a["sure"]
    assert list(a["x"]["probabilities"].values()) == pytest.approx([0.5, 0.5], abs=1e-6)


@pytest.mark.parametrize("combine", ["mean", "second"])
def test_p_h10__auto_reversal_rereads_as_explicit_two_orders_do(combine):
    """The questions --orders auto reversed answer as with --orders 2 (both orders read from the start), for both
    combination policies."""
    auto, explicit = run(media_server("auto", combine))["answers"], run(media_server(2, combine))["answers"]
    for name in ("x", "yn"):
        assert auto[name].get("reread") and explicit[name].get("reread")
        assert list(auto[name]["probabilities"].values()) == pytest.approx(
            list(explicit[name]["probabilities"].values()), abs=1e-6), name


# -- M03 ---------------------------------------------------------------------------------------------------------------

def single(state):
    return {"state": state, "questions": {"x": BODY["questions"]["x"]}}


def test_p_m03__a_first_read_at_the_context_limit_keeps_its_answer_without_an_oversized_reread():
    """The review's case: a first read of 327 tokens at a context limit of 327 tokens is valid; its reread (the state
    twice, about 500 tokens) must not reach the backend, and the request keeps its first answer."""
    pad = "Zamówienie 7 zostało wysłane w poniedziałek. "
    probe = text_server()
    run(probe, single(pad))
    short = max(n for n, _ in probe.seen)
    state = pad + "x" * (327 - short)  # (a character-level tokenizer: one token per character)
    plain = text_server()
    want = run(plain, single(state))["answers"]["x"]
    assert max(n for n, _ in plain.seen) == 327  # (the first read is exactly at the limit)
    srv = text_server(0.9, context=327)
    out = run(srv, single(state))
    over = [n for n, _ in srv.seen if n > 327]
    assert not over, f"prompts of {over} tokens reached a backend whose context is 327"
    assert "reread" not in out["answers"]["x"]
    assert out["answers"]["x"]["probabilities"] == pytest.approx(want["probabilities"])


def test_p_m03__in_a_mixed_request_only_the_reread_that_fits_is_read():
    """Two uncertain questions over one state; the context admits the reread of the short one only. The short one is
    read again and combined; the long one keeps its first answer; no prompt over the limit reaches the backend."""
    state = "Zamówienie 7 zostało wysłane w poniedziałek. " * 6
    long_q = {"instructions": "q-x czy wysłano? " + "Proszę uwzględnić wszystkie okoliczności. " * 6,
              "criteria": {"a": "tak, wysłano", "b": "nie"}}
    body = {"state": state, "questions": {"x": BODY["questions"]["x"], "long": long_q}}
    probe = text_server(0.9)
    run(probe, body)
    again = sorted((n, "q-x czy wysłano? Proszę" in t) for n, t in probe.seen if "ponownie" in t or "(again)" in t)
    (fit, fit_long), (too_long, long_flag) = again
    assert not fit_long and long_flag and fit < too_long
    first = max(n for n, t in probe.seen if not ("ponownie" in t or "(again)" in t))
    assert first <= fit  # (every first read fits the limit below)
    plain = run(text_server(), body)["answers"]
    srv = text_server(0.9, context=fit)
    out = run(srv, body)["answers"]
    over = [n for n, _ in srv.seen if n > fit]
    assert not over, f"prompts of {over} tokens reached a backend whose context is {fit}"
    assert out["x"].get("reread") and "reread" not in out["long"]
    assert out["long"]["probabilities"] == pytest.approx(plain["long"]["probabilities"])
