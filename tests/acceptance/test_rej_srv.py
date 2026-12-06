"""Challenges to rejected server findings: each test either pins the behaviour a rejection relies on (documented,
deliberate), or showed where the stated reason did not hold and now pins its fix. Through the public surface: the HTTP app
of basal-serve with its stub engine, basal-router with mock replicas, and the calibration functions. Offline."""
import asyncio
import hashlib
import json
import random
import re
import string
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
from starlette.testclient import TestClient

from basal import calibrate
from basal import router as R
from basal.server import http_app
from tests.test_http_status import BODY, AppServer, Engine
from tests.test_server import FakeServer
from tests.test_ui import app_of, on


async def _until(cond, seconds=5.0):
    for _ in range(int(seconds * 200)):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timed out")


def _keyfile(tmp_path, keys):
    """keys: {name: (secret, admin)} -> the key file (names and SHA-256 digests only, as basal-serve reads it)."""
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": n, "sha256": hashlib.sha256(s.encode()).hexdigest(), "admin": a}
                                         for n, (s, a) in keys.items()]}))
    return path


def _bearer(secret):
    return {"Authorization": f"Bearer {secret}"}


# -- MK-L43 (b): the configuration on /ui/state, readable by any key, shows secrets as "(set)" -----------------------

UI_KEYS = {"alice": ("bsl_alice-secret", False), "ops": ("bsl_ops-secret", True)}


def _state_as(tmp_path, args, reader="alice"):
    keys = _keyfile(tmp_path, UI_KEYS)
    srv, _, app = app_of(["--api-keys", str(keys), *args], keys=keys)

    async def go(c):
        return await c.get("/ui/state", headers=_bearer(UI_KEYS[reader][0]))
    return asyncio.run(on(srv, app, go)), keys


def test_rej_mk_l43__a_client_key_reads_the_configuration_with_its_secrets_and_url_credentials_hidden(tmp_path):
    """Holds as documented (SERVING.md: any valid key reads the configuration, "secrets shown as `(set)`"): a non-admin
    key gets the options, the key file and --review-secret as "(set)", and the user, password and query of a URL
    option (--chat-url) left out; no key, key digest or key-file path appears anywhere in the snapshot."""
    secret_file = tmp_path / "review.key"
    secret_file.write_text("x" * 32)
    r, keys = _state_as(tmp_path, ["--review-sample", "0.5", "--review-secret", str(secret_file),
                                   "--chat", "sidecar", "--chat-name", "chat",
                                   "--chat-url", "http://user:pa55word@127.0.0.1:9100/v1?token=t0ken"])
    assert r.status_code == 200
    state = r.json()
    options = {o[0]: o[1] for o in state["config"]["options"]}
    assert options["api_keys"] == "(set)" and options["review_secret"] == "(set)"
    assert options["chat_url"] == "http://127.0.0.1:9100/v1"
    assert "telemetry" in state
    for s in ("pa55word", "t0ken", str(keys), str(secret_file)) + tuple(x for x, _ in UI_KEYS.values()) + tuple(
            hashlib.sha256(x.encode()).hexdigest() for x, _ in UI_KEYS.values()):
        assert s not in r.text, s


def test_rej_mk_l43__a_token_passed_to_the_chat_server_is_not_shown_to_every_client_key(tmp_path):
    """The rejection rests on "configuration with secrets hidden". redact() hid options whose name holds a secret's
    word and URL credentials, but --chat-vllm-args is free text handed to vllm serve, which takes secrets of its own
    (--hf-token for a gated chat model; basal refuses only --api-key there), and at the review its value reached every
    client key. A client key must not read it: it reads "(set)"."""
    token = "hf_aBcDeF0123456789secret"
    r, _ = _state_as(tmp_path, ["--chat", "sidecar", "--chat-model", "org/gated-chat-model",
                                f"--chat-vllm-args=--enable-prefix-caching --hf-token {token}"])
    assert r.status_code == 200
    assert token not in r.text, "a client key reads the chat server's Hugging Face token on /ui/state"
    assert {o[0]: o[1] for o in r.json()["config"]["options"]}["chat_vllm_args"] == "(set)"


# -- NET-02: an API key is never named by its secret ------------------------------------------------------------------

NET_KEYS = {"alice": ("sk-live-secret1", False), "bob": ("sk-live-secret2", False), "ops": ("sk-live-admin", True)}


def test_rej_net_02__keys_sharing_a_prefix_are_named_only_by_the_key_file(tmp_path):
    """Holds: the key file holds explicit names and SHA-256 digests only (auth.ApiKeys), so whatever the keys' prefixes
    the server never holds a raw key it could show as a name. With --ui full: GET /v1/keys, /ui/state and the kept
    request's owner check go by the file's names, and no secret appears."""
    keys = _keyfile(tmp_path, NET_KEYS)
    srv, _, app = app_of(["--api-keys", str(keys)], keys=keys, full=True)

    async def go(c):
        made = await c.post("/v1/systemone", json=BODY, headers=_bearer(NET_KEYS["alice"][0]))
        return (made, await c.get("/v1/keys", headers=_bearer(NET_KEYS["ops"][0])),
                await c.get("/ui/state", headers=_bearer(NET_KEYS["ops"][0])),
                await c.get("/ui/request/1", headers=_bearer(NET_KEYS["alice"][0])),
                await c.get("/ui/request/1", headers=_bearer(NET_KEYS["bob"][0])))
    made, listed, state, own, other = asyncio.run(on(srv, app, go))
    assert made.status_code == 200 and listed.status_code == 200
    assert sorted(k["name"] for k in listed.json()["keys"]) == ["alice", "bob", "ops"]
    assert own.status_code == 200 and other.status_code == 403  # (owner by name: bob's key shares alice's prefix)
    for r in (listed, state, own, other):
        for secret, _ in NET_KEYS.values():
            assert secret not in r.text


def test_rej_net_02__a_key_record_without_a_name_is_refused_not_named(tmp_path):
    """Holds: a record without a string "name" makes the whole file invalid (every key answered 401), so no name is
    ever derived from a key."""
    secret = "sk-live-noname"
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"sha256": hashlib.sha256(secret.encode()).hexdigest()}]}))
    srv, _, app = app_of(["--api-keys", str(path)], keys=path)

    async def go(c):
        return await c.post("/v1/systemone", json=BODY, headers=_bearer(secret))
    r = asyncio.run(on(srv, app, go))
    assert r.status_code == 401 and secret not in r.text


# -- NET-09: --prefix-affinity's recorded blocks, and --fallback after a cascade level that is down -------------------

def _text(seed, n):
    rng = random.Random(seed)
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def test_rej_net_09__prefix_affinity_follows_only_the_documented_recorded_blocks():
    """Holds as documented (SERVING.md, --prefix-affinity: "at most 13 of its blocks are kept: blocks 1, 2, 4, ... and
    its last", and the longest known beginning is taken "when that beginning is at least as long as the rest"). A state
    of 17 blocks is recorded at blocks 1, 2, 4, 8, 16 and 17: an edit after block 15 shares 15 blocks, whose longest
    recorded beginning is 8 (shorter than the 9 after it), so it goes by the ring; one sharing 16 blocks follows."""
    rt = R.Router(["http://r0", "http://r1"], transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
                  prefix_affinity=True)
    asyncio.run(rt.poll())
    first = _text(1, 17 * R.BLOCK)
    hs = R.key_blocks(first)
    assert R.recorded(len(hs)) == [0, 1, 3, 7, 15, 16]
    rt._remember(first, hs, "main", "http://r1")
    edited = first[: 15 * R.BLOCK] + _text(2, 2 * R.BLOCK)
    assert rt._prefix(R.key_blocks(edited), "main", len(edited)) is None
    later = first[: 16 * R.BLOCK] + _text(3, R.BLOCK)
    assert rt._prefix(R.key_blocks(later), "main", len(later)) == "http://r1"


SMALL, MID, LLM = "http://small", "http://mid", "http://llm"


def _cascade(down):
    asked = []

    def handler(req):
        h = f"{req.url.scheme}://{req.url.host}"
        if h == LLM:
            asked.append(json.loads(req.content))
            return httpx.Response(200, json={"model": "llm", "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": json.dumps({"answer": "B"})}}]})
        if req.url.path == "/health":
            return httpx.Response(503 if h == MID and down else 200, json={"status": "ok"})
        if h == MID and down:
            return httpx.Response(503, json={"error": "starting", "code": "STARTING"})
        body = json.loads(req.content)
        p = {"a": 0.5, "b": 0.3, "c": 0.2} if h == SMALL else {"a": 0.6, "b": 0.3, "c": 0.1}
        return httpx.Response(200, json={"model": h, "answers": {q: {"type": "choice", "choice": "a", "probabilities": p,
                                                                     "confidence": p["a"]} for q in body["questions"]}})
    fb = {"url": LLM, "model": "llm", "below": 0.7, "timeout": 5.0, "max_tokens": 64, "extra": {}}
    return R.Router([SMALL], transport=httpx.MockTransport(handler), escalate=[MID], below=0.8, fallback=fb), asked


@pytest.mark.parametrize("down", [False, True])
def test_rej_net_09__a_question_whose_next_level_is_down_still_goes_to_the_fallback(down):
    """The part rejected as by design (the next cascade level down: the question kept level 1's answer and the LLM
    fallback was skipped, which no doc said) was withdrawn: SERVING.md (--fallback) now names "the level a question
    stopped at because the next one did not answer it: down, an error" as well as the last level. Either way, a
    question still unsure goes to the LLM, and the request does not fail."""
    rt, asked = _cascade(down)
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Invoice 17 is overdue.",
                                          "questions": {"q": {"criteria": {"a": "Pay", "b": "Remind", "c": "Wait"}}}})
    assert r.status_code == 200
    a = r.json()["answers"]["q"]
    assert len(asked) == 1 and a["answered_by"] == "fallback" and a["choice"] == "b", (asked, a)


# -- SRV-07: what --max-requests and the running-call gauge count ------------------------------------------------------

RANK = {"state": "Invoice 1240 PLN.", "questions": {"best": {
    "type": "rank", "instructions": "Does {candidate} fit?", "candidates": [f"c{i}" for i in range(8)], "chunk": 1}}}


def _with_ranks_in_flight(ranks):
    """--max-requests 8 (so a rank request runs at most 4 of its own requests at once): `ranks` rank requests held in
    the engine, then one plain request -> (the rank responses, the plain one, srv.in_flight while they were held)."""
    eng = Engine()
    srv = AppServer(eng)
    srv.max_requests = 8

    async def go(c):
        eng.go.clear()  # the engine holds every call: the rank requests' own requests stay in flight
        held = [asyncio.create_task(c.post("/v1/systemone", json=RANK)) for _ in range(ranks)]
        await _until(eng.entered.is_set)
        await asyncio.sleep(0.2)
        seen = srv.in_flight
        plain = asyncio.create_task(c.post("/v1/systemone", json=BODY))
        await asyncio.sleep(0.2)
        eng.go.set()
        return [await t for t in held], await plain, seen

    async def main():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=http_app(srv, "fast")),
                                         base_url="http://basal", timeout=30) as c:
                return await go(c)
        finally:
            w.cancel()
    return asyncio.run(main())


def test_rej_srv_07__one_rank_request_leaves_room_under_max_requests_for_other_clients():
    """The rejection's premise, which holds for one rank request: rank.parallel keeps its own requests to half of
    --max-requests, so with one rank request in flight under a cap of 8 another client is admitted."""
    ranks, plain, seen = _with_ranks_in_flight(1)
    assert ranks[0].status_code == 200 and plain.status_code == 200
    assert seen == 1 + 4  # (the client request and 4 of its own)


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_rej_srv_07__rank_requests_in_flight_do_not_refuse_another_client_under_max_requests(ranks):
    """--max-requests counts requests in flight (API.md, --help). Rank requests held in the engine, under a cap of 8,
    must not get another client's request refused with 503 OVERLOADED: at the review, two rank requests (1 + 4 each,
    10 counted against 8) refused a third. Their own requests are really in flight while the plain request arrives
    (more than one per rank request), and together they keep to half the cap (rank.parallel)."""
    rank_responses, plain, seen = _with_ranks_in_flight(ranks)
    assert all(r.status_code == 200 for r in rank_responses)
    assert ranks < seen <= ranks + 4, seen  # (held, so the check below is not empty; at most half the cap of their own)
    assert plain.status_code == 200, (
        f"client request with {ranks} rank requests in flight under a cap of 8: {plain.status_code} {plain.text[:120]}")


class _HeldLong(Engine):
    """An engine whose long-lane call holds until long_go is set."""

    def __init__(self):
        super().__init__()
        self.long_entered, self.long_go = threading.Event(), threading.Event()

    def run_long(self, groups, policy=None, between=None):
        self.long_entered.set()
        self.long_go.wait(5)
        return [[[1 / len(x)] * len(x) for x in g[1]] for g in groups]


def _metrics_during_a_long_call():
    eng = _HeldLong()
    srv = AppServer(eng)
    srv.long_lane(600, 0.0, cuda=False)
    long = {"state": "Long state. " * 80, "questions": {"q": {"type": "choice", "instructions": "Which?",
                                                               "criteria": {"a": "Alpha", "b": "Beta"}}}}

    async def go(c):
        req = asyncio.create_task(srv.serve(long))
        await _until(eng.long_entered.is_set)
        await asyncio.sleep(0.4)
        health = (await c.get("/health")).json()
        text = (await c.get("/metrics")).text
        eng.long_go.set()
        return health, text, await req

    async def main():
        loop = asyncio.get_running_loop()
        tasks = [loop.create_task(srv.worker()), loop.create_task(srv.long_worker())]
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=http_app(srv, "fast")),
                                         base_url="http://basal", timeout=30) as c:
                return await go(c)
        finally:
            for t in tasks:
                t.cancel()
    return asyncio.run(main())


def test_rej_srv_07__the_running_call_gauge_counts_a_long_lane_call_or_says_it_does_not():
    """The rejection: the metrics "are documented as main lane and media". At the review the running-call gauge's help
    and SERVING.md said "the oldest engine call running now", yet it read 0 while a long-lane call had run 0.4 s. The
    gauge and its documentation must agree: either it counts that call, or both its help and SERVING.md say that a
    --long-lane call is not counted, and it reads 0 ("none of those") while only such a call runs."""
    health, text, out = _metrics_during_a_long_call()
    assert out["usage"]["lane"] == "long" and health["long"]["running"] == 1
    gauge = next(float(x.split()[-1]) for x in text.splitlines() if x.startswith("basal_engine_call_running_seconds"))
    if gauge >= 0.3:  # it counts the long-lane call
        return
    assert gauge == 0, gauge
    help_ = next(x for x in text.splitlines() if x.startswith("# HELP basal_engine_call_running_seconds"))
    assert re.search(r"long-lane calls are not counted", help_), help_
    doc = " ".join((Path(__file__).resolve().parents[2] / "docs" / "SERVING.md").read_text(encoding="utf-8").split())
    entry = doc[doc.index("`basal_engine_call_running_seconds` ("):][:300]
    assert re.search(r"`--long-lane` call is not counted", entry), entry


# -- M06: min above max under the threshold objective ------------------------------------------------------------------

P_YES = {"Uszkodzenie": 0.6, "Zwrot": 0.3, "Faktura": 0.95}
CRIT = {"d": "Uszkodzenie", "r": "Zwrot", "i": "Faktura"}


def _probs(prompt, ids):
    text = "".join(map(chr, prompt))
    py = next(v for k, v in P_YES.items() if f"„{k}”" in text)
    return [py, 1 - py] if "A. Tak" in text else [1 - py, py]


def _selected(**bounds):
    body = {"state": "Paczka uszkodzona, chcę zwrotu.",
            "questions": {"t": {"type": "multi", "instructions": "Które?", "criteria": CRIT, **bounds}}}
    return asyncio.run(FakeServer(_probs)._run(body))["answers"]["t"]["selected"]


def test_rej_m06__min_above_max_gives_the_min_most_probable_labels_without_an_exclusive_one():
    """Holds as documented (API.md, multi: with min above max, "min wins: the min most probable labels"; pinned by
    tests/acceptance/test_p_files_misc.py). With an exclusive label the min most probable labels are taken among the
    labels selected together."""
    assert sorted(_selected(min=2, max=1)) == ["d", "i"]
    assert sorted(_selected(min=2, max=1, exclusive=["i"])) == ["d", "r"]


@pytest.mark.parametrize("bounds", [{"min": 4}, {"min": 4, "max": 1}])
def test_rej_m06__a_min_above_the_labels_is_refused_or_met(bounds):
    """API.md says selected holds "at least min" labels and covers min above max only (min wins). At the review,
    sets.validate extended "min wins" to a min above the number of labels: three plain labels with min 4 returned
    three, a successful answer outside its bounds, while min 4 with an exclusive label (or objective f1) was refused
    with 422. Such a min must be refused, or met."""
    try:
        got = _selected(**bounds)
    except ValueError:
        return
    assert len(got) >= bounds["min"], f"min {bounds['min']} answered with {got}"


def test_rej_m06__the_same_min_is_refused_with_an_exclusive_label_or_another_objective():
    """The comparison the test above draws on: a min the labels cannot meet is refused there."""
    with pytest.raises(ValueError, match="min 3 is more than"):
        _selected(min=3, exclusive=["i"])
    with pytest.raises(ValueError, match="min 4 is more than"):
        _selected(min=4, objective="f1")


# -- MK-L24: an extract without a schema --------------------------------------------------------------------------------

def test_rej_mk_l24__tasks_md_documents_an_extract_without_a_schema_as_one_field_at_the_root():
    """Rejected as documented behaviour: an extract without a schema answers its root field. The behaviour is pinned
    by tests/test_tasks.py::test_extract_with_a_scalar_or_no_schema_answers_its_root_field; this pins that the user's
    docs say it (docs/TASKS.md, extract): no schema (or {}) is one text field, a non-object schema is one field of
    its kind, and data / fields hold the one key ""."""
    doc = " ".join((Path(__file__).resolve().parents[2] / "docs" / "TASKS.md").read_text(encoding="utf-8").split())
    i = doc.find("An extract without a `schema` (or with `{}`) asks for one text field")
    assert i >= 0, "docs/TASKS.md does not say what an extract without a schema asks for"
    entry = doc[i:i + 400]
    assert "a schema that is not an object" in entry, entry
    assert "`data` and `fields` hold the one key `\"\"`" in entry, entry


# -- MK-M29: the cost of grouped certificates ---------------------------------------------------------------------------

def test_rej_mk_m29__mixed_group_sizes_one_more_error_never_certifies_more_and_the_discount_ignores_errors():
    """Holds as documented (CALIBRATION.md: the design effect is the mean size of the group a FIT decision is in, "the
    same m for every level", depending "on the groups alone, not on the errors, so one more error never certifies
    more"). Pinned upstream with equal group sizes; here with mixed sizes (1 to 20), errors added one at a time at
    random places, at 1%, 2% and 5%."""
    rng = np.random.default_rng(29)
    sizes = rng.choice([1, 2, 3, 5, 10, 20], 260).tolist()
    groups = [f"g{j}" for j, s in enumerate(sizes) for _ in range(s)]
    n = len(groups)
    conf = rng.uniform(0.5, 1.0, n).round(6).tolist()
    kish = sum(s * s for s in sizes) / n
    for risk in (0.01, 0.02, 0.05):
        ok, prev = [True] * n, None
        for i in rng.permutation(n)[:30].tolist():
            ok[i] = False
            cs = list(zip(conf, ok))
            deff = calibrate.design_effect(cs, groups)[1]
            assert deff == pytest.approx(kish), (deff, kish)
            t = calibrate.threshold(cs, risk, deff=deff)
            got = 0 if t is None else sum(c >= t for c in conf)
            assert prev is None or got <= prev, (risk, n - sum(ok), prev, got)
            prev = got
