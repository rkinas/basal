"""What a Basal / AsyncBasal client promises at its edges: a constructor timeout is checked as a call's (-1 or NaN made
every call a timeout); close() and aclose() leave an http client of the caller's open; preset(), guard() and route()
take a JSON state (a dict or a list) as decide() does; a redirect (3xx) raises instead of failing open; an error keeps
the server's code; models() of a reply without models is a ServerError; and AsyncBasal reads files off the event
loop."""
import asyncio
import json
import time

import httpx
import pytest

import basal_sdk

from basal_sdk import client as C
from basal_sdk import presets
from basal_sdk.client import AsyncBasal, Basal

NOUL = {"type": "noul", "noul": 0.9, "probabilities": {"true": 0.9, "false": 0.1}, "confidence": 0.9}


def answering(sent, status=200, body=None, headers=None):
    """A MockTransport handler: records each request; answers status with body (else null for every question)."""
    def handler(req):
        sent.append(req)
        if body is not None or status != 200:
            return httpx.Response(status, json=body, headers=headers)
        qs = json.loads(req.content)["questions"]
        return httpx.Response(200, json={"model": "m", "usage": {}, "answers": dict.fromkeys(qs)})
    return handler


def sync(sent, **kw):
    return Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(answering(sent, **kw))), backoff=0)


@pytest.mark.parametrize("cls", [Basal, AsyncBasal])
@pytest.mark.parametrize("bad", [-1, 0, float("nan"), float("inf"), True, "60"])
def test_a_constructor_timeout_is_checked_as_a_call_s(cls, bad):
    with pytest.raises(ValueError, match="timeout must be a number of seconds > 0"):
        cls("http://basal", timeout=bad)


@pytest.mark.parametrize("cls", [Basal, AsyncBasal])
def test_a_valid_constructor_timeout_is_kept(cls):
    for good in (None, 2.5, 60, httpx.Timeout(5.0)):
        assert cls("http://basal", timeout=good).http is not None


def test_close_leaves_a_given_http_client_open_and_closes_its_own():
    shared = httpx.Client(transport=httpx.MockTransport(answering([])))
    Basal("http://basal", http=shared).close()
    with Basal("http://basal", http=shared) as b:
        b.yes_no("s", "Late?")
    assert not shared.is_closed
    assert Basal("http://basal", http=shared).yes_no("s", "Late?") is None  # (still usable by another client)
    own = Basal("http://basal")
    own.close()
    assert own.http.is_closed


def test_aclose_leaves_a_given_http_client_open_and_closes_its_own():
    async def run():
        shared = httpx.AsyncClient(transport=httpx.MockTransport(answering([])))
        await AsyncBasal("http://basal", http=shared).aclose()
        async with AsyncBasal("http://basal", http=shared) as b:
            await b.yes_no("s", "Late?")
        own = AsyncBasal("http://basal")
        await own.aclose()
        return shared.is_closed, own.http.is_closed
    assert asyncio.run(run()) == (False, True)


def test_lang_of_reads_a_json_state_as_the_server_does():
    assert presets.lang_of({"wiadomość": "nie mogę się zalogować"}) == "pl"
    assert presets.lang_of(["nie dziala logowanie", "prosze o pomoc"]) == "pl"
    assert presets.lang_of({"message": "the card is blocked and I cannot pay"}) == "en"
    assert presets.lang_of({}) == presets.lang_of(None) == presets.lang_of("") == "en"


def test_preset_guard_and_route_take_a_json_state():
    sent = []
    b = sync(sent)
    state = {"ticket": "nie dziala logowanie do konta", "channel": "email"}
    assert b.preset(state, "triage") == dict.fromkeys(presets.questions("triage", "pl"))
    b.guard(state)
    b.route(["the card terminal does not work", "please help"])
    bodies = [json.loads(r.content) for r in sent]
    assert [x["lang"] for x in bodies] == ["pl", "pl", "en"]
    assert bodies[0]["state"] == state and bodies[0]["questions"] == presets.questions("triage", "pl")

    async def run():
        sent.clear()
        async with AsyncBasal("http://basal", http=httpx.AsyncClient(
                transport=httpx.MockTransport(answering(sent)))) as a:
            await a.preset(state, "moderation")
    asyncio.run(run())
    assert json.loads(sent[0].content)["lang"] == "pl"


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_redirect_raises_with_fail_open_too(status):
    opened = []
    b = Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(
        answering([], status, {"error": "moved"}, {"location": "https://basal/"}))),
        fail_open=lambda e, qs: opened.append(e) or {"q": NOUL})
    with pytest.raises(C.ServerError) as e:
        b.yes_no("s", "Late?")
    assert e.value.status == status and opened == []
    assert not C.fails_open(C.ServerError(status, "moved"))


def test_a_5xx_and_a_reply_without_answers_still_fail_open():
    for status, body in ((502, {"error": "bad gateway"}), (200, {"model": "m"})):
        b = Basal("http://basal", http=httpx.Client(transport=httpx.MockTransport(answering([], status, body))),
                  fail_open=lambda e, qs: {"q": NOUL})
        assert b.yes_no("s", "Late?")["noul"] == 0.9


@pytest.mark.parametrize("code, cls", [("ENGINE_STALLED", C.EngineStalled), ("OUT_OF_MEMORY", C.OutOfMemory),
                                       ("OVERLOADED", C.NotReady)])
def test_an_error_keeps_the_server_s_code(code, cls):
    with pytest.raises(cls) as e:
        sync([], status=503, body={"error": "no", "code": code}).yes_no("s", "Late?")
    assert e.value.code == code and e.value.status == 503


def test_a_stalled_engine_is_not_called_out_of_memory():
    """Every 503 raised OutOfMemory, a 503 ENGINE_STALLED too (a hung engine call, not a GPU out of memory). It now
    raises EngineStalled, a ServerError, still retried as a 503."""
    with pytest.raises(C.EngineStalled) as e:
        sync([], status=503, body={"error": "an engine call stalled", "code": "ENGINE_STALLED"}).yes_no("s", "Late?")
    assert not isinstance(e.value, C.OutOfMemory) and isinstance(e.value, C.ServerError) and C.retryable(e.value)
    assert basal_sdk.EngineStalled is C.EngineStalled


def test_an_error_without_a_code_has_none():
    with pytest.raises(C.InvalidRequest) as e:  # --error-format openai: "code" is the status there
        sync([], status=422, body={"error": {"message": "bad", "type": "validation_error", "code": 422}}).health()
    assert e.value.code is None and str(e.value) == "validation_error: bad"
    assert C.BasalError(500, "x").code is None


@pytest.mark.parametrize("reply", [{}, [], {"models": {"name": "m"}}, {"models": None}])
def test_models_of_a_reply_without_models_is_a_server_error(reply):
    with pytest.raises(C.ServerError, match="no models") as e:
        sync([], body=reply).models()
    assert e.value.status == 200

    async def run():
        async with AsyncBasal("http://basal", http=httpx.AsyncClient(
                transport=httpx.MockTransport(answering([], body=reply)))) as a:
            await a.models()
    with pytest.raises(C.ServerError, match="no models"):
        asyncio.run(run())
    assert sync([], body={"models": [{"name": "m"}]}).models() == [{"name": "m"}]


class SlowFile:
    """A binary file whose read() blocks for `seconds` (a slow disk or network file system)."""
    name = "receipt.png"

    def __init__(self, seconds):
        self.seconds, self.span = seconds, None

    def read(self):
        start = time.monotonic()
        time.sleep(self.seconds)
        self.span = (start, time.monotonic())
        return b"\x89PNG\r\n\x1a\n" + bytes(8)


def test_async_files_are_read_off_the_event_loop():
    """The event loop keeps running while AsyncBasal reads a slow file (a heartbeat beats during the read), the file
    is read once and its bytes are sent."""
    sent, beats, f = [], [], SlowFile(0.3)

    def handler(req):
        sent.append(req)
        return httpx.Response(200, json={"model": "m", "usage": {}, "answers": {"q": NOUL}})

    async def run():
        done = asyncio.Event()

        async def heartbeat():
            while not done.is_set():
                beats.append(time.monotonic())
                await asyncio.sleep(0.01)

        async def call():
            try:
                async with AsyncBasal("http://basal", http=httpx.AsyncClient(
                        transport=httpx.MockTransport(handler))) as a:
                    return await a.decide("", {"q": C.yes_no("Receipt?")}, files=[f])
            finally:
                done.set()
        return (await asyncio.gather(heartbeat(), call()))[1]
    answers = asyncio.run(run())
    assert answers["q"]["noul"] == 0.9 and len(sent) == 1 and b"receipt.png" in sent[0].content
    start, end = f.span
    assert sum(start < t < end for t in beats) >= 5, (len(beats), end - start)


@pytest.mark.parametrize("brand,ctype", [(b"avif", "image/avif"), (b"heic", "image/heic"), (b"mif1", "image/heif"),
                                         (b"isom", None)])
def test_an_avif_or_heif_file_is_known_by_its_bytes(brand, ctype):
    """SF-M-06: a photo from a phone (HEIC) or an AVIF given as bytes, without a file name, was refused ("its type is not
    known"): its "ftyp" box names its brand. An MP4's brand (isom) is no image."""
    data = b"\x00\x00\x00\x1cftyp" + brand + b"\x00" * 16
    assert C.media_type(None, data) == ctype
    if ctype is not None:
        assert C._media_part(0, data)[1][2] == ctype


def test_a_retry_after_that_is_no_date_is_ignored():
    """The TypeScript client read "foo 2099" as a date 73 years ahead (which ended its retries); this one never did."""
    assert C._retry_after(httpx.Response(503, headers={"Retry-After": "foo 2099"})) is None


@pytest.mark.parametrize("cls", [Basal, AsyncBasal])
def test_constructor_keeps_v303_positional_facts_slot_and_rejects_non_none_facts(cls):
    """v3.0.3 positional callers passing facts=None keep exact argument alignment; non-None facts raise ValueError."""
    import inspect

    params = list(inspect.signature(cls.__init__).parameters)
    assert params == [
        "self", "url", "timeout", "early_exit", "facts", "lang",
        "retries", "backoff", "http", "transport", "api_key", "fail_open",
    ]
    c = cls("http://basal", 60, None, None, "pl")
    try:
        assert c.defaults == {"lang": "pl"}
        assert c.retries == 0
        assert c.backoff == 0.5
        assert "facts" not in c._body("s", {"q": C.yes_no("Ok?")}, {})
    finally:
        if isinstance(c, Basal):
            c.close()
        else:
            asyncio.run(c.aclose())

    sent = []
    transport = httpx.MockTransport(answering(sent))

    def fo(e, qs):
        return {}

    full = cls("http://basal", 30, "0.99", None, "en", 2, 0.25, None, transport, "secret-key", fo)
    try:
        assert full.defaults == {"early_exit": "0.99", "lang": "en"}
        assert full.retries == 2
        assert full.backoff == 0.25
        assert full.auth == {"Authorization": "Bearer secret-key"}
        assert full.fail_open is fo
        if isinstance(full, Basal):
            full.yes_no("s", "Ok?")
        else:
            asyncio.run(full.yes_no("s", "Ok?"))
        body = json.loads(sent[0].content)
        assert body["lang"] == "en" and body["early_exit"] == "0.99" and "facts" not in body
    finally:
        if isinstance(full, Basal):
            full.close()
        else:
            asyncio.run(full.aclose())

    for bad in ("auto", "off", True, False, ""):
        with pytest.raises(ValueError, match="facts was removed in basal 3.0.5"):
            cls("http://basal", 60, None, bad, "pl")
        with pytest.raises(ValueError, match="facts was removed in basal 3.0.5"):
            cls("http://basal", facts=bad)


def test_removed_experimental_task_helpers_are_absent_from_sdk():
    """Experimental task helpers (classify, verify, compress, extract) were removed in 3.0.5."""
    for name in ("classify", "verify", "compress", "extract"):
        assert not hasattr(basal_sdk, name)
        assert name not in basal_sdk.__all__
        assert not hasattr(C, name)
        assert not hasattr(Basal, name)
        assert not hasattr(AsyncBasal, name)


def test_decision_per_question_error_preserves_code_and_decision_rules_code():
    """Promoting a QuestionError in decision(..., errors='per_question') keeps both code and decision_rules_code."""
    body = {
        "model": "m",
        "usage": {},
        "answers": {
            "q": {
                "error": "unknown decision rule 'missing'",
                "code": "INVALID_REQUEST",
                "decision_rules_code": "unknown_rule",
            }
        },
    }
    sent = []
    with pytest.raises(C.InvalidRequest) as sync_err:
        sync(sent, body=body).decision("s", C.yes_no("Ok?"), rule="missing", errors="per_question")
    assert sync_err.value.status == 422
    assert sync_err.value.code == "INVALID_REQUEST"
    assert sync_err.value.decision_rules_code == "unknown_rule"
    assert "missing" in str(sync_err.value)
    assert json.loads(sent[0].content)["errors"] == "per_question"

    async def run():
        async_sent = []
        async with AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=httpx.MockTransport(answering(async_sent, body=body))),
        ) as a:
            try:
                await a.decision("s", C.yes_no("Ok?"), rule="missing", errors="per_question")
            finally:
                assert json.loads(async_sent[0].content)["errors"] == "per_question"

    with pytest.raises(C.InvalidRequest) as async_err:
        asyncio.run(run())
    assert async_err.value.status == 422
    assert async_err.value.code == "INVALID_REQUEST"
    assert async_err.value.decision_rules_code == "unknown_rule"
    assert "missing" in str(async_err.value)
