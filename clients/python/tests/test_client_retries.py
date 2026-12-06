"""basal_sdk's timeouts, retries and fail-open against a stub HTTP server (a thread on 127.0.0.1 that answers a
script: a status with headers, a slow reply, a connection closed before any reply; through basal-serve's app:
tests/test_client_retries_serve.py): a call's own timeout, retries of 429 / 502 / 503 / 504 and of
connection errors with jittered backoff that honours Retry-After, and fail_open's answers once the retries are spent.
The defaults (timeout 60, no retries, no fail-open) behave as before."""
import asyncio
import email.utils
import gzip
import json
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from basal_sdk import client as C
from basal_sdk.client import AsyncBasal, Basal

OVERLOADED = (503, {"error": "this server has 1 requests in flight", "code": "OVERLOADED"}, {"Retry-After": "1"})
TIMEOUT = (504, {"error": "no answer in 0.3 s (--request-timeout)", "code": "TIMEOUT"}, {})
CLOSE = "close"  # the connection closed before any reply


def slow(seconds, step=None):
    return ("slow", seconds, step)


def trickle(per_byte):
    """A 200 whose body is sent a byte at a time, per_byte seconds apart (each read well within a timeout)."""
    return ("trickle", per_byte)


class Stub:
    """A scripted HTTP server: request i gets script[i] (the last one repeats); .seen: (monotonic time, path, body)."""

    def __init__(self, *script):
        self.script, self.seen, lock, stub = list(script), [], threading.Lock(), self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                with lock:
                    step = stub.script[min(len(stub.seen), len(stub.script) - 1)]
                    stub.seen.append((time.monotonic(), self.path, body))
                if isinstance(step, tuple) and step[0] == "slow":
                    time.sleep(step[1])
                    step = step[2]
                per_byte = None
                if isinstance(step, tuple) and step[0] == "trickle":
                    per_byte, step = step[1], None
                if step == CLOSE:
                    self.close_connection = True
                    return
                status, payload, headers = step or (200, None, {})
                if payload is None:  # the answers to the questions sent
                    payload = {"model": "m", "usage": {}, "answers": {
                        k: {"type": "noul", "noul": 0.9} for k in (body or {}).get("questions", {})}}
                data = json.dumps(payload).encode()
                if headers.get("Content-Encoding") == "gzip":
                    data = gzip.compress(data)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                if per_byte is None:
                    self.wfile.write(data)
                    return
                for i in range(len(data)):
                    self.wfile.write(data[i:i + 1])
                    self.wfile.flush()
                    time.sleep(per_byte)

            do_GET = do_POST

            def log_message(self, *_):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads, block_on_close = True, False

            def handle_error(self, *_):  # a slow reply to a client that left: a broken pipe nobody reads
                pass

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    def gaps(self):
        return [b[0] - a[0] for a, b in zip(self.seen, self.seen[1:])]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def stub():
    made = []

    def make(*script):
        made.append(Stub(*script))
        return made[-1]
    yield make
    for s in made:
        s.close()


@pytest.fixture
def waits(monkeypatch):
    """The waits between attempts, recorded instead of slept."""
    seen = []
    monkeypatch.setattr(C, "_pause", seen.append)

    async def apause(s):
        seen.append(s)
    monkeypatch.setattr(C, "_apause", apause)
    return seen


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


OK = (200, None, {})


# the defaults: as before

def test_the_defaults_are_those_of_before(stub, waits):
    b = Basal()
    assert b.retries == 0 and b.backoff == 0.5 and b.fail_open is None and b.http.timeout == httpx.Timeout(60)
    s = stub(OVERLOADED, OK)
    with pytest.raises(C.NotReady) as e:
        Basal(s.url).yes_no("s", "Late?")
    assert len(s.seen) == 1 and waits == [] and e.value.retry_after == 1.0  # no retry, no wait
    s = stub(CLOSE, OK)
    with pytest.raises(httpx.RemoteProtocolError):  # httpx's own error, as before
        Basal(s.url).yes_no("s", "Late?")
    assert len(s.seen) == 1


# retries

@pytest.mark.parametrize("failure", [OVERLOADED, TIMEOUT, (502, {"error": "bad gateway"}, {}),
                                     (429, {"error": "slow down"}, {}), CLOSE],
                         ids=["503", "504", "502", "429", "closed"])
def test_a_retryable_failure_is_retried(stub, waits, failure):
    s = stub(failure, OK)
    b = Basal(s.url, retries=2, backoff=0.2)
    a = b.yes_no("s", "Late?")
    assert a["type"] == "noul" and a["noul"] == a["confidence"] == 0.9
    assert len(s.seen) == 2 and s.seen[0][2] == s.seen[1][2] and len(waits) == 1  # the same request again
    after = 1.0 if failure is OVERLOADED else 0.0  # its Retry-After
    assert after + 0.1 <= waits[0] <= after + 0.2


@pytest.mark.parametrize("status,cls", [(500, C.ServerError), (422, C.InvalidRequest), (401, C.AuthError),
                                        (404, C.ServerError)])
def test_other_failures_are_not_retried(stub, waits, status, cls):
    s = stub((status, {"error": f"status {status}"}, {}), OK)
    with pytest.raises(cls):
        Basal(s.url, retries=3).yes_no("s", "Late?")
    assert len(s.seen) == 1 and waits == []


def test_retries_end_with_the_last_error(stub, waits):
    s = stub(TIMEOUT)
    with pytest.raises(C.ServerError) as e:
        Basal(s.url, retries=2).yes_no("s", "Late?")
    assert e.value.status == 504 and len(s.seen) == 3 and len(waits) == 2
    url = closed_port()
    with pytest.raises(httpx.ConnectError):
        Basal(url, retries=2, backoff=0).health()
    assert len(waits) == 4  # three attempts, two waits


def test_the_backoff_doubles_with_jitter(stub, waits):
    s = stub((502, {"error": "x"}, {}), (502, {"error": "x"}, {}), (502, {"error": "x"}, {}), OK)
    Basal(s.url, retries=3, backoff=1.0).yes_no("s", "Late?")
    assert len(s.seen) == 4 and len(waits) == 3
    for n, w in enumerate(waits):  # at random between half and all of backoff x 2^n
        assert 2 ** n / 2 <= w <= 2 ** n, (n, w)
    random.seed(0)
    first = [C._wait(0, 1.0) for _ in range(200)]  # clients that failed together come back at different times
    assert min(first) < 0.6 and max(first) > 0.9 and len(set(first)) == 200
    assert C._wait(100, 1.0) <= C.MAX_WAIT and C._wait(5000, 1.0) <= C.MAX_WAIT  # capped, no overflow
    assert C._wait(0, 0.0) == 0.0 and C._wait(3, 0.0, retry_after=2.0) == 2.0


def test_the_wait_honours_retry_after(stub):
    s = stub(OVERLOADED, OK)  # Retry-After: 1, really waited
    t = time.monotonic()
    Basal(s.url, retries=1, backoff=0).yes_no("s", "Late?")
    assert len(s.seen) == 2 and s.gaps()[0] >= 0.95 and time.monotonic() - t < 10


def test_a_retry_after_longer_than_max_wait_ends_the_retries(stub, waits):
    s = stub((503, {"error": "maintenance"}, {"Retry-After": "3600"}), OK)
    with pytest.raises(C.ServerError) as e:
        Basal(s.url, retries=3).yes_no("s", "Late?")
    assert e.value.status == 503 and e.value.retry_after == 3600.0 and len(s.seen) == 1 and waits == []


@pytest.mark.parametrize("value,seconds", [("1", 1.0), (" 2 ", 2.0), ("0", 0.0), ("-5", 0.0), ("1.5", 1.5),
                                           ("soon", None), ("nan", None), ("inf", None), ("", None)])
def test_retry_after_seconds(value, seconds):
    r = httpx.Response(503, headers={"Retry-After": value} if value else {})
    assert C._retry_after(r) == seconds


def test_retry_after_as_an_http_date():
    later = email.utils.formatdate(time.time() + 30, usegmt=True)
    assert 25 <= C._retry_after(httpx.Response(503, headers={"Retry-After": later})) <= 30
    earlier = email.utils.formatdate(time.time() - 30, usegmt=True)
    assert C._retry_after(httpx.Response(503, headers={"Retry-After": earlier})) == 0.0
    no_zone = email.utils.formatdate(time.time() + 30)  # "... -0000"
    assert no_zone.endswith("-0000")
    assert 25 <= C._retry_after(httpx.Response(503, headers={"Retry-After": no_zone})) <= 30  # read as UTC


def test_retryable():
    assert C.retryable(C.NotReady(503, "x")) and C.retryable(C.ServerError(504, "x"))
    assert C.retryable(httpx.ConnectError("refused")) and C.retryable(httpx.ReadTimeout("late"))
    assert not C.retryable(C.ServerError(500, "x")) and not C.retryable(C.InvalidRequest(422, "x"))
    assert not C.retryable(httpx.UnsupportedProtocol("ftp")) and not C.retryable(ValueError("x"))
    assert C.ServerError(429, "x").retryable and not C.AuthError(401, "x").retryable


@pytest.mark.parametrize("kw", [{"retries": -1}, {"retries": 1.5}, {"retries": True}, {"backoff": -1},
                                {"backoff": float("nan")}, {"backoff": "1"}])
def test_retries_and_backoff_are_checked(kw):
    for cls in (Basal, AsyncBasal):
        with pytest.raises(ValueError, match=next(iter(kw))):
            cls("http://basal", **kw)


# a call's own timeout

def test_a_call_timeout_overrides_the_client_timeout(stub):
    s = stub(slow(2.0, OK))
    t = time.monotonic()
    with pytest.raises(httpx.ReadTimeout):
        Basal(s.url).yes_no("s", "Late?", timeout=0.2)  # the client's 60 s does not apply
    assert time.monotonic() - t < 1.5
    s = stub(slow(0.5, OK))
    b = Basal(s.url, timeout=0.1)
    assert b.yes_no("s", "Late?", timeout=5)["noul"] == 0.9  # longer than the client's
    with pytest.raises(httpx.ReadTimeout):
        b.yes_no("s", "Late?")  # the client's again
    s = stub(slow(2.0, OK))
    with pytest.raises(httpx.ReadTimeout):
        Basal(s.url).health(timeout=0.2)
    s = stub(slow(2.0, OK))
    with pytest.raises(httpx.ReadTimeout):
        Basal(s.url).request({"state": "s", "questions": {}}, timeout=httpx.Timeout(0.2))


def test_a_timed_out_attempt_ends_with_its_connection(stub, waits):
    """An attempt past its deadline ends: its thread closes the reply at the next chunk, so no attempt thread and no
    active pool connection is left after the timeout and its retries (they kept receiving the reply, each holding a
    connection, while the retries took more), and the caller's deadline stays that of each attempt."""
    s = stub(trickle(0.05))  # about 3.5 s a reply: far longer than the attempts and the wait below
    b = Basal(s.url, timeout=0.1, retries=2, backoff=0)
    t = time.monotonic()
    # the attempt has two limits of the same length: the client's own deadline ("no answer in 0.1 s") and httpx's read
    # timeout ("timed out"); which one fires first depends on the machine (httpx's on GitHub's macOS runner), and either
    # ends the attempt: what this test checks is that its thread and connection end with it
    with pytest.raises(httpx.ReadTimeout, match=r"no answer in 0\.1 s|timed out"):
        b.yes_no("s", "Late?")
    took = time.monotonic() - t
    assert len(s.seen) == 3 and 0.3 <= took < 0.9 and len(waits) == 2

    def attempts():
        return [x for x in threading.enumerate() if x.name == "basal-attempt"]
    end = time.monotonic() + 1.0
    while attempts() and time.monotonic() < end:
        time.sleep(0.02)
    assert attempts() == []
    assert [str(c) for c in b.http._transport._pool.connections if "ACTIVE" in str(c)] == []
    b.close()


def test_a_reply_read_within_the_deadline_is_decoded_as_httpx_decodes_it(stub):
    """The attempt reads the reply's bytes as they come and builds the reply from them: a gzip body is decoded."""
    s = stub((200, None, {"Content-Encoding": "gzip"}))
    assert Basal(s.url, timeout=5).yes_no("s", "Late?")["noul"] == 0.9


def test_a_timeout_bounds_the_whole_attempt(stub):
    """timeout is what an attempt may take in all, from connecting to the reply's last byte, as in the TypeScript
    client: a reply sent a byte at a time (each read well within the timeout) ends at it, the call's and the client's
    alike. httpx's own timeouts bound each read only, so such a reply took as long as the server liked. An
    httpx.Timeout keeps httpx's limits per operation."""
    s = stub(trickle(0.02))  # a body of about 70 bytes: about 1.4 s in all
    for call in (lambda: Basal(s.url).yes_no("s", "Late?", timeout=0.2), lambda: Basal(s.url, timeout=0.2).yes_no(
            "s", "Late?")):
        t = time.monotonic()
        with pytest.raises(httpx.ReadTimeout, match="no answer in 0.2 s") as e:
            call()
        assert time.monotonic() - t < 1.0 and e.value.request.url.path == "/v1/systemone"

    async def go():
        async with AsyncBasal(s.url) as b:
            t = time.monotonic()
            with pytest.raises(httpx.ReadTimeout, match="no answer in 0.2 s"):
                await b.yes_no("s", "Late?", timeout=0.2)
            return time.monotonic() - t
    assert asyncio.run(go()) < 1.0
    assert Basal(s.url).yes_no("s", "Late?", timeout=10)["noul"] == 0.9  # within the timeout: answered
    t = time.monotonic()
    assert Basal(s.url).yes_no("s", "Late?", timeout=httpx.Timeout(0.2))["noul"] == 0.9  # httpx's: per read
    assert time.monotonic() - t > 1.0


def test_capabilities_takes_a_call_timeout_and_is_retried_as_models_and_health(stub, waits):
    caps = {"endpoints": ["/v1/systemone", "/v1/capabilities"], "questions": {"noul": {}}}
    s = stub(slow(2.0, (200, caps, {})))
    t = time.monotonic()
    with pytest.raises(httpx.ReadTimeout):
        Basal(s.url).capabilities(timeout=0.2)
    assert time.monotonic() - t < 1.5
    s = stub(OVERLOADED, CLOSE, (200, caps, {}))
    assert Basal(s.url, retries=2, backoff=0.2).capabilities() == caps
    assert [x[1] for x in s.seen] == ["/v1/capabilities"] * 3 and len(waits) == 2
    assert 1.1 <= waits[0] <= 1.2  # after Retry-After: 1
    s = stub(TIMEOUT, (200, caps, {}))

    async def go():
        async with AsyncBasal(s.url, retries=1, backoff=0) as b:
            return await b.capabilities(timeout=5)
    assert asyncio.run(go()) == caps and len(s.seen) == 2
    s = stub(TIMEOUT)
    with pytest.raises(C.ServerError):  # not a decision: no fail-open
        Basal(s.url, fail_open=lambda e, q: {}).capabilities()


def test_a_timed_out_attempt_is_retried(stub, waits):
    s = stub(slow(1.0, OK), OK)
    assert Basal(s.url, retries=1).decide("s", {"late": C.yes_no("Late?")}, timeout=0.2)["late"]["noul"] == 0.9
    assert len(s.seen) == 2 and len(waits) == 1


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), "5", True])
def test_a_call_timeout_is_checked_before_any_request(stub, timeout):
    s = stub(OK)
    with pytest.raises(ValueError, match="timeout"):
        Basal(s.url).yes_no("s", "Late?", timeout=timeout)
    assert s.seen == []


def test_the_async_client_takes_a_call_timeout_and_retries(stub, waits):
    s = stub(slow(2.0, OK))
    fast = stub(CLOSE, OVERLOADED, OK)

    async def go():
        async with AsyncBasal(s.url) as b:
            with pytest.raises(httpx.ReadTimeout):
                await b.yes_no("s", "Late?", timeout=0.2)
        async with AsyncBasal(fast.url, retries=2, backoff=0.2) as b:
            return await b.choice("s", "Which?", ["a", "b"])
    assert asyncio.run(go())["noul"] == 0.9
    assert len(fast.seen) == 3 and len(waits) == 2 and 1.1 <= waits[1] <= 1.4  # the second one after Retry-After: 1


# fail_open

def test_fail_open_answers_once_the_retries_are_spent(stub, waits):
    s = stub(OVERLOADED)
    calls = []

    def fail_open(error, questions):
        calls.append((error, questions))
        return {"q": {"type": "noul", "noul": 0.0}}
    a = Basal(s.url, retries=1, fail_open=fail_open).yes_no("s", "Late?")
    assert a == {"type": "noul", "noul": 0.0, "probabilities": {"true": 0.0, "false": 1.0}, "confidence": 1.0}
    assert len(s.seen) == 2 and len(calls) == 1
    error, questions = calls[0]
    assert isinstance(error, C.NotReady) and error.status == 503
    assert questions == {"q": {"type": "noul", "instructions": "Late?"}}


def test_fail_open_on_no_connection_and_a_reply_without_answers(stub):
    seen = []

    def nothing(error, questions):  # every question unanswered, as a skipped one
        seen.append(type(error))
        return {}
    qs = {"a": C.yes_no("A?"), "b": C.score("B?", ["low", "high"])}
    assert Basal(closed_port(), fail_open=nothing).decide("s", qs) == {"a": None, "b": None}
    s = stub((200, {"model": "m"}, {}))
    assert Basal(s.url, fail_open=nothing).decide("s", qs) == {"a": None, "b": None}
    s = stub(slow(2.0, OK))
    assert Basal(s.url, fail_open=nothing).yes_no("s", "Late?", timeout=0.2) is None
    s = stub((500, {"error": "boom"}, {}))
    assert Basal(s.url, fail_open=nothing).yes_no("s", "Late?") is None
    assert seen == [httpx.ConnectError, C.ServerError, httpx.ReadTimeout, C.ServerError]


@pytest.mark.parametrize("status,cls", [(422, C.InvalidRequest), (401, C.AuthError), (403, C.AuthError),
                                        (413, C.ServerError)])
def test_a_request_the_server_refuses_as_it_is_still_raises(stub, status, cls):
    s = stub((status, {"error": "no"}, {}))
    called = []
    with pytest.raises(cls):
        Basal(s.url, fail_open=lambda e, q: called.append(e) or {}).yes_no("s", "Late?")
    assert called == []


def test_a_call_fail_open_overrides_the_clients(stub):
    s = stub(TIMEOUT)
    b = Basal(s.url, fail_open=lambda e, q: {"q": {"type": "noul", "noul": 0.5}})
    assert b.yes_no("s", "Late?")["noul"] == 0.5
    assert b.yes_no("s", "Late?", fail_open=lambda e, q: {"q": {"type": "noul", "noul": 1.0}})["noul"] == 1.0
    with pytest.raises(C.ServerError):
        b.yes_no("s", "Late?", fail_open=False)  # none for this call
    assert Basal(s.url).yes_no("s", "Late?", fail_open=lambda e, q: {}) is None  # a client without one
    with pytest.raises(C.ServerError):
        b.request({"state": "s", "questions": {}})  # the whole response: no answers to make up
    with pytest.raises(C.ServerError):
        b.health()


def test_fail_open_reaches_presets_guard_and_route(stub):
    s = stub(TIMEOUT)
    seen = []

    def open_(error, questions):
        seen.append(sorted(questions))
        return {}
    b = Basal(s.url, fail_open=open_)
    assert set(b.preset("Hello", "triage", lang="en")) == set(seen[0]) and all(
        v is None for v in b.preset("Hello", "triage", lang="en").values())
    assert b.guard("Hello", lang="en")["action"] == "review"  # unanswered checks: a person looks
    assert b.route("Hello", lang="en")["route"] == "human"
    assert len(seen) == 4


def test_fail_open_must_be_a_function_that_returns_answers(stub):
    with pytest.raises(TypeError, match="fail_open"):
        Basal("http://basal", fail_open={"q": None})
    s = stub(TIMEOUT)
    with pytest.raises(TypeError, match="answers by question name") as e:
        Basal(s.url, fail_open=lambda e, q: None).yes_no("s", "Late?")
    assert isinstance(e.value.__cause__, C.ServerError)
    with pytest.raises(TypeError, match="fail_open"):
        Basal(s.url).yes_no("s", "Late?", fail_open="pass")


def test_the_async_client_fails_open_with_a_coroutine_function(stub):
    s = stub(OVERLOADED)

    async def fail_open(error, questions):
        await asyncio.sleep(0)
        return {k: {"type": "noul", "noul": 0.25} for k in questions}

    async def go():
        async with AsyncBasal(s.url, fail_open=fail_open) as b:
            plain = await b.yes_no("s", "Late?", fail_open=lambda e, q: {"q": None})
            return await b.decide("s", {"x": C.yes_no("X?")}), plain
    answers, plain = asyncio.run(go())
    assert answers["x"]["noul"] == 0.25 and answers["x"]["confidence"] == 0.75 and plain is None

