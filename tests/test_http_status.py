"""basal-serve's status codes and load (#22): an invalid request answers 422, the GPU out of memory 503 and any other
server error 500, all with {"error": ...}; GET /health counts the requests in flight as running and queued. Through
the app of basal-serve (http_app) with its batching worker and a stub engine."""
import asyncio
import hashlib
import json
import threading
import time

import httpx
import pytest
import torch

from basal.auth import ApiKeys, protect, request_ids
from basal.prompt import RequestError
from basal.server import http_app, http_status, out_of_memory
from tests.test_server import FakeServer

Q = {"type": "choice", "instructions": "Which?", "criteria": {"a": "Alpha", "b": "Beta"}}
BODY = {"state": "Invoice 1240 PLN.", "questions": {"q": Q}}


class Engine:
    """run_shared of a backend: equal probabilities, an exception to raise, or a wait for `go` (a request in flight)."""
    policies = {}

    def __init__(self, error=None):
        self.error, self.entered, self.go = error, threading.Event(), threading.Event()
        self.go.set()

    def run_shared(self, groups, policy=None):
        self.entered.set()
        self.go.wait(10)
        if self.error is not None:
            raise self.error
        return [[[1 / len(x)] * len(x) for x in g[1]] for g in groups]


class AppServer(FakeServer):
    def __init__(self, engine):
        super().__init__([0.5, 0.5])
        self.backend, self.max_batch, self.wait, self.long_tokens = engine, 8, 0.0, None
        self.context, self.overflow, self.trunc_head = (8192, "model context"), "refuse", 1 / 3
        self.cal, self.cal_mismatch, self.temps, self.fmt, self.orders = {}, None, {}, 1, 2
        self.queue = asyncio.Queue()


async def on_app(srv, fn, decorate=None):
    worker = asyncio.get_running_loop().create_task(srv.worker())
    try:
        app = http_app(srv, "fast")
        transport = httpx.ASGITransport(app=decorate(app) if decorate else app)
        async with httpx.AsyncClient(transport=transport, base_url="http://basal") as c:
            return await fn(c)
    finally:
        worker.cancel()


def post(srv, body=None, content=None, decorate=None):
    async def go(c):
        return await (c.post("/v1/systemone", content=content) if content is not None
                      else c.post("/v1/systemone", json=body))
    return asyncio.run(on_app(srv, go, decorate))


def test_models_endpoint_reports_context_and_hides_mismatched_certification():
    srv = AppServer(Engine())
    srv.cal = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.9}}}}}

    async def go(c):
        return await c.get("/v1/models")

    response = asyncio.run(on_app(srv, go))
    entry = response.json()["models"][0]
    assert entry["certified"] == {"0.05": {"choice": 0.9}}
    assert entry["context"] == {"limit": 8192, "overflow": "refuse", "truncate_head": 1 / 3}
    srv.cal_mismatch = "wrong model"
    response = asyncio.run(on_app(srv, go))
    assert "certified" not in response.json()["models"][0]


def test_models_endpoint_reports_the_bucket_temperatures():
    srv = AppServer(Engine())
    srv.cal = {"temperature_per_prim": {"choice": 1.0}, "temperature_per_bucket": {"choice": {"2-10": 2.0}}}

    async def go(c):
        return await c.get("/v1/models")

    entry = asyncio.run(on_app(srv, go)).json()["models"][0]
    assert entry["temperature_per_bucket"] == {"choice": {"2-10": 2.0}}


@pytest.mark.parametrize("body,content,message", [
    (None, b"{not json", "not valid JSON"),
    (["a list"], None, "must be a JSON object"),
    ({"state": "s"}, None, "missing field 'questions'"),
    ({"state": "s", "questions": {"q": "Which?"}}, None, "question object"),
    ({"state": "s", "questions": {}}, None, "at least one question"),
    ({"state": "s", "questions": {"q": dict(Q, criteria={"a": "Alpha"})}}, None, "1 options"),
    ({"state": "s", "questions": {"q": dict(Q, option_keys="maybe")}}, None, "option_keys"),
    ({"state": "s", "questions": {"q": dict(Q, type="act", costs={"defer": 1})}}, None, "missing field 'wrong'"),
    ({"state": "s", "questions": {"q": dict(Q, type="act", costs={"wrong": 1, "defer": .1},
                                             max_error="low")}}, None, "max_error must be a number"),
    ({"state": "s", "questions": {"q": dict(Q, type="multi", min="one")}}, None, "min must convert to an integer"),
    ({"state": "s", "questions": {"q": dict(Q, type="multi", max="one")}}, None, "max must convert to an integer"),
    ({"state": "s", "questions": {"q": dict(Q, type="multi", threshold="high")}}, None, "could not convert"),
    ({"state": "s", "questions": {"q": {"type": "tool", "tools": [{"type": "web"}]}}}, None, "function tools only"),
    ({"state": "s", "questions": {"q": dict(Q, type="chioce")}}, None, "unknown type 'chioce'"),
    ({"state": "s", "questions": {"q": Q}, "lang": "de"}, None, "lang must be"),
    (None, b'{"state": "s", "questions": {"q": {"type": "choice", "criteria": [NaN, "b"]}}}', "finite number"),
    (None, b'{"state": "s", "questions": {"q": {"type": "multi", "criteria": ["a", 1e999]}}}', "finite number"),
    (None, b'{"state": "s", "questions": {"q": {"type": "act", "criteria": [-Infinity, "b"], '
           b'"costs": {"wrong": 1}}}}', "finite number"),
    # two list keys that are one key of the answer: written as one JSON key twice, or merged without a word
    ({"state": "s", "questions": {"q": {"type": "choice", "criteria": [1, "1"]}}}, None, 'keys 1 and "1" are one key'),
    # an object or a list as an option key: "unhashable type" (HTTP 500) before
    ({"state": "s", "questions": {"q": {"type": "choice", "criteria": [{}, "a"]}}}, None, "not an object or a list"),
    ({"state": "s", "questions": {"q": {"type": "multi", "criteria": [["x"], "a"]}}}, None, "not an object or a list"),
    ({"state": "s", "questions": {"q": {"type": "choice", "criteria": [True, 1, "b"]}}}, None, "keys true and 1 are"),
    ({"state": "s", "questions": {"q": {"type": "choice", "criteria": ["a", "a", "b"]}}}, None, 'keys "a" and "a"'),
    ({"state": "s", "questions": {"q": {"type": "multi", "criteria": [1.0, "1.0", "c"]}}}, None, "own key"),
    ({"state": "s", "questions": {"q": {"type": "act", "criteria": ["y", "y", "n"],
                                        "costs": {"wrong": 1}}}}, None, "own key"),
    # a string as a score's levels was one level per character
    ({"state": "s", "questions": {"q": {"type": "score", "criteria": "abc"}}}, None, "levels of a score question"),
    ({"state": "s", "questions": {"q": {"type": "score", "levels": 5}}}, None, "levels of a score question"),
])
def test_invalid_requests_answer_422(body, content, message):
    srv = AppServer(Engine())
    r = post(srv, body, content)
    error = r.json()
    assert r.status_code == 422 and message in error["error"]
    assert error["code"] == "INVALID_REQUEST"
    assert error["detail"] == [{"loc": ["body"], "msg": error["error"], "type": "value_error"}]
    assert not srv.backend.entered.is_set()
    assert srv.load() == {"running": 0, "queued": 0}


@pytest.mark.parametrize("error,status,code", [
    (RuntimeError("engine failed"), 500, "INTERNAL_ERROR"),
    (KeyError("layer"), 500, "INTERNAL_ERROR"),  # a bug in the engine is the server's error, not the request's
    (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"), 503, "OUT_OF_MEMORY"),
    (RuntimeError("MPS backend out of memory (MPS allocated: 20 GB)"), 503, "OUT_OF_MEMORY"),
    (RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory "
                  "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"), 503, "OUT_OF_MEMORY"),
])
def test_server_errors_answer_500_and_out_of_memory_503(error, status, code):
    """Neither reply carries the error's text: a server error's can hold local paths, and the driver's out-of-memory
    message names the card's capacity and use (the log has both)."""
    srv = AppServer(Engine(error))
    r = post(srv, BODY)
    text = ("internal server error: the server's log has its cause" if status == 500 else
            "out of GPU memory: retry later, or send a shorter request or fewer questions; the server's log has the "
            "details")
    assert r.status_code == status and r.json() == {"error": text, "code": code}
    assert srv.load() == {"running": 0, "queued": 0}


def test_an_error_before_the_engine_call_fails_its_request_and_frees_the_slot():
    """An error in an engine call's bookkeeping before the call (Server.started) left the call's requests waiting
    forever and its engine slot taken: the request now gets the error and the next request is answered."""
    srv = AppServer(Engine())
    real, failed = srv.started, []

    def started(entries):
        if not failed:
            failed.append(True)
            raise RuntimeError("bookkeeping failed")
        return real(entries)
    srv.started = started

    async def go(c):
        first = await asyncio.wait_for(c.post("/v1/systemone", json=BODY), 10)
        return first, await asyncio.wait_for(c.post("/v1/systemone", json=BODY), 10)
    first, second = asyncio.run(on_app(srv, go))
    assert first.status_code == 500 and second.status_code == 200
    assert srv.load() == {"running": 0, "queued": 0}


class Faulty(Engine):
    """An engine bug deep in run_shared: a TypeError, as a server error that showed only its one line was."""

    def run_shared(self, groups, policy=None):
        return _engine_bug()


def _engine_bug():
    return 1 + "layer"


DECISION = {"model": "basal", "input": "Invoice 1240 PLN.",
            "questions": [{"type": "predicate", "name": "paid", "instructions": "Is it paid?"}]}


@pytest.mark.parametrize("path,body,status", [("/v1/systemone", BODY, 500), ("/v1/decisions", DECISION, 500)])
def test_a_server_error_logs_its_traceback_but_answers_without_it(capsys, path, body, status):
    """A 500 prints the traceback on stderr, so its cause shows (the line "request failed: TypeError" alone did not
    say where), with the request id; the reply carries neither the traceback nor the error's text (local paths,
    driver messages), but the request id to find them in the log."""
    async def go(c):
        return await c.post(path, json=body, headers={"x-request-id": "req-500"})

    r = asyncio.run(on_app(AppServer(Faulty()), go, request_ids))
    err = capsys.readouterr().err
    assert r.status_code == status and "unsupported operand" not in r.text and "request id req-500" in r.text
    assert "Traceback" not in r.text and "_engine_bug" not in r.text
    assert "basal: request failed (req-500): TypeError: unsupported operand" in err
    assert "Traceback (most recent call last)" in err and "in _engine_bug" in err and 'return 1 + "layer"' in err


@pytest.mark.parametrize("error,body", [
    (None, {"state": "s", "questions": {"q": dict(Q, type="chioce")}}),  # 422: the client's error
    (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"), BODY),  # 503: a retry may succeed
])
def test_a_client_error_or_out_of_memory_logs_one_line(capsys, error, body):
    r = post(AppServer(Engine(error)), body)
    err = capsys.readouterr().err
    assert r.status_code in (422, 503) and err.count("basal: request failed:") == 1 and "Traceback" not in err


def test_failed_request_lines_other_than_server_errors_are_throttled(capsys, monkeypatch):
    """A client that sends invalid requests in a loop printed one stderr line each: at most LOG_BURST of them are
    printed per LOG_WINDOW_S, the rest counted and the count printed once the window is over. Every server error is
    printed, with its traceback."""
    from basal import server as S
    monkeypatch.setattr(S, "LOG_BURST", 3)
    clock = [1000.0]

    class Clock:  # (server.py's time module, with a clock of the test's: the event loop keeps the real one)
        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            return clock[0]
    monkeypatch.setattr(S, "time", Clock())
    srv = AppServer(Faulty())
    bad = {"state": "s", "questions": {"q": dict(Q, type="chioce")}}

    async def go(c):
        for _ in range(5):
            assert (await c.post("/v1/systemone", json=bad)).status_code == 422
        assert (await c.post("/v1/systemone", json=BODY)).status_code == 500  # (a server error: always printed)
        clock[0] += S.LOG_WINDOW_S
        assert (await c.post("/v1/systemone", json=bad)).status_code == 422
    asyncio.run(on_app(srv, go))
    err = capsys.readouterr().err
    assert err.count("basal: request failed: RequestError") == 4 and err.count("request failed: TypeError") == 1
    assert "basal: 2 more failed requests in 10 s were not printed" in err


def test_a_valid_request_answers_200_without_error_fields():
    r = post(AppServer(Engine()), BODY)
    assert r.status_code == 200 and r.json()["answers"]["q"]["choice"] in ("a", "b")
    assert "error" not in r.json() and "code" not in r.json()


def test_request_ids_preserve_unprotected_response_bytes():
    async def endpoint(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"ok":true}'})

    async def go():
        app = request_ids(protect(endpoint, None))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://basal") as c:
            return await c.get("/")

    decorated = asyncio.run(go())
    assert decorated.content == b'{"ok":true}'
    assert decorated.headers["x-request-id"].startswith("req_")
    supplied = asyncio.run(on_app(AppServer(Engine()), lambda c: c.get("/health", headers={"X-Request-Id": "trace-1"}),
                                  decorate=lambda app: request_ids(protect(app, None))))
    assert supplied.headers["x-request-id"] == "trace-1"


def test_api_keys_protect_api_but_not_health(tmp_path):
    secret = "key-123"
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "test", "sha256": hashlib.sha256(secret.encode()).hexdigest()}]}))
    decorate = lambda app: request_ids(protect(app, ApiKeys(path)))

    async def go(c):
        return (await c.post("/v1/systemone", json=BODY),
                await c.post("/v1/systemone", json=BODY, headers={"Authorization": f"Bearer {secret}"}),
                await c.post("/v1/systemone", json=BODY, headers={"X-API-Key": secret}),
                await c.get("/health"))

    unauth, bearer, api_key, health = asyncio.run(on_app(AppServer(Engine()), go, decorate))
    assert unauth.status_code == 401
    assert unauth.json() == {"error": "missing or invalid API key", "code": "UNAUTHORIZED"}
    assert bearer.status_code == api_key.status_code == 200
    assert health.status_code == 200
    assert all("x-request-id" in response.headers for response in (unauth, bearer, api_key, health))


def test_cors_preflight_is_limited_to_configured_origins():
    decorate = lambda app: request_ids(protect(app, None, ("https://allowed.example",)))

    async def go(c):
        allowed = await c.options("/v1/systemone", headers={"Origin": "https://allowed.example",
                                                            "Access-Control-Request-Method": "POST"})
        denied = await c.options("/v1/systemone", headers={"Origin": "https://other.example",
                                                           "Access-Control-Request-Method": "POST"})
        return allowed, denied

    allowed, denied = asyncio.run(on_app(AppServer(Engine()), go, decorate))
    assert allowed.headers["access-control-allow-origin"] == "https://allowed.example"
    assert "access-control-allow-origin" not in denied.headers


def test_status_of_errors():
    assert http_status(RequestError("x")) == 422 and http_status(ValueError("x")) == 500
    assert out_of_memory(torch.OutOfMemoryError("x")) and not out_of_memory(RuntimeError("shape mismatch"))


def test_health_counts_running_and_queued_requests():
    """The engine holds the first request (one engine call at a time): it is running and a second one is queued behind
    it; both answered, the server is idle again."""
    engine = Engine()
    engine.go.clear()
    srv = AppServer(engine)

    async def until(cond):
        for _ in range(500):
            if cond():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("timed out")

    async def go(c):
        health = []

        async def load_from_metrics():
            response = await c.get("/metrics")
            assert response.status_code == 200
            values = {line.split(" ", 1)[0]: int(line.split(" ", 1)[1])
                      for line in response.text.splitlines() if line.startswith("basal_requests_")}
            return values["basal_requests_running"], values["basal_requests_waiting"]

        assert (await c.get("/health")).json() == {"status": "ok", "running": 0, "queued": 0, "reading": 0}
        assert await load_from_metrics() == (0, 0)
        first = asyncio.get_running_loop().create_task(c.post("/v1/systemone", json=BODY))
        await until(engine.entered.is_set)
        health.append((await c.get("/health")).json())
        assert await load_from_metrics() == (1, 0)
        second = asyncio.get_running_loop().create_task(c.post("/v1/systemone", json=BODY))
        await until(lambda: srv.in_flight == 2)
        health.append((await c.get("/health")).json())
        assert await load_from_metrics() == (1, 1)
        engine.go.set()
        codes = [(await t).status_code for t in (first, second)]
        health.append((await c.get("/health")).json())
        assert await load_from_metrics() == (0, 0)
        return health, codes

    health, codes = asyncio.run(on_app(srv, go))
    assert codes == [200, 200]
    assert health == [{"status": "ok", "running": 1, "queued": 0, "reading": 0},
                      {"status": "ok", "running": 1, "queued": 1, "reading": 0},
                      {"status": "ok", "running": 0, "queued": 0, "reading": 0}]


@pytest.mark.parametrize("error", [RuntimeError("MPS backend out of memory (MPS allocated: 20 GB)"),
                                   RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory "
                                                "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"),
                                   torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")])
def test_a_request_out_of_gpu_memory_releases_the_cached_blocks_on_mps_too(error, monkeypatch):
    """A request that ran out of GPU memory (503) releases the allocator's cached blocks, so the next requests do not
    run out too. Only torch.OutOfMemoryError did, and only CUDA's cache: on Apple's MPS the error is a RuntimeError
    and torch.cuda.empty_cache does nothing there. Every out-of-memory error (out_of_memory) releases the cache of
    the devices in use."""
    import basal.server as S
    released = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: released.append("mps"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append("cuda"))
    assert S.out_of_memory(error)
    r = post(AppServer(Engine(error)), BODY)
    assert r.status_code == 503 and released == ["cuda", "mps"]
