"""basal_sdk's retries and fail-open through basal-serve's app (the client's own tests, against stub servers, are
clients/python/tests/test_client_retries.py): its 503 OVERLOADED is retried after its Retry-After, its 504 TIMEOUT
is retried, and an OVERLOADED fails open once the retries are spent."""
import asyncio

import httpx

from basal import client as C
from basal.client import AsyncBasal
from tests.test_http_status import BODY, AppServer, Engine


def _through_app(srv, eng, call, monkeypatch, **kw):
    """call(b) while a first request (sent without the client) holds the engine; the client's first wait lets that
    request finish, so the retry finds the server free. -> (call's result, the waits)."""
    waits = []

    async def go():
        from basal.server import http_app
        worker = asyncio.get_running_loop().create_task(srv.worker())
        transport = httpx.ASGITransport(app=http_app(srv, "fast"))
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://basal", timeout=30) as http:
                eng.go.clear()
                held = asyncio.create_task(http.post("/v1/systemone", json=BODY))
                while not eng.entered.is_set():
                    await asyncio.sleep(0.01)

                async def apause(seconds):
                    waits.append(seconds)
                    eng.go.set()
                    await held
                monkeypatch.setattr(C, "_apause", apause)
                answer = await call(AsyncBasal("http://basal", http=http, **kw))
                eng.go.set()
                await held
                return answer
        finally:
            worker.cancel()
    return asyncio.run(go()), waits


def test_basal_serve_overloaded_is_retried_after_its_retry_after(monkeypatch):
    eng = Engine()
    srv = AppServer(eng)
    srv.max_requests = 1
    answer, waits = _through_app(srv, eng, lambda b: b.choice("s", "Which?", {"a": "A", "b": "B"}), monkeypatch,
                                 retries=2, backoff=0.1)
    assert answer["type"] == "choice" and set(answer["probabilities"]) == {"a", "b"}
    assert len(waits) == 1 and 1.05 <= waits[0] <= 1.1  # Retry-After: 1, plus the jittered backoff


def test_basal_serve_timeout_is_retried(monkeypatch):
    eng = Engine()
    srv = AppServer(eng)
    srv.request_timeout, srv.max_batch = 0.3, 1
    answer, waits = _through_app(srv, eng, lambda b: b.yes_no("queued", "Late?"), monkeypatch, retries=1,
                                 backoff=0.1)
    assert answer["type"] == "noul" and len(waits) == 1 and 0.05 <= waits[0] <= 0.1  # no Retry-After with a 504


def test_basal_serve_overloaded_fails_open(monkeypatch):
    eng = Engine()
    srv = AppServer(eng)
    srv.max_requests = 1
    seen = []

    def fail_open(error, questions):
        seen.append((error.status, error.retry_after, str(error)))
        return {}
    answer, waits = _through_app(srv, eng, lambda b: b.yes_no("s", "Late?"), monkeypatch, fail_open=fail_open)
    assert answer is None and waits == [] and seen[0][:2] == (503, 1.0) and "--max-requests 1" in seen[0][2]
