"""Regression tests for terminal 4xx status preservation on body-decoding errors and URL credential rejection."""
import asyncio
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from basal_sdk import client as C


class _GzipStatusServer:
    """Loopback HTTP server replying with a given status and corrupt (or eventually valid) gzip bytes."""

    def __init__(self, status, fail_count=100):
        self.calls = 0
        lock = threading.Lock()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n)) if n else {}
                with lock:
                    idx = srv.calls
                    srv.calls += 1
                if idx < fail_count:
                    resp_status = status
                    data = b"damaged-gzip-payload-bytes"
                else:
                    resp_status = 200
                    payload = {
                        "model": "m",
                        "answers": {k: {"type": "noul", "noul": 0.8} for k in body.get("questions", {})},
                    }
                    data = gzip.compress(json.dumps(payload).encode())
                self.send_response(resp_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _reply
            do_GET = _reply

            def log_message(self, *_):
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads, block_on_close = True, False

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.mark.parametrize(
    "status,exc_cls",
    [
        (422, C.InvalidRequest),
        (400, C.ServerError),
        (401, C.AuthError),
        (403, C.AuthError),
        (404, C.ServerError),
        (413, C.ServerError),
    ],
)
def test_terminal_4xx_corrupt_gzip_raises_status_error_without_retry_or_fail_open(monkeypatch, status, exc_cls):
    """A terminal 4xx reply with undecodable gzip body must raise its status error, never retry or fail open."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    # 1. Sync Basal with default deadline (_within path)
    srv = _GzipStatusServer(status)
    try:
        opened = []
        with C.Basal(
            srv.url,
            retries=2,
            backoff=0.01,
            fail_open=lambda e, q: (opened.append(e), {"q": None})[1],
        ) as b:
            with pytest.raises(exc_cls) as exc:
                b.yes_no("s", "Ok?")
        assert exc.value.status == status
        assert not exc.value.retryable
        assert not C.fails_open(exc.value)
        assert srv.calls == 1
        assert waits == []
        assert opened == []
    finally:
        srv.close()

    # 2. Sync Basal with caller-supplied http client (limit=None path)
    srv_http = _GzipStatusServer(status)
    try:
        opened = []
        with httpx.Client() as http:
            b = C.Basal(
                srv_http.url,
                http=http,
                retries=2,
                backoff=0.01,
                fail_open=lambda e, q: (opened.append(e), {"q": None})[1],
            )
            with pytest.raises(exc_cls) as exc:
                b.yes_no("s", "Ok?")
        assert exc.value.status == status
        assert srv_http.calls == 1
        assert waits == []
        assert opened == []
    finally:
        srv_http.close()

    # 3. Async AsyncBasal with both default deadline and caller-supplied AsyncClient
    srv_async = _GzipStatusServer(status)
    srv_async_http = _GzipStatusServer(status)
    try:
        async def go():
            opened_default = []
            async with C.AsyncBasal(
                srv_async.url,
                retries=2,
                backoff=0.01,
                fail_open=lambda e, q: (opened_default.append(e), {"q": None})[1],
            ) as a:
                with pytest.raises(exc_cls) as aexc:
                    await a.yes_no("s", "Ok?")
            assert aexc.value.status == status
            assert srv_async.calls == 1
            assert opened_default == []

            opened_http = []
            async with httpx.AsyncClient() as ahttp:
                a2 = C.AsyncBasal(
                    srv_async_http.url,
                    http=ahttp,
                    retries=2,
                    backoff=0.01,
                    fail_open=lambda e, q: (opened_http.append(e), {"q": None})[1],
                )
                with pytest.raises(exc_cls) as aexc2:
                    await a2.yes_no("s", "Ok?")
            assert aexc2.value.status == status
            assert srv_async_http.calls == 1
            assert opened_http == []

        asyncio.run(go())
        assert waits == []
    finally:
        srv_async.close()
        srv_async_http.close()


def test_get_terminal_4xx_corrupt_gzip_raises_status_error_without_retry(monkeypatch):
    """GET endpoints (e.g. health) also preserve terminal 4xx status on corrupt gzip without retrying."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    srv = _GzipStatusServer(401)
    try:
        with C.Basal(srv.url, retries=2, backoff=0.01) as b:
            with pytest.raises(C.AuthError) as exc:
                b.health()
        assert exc.value.status == 401
        assert srv.calls == 1

        async def go():
            async with C.AsyncBasal(srv.url, retries=2, backoff=0.01) as a:
                with pytest.raises(C.AuthError) as aexc:
                    await a.health()
            assert aexc.value.status == 401

        asyncio.run(go())
        assert srv.calls == 2
        assert waits == []
    finally:
        srv.close()


@pytest.mark.parametrize("status", [200, 408, 429, 500, 503])
def test_non_terminal_status_corrupt_gzip_still_retries_and_fails_open(monkeypatch, status):
    """200, 408, 429, and 5xx with corrupt gzip still raise DecodingError, retry, and trigger fail_open."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    # Retry succeeds on second attempt (sync + async)
    srv_ok = _GzipStatusServer(status, fail_count=1)
    try:
        with C.Basal(srv_ok.url, retries=2, backoff=0.01) as b:
            ans = b.yes_no("s", "Ok?")
        assert ans["noul"] == 0.8
        assert srv_ok.calls == 2
    finally:
        srv_ok.close()

    # Exhausted retries invoke fail_open with DecodingError (sync + async)
    srv_fail = _GzipStatusServer(status, fail_count=100)
    try:
        seen_sync = []
        with C.Basal(
            srv_fail.url,
            retries=1,
            backoff=0.01,
            fail_open=lambda e, q: (seen_sync.append(e), {"q": None})[1],
        ) as b:
            assert b.yes_no("s", "Ok?") is None
        assert len(seen_sync) == 1 and isinstance(seen_sync[0], httpx.DecodingError)
        assert srv_fail.calls == 2

        async def go():
            seen_async = []
            async with C.AsyncBasal(
                srv_fail.url,
                retries=1,
                backoff=0.01,
                fail_open=lambda e, q: (seen_async.append(e), {"q": None})[1],
            ) as a:
                assert await a.yes_no("s", "Ok?") is None
            assert len(seen_async) == 1 and isinstance(seen_async[0], httpx.DecodingError)

        asyncio.run(go())
        assert srv_fail.calls == 4
    finally:
        srv_fail.close()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://user:secret@127.0.0.1:8000",
        "https://user@example.com",
        "http://:secret@127.0.0.1:8000",
        "http://@127.0.0.1:8000",
        "http://user:secret@[::1]:8000",
        "http://user:secret@[::1",
        "//user:secret@127.0.0.1:8000",
    ],
)
def test_client_refuses_embedded_url_credentials_without_echoing(bad_url):
    """Both Basal and AsyncBasal reject URLs with embedded credentials without leaking user or secret."""
    for cls in (C.Basal, C.AsyncBasal):
        with pytest.raises(ValueError, match="credentials") as exc:
            cls(bad_url)
        msg = str(exc.value)
        assert "secret" not in msg
        assert "user" not in msg
        assert "@" not in msg


def test_client_allows_at_sign_in_url_path():
    """An '@' in the URL path (not authority/netloc) is not embedded credentials and stays allowed."""
    for cls in (C.Basal, C.AsyncBasal):
        c = cls("http://127.0.0.1:8000/prefix/@v1")
        assert c.base == "http://127.0.0.1:8000/prefix/@v1"
        if isinstance(c, C.Basal):
            c.close()
        else:
            asyncio.run(c.aclose())
