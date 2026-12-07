"""Regression tests for terminal 3xx/4xx body-read/decoding errors in Python SDK."""
import asyncio
import gzip
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from basal_sdk import client as C


class _GzipStatusServer:
    """Loopback HTTP server replying with a given status and corrupt (or eventually valid) gzip bytes."""

    def __init__(self, status, fail_count=100, extra_headers=None):
        self.calls = 0
        lock = threading.Lock()
        srv = self
        extra_headers = extra_headers or {}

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
                    hdrs = dict(extra_headers)
                else:
                    resp_status = 200
                    payload = {
                        "model": "m",
                        "answers": {k: {"type": "noul", "noul": 0.8} for k in body.get("questions", {})},
                    }
                    data = gzip.compress(json.dumps(payload).encode())
                    hdrs = {}
                self.send_response(resp_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(data)))
                for k, v in hdrs.items():
                    self.send_header(k, v)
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


class _TruncatedBodyServer:
    """Raw TCP server that sends HTTP headers with Content-Length: 1000 and closes early (RemoteProtocolError)."""

    def __init__(self, status, fail_count=100):
        self.calls = 0
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        self._status = status
        self._fail_count = fail_count
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(1.0)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                head, _, rest = buf.partition(b"\r\n\r\n")
                cl = 0
                for line in head.decode("latin1").splitlines()[1:]:
                    if line.lower().startswith("content-length:"):
                        cl = int(line.split(":", 1)[1].strip())
                while len(rest) < cl:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    rest += chunk
                idx = self.calls
                self.calls += 1
                if idx < self._fail_count:
                    resp = (
                        f"HTTP/1.1 {self._status} Err\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: 1000\r\n"
                        "Connection: close\r\n\r\n"
                        '{"err'
                    ).encode("latin1")
                    conn.sendall(resp)
                else:
                    req_body = json.loads(rest.decode("utf-8")) if rest else {}
                    payload = json.dumps({
                        "model": "m",
                        "answers": {k: {"type": "noul", "noul": 0.8} for k in req_body.get("questions", {})},
                    }).encode("utf-8")
                    resp = (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {len(payload)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("latin1") + payload
                    conn.sendall(resp)
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self):
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


class _ReadErrorSyncStream(httpx.SyncByteStream):
    def __iter__(self):
        yield b"{"
        raise httpx.ReadError("connection reset by peer")


class _ReadErrorAsyncStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"{"
        raise httpx.ReadError("connection reset by peer")


class _ReadErrorSyncTransport(httpx.BaseTransport):
    def __init__(self, status):
        self.status = status
        self.calls = 0

    def handle_request(self, request):
        self.calls += 1
        return httpx.Response(self.status, headers={"content-type": "application/json"}, stream=_ReadErrorSyncStream())


class _ReadErrorAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, status):
        self.status = status
        self.calls = 0

    async def handle_async_request(self, request):
        self.calls += 1
        return httpx.Response(self.status, headers={"content-type": "application/json"}, stream=_ReadErrorAsyncStream())


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_3xx_corrupt_gzip_never_retries_or_fails_open(monkeypatch, status):
    """3xx redirects with corrupt gzip raise ServerError(status) with zero retries and zero fail_open."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    srv = _GzipStatusServer(status, extra_headers={"Location": "http://127.0.0.1:9999/elsewhere"})
    try:
        # 1. Sync Basal (_within path)
        opened = []
        with C.Basal(
            srv.url,
            retries=2,
            backoff=0.01,
            fail_open=lambda e, q: (opened.append(e), {"q": None})[1],
        ) as b:
            with pytest.raises(C.ServerError) as exc:
                b.yes_no("s", "Ok?")
        assert exc.value.status == status
        assert not exc.value.retryable
        assert not C.fails_open(exc.value)
        assert srv.calls == 1
        assert opened == []

        # 2. Sync Basal with caller-supplied httpx.Client (_read_sync path)
        opened2 = []
        with httpx.Client() as http:
            b2 = C.Basal(
                srv.url,
                http=http,
                retries=2,
                backoff=0.01,
                fail_open=lambda e, q: (opened2.append(e), {"q": None})[1],
            )
            with pytest.raises(C.ServerError) as exc2:
                b2.yes_no("s", "Ok?")
        assert exc2.value.status == status
        assert srv.calls == 2
        assert opened2 == []

        # 3. Async AsyncBasal (default deadline + caller-supplied AsyncClient)
        async def go():
            opened3 = []
            async with C.AsyncBasal(
                srv.url,
                retries=2,
                backoff=0.01,
                fail_open=lambda e, q: (opened3.append(e), {"q": None})[1],
            ) as a:
                with pytest.raises(C.ServerError) as aexc:
                    await a.yes_no("s", "Ok?")
            assert aexc.value.status == status
            assert opened3 == []

            opened4 = []
            async with httpx.AsyncClient() as ahttp:
                a2 = C.AsyncBasal(
                    srv.url,
                    http=ahttp,
                    retries=2,
                    backoff=0.01,
                    fail_open=lambda e, q: (opened4.append(e), {"q": None})[1],
                )
                with pytest.raises(C.ServerError) as aexc2:
                    await a2.yes_no("s", "Ok?")
            assert aexc2.value.status == status
            assert opened4 == []

        asyncio.run(go())
        assert srv.calls == 4
        assert waits == []
    finally:
        srv.close()


@pytest.mark.parametrize(
    "status,exc_cls",
    [
        (302, C.ServerError),
        (307, C.ServerError),
        (400, C.ServerError),
        (401, C.AuthError),
        (403, C.AuthError),
        (422, C.InvalidRequest),
    ],
)
def test_terminal_3xx_4xx_truncated_body_never_retries_or_fails_open(monkeypatch, status, exc_cls):
    """Truncated body (RemoteProtocolError) after terminal 3xx/4xx headers raises status error without retry/fail_open."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    srv = _TruncatedBodyServer(status)
    try:
        # 1. Sync Basal (_within)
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
        assert srv.calls == 1
        assert opened == []

        # 2. Sync Basal with caller http (_read_sync)
        opened2 = []
        with httpx.Client() as http:
            b2 = C.Basal(
                srv.url,
                http=http,
                retries=2,
                backoff=0.01,
                fail_open=lambda e, q: (opened2.append(e), {"q": None})[1],
            )
            with pytest.raises(exc_cls) as exc2:
                b2.yes_no("s", "Ok?")
        assert exc2.value.status == status
        assert srv.calls == 2
        assert opened2 == []

        # 3. Async AsyncBasal (_read_async)
        async def go():
            opened3 = []
            async with C.AsyncBasal(
                srv.url,
                retries=2,
                backoff=0.01,
                fail_open=lambda e, q: (opened3.append(e), {"q": None})[1],
            ) as a:
                with pytest.raises(exc_cls) as aexc:
                    await a.yes_no("s", "Ok?")
            assert aexc.value.status == status
            assert opened3 == []

        asyncio.run(go())
        assert srv.calls == 3
        assert waits == []
    finally:
        srv.close()


@pytest.mark.parametrize(
    "status,exc_cls",
    [
        (307, C.ServerError),
        (401, C.AuthError),
        (422, C.InvalidRequest),
    ],
)
def test_terminal_3xx_4xx_read_error_never_retries_or_fails_open(monkeypatch, status, exc_cls):
    """ReadError (e.g. TCP reset) during body read on terminal 3xx/4xx raises status error without retry/fail_open."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    # 1. Sync Basal (_within)
    tr1 = _ReadErrorSyncTransport(status)
    opened1 = []
    with C.Basal(
        "http://127.0.0.1:8000",
        transport=tr1,
        retries=2,
        backoff=0.01,
        fail_open=lambda e, q: (opened1.append(e), {"q": None})[1],
    ) as b1:
        with pytest.raises(exc_cls) as exc1:
            b1.yes_no("s", "Ok?")
    assert exc1.value.status == status
    assert tr1.calls == 1
    assert opened1 == []

    # 2. Sync Basal with caller http (_read_sync)
    tr2 = _ReadErrorSyncTransport(status)
    opened2 = []
    with httpx.Client(transport=tr2) as http:
        b2 = C.Basal(
            "http://127.0.0.1:8000",
            http=http,
            retries=2,
            backoff=0.01,
            fail_open=lambda e, q: (opened2.append(e), {"q": None})[1],
        )
        with pytest.raises(exc_cls) as exc2:
            b2.yes_no("s", "Ok?")
    assert exc2.value.status == status
    assert tr2.calls == 1
    assert opened2 == []

    # 3. Async AsyncBasal (_read_async)
    async def go():
        tr3 = _ReadErrorAsyncTransport(status)
        opened3 = []
        async with C.AsyncBasal(
            "http://127.0.0.1:8000",
            transport=tr3,
            retries=2,
            backoff=0.01,
            fail_open=lambda e, q: (opened3.append(e), {"q": None})[1],
        ) as a:
            with pytest.raises(exc_cls) as aexc:
                await a.yes_no("s", "Ok?")
        assert aexc.value.status == status
        assert tr3.calls == 1
        assert opened3 == []

    asyncio.run(go())
    assert waits == []


@pytest.mark.parametrize("status", [200, 408, 429, 500, 503])
def test_non_terminal_truncated_body_still_retries_and_fails_open(monkeypatch, status):
    """Non-terminal statuses (200, 408, 429, 5xx) with truncated body still retry and trigger fail_open."""
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    srv_ok = _TruncatedBodyServer(status, fail_count=1)
    try:
        with C.Basal(srv_ok.url, retries=2, backoff=0.01) as b:
            ans = b.yes_no("s", "Ok?")
        assert ans["noul"] == 0.8
        assert srv_ok.calls == 2
    finally:
        srv_ok.close()

    srv_fail = _TruncatedBodyServer(status, fail_count=100)
    try:
        seen = []
        with C.Basal(
            srv_fail.url,
            retries=1,
            backoff=0.01,
            fail_open=lambda e, q: (seen.append(e), {"q": None})[1],
        ) as b:
            assert b.yes_no("s", "Ok?") is None
        assert len(seen) == 1 and isinstance(seen[0], httpx.RemoteProtocolError)
        assert srv_fail.calls == 2
    finally:
        srv_fail.close()
