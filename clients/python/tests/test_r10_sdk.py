"""Regression tests for terminal status body-read timeouts and strict URL validation in Python SDK."""
import asyncio
import json
import socket
import threading
import time

import httpx
import pytest

from basal_sdk import client as C


class _StallServer:
    """Raw TCP loopback HTTP server that can stall before headers, stall after headers, or trickle the body."""

    def __init__(
        self,
        status,
        *,
        body_delay=0.65,
        header_delay=0.0,
        fail_count=100,
        trickle=False,
        extra_headers=None,
    ):
        self.calls = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(32)
        self._sock.settimeout(0.05)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        self._status = status
        self._body_delay = body_delay
        self._header_delay = header_delay
        self._fail_count = fail_count
        self._trickle = trickle
        self._extra_headers = extra_headers or {}
        self._conns = []
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self._conns.append(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            conn.settimeout(1.0)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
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

            with self._lock:
                idx = self.calls
                self.calls += 1

            if idx < self._fail_count:
                if self._header_delay > 0 and self._stop.wait(self._header_delay):
                    return
                extra = "".join(f"{k}: {v}\r\n" for k, v in self._extra_headers.items())
                if self._trickle:
                    payload = b'{"error": "slow error payload"}'
                    hdr = (
                        f"HTTP/1.1 {self._status} Err\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {len(payload)}\r\n"
                        f"{extra}"
                        "Connection: close\r\n\r\n"
                    ).encode("latin1")
                    conn.sendall(hdr)
                    for i in range(len(payload)):
                        if self._stop.wait(0.04):
                            return
                        conn.sendall(payload[i : i + 1])
                else:
                    hdr = (
                        f"HTTP/1.1 {self._status} Err\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: 2\r\n"
                        f"{extra}"
                        "Connection: close\r\n\r\n"
                    ).encode("latin1")
                    conn.sendall(hdr)
                    if self._body_delay > 0 and self._stop.wait(self._body_delay):
                        return
                    conn.sendall(b"{}")
            else:
                req_body = json.loads(rest.decode("utf-8")) if rest else {}
                payload = json.dumps(
                    {
                        "model": "m",
                        "answers": {k: {"type": "noul", "noul": 0.85} for k in req_body.get("questions", {})},
                    }
                ).encode("utf-8")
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
        with self._lock:
            conns = list(self._conns)
        for conn in conns:
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=1.0)


@pytest.mark.parametrize(
    "status,exc_cls",
    [
        (422, C.InvalidRequest),
        (400, C.ServerError),
        (401, C.AuthError),
        (403, C.AuthError),
        (404, C.ServerError),
        (413, C.ServerError),
        (307, C.ServerError),
    ],
)
def test_terminal_status_body_stall_raises_status_error_without_retry_or_fail_open(status, exc_cls):
    """Terminal 3xx/4xx responses whose body stalls past timeout raise the status error with 1 request and no fail_open."""
    extra = {"Location": "http://127.0.0.1:9999/elsewhere"} if 300 <= status < 400 else {}
    srv = _StallServer(status, body_delay=0.65, extra_headers=extra)
    try:
        # 1. Sync Basal (default deadline / _within path)
        opened_sync = []
        with C.Basal(
            srv.url,
            timeout=0.15,
            retries=1,
            backoff=0,
            fail_open=lambda e, q: (opened_sync.append(e), {"q": None})[1],
        ) as b:
            with pytest.raises(exc_cls) as exc:
                b.yes_no("s", "Ok?")
        assert exc.value.status == status
        assert not exc.value.retryable
        assert not C.fails_open(exc.value)
        assert srv.calls == 1
        assert opened_sync == []

        # 2. Async AsyncBasal (default asyncio.wait_for deadline path)
        async def go():
            opened_async = []
            async with C.AsyncBasal(
                srv.url,
                timeout=0.15,
                retries=1,
                backoff=0,
                fail_open=lambda e, q: (opened_async.append(e), {"q": None})[1],
            ) as a:
                with pytest.raises(exc_cls) as aexc:
                    await a.yes_no("s", "Ok?")
            assert aexc.value.status == status
            assert not aexc.value.retryable
            assert not C.fails_open(aexc.value)
            assert opened_async == []

        asyncio.run(go())
        assert srv.calls == 2
    finally:
        srv.close()


@pytest.mark.parametrize("status,exc_cls", [(422, C.InvalidRequest), (401, C.AuthError), (307, C.ServerError)])
def test_terminal_status_body_stall_with_caller_http_client_and_httpx_timeout(status, exc_cls):
    """Caller-supplied httpx clients and httpx.Timeout preserve terminal status when body read times out."""
    srv = _StallServer(status, body_delay=0.65)
    try:
        # 1. Sync Basal with caller-supplied httpx.Client (_read_sync path)
        opened1 = []
        with httpx.Client(timeout=0.15) as http:
            b = C.Basal(
                srv.url,
                http=http,
                retries=1,
                backoff=0,
                fail_open=lambda e, q: (opened1.append(e), {"q": None})[1],
            )
            with pytest.raises(exc_cls) as exc1:
                b.yes_no("s", "Ok?")
        assert exc1.value.status == status
        assert srv.calls == 1
        assert opened1 == []

        # 2. Sync Basal with per-call httpx.Timeout (_read_sync path)
        opened2 = []
        with C.Basal(
            srv.url,
            retries=1,
            backoff=0,
            fail_open=lambda e, q: (opened2.append(e), {"q": None})[1],
        ) as b2:
            with pytest.raises(exc_cls) as exc2:
                b2.yes_no("s", "Ok?", timeout=httpx.Timeout(0.15))
        assert exc2.value.status == status
        assert srv.calls == 2
        assert opened2 == []

        # 3. Async AsyncBasal with caller-supplied httpx.AsyncClient (_read_async without wait_for)
        async def go():
            opened3 = []
            async with httpx.AsyncClient(timeout=0.15) as ahttp:
                a = C.AsyncBasal(
                    srv.url,
                    http=ahttp,
                    retries=1,
                    backoff=0,
                    fail_open=lambda e, q: (opened3.append(e), {"q": None})[1],
                )
                with pytest.raises(exc_cls) as aexc:
                    await a.yes_no("s", "Ok?")
            assert aexc.value.status == status
            assert opened3 == []

        asyncio.run(go())
        assert srv.calls == 3
    finally:
        srv.close()


def test_terminal_status_trickling_body_past_deadline_raises_status_error():
    """A 422 response trickling bytes past the whole-attempt deadline still raises InvalidRequest without retrying."""
    srv = _StallServer(422, trickle=True)
    try:
        opened = []
        t0 = time.monotonic()
        with C.Basal(
            srv.url,
            timeout=0.15,
            retries=1,
            backoff=0,
            fail_open=lambda e, q: (opened.append(e), {"q": None})[1],
        ) as b:
            with pytest.raises(C.InvalidRequest) as exc:
                b.yes_no("s", "Ok?")
        assert time.monotonic() - t0 < 0.8
        assert exc.value.status == 422
        assert srv.calls == 1
        assert opened == []

        async def go():
            opened_a = []
            async with C.AsyncBasal(
                srv.url,
                timeout=0.15,
                retries=1,
                backoff=0,
                fail_open=lambda e, q: (opened_a.append(e), {"q": None})[1],
            ) as a:
                with pytest.raises(C.InvalidRequest) as aexc:
                    await a.yes_no("s", "Ok?")
            assert aexc.value.status == 422
            assert opened_a == []

        asyncio.run(go())
        assert srv.calls == 2
    finally:
        srv.close()


def test_get_endpoints_preserve_terminal_status_on_body_stall():
    """GET endpoints (health, models, capabilities) also preserve terminal 3xx/4xx status on body stall without retry."""
    srv = _StallServer(401, body_delay=0.65)
    try:
        with C.Basal(srv.url, timeout=0.15, retries=1, backoff=0) as b:
            for call in (b.health, b.models, b.capabilities):
                with pytest.raises(C.AuthError) as exc:
                    call()
                assert exc.value.status == 401
        assert srv.calls == 3

        async def go():
            async with C.AsyncBasal(srv.url, timeout=0.15, retries=1, backoff=0) as a:
                for call in (a.health, a.models, a.capabilities):
                    with pytest.raises(C.AuthError) as aexc:
                        await call()
                    assert aexc.value.status == 401

        asyncio.run(go())
        assert srv.calls == 6
    finally:
        srv.close()


def test_async_explicit_cancellation_propagates_during_terminal_body_stall():
    """Explicit caller cancellation propagates asyncio.CancelledError even after terminal 422 headers arrive."""
    srv = _StallServer(422, body_delay=1.5)
    try:
        async def go():
            opened = []
            async with C.AsyncBasal(
                srv.url,
                timeout=5.0,
                retries=1,
                backoff=0,
                fail_open=lambda e, q: (opened.append(e), {"q": None})[1],
            ) as a:
                task = asyncio.create_task(a.yes_no("s", "Ok?"))
                await asyncio.sleep(0.08)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert opened == []

        asyncio.run(go())
        assert srv.calls == 1
    finally:
        srv.close()


def test_pre_header_stall_still_times_out_retries_and_fails_open():
    """A stall before headers arrive (even if the server would later send 422) still times out, retries, and fails open."""
    srv = _StallServer(422, header_delay=0.65, body_delay=0.0)
    try:
        opened_sync = []
        with C.Basal(
            srv.url,
            timeout=0.15,
            retries=1,
            backoff=0,
            fail_open=lambda e, q: (opened_sync.append(e), {"q": None})[1],
        ) as b:
            assert b.yes_no("s", "Ok?") is None
        assert srv.calls == 2
        assert len(opened_sync) == 1 and isinstance(opened_sync[0], httpx.ReadTimeout)

        async def go():
            opened_async = []
            async with C.AsyncBasal(
                srv.url,
                timeout=0.15,
                retries=1,
                backoff=0,
                fail_open=lambda e, q: (opened_async.append(e), {"q": None})[1],
            ) as a:
                assert await a.yes_no("s", "Ok?") is None
            assert len(opened_async) == 1 and isinstance(opened_async[0], httpx.ReadTimeout)

        asyncio.run(go())
        assert srv.calls == 4
    finally:
        srv.close()


@pytest.mark.parametrize("status", [200, 408, 429, 500, 503])
def test_non_terminal_body_stall_still_times_out_retries_and_fails_open(status):
    """Body stalls after 2xx, 408, 429, or 5xx headers still raise ReadTimeout, retry, and trigger fail_open."""
    # Retry succeeds on second attempt (sync + async)
    srv_ok = _StallServer(status, body_delay=0.65, fail_count=1)
    try:
        with C.Basal(srv_ok.url, timeout=0.15, retries=1, backoff=0) as b:
            assert b.yes_no("s", "Ok?")["noul"] == 0.85
        assert srv_ok.calls == 2
    finally:
        srv_ok.close()

    srv_ok_async = _StallServer(status, body_delay=0.65, fail_count=1)
    try:
        async def go_ok():
            async with C.AsyncBasal(srv_ok_async.url, timeout=0.15, retries=1, backoff=0) as a:
                return await a.yes_no("s", "Ok?")

        assert asyncio.run(go_ok())["noul"] == 0.85
        assert srv_ok_async.calls == 2
    finally:
        srv_ok_async.close()

    # Exhausted retries invoke fail_open with ReadTimeout (sync + async)
    srv_fail = _StallServer(status, body_delay=0.65, fail_count=100)
    try:
        opened_sync = []
        with C.Basal(
            srv_fail.url,
            timeout=0.15,
            retries=1,
            backoff=0,
            fail_open=lambda e, q: (opened_sync.append(e), {"q": None})[1],
        ) as b:
            assert b.yes_no("s", "Ok?") is None
        assert srv_fail.calls == 2
        assert len(opened_sync) == 1 and isinstance(opened_sync[0], httpx.ReadTimeout)

        async def go_fail():
            opened_async = []
            async with C.AsyncBasal(
                srv_fail.url,
                timeout=0.15,
                retries=1,
                backoff=0,
                fail_open=lambda e, q: (opened_async.append(e), {"q": None})[1],
            ) as a:
                assert await a.yes_no("s", "Ok?") is None
            assert len(opened_async) == 1 and isinstance(opened_async[0], httpx.ReadTimeout)

        asyncio.run(go_fail())
        assert srv_fail.calls == 4
    finally:
        srv_fail.close()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:99999",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:-1",
        "http://127.0.0.1:abc",
        "http://[::1]:99999",
        "ftp://127.0.0.1:8000",
        "ws://127.0.0.1:8000",
        "file:///etc/passwd",
        "http://",
        "https://",
        "http://:8000",
        "//127.0.0.1:8000",
        "not-a-url",
        "",
        "   ",
        " http://127.0.0.1:8000",
        "http://127.0.0.1:8000 ",
        "http://127.0.0.1:8000\n",
        "http://bad host:8000",
        r"http://127.0.0.1\evil:8000",
        r"http:\127.0.0.1:8000",
    ],
)
def test_check_url_rejects_invalid_ports_schemes_hosts_and_malformed_urls_at_construction(bad_url):
    """Both Basal and AsyncBasal reject invalid ports, non-http(s) schemes, hostless, and malformed URLs eagerly."""
    opened = []
    for cls in (C.Basal, C.AsyncBasal):
        with pytest.raises(ValueError):
            cls(bad_url, retries=2, fail_open=lambda e, q: (opened.append(e), {"q": None})[1])
    assert opened == []


@pytest.mark.parametrize(
    "bad_url",
    [
        "http:/user:SECRET@127.0.0.1:8000",
        r"http:\\user:SECRET@127.0.0.1:8000",
        "user:SECRET@127.0.0.1:8000",
        "http://user:SECRET@127.0.0.1:99999",
        " http://user:SECRET@127.0.0.1:8000",
        "ftp://user:SECRET@127.0.0.1:8000",
        r"http://user:SECRET\127.0.0.1:8000",
    ],
)
def test_check_url_rejects_malformed_credential_urls_without_leaking_secret(bad_url):
    """Malformed, backslashed, or schemeless URLs with credentials fail at construction without echoing the secret."""
    for cls in (C.Basal, C.AsyncBasal):
        with pytest.raises(ValueError) as exc:
            cls(bad_url)
        msg = str(exc.value)
        assert "SECRET" not in msg
        assert "user" not in msg
        assert "@" not in msg
        if "@" in bad_url:
            assert "credentials" in msg


@pytest.mark.parametrize(
    "good_url",
    [
        "http://127.0.0.1:8000",
        "https://basal.example",
        "http://basal",
        "http://basal/",
        "http://[::1]:8000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65535",
        "http://127.0.0.1:8000/prefix/@v1",
    ],
)
def test_check_url_allows_valid_http_and_https_urls(good_url):
    """Valid http(s) URLs, including hostnames without dots, IPv6, valid ports, and '@' in path, remain accepted."""
    with C.Basal(good_url) as b:
        assert b.base == good_url.rstrip("/")

    async def go():
        async with C.AsyncBasal(good_url) as a:
            assert a.base == good_url.rstrip("/")

    asyncio.run(go())
