"""Regression tests for Python SDK wire-key answer matching, DecodingError retry and fail-open,
API key stripping and validation, Retry-After parsing parity, and score-level tie breaking."""
import asyncio
import email.utils
import gzip
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from basal_sdk import client as C, presets


def _echo_wire_transport(drop_keys=()):
    """Transport that reads the JSON wire keys actually sent and answers every key except drop_keys."""
    def handler(request):
        body = json.loads(request.content)
        answers = {
            k: {"type": "noul", "noul": 0.8}
            for k in body["questions"]
            if k not in drop_keys
        }
        return httpx.Response(200, json={"model": "m", "answers": answers})

    return httpx.MockTransport(handler)


class _CorruptGzipServer:
    """Loopback server returning corrupt gzip bytes on the first `fail_count` requests, then valid gzip JSON."""

    def __init__(self, fail_count):
        self.calls = 0
        lock = threading.Lock()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n)) if n else {}
                with lock:
                    idx = srv.calls
                    srv.calls += 1
                if idx < fail_count:
                    data = b"not-valid-gzip-bytes"
                else:
                    payload = {
                        "model": "m",
                        "answers": {k: {"type": "noul", "noul": 0.75} for k in body.get("questions", {})},
                    }
                    data = gzip.compress(json.dumps(payload).encode())
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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


def test_decide_matches_non_string_question_names_by_json_wire_key():
    qs = {0: C.yes_no("Zero?"), 7: C.yes_no("Seven?"), True: C.yes_no("Bool?"), None: C.yes_no("Null?")}
    opened = []
    b = C.Basal(
        "http://basal",
        http=httpx.Client(transport=_echo_wire_transport()),
        fail_open=lambda e, q: (opened.append(e), {})[1],
    )
    ans = b.decide("s", qs)
    assert opened == []
    assert set(ans) == {"0", "7", "true", "null"}
    assert ans["7"]["noul"] == 0.8

    b_missing = C.Basal("http://basal", http=httpx.Client(transport=_echo_wire_transport(drop_keys=("7",))))
    with pytest.raises(C.ServerError) as err:
        b_missing.decide("s", qs)
    assert err.value.status == 200
    assert "7" in str(err.value)

    async def go():
        aopened = []
        async with C.AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=_echo_wire_transport()),
            fail_open=lambda e, q: (aopened.append(e), {})[1],
        ) as a:
            aans = await a.decide("s", qs)
            assert aopened == []
            assert set(aans) == {"0", "7", "true", "null"}
        async with C.AsyncBasal(
            "http://basal",
            http=httpx.AsyncClient(transport=_echo_wire_transport(drop_keys=("null",))),
        ) as a_miss:
            with pytest.raises(C.ServerError) as aerr:
                await a_miss.decide("s", qs)
            assert aerr.value.status == 200
            assert "null" in str(aerr.value)

    asyncio.run(go())


def test_decoding_error_is_retried_and_fails_open(monkeypatch):
    waits = []
    monkeypatch.setattr(C, "_pause", waits.append)

    async def apause(s):
        waits.append(s)

    monkeypatch.setattr(C, "_apause", apause)

    err = httpx.DecodingError("bad gzip")
    assert C.retryable(err)
    assert C.fails_open(err)

    srv_retry = _CorruptGzipServer(fail_count=1)
    try:
        with C.Basal(srv_retry.url, retries=2, backoff=0.01) as b:
            ans = b.yes_no("s", "Ok?")
        assert ans["noul"] == 0.75
        assert srv_retry.calls == 2
        assert len(waits) == 1
    finally:
        srv_retry.close()

    srv_http = _CorruptGzipServer(fail_count=1)
    try:
        with httpx.Client() as http:
            b = C.Basal(srv_http.url, http=http, retries=2, backoff=0.01)
            ans = b.yes_no("s", "Ok?")
        assert ans["noul"] == 0.75
        assert srv_http.calls == 2
    finally:
        srv_http.close()

    srv_fail = _CorruptGzipServer(fail_count=10)
    try:
        with C.Basal(srv_fail.url, retries=1, backoff=0.01) as b:
            with pytest.raises(httpx.DecodingError):
                b.yes_no("s", "Ok?")
        assert srv_fail.calls == 2

        seen = []
        with C.Basal(
            srv_fail.url,
            retries=1,
            backoff=0.01,
            fail_open=lambda e, q: (seen.append(e), {"q": None})[1],
        ) as b_fo:
            assert b_fo.yes_no("s", "Ok?") is None
        assert len(seen) == 1 and isinstance(seen[0], httpx.DecodingError)
    finally:
        srv_fail.close()

    srv_async = _CorruptGzipServer(fail_count=1)
    srv_async_fail = _CorruptGzipServer(fail_count=10)
    try:
        async def go():
            async with C.AsyncBasal(srv_async.url, retries=2, backoff=0.01) as a:
                res = await a.yes_no("s", "Ok?")
                assert res["noul"] == 0.75
            assert srv_async.calls == 2

            aseen = []
            async with C.AsyncBasal(
                srv_async_fail.url,
                retries=1,
                backoff=0.01,
                fail_open=lambda e, q: (aseen.append(e), {"q": None})[1],
            ) as a_fo:
                assert await a_fo.yes_no("s", "Ok?") is None
            assert len(aseen) == 1 and isinstance(aseen[0], httpx.DecodingError)

        asyncio.run(go())
    finally:
        srv_async.close()
        srv_async_fail.close()


def test_api_key_strips_whitespace_and_rejects_control_chars_without_echoing():
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"answers": {}})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    C.Basal("http://basal", http=http, api_key="  secret-ok\r\n").request({"state": "s", "questions": {}})
    C.Basal("http://basal", http=http, api_key="   \n  ").request({"state": "s", "questions": {}})
    assert seen == ["Bearer secret-ok", None]

    async def go():
        aseen = []

        def ahandler(request):
            aseen.append(request.headers.get("authorization"))
            return httpx.Response(200, json={"answers": {}})

        ahttp = httpx.AsyncClient(transport=httpx.MockTransport(ahandler))
        async with C.AsyncBasal("http://basal", http=ahttp, api_key="secret-async\n") as a:
            await a.request({"state": "s", "questions": {}})
        await ahttp.aclose()
        assert aseen == ["Bearer secret-async"]

    asyncio.run(go())

    secret = "tok-super-secret-999"
    for bad in (
        f"{secret}\r\nX-Inject: 1",
        f"{secret}\nnext",
        f"{secret}\rnext",
        f"{secret}\x00tail",
        f"{secret}\x00",
        f"{secret}\u0100",
    ):
        for cls in (C.Basal, C.AsyncBasal):
            with pytest.raises(ValueError) as exc:
                cls("http://basal", api_key=bad)
            assert secret not in str(exc.value)
            assert "X-Inject" not in str(exc.value)


def test_retry_after_parsing_matches_strict_http_rules():
    for rejected in (
        "1e3",
        "1E3",
        "1_000",
        "١٢",
        "Sun, 06 Nov 2099 08:49:37",
        "06 Nov 2099 08:49:37",
        "Sun, 06 Nov 2099 08:49",
        "Sun, 31 Feb 2099 08:49:37 GMT",
        "Sun, 06 Nov 2099 08:49:37 +9900",
        "Sun, 06 Nov 2099 08:49:37 +0060",
        "Fri, 31 Dec 2099 23:59:59 EST",
        "foo 2099",
    ):
        r = httpx.Response(503, headers=[(b"retry-after", rejected.encode("utf-8"))])
        assert C._retry_after(r) is None, rejected

    for raw, expected in (("0", 0.0), ("-10", 0.0), ("2.5", 2.5), (".5", 0.5), ("+3", 3.0)):
        assert C._retry_after(httpx.Response(503, headers={"Retry-After": raw})) == expected

    t = time.time() + 30
    imf = email.utils.formatdate(t, usegmt=True)
    minus_zero = email.utils.formatdate(t)
    asctime = time.strftime("%a %b %d %H:%M:%S %Y", time.gmtime(t))
    for hdr in (imf, minus_zero, asctime):
        val = C._retry_after(httpx.Response(503, headers={"Retry-After": hdr}))
        assert val is not None and 25.0 <= val <= 31.0, (hdr, val)

    past = email.utils.formatdate(time.time() - 60, usegmt=True)
    assert C._retry_after(httpx.Response(503, headers={"Retry-After": past})) == 0.0


def test_score_level_tie_breaking_picks_lowest_level_regardless_of_key_order():
    assert presets._level({"probabilities": {"2": 0.5, "1": 0.5, "0": 0.0}}) == 1
    assert presets._level({"probabilities": {"1": 0.5, "2": 0.5, "0": 0.0}}) == 1
    assert presets._level({"probabilities": {"3": 0.5, "0": 0.5}}) == 0
    assert presets._level({"probabilities": {"10": 0.5, "2": 0.5}}) == 2
    assert presets._level({"probabilities": {"02": 0.5, "01": 0.5}}) == 1

    g = presets.guard({"severity": {"probabilities": {"2": 0.5, "1": 0.5, "0": 0.0}}}, "strict", expect=["severity"])
    assert g["action"] == "review"
    assert g["checks"]["severity"]["p"] == 1.0

    r = presets.route({
        "intent": {"choice": "question", "confidence": 0.9},
        "complexity": {"probabilities": {"2": 0.5, "1": 0.5, "0": 0.0}, "legend": {"0": "simple", "1": "moderate", "2": "complex"}},
    })
    assert r == {"route": "question", "complexity": "moderate", "level": 1, "confidence": 0.9}
