"""basal-router relays what a replica says: a chat completion as the replica sends it (a stream's first event reaches
the client while the replica still holds the second, and the request keeps its place and its replica's load count until
the stream ends or the client leaves), and the response headers a client needs (Retry-After, WWW-Authenticate,
x-basal-cache) on any answer that is the replica's own. The chat stream comes from a replica on a real socket (an
in-process transport hands over a response only once it is complete)."""
import asyncio
import json
import re

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R

EVENTS = [b'data: {"choices": [{"delta": {"content": "Dzie"}}]}\n\n', b"data: [DONE]\n\n"]


async def held_stream(release, ended):
    """A replica on 127.0.0.1 whose chat completion sends EVENTS[0], waits for release, then the rest (chunked);
    ended gets "sent" when it sent everything, "cut" when the router closed the connection before."""
    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        await reader.readexactly(int(re.search(rb"content-length: *(\d+)", head, re.I).group(1)))
        eof = asyncio.ensure_future(reader.read())  # (b"" once the router closes the connection)
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\n"
                     b"x-basal-cache: miss\r\ntransfer-encoding: chunked\r\n\r\n")
        try:
            for i, ev in enumerate(EVENTS):
                if i == 1:
                    go = asyncio.ensure_future(release.wait())
                    await asyncio.wait({go, eof}, return_when=asyncio.FIRST_COMPLETED)
                    go.cancel()
                    if eof.done():
                        ended.append("cut")
                        return
                writer.write(b"%x\r\n%s\r\n" % (len(ev), ev))
                await writer.drain()
            writer.write(b"0\r\n\r\n")
            await writer.drain()
            ended.append("sent")
        finally:
            eof.cancel()
            writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


def scope(path, body):
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000),
            "headers": [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode())]}


CHAT = json.dumps({"stream": True, "messages": [{"role": "user", "content": "Dzień dobry"}]}).encode()


@pytest.mark.parametrize("leave", [False, True])
def test_a_chat_stream_reaches_the_client_event_by_event(leave):
    async def go():
        release, gone, ended = asyncio.Event(), asyncio.Event(), []
        server, url = await held_stream(release, ended)
        rt = R.Router([url])
        rt.set_ready(url)
        app = R.app(rt)
        sent, first = [], asyncio.Event()
        msgs = [{"type": "http.request", "body": CHAT, "more_body": False}]

        async def receive():
            if msgs:
                return msgs.pop(0)
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first.set()
        call = asyncio.ensure_future(app(scope("/v1/chat/completions", CHAT), receive, send))
        try:
            await asyncio.wait_for(first.wait(), 3)  # (the replica still holds the second event)
            during = (rt.load[url], rt.in_flight, list(ended))
            if leave:
                gone.set()
            else:
                release.set()
            await asyncio.wait_for(call, 5)
            for _ in range(500):  # (the replica's side sees the end of the relay)
                if ended:
                    break
                await asyncio.sleep(0.01)
        finally:
            release.set()
            server.close()
            await rt.client.aclose()
        start = next(m for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return during, start, body, (rt.load[url], rt.in_flight), ended, rt.failed[url]
    during, start, body, after, ended, failed = asyncio.run(go())
    assert failed == 0  # (a client that leaves is not the replica's failure)
    assert during == (1, 1, [])  # (the request's place and the replica's load are kept while it streams)
    assert after == (0, 0)       # (and given back when it ends, or when the client leaves)
    assert ended == (["cut"] if leave else ["sent"])  # (a client that leaves stops the replica's stream)
    headers = {k.decode(): v.decode() for k, v in start["headers"]}
    assert start["status"] == 200 and headers["content-type"] == "text/event-stream"
    assert headers["cache-control"] == "no-cache" and headers["x-basal-cache"] == "miss"
    assert body == (EVENTS[0] if leave else b"".join(EVENTS))


def test_a_stream_the_replica_breaks_midway_is_counted_as_its_failed_call():
    """SF-M-05.4: a replica that answered 200 and broke its chat stream after the first event (its connection reset)
    was not counted in basal_router_failed_total: the call had answered 200. Its place and load are given back
    as before."""
    async def go():
        async def handle(reader, writer):
            head = await reader.readuntil(b"\r\n\r\n")
            await reader.readexactly(int(re.search(rb"content-length: *(\d+)", head, re.I).group(1)))
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
                         b"%x\r\n%s\r\n" % (len(EVENTS[0]), EVENTS[0]))
            await writer.drain()
            writer.close()  # (no last chunk: the stream ends broken)
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        rt = R.Router([url])
        rt.set_ready(url)
        sent, msgs = [], [{"type": "http.request", "body": CHAT, "more_body": False}]

        async def receive():
            if msgs:
                return msgs.pop(0)
            await asyncio.get_running_loop().create_future()

        async def send(message):
            sent.append(message)
        try:
            with pytest.raises(httpx.TransportError):
                await asyncio.wait_for(R.app(rt)(scope("/v1/chat/completions", CHAT), receive, send), 5)
        finally:
            server.close()
            await rt.client.aclose()
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return body, rt.failed[url], rt.load[url], rt.in_flight
    assert asyncio.run(go()) == (EVENTS[0], 1, 0, 0)


def test_the_replicas_headers_reach_the_client():
    """Retry-After on a 503 and a 429, WWW-Authenticate on a 401, x-basal-cache on a response-cache hit; not on an
    answer the cascade rebuilt (the response is then the router's)."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(req.content)
        if req.url.host == "big":
            return httpx.Response(200, json={"answers": {"q": {"type": "choice", "choice": "a",
                                                                "probabilities": {"a": 0.9, "b": 0.1}}}})
        status, headers = {"busy": (503, {"Retry-After": "7"}), "slow": (429, {"Retry-After": "3"}),
                           "key": (401, {"WWW-Authenticate": "Bearer"}),
                           "hit": (200, {"x-basal-cache": "hit", "x-other": "no"})}[body["state"]]
        return httpx.Response(status, headers=headers, json={"answers": {"q": {
            "type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}}}})
    plain = R.Router(["http://small"], transport=httpx.MockTransport(handler))
    cascade = R.Router(["http://small"], transport=httpx.MockTransport(handler), escalate=["http://big"], below=0.8)
    with TestClient(R.app(plain, poll_s=60)) as c:
        asyncio.run(plain.poll())
        got = {s: c.post("/v1/systemone", json={"state": s, "questions": {"q": {}}}) for s in ("busy", "slow", "key",
                                                                                              "hit")}
        decisions = c.post("/v1/decisions", json={"state": "busy", "questions": {"q": {}}})
    assert [(r.status_code, r.headers.get("retry-after")) for r in (got["busy"], got["slow"], decisions)] == \
        [(503, "7"), (429, "3"), (503, "7")]
    assert got["key"].status_code == 401 and got["key"].headers["www-authenticate"] == "Bearer"
    assert got["hit"].headers["x-basal-cache"] == "hit" and "x-other" not in got["hit"].headers
    with TestClient(R.app(cascade, poll_s=60)) as c:
        asyncio.run(cascade.poll())
        r = c.post("/v1/systemone", json={"state": "hit", "questions": {"q": {}}})
    assert r.json()["answers"]["q"]["answered_by"] == "escalated" and "x-basal-cache" not in r.headers


def test_a_timeout_without_a_deadline_answers_504():
    """Router(timeout=None) (no --replica-timeout) and a transport that times out: 504, where formatting the missing
    deadline raised TypeError."""
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        raise httpx.ReadTimeout("", request=req)
    rt = R.Router(["http://r0"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "s", "questions": {"q": {}}})
    assert r.status_code == 504 and "timed out (ReadTimeout)" in r.json()["error"]


@pytest.mark.parametrize("timeout", [None, 7.0])
def test_a_relayed_stream_waits_for_its_next_bytes_as_long_as_replica_timeout_says(timeout):
    """By design (SF-M-05.4: a default read timeout was asked for): without --replica-timeout a call has no deadline
    ("default: no deadline" in its help), as a generation may stream for a long time and a long rank request may need;
    connecting is bounded (CONNECT_S). With it, each wait of a relayed stream for its next bytes is bounded by it. A
    client that leaves closes the relay either way (test_a_chat_stream_reaches_the_client_event_by_event)."""
    seen = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append(req.extensions["timeout"])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"".join(EVENTS))
    rt = R.Router(["http://r0"], transport=httpx.MockTransport(handler), timeout=timeout)
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        assert c.post("/v1/chat/completions", content=CHAT, headers={"content-type": "application/json"}).status_code \
            == 200
    assert seen[0]["read"] == timeout and seen[0]["connect"] == (R.CONNECT_S if timeout is None else timeout)


@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1"])
def test_load_factor_must_be_a_number_above_zero(value):
    with pytest.raises(SystemExit, match="--load-factor must be a number above 0"):
        R.main(["--replicas", "http://127.0.0.1:9", "--load-factor", value])
