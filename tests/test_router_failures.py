"""basal-router blamed a replica for any error of a call: one request whose multipart Content-Type held a non-ASCII
byte (httpx refused the header before sending anything) took a sound replica out of rotation, and a few of them a
second emptied the pool (MK-H3). A replica that closed the connection on a body over its own --max-body-mb was taken
out too (MK-M14), and a replica that refused the connection answered 502 although nothing had been sent, with no
other replica tried (MK-M17). Now the Content-Type goes on as its bytes, a call's own error answers 400 and blames
no replica, only a connect failure takes one out, and a refused connection is sent once to another replica."""
import asyncio
import json

import httpx

from basal import router as R

NAMES = ["http://r0", "http://r1"]


def fleet(fail=None, seen=None):
    """Replicas answering /health 200 and a POST with the replica's name and the Content-Type it got; fail(base) ->
    an exception to raise for that replica's POST, or None."""
    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        err = fail(base) if fail else None
        if err is not None:
            raise err
        if seen is not None:
            seen.append((base, req.headers.raw))
        return httpx.Response(200, json={"replica": base})
    return httpx.MockTransport(handler)


async def asgi_post(app, path, body, headers):
    """A POST through the ASGI app with raw header bytes (no HTTP client sends a non-ASCII header) -> (status, JSON)."""
    messages = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}
    sent = []

    async def send(m):
        sent.append(m)
    scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": headers, "http_version": "1.1", "scheme": "http", "server": ("router", 80),
             "client": ("test", 1), "root_path": ""}
    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))


def test_a_non_ascii_multipart_content_type_takes_no_replica_out():
    seen = []
    rt = R.Router(NAMES, transport=fleet(seen=seen))
    app = R.app(rt, poll_s=3600)
    ctype = b"multipart/form-data; boundary=\xe9\xe9"

    async def go():
        await rt.poll()
        out = [await asgi_post(app, "/v1/systemone", b"--\xe9\xe9--\r\n", [(b"content-type", ctype)])
               for _ in range(4)]
        return out, set(rt.ready)
    out, ready = asyncio.run(go())
    assert ready == set(NAMES) and [s for s, _ in out] == [200] * 4
    assert all((b"content-type", ctype) in raw for _, raw in seen)  # (the replica got the header as it came)


def test_a_calls_own_error_answers_400_and_takes_no_replica_out():
    rt = R.Router(NAMES, transport=fleet(lambda base: httpx.LocalProtocolError("Illegal header value")))

    async def go():
        await rt.poll()
        status, content, _ = await rt.forward("/v1/systemone", b'{"state": "x", "questions": {}}',
                                              {"content-type": "application/json"})
        return status, json.loads(content), set(rt.ready)
    status, body, ready = asyncio.run(go())
    assert status == 400 and "Illegal header value" in body["error"] and ready == set(NAMES)


def test_a_replica_that_closes_on_a_large_body_stays_in_rotation():
    rt = R.Router(NAMES, transport=fleet(lambda base: httpx.WriteError("Broken pipe")))

    async def go():
        await rt.poll()
        status, _, _ = await rt.forward("/v1/systemone", b'{"state": "x", "questions": {}}',
                                        {"content-type": "application/json"})
        return status, set(rt.ready)
    assert asyncio.run(go()) == (502, set(NAMES))  # (the next /health poll says whether it is down)


def test_a_refused_connection_goes_once_to_another_replica():
    down = {"http://r0"}
    rt = R.Router(NAMES, transport=fleet(lambda base: httpx.ConnectError("refused") if base in down else None))

    async def go():
        await rt.poll()
        out = []
        for i in range(4):  # (whichever replica the state picks first)
            status, content, _ = await rt.forward("/v1/systemone", json.dumps({"state": f"s{i}", "questions": {}})
                                                  .encode(), {"content-type": "application/json"})
            out.append((status, json.loads(content).get("replica")))
        return out, set(rt.ready)
    out, ready = asyncio.run(go())
    assert out == [(200, "http://r1")] * 4 and ready == {"http://r1"}


def test_spawned_replicas_take_the_routers_body_limit(monkeypatch):
    """--gpus: a replica kept basal-serve's default --max-body-mb under a router given a larger one, and closed the
    connection on a body the router had taken. It now gets the router's, unless the arguments after -- give one."""
    argvs = []

    class Popen:
        def __init__(self, argv, **_):
            argvs.append(argv)
    monkeypatch.setattr(R.subprocess, "Popen", Popen)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    R.spawn(["0"], 9100, [], 512.0)
    R.spawn(["0"], 9100, ["--max-body-mb", "64"], 512.0)
    first, second = (" ".join(a) for a in argvs)
    assert "--max-body-mb 512" in first and "--max-body-mb 512" not in second and second.endswith("--max-body-mb 64")
