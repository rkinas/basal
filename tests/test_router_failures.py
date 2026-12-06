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


def test_a_body_over_the_replicas_own_limit_answers_413():
    """A replica with a smaller --max-body-mb than the router answers 413 and closes the connection before the body
    is sent: the client got 502 for its own error. The router now asks the replica's /v1/capabilities for its limit:
    413 when the body is over it (the replica is not counted as failed), 502 as before when it is not."""
    def replicas(limit):
        def handler(req):
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if req.url.path == "/v1/capabilities":
                return httpx.Response(200, json={"limits": {"max_body_bytes": limit}})
            raise httpx.WriteError("Broken pipe")
        return httpx.MockTransport(handler)
    body = b'{"state": "x", "questions": {}}'

    async def go(limit):
        rt = R.Router(NAMES, transport=replicas(limit))
        await rt.poll()
        status, content, _ = await rt.forward("/v1/systemone", body, {"content-type": "application/json"})
        return status, json.loads(content), set(rt.ready), sum(rt.failed.values())
    status, err, ready, failed = asyncio.run(go(len(body) - 1))
    assert (status, err["code"], ready, failed) == (413, "PAYLOAD_TOO_LARGE", set(NAMES), 0)
    assert f"limit of {len(body) - 1} bytes" in err["error"]
    status, _, ready, failed = asyncio.run(go(len(body)))  # (within its limit: broken for another reason)
    assert (status, ready, failed) == (502, set(NAMES), 1)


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


def test_a_cascade_request_goes_on_in_utf8_not_escaped(monkeypatch):
    """--escalate, --blend and gated questions send the replica a request the router built again: it was written with
    every non-ASCII character escaped (\\uXXXX), 2 to 3 times the bytes of a Polish or Cyrillic state, so a body the
    router took could pass a level's --max-body-mb no more. It now goes on in UTF-8, as the client sent it."""
    small, big, bodies = "http://small", "http://big", []

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        bodies.append((base, req.content))
        conf = 0.55 if base == small else 0.9
        return httpx.Response(200, json={"answers": {q: {"type": "choice", "choice": "a", "probabilities": {
            "a": conf, "b": 1 - conf}} for q in json.loads(req.content)["questions"]}})
    rt = R.Router([small], transport=httpx.MockTransport(handler), escalate=[big], below=0.8)
    state = "Umowa zawarta w Łodzi. Договор подписан в Москве."
    body = json.dumps({"state": state, "questions": {"q": {"type": "choice"}}}, ensure_ascii=False).encode()

    async def go():
        await rt.poll()
        return await rt.forward("/v1/systemone", body, {"content-type": "application/json"})
    assert asyncio.run(go())[0] == 200
    sent = dict(bodies)[big]
    assert b"\\u" not in sent and state.encode() in sent and len(sent) <= len(body)


def test_a_fallback_answer_with_malformed_logprobs_is_kept_without_them():
    """--fallback: logprobs of another shape than OpenAI's (a list, a token that is no text, alternatives that are no
    objects) raised in the parser and the whole request answered 500. The answer is now kept, without probabilities,
    as one without logprobs."""
    content = json.dumps({"answer": "B"})
    shapes = [[1, 2], {"content": [{"token": 7}]},
              {"content": [{"token": '{"answer": "'}, {"token": "B", "logprob": -0.1, "top_logprobs": ["A"]}]},
              {"content": [{"token": '{"answer": "'}, {"token": "B", "logprob": -0.1,
                                                         "top_logprobs": [{"token": 5, "logprob": -1}]}]}]
    for lp in shapes:
        data = {"choices": [{"message": {"content": content}, "logprobs": lp}]}
        assert R.fallback_parse(data, 2) == (1, None, "answered"), lp
