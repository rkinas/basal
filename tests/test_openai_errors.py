"""Errors made before a route (the API key check, the body limit, the Host check, basal-router's own 503 / 502 / 504)
come in the shape the route's clients read: OpenAI's error object on /v1/decisions and on /v1/chat/completions
(--chat-classify on), basal's {"error", "code"} elsewhere, byte for byte as before."""
import asyncio
import hashlib
import json

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R
from basal.auth import ApiKeys, host_check, protect
from basal.request import error_object, limit_body

CHAT = {"model": "m", "messages": [{"role": "system", "content": "1. a\n2. b"}, {"role": "user", "content": "x"}]}


def keys(tmp_path):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "a", "sha256": hashlib.sha256(b"ka").hexdigest()}]}))
    return ApiKeys(path)


async def echo(scope, receive, send):  # (the app behind the middleware: never reached by these requests)
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": b"{}"})


def call(app, path, **kw):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as c:
            return await c.post(path, **kw)
    return asyncio.run(go())


OPENAI = ("/v1/chat/completions", "/v1/decisions")


@pytest.mark.parametrize("path", OPENAI + ("/v1/systemone",))
def test_a_missing_key(path, tmp_path):
    r = call(protect(echo, keys(tmp_path)), path, json={})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    want = {"error": {"message": "missing or invalid API key", "type": "authentication_error", "param": None,
                      "code": "UNAUTHORIZED"}} if path in OPENAI else \
        {"error": "missing or invalid API key", "code": "UNAUTHORIZED"}  # (as before on /v1/systemone)
    assert r.json() == want


@pytest.mark.parametrize("path", OPENAI + ("/v1/systemone",))
def test_a_body_over_the_limit(path):
    r = call(limit_body(echo, 100), path, content=b"x" * 200, headers={"content-type": "application/json"})
    msg = "the request body is larger than this server's limit of 100 bytes (--max-body-mb)"
    want = {"error": {"message": msg, "type": "invalid_request_error", "param": None, "code": "PAYLOAD_TOO_LARGE"}} \
        if path in OPENAI else {"error": msg, "code": "PAYLOAD_TOO_LARGE"}
    assert r.status_code == 413 and r.json() == want


@pytest.mark.parametrize("path", OPENAI + ("/v1/systemone",))
def test_a_host_the_server_does_not_answer(path):
    r = call(host_check(echo, {"127.0.0.1"}), path, json={}, headers={"host": "evil.example"})
    assert r.status_code == 403
    if path in OPENAI:
        assert r.json()["error"]["type"] == "permission_error" and r.json()["error"]["code"] == "FORBIDDEN"
    else:
        assert r.json() == {"error": "Host 'evil.example' is not one this server answers (--allowed-hosts)",
                            "code": "FORBIDDEN"}


def replica(status=200, fail=None):
    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if fail:
            raise fail
        return httpx.Response(status, json={"object": "chat.completion", "choices": [], "answers": {}})
    return httpx.MockTransport(handler)


@pytest.mark.parametrize("path", OPENAI + ("/v1/systemone",))
def test_the_routers_own_errors(path, tmp_path):
    body = CHAT if path == "/v1/chat/completions" else {"state": "s", "questions": {"q": {}}, "input": "s"}
    openai = path in OPENAI
    rt = R.Router(["http://a"], transport=replica(), max_per_key=1)
    rt.by_key["a"] = 1  # (key a holds its one place)
    with TestClient(R.app(rt, poll_s=60, keys=keys(tmp_path))) as c:
        asyncio.run(rt.poll())
        unauth = c.post(path, json=body)
        per_key = c.post(path, json=body, headers={"X-API-Key": "ka"})
    assert unauth.status_code == 401 and isinstance(unauth.json()["error"], dict) is openai
    assert per_key.status_code == 503 and per_key.headers["retry-after"] == "1"
    if openai:
        assert per_key.json()["error"]["type"] == "server_error" and per_key.json()["error"]["code"] is None
    else:
        assert per_key.json()["code"] == "OVERLOADED"
    for rt, status in ((R.Router(["http://a"], transport=replica()), 503),  # (no replica ready)
                       (R.Router(["http://a"], transport=replica(fail=httpx.ConnectError("x"))), 502),
                       (R.Router(["http://a"], transport=replica(fail=httpx.ReadTimeout("x")), timeout=5.0), 504)):
        with TestClient(R.app(rt, poll_s=3600)) as c:
            if status != 503:
                asyncio.run(rt.poll())
            else:
                rt.ready.clear()
            r = c.post(path, json=body)
        assert r.status_code == status, (path, status, r.text)
        assert isinstance(r.json()["error"], dict) is openai and ("code" not in r.json() or not openai)
        if not openai:
            expected_code = {503: "SERVICE_UNAVAILABLE", 502: "BAD_GATEWAY", 504: "TIMEOUT"}[status]
            assert set(r.json()) == {"error", "code"} and r.json()["code"] == expected_code


def test_error_object():
    assert error_object("/v1/systemone", 503, "m") == {"error": "m"}
    assert error_object("/v1/systemone", 503, "m", "OVERLOADED") == {"error": "m", "code": "OVERLOADED"}
    assert error_object("/decisions", 413, "m", "PAYLOAD_TOO_LARGE")["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert error_object("/v1/chat/completions", 503, "m", "OVERLOADED") == {
        "error": {"message": "m", "type": "server_error", "param": None, "code": None}}
