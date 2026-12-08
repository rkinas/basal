"""MCP: the two tools build the HTTP API's request and return its answer, the server's errors reach the agent,
--mcp on serves the tools at /mcp next to /v1/systemone (Host checked on a loopback bind), the basal-mcp bridge
forwards over HTTP, and --mcp on without the package is refused before a model loads."""
import asyncio
import json
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager

import httpx
import pytest

pytest.importorskip("mcp")

import basal.server as server_module  # noqa: E402
from basal import mcp_server  # noqa: E402
from mcp.client.client import Client  # noqa: E402
from tests.test_server import FakeServer  # noqa: E402


class Engine:
    """A basal server stand-in for the tools: Server.decide over the stub backend of the server tests."""
    def __init__(self, pos_probs=(0.8, 0.2)):
        self.fake, self.name, self.bodies = FakeServer(list(pos_probs)), "basal-test", []

    async def decide(self, body):
        self.bodies.append(body)
        return await self.fake._run(body)


def call(server, name, args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, args)
    return asyncio.run(go())


def test_two_read_only_tools_without_models_keep_their_schemas():
    async def go():
        async with Client(mcp_server.build(Engine().decide, "basal-test")) as c:
            return (await c.list_tools()).tools
    tools = {t.name: t for t in asyncio.run(go())}
    assert set(tools) == {"decide", "decide_many"}
    assert all(t.annotations.read_only_hint and not t.annotations.destructive_hint for t in tools.values())
    assert tools["decide"].input_schema["required"] == ["state", "question"]
    assert "model" not in tools["decide"].input_schema["properties"]
    assert "model" not in tools["decide_many"].input_schema["properties"]
    assert "facts" not in tools["decide_many"].input_schema["properties"]


def test_decide_asks_one_question():
    eng = Engine()
    r = call(mcp_server.build(eng.decide), "decide", {"state": "Invoice 1240 PLN, order 1240 PLN.",
                                                      "question": "Approve the invoice?",
                                                      "options": {"approve": "amounts match", "hold": "they differ"},
                                                      "lang": "en"})
    assert not r.is_error
    assert eng.bodies[-1] == {"state": "Invoice 1240 PLN, order 1240 PLN.", "lang": "en", "questions": {"answer": {
        "type": "choice", "instructions": "Approve the invoice?",
        "criteria": {"approve": "amounts match", "hold": "they differ"}}}}
    out = r.structured_content
    assert out["model"] == "basal-test" and out["type"] == "choice" and out["choice"] == "approve"
    assert set(out["probabilities"]) == {"approve", "hold"} and out["confidence"] == max(out["probabilities"].values())


def test_decide_noul_without_options():
    eng = Engine()
    r = call(mcp_server.build(eng.decide), "decide", {"state": {"filed": "2026-10-01"}, "question": "Filed on time?",
                                                      "type": "noul"})
    assert not r.is_error and r.structured_content["type"] == "noul"
    assert eng.bodies[-1]["questions"]["answer"] == {"type": "noul", "instructions": "Filed on time?"}


def test_decide_many_passes_the_api_request_through():
    eng = Engine()
    qs = {"route": {"type": "choice", "instructions": "Department?", "criteria": ["billing", "tech"]},
          "urgent": {"type": "noul", "instructions": "Urgent?"}}
    r = call(mcp_server.build(eng.decide), "decide_many", {"state": "Printer on fire.", "questions": qs,
                                                           "lang": "en"})
    assert not r.is_error
    assert eng.bodies[-1] == {"state": "Printer on fire.", "questions": qs, "lang": "en"}
    assert set(r.structured_content["answers"]) == {"route", "urgent"} and "usage" in r.structured_content


def test_server_errors_reach_the_agent():
    r = call(mcp_server.build(Engine().decide), "decide", {"state": "x", "question": "?", "options": ["only"]})
    assert r.is_error and "1 options (supported: 2..10)" in r.content[0].text   # the server's message, not a generic one


def test_multiple_models_are_listed_and_selected():
    eng = Engine()

    async def go():
        async with Client(mcp_server.build(eng.decide, models=lambda: ["a", "b"])) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            listed = await c.call_tool("list_models", {})
            result = await c.call_tool(
                "decide", {"model": "b", "state": "s", "question": "q?", "options": ["yes", "no"]})
            many = await c.call_tool("decide_many", {"model": "a", "state": "s",
                                                     "questions": {"answer": {"type": "noul", "instructions": "q?"}}})
            return tools, listed, result, many

    tools, listed, result, many = asyncio.run(go())
    assert set(tools) == {"decide", "decide_many", "list_models"}
    assert "model" in tools["decide"].input_schema["properties"]
    assert "model" not in tools["decide"].input_schema["required"]
    assert "model" in tools["decide_many"].input_schema["properties"]
    assert "model" not in tools["decide_many"].input_schema["required"]
    assert listed.structured_content == {"models": ["a", "b"]}
    assert not result.is_error and not many.is_error
    assert eng.bodies[-2] == {"state": "s", "questions": {"answer": {
        "type": "choice", "instructions": "q?", "criteria": ["yes", "no"]}}, "model": "b"}
    assert eng.bodies[-1] == {"state": "s", "questions": {"answer": {"type": "noul", "instructions": "q?"}},
                              "model": "a"}


def test_unknown_model_error_reaches_the_agent():
    async def decide(body):
        raise ValueError(f"unknown model: {body['model']}")

    result = call(mcp_server.build(decide, models=lambda: ["a"]), "decide",
                  {"model": "unknown", "state": "s", "question": "q?"})
    assert result.is_error and "unknown model: unknown" in result.content[0].text


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(app, port):
    import uvicorn
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(200):
        if srv.started:
            return srv
        time.sleep(0.02)
    raise RuntimeError("server did not start")


def test_mcp_next_to_the_api():
    """As basal-serve --mcp on --host 127.0.0.1 mounts it: /mcp and the HTTP API in one app, one queue."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    eng = Engine()
    routes, run = mcp_server.http(eng, "127.0.0.1")

    async def systemone(request):
        return JSONResponse(await eng.decide(await request.json()))

    @asynccontextmanager
    async def lifespan(_app):
        async with run():
            yield

    from basal.auth import allowed_hosts, host_check
    port = free_port()  # (behind basal-serve's Host / Origin check, as served_app puts it: a loopback bind's names)
    srv = serve(host_check(Starlette(routes=[Route("/v1/systemone", systemone, methods=["POST"]), *routes],
                                     lifespan=lifespan), allowed_hosts("127.0.0.1")), port)
    try:
        r = call(f"http://127.0.0.1:{port}/mcp", "decide", {"state": "s", "question": "q?", "options": ["a", "b"]})
        assert not r.is_error and r.structured_content["choice"] == "a"
        api = httpx.post(f"http://127.0.0.1:{port}/v1/systemone", json=eng.bodies[-1]).json()["answers"]["answer"]
        assert {k: v for k, v in r.structured_content.items() if k != "model"} == api   # the same answer
        bad = httpx.post(f"http://127.0.0.1:{port}/mcp", headers={"Host": "attacker.example"}, json={})
        assert bad.status_code in (400, 403, 421)       # DNS rebinding: a foreign Host is refused on a loopback bind
    finally:
        srv.should_exit = True


def test_mcp_takes_the_allowed_hosts_and_logs_the_http_request_id():
    """Behind a reverse proxy, basal-serve --host 127.0.0.1 --allowed-hosts api.example.com: /mcp answered 421 to the
    proxy's Host (the SDK's own check knew only the loopback names) while every other route took it. And the tool
    call's decision log line named an id of its own, not the x-request-id the client got back."""
    from starlette.applications import Starlette

    from basal.auth import allowed_hosts, host_check, request_ids
    eng, seen = Engine(), []

    async def decide(body):
        seen.append(server_module.REQUEST_ID.get())
        return await eng.decide(body)
    eng_decide = type("Srv", (), {"decide": staticmethod(decide), "name": "basal-test"})()
    routes, run = mcp_server.http(eng_decide, "127.0.0.1")

    @asynccontextmanager
    async def lifespan(_app):
        async with run():
            yield

    port = free_port()
    hosts = allowed_hosts("127.0.0.1", "api.example.com")
    srv = serve(host_check(request_ids(Starlette(routes=routes, lifespan=lifespan)), hosts), port)
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "decide", "arguments": {"state": "s", "question": "q?", "type": "noul"}}}
    head = {"accept": "application/json, text/event-stream", "content-type": "application/json",
            "mcp-protocol-version": "2025-06-18"}
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/mcp", json=msg,
                       headers=dict(head, host="api.example.com", **{"x-request-id": "req-mcp-1"}))
        bad = httpx.post(f"http://127.0.0.1:{port}/mcp", json=msg, headers=dict(head, host="attacker.example"))
    finally:
        srv.should_exit = True
    assert r.status_code == 200, r.text
    assert r.json()["result"]["structuredContent"]["type"] == "noul"
    assert r.headers["x-request-id"] == "req-mcp-1" and seen == ["req-mcp-1"]
    assert bad.status_code == 403


def test_bridge_forwards_over_http_and_reports_errors():
    seen = []

    def handler(request):
        seen.append((request.url.path, request.read()))
        if b"guess" in request.content:
            return httpx.Response(422, json={"error": "unknown question type: guess"})
        return httpx.Response(200, json={"model": "m", "answers": {"answer": {"type": "noul", "noul": 0.7}}})

    decide = mcp_server.remote("http://basal:8000/", transport=httpx.MockTransport(handler))
    r = call(mcp_server.build(decide), "decide", {"state": "s", "question": "q?", "type": "noul"})
    assert r.structured_content == {"model": "m", "type": "noul", "noul": 0.7} and seen[0][0] == "/v1/systemone"
    r = call(mcp_server.build(decide), "decide_many", {"state": "s", "questions": {"q": {"type": "guess"}}})
    assert r.is_error and "422" in r.content[0].text and "unknown question type: guess" in r.content[0].text


def test_a_bridge_timeout_tells_the_agent_what_happened():
    """str() of httpx's timeouts is empty: past basal-mcp --timeout the agent saw "Error executing tool decide: " and
    nothing to act on. Now the server, the time and the flag; a connection error names its type."""
    def silent(request):
        raise httpx.ReadTimeout("", request=request)

    decide = mcp_server.remote("http://basal:8000", timeout=0.5, transport=httpx.MockTransport(silent))
    r = call(mcp_server.build(decide), "decide", {"state": "s", "question": "q?", "type": "noul"})
    assert r.is_error and r.content[0].text.endswith(
        "the basal server at http://basal:8000 did not answer within 0.5 s (basal-mcp --timeout; ReadTimeout)")

    def refused(request):
        raise httpx.ConnectError("All connection attempts failed", request=request)

    decide = mcp_server.remote("http://basal:8000", transport=httpx.MockTransport(refused))
    r = call(mcp_server.build(decide), "decide", {"state": "s", "question": "q?", "type": "noul"})
    assert r.is_error and r.content[0].text.endswith(
        "the basal server at http://basal:8000: ConnectError: All connection attempts failed")

    async def mute(body):
        raise RuntimeError()

    r = call(mcp_server.build(mute), "decide", {"state": "s", "question": "q?", "type": "noul"})
    assert r.is_error and r.content[0].text.endswith(": RuntimeError")  # (an exception without a message: its type)


def test_bridge_model_option_names_the_model_in_every_request():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"answers": {}})

    decide = mcp_server.remote("http://basal:8000", transport=httpx.MockTransport(handler), model="Remek/m")
    asyncio.run(decide({"state": "x"}))
    assert seen == [{"model": "Remek/m", "state": "x"}]


def test_bridge_model_flag_configures_remote(monkeypatch):
    captured = {}

    def remote(url, timeout, model, api_key=None):
        captured["remote"] = (url, timeout, model)

    class Bridge:
        def run(self, transport):
            captured["transport"] = transport

    monkeypatch.setattr(sys, "argv", ["basal-mcp", "--model", "Remek/m"])
    monkeypatch.setattr(mcp_server, "available", lambda: None)
    monkeypatch.setattr(mcp_server, "remote", remote)
    monkeypatch.setattr(mcp_server, "build", lambda decide, model, **kw: Bridge())
    monkeypatch.setattr(mcp_server, "serve_stdio", lambda server: server.run("stdio"))
    mcp_server.main()
    assert captured == {"remote": ("http://127.0.0.1:8000", 60.0, "Remek/m"), "transport": "stdio"}


def test_bridge_sends_api_key_with_mock_transport():
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"model": "m", "answers": {}})

    decide = mcp_server.remote("http://basal:8000/", transport=httpx.MockTransport(handler), api_key="secret")
    assert asyncio.run(decide({"state": "s", "questions": {}})) == {"model": "m", "answers": {}}
    assert seen == ["Bearer secret"]


def test_bridge_cli_api_key_uses_bearer_header(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"model": "m", "answers": {}})

    original_remote = mcp_server.remote

    def remote(url, timeout, model=None, api_key=None):
        return original_remote(url, timeout, transport=httpx.MockTransport(handler), model=model, api_key=api_key)

    class Runner:
        def __init__(self, decide):
            self.decide = decide

        def run(self, transport):
            assert transport == "stdio"
            assert asyncio.run(self.decide({"state": "s", "questions": {}})) == {"model": "m", "answers": {}}

    monkeypatch.setattr(sys, "argv", ["basal-mcp", "--api-key", "secret"])
    monkeypatch.setattr(mcp_server, "remote", remote)
    def model_name(url, api_key=None):
        assert api_key == "secret"
        return "m"
    monkeypatch.setattr(mcp_server, "model_name", model_name)
    monkeypatch.setattr(mcp_server, "build", lambda decide, model, **kw: Runner(decide))
    monkeypatch.setattr(mcp_server, "serve_stdio", lambda server: server.run("stdio"))
    mcp_server.main()
    assert seen == ["Bearer secret"]


def test_mcp_without_the_package_fails_before_model_loading(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--mode", "eager", "--mcp", "on"])
    monkeypatch.setattr(mcp_server, "available", lambda: mcp_server.INSTALL)
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: pytest.fail("must reject before loading a model"))
    with pytest.raises(SystemExit, match=r"basal-engine\[mcp\]"):
        server_module.main()


def test_the_stdio_bridge_answers_every_line_it_cannot_read():
    """basal-mcp over stdio: a line the MCP SDK cannot read got no reply, so the client waited for ever. A lone
    surrogate ("\\ud800", valid JSON to Python but not to the SDK) and invalid JSON are parse errors (-32700) with the
    line's id when it has one; JSON that is no JSON-RPC message is an invalid request (-32600); the bridge goes on."""
    import os
    import subprocess
    from pathlib import Path

    from mcp.types import LATEST_PROTOCOL_VERSION
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}
    lines = [json.dumps(init), json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
             '{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "decide", '
             '"arguments": {"state": "a\\ud800b", "question": "Late?"}}}',
             "not json", '{"id": 8, "hello": 1}', json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"})]
    root = Path(__file__).resolve().parents[1]
    p = subprocess.Popen([sys.executable, "-m", "basal.mcp_server", "--url", "http://127.0.0.1:9", "--timeout", "1"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                         cwd=root, env={**os.environ, "PYTHONPATH": str(root)})
    got, done = [], threading.Event()

    def read():
        for out in p.stdout:
            got.append(json.loads(out))
            if got[-1].get("id") == 9:
                break
        done.set()
    threading.Thread(target=read, daemon=True).start()
    try:
        p.stdin.write("\n".join(lines) + "\n")
        p.stdin.flush()
        done.wait(60)
    finally:
        p.kill()
        p.wait()
    errors = [(m["id"], m["error"]["code"]) for m in got if "error" in m]
    assert errors == [(7, -32700), (None, -32700), (8, -32600)], got
    assert got[0]["id"] == 1 and "result" in got[0] and got[-1] == {"jsonrpc": "2.0", "id": 9, "result": {}}


def test_bridge_takes_the_api_key_from_basal_api_key(monkeypatch):
    """Every other basal client reads $BASAL_API_KEY (which keeps the key out of the process list); basal-mcp took
    only --api-key, so a bridge to a server with --api-keys got 401 without it."""
    seen = {}

    def remote(url, timeout, model=None, api_key=None):
        seen["remote"] = api_key

    def model_name(url, api_key=None):
        seen["model_name"] = api_key
        return "m"
    monkeypatch.setenv("BASAL_API_KEY", "from-env")
    monkeypatch.setattr(sys, "argv", ["basal-mcp"])
    monkeypatch.setattr(mcp_server, "available", lambda: None)
    monkeypatch.setattr(mcp_server, "remote", remote)
    monkeypatch.setattr(mcp_server, "model_name", model_name)
    monkeypatch.setattr(mcp_server, "build", lambda decide, model, **kw: None)
    monkeypatch.setattr(mcp_server, "serve_stdio", lambda server: None)
    mcp_server.main()
    assert seen == {"remote": "from-env", "model_name": "from-env"}


def test_a_tool_calls_server_error_is_logged_counted_and_worded_as_a_routes(capsys):
    """--mcp on: a tool call's failure skipped basal-serve's error path. The agent got the exception's own text (local
    paths, driver messages), nothing was logged, /metrics did not count it and an out-of-memory error kept the
    failed forward's blocks. It now goes through that path, as POST /v1/systemone: the agent gets the reply a route
    gives (a server error names the request id), the log has the error with its traceback, /metrics counts it."""
    from basal.auth import request_ids
    from tests.test_disconnect import Uvicorn
    from tests.test_http_status import AppServer
    from tests.test_http_status import Engine as Stub

    srv = AppServer(Stub())

    async def boom(body):
        raise RuntimeError("CUDA driver failed reading /home/someone/models/secret.safetensors")
    srv.serve = boom
    app = request_ids(server_module.http_app(srv, "fast", mcp=mcp_server.http(srv, "127.0.0.1")))
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "decide", "arguments": {"state": "s", "question": "q?", "type": "noul"}}}
    head = {"accept": "application/json, text/event-stream", "content-type": "application/json",
            "mcp-protocol-version": "2025-06-18", "x-request-id": "req-tool-1"}
    with Uvicorn(app) as u:
        r = httpx.post(u.url + "/mcp", json=msg, headers=head)
        metrics = httpx.get(u.url + "/metrics").text
    text = json.dumps(r.json())
    assert r.status_code == 200 and r.json()["result"]["isError"]
    assert "secret.safetensors" not in text and "internal server error (request id req-tool-1)" in text
    err = capsys.readouterr().err
    assert "request failed (req-tool-1): RuntimeError" in err and "Traceback" in err
    assert "basal_requests_failed_total 1" in metrics and 'basal_request_errors_total{code="INTERNAL_ERROR"} 1' in metrics
