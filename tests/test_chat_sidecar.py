"""--chat sidecar (basal/chat_sidecar.py): POST /v1/chat/completions on basal-serve's port, answered by a chat server
in another process. Off by default: no route, and GET /v1/models, /health and /v1/capabilities as before. On: the
request goes to the chat server as sent with "model" set to the chat model's served name, the response comes back as
it gave it (JSON or a stream, its errors too), --chat-max-requests bounds the requests in flight, and the start-up
refusals name what is missing. Through basal-serve's app on the stub engine, with a stub chat server in this process."""
import asyncio
import json
import sys

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
from test_calibrate import StubBackend
from test_http_status import AppServer, on_app

from basal import chat_sidecar as cs
from basal.server import parser

NAME = "Bielik-11B-v3.0-Instruct"
CHUNKS = [b'data: {"choices": [{"delta": {"content": "Dzie"}}]}\n\n',
          b'data: {"choices": [{"delta": {"content": "\xc5\x84 dobry"}}]}\n\n', b"data: [DONE]\n\n"]


class Upstream:
    """A stub chat server: what it was sent, and an answer per request ("hold": waits for release)."""

    def __init__(self):
        self.sent, self.release = [], asyncio.Event()

        async def chat(request):
            body = json.loads(await request.body())
            self.sent.append(body)
            if body.get("hold"):
                await self.release.wait()
            if body.get("fail"):
                return JSONResponse({"error": {"message": "bad tool schema", "type": "BadRequestError", "param": None,
                                               "code": 400}}, status_code=400)
            if body.get("stream"):
                async def gen():
                    for c in CHUNKS:
                        yield c
                return StreamingResponse(gen(), media_type="text/event-stream")
            return JSONResponse({"id": "chatcmpl-1", "object": "chat.completion", "model": body["model"],
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "Dzień dobry",
                                                                      "reasoning_content": "krótko"},
                                              "finish_reason": "stop"}]})
        self.app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])


def sidecar(upstream=None, transport=None, max_requests=8):
    t = transport or httpx.ASGITransport(app=upstream.app)
    chat = cs.ChatSidecar("speakleash/" + NAME, NAME, url="http://chat", max_requests=max_requests,
                          http=httpx.AsyncClient(transport=t))
    chat.ready = True  # (a running server: start() would have waited for its /health)
    return chat


def server(chat=None):
    srv = AppServer(StubBackend())
    if chat is not None:
        srv.chat_sidecar = chat
    return srv


def run(srv, fn):
    return asyncio.run(on_app(srv, fn))


# -- off by default -----------------------------------------------------------------------------------------------
def test_off_by_default_no_route_and_nothing_reported():
    async def go(c):
        r = await c.post(cs.ROUTE, json={"messages": [{"role": "user", "content": "hej"}]})
        return (r.status_code, (await c.get("/health")).json(), (await c.get("/v1/capabilities")).json(),
                (await c.get("/v1/models")).json())
    status, health, caps, models = run(server(), go)
    assert status == 404
    assert "chat" not in health and list(models) == ["models"]
    assert cs.ROUTE not in caps["endpoints"]
    a = parser().parse_args(["--model", "m"])
    assert a.chat == "off" and cs.refused(a, "graph") is None


# -- on: passed through -------------------------------------------------------------------------------------------
def test_a_chat_request_goes_as_sent_with_the_served_name():
    up = Upstream()
    body = {"model": "anything", "messages": [{"role": "user", "content": "Dzień dobry"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "tool_choice": "auto", "reasoning_effort": "none", "max_tokens": 64}

    async def go(c):
        r = await c.post(cs.ROUTE, json=body)
        return r.status_code, r.headers["content-type"], r.json()
    chat = sidecar(up)
    status, ctype, out = run(server(chat), go)
    assert status == 200 and ctype.startswith("application/json")
    assert up.sent == [dict(body, model=NAME)]
    assert out["model"] == NAME and out["choices"][0]["message"]["reasoning_content"] == "krótko"
    assert chat.inflight == 0


def test_a_stream_comes_back_as_the_chat_server_sent_it():
    up = Upstream()

    async def go(c):
        r = await c.post(cs.ROUTE, json={"messages": [{"role": "user", "content": "x"}], "stream": True})
        return r.status_code, r.headers["content-type"], r.content
    chat = sidecar(up)
    status, ctype, content = run(server(chat), go)
    assert status == 200 and ctype.startswith("text/event-stream")
    assert content == b"".join(CHUNKS)
    assert chat.inflight == 0


def test_the_chat_servers_errors_pass_through():
    async def go(c):
        r = await c.post(cs.ROUTE, json={"messages": [], "fail": True})
        return r.status_code, r.json()
    chat = sidecar(Upstream())
    status, out = run(server(chat), go)
    assert status == 400 and out["error"]["message"] == "bad tool schema"
    assert chat.inflight == 0


# -- on: the route's own answers ----------------------------------------------------------------------------------
def test_a_body_that_is_not_a_json_object():
    async def go(c):
        return [(r.status_code, r.json()["error"]["type"]) for r in
                [await c.post(cs.ROUTE, content=b"[1, 2]"), await c.post(cs.ROUTE, content=b"{not json")]]
    chat = sidecar(Upstream())
    assert run(server(chat), go) == [(400, "invalid_request_error")] * 2
    assert chat.inflight == 0


def test_a_chat_server_that_does_not_answer():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    async def go(c):
        r = await c.post(cs.ROUTE, json={"messages": []})
        return r.status_code, r.json()["error"]["message"]
    chat = sidecar(transport=httpx.MockTransport(refuse))
    status, message = run(server(chat), go)
    assert status == 502 and "ConnectError" in message
    assert chat.inflight == 0


def test_a_chat_server_that_is_not_running():
    async def go(c):
        r = await c.post(cs.ROUTE, json={"messages": []})
        return r.status_code, r.headers.get("retry-after"), (await c.get("/health")).json()["chat"]
    chat = sidecar(Upstream())
    chat.ready = False
    status, retry, health = run(server(chat), go)
    assert (status, retry) == (503, "5")
    assert health == {"model": NAME, "ready": False, "requests": 0, "max_requests": 8}


def test_chat_max_requests_bounds_the_requests_in_flight():
    up = Upstream()
    chat = sidecar(up, max_requests=1)

    async def go(c):
        first = asyncio.ensure_future(c.post(cs.ROUTE, json={"messages": [], "hold": True}))
        while not up.sent:  # (the first one is at the chat server)
            await asyncio.sleep(0.01)
        second = await c.post(cs.ROUTE, json={"messages": []})
        busy = (second.status_code, second.headers.get("retry-after"), chat.inflight)
        up.release.set()
        return busy, (await first).status_code
    busy, first = run(server(chat), go)
    assert busy == (503, "1", 1) and first == 200
    assert chat.inflight == 0 and len(up.sent) == 1


def test_health_models_and_capabilities_report_the_chat_route():
    async def go(c):
        return [(await c.get(u)).json() for u in ("/health", "/v1/capabilities", "/v1/models")]
    health, caps, models = run(server(sidecar(Upstream())), go)
    assert health["chat"] == models["chat"] == {"model": NAME, "ready": True, "requests": 0, "max_requests": 8}
    assert health["status"] == "ok"  # (the engine's, as without --chat)
    assert cs.ROUTE in caps["endpoints"]


# -- start-up -----------------------------------------------------------------------------------------------------
def args(*extra):
    return parser().parse_args(["--model", "m", *extra])


@pytest.mark.parametrize("value", ["--enable-auto-tool-choice", "--max-num-seqs=8", "-q",
                                   "--enable-auto-tool-choice --tool-call-parser hermes", ""])
def test_chat_vllm_args_takes_the_next_argument_also_a_single_option(value):
    from basal.server import parse_cli
    assert parse_cli(["--model", "m", "--chat-vllm-args", value]).chat_vllm_args == value
    assert parse_cli(["--model", "m", f"--chat-vllm-args={value}"]).chat_vllm_args == value


@pytest.mark.parametrize("value", ["--enable-auto-tool-choice", "--max-num-seqs=8"])
def test_argparse_alone_refuses_a_single_option_as_the_value(value):
    with pytest.raises(SystemExit):  # (why basal-serve parses through parse_cli: "expected one argument")
        parser().parse_args(["--model", "m", "--chat-vllm-args", value])


def test_join_values_rewrites_only_the_spaced_form():
    assert cs.join_values(["--model", "m", "--chat-vllm-args", "--x", "--port", "1"]) == \
        ["--model", "m", "--chat-vllm-args=--x", "--port", "1"]
    assert cs.join_values(["--chat-vllm-args=--x", "--port", "1"]) == ["--chat-vllm-args=--x", "--port", "1"]
    assert cs.join_values(["--model", "m", "--chat-vllm-args"]) == ["--model", "m", "--chat-vllm-args"]
    from basal.server import parse_cli
    with pytest.raises(SystemExit):  # the flag last, without a value: argparse's own error, as before
        parse_cli(["--model", "m", "--chat-vllm-args"])


@pytest.mark.parametrize("extra, kind, why", [
    (["--chat-model", "x"], "graph", "--chat-model needs --chat sidecar"),
    (["--chat-url", "http://h"], "eager", "--chat-url needs --chat sidecar"),
    (["--chat", "sidecar", "--chat-classify", "on"], "eager", "choose one"),
    (["--chat", "sidecar", "--think", "auto"], "eager", "--think"),
    (["--chat", "sidecar"], "exit", "fast-exit"),
    (["--chat", "sidecar"], "graph", "needs --graph-memory-gb"),
    (["--chat", "sidecar", "--chat-gpu-memory", "1.2"], "eager", "between 0 and 1"),
    (["--chat", "sidecar", "--chat-max-requests", "0"], "eager", "at least 1"),
    (["--chat", "sidecar", "--chat-url", "http://h"], "eager", "--chat-name"),
])
def test_refusals(extra, kind, why):
    assert why in cs.refused(args(*extra), kind)


@pytest.mark.parametrize("extra, kind", [
    (["--chat", "sidecar", "--graph-memory-gb", "30"], "graph"), (["--chat", "sidecar"], "eager"),
    (["--chat", "sidecar"], "vllm"), (["--chat", "sidecar", "--chat-url", "http://h", "--chat-name", "n"], "eager"),
])
def test_accepted(extra, kind):
    assert cs.refused(args(*extra), kind) is None


def test_the_chat_weights_are_named_never_the_decision_weights_by_default(tmp_path):
    a = args("--chat", "sidecar")
    with pytest.raises(SystemExit, match="needs --chat-model"):
        cs.chat_model(a, tmp_path)  # (no basal.json)
    (tmp_path / "basal.json").write_text(json.dumps({"two_way": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="needs --chat-model"):
        cs.chat_model(a, tmp_path)  # (a basal.json without "chat_model")
    (tmp_path / "basal.json").write_text(json.dumps({"chat_model": "speakleash/" + NAME}), encoding="utf-8")
    assert cs.chat_model(a, tmp_path) == "speakleash/" + NAME
    assert cs.chat_model(args("--chat", "sidecar", "--chat-model", "/w/base"), tmp_path) == "/w/base"
    assert cs.chat_model(args("--chat", "sidecar", "--chat-url", "http://h", "--chat-name", "n"), None) is None


def test_served_name(tmp_path):
    assert cs.served_name("speakleash/" + NAME) == "speakleash/" + NAME
    assert cs.served_name(str(tmp_path)) == tmp_path.name
    assert cs.served_name("x", "chat") == "chat"


def test_the_chat_servers_command():
    cmd = cs.command("speakleash/" + NAME, NAME, 8123, "/opt/vllm/bin/python", 0.25, 16384,
                     "--enable-auto-tool-choice --tool-call-parser bielik --reasoning-parser bielik")
    assert cmd[:3] == ["/opt/vllm/bin/python", "-m", "vllm.entrypoints.openai.api_server"]
    flags = dict(zip(cmd[3::2], cmd[4::2]))
    assert flags["--model"] == "speakleash/" + NAME and flags["--served-model-name"] == NAME
    assert (flags["--host"], flags["--port"]) == ("127.0.0.1", "8123")
    assert (flags["--gpu-memory-utilization"], flags["--max-model-len"]) == ("0.25", "16384")
    assert cmd[-5:] == ["--enable-auto-tool-choice", "--tool-call-parser", "bielik", "--reasoning-parser", "bielik"]


FAKE_VLLM = '''#!/usr/bin/env python3
"""A stand-in for "python -m vllm.entrypoints.openai.api_server ...": /health, and a chat completion naming its model."""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
port, name = int(argv[argv.index("--port") + 1]), argv[argv.index("--served-model-name") + 1]
class H(BaseHTTPRequestHandler):
    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.reply(200, {}) if self.path == "/health" else self.reply(404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.reply(200, {"model": body["model"], "served": name, "argv": argv,
                         "path0": os.environ["PATH"].split(os.pathsep)[0]})
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.mark.skipif(sys.platform == "win32", reason="a script as the chat server's Python")
def test_the_chat_server_is_started_used_and_stopped(tmp_path):
    py = tmp_path / "python"
    py.write_text(FAKE_VLLM, encoding="utf-8")
    py.chmod(0o755)
    a = args("--chat", "sidecar", "--chat-model", "speakleash/" + NAME, "--chat-python", str(py),
             "--chat-log", str(tmp_path / "chat.log"), "--chat-vllm-args", "--reasoning-parser bielik")
    chat = cs.ChatSidecar.start(a)
    try:
        assert chat.alive() and chat.proc.poll() is None

        async def go(c):
            r = await c.post(cs.ROUTE, json={"model": "x", "messages": []})
            return r.status_code, r.json()
        status, out = run(server(chat), go)
        assert status == 200 and out["model"] == out["served"] == "speakleash/" + NAME
        assert out["argv"][-2:] == ["--reasoning-parser", "bielik"]
        assert out["path0"] == str(tmp_path)  # (the chat Python's directory first: tools beside it, such as ninja)
    finally:
        chat.close()
    assert chat.proc.poll() is not None and not chat.alive()


def test_a_chat_server_that_exits_at_start_names_its_log(tmp_path):
    py = tmp_path / "python"
    py.write_text("#!/bin/sh\necho 'ValueError: Free memory on device is less than desired GPU memory utilization'\n"
                  "exit 1\n", encoding="utf-8")
    py.chmod(0o755)
    a = args("--chat", "sidecar", "--chat-model", "m", "--chat-python", str(py), "--chat-log", str(tmp_path / "c.log"))
    with pytest.raises(SystemExit, match="exited \\(1\\)[\\s\\S]*Free memory on device"):
        cs.ChatSidecar.start(a)
