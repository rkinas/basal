"""--chat sidecar (basal/chat_sidecar.py): POST /v1/chat/completions on basal-serve's port, answered by a chat server
in another process. Off by default: no route, and GET /v1/models, /health and /v1/capabilities as before. On: the
request goes to the chat server as sent with "model" set to the chat model's served name, the response comes back as
it gave it (JSON or a stream, its errors too), --chat-max-requests bounds the requests in flight, and the start-up
refusals name what is missing. Through basal-serve's app on the stub engine, with a stub chat server in this process."""
import asyncio
import gzip
import json
import sys

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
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
        self.sent, self.headers, self.release = [], [], asyncio.Event()

        async def chat(request):
            body = json.loads(await request.body())
            self.sent.append(body)
            self.headers.append(dict(request.headers))
            if body.get("hold"):
                await self.release.wait()
            if body.get("busy"):
                return JSONResponse({"error": {"message": "busy", "type": "server_error", "param": None,
                                               "code": 429}}, status_code=429, headers={"Retry-After": "7"})
            if body.get("gzip"):  # (a chat server that compresses whatever it is asked)
                return Response(gzip.compress(json.dumps({"choices": [{"message": {"content": "Dzień dobry"}}]})
                                              .encode()), media_type="application/json",
                                headers={"content-encoding": "gzip"})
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
        async def health(_):  # (a --chat-url must answer it: start() waits for it, status() reads it again)
            return JSONResponse({}) if self.up else JSONResponse({}, status_code=503)
        self.up = True
        self.app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"]), Route("/health", health)])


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


def test_a_compressed_response_keeps_its_encoding_and_a_retry_after_passes_through():
    """The chat server is asked for an uncompressed response; one that compresses it anyway keeps its content-encoding,
    so the client decodes it, and a 429's Retry-After reaches the client."""
    up = Upstream()

    async def go(c):
        z = await c.post(cs.ROUTE, json={"messages": [], "gzip": True})
        busy = await c.post(cs.ROUTE, json={"messages": [], "busy": True})
        return z.status_code, z.headers.get("content-encoding"), z.json(), busy.status_code, busy.headers.get(
            "retry-after")
    chat = sidecar(up)
    status, enc, out, busy, retry = run(server(chat), go)
    assert (status, enc, busy, retry) == (200, "gzip", 429, "7")
    assert out["choices"][0]["message"]["content"] == "Dzień dobry"
    assert up.headers[0]["accept-encoding"] == "identity" and chat.inflight == 0


def test_a_proxy_from_the_environment_only_for_a_chat_server_on_another_host():
    """HTTP_PROXY / ALL_PROXY would send the prompts through that proxy: never for 127.0.0.1 (a started chat server,
    or a --chat-url there), only for a --chat-url on another host."""
    assert cs.ChatSidecar("m", "n", url="http://10.0.0.5:8000").trust_env
    for url in ("http://127.0.0.1:8001", "http://localhost:8001/", "http://[::1]:8001", "http://127.0.0.2:8001",
                "http://chat.localhost:8001"):  # (all of 127.0.0.0/8 and *.localhost are this machine: auth.proxied)
        assert not cs.ChatSidecar("m", "n", url=url).trust_env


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
    (["--chat", "sidecar", "--chat-vllm-args", "--enable-auto-tool-choice --host 0.0.0.0"], "eager",
     "--host: basal-serve binds the chat server to 127.0.0.1"),
    (["--chat", "sidecar", "--chat-vllm-args=--port=9000"], "eager", "--port: basal-serve binds"),
    (["--chat", "sidecar", "--chat-vllm-args", "--api-key k"], "eager", "--api-keys on basal-serve guards"),
    (["--chat", "sidecar", "--chat-vllm-args", "--max_model_len 4096"], "eager", "--max-model-len: use --chat-max-len"),
    (["--chat", "sidecar", "--chat-vllm-args", "--chat-template 'a b"], "eager", "--chat-vllm-args: No closing"),
])
def test_refusals(extra, kind, why):
    assert why in cs.refused(args(*extra), kind)


@pytest.mark.parametrize("extra, kind", [
    (["--chat", "sidecar", "--graph-memory-gb", "30"], "graph"), (["--chat", "sidecar"], "eager"),
    (["--chat", "sidecar"], "vllm"), (["--chat", "sidecar", "--chat-url", "http://h", "--chat-name", "n"], "eager"),
    (["--chat", "sidecar", "--chat-vllm-args", "--enable-auto-tool-choice --tool-call-parser hermes"], "eager"),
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
    # --chat-vllm-args first, basal-serve's own options last: argparse keeps an option's last value
    assert cmd[3:8] == ["--enable-auto-tool-choice", "--tool-call-parser", "bielik", "--reasoning-parser", "bielik"]
    flags = dict(zip(cmd[8::2], cmd[9::2]))
    assert flags["--model"] == "speakleash/" + NAME and flags["--served-model-name"] == NAME
    assert (flags["--host"], flags["--port"]) == ("127.0.0.1", "8123")
    assert (flags["--gpu-memory-utilization"], flags["--max-model-len"]) == ("0.25", "16384")


FAKE_VLLM = '''#!/usr/bin/env python3
"""A stand-in for "python -m vllm.entrypoints.openai.api_server ...": /health, GET /v1/models listing its served name,
and a chat completion naming its model, /v1/* only with the key of VLLM_API_KEY (as vLLM's); it binds its port after
$FAKE_VLLM_DELAY seconds (vLLM's imports), and a port another process has makes it exit with Python's "Address already
in use"."""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
time.sleep(float(os.environ.get("FAKE_VLLM_DELAY", "0")))
argv = sys.argv[1:]
port, name = int(argv[argv.index("--port") + 1]), argv[argv.index("--served-model-name") + 1]
key = os.environ.get("VLLM_API_KEY")
class H(BaseHTTPRequestHandler):
    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def locked(self):
        if self.path.startswith("/v1") and key and self.headers.get("authorization") != "Bearer " + key:
            self.reply(401, {"error": "Unauthorized"})
            return True
    def do_GET(self):
        if self.locked():
            return
        if self.path == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": name, "object": "model"}]})
        self.reply(200, {}) if self.path == "/health" else self.reply(404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.locked():
            return
        self.reply(200, {"model": body["model"], "served": name, "argv": argv,
                         "path0": os.environ["PATH"].split(os.pathsep)[0]})
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.mark.skipif(sys.platform == "win32", reason="a script as the chat server's Python")
def test_the_chat_server_is_started_used_and_stopped(tmp_path, monkeypatch):
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):  # (a proxy that does not answer: never used here)
        monkeypatch.setenv(k, "http://127.0.0.1:9")
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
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
        assert out["argv"][2:4] == ["--reasoning-parser", "bielik"]  # (after "-m vllm....api_server")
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


# -- the started chat server: its own key, its own process group, gone with basal-serve (also on --stall-exit) -------
FAKE_VLLM_GROUP = '''#!/usr/bin/env python3
"""A stand-in for vLLM's OpenAI server with an engine process of its own: /health open, /v1/* only with the key of
VLLM_API_KEY (as vLLM's), an engine child that lives until it is killed; both pids and the key to $FAKE_VLLM_PIDS."""
import json, os, subprocess, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
port, key = int(argv[argv.index("--port") + 1]), os.environ.get("VLLM_API_KEY")
name = argv[argv.index("--served-model-name") + 1]
engine = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
class H(BaseHTTPRequestHandler):
    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/v1/models":
            if key and self.headers.get("authorization") != "Bearer " + key:
                return self.reply(401, {"error": "Unauthorized"})
            return self.reply(200, {"object": "list", "data": [{"id": name, "object": "model"}]})
        self.reply(200, {}) if self.path == "/health" else self.reply(404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if key and self.headers.get("authorization") != "Bearer " + key:
            return self.reply(401, {"error": {"message": "Unauthorized", "type": "Unauthorized", "code": 401}})
        self.reply(200, {"model": body["model"]})
    def log_message(self, *a):
        pass
srv = HTTPServer(("127.0.0.1", port), H)
with open(os.environ["FAKE_VLLM_PIDS"], "w") as f:
    json.dump({"server": os.getpid(), "engine": engine.pid, "key": key}, f)
srv.serve_forever()
'''


def fake_vllm(tmp_path, monkeypatch):
    py = tmp_path / "python"
    py.write_text(FAKE_VLLM_GROUP, encoding="utf-8")
    py.chmod(0o755)
    monkeypatch.setenv("FAKE_VLLM_PIDS", str(tmp_path / "pids.json"))
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    return py


def gone(pid, wait=5.0):
    """Whether no process has pid (within wait seconds: a killed process is reaped by its new parent)."""
    import os
    import time
    end = time.monotonic() + wait
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() > end:
            return False
        time.sleep(0.05)


posix = pytest.mark.skipif(sys.platform == "win32", reason="process groups, a script as the chat server's Python")


@posix
def test_the_chat_server_takes_only_its_own_key_and_its_whole_group_ends(tmp_path, monkeypatch):
    """A key made for the started server (VLLM_API_KEY, over the environment's), sent by basal-serve only: no other
    local process uses the chat server past --api-keys, and a VLLM_API_KEY of the environment no longer made every
    chat request 401. Its session's process group ends with it: vLLM's engine processes outlived the server's kill."""
    monkeypatch.setenv("VLLM_API_KEY", "from-the-environment")
    py = fake_vllm(tmp_path, monkeypatch)
    a = args("--chat", "sidecar", "--chat-model", "m", "--chat-python", str(py), "--chat-log", str(tmp_path / "c.log"))
    chat = cs.ChatSidecar.start(a)
    try:
        pids = json.loads((tmp_path / "pids.json").read_text())
        assert pids["key"] == chat.key and len(chat.key) >= 32 and chat.key != "from-the-environment"

        async def go(c):
            r = await c.post(cs.ROUTE, json={"messages": []})
            return r.status_code, r.json()
        assert run(server(chat), go) == (200, {"model": "m"})
        for headers in ({}, {"authorization": "Bearer from-the-environment"}):  # (another local process)
            assert httpx.post(chat.url + cs.ROUTE, json={"model": "m"}, headers=headers,
                              trust_env=False).status_code == 401
    finally:
        chat.close()
    assert gone(pids["server"]) and gone(pids["engine"])


HARD_EXIT = """
import sys
from basal import chat_sidecar as cs, signals
chat = cs.ChatSidecar("m", "m", python=sys.argv[1], log=sys.argv[2])
chat.wait_ready(timeout=60)
signals.hard_exit(70)
"""


@posix
def test_a_stall_exit_kills_the_chat_servers_group(tmp_path, monkeypatch):
    """--stall-exit ends basal-serve with os._exit, which skips the exit handlers: the vLLM server and its engine
    (holding GPU memory the restarted server needs) outlived it. hard_exit kills the group first."""
    import os
    import subprocess
    from pathlib import Path
    py = fake_vllm(tmp_path, monkeypatch)
    repo = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (repo, os.environ.get("PYTHONPATH")) if x))
    r = subprocess.run([sys.executable, "-c", HARD_EXIT, str(py), str(tmp_path / "c.log")], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 70, r.stderr[-500:]
    pids = json.loads((tmp_path / "pids.json").read_text())
    assert gone(pids["server"]) and gone(pids["engine"])


SECOND_SIGTERM = """
import atexit, sys, time
from basal import signals
signals.exit_on_sigterm()
mark = sys.argv[1]
signals.on_hard_exit(lambda: open(mark, "a").write("hard\\n"))
def close():  # (a child's close, waiting for it to stop)
    open(mark, "a").write("close\\n")
    print("closing", flush=True)
    time.sleep(30)
atexit.register(close)
print("ready", flush=True)
time.sleep(60)
"""


@posix
def test_a_second_sigterm_ends_the_process_at_once_after_the_hard_exit_hooks(tmp_path):
    """A second SIGTERM while the exit handlers run (a chat server's close waiting for it) ran every exit handler again
    inside the first; now the children are killed (on_hard_exit) and the process ends as a SIGTERM."""
    import os
    import signal
    import subprocess
    import time
    from pathlib import Path
    repo = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (repo, os.environ.get("PYTHONPATH")) if x))
    mark = tmp_path / "mark"
    p = subprocess.Popen([sys.executable, "-c", SECOND_SIGTERM, str(mark)], env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready"
        p.send_signal(signal.SIGTERM)
        assert p.stdout.readline().strip() == "closing"
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=10) == -signal.SIGTERM and time.monotonic() - t0 < 10
    finally:
        p.kill()
    assert mark.read_text() == "close\nhard\n"


# -- the route: a client that leaves, bodies that cannot go on, a relay that fails to close ---------------------------
def test_a_client_that_leaves_before_the_answer_cancels_it_at_the_chat_server():
    """A generation that is not streamed: its response starts only when it ends. A client that left meanwhile left the
    chat server generating for nobody, holding a --chat-max-requests place."""
    from test_disconnect import raw_post

    from basal.server import http_app
    up = Upstream()
    cancelled = []
    inner = up.app

    async def watched(scope, receive, send):  # (the stub chat server, noting a request cancelled under it)
        try:
            await inner(scope, receive, send)
        except asyncio.CancelledError:
            cancelled.append(scope["path"])
            raise
    chat = sidecar(transport=httpx.ASGITransport(app=watched))

    async def go():
        app = http_app(server(chat), "fast")
        left = asyncio.Event()
        call = asyncio.ensure_future(raw_post(app, cs.ROUTE, {"messages": [], "hold": True}, left))
        try:
            while not up.sent:
                await asyncio.sleep(0.01)
            held = chat.inflight
            left.set()
            status, out = await asyncio.wait_for(call, 3)
        finally:
            up.release.set()
        return held, status, out
    held, status, out = asyncio.run(go())
    assert held == 1 and (status, out["code"]) == (499, "CLIENT_DISCONNECTED")
    assert chat.inflight == 0 and cancelled == [cs.ROUTE]


@pytest.mark.parametrize("body", [b"[" * 100_000 + b"]" * 100_000, b'{"messages": [], "temperature": NaN}',
                                  b'{"messages": [{"role": "user", "content": "\\ud800"}]}'],
                         ids=["nested", "nan", "surrogate"])
def test_a_body_that_cannot_go_on_is_the_clients_400(body):
    """Nested too deeply to read, NaN, a lone surrogate: JSON that Python reads but cannot send on gave 500."""
    async def go(c):
        r = await c.post(cs.ROUTE, content=body, headers={"content-type": "application/json"})
        return r.status_code, r.json()["error"]["type"]
    up = Upstream()
    chat = sidecar(up)
    assert run(server(chat), go) == (400, "invalid_request_error")
    assert chat.inflight == 0 and up.sent == []


def test_a_client_that_leaves_while_sending_the_body_is_not_a_500():
    from basal.server import http_app
    chat = sidecar(Upstream())

    async def go():
        msgs = [{"type": "http.request", "body": b'{"messages": [', "more_body": True}, {"type": "http.disconnect"}]
        sent = []

        async def receive():
            return msgs.pop(0)

        async def send(m):
            sent.append(m)
        scope = {"type": "http", "method": "POST", "path": cs.ROUTE, "raw_path": cs.ROUTE.encode(), "query_string": b"",
                 "headers": [(b"content-type", b"application/json")], "http_version": "1.1", "scheme": "http",
                 "server": ("basal", 80), "client": ("test", 1), "root_path": ""}
        await http_app(server(chat), "fast")(scope, receive, send)
        return next(m["status"] for m in sent if m["type"] == "http.response.start")
    assert asyncio.run(go()) == 499 and chat.inflight == 0


def test_a_relay_whose_close_fails_still_gives_its_place_back():
    """The relay closed the chat server's response before it gave the place back: a close that failed (a broken
    connection, a cancellation) kept the place for ever, and --chat-max-requests of them held the route at 503."""
    class Up:
        status_code, headers = 200, httpx.Headers({"content-type": "text/event-stream"})

        async def aiter_raw(self):
            yield b"data: x\n\n"

        async def aclose(self):
            raise RuntimeError("the connection broke")
    done = []

    async def go():
        async def receive():
            await asyncio.get_running_loop().create_future()

        async def send(m):
            pass
        with pytest.raises(RuntimeError):
            await cs._Relay(Up(), lambda: done.append(1))({"type": "http", "asgi": {"spec_version": "2.4"}}, receive,
                                                           send)
    asyncio.run(go())
    assert done == [1]


# -- --chat-url: its readiness follows the server down and back up ----------------------------------------------------
class Switch(httpx.AsyncBaseTransport):
    """A --chat-url server that can be taken down (its connections refused) and brought back."""

    def __init__(self, app):
        self.inner, self.down = httpx.ASGITransport(app=app), False

    async def handle_async_request(self, request):
        if self.down:
            raise httpx.ConnectError("refused", request=request)
        return await self.inner.handle_async_request(request)


def test_an_external_chat_server_is_reported_down_and_back_up(monkeypatch):
    monkeypatch.setattr(cs, "PROBE_S", 0.05)
    up = Upstream()
    switch = Switch(up.app)
    chat = sidecar(transport=switch)

    async def go(c):
        async def ready_becomes(value):
            for _ in range(100):
                if (await c.get("/health")).json()["chat"]["ready"] is value:
                    return True
                await asyncio.sleep(0.05)
            return False
        out = [await ready_becomes(True)]
        switch.down = True
        out.append((await c.post(cs.ROUTE, json={"messages": []})).status_code)
        out.append((await c.get("/health")).json()["chat"]["ready"])        # (the failed request said so at once)
        switch.down = False
        out.append(await ready_becomes(True))                                # (its /health answers again)
        out.append((await c.post(cs.ROUTE, json={"messages": []})).status_code)
        switch.down = True
        out.append(await ready_becomes(False))                               # (no request needed to see it down)
        return out
    assert run(server(chat), go) == [True, 502, False, True, 200, True]


# -- the started chat server's port: another process that has it is found, and the server starts on another one -----
def fake_python(tmp_path, monkeypatch, delay=0.0):
    py = tmp_path / "python"
    py.write_text(FAKE_VLLM, encoding="utf-8")
    py.chmod(0o755)
    monkeypatch.setenv("FAKE_VLLM_DELAY", str(delay))
    monkeypatch.setattr(cs, "READY_POLL_S", 0.05, raising=False)
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    return py


@pytest.fixture
def held_port():
    """A port on 127.0.0.1 another process holds without speaking HTTP: it takes each connection and closes it."""
    import socket
    import threading
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(16)
    stop = threading.Event()

    def take():
        while not stop.is_set():
            try:
                conn, _ = s.accept()
                conn.close()
            except OSError:
                return
    threading.Thread(target=take, daemon=True).start()
    yield s.getsockname()[1]
    stop.set()
    s.close()


def ports(monkeypatch, first, always=False):
    """cs.free_port gives `first`, then a port nobody has (always: `first` each time) -> the ports it gave."""
    import socket
    given = []

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = first if always or not given else s.getsockname()[1]
        given.append(port)
        return port
    monkeypatch.setattr(cs, "free_port", free_port, raising=False)
    return given


@posix
def test_a_chat_server_whose_port_was_taken_starts_again_on_another(tmp_path, monkeypatch, held_port, capsys):
    """The port is picked free and given up again for vLLM to take: another process that took it first made vLLM exit
    ("address already in use") and basal-serve with it. It now starts the server again on another port."""
    py = fake_python(tmp_path, monkeypatch)
    given = ports(monkeypatch, held_port)
    a = args("--chat", "sidecar", "--chat-model", "m", "--chat-python", str(py), "--chat-log", str(tmp_path / "c.log"))
    chat = cs.ChatSidecar.start(a)
    try:
        assert len(given) == 2 and given[0] == held_port and chat.url == f"http://127.0.0.1:{given[1]}"
        assert chat.alive() and "Address already in use" in (tmp_path / "c.log").read_text()
        assert f"port {held_port} on 127.0.0.1 was taken by another process" in capsys.readouterr().err

        async def go(c):
            r = await c.post(cs.ROUTE, json={"messages": []})
            return r.status_code, r.json()["served"]
        assert run(server(chat), go) == (200, "m")
    finally:
        chat.close()


@posix
def test_a_server_on_the_port_that_does_not_list_the_chat_model_is_not_taken_for_it(tmp_path, monkeypatch):
    """Another HTTP server on the port, answering /health before vLLM bound it (vLLM imports for seconds first): the
    readiness check took it for the chat server, and chat requests would have gone to it. GET /v1/models with the
    start's key must list the chat model; this one does not, so the server starts again on another port, with
    another key (the one sent to the other server is never the chat server's)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []

    class Other(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("authorization")))
            data = json.dumps({"object": "list", "data": [{"id": "another-model"}]} if self.path == "/v1/models"
                              else {}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    other = ThreadingHTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    py = fake_python(tmp_path, monkeypatch, delay=1.5)
    given = ports(monkeypatch, other.server_address[1])
    a = args("--chat", "sidecar", "--chat-model", "m", "--chat-python", str(py), "--chat-log", str(tmp_path / "c.log"))
    try:
        chat = cs.ChatSidecar.start(a)
        try:
            assert len(given) == 2 and chat.url == f"http://127.0.0.1:{given[1]}" and chat.alive()
            sent = [k for path, k in seen if path == "/v1/models"]
            assert sent and all(k != f"Bearer {chat.key}" for k in sent)
        finally:
            chat.close()
    finally:
        other.shutdown()
        other.server_close()


@posix
def test_an_open_server_listing_the_chat_model_on_the_port_is_not_taken_for_it_nor_sent_the_key(tmp_path, monkeypatch):
    """Another process's open OpenAI server on the port, listing the chat model's name (it is on vLLM's command line):
    the check sent it the start's key and took it for the chat server, which then sent it every chat request. The
    first ask is now without the key, which the server started here answers 401: this one answers 200, so the server
    starts again on another port, and no request with a key ever went to the other server."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []

    class Open(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("authorization")))
            data = json.dumps({"object": "list", "data": [{"id": "m"}]} if self.path == "/v1/models" else {}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    other = ThreadingHTTPServer(("127.0.0.1", 0), Open)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    py = fake_python(tmp_path, monkeypatch, delay=1.5)
    given = ports(monkeypatch, other.server_address[1])
    a = args("--chat", "sidecar", "--chat-model", "m", "--chat-python", str(py), "--chat-log", str(tmp_path / "c.log"))
    try:
        chat = cs.ChatSidecar.start(a)
        try:
            assert len(given) == 2 and chat.url == f"http://127.0.0.1:{given[1]}" and chat.alive()
            assert ("/v1/models", None) in seen and all(k is None for _, k in seen)
        finally:
            chat.close()
    finally:
        other.shutdown()
        other.server_close()


@posix
def test_a_port_taken_each_time_ends_the_start_with_what_to_do(tmp_path, monkeypatch, held_port):
    py = fake_python(tmp_path, monkeypatch)
    given = ports(monkeypatch, held_port, always=True)
    a = args("--chat", "sidecar", "--chat-model", "m", "--chat-python", str(py), "--chat-log", str(tmp_path / "c.log"))
    with pytest.raises(SystemExit, match=r"took the port given to the vLLM server each of 3 times[\s\S]*--chat-url"):
        cs.ChatSidecar.start(a)
    assert given == [held_port] * 3


@pytest.mark.parametrize("flag", ["--chat-url", "--think-url"])
@pytest.mark.parametrize("url", ["localhost:8001", "127.0.0.1:8001", "ftp://127.0.0.1:8001", "http://", "http://h:x"])
def test_a_server_url_without_http_and_a_host_is_refused_before_anything_loads(flag, url, capsys):
    """--chat-url / --think-url localhost:8001: httpx refused every request (no scheme), which the readiness wait
    took for a server still starting, and basal-serve waited 20 minutes in silence. Refused when parsed, with the URL
    to give instead."""
    from basal import server
    with pytest.raises(SystemExit) as e:
        server.parser().parse_args(["--model", "m", flag, url])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "give http:// or https:// and the host" in err
    if url == "localhost:8001":
        assert "e.g. http://localhost:8001" in err


def test_the_clients_of_the_chat_and_think_servers_are_closed_when_the_server_stops():
    """The httpx clients of the requests to the chat server (made at its first request) and to the think server were
    never closed. basal-serve's shutdown (its app's lifespan) now closes them, and close() lets them go."""
    from basal.think import Sidecar
    chat = cs.ChatSidecar(NAME, NAME, url="http://chat", http=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": []}))))
    chat.ready = True
    think = Sidecar("model", url="http://think")
    from basal.server import http_app
    srv = AppServer(StubBackend())
    srv.chat_sidecar, srv.sidecar = chat, think

    async def go():
        app = http_app(srv, "fast")
        async with app.router.lifespan_context(app):
            think.http = httpx.AsyncClient()
            made = [chat.http, think.http]
        return made
    made = asyncio.run(go())
    assert all(c.is_closed for c in made) and [chat.http, think.http] == made
    chat.close()
    think.close()
    assert chat.http is None and think.http is None


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", "﻿﻿"])
def test_a_models_unreadable_basal_json_ends_the_chat_start_with_what_to_do(tmp_path, text):
    """A malformed basal.json in the served model made the chat start end in a raw JSONDecodeError or AttributeError
    (a list has no .get). It now says which file and to give --chat-model."""
    (tmp_path / "basal.json").write_text(text, encoding="utf-8")
    a = args("--chat", "sidecar")
    if text == "[1, 2]":  # (read, but no chat model in it)
        with pytest.raises(SystemExit, match="--chat-model"):
            cs.chat_model(a, tmp_path)
    else:
        with pytest.raises(SystemExit, match=r"cannot read .*basal\.json.*--chat-model"):
            cs.chat_model(a, tmp_path)
