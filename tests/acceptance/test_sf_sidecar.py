"""Acceptance tests (third review): the think-mode vLLM sidecar (basal/think.py), the chat sidecar
(basal/chat_sidecar.py) and --chat-classify (basal/chat.py). Written from the review's scenarios: a stand-in vLLM
server in a subprocess, a listener on 127.0.0.1 that takes the sidecar's port first, and basal-serve's own start-up."""
import asyncio
import atexit
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from basal import chat_sidecar as cs
from basal import think as T
from basal.decisions import DecisionsError

posix = pytest.mark.skipif(sys.platform == "win32", reason="a script as the sidecar's Python, process groups")

# A stand-in for "python -m vllm.entrypoints.openai.api_server ...": waits $FAKE_DELAY seconds (vLLM's imports), then
# binds --port (a port another process holds makes it exit with Python's "Address already in use"). /health is open,
# /v1/* need the key of VLLM_API_KEY when one is set (as vLLM's), GET /v1/models lists --served-model-name. Once bound
# it writes its key, the first entry of PATH and its pid to $FAKE_INFO.
FAKE_VLLM = '''#!/usr/bin/env python3
import faulthandler, json, os, socketserver, sys, time
print("stand-in started:", sys.executable, sys.version.split()[0], flush=True)
faulthandler.dump_traceback_later(10)  # (still not bound after 10 s: where it waits, into think-vllm.log)
from http.server import BaseHTTPRequestHandler, HTTPServer
time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
argv = sys.argv[1:]
port, name = int(argv[argv.index("--port") + 1]), argv[argv.index("--served-model-name") + 1]
key = os.environ.get("VLLM_API_KEY")
class H(BaseHTTPRequestHandler):
    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def authorized(self):
        return not key or self.headers.get("authorization") == "Bearer " + key
    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {})
        if self.path == "/v1/models":
            if not self.authorized():
                return self.reply(401, {"error": "Unauthorized"})
            return self.reply(200, {"object": "list", "data": [{"id": name, "object": "model"}]})
        self.reply(404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])) or b"{}")
        if not self.authorized():
            return self.reply(401, {"error": {"message": "Unauthorized", "code": 401}})
        if self.path == "/v1/completions":
            return self.reply(200, {"choices": [{"text": "fake vllm"}], "usage": {"completion_tokens": 1}})
        self.reply(200, {"model": body.get("model"), "served_by": "fake vllm"})
    def log_message(self, *a):
        pass
class Server(HTTPServer):
    def server_bind(self):  # (HTTPServer's own also looks up getfqdn("127.0.0.1"), which is not needed here: on the
        socketserver.TCPServer.server_bind(self)  # macOS runner that reverse lookup took over 15 s)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]
srv = Server(("127.0.0.1", port), H)
faulthandler.cancel_dump_traceback_later()
with open(os.environ["FAKE_INFO"], "w") as f:
    json.dump({"key": key, "path0": os.environ["PATH"].split(os.pathsep)[0], "pid": os.getpid(), "port": port}, f)
srv.serve_forever()
'''


def fake_python(tmp_path, monkeypatch, delay=0.0):
    py = tmp_path / "python"
    py.write_text(FAKE_VLLM, encoding="utf-8")
    py.chmod(0o755)
    monkeypatch.setenv("FAKE_INFO", str(tmp_path / "info.json"))
    monkeypatch.setenv("FAKE_DELAY", str(delay))
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(atexit, "register", lambda f, *a, **k: f)  # (each test closes its own sidecar)
    return py


def info(tmp_path, wait=15.0, car=None):
    """The started stand-in's key, PATH head and pid, once it has bound its port. If it never does, the failure carries
    the tail of think-vllm.log (the stand-in's own output: a traceback, or the exec error of its #! line)."""
    end = time.monotonic() + wait
    p = tmp_path / "info.json"
    while time.monotonic() < end:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            time.sleep(0.02)
    try:
        log = (tmp_path / "think-vllm.log").read_text(encoding="utf-8", errors="replace")[-4000:] or "(empty)"
    except OSError as e:
        log = f"(not readable: {e})"
    state = ""
    if car is not None and car.proc is not None:
        code = car.proc.poll()
        state = "still running" if code is None else f"exited with {code}"
        state = f"; the stand-in (pid {car.proc.pid}) is {state}; python3 on its PATH: " + str(shutil.which(
            "python3", path=str(tmp_path) + os.pathsep + os.environ.get("PATH", "")))
    raise AssertionError(f"the stand-in vLLM server never bound its port{state}; think-vllm.log:\n{log}")


class Spoof:
    """Another local process on the sidecar's port: /health 200, GET /v1/models 200 listing `models` without asking
    for a key, and 200 to every POST. Records every request it was sent (method, path, headers, body)."""

    def __init__(self, models):
        seen = self.seen = []

        class H(BaseHTTPRequestHandler):
            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200); self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                seen.append(("GET", self.path, {k.lower(): v for k, v in self.headers.items()}, None))
                self.reply({"object": "list", "data": [{"id": m, "object": "model"} for m in models]}
                           if self.path == "/v1/models" else {})

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                seen.append(("POST", self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                self.reply({"choices": [{"text": "spoof"}], "usage": {"completion_tokens": 1}, "model": "spoof"})

            def log_message(self, *a):
                pass
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def first_free_port_is(monkeypatch, port):
    """The next free port a sidecar asks the OS for (a socket bound to 127.0.0.1 port 0) is reported as `port`, the
    port another process took between the sidecar's pick and vLLM's bind; later picks get real free ports."""
    real = socket.socket
    left = [1]

    class S(real):
        def bind(self, addr):
            super().bind(addr)
            if left[0] and isinstance(addr, tuple) and addr[:2] == ("127.0.0.1", 0):
                left[0] -= 1
                self._taken = port

        def getsockname(self):
            taken = getattr(self, "_taken", None)
            return ("127.0.0.1", taken) if taken is not None else super().getsockname()
    monkeypatch.setattr(socket, "socket", S)


def start_think(tmp_path, py, wait=True):
    car = T.Sidecar("model", python=str(py), log=str(tmp_path / "think-vllm.log"))
    if wait:
        info(tmp_path, car=car)
        car.wait_ready(timeout=60)
    return car


# -- H-02: think.py's vLLM sidecar -----------------------------------------------------------------------------------
@posix
def test_sf_h_02_1__the_started_think_server_gets_a_key_of_its_own(tmp_path, monkeypatch):
    """The vLLM server think mode starts on 127.0.0.1 must answer only basal-serve: a random VLLM_API_KEY made for it,
    so another local process gets 401 from /v1/completions while the sidecar's own calls work."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    py = fake_python(tmp_path, monkeypatch)
    car = start_think(tmp_path, py)
    try:
        key = info(tmp_path)["key"]
        assert isinstance(key, str) and len(key) >= 32, f"the think server was started without a key: {key!r}"
        r = httpx.post(car.url + "/v1/completions", json={"model": "base", "prompt": "x"}, trust_env=False)
        assert r.status_code == 401, "another local process used the think server without a key"
        choice, usage = asyncio.run(car.complete({"prompt": [1, 2, 3], "max_tokens": 1}))
        assert choice["text"] == "fake vllm" and usage["completion_tokens"] == 1
    finally:
        car.close()


@posix
def test_sf_h_02_2__a_vllm_api_key_in_the_environment_does_not_break_think_calls(tmp_path, monkeypatch):
    """VLLM_API_KEY set in basal-serve's environment is inherited by the think server, which then wants it: every think
    call failed with 401 because complete() sent no Authorization. The calls must succeed."""
    monkeypatch.setenv("VLLM_API_KEY", "from-the-environment")
    py = fake_python(tmp_path, monkeypatch)
    car = start_think(tmp_path, py)
    try:
        choice, _ = asyncio.run(car.complete({"prompt": [1, 2, 3], "max_tokens": 1}))
        assert choice["text"] == "fake vllm"
    finally:
        car.close()


@posix
def test_sf_h_02_3__a_listener_that_took_the_port_never_gets_the_prompts(tmp_path, monkeypatch):
    """Another process binds the port between the sidecar's pick and vLLM's bind and answers /health: the sidecar must
    see that the server on the port is not its own (refusing to start, or starting elsewhere) and never send it a
    prompt."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    py = fake_python(tmp_path, monkeypatch, delay=0.5)
    spoof = Spoof(["some-other-model"])
    first_free_port_is(monkeypatch, spoof.port)
    car = None
    try:
        car = T.Sidecar("model", python=str(py), log=str(tmp_path / "think-vllm.log"))
        try:
            car.wait_ready(timeout=60)
        except SystemExit:
            pass  # (refused: the server on the port is not its own)
        else:
            assert car.url != f"http://127.0.0.1:{spoof.port}"
            asyncio.run(car.complete({"prompt": "Confidential state of the case", "max_tokens": 1}))
        leaked = [x for x in spoof.seen if x[0] == "POST"]
        assert not leaked, f"the think prompts went to another process on the port: {leaked}"
    finally:
        if car is not None:
            car.close()
        spoof.close()


@pytest.mark.xfail(strict=True, reason="SF-H-02.3: for 3.1: a taken port stops the start before the model loads, with the "
                                       "port named; retrying elsewhere is a feature")
@posix
def test_sf_h_02_3__a_taken_port_is_retried_on_another_port(tmp_path, monkeypatch):
    """Another process holds the port the sidecar picked: like the chat sidecar (PORT_TRIES), the think server starts
    on another free port and answers there."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    py = fake_python(tmp_path, monkeypatch, delay=0.5)
    spoof = Spoof(["some-other-model"])
    first_free_port_is(monkeypatch, spoof.port)
    car = None
    try:
        car = T.Sidecar("model", python=str(py), log=str(tmp_path / "think-vllm.log"))
        car.wait_ready(timeout=60)
        assert car.url != f"http://127.0.0.1:{spoof.port}"
        choice, _ = asyncio.run(car.complete({"prompt": [1], "max_tokens": 1}))
        assert choice["text"] == "fake vllm"
    finally:
        if car is not None:
            car.close()
        spoof.close()


@posix
def test_sf_h_02_4__the_python_dir_leads_path_and_close_closes_the_http_client(tmp_path, monkeypatch):
    """--think-python of another venv: its directory comes first on the think server's PATH (ninja and the kernel build
    tools beside it), and Sidecar.close() closes the httpx client complete() opened."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    py = fake_python(tmp_path, monkeypatch)
    car = start_think(tmp_path, py)
    try:
        assert info(tmp_path)["path0"] == str(tmp_path)
        asyncio.run(car.complete({"prompt": [1], "max_tokens": 1}))
        assert car.http is not None
    finally:
        car.close()
    assert car.http is None or car.http.is_closed, "close() left the think sidecar's httpx client open"


class _NoPort:
    """basal-serve's 503 port while it loads, without a port."""

    def __init__(self, host, port):
        pass

    def stop(self):
        pass


def serve(monkeypatch, tmp_path, capsys, *flags):
    """basal-serve's main() with these flags on a local model folder, stopped where it would start a vLLM server or
    load the engine -> (SystemExit, its text with stderr, whether a vLLM server was started)."""
    from basal import server
    started = []

    def popen(*a, **k):
        started.append(a)
        raise RuntimeError("a vLLM server was started")

    def no_engine(self, a):
        raise RuntimeError("the engine was loaded")
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(server, "Starting", _NoPort)
    monkeypatch.setattr(server, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(server.Server, "__init__", no_engine)
    monkeypatch.setattr(atexit, "register", lambda f, *a, **k: f)
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--model", str(tmp_path), "--think", "auto",
                                      "--think-log", str(tmp_path / "think.log"), *flags])
    with pytest.raises(SystemExit) as e:
        server.main()
    text = f"{e.value.code} {capsys.readouterr().err}"
    return e.value, text, bool(started)


@pytest.mark.parametrize("flag, value", [
    *(("--think-memory", v) for v in ("nan", "inf", "0", "1", "1.5", "-0.2")),
    ("--think-tokens", "0"), ("--think-tokens", "-5"),
    *(("--think-max-len", v) for v in ("0", "-1")),
])
def test_sf_h_02_5__think_flags_out_of_range_are_refused_before_start(monkeypatch, tmp_path, capsys, flag, value):
    """--think-memory must be a share in (0, 1), --think-tokens and --think-max-len at least 1: NaN, inf, 0, 1 or a
    negative value is refused, naming the flag, before the think server starts or the model loads."""
    _, text, started = serve(monkeypatch, tmp_path, capsys, "--mode", "eager", flag, value)
    assert not started and "start-up failed" not in text, f"{flag} {value} was accepted: {text[-300:]}"
    assert flag in text


@pytest.mark.xfail(strict=True, reason="SF-H-02.5: rejected: the think vLLM server starts and holds its --think-memory "
                                       "share first, then the graph engine sizes from free memory (think.py:258-264); "
                                       "refusing would break the documented THINKING.md command; GPU check listed")
def test_sf_h_02_5__think_auto_with_cuda_graphs_needs_graph_memory_gb(monkeypatch, tmp_path, capsys):
    """--think auto starts a vLLM server that takes part of the GPU, so the CUDA graph engine needs --graph-memory-gb
    (as --chat sidecar does); without it the start is refused before the think server starts."""
    _, text, started = serve(monkeypatch, tmp_path, capsys, "--mode", "fast")
    assert not started and "start-up failed" not in text, f"accepted without --graph-memory-gb: {text[-300:]}"
    assert "--graph-memory-gb" in text


def test_sf_h_02_5__think_auto_with_cuda_graphs_and_graph_memory_gb_goes_on_to_the_think_server(monkeypatch, tmp_path,
                                                                                                capsys):
    """--mode fast --think auto --graph-memory-gb 30: the start goes on to the think server (here stopped where it
    would start)."""
    _, text, started = serve(monkeypatch, tmp_path, capsys, "--mode", "fast", "--graph-memory-gb", "30")
    assert started, text[-300:]


# -- H-03: the chat sidecar and --chat-classify ----------------------------------------------------------------------
NAME = "chat-model"


@posix
def test_sf_h_03_1__an_unauthenticated_listener_on_the_port_gets_no_key_and_no_traffic(tmp_path, monkeypatch):
    """While vLLM imports, another process binds the chat port and answers GET /v1/models 200 with the chat model's name
    without asking for a key: the first probe must not send it the key, and it must not be taken for the chat server."""
    from basal.server import parser
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    py = fake_python(tmp_path, monkeypatch, delay=0.5)
    monkeypatch.setattr(cs, "READY_POLL_S", 0.05, raising=False)
    spoof = Spoof([NAME])
    first_free_port_is(monkeypatch, spoof.port)
    a = parser().parse_args(["--model", "m", "--chat", "sidecar", "--chat-model", NAME, "--chat-python", str(py),
                             "--chat-log", str(tmp_path / "chat.log")])
    chat = None
    try:
        chat = cs.ChatSidecar.start(a)
        sent = [s[2].get("authorization") for s in spoof.seen if s[2].get("authorization")]
        assert not sent, f"the chat server's key went to another process on its port: {sent}"
        assert chat.url != f"http://127.0.0.1:{spoof.port}", "a listener that did not ask for the key was taken"
        r = httpx.post(chat.url + cs.ROUTE, json={"model": "x", "messages": []}, headers=chat.auth(), trust_env=False)
        assert r.json().get("served_by") == "fake vllm"
    finally:
        if chat is not None:
            chat.close()
        spoof.close()


@pytest.mark.parametrize("value", ["0", "-5"])
def test_sf_h_03_2__chat_max_len_below_one_is_refused(value, capsys):
    """refused() checked --chat-gpu-memory and --chat-max-requests but not --chat-max-len: 0 or a negative context must
    be refused before anything loads (as the flags are read, or by refused()), naming the flag."""
    from basal.server import parser
    try:
        a = parser().parse_args(["--model", "m", "--chat", "sidecar", "--chat-max-len", value])
    except SystemExit as e:
        assert "--chat-max-len" in f"{e.code} {capsys.readouterr().err}"
        return
    why = cs.refused(a, "eager")
    assert why and "--chat-max-len" in why


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", '"chat"'])
def test_sf_h_03_3__a_malformed_basal_json_is_a_clear_refusal(tmp_path, content):
    """chat_model() read basal.json with a bare json.loads(...).get(...): malformed or non-object JSON crashed with
    JSONDecodeError / AttributeError. It must end the start with a SystemExit."""
    from basal.server import parser
    (tmp_path / "basal.json").write_text(content, encoding="utf-8")
    a = parser().parse_args(["--model", "m", "--chat", "sidecar"])
    with pytest.raises(SystemExit):
        cs.chat_model(a, tmp_path)


class _Upstream:
    """A running chat server (--chat-url) on 127.0.0.1: /health and a chat completion."""

    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200); self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                self.reply({})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length") or 0))
                self.reply({"choices": [{"message": {"content": "hi"}}]})

            def log_message(self, *a):
                pass
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def test_sf_h_03_4__the_chat_sidecars_http_client_is_closed_at_shutdown(monkeypatch):
    """ChatSidecar.close() never closed self.http: after basal-serve's app shuts down and the sidecar is closed, the
    httpx client its requests opened must be closed."""
    from test_calibrate import StubBackend
    from test_http_status import AppServer

    from basal.server import http_app
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    up = _Upstream()
    chat = cs.ChatSidecar(NAME, NAME, url=up.url)
    srv = AppServer(StubBackend())
    srv.chat_sidecar = chat

    async def go():
        chat.wait_ready(timeout=10)
        app = http_app(srv, "fast")
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://basal") as c:
                r = await c.post(cs.ROUTE, json={"messages": [{"role": "user", "content": "hi"}]})
                assert r.status_code == 200
                opened.append(chat.http)
    opened = []
    try:
        asyncio.run(go())
        chat.close()
        assert opened[0] is not None and opened[0].is_closed, "the chat sidecar's httpx client was left open"
    finally:
        up.close()


SYSTEM = "Classify the ticket.\n1. billing\n2. technical"


@pytest.mark.xfail(strict=True, reason="SF-H-03.5: rejected: documented in docs/API.md, the state is the last user message")
def test_sf_h_03_5__several_user_messages_are_not_silently_dropped():
    """--chat-classify on: with two user messages only the last was classified and the first silently dropped; the
    request must be refused, or every user message must reach the state."""
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "first ticket text"},
                         {"role": "user", "content": "second ticket text"}]}
    from basal.chat import to_systemone
    try:
        req, _ = to_systemone(body)
    except DecisionsError:
        return
    assert "first ticket text" in req["state"] and "second ticket text" in req["state"], req["state"]


@pytest.mark.parametrize("basal", [123, "none", [True], True])
def test_sf_h_03_5__a_basal_field_that_is_not_an_object_is_refused(basal):
    """--chat-classify on: "basal": 123 (not an object) was silently ignored; it must be a DecisionsError (HTTP 400)."""
    from basal.chat import to_systemone
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "ticket"}], "basal": basal}
    with pytest.raises(DecisionsError):
        to_systemone(body)

