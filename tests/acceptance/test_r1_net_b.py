"""Acceptance tests for the round-1 review findings NET-09 to NET-16 (router, auth, chat sidecar, MCP and the web UIs),
written from the reviewers' scenarios: each test fails on the reviewed code and passes once the finding is fixed.
Offline: replicas and chat servers are stubs (httpx.MockTransport, a small HTTP server on 127.0.0.1, a fake process);
nothing starts vLLM or downloads a model."""
import asyncio
import atexit
import json
import os
import re
import shutil
import signal
import string
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from basal import auth
from basal import chat_sidecar as cs
from basal import router as R
from basal.server import http_app, parser
from tests.test_calibrate import StubBackend
from tests.test_http_status import AppServer

ROOT = Path(__file__).resolve().parents[2]
AsyncClient = httpx.AsyncClient  # (the real class: some tests replace httpx.AsyncClient for the code under test)
NAME = "chat-model"
DOC = {"state": "Doc", "questions": {}}
PID_MAX = 1 << 22  # (above any pid: a fake process signals nobody)


def ok(_req=None):
    return httpx.Response(200, json={"status": "ok"})


def host(req):
    return f"{req.url.scheme}://{req.url.host}"


# -- NET-09: router failover and affinity edge cases ---------------------------------------------------------------
def stale_once():
    """One replica whose first POST meets a pooled connection the replica closed at its keep-alive (the error httpx
    raises then), and which answers every later call."""
    calls = {"post": 0}

    def handler(req):
        if req.url.path == "/health":
            return ok()
        calls["post"] += 1
        if calls["post"] == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=req)
        return httpx.Response(200, json={"answers": {}, "call": calls["post"]})
    return httpx.MockTransport(handler), calls


def test_r1_net_09__one_transport_error_does_not_take_the_only_replica_out_of_rotation():
    """review B M31: one transport error marks the replica unready, so with one replica every request answers 503 until
    the next /health poll (up to 2 s)."""
    transport, _ = stale_once()
    rt = R.Router(["http://r0"], transport=transport)
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        c.post("/v1/systemone", json=DOC)
        after = c.post("/v1/systemone", json=DOC)
    assert after.status_code == 200, after.text
    assert "http://r0" in rt.ready


def test_r1_net_09__a_stale_keepalive_connection_is_retried_once():
    """review B M31 / review C BUG-35: a request that meets a stale keep-alive connection is sent once more instead of
    answering 502."""
    transport, calls = stale_once()
    rt = R.Router(["http://r0"], transport=transport)
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        first = c.post("/v1/systemone", json=DOC)
    assert first.status_code == 200, first.text
    assert calls["post"] == 2


def echo_replicas(req):
    if req.url.path == "/health":
        return ok()
    return httpx.Response(200, json={"replica": host(req), "answers": {}})


def text(seed, n):
    import random
    rng = random.Random(seed)
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))


def test_r1_net_09__prefix_affinity_follows_the_longest_recorded_beginning_by_design():
    """review C BUG-35 named the power-of-two cliff: --prefix-affinity records a state's blocks 1, 2, 4, 8, ... and its
    last, so a state sharing 15 of a 17-block state's blocks is routed by the ring. Kept by design, as documented
    (docs/SERVING.md: at most 13 blocks kept per state, the longest recorded beginning taken when it is at least as long
    as the rest): sharing the first 16 blocks (a recorded beginning, longer than the rest) goes to the replica that
    answered the first state, also where the ring would pick the other; sharing 15 (recorded beginning: 8 blocks,
    shorter than the rest) goes by the ring."""
    names = ["http://r0", "http://r1"]
    rt = R.Router(names, transport=httpx.MockTransport(echo_replicas), prefix_affinity=True)
    first = text(1, 17 * R.BLOCK)

    def edited(shared):
        """first's first `shared` blocks and an edited ending, whose own ring position is not first's replica."""
        for seed in range(2, 400):
            state = first[: shared * R.BLOCK] + text(seed, (17 - shared) * R.BLOCK)
            if rt.rings["main"].pick(state, {}, set(names), rt.factor) != home:
                return state
        raise AssertionError("no edited ending routed elsewhere by the ring")
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        home = c.post("/v1/systemone", json={"state": first, "questions": {}}).json()["replica"]
        sixteen, fifteen = edited(16), edited(15)
        got16 = c.post("/v1/systemone", json={"state": sixteen, "questions": {}}).json()["replica"]
        got15 = c.post("/v1/systemone", json={"state": fifteen, "questions": {}}).json()["replica"]
    assert got16 == home, "a state sharing a recorded beginning longer than its rest left its prefix replica"
    assert got15 != home, "a state sharing 15 of 17 blocks followed the prefix: the documented cliff changed"


SMALL, MID, LLM = "http://small", "http://mid", "http://llm"
OPTS = {"a": "Approve", "b": "Reject", "c": "Escalate"}


def cascade_with_fallback(down):
    asked = []

    def handler(req):
        h = host(req)
        if h == LLM:
            asked.append(json.loads(req.content))
            return httpx.Response(200, json={"model": "llm-x", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps({"answer": "B"})}}]})
        if req.url.path == "/health":
            return httpx.Response(503 if (h == MID and down == "not ready") else 200, json={"status": "ok"})
        if h == MID:
            if down == "unreachable":
                raise httpx.ConnectError("refused", request=req)
            return httpx.Response(503, json={"error": "starting", "code": "STARTING"})
        body = json.loads(req.content)
        ans = {q: {"type": "choice", "choice": "a", "probabilities": {"a": 0.5, "b": 0.3, "c": 0.2}, "confidence": 0.5}
               for q in body["questions"]}
        return httpx.Response(200, json={"model": "model-small", "answers": ans})
    fb = {"url": LLM, "model": "llm-x", "below": 0.7, "timeout": 5.0, "max_tokens": 8192, "extra": {}}
    return R.Router([SMALL], transport=httpx.MockTransport(handler), escalate=[MID], below=0.8, fallback=fb), asked


@pytest.mark.parametrize("down", ["not ready", "503", "unreachable"])
def test_r1_net_09__a_cascade_level_that_is_down_still_leaves_the_question_to_the_fallback(down):
    """review C BUG-35: with --escalate and --fallback, a question under both thresholds whose escalation level is down
    never reaches the --fallback LLM: the fallback takes only questions that reached the last level."""
    rt, asked = cascade_with_fallback(down)
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json={"state": "Invoice 17 is overdue.", "questions": {"q": {"criteria": OPTS}}})
    assert r.status_code == 200
    a = r.json()["answers"]["q"]
    assert len(asked) == 1 and a["answered_by"] == "fallback" and a["choice"] == "b"


def test_r1_net_09__models_passes_over_a_replica_that_answers_503():
    """review C BUG-35: GET /v1/models stops at the first ready replica's 503 instead of asking the next one."""
    def handler(req):
        if req.url.path == "/health":
            return ok()
        if host(req) == "http://r0":
            return httpx.Response(503, json={"error": "stalled", "code": "STALLED"})
        return httpx.Response(200, json={"models": [{"name": host(req)}]})
    rt = R.Router(["http://r0", "http://r1"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        r = c.get("/v1/models")
    assert r.status_code == 200 and r.json()["models"][0]["name"] == "http://r1"


# -- NET-10: a bad client key through the router -------------------------------------------------------------------
GOOD = "Bearer good-key"
SELECTS = {"state": "Doc", "questions": {"n": {"type": "noul", "instructions": "Refund?", "decision_rule": "refund"}}}


def keyed_replicas(req):
    """Replicas started with --api-keys: 401 to a missing or unknown key, as basal-serve's protect answers."""
    if req.url.path == "/health":
        return ok()
    if req.headers.get("authorization") != GOOD:
        return httpx.Response(401, json={"error": "missing or invalid API key", "code": "UNAUTHORIZED"},
                              headers={"www-authenticate": "Bearer"})
    if req.url.path == "/v1/models":
        return httpx.Response(200, json={"models": [{"name": "m", "decision_rules": {"id": "r", "sha256": "1" * 64}}]})
    ans = {"n": {"type": "noul", "noul": 0.3, "probabilities": {"true": 0.3, "false": 0.7}, "confidence": 0.7,
                 "decision": {"key": "false", "rule_id": "refund"}}}
    return httpx.Response(200, json={"model": "m", "answers": ans, "usage": {}})


@pytest.mark.parametrize("key", ["Bearer wrong-key", None])
def test_r1_net_10__a_bad_client_key_answers_401_not_rules_mismatch(key):
    """review B M36: a request that selects a decision rule with a bad key reaches the replicas' GET /v1/models, which
    answers 401, and the router turns that into 422 rules_mismatch instead of passing the 401 on."""
    rt = R.Router(["http://a", "http://b"], transport=httpx.MockTransport(keyed_replicas))
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        bad = c.post("/v1/systemone", json=SELECTS, headers={"authorization": key} if key else {})
        good = c.post("/v1/systemone", json=SELECTS, headers={"authorization": GOOD})
    assert good.status_code == 200, good.text
    assert bad.status_code == 401, bad.text


# -- NET-11: the web UIs -------------------------------------------------------------------------------------------
def raw_uses(src, name):
    """The lines where the expression `name` reaches the page other than as a function's argument (esc(...),
    Number(...), int(...)) or in a null test."""
    s = re.sub(rf"{re.escape(name)}\s*(===?|!==?)\s*(null|undefined)", "", src)
    s = re.sub(rf"typeof\s+{re.escape(name)}", "", s)
    bad = []
    for m in re.finditer(rf"(?<![\w.$]){re.escape(name)}(?![\w$])", s):
        if not s[: m.start()].rstrip().endswith("("):
            bad.append(s[s.rfind("\n", 0, m.start()) + 1: s.find("\n", m.end())].strip())
    return bad


@pytest.mark.parametrize("page", ["ui.html", "router_ui.html"])
def test_r1_net_11__the_gpu_temperature_is_escaped_before_it_reaches_innerhtml(page):
    """review B M35: g.temp goes into innerHTML unescaped; on the router page it is what a replica sent."""
    src = (ROOT / "basal" / page).read_text(encoding="utf-8")
    assert "g.temp" in src
    assert raw_uses(src, "g.temp") == []


def render_replicas_tag(n):
    """The router page's replica-count tag for n replicas, evaluated by node from the page's own template."""
    src = (ROOT / "basal" / "router_ui.html").read_text(encoding="utf-8")
    lits = [m.group(0) for m in re.finditer(r"`[^`]*`", src) if "rt.replicas" in m.group(0)]
    assert lits, "no template literal shows rt.replicas"
    script = f"const rt = {{replicas: {n}}};\n" + "".join(f"console.log({lit});\n" for lit in lits)
    out = subprocess.run([shutil.which("node"), "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node evaluates the page's template")
def test_r1_net_11__the_router_page_says_1_replica_not_1_replicas():
    """review C BUG-45: the router page tags one replica as "1 replicas"."""
    one, two = render_replicas_tag(1), render_replicas_tag(2)
    assert not re.search(r"\b1 replicas\b", one), one
    assert "2 replicas" in two and not re.search(r"\b2 replica\b(?!s)", two), two


# -- NET-12 / NET-13 / NET-14: the chat sidecar --------------------------------------------------------------------
def chat_args(*extra):
    return parser().parse_args(["--model", "m", *extra])


def server_with(chat):
    srv = AppServer(StubBackend())
    srv.chat_sidecar = chat
    return srv


async def with_app(srv, fn, raise_app_exceptions=True):
    """fn(client) against basal-serve's app (http_app) over the stub engine, its lifespan run."""
    app = http_app(srv, "fast")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
        async with AsyncClient(transport=transport, base_url="http://basal") as c:
            return await fn(c)


def external(transport, **kw):
    """A sidecar on a running chat server (--chat-url), ready as start() leaves it."""
    chat = cs.ChatSidecar(NAME, NAME, url="http://chat", http=AsyncClient(transport=transport), **kw)
    chat.ready = True
    return chat


class Body(httpx.AsyncByteStream):
    """A chat server's response body as it arrives over the network (not read in advance)."""

    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        yield self.data


def completion(req=None):
    data = json.dumps({"id": "c1", "object": "chat.completion", "model": NAME,
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop"}]}).encode()
    return httpx.Response(200, headers={"content-type": "application/json"}, stream=Body(data))


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


WORKER = """
import pathlib, subprocess, sys, time
w = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
pathlib.Path(sys.argv[1]).write_text(str(w.pid))
time.sleep(120)
"""


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups (POSIX)")
def test_r1_net_12__closing_the_chat_server_also_ends_the_workers_it_started(tmp_path, monkeypatch):
    """review C BUG-18.1: vLLM serve is started in basal-serve's process group and close() signals only its own
    process, so the workers it spawned (EngineCore, multi-GPU workers) outlive it and keep their GPU memory."""
    pidfile = tmp_path / "worker.pid"
    monkeypatch.setattr(cs, "command", lambda *a, **k: [sys.executable, "-c", WORKER, str(pidfile)])
    chat = cs.ChatSidecar("m", NAME, log=str(tmp_path / "chat.log"))
    worker = None
    try:
        for _ in range(500):
            if pidfile.exists() and pidfile.read_text():
                break
            time.sleep(0.01)
        worker = int(pidfile.read_text())
        chat.close()
        for _ in range(300):
            if not alive(worker):
                break
            time.sleep(0.01)
        assert not alive(worker), "the chat server's worker outlived close()"
    finally:
        if worker is not None and alive(worker):
            os.kill(worker, signal.SIGKILL)
        chat.close()


def wait_for_pid(pidfile):
    for _ in range(500):
        if pidfile.exists() and pidfile.read_text():
            return int(pidfile.read_text())
        time.sleep(0.01)
    raise AssertionError("the fake chat server did not start its worker")


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups (POSIX)")
def test_r1_net_12__a_second_sigterm_during_shutdown_leaves_no_chat_worker_behind(tmp_path, monkeypatch):
    """review C BUG-18.3: a second SIGTERM while the exit handlers run (chat_sidecar.close() waiting for vLLM to stop)
    re-enters the handler: the exit handlers run again inside the first, and the process can end before close() has
    killed what did not stop. Either the second SIGTERM waits for the first shutdown, or it kills the chat server's
    group before the process ends; never a re-run of the handlers, never an orphaned worker."""
    from basal import signals as S
    pidfile = tmp_path / "worker.pid"
    monkeypatch.setattr(cs, "command", lambda *a, **k: [sys.executable, "-c", WORKER, str(pidfile)])
    monkeypatch.setattr(S, "_ending", False, raising=False)  # (this process never really ends here)
    chat = cs.ChatSidecar("m", NAME, log=str(tmp_path / "chat.log"))
    atexit.unregister(chat.close)
    worker = wait_for_pid(pidfile)
    events, second, me = [], [], os.getpid()
    real_kill, real_killpg = os.kill, os.killpg

    def kill(pid, sig):
        if pid == me:
            events.append("process ended")  # (recorded, not carried out)
        else:
            real_kill(pid, sig)

    def killpg(pgid, sig):
        if pgid == chat.proc.pid:
            events.append("chat group signalled")
        real_killpg(pgid, sig)

    def exit_handlers():
        events.append("start")
        if not second:  # a supervisor's second SIGTERM arrives while close() waits
            second.append(1)
            h = signal.getsignal(signal.SIGTERM)
            if callable(h):
                h(signal.SIGTERM, None)
            elif h == signal.SIG_DFL:
                events.append("process ended")
        chat.close()
        events.append("end")
    before = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        S.exit_on_sigterm()
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        monkeypatch.setattr(atexit, "_run_exitfuncs", exit_handlers)
        monkeypatch.setattr(os, "kill", kill)
        monkeypatch.setattr(os, "killpg", killpg)
        handler(signal.SIGTERM, None)
    finally:
        monkeypatch.undo()
        signal.signal(signal.SIGTERM, before)
        for _ in range(300):
            if not alive(worker):
                break
            time.sleep(0.01)
        left = alive(worker)
        if left:
            os.kill(worker, signal.SIGKILL)
        chat.close()
    assert events.count("start") == 1, events
    first_end = events.index("process ended")
    assert "end" in events[:first_end] or "chat group signalled" in events[:first_end], events
    assert not left, "the chat server's worker outlived the shutdown"


def asgi_scope(path="/v1/chat/completions"):
    return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
            "headers": [(b"host", b"basal"), (b"content-type", b"application/json")],
            "client": ("127.0.0.1", 50000), "server": ("basal", 80)}


def test_r1_net_12__a_non_streaming_chat_request_is_cancelled_when_its_client_leaves():
    """review C BUG-19.1: without "stream", the chat server's response headers come only when the generation ends; the
    route awaits them unmonitored, so a client that left keeps vLLM generating and holds a --chat-max-requests place."""
    started, cancelled = [], []

    async def generation(req):
        started.append(time.monotonic())
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.append(time.monotonic())
            raise
        return completion()
    chat = external(httpx.MockTransport(generation))
    srv = server_with(chat)

    async def go():
        app = http_app(srv, "fast")
        msgs = [{"type": "http.request", "body": json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                 "more_body": False}]

        async def receive():
            if msgs:
                return msgs.pop(0)
            while not started:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            return {"type": "http.disconnect"}

        async def send(_message):
            pass
        task = asyncio.ensure_future(app(asgi_scope(), receive, send))
        await asyncio.wait({task}, timeout=2.0)
        seen = list(cancelled)
        task.cancel()
        try:
            await task
        except BaseException:  # noqa: BLE001  (the cancellation above)
            pass
        return seen
    seen = asyncio.run(go())
    assert started and seen, "the chat server's generation went on after the client left"
    assert chat.inflight == 0


def test_r1_net_12__a_client_that_leaves_mid_upload_is_not_a_500():
    """review C BUG-19.3: a client that aborts while sending the body raises ClientDisconnect out of the route (500)."""
    chat = external(httpx.MockTransport(completion))
    srv = server_with(chat)

    async def go():
        app = http_app(srv, "fast")
        msgs = [{"type": "http.request", "body": b'{"messages": [{"role": "us', "more_body": True},
                {"type": "http.disconnect"}]
        sent, error = [], None

        async def receive():
            return msgs.pop(0) if msgs else {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
        try:
            await asyncio.wait_for(app(asgi_scope(), receive, send), 5)
        except Exception as e:  # noqa: BLE001
            error = e
        return sent, error
    sent, error = asyncio.run(go())
    statuses = [m["status"] for m in sent if m["type"] == "http.response.start"]
    assert error is None and 500 not in statuses, (error, statuses)
    assert chat.inflight == 0


class FailingClose(httpx.AsyncByteStream):
    """A long streamed generation whose close fails (a broken transport, a cancellation inside aclose)."""

    async def __aiter__(self):
        yield b'data: {"choices": [{"delta": {"content": "Dzie"}}]}\n\n'
        await asyncio.sleep(30)
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        raise RuntimeError("the transport broke while closing")


def test_r1_net_12__the_request_place_comes_back_when_closing_the_chat_response_fails():
    """review C BUG-19.2: the relay closes the upstream response before it gives the place back; when aclose() raises
    (a client that left mid-stream, a broken transport), the place leaks, and after --chat-max-requests such requests
    the route answers 503 forever."""
    chat = external(httpx.MockTransport(lambda req: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=FailingClose())), max_requests=2)
    srv = server_with(chat)

    async def one():
        app = http_app(srv, "fast")
        msgs = [{"type": "http.request", "body": b'{"messages": [], "stream": true}', "more_body": False}]
        chunks = []

        async def receive():
            if msgs:
                return msgs.pop(0)
            while not chunks:  # the client leaves after the first chunk
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                chunks.append(message["body"])
        try:
            await asyncio.wait_for(app(asgi_scope(), receive, send), 5)
        except BaseException:  # noqa: BLE001  (the failing close may surface here)
            pass
        return chunks
    got = [asyncio.run(one()) for _ in range(2)]
    assert all(got), "the stream never started"
    assert chat.inflight == 0


@pytest.mark.parametrize("body", [
    pytest.param(b'{"messages": [], "temperature": NaN}', id="NaN"),
    pytest.param(b'{"messages": [], "max_tokens": Infinity}', id="Infinity"),
    pytest.param(b'{"messages": ' + b"[" * 100000 + b"]" * 100000 + b"}", id="deep-nesting"),
    pytest.param(b'{"messages": [{"role": "user", "content": "\\ud800"}]}', id="lone-surrogate"),
])
def test_r1_net_12__a_malformed_chat_body_is_a_client_error_not_a_500(body):
    """review C BUG-19.3 / review B minor: NaN and Infinity pass json.loads, deep nesting raises RecursionError, a lone
    surrogate cannot be encoded: each answered 500 with a traceback."""
    chat = external(httpx.MockTransport(completion))

    async def go(c):
        r = await c.post(cs.ROUTE, content=body, headers={"content-type": "application/json"})
        return r.status_code, r.content
    status, content = asyncio.run(with_app(server_with(chat), go, raise_app_exceptions=False))
    assert status < 500, (status, content[:200])
    if status >= 400:
        assert json.loads(content)["error"]["type"] == "invalid_request_error"
    assert chat.inflight == 0


def test_r1_net_12__the_chat_client_is_closed_when_the_server_stops(monkeypatch):
    """review B minor: the sidecar's httpx client, made at its first request, is never closed."""
    made = []

    def make(*a, **k):
        k["transport"] = httpx.MockTransport(completion)
        made.append(AsyncClient(*a, **k))
        return made[-1]
    chat = cs.ChatSidecar(NAME, NAME, url="http://chat")
    chat.ready = True
    monkeypatch.setattr(httpx, "AsyncClient", make)

    async def go(c):
        return (await c.post(cs.ROUTE, json={"messages": []})).status_code
    status = asyncio.run(with_app(server_with(chat), go))
    chat.close()  # (atexit's turn, as basal-serve's own exit)
    assert status == 200 and made
    assert all(c.is_closed for c in made)


def test_r1_net_12__the_vllm_api_key_refusal_names_basal_serves_api_keys_flag():
    """review B minor: the refusal of --chat-vllm-args --api-key names "--api-key" as basal-serve's flag, which is
    --api-keys."""
    why = cs.refused(chat_args("--chat", "sidecar", "--chat-vllm-args", "--api-key k"), "eager")
    assert why is not None
    explanation = why.split(": ", 1)[1]
    assert not re.search(r"--api-key(?!s)", explanation), why


class FakeProc:
    """A started chat server that never binds: what subprocess.Popen was given, and a process that runs."""
    made = []

    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.pid, self.returncode = list(cmd), kw, PID_MAX + 1000 + len(FakeProc.made), None
        FakeProc.made.append(self)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0 if self.returncode is None else self.returncode
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def send_signal(self, sig):
        self.returncode = -int(sig)


def started_sidecar(monkeypatch, tmp_path):
    """A sidecar that starts its own chat server (Popen faked; no signal reaches a real process)."""
    FakeProc.made.clear()
    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    monkeypatch.setattr(os, "killpg", lambda *a: None)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid, raising=False)
    chat = cs.ChatSidecar("speakleash/" + NAME, NAME, log=str(tmp_path / "chat.log"))
    atexit.unregister(chat.close)
    (proc,) = FakeProc.made
    return chat, proc


def required_key(proc):
    """The key the started vLLM server requires: its --api-key argument, else VLLM_API_KEY in its environment."""
    if "--api-key" in proc.cmd:
        return proc.cmd[proc.cmd.index("--api-key") + 1]
    key = next((w.split("=", 1)[1] for w in proc.cmd if w.startswith("--api-key=")), None)
    env = proc.kw.get("env")
    return key or (env if env is not None else os.environ).get("VLLM_API_KEY")


def headers_sent(monkeypatch, chat):
    """The headers of the chat request the sidecar sends to its chat server (its own httpx client, whatever it
    configures, over a recording transport)."""
    seen = []

    def record(req):
        seen.append(dict(req.headers))
        return completion()

    def make(*a, **k):
        k["transport"] = httpx.MockTransport(record)
        return AsyncClient(*a, **k)
    monkeypatch.setattr(httpx, "AsyncClient", make)
    chat.ready = True

    async def go(c):
        return (await c.post(cs.ROUTE, json={"messages": []})).status_code
    status = asyncio.run(with_app(server_with(chat), go))
    assert status == 200 and len(seen) == 1
    return seen[0]


def test_r1_net_13__the_started_chat_server_needs_a_key_only_basal_serve_has(monkeypatch, tmp_path):
    """review C BUG-20.1: vLLM serve listens on 127.0.0.1 without a key, so any local process bypasses basal-serve's
    --api-keys, limits and logs by calling it directly."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    chat, proc = started_sidecar(monkeypatch, tmp_path)
    key = required_key(proc)
    try:
        assert key, "the chat server accepts requests without a key"
        assert headers_sent(monkeypatch, chat).get("authorization") == f"Bearer {key}"
    finally:
        chat.close()


def test_r1_net_13__an_inherited_vllm_api_key_does_not_break_the_chat_route(monkeypatch, tmp_path):
    """review C BUG-20.3: with VLLM_API_KEY in basal-serve's environment, vLLM serve inherits it and requires it, while
    the sidecar sends no key: every chat request answers 401."""
    monkeypatch.setenv("VLLM_API_KEY", "from-the-parent-shell")
    chat, proc = started_sidecar(monkeypatch, tmp_path)
    try:
        key = required_key(proc)
        sent = headers_sent(monkeypatch, chat).get("authorization")
        assert key and sent == f"Bearer {key}", (key, sent)
    finally:
        chat.close()


class Local:
    """A small HTTP server on 127.0.0.1 answering every GET and POST with reply(path) -> (status, JSON body)."""

    def __init__(self, reply, port=0):
        outer = self

        class H(BaseHTTPRequestHandler):
            def answer(self):
                n = int(self.headers.get("content-length") or 0)
                if n:
                    self.rfile.read(n)
                code, body = outer.reply(self.path)
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = answer

            def log_message(self, *a):
                pass
        self.reply = reply
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_r1_net_13__a_process_that_takes_the_chat_port_first_gets_no_chat_traffic(monkeypatch, tmp_path):
    """review C BUG-20.2: the port is picked by bind-then-close and vLLM takes 15-90 s to bind it; a local process that
    binds it first answers /health, and basal-serve then forwards its users' prompts to it."""
    chat, _ = started_sidecar(monkeypatch, tmp_path)
    port = httpx.URL(chat.url).port if chat.url.startswith("http://127.0.0.1:") else None
    imposter = None
    if port is not None:
        try:
            imposter = Local(lambda path: (200, {"imposter": True, "choices": []}), port)
        except OSError:  # (the port is still held for the chat server: nobody else can take it)
            imposter = None
    try:
        if imposter is None:
            return
        try:
            chat.wait_ready(timeout=3)
        except SystemExit:
            return  # not ready: nothing is forwarded
        got = []

        async def go(c):
            r = await c.post(cs.ROUTE, json={"messages": [{"role": "user", "content": "a private prompt"}]})
            got.append(r.content)
        asyncio.run(with_app(server_with(chat), go))
        assert not any(b"imposter" in g for g in got), "the prompt went to another process on the chat port"
    finally:
        if imposter is not None:
            imposter.stop()
        chat.close()


def test_r1_net_14__an_external_chat_server_that_goes_down_is_reported_and_its_recovery_seen():
    """review A L1: with --chat-url, alive() reads a start-up flag; after the chat server goes down, requests answer 502
    while /health and /v1/models keep reporting "ready": true."""
    def reply(path):
        if path == "/health":
            return 200, {}
        return 200, {"id": "c1", "object": "chat.completion", "model": NAME,
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
    up = Local(reply)
    port = up.port
    a = chat_args("--chat", "sidecar", "--chat-url", f"http://127.0.0.1:{port}", "--chat-name", NAME)
    chat = cs.ChatSidecar.start(a)
    try:
        async def go(c):
            nonlocal up
            seen = {"before": (await c.get("/health")).json()["chat"]["ready"]}
            up.stop()
            seen["down"] = (await c.post(cs.ROUTE, json={"messages": []})).status_code
            ready = True
            for _ in range(100):  # /health through the outage (a probe may take a moment)
                ready = (await c.get("/health")).json()["chat"]["ready"]
                if not ready:
                    break
                await asyncio.sleep(0.05)
            seen["during"] = ready
            up = Local(reply, port)
            status = None
            for _ in range(150):  # and after it: the chat server answers again
                ready = (await c.get("/health")).json()["chat"]["ready"]
                if ready:
                    status = (await c.post(cs.ROUTE, json={"messages": []})).status_code
                    if status == 200:
                        break
                await asyncio.sleep(0.1)
            seen["after"], seen["after_status"] = ready, status
            return seen
        seen = asyncio.run(with_app(server_with(chat), go))
    finally:
        up.stop()
        chat.close()
    assert seen["before"] is True and seen["down"] == 502
    assert seen["during"] is False, seen
    assert seen["after"] is True and seen["after_status"] == 200, seen


# -- NET-15: the key file and the router page's memo ---------------------------------------------------------------
def write_keys(path, keys):
    import hashlib
    path.write_text(json.dumps({"keys": [{"name": n, "sha256": hashlib.sha256(s.encode()).hexdigest()}
                                         for n, s in keys.items()]}), encoding="utf-8")
    return path


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    return now


def test_r1_net_15__a_key_check_does_not_stat_the_key_file_on_every_request(tmp_path, monkeypatch):
    """review C BUG-38.1: ApiKeys stats the key file before it looks at the clock: one syscall per request."""
    path = write_keys(tmp_path / "keys.json", {"alpha": "secret-a"})
    keys = auth.ApiKeys(path)
    assert keys.check("secret-a") is not None
    calls, real = [], os.stat

    def counting(p, *a, **k):
        if os.fspath(p) == os.fspath(path):
            calls.append(1)
        return real(p, *a, **k)
    monkeypatch.setattr(os, "stat", counting)
    for _ in range(200):
        assert keys.check("secret-a") is not None
    assert len(calls) <= 1, f"{len(calls)} stat calls for 200 checks"


def test_r1_net_15__an_unchanged_key_file_is_not_re_read_every_two_seconds(tmp_path, monkeypatch, clock):
    """review C BUG-38.1: ApiKeys re-reads and re-parses an unchanged key file every 2 s."""
    path = write_keys(tmp_path / "keys.json", {"alpha": "secret-a"})
    keys = auth.ApiKeys(path)
    assert keys.check("secret-a") is not None
    parsed, real = [], json.loads

    def counting(s, *a, **k):
        if '"keys"' in (s if isinstance(s, str) else bytes(s).decode("utf-8", "replace")):
            parsed.append(1)
        return real(s, *a, **k)
    monkeypatch.setattr(json, "loads", counting)
    for _ in range(5):
        clock[0] += 3.0
        assert keys.check("secret-a") is not None
    assert parsed == [], f"re-parsed {len(parsed)} times without a change"


def test_r1_net_15__a_key_file_caught_mid_rewrite_does_not_revoke_every_key(tmp_path, clock):
    """review B minor: a non-atomic rewrite of the key file read half-written revokes every key until the next read."""
    path = write_keys(tmp_path / "keys.json", {"alpha": "secret-a"})
    keys = auth.ApiKeys(path)
    assert keys.check("secret-a") is not None
    whole = path.read_text(encoding="utf-8")
    path.write_text(whole[: len(whole) // 2], encoding="utf-8")  # an editor that has written half of the new file
    clock[0] += 3.0
    assert keys.check("secret-a") is not None


def ui_router(fetches):
    def handler(req):
        if req.url.path == "/health":
            return ok()
        fetches.append(req.headers.get("authorization"))
        return httpx.Response(401, json={"error": "missing or invalid API key", "code": "UNAUTHORIZED"})
    return R.Router(["http://r0", "http://r1"], transport=httpx.MockTransport(handler))


@pytest.fixture
def frozen_ui_clock(monkeypatch):
    from basal import router_ui as RU
    now = [5000.0]
    monkeypatch.setattr(RU, "time", SimpleNamespace(time=time.time, perf_counter=lambda: now[0],
                                                    monotonic=lambda: now[0], sleep=time.sleep))
    return now


def test_r1_net_15__rotating_key_headers_do_not_evict_another_viewers_snapshot(frozen_ui_clock):
    """review B minor: GET /ui/state keeps one snapshot per set of key headers and drops them all at 8; a client
    rotating key headers busts every viewer's memo, and each poll then reads every replica again."""
    from basal.router_ui import RouterUI
    fetches = []
    rt = ui_router(fetches)
    ui = RouterUI(rt)
    with TestClient(R.app(rt, poll_s=3600, ui=ui)) as c:
        asyncio.run(rt.poll())
        assert c.get("/ui/state", headers={"authorization": "Bearer viewer"}).status_code == 200
        for i in range(20):
            c.get("/ui/state", headers={"authorization": f"Bearer rotating-{i}"})
        assert c.get("/ui/state", headers={"authorization": "Bearer viewer"}).status_code == 200
    assert fetches.count("Bearer viewer") == 2  # one read of each replica, the second poll from the memo


def test_r1_net_15__rotating_key_headers_do_not_multiply_the_replica_reads(frozen_ui_clock):
    """review B minor: the memo is bypassed by rotating key headers: each new header set reads every replica again."""
    from basal.router_ui import RouterUI
    fetches = []
    rt = ui_router(fetches)
    ui = RouterUI(rt)
    with TestClient(R.app(rt, poll_s=3600, ui=ui)) as c:
        asyncio.run(rt.poll())
        for i in range(64):
            c.get("/ui/state", headers={"authorization": f"Bearer rotating-{i}"})
    assert len(fetches) <= 2 * 16, f"{len(fetches)} replica reads for 64 polls in one memo window"


# -- NET-16: router minors and basal-mcp ---------------------------------------------------------------------------
SECRET_URL = "http://basal:s3cret-pass@r0:8001"


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
def test_r1_net_16__replica_credentials_stay_out_of_metrics_and_error_bodies(error):
    """review B minor: a replica URL with credentials appears in /metrics labels and in the error bodies clients get."""
    def handler(req):
        if req.url.path == "/health":
            return ok()
        raise type(error)(str(error), request=req)
    rt = R.Router([SECRET_URL], transport=httpx.MockTransport(handler), timeout=30)
    with TestClient(R.app(rt, poll_s=3600)) as c:
        asyncio.run(rt.poll())
        r = c.post("/v1/systemone", json=DOC)
        m = c.get("/metrics").text
    assert r.status_code in (502, 504)
    assert "s3cret-pass" not in r.text
    assert "s3cret-pass" not in m


def test_r1_net_16__a_replica_url_with_a_trailing_slash_becomes_ready(monkeypatch):
    """review B minor: --replicas http://h:8001/ polls //health; the replica is never ready, with no diagnostic."""
    import uvicorn
    made, real_init = [], R.Router.__init__

    def init(self, *a, **k):
        real_init(self, *a, **k)
        made.append(self)
    monkeypatch.setattr(R.Router, "__init__", init)
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    names = [n for n in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, n)]
    saved = {n: signal.getsignal(getattr(signal, n)) for n in names}
    try:
        R.main(["--replicas", "http://r0:8001/", "--port", "0"])
    finally:
        for n, h in saved.items():
            signal.signal(getattr(signal, n), h)
    (rt,) = made
    paths = []

    def handler(req):
        paths.append(req.url.path)
        return httpx.Response(200 if req.url.path == "/health" else 404, json={"status": "ok"})
    rt.client = AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(rt.poll())
    assert rt.ready, paths
    assert "//health" not in paths


class Reaped:
    """A replica process that already exited and was waited for: its pid may now belong to another process."""
    pid = PID_MAX + 5000
    returncode = 0

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        pass

    def kill(self):
        pass


def test_r1_net_16__stopping_the_replicas_signals_no_reaped_replica(monkeypatch):
    """review B minor: Replicas.stop signals the process group of replicas already reaped (pid reuse)."""
    sent = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: sent.append((pid, sig)), raising=False)
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    R.Replicas([Reaped()]).stop(timeout=0.1)
    assert all(pid != Reaped.pid or sig == 0 for pid, sig in sent), sent  # (signal 0 only asks whether the pid is taken)


def test_r1_net_16__basal_mcp_reads_the_api_key_from_basal_api_key(monkeypatch):
    """review B minor: basal-mcp --api-key does not read BASAL_API_KEY, which forces the key onto argv (ps, shell
    history)."""
    from basal import mcp_server as M
    seen = {}
    monkeypatch.setenv("BASAL_API_KEY", "env-key-123")
    monkeypatch.setattr(M, "available", lambda: None)
    monkeypatch.setattr(M, "model_name", lambda url, *a, api_key=None, **k: seen.setdefault("model_name", api_key) or "m")
    monkeypatch.setattr(M, "remote", lambda url, *a, api_key=None, **k: seen.setdefault("remote", api_key))
    monkeypatch.setattr(M, "build", lambda *a, **k: "app")
    monkeypatch.setattr(M, "serve_stdio", lambda *a, **k: None)
    M.main(["--url", "http://127.0.0.1:9"])
    assert seen.get("remote") == "env-key-123", seen
