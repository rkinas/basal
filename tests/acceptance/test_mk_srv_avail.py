"""Acceptance tests for the availability findings of the second 3.0.5 review (MK-H2, MK-M1 to MK-M6, MK-M9, MK-M13):
each test replays the reviewer's scenario through basal-serve's own surface (its parser, Server on the stub engine,
http_app / served_app, uvicorn on a local port, main() in a fresh process) and checks the behaviour the review asks
for, not one particular fix."""
import asyncio
import json
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import torch
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

import basal.server as server_module
from basal.server import Server, http_app, parse_cli, parser, served_app
from tests.test_calibrate import SHIPPED, StubBackend
from tests.test_http_status import BODY, AppServer, Engine, on_app
from tests.test_server import Tok

ROOT = Path(__file__).resolve().parents[2]  # the tree under test (its basal, its tests)
STALLED = 4  # the reviewer's --max-requests 4 with four idle uploads


# -- helpers ------------------------------------------------------------------------------------------------------
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Served:
    """An ASGI app under uvicorn on a free local port, in a thread of its own (as basal-serve runs it)."""

    def __init__(self, app):
        import uvicorn
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error",
                                                    timeout_graceful_shutdown=2))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(1000):
            if self.server.started:
                return self
            time.sleep(0.01)
        raise RuntimeError("the server did not start")

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(10)


def stalled_uploads(port, path, n=STALLED):
    """n connections that send a POST's headers with a Content-Length and never send the body (the reviewer's idle
    uploads)."""
    socks = []
    for _ in range(n):
        s = socket.create_connection(("127.0.0.1", port), timeout=30)
        s.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
                  f"Content-Length: 4096\r\n\r\n".encode())
        socks.append(s)
    time.sleep(0.3)  # (each is admitted and waits for its body)
    return socks


def first_success(url, path, body, within):
    """POST body every 0.25 s until one answers 200 -> (seconds until then or None, the status codes seen)."""
    seen, t0 = [], time.monotonic()
    with httpx.Client(trust_env=False, timeout=10) as c:
        while time.monotonic() - t0 < within:
            r = c.post(url + path, json=body)
            seen.append(r.status_code)
            if r.status_code == 200:
                return time.monotonic() - t0, seen
            time.sleep(0.25)
    return None, seen


def timeout_options(options, *existing):
    """The timeout options of a parser that the reviewed code did not have (existing: those it had): the knob a fix
    may have added to bound how long a request body may take to arrive, given the test's deadline."""
    return sorted(o for o in options if "timeout" in o and o not in existing)


def serve_options():
    return {s for act in parser()._actions for s in act.option_strings}


def body_deadline(monkeypatch, seconds=2.0):
    """A body deadline a fix may have added as a module setting rather than an option (the review: 30-60 s by
    default) is given the test's 2 s: any number named like *BODY*TIMEOUT* in the modules that read request bodies.
    The reviewed code has none, so this changes nothing there."""
    import basal.chat_sidecar
    import basal.request
    import basal.router
    for mod in (basal.request, server_module, basal.router, basal.chat_sidecar):
        for name in dir(mod):
            if re.fullmatch(r"[A-Z_]*BODY[A-Z_]*TIMEOUT[A-Z_]*", name) and isinstance(getattr(mod, name), (int, float)):
                monkeypatch.setattr(mod, name, seconds)


@pytest.fixture
def stub_model(tmp_path, monkeypatch):
    """A model folder with a shipped CALIBRATION.json, served by the stub engine behind --mode eager (as
    tests/test_serve_start.py starts basal-serve)."""
    md = tmp_path / "model"
    md.mkdir()
    (md / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: md)
    monkeypatch.setattr(server_module, "EagerBackend", StubBackend)
    return md


class Stall:
    """The longest time the event loop went without running a 5 ms ticker, over the block it is used in."""

    async def __aenter__(self):
        self.gaps, self.stop = [0.0], False

        async def tick():
            last = time.perf_counter()
            while not self.stop:
                await asyncio.sleep(0.005)
                now = time.perf_counter()
                self.gaps.append(now - last)
                last = now
        self.task = asyncio.get_running_loop().create_task(tick())
        await asyncio.sleep(0.02)  # (the ticker runs before the request does)
        return self

    async def __aexit__(self, *_):
        await asyncio.sleep(0.02)
        self.stop = True
        await self.task

    @property
    def longest(self):
        return max(self.gaps)


REQ = {"state": "Klient: od wczoraj nie mogę zalogować się do bankowości internetowej.",
       "questions": {"dept": {"type": "choice", "instructions": "Do którego działu skierować zgłoszenie?",
                              "criteria": {"cards": "Reklamacje kart ~0.2", "online": "Bankowość elektroniczna ~0.8"}}}}


# -- MK-H2: idle uploads must not hold every --max-requests place -------------------------------------------------
def test_mk_h2__server_idle_uploads_do_not_hold_every_place(stub_model, monkeypatch):
    """basal-serve --max-requests 4 --request-timeout 2 with four connections that send headers and no body: the
    review found 503 OVERLOADED for everyone after 1, 10 and 30 s. Their places must come back within the request's
    deadline (or a body deadline the fix added, given the same 2 s), so an ordinary request is answered."""
    body_deadline(monkeypatch)
    extra = [x for o in timeout_options(serve_options(), "--request-timeout") for x in (o, "2")]
    a = parse_cli(["--mode", "eager", "--model", "basal-stub", "--host", "127.0.0.1", "--max-requests", "4",
                   "--request-timeout", "2", *extra])
    srv = Server(a)
    with Served(served_app(srv, a)) as s:
        socks = stalled_uploads(s.port, "/v1/systemone")
        try:
            took, seen = first_success(s.url, "/v1/systemone", REQ, within=10)
        finally:
            for x in socks:
                x.close()
    assert took is not None, f"every request refused while {STALLED} uploads stalled: {seen[:3]}...{seen[-3:]}"


def test_mk_h2__router_idle_uploads_do_not_hold_every_place(monkeypatch, capsys):
    """basal-router --max-requests 4 (the same shape, router.py: the place taken, then the body awaited with no
    deadline): four idle uploads must not leave the router answering 503 to everyone."""
    body_deadline(monkeypatch)
    import uvicorn

    from basal import router as R
    with pytest.raises(SystemExit):
        R.main(["--help"])
    options = set(re.findall(r"--[a-z][a-z-]+", capsys.readouterr().out))
    extra = [x for o in timeout_options(options, "--replica-timeout", "--fallback-timeout") for x in (o, "2")]

    async def health(_):
        return JSONResponse({"status": "ok", "running": 0, "queued": 0})

    async def decide(request):
        await request.body()
        return JSONResponse({"model": "basal-test", "answers": {}})
    replica = Starlette(routes=[Route("/health", health), Route("/v1/systemone", decide, methods=["POST"])])
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **k: seen.update(app=app))
    monkeypatch.setattr(signal, "signal", lambda *a, **k: None)  # (main's handlers stay out of the test process)
    with Served(replica) as rep:
        R.main(["--replicas", rep.url, "--host", "127.0.0.1", "--port", "0", "--max-requests", "4",
                "--replica-timeout", "2", *extra])
        with Served(seen["app"]) as s:
            first_success(s.url, "/v1/systemone", BODY, within=5)  # (the replica found ready)
            socks = stalled_uploads(s.port, "/v1/systemone")
            try:
                took, codes = first_success(s.url, "/v1/systemone", BODY, within=10)
            finally:
                for x in socks:
                    x.close()
    assert took is not None, f"every request refused while {STALLED} uploads stalled: {codes[:3]}...{codes[-3:]}"


def test_mk_h2__chat_sidecar_idle_uploads_do_not_hold_every_place(stub_model, monkeypatch):
    """--chat sidecar --chat-max-requests 2 (chat_sidecar.py: the place taken, then the body awaited with no
    deadline): two idle chat uploads must not leave POST /v1/chat/completions at 503 for everyone."""
    body_deadline(monkeypatch)
    from basal.chat_sidecar import ChatSidecar

    async def health(_):
        return JSONResponse({})

    async def chat(request):
        body = json.loads(await request.body())
        return JSONResponse({"id": "c1", "object": "chat.completion", "model": body["model"],
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                          "finish_reason": "stop"}]})
    upstream = Starlette(routes=[Route("/health", health), Route("/v1/chat/completions", chat, methods=["POST"])])
    extra = [x for o in timeout_options(serve_options(), "--request-timeout") for x in (o, "2")]
    with Served(upstream) as up:
        a = parse_cli(["--mode", "eager", "--model", "basal-stub", "--host", "127.0.0.1", "--chat", "sidecar",
                       "--chat-url", up.url, "--chat-name", "chat-model", "--chat-max-requests", "2",
                       "--request-timeout", "2", *extra])
        chat_server = ChatSidecar.start(a)  # (as main starts it, before the engine)
        srv = Server(a)
        srv.chat_sidecar = chat_server
        msg = {"model": "x", "messages": [{"role": "user", "content": "Dzień dobry"}]}
        with Served(served_app(srv, a)) as s:
            socks = stalled_uploads(s.port, "/v1/chat/completions", n=2)
            try:
                took, codes = first_success(s.url, "/v1/chat/completions", msg, within=10)
            finally:
                for x in socks:
                    x.close()
    assert took is not None, f"every chat request refused while 2 uploads stalled: {codes[:3]}...{codes[-3:]}"


# -- MK-M1: "errors": "per_question" over a dependency chain ------------------------------------------------------
def chain(n, reverse):
    """n questions in a depends_on chain whose one invalid question (a choice with one option) is last (reverse: each
    names the next) or first (each names the previous)."""
    bad = {"type": "choice", "instructions": "Zła?", "criteria": {"a": "A"}}
    if reverse:
        qs = {f"q{i}": {"type": "noul", "instructions": f"Q{i}?", "depends_on": [f"q{i + 1}"]} for i in range(n - 1)}
        qs[f"q{n - 1}"] = bad
    else:
        qs = {"q0": bad, **{f"q{i}": {"type": "noul", "instructions": f"Q{i}?", "depends_on": [f"q{i - 1}"]}
                            for i in range(1, n)}}
    return {"state": "s", "questions": qs, "errors": "per_question"}


def held_loop(srv, path, body, prepare=None):
    """POST body to http_app -> (response, longest event-loop stall in seconds)."""
    async def go(c):
        if prepare:
            prepare()
        async with Stall() as st:
            r = await c.post(path, json=body)
        return r, st.longest
    return asyncio.run(on_app(srv, go))


def test_mk_m1__a_reverse_dependency_chain_does_not_hold_the_event_loop():
    """The reviewer's chain (4,096 there; 2,048 here, which already held the loop about 2 s): a question per link,
    each depending on the next, the last one invalid. Every question is answered with its error, and the event loop
    is held no longer than for the same chain in the order a single pass resolves (linear work)."""
    n = 2048
    # (a busy machine only lengthens a stall: the reference is the shortest of three runs of the linear order, and
    # the reverse chain is measured again, up to three times in all, while it is over the bound)
    runs = [held_loop(AppServer(Engine()), "/v1/systemone", chain(n, reverse=False)) for _ in range(3)]
    assert all(r_lin.status_code == 200 for r_lin, _ in runs)
    linear = min(s for _, s in runs)
    bound, stalls = max(0.5, 5 * linear), []
    for _ in range(3):
        r, stall = held_loop(AppServer(Engine()), "/v1/systemone", chain(n, reverse=True))
        assert r.status_code == 200
        assert len(r.json()["usage"]["errors"]) == n and "depends on question" in r.json()["answers"]["q0"]["error"]
        stalls.append(stall)
        if stall < bound:
            break
    assert min(stalls) < bound, f"event loop held {min(stalls):.2f} s (the linear order: {linear:.2f} s)"


# -- MK-M2: one request must not allocate many times its size -----------------------------------------------------
M2_CHILD = """
import asyncio, json, resource, sys, tracemalloc
from pathlib import Path
import httpx
from basal import server
from tests.test_calibrate import SHIPPED, StubBackend
md = Path(sys.argv[1])
md.mkdir()
(md / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
server.resolve = lambda *_, **__: md
server.EagerBackend = StubBackend
a = server.parse_cli(["--mode", "eager", "--model", "basal-stub", "--host", "127.0.0.1"])  # every limit at its default
app = server.served_app(server.Server(a), a)
body = b"[" + b"[]," * ((int(sys.argv[2]) * 2**20 - 3) // 3) + b"[]]"  # small JSON containers


def peak():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


async def go():
    before = peak()
    tracemalloc.start()  # (Python's own count: a busy machine that compresses or swaps pages lowers the RSS)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as c:
        r = await c.post("/v1/systemone", content=body, headers={"content-type": "application/json"})
    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"status": r.status_code, "grew": traced, "rss_grew": peak() - before, "size": len(body)}
print("RESULT " + json.dumps(asyncio.run(go())))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="peak memory read with the resource module")
def test_mk_m2__a_body_of_small_containers_is_not_amplified_in_memory(tmp_path):
    """The reviewer's 32 MiB body of small JSON containers to a server with its default limits cost 730-820 MiB: one
    request allocated about 23 times its size. With the default options it must be refused or read within a small
    multiple of its size (a smaller default --max-body-mb, or a bound on the values before json.loads). Measured
    with tracemalloc, which a busy machine cannot lower as it lowers the RSS."""
    out = subprocess.run([sys.executable, "-c", M2_CHILD, str(tmp_path / "model"), "32"], cwd=ROOT,
                         capture_output=True, text=True, timeout=300)
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, out.stderr[-2000:]
    res = json.loads(line[-1][len("RESULT "):])
    assert res["status"] in (200, 413, 422), res  # (read whole, or refused for its size or its values)
    assert res["grew"] < 8 * res["size"], f"Python allocations peaked {res['grew'] / 2**20:.0f} MiB above the " \
                                         f"start for a {res['size'] / 2**20:.0f} MiB body " \
                                         f"({res['grew'] / res['size']:.1f}x; RSS {res['rss_grew'] / 2**20:.0f} MiB)"


def test_mk_m2__a_body_of_small_containers_does_not_hold_the_event_loop():
    """The same 32 MiB body of small JSON containers held the event loop about 1 s while it was parsed and checked
    (the review: run check_json off the loop for large bodies), so /health and every other request waited. It must
    not hold the loop for more than a fraction of a second (a busy machine only lengthens a stall: measured again, up
    to three times in all, while it is over the bound). The containers ride in an ordinary request, under a field
    the server does not read."""
    body = json.dumps(BODY).encode()[:-1] + b', "x": [' + b"[]," * (32 * 2**20 // 3) + b"[]]}"

    async def go(c):
        async with Stall() as st:
            r = await c.post("/v1/systemone", content=body, headers={"content-type": "application/json"})
        return r, st.longest
    stalls = []
    for _ in range(3):
        r, stall = asyncio.run(on_app(AppServer(Engine()), go))
        assert r.status_code in (200, 413, 422), r.text[:300]
        stalls.append(stall)
        if stall < 0.4:
            break
    assert min(stalls) < 0.4, f"event loop held {min(stalls):.2f} s"


# -- MK-M3: prompt text bounded before it is tokenized ------------------------------------------------------------
class RecordingTok(Tok):
    """The character-level stub tokenizer (every token one character long), with the surface of a Hugging Face
    tokenizer, recording the longest text it was asked to tokenize."""
    longest = 0
    VOCAB = {chr(i): i for i in range(32, 0x250)}

    def __call__(self, text, add_special_tokens=False):
        n = max(map(len, text), default=0) if isinstance(text, list) else len(text)
        RecordingTok.longest = max(RecordingTok.longest, n)
        return super().__call__(text, add_special_tokens)

    def get_vocab(self):
        return dict(self.VOCAB)

    def __len__(self):
        return len(self.VOCAB)

    vocab_size = property(__len__)
    all_special_tokens, all_special_ids = [], []

    def convert_ids_to_tokens(self, ids):
        return chr(ids) if isinstance(ids, int) else [chr(i) for i in ids]

    def decode(self, ids, **_):
        return "".join(map(chr, ids))

    @property
    def backend_tokenizer(self):
        """The fast tokenizer behind it, as a Hugging Face tokenizer has one: a BPE with byte fallback over the same
        one-character vocabulary (the kind of the served models' tokenizers), no normalizer or pre-tokenizer."""
        from tokenizers import Tokenizer, models
        return Tokenizer(models.BPE(vocab=self.get_vocab(), merges=[], byte_fallback=True))


class RecordingBackend(StubBackend):
    def __init__(self, *_, **__):
        self.tok = RecordingTok()


@pytest.mark.parametrize("overflow", [
    pytest.param(None, marks=pytest.mark.xfail(strict=True, reason="MK-M3: for 3.1: pre-cutting the state "
                                               "under --context-overflow truncate before it is "
                                               "tokenized")),
    "refuse"])
def test_mk_m3__a_state_far_over_the_context_is_not_tokenized_whole(stub_model, monkeypatch, overflow):
    """A model with an 8,192-token context whose longest token is one character: a 4 MiB state cannot fit. The whole
    text went through the tokenizer in the single preparation thread (ahead of every other long request) and was
    only then cut (--context-overflow truncate, the default) or refused (refuse). The review asks that it be cut or
    refused before that: the tokenizer must never be given the whole state."""
    (stub_model / "config.json").write_text(json.dumps({"max_position_embeddings": 8192}), encoding="utf-8")
    monkeypatch.setattr(server_module, "EagerBackend", RecordingBackend)
    srv = Server(parse_cli(["--mode", "eager", "--model", "basal-stub",
                            *(["--context-overflow", overflow] if overflow else [])]))
    state = "Faktura nr 1/2026 na kwotę 1 250,00 zł. " * (4 * 2**20 // 40)

    async def go(c):
        # (a running server: an ordinary request first, so the long one is not the first, which reads the token ids
        # of the answer letters once from its own prompt)
        assert (await c.post("/v1/systemone", json=REQ)).status_code == 200
        RecordingTok.longest = 0
        return await c.post("/v1/systemone", json={"state": state, "questions": REQ["questions"]})
    r = asyncio.run(on_app(srv, go))
    assert r.status_code == (422 if overflow == "refuse" else 200), r.text[:300]
    assert RecordingTok.longest < 2**20, f"the tokenizer was given {RecordingTok.longest} characters"


# -- MK-M4: facts must not run ahead of engine calls in the same executor -----------------------------------------
def test_mk_m4__facts_requests_do_not_delay_a_small_requests_engine_call():
    """Concurrent "facts": "auto" requests with 1 MB states ran in the event loop's default executor, ahead of the
    engine calls of every other request (the review: a small request from 0.001 s to 17.5 s with 48 of them). Here
    the default executor has two threads (a small machine) and four such requests run: a small request sent after
    them must not wait for their facts."""
    srv = AppServer(Engine())
    srv.context = None
    state = ("Termin płatności 15.01.2026, kwota 1 250,00 zł brutto, VAT 23%. " * 20000)[:1_000_000]

    async def go(c):
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(2))
        t0 = time.perf_counter()
        big = [asyncio.create_task(c.post("/v1/systemone", json=dict(BODY, state=state, facts="auto")))
               for _ in range(4)]
        await asyncio.sleep(0.05)
        t1 = time.perf_counter()
        small = await c.post("/v1/systemone", json=BODY)
        waited = time.perf_counter() - t1
        done = await asyncio.gather(*big)
        return small, waited, done, time.perf_counter() - t0
    small, waited, done, total = asyncio.run(on_app(srv, go))
    assert small.status_code == 200 and all(r.status_code == 200 for r in done)
    assert waited < 0.25 * total, f"the small request waited {waited:.2f} s of the facts requests' {total:.2f} s"


# -- MK-M5: --chat-classify on, a table of zeros ------------------------------------------------------------------
def test_mk_m5__a_table_of_zeros_does_not_hold_the_event_loop():
    """--chat-classify on: the options and a large table of zeros in the user message (no malice needed). The "0
    means none" search held the event loop about 1 s per MiB; with 1 MiB of "0 " it must not hold it for more than
    a fraction of a second."""
    srv = AppServer(Engine())
    srv.chat_classify = True
    srv.context = None
    user = "Sklasyfikuj tabelę:\n1. Faktura\n2. Reklamacja\n" + "0 " * 2**19
    r, stall = held_loop(srv, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": user}]})
    assert r.status_code == 200, r.text[:300]
    assert stall < 0.4, f"event loop held {stall:.2f} s"


# -- MK-M6: SIGTERM and SIGHUP of basal-serve ---------------------------------------------------------------------
SERVE = """
import atexit, sys
from pathlib import Path
from basal import server
from tests.test_calibrate import StubBackend
model, port, marker = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
atexit.register(lambda: marker.write_text("exit handlers ran", encoding="utf-8"))
server.resolve = lambda *_, **__: model
server.EagerBackend = StubBackend
sys.argv = ["basal-serve", "--mode", "eager", "--model", "basal-stub", "--host", "127.0.0.1", "--port", port,
            *sys.argv[4:]]
server.main()
"""


def start_serve(tmp_path, extra=()):
    """basal-serve's main() in a fresh process on the stub engine -> (process, port, marker of its exit handlers)."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    port, marker = free_port(), tmp_path / "exit-handlers"
    log = open(tmp_path / "serve.log", "wb")
    p = subprocess.Popen([sys.executable, "-c", SERVE, str(model), str(port), str(marker), *extra], cwd=ROOT,
                         stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline and p.poll() is None:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2, trust_env=False).status_code == 200:
                return p, port, marker
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    p.kill()
    raise AssertionError((tmp_path / "serve.log").read_text(encoding="utf-8", errors="replace"))


def ended(p, within):
    try:
        p.wait(timeout=within)
        return True
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(10)
        return False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_mk_m6__sigterm_ends_the_server_within_a_bound_with_a_connection_open(tmp_path):
    """docker stop: SIGTERM, then SIGKILL after 10 s. With a request still open (an upload in progress), basal-serve
    waited without bound for it, so the container was killed and the exit handlers never ran. It must end within
    the grace period (a shutdown timeout the fix added, given 2 s) and run them."""
    opts = set(timeout_options(serve_options(), "--request-timeout")) | {
        o for o in serve_options() if any(w in o for w in ("shutdown", "grace", "drain")) and "timeout" in o}
    extra = [x for o in sorted(opts) for x in (o, "2")]
    p, port, marker = start_serve(tmp_path, extra)
    socks = stalled_uploads(port, "/v1/systemone", n=1)
    try:
        p.send_signal(signal.SIGTERM)
        done = ended(p, within=10)
    finally:
        for x in socks:
            x.close()
    assert done, "basal-serve still running 10 s after SIGTERM with one request open"
    assert marker.exists(), "the exit handlers did not run"


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX signals")
def test_mk_m6__sighup_runs_the_exit_handlers(tmp_path):
    """SIGHUP (a closed terminal, a supervisor) ended basal-serve at once, without its exit handlers (the router
    handles it); it must be handled as SIGTERM is."""
    p, _port, marker = start_serve(tmp_path)
    p.send_signal(signal.SIGHUP)
    assert ended(p, within=10), "basal-serve still running 10 s after SIGHUP"
    assert marker.exists(), "the exit handlers did not run on SIGHUP"


# -- MK-M9: MCP tool calls go through the server's error path -----------------------------------------------------
MCP_HEAD = {"accept": "application/json, text/event-stream", "content-type": "application/json",
            "mcp-protocol-version": "2025-06-18"}
MCP_CALL = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "decide", "arguments": {"state": "Faktura 1240 zł.", "question": "Zatwierdzić?",
                                                       "type": "noul"}}}


def mcp_failure(error):
    """basal-serve --mcp on (its /mcp next to the HTTP API, one app): a tool call whose engine call raises error ->
    (the JSON-RPC result, GET /metrics afterwards)."""
    pytest.importorskip("mcp")
    from basal import mcp_server
    srv = AppServer(Engine(error=error))
    app = http_app(srv, "fast", mcp=mcp_server.http(srv, "127.0.0.1"))
    with Served(app) as s, httpx.Client(trust_env=False, timeout=30) as c:
        r = c.post(s.url + "/mcp", json=MCP_CALL, headers=dict(MCP_HEAD, host=f"127.0.0.1:{s.port}"))
        metrics = c.get(s.url + "/metrics").text
    assert r.status_code == 200, r.text
    return r.json()["result"], metrics


def counted(metrics):
    values = {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in metrics.splitlines()
              if line and not line.startswith("#")}
    return values.get("basal_requests_failed_total", 0), values.get('basal_request_errors_total{code="INTERNAL_ERROR"}',
                                                                    0)


def test_mk_m9__an_mcp_tool_call_does_not_leak_internal_error_text_and_is_logged_and_counted(capfd):
    """An internal error in an MCP tool call reached the agent verbatim (paths, driver messages), was not logged and
    not counted in /metrics. It must be answered as POST /v1/systemone answers it: a message without the internal
    text, the cause in the server's log, the failure counted."""
    secret = "CUDNN_STATUS_INTERNAL_ERROR in /opt/private/build/libcudnn_engines.so.9"
    result, metrics = mcp_failure(RuntimeError(secret))
    text = json.dumps(result)
    assert result.get("isError") is True
    assert "/opt/private" not in text and "CUDNN_STATUS_INTERNAL_ERROR" not in text, text
    assert "CUDNN_STATUS_INTERNAL_ERROR" in capfd.readouterr().err, "the cause is not in the server's log"
    failed, internal = counted(metrics)
    assert failed >= 1 and internal >= 1, "the failed tool call is not counted in /metrics"


def test_mk_m9__an_mcp_tool_call_out_of_memory_releases_the_cache(monkeypatch):
    """Out of GPU memory in an MCP tool call skipped the cache release POST /v1/systemone does (the next requests
    then ran out of memory too). A GPU is made present, and the cache release of either device (CUDA, Apple's MPS)
    counts, as the server releases the cache of the devices in use."""
    freed = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append("cuda"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: freed.append("mps"))
    result, metrics = mcp_failure(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert result.get("isError") is True
    assert freed, "the out-of-memory tool call did not release the cache"
    assert counted(metrics)[0] >= 1


# -- MK-M13: the default bind (decided: 127.0.0.1) -----------------------------------------------------------------
def test_mk_m13__the_default_server_is_not_open_to_dns_rebinding():
    """basal-serve as the README starts it (no --host, no --api-keys) bound every interface without a key; under DNS
    rebinding the page's Origin equals its Host, so a web page could use it. The review proposes a loopback default
    (then the Host is checked) or refusing a non-loopback bind without --api-keys; either way such a request must
    not be answered."""
    a = parser().parse_args(["--mode", "eager", "--model", "Remek/basal-3.0-mini"])
    srv = AppServer(Engine())
    try:
        app = served_app(srv, a)
    except SystemExit:
        return  # refused: a bind to the network without --api-keys

    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://rebind.example:8000") as c:
                return await c.post("/v1/systemone", json=BODY, headers={"origin": "http://rebind.example:8000"})
        finally:
            worker.cancel()
    r = asyncio.run(go())
    assert r.status_code in (400, 403, 421), f"a rebinding page's request answered {r.status_code}"
