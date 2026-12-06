"""Acceptance tests, written from the review's description alone, for the router, the clients and the CLI load tools:

- H3: a request with a non-ASCII multipart Content-Type must not take a sound replica out of rotation;
- M14: a replica that answers 413 early (a smaller --max-body-mb than the router's) stays in rotation, and either the
  client gets 413 or the replicas the router starts get its own limit;
- M15: the router's cascade, blend and gate sub-requests keep non-ASCII text as UTF-8 (no \\uXXXX escapes);
- M16: a --fallback answer with malformed logprobs keeps an answer instead of failing the request with 500;
- M17: a request whose replica refuses the connection is sent to the next replica instead of answering 502;
- M31: the TypeScript client does not follow a 307 to another origin (no state, no key sent there);
- M32: the Docker image's HEALTHCHECK reaches the server on this machine with proxy variables set;
- M33: basal-loadtest, basal-run and basal-calibrate's HTTP collector keep more than 100 requests in flight when asked.
"""
import asyncio
import json
import os
import re
import shlex
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from basal import router as R

ROOT = Path(__file__).resolve().parents[2]
OPTS = {"a": "Approve", "b": "Reject", "c": "Escalate"}
Q = {"type": "choice", "instructions": "What to do?", "criteria": OPTS}
BODY = {"state": "Invoice 17 is overdue.", "questions": {"q": Q}}
PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


def _no_proxy_env(monkeypatch):
    for k in PROXY_VARS:
        monkeypatch.delenv(k, raising=False)
        monkeypatch.delenv(k.upper(), raising=False)


def _dead_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Handler(socketserver.BaseRequestHandler):
    """One HTTP/1.1 request per connection, answered with Connection: close."""

    def _send(self, status, obj):
        data = json.dumps(obj).encode()
        head = (f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
                "Connection: close\r\n\r\n").encode()
        self.request.sendall(head + data)

    def handle(self):
        srv, f = self.server, self.request.makefile("rb")
        line = f.readline()
        if not line:
            return
        method, path, _ = line.decode("latin-1").split(" ", 2)
        headers = {}
        while True:
            h = f.readline()
            if h in (b"\r\n", b"\n", b""):
                break
            k, v = h.decode("latin-1").split(":", 1)
            headers[k.strip().lower()] = v.strip()
        n = int(headers.get("content-length") or 0)
        if method == "POST" and srv.limit is not None and n > srv.limit:
            # as basal-serve with a smaller --max-body-mb: 413 before the body is read, then the connection closes
            # with the body unread
            with srv.lock:
                srv.seen.append((method, path, headers, None))
            self._send(413, {"error": f"the request body is larger than this server's limit of {srv.limit} bytes",
                             "code": "PAYLOAD_TOO_LARGE"})
            f.close()
            self.request.close()
            return
        body = f.read(n) if n else b""
        with srv.lock:
            srv.seen.append((method, path, headers, body))
        if method == "GET":
            if path.startswith("/health"):
                self._send(200, {"status": "ok", "running": 0, "queued": 0})
            elif path in ("/v1/capabilities", "/capabilities"):
                self._send(200, {"limits": {"max_body_bytes": srv.limit or 256 * 2**20}})
            elif path == "/v1/models":
                self._send(200, {"models": [{"name": "stub"}]})
            else:
                self._send(404, {"error": "not found"})
            return
        with srv.lock:
            srv.inflight += 1
            srv.peak = max(srv.peak, srv.inflight)
            srv.last = time.monotonic()
        try:
            if srv.hold:  # held until no new request arrived for `hold` seconds (a burst is held together)
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5:
                    time.sleep(0.01)
                    with srv.lock:
                        if time.monotonic() - srv.last >= srv.hold:
                            break
        finally:
            with srv.lock:
                srv.inflight -= 1
        self._send(200, {"model": "stub", "answers": {}, "usage": {}, "replica": srv.url})


class _Replica(socketserver.ThreadingTCPServer):
    """A local HTTP server on a free port: GET /health 200; POST answers 200 (or 413 over `limit` bytes, before
    reading the body); `seen` records every request, `peak` the most POSTs in flight at once."""
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024

    def __init__(self, limit=None, hold=None):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.limit, self.hold = limit, hold
        self.lock = threading.Lock()
        self.seen, self.inflight, self.peak, self.last = [], 0, 0, 0.0
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def close(self):
        self.shutdown()
        self.server_close()


@pytest.fixture
def replicas():
    made = []

    def make(**kw):
        made.append(_Replica(**kw))
        return made[-1]
    yield make
    for r in made:
        r.close()


def _wait_ready(rt, want, timeout=10.0):
    end = time.monotonic() + timeout
    while not set(want) <= rt.ready:
        assert time.monotonic() < end, f"replicas never ready: {rt.ready}"
        time.sleep(0.01)


def _mock_replicas(down=(), answers=None):
    """Replicas as an httpx.MockTransport: /health 200 for all; a POST to a replica in `down` raises ConnectError (it
    refuses the connection); others answer 200. posts: [(replica, body)]."""
    posts = []

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        posts.append((base, req.content))
        if base in down:
            raise httpx.ConnectError("[Errno 61] Connection refused", request=req)
        return httpx.Response(200, json=answers(base, req) if answers else {"answers": {}, "replica": base})
    return httpx.MockTransport(handler), posts


# ---------------------------------------------------------------------------------------------------------------- H3

BAD_CTYPE = b"multipart/form-data; boundary=\xe9"


@pytest.mark.parametrize("real", [False, True], ids=["mock-replicas", "socket-replicas"])
def test_mk_h3__non_ascii_multipart_content_type_keeps_replicas_in_rotation(real, replicas, monkeypatch):
    """The reviewer's case: two requests with Content-Type `multipart/form-data; boundary=\\xe9` took both replicas
    out of rotation, and an ordinary request then got 'no basal replica is ready'."""
    _no_proxy_env(monkeypatch)
    if real:
        urls, transport = [replicas().url, replicas().url], None
    else:
        urls = ["http://r1", "http://r2"]
        transport, _ = _mock_replicas()
    rt = R.Router(urls, transport=transport)
    with TestClient(R.app(rt, poll_s=60), raise_server_exceptions=False) as c:
        _wait_ready(rt, urls)
        for _ in range(4):
            r = c.post("/v1/systemone", content=b"--\xe9\r\nbody\r\n--\xe9--\r\n",
                       headers={"content-type": BAD_CTYPE})
            assert r.status_code < 500, (r.status_code, r.text)
        assert rt.ready == set(urls), "a client's malformed header took a sound replica out of rotation"
        ok = c.post("/v1/systemone", json=BODY)
        assert ok.status_code == 200, ok.text


# --------------------------------------------------------------------------------------------------------------- M14

def _big_body(mb=8):
    return json.dumps({"state": "x" * (mb * 2**20), "questions": {"q": Q}}).encode()


def test_mk_m14__replica_413_on_a_body_over_its_limit_stays_in_rotation(replicas, monkeypatch):
    """A replica with a smaller --max-body-mb than the router answers 413 and closes early: it must not be marked not
    ready (repeating it drained the pool), and the next ordinary request is served."""
    _no_proxy_env(monkeypatch)
    reps = [replicas(limit=64 * 1024), replicas(limit=64 * 1024)]
    urls = [x.url for x in reps]
    rt = R.Router(urls)
    with TestClient(R.app(rt, poll_s=60), raise_server_exceptions=False) as c:
        _wait_ready(rt, urls)
        for _ in range(2):
            c.post("/v1/systemone", content=_big_body(), headers={"content-type": "application/json"})
        assert rt.ready == set(urls), "a replica that refused one oversized body was taken out of rotation"
        ok = c.post("/v1/systemone", json=BODY)
        assert ok.status_code == 200, ok.text


class _Spawned(Exception):
    pass


def _spawned_argv(monkeypatch, router_args):
    """The command line basal-router --gpus gives its first replica (main() stopped at the first process start)."""
    seen = []

    def popen(argv, *a, **k):
        seen.append(list(argv))
        raise _Spawned
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(R.subprocess, "Popen", popen)
    with pytest.raises(_Spawned):
        R.main(router_args)
    return seen[0]


def test_mk_m14__the_client_gets_413_or_spawned_replicas_share_the_router_body_limit(replicas, monkeypatch):
    """The client of the reviewer's case got 502 for a body over a replica's smaller --max-body-mb. The review gives
    two fixes, and either is accepted: the router answers 413 itself, or the replicas it starts (--gpus) get its own
    --max-body-mb, so the limits cannot differ (a value given after -- is the user's and stays)."""
    _no_proxy_env(monkeypatch)
    rep = replicas(limit=64 * 1024)
    rt = R.Router([rep.url])
    with TestClient(R.app(rt, poll_s=60), raise_server_exceptions=False) as c:
        _wait_ready(rt, [rep.url])
        r = c.post("/v1/systemone", content=_big_body(), headers={"content-type": "application/json"})
    if r.status_code == 413:
        return
    argv = _spawned_argv(monkeypatch, ["--gpus", "0", "--max-body-mb", "1.5", "--", "--model", "basal-stub"])
    given = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--max-body-mb"]
    assert given and float(given[-1]) == 1.5, (f"the client got {r.status_code}, not 413, and a replica the router "
                                               f"starts does not get its --max-body-mb: {argv}")
    own = _spawned_argv(monkeypatch, ["--gpus", "0", "--max-body-mb", "1.5", "--", "--model", "basal-stub",
                                      "--max-body-mb", "4"])
    assert [own[i + 1] for i, x in enumerate(own[:-1]) if x == "--max-body-mb"][-1] == "4", own


# --------------------------------------------------------------------------------------------------------------- M15

STATE = "Счёт-фактура № 17: 東京の請求書, zażółć gęślą jaźń"
SMALL, MID, BIG = "http://small", "http://mid", "http://big"


def _choice(p_a):
    p = {"a": p_a, "b": round(1 - p_a, 6)}
    return {"type": "choice", "choice": max(p, key=p.get), "probabilities": p, "confidence": max(p.values())}


def _level_answers(conf):
    """answers(base, req): conf[replica][question] = P(a); a question with ask_if is skipped (null) when this
    replica's own answer to its parent is not among the allowed values, as basal-serve skips it."""
    def answers(base, req):
        qs = json.loads(req.content)["questions"]
        out, skipped = {}, []
        for q in qs:
            out[q] = _choice(conf[base][q])
        for q, spec in qs.items():
            gate = spec.get("ask_if") if isinstance(spec, dict) else None
            if gate and any(out.get(p, {}).get("choice") not in allowed for p, allowed in gate.items()):
                out[q] = None
                skipped.append(q)
        return {"model": "model-" + req.url.host, "answers": out,
                "usage": {"questions": len(out), **({"skipped": skipped} if skipped else {})}}
    return answers


@pytest.mark.parametrize("stage", ["cascade", "blend", "gate"])
def test_mk_m15__sub_requests_keep_non_ascii_text_unescaped(stage, monkeypatch):
    """Cascade, blend and gate sub-requests were re-serialised with ensure_ascii=True: a non-Latin state grew 2-3x
    (\\uXXXX escapes) and could pass the router's limit yet exceed a level's."""
    _no_proxy_env(monkeypatch)
    ab = {"a": "A", "b": "B"}
    if stage == "cascade":
        conf, kw = {SMALL: {"q": 0.55}, BIG: {"q": 0.9}}, {"escalate": [BIG], "below": 0.8}
        qs = {"q": {"type": "choice", "criteria": ab}}
    elif stage == "blend":
        conf, kw = {SMALL: {"q": 0.55}, MID: {"q": 0.7}}, {"blend": [([MID], 0.5)], "blend_weight": 0.5}
        qs = {"q": {"type": "choice", "criteria": ab}}
    else:  # c is gated on p = b: skipped at level 1 (p = a there), asked again once level 2 answers p = b
        conf, kw = {SMALL: {"p": 0.6, "c": 0.95}, MID: {"p": 0.1, "c": 0.3}}, {"escalate": [MID], "below": 0.8}
        qs = {"p": {"type": "choice", "criteria": ab}, "c": {"type": "choice", "criteria": ab, "ask_if": {"p": ["b"]}}}
    transport, posts = _mock_replicas(answers=_level_answers(conf))
    rt = R.Router([SMALL], transport=transport, **kw)
    sent = json.dumps({"state": STATE, "questions": qs}, ensure_ascii=False).encode("utf-8")
    with TestClient(R.app(rt, poll_s=60)) as c:
        _wait_ready(rt, rt.replicas)
        r = c.post("/v1/systemone", content=sent, headers={"content-type": "application/json"})
    assert r.status_code == 200, r.text
    assert posts and posts[0] == (SMALL, sent), posts  # the client's request, forwarded as it came
    subs = posts[1:]  # the router's own sub-requests (escalation, blend, a gate's question asked again)
    assert subs, f"the router made no sub-request ({stage}): {posts}"
    for base, body in subs:
        assert STATE.encode("utf-8") in body and b"\\u" not in body, (stage, base, body[:200])


# --------------------------------------------------------------------------------------------------------------- M16

LLM = "http://llm/v1"
FB = {"url": LLM, "model": "llm-x", "below": 0.6, "timeout": 5.0, "max_tokens": 8192, "extra": {}}


def _llm(logprobs):
    choice = {"index": 0, "finish_reason": "stop",
              "message": {"role": "assistant", "content": json.dumps({"answer": "B"})}, "logprobs": logprobs}
    return {"model": "llm-x", "choices": [choice]}


def _tok(t, lp=-0.01, top=()):
    return {"token": t, "logprob": lp, "top_logprobs": list(top)}


LEAD = [_tok('{"'), _tok("answer"), _tok('":'), _tok(' "')]
MALFORMED = {
    "string_logprob_in_top": {"content": LEAD + [_tok("B", -0.2, [{"token": "A", "logprob": "-1.5"}]), _tok('"}')]},
    "string_entry_in_top": {"content": LEAD + [_tok("B", -0.2, ["A"]), _tok('"}')]},
    "logprobs_a_list": ["B"],
    "numeric_token": {"content": [{"token": 7, "logprob": -0.1}] + LEAD + [_tok("B", -0.2), _tok('"}')]},
}


@pytest.mark.parametrize("case", list(MALFORMED))
def test_mk_m16__malformed_fallback_logprobs_keep_an_answer(case, monkeypatch):
    """A --fallback LLM answer with malformed logprobs failed the whole request with 500; the question must keep an
    answer (the basal one, or the fallback's letter without probabilities) and the request answer 200."""
    _no_proxy_env(monkeypatch)
    low = {"type": "choice", "choice": "a", "probabilities": {"a": 0.4, "b": 0.3, "c": 0.3}, "confidence": 0.4}

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.host == "llm":
            return httpx.Response(200, json=_llm(MALFORMED[case]))
        return httpx.Response(200, json={"model": "small", "answers": {"q": dict(low)}, "usage": {"questions": 1}})
    rt = R.Router([SMALL], transport=httpx.MockTransport(handler), fallback=FB)
    with TestClient(R.app(rt, poll_s=60), raise_server_exceptions=False) as c:
        _wait_ready(rt, [SMALL])
        r = c.post("/v1/systemone", json=BODY)
    assert r.status_code == 200, (r.status_code, r.text)
    a = r.json()["answers"]["q"]
    assert isinstance(a, dict) and a.get("choice") in OPTS, a


# --------------------------------------------------------------------------------------------------------------- M17

def test_mk_m17__connect_refused_is_retried_on_the_next_replica(monkeypatch):
    """A request routed to a replica that refuses the connection answered 502 although nothing was sent: it must be
    sent to the next replica (one that answers)."""
    _no_proxy_env(monkeypatch)
    down, up = "http://down", "http://up"
    statuses, tried_down = [], 0
    for i in range(12):  # each state on a fresh router (the first failure would otherwise take `down` out)
        transport, posts = _mock_replicas(down={down})
        rt = R.Router([down, up], transport=transport)
        with TestClient(R.app(rt, poll_s=60), raise_server_exceptions=False) as c:
            _wait_ready(rt, [down, up])
            statuses.append(c.post("/v1/systemone", json=dict(BODY, state=f"Invoice {i} is overdue.")).status_code)
        tried_down += sum(base == down for base, _ in posts)
    assert tried_down, "no request was routed to the refusing replica: the scenario was not exercised"
    assert statuses == [200] * len(statuses), statuses


def test_mk_m17__connect_refused_over_sockets_is_retried(replicas, monkeypatch):
    """The same over real sockets: a replica whose port refuses connections after its last /health poll."""
    _no_proxy_env(monkeypatch)
    up = replicas()
    down = f"http://127.0.0.1:{_dead_port()}"
    statuses = []
    for i in range(12):
        rt = R.Router([down, up.url])
        with TestClient(R.app(rt, poll_s=60), raise_server_exceptions=False) as c:
            _wait_ready(rt, [up.url])
            rt.set_ready(down)  # it answered its last poll, then went away
            statuses.append(c.post("/v1/systemone", json=dict(BODY, state=f"Invoice {i} is overdue.")).status_code)
    assert statuses == [200] * len(statuses), statuses


# --------------------------------------------------------------------------------------------------------------- M31

TS = ROOT / "clients" / "typescript"
NODE = shutil.which("node")
TSC = TS / "node_modules" / ".bin" / "tsc"


@pytest.fixture(scope="module")
def ts_client(tmp_path_factory):
    if NODE is None:
        pytest.skip("node is not installed")
    if not TSC.exists():
        pytest.skip("the TypeScript client's dev dependencies are not installed (npm ci in clients/typescript)")
    out = tmp_path_factory.mktemp("ts")
    subprocess.run([str(TSC), "-p", str(TS / "tsconfig.json"), "--outDir", str(out / "dist")], check=True,
                   capture_output=True, timeout=120)
    return out


SCRIPT = """
import { Basal } from "./dist/index.js";
let opened = 0;
const b = new Basal({ url: process.argv[2], apiKey: "k-secret", headers: { "x-api-key": "k-secret" },
                      failOpen: () => (opened++, { q: null }) });
try {
  const r = await b.yesNo("Invoice 17 is overdue.", "Paid?");
  console.log(JSON.stringify({ ok: true, r, opened }));
} catch (e) {
  console.log(JSON.stringify({ ok: false, status: e.status ?? null, kind: e.kind ?? null, opened }));
}
"""


def test_mk_m31__ts_client_does_not_follow_a_307_to_another_origin(ts_client, replicas, monkeypatch):
    """A 307 from the server's origin to another one: the client must not re-POST the state and its keys there, nor
    take that origin's answer; as its docs say, a redirect throws (also with failOpen)."""
    target = replicas()

    class Redirect(socketserver.BaseRequestHandler):
        def handle(self):
            f = self.request.makefile("rb")
            f.readline()
            while f.readline() not in (b"\r\n", b"\n", b""):
                pass
            self.request.sendall((f"HTTP/1.1 307 Temporary Redirect\r\nLocation: {target.url}/v1/systemone\r\n"
                                  "Content-Length: 0\r\nConnection: close\r\n\r\n").encode())

    redir = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Redirect)
    redir.daemon_threads = True
    threading.Thread(target=redir.serve_forever, daemon=True).start()
    try:
        (ts_client / "run.mjs").write_text(SCRIPT, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k.lower() not in PROXY_VARS}
        p = subprocess.run([NODE, "run.mjs", f"http://127.0.0.1:{redir.server_address[1]}"], cwd=ts_client, env=env,
                           capture_output=True, text=True, timeout=60)
    finally:
        redir.shutdown()
        redir.server_close()
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    posted = [s for s in target.seen if s[0] == "POST"]
    assert not posted, f"the client followed the redirect and sent {posted[0][2]} to another origin"
    assert out["ok"] is False and out["opened"] == 0, out


# --------------------------------------------------------------------------------------------------------------- M32

def _healthcheck_argv():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")
    line = next(x for x in text.splitlines() if x.lstrip().startswith("HEALTHCHECK"))
    cmd = line.split(" CMD ", 1)[1].strip()
    return json.loads(cmd) if cmd.startswith("[") else shlex.split(cmd)


def test_mk_m32__docker_healthcheck_reaches_the_server_with_proxy_env(replicas):
    """A container started with proxy variables (so the model can download) stayed unhealthy: the HEALTHCHECK's
    request to 127.0.0.1 went through HTTP_PROXY. Run the image's HEALTHCHECK command against a local server, the
    proxy variables naming a proxy that refuses connections: it must succeed."""
    srv = replicas()
    argv = _healthcheck_argv()
    assert argv[0] in ("python", "python3"), argv
    port = srv.server_address[1]
    swapped = [re.sub(r"(127\.0\.0\.1|localhost):8000", rf"\g<1>:{port}", x) for x in argv[1:]]
    assert swapped != argv[1:], f"the HEALTHCHECK does not name 127.0.0.1:8000: {argv}"
    dead = f"http://127.0.0.1:{_dead_port()}"
    env = {k: v for k, v in os.environ.items() if k.lower() not in PROXY_VARS}
    env.update({k: dead for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")})
    p = subprocess.run([sys.executable, *swapped], env=env, capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-2000:]
    assert any(s[0] == "GET" and s[1].startswith("/health") for s in srv.seen), srv.seen


# --------------------------------------------------------------------------------------------------------------- M33

N = 150  # above httpx's default pool of 100 connections


def _simple_items(path, n):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"id": i, "state": f"Invoice {i} is overdue.", "question": "Paid?",
                                "options": ["yes", "no"]}) + "\n")
    return path


def test_mk_m33__loadtest_keeps_concurrency_above_100_in_flight(tmp_path, replicas, monkeypatch, capsys):
    """basal-loadtest --concurrency 150 measured httpx's 100-connection pool: the server saw 100 requests in flight."""
    from basal import loadtest
    _no_proxy_env(monkeypatch)
    srv = replicas(hold=0.1)
    items = _simple_items(tmp_path / "q.jsonl", 10 + 1 + N)
    monkeypatch.setattr(sys, "argv", ["basal-loadtest", "--url", srv.url + "/v1/systemone", "--questions", str(items),
                                      "--n-seq", "1", "--n-conc", str(N), "--concurrency", str(N)])
    loadtest.main()
    assert srv.peak >= N - 5, f"at --concurrency {N} the server saw at most {srv.peak} requests in flight"


def test_mk_m33__basal_run_keeps_concurrency_above_100_in_flight(tmp_path, replicas, monkeypatch, capsys):
    """basal-run is silently capped at 100 requests in flight the same way."""
    from basal import run
    _no_proxy_env(monkeypatch)
    srv = replicas(hold=0.1)
    items = _simple_items(tmp_path / "in.jsonl", N)
    monkeypatch.setattr(sys, "argv", ["basal-run", "--input", str(items), "--output", str(tmp_path / "out.jsonl"),
                                      "--url", srv.url + "/v1/systemone", "--concurrency", str(N)])
    run.main()
    assert srv.peak >= N - 5, f"at --concurrency {N} the server saw at most {srv.peak} requests in flight"


def test_mk_m33__calibrate_over_http_keeps_concurrency_above_100_in_flight(replicas, monkeypatch, capsys):
    """The review's fix names basal-calibrate's HTTP collector (over_http) too."""
    from basal import calibrate
    _no_proxy_env(monkeypatch)
    srv = replicas(hold=0.1)
    out = asyncio.run(calibrate.over_http(srv.url + "/v1/systemone", [dict(BODY) for _ in range(N)], N))
    assert not [r for r in out if isinstance(r, Exception)]
    assert srv.peak >= N - 5, f"at concurrency {N} the server saw at most {srv.peak} requests in flight"
