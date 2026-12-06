"""--think auto with every request basal-serve takes (a stub readout 2, no vLLM): a question skipped by ask_if (null)
and task / rank questions do not break the think pass, whatever the request's think; only plain questions think; an
extract's second round of decisions keeps the request's think. The sidecar's log file is closed with it."""
import asyncio
import os
import re
import threading

import pytest
from test_server import FakeServer

from basal import server as S
from basal import think as T

Q = {"type": "choice", "criteria": ["a", "b"]}


class Probe(T.ThinkServer, FakeServer):
    """ThinkServer.decide over FakeServer's engine; readout 2 answers [0.9, 0.1] for every question it is given."""

    def __init__(self):
        FakeServer.__init__(self, lambda p, ids: [1 / len(ids)] * len(ids))
        self.think, self.think_cal, self.think_cal_name, self.think_log = "auto", {}, "off", None
        self.thought = []

    async def think_one(self, q):
        self.thought.append(q["name"])
        return ([0.9, 0.1], "note", 1, 0), None


@pytest.mark.parametrize("mode", ["off", "auto", "force"])
def test_a_question_skipped_by_ask_if_is_null(mode):
    s = Probe()
    out = asyncio.run(s._run({"state": "text", "think": mode,
                              "questions": {"parent": Q, "child": dict(Q, ask_if={"parent": ["b"]})}}))
    assert out["answers"]["child"] is None and out["usage"]["skipped"] == ["child"]
    assert out["answers"]["parent"]["meta"]["think"]["used"] is (mode != "off")


def test_task_questions_do_not_think_and_plain_ones_still_do():
    s = Probe()
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    out = asyncio.run(s._run({"state": "Alice works here.", "think": "force",
                              "questions": {"x": {"type": "extract", "schema": schema}, "q": Q}}))
    assert "x" in out["answers"] and out["answers"]["q"]["think"]["tokens"] == 1
    assert "q" in s.thought and "x" not in s.thought


def test_the_sidecar_closes_its_log(tmp_path, monkeypatch):
    class Proc:
        returncode = None

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0
    ended = []
    monkeypatch.setattr(T.subprocess, "Popen", lambda *a, **k: Proc())
    monkeypatch.setattr(T.atexit, "register", lambda f: None)
    monkeypatch.setattr(T, "on_hard_exit", lambda f: None)
    monkeypatch.setattr(T, "end_group", lambda p, hard=False: ended.append(hard))  # (no process behind Proc)
    car = T.Sidecar("model", log=str(tmp_path / "vllm.log"))
    f = car.log_file
    assert not f.closed
    car.close()
    assert f.closed and ended == [False, True]


def test_facts_are_read_off_the_event_loop(monkeypatch):
    """facts=auto: the facts of the state are computed once, in a worker thread, by basal-serve's pass; the think pass
    reads the questions that pass read (facts included), so a long state does not stall the event loop."""
    s = Probe()
    seen = []

    def facts(text):
        seen.append(threading.get_ident())
        return text
    monkeypatch.setattr(S, "inject_facts", facts)

    async def go():
        return threading.get_ident(), await s._run({"state": "Umowa z 1.02.2024 r.", "facts": "auto", "think": "force",
                                                    "questions": {"q": Q}})
    loop, out = asyncio.run(go())
    assert len(seen) == 1 and loop not in seen and out["answers"]["q"]["think"]["tokens"] == 1


STATE = "Invoice no: FV/12\nSeller: ACME Ltd\nTotal: 120.50 EUR"
EXTRACT = {"x": {"type": "extract", "schema": {"type": "object", "properties": {"seller": {"type": "string"}}}}}


def seller(prompt, ids):
    """Readout 1 picks the seller's line, then "ACME Ltd" among its spans (the second round of an extract field)."""
    s = "".join(map(chr, prompt))
    opts = re.findall(r"^[A-J]\. (.*)$", s, re.M)[-len(ids):]
    line = "Which line" in s.split("<user>")[-1]
    w = [9 if (line and "ACME" in o) or (not line and o == "ACME Ltd") else 1 for o in opts]
    return [x / sum(w) for x in w]


class Spans(Probe):
    """Readout 2 picks the first option of every question it reads: the line's first span, "Seller: ACME Ltd"."""

    def __init__(self, think):
        super().__init__()
        self.pos_probs, self.think = seller, think

    async def think_one(self, q):
        self.thought.append(q["name"])
        n = len(q["options"])
        return ([0.9] + [0.1 / (n - 1)] * (n - 1), "note", 1, 0), None


@pytest.mark.parametrize("server,request_think,reread", [
    ("auto", "off", False),  # the request's think holds for its second round too
    ("auto", "force", True),  # (a request that thinks: its second round as before)
    ("auto", "auto", True),
    ("auto", None, True),    # (none given: the server's)
    ("off", None, False),
])
def test_an_extract_second_round_keeps_the_requests_think(server, request_think, reread):
    s = Spans(server)
    body = {"state": STATE, "questions": EXTRACT}
    if request_think is not None:
        body["think"] = request_think
    out = asyncio.run(s._run(body))
    assert (s.thought == ["x::s::seller"]) is reread
    assert out["answers"]["x"]["data"] == {"seller": "Seller: ACME Ltd" if reread else "ACME Ltd"}


class Failing(Probe):
    """Readout 2 fails for the question "bad" (the vLLM server gone, an HTTP error) and answers the others."""

    async def think_one(self, q):
        if q["name"] == "bad":
            raise RuntimeError("think server: 503 unavailable")
        return await super().think_one(q)


def test_a_failed_think_call_keeps_readout_1s_answer(capsys):
    """Readout 1 has answered every question; a think call that fails leaves its question with that answer and
    "think": {"skipped": "error"}, and the others think (the whole request failed with HTTP 500 before)."""
    s = Failing()
    out = asyncio.run(s._run({"state": "text", "think": "force", "questions": {"bad": Q, "good": Q}}))
    bad, good = out["answers"]["bad"], out["answers"]["good"]
    assert bad["think"] == {"skipped": "error"} and bad["meta"]["think"] == {"used": False, "tokens": 0}
    assert bad["probabilities"] == {"a": 0.5, "b": 0.5}  # (readout 1's)
    assert good["think"]["tokens"] == 1 and out["usage"]["think_questions"] == 1
    assert "1 think call(s) failed (RuntimeError: think server: 503 unavailable)" in capsys.readouterr().err


def test_a_requests_think_calls_run_a_bounded_number_at_once(monkeypatch):
    """At most PARALLEL think calls of one request run at once (every question of a large request started its own)."""
    monkeypatch.setattr(T, "PARALLEL", 3)
    running, most = [0], [0]

    class Slow(Probe):
        async def think_one(self, q):
            running[0] += 1
            most[0] = max(most[0], running[0])
            await asyncio.sleep(0.01)
            running[0] -= 1
            return await super().think_one(q)
    s = Slow()
    out = asyncio.run(s._run({"state": "text", "think": "force", "questions": {f"q{i}": Q for i in range(10)}}))
    assert out["usage"]["think_questions"] == 10 and most[0] == 3


RANK = {"type": "rank", "instructions": "Is {candidate} relevant?", "candidates": ["apple", "banana", "cherry"],
        "top": 0}


@pytest.mark.parametrize("request_think", ["force", "auto", None])
def test_rank_screening_never_thinks_and_the_other_questions_keep_the_requests_think(request_think):
    """A rank question's own requests (its yes / no screening, its choice) never think, as docs/THINKING.md says:
    they took the request's think, so "force" ran a reasoning call per candidate that the rank answer's usage did not
    count. The request's other questions keep its think, and the usage counts their reasoning tokens."""
    s = Probe()
    s.in_flight = 0
    body = {"state": "Find the fruit.", "questions": {"r": RANK, "q": Q}}
    if request_think is not None:
        body["think"] = request_think
    out = asyncio.run(s._run(body))
    assert s.thought == ["q"]  # (auto thinks as force here: the stub's calibration certifies no threshold)
    assert out["answers"]["r"]["type"] == "rank" and out["usage"]["output_tokens"] == len(s.thought)
    assert out["usage"]["think_questions"] == 1
    alone = Probe()
    alone.in_flight = 0
    out = asyncio.run(alone._run({"state": "Find the fruit.", "think": "force", "questions": {"r": RANK}}))
    assert alone.thought == [] and out["usage"]["output_tokens"] == 0 and out["usage"]["think_questions"] == 0


def started_sidecar(tmp_path, monkeypatch, models, open_server=False, seen=None):
    """A think Sidecar whose vLLM server is a stub on the port it was given, behaving as vLLM with VLLM_API_KEY: /health
    open, /v1/* only with the key of the environment it was started with (401 otherwise); /v1/models lists models.
    open_server: another process's server instead, which takes no key; seen: gets each request's Authorization."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    servers = []

    class Proc:
        returncode = None

        def __init__(self, cmd, env=None, **_):
            key = None if open_server else (env or {}).get("VLLM_API_KEY")

            class H(BaseHTTPRequestHandler):
                def reply(self):
                    n = int(self.headers.get("content-length") or 0)
                    self.rfile.read(n)
                    if seen is not None:
                        seen.append((self.path, self.headers.get("authorization")))
                    if self.path.startswith("/v1/") and key and self.headers.get("authorization") != f"Bearer {key}":
                        status, out = 401, {"error": "Unauthorized"}
                    elif self.path == "/v1/models":
                        status, out = 200, {"data": [{"id": m} for m in models]}
                    elif self.path == "/v1/completions":
                        status, out = 200, {"choices": [{"text": "x"}], "usage": {"completion_tokens": 1}}
                    else:
                        status, out = 200, {}
                    data = json.dumps(out).encode()
                    self.send_response(status)
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                do_GET = do_POST = reply

                def log_message(self, *a):
                    pass
            srv = ThreadingHTTPServer(("127.0.0.1", int(cmd[cmd.index("--port") + 1])), H)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            servers.append(srv)

        def poll(self):
            return None
    monkeypatch.setattr(T.subprocess, "Popen", Proc)
    monkeypatch.setattr(T.atexit, "register", lambda f: None)
    monkeypatch.setattr(T, "on_hard_exit", lambda f: None)
    monkeypatch.setenv("VLLM_API_KEY", "the-environments-key")
    return T.Sidecar("model", log=str(tmp_path / "vllm.log")), servers


def test_the_think_server_answers_only_its_own_key_and_basal_sends_it(tmp_path, monkeypatch):
    """The vLLM server of --think inherited VLLM_API_KEY and basal never sent it, so every question answered
    "skipped": "error"; without one, any local process could use it past --api-keys. It now gets a key of its own,
    which every request sends."""
    car, servers = started_sidecar(tmp_path, monkeypatch, ["base"])
    try:
        car.wait_ready(timeout=10)
        assert car.key and car.key != "the-environments-key"
        assert asyncio.run(car.complete({"prompt": [1], "max_tokens": 1}))[0] == {"text": "x"}
    finally:
        servers[0].shutdown()


def test_another_server_on_the_think_servers_port_is_refused(tmp_path, monkeypatch):
    """A process that took the port between basal's check and vLLM's bind answered /health 200, and got every
    document. The server started here is now recognised by its key and its model "base"."""
    car, servers = started_sidecar(tmp_path, monkeypatch, ["someone-elses-model"])
    try:
        with pytest.raises(SystemExit, match="another process answers on the vLLM server's port"):
            car.wait_ready(timeout=10)
    finally:
        servers[0].shutdown()


def test_an_open_server_listing_base_on_the_port_is_refused_and_never_sent_the_key(tmp_path, monkeypatch):
    """The check that the server on the port is the one started here sent the start's key with its first request:
    an open server there (any OpenAI server, "base" read from vLLM's command line) got the key, and answered the model
    list, so it was taken for the think server and got every document. The first ask is now without the key: the
    server started here answers it 401, and one that answers 200 is another's."""
    seen = []
    car, servers = started_sidecar(tmp_path, monkeypatch, ["base"], open_server=True, seen=seen)
    try:
        with pytest.raises(SystemExit, match="another process answers on the vLLM server's port"):
            car.wait_ready(timeout=10)
        assert ("/v1/models", None) in seen and all(k is None for _, k in seen)
    finally:
        servers[0].shutdown()


def test_a_vllm_server_that_could_not_take_its_port_stops_the_start_naming_it(tmp_path, monkeypatch):
    """Another process took the think server's port between basal's pick and vLLM's bind: vLLM exits ("Address
    already in use") and basal-serve stops before its own model loads, as it did, now naming the port and what to do
    (vLLM's error names no port). The log is appended to by every start: an earlier start's taken port is not this
    one's."""
    log = tmp_path / "vllm.log"

    class Proc:
        def __init__(self, cmd, stdout=None, **_):
            stdout.write(self.output.encode())
            stdout.flush()
            self.returncode = 1

        def poll(self):
            return 1
    monkeypatch.setattr(T.subprocess, "Popen", Proc)
    monkeypatch.setattr(T.atexit, "register", lambda f: None)
    monkeypatch.setattr(T, "on_hard_exit", lambda f: None)
    Proc.output = "Traceback (most recent call last):\nOSError: [Errno 98] Address already in use\n"
    car = T.Sidecar("model", log=str(log))
    with pytest.raises(SystemExit, match=re.escape(f"another process took its port ({car.url}) first")) as e:
        car.wait_ready(timeout=10)
    assert "--think-url" in str(e.value) and "Address already in use" in str(e.value)
    car.proc = None  # (no process to end: only the log is closed)
    car.close()
    Proc.output = "RuntimeError: CUDA out of memory\n"  # (the next start fails for another reason)
    car = T.Sidecar("model", log=str(log))
    with pytest.raises(SystemExit) as e:
        car.wait_ready(timeout=10)
    assert "out of memory" in str(e.value) and "Address already in use" not in str(e.value)
    assert "took its port" not in str(e.value)
    car.proc = None
    car.close()


@pytest.mark.parametrize("flag,bad", [("--think-memory", "0"), ("--think-memory", "1"), ("--think-memory", "nan"),
                                      ("--think-memory", "inf"), ("--think-tokens", "0"), ("--think-max-len", "0"),
                                      ("--chat-max-len", "0")])
def test_the_think_and_chat_servers_sizes_are_checked_when_parsed(flag, bad, capsys):
    """--think-memory took nan, inf, 0 or 5, and the token counts 0 or less: vLLM (or the first request) refused them
    only after basal-serve had started its server."""
    from basal.server import parser
    with pytest.raises(SystemExit):
        parser().parse_args([flag, bad])
    assert flag in capsys.readouterr().err
    a = parser().parse_args(["--think-memory", "0.5", "--think-tokens", "1", "--think-max-len", "1", "--chat-max-len", "1"])
    assert (a.think_memory, a.think_tokens, a.think_max_len, a.chat_max_len) == (0.5, 1, 1, 1)


def test_the_think_server_gets_its_pythons_tools_first_on_its_path(tmp_path, monkeypatch):
    """--think-python of another venv: its tools (the ninja of FlashInfer's and Triton's builds) were not on the vLLM
    server's PATH, as they are for the chat server's."""
    seen = {}

    class Proc:
        def __init__(self, cmd, env=None, **_):
            seen.update(env)
    monkeypatch.setattr(T.subprocess, "Popen", Proc)
    monkeypatch.setattr(T.atexit, "register", lambda f: None)
    monkeypatch.setattr(T, "on_hard_exit", lambda f: None)
    T.Sidecar("model", python=str(tmp_path / "venv" / "bin" / "python"), log=str(tmp_path / "vllm.log"))
    assert seen["PATH"].split(os.pathsep)[0] == str(tmp_path / "venv" / "bin")
