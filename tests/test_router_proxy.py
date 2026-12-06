"""basal-router and the basal-mcp bridge with HTTP_PROXY / ALL_PROXY set: the replicas (and a basal server on this
machine) are reached directly, never through the proxy, which would see the documents and the client's keys (and one
that cannot reach 127.0.0.1 left every replica not ready); the --fallback LLM on another host still goes through it.
Real sockets: a stub replica and a stub proxy on 127.0.0.1."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_router import llm_reply

from basal import mcp_server
from basal import router as R

ANSWER = {"type": "choice", "choice": "a", "probabilities": {"a": 0.55, "b": 0.45}, "confidence": 0.55}


def stub(handle):
    """A threaded HTTP server on 127.0.0.1 answering handle(method, path, body) -> (status, JSON) -> (URL, its log)."""
    log = []

    class H(BaseHTTPRequestHandler):
        def reply(self, method):
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else b""
            log.append((method, self.path))
            status, out = handle(method, self.path, body)
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply("GET")

        def do_POST(self):
            self.reply("POST")

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", log


@pytest.fixture
def servers(monkeypatch):
    def replica(method, path, body):
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/v1/models":
            return 200, {"models": [{"name": "basal-stub"}]}
        if path == "/v1/completions":  # (think mode's vLLM server)
            return 200, {"choices": [{"text": "x"}], "usage": {"completion_tokens": 1}}
        return 200, {"model": "basal-stub", "answers": {q: ANSWER for q in json.loads(body)["questions"]}}

    def proxy(method, path, body):  # (a proxy gets the absolute URL: it answers only the LLM's)
        if path == "http://llm.example/v1/chat/completions":
            return 200, llm_reply("B")
        return 502, {"error": "the proxy cannot reach " + path}
    rs, rurl, rlog = stub(replica)
    ps, purl, plog = stub(proxy)
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(k, purl)
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    yield rurl, rlog, plog
    rs.shutdown()
    ps.shutdown()


def test_the_router_reaches_its_replicas_directly_and_the_fallback_through_the_proxy(servers):
    rurl, rlog, plog = servers
    fb = {"url": "http://llm.example/v1", "model": "llm-x", "below": 0.6, "timeout": 5.0, "max_tokens": 64, "extra": {}}
    rt = R.Router([rurl], fallback=fb)

    async def go():
        try:
            await rt.poll()
            ready = set(rt.ready)
            out = await rt.forward("/v1/systemone", json.dumps({"state": "Doc", "questions": {"q": {
                "type": "choice", "criteria": {"a": "A", "b": "B"}}}}).encode(), {"content-type": "application/json"})
            return ready, out
        finally:
            await rt.client.aclose()
            if getattr(rt, "fallback_client", None) is not None:
                await rt.fallback_client.aclose()
    ready, (status, content, _) = asyncio.run(go())
    assert ready == {rurl} and status == 200
    assert json.loads(content)["answers"]["q"]["answered_by"] == "fallback"
    assert plog == [("POST", "http://llm.example/v1/chat/completions")]   # (only the LLM's call went to the proxy)
    assert ("GET", "/health") in rlog and ("POST", "/v1/systemone") in rlog


def test_the_mcp_bridge_reaches_a_server_on_this_machine_directly(servers):
    rurl, rlog, plog = servers
    assert mcp_server.model_name(rurl) == "basal-stub"
    out = asyncio.run(mcp_server.remote(rurl)({"state": "Doc", "questions": {"q": {}}}))
    assert out["answers"]["q"]["choice"] == "a" and plog == []
    assert mcp_server.proxied("http://basal.example:8000") and not mcp_server.proxied("http://localhost:8000")


# -- every other client of a server on this machine: think mode's vLLM, the engine servers, the basal-serve clients --
def test_think_mode_reaches_its_vllm_server_directly(servers, monkeypatch, tmp_path):
    """think.Sidecar's readiness check and its completions went through HTTP_PROXY: a proxy saw every document, and
    one that cannot reach 127.0.0.1 left think mode never ready."""
    from basal import think
    rurl, rlog, plog = servers
    car = think.Sidecar("model", url=rurl)
    car.wait_ready(timeout=5)
    choice, usage = asyncio.run(car.complete({"prompt": [1, 2], "max_tokens": 1}))
    assert choice == {"text": "x"} and plog == [] and ("POST", "/v1/completions") in rlog
    assert think.Sidecar("model", url="http://vllm.example:8000").trust_env  # (another host: the proxy may apply)

    class Proc:  # (a server started here: always 127.0.0.1)
        returncode = None

        def poll(self):
            return None
    monkeypatch.setattr(think.subprocess, "Popen", lambda *a, **k: Proc())
    monkeypatch.setattr(think.atexit, "register", lambda f: None)
    monkeypatch.setattr(think, "on_hard_exit", lambda f: None)
    started = think.Sidecar("model", log=str(tmp_path / "think.log"))
    started.log_file.close()
    assert started.trust_env is False


def test_the_basal_serve_clients_reach_a_server_on_this_machine_directly(servers, monkeypatch):
    """basal-selfcheck, basal-fit-decisions and basal-calibrate --url, and the Ollama / llama.cpp server backends."""
    from basal import calibrate, fit_decisions, selfcheck
    from basal import engine as E
    rurl, rlog, plog = servers
    assert selfcheck.call(rurl, "/v1/models") == {"models": [{"name": "basal-stub"}]}
    assert fit_decisions.model_entry(rurl, None) == {"name": "basal-stub"}
    out = asyncio.run(calibrate.over_http(rurl + "/v1/systemone", [{"state": "Doc", "questions": {"q": {}}}], 1))
    assert out[0]["answers"]["q"]["choice"] == "a"
    monkeypatch.setattr(E, "AutoTokenizer", type("T", (), {"from_pretrained": staticmethod(lambda d: None)}))
    backend = E._HTTPLetters("model-dir", rurl)
    try:
        assert backend.http.get("/v1/models").status_code == 200
    finally:
        backend.http.close()
    assert plog == []


@pytest.mark.parametrize("module", ["loadtest", "run"])
def test_loadtest_and_run_reach_a_server_on_this_machine_directly(module, monkeypatch, tmp_path):
    """Their client of --url: no proxy for a server on this machine, the environment's for another host."""
    import argparse
    import importlib
    mod = importlib.import_module(f"basal.{module}")

    class Made(Exception):
        pass
    made = []

    def client(*a, **k):
        made.append(k.get("trust_env", True))
        raise Made
    monkeypatch.setattr(mod.httpx, "AsyncClient", client)
    if module == "loadtest":
        monkeypatch.setattr(mod, "questions_or_exit", lambda p, n: [dict(state="s", question="q", options=["a", "b"])] * n)
    for url in ("http://127.0.0.1:8000/v1/systemone", "http://basal.example/v1/systemone"):
        a = argparse.Namespace(url=url, questions=[], synthetic=None, long_frac=0.0, seed=0, questions_per_request=1,
                               n_seq=3, n_conc=2, concurrency=4, early_exit=None, out=None, determinism=0,
                               input=str(tmp_path / "in.jsonl"), output=str(tmp_path / "out.jsonl"), preset=None,
                               lang=None)
        (tmp_path / "in.jsonl").write_text("")
        with pytest.raises(Made):
            asyncio.run(mod.run(a))
    assert made == [False, True]


def test_a_think_url_that_never_answers_ends_with_its_message(monkeypatch):
    """--think-url: a server that was not ready in time raised AttributeError (no log of a server not started here)."""
    from basal import think
    monkeypatch.setattr(think.time, "sleep", lambda s: None)
    car = think.Sidecar("model", url="http://127.0.0.1:9")
    with pytest.raises(SystemExit, match="was not ready in 0.05s"):
        car.wait_ready(timeout=0.05)


# (the proxy rule: basal's clients and basal-sdk's, which keeps its own copy because it does not import basal)
THIS_MACHINE = ["http://127.0.0.1:8000", "http://localhost:8000/", "http://[::1]:8000", "http://127.0.0.2:8000",
                "http://basal.localhost", "http://LOCALHOST", "http://0.0.0.0:8000", "http://localhost.:8000",
                "http://basal.localhost.:8000", "http://127.1:8000", "http://0x7f000001:8000", "http://2130706433:8000",
                "http://[::]:8000", "http://[::ffff:127.0.0.1]:8000", "http://0:8000"]
ANOTHER_HOST = ["http://10.0.0.5:8000", "https://basal.example", "http://[::1", "http://", "http://cafe:8000",
                "http://10.1:8000", "http://localhost.example:8000", "http://[::ffff:10.0.0.5]:8000",
                "http://127.0.0.1.example:8000"]


@pytest.mark.parametrize("url", THIS_MACHINE + ANOTHER_HOST)
def test_basal_and_basal_sdk_send_the_same_urls_to_the_proxy(url):
    """0.0.0.0 (copied from --host), localhost. and 127.1 reach this machine but went through the proxy; and the
    SDK's copy of the rule could drift from basal's. Both now take every name of this machine, the same way."""
    from basal_sdk.client import _proxied

    from basal.auth import proxied
    assert proxied(url) is _proxied(url) is (url in ANOTHER_HOST)


def test_the_bind_checks_still_count_only_loopback_as_local():
    """--host 0.0.0.0 listens on every interface: the start-up checks that need a key or allowed hosts for a bind
    beyond this machine still count it as one (auth.loopback), whatever the proxy rule says."""
    from basal.auth import loopback
    assert not loopback("0.0.0.0") and not loopback("::") and loopback("127.0.0.1")

