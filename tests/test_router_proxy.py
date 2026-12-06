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
