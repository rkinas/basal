"""basal-serve --think auto's start-up: the order its vLLM server and the engine start in (the CUDA graph engine sizes its
graph shapes from the GPU memory free at its own start, so the vLLM server's share must already be taken then), and the
options that need no model, checked before a vLLM server (think or chat) starts."""
import atexit
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from basal import server
from basal import think as T


class _NoPort:
    """basal-serve's 503 port while it loads, without a port."""

    def __init__(self, host, port):
        pass

    def stop(self):
        pass


class _Stop(Exception):
    pass


def start(monkeypatch, tmp_path, capsys, *flags):
    """basal-serve's main() on a local model folder with these flags; a stand-in vLLM server (GET /health, GET
    /v1/models) wherever one is started, and the engine stopped where it would load -> (events in order, exit text)."""
    events, servers = [], []

    class Vllm:
        def __init__(self, cmd, env=None, **kw):
            key = (env or {}).get("VLLM_API_KEY")
            events.append(("vllm started", cmd))

            class H(BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path == "/health":
                        if "vllm ready" not in events:
                            events.append("vllm ready")
                        code, body = 200, {}
                    elif key and self.headers.get("authorization") != f"Bearer {key}":
                        code, body = 401, {"error": "unauthorized"}
                    else:
                        code, body = 200, {"data": [{"id": n} for n in ("base", "think", "chat-model")]}
                    data = json.dumps(body).encode()
                    self.send_response(code)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def log_message(self, *a):
                    pass
            srv = ThreadingHTTPServer(("127.0.0.1", int(cmd[cmd.index("--port") + 1])), H)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            servers.append(srv)
            self.pid, self.returncode = None, None

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def engine(self, a):
        events.append(("engine", a.mode, a.graph_memory_gb))
        raise _Stop("the engine would load here")
    for k in ("VLLM_API_KEY", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(subprocess, "Popen", Vllm)
    monkeypatch.setattr(server, "Starting", _NoPort)
    monkeypatch.setattr(server, "exit_on_sigterm", lambda: None)
    monkeypatch.setattr(server.Server, "__init__", engine)
    monkeypatch.setattr(atexit, "register", lambda f, *a, **k: f)
    monkeypatch.setattr(T, "on_hard_exit", lambda f: None, raising=False)
    monkeypatch.setattr(T, "end_group", lambda p, hard=False: None, raising=False)
    monkeypatch.setattr(T.time, "sleep", lambda s: None)  # (the readiness poll's 2 s pause)
    monkeypatch.setattr(sys, "argv", ["basal-serve", "--model", str(tmp_path), "--think-log", str(tmp_path / "t.log"),
                                      "--chat-log", str(tmp_path / "c.log"), *flags])
    try:
        with pytest.raises(SystemExit) as e:
            server.main()
    finally:
        for s in servers:
            s.shutdown()
            s.server_close()
    return events, f"{e.value.code} {capsys.readouterr().err}"


def test_think_auto_with_the_cuda_graph_engine_starts_vllm_first_and_the_engine_after_it_is_ready(monkeypatch, tmp_path,
                                                                                                   capsys):
    """--think auto --mode fast without --graph-memory-gb is served (not refused as --chat sidecar is): the think vLLM
    server is started with its --think-memory share (vLLM's --gpu-memory-utilization, of the GPU's whole memory) and
    is ready, its weights and KV cache taken, before the engine loads; the engine then sizes its graph shapes from the
    memory free at its own start (test below), so it never counts the vLLM server's share as its own."""
    events, text = start(monkeypatch, tmp_path, capsys, "--think", "auto", "--mode", "fast")
    assert "start-up failed: _Stop: the engine would load here" in text, text[-400:]
    assert "--graph-memory-gb" not in text
    names = [e if isinstance(e, str) else e[0] for e in events]
    assert names == ["vllm started", "vllm ready", "engine"], events
    cmd = events[0][1]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.3"  # (--think-memory's default)
    assert events[2] == ("engine", "fast", None)


def test_think_memory_is_the_vllm_servers_share_and_graph_memory_gb_still_pins_the_engine(monkeypatch, tmp_path, capsys):
    events, text = start(monkeypatch, tmp_path, capsys, "--think", "auto", "--mode", "fast", "--think-memory", "0.4",
                         "--graph-memory-gb", "20")
    cmd = events[0][1]
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.4"
    assert [e if isinstance(e, str) else e[0] for e in events] == ["vllm started", "vllm ready", "engine"]
    assert events[2] == ("engine", "fast", 20.0)


def test_the_cuda_graph_engine_reads_the_free_gpu_memory_when_it_sizes_its_shapes(monkeypatch):
    """The graph engine's budget is torch.cuda.mem_get_info at the time it decides (after the weights, so after a vLLM
    server started before it took its share), less the --graph-memory-gb offset; not the GPU's whole memory."""
    from basal.engine import GraphBackend
    eng = object.__new__(GraphBackend)
    eng.dev = torch.device("cuda")
    free = [10 << 30]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (free[0], 80 << 30))
    assert eng._free_memory() == 10 << 30
    free[0] = 3 << 30  # (another process took 7 GiB since)
    assert eng._free_memory() == 3 << 30 and eng._room()
    free[0] = eng.PASS2_RESERVE - 1
    assert not eng._room()  # (no more pass-2 graphs: that much stays free)


@pytest.mark.parametrize("flags, named", [
    (("--mode", "eager", "--graph-memory-gb", "30"), "--graph-memory-gb"),
    (("--mode", "eager", "--compile-scope", "layer"), "--compile-scope"),
    (("--mode", "eager", "--auto-band", "0.9", "0.1"), "--auto-band"),
    (("--mode", "fast", "--fp8-scaling", "block"), "--fp8-scaling"),
])
def test_options_that_need_no_model_are_refused_before_the_think_vllm_server_starts(monkeypatch, tmp_path, capsys,
                                                                                     flags, named):
    """These checks ran in Server.__init__ only, after the think vLLM server was started and ready (it loads its weights
    and captures its graphs, minutes): now before it starts, as the think flags' own checks."""
    events, text = start(monkeypatch, tmp_path, capsys, "--think", "auto", *flags)
    assert not events, f"{flags}: {events}"
    assert named in text and "start-up failed" not in text, text[-300:]


def test_options_that_need_no_model_are_refused_before_the_chat_vllm_server_starts(monkeypatch, tmp_path, capsys):
    events, text = start(monkeypatch, tmp_path, capsys, "--chat", "sidecar", "--chat-model", "chat-model", "--mode",
                         "eager", "--auto-band", "0.9", "0.1")
    assert not events, events
    assert "--auto-band" in text and "start-up failed" not in text, text[-300:]


def test_with_good_options_the_chat_vllm_server_still_starts_before_the_engine(monkeypatch, tmp_path, capsys):
    events, text = start(monkeypatch, tmp_path, capsys, "--chat", "sidecar", "--chat-model", "chat-model", "--mode",
                         "eager")
    assert [e if isinstance(e, str) else e[0] for e in events] == ["vllm started", "vllm ready", "engine"], text[-300:]
