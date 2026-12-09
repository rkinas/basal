"""SIGTERM (kill, docker stop, systemctl stop) of basal-serve runs the exit handlers, so the vLLM sidecar of think mode
and the merged adapter copy in /tmp do not outlive it, and the process still ends with status -15."""
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from basal import adapter
from basal import server
from basal import think

REPO = str(Path(__file__).resolve().parent.parent)
posix = pytest.mark.skipif(not hasattr(signal, "SIGTERM") or os.name == "nt", reason="SIGTERM status of a child")


def run_child(code, *args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (REPO, os.environ.get("PYTHONPATH")) if x))
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, env=env, timeout=60)


# basal-serve's main() with its argument parser replaced by a function that sends SIGTERM to the process: what happens
# on the way out is what `kill` does to a running basal-serve (the stubs of the test run stand in for torch).
SERVE_THEN_SIGTERM = """
import atexit, os, signal, sys
from basal import server
BODY
server.parser = lambda: os.kill(os.getpid(), signal.SIGTERM)
server.main()
sys.exit(7)  # not reached
"""


@posix
def test_sigterm_runs_the_exit_handlers_and_the_status_stays_minus_15(tmp_path):
    mark = tmp_path / "mark"
    r = run_child(SERVE_THEN_SIGTERM.replace("BODY", f"atexit.register(lambda: open({str(mark)!r}, 'w').write('ran'))"))
    assert mark.exists() and mark.read_text() == "ran", r.stderr[-300:]  # the exit handler ran
    assert r.returncode == -signal.SIGTERM  # killed by SIGTERM, not exit code 143


@posix
def test_a_handler_somebody_installed_stays(tmp_path):
    code = ("import signal\nfrom basal import signals\nmine = lambda s, f: None\nsignal.signal(signal.SIGTERM, mine)\n"
            "signals.exit_on_sigterm()\nassert signal.getsignal(signal.SIGTERM) is mine\n")
    r = run_child(code)
    assert r.returncode == 0, r.stderr[-300:]


def test_the_entry_point_of_basal_serve_arms_the_handler(monkeypatch):
    class Armed(Exception):
        pass

    def arm():
        raise Armed

    monkeypatch.setattr(server, "exit_on_sigterm", arm, raising=False)
    with pytest.raises(Armed):
        server.main()


def test_a_function_of_the_library_does_not_touch_the_signal_handler(monkeypatch, tmp_path):
    old = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        monkeypatch.setattr(think.subprocess, "Popen", lambda *a, **k: type("P", (), {"poll": lambda s: None})())
        monkeypatch.setattr(think.atexit, "register", lambda *a, **k: None)
        monkeypatch.setattr(adapter.atexit, "register", lambda *a, **k: None)
        think.Sidecar("model", log=str(tmp_path / "vllm.log"))
        out = adapter._temp_dir()
        __import__("shutil").rmtree(out)  # (it holds its in-use mark, adapter.TEMP_LOCK)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, old)


@posix
def test_the_temp_dir_of_the_merged_adapter_is_removed_on_sigterm(tmp_path):
    note = tmp_path / "dir"
    r = run_child(SERVE_THEN_SIGTERM.replace("BODY", f"from basal import adapter\nopen({str(note)!r}, 'w').write(str(adapter._temp_dir()))"))
    assert note.exists(), r.stderr[-300:]
    assert not Path(note.read_text()).exists()  # the merged copy of the checkpoint is gone
    assert r.returncode == -signal.SIGTERM


@posix
def test_the_temp_dir_of_the_merged_adapter_is_removed_on_a_stall_exit(tmp_path):
    """--stall-exit ends basal-serve with os._exit, which skips atexit: the merged copy of the checkpoint stayed."""
    note = tmp_path / "dir"
    r = run_child(f"from basal import adapter, signals\nopen({str(note)!r}, 'w').write(str(adapter._temp_dir()))\n"
                  "signals.hard_exit(70)\n")
    assert note.exists() and r.returncode == 70, r.stderr[-300:]
    assert not Path(note.read_text()).exists()


# -- think mode's vLLM server: its own session, its whole process group ended on stop and on --stall-exit --------------
def fake_think_vllm(tmp_path, monkeypatch):
    """A script standing in for the think vLLM server's Python: test_chat_sidecar's fake, which starts an engine
    process of its own and writes both pids to $FAKE_VLLM_PIDS."""
    from test_chat_sidecar import FAKE_VLLM_GROUP
    py = tmp_path / "python"
    py.write_text(FAKE_VLLM_GROUP, encoding="utf-8")
    py.chmod(0o755)
    monkeypatch.setenv("FAKE_VLLM_PIDS", str(tmp_path / "pids.json"))
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    return py


@posix
def test_stopping_think_mode_ends_the_vllm_servers_whole_group(tmp_path, monkeypatch):
    """close() sent SIGTERM to the vLLM server alone: its engine processes, holding GPU memory, outlived it."""
    import json

    from test_chat_sidecar import gone
    py = fake_think_vllm(tmp_path, monkeypatch)
    car = think.Sidecar("model", python=str(py), log=str(tmp_path / "think.log"))
    try:
        car.wait_ready(timeout=60)
        pids = json.loads((tmp_path / "pids.json").read_text())
        assert os.getpgid(car.proc.pid) == car.proc.pid != os.getpgid(0)  # (a session of its own)
    finally:
        car.close()
    assert gone(pids["server"]) and gone(pids["engine"])


THINK_HARD_EXIT = """
import sys
from basal import signals, think
car = think.Sidecar("model", python=sys.argv[1], log=sys.argv[2])
car.wait_ready(timeout=60)
signals.hard_exit(70)
"""


@posix
def test_a_stall_exit_ends_the_think_vllm_servers_whole_group(tmp_path, monkeypatch):
    """--stall-exit ends basal-serve with os._exit: the vLLM server got SIGKILL, and its engine processes outlived it."""
    import json

    from test_chat_sidecar import gone
    py = fake_think_vllm(tmp_path, monkeypatch)
    r = run_child(THINK_HARD_EXIT, str(py), str(tmp_path / "think.log"))
    assert r.returncode == 70, r.stderr[-500:]
    pids = json.loads((tmp_path / "pids.json").read_text())
    assert gone(pids["server"]) and gone(pids["engine"])


@posix
def test_sighup_runs_the_exit_handlers_as_sigterm_does(tmp_path):
    """SIGHUP (the terminal closed, a supervisor's reload) ended basal-serve at once, without its exit handlers: the
    vLLM servers of --think and --chat outlived it. It now ends it as SIGTERM does."""
    mark = tmp_path / "mark"
    code = SERVE_THEN_SIGTERM.replace("BODY", f"atexit.register(lambda: open({str(mark)!r}, 'w').write('ran'))")
    r = run_child(code.replace("signal.SIGTERM)", "signal.SIGHUP)"))
    assert mark.exists() and mark.read_text() == "ran", r.stderr[-300:]
    assert r.returncode == -signal.SIGTERM


@posix
def test_sighup_stays_ignored_under_nohup():
    code = ("import signal\nfrom basal import signals\nsignal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
            "signals.exit_on_sigterm()\nassert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN\n")
    r = run_child(code)
    assert r.returncode == 0, r.stderr[-300:]


HANGING_SERVE = """
import argparse, asyncio, os, sys, time
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from basal import server

async def hang(request):
    print("in flight", flush=True)
    await asyncio.sleep(3600)
    return PlainTextResponse("late")

async def ok(request):
    return PlainTextResponse("ok")
app = Starlette(routes=[Route("/hang", hang), Route("/health", ok)])
server.run_http(app, argparse.Namespace(host="127.0.0.1", port=int(sys.argv[1]), shutdown_timeout=1.0))
"""


@posix
def test_sigterm_ends_basal_serve_in_shutdown_timeout_with_a_request_in_flight(tmp_path):
    """uvicorn's graceful shutdown waited without bound for every request in flight (a stream, a client that never
    reads): `docker stop` and systemd then killed the process before its exit handlers ran. It is now bounded by
    --shutdown-timeout (here 1 s), after which the request is cancelled and the process ends."""
    import socket
    import threading
    import time

    import httpx
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (REPO, os.environ.get("PYTHONPATH")) if x))
    proc = subprocess.Popen([sys.executable, "-c", HANGING_SERVE, str(port)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        ready = False
        for _ in range(1200):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1, trust_env=False).status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        assert ready, f"test server did not start within 60s (poll={proc.poll()})"
        def hang():
            try:
                httpx.get(f"http://127.0.0.1:{port}/hang", timeout=60, trust_env=False)
            except httpx.HTTPError:
                pass  # (the request cancelled: the connection closed without an answer)
        hung = threading.Thread(target=hang, daemon=True)
        hung.start()
        assert proc.stdout.readline().strip() == "in flight"
        t0 = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        took = time.monotonic() - t0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert took < 10, took


def test_the_shutdown_timeout_defaults_to_25_seconds_in_basal_serve_and_basal_router():
    from basal import router
    assert server.parser().parse_args(["--model", "m"]).shutdown_timeout == 25.0 == server.SHUTDOWN_S
    with pytest.raises(SystemExit, match="--shutdown-timeout must be a number of seconds above 0"):
        router.main(["--replicas", "http://127.0.0.1:1", "--shutdown-timeout", "0"])
