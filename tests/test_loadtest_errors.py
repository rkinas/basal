"""basal-loadtest on bad input and on a server that does not answer: --n-seq 0 stops before any request, and a
transport error in the concurrent phase is counted in errors instead of ending the run without numbers."""
import argparse
import asyncio
import json

import httpx
import pytest

from basal import loadtest


class Resp:
    status_code = 200

    def raise_for_status(self):
        pass


def args(**kw):
    d = dict(url="http://test/v1/systemone", questions=[], synthetic=None, long_frac=0.0, seed=0,
             questions_per_request=1, n_seq=5, n_conc=3, concurrency=2, early_exit=None, out=None)
    d.update(kw)
    return argparse.Namespace(**d)


def client(calls, fail_on=None):
    class Client:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None):
            calls.append(json)
            if fail_on is not None and len(calls) == fail_on:
                raise httpx.ReadTimeout("read timeout")
            return Resp()
    return Client


@pytest.fixture
def questions(monkeypatch):
    one = dict(state="s", question="q", options=["a", "b"])
    monkeypatch.setattr(loadtest, "questions_or_exit", lambda path, n: [one] * n)


def test_n_seq_zero_stops_before_any_request(monkeypatch, questions):
    calls = []
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client(calls))
    with pytest.raises(SystemExit, match="--n-seq"):
        asyncio.run(loadtest.run(args(n_seq=0)))
    assert calls == []


def test_transport_error_in_the_concurrent_phase_is_counted(monkeypatch, questions, capsys):
    calls = []
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client(calls, fail_on=10 + 5 + 2))
    asyncio.run(loadtest.run(args()))
    out = json.loads(capsys.readouterr().out)
    assert out["errors"] == 1 and len(calls) == 10 + 5 + 3


def test_clean_run_has_no_errors(monkeypatch, questions, capsys):
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client([]))
    asyncio.run(loadtest.run(args()))
    assert json.loads(capsys.readouterr().out)["errors"] == 0


@pytest.mark.parametrize("argv", [["--concurrency", "0"], ["--concurrency", "-3"],
                                  ["--concurrency", "0", "--determinism", "2"]])
def test_concurrency_below_one_stops_at_start(monkeypatch, argv):
    import sys
    monkeypatch.setattr(sys, "argv", ["basal-loadtest", "--synthetic", "200"] + argv)
    monkeypatch.setattr(loadtest, "run", lambda a: pytest.fail("a run started"))
    with pytest.raises(SystemExit, match="--concurrency must be at least 1"):
        loadtest.main()


def test_concurrent_latency_is_reported_with_concurrent_throughput(monkeypatch, questions, capsys):
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client([]))
    asyncio.run(loadtest.run(args()))
    result = json.loads(capsys.readouterr().out)
    assert 0 <= result["concurrent_p50_ms"] <= result["concurrent_p95_ms"] <= result["concurrent_p99_ms"]
    assert result["sequential_p95_ms"] == result["p95_ms"]
    assert result["requests_per_s"] == result["decisions_per_s"]


def test_a_failed_sequential_request_is_counted_not_the_end_of_the_run(monkeypatch, questions, capsys):
    """One 503 (or a timeout) among the --n-seq requests raised and ended the run without numbers; it is counted in
    sequential_errors and left out of the latencies, as the concurrent phase counts its errors."""
    calls = []

    class Busy(Resp):
        status_code = 503

    base = client(calls)

    class Client(base):
        async def post(self, url, json=None):
            r = await super().post(url, json=json)
            if len(calls) == 10 + 2:
                return Busy()
            if len(calls) == 10 + 4:
                raise httpx.ReadTimeout("read timeout")
            return r
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", Client)
    asyncio.run(loadtest.run(args()))
    out = json.loads(capsys.readouterr().out)
    assert out["sequential_errors"] == 2 and out["errors"] == 0 and len(calls) == 10 + 5 + 3


def test_repeated_requests_are_named(monkeypatch, capsys):
    """A question file smaller than the run was reused in silence, so a server that keeps states answered the repeats
    from its cache and the throughput read higher; the run says how many requests are distinct."""
    items = [dict(state=f"s{i}", question="q", options=["a", "b"]) for i in range(4)]
    monkeypatch.setattr(loadtest, "questions_or_exit", lambda path, n: items)
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", client([]))
    asyncio.run(loadtest.run(args()))
    assert "warning: 4 distinct requests for the 18 of this run" in capsys.readouterr().err


def test_concurrency_above_100_is_in_flight_at_the_server(monkeypatch, questions, capsys):
    """httpx's default pool holds 100 connections: --concurrency 150 kept 100 requests at the server and queued the rest
    in the client, so the latencies measured the pool. A real socket and a server that holds each request: all 150
    are in flight at once."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    state = {"now": 0, "most": 0, "seen": 0}
    lock, full = threading.Lock(), threading.Event()

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):  # (held until 150 are in flight at once, 10 s at most: the 100 of a default pool wait it out)
            self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                state["now"] += 1
                state["seen"] += 1
                concurrent = state["seen"] > 11  # (after 10 warm-up and 1 sequential request)
                state["most"] = max(state["most"], state["now"])
                if state["now"] >= 150:
                    full.set()
            if concurrent:
                full.wait(10)
            with lock:
                state["now"] -= 1
            body = b'{"answers": {}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = type("Backlog", (ThreadingHTTPServer,), {"request_queue_size": 512})(("127.0.0.1", 0), Slow)  # (150 connect
    srv.daemon_threads = True                                                                 # at once; default 5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/systemone"
        asyncio.run(loadtest.run(args(url=url, n_seq=1, n_conc=150, concurrency=150)))
    finally:
        srv.shutdown()
    assert state["most"] == 150


@pytest.mark.parametrize("tool", ["run", "calibrate", "fit_decisions"])
def test_the_other_clients_size_their_pool_to_the_concurrency(monkeypatch, tool):
    """basal-run, basal-calibrate --url and basal-fit-decisions --url had httpx's 100-connection pool too."""
    seen = {}

    class Recorder:
        def __init__(self, **kw):
            seen.update(kw)
            raise RuntimeError("recorded")
    monkeypatch.setattr(httpx, "AsyncClient", Recorder)
    from basal import calibrate, fit_decisions, run
    call = {"calibrate": lambda: calibrate.over_http("http://h/v1/systemone", [{}], 300),
            "fit_decisions": lambda: fit_decisions.post_all("http://h/v1/systemone", [{}], 300, None),
            "run": lambda: run.locked_run(argparse.Namespace(concurrency=300, url="http://h/v1/systemone"), None,
                                          {"the partial output": None, "the record of the run": None})}[tool]
    with pytest.raises(RuntimeError, match="recorded"):
        asyncio.run(call())
    assert seen["limits"].max_connections == 300 and seen["limits"].max_keepalive_connections == 300
    from basal.cli import pool
    assert (pool(8).max_connections, pool(8).max_keepalive_connections) == (100, 20)  # httpx's defaults below 100
