"""Engine liveness: with --stall-s, GET /health answers 503 "stalled" while an engine call has run longer than S
seconds (a hung GPU call), so basal-router stops sending the replica requests; /metrics splits a request's time into
waiting for the engine and engine calls."""
import asyncio

import httpx
from starlette.testclient import TestClient
from test_http_status import BODY, AppServer, Engine

from basal import router as R
from basal import server as S
from basal.server import http_app, parser


async def _with_app(srv, fn):
    worker = asyncio.get_running_loop().create_task(srv.worker())
    try:
        transport = httpx.ASGITransport(app=http_app(srv, "fast"))
        async with httpx.AsyncClient(transport=transport, base_url="http://basal", timeout=30) as c:
            return await fn(c)
    finally:
        worker.cancel()


def held_health(stall_s):
    eng = Engine()
    srv = AppServer(eng)
    srv.stall_s = stall_s

    async def go(c):
        eng.go.clear()
        req = asyncio.create_task(c.post("/v1/systemone", json=BODY))
        while not eng.entered.is_set():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        during = await c.get("/health")
        eng.go.set()
        await req
        return during, await c.get("/health")
    return asyncio.run(_with_app(srv, go))


def test_health_says_stalled_while_an_engine_call_runs_past_stall_s():
    assert parser().parse_args(["--stall-s", "60"]).stall_s == 60
    during, after = held_health(0.2)
    assert during.status_code == 503 and during.json()["status"] == "stalled" and during.json()["engine_call_s"] > 0.2
    assert after.status_code == 200 and after.json() == {"status": "ok", "running": 0, "queued": 0, "reading": 0}


def test_without_stall_s_health_stays_as_it_was():
    during, after = held_health(None)
    assert during.status_code == 200 and during.json()["running"] == 1 and after.status_code == 200


def test_metrics_split_queue_wait_from_engine_time():
    srv = AppServer(Engine())

    async def go(c):
        await c.post("/v1/systemone", json=BODY)
        return (await c.get("/metrics")).text
    m = asyncio.run(_with_app(srv, go))
    values = {line.split(" ")[0]: float(line.split(" ")[1]) for line in m.splitlines() if line and line[0] != "#"}
    assert values["basal_engine_calls_total"] == 1 and values["basal_engine_seconds_total"] > 0
    assert values["basal_queue_wait_seconds_total"] >= 0 and values["basal_engine_call_running_seconds"] == 0
    assert values["basal_queue_oldest_seconds"] == 0


def test_a_router_sends_nothing_to_a_stalled_replica():
    seen = []

    def handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(503, json={"status": "stalled"}) if base == "http://stuck" else \
                httpx.Response(200, json={"status": "ok"})
        seen.append(base)
        return httpx.Response(200, json={"answers": {}})
    rt = R.Router(["http://stuck", "http://ok"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=0.05)) as c:
        asyncio.run(rt.poll())
        for i in range(20):
            c.post("/v1/systemone", json=dict(BODY, state=f"document {i}"))
    assert seen == ["http://ok"] * 20


def test_metrics_count_the_errors_by_code():
    eng = Engine()
    srv = AppServer(eng)
    srv.max_requests = 1

    async def go(c):
        await c.post("/v1/systemone", json={"state": "x"})                                   # INVALID_REQUEST
        await c.post("/v1/decisions", content=b"{not json")                                 # INVALID_REQUEST
        eng.go.clear()
        held = asyncio.create_task(c.post("/v1/systemone", json=BODY))
        while not eng.entered.is_set():
            await asyncio.sleep(0.01)
        await c.post("/v1/systemone", json=BODY)                                             # OVERLOADED
        eng.go.set()
        await held
        return (await c.get("/metrics")).text
    m = asyncio.run(_with_app(srv, go))
    assert 'basal_request_errors_total{code="INVALID_REQUEST"} 2' in m
    assert 'basal_request_errors_total{code="OVERLOADED"} 1' in m and 'basal_request_errors_total{code="TIMEOUT"} 0' in m
    assert "basal_requests_failed_total 3" in m


def stalled_run(monkeypatch, exit_on=False):
    """A server with --stall-s auto (a 0.3 s floor, so a held engine call stalls at once): request a holds the engine
    call, b waits in the queue; once the call is past its limit, c comes; then the call is let go and d comes."""
    from basal.server import Server
    monkeypatch.setattr(Server, "STALL_FLOOR_S", 0.3)
    monkeypatch.setattr(Server, "STALL_POLL_S", 0.05)
    eng = Engine()
    srv = AppServer(eng)
    srv.stall_s, srv.stall_exit, srv.kind = "auto", exit_on, "graph"  # (the CUDA graph engine's prior: the floor)

    async def go(c):
        eng.go.clear()
        a = asyncio.create_task(c.post("/v1/systemone", json=BODY))
        while not eng.entered.is_set():
            await asyncio.sleep(0.01)
        b = asyncio.create_task(c.post("/v1/systemone", json=BODY))
        ra, rb = await a, await b  # (both failed by the watchdog while the call still holds the engine)
        health = await c.get("/health")
        rc = await c.post("/v1/systemone", json=BODY)
        eng.go.set()
        while srv.stalled:
            await asyncio.sleep(0.02)
        return ra, rb, health, rc, await c.post("/v1/systemone", json=BODY), await c.get("/health")
    return srv, asyncio.run(_with_app(srv, go))


def test_a_stalled_engine_call_fails_its_requests_and_says_so(monkeypatch, capfd):
    """--stall-s auto (the default): an engine call past its limit fails its requests and those queued behind it with
    503 ENGINE_STALLED (Retry-After), prints every thread's stack once, answers /health 503 "stalled" and refuses new
    requests until the call ends; then the server serves again. Before 3.0 a stuck call wedged the server silently
    (/health "ok", every request waiting)."""
    assert parser().parse_args([]).stall_s == "auto" and parser().parse_args(["--stall-s", "off"]).stall_s == "off"
    assert parser().parse_args([]).stall_exit == "off"
    srv, (ra, rb, health, rc, rd, after) = stalled_run(monkeypatch)
    for r in (ra, rb, rc):
        assert r.status_code == 503 and r.json()["code"] == "ENGINE_STALLED" and r.headers["retry-after"] == "5"
    assert "past its limit" in ra.json()["error"] and "stalled (--stall-s)" in rc.json()["error"]
    assert health.status_code == 503 and health.json()["status"] == "stalled"
    assert rd.status_code == 200 and after.status_code == 200 and srv.stalls == 1
    err = capfd.readouterr().err
    assert err.count("Every thread's stack:") == 1 and "most recent call first" in err  # (once per stalled call)
    assert "ended after" in err and "serving again" in err


def test_stall_exit_on_exits_after_failing_the_requests(monkeypatch, capfd):
    """--stall-exit on (the container image): after failing the requests the server exits with status 70, so that
    its supervisor starts it again."""
    import os
    codes = []
    monkeypatch.setattr(os, "_exit", codes.append)
    srv, (ra, *_rest) = stalled_run(monkeypatch, exit_on=True)
    assert codes == [70] and ra.status_code == 503 and "the server exits (--stall-exit on)" in capfd.readouterr().err


def test_the_stall_limit_follows_the_expected_time():
    """auto: STALL_FACTOR times the call's tokens at the lane's measured seconds per token, at least STALL_FLOOR_S; a
    number S fails the call at the larger of S and that; off: never."""
    srv = AppServer(Engine())
    srv.stall_s, srv.call_rate, srv.long_rate, srv.kind = "auto", 1e-3, 1e-2, "graph"  # (the CUDA graph engine)
    assert srv.stall_limit("main", 100) == srv.STALL_FLOOR_S
    assert srv.stall_limit("main", 100_000) == srv.STALL_FACTOR * 100_000 * 1e-3 > srv.STALL_FLOOR_S
    assert srv.stall_limit("long", 10_000) == srv.STALL_FACTOR * 10_000 * 1e-2
    srv.stall_s = 30.0
    assert srv.stall_limit("main", 100) == srv.STALL_FLOOR_S and srv.stall_limit("main", 100_000) == 2000
    srv.stall_s = None
    assert srv.stall_limit("main", 100_000) is None


def test_a_slow_engines_first_long_call_is_not_taken_for_a_stall():
    """--stall-s auto on an engine other than the CUDA graph engine (CPU --mode eager, gguf, ...): before its first call
    ends, the expected speed is SLOW_PRIOR (20 tokens/s), not the graph engine's 30k, so a 20k-token first request on a
    CPU is not failed at the 300 s floor; the first call that ends replaces the prior with its measured speed,
    and later ones average into it. The CUDA graph engine keeps its prior."""
    srv = AppServer(Engine())
    srv.stall_s, srv.kind = "auto", "eager"
    assert srv.stall_limit("main", 20_000) == srv.STALL_FACTOR * 20_000 * srv.SLOW_PRIOR == 20_000
    assert srv.stall_limit("main", 100) == srv.STALL_FLOOR_S
    call = srv.engine_started(1000)
    srv.calls_running[call] -= 50.0  # it ran 50 s: 20 tokens/s
    srv.engine_done(call, 1000)
    assert srv.call_measured and abs(srv.call_rate - 0.05) < 1e-3  # (the measurement, not 0.8 x the prior + ...)
    assert abs(srv.stall_limit("main", 20_000) - srv.STALL_FACTOR * 20_000 * srv.call_rate) < 1e-6
    graph = AppServer(Engine())
    graph.stall_s, graph.kind = "auto", "graph"
    assert graph.stall_limit("main", 20_000) == graph.STALL_FLOOR_S  # (30k tokens/s: the floor)


def test_a_stalled_long_lane_fails_its_requests_and_refuses_new_long_ones():
    """A long-lane engine call past its limit fails its requests and the long lane's queue; new long requests get 503
    while it runs, the main lane is not refused, and the server serves again once the call ends."""
    from basal.server import EngineStalled

    async def go():
        loop = asyncio.get_running_loop()
        srv = AppServer(Engine())
        srv.stall_s = "auto"
        running, queued = loop.create_future(), loop.create_future()
        srv.long_entries = [([[1, 2]], [[3]], queued, None, None, 0.0, 2)]
        call = object()
        srv.watch(call, "long", 2, [running])
        srv.on_stall(call, srv.watched[call], 400.0)
        refused = None
        try:
            await srv.ask([], None, lane="long")
        except EngineStalled as e:
            refused = e
        assert srv.stalled == {"long": call} and not srv.long_entries
        main = srv.stalled.get("main")
        srv.unwatch(call)
        return running.exception(), queued.exception(), refused, main, srv.stalled
    a, b, refused, main, after = asyncio.run(go())
    assert isinstance(a, EngineStalled) and isinstance(b, EngineStalled) and isinstance(refused, EngineStalled)
    assert main is None and after == {}


def test_two_stalled_calls_of_a_lane_keep_it_stalled_until_both_end(capfd):
    """The CUDA graph engine runs two main-lane calls at once, and both stall: the lane serves again (GET /health 200,
    new requests admitted) only once both have ended. Before, the lane kept one stalled call, the later one found, and
    when that one ended it served again with the other still hung."""
    async def go():
        loop = asyncio.get_running_loop()
        srv = AppServer(Engine())
        srv.stall_s = "auto"
        first, second = object(), object()
        srv.watch(first, "main", 2, [loop.create_future()])
        srv.watch(second, "main", 2, [loop.create_future()])
        for call in (first, second):                     # (as stall_watch finds them)
            srv.watched[call][5] = True
            srv.on_stall(call, srv.watched[call], 400.0)
        srv.unwatch(second)                              # one of them ends after all
        during = srv.health()[1], dict(srv.stalled)
        srv.unwatch(first)                               # and then the other
        return during, srv.health()[1], dict(srv.stalled), first
    (status, stalled), after, left, first = asyncio.run(go())
    assert status == 503 and stalled == {"main": first}
    assert after == 200 and left == {}
    assert capfd.readouterr().err.count("serving again") == 1


def test_a_main_lane_stall_leaves_no_pending_entries_in_the_lane_gate(capfd):
    """--long-lane with --stall-s: the main-lane entries a stall drains (the queue, the --scheduler backlog) were counted
    pending in the lane gate when they were queued, and no engine call counts them done. They are dropped from it, so
    once the stalled call ends the gate is empty and a long-lane call alone on the server does not wait at its slice
    boundaries for a main-lane call that never comes (before: 3 stayed pending and between() waited until the stall
    watcher failed the long call too)."""
    import threading

    from basal.server import EngineStalled, LaneGate

    async def go():
        loop = asyncio.get_running_loop()
        srv = AppServer(Engine())
        srv.stall_s, srv.gate = "auto", LaneGate(0.0, cuda=False)
        running = [loop.create_future() for _ in range(2)]  # the stalled call's two entries
        queued = [loop.create_future() for _ in range(2)]
        backlog = loop.create_future()
        srv.gate.main_add(5)  # (as ask counts them: 2 in the call, 2 queued, 1 in the backlog)
        for f in queued:
            srv.queue.put_nowait(([[1, 2]], [[3]], f, None, None))
        srv.backlog = [(([[1, 2]], [[3]], backlog, None, None), 0.0)]
        call = object()
        srv.watch(call, "main", 2, running)
        srv.on_stall(call, srv.watched[call], 400.0)
        during = srv.gate.pending
        srv.gate.main_done(2, 0.0)  # the stalled call ends after all (forward's finally counts its batch)
        srv.unwatch(call)
        return [f.exception() for f in running + queued + [backlog]], during, srv.gate
    errors, during, gate = asyncio.run(go())
    assert all(isinstance(e, EngineStalled) for e in errors)
    assert during == 2 and gate.pending == 0
    gate.busy, gate.resumed = {"long": 1.0, "main": 0.0}, 0.0  # a long-lane call past its slice, over its share
    done = threading.Event()
    threading.Thread(target=lambda: (gate.between(0), done.set()), daemon=True).start()
    assert done.wait(2.0)  # it does not wait for a main-lane call
    assert "serving again" in capfd.readouterr().err


def test_a_stalled_media_call_fails_its_request_and_those_waiting(monkeypatch, capfd):
    """A media engine call (--media on) is a watched engine call too: past its limit it fails its request and the media
    requests waiting for the media thread behind it (503 ENGINE_STALLED), /health answers 503, new media requests are
    refused while it runs, and once it ends the server serves media again; the engine-call metrics count media calls.
    Before, a hung media forward wedged the server silently."""
    import threading

    from test_media import MediaServer, png

    from basal.server import EngineStalled, Server
    monkeypatch.setattr(Server, "STALL_FLOOR_S", 0.3)
    monkeypatch.setattr(Server, "STALL_POLL_S", 0.05)
    srv = MediaServer([0.8, 0.2])
    srv.stall_s, srv.stall_exit, srv.media_rate = "auto", False, 1e-3  # (a 0.3 s limit: the floor)
    assert srv.stall_limit("media", 1) == 0.3
    go, run = threading.Event(), srv.backend.run_media

    def held(*a, **kw):  # the first media call hangs until go is set
        if not go.is_set() and not getattr(held, "once", False):
            held.once = True
            go.wait(10)
        return run(*a, **kw)
    srv.backend.run_media = held
    body = {"state": "", "lang": "pl", "media": [{"type": "image", "data": png()}],
            "questions": {"q": {"type": "noul", "instructions": "Czy?"}}}

    async def main():
        watch = asyncio.get_running_loop().create_task(srv.stall_watch())
        try:
            a = asyncio.create_task(srv._run(body))
            for _ in range(300):  # (the media call counts as a running engine call)
                if srv.calls_running:
                    break
                await asyncio.sleep(0.01)
            assert srv.calls_running, "the media call is not a watched engine call"
            b = asyncio.create_task(srv._run(body))  # waits for the one media thread
            ra, rb = await asyncio.gather(a, b, return_exceptions=True)
            health = srv.health()
            refused = (await asyncio.gather(srv._run(body), return_exceptions=True))[0]
            go.set()
            while srv.stalled:
                await asyncio.sleep(0.02)
            return ra, rb, health, refused, await srv._run(body), srv.engine_calls_done
        finally:
            go.set()
            watch.cancel()
    ra, rb, health, refused, rd, calls = asyncio.run(main())
    assert all(isinstance(r, EngineStalled) for r in (ra, rb, refused)), (ra, rb, refused)
    assert "past its limit" in str(ra) and "media lane is stalled" in str(refused)
    assert health[1] == 503 and health[0]["status"] == "stalled"
    assert rd["answers"]["q"]["type"] == "noul" and calls >= 2  # (the stalled call and the last one, at least)
    err = capfd.readouterr().err
    assert "(media lane, 1 queue entries" in err and "serving again" in err


def test_the_media_lane_keeps_its_own_rate_and_no_slow_prior():
    """The media lane's expected time is its prompts at media_rate (seconds per prompt), measured from media calls only:
    SLOW_PRIOR and the first-call rule are the main lane's (an engine other than the CUDA graph engine before its first
    main-lane call), so they neither raise a media call's limit nor are set by one, and a main-lane call does not
    change media_rate."""
    srv = AppServer(Engine())
    srv.stall_s, srv.kind, srv.media_rate = "auto", "eager", 0.02  # (eager: SLOW_PRIOR on the main lane until measured)
    assert srv.media_rate < srv.SLOW_PRIOR  # (so SLOW_PRIOR applied to media would raise its limit)
    assert srv.stall_limit("media", 1000) == srv.STALL_FACTOR * 1000 * 0.02  # (400 s, not 1000 s at SLOW_PRIOR)
    assert srv.stall_limit("main", 20_000) == srv.STALL_FACTOR * 20_000 * srv.SLOW_PRIOR
    call = srv.engine_started(10, (), "media")
    srv.calls_running[call] -= 5.0  # 10 prompts in 5 s
    srv.engine_done(call, 10, "media")
    assert abs(srv.media_rate - (0.8 * 0.02 + 0.2 * 0.5)) < 1e-3 and not srv.call_measured
    assert srv.stall_limit("main", 20_000) == srv.STALL_FACTOR * 20_000 * srv.SLOW_PRIOR  # (still unmeasured)
    rate = srv.media_rate
    call = srv.engine_started(1000)
    srv.calls_running[call] -= 2.0
    srv.engine_done(call, 1000)
    assert srv.call_measured and abs(srv.call_rate - 2e-3) < 1e-4 and srv.media_rate == rate


def test_worker_exit_fails_admitted_and_changes_readiness():
    from basal.server import EngineStalled, start_worker
    import pytest
    srv = AppServer(Engine())
    async def go():
        future = asyncio.get_running_loop().create_future()
        srv.waiting = {future: [True, 0, "main"]}
        async def broken():
            raise RuntimeError("backend loop stopped")
        await start_worker(srv, broken, "main")
        with pytest.raises(EngineStalled):
            await asyncio.wait_for(future, 1)
        assert srv.health()[1] == 503
        with pytest.raises(EngineStalled):
            srv.overloaded()
    asyncio.run(go())


def test_a_main_lane_call_counts_every_prompts_own_tokens_for_its_stall_limit():
    """The main lane counted only the longest prompt of each queue entry. With SOAM a request is one entry, so a
    request of 60 questions was expected to take as long as one of a single question (1,370 against 1,369 tokens on
    this stub), and on an engine that reads prompt by prompt it could be failed as stalled. The call counts the state
    once (the entry's cut) and every prompt's own tokens, as the long lane does."""
    srv = AppServer(Engine())
    assert srv.soam
    seen = []
    real = srv.engine_started

    def started(tokens=0, futs=(), lane="main"):
        seen.append(tokens)
        return real(tokens, futs, lane)
    srv.engine_started = started

    async def go(n):
        worker = asyncio.create_task(srv.worker())
        try:
            questions = {f"q{i}": {"type": "noul", "instructions": f"Is the customer asking about item {i}?"}
                         for i in range(n)}
            await srv.decide({"state": "The customer wrote a long message about many things. " * 20,
                              "questions": questions})
        finally:
            worker.cancel()
    for n in (1, 60):
        asyncio.run(go(n))
    one, sixty = seen
    assert sixty > 3 * one  # (the state once, then 60 questions' own tokens in both option orders)
    entry = ([[1] * 10, [1] * 12, [1] * 11], None, None, None, 8)
    assert S.entry_tokens(entry) == 8 + 2 + 4 + 3 and S.entry_tokens(entry[:4]) == 33


def test_a_long_lane_call_past_a_stall_s_number_keeps_the_main_lane_serving_until_its_own_limit():
    """By design (the --stall-s help: "S: /health answers 503 while a call (main lane) has run longer than S seconds";
    docs/SERVING.md: basal_engine_call_running_seconds is the main lane's): a long-lane call reads a long state for as
    long as it takes, and the long lane exists so that the main lane keeps serving meanwhile. A 503 past S would make a
    router send this server nothing, short requests included. The long call is watched with its own limit (the larger
    of S and its expected time, Server.stall_limit) and, past that, /health answers 503 "stalled"."""
    import threading

    class HeldLong(Engine):
        def __init__(self):
            super().__init__()
            self.long_entered, self.long_go = threading.Event(), threading.Event()

        def run_long(self, groups, policy=None, between=None):
            self.long_entered.set()
            self.long_go.wait(5)
            return [[[1 / len(x)] * len(x) for x in g[1]] for g in groups]
    eng = HeldLong()
    srv = AppServer(eng)
    srv.long_lane(600, 0.0, cuda=False)
    srv.stall_s = 0.2
    long = {"state": "Long state. " * 80, "questions": {"q": {"type": "choice", "instructions": "Which?",
                                                               "criteria": {"a": "Alpha", "b": "Beta"}}}}

    async def go():
        loop = asyncio.get_running_loop()
        workers = [loop.create_task(srv.worker()), loop.create_task(srv.long_worker())]
        try:
            req = loop.create_task(srv.serve(long))
            while not eng.long_entered.is_set():
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.4)  # (past S)
            during = srv.health(), srv.liveness()[0], dict(srv.watched)
            call = next(iter(srv.watched))
            srv.on_stall(call, srv.watched[call], 400.0)  # (past its own limit, as stall_watch finds it)
            stalled = srv.health()
            failed = (await asyncio.gather(req, return_exceptions=True))[0]  # (its requests get ENGINE_STALLED)
            eng.long_go.set()
            while srv.watched:
                await asyncio.sleep(0.01)
            return during, stalled, failed, srv.health()
        finally:
            for w in workers:
                w.cancel()
    (health, call, watched), stalled, failed, after = asyncio.run(go())
    assert health[1] == 200 and call == 0.0  # (the main lane: idle, serving)
    assert [w[3] for w in watched.values()] == ["long"] and list(watched.values())[0][1] >= srv.STALL_FLOOR_S
    assert stalled[1] == 503 and stalled[0]["status"] == "stalled" and type(failed).__name__ == "EngineStalled"
    assert after[1] == 200  # (the call ended: serving again)


def test_a_long_lane_call_does_not_wait_for_a_stalled_main_lane_call(capfd):
    """--long-lane with --stall-s: while a main-lane call is stalled, its own entries stay pending in the lane gate
    until it ends, so a long-lane call at its slice boundary waited for the main lane's next call to end, which a hung
    call does not do, until its own call held the GPU (up to MAX_WAIT_S of a long request's wait). It goes on at
    once while the main lane is stalled, waiting already or not, and yields as before once the stall ends."""
    import threading

    from basal.server import LaneGate

    srv = AppServer(Engine())
    srv.stall_s, srv.gate = "auto", LaneGate(0.0, cuda=False)
    gate = srv.gate

    def at_slice():  # a long-lane call past its slice, over its share, with a main-lane call pending
        gate.busy, gate.resumed = {"long": 1.0, "main": 0.0}, 0.0
        done = threading.Event()
        threading.Thread(target=lambda: (gate.between(0), done.set()), daemon=True).start()
        return done

    async def go():
        loop = asyncio.get_running_loop()
        running = [loop.create_future() for _ in range(2)]
        gate.main_add(2)  # (the main-lane call's two entries)
        waiting = at_slice()
        await asyncio.sleep(0.2)
        before = waiting.is_set()  # (it waits for the main lane's call to end)
        call = object()
        srv.watch(call, "main", 2, running)
        srv.on_stall(call, srv.watched[call], 400.0)
        woke = await loop.run_in_executor(None, waiting.wait, 2.0)
        during = await loop.run_in_executor(None, at_slice().wait, 2.0)
        gate.main_done(2, 0.0)  # the stalled call ends after all
        srv.unwatch(call)
        return before, woke, during, getattr(gate, "main_stalled", None)
    before, woke, during, after = asyncio.run(go())
    assert not before and woke and during and after is False
    capfd.readouterr()


def test_a_media_call_whose_loop_stopped_before_it_started_does_not_hold_its_thread(capfd):
    """ask_media's thread hands the start of its call to the event loop and waits for it. If the loop stops first (at
    shutdown) but is not closed yet, the hand-over is taken and never run, and the thread waited for ever: the
    interpreter's exit, which joins the media thread, hung. The thread sees that the loop stopped and returns."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from test_media import MediaServer, png

    release = threading.Event()

    class Late(ThreadPoolExecutor):  # (the media thread starts the job only once the loop has stopped)
        def submit(self, fn, *a, **k):
            return super().submit(lambda: (release.wait(10), fn(*a, **k))[1])
    srv = MediaServer([0.8, 0.2])
    pool = Late(1)
    srv._media_pool = pool
    body = {"state": "", "lang": "pl", "media": [{"type": "image", "data": png()}],
            "questions": {"q": {"type": "noul", "instructions": "Czy?"}}}
    loop = asyncio.new_event_loop()
    try:
        task = loop.create_task(srv._run(body))
        loop.run_until_complete(asyncio.sleep(0.3))  # (the media job is submitted, waiting for the thread)
        assert not task.done()
        release.set()  # the loop is stopped (not running), not closed
        done = threading.Event()
        threading.Thread(target=lambda: (pool.shutdown(wait=True), done.set()), daemon=True).start()
        assert done.wait(5.0), "the media thread waits for a loop that stopped"
    finally:
        release.set()
        task.cancel()
        loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        loop.close()
    capfd.readouterr()


def test_the_running_call_gauge_says_it_counts_the_main_lane_and_media_calls_only():
    """basal_engine_call_running_seconds reads 0 while only a --long-lane call runs, but its HELP said "the oldest
    engine call running now (0: none)". --stall-s S is the main lane's limit and a long call has its own, so the
    gauge stays as it is and its HELP (and docs/SERVING.md) names what it counts."""
    srv = AppServer(Engine())

    async def go(c):
        return (await c.get("/metrics")).text
    m = asyncio.run(_with_app(srv, go))
    help_ = next(x for x in m.splitlines() if x.startswith("# HELP basal_engine_call_running_seconds"))
    assert "main lane or media" in help_ and "--long-lane calls are not counted" in help_
