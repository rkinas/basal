"""Acceptance tests for basal-serve and basal-viz (review findings H-04, H-13, M-05), written from the reviewer's
scenarios: each one fails on the reviewed code and passes once the finding is fixed."""
import asyncio
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import types

import httpx
import pytest
import torch

import basal.server as server_module
from basal.server import READING_CAL, LaneGate, parser, serve_options, served_app
from basal.ui import UI
from tests.test_http_status import BODY, AppServer, Engine, post

XF_H13_3 = pytest.mark.xfail(strict=True, reason="SF-H-13.3: rejected: null/true/false keys are served, shown as JSON "
                                                 "(MK-L10); unhashable keys are 422")
XF_M05_2 = pytest.mark.xfail(strict=True, reason="SF-M-05.2: rejected: documented, with --think auto a task question is "
                                                 "logged as the task answer served (SERVING.md)")


def _serve_with_ui(args, full=True, srv=None):
    """(stub server, UI, the app basal-serve's main builds) for basal-serve with --ui full|on and args."""
    a = parser().parse_args(["--mode", "eager", "--host", "127.0.0.1", "--ui", "full" if full else "on", *args])
    srv = srv or AppServer(Engine())
    u = UI(srv, a, "fast", vars(parser().parse_args([])), full=full)
    return srv, u, served_app(srv, a, ui=u)


def _on(srv, app, fn):
    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
                return await fn(c)
        finally:
            worker.cancel()
    return asyncio.run(go())


# -- H-04.1: two API keys with the same (or an empty) name read each other's kept requests ---------------------------
@pytest.mark.parametrize("name", ["prod", ""])
def test_sf_h_04_1__same_name_keys_cannot_read_each_others_requests(tmp_path, name):
    """--ui full --api-keys with two distinct keys both named "prod" (or ""): key B must not read key A's request text."""
    secrets = ("bsl_key-a-secret", "bsl_key-b-secret")
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"keys": [{"name": name, "sha256": hashlib.sha256(s.encode()).hexdigest()}
                                         for s in secrets]}))
    srv, _, app = _serve_with_ui(["--api-keys", str(keys)])

    async def go(c):
        await c.post("/v1/systemone", json=BODY, headers={"Authorization": f"Bearer {secrets[0]}"})
        return await c.get("/ui/request/1", headers={"Authorization": f"Bearer {secrets[1]}"})
    r = _on(srv, app, go)
    assert r.status_code != 200 and BODY["state"] not in r.text


# -- H-04.2: a multipart request's binary media is kept raw and decoded into the JSON of GET /ui/request/<id> -------
def test_sf_h_04_2__kept_multipart_request_does_not_expand_its_media():
    """--ui full: a multipart request with 200 KB of binary media, read back, must not carry the media bytes (no
    U+FFFD expansion, far smaller than the media)."""
    media = bytes(range(256)) * 800
    content = (b'--b0undary\r\nContent-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n'
               + json.dumps(BODY).encode() + b'\r\n--b0undary\r\nContent-Disposition: form-data; name="media"\r\n'
               b'Content-Type: image/png\r\n\r\n' + media + b"\r\n--b0undary--\r\n")
    srv, _, app = _serve_with_ui([])

    async def go(c):
        await c.post("/v1/systemone", content=content,
                     headers={"content-type": "multipart/form-data; boundary=b0undary"})
        return await c.get("/ui/request/1")
    r = _on(srv, app, go)
    expanded, size = "\ufffd" in r.text, len(r.content)  # (a bool and a number: no 300 KB diff in a report)
    assert r.status_code == 200
    assert not expanded and size < len(media) // 2


# -- H-13: ask_if over option lists with numbers, and option keys that are no key --------------------------------------
def _choice(criteria):
    return {"type": "choice", "instructions": "Which?", "criteria": criteria}


def test_sf_h_13_1__mixed_number_and_string_keys_with_ask_if_answer_422():
    """criteria [1, "a"] and ask_if {"q1": ["b"]}: the request must be refused with 422, not crash with 500."""
    body = {"state": BODY["state"], "questions": {
        "q1": _choice([1, "a"]), "q2": {"type": "noul", "instructions": "Paid?", "ask_if": {"q1": ["b"]}}}}
    assert post(AppServer(Engine()), body).status_code == 422


@pytest.mark.parametrize("value", [1, "1"])
def test_sf_h_13_2__numeric_option_keys_can_be_named_by_ask_if(value):
    """criteria [1, 2] with ask_if {"q1": [1]} (or ["1"]) must be accepted and gate q2 on q1's answer."""
    body = {"state": BODY["state"], "questions": {
        "q1": _choice([1, 2]), "q2": {"type": "noul", "instructions": "Paid?", "ask_if": {"q1": [value]}}}}
    r = post(AppServer(Engine()), body)
    assert r.status_code == 200, r.text
    answers = r.json()["answers"]
    assert (answers["q2"] is None) == (str(answers["q1"]["choice"]) != "1")


@XF_H13_3
@pytest.mark.parametrize("key", [None, True])
def test_sf_h_13_3__option_key_that_is_no_string_or_number_answers_422(key):
    """criteria [null, "a"] or [true, "a"] must be refused with 422 (the reviewer's ask; kept as served)."""
    body = {"state": BODY["state"], "questions": {"q1": _choice([key, "a"])}}
    assert post(AppServer(Engine()), body).status_code == 422


@pytest.mark.parametrize("key", [{}, [1]], ids=["object", "list"])
def test_sf_h_13_3__an_unhashable_option_key_answers_422(key):
    """criteria [{}, "a"] or [[1], "a"]: a key that cannot be a dict key is refused with 422, not served or a 500."""
    body = {"state": BODY["state"], "questions": {"q1": _choice([key, "a"])}}
    assert post(AppServer(Engine()), body).status_code == 422


# -- M-05.1: "trace": true on a media request reads the text calibration ---------------------------------------------
def test_sf_m_05_1__trace_of_media_request_uses_the_media_reading(monkeypatch):
    """A request whose reading has no calibration ({}: media) must be traced with {}, not with the text thresholds."""
    import basal.trace
    srv = AppServer(Engine())
    srv.cal = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.9}}}}}
    seen = []

    async def decide(body):
        READING_CAL.set({})  # (what decide sets for a request with media)
        return {"answers": {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.5, "b": 0.5},
                                  "confidence": 0.5}}, "usage": {}}
    srv.decide = decide
    monkeypatch.setattr(basal.trace, "trace", lambda qs, answers, cal, *rest: seen.append(cal) or {})
    asyncio.run(srv.respond({"state": "x", "questions": {"q": _choice({"a": "A", "b": "B"})}, "trace": True}))
    assert seen == [{}]


# -- M-05.2: the think server's log swap is not undone when the log line fails -------------------------------------
def test_sf_m_05_2__think_log_swap_is_undone_when_logging_fails():
    """second_readout sets self.log = think_log to log; when log_decision raises OSError, self.log must be restored."""
    from basal.think import ThinkServer
    s = ThinkServer.__new__(ThinkServer)
    s.think, s.think_log, s.log = "auto", "think.jsonl", None

    def broken(*_a, **_k):
        raise OSError("disk full")
    s.log_decision = broken
    out = {"answers": {}, "usage": {"truncated": True, "output_tokens": 0, "latency_ms": 0.0}}
    try:
        asyncio.run(s.second_readout({"questions": {}, "think": "auto"}, out, []))
    except OSError:
        pass
    assert s.log is None


@XF_M05_2
def test_sf_m_05_2__think_log_keeps_a_task_questions_decisions():
    """The think server's log line of a request with a classify task must keep the task's decisions
    (<task>::<label>, with their probabilities), not only the task answer tasks.finish built from them."""
    from basal.tasks import SEP
    from basal.think import ThinkServer
    from tests.test_server import FakeServer

    class Probe(ThinkServer, FakeServer):
        def __init__(self):
            FakeServer.__init__(self, lambda p, ids: [1 / len(ids)] * len(ids))
            self.think, self.think_cal, self.think_cal_name, self.think_log = "auto", {}, "off", "think.jsonl"
    s, logged = Probe(), []
    s.log_decision = lambda body, out, *a, **k: logged.append(out)
    asyncio.run(s._run({"state": "Money back please.", "think": "off",
                        "questions": {"i": {"type": "classify", "labels": ["refund", "track"]}}}))
    assert logged and any(SEP in k for k in logged[-1]["answers"])


# -- M-05.3: the lanes, the media thread and MPS out of memory ---------------------------------------------------------
def _stalling_server():
    srv = AppServer(Engine())
    srv.gate = LaneGate(0.0, cuda=False, share=0.0)
    srv.stalled, srv.stalls, srv.stall_exit, srv.backlog, srv.media_futs, srv.long_entries = {}, 0, False, [], None, []
    return srv


def test_sf_m_05_3__long_lane_does_not_wait_for_a_stalled_main_lane(monkeypatch):
    """--long-lane: once the main lane's engine call is found stalled, a long request's engine call must not yield to
    the main lane and wait for it (it waited until MAX_WAIT_S, 30 s, for a main-lane call that never ends)."""
    monkeypatch.setattr(server_module.faulthandler, "dump_traceback", lambda **_: None)
    srv = _stalling_server()
    gate, ran = srv.gate, []

    def run_long(groups, cut, between=None):
        for i in range(3):
            between(i)
        ran.append(len(groups))
        return [[[0.5, 0.5] for _ in g[0]] for g in groups]
    srv.backend.run_long = run_long

    async def go():
        loop = asyncio.get_running_loop()
        srv.long_ready = asyncio.Event()
        fut = loop.create_future()
        gate.main_add(1)  # (the stalled main-lane call's queue entry, counted when it was asked)
        srv.on_stall(object(), (time.perf_counter(), 1.0, [fut], "main", 10, None), 5.0)
        fut.exception()
        lane = loop.create_task(srv.long_worker())
        branch = (0, 0, [(0, 1)], [[1, 2, 3], [1, 2, 4]], [[0, 1], [0, 1]])
        try:
            await asyncio.wait_for(srv.ask([branch], None, lane="long"), 2.0)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            gate.main_dropped(1)  # (frees a long lane still waiting, so the test ends)
            lane.cancel()
            await asyncio.gather(lane, return_exceptions=True)
    answered = asyncio.run(go())
    assert answered and ran == [1]


def test_sf_m_05_3__long_request_moved_to_the_main_lane_leaves_no_counts():
    """--long-lane auto: a running long request moved to the main lane (long_to_main) and answered there leaves
    queued / running counts and the lane gate's pending at 0."""
    srv = AppServer(Engine())
    srv.gate, srv.long_entries, srv.long_failed, srv.waiting = LaneGate(0.0, cuda=False), [], False, None

    async def go():
        srv.long_ready = asyncio.Event()
        branch = (0, 0, [(0, 1)], [[1, 2, 3], [1, 2, 4]], [[0, 1], [0, 1]])
        task = asyncio.get_running_loop().create_task(srv.ask([branch], None, lane="long"))
        await asyncio.sleep(0)
        entry = srv.long_entries.pop()
        srv.started([entry])
        srv.long_to_main([entry], RuntimeError("long lane failed"))
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            await asyncio.wait_for(task, 5)
        finally:
            worker.cancel()
    asyncio.run(go())
    assert (srv.queued, srv.long_queued, srv.long_running, srv.gate.pending) == (0, 0, 0, 0)


def test_sf_m_05_3__media_thread_does_not_wait_forever_for_a_stopped_loop(monkeypatch):
    """ask_media: when the event loop stops (shutdown) before the media call's start runs, the media thread's
    started.wait() must time out instead of blocking the thread (and the exit) forever."""
    made = []

    class FastEvent(threading.Event):  # (a bounded wait runs 50x faster; an unbounded one is unbounded)
        def __init__(self):
            super().__init__()
            made.append(self)

        def wait(self, timeout=None):
            return super().wait(None if timeout is None else timeout / 50)
    monkeypatch.setattr(server_module, "threading", types.SimpleNamespace(**{
        **{k: getattr(threading, k) for k in dir(threading) if not k.startswith("__")}, "Event": FastEvent}))
    srv = AppServer(Engine())
    srv.stalled, srv.media_futs = {}, None
    srv.backend.run_media = lambda *a: []
    pool = concurrent.futures.ThreadPoolExecutor(1)
    hold = threading.Event()
    pool.submit(hold.wait)  # (the media thread starts the call only after the loop has stopped)
    srv.media_pool = lambda: pool
    loop = asyncio.new_event_loop()
    try:
        task = loop.create_task(srv.ask_media([], [], {"kinds": [], "images": [], "audio": [], "max_soft_tokens": None}))
        loop.run_until_complete(asyncio.sleep(0.05))
        hold.set()
        time.sleep(0.3)  # (the media thread asks the stopped loop to run start, then waits)
        loop.close()
        done = pool.submit(lambda: True)
        try:
            freed = done.result(timeout=1.5)
        except concurrent.futures.TimeoutError:
            freed = False
    finally:
        for e in made:
            e.set()
        pool.shutdown(wait=True)
        del task
    assert freed


@pytest.mark.parametrize("error", [RuntimeError("MPS backend out of memory (MPS allocated: 9.00 GB, other "
                                                "allocations: 1.20 GB, max allowed: 10.20 GB)"),
                                   torch.OutOfMemoryError("MPS backend out of memory")])
def test_sf_m_05_3__out_of_memory_on_mps_returns_the_cache(monkeypatch, error):
    """An engine call that runs out of memory on MPS answers 503 and the server must give MPS its cached blocks back
    (torch.mps.empty_cache), as it does on CUDA."""
    calls = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append(1))
    r = post(AppServer(Engine(error=error)), BODY)
    assert r.status_code == 503 and calls


# -- M-05.5: server flags with bounds, the UI's chat completions, basal-viz -------------------------------------------
@pytest.mark.parametrize("args", [
    ["--state-cache-gb", "-1"], ["--state-cache-gb", "nan"], ["--state-cache-gb", "inf"],
    ["--state-cache-disk-gb", "-1"], ["--state-cache-disk-gb", "nan"], ["--state-cache-disk-gb", "inf"],
    ["--graph-memory-gb", "inf"],
    ["--auto-tau", "nan"], ["--auto-tau", "1.5"],
    ["--auto-band", "nan", "0.8"], ["--auto-band", "0.9", "0.1"],
    ["--gpu-memory", "0"], ["--gpu-memory", "1.5"], ["--gpu-memory", "nan"],
    ["--max-len", "0"], ["--max-len", "-1"],
    ["--http-parallel", "0"], ["--http-parallel", "-2"],
])
def test_sf_m_05_5__server_numeric_flags_refuse_out_of_range_values(args, capsys):
    """basal-serve --mode fast must refuse NaN, inf and out-of-range values of its numeric flags at start-up (as the
    flags are read, or in serve_options before the model loads), naming the flag."""
    with pytest.raises(SystemExit) as e:
        serve_options(parser().parse_args(["--mode", "fast", *args]))
    assert args[0] in f"{e.value.code} {capsys.readouterr().err}"


@pytest.mark.parametrize("args", [
    ["--state-cache-gb", "1"], ["--state-cache-disk-gb", "1"], ["--graph-memory-gb", "4"], ["--auto-tau", "0.5"],
    ["--auto-band", "0.1", "0.9"], ["--gpu-memory", "0.5"], ["--max-len", "4096"], ["--http-parallel", "4"],
])
def test_sf_m_05_5__server_numeric_flags_take_values_in_range(args):
    """The control of the test above: the same flags with values in their range start (serve_options passes)."""
    serve_options(parser().parse_args(["--mode", "fast", *args]))


def test_sf_m_05_5__chat_completions_are_seen_by_the_ui():
    """--chat-classify on with --ui on: a POST /v1/chat/completions must be in the UI's ring (seen == requests), not
    left out (the page then warned "0 of 1 requests seen")."""
    srv = AppServer(Engine())
    srv.chat_classify = True
    srv, u, app = _serve_with_ui([], full=False, srv=srv)

    async def go(c):
        await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]})
        u.memo_at = float("-inf")
        return (await c.get("/ui/state")).json()["traffic"]
    traffic = _on(srv, app, go)
    assert traffic["requests"] >= 1 and traffic["seen"] == traffic["requests"]


def test_sf_m_05_5__viz_compares_a_skipped_answer():
    """compare_served with an answer skipped by ask_if (null) must not crash."""
    from basal.viz import compare_served
    res = {"questions": [{"qname": "q2", "label_key": None, "keys": ["true", "false"], "calibrated": [0.4, 0.6]}]}
    out = compare_served(res, {"answers": {"q2": None}})
    assert out["questions"][0]["served_max_diff"] is None


@pytest.fixture
def viz_app(monkeypatch):
    """basal-viz's app as its main builds it, over a stub explainer (no model loads, nothing listens)."""
    import uvicorn

    import basal.viz as viz
    box = {}

    class Srv:
        async def worker(self):
            await asyncio.Event().wait()

        async def decide(self, body):
            return {"answers": {"q": {"type": "noul", "probabilities": {"true": 0.4, "false": 0.6}}}}

    class Explainer:
        name, dev, info = "stub", "cpu", {"model": "stub"}
        fail = None

        def __init__(self, a):
            self.srv = Srv()

        def explain(self, body):
            if Explainer.fail is not None:
                raise Explainer.fail
            return {"model": "stub", "questions": [], "total_ms": 0.0}
    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: box.update(app=app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "stub", "--host", "127.0.0.1"])
    viz.main()
    return box["app"], Explainer


def _viz(app, method, path, **kw):
    from starlette.testclient import TestClient
    with TestClient(app, base_url="http://127.0.0.1:8080") as c:
        return c.request(method, path, **kw)


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]"])
def test_sf_m_05_5__viz_explain_refuses_a_body_that_is_no_request(viz_app, content):
    """POST /api/explain with a body that is not JSON (or not an object) must be a 4xx, not a 500."""
    app, _ = viz_app
    r = _viz(app, "POST", "/api/explain", content=content, headers={"content-type": "application/json"})
    assert 400 <= r.status_code < 500


def test_sf_m_05_5__viz_server_error_does_not_echo_internals(viz_app):
    """A server error in /api/explain must answer 500 without the exception's text (paths, internals)."""
    app, Explainer = viz_app
    Explainer.fail = RuntimeError("failed reading /srv/models/private-checkpoint/config.json")
    r = _viz(app, "POST", "/api/explain", json=BODY)
    assert r.status_code == 500 and "private-checkpoint" not in r.text


def test_sf_m_05_5__viz_page_has_the_security_headers(viz_app):
    """GET / of basal-viz must carry the UI's Content-Security-Policy (never framed, nothing from outside)."""
    app, _ = viz_app
    r = _viz(app, "GET", "/")
    assert r.status_code == 200 and "frame-ancestors 'none'" in r.headers.get("content-security-policy", "")
