"""Acceptance tests for the round-1 server-core findings SRV-01 to SRV-07, each written from the reviewer's scenario:
the two GPU lanes' gate (LaneGate) under a hold, the quadratic sentence splitter and chat-list regex, "errors":
"per_question" on a large state and on questions the batch path refused as a whole, the os._exit paths and the
children they leave behind, and what the in-flight cap and liveness count. No model: the server's stub engines from
tests/test_server.py, tests/test_http_status.py and tests/test_long_lane.py."""
import asyncio
import atexit
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
import torch

from basal import chat, navtree, tasks
from basal import server as server_module
from basal.decisions import DecisionsError
from basal.prompt import RequestError
from basal.server import LaneGate, http_app, start_worker
from tests.test_http_status import BODY, AppServer, Engine
from tests.test_server import FakeServer, Tok


async def _until(cond, seconds=5.0):
    for _ in range(int(seconds * 200)):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timed out")


async def _in_thread(fn):
    """fn() on a daemon thread -> (thread, event set when fn returned)."""
    done = threading.Event()
    t = threading.Thread(target=lambda: (fn(), done.set()), daemon=True)
    t.start()
    return t, done


# --- SRV-01: LaneGate --------------------------------------------------------------------------------------------------

def test_r1_srv_01__a_hold_while_the_long_lane_waits_for_a_main_call_does_not_deadlock_both_lanes():
    """The long lane yields (between: it waits for the main lane's next engine call); meanwhile a long request reaches
    MAX_WAIT_S and the event loop calls hold(True), so the main lane may start no engine call (main_turn). Before the fix
    hold changed `held` without the condition variable and wait_for ignored it: the long lane waited for a main call
    that main_turn never let start, and both lanes hung."""
    gate = LaneGate(0.0, cuda=False, share=0.0)

    async def go():
        gate.hold(False)  # (the main lane's event, as the server's loop makes it)
        gate.main_add(1)  # a short request waits in the main queue
        gate.start()  # the long lane's engine call begins
        long_thread, yielded = await _in_thread(lambda: gate.between(0))
        await asyncio.sleep(0.2)  # the long lane is waiting for the main lane's next call
        gate.hold(True)  # a long request waited MAX_WAIT_S: its lane's call holds the GPU

        async def main_lane():  # as Server._work and forward: main_turn, the engine call, main_done
            await gate.main_turn()
            gate.main_done(1, 0.01)
        main = asyncio.get_running_loop().create_task(main_lane())
        long_done = await asyncio.to_thread(yielded.wait, 2.0)  # the long lane goes on: it holds the GPU now
        if long_done:
            gate.hold(False)  # its call ends (long_worker's finally)
        try:
            await asyncio.wait_for(asyncio.shield(main), 2.0)
            main_done = True
        except asyncio.TimeoutError:
            main_done = False
        # cleanup of a hung gate, so the threads end with the test
        gate.main_dropped(gate.pending)
        gate.hold(False)
        await asyncio.wait_for(main, 2.0)
        long_thread.join(2.0)
        return long_done, main_done

    long_done, main_done = asyncio.run(go())
    assert long_done, "the long lane stayed in between() after hold(True): deadlock"
    assert main_done, "the main lane never got its engine call"


def test_r1_srv_01__a_hold_that_fires_while_the_long_lane_synchronizes_does_not_deadlock(monkeypatch):
    """The reviewer's exact window: between() decided to yield (not held, main work pending), then synchronizes the GPU
    stream; hold(True) fires during that synchronize, before the long lane enters its wait. The CUDA calls are stubbed
    so the window is hit every time on a CPU."""
    gate = LaneGate(0.0, cuda=True, share=0.0)
    loop_box = {}

    class Stream:
        def synchronize(self):  # the timer fires hold(True) on the event loop while the long lane synchronizes
            fired = threading.Event()
            loop_box["loop"].call_soon_threadsafe(lambda: (gate.hold(True), fired.set()))
            fired.wait(2.0)

    class Event:
        def record(self):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: Stream())
    monkeypatch.setattr(torch.cuda, "Event", Event)

    async def go():
        loop_box["loop"] = asyncio.get_running_loop()
        gate.hold(False)
        gate.main_add(1)
        gate.start()
        long_thread, yielded = await _in_thread(lambda: gate.between(0))

        async def main_lane():
            await gate.main_turn()
            gate.main_done(1, 0.01)
        await asyncio.sleep(0.1)
        main = asyncio.get_running_loop().create_task(main_lane())
        long_done = await asyncio.to_thread(yielded.wait, 2.0)
        if long_done:
            gate.hold(False)
        try:
            await asyncio.wait_for(asyncio.shield(main), 2.0)
            main_done = True
        except asyncio.TimeoutError:
            main_done = False
        gate.main_dropped(gate.pending)
        gate.hold(False)
        await asyncio.wait_for(main, 2.0)
        long_thread.join(2.0)
        return long_done, main_done

    long_done, main_done = asyncio.run(go())
    assert long_done and main_done


class _LayeredLong(Engine):
    """A long-lane engine call of three layers, each after LaneGate.between."""
    def __init__(self):
        super().__init__()
        self.long_entered, self.long_done = threading.Event(), threading.Event()

    def run_long(self, groups, policy=None, between=None):
        self.long_entered.set()
        for i in range(3):
            between(i)
        self.long_done.set()
        return [[[1 / len(x)] * len(x) for x in g[1]] for g in groups]


LONG_BODY = {"state": "Long state. " * 80, "questions": {"q": {"type": "choice", "instructions": "Which?",
                                                               "criteria": {"a": "Alpha", "b": "Beta"}}}}


def test_r1_srv_01__a_long_lane_call_waiting_on_a_dead_main_worker_is_released_within_max_wait(monkeypatch):
    """between() waited with no timeout of its own: when the main lane's worker dies (start_worker's supervisor fails
    its work), its queued entries stay pending in the gate and no engine call will ever count them done, so the long
    lane's call waited at its slice boundary for ever. The real long lane (long_worker, with its hold timer at
    MAX_WAIT_S, here 0.5 s) must get going again within about MAX_WAIT_S."""
    monkeypatch.setattr(LaneGate, "MAX_WAIT_S", 0.5)
    eng = _LayeredLong()
    srv = AppServer(eng)
    srv.long_lane(600, 0.0, cuda=False)
    srv.gate.share = 0.0  # it yields whenever main-lane work is pending

    async def go():
        loop = asyncio.get_running_loop()
        long_worker = loop.create_task(srv.long_worker())
        short = loop.create_task(srv.serve(BODY))  # queued in the main lane, whose worker is not running
        await _until(lambda: srv.gate.pending > 0)
        long = loop.create_task(srv.serve(LONG_BODY))
        await _until(eng.long_entered.is_set)
        await asyncio.sleep(0.1)  # the long lane yields to the queued main-lane entry

        async def broken():
            raise RuntimeError("the main worker failed")
        await start_worker(srv, broken, "main")  # the main worker dies
        released = await asyncio.to_thread(eng.long_done.wait, LaneGate.MAX_WAIT_S + 2.0)
        srv.gate.main_dropped(srv.gate.pending)  # (cleanup of a hung gate)
        await asyncio.to_thread(eng.long_done.wait, 2.0)
        await asyncio.gather(short, long, return_exceptions=True)
        long_worker.cancel()
        return released, srv.worker_failure

    released, failure = asyncio.run(go())
    assert failure, "the supervisor did not mark the worker failed"
    assert released, "the long lane still waits for a main-lane call after the main worker died"


def test_r1_srv_01__a_hold_that_starts_while_the_main_lane_waits_for_a_slot_is_respected():
    """The main worker checked main_turn (the hold) before waiting for an engine-call slot: a hold that started while
    it waited for the slot was missed, and the main lane started an engine call although the long lane held the GPU."""
    async def go():
        loop = asyncio.get_running_loop()
        srv = AppServer(Engine())
        srv.long_lane(600, 0.0, cuda=False)
        started = []

        async def forward(batch, slots):
            started.append(len(batch))
            slots.release()
        srv.forward = forward
        slots = asyncio.Semaphore(1)
        await slots.acquire()  # an engine call in flight holds the only slot
        srv.gate.hold(False)
        srv.queue.put_nowait(([[1, 2]], [[3]], loop.create_future(), None, None))
        work = loop.create_task(srv._work(loop, slots))
        await asyncio.sleep(0.1)  # the main lane passed main_turn and waits for the slot
        srv.gate.hold(True)  # a long request waited MAX_WAIT_S: its lane's call holds the GPU
        slots.release()  # the engine call in flight ends
        await asyncio.sleep(0.2)
        during = list(started)
        srv.gate.hold(False)  # the long lane's call ends
        await _until(lambda: started, 2.0)
        work.cancel()
        return during, started

    during, after = asyncio.run(go())
    assert during == [], "the main lane started an engine call while the long lane held the GPU"
    assert after == [1]


# --- SRV-02: the sentence splitter -------------------------------------------------------------------------------------

LIMIT_S = 0.3  # the fixed splitter takes milliseconds here; the quadratic one took seconds at these sizes


@pytest.mark.parametrize("run", [".", "!?", "…"])
def test_r1_srv_02__a_run_of_sentence_punctuation_splits_in_linear_time(run):
    """tasks.units("." * n, "sentence") retried the sentence-end match from every position inside the run: 0.59 s at
    10k characters and 2.27 s at 20k on the reviewer's machine."""
    text = (run * 10_000)[:10_000]
    t = time.perf_counter()
    tasks.units(text, "sentence")
    took = time.perf_counter() - t
    assert took < LIMIT_S, f"units() took {took:.2f} s on {len(text)} punctuation characters"
    # the splitter still splits sentences
    assert len(tasks.units("Ala ma kota. Kot ma Alę! Czy na pewno? Tak.", "sentence")) == 4


def test_r1_srv_02__a_compress_request_over_a_punctuation_run_is_admitted_without_freezing_the_server():
    """tasks.expand runs inside Server.admit on the event loop: one compress request with such a state held /health
    and every other request; the MAX_UNITS check came after the split."""
    srv = FakeServer([0.5, 0.5])
    body = {"state": "." * 10_000, "questions": {"c": {"type": "compress", "instructions": "Payment terms?"}}}
    t = time.perf_counter()
    try:
        srv.admit(body)
    except (RequestError, ValueError):
        pass  # refusing it is fine; taking seconds is not
    took = time.perf_counter() - t
    assert took < LIMIT_S, f"admitting the compress request took {took:.2f} s"


def test_r1_srv_02__navtree_splits_an_untrusted_document_of_punctuation_quickly():
    """The same splitter runs on untrusted documents in basal-navigate build (navtree.split_long)."""
    t = time.perf_counter()
    navtree.split_long("." * 10_000, 2000)
    took = time.perf_counter() - t
    assert took < LIMIT_S, f"navtree.split_long took {took:.2f} s"


# --- SRV-03: the chat-classify list regex ------------------------------------------------------------------------------

def test_r1_srv_03__a_list_line_with_a_long_inner_run_of_spaces_parses_in_linear_time():
    """ITEM = ...\\s*(\\S.*?)\\s*$ backtracked quadratically on "1. a" + " " * n + "b": 0.74 s at 20k and 2.92 s at
    40k on the reviewer's machine, on the event loop, up to three times per message."""
    text = "1. a" + " " * 20_000 + "b\n2. c"
    t = time.perf_counter()
    found = chat.lists(text)
    took = time.perf_counter() - t
    assert took < LIMIT_S, f"chat.lists took {took:.2f} s"
    assert len(found) == 1 and [n for _, n, _ in found[0]] == [1, 2]
    first = found[0][0][2]
    assert first.startswith("a") and first.endswith("b")  # the item's text, trimmed


def test_r1_srv_03__a_chat_completion_with_such_a_line_is_converted_quickly():
    """Through the route's converter (to_systemone, what POST /v1/chat/completions with --chat-classify on runs)."""
    body = {"messages": [{"role": "user", "content": "1. a" + " " * 20_000 + "b\n2. c"}]}
    t = time.perf_counter()
    try:
        chat.to_systemone(body)
    except DecisionsError:
        pass  # a refusal of the over-long line is fine; taking seconds is not
    took = time.perf_counter() - t
    assert took < LIMIT_S, f"to_systemone took {took:.2f} s"


# --- SRV-04: errors per_question on a large state ----------------------------------------------------------------------

class _BytesTok(Tok):
    """Tok with one token per UTF-8 byte, built in C: the stub engine's prompts of a large state stay cheap."""
    def __call__(self, text, add_special_tokens=False):
        enc = lambda s: list(s.encode("utf-8"))  # noqa: E731
        ids = [enc(s) for s in text] if isinstance(text, list) else enc(text)
        return type("E", (), {"input_ids": ids})()


def _loop_stall(body):
    """srv.serve(body) on a FakeServer with a heartbeat on the same event loop -> (answer or exception, longest gap
    between heartbeats in seconds)."""
    srv = FakeServer([0.6, 0.4])
    srv.tok = _BytesTok()

    async def go():
        srv.queue = asyncio.Queue()

        async def worker():
            while True:
                prompts, ids, fut, *_ = await srv.queue.get()
                fut.set_result([srv.probs_for(p, i) for p, i in zip(prompts, ids)])
        loop = asyncio.get_running_loop()
        w = loop.create_task(worker())
        gaps, stop = [], [False]

        async def heartbeat():
            last = time.perf_counter()
            while not stop[0]:
                await asyncio.sleep(0.002)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now
        h = loop.create_task(heartbeat())
        await asyncio.sleep(0.02)
        try:
            out = await srv.serve(body)
        except Exception as e:  # noqa: BLE001
            out = e
        stop[0] = True
        await h
        w.cancel()
        return out, max(gaps)
    return asyncio.run(go())


def test_r1_srv_04__per_question_errors_do_not_hold_the_event_loop_for_every_question():
    """The reviewer's shape, scaled down: a state of many small dicts, many questions, one invalid. After the first
    decide failed, decide_each re-admitted the request once per question, each re-walking the whole state on the event
    loop (975 kB, 561 questions: 8.1 s before any engine work). The loop may stall about as long as for the same
    request without the invalid question, not once per question."""
    state = {"items": [{"k": i} for i in range(4_000)]}
    qs = {f"q{i}": {"type": "noul", "instructions": f"Is item {i} paid?"} for i in range(561)}
    plain_gap = min(_loop_stall({"state": state, "questions": qs})[1] for _ in range(2))
    body = {"state": state, "errors": "per_question", "questions": dict(qs, bad={"type": "choice", "criteria": {}})}
    bound = 0.1 + 3 * plain_gap
    out, gap = _loop_stall(body)
    if gap >= bound:  # (once more: a busy machine; the old code stalls every time)
        out, gap = _loop_stall(body)
    assert isinstance(out, dict), out
    assert out["answers"]["bad"]["code"] == "INVALID_REQUEST" and "noul" in out["answers"]["q0"]
    assert gap < bound, (f"the event loop stalled {gap:.2f} s for the per-question path, {plain_gap:.3f} s for the "
                         "same request without the invalid question")


# --- SRV-05: errors per_question with questions the batch refused as a whole --------------------------------------------

class _DecTok(Tok):
    def decode(self, ids):
        return "".join(map(chr, ids))


class _MediaEngine(Engine):
    media_kinds = ("image",)

    def run_media(self, msgs, ids, images, audio, max_soft_tokens, max_tokens=None):
        return [([1 / len(i)] * len(i), 10, max_soft_tokens) for i in ids]


def _server(media=False):
    srv = AppServer(_MediaEngine() if media else Engine())
    srv.evidence = SimpleNamespace(available=True, spans=lambda *a, **k: [])  # a model with an evidence head
    srv.layout = "canonical"
    if media:  # (the media decoder stubbed: one decoded image)
        srv.media_of = lambda body, pol: dict(images=["img"], audio=[], kinds=["image"], max_soft_tokens=280,
                                              detail="default")
    return srv


def _serve(srv, body):
    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return await srv.serve(body)
        finally:
            w.cancel()
    return asyncio.run(go())


NOUL = {"type": "noul", "instructions": "Is it paid?"}
IMAGE = [{"type": "image", "data": "aGVsbG8="}]


def test_r1_srv_05__media_with_an_evidence_question_fails_only_that_question():
    """"evidence" is refused with media for the whole request; with "errors": "per_question" only the evidence question
    should carry the error and its valid siblings be answered (before: 400 for the whole batch)."""
    control = _serve(_server(True), {"state": "Invoice 1240 PLN.", "media": IMAGE, "questions": {"ok": NOUL}})
    assert "noul" in control["answers"]["ok"]  # (the stub serves media)
    out = _serve(_server(True), {"state": "Invoice 1240 PLN.", "media": IMAGE, "errors": "per_question",
                                 "questions": {"ok": NOUL, "ev": dict(NOUL, evidence=True)}})
    assert "evidence" in out["answers"]["ev"]["error"] and out["answers"]["ev"]["code"] == "INVALID_REQUEST"
    assert "noul" in out["answers"]["ok"]
    assert out["usage"]["errors"] == ["ev"]


def test_r1_srv_05__media_with_a_rank_question_fails_only_that_question():
    out = _serve(_server(True), {"state": "Invoice 1240 PLN.", "media": IMAGE, "errors": "per_question",
                                 "questions": {"ok": NOUL, "best": {"type": "rank", "instructions": "Does {candidate} fit?",
                                                                    "candidates": ["a", "b"]}}})
    assert "media" in out["answers"]["best"]["error"] and out["answers"]["best"]["code"] == "INVALID_REQUEST"
    assert "noul" in out["answers"]["ok"]


def test_r1_srv_05__an_evidence_question_over_a_truncated_state_fails_only_that_question():
    """--context-overflow truncate: evidence is refused for a truncated state; per question, the others are answered
    over the truncated state."""
    def srv():
        s = _server()
        s.tok, s.overflow, s.context = _DecTok(), "truncate", (400, "model context")
        return s
    state = "Invoice 1240 PLN. " * 60
    control = _serve(srv(), {"state": state, "questions": {"ok": NOUL}})
    assert control["usage"].get("truncated") and "noul" in control["answers"]["ok"]
    out = _serve(srv(), {"state": state, "errors": "per_question",
                         "questions": {"ok": NOUL, "ev": dict(NOUL, evidence=True)}})
    assert "truncated" in out["answers"]["ev"]["error"] and out["answers"]["ev"]["code"] == "INVALID_REQUEST"
    assert "noul" in out["answers"]["ok"]


# --- SRV-06: the os._exit paths ----------------------------------------------------------------------------------------

def _chat_child(tmp_path):
    """A ChatSidecar whose 'vLLM' is a child that sleeps (its Python is a script that ignores its arguments)."""
    from basal.chat_sidecar import ChatSidecar
    exe = tmp_path / "python"
    exe.write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")
    exe.chmod(0o755)
    return ChatSidecar("m", "m", python=str(exe), log=str(tmp_path / "chat.log"))


def _exit_cleanup(tmp_path, monkeypatch, trigger):
    """A chat sidecar child and a merged-adapter copy exist; trigger(srv) reaches an os._exit path -> what os._exit
    saw: whether the child was ended (within 2 s) and the merged copy removed by then, and the exit code."""
    from basal import adapter
    side = _chat_child(tmp_path)
    merged = adapter._temp_dir()  # the merged copy --adapter writes for vLLM / SGLang (removed at exit)
    seen = {}

    def fake_exit(code):
        try:
            side.proc.wait(2.0)
            seen["child"] = "ended"
        except subprocess.TimeoutExpired:
            seen["child"] = "running"
        seen["merged copy"] = "left" if merged.exists() else "removed"
        seen["code"] = code
    monkeypatch.setattr(os, "_exit", fake_exit)
    monkeypatch.setattr(server_module.faulthandler, "dump_traceback", lambda *a, **k: None)
    srv = AppServer(Engine())
    srv.stall_s, srv.stall_exit, srv.kind = "auto", True, "graph"
    try:
        asyncio.run(trigger(srv))
    finally:
        side.close()
        atexit.unregister(side.close)
        shutil.rmtree(merged, ignore_errors=True)
    return seen


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX child process")
def test_r1_srv_06__stall_exit_ends_the_chat_server_and_removes_the_merged_adapter_copy(tmp_path, monkeypatch):
    """--stall-exit on: on_stall calls os._exit, which skips the atexit handlers that close the chat sidecar (vLLM,
    tens of GB of GPU memory) and remove the merged-adapter copy."""
    async def stall(srv):
        call = object()
        srv.watch(call, "main", 1, [])
        srv.on_stall(call, srv.watched[call], 400.0)
    seen = _exit_cleanup(tmp_path, monkeypatch, stall)
    assert seen == {"child": "ended", "merged copy": "removed", "code": srv_exit_code()}


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX child process")
def test_r1_srv_06__a_failed_worker_ends_the_chat_server_and_removes_the_merged_adapter_copy(tmp_path, monkeypatch):
    """A worker that fails with --stall-exit on: start_worker's supervisor calls os._exit, skipping the same handlers."""
    async def fail(srv):
        async def broken():
            raise RuntimeError("the worker failed")
        await start_worker(srv, broken, "main")
    seen = _exit_cleanup(tmp_path, monkeypatch, fail)
    assert seen == {"child": "ended", "merged copy": "removed", "code": srv_exit_code()}


def srv_exit_code():
    return server_module.Server.STALL_EXIT


# --- SRV-07: what the in-flight cap and liveness count -----------------------------------------------------------------

def test_r1_srv_07__rank_sub_requests_do_not_count_against_the_cap_of_client_requests():
    """rank.answer fans out its own decide calls, each counted in srv.in_flight, which --max-requests compares against:
    two rank requests in flight (each 1 + max_requests // 2 by the count) refused a third client request with 503
    OVERLOADED, though only three client requests were in flight under a cap of 8."""
    eng = Engine()
    srv = AppServer(eng)
    srv.max_requests = 8
    rank = {"state": "Invoice 1240 PLN.", "questions": {"best": {
        "type": "rank", "instructions": "Does {candidate} fit?", "candidates": [f"c{i}" for i in range(8)], "chunk": 1}}}

    async def go(c):
        eng.go.clear()  # the engine holds every call: the rank requests' own requests stay in flight
        a = asyncio.create_task(c.post("/v1/systemone", json=rank))
        await _until(eng.entered.is_set)
        b = asyncio.create_task(c.post("/v1/systemone", json=rank))
        await asyncio.sleep(0.2)
        third = asyncio.create_task(c.post("/v1/systemone", json=BODY))
        await asyncio.sleep(0.2)
        eng.go.set()
        return await a, await b, await third

    async def main():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            transport = httpx.ASGITransport(app=http_app(srv, "fast"))
            async with httpx.AsyncClient(transport=transport, base_url="http://basal", timeout=30) as c:
                return await go(c)
        finally:
            w.cancel()
    ra, rb, rc = asyncio.run(main())
    assert ra.status_code == 200 and rb.status_code == 200
    assert rc.status_code == 200, f"a third client request under a cap of 8 got {rc.status_code}: {rc.text[:200]}"


class _HeldLong(Engine):
    """An engine whose long-lane call holds until go is set."""
    def __init__(self):
        super().__init__()
        self.long_entered, self.long_go = threading.Event(), threading.Event()

    def run_long(self, groups, policy=None, between=None):
        self.long_entered.set()
        self.long_go.wait(5)
        return [[[1 / len(x)] * len(x) for x in g[1]] for g in groups]


def test_r1_srv_07__a_long_lane_call_is_watched_by_its_own_stall_limit_by_design():
    """review C BUG-37.2, review B minor: a long-lane engine call never entered liveness() (the /metrics gauge
    basal_engine_call_running_seconds), and GET /health with --stall-s S stayed 200 past S. Kept by design: --stall-s S
    is the main lane's limit, and the long lane's calls are watched by their own (the larger of S and their expected
    time, stall_limit). So, as the code now documents: liveness() and the gauge leave the long-lane call out and the
    gauge's help says so; /health stays 200 while it runs past S under its own limit (the main lane still serves), and
    answers 503 "stalled" once it passes that limit, its request failing with ENGINE_STALLED."""
    eng = _HeldLong()
    srv = AppServer(eng)
    srv.long_lane(600, 0.0, cuda=False)
    srv.stall_s = 0.2
    # the long call's own limit, max(S, its auto limit max(floor, factor x tokens x seconds per token)): 0.8 s here
    srv.STALL_FLOOR_S, srv.STALL_FACTOR, srv.STALL_POLL_S = 0.8, 1, 0.05
    long = {"state": "Long state. " * 80, "questions": {"q": {"type": "choice", "instructions": "Which?",
                                                               "criteria": {"a": "Alpha", "b": "Beta"}}}}

    async def go(c):
        req = asyncio.create_task(srv.serve(long))
        try:
            await _until(eng.long_entered.is_set)
            await asyncio.sleep(0.4)  # past S, under the long call's own limit
            call, _ = srv.liveness()
            early = await c.get("/health")
            text = (await c.get("/metrics")).text
            await asyncio.sleep(0.8)  # past its own limit
            late = await c.get("/health")
        finally:
            eng.long_go.set()
        try:
            out = await req
        except Exception as e:  # (ENGINE_STALLED)
            out = e
        return call, early, late, text, out

    async def main():
        loop = asyncio.get_running_loop()
        tasks_ = [loop.create_task(srv.worker()), loop.create_task(srv.long_worker())]
        try:
            transport = httpx.ASGITransport(app=http_app(srv, "fast"))
            async with httpx.AsyncClient(transport=transport, base_url="http://basal", timeout=30) as c:
                return await go(c)
        finally:
            for t in tasks_:
                t.cancel()
    call, early, late, text, out = asyncio.run(main())
    helps = [x for x in text.splitlines() if x.startswith("# HELP basal_engine_call_running_seconds")]
    assert helps and re.search(r"long.lane calls are not counted", helps[0], re.I), helps
    assert call == 0.0, f"liveness() counted the long-lane call ({call})"
    assert early.status_code == 200, (early.status_code, early.text)
    assert late.status_code == 503 and late.json()["status"] == "stalled", (late.status_code, late.text)
    assert isinstance(out, Exception) and "stall" in f"{type(out).__name__} {out}".lower(), out


def test_r1_srv_07__two_stalled_main_calls_keep_health_stalled_until_both_end(monkeypatch, capfd):
    """The graph engine runs two main-lane calls at once, but stalled kept one token per lane: when both stalled and
    the second one ended, /health went back to 200 with the first still hung. The calls go through engine_started /
    engine_done and the stall watcher, as forward runs them."""
    monkeypatch.setattr(server_module.Server, "STALL_FLOOR_S", 0.2)
    monkeypatch.setattr(server_module.Server, "STALL_POLL_S", 0.02)
    monkeypatch.setattr(server_module.faulthandler, "dump_traceback", lambda *a, **k: None)
    srv = AppServer(Engine())
    srv.stall_s, srv.kind = "auto", "graph"

    async def go():
        watcher = asyncio.get_running_loop().create_task(srv.stall_watch())
        first, second = srv.engine_started(1), srv.engine_started(1)
        await _until(lambda: srv.stalls >= 2)  # both past the limit
        srv.engine_done(second, 1)  # the second stalled call ended after all
        during = srv.health()
        srv.engine_done(first, 1)
        after = srv.health()
        watcher.cancel()
        return during, after

    (body, status), after = asyncio.run(go())
    assert status == 503 and body["status"] == "stalled", "health says ok while a stalled main call still runs"
    assert after[1] == 200
