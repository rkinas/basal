"""Gemma 4 on the Apple GPU (one_request): an engine call takes the entries of one request only, never another
request's, so requests in flight together get the engine calls each gets alone. Elsewhere the queued entries of
several requests share a call, as before; Server sets one_request for the eager / mps engines on MPS only."""
import asyncio
from types import SimpleNamespace

import pytest

import basal.server as server_module
from tests.test_cancelled_entries import Counting
from tests.test_http_status import AppServer

Q = {"type": "choice", "instructions": "Which?", "criteria": {"a": "Alpha", "b": "Beta"}}


async def _calls(one_request, soam=False):
    """A request alone in the engine, then two requests (3 and 2 entries without SOAM) queued behind it."""
    eng = Counting()
    srv = AppServer(eng)
    srv.soam, srv.one_request = soam, one_request
    worker = asyncio.get_running_loop().create_task(srv.worker())
    try:
        eng.go.clear()
        first = asyncio.create_task(srv.serve({"state": "first", "questions": {"q": Q}}))
        while not eng.entered.is_set():
            await asyncio.sleep(0.01)
        b = asyncio.create_task(srv.serve({"state": "b", "questions": {f"q{i}": Q for i in range(3)}}))
        c = asyncio.create_task(srv.serve({"state": "c", "questions": {f"q{i}": Q for i in range(2)}}))
        await asyncio.sleep(0.05)
        eng.go.set()
        answers = await asyncio.gather(first, b, c)
        return eng.calls, answers, srv.queue.qsize()
    finally:
        worker.cancel()


def test_one_request_per_engine_call():
    calls, answers, left = asyncio.run(_calls(one_request=True))
    assert calls == [1, 3, 2] and left == 0                     # b's three entries together, then c's two
    batched, answers_batched, _ = asyncio.run(_calls(one_request=False))
    assert batched == [1, 5]                                    # b and c in one call
    assert [a["answers"] for a in answers] == [a["answers"] for a in answers_batched]


def test_one_request_with_soam_is_one_entry_per_call():
    calls, _, left = asyncio.run(_calls(one_request=True, soam=True))
    assert calls == [1, 1, 1] and left == 0


def test_one_request_keeps_max_batch():
    async def go():
        eng = Counting()
        srv = AppServer(eng)
        srv.soam, srv.one_request, srv.max_batch = False, True, 2
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            await srv.serve({"state": "s", "questions": {f"q{i}": Q for i in range(5)}})
            return eng.calls
        finally:
            worker.cancel()
    assert asyncio.run(go()) == [2, 2, 1]


def test_one_request_with_a_backlog_still_serves():
    """A backlog set next to one_request (the CUDA graph engine's --scheduler, refused with it at start-up) does not
    stop the worker: its one-request path takes its own first entry (an empty batch[0] killed the worker)."""
    async def go():
        eng = Counting()
        srv = AppServer(eng)
        srv.soam, srv.one_request = False, True
        srv.backlog = [object()]  # long requests waiting (never with one_request in a real server)
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            res = await asyncio.wait_for(srv.serve({"state": "s", "questions": {f"q{i}": Q for i in range(2)}}), 5)
            return eng.calls, res, worker.done()
        finally:
            worker.cancel()
    calls, res, dead = asyncio.run(go())
    assert calls == [2] and set(res["answers"]) == {"q0", "q1"} and not dead


@pytest.mark.parametrize("scheduler, one_request, refused", [("on", True, True), ("auto", True, False),
                                                             ("off", True, False), ("on", False, False)])
def test_scheduler_on_is_refused_with_one_request(scheduler, one_request, refused):
    why = server_module.one_request_refused(SimpleNamespace(scheduler=scheduler), one_request)
    assert (why is not None) is refused
    if refused:
        assert why.startswith("--scheduler on:") and "auto or off" in why


@pytest.mark.parametrize("kind, dev, g4, want", [("eager", "mps", True, True), ("mps", "mps", True, True),
                                                 ("eager", "cpu", True, False), ("eager", "mps", False, False),
                                                 ("eager", "cuda:0", True, False)])
def test_one_request_is_set_for_gemma_4_on_the_apple_gpu(kind, dev, g4, want):
    backend = SimpleNamespace(dev=dev, g4=object() if g4 else None)
    assert server_module.one_request_of(kind, backend) is want
