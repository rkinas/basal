"""A request's wait is bounded under a full queue (--long-lane): both lanes queue their work on one GPU in order, so
under constant short traffic each long-lane layer waits behind the main lane's engine calls queued before it, and a
long request advanced about one layer per main-lane call (Gemma 4 31B at 32 clients: long requests waited 300-600 s
while short ones were answered in 2 s). Once a long request has waited LaneGate.MAX_WAIT_S its lane's call holds the
GPU until it ends; the main lane's requests keep their order and are answered after it.

The engine here is a stand-in with one in-order "stream" (a thread that runs the work it is given in the order it was
queued): a main-lane call is 40 ms of work, a long-lane call 30 layers of 4 ms, each queued behind whatever the main
lane queued before it, as on a GPU."""
import asyncio
import queue
import threading
import time

from basal.server import LaneGate
from tests.test_http_status import AppServer
from tests.test_long_lane import LONG, SHORT, probs

MAIN_S, LAYER_S, LAYERS = 0.04, 0.004, 30


class Stream:
    """One in-order stream: run(seconds) queues that much work and returns when it has run."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            seconds, done = self.q.get()
            time.sleep(seconds)
            done.set()

    def run(self, seconds):
        done = threading.Event()
        self.q.put((seconds, done))
        done.wait()


class OneGpu:
    """The main lane's calls (two in flight, as the CUDA graph engine's) and the long lane's layers on one stream."""
    policies, state_cache, inflight = {}, None, 2

    def __init__(self):
        self.stream = Stream()

    def run_shared(self, groups, policy=None):
        self.stream.run(MAIN_S)
        return [[probs(p, x) for p, x in zip(*g[:2])] for g in groups]

    def run_long(self, groups, policy=None, between=None):
        for i in range(LAYERS):
            between(i)
            self.stream.run(LAYER_S)
        return [[probs(p, x) for p, x in zip(*g[:2])] for g in groups]


def full_queue(max_wait, clients=12, longs=3, seconds=6.0):
    """`clients` clients sending short requests back to back while `longs` long requests come in at 0.1 s, until the
    long ones are answered (at most `seconds`) -> (the long requests' waits, the short ones' waits, holds)."""
    srv = AppServer(OneGpu())
    srv.long_lane(600, 0.0, cuda=False)  # (--long-lane on: the long requests always take the long lane)
    srv.gate.MAX_WAIT_S = max_wait

    async def go():
        tasks = [asyncio.create_task(srv.worker()), asyncio.create_task(srv.long_worker())]
        short_waits, done = [], asyncio.Event()

        async def client():
            while not done.is_set():
                t = time.perf_counter()
                out = await srv.serve(SHORT)
                assert out["answers"]["q"]["type"] == "choice"
                short_waits.append(time.perf_counter() - t)

        async def long_one():
            t = time.perf_counter()
            out = await srv.serve(LONG)
            assert out["usage"]["lane"] == "long"
            return time.perf_counter() - t
        shorts = [asyncio.create_task(client()) for _ in range(clients)]
        await asyncio.sleep(0.1)
        longs_ = [asyncio.create_task(long_one()) for _ in range(longs)]
        finished, _ = await asyncio.wait(longs_, timeout=seconds)
        done.set()
        long_waits = [t.result() for t in finished] + [seconds] * (longs - len(finished))
        await asyncio.wait(longs_ + shorts, timeout=seconds)
        for t in tasks + longs_ + shorts:
            t.cancel()
        return long_waits, short_waits
    long_waits, short_waits = asyncio.run(go())
    return long_waits, short_waits, srv.gate.holds


def test_a_long_request_under_a_full_queue_waits_at_most_about_max_wait():
    long_waits, short_waits, holds = full_queue(max_wait=0.5)
    assert holds >= 1
    assert max(long_waits) < 0.5 + 1.5  # (its wait, then its call alone and the main calls that were in flight)
    assert short_waits and max(short_waits) < 1.5  # (no short request overtaken for long either)


def test_without_the_bound_a_long_request_waits_for_the_main_lane_to_empty():
    """The starvation the bound ends (MAX_WAIT_S out of reach): the long requests advance about one layer per main-lane
    call, many times slower than the bound allows."""
    long_waits, _, holds = full_queue(max_wait=1e9, seconds=4.0)
    assert holds == 0 and min(long_waits) > 2.0  # (about 2.8 s; with the bound about 0.75 s)


def test_the_hold_opens_the_main_lane_again_and_a_stall_ends_it():
    """hold(True) closes the main lane's turn until hold(False); a stalled long call (on_stall) ends it too."""
    async def go():
        gate = LaneGate(0.0, cuda=False)
        gate.hold(True)
        turn = asyncio.create_task(gate.main_turn())
        await asyncio.sleep(0.05)
        assert not turn.done()
        gate.hold(False)
        await asyncio.wait_for(turn, 1)
        await asyncio.wait_for(gate.main_turn(), 1)  # (not held: at once)
        srv = AppServer(OneGpu())
        srv.long_lane(600, 0.0, cuda=False)
        srv.stall_s, srv.watched, srv.stalled, srv.stall_exit, srv.stalls = 1.0, {}, {}, False, 0
        srv.gate.hold(True)
        srv.on_stall(object(), [time.perf_counter(), 1.0, [], "long", 10, True], 2.0)
        assert not srv.gate.held
    asyncio.run(go())
