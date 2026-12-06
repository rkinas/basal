"""basal-router --prefix-affinity and --state-holders (3.0, off by default), on stub replicas that keep the states they
answered (a state cache's view): a growing trace goes back to the replica holding its beginning (the share of state
text computed close to one replica's), no replica goes past the load bound, a key's blocks are capped, an affine
replica past the bound or not ready is passed over, only answered states are remembered, and without the options the
router routes as before."""
import asyncio
import json
import math
import random

import httpx
import pytest

from basal import router as R

NAMES = [f"http://r{i}" for i in range(4)]


class Fleet:
    """Stub replicas: each answers 200 (or `status`) and remembers the states it answered; `gate`, when set, holds
    every call until it is set."""

    def __init__(self, status=200):
        self.seen = {n: [] for n in NAMES}
        self.status, self.gate = status, None

    def transport(self):
        async def handler(req):
            base = f"{req.url.scheme}://{req.url.host}"
            if req.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if self.gate is not None:
                await self.gate.wait()
            body = json.loads(req.content)
            if self.status == 200:
                self.seen[base].append(R.state_key(body) or R.structured_key(body))
            ans = {q: {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}} for q in body["questions"]}
            return httpx.Response(self.status, json={"answers": ans})
        return httpx.MockTransport(handler)

    def computed(self, replica, key):
        """The characters of key replica would compute: those after the longest beginning of a state it answered."""
        best = max((len(s) for s in self.seen[replica] if key.startswith(s)), default=0)
        return len(key) - best


def router(fleet, **kw):
    rt = R.Router(NAMES, transport=fleet.transport(), **kw)
    asyncio.run(rt.poll())
    return rt


def body(state):
    return json.dumps({"state": state, "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}}}).encode()


def traces(n=24, turns=6, seed=0):
    """Agent traces: each a system prompt and a task (~2 KB), then one turn appended per request (~300 characters)."""
    rng = random.Random(seed)
    out = []
    for s in range(n):
        head = f"System: you are agent {s}. Task {rng.randrange(10**9)}: " + "plan the work. " * 140  # (~2 KB)
        steps = [head]
        for t in range(turns - 1):
            steps.append(steps[-1] + f"\nTurn {t}: " + " ".join(rng.choice(["read", "edit", "run", "check"]) +
                                                                str(rng.randrange(999)) for _ in range(40)))
        out.append(steps)
    return out


def replay(rt, fleet, order):
    """Send the requests of order ([(trace, turn)]) one at a time -> the share of state characters computed (each
    replica computes what its cache does not hold) and the routing counts."""
    total = computed = 0

    async def go():
        nonlocal total, computed
        for state in order:
            key = R.state_key(json.loads(body(state)))
            r, _ = rt.choose(key)  # (the replica _send will pick: nothing is in flight between the two)
            computed += fleet.computed(r, key)
            total += len(key)
            st, _, _ = await rt.forward("/v1/systemone", body(state), {"content-type": "application/json"})
            assert st == 200
    asyncio.run(go())
    return computed / total


def interleaved(ts):
    """The traces' requests in rounds: turn t of every trace, then turn t + 1 (sessions running side by side)."""
    return [steps[t] for t in range(len(ts[0])) for steps in ts]


def test_a_growing_trace_goes_back_to_the_replica_that_holds_its_beginning():
    ts = traces()
    on_fleet, off_fleet, one = Fleet(), Fleet(), Fleet()
    on = replay(router(on_fleet, prefix_affinity=True), on_fleet, interleaved(ts))
    off = replay(router(off_fleet), off_fleet, interleaved(ts))
    single = R.Router(NAMES[:1], transport=one.transport())
    asyncio.run(single.poll())
    ideal = replay(single, one, interleaved(ts))  # (one replica: every beginning in its cache)
    assert on == pytest.approx(ideal, abs=0.01) and off > on + 0.3, (on, off, ideal)
    rt = router(Fleet(), prefix_affinity=True)
    replay(rt, Fleet(), interleaved(ts))
    hows = {h: sum(n for (_, x), n in rt.routed.items() if x == h) for h in rt.hows}
    assert hows["prefix"] == len(ts) * (len(ts[0]) - 1)  # every turn after the first: its trace's replica


def test_no_replica_goes_past_the_load_bound():
    """Every request of one trace in flight at once: the affine replica takes them up to --load-factor x the mean,
    the others take the rest (no hot-spotting), and the first that come back still find it."""
    fleet = Fleet()
    rt = router(fleet, prefix_affinity=True)
    ts = traces(n=1, turns=2)
    replay(rt, fleet, [ts[0][0]])  # (its beginning answered by one replica)
    fleet.gate = asyncio.Event()
    peak = {}

    async def go():
        async def one():
            return await rt.forward("/v1/systemone", body(ts[0][1]), {"content-type": "application/json"})
        tasks = [asyncio.ensure_future(one()) for _ in range(40)]
        for _ in range(100):
            await asyncio.sleep(0.001)
        peak.update(rt.load)
        fleet.gate.set()
        await asyncio.gather(*tasks)
    asyncio.run(go())
    cap = math.ceil(rt.factor * (sum(peak.values()) + 1) / len(NAMES))
    assert sum(peak.values()) == 40 and max(peak.values()) <= cap, peak
    assert sum(n for (_, h), n in rt.routed.items() if h == "prefix") >= 10  # (the affine replica took its share)


def test_an_overloaded_affine_replica_is_passed_over_and_found_again():
    fleet = Fleet()
    rt = router(fleet, prefix_affinity=True)
    t = traces(n=1, turns=3)[0]
    replay(rt, fleet, t[:1])
    key = R.state_key(json.loads(body(t[1])))
    home, how = rt.choose(key)
    assert how == "prefix"
    rt.load[home] = 10  # (busy: over the bound)
    other, how = rt.choose(key)
    assert other != home and how == "state"
    rt.load[home] = 0
    assert rt.choose(key) == (home, "prefix")
    rt.ready.discard(home)  # (not ready: passed over too)
    assert rt.choose(key)[0] != home


def test_a_key_hashes_and_records_a_bounded_number_of_blocks():
    huge = "x" * (10 * 2**20)  # (10 MiB: 40,960 blocks)
    hs = R.key_blocks(huge)
    assert len(hs) == R.KEY_BLOCKS and R.KEY_ENTRIES == 13  # (blocks 1, 2, 4, ..., 4096: 13)
    fleet = Fleet()
    rt = router(fleet, prefix_affinity=True)
    rt._remember(huge, hs, "main", NAMES[0])
    assert len(rt.blocks["main"]) == R.KEY_ENTRIES
    assert R.recorded(1) == [0] and R.recorded(5) == [0, 1, 3, 4] and R.recorded(8) == [0, 1, 3, 7]
    rt._remember("y" * 300, R.key_blocks("y" * 300), "main", NAMES[1])  # (another key: the first kept)
    assert len(rt.blocks["main"]) == R.KEY_ENTRIES + 1


def test_the_index_and_the_holders_drop_the_least_recently_used(monkeypatch):
    monkeypatch.setattr(R, "MAX_BLOCKS", 3)
    monkeypatch.setattr(R, "HOLDERS", 2)
    rt = router(Fleet(), prefix_affinity=True, state_holders=True)
    for i, k in enumerate(["a" * 256, "b" * 256, "c" * 256, "d" * 256]):
        rt._remember(k, R.key_blocks(k), "main", NAMES[i])
    assert len(rt.blocks["main"]) == 3 and len(rt.holders) == 2
    assert rt._prefix(R.key_blocks("a" * 256), "main", 256) is None  # (the oldest dropped)
    assert rt._prefix(R.key_blocks("d" * 256 + "e" * 10), "main", 266) == NAMES[3]


def test_a_shared_beginning_shorter_than_the_rest_does_not_pin():
    rt = router(Fleet(), prefix_affinity=True)
    letterhead = "ACME Ltd, 1 Road, London. " * 20  # (520 characters: 2 blocks)
    rt._remember(letterhead, R.key_blocks(letterhead), "main", NAMES[2])
    other = letterhead + "An unrelated document. " * 60
    assert rt._prefix(R.key_blocks(other), "main", len(other)) is None
    grown = letterhead + "more"
    assert rt._prefix(R.key_blocks(grown), "main", len(grown)) == NAMES[2]


def test_an_edited_ending_follows_the_longest_recorded_beginning_by_design():
    """Not a bug (by design, docs/SERVING.md "State holders and prefix affinity"): a state keeps blocks 1, 2, 4, ...
    and its last (a bounded number of entries per state), and a later one follows the longest recorded beginning it
    shares when that beginning is at least as long as the rest. A 17-block state edited after its 16th block follows
    it (block 16 is recorded); one edited after its 15th shares 8 recorded blocks, fewer than the 9 after them, and
    goes by the ring; a growing one (its last block shared) follows it."""
    rt = router(Fleet(), prefix_affinity=True)
    rng = random.Random(1)
    first = "".join(rng.choice("abcdefghij") for _ in range(17 * R.BLOCK))
    rt._remember(first, R.key_blocks(first), "main", NAMES[2])
    for shared, want in ((16, NAMES[2]), (15, None), (17, NAMES[2])):
        later = first[: shared * R.BLOCK] + "z" * ((17 - shared) * R.BLOCK) if shared < 17 else first + "z" * 100
        assert rt._prefix(R.key_blocks(later), "main", len(later)) == want, shared


def test_only_answered_states_are_remembered():
    fleet = Fleet(status=422)
    rt = router(fleet, prefix_affinity=True, state_holders=True)
    t = traces(n=1, turns=1)[0]
    asyncio.run(rt.forward("/v1/systemone", body(t[0]), {"content-type": "application/json"}))
    assert not rt.blocks.get("main") and not rt.holders


def test_state_holders_share_a_state_passed_on_once():
    """A state passed on along the ring (its replica busy) is held by two replicas; its later requests go to the less
    loaded of them, within the bound, not to a third replica (a cache miss each time)."""
    fleet = Fleet()
    rt = router(fleet, state_holders=True)
    state = "The policy covers fire and flood. " * 10
    key = R.state_key(json.loads(body(state)))
    first, _ = rt.choose(key)
    asyncio.run(rt.forward("/v1/systemone", body(state), {"content-type": "application/json"}))
    rt.load[first] = 5
    second, how = rt.choose(key)
    assert second != first and how == "state"
    asyncio.run(rt.forward("/v1/systemone", body(state), {"content-type": "application/json"}))
    assert rt.holders[("main", R._h(key))] == [first, second]
    rt.load[first], rt.load[second] = 1, 0
    assert rt.choose(key) == (second, "held")  # (the less loaded holder)
    rt.load[first], rt.load[second] = 0, 1
    assert rt.choose(key) == (first, "held")
    for n in NAMES:
        rt.load[n] = 0
    rt.load[first], rt.load[second] = 9, 9  # (both past the bound: the ring, as before)
    assert rt.choose(key)[1] == "state"


def test_a_list_state_is_keyed_by_its_json_text_with_the_options():
    msgs = [{"role": "user", "content": "Summarise: " + "lorem ipsum " * 40}]
    req = {"state": msgs, "questions": {"q": {}}}
    assert R.state_key(req) is None and R.structured_key(req).startswith('[{"role": "user"')
    fleet = Fleet()
    rt = router(fleet, prefix_affinity=True)
    asyncio.run(rt.forward("/v1/systemone", json.dumps(req).encode(), {"content-type": "application/json"}))
    grown = dict(req, state=msgs + [{"role": "assistant", "content": "ok"}])
    key = R.structured_key(grown)
    assert rt.choose(key)[1] == "prefix"
    off = router(Fleet())
    asyncio.run(off.forward("/v1/systemone", json.dumps(req).encode(), {"content-type": "application/json"}))
    assert sum(n for (_, h), n in off.routed.items() if h == "load") == 1  # (without the options: by load, as before)


def test_without_the_options_the_router_routes_as_before():
    rt = router(Fleet())
    assert rt.hows == ("state", "load") and not rt.prefix and not rt.holding
    keys = [f"document {i} " * (i % 50 + 1) for i in range(300)]
    ring = R.Ring(NAMES)
    assert [rt.choose(k) for k in keys] == [(ring.pick(k, rt.load, rt.ready, rt.factor), "state") for k in keys]
    m = rt.metrics()
    assert "basal_router_affinity_blocks" not in m and "basal_router_state_holders" not in m
    assert 'by="prefix"' not in m and 'by="held"' not in m


def test_the_options_and_their_metrics():
    seen = {}

    def fake_router(*args, **kw):
        seen.update(kw)
        raise SystemExit("stop")
    import basal.router as mod
    real = mod.Router
    mod.Router = fake_router
    try:
        for argv, want in ((["--replicas", NAMES[0]], (False, False)),
                           (["--replicas", NAMES[0], "--prefix-affinity", "on", "--state-holders", "on"], (True, True))):
            with pytest.raises(SystemExit):
                mod.main(argv)
            assert (seen["prefix_affinity"], seen["state_holders"]) == want
    finally:
        mod.Router = real
    rt = router(Fleet(), prefix_affinity=True, state_holders=True)
    replay(rt, Fleet(), interleaved(traces(n=2, turns=2)))
    m = rt.metrics()
    assert "basal_router_affinity_blocks " in m and "basal_router_state_holders " in m and 'by="prefix"' in m
