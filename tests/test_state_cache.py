"""The state cache of the graph engine (--state-cache-gb), on CPU: a request's prompts are cut after their state, the
root (template + state) of a second request with the same state comes from the cache and only the questions run,
and every readout still equals a separate forward of its own prompt (fp32). LRU eviction within the byte budget, and
the server's state boundary."""
import random

import pytest
import torch

from basal.engine import GraphBackend, StateCache
from tests.test_engine import tiny
from tests.test_engine16 import Replay, Stub, check
from tests.test_server import FakeServer


def requests(rnd, state, n=3):
    """Groups about one state: one question in one order, two orders, and three questions (SOAM), each with the cut
    after the state."""
    def q(k):
        return [rnd.randrange(3, 50) for _ in range(k)]
    a, b, c = q(3), q(2), q(4)
    cut = len(state)
    return [([state + a + [10, 11]], [[10, 11]], cut),
            ([state + b + [10, 11], state + b + [11, 10]], [[10, 11], [10, 11]], cut),
            ([state + a + [12, 13, 14], state + b + [10, 11], state + c + [11, 10]],
             [[12, 13, 14], [10, 11], [10, 11]], cut)][:n]


def test_pack_ends_the_root_at_the_cut():
    ids, pos, seg, last, par = GraphBackend._pack([[1, 2, 3, 4, 5]], cut=3)
    assert seg == [0, 0, 0, 1, 1] and par == [-1, 0] and last == [4]          # a single prompt becomes two blocks
    ids, pos, seg, last, par = GraphBackend._pack([[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]], cut=2)
    assert seg[:2] == [0, 0] and par[1] == 0 and len(par) == 4               # root, the shared [3, 4], two leaves
    assert GraphBackend._pack([[1, 2, 3]], cut=3)[2] == [0, 0, 0]             # no token after the cut: no cut


def test_cached_states_give_the_same_answers():
    rnd = random.Random(1)
    be = Stub(tiny())
    be.state_cache = StateCache(1e9)
    states = [[1] + [rnd.randrange(3, 50) for _ in range(n)] for n in (12, 30, 47)]  # the last is longer than 48
    first = [g for s in states for g in requests(rnd, s)]
    check(be, first)
    st = be.state_cache.stats()
    assert st["entries"] == 3 and st["hits"] == 0
    seen = len(be.replays)
    again = [g for s in states for g in requests(rnd, s)]          # the same states, other questions
    check(be, again)
    st = be.state_cache.stats()
    assert st["hits"] == 9 and st["entries"] == 3
    # the cached units skip pass 1: every forward of the second call is a pass 2 over the cached state
    assert all(kind == "tree" for kind, _, _ in be.replays[seen:])


def test_lru_budget():
    c = StateCache(budget_bytes=3 * 2 * 4 * 10)                  # three entries of 2 x 10 float32
    kv = lambda: [(torch.zeros(10), torch.zeros(10))]
    for k in range(4):
        c.put(c.key([k]), kv())
    assert c.stats()["entries"] == 3 and c.stats()["evictions"] == 1 and c.get(c.key([0])) is None
    assert c.get(c.key([3])) is not None
    assert StateCache(1e6, salt=b"tenant-a").key([1, 2]) != StateCache(1e6, salt=b"tenant-b").key([1, 2])


def test_server_finds_the_state_boundary():
    srv = FakeServer([0.5, 0.5])
    from basal.server import to_items
    q = to_items("Customer: the parcel arrived damaged.", {"q": {"type": "noul", "instructions": "Damaged?"}})[0]
    cut = srv.state_cut(q)
    from basal.prompt import render
    text = render(srv.tok, q["state"], q["question"], q["options"], q["lang"], srv.fmt)
    assert "".join(map(chr, srv.tok(text).input_ids[:cut])).endswith("the parcel arrived damaged.")
    q = to_items("You", {"q": {"type": "noul", "instructions": "Damaged?"}})[0]  # also a word of the system prompt
    text = render(srv.tok, q["state"], q["question"], q["options"], q["lang"], srv.fmt)
    assert "".join(map(chr, srv.tok(text).input_ids[:srv.state_cut(q)])).endswith("State:\nYou")


def test_cached_states_through_pass2_graphs():
    """With the pass-2 graphs captured, a cached state is copied where pass 1 would have written it and the branch
    rows replay a pass-2 graph."""
    class Warm(Stub):
        SUFFIX_LENS = [8, 16]
    rnd = random.Random(2)
    be = Warm(tiny())
    be.warm()
    used = []
    for key, g in be.graphs.items():
        if key[0] == "x":
            g[0].replay = (lambda r, k: lambda: (used.append(k), Replay.replay(r)))(g[0], key)
    be.state_cache = StateCache(1e9)
    states = [[1] + [rnd.randrange(3, 50) for _ in range(n)] for n in (10, 20)]
    check(be, [g for s in states for g in requests(rnd, s)])
    n = len(used)
    check(be, [g for s in states for g in requests(rnd, s)])
    assert be.state_cache.stats()["hits"] == 6 and len(used) > n


def test_longest_prefix_extends_and_diverges():
    """longest(): a state that extends a cached one shares all of it, an edited one up to the edit (also inside a
    block); fewer than one common block is a miss; an entry that replaces the one it extends drops it from the
    index; eviction drops an entry's blocks."""
    import torch
    from basal.engine import StateCache
    B = StateCache.BLOCK
    kv = [(torch.zeros(1, 4, 2), torch.zeros(1, 4, 2))]
    c = StateCache(1 << 20)
    base = list(range(3 * B + 10))
    c.put(c.key(base), kv, tokens=base)
    key, _, m, n = c.longest(base + [7, 8, 9])
    assert key == c.key(base) and m == n == len(base)
    edited = base[: 2 * B + 5] + [-1] + base[2 * B + 6:]
    assert c.longest(edited)[2] == 2 * B + 5
    assert c.longest(base[: B - 1] + [1]) is None
    longer = base + [7, 8, 9]
    c.put(c.key(longer), kv, tokens=longer, replaces=c.key(base))
    assert not c.has(c.key(base)) and c.longest(base)[0] == c.key(longer)
    small = StateCache(2 * sum(k.numel() * k.element_size() * 2 for k, _ in kv))
    for i in range(3):
        t = [i] + base
        small.put(small.key(t), kv, tokens=t)
    assert small.stats()["evictions"] == 1 and small.longest([0] + base) is None


def test_growing_and_edited_states_reuse_the_cached_prefix():
    """Incremental states (Llama): a state that extends a cached one runs only its new tokens over the cached keys /
    values (in chunks: CHUNK), replacing the old entry; an edited one reuses the common prefix only. Every readout
    equals a separate forward of its prompt (fp32)."""
    rnd = random.Random(2)
    be = Stub(tiny())
    be.state_cache = StateCache(1e9)
    be.state_cache.BLOCK, be.CHUNK = 4, 7
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(40)]
    check(be, requests(rnd, s1, 1))
    s2 = s1 + [rnd.randrange(3, 50) for _ in range(9)]                  # the trace grows
    check(be, requests(rnd, s2, 2))
    st = be.state_cache.stats()
    assert st["prefix_hits"] == 1 and st["entries"] == 1               # s2 replaced s1
    s3 = s2[:22] + [rnd.randrange(3, 50) for _ in range(15)]            # edited after token 22
    check(be, requests(rnd, s3, 1))
    assert be.state_cache.stats()["prefix_hits"] == 2 and be.state_cache.stats()["entries"] == 2


def test_block_fp8_serves_without_the_state_cache(capsys):
    """Block FP8 at load time leaves --state-cache-gb unused (one start-up warning) and the server then does not cut
    requests at their state, so the request path is the one without a cache; other modes keep the cache."""
    from types import SimpleNamespace

    from basal.engine import state_cache_used
    from basal.server import states_cached
    assert state_cache_used(16, "fp8", "block") == 0
    assert capsys.readouterr().out.count("--state-cache-gb is not used") == 1
    assert state_cache_used(16, "fp8", "row") == 16 and state_cache_used(16, None, "row") == 16
    assert state_cache_used(16, "nvfp4", "row") == 16 and state_cache_used(0, "fp8", "block") == 0
    assert capsys.readouterr().out == ""
    a = SimpleNamespace(state_cache_gb=16)
    assert not states_cached(a, SimpleNamespace(state_cache_off=True))
    assert states_cached(a, SimpleNamespace(state_cache_off=False)) and states_cached(a, object())
    assert not states_cached(SimpleNamespace(state_cache_gb=0), object())


@pytest.mark.parametrize("lock", [False, True])
def test_states_are_continued_under_the_launch_lock_only_with_the_flag(monkeypatch, lock):
    """--state-cache-lock on: a continued state (_continue, uncompiled) runs under the launch lock, so never beside the
    forwards of the other call in flight (a compile in one thread failed the other's compiled calls); off (the
    default): no lock taken, as before."""
    rnd = random.Random(2)
    be = Stub(tiny())
    be.state_cache = StateCache(1e9)
    be.state_cache.BLOCK = 4
    be.state_cache_lock = lock
    held, cont = [], be._continue
    monkeypatch.setattr(be, "_continue", lambda *a: held.append(be._launch.locked()) or cont(*a))
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    check(be, requests(rnd, s1, 1))
    check(be, requests(rnd, s1 + [rnd.randrange(3, 50) for _ in range(9)], 1))
    assert held == [lock] and be.state_cache.stats()["prefix_hits"] == 1


def test_state_cache_dir_is_refused_off_posix(monkeypatch, tmp_path):
    """--state-cache-dir needs POSIX file owners, modes, locks and directory descriptors: where they are missing
    (Windows) basal-serve refuses it at option validation, before the model loads, and the disk tier itself too."""
    import basal.server as server_module
    from basal import state_disk
    from basal.server import Server, parser
    monkeypatch.setattr(server_module, "state_disk_supported", lambda: False)
    monkeypatch.setattr("basal.engine.AutoTokenizer.from_pretrained", lambda *a, **k: pytest.fail("loaded first"))
    with pytest.raises(SystemExit, match=r"needs a POSIX system \(Linux, macOS\); on Windows run without it"):
        Server(parser().parse_args(["--mode", "fast", "--state-cache-gb", "4", "--state-cache-dir",
                                    str(tmp_path / "d")]))
    monkeypatch.setattr(state_disk, "fcntl", None)
    assert not state_disk.supported()
    with pytest.raises(ValueError, match=r"needs a POSIX system \(Linux, macOS\)"):
        state_disk.DiskTier(tmp_path / "d", 1 << 20, "sig", lambda t: b"k" * 16, lambda t: [], lambda n, kv: None)
    assert not (tmp_path / "d").exists()


SHARING_OFF = ": with --orders 1 and --soam off the engine shares no prefix, so it caches none"


def built_server(monkeypatch, tmp_path, args, name="GraphBackend"):
    """basal-serve's start-up with these arguments up to its engine (name in basal.server), which is not built ->
    (the engine's keyword arguments, the warnings printed that a flag is not used)."""
    import io
    import json
    from contextlib import redirect_stdout

    import basal.server as server_module

    class Built(Exception):
        pass

    def backend(md, dtype, quant=None, compile=False, **kw):
        raise Built(kw)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: tmp_path)
    monkeypatch.setattr(server_module, name, backend)
    out = io.StringIO()
    with redirect_stdout(out), pytest.raises(Built) as e:
        server_module.Server(server_module.parser().parse_args(["--model", "m"] + args))
    return e.value.args[0], [ln for ln in out.getvalue().splitlines() if "not used" in ln]


@pytest.mark.parametrize("flags, named", [
    (["--state-cache-gb", "4"], "--state-cache-gb is"),
    (["--prefix-cache", "on"], "--prefix-cache is"),
    (["--state-cache-gb", "4", "--prefix-cache", "on"], "--state-cache-gb and --prefix-cache are"),
    (["--state-cache-gb", "4", "--state-cache-dir", "DIR"], "--state-cache-gb and --state-cache-dir are"),
    (["--state-cache-gb", "4", "--prefix-cache", "on", "--state-cache-dir", "DIR"],
     "--state-cache-gb, --prefix-cache and --state-cache-dir are"),
])
def test_caches_without_prefix_sharing_are_named(monkeypatch, tmp_path, flags, named):
    """--orders 1 with --soam off: the graph engine shares no prefix, so it caches no state or prefix; basal-serve
    names the cache flags given in one start-up line, before the engine is built. With prefix sharing on (SOAM, or two
    option orders) nothing is printed. They used to be dropped silently."""
    flags = [str(tmp_path / "states") if f == "DIR" else f for f in flags]
    for sharing, shared in ((["--orders", "1", "--soam", "off"], False), (["--orders", "1", "--soam", "on"], True),
                            (["--orders", "2", "--soam", "off"], True)):
        kw, lines = built_server(monkeypatch, tmp_path, ["--mode", "fast"] + sharing + flags)
        assert kw["shared"] is shared
        assert lines == ([] if shared else [f"basal: warning: {named} not used{SHARING_OFF}"])
    kw, lines = built_server(monkeypatch, tmp_path, ["--mode", "fast", "--orders", "1", "--soam", "off"])
    assert lines == []  # (no cache flag given)


def test_a_state_cache_in_the_early_exit_engine_is_named(monkeypatch, tmp_path):
    """--mode fast-exit keeps no state cache: --state-cache-gb is named in one start-up warning (not refused, so a 2.8
    start command keeps starting); without it nothing is printed."""
    kw, lines = built_server(monkeypatch, tmp_path, ["--mode", "fast-exit", "--state-cache-gb", "4"],
                             "ExitGraphBackend")
    assert "state_cache_gb" not in kw
    assert lines == ["basal: warning: --state-cache-gb is not used: the early-exit engine (--mode fast-exit) keeps no "
                     "state cache"]
    assert built_server(monkeypatch, tmp_path, ["--mode", "fast-exit"], "ExitGraphBackend")[1] == []


def test_state_cache_lock_flag():
    from basal.server import Server, parser
    assert parser().parse_args([]).state_cache_lock == "off"
    assert parser().parse_args(["--state-cache-lock", "on"]).state_cache_lock == "on"
    with pytest.raises(SystemExit, match="--state-cache-lock on needs --state-cache-gb"):
        Server(parser().parse_args(["--mode", "fast", "--state-cache-lock", "on"]))
    with pytest.raises(SystemExit, match="--state-cache-lock on needs --state-cache-gb"):
        Server(parser().parse_args(["--mode", "eager", "--state-cache-gb", "4", "--state-cache-lock", "on"]))


@pytest.mark.parametrize("qwen35", [False, True])
def test_compiled_calls_run_beside_a_compile_in_another_thread(tmp_path, qwen35):
    """A graph engine calls compiled functions from several threads (two engine calls in flight, the lanes) while one
    of them may compile (a cached state continued at a new length, a shape no graph has). torch 2.11's FX tracing flag,
    which AOTAutograd sets while it traces a new graph, is one for the whole process, and while it was set Dynamo
    refused every other thread's compiled calls ("FX to symbolically trace a dynamo-optimized function"): the rare
    HTTP 500 under --mode fast with --state-cache-gb. A graph engine (Llama / Gemma 4, Qwen3.5) lets those calls run
    their compiled code, without a lock: none fails beside a compile loop, and each gives the same result."""
    import json
    import threading
    import types

    import torch._dynamo
    if qwen35:
        (tmp_path / "config.json").write_text(json.dumps(
            {"model_type": "qwen3_5_text", "layer_types": ["linear_attention", "full_attention"]}))
    with torch._dynamo.config.patch(force_compile_during_fx_trace=False):  # as in a new process (undone after)
        try:
            GraphBackend(str(tmp_path))  # no model there: it stops after the process-wide settings
        except Exception:
            pass
        forced = torch._dynamo.config.force_compile_during_fx_trace

        @torch.compile(backend="aot_eager")
        def warm(x):
            return torch.sin(x) * 2 + 1

        x = torch.randn(64)
        ref = warm(x).clone()
        done, results = threading.Event(), []

        def calls():
            while not done.is_set():
                try:
                    results.append(torch.equal(warm(x), ref))
                except RuntimeError as e:
                    results.append(str(e))

        def new(y):
            return torch.cos(y) * 2 - y

        t = threading.Thread(target=calls)
        t.start()
        try:
            for i in range(4):  # a new code object each time, so a new graph: AOTAutograd traces it with torch.fx
                code = new.__code__.replace(co_name=f"new{i}")
                torch.compile(types.FunctionType(code, new.__globals__, closure=new.__closure__),
                              backend="aot_eager")(torch.randn(8))
        finally:
            done.set()
            t.join()
    failed = [r for r in results if r is not True]
    assert results and not failed, f"{len(failed)} of {len(results)} calls failed: {failed[:1]}"
    assert forced  # (this loop fails no call on torch 2.13; set there all the same)


def test_longest_chooses_best_cached_prefix():
    cache = StateCache(budget_bytes=1024)
    prefix = list(range(cache.BLOCK))
    a = prefix + [10]
    b = prefix + [20]
    query = a + [99]
    kv = [(torch.zeros(1), torch.zeros(1))]
    cache.put(cache.key(a), kv, tokens=a)
    cache.put(cache.key(b), kv, tokens=b)
    match = cache.longest(query)
    assert match is not None
    assert match[0] == cache.key(a)
    assert match[2] == len(a)


def test_eviction_preserves_shared_prefix():
    # Two cache entries fit, but three do not.
    cache = StateCache(budget_bytes=16)
    prefix = list(range(cache.BLOCK))
    a = prefix + [10]
    b = prefix + [20]
    c = list(range(1000, 1000 + cache.BLOCK)) + [30]
    kv = [(torch.zeros(1), torch.zeros(1))]
    key_a = cache.key(a)
    key_b = cache.key(b)
    cache.put(key_a, kv, tokens=a)
    cache.put(key_b, kv, tokens=b)
    # Refresh A so B becomes the LRU entry.
    assert cache.get(key_a) is not None
    # Adding C must evict B, not A.
    cache.put(cache.key(c), kv, tokens=c)
    assert cache.has(key_a)
    assert not cache.has(key_b)
    # A is still cached and should be discoverable.
    match = cache.longest(a + [99])
    assert match is not None
    assert match[0] == key_a
    assert match[2] == len(a)


def test_shared_prefix_ties_and_replacement():
    cache = StateCache(1024)
    cache.BLOCK = 4
    prefix = [1, 2, 3, 4]
    a, b = prefix + [10, 1], prefix + [20, 1]
    kv = [(torch.zeros(1), torch.zeros(1))]
    for tokens in (a, b):
        cache.put(cache.key(tokens), kv, tokens=tokens)
    cache.get(cache.key(a))
    assert cache.longest(prefix + [99])[0] == cache.key(a)  # insertion order, independent of LRU
    extended = a + [30]
    cache.put(cache.key(extended), kv, tokens=extended, replaces=cache.key(a))
    assert not cache.has(cache.key(a))
    assert cache.longest(prefix + [99])[0] == cache.key(b)
    assert cache.longest(extended + [31])[2] == len(extended)


def test_best_shared_prefix_continues_the_model_from_the_right_token():
    rnd = random.Random(3)
    be = Stub(tiny())
    be.state_cache = StateCache(1 << 20)
    be.state_cache.BLOCK = 4
    prefix = [1] + [rnd.randrange(3, 50) for _ in range(11)]
    a, b = prefix + [10], prefix + [20]
    for state in (a, b, a + [30]):
        check(be, requests(rnd, state, 1))
    assert not be.state_cache.has(be.state_cache.key(a))  # the whole A was reused, so its extension replaces it
    assert be.state_cache.has(be.state_cache.key(b))
    assert be.state_cache.stats()["entries"] == 2


def test_prefix_index_matches_full_scan_after_updates():
    """Independent oracle: compare every live state's tokens, including edits, short queries and LRU churn."""
    from collections import OrderedDict

    for block in (1, 4, 256):
        rnd = random.Random(42)
        cache = StateCache(5 * 8)
        cache.BLOCK = block
        live = OrderedDict()
        kv = [(torch.zeros(1), torch.zeros(1))]
        base = [rnd.randrange(8) for _ in range(3 * block + 3)]
        for _ in range(300):
            replaces = None
            if live and rnd.random() < 0.5:
                key = rnd.choice(list(live))
                own = live[key]
                if own is not None and rnd.random() < 0.5:
                    tokens, replaces = own + [rnd.randrange(8)], key
                else:
                    tokens = base[:rnd.randrange(len(base) + 1)] + [rnd.randrange(8)]
            else:
                tokens = base[:rnd.randrange(len(base) + 1)] + [rnd.randrange(8)]
            key = cache.key(tokens)
            stored = tokens if rnd.random() < 0.9 else None
            cache.put(key, kv, tokens=stored, replaces=replaces)
            live.pop(replaces, None)
            if key not in live:
                live[key] = stored
            while len(live) > 5:
                live.popitem(last=False)
            touch = rnd.choice(list(live))
            assert cache.get(touch) is kv
            live.move_to_end(touch)

            query = list(rnd.choice(list(live.values())) or base)
            if rnd.random() < 0.5:
                query = query[:rnd.randrange(len(query) + 1)]
            query += [rnd.randrange(8) for _ in range(rnd.randrange(block + 2))]
            lengths = {}
            for k, own in live.items():
                if own is not None:
                    lengths[k] = next((i for i, (a, b) in enumerate(zip(own, query)) if a != b),
                                      min(len(own), len(query)))
            longest = max(lengths.values(), default=0)
            match = cache.longest(query)
            if longest < block:
                assert match is None
            else:
                assert match is not None and match[2] == lengths[match[0]] == longest
                assert match[1] is kv and match[3] == len(live[match[0]])
                live.move_to_end(match[0])
            assert list(cache.entries) == list(live)
            assert cache.stats()["used_bytes"] == 8 * len(live)
        for i in range(5):
            cache.put(cache.key([-i - 1]), kv)  # evict all indexed states with entries without token ids
        assert not cache.index


def test_gemma_cache_chooses_a_usable_prefix(monkeypatch):
    from tests.test_gemma4_graph import Stub as GemmaStub, tiny as gemma_tiny, separate as gemma_separate

    be = GemmaStub(gemma_tiny("e4b", torch.float32))
    query = [1] + [3 + i % 40 for i in range(599)]
    short = query[:299]
    short_kv, _ = be._continue(short)
    groups = [([query + [10, 11]], [[7, 8]], len(query))]
    reference = gemma_separate(be.model, groups[0][0], groups[0][1])[0]
    forward, calls = be._continue, []

    def observed(tokens, prefix=None, m=0):
        calls.append(m)
        return forward(tokens, prefix, m)

    monkeypatch.setattr(be, "_continue", observed)
    for raw_match in (300, 550):  # same bucket, then an unusable match in a deeper bucket
        long = query[:raw_match] + [61] + [62] * 299
        long_kv, _ = forward(long)
        cache = be.state_cache = StateCache(1 << 24)
        cache.put(cache.key(long), long_kv, tokens=long)
        cache.put(cache.key(short), short_kv, tokens=short)
        assert cache.longest(query)[2] == raw_match
        assert be._usable(long_kv, raw_match, len(long)) == 0
        before = cache.stats()["prefix_hits"]
        lru = list(cache.entries)
        assert cache.longest(query, lambda *_: False) is None
        assert cache.stats()["prefix_hits"] == before and list(cache.entries) == lru
        calls.clear()
        got = torch.tensor(be.run_shared(groups)[0][0])
        assert calls == [len(short)]
        assert torch.allclose(got, reference, atol=1e-6)


def test_longest_gives_an_8bit_entry_in_its_dtype_to_usable_and_the_caller():
    """--state-cache-bits 8 with the usable() check: the check reads the keys' shape, and the caller continues from the
    keys / values, so both get the entry dequantised (a packed entry is a tuple of its parts)."""
    torch.manual_seed(0)
    c = StateCache(1 << 30, bits=8)
    toks = list(range(600))
    kv = [(torch.randn(2, 600, 16), torch.randn(2, 600, 16))]
    c.put(c.key(toks), kv, tokens=toks)
    seen = []
    found = c.longest(toks + [7] * 10, usable=lambda kv, m, n: seen.append(tuple(kv[0][0].shape)) or m)
    assert found is not None and found[2] == 600 and found[3] == 600 and seen == [(2, 600, 16)]
    k = found[1][0][0]
    assert k.dtype == kv[0][0].dtype and (k - kv[0][0]).abs().max() < 0.1


def test_longest_takes_usable_and_use_together():
    """#56's usable() and #50's use() in one lookup: usable() rejects a match the caller's keys / values cannot continue,
    the next-longest one is returned, and a prefix hit is counted only when use(key, m, n) says the caller reuses
    it."""
    c = StateCache(1 << 30)
    base = list(range(600))
    long_, short = base + list(range(1000, 1300)), base + list(range(2000, 2100))
    for toks in (long_, short):
        c.put(c.key(toks), [(torch.zeros(1, len(toks), 4), torch.zeros(1, len(toks), 4))], tokens=toks)
    query = long_[:700] + [7] * 50
    found = c.longest(query, usable=lambda kv, m, n: n != len(long_), use=lambda *_: False)
    assert found is not None and found[0] == c.key(short) and found[2] == 600 and c.prefix_hits == 0
    found = c.longest(query, usable=lambda kv, m, n: True, use=lambda *_: True)
    assert found[0] == c.key(long_) and found[2] == 700 and c.prefix_hits == 1
    assert c.longest(query)[0] == c.key(long_) and c.prefix_hits == 2


def test_shortened_gemma_cache_checks_actual_retained_history():
    from types import SimpleNamespace
    from basal.engine import GraphBackend

    gemma = SimpleNamespace(window=512, kv_lens=lambda n: [min(n, 768), n])
    be = SimpleNamespace(gemma=gemma)
    full = torch.zeros(1, 720, 2)
    partial = full[:, 132:]
    kv = [(partial, partial), (full, full)]
    assert GraphBackend._usable(be, kv, 300, 720) == 0
    assert GraphBackend._usable(be, kv, 644, 720) == 644
    assert GraphBackend._usable(be, [(full, full)] * 2, 300, 720) == 300


def test_deep_prefix_trie_readouts_and_parents():
    from basal.engine import GraphBackend
    import sys
    size = 140
    old = sys.getrecursionlimit()
    rows = [[7] * n for n in range(1, size + 1)]
    try:
        sys.setrecursionlimit(125)
        ids, pos, _, readouts, parents = GraphBackend._pack(rows)
    finally:
        sys.setrecursionlimit(old)
    assert ids == rows[-1] and pos == list(range(size))
    assert parents == list(range(-1, size - 1))
    assert readouts == list(range(size))


def test_whole_state_matching_preserves_exact_hits_and_recomputes_edited_roots():
    rnd = random.Random(821)
    backend = Stub(tiny())
    backend.state_cache = StateCache(1e9)
    backend.state_cache.BLOCK = 4
    backend.state_cache_match = "whole"
    state = [1] + [rnd.randrange(3, 50) for _ in range(30)]
    edited = state[:-2] + [42, 43]
    first = requests(rnd, state, 1)
    changed = requests(rnd, edited, 1)
    backend.run_shared(first)
    actual = backend.run_shared(changed)
    assert backend.state_cache.stats()["prefix_hits"] == 0
    assert backend.state_cache.stats()["entries"] == 2
    assert backend.run_shared(changed) == actual
    assert backend.state_cache.stats()["hits"] >= 1


def test_use_receives_the_match_and_counts_only_a_reused_prefix():
    c = StateCache(1 << 30)
    long_ = list(range(700))
    c.put(c.key(long_), [(torch.zeros(1, len(long_), 4), torch.zeros(1, len(long_), 4))], tokens=long_)
    root = long_[:600]
    seen = []
    found = c.longest(root, use=lambda *a: seen.append(a) or False)
    assert found is not None and found[0] == c.key(long_) and found[2] == 600 and found[3] == 700
    assert seen == [(c.key(long_), 600, 700)]
    assert c.prefix_hits == 0
    assert c.longest(root, use=lambda *_: True) is not None and c.prefix_hits == 1
    assert c.longest(root) is not None and c.prefix_hits == 2


def test_a_root_a_cached_state_holds_whole_is_reused_without_a_forward():
    """A root a longer cached state holds whole has no tokens left to extend, so _continue copies the entry's keys
    and values and runs no forward of its own: every readout still equals a separate forward of its prompt, only
    pass 2 runs, and the reuse is counted."""
    rnd = random.Random(3)
    be = Stub(tiny())
    be.state_cache = StateCache(1e9)
    be.state_cache.BLOCK = 4
    long_ = [1] + [rnd.randrange(3, 50) for _ in range(39)]
    check(be, requests(rnd, long_, 1))
    assert be.state_cache.stats()["prefix_hits"] == 0
    found, longest = [], be.state_cache.longest
    be.state_cache.longest = lambda *a, **k: found.append(longest(*a, **k)) or found[-1]
    seen = len(be.replays)
    check(be, requests(rnd, long_[:20], 1))
    # the engine's own lookup found the 40-token entry and matched the 20-token root whole
    assert [(m, n) for _, _, m, n in found] == [(20, 40)]
    assert all(kind == "tree" for kind, _, _ in be.replays[seen:])  # pass 2 only: the root came from the entry
    assert be.state_cache.stats()["prefix_hits"] == 1


def test_units_of_one_call_about_one_root_copy_the_cached_state_once():
    """Several units of one call whose roots are the same state: the first copies it out of the longer entry, the
    rest take what it cached, so one copy and one prefix hit serve them all. longest() returns the longer entry for
    every one of them -- it matches the root whole and was indexed first -- so the root is matched by key instead."""
    rnd = random.Random(3)
    be = Stub(tiny())
    be.state_cache = StateCache(1e9)
    be.state_cache.BLOCK = 4
    long_ = [1] + [rnd.randrange(3, 50) for _ in range(39)]
    check(be, requests(rnd, long_, 1))
    copies, cont = [], be._continue
    be._continue = lambda tokens, prefix=None, m=0: copies.append((len(tokens), m)) or cont(tokens, prefix, m)
    check(be, requests(rnd, long_[:20], 3))                        # six units, every one about the 20-token root
    assert copies == [(20, 20)]
    assert be.state_cache.stats()["prefix_hits"] == 1              # one reuse for the six of them, not six


def test_gemma_falls_back_to_a_continuable_entry_from_one_holding_the_root_whole(monkeypatch):
    """Gemma 4 cannot copy a root a longer entry holds whole (its sliding layers hold fewer tokens than a root of
    that length keeps), so that entry is rejected during the search and the shorter entry the root can continue is
    used instead of running the whole root again. The entry it falls back to is a branch point of the one passed
    over, so it is kept rather than replaced."""
    from tests.test_gemma4_graph import Stub as GemmaStub, tiny as gemma_tiny

    be = GemmaStub(gemma_tiny("e4b", torch.float32))
    root = [1] + [3 + i % 40 for i in range(119)]                  # 120 tokens: under window + MARGIN, so no
    whole = root + [61] * 80                                       # sliding layer of either entry drops a token
    short = root[:40]
    cache = be.state_cache = StateCache(1 << 24)
    cache.BLOCK = 4
    for state in (whole, short):                                   # the longer entry is indexed first
        cache.put(cache.key(state), be._continue(state)[0], tokens=state)
    assert cache.longest(root)[2] == len(root) and be._usable(cache.get(cache.key(whole)), len(root), len(whole))
    calls, cont = [], be._continue
    monkeypatch.setattr(be, "_continue", lambda t, prefix=None, m=0: calls.append(m) or cont(t, prefix, m))
    check(be, [([root + [10, 11]], [[10, 11]], len(root))])
    assert calls == [len(short)]                                   # continued the 40-token entry, no full rerun
    assert cache.get(cache.key(short)) is not None                 # kept: `whole` branches off it


def test_gemma_replaces_its_entry_when_the_one_passed_over_differs_inside_it():
    """Given an entry passed over during the search (its sliding layers no longer reach back to the match) that
    differs from the root inside the entry the root continues, when the root grows from that entry, then it replaces
    it, as a growing trace does: the entry passed over does not branch off the continued one."""
    from tests.test_gemma4_graph import Stub as GemmaStub, tiny as gemma_tiny

    be = GemmaStub(gemma_tiny("e4b", torch.float32))
    be.gemma.MARGIN = 3                                            # sliding layers keep window 5 + MARGIN 3 tokens
    root = [1] + [3 + i % 40 for i in range(51)]                   # 52 tokens
    continued = root[:42]
    passed = root[:41] + [61] * 20                                 # differs from root at 41, inside `continued`
    cache = be.state_cache = StateCache(1 << 24)
    cache.BLOCK = 4
    for state in (passed, continued):                              # the entry passed over is indexed first
        cache.put(cache.key(state), be._continue(state)[0], tokens=state)
    check(be, [([root + [10, 11]], [[10, 11]], len(root))])
    assert cache.get(cache.key(continued)) is None
