"""Acceptance tests, written from the review's description alone: the state cache's disk tier (basal/state_disk.py) and
Gemma 4 states continued from a cached prefix (GraphBackend._continue, _state_check), on CPU with the repo's stubs."""
import hashlib
import json
import os
import random
import struct

import pytest
import torch

from basal import state_disk
from basal.engine import StateCache

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file owners and modes")


@pytest.fixture(autouse=True)
def small_arena(monkeypatch):
    """A 64 MiB arena (the default is 2 GiB) and a short wait for a held DIR."""
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 64 << 20, raising=False)
    monkeypatch.setattr(state_disk.DiskTier, "LOCK_WAIT", 0.3, raising=False)


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    (d / "model.safetensors").write_bytes(bytes(range(256)) * 64)
    return d


def tier(root, budget=1 << 20):
    keyfn = StateCache(1 << 20).key
    return state_disk.DiskTier(root, budget, "sig", keyfn, lambda t: [], lambda n, kv: None), keyfn


def one_state(d, keyfn, tokens=(1, 2, 3)):
    """One float32 state written to disk -> (key, its file, its tensors)."""
    torch.manual_seed(0)
    kv = [(torch.randn(1, 3, 2), torch.randn(1, 3, 2))]
    key = keyfn(list(tokens))
    assert d.save(key, kv, list(tokens))
    d.flush()
    (f,) = d.root.glob("*/*.state")
    return key, f, kv


def header_of(f):
    raw = f.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8: 8 + n]), raw[8 + n:]


def rewrite(f, header, data):
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    os.unlink(f)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw + data)


# --- H-07: Gemma 4, an edited state that shrinks to L <= window + MARGIN, continued from a longer cached one ---

def gemma_window_512():
    """A tiny Gemma 4 (E4B layout) with the review's window of 512 tokens (MARGIN 256 by default: keep_max 768)."""
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    torch.manual_seed(0)
    s, g = "sliding_attention", "full_attention"
    cfg = Gemma4TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16,
                           sliding_window=512, layer_types=[s, s, g, s, s, g], final_logit_softcapping=3.0,
                           max_position_embeddings=1024, hidden_size_per_layer_input=8,
                           vocab_size_per_layer_input=64, num_kv_shared_layers=2)
    m = Gemma4ForCausalLM(cfg).eval()
    m.config._attn_implementation = "sdpa"
    return m.float()


def review_states():
    """State A of n = 900 tokens, and edited state B of L = 750 tokens sharing its first m = 700."""
    rnd = random.Random(7)
    a = [1] + [rnd.randrange(3, 50) for _ in range(899)]
    b = a[:700] + [50 + (a[700] + 1) % 10] + [rnd.randrange(3, 50) for _ in range(49)]
    assert len(a) == 900 and len(b) == 750 and b[700] != a[700]
    return a, b


def group(state):
    return [([state + [10, 11]], [[7, 8]], len(state))]


def gemma_stub(model, model_dir=None, root=None):
    from basal.gemma4_graph import Gemma4Graph
    from tests.test_gemma4_graph import Stub as GemmaStub
    be = GemmaStub(model)
    assert be.gemma.window == 512 and Gemma4Graph.MARGIN == 256
    if root is not None:
        be._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    else:
        be.state_cache = StateCache(1e9)
    return be


def test_sf_h_07_1__edited_gemma_state_saved_to_disk_is_read_back_not_deleted(model_dir, tmp_path):
    """Window 512, MARGIN 256: B (L=750) continues cached A (n=900) at m=700; after a restart B's file must be read back
    (no corruption error, not deleted) and answer as it did in memory."""
    model, root = gemma_window_512(), tmp_path / "states"
    a, b = review_states()
    first = gemma_stub(model, model_dir, root)
    first.run_shared(group(a))
    first.run_shared(group(b))
    st = first.state_cache.stats()
    assert st["prefix_hits"] == 1, st  # B continued A's keys / values (the review's step 1)
    kb = first.state_cache.entries[first.state_cache.key(b)][0]
    assert min(k.shape[1] for k, _ in kb) == 568 + 50  # sliding layers: 568 tokens of A's + 50 of B's own (step 2)
    hit = first.run_shared(group(b))
    first.state_cache.close()
    files = sorted(root.glob("*/*/*.state"))
    assert len(files) == 2
    again = gemma_stub(model, model_dir, root)
    try:
        got = again.run_shared(group(b))
        st = again.state_cache.stats()
        again.state_cache.disk.flush()
        assert st["disk_errors"] == 0 and st["disk_loads"] == 1 and st["misses"] == 0, st
        assert all(f.exists() for f in files)  # the valid file of B is kept
        assert got == hit
    finally:
        again.state_cache.close()


def test_sf_h_07_2__continued_gemma_state_holds_no_more_memory_than_it_counts():
    """The same continuation (n=900, L=750, m=700): every tensor the state cache keeps for B must own exactly its bytes,
    not be a 618-token view of a 750-token allocation the cache counts as 618 tokens."""
    model = gemma_window_512()
    a, b = review_states()
    be = gemma_stub(model)
    be.run_shared(group(a))
    be.run_shared(group(b))
    assert be.state_cache.stats()["prefix_hits"] == 1
    kv, size = be.state_cache.entries[be.state_cache.key(b)][:2]
    held = {}
    for k, v in kv:
        for x in (k, v):
            held[x.untyped_storage().data_ptr()] = x.untyped_storage().nbytes()
    assert sum(held.values()) == size, (sum(held.values()), size)
    for k, v in kv:
        for x in (k, v):
            assert x.untyped_storage().nbytes() == x.nbytes, (tuple(x.shape), x.untyped_storage().nbytes())


# --- H-08: state_disk.py ---

class _Now:
    """A digest pool that hashes at once, as a fast hashing thread does before the reader writes the next span."""

    @staticmethod
    def submit(fn, *a):
        from concurrent.futures import Future
        f = Future()
        f.set_result(fn(*a))
        return f


def test_sf_h_08_1__overlapping_data_offsets_are_refused_and_the_file_removed(tmp_path, monkeypatch):
    """A damaged file whose v.0 data offsets overlap k.0's: the reader fills one buffer region twice while each span's
    digest is hashed (here at once, before the next read). Such a file must be refused and removed, never read as a
    state whose keys hold its values' bytes."""
    monkeypatch.setattr(state_disk, "_DIGESTS_READ", _Now())
    d, keyfn = tier(tmp_path / "states")
    try:
        key, f, kv = one_state(d, keyfn)
        header, data = header_of(f)
        header["v.0"]["data_offsets"] = list(header["k.0"]["data_offsets"])  # (a_1 < b_0: overlapping)
        rewrite(f, header, data)
        got = d.load(key)
        d.flush()
        assert got is None, "a file with overlapping data offsets was used"
        assert not d.has(key) and not f.exists()
    finally:
        d.close()


def test_sf_h_08_1__misaligned_data_offsets_do_not_keep_a_corrupt_file_forever(tmp_path):
    """A damaged file whose float32 tensors start at byte 1 of the data (a misaligned offset; the bytes read and their
    digests consistent): either it is read back correctly, or it is treated as damaged (forgotten, removed) - never
    kept on disk and in the index to fail every read."""
    d, keyfn = tier(tmp_path / "states")
    try:
        key, f, kv = one_state(d, keyfn)
        header, data = header_of(f)
        for x in ("k.0", "v.0"):
            a, b = header[x]["data_offsets"]
            header[x]["data_offsets"] = [a + 1, b + 1]
        rewrite(f, header, data + b"\0")
        for _ in range(2):  # (a file kept fails every read)
            got = d.load(key)
            d.flush()
            if got is None:
                assert not d.has(key) and not f.exists(), "a damaged file kept on disk and in the index"
                break
            (k, v), = got[0]
            assert torch.equal(k, kv[0][0]) and torch.equal(v, kv[0][1])
    finally:
        d.close()


class _EagainOnce:
    """What reading a descriptor opened O_NONBLOCK may do on a filesystem that honours it: the first read returns None
    (EAGAIN), as io.FileIO.readinto does."""

    def __init__(self, f):
        self.f, self.first = f, True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def readinto(self, b):
        if self.first:
            self.first = False
            return None
        return self.f.readinto(b)

    def __getattr__(self, name):
        return getattr(self.f, name)


def test_sf_h_08_2__a_valid_file_is_not_deleted_when_a_nonblocking_read_returns_none(tmp_path, monkeypatch):
    """O_NONBLOCK must not stay on a regular file's descriptor: a read that would return None (EAGAIN) on a
    non-blocking descriptor must not make a valid state "truncated" and delete its file."""
    d, keyfn = tier(tmp_path / "states")
    try:
        key, f, kv = one_state(d, keyfn)
        real = os.fdopen

        def fdopen(fd, mode="r", *a, **k):
            out = real(fd, mode, *a, **k)
            if "r" in mode and "b" in mode and not os.get_blocking(fd):
                return _EagainOnce(out)
            return out
        monkeypatch.setattr(os, "fdopen", fdopen)
        got = d.load(key)
        monkeypatch.setattr(os, "fdopen", real)
        d.flush()
        assert got is not None, "a valid state refused"
        (k, v), = got[0]
        assert torch.equal(k, kv[0][0]) and torch.equal(v, kv[0][1])
        assert f.exists() and d.has(key) and d.stats()["disk_errors"] == 0
    finally:
        d.close()


class _CloseDuringCopy:
    """A tensor stand-in whose host copy (the oversize path of save(), outside the tier's lock) runs while another
    thread closes the tier."""

    def __init__(self, t, on_copy):
        self.t, self.on_copy = t, on_copy
        self.shape, self.dtype = t.shape, t.dtype
        self.is_cuda = False

    def numel(self):
        return self.t.numel()

    def element_size(self):
        return self.t.element_size()

    def detach(self):
        return self

    def to(self, *a, **k):
        self.on_copy()
        return self.t.to(*a, **k)


def test_sf_h_08_3__an_oversize_save_racing_close_leaves_nothing_in_a_dead_queue(tmp_path, monkeypatch):
    """A state larger than the arena is copied to the host outside the lock; close() runs meanwhile. Afterwards no item
    may wait in the queue the stopped writer never reads: the save is dropped, or its file written."""
    import threading
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 4096, raising=False)
    d, keyfn = tier(tmp_path / "states", budget=1 << 30)
    closer = []

    def close_now():
        if not closer:
            t = threading.Thread(target=d.close)
            closer.append(t)
            t.start()
            t.join(2.0)
    k, v = torch.ones(1, 600, 2), torch.ones(1, 600, 2)  # 4800 bytes each: larger than the 4096-byte arena
    tokens = list(range(1, 601))
    key = keyfn(tokens)
    ok = d.save(key, [(_CloseDuringCopy(k, close_now), _CloseDuringCopy(v, close_now))], tokens)
    closer[0].join(5.0)
    assert not closer[0].is_alive()
    written = any(d.root.glob("*/*.state"))
    assert d.queue.empty(), f"save() returned {ok}; {d.queue.qsize()} item(s) left in the queue of a closed tier"
    assert ok is False or written


def test_sf_h_08_4__a_dir_through_symlink_dotdot_resolves_as_the_kernel_does(tmp_path):
    """--state-cache-dir LINK/.. (LINK a symlink to another directory) is the directory the kernel resolves: the parent
    of LINK's target, not os.path.abspath(LINK/..). The state files land there and a later start with the same
    LINK/.. finds them. (The reviewer's abspath reading was rejected: it would name a directory the files never land
    in; this pins the kernel's semantics.)"""
    os.chmod(tmp_path, 0o700)
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (real / "target").mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(real / "target")
    root = os.path.join(str(tmp_path), "link", "..")
    digest = hashlib.sha256(b"sig").hexdigest()[:16]
    d, keyfn = tier(root)
    try:
        key, f, _ = one_state(d, keyfn)
        assert os.path.realpath(f).startswith(os.path.realpath(real / digest) + os.sep), f
        assert not (tmp_path / digest).exists(), "a directory beside LINK was made"
    finally:
        d.close()
    d, _ = tier(root)
    try:
        assert d.has(key), "a later start with the same --state-cache-dir does not find the state"
    finally:
        d.close()


def test_sf_h_08_4__a_dir_with_dotdot_over_a_missing_directory_creates_no_stray_directory(tmp_path):
    """--state-cache-dir NEW/.. with NEW missing: DIR is the normalised path; no directory NEW is made on the way."""
    os.chmod(tmp_path, 0o700)
    root = os.path.join(str(tmp_path), "new", "..")
    d, _ = tier(root)
    try:
        assert (tmp_path / hashlib.sha256(b"sig").hexdigest()[:16]).is_dir()
        assert not (tmp_path / "new").exists()
    finally:
        d.close()


def test_sf_h_08_5__disk_best_falls_back_to_a_usable_shorter_prefix(model_dir, tmp_path, monkeypatch):
    """Gemma 4 (window 5, MARGIN 3): DIR holds a long state A that the request R cannot continue (its sliding layers
    start too late) and a shorter state P sharing 9 tokens with R; after a restart R must continue P from disk, not
    load A, reject it and compute everything."""
    from basal.gemma4_graph import Gemma4Graph
    from tests.test_gemma4_graph import Stub as GemmaStub
    from tests.test_gemma4_graph import separate
    from tests.test_gemma4_graph import tiny as gemma_tiny
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    monkeypatch.setattr(Gemma4Graph, "MARGIN", 3)  # sliding layers keep 5 + 3 = 8 tokens of a longer state
    rnd, root = random.Random(5), tmp_path / "states"
    s = [1] + [rnd.randrange(3, 40) for _ in range(9)]  # 10 shared tokens
    a = s + [40, 41, 42, 43, 44, 45, 46, 47, 48, 49]      # n = 20: sliding layers hold positions 12..19
    p = s[:9] + [55]                                       # n = 10: shares 9 tokens with R, usable at m = 9
    r = s + [50, 51, 52, 53, 54, 56]                       # n = 16: shares 10 with A (unusable), 9 with P
    model = gemma_tiny("e4b", torch.float32)

    def gemma():
        be = GemmaStub(model)
        be._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
        return be
    first = gemma()
    first.run_shared(group(a))
    first.run_shared(group(p))
    first.state_cache.close()
    assert len(list(root.glob("*/*/*.state"))) == 2
    again = gemma()
    try:
        assert again.state_cache.stats()["disk_entries"] == 2
        got = again.run_shared(group(r))
        st = again.state_cache.stats()
        assert st["prefix_hits"] == 1, {k: st[k] for k in ("prefix_hits", "disk_prefix_loads", "misses")}  # R continued P's keys / values, read from disk
        want = separate(model, [r + [10, 11]], [[7, 8]])[0]
        assert torch.allclose(torch.tensor(got[0][0]), want, atol=1e-5)
    finally:
        again.state_cache.close()
