"""The state cache's disk tier (--state-cache-dir, basal/state_disk.py), on CPU with the graph engine's stub: a state
read from disk gives the probabilities a computed one gives, bit for bit, also after a restart and for a state that
only begins with a stored one; the directories and files are this user's only, and so must be the directories above
DIR; files of another user, open to others, symlinks, of another signature, or failing their key, digest or shape
checks are not used; the signature follows the model's files, its adapter and the options; the disk never fails a
request, and the request path never waits on it. (DIR is trusted like the model's files: a consistent file written
by this user is used.)"""
import json
import os
import random
import stat
import struct
import time

import pytest
import torch

from basal import state_disk
from basal.engine import StateCache
from tests.test_engine import tiny
from tests.test_engine16 import Stub, check
from tests.test_state_cache import requests

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX file owners and modes")


@pytest.fixture(autouse=True)
def small_arena(monkeypatch):
    """A 64 MiB arena (the default is 2 GiB of pinned memory) and a short wait for a held DIR."""
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 64 << 20, raising=False)
    monkeypatch.setattr(state_disk.DiskTier, "LOCK_WAIT", 0.3, raising=False)


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (d / "model.safetensors").write_bytes(bytes(range(256)) * 1024)
    return d


OPEN = {}  # root -> the last engine started on it: closed when another starts there (a restart)


def engine(model_dir, root, bits=16, disk_gb=1.0):
    """A stub graph engine with a state cache and its disk tier under root (the model's own files: model_dir); the
    engine last started on root is stopped first (its writes done, its lock released), as in a restart."""
    old = OPEN.pop(str(root), None)
    if old is not None:
        old.state_cache.close()
    be = Stub(tiny())
    be._state_disk(model_dir, root, disk_gb, {"dtype": "float32"}, 1, bits)
    OPEN[str(root)] = be
    return be


def states(rnd):
    return [[1] + [rnd.randrange(3, 50) for _ in range(n)] for n in (12, 30, 47)]  # the last beyond the largest graph


@pytest.mark.parametrize("bits", [16, 8])
def test_a_state_from_disk_answers_as_a_computed_one(model_dir, tmp_path, bits):
    """A server writes its states; a new one (an empty memory, a restart) reads them back on a miss: every
    probability the same bits as the first server's (which computed them) and as a server without a disk tier; its
    hits are disk loads, nothing is computed twice. With --state-cache-bits 8 the file holds the state as computed and
    the memory entry is quantised from it, as for a computed state."""
    root = tmp_path / "states"
    gs = [g for s in states(random.Random(1)) for g in requests(random.Random(2), s)]
    plain = Stub(tiny())
    plain.state_cache = StateCache(1e9, bits=bits)
    computed, hit = plain.run_shared(gs), plain.run_shared(gs)  # (16 bits: the same; 8 bits: the hits dequantised)
    first = engine(model_dir, root, bits)
    assert first.run_shared(gs) == computed
    first.state_cache.disk.flush()
    assert first.state_cache.stats()["disk_writes"] == 3
    again = engine(model_dir, root, bits)
    assert again.state_cache.stats()["disk_entries"] == 3
    assert again.run_shared(gs) == hit
    assert bits == 8 or hit == computed
    st = again.state_cache.stats()
    assert st["disk_loads"] == 3 and st["hits"] == len(gs) and st["misses"] == 0 and st["disk_writes"] == 0
    again.state_cache.close()


def test_a_state_that_begins_with_one_on_disk_continues_it(model_dir, tmp_path, monkeypatch):
    """After a restart, a growing state (an agent trace) continues the longest stored prefix read from disk: only its
    new tokens are computed, and its answers equal a fresh computation's."""
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    rnd, root = random.Random(3), tmp_path / "states"
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    s2 = s1 + [rnd.randrange(3, 50) for _ in range(9)]
    first = engine(model_dir, root)
    check(first, requests(random.Random(4), s1, 1))
    first.state_cache.disk.flush()
    again = engine(model_dir, root)
    check(again, requests(random.Random(5), s2, 1))
    st = again.state_cache.stats()
    assert st["disk_prefix_loads"] == 1 and st["prefix_hits"] == 1


@pytest.mark.parametrize("bits", [16, 8])
def test_continuing_a_state_from_disk_equals_continuing_it_from_memory(model_dir, tmp_path, monkeypatch, bits):
    """A growing state continued from a stored prefix read from disk after a restart answers exactly as when the
    prefix was in memory all along; at 8 bits too (the prefix continued is the quantised entry in both cases)."""
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    rnd = random.Random(12)
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    s2 = s1 + [rnd.randrange(3, 50) for _ in range(9)]
    g1, g2 = requests(random.Random(13), s1, 1), requests(random.Random(14), s2, 1)
    plain = Stub(tiny())
    plain.state_cache = StateCache(1e9, bits=bits)
    plain.run_shared(g1)
    want = plain.run_shared(g2)
    first = engine(model_dir, tmp_path / "states", bits)
    first.run_shared(g1)
    first.state_cache.disk.flush()
    again = engine(model_dir, tmp_path / "states", bits)
    assert again.run_shared(g2) == want
    assert again.state_cache.stats()["disk_prefix_loads"] == 1


def test_a_file_is_read_only_when_it_matches_more_than_memory(model_dir, tmp_path, monkeypatch):
    """While a longer state is in memory, a shorter file it extends (its write not done yet) is not read."""
    import threading
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    rnd = random.Random(15)
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    s2 = s1 + [rnd.randrange(3, 50) for _ in range(9)]
    s3 = s2 + [rnd.randrange(3, 50) for _ in range(5)]
    be = engine(model_dir, tmp_path / "states")
    check(be, requests(random.Random(16), s1, 1))
    be.state_cache.disk.flush()
    hold, write = threading.Event(), state_disk.DiskTier._write
    monkeypatch.setattr(state_disk.DiskTier, "_write", lambda self, *a: hold.wait() and write(self, *a))
    check(be, requests(random.Random(17), s2, 1))  # (its file waits: the disk still holds s1's only)
    check(be, requests(random.Random(18), s3, 1))
    st = be.state_cache.stats()
    hold.set()
    assert st["disk_prefix_loads"] == 0 and st["prefix_hits"] == 2


def test_the_directory_and_files_are_this_users_only(model_dir, tmp_path):
    root = tmp_path / "states"
    be = engine(model_dir, root)
    check(be, requests(random.Random(6), states(random.Random(6))[0], 1))
    be.state_cache.disk.flush()
    dirs = [root, be.state_cache.disk.root] + [p for p in be.state_cache.disk.root.iterdir() if p.is_dir()]
    assert len(dirs) == 18 and all(stat.S_IMODE(os.lstat(d).st_mode) == 0o700 for d in dirs)
    files = list(be.state_cache.disk.root.glob("*/*.state")) + [be.state_cache.disk.root / state_disk.LOCK]
    assert len(files) == 2 and all(stat.S_IMODE(os.lstat(f).st_mode) == 0o600 for f in files)


def test_a_directory_open_to_others_a_symlink_or_anothers_is_refused(model_dir, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    os.chmod(shared, 0o755)
    with pytest.raises(SystemExit, match="open to other users"):  # (one line, no traceback)
        engine(model_dir, shared)
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(real)
    with pytest.raises(SystemExit, match="symlink"):
        engine(model_dir, tmp_path / "link")
    mine = os.getuid()
    monkeypatch.setattr(state_disk.os, "getuid", lambda: mine + 1)
    with pytest.raises(SystemExit, match="owned by uid"):
        engine(model_dir, real)


def test_missing_directories_above_dir_are_made_private(model_dir, tmp_path, monkeypatch):
    """Directories above DIR that do not exist yet are made 0700, whatever the umask (002 would make them group-
    writable, which the check refuses)."""
    old = os.umask(0o002)
    try:
        engine(model_dir, tmp_path / "a" / "b" / "states")
    finally:
        os.umask(old)
    assert all(stat.S_IMODE(os.lstat(d).st_mode) == 0o700 for d in (tmp_path / "a", tmp_path / "a" / "b"))


@pytest.mark.parametrize("mode, what", [(0o777, "refused"), (0o775, "warned"), (0o1777, "ok"), (0o755, "ok")])
def test_a_directory_above_dir_all_users_can_write_is_refused(model_dir, tmp_path, capsys, mode, what):
    """A directory above DIR that all users can write without the sticky bit (anyone could rename DIR away and put
    another in its place) refuses start-up, naming itself and the fix; one only its group can write (user-private
    groups, Kubernetes fsGroup or OpenShift volumes) is named in a warning; /tmp's 1777 and a 755 parent are fine."""
    parent = tmp_path / "parent"
    parent.mkdir()
    os.chmod(parent, mode)
    real = os.path.realpath(parent)
    if what == "refused":
        with pytest.raises(SystemExit) as e:
            engine(model_dir, parent / "states")
        assert f"{real}, above DIR, is writable by all users" in str(e.value)
        assert f"chmod o-w {real}" in str(e.value) and f"chmod +t {real}" in str(e.value)
        return
    engine(model_dir, parent / "states")
    err = capsys.readouterr().err
    assert (f"{real}, above DIR, is writable by its group" in err) == (what == "warned")
    assert (f"chmod g-w {real}" in err) == (what == "warned")


def test_dir_swapped_after_start_up_is_not_followed(model_dir, tmp_path):
    """Every file operation goes through the directories opened at start-up: DIR renamed away and another put in its
    place, the server keeps writing into its own (not the new one)."""
    root = tmp_path / "states"
    be = engine(model_dir, root)
    sig = be.state_cache.disk.root.name
    os.rename(root, tmp_path / "moved")
    for s in "0123456789abcdef":
        (root / sig / s).mkdir(parents=True)
    check(be, requests(random.Random(19), states(random.Random(19))[0], 1))
    be.state_cache.disk.flush()
    assert len(list((tmp_path / "moved" / sig).glob("*/*.state"))) == 1
    assert not list((root / sig).glob("*/*.state"))


def test_a_second_server_on_dir_runs_without_the_tier_until_the_first_stops(model_dir, tmp_path, capsys):
    """One server per DIR and signature (a lock): a second waits LOCK_WAIT for it, then serves without the disk tier
    and prints one line. Once the first stops, the second takes the tier (a rolling update on a shared volume: the old
    server stops only after the new one is up, so the new one ran without the tier until its next restart, which lost
    the same way), and writes its next states there; after it stops, a new one gets the tier."""
    import time
    root = tmp_path / "states"
    first = engine(model_dir, root)
    check(first, requests(random.Random(20), states(random.Random(20))[0], 1))
    first.state_cache.disk.flush()
    second = Stub(tiny())
    second._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    assert second.state_cache is not None and second.state_cache.disk is None
    assert capsys.readouterr().err.count("is in use by another server") == 1
    check(second, requests(random.Random(21), states(random.Random(21))[0], 1))  # (served from memory)
    first.state_cache.close()
    OPEN.pop(str(root), None)
    for _ in range(100):
        if second.state_cache.disk is not None:
            break
        time.sleep(0.1)
    disk = second.state_cache.disk
    assert disk is not None and "is free now" in capsys.readouterr().err
    assert disk.stats()["disk_entries"] == 1  # (the first server's state, read back)
    check(second, requests(random.Random(22), states(random.Random(22))[1], 1))
    disk.flush()
    assert disk.stats()["disk_writes"] == 1
    second.state_cache.close()
    third = Stub(tiny())
    third._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    assert third.state_cache.disk is not None and third.state_cache.disk.stats()["disk_entries"] == 2
    third.state_cache.close()


def test_a_server_stopped_while_it_waits_for_dir_never_takes_it(model_dir, tmp_path):
    """A server stopped while another holds its DIR leaves the tier alone once that one stops: a new server gets it."""
    import time
    root = tmp_path / "states"
    first = engine(model_dir, root)
    second = Stub(tiny())
    second._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    second.state_cache.close()
    first.state_cache.close()
    OPEN.pop(str(root), None)
    time.sleep(1.0)  # (past the waiter's attempt in progress, 0.3 s here: it may take DIR, then lets it go at once)
    assert second.state_cache.disk is None or second.state_cache.disk.closed
    third = Stub(tiny())
    third._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    assert third.state_cache.disk is not None
    third.state_cache.close()


def open_fds():
    return len(os.listdir("/dev/fd"))


def test_a_failed_start_closes_every_descriptor_and_releases_the_lock(model_dir, tmp_path, monkeypatch):
    """A start-up failing after the lock (a subdirectory that cannot be made, here) leaves no descriptor open and the
    lock free: a retry in the same process starts. A subdirectory refusal names its full path."""
    root = tmp_path / "states"
    real = state_disk.private_dir

    def fail_7(name, dir_fd=None, label=None):
        if name == "7":
            raise ValueError(f"--state-cache-dir: {label}: refused for the test")
        return real(name, dir_fd, label)
    before = open_fds()
    monkeypatch.setattr(state_disk, "private_dir", fail_7)
    with pytest.raises(SystemExit) as e:
        Stub(tiny())._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    assert str(root) in str(e.value) and str(e.value).split(":")[1].strip().endswith("/7")
    assert open_fds() == before
    monkeypatch.setattr(state_disk, "private_dir", real)
    be = Stub(tiny())
    be._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
    assert be.state_cache.disk is not None
    be.state_cache.close()
    assert open_fds() == before


def stored(model_dir, tmp_path):
    """A disk tier with one state written -> (engine, its file, the request group)."""
    root = tmp_path / "states"
    be = engine(model_dir, root)
    g = requests(random.Random(7), states(random.Random(7))[1], 1)
    check(be, g)
    be.state_cache.disk.flush()
    (f,) = be.state_cache.disk.root.glob("*/*.state")
    return be, f, g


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


def misses_on_restart(model_dir, tmp_path, g):
    """A new server over the same directory answers g: -> its stats (a refused file: computed, not loaded)."""
    be = engine(model_dir, tmp_path / "states")
    check(be, g)
    return be.state_cache.stats()


@pytest.mark.parametrize("change", ["tokens", "signature", "mode", "symlink", "shape", "dtype", "truncated", "data",
                                    "token-float", "token-huge", "nested"])
def test_tampered_foreign_or_damaged_files_are_not_used(model_dir, tmp_path, change):
    """A file whose token ids do not hash to its key, are not integers or do not parse, of another signature, open to
    other users, a symlink, with another tensor shape or dtype, truncated, or whose data does not match its digest:
    not used (counted as an error, the state computed instead, with the answers of a computed state)."""
    be, f, g = stored(model_dir, tmp_path)
    plain = Stub(tiny())
    plain.state_cache = StateCache(1e9)
    want = check(plain, g)
    header, data = header_of(f)
    md = header["__metadata__"]
    if change == "tokens":
        md["tokens"] = json.dumps(json.loads(md["tokens"])[:-1] + [3])
        rewrite(f, header, data)
    elif change == "signature":
        md["signature"] = md["signature"].replace('"float32"', '"bfloat16"')
        rewrite(f, header, data)
    elif change == "mode":
        os.chmod(f, 0o644)
    elif change == "symlink":
        real = f.with_name("elsewhere")
        os.rename(f, real)
        f.symlink_to(real)
    elif change == "shape":
        h = header["k.0"]
        h["shape"] = [h["shape"][0] * 2, h["shape"][1], h["shape"][2] // 2]  # (the same bytes, other heads)
        rewrite(f, header, data)
    elif change == "dtype":
        header["k.0"]["dtype"] = "F16"
        h = header["k.0"]
        h["shape"][-1] *= 2
        rewrite(f, header, data)
    elif change == "truncated":
        rewrite(f, header, data[: len(data) // 2])
    elif change == "data":  # (bit rot, a crash that kept the size): the digest
        d = bytearray(data)
        d[len(d) // 3] ^= 0x40
        rewrite(f, header, bytes(d))
    elif change in ("token-float", "token-huge"):
        md["tokens"] = "[1e400]" if change == "token-float" else f"[{2 ** 64}]"
        rewrite(f, header, data)
    else:
        md["tokens"] = "[" * 100000 + "]" * 100000
        rewrite(f, header, data)
    be2 = engine(model_dir, tmp_path / "states")
    assert check(be2, g) == want
    st = be2.state_cache.stats()
    assert st["disk_loads"] == 0 and st["disk_errors"] >= 1 and st["misses"] == 1, st


def test_files_of_another_signature_are_not_read(model_dir, tmp_path):
    """Another model (the same file sizes, other bytes), adapter or option: another signature, so another directory,
    and none of the first server's states is found."""
    base = state_disk.state_signature(model_dir, {"dtype": "float32"})
    assert base == state_disk.state_signature(model_dir, {"dtype": "float32"})
    assert base != state_disk.state_signature(model_dir, {"dtype": "float32", "adapter": ["lora@1", 1.0]})
    assert base != state_disk.state_signature(model_dir, {"dtype": "bfloat16"})
    _, _, g = stored(model_dir, tmp_path)
    w = model_dir / "model.safetensors"
    data = bytearray(w.read_bytes())
    data[len(data) // 2] ^= 1  # retrained in place: the same size
    w.write_bytes(bytes(data))
    assert state_disk.state_signature(model_dir, {"dtype": "float32"}) != base
    old = {p.parent.parent for p in (tmp_path / "states").glob("*/*/*.state")}
    st = misses_on_restart(model_dir, tmp_path, g)
    assert st["disk_loads"] == 0 and st["misses"] == 1 and len(old) == 1
    assert len(list((tmp_path / "states").iterdir())) == 2  # (one directory per signature)


def test_the_disk_budget_keeps_the_most_recent_files(model_dir, tmp_path):
    be = engine(model_dir, tmp_path / "states")
    for s in states(random.Random(8)):
        check(be, requests(random.Random(9), s, 1))
    be.state_cache.disk.flush()
    sizes = sorted(e[0] for e in be.state_cache.disk.entries.values())
    small = engine(model_dir, tmp_path / "states", disk_gb=(sizes[-1] + sizes[-2]) / 2 ** 30)
    st = small.state_cache.stats()
    assert st["disk_entries"] <= 2 and st["disk_evictions"] >= 1
    assert len(list(small.state_cache.disk.root.glob("*/*.state"))) == st["disk_entries"]


def test_a_full_disk_never_fails_a_request(model_dir, tmp_path, monkeypatch, capsys):
    """A write that fails (no space left on the device) or a save that raises: the requests are answered as without
    the tier, the failures counted, and one line printed for the first failure of each kind."""
    import errno
    gs = [g for s in states(random.Random(10)) for g in requests(random.Random(11), s, 1)]
    plain = Stub(tiny())
    plain.state_cache = StateCache(1e9)
    want = plain.run_shared(gs)

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(state_disk.DiskTier, "_write", staticmethod(full))
    be = engine(model_dir, tmp_path / "states")
    assert be.run_shared(gs) == want
    be.state_cache.disk.flush()
    st = be.state_cache.stats()
    assert st["disk_errors"] == 3 and st["disk_writes"] == 0 and st["disk_entries"] == 0
    assert not list(be.state_cache.disk.root.glob("*/*"))  # (no temporary file left)
    err = capsys.readouterr().err
    assert err.count("a state was not written (OSError") == 1 and "No space left" in err
    be2 = engine(model_dir, tmp_path / "other")
    monkeypatch.setattr(be2.state_cache.disk, "save", lambda *a, **k: full())
    assert be2.run_shared(gs) == want and be2.state_cache.stats()["disk_errors"] == 3
    assert capsys.readouterr().err.count("not queued for writing") == 1


def test_a_closed_tier_drops_writes(model_dir, tmp_path):
    """save() never waits: after close (or with the queue full) a write is dropped and counted."""
    disk = engine(model_dir, tmp_path / "states").state_cache.disk
    disk.close()
    kv = [(torch.zeros(2, 3, 16), torch.zeros(2, 3, 16))]
    assert disk.save(b"k" * 16, kv, [1, 2, 3]) is False and disk.stats()["disk_write_drops"] == 1


def test_a_refused_dir_stops_basal_serve_before_the_model_loads(tmp_path):
    """basal-serve checks DIR with its other options, before it reads the model: a DIR open to others, a symlink, or
    under a directory all users can write refuses start-up in one line, and the check makes no directory (a missing
    DIR is made at start-up). These refusals came after the weights had loaded, with a traceback."""
    from basal.server import parser, serve_options

    def opts(d):
        return parser().parse_args(["--mode", "fast", "--state-cache-gb", "4", "--state-cache-dir", str(d)])
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o755)
    with pytest.raises(SystemExit, match="open to other users"):
        serve_options(opts(shared))
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(real)
    with pytest.raises(SystemExit, match="symlink"):
        serve_options(opts(tmp_path / "link"))
    everyone = tmp_path / "everyone"
    everyone.mkdir()
    os.chmod(everyone, 0o777)
    with pytest.raises(SystemExit, match="writable by all users"):
        serve_options(opts(everyone / "a" / "states"))
    assert not (everyone / "a").exists()
    serve_options(opts(real))
    serve_options(opts(tmp_path / "new" / "states"))
    assert not (tmp_path / "new").exists()


def test_a_state_stored_again_before_its_old_file_is_removed_keeps_its_new_file(tmp_path):
    """A state forgotten (its file on the writer's trash: replaced by a longer one already on disk) and stored again
    before the writer removed the old file keeps the file written for it; the writer used to remove that one too, so
    the index named a missing file (a lost disk hit, an error counted and printed)."""
    keyfn = StateCache(1 << 20).key
    d = state_disk.DiskTier(tmp_path / "states", 1 << 20, "sig", keyfn, lambda t: [], lambda n, kv: None)
    kv = [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))]
    k1, k2 = keyfn([1, 2, 3]), keyfn([1, 2, 3, 4])
    assert d.save(k1, kv, [1, 2, 3]) and d.save(k2, kv, [1, 2, 3, 4])
    d.flush()
    skip, empty, write_one = [True], d._empty_trash, d._write_one
    d._empty_trash = lambda: None if skip[0] else empty()  # (no idle tick removes k1's old file meanwhile)

    def written(*a):
        write_one(*a)
        skip[0] = False  # (the trash is emptied right after this write, as after any queued write)
    d._write_one = written
    assert d.save(k2, kv, [1, 2, 3, 4], replaces=k1)  # (k2 on disk already: k1's file goes on the trash)
    assert k1 not in d.entries and d.trash == [k1]
    assert d.save(k1, kv, [1, 2, 3])
    d.flush()
    assert k1 in d.entries and not d.trash
    assert d.load(k1) is not None and d.stats()["disk_errors"] == 0
    d.close()


def test_metrics_count_a_prefix_read_from_disk_once(model_dir, tmp_path, monkeypatch):
    """basal_state_cache_disk_loads_total counts the files read: a state read as the prefix of a longer one is one (it
    was counted as a load and again as a prefix load)."""
    import asyncio

    from starlette.testclient import TestClient

    from basal import server as S
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    rnd, root = random.Random(3), tmp_path / "states"
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    s2 = s1 + [rnd.randrange(3, 50) for _ in range(9)]
    first = engine(model_dir, root)
    first.run_shared(requests(random.Random(4), s1, 1))
    first.state_cache.disk.flush()
    again = engine(model_dir, root)
    again.run_shared(requests(random.Random(5), s2, 1))
    st = again.state_cache.stats()
    assert st["disk_loads"] == st["disk_prefix_loads"] == 1

    class Srv:
        name, layout, long_tokens, backend = "basal-test", "canonical", None, again

        def load(self):
            return {"running": 0, "queued": 0}

        async def worker(self):
            await asyncio.sleep(3600)
    with TestClient(S.http_app(Srv(), "fast")) as c:
        text = c.get("/metrics").text
    assert "basal_state_cache_disk_loads_total 1\n" in text
    again.state_cache.close()


def test_a_dir_the_engine_cannot_use_is_named():
    """--state-cache-dir where block FP8 serves without the state cache is named in one start-up warning instead of
    being dropped without a word; without prefix sharing basal-serve names it with --state-cache-gb, in one line
    (test_state_cache.py), so the engine adds none."""
    from basal.engine import state_disk_unused
    assert state_disk_unused(8, True) is None
    why = state_disk_unused(0, True)
    assert why.startswith("basal: warning: --state-cache-dir is not used") and "--mode fp8 (block scaling)" in why
    assert state_disk_unused(8, False) is None and state_disk_unused(0, False) is None


def test_disk_flags():
    from basal.server import Server, parser
    a = parser().parse_args(["--state-cache-dir", "/x"])
    assert a.state_cache_dir == "/x" and a.state_cache_disk_gb == 20.0
    with pytest.raises(SystemExit, match="--state-cache-dir needs --state-cache-gb"):
        Server(parser().parse_args(["--mode", "fast", "--state-cache-dir", "/x"]))
    with pytest.raises(SystemExit, match="--state-cache-dir needs --state-cache-gb"):
        Server(parser().parse_args(["--mode", "eager", "--state-cache-gb", "4", "--state-cache-dir", "/x"]))
    with pytest.raises(SystemExit, match="--state-cache-disk-gb must be more than 0"):
        Server(parser().parse_args(["--mode", "fast", "--state-cache-gb", "4", "--state-cache-dir", "/x",
                                    "--state-cache-disk-gb", "0"]))


def test_queued_writes_hold_host_copies_only(model_dir, tmp_path, monkeypatch):
    """The write queue holds copies of the states (pinned host memory on a GPU), never the cache's tensors: a state
    the memory cache evicts while its write waits is freed; beyond QUEUE_BYTES queued, a write is dropped and counted;
    once written, the writer keeps nothing."""
    import gc
    import threading
    import weakref
    hold, parked, write = threading.Event(), threading.Event(), state_disk.DiskTier._write

    def held(self, *a):  # the writer stops in _write, after it took the first state off the queue
        parked.set()
        return hold.wait() and write(self, *a)
    monkeypatch.setattr(state_disk.DiskTier, "_write", held)
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 2 * 2 * 4 * 64 * 16 * 4)  # an arena of two states
    cache = StateCache(2 * 4 * 64 * 16 * 4 * 1.5)  # room for one state
    cache.disk = state_disk.DiskTier(tmp_path / "s", 1 << 30, "sig", cache.key, cache._blocks, lambda n, kv: None)
    refs = []
    for i in range(4):
        kv = [(torch.randn(4, 64, 16), torch.randn(4, 64, 16))]
        refs.append(weakref.ref(kv[0][0]))
        cache.put(cache.key([i] * 64), kv, tokens=[i] * 64)
        del kv
    # (looked at once the writer is parked in _write, with the first state taken off the queue: on a loaded machine
    # its thread had not taken it yet when the queue was listed, two states queued instead of one)
    assert parked.wait(10)
    gc.collect()
    assert sum(r() is not None for r in refs) == 1  # (the one in memory; the queued writes hold copies)
    assert cache.stats()["disk_write_drops"] == 2 and len(cache.disk.regions) == 2  # (the arena holds two states)
    arena = cache.disk.arena
    lo, hi = arena.data_ptr(), arena.data_ptr() + arena.numel()
    queued = list(cache.disk.queue.queue)  # (one in the writer, waiting, one queued: both views of the arena)
    assert len(queued) == 1 and all(lo <= t.data_ptr() < hi for item in queued for k, v in item[1] for t in (k, v))
    hold.set()
    cache.disk.flush()
    assert cache.stats()["disk_writes"] == 2 and not cache.disk.regions
    cache.close()


def test_a_file_and_its_directory_are_synced(model_dir, tmp_path, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(state_disk.os, "fsync", lambda fd: synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
                        or real(fd))
    stored(model_dir, tmp_path)
    assert synced == [False, True]  # the file before it replaces its name, then its directory


def test_the_signature_follows_weights_rewritten_in_place(model_dir, tmp_path):
    """Bytes rewritten in place at the same size (the whole file is hashed): another signature. A snapshot's symlink to
    another blob (another content hash): another signature."""
    base = state_disk.state_signature(model_dir, {})
    w = model_dir / "model.safetensors"
    st = w.stat()
    with open(w, "r+b") as f:
        f.seek(st.st_size // 16 + (1 << 16) + 7)  # (where no sample of 16 slices of 64 KiB, as before 3.0, reads)
        f.write(b"\xff")
    os.utime(w, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    assert state_disk.state_signature(model_dir, {}) != base
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    for name in ("aaaa", "bbbb"):
        (blobs / name).write_bytes(w.read_bytes())
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    sigs = []
    for name in ("aaaa", "bbbb"):
        (snap / "model.safetensors").unlink(missing_ok=True)
        (snap / "model.safetensors").symlink_to(blobs / name)
        sigs.append(state_disk.state_signature(snap, {}))
    assert sigs[0] != sigs[1]


def test_the_index_lock_is_never_held_over_disk_io(model_dir, tmp_path, monkeypatch):
    """A slow unlink (a hung network mount, a failing disk) in the writer: has() (the event loop), stats(blocking=
    False) (/metrics) and put() (the engine) do not wait for it."""
    import threading
    import time
    cache = StateCache(1 << 30)
    per = 2 * 4 * 64 * 16 * 4
    cache.disk = state_disk.DiskTier(tmp_path / "s", per * 1.5, "sig", cache.key, cache._blocks, lambda n, kv: None)
    kv = lambda: [(torch.randn(4, 64, 16), torch.randn(4, 64, 16))]  # noqa: E731
    cache.put(cache.key([1] * 64), kv(), tokens=[1] * 64)
    cache.disk.flush()
    real = os.unlink
    entered, go_on = threading.Event(), threading.Event()

    def hung(path, *a, **k):  # (until the call is measured: one that waited for it would take the full 10 s)
        if str(path).endswith(".state") and threading.current_thread().name == "basal-state-cache-disk":
            entered.set()
            go_on.wait(10)
        return real(path, *a, **k)
    monkeypatch.setattr(state_disk.os, "unlink", hung)
    for i, fn in enumerate((lambda: cache.has(cache.key([9] * 64)), lambda: cache.stats(blocking=False),
                            lambda: cache.put(cache.key([3 + i] * 64), kv(), tokens=[3 + i] * 64))):
        cache.disk.flush()
        entered.clear()
        go_on.clear()
        cache.put(cache.key([10 + i] * 64), kv(), tokens=[10 + i] * 64)  # its write evicts the previous file
        assert entered.wait(10), i  # (the writer is in the hung unlink)
        t = time.perf_counter()
        fn()
        took = time.perf_counter() - t
        go_on.set()
        assert took < 5, (i, took)
    cache.close()


def test_a_fifo_or_an_unreadable_name_does_not_stop_start_up(model_dir, tmp_path):
    be, f, g = stored(model_dir, tmp_path)
    fifo = f.parent / ("f" * 32 + ".state")
    (f.parent.parent / "f").mkdir(exist_ok=True)
    os.mkfifo(f.parent.parent / "f" / fifo.name, 0o600)
    (f.parent / "not-hex.state").write_bytes(b"x")
    os.chmod(f.parent / "not-hex.state", 0o600)
    be2 = engine(model_dir, tmp_path / "states")  # (would block for ever opening the FIFO)
    st = be2.state_cache.stats()
    assert st["disk_entries"] == 1 and st["disk_errors"] == 2


def test_a_read_failing_for_another_reason_keeps_the_file(model_dir, tmp_path, monkeypatch):
    """An I/O error or out of memory while reading (EMFILE, ENOMEM, a CUDA OOM moving it): the state is computed, the
    error counted, the file kept; a later read uses it. Only a failed content check removes a file."""
    import errno
    be, f, g = stored(model_dir, tmp_path)
    real = state_disk.DiskTier._read

    def emfile(*a):
        raise OSError(errno.EMFILE, "Too many open files")
    monkeypatch.setattr(state_disk.DiskTier, "_read", emfile)
    be2 = engine(model_dir, tmp_path / "states")
    check(be2, g)
    be2.state_cache.disk.flush()
    st = be2.state_cache.stats()
    assert st["disk_errors"] == 1 and st["disk_loads"] == 0 and f.exists() and st["disk_entries"] == 1
    monkeypatch.setattr(state_disk.DiskTier, "_read", real)
    be3 = engine(model_dir, tmp_path / "states")
    check(be3, g)
    assert be3.state_cache.stats()["disk_loads"] == 1


def test_a_write_leaves_the_free_space_reserve(model_dir, tmp_path, monkeypatch, capsys):
    """A write that would leave less than RESERVE_BYTES free on DIR's filesystem is skipped (one line printed)."""
    real = os.fstatvfs

    class Full:
        def __init__(self, st):
            self.f_frsize, self.f_bavail = st.f_frsize, (state_disk.DiskTier.RESERVE_BYTES // st.f_frsize) // 2
    monkeypatch.setattr(state_disk.os, "fstatvfs", lambda fd: Full(real(fd)))
    be = engine(model_dir, tmp_path / "states")
    check(be, requests(random.Random(20), states(random.Random(20))[0], 1))
    be.state_cache.disk.flush()
    st = be.state_cache.stats()
    assert st["disk_writes"] == 0 and st["disk_errors"] == 1
    assert "would be left free" in capsys.readouterr().err


def other_signature(model_dir, root):
    """Three states under root by a server of this model, which then stops; the model's file touched (so the next
    server has another signature) -> (the old signature directory, its files' sizes, oldest first)."""
    old = engine(model_dir, root)
    for s in states(random.Random(22)):
        check(old, requests(random.Random(23), s, 1))
    old.state_cache.disk.flush()
    files = sorted(old.state_cache.disk.root.glob("*/*.state"), key=lambda f: f.stat().st_mtime)
    old.state_cache.close()
    OPEN.pop(str(root))
    w = model_dir / "model.safetensors"
    os.utime(w, ns=(w.stat().st_atime_ns, w.stat().st_mtime_ns + 10 ** 9))
    return old.state_cache.disk.root, files


def test_the_budget_covers_the_other_signature_directories(model_dir, tmp_path, capsys):
    """Directories of another signature that no server holds are counted at start-up, and while DIR is over the
    budget their files are removed, oldest first, however recent (an upgrade or another option set left them: this
    server never reads them); the directory and its lock file stay. One line totals them."""
    root = tmp_path / "states"
    old_dir, files = other_signature(model_dir, root)
    now = time.time()
    for i, f in enumerate(files):  # (distinct times, the oldest first; all recent)
        os.utime(f, (now - 100 + i, now - 100 + i))
    sizes = [f.stat().st_size for f in files]
    capsys.readouterr()
    engine(model_dir, root, disk_gb=(sum(sizes) - sizes[0] // 2) / 2 ** 30)  # (room for all but half the oldest)
    err = capsys.readouterr().err
    assert "1 other signature directory" in err and "counted in --state-cache-disk-gb" in err
    assert [f.exists() for f in files] == [False, True, True]
    assert old_dir.is_dir() and (old_dir / state_disk.LOCK).exists()


def _filled(root, signature, sizes, keyfn):
    """A tier of `signature` under root with one state per entry of sizes (tokens), each written in turn."""
    d = state_disk.DiskTier(root, 1 << 30, signature, keyfn, lambda t: [], lambda n, kv: None)
    for n in sizes:
        t = list(range(1, n + 1))
        assert d.save(keyfn(t), [(torch.ones(1, n, 4), torch.ones(1, n, 4))], t)
        d.flush()
    return d


def test_other_signatures_files_go_before_this_servers_own_and_dir_stays_within_the_budget(tmp_path, small_arena):
    """--state-cache-disk-gb bounds all of DIR. A stopped server's files of another signature counted at start-up
    (here recent ones) were never removed, so DIR stayed over the budget: they now go first, oldest first, whenever
    this server stores a state, and its own files stay while those last."""
    keyfn, root = StateCache(1 << 20).key, tmp_path / "states"
    a = _filled(root, "sig-a", (30, 31, 32), keyfn)
    one = a.used // 3
    old = sorted(a.root.glob("*/*" + state_disk.SUFFIX), key=lambda f: f.stat().st_mtime_ns)
    base_t = time.time() - 60
    for idx, f in enumerate(old):
        os.utime(f, (base_t + idx * 10, base_t + idx * 10))
    a.close()
    other = sum(f.stat().st_size for f in old)
    b = state_disk.DiskTier(root, other + int(1.5 * one), "sig-b", keyfn, lambda t: [], lambda n, kv: None)
    for n in (40, 41, 42):
        t = list(range(1, n + 1))
        assert b.save(keyfn(t), [(torch.ones(1, 30, 4), torch.ones(1, 30, 4))], t)
        b.flush()
    assert len(b.entries) == 3 and b.evictions == 0  # (its own states all kept)
    assert [f.exists() for f in old] == [False, False, True]  # (the other signature's two oldest went)
    b.close()
    total = sum(f.stat().st_size for f in root.glob("*/*/*" + state_disk.SUFFIX))
    assert total <= other + int(1.5 * one)


def test_a_directory_another_server_holds_is_counted_and_never_touched(tmp_path, small_arena):
    """Another server's directory (its lock held) counts in the budget as found at start-up and is never touched:
    this server's own least recently used files go instead."""
    keyfn, root = StateCache(1 << 20).key, tmp_path / "states"
    a = _filled(root, "sig-a", (30, 31), keyfn)
    one = a.used // 2
    held = sorted(a.root.glob("*/*" + state_disk.SUFFIX))
    b = state_disk.DiskTier(root, a.used + int(1.5 * one), "sig-b", keyfn, lambda t: [], lambda n, kv: None)
    for n in (40, 41, 42):
        t = list(range(1, n + 1))
        b.save(keyfn(t), [(torch.ones(1, 30, 4), torch.ones(1, 30, 4))], t)
        b.flush()
    assert all(f.exists() for f in held) and len(b.entries) == 1 and b.evictions == 2
    b.close()
    a.close()


def test_only_signature_directories_are_counted(model_dir, tmp_path):
    """On a DIR that is not dedicated to the tier, another program's directories (a 0700 one with a file named lock,
    an empty one named like a signature but with no lock file) are left exactly as they were."""
    root = tmp_path / "states"
    engine(model_dir, root)
    OPEN.pop(str(root)).state_cache.close()
    notes, empty = root / "notes", root / "0123456789abcdef"
    for d in (notes, empty):
        d.mkdir(mode=0o700)
    (notes / "lock").write_text("another program's")
    engine(model_dir, root)
    assert (notes / "lock").read_text() == "another program's" and empty.is_dir() and not list(empty.iterdir())
    assert not (notes / state_disk.LOCK).exists()


def test_counting_the_other_directories_never_fails_start_up(model_dir, tmp_path, monkeypatch, capsys):
    """A file of another signature removed between its listing and its stat (a live neighbour evicting), or any
    failure counting them: start-up goes on (one line), the tier works."""
    root = tmp_path / "states"
    old_dir, files = other_signature(model_dir, root)
    real = os.scandir

    class Listed(list):  # (os.scandir's result: iterable and a context manager)
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def racing(fd):
        entries = Listed(real(fd))
        for e in entries:
            if e.name.endswith(".state") and any(f.name == e.name for f in files):
                os.unlink(next(f for f in files if f.name == e.name))  # (gone before its stat)
        return entries
    monkeypatch.setattr(state_disk.os, "scandir", racing)
    be = engine(model_dir, root)
    monkeypatch.setattr(state_disk.os, "scandir", real)
    assert be.state_cache.disk is not None
    OPEN.pop(str(root)).state_cache.close()

    def broken(self):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(state_disk.DiskTier, "_scan_others", broken)
    capsys.readouterr()
    be = engine(model_dir, root)
    assert be.state_cache.disk is not None and "were not counted (OSError" in capsys.readouterr().err
    check(be, requests(random.Random(27), states(random.Random(27))[0], 1))


def test_a_state_larger_than_the_arena_is_copied_outside_the_lock(tmp_path, monkeypatch):
    """The over-size path copies its state (pageable host memory) with the tier's lock free, so has() on the event
    loop never waits for it."""
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 40 << 10)
    cache = StateCache(1 << 30)
    cache.disk = state_disk.DiskTier(tmp_path / "s", 1 << 30, "sig", cache.key, cache._blocks, lambda n, kv: None)
    held = []

    class Watched:
        def __init__(self, t):
            self.t = t

        def numel(self):
            return self.t.numel()

        def element_size(self):
            return self.t.element_size()

        @property
        def is_cuda(self):
            return False

        def detach(self):
            return self

        def to(self, *a, **k):
            held.append(cache.disk.lock.locked())
            return self.t.to(*a, **k)
    big = [(Watched(torch.randn(4, 128, 16)), Watched(torch.randn(4, 128, 16)))]
    assert cache.disk.save(cache.key([5] * 128), big, [5] * 128)
    cache.disk.flush()
    assert held == [False, False] and cache.stats()["disk_writes"] == 1
    cache.close()


def test_reads_and_writes_digest_on_pools_of_their_own():
    assert state_disk._DIGESTS_READ is not state_disk._DIGESTS_WRITE


def test_a_held_signature_directory_is_never_touched(model_dir, tmp_path):
    """A signature directory another server holds (its lock) is counted, its files never removed."""
    root, w = tmp_path / "states", model_dir / "model.safetensors"
    held = engine(model_dir, root)
    check(held, requests(random.Random(26), states(random.Random(26))[0], 1))
    held.state_cache.disk.flush()
    os.utime(w, ns=(w.stat().st_atime_ns, w.stat().st_mtime_ns + 10 ** 9))
    other = Stub(tiny())
    other._state_disk(model_dir, root, 1e-9, {"dtype": "float32"}, 1, 16)  # (another signature, no budget at all)
    assert other.state_cache.disk.root != held.state_cache.disk.root
    assert len(list(held.state_cache.disk.root.glob("*/*.state"))) == 1
    other.state_cache.close()


def test_a_snapshot_copied_again_keeps_its_signature(tmp_path):
    """Weights linked from a Hugging Face snapshot are known by their blob (content hash): a model copied again (other
    inodes, modification times) keeps its signature, so its states."""
    sigs = []
    for i in range(2):
        snap, blobs = tmp_path / f"snap{i}", tmp_path / f"blobs{i}"
        snap.mkdir()
        blobs.mkdir()
        (snap / "config.json").write_text("{}")
        (blobs / "abcd1234").write_bytes(bytes(range(256)) * 64)
        (snap / "model.safetensors").symlink_to(blobs / "abcd1234")
        sigs.append(state_disk.state_signature(snap, {}))
    assert sigs[0] == sigs[1]


def test_a_file_removed_behind_the_servers_back_is_written_again(model_dir, tmp_path):
    """An indexed file removed by someone else (an operator, a tmp cleaner): its read fails once, the entry is
    forgotten, and the state's next store writes it again."""
    be, f, g = stored(model_dir, tmp_path)
    be.state_cache.entries.clear()
    be.state_cache.index.clear()
    be.state_cache.used = 0  # (the state out of memory, as after an eviction)
    f.unlink()
    be.run_shared(g)
    be.state_cache.disk.flush()
    st = be.state_cache.stats()
    assert st["disk_errors"] == 1 and st["disk_writes"] == 2 and f.exists() and st["disk_entries"] == 1


def test_a_directory_that_cannot_be_synced_keeps_its_files_indexed(model_dir, tmp_path, monkeypatch, capsys):
    """A filesystem without directory fsync (EINVAL on some FUSE, SMB or 9p mounts): the file is in place, so it is
    indexed (inside the budget) and counted, with one line."""
    import errno
    real = os.fsync

    def no_dir_fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "Invalid argument")
        return real(fd)
    monkeypatch.setattr(state_disk.os, "fsync", no_dir_fsync)
    be = engine(model_dir, tmp_path / "states")
    for s in states(random.Random(24)):
        check(be, requests(random.Random(25), s, 1))
    be.state_cache.disk.flush()
    st = be.state_cache.stats()
    assert st["disk_writes"] == 3 and st["disk_entries"] == 3 and st["disk_errors"] == 3
    assert capsys.readouterr().err.count("synced to disk with its directory") == 1


def test_a_state_larger_than_the_arena_is_written_when_nothing_is_queued(tmp_path, monkeypatch):
    """A state larger than the arena goes through when nothing else is queued (from a buffer of its own); queued
    behind another, it is dropped, and the file it would replace is kept."""
    import threading
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 40 << 10)  # (a 32 KiB state fits, a 64 KiB one not)
    cache = StateCache(1 << 30)
    cache.disk = state_disk.DiskTier(tmp_path / "s", 1 << 30, "sig", cache.key, cache._blocks, lambda n, kv: None)
    kv = lambda n: [(torch.randn(4, n, 16), torch.randn(4, n, 16))]  # noqa: E731
    cache.put(cache.key([1] * 64), kv(64), tokens=[1] * 64)
    cache.disk.flush()
    cache.put(cache.key([1] * 128), kv(128), tokens=[1] * 128, replaces=cache.key([1] * 64))
    cache.disk.flush()
    st = cache.stats()
    assert st["disk_writes"] == 2 and st["disk_entries"] == 1  # (the big one replaced the small one)
    hold, write = threading.Event(), state_disk.DiskTier._write
    monkeypatch.setattr(state_disk.DiskTier, "_write", lambda self, *a: hold.wait() and write(self, *a))
    cache.put(cache.key([2] * 64), kv(64), tokens=[2] * 64)  # (queued: the writer waits)
    cache.put(cache.key([1] * 192), kv(192), tokens=[1] * 192, replaces=cache.key([1] * 128))
    assert cache.stats()["disk_write_drops"] == 1 and cache.disk.has(cache.key([1] * 128))  # (the old file kept)
    hold.set()
    cache.close()


def test_the_arena_is_a_ring(tmp_path, monkeypatch):
    """Spans are carved after the queued ones and freed in queue order: the arena wraps around to its start once the
    oldest span is written, and refuses a span that would overlap one still queued."""
    monkeypatch.setattr(state_disk.DiskTier, "QUEUE_BYTES", 1000)
    cache = StateCache(1 << 30)
    disk = state_disk.DiskTier(tmp_path / "s", 1 << 30, "sig", cache.key, cache._blocks, lambda n, kv: None)
    with disk.lock:
        assert [disk._carve(n) for n in (400, 400, 300)] == [0, 400, None]
        disk.regions.popleft()  # (the first one written)
        assert disk._carve(300) == 0 and disk._carve(200) is None and disk._carve(100) == 300
        disk.regions.clear()
    disk.close()


def test_only_the_writer_removes_files(model_dir, tmp_path, monkeypatch):
    """A file removed after start-up (a failed content check on read, an eviction, a replaced state) is removed by the
    writer thread, never by the thread that asked (the engine)."""
    import threading
    be, f, g = stored(model_dir, tmp_path)
    be.state_cache.close()
    OPEN.pop(str(tmp_path / "states"))
    header, data = header_of(f)
    d = bytearray(data)
    d[0] ^= 1
    rewrite(f, header, bytes(d))  # (its read fails the digest check)
    be2 = engine(model_dir, tmp_path / "states")
    who, real = [], os.unlink
    monkeypatch.setattr(state_disk.os, "unlink", lambda p, *a, **k: who.append(threading.current_thread().name)
                        or real(p, *a, **k))
    monkeypatch.setattr(be2.state_cache.disk, "save", lambda *a, **k: False)  # (the refused file is removed, not
    check(be2, g)  # replaced by the state computed again)
    be2.state_cache.disk.flush()
    assert who and set(who) == {"basal-state-cache-disk"}


def test_a_file_read_is_touched(model_dir, tmp_path):
    """A file read gets a new modification time (by the writer), so a restart's LRU order follows use, not writes."""
    be, f, g = stored(model_dir, tmp_path)
    os.utime(f, (1, 1))
    be2 = engine(model_dir, tmp_path / "states")
    check(be2, g)
    be2.state_cache.disk.flush()
    assert be2.state_cache.stats()["disk_loads"] == 1 and f.stat().st_mtime > 10


def test_a_gemma_state_continued_from_a_prefix_is_read_back(model_dir, tmp_path, monkeypatch):
    """Gemma 4: a state continued from a cached prefix keeps in its sliding layers the tokens of the prefix it read
    and its own, which can be fewer than a computed state's window + MARGIN (still a window back, as _usable asks).
    After a restart its file is read back and answers as the state did in memory; it was refused as of a wrong shape
    (counted in basal_state_cache_disk_errors_total and removed), so every state on Gemma that continued another one
    (a growing trace, navigate's listings with candidates_first) was computed again."""
    from basal.gemma4_graph import Gemma4Graph
    from tests.test_gemma4_graph import Stub as GemmaStub
    from tests.test_gemma4_graph import tiny as gemma_tiny
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    monkeypatch.setattr(Gemma4Graph, "MARGIN", 3)  # sliding layers keep window 5 + 3 tokens of a longer state
    rnd, root = random.Random(21), tmp_path / "states"
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(19)]  # 20 tokens: sliding layers keep its last 8
    s2 = s1[:18] + [50]  # continues s1's first 18: 6 of them in its sliding layers, + 1 of its own = 7 (< 8)
    g1, g2 = [([s1 + [10, 11]], [[7, 8]], len(s1))], [([s2 + [10, 11]], [[7, 8]], len(s2))]

    def gemma():
        be = GemmaStub(gemma_tiny("e4b", torch.float32))
        be._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
        return be

    first = gemma()
    first.run_shared(g1)
    first.run_shared(g2)
    assert first.state_cache.stats()["prefix_hits"] == 1
    kv = first.state_cache.get(first.state_cache.key(s2))
    assert min(k.shape[1] for k, _ in kv) == 7 < min(first.gemma.kv_lens(len(s2)))
    hit = first.run_shared(g2)
    first.state_cache.close()
    again = gemma()
    assert again.run_shared(g2) == hit
    st = again.state_cache.stats()
    assert st["disk_loads"] == 1 and st["disk_errors"] == 0 and st["misses"] == 0
    with pytest.raises(ValueError, match=r"not \[2, 19 or 5\.\.8, 8\]"):  # less than a window back: not this engine's
        again._state_check(len(s2), [(k[:, -4:], v[:, -4:]) if k.shape[1] < len(s2) else (k, v) for k, v in kv])
    again.state_cache.close()


def test_a_short_gemma_state_continued_from_a_prefix_is_read_back(model_dir, tmp_path, monkeypatch):
    """Gemma 4: a state no longer than window + MARGIN, continued from a cached state whose sliding layers keep its
    last tokens only, holds fewer tokens in those layers than its length (the prefix it read and its own). On a
    restart its file was refused as of a wrong shape (_state_check asked every token of a state that short) and
    deleted, so it was computed again. It is read back now, answers as a state computed from scratch, and its sliding
    layers are copies of their own size (they were views of a buffer of the whole length, which the cache did not
    count)."""
    from basal.gemma4_graph import Gemma4Graph
    from tests.test_gemma4_graph import Stub as GemmaStub
    from tests.test_gemma4_graph import tiny as gemma_tiny
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    monkeypatch.setattr(Gemma4Graph, "MARGIN", 3)  # sliding layers keep window 5 + 3 = 8 tokens of a longer state
    rnd, root = random.Random(22), tmp_path / "states"
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(9)]  # 10 tokens: its sliding layers keep positions 2..9
    s2 = s1[:7] + [50]  # 8 tokens (= window + MARGIN): continues s1's first 7, of which its sliding layers hold 5
    g1, g2 = [([s1 + [10, 11]], [[7, 8]], len(s1))], [([s2 + [10, 11]], [[7, 8]], len(s2))]

    def gemma(cache=True):
        be = GemmaStub(gemma_tiny("e4b", torch.float32))
        if cache:
            be._state_disk(model_dir, root, 1.0, {"dtype": "float32"}, 1, 16)
        return be

    first = gemma()
    first.run_shared(g1)
    first.run_shared(g2)
    assert first.state_cache.stats()["prefix_hits"] == 1
    kv = first.state_cache.get(first.state_cache.key(s2))
    short = [k for k, _ in kv if k.shape[1] < len(s2)]
    assert short and all(k.shape[1] == 6 for k in short)
    assert all(k.untyped_storage().nbytes() == k.numel() * k.element_size() for k in short)
    hit = first.run_shared(g2)
    first.state_cache.close()
    again = gemma()
    assert again.run_shared(g2) == hit
    st = again.state_cache.stats()
    assert st["disk_loads"] == 1 and st["disk_errors"] == 0 and st["misses"] == 0
    assert torch.allclose(torch.tensor(hit[0]), torch.tensor(gemma(cache=False).run_shared(g2)[0]), atol=1e-5)
    with pytest.raises(ValueError, match=r"not \[2, 8 or 5\.\.8, 8\]"):  # less than a window: not this engine's
        again._state_check(len(s2), [(k[:, -4:], v[:, -4:]) if k.shape[1] < len(s2) else (k, v) for k, v in kv])
    with pytest.raises(ValueError, match=r"layer \d+: \(2, 6, 16\).*not \[2, 8, 16\]"):  # a global layer: every token
        again._state_check(len(s2), [(k[:, -6:], v[:, -6:]) for k, v in kv])
    again.state_cache.close()


def test_states_of_another_cache_bit_depth_are_not_read(model_dir, tmp_path, monkeypatch):
    """A state continued from a cached prefix at --state-cache-bits 8 holds that prefix's quantisation, though its file
    keeps full tensors: a server at 16 bits over the same DIR has another signature, reads none of those files and
    answers as a clean 16-bit server. It used to read them as its own (the continuation's answer off in the fifth
    digit)."""
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    rnd = random.Random(12)
    s1 = [1] + [rnd.randrange(3, 50) for _ in range(20)]
    s2 = s1 + [rnd.randrange(3, 50) for _ in range(9)]
    g1, g2 = requests(random.Random(13), s1, 1), requests(random.Random(14), s2, 1)
    clean = Stub(tiny())
    clean.state_cache = StateCache(1e9, bits=16)
    want = clean.run_shared(g2)
    first = engine(model_dir, tmp_path / "states", bits=8)
    first.run_shared(g1)
    first.run_shared(g2)  # (continues the 8-bit entry of s1; its file holds the result)
    first.state_cache.disk.flush()
    assert first.state_cache.stats()["disk_writes"] == 2
    again = engine(model_dir, tmp_path / "states", bits=16)
    assert again.state_cache.disk.signature != first.state_cache.disk.signature
    assert again.state_cache.stats()["disk_entries"] == 0
    assert again.run_shared(g2) == want
    st = again.state_cache.stats()
    assert st["disk_loads"] == st["disk_prefix_loads"] == 0


EXIT_CHILD = """import random, sys, time
from basal import state_disk
from tests.test_engine import tiny
from tests.test_engine16 import Stub
from tests.test_state_cache import requests
state_disk.DiskTier.QUEUE_BYTES = 64 << 20
write = state_disk.DiskTier._write
def slow(self, *a):
    time.sleep(0.3)  # (the process exits while the state waits for the writer)
    return write(self, *a)
state_disk.DiskTier._write = slow
be = Stub(tiny())
be._state_disk(sys.argv[1], sys.argv[2], 1.0, {"dtype": "float32"}, 1, 16)
rnd = random.Random(15)
be.run_shared(requests(random.Random(16), [1] + [rnd.randrange(3, 50) for _ in range(20)], 1))
print("queued", len(be.state_cache.disk.pending))
"""


def test_a_clean_exit_writes_the_queued_states(model_dir, tmp_path):
    """A server exiting cleanly (a rolling restart, SIGTERM) writes the states still queued: the engine's atexit
    callback closes the tier after Python has shut its thread pools down, so the writer then computes a file's digests
    itself. The state was lost before ("cannot schedule new futures after interpreter shutdown")."""
    import subprocess
    import sys
    from pathlib import Path
    repo = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in (repo, os.environ.get("PYTHONPATH")) if x))
    root = tmp_path / "states"
    r = subprocess.run([sys.executable, "-c", EXIT_CHILD, str(model_dir), str(root)], capture_output=True, text=True,
                       env=env, cwd=repo, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["queued", "1"]
    assert "not written" not in r.stderr, r.stderr
    assert len(list(root.glob("*/*/*.state"))) == 1
    rnd = random.Random(15)
    g = requests(random.Random(16), [1] + [rnd.randrange(3, 50) for _ in range(20)], 1)
    again = engine(model_dir, root)
    assert again.state_cache.stats()["disk_entries"] == 1
    assert again.run_shared(g) == Stub(tiny()).run_shared(g)
    assert again.state_cache.stats()["disk_loads"] == 1
    again.state_cache.close()


@pytest.mark.parametrize("bits,atol", [(16, 1e-6), (8, 1e-2), (4, 5e-2)])
def test_gemma_edited_disk_state_across_sliding_grids(tmp_path, model_dir, monkeypatch, bits, atol):
    from tests.test_gemma4_graph import Stub as GemmaStub, tiny as gemma_tiny, separate
    from basal.gemma4_graph import Gemma4Graph
    import torch
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    rnd = random.Random(21)
    initial = [1] + [rnd.randrange(3, 50) for _ in range(43)]
    grown = initial + [rnd.randrange(3, 50) for _ in range(15)]
    edited = grown[:28] + [62, 60, 61]
    model = gemma_tiny("e4b", torch.float32)
    def boot(margin):
        monkeypatch.setattr(Gemma4Graph, "MARGIN", margin)
        be = GemmaStub(model)
        be._state_disk(model_dir, tmp_path / "kv", .01, {"dtype": "float32"}, .01, bits)
        return be
    def read(be, state):
        rows = [state + [48, 47, 46], state + [58, 57, 56]]
        codes = [[7, 8], [7, 8]]
        got = torch.tensor(be.run_shared([(rows, codes, len(state))])[0])
        expected = torch.stack(separate(model, rows, codes))
        assert torch.allclose(got, expected, atol=atol, rtol=0)
        assert got.argmax(1).tolist() == expected.argmax(1).tolist()
    be = boot(100)
    try:
        read(be, initial)
        read(be, grown)
    finally:
        be.state_cache.close()
    be = boot(8)
    try:
        read(be, grown)
        assert be.state_cache.stats()["disk_loads"] >= 1
        read(be, edited)
        read(be, edited + [51, 52, 53])
    finally:
        be.state_cache.close()


def test_unbound_local_weights_cannot_certify_by_folder_name(tmp_path):
    from basal.server import calibration_mismatch, model_content_id
    (tmp_path / "weights.safetensors").write_bytes(b"fixture model")
    cal = {"thresholds": {"choice": .95}, "fitted_on": {"model": tmp_path.name}}
    assert calibration_mismatch(cal, tmp_path.name, tmp_path) is not None
    assert calibration_mismatch({"thresholds": cal["thresholds"]}, tmp_path.name, tmp_path) is not None
    cal["fitted_on"]["model_content"] = model_content_id(tmp_path)
    assert calibration_mismatch(cal, tmp_path.name, tmp_path) is None


def tier(tmp_path, budget=1 << 20):
    keyfn = StateCache(1 << 20).key
    return state_disk.DiskTier(tmp_path / "states", budget, "sig", keyfn, lambda t: [], lambda n, kv: None), keyfn


def test_a_state_saved_again_while_queued_keeps_the_file_it_replaces_until_it_is_written(tmp_path):
    """save(k, replaces=r) for a state k still queued removed r's file at once: if k's write then failed, neither file
    was on disk. r goes once k is written, and stays when k's write fails."""
    d, keyfn = tier(tmp_path)
    kv = [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))]
    r, k = keyfn([1, 2]), keyfn([1, 2, 3])
    assert d.save(r, [(torch.ones(1, 2, 2), torch.ones(1, 2, 2))], [1, 2])
    d.flush()
    for fails in (True, False):
        gate, write = __import__("threading").Event(), d._write
        d._write = lambda *a: (gate.wait(5), (_ for _ in ()).throw(OSError(5, "I/O error")) if fails else write(*a))[1]
        assert d.save(k, kv, [1, 2, 3])                 # queued (its write waits for the gate)
        assert d.save(k, kv, [1, 2, 3], replaces=r)     # again, while queued, now replacing r
        assert d.has(r)                                 # (not before k is on disk)
        gate.set()
        d.flush()
        d._write = write
        assert d.has(r) is fails and d.has(k) is not fails
        assert (d.load(r) is not None) is fails
    d.close()


def test_a_state_larger_than_the_budget_is_not_written(tmp_path):
    """A state larger than --state-cache-disk-gb was written, then evicted at once, every time it was computed again;
    it is dropped before the write (counted), and the file it would replace is kept."""
    d, keyfn = tier(tmp_path, budget=4096)
    small = [(torch.ones(1, 2, 2), torch.ones(1, 2, 2))]
    big = [(torch.ones(1, 512, 2), torch.ones(1, 512, 2))]  # (8 KiB)
    r, k = keyfn([1, 2]), keyfn([1, 2] + [3] * 510)
    assert d.save(r, small, [1, 2])
    d.flush()
    written = []
    write = d._write
    d._write = lambda *a: written.append(a[1]) or write(*a)
    assert d.save(k, big, [1, 2] + [3] * 510, replaces=r) is False
    d.flush()
    assert written == [] and d.has(r) and not d.has(k) and d.stats()["disk_write_drops"] == 1
    d.close()


def test_a_huge_shape_in_a_header_is_a_damaged_file(tmp_path):
    """A header whose shape's product overflows 64 bits (2**32 * 2**32: 0 in numpy) passed the size check for no data,
    then failed with another error, so the damaged file was kept; it is a content check, and the file goes."""
    d, keyfn = tier(tmp_path)
    k = keyfn([1, 2, 3])
    assert d.save(k, [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))], [1, 2, 3])
    d.flush()
    (f,) = d.root.glob("*/*.state")
    header, data = header_of(f)
    header["k.0"].update(shape=[2 ** 32, 2 ** 32], data_offsets=[0, 0])
    header["v.0"]["data_offsets"] = [0, header["v.0"]["data_offsets"][1] - header["v.0"]["data_offsets"][0]]
    md = header["__metadata__"]
    md["digests"] = json.dumps([state_disk._digest(memoryview(b"")), json.loads(md["digests"])[1]])
    rewrite(f, header, data[len(data) // 2:])
    assert d.load(k) is None and not d.has(k)  # (forgotten: the writer removes it)
    d.flush()
    assert not f.exists()
    d.close()


def test_flush_after_close_returns(tmp_path):
    """flush() on a closed tier waited for ever (its writer gone, nobody took the marker)."""
    import threading
    d, _ = tier(tmp_path)
    d.close()
    t = threading.Thread(target=d.flush, daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()


def test_the_writer_goes_on_after_a_failure_past_a_writes_own_handling(model_dir, tmp_path, monkeypatch):
    """A failure in the writer thread outside _write_one's own handling (here in indexing a written file) ended the
    thread: the next states were queued and never written, and with the queue full, close() at exit waited forever
    to queue its end marker. The failure is counted now and the writer goes on."""
    import threading
    root = tmp_path / "states"
    be = engine(model_dir, root)
    disk, real = be.state_cache.disk, be.state_cache.disk._add
    fails = [1]

    def add(*a, **k):
        if fails:
            fails.pop()
            raise RuntimeError("an index that failed")
        return real(*a, **k)
    monkeypatch.setattr(disk, "_add", add)
    rnd = random.Random(31)
    for s in states(rnd)[:2]:
        check(be, requests(rnd, s, 1))
        disk.flush()
    assert disk.thread.is_alive() and disk.stats()["disk_errors"] == 1 and disk.stats()["disk_writes"] == 1
    for _ in range(disk.QUEUE + 2):  # (more than the queue holds; the tier drops what does not fit)
        check(be, requests(rnd, [1] + [rnd.randrange(3, 50) for _ in range(20)], 1))
    done = threading.Thread(target=disk.close, daemon=True)
    done.start()
    done.join(30)
    assert not done.is_alive()
    OPEN.pop(str(root), None)


@pytest.mark.parametrize("offsets", ["unaligned", "overlapping"])
def test_tensor_data_off_its_place_is_a_damaged_file(tmp_path, offsets):
    """Each tensor's data starts where the one before ends, as the writer puts it. A header whose offsets start a
    float32 tensor one byte in passed the checks, then failed as a tensor view (RuntimeError), so the damaged file was
    kept and read again on every miss; spans that overlap were read as they were. Both are content checks now: the
    file goes."""
    d, keyfn = tier(tmp_path)
    k = keyfn([1, 2, 3])
    assert d.save(k, [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))], [1, 2, 3])
    d.flush()
    (f,) = d.root.glob("*/*.state")
    header, data = header_of(f)
    n = header["k.0"]["data_offsets"][1]
    if offsets == "unaligned":  # (the reader reads the data in order into each span: digests of what lands there)
        header["k.0"]["data_offsets"], header["v.0"]["data_offsets"] = [1, 1 + n], [1 + n, 1 + 2 * n]
        data = b"\0" + data
        header["__metadata__"]["digests"] = json.dumps([state_disk._digest(memoryview(data[i * n: (i + 1) * n]))
                                                        for i in range(2)])
    else:  # (the keys' bytes read for the values too: both are ones, so the digests hold)
        header["v.0"]["data_offsets"] = [0, n]
    rewrite(f, header, data)
    assert d.load(k) is None and not d.has(k)
    d.flush()
    assert not f.exists()
    d.close()


def test_a_state_file_is_read_with_blocking_reads(tmp_path):
    """A state file was opened O_NONBLOCK (so that opening a FIFO in its place does not block) and read so: a read
    returning nothing (EAGAIN, where a filesystem honours the flag on a regular file) counted as truncated data, and
    the valid file was removed. The descriptor is blocking once it is known to be a regular file."""
    d, keyfn = tier(tmp_path)
    k = keyfn([1, 2, 3])
    assert d.save(k, [(torch.ones(1, 3, 2), torch.ones(1, 3, 2))], [1, 2, 3])
    d.flush()
    fd, _ = d._open(d._dir(k), d._name(k))
    try:
        assert os.get_blocking(fd)
    finally:
        os.close(fd)
    d.close()


def test_a_state_larger_than_the_arena_is_dropped_when_the_tier_closes_during_its_copy(tmp_path):
    """A state larger than the arena is copied to host memory outside the lock. A close() meanwhile stopped the writer,
    and the copy was queued after its end marker, where it stayed (several GB on a real model). It is dropped now."""
    d, keyfn = tier(tmp_path, budget=1 << 30)

    class Closing:  # a tensor whose copy closes the tier first
        def __init__(self, t):
            self.t = t

        def numel(self):
            return self.t.numel()

        def element_size(self):
            return self.t.element_size()

        def detach(self):
            d.close()
            return self.t
    big = torch.ones(1, d.arena.numel() // 4 // 2 + 1, 2)  # (keys + values: past the arena)
    k = keyfn([1, 2, 3])
    assert d.save(k, [(Closing(big), big)], [1, 2, 3]) is False
    assert d.queue.empty()  # (the writer took its end marker and stopped: nobody takes another item)
    assert not d.pending and not d.oversize and d.stats()["disk_write_drops"] == 1


def test_an_unusable_file_on_disk_leaves_the_next_shorter_one_to_try(tmp_path, monkeypatch):
    """The disk tier's best match for a prompt was read, and when the caller could not continue it (Gemma 4: a long
    state whose sliding layers hold too few of its last tokens for the match), no other file was tried, though a
    shorter state on disk could continue it. The next shorter file is tried now."""
    monkeypatch.setattr(StateCache, "BLOCK", 4)
    root = tmp_path / "states"

    def cache():
        c = StateCache(1 << 30)
        c.disk = state_disk.DiskTier(root, 1 << 30, "sig", c.key, c._blocks, lambda n, kv: None)
        return c
    first = cache()
    long, short = list(range(1, 17)), list(range(1, 9))
    for t in (long, short):
        first.put(first.key(t), [(torch.ones(1, len(t), 2), torch.ones(1, len(t), 2))], tokens=t)
    first.close()
    again = cache()  # (a restart: both states on disk only)
    found = again.longest(long[:12] + [99, 98], usable=lambda kv, m, n: m if n <= 8 else 0)
    assert found is not None and found[0] == again.key(short) and found[2:] == (8, 8)
    again.close()


def test_a_dir_ending_in_dotdot_is_the_directory_the_system_resolves(tmp_path):
    """--state-cache-dir LINK/.. with LINK a symlink: the tier uses the directory the operating system resolves for
    that path (the symlink's target's parent, as ls or cd -P do), not the lexical parent os.path.abspath would give."""
    real, other = tmp_path / "real", tmp_path / "other"
    (real / "sub").mkdir(parents=True)
    other.mkdir()
    os.chmod(real, 0o700)
    (other / "link").symlink_to(real / "sub")
    d = state_disk.DiskTier(other / "link" / "..", 1 << 20, "sig", StateCache(1 << 20).key, lambda t: [],
                            lambda n, kv: None)
    try:
        assert os.path.samestat(os.fstat(d.base_fd), os.stat(other / "link" / ".."))
        assert os.path.samestat(os.fstat(d.base_fd), os.stat(real))
    finally:
        d.close()


def test_a_dir_through_dotdot_is_the_one_the_kernel_resolves_and_makes_no_stray_directory(tmp_path):
    """--state-cache-dir NEW/.. with NEW missing made a stray directory NEW on the way to DIR (each missing parent of
    the unresolved path was created). DIR is now resolved first: realpath for the parts above its last one (".." over
    a missing part lexically). LINK/.. still names the parent of LINK's target, as the kernel resolves it, and a DIR
    that is itself a symlink is still refused, not followed."""
    import hashlib
    os.chmod(tmp_path, 0o700)
    digest = hashlib.sha256(b"sig").hexdigest()[:16]
    d = state_disk.DiskTier(os.path.join(str(tmp_path), "new", ".."), 1 << 20, "sig", lambda t: b"k", lambda t: [],
                            lambda n, kv: None)
    try:
        assert d.base == tmp_path and (tmp_path / digest).is_dir() and not (tmp_path / "new").exists()
    finally:
        d.close()
    real = tmp_path / "real"
    (real / "target").mkdir(parents=True, mode=0o700)
    os.chmod(real, 0o700)
    (tmp_path / "link").symlink_to(real / "target")
    d = state_disk.DiskTier(os.path.join(str(tmp_path), "link", ".."), 1 << 20, "sig", lambda t: b"k", lambda t: [],
                            lambda n, kv: None)
    try:
        assert d.base == real and (real / digest).is_dir()
    finally:
        d.close()
    (tmp_path / "dirlink").symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        state_disk.preflight(str(tmp_path / "dirlink"))
    assert state_disk.resolved_dir(str(tmp_path / "dirlink")) == tmp_path / "dirlink"
