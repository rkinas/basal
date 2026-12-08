"""The disk tier of the state cache (basal-serve --state-cache-dir DIR, the CUDA graph engine): every state the cache
stores with its token ids is also written to DIR as one file, and read back on a memory miss (an exact state, or the
longest cached prefix of one), also after a restart.

Layout: DIR/<signature digest>/<first hex digit of the key>/<key>.state, one file per state: a safetensors-style file
(8-byte little-endian header length, a JSON header, the tensors' bytes) with per layer k.{i} and v.{i} [kv heads,
tokens, head size] as the memory entry holds them, and in the header's metadata the format, the signature, the state's
token ids and a blake2b digest of each tensor's bytes. No pickle: JSON and raw tensor bytes only.

DIR is trusted like the model's files: anyone who can write it as the server's user can put a state there that the
server will use. What the tier checks, and only that:
- DIR, its signature directory and their 16 subdirectories: created 0700, opened as directories without following a
  symlink and checked on the open descriptor (a directory owned by this user, no group or other permissions); every
  later file operation is relative to those descriptors, so a directory swapped after start-up is not followed. A
  directory above DIR that others (not only its group) can write without the sticky bit refuses start-up; one its
  group can write, or of another owner than root and this user, is named in a warning. Directories above DIR that do
  not exist yet are made 0700. On network filesystems (NFS, SMB) owners and modes may mean little: not covered.
- One server per DIR and signature at a time (a lock file, flock). A second one waits up to LOCK_WAIT seconds for it
  (a rolling restart: the old server writing what it queued), then starts without the tier, prints one line, and
  takes the tier once the other one stops (a rolling update that stops the old server only after the new one is up).
- The budget covers all of DIR: at start-up, the other signature directories (16 hex digits, with a lock file) are
  counted, and whenever DIR is over budget_bytes, files of those no server held at start-up (their lock free) go
  first, oldest first, each removed only while its directory's lock is still free; then this tier's least recently
  used files. A directory another server holds is counted as found at start-up, never touched; one line totals them.
  No directory or lock file is ever removed.
- Files: created 0600 (O_EXCL, no symlink followed), synced before they replace their name, the directory synced
  after (a filesystem that cannot sync a directory: one warning, the file kept); read only when opened without
  following a symlink and without blocking (a FIFO), and when the descriptor shows a regular file of this user, 0600
  or stricter.
- The signature (state_signature): what the keys and values depend on. The model's files (config.json, basal.json,
  the shard indexes and a looped model's settings files whole; for each weight file, at the top of the folder or named
  by a shard index, the SHA-256 of its whole content (file_identity.verified_file: read once per process), and the
  blob a Hugging Face snapshot's symlink names, else the file's size, modification time and inode), the adapter's
  identity, the dtype, quantisation and kernel options, the state cache's bit depth (a state continued from a
  quantised prefix holds its rounding), and the basal, torch, CUDA, transformers and GPU versions. A file must name it
  in its metadata, and it salts the keys.
- Before use: the token ids are a list of integers, the key is their keyed hash (StateCache.key), the token ids are
  those the file was indexed with, every tensor's data has its digest, and every layer's keys / values the shape and
  dtype this engine computes for a state of that many tokens (check). A file failing one of these content checks is
  removed; one gone or not this user's any more is forgotten (written again at its next store); a read failing for
  another reason (an I/O error, out of memory) keeps it and counts it.

Writes run on a background thread: save() copies the state into a pinned host arena of QUEUE_BYTES allocated at
start-up (on a side stream of the state's device, non-blocking) and queues that copy, never the GPU tensors; at most
QUEUE states. A state larger than the arena is written only when nothing else is queued (from a host buffer of its
own); a write dropped (the arena or queue full, or within RESERVE_BYTES of a full filesystem) keeps the file it would
have replaced, and is counted. A write or read that fails never fails a request: the state is then computed as without
the tier, the failure counted (errors) and its first occurrence of each kind printed as one line. The tier's lock
guards its index only: files are removed and written by the writer thread, outside it. A disk hit reads its file on the
engine thread (a hung network mount hangs those requests); the event loop and /metrics never wait on the disk. The
tier keeps at most budget_bytes of files, least recently used out first (a file read is touched, so a restart keeps
that order)."""
import hashlib
import json
import math
import os
import queue
import stat
import struct
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

try:
    import fcntl
except ImportError:  # (Windows: refused by supported())
    fcntl = None

FORMAT = "3"  # the file layout: bump when tensor names, metadata or the layout change
SUFFIX = ".state"
LOCK = ".basal-state-cache.lock"  # in a signature directory: flock'ed by the server using it, never removed
DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
BY_NAME = {v: k for k, v in DTYPES.items()}
MAX_HEADER = 64 << 20  # a header holds the token ids as JSON: 64 MB is millions of tokens
MAX_TOKEN = 1 << 31
ALIGN = 64  # bytes: each tensor's copy in the arena starts on such a boundary
DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
READ_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
WRITE_FLAGS = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
# blake2b of each tensor (hashlib releases the GIL): one pool for the writer, one for reads (a disk hit's digests never
# wait behind a background write's)
_DIGESTS_WRITE = ThreadPoolExecutor(max_workers=2, thread_name_prefix="basal-state-digest-w")
_DIGESTS_READ = ThreadPoolExecutor(max_workers=4, thread_name_prefix="basal-state-digest-r")


POSIX = "--state-cache-dir needs a POSIX system (Linux, macOS); on Windows run without it"


def supported():
    """Whether the tier can run here: POSIX file owners and modes, flock and directory descriptors (Linux, macOS)."""
    return fcntl is not None and hasattr(os, "getuid") and os.open in os.supports_dir_fd and os.unlink in \
        os.supports_dir_fd


class Foreign(Exception):
    """A file or directory this server does not own outright (another user's, open to others, not a regular file or
    directory, a symlink): never used, never removed."""


class Busy(ValueError):
    """DIR's signature directory stays locked by another server (LOCK_WAIT): the server runs without the tier until
    the other one stops."""


def _owned(st, what, kind):
    """fstat checks: the kind (stat.S_ISDIR / S_ISREG), owned by this user, no group / other permissions."""
    if not kind(st.st_mode):
        raise Foreign(f"{what}: not a {'directory' if kind is stat.S_ISDIR else 'regular file'}")
    if st.st_uid != os.getuid():
        raise Foreign(f"{what}: owned by uid {st.st_uid}, not by this user ({os.getuid()})")
    if st.st_mode & 0o077:
        raise Foreign(f"{what}: open to other users (mode {stat.S_IMODE(st.st_mode):o})")


def resolved_dir(root):
    """DIR as the kernel resolves it, before anything is made: the directories above its last part through realpath
    (the symlinks of the parts that exist followed, a ".." over a missing part taken lexically, so NEW/.. with NEW
    missing makes no NEW), its last part kept as named, so a DIR that is a symlink is still refused, not followed.
    A last part of ".." is resolved with the rest (LINK/..: the parent of LINK's target, as the kernel opens it)."""
    p = Path(root).absolute()
    if p.name in ("", ".."):
        return Path(os.path.realpath(p))
    return Path(os.path.realpath(p.parent)) / p.name


def check_ancestors(path):
    """The directories above path (symlinks resolved): ValueError for one that others can write without the sticky
    bit (anyone could rename DIR away and put another in its place); -> warnings (one line each) for one its group can
    write, or of another owner than root and this user (they could do the same), which start-up accepts (user-private
    groups, Kubernetes fsGroup and OpenShift volumes)."""
    real = Path(os.path.realpath(path)).parent
    warnings = []
    for d in (real, *real.parents):
        st = os.stat(d)
        mode, sticky = stat.S_IMODE(st.st_mode), st.st_mode & stat.S_ISVTX
        if mode & 0o002 and not sticky:
            raise ValueError(f"--state-cache-dir: {d}, above DIR, is writable by all users (mode {mode:o}) without "
                             f"the sticky bit, so anyone could replace DIR: chmod o-w {d}, or add the sticky bit "
                             f"(chmod +t {d}), or choose a DIR under a directory only you can write")
        if mode & 0o020 and not sticky:
            warnings.append(f"basal: --state-cache-dir: {d}, above DIR, is writable by its group (mode {mode:o}): its "
                            f"members could replace DIR before a start-up (chmod g-w {d}, or a DIR under a directory "
                            "only you can write, if they are not to be trusted)")
        if st.st_uid not in (0, os.getuid()):
            warnings.append(f"basal: --state-cache-dir: {d}, above DIR, is owned by uid {st.st_uid}: that user could "
                            "replace DIR before a start-up")
    return warnings


def private_dir(name, dir_fd=None, label=None):
    """A directory only this user can use, created 0700 if missing -> its descriptor (O_DIRECTORY | O_NOFOLLOW),
    checked on the descriptor: ValueError (what to fix, naming label: its full path) unless a directory of this user
    with no group / other permissions. name is relative to dir_fd (None: a path)."""
    label = label or name
    if not supported():
        raise ValueError(POSIX)
    try:
        os.mkdir(name, 0o700, dir_fd=dir_fd)
    except FileExistsError:
        pass
    try:
        fd = os.open(name, DIR_FLAGS, dir_fd=dir_fd)
    except OSError as e:
        raise ValueError(f"--state-cache-dir: {label} cannot be opened as a directory, not following a symlink "
                         f"({e.strerror})") from None
    try:
        _owned(os.fstat(fd), f"--state-cache-dir: {label}", stat.S_ISDIR)
    except Foreign as e:
        os.close(fd)
        raise ValueError(f"{e}: chmod 700 {label}, or choose another directory" if "mode" in str(e) else str(e)) \
            from None
    return fd


def _ancestor_check_target(base):
    """DIR, or the first missing part above it, so check_ancestors() inspects every existing ancestor."""
    top = base
    while not os.path.lexists(top.parent) and top.parent != top:
        top = top.parent
    return top


def preflight(root):
    """The checks of DIR that need no model, made before a server loads one (basal-serve): ValueError (what to fix,
    one line) for a DIR under a directory all users can write without the sticky bit, or a DIR there already that is a
    symlink, not a directory, another user's or open to others; OSError when a directory above it cannot be read.
    Nothing is created (a missing DIR is made at start-up, 0700); the warnings of check_ancestors come at start-up."""
    if not supported():
        raise ValueError(POSIX)
    base = resolved_dir(root)
    if not base.name:
        raise ValueError(f"--state-cache-dir: {base} cannot be the filesystem root")
    check_ancestors(_ancestor_check_target(base))
    if os.path.lexists(base):
        parent = os.open(os.path.realpath(base.parent), DIR_FLAGS)
        try:
            os.close(private_dir(base.name, parent, str(base)))
        finally:
            os.close(parent)


def weights_identity(model_dir):
    """Bind disk entries to complete local weight contents and the configuration: config.json, basal.json, the shard
    indexes, a looped model's settings files, and every weight file at the top of the folder or named by a shard index,
    also in a subfolder (a looped model's gates, controllers and LoRA are among the top-level safetensors)."""
    from .file_identity import verified_file
    from .varloop import CORE_GATE_HEAD_CONFIG, PASS2_LORA_CONFIG, VARLOOP_CONFIG_FILE
    md = Path(model_dir)
    h = hashlib.sha256()
    indexes = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
    for name in ("config.json", "basal.json", *indexes, VARLOOP_CONFIG_FILE, PASS2_LORA_CONFIG,
                 CORE_GATE_HEAD_CONFIG, "u1a16_gauge_meta.json", "NVFP4_AMAX.json"):
        f = md / name
        h.update(name.encode() + b"\0" + (f.read_bytes() if f.is_file() else b"-") + b"\0")
    # The shards an index names are the files transformers loads, and they may sit in a subfolder: a tensor changed in
    # one of those left the signature as it was, so a restart continued old states with the new weights.
    names = {f.name for f in list(md.glob("*.safetensors")) + list(md.glob("*.bin"))}
    for name in indexes:
        try:
            weight_map = json.loads((md / name).read_text(encoding="utf-8")).get("weight_map") or {}
        except (OSError, ValueError, AttributeError):
            continue  # (no index, or one the model load reports as unreadable: its bytes are hashed above)
        names.update(v for v in weight_map.values() if isinstance(v, str))
    for name in sorted(names):
        f = md / name
        if not f.is_file():
            h.update(f"{name}\0missing\0".encode())
            continue
        st = f.stat()
        if f.is_symlink():
            h.update(f"{name}\0blob\0{os.path.basename(os.readlink(f))}\0{st.st_size}\0".encode())
        else:
            h.update(f"{name}\0file\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_ino}\0".encode())
        _, digest = verified_file(f)
        h.update(digest.encode())
    return h.hexdigest()


def state_signature(model_dir, options, device=None):
    """The signature of a server's cached states on disk, a JSON string: a server reads only files of its own.
    options: what the engine was built with (dtype, quantisation, kernels, the adapter's identity, ...); device: where
    it runs (its GPU name and compute capability)."""
    import transformers

    from . import __version__
    gpu = None
    if device is not None and torch.device(device).type == "cuda":
        gpu = [torch.cuda.get_device_name(device), list(torch.cuda.get_device_capability(device))]
    try:
        import triton
        triton_ver = getattr(triton, "__version__", None)
    except ImportError:
        triton_ver = None
    try:
        import torchao
        torchao_ver = getattr(torchao, "__version__", None)
    except ImportError:
        torchao_ver = None
    payload = {"format": FORMAT, "weights": weights_identity(model_dir), "options": options, "basal": __version__,
               "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
               "triton": triton_ver, "torchao": torchao_ver, "gpu": gpu}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _strict_tokens(raw):
    """Token ids from a file's metadata: a JSON list of non-negative integers below MAX_TOKEN, else ValueError."""
    try:
        tokens = json.loads(raw)
    except (TypeError, ValueError, RecursionError) as e:
        raise ValueError(f"token ids: {type(e).__name__}") from None
    if not isinstance(tokens, list) or not all(type(t) is int and 0 <= t < MAX_TOKEN for t in tokens):
        raise ValueError("token ids: not a list of integers")
    return np.asarray(tokens, dtype=np.int64)


def _read_header(fd, size, what):
    """(header JSON object, data offset) of an open file of size bytes; ValueError if malformed."""
    raw = os.pread(fd, 8, 0)
    if len(raw) != 8:
        raise ValueError(f"{what}: truncated")
    n = struct.unpack("<Q", raw)[0]
    if n > MAX_HEADER or 8 + n > size:
        raise ValueError(f"{what}: a header of {n} bytes")
    raw = os.pread(fd, n, 8)
    try:
        header = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"{what}: header: {type(e).__name__}") from None
    if not isinstance(header, dict) or not isinstance(header.get("__metadata__"), dict):
        raise ValueError(f"{what}: no metadata")
    return header, 8 + n


def _digest(view):
    return hashlib.blake2b(view, digest_size=32).hexdigest()


def _digests_written(items):
    """The digests of a state's tensors, on the writer's pool; one after another once the interpreter is exiting:
    Python shuts its pools down before the atexit callbacks, among them close, which writes what is still queued."""
    try:
        jobs = [_DIGESTS_WRITE.submit(_digest, x) for x in items]
    except RuntimeError:  # (cannot schedule new futures after interpreter shutdown)
        return [_digest(x) for x in items]
    return [j.result() for j in jobs]


def _lock(fd, wait):
    """flock(fd) exclusively, waiting up to wait seconds -> whether it was taken."""
    deadline = time.monotonic() + wait
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)


class DiskTier:
    """See the module docstring. key(tokens): the cache's keyed hash; blocks(tokens): its chained block hashes (both
    StateCache's); check(n, kv): raises ValueError unless kv is what this engine computes for a state of n tokens;
    device: where loaded tensors go and where saved ones come from."""

    QUEUE = 16
    QUEUE_BYTES = 2 << 30  # the pinned host arena of the states queued for writing
    RESERVE_BYTES = 1 << 30  # free space a write must leave on DIR's filesystem
    LOCK_WAIT = 60.0  # seconds a server waits for DIR's lock (a rolling restart) before starting without the tier
    SUBDIRS = "0123456789abcdef"

    def __init__(self, root, budget_bytes, signature, key, blocks, check, device="cpu", quiet=False):
        self.signature, self.keyfn, self.blocksfn, self.check = signature, key, blocks, check
        self.device = torch.device(device)
        if not supported():  # (basal-serve refuses it before loading the model: state_disk_supported)
            raise ValueError(POSIX)
        base = resolved_dir(root)
        if not base.name:
            raise ValueError(f"--state-cache-dir: {base} cannot be the filesystem root")
        warnings = check_ancestors(_ancestor_check_target(base))
        raced = False
        for d in reversed([p for p in base.parents if not p.exists()]):  # (made 0700, whatever the umask)
            try:
                os.mkdir(d, 0o700)
            except FileExistsError:
                raced = True
        if raced:
            warnings = check_ancestors(base)
        if not quiet:  # (quiet: a later attempt, the warnings printed once)
            for line in warnings:
                print(line, file=sys.stderr, flush=True)
        self.fds = []  # every descriptor this tier holds, closed by close() or a failed start
        self._closed_done = False
        try:
            self._start(base, budget_bytes)
        except BaseException:
            self._close_fds()
            raise
        self.thread = threading.Thread(target=self._writer, name="basal-state-cache-disk", daemon=True)
        self.thread.start()

    def _start(self, base, budget_bytes):
        parent = os.open(os.path.realpath(base.parent), DIR_FLAGS)
        try:
            self.base_fd = private_dir(base.name, parent, str(base))
        finally:
            os.close(parent)
        self.fds.append(self.base_fd)
        self.base = base
        self.digest = hashlib.sha256(self.signature.encode()).hexdigest()[:16]
        self.root = base / self.digest  # (for messages and tests; every operation goes through the descriptors)
        self.fd = private_dir(self.digest, self.base_fd, str(self.root))
        self.fds.append(self.fd)
        self.lock_fd = self._lock_file(self.fd, self.root)
        if not _lock(self.lock_fd, self.LOCK_WAIT):
            raise Busy(f"basal: --state-cache-dir: {base} is in use by another server of this model and settings "
                       f"(still after {self.LOCK_WAIT:.0f} s): this server runs without the disk tier until that one "
                       "stops (give each server its own DIR)")
        self.dirs = {}
        for s in self.SUBDIRS:
            self.dirs[s] = private_dir(s, self.fd, str(self.root / s))
            self.fds.append(self.dirs[s])
        self.budget, self.used = int(budget_bytes), 0
        # other signatures' files counted in the budget of all of DIR (_scan_others): their bytes, the part no
        # eviction removes (directories a server holds), the files of the directories no server held (size,
        # directory, subdirectory, name; oldest first) and those due for removal
        self.others_bytes, self.others_fixed, self.others_free, self.others_trash = 0, 0, deque(), []
        self.entries, self.index, self.lock = OrderedDict(), {}, threading.Lock()  # key -> (size, tokens, blocks)
        self._reads = 0
        self._cond = threading.Condition(self.lock)
        self.loads = self.prefix_loads = self.writes = self.write_drops = self.errors = self.evictions = 0
        self.closed, self.pending, self.cancelled, self.oversize = False, set(), set(), False
        self.also = {}  # key queued -> the other keys its file replaces once written (saved again while queued)
        self.trash, self.touch = [], []  # keys whose files the writer removes / touches (read: recently used)
        self.warned = set()  # the kinds of failure printed once already (warn)
        self.last_stats = None
        self.stream = None  # the side stream of the host copies (CUDA)
        cuda = self.device.type == "cuda"
        self.arena = torch.empty(self.QUEUE_BYTES, dtype=torch.uint8, pin_memory=cuda)  # (allocated once, here)
        self.regions = deque()  # arena spans (start, end) of the queued states, in queue order
        self.queue = queue.Queue(maxsize=self.QUEUE)
        self.scan()
        try:
            self._scan_others()
        except Exception as e:  # (housekeeping never fails start-up; what was counted stays in the budget)
            print(f"basal: --state-cache-dir: the other signature directories under {self.base} were not counted "
                  f"({type(e).__name__}: {e})", file=sys.stderr, flush=True)

    def _lock_file(self, d, where):
        fd = os.open(LOCK, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
                     0o600, dir_fd=d)
        self.fds.append(fd)
        try:
            _owned(os.fstat(fd), f"{where}/{LOCK}", stat.S_ISREG)
        except Foreign as e:
            raise ValueError(f"--state-cache-dir: {e}") from None
        return fd

    def _close_fds(self):
        for fd in reversed(self.fds):
            try:
                os.close(fd)  # (the lock's: the flock is released with it)
            except OSError:
                pass
        self.fds = []

    @staticmethod
    def _name(key):
        return f"{key.hex()}{SUFFIX}"

    def _dir(self, key):
        return self.dirs[key.hex()[0]]

    def warn(self, what, e):
        """Counts a failure; prints its first occurrence of this kind (what, the exception's type and errno) as one
        line, and says that the server goes on without the tier for that state."""
        kind = (what, type(e).__name__, getattr(e, "errno", None))
        with self.lock:
            self.errors += 1
            if kind in self.warned:
                return
            self.warned.add(kind)
        print(f"basal: --state-cache-dir: a state was not {what} ({type(e).__name__}: {e}); the request is answered "
              "as without it (further failures of this kind are counted in basal_state_cache_disk_errors_total, not "
              "printed)", file=sys.stderr, flush=True)

    def _verify(self, md, key, what):
        """A file's metadata -> its token ids [n] int64, or ValueError: another format or signature, token ids that
        are not a list of integers, or a key that is not their keyed hash."""
        if md.get("format") != FORMAT or md.get("signature") != self.signature:
            raise ValueError(f"{what}: another format or signature")
        tokens = _strict_tokens(md.get("tokens"))
        if self.keyfn(tokens) != key:
            raise ValueError(f"{what}: its key is not the hash of its token ids")
        return tokens

    @staticmethod
    def _open(d, name):
        """A file opened for reading (no symlink followed, no blocking on a FIFO) and checked on its descriptor ->
        (fd, its stat); Foreign if not a regular file of this user, 0600 or stricter."""
        fd = os.open(name, READ_FLAGS, dir_fd=d)
        try:
            st = os.fstat(fd)
            _owned(st, name, stat.S_ISREG)
            os.set_blocking(fd, True)  # (O_NONBLOCK was for a FIFO only: a read returning nothing was "truncated")
        except BaseException:
            os.close(fd)
            raise
        return fd, st

    def scan(self):
        """Indexes this signature's files from their headers (not their tensors), oldest first; removes temporary files
        (a crashed writer's: this server holds the directory's lock). A file failing a content check is removed, one
        that is not this user's (Foreign) or cannot be read is left; each is counted, and the total printed. (Before
        the writer starts: the files are removed here.)"""
        found, refused, bad = [], 0, []
        for s, d in self.dirs.items():
            for entry in os.scandir(d):
                name = entry.name
                try:
                    if ".tmp-" in name:
                        if entry.is_file(follow_symlinks=False):
                            os.unlink(name, dir_fd=d)
                        continue
                    if not name.endswith(SUFFIX):
                        continue
                    key = bytes.fromhex(name[: -len(SUFFIX)])
                    if key.hex()[0] != s:
                        raise ValueError(f"{name}: in the wrong directory")
                    fd, st = self._open(d, name)
                    try:
                        header, _ = _read_header(fd, st.st_size, name)
                    finally:
                        os.close(fd)
                    tokens = self._verify(header["__metadata__"], key, name)
                    found.append((st.st_mtime, key, st.st_size, tokens))
                except FileNotFoundError:
                    continue
                except ValueError:  # (a content check: one of ours, damaged)
                    refused += 1
                    bad.append((d, name))
                except Exception:  # (Foreign, an I/O error, ...: left as it is)
                    refused += 1
        for d, name in bad:
            try:
                os.unlink(name, dir_fd=d)
            except OSError:
                pass
        if refused:
            print(f"basal: --state-cache-dir: {refused} file(s) under {self.root} not used (not this user's, open to "
                  "others, not a regular file, of another signature or damaged; the damaged ones removed)",
                  file=sys.stderr, flush=True)
        with self.lock:
            self.errors += refused
            for _, key, size, tokens in sorted(found, key=lambda x: x[0]):
                if key not in self.entries:
                    self._add(key, size, tokens, self.blocksfn(tokens))
            self._evict()
            keys, self.trash = self.trash, []
        for key in keys:
            try:
                os.unlink(self._name(key), dir_fd=self._dir(key))
            except OSError:
                pass

    def _scan_others(self):
        """The budget over all of DIR: the other signature directories (16 hex digits, with a lock file: another model's
        files, version or setting) are counted, and the files of those no server holds (their lock free) go first,
        oldest first, whenever DIR is over budget_bytes (_evict; at once here, later by the writer). A directory
        another server holds is counted, never touched; no lock file and no directory is ever removed. One line totals
        them. A file or directory that cannot be read is skipped."""
        others, files = 0, []
        for entry in os.scandir(self.base_fd):
            name = entry.name
            try:
                if name == self.digest or len(name) != 16 or any(c not in "0123456789abcdef" for c in name) \
                        or not entry.is_dir(follow_symlinks=False):
                    continue
                fd = os.open(name, DIR_FLAGS, dir_fd=self.base_fd)
            except OSError:
                continue
            try:
                try:
                    _owned(os.fstat(fd), name, stat.S_ISDIR)
                    lock = os.open(LOCK, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
                                   dir_fd=fd)  # (no lock file: not a signature directory)
                except (OSError, Foreign):
                    continue
                try:
                    free = _lock(lock, 0)
                finally:
                    os.close(lock)  # (released: a server may take it before a file of it goes, see _remove_other)
                others += 1
                for sub in self.SUBDIRS:
                    try:
                        sd = os.open(sub, DIR_FLAGS, dir_fd=fd)
                    except OSError:
                        continue
                    try:
                        for f in os.scandir(sd):
                            try:
                                if f.name.endswith(SUFFIX) and f.is_file(follow_symlinks=False):
                                    st = f.stat(follow_symlinks=False)
                                    files.append((st.st_mtime, st.st_size, name, sub, f.name, free))
                            except OSError:  # (removed meanwhile by the server that holds it)
                                continue
                    except OSError:
                        pass
                    finally:
                        os.close(sd)
            finally:
                os.close(fd)
        total = sum(x[1] for x in files)
        with self.lock:
            self.others_bytes = total
            self.others_free = deque((size, name, sub, f) for _, size, name, sub, f, free in sorted(files) if free)
            self.others_fixed = total - sum(e[0] for e in self.others_free)
            self._evict()
        self._empty_trash()
        if others:
            with self.lock:
                removed = total - self.others_bytes
            print(f"basal: --state-cache-dir: {others} other signature director{'y' if others == 1 else 'ies'} "
                  f"(other model files, versions or settings) under {self.base} held {total / 2 ** 30:.2f} GB in "
                  f"{len(files)} files, counted in --state-cache-disk-gb; {removed / 2 ** 30:.2f} GB of them removed, "
                  "oldest first, to keep DIR within it", file=sys.stderr, flush=True)

    def _remove_other(self, name, sub, fname):
        """Removes a file of another signature directory while its lock is free (no server took it since start-up;
        held for the unlink) -> whether the file is gone."""
        fd = os.open(name, DIR_FLAGS, dir_fd=self.base_fd)
        try:
            _owned(os.fstat(fd), name, stat.S_ISDIR)
            lock = os.open(LOCK, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), dir_fd=fd)
            try:
                if not _lock(lock, 0):
                    return False
                sd = os.open(sub, DIR_FLAGS, dir_fd=fd)
                try:
                    os.unlink(fname, dir_fd=sd)
                except FileNotFoundError:
                    pass
                finally:
                    os.close(sd)
                return True
            finally:
                os.close(lock)
        finally:
            os.close(fd)

    def _add(self, key, size, tokens, blocks):
        """Indexes a file (lock held)."""
        if key in self.entries:
            self.used -= self.entries.pop(key)[0]
        self.entries[key] = (size, tokens, blocks)
        self.used += size
        for h in blocks:
            self.index.setdefault(h, {})[key] = None

    def _evict(self):
        """Files out until all of DIR fits the budget (lock held; removed by the writer): first the other signatures'
        files of directories no server held at start-up, oldest first, then this tier's least recently used ones."""
        while self.used + self.others_bytes > self.budget:
            if self.others_free:
                e = self.others_free.popleft()
                self.others_bytes -= e[0]
                self.others_trash.append(e)
            elif self.entries:
                self._forget(next(iter(self.entries)))
                self.evictions += 1
            else:
                break

    def _forget(self, key, trash=True):
        """Takes an entry off the index, and (trash) its file onto the writer's trash (lock held: no I/O)."""
        e = self.entries.pop(key, None)
        if e is None:
            return
        size, _, blocks = e
        self.used -= size
        for h in blocks:
            keys = self.index.get(h)
            if keys is not None:
                keys.pop(key, None)
                if not keys:
                    del self.index[h]
        if trash:
            self.trash.append(key)

    def _empty_trash(self):
        """Removes the trashed files and touches the files read (the writer thread only; no lock held meanwhile)."""
        with self.lock:
            keys, self.trash = self.trash, []
            touch, self.touch = self.touch, []
            others, self.others_trash = self.others_trash, []
        for key in keys:
            try:
                os.unlink(self._name(key), dir_fd=self._dir(key))
            except FileNotFoundError:
                pass
            except OSError as e:
                self.warn("removed", e)
        for e in others:
            try:
                gone = self._remove_other(*e[1:])
            except (OSError, Foreign):
                gone = False
            if not gone:  # (its directory taken by a server since start-up, or not removable: still counted)
                with self.lock:
                    self.others_bytes += e[0]
                    self.others_fixed += e[0]
        for key in touch:
            try:
                os.utime(self._name(key), dir_fd=self._dir(key), follow_symlinks=False)
            except OSError:
                pass

    def _carve(self, n):
        """An arena span of n bytes after the queued ones (a ring: written in queue order, so freed in that order) ->
        its start, or None if the arena has no room (lock held)."""
        cap = self.arena.numel()
        if n > cap:
            return None
        if not self.regions:
            start = 0
        else:
            first, last_end = self.regions[0][0], self.regions[-1][1]
            if self.regions[-1][0] < first:  # wrapped: free is [last_end, first)
                start = last_end if last_end + n <= first else None
            else:  # free is [last_end, cap) and [0, first)
                start = last_end if last_end + n <= cap else 0 if n <= first else None
        if start is not None:
            self.regions.append((start, start + n))
        return start

    def _host(self, kv, start):
        """Copies of a state's tensors in host memory -> (copies, CUDA event or None): views of the arena from start
        (None: a buffer of its own, for a state larger than the arena), filled on a side stream of the device after
        its current stream (non-blocking; the GPU tensors marked as used by that stream, so their memory is not reused
        before the copy ran). The queue then holds these copies only."""
        cuda = any(t.is_cuda for k, v in kv for t in (k, v))
        sizes = [t.numel() * t.element_size() for k, v in kv for t in (k, v)]
        spans = np.cumsum([0] + [-(-n // ALIGN) * ALIGN for n in sizes])
        buf = self.arena[start:] if start is not None else torch.empty(int(spans[-1]), dtype=torch.uint8,
                                                                         pin_memory=cuda)
        flat = [t for k, v in kv for t in (k, v)]
        dst = [buf[int(a): int(a) + n].view(t.dtype).view(t.shape) for t, a, n in zip(flat, spans, sizes)]
        if not cuda:
            for h, t in zip(dst, flat):
                h.copy_(t)
            return list(zip(dst[0::2], dst[1::2])), None
        dev = flat[0].device
        with torch.cuda.device(dev):
            if self.stream is None or self.stream.device != dev:
                self.stream = torch.cuda.Stream(device=dev)
            s = self.stream
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s):
                for h, t in zip(dst, flat):
                    h.copy_(t.detach(), non_blocking=True)
                    t.record_stream(s)
                ev = torch.cuda.Event()
                ev.record(s)
        return list(zip(dst[0::2], dst[1::2])), ev

    def _file_size(self, kv, tokens):
        """Exact byte size on disk (8-byte length prefix + padded JSON header + raw tensor bytes)."""
        header, offset = {}, 0
        for i, (k, v) in enumerate(kv):
            for x, t in ((f"k.{i}", k), (f"v.{i}", v)):
                nbytes = t.numel() * t.element_size()
                dt = DTYPES[t.dtype] if hasattr(t, "dtype") and t.dtype in DTYPES else "BF16"
                shape = list(t.shape) if hasattr(t, "shape") else [t.numel()]
                header[x] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}
                offset += nbytes
        header["__metadata__"] = self._meta(len(kv), tokens, ["0" * 64] * (2 * len(kv)))
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw_len = len(raw) + (-len(raw) % 8)
        return 8 + raw_len + offset

    def save(self, key, kv, tokens, replaces=None):
        """Queues a state for writing (per layer (K, V) [kv heads, tokens, head size]) as host copies; False when the
        write is dropped (the arena or the queue full, or the tier closed): the file it would replace is kept.
        replaces: the key of a state this one extends; its file goes once this one is written."""
        tok_arr = np.array(tokens, dtype=np.int64, copy=True)
        tok_arr.flags.writeable = False
        size = sum(-(-t.numel() * t.element_size() // ALIGN) * ALIGN for k, v in kv for t in (k, v))
        file_size = self._file_size(kv, tok_arr)
        with self.lock:
            if self.closed:
                self.write_drops += 1
                return False
            if key in self.entries:  # on disk already (a file's content is a function of its key)
                self.entries.move_to_end(key)
                if replaces is not None and replaces != key:
                    self._delete(replaces)
                return True
            self.cancelled.discard(key)
            if key in self.pending:  # (the file it replaces goes once this one is written: a failed write keeps it)
                if replaces is not None and replaces != key:
                    self.also.setdefault(key, set()).add(replaces)
                return True
            if file_size > self.budget - self.others_fixed:
                # (written, it would be evicted at once, every time it is computed again: the budget less the other
                # signatures' files no eviction removes)
                self.write_drops += 1
                return False
            if self.queue.full():
                self.write_drops += 1
                return False
            start = self._carve(size)
            if start is None and (size <= self.arena.numel() or self.regions or not self.queue.empty()
                                  or self.oversize):
                self.write_drops += 1  # (one larger than the arena: only when nothing else is queued)
                return False
            self.pending.add(key)
            if start is not None:
                try:  # (under the lock: the arena's spans and the queue in one order)
                    host, ev = self._host(kv, start)
                    self.queue.put_nowait((key, host, ev, tok_arr, replaces, start))
                except BaseException as e:
                    self.regions.pop()
                    self.pending.discard(key)
                    self.cancelled.discard(key)
                    self.also.pop(key, None)
                    self.write_drops += 1
                    if isinstance(e, queue.Full):  # (a flush() marker took the last place meanwhile)
                        return False
                    raise
                return True
            self.oversize = True  # (one at a time; copied below, outside the lock)
        try:
            host = [(k.detach().to("cpu", copy=True).contiguous(), v.detach().to("cpu", copy=True).contiguous())
                    for k, v in kv]  # (pageable)
            with self.lock:
                if self.closed:  # (closed during the copy: its writer is gone, the copy would stay in its queue)
                    raise queue.Full
                self.queue.put_nowait((key, host, None, tok_arr, replaces, None))
        except BaseException as e:
            host = None
            with self.lock:
                self.pending.discard(key)
                self.cancelled.discard(key)
                self.also.pop(key, None)
                self.write_drops += 1
                self.oversize = False
            if isinstance(e, queue.Full):
                return False
            raise
        return True

    def _meta(self, layers, tokens, digests):
        return {"format": FORMAT, "signature": self.signature, "tokens": json.dumps([int(t) for t in tokens]),
                "layers": str(layers), "digests": json.dumps(digests), "created": str(int(time.time()))}

    def _write(self, d, name, kv, tokens):
        """A state file name in directory d (created 0600, exclusive, no symlink followed), synced -> its size."""
        header, items, offset = {}, [], 0
        for i, (k, v) in enumerate(kv):
            for x, t in ((f"k.{i}", k), (f"v.{i}", v)):
                data = memoryview(t.view(torch.uint8).numpy()).cast("B") if t.numel() else memoryview(b"")
                header[x] = {"dtype": DTYPES[t.dtype], "shape": list(t.shape),
                             "data_offsets": [offset, offset + len(data)]}
                items.append(data)
                offset += len(data)
        header["__metadata__"] = self._meta(len(kv), tokens, _digests_written(items))
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        fd = os.open(name, WRITE_FLAGS, 0o600, dir_fd=d)
        try:
            with os.fdopen(fd, "wb", closefd=False) as f:
                f.write(struct.pack("<Q", len(raw)))
                f.write(raw)
                for data in items:
                    f.write(data)
            os.fsync(fd)
        finally:
            os.close(fd)
        return 8 + len(raw) + offset

    _FLUSH = object()  # a queue item that only empties the trash (flush)

    def _writer(self):
        """The writer thread. A failure past a write's own handling (_write_one: a full disk, a removed directory) is
        counted and the thread goes on: it ended the thread, the queue then filled with states nobody wrote, and
        close() at exit waited forever to queue its end marker."""
        while True:
            try:
                item = self.queue.get(timeout=0.5)
            except queue.Empty:
                self._tidy()
                continue
            try:
                if item is None:
                    self._tidy()
                    return
                if item is not self._FLUSH:
                    self._write_one(*item)
            except Exception as e:
                self.warn("written", e)
            finally:
                item = None  # (the host copies are released here, not at the next item)
                self._tidy()
                self.queue.task_done()

    def _tidy(self):
        """_empty_trash on the writer thread, whose failure is counted, not raised."""
        try:
            self._empty_trash()
        except Exception as e:
            self.warn("removed", e)

    def _write_one(self, key, host, ev, tokens, replaces, start):
        d, name = self._dir(key), self._name(key)
        tmp = f"{name}.tmp-{uuid.uuid4().hex}"
        try:
            if ev is not None:
                ev.synchronize()
            fs = os.fstatvfs(d)
            size = sum(k.nbytes + v.nbytes for k, v in host)
            if fs.f_bavail * fs.f_frsize < size + self.RESERVE_BYTES:
                raise OSError(28, f"less than {self.RESERVE_BYTES >> 20} MiB would be left free")
            written = self._write(d, tmp, host, tokens)
            os.replace(tmp, name, src_dir_fd=d, dst_dir_fd=d)
        except Exception as e:  # (a full disk) the server goes on without this file
            self.warn("written", e)
            with self.lock:
                self.pending.discard(key)
                self.cancelled.discard(key)
                self.also.pop(key, None)
                if start is not None:
                    self.regions.popleft()
                else:
                    self.oversize = False
            try:
                os.unlink(tmp, dir_fd=d)
            except OSError:
                pass
            return
        finally:
            host = None
        try:
            os.fsync(d)  # (the new name on disk)
        except OSError as e:  # (a filesystem that cannot sync a directory: the file is in place, kept and indexed)
            self.warn("synced to disk with its directory", e)
        with self.lock:
            self.pending.discard(key)
            also = self.also.pop(key, ())
            if start is not None:
                self.regions.popleft()
            else:
                self.oversize = False
            if key in self.cancelled:  # deleted while queued
                self.cancelled.discard(key)
                self.trash.append(key)
                return
            if key in self.trash:  # (its earlier file, forgotten before this one was stored: the name holds this one)
                self.trash = [k for k in self.trash if k != key]
            for r in sorted({replaces, *also} - {None, key}):
                self._delete(r)
            self._add(key, written, tokens, self.blocksfn(tokens))
            self.writes += 1
            self._evict()

    def _read(self, key, own):
        """A file's keys / values on self.device and its token ids, every check of the module docstring passed;
        ValueError (a content check), Foreign, FileNotFoundError or another exception (I/O, memory) otherwise. Each
        tensor's digest is computed on a thread pool while the next one is read."""
        d, name = self._dir(key), self._name(key)
        fd, st = self._open(d, name)
        size = st.st_size
        try:
            header, start = _read_header(fd, size, name)
            md = header.pop("__metadata__")
            tokens = self._verify(md, key, name)
            if not np.array_equal(tokens, own):
                raise ValueError(f"{name}: not the indexed state")
            try:
                layers = int(md.get("layers", -1))
                digests = json.loads(md.get("digests", "null"))
                if set(header) != {f"{x}.{i}" for i in range(layers) for x in "kv"} \
                        or not isinstance(digests, list) or len(digests) != 2 * layers:
                    raise ValueError(f"{name}: not {layers} layers of keys and values with their digests")
                end, spans = size - start, []
                for i in range(layers):
                    for x in "kv":
                        h = header[f"{x}.{i}"]
                        dt = BY_NAME.get(h.get("dtype"))
                        shape, (a, b) = [int(s) for s in h["shape"]], [int(o) for o in h["data_offsets"]]
                        n = math.prod(shape)  # (Python integers: a header's huge shape cannot overflow)
                        # (each tensor right after the one before, as _write puts them: overlapping spans or one that
                        # starts off its dtype's alignment are a damaged file, never a tensor view's RuntimeError)
                        at = spans[-1][3] if spans else 0
                        if dt is None or min(shape, default=0) < 0 or a != at or not a <= b <= end \
                                or b - a != n * torch.empty((), dtype=dt).element_size() \
                                or a % torch.empty((), dtype=dt).element_size():
                            raise ValueError(f"{name}: {x}.{i}: dtype, shape or data offsets")
                        spans.append((dt, shape, a, b))
            except (TypeError, KeyError, AttributeError) as e:
                raise ValueError(f"{name}: header: {type(e).__name__}") from None
            buf = torch.empty(max([b for *_, b in spans], default=0), dtype=torch.uint8)
            view, jobs = memoryview(buf.numpy()), []
            os.lseek(fd, start, os.SEEK_SET)
            with os.fdopen(fd, "rb", buffering=0, closefd=False) as f:
                for _, _, a, b in spans:
                    done = a
                    while done < b:
                        got = f.readinto(view[done:b])
                        if not got:
                            raise ValueError(f"{name}: truncated data")
                        done += got
                    jobs.append(_DIGESTS_READ.submit(_digest, view[a:b]))
        finally:
            os.close(fd)
        if [j.result() for j in jobs] != digests:
            raise ValueError(f"{name}: its data does not match its digests")
        flat = [buf[a:b].view(dt).view(shape) for dt, shape, a, b in spans]
        kv = list(zip(flat[0::2], flat[1::2]))
        self.check(len(tokens), kv)  # (the shapes and dtype this engine computes for that many tokens)
        return [(k.to(self.device), v.to(self.device)) for k, v in kv], tokens

    def load(self, key):
        """A state's (keys / values, token ids) read from its file, or None: not on disk, or not usable (counted; one
        that fails a content check is removed by the writer, one gone or not this user's any more is forgotten, so
        that it is written again, one unreadable for another reason kept)."""
        with self.lock:
            if self.closed:
                return None
            e = self.entries.get(key)
            if e is None:
                return None
            self.entries.move_to_end(key)
            own = e[1]
            self._reads += 1
        try:
            try:
                kv, tokens = self._read(key, own)
            except ValueError as x:  # a content check: the file is wrong
                self.warn("read", x)
                with self.lock:
                    if self.entries.get(key) is e:
                        self._forget(key)
                return None
            except (FileNotFoundError, Foreign) as x:  # (removed or chmodded behind the server's back)
                self.warn("read", x)
                with self.lock:
                    if self.entries.get(key) is e:
                        self._forget(key, trash=False)
                return None
            except Exception as x:  # (an I/O error, out of memory: kept)
                self.warn("read", x)
                return None
            with self.lock:
                self.loads += 1
                self.touch.append(key)
            return kv, tokens
        finally:
            with self.lock:
                self._reads -= 1
                if self._reads == 0:
                    self._cond.notify_all()

    def best(self, tokens, blocks, skip=()):
        """(key, matched length) of the file sharing the longest prefix with tokens (the most recent of equals), or
        None: the deepest of these chained block hashes any file holds, only that block's files compared. Files in
        skip are left out (ones the caller found unusable: the next best is then a shorter one)."""
        t = np.asarray(tokens, dtype=np.int64)
        with self.lock:
            if self.closed:
                return None
            for h in reversed(blocks):
                keys = [k for k in self.index.get(h) or () if k not in skip]
                if not keys:
                    continue
                best, matched = None, -1
                for key in reversed(keys):
                    own = self.entries[key][1]
                    n = min(len(own), len(t))
                    diff = np.nonzero(own[:n] != t[:n])[0]
                    m = int(diff[0]) if len(diff) else n
                    if m > matched:
                        best, matched = key, m
                return best, matched
        return None

    def has(self, key):
        with self.lock:
            return not self.closed and key in self.entries

    def delete(self, key):
        """Removes a state's file (by the writer thread); one still queued is removed once written."""
        with self.lock:
            self._delete(key)

    def _delete(self, key):
        if key in self.pending:
            self.cancelled.add(key)
        self._forget(key)

    def flush(self):
        """Waits until every queued write is on disk and the writer has emptied the trash (on a closed tier, waits
        until close has finished draining the writer and tearing down)."""
        while True:
            with self.lock:
                if self.closed:
                    while not self._closed_done:
                        self._cond.wait()
                    return
                try:
                    self.queue.put_nowait(self._FLUSH)
                    break
                except queue.Full:
                    self._cond.wait(0.01)
        with self.queue.all_tasks_done:  # (queue.join, but not past the writer's end: closed meanwhile)
            while self.queue.unfinished_tasks and self.thread.is_alive():
                self.queue.all_tasks_done.wait(0.05)
        with self.lock:
            if self.closed:
                while not self._closed_done:
                    self._cond.wait()

    def close(self):
        """Writes what is queued, then stops the writer, waits for active readers, and closes the directories
        (releasing the lock); later saves are dropped."""
        with self.lock:
            if self.closed:
                while not self._closed_done:
                    self._cond.wait()
                return
            self.closed = True
        try:
            while self.thread.is_alive():
                try:
                    self.queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue
            self.thread.join()
            with self.lock:
                while self._reads > 0:
                    self._cond.wait()
            self._tidy()
            with self.lock:
                self._close_fds()
                self.arena = None
                self.keyfn = self.blocksfn = self.check = None
        finally:
            with self.lock:
                self._closed_done = True
                self._cond.notify_all()

    def stats(self, blocking=True):
        """A snapshot of the counters; nonblocking readers get the last one while the index is busy."""
        if not self.lock.acquire(blocking=blocking):
            return self.last_stats
        try:
            self.last_stats = dict(disk_entries=len(self.entries), disk_bytes=self.used,
                                   disk_budget_bytes=self.budget, disk_loads=self.loads,
                                   disk_prefix_loads=self.prefix_loads, disk_writes=self.writes,
                                   disk_write_drops=self.write_drops, disk_errors=self.errors,
                                   disk_evictions=self.evictions)
            return self.last_stats
        finally:
            self.lock.release()
