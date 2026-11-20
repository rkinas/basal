"""Exact local artifact identities used in calibration and serving manifests."""
from functools import lru_cache
import hashlib
import os


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _path_identity(path):
    # On Windows stat(path) and fstat(fd) can expose different metadata for the same file.
    # Reopen the name for the final check so a replacement is detected even if the old handle survived.
    if os.name == "nt":
        with open(path, "rb") as f:
            return _identity(os.fstat(f.fileno()))
    return _identity(os.stat(path))


@lru_cache(maxsize=2048)
def _digest(path, identity):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if _identity(os.fstat(f.fileno())) != identity:
            raise OSError(f"model file changed before hashing: {path}")
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        if _identity(os.fstat(f.fileno())) != identity:
            raise OSError(f"model file changed during hashing: {path}")
    return h.hexdigest()


def verified_file(path):
    path = os.path.realpath(path)
    identity = _path_identity(path)
    digest = _digest(path, identity)
    if _path_identity(path) != identity:
        raise OSError(f"model file changed while resolving identity: {path}")
    return identity[2], digest
