"""Exact local artifact identities used in calibration and serving manifests."""
from functools import lru_cache
import hashlib
import os


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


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
    identity = _identity(os.stat(path))
    digest = _digest(path, identity)
    if _identity(os.stat(path)) != identity:
        raise OSError(f"model file changed while resolving identity: {path}")
    return identity[2], digest
