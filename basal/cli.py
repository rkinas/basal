"""What the command-line tools share: counts that must be positive, the API key of a server started with
--api-keys (basal-run, basal-loadtest and basal-calibrate --url send it as "Authorization: Bearer <key>"), and the
start-up warning about basal 2.x installed next to basal-engine."""
import argparse
import os
import sys
from importlib import metadata

API_KEY_ENV = "BASAL_API_KEY"
OLD_DIST, DIST = "basal", "basal-engine"  # the distribution up to 2.x, and from 3.0 (the import name is basal in both)


def mixed_install():
    """The version of basal 2.x's distribution when it is installed next to basal-engine, else None. Both hold basal/:
    installed over 2.x, uv and pip keep both and let them share the files, and uninstalling basal later deletes the
    files basal-engine needs. A few metadata reads, no walk of the files; a distribution named basal that does not
    hold basal/ (PyPI's basal is an unrelated package) does not count."""
    try:
        old = metadata.distribution(OLD_DIST)
        metadata.distribution(DIST)
    except metadata.PackageNotFoundError:
        return None
    top = (old.read_text("top_level.txt") or "").split()
    if "basal" in top or any(str(f).replace("\\", "/").startswith("basal/") for f in old.files or []):
        return old.version
    return None


WARNED_ENV = "BASAL_MIXED_INSTALL_WARNED"  # set once warned: the replicas basal-router starts do not say it again


def warn_mixed_install(out=None):
    """basal-serve, basal-router and basal-calibrate: one line at start when basal 2.x is installed next to
    basal-engine (not on import basal: a library user is not told)."""
    if os.environ.get(WARNED_ENV):
        return
    old = mixed_install()
    if old:
        print(f"basal: warning: basal {old} is also installed and shares basal/ with basal-engine: run `pip uninstall "
              "basal basal-engine` (uv: `uv pip uninstall basal basal-engine`) and then reinstall basal-engine",
              file=out or sys.stderr, flush=True)
        os.environ[WARNED_ENV] = "1"


def positive(s):
    """An argparse type: an integer >= 1 (a count of 0 would wait for ever or divide by zero)."""
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError(f"{s}: must be at least 1")
    return v


def non_negative(s):
    """An argparse type: an integer >= 0 (a negative count failed after the model had downloaded)."""
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError(f"{s}: must be 0 or more")
    return v


def add_api_key(ap):
    ap.add_argument("--api-key", dest="api_key", default=os.environ.get(API_KEY_ENV),
                    help="the API key of a basal-serve started with --api-keys, sent as \"Authorization: Bearer <key>\" "
                         f"(default: ${API_KEY_ENV}, which keeps the key out of the process list)")
    return ap


def headers(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def pool(concurrency):
    """httpx connection limits for `concurrency` requests in flight: httpx's default pool holds 100 connections, so a
    client sending more at once measured (basal-loadtest) or ran (basal-run, basal-calibrate --url) at 100; the
    defaults (100, 20 kept alive) where they suffice."""
    import httpx
    n = int(concurrency or 1)
    return httpx.Limits(max_connections=max(100, n), max_keepalive_connections=max(20, n))


def refused(url, status, api_key):
    """The message for a request the server refused for its key (HTTP 401 / 403), else None."""
    if status not in (401, 403):
        return None
    why = ("the API key was refused" if api_key else
           f"the server needs an API key: give --api-key KEY or set {API_KEY_ENV}")
    return f"{url}: HTTP {status}: {why}"
