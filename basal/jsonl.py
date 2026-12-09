"""JSONL as JSON writes it: one record per "\n"-terminated line, read and written the same way by every CLI.

- records(path): each line with text as (its line number, its record); a line that is not JSON (or, with
  objects=True, not a JSON object) is a JSONLError "<file>:<line>: ...", the place a person can open.
- dumps(obj): the JSON of a record, refusing NaN and infinities (allow_nan=False: they are not JSON, and other
  readers refuse the tokens json.dumps would write), with the place of the first one in the message.
- write(path, records) / write_json(path, obj): the whole file or nothing: written into a temp file next to it and
  renamed over it at the end, so an error or a kill midway leaves the old file (or none) and never half of one.
"""
import contextlib
import json
import math
import os
import secrets
import shutil
import stat
from pathlib import Path

from .textio import open_text, read_text


class JSONLError(ValueError):
    """A line that is not JSON, or a record that cannot be written as JSON; the message names the file and the line
    (a ValueError, as the readers raised before)."""


def read_lines(path):
    """The lines of a JSONL file, split at "\n" only (a "\r" before it is dropped; no empty last line). The file is
    UTF-8 with or without a BOM, or UTF-16 with its BOM (textio.open_text).

    str.splitlines also splits at U+2028, U+2029 and U+0085, which json.dumps(..., ensure_ascii=False) leaves
    unescaped inside strings (text pasted from a word processor or a PDF), and so cut a valid line in two."""
    out = [x[:-1] if x.endswith("\r") else x for x in read_text(path).split("\n")]
    if out and not out[-1]:
        out.pop()
    return out


def loads(line, where, objects=False):
    """The record of one line (its "\n" or "\r\n" included or not); JSONLError "<where>: not JSON (<why> at column
    <n>)", and with objects=True also "<where>: a line must be a JSON object, not <type>"."""
    line = line[:-1] if line.endswith("\n") else line  # (else json counts the column on a second line)
    line = line[:-1] if line.endswith("\r") else line
    try:
        rec = json.loads(line)
    except json.JSONDecodeError as e:  # its messages that end in "at" ("Unterminated string starting at") take the column
        at = f"{e.msg} column {e.colno}" if e.msg.endswith(" at") else f"{e.msg} at column {e.colno}"
        raise JSONLError(f"{where}: not JSON ({at})") from None
    except ValueError as e:  # e.g. Python's integer string digit limit (4,300 digits)
        raise JSONLError(f"{where}: not JSON ({e})") from None
    except RecursionError:
        raise JSONLError(f"{where}: not JSON (nested too deep)") from None
    if objects and not isinstance(rec, dict):
        raise JSONLError(f"{where}: a line must be a JSON object, not {type(rec).__name__}")
    return rec


def records(path, objects=False):
    """(line number, record) of each line with text, in order, read as they go (a pipe or a FIFO too); the lines and
    their numbers are those of read_lines. A line that is not JSON raises JSONLError "<path>:<line>: ..."."""
    with open_text(path) as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                yield n, loads(line, f"{path}:{n}", objects)


def _nonfinite(obj, at=""):
    """Where the first NaN or infinity of obj is ('["p"][1]'), None when it has none."""
    if isinstance(obj, float):
        return None if math.isfinite(obj) else at or "the value"
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    else:
        return None
    for k, v in items:
        found = _nonfinite(v, f"{at}[{json.dumps(k, ensure_ascii=False)}]")
        if found:
            return found
    return None


def dumps(obj, **kw):
    """json.dumps(obj) without NaN and infinities (ensure_ascii=False unless given): a ValueError that says where the
    first one is ("a NaN or an infinity at [\"p\"][1]"); other keywords as json.dumps's."""
    kw.setdefault("ensure_ascii", False)
    try:
        return json.dumps(obj, allow_nan=False, **kw)
    except ValueError as e:
        at = _nonfinite(obj)
        if at is None:
            raise
        raise ValueError(f"a NaN or an infinity at {at}: JSON has no value for it") from e


def finite(obj):
    """obj with every NaN and infinity as None (null), for records where a missing number is a NaN (a readout without
    a probability) and a reader treats null as it treats the NaN."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def _new_file_mode(directory):
    """The mode a new file gets in directory under this process's umask (0644 under 022), read from a file made
    there and removed: os.umask would set the process-wide mask to read it, under other threads' feet."""
    probe = Path(directory) / f".mode.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    os.close(os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    try:
        return stat.S_IMODE(os.stat(probe).st_mode)
    finally:
        probe.unlink()


@contextlib.contextmanager
def atomic(path):
    """A text file (UTF-8, "\n" line ends) that replaces `path` whole when the block ends: written into a temp file
    in the same directory, flushed to disk and renamed over it; an error (or a kill) midway leaves `path` as it was.
    A symbolic link is followed (its target is replaced); the mode of a file it replaces is kept. A path that is not
    a regular file (a FIFO) is written directly, and so is one under /dev/ or /proc/ (/dev/stdout, /dev/fd/3): a
    shell's `> file` makes /dev/stdout a regular file, but a temp file cannot go next to it (/dev/fd/ on macOS) and
    renaming over its real path (Linux) would replace a file the shell may append to (`>>`). Those are opened for
    appending, so they keep what the shell's redirection put there."""
    path = Path(path)
    device = str(path).startswith(("/dev/", "/proc/"))
    if device or (path.exists() and not path.is_file()):
        with open(path, "a" if device else "w", encoding="utf-8", newline="\n") as f:
            yield f
        return
    real = Path(os.path.realpath(path))
    tmp = real.with_name(f".{real.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        # the temp file holds the new contents: private (0600) and our own (O_EXCL) from its creation, whatever the
        # umask; it gets its final mode only once they are written
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o600)
        with open(fd, "w", encoding="utf-8", newline="\n", closefd=True) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        if real.exists():
            shutil.copymode(real, tmp)
        else:
            os.chmod(tmp, _new_file_mode(real.parent))
        os.replace(tmp, real)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def write(path, recs, **kw):
    """recs (any iterable) as JSONL at path, one dumps line each, the file whole or not at all (atomic). A record with
    a NaN or an infinity raises JSONLError "<path>: record <n>: ..." and leaves path as it was."""
    with atomic(path) as f:
        for n, rec in enumerate(recs, 1):
            try:
                f.write(dumps(rec, **kw) + "\n")
            except ValueError as e:
                raise JSONLError(f"{path}: record {n}: {e}") from None


def write_json(path, obj, **kw):
    """One JSON document (dumps(obj, **kw), then "\n") at path, whole or not at all (atomic); a NaN, infinity or
    unencodable string raises JSONLError "<path>: ..." and leaves path as it was."""
    try:
        text = dumps(obj, **kw)
        text.encode("utf-8")
    except ValueError as e:
        raise JSONLError(f"{path}: {e}") from None
    with atomic(path) as f:
        f.write(text + "\n")
