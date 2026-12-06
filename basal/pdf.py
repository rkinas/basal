"""PDF text for basal-navigate build (basal-engine[pdf]: pypdf, BSD-3-Clause, pure Python): the text of each page and the
outline, read in a child process within limits, so a hostile PDF (a decompression bomb, a page tree of millions of
pages, a content stream that never ends) cannot take the builder's memory or time.

  read(path) -> {"pages": [text of page 1, ...], "outline": [(page index, depth, title), ...], "unreadable": n}

PDFError (a ValueError) says what is wrong or which limit a file crossed, and the basal-navigate build option that
raises it (max_mb, max_pages, seconds) or that the limit is fixed there (max_chars, memory_mb). The limits (LIMITS;
each a keyword of read): max_mb (the file, checked before it is opened), max_pages, seconds (the whole file, wall
clock; the child's CPU time too), page_chars (the text kept of a page), max_chars (all the pages of a file), memory_mb
(the child's address space; Linux only, where the kernel enforces it). pypdf itself stops a stream that decompresses
past 75 MB: that page is counted unreadable and the others are read. An encrypted PDF is read when the empty password
opens it, else refused.
"""
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

INSTALL = 'PDF input needs the pdf extra: uv pip install "basal-engine[pdf]" (pypdf)'
LIMITS = {"max_mb": 100, "max_pages": 2000, "seconds": 300, "page_chars": 100_000, "max_chars": 10_000_000,
          "memory_mb": 2048}
OUTLINE = 10_000  # outline entries kept (titles cut at 200 characters, depth at most 6)

# The child: only the standard library and pypdf (no basal), started isolated (-I: no current folder, no PYTHON*
# variables such as PYTHONPATH, no user site), its answer one JSON object on stdout. A pypdf this process finds only
# through PYTHONPATH or the user site is not the child's: read() says so (_isolated) instead of the install line.
_CHILD = r'''
import json, logging, sys
a = json.loads(sys.argv[1])

def say(**kw):
    sys.stdout.write(json.dumps(kw))
    sys.stdout.flush()
    raise SystemExit(0)

try:
    import resource
except ImportError:
    resource = None
if resource is not None:
    try:
        cpu = int(a["seconds"]) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    except (ValueError, OSError, OverflowError):
        pass
    if sys.platform.startswith("linux"):
        try:
            m = int(a["memory_mb"]) * 2 ** 20
            resource.setrlimit(resource.RLIMIT_AS, (m, m))
        except (ValueError, OSError, OverflowError):
            pass
try:
    import pypdf
except ImportError:
    say(error="nopypdf")
logging.disable(logging.WARNING)  # pypdf's notes on malformed files: not the builder's output


def clean(t):
    """Lone surrogates (pypdf decodes a ToUnicode CMap's <D800> with surrogatepass) as U+FFFD, a pair as its character:
    the tree is written as UTF-8, which has no lone surrogate."""
    return t.encode("utf-16", "surrogatepass").decode("utf-16", "replace")

def outline(r):
    """(page index, depth, title) of the outline's entries in its order, by page (a nested list: the children of the
    entry before it; 6 levels, a["outline"] entries at most)."""
    out = []

    def walk(items, depth):
        for x in items:
            if len(out) >= a["outline"]:
                return
            if isinstance(x, list):
                if depth < 5:
                    walk(x, depth + 1)
                continue
            try:
                page = r.get_destination_page_number(x)
            except Exception:
                continue
            if isinstance(page, int) and page >= 0:
                out.append((page, depth, clean(str(x.title))[:200]))
    walk(r.outline, 0)
    return sorted(out, key=lambda e: e[0])  # (stable: an entry's order within its page is kept)

try:
    r = pypdf.PdfReader(a["path"], strict=False)
    if r.is_encrypted:
        try:
            ok = r.decrypt("")
        except Exception as e:  # (AES without the cryptography package)
            say(error="encrypted", why=f"{type(e).__name__}: {str(e)[:200]}")
        if not ok:
            say(error="encrypted")
    n = len(r.pages)
    if n > a["max_pages"]:
        say(error="pages", pages=n)
    texts, total, bad = [], 0, 0
    for i in range(n):
        try:
            t = r.pages[i].extract_text() or ""
        except MemoryError:
            raise
        except Exception:  # a page pypdf cannot read (a stream past its 75 MB, a broken one): no text, counted
            t, bad = "", bad + 1
        t = clean(t)[: a["page_chars"]]
        total += len(t)
        if total > a["max_chars"]:
            say(error="chars", page=i + 1)
        texts.append(t)
    try:
        toc = outline(r)
    except Exception:
        toc = []
    say(pages=texts, outline=toc, unreadable=bad)
except MemoryError:
    say(error="memory")
except Exception as e:
    say(error="unreadable", why=f"{type(e).__name__}: {str(e)[:200]}")
'''


class PDFError(ValueError):
    """A PDF that cannot be read, or one beyond a limit: the message names the file, and the option that raises the
    limit or that the limit is fixed."""


def available():
    """None when pypdf imports here (this process: its PYTHONPATH and user site too), else the install hint."""
    return None if importlib.util.find_spec("pypdf") is not None else INSTALL


def _isolated():
    """The child's "no pypdf": the install line, or, when this process has pypdf (found through PYTHONPATH or the user
    site, which the isolated child does not read), where it is and where the reader needs it."""
    spec = importlib.util.find_spec("pypdf")
    if spec is None:
        return INSTALL
    where = Path(spec.origin).parent.parent if spec.origin else "PYTHONPATH or the user site"
    return (f"the PDF reader runs isolated (python -I: no PYTHONPATH, no user site) and has no pypdf, which this "
            f"process finds in {where}; install it into {sys.prefix}: uv pip install \"basal-engine[pdf]\"")


def read(path, **limits):
    """The pages' text and the outline of the PDF at path, read in a child process within LIMITS (and the given
    ones) -> {"pages", "outline", "unreadable"}; PDFError with what is wrong."""
    unknown = set(limits) - set(LIMITS)
    if unknown:
        raise TypeError(f"unknown PDF limit(s): {', '.join(sorted(unknown))} (limits: {', '.join(LIMITS)})")
    lim = {**LIMITS, **{k: v for k, v in limits.items() if v is not None}}
    if available():
        raise PDFError(f"{path}: {INSTALL}")
    size = os.path.getsize(path)
    if size > lim["max_mb"] * 2 ** 20:
        raise PDFError(f"{path}: {size / 2 ** 20:.1f} MB, more than the {lim['max_mb']} MB a PDF may have "
                       "(--pdf-max-mb)")
    args = json.dumps({**lim, "outline": OUTLINE, "path": str(Path(path).resolve())})
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CHILD, args], capture_output=True, text=True,
                           errors="replace", timeout=lim["seconds"])  # (stdout is ASCII JSON; a crash's stderr any)
    except subprocess.TimeoutExpired:
        raise PDFError(f"{path}: not read in {lim['seconds']} s (--pdf-seconds)") from None
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = None
    if not isinstance(out, dict):
        code = p.returncode
        # (Windows has neither signal: a crash there is an exit code)
        why = ("its CPU time ran out" if code in (-getattr(signal, "SIGXCPU", 24), -getattr(signal, "SIGKILL", 9)) else
               f"the reader stopped (exit {code})")
        last = (p.stderr.strip().splitlines() or [""])[-1][:200]
        raise PDFError(f"{path}: {why}{': ' + last if last else ''}")
    error = out.get("error")
    if error is None:
        return {"pages": out["pages"], "outline": [tuple(x) for x in out["outline"]], "unreadable": out["unreadable"]}
    raise PDFError(f"{path}: " + {
        "nopypdf": _isolated(),
        "encrypted": "encrypted with a password: give an unencrypted copy" + (f" ({out['why']})" if out.get("why")
                                                                              else ""),
        "pages": f"{out.get('pages')} pages, more than the {lim['max_pages']} a PDF may have (--pdf-max-pages)",
        "chars": f"more than {lim['max_chars']:,} characters of text by page {out.get('page')} (a fixed limit: "
                 "split the PDF)",
        "memory": f"it needs more than the {lim['memory_mb']} MB of memory its reader may use (a fixed limit)",
        "unreadable": f"not a PDF pypdf can read ({out.get('why')})",
    }.get(error, error))
