"""The release's public text is final (the release workflow, on the tag; not normal CI, which runs while the date is
still to be filled in):

  python scripts/check_release_text.py          (this tree)
  python scripts/check_release_text.py ROOT     (another tree)

README.md (PyPI's description of basal-engine), the top section of docs/WHATS_NEW.md and the release notes of this
version (docs/RELEASE_NOTES_<x_y_z>.md, when there are any) hold no "[[" placeholder such as [[DAY]]; the top section
of WHATS_NEW is this version's (basal/__init__.py) and says "Released <day> <month> <year>"; basal/server.py's
RELEASE_DATE (GET /v1/models) is that date, and every "Released <date>" of the release notes names it too. No line
of the public docs (README.md, docs/**/*.md, clients/*/README.md) outside code is a lone upper-case word, such as a
RESULTS left where a table was to go; normal CI checks this one too (tests/test_check_release_text.py), as it is never
right. The files are read as text, nothing is imported. Standard library only."""
import datetime
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
RELEASED = re.compile(rf"\bReleased (\d{{1,2}}) ({'|'.join(MONTHS)}) (\d{{4}})\b")
DOCS = ("README.md", "docs/**/*.md", "clients/*/README.md")
BARE = re.compile(r"[A-Z][A-Z0-9_]{2,}")


def version(root=ROOT):
    """basal/__init__.py's __version__, None without one."""
    m = re.search(r'^__version__ = "([^"]+)"$', (root / "basal" / "__init__.py").read_text(encoding="utf-8"), re.M)
    return m and m[1]


def release_date(root=ROOT):
    """basal/server.py's RELEASE_DATE as written, None without one."""
    m = re.search(r'^RELEASE_DATE = "([^"]*)"', (root / "basal" / "server.py").read_text(encoding="utf-8"), re.M)
    return m and m[1]


def top_section(root=ROOT):
    """docs/WHATS_NEW.md up to its second top-level heading: the section of the release being made."""
    text = (root / "docs" / "WHATS_NEW.md").read_text(encoding="utf-8")
    end = re.search(r"^# ", text[1:], re.M)
    return text if end is None else text[:end.start() + 1]


def iso(match):
    """A RELEASED match as YYYY-MM-DD (a day the month does not have: as written, with a note)."""
    day, month, year = match.groups()
    try:
        return datetime.date(int(year), MONTHS.index(month) + 1, int(day)).isoformat()
    except ValueError:
        return f"{day} {month} {year} (no such day)"


def placeholder(name, text):
    """The first "[[" placeholder of a text as a message, None without one."""
    at = text.find("[[")
    if at < 0:
        return None
    return f"{name}, line {text.count(chr(10), 0, at) + 1}: a placeholder is left: {text[at:].splitlines()[0][:60]}"


def bare_placeholders(root=ROOT):
    """Each line of the public docs (DOCS) that is one upper-case word and nothing else, outside fenced code -> a
    message: a placeholder such as RESULTS, left where a table or numbers were to go."""
    root = Path(root)
    out = []
    for path in sorted({p for pattern in DOCS for p in root.glob(pattern) if p.is_file()}):
        fence = None
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            mark = line.lstrip()[:3]
            if mark in ("```", "~~~"):
                fence = None if fence == mark else (fence or mark)
            elif fence is None and BARE.fullmatch(line.strip()):
                out.append(f"{path.relative_to(root).as_posix()}, line {n}: a placeholder is left: {line.strip()}")
    return out


def problems(root=ROOT):
    """What keeps the tree at root from being released as it is -> messages ([] = none)."""
    root = Path(root)
    want = version(root)
    notes = root / "docs" / f"RELEASE_NOTES_{(want or '').replace('.', '_')}.md"
    top = top_section(root)
    texts = {"README.md": (root / "README.md").read_text(encoding="utf-8"), "docs/WHATS_NEW.md (top section)": top}
    if want and notes.is_file():
        texts[f"docs/{notes.name}"] = notes.read_text(encoding="utf-8")
    out = [m for m in (placeholder(name, text) for name, text in texts.items()) if m] + bare_placeholders(root)
    head = re.match(r"# What is new in basal (\S+)\n", top)
    if not head or head[1] != want:
        out.append(f"docs/WHATS_NEW.md: the top section is for {head[1] if head else None}, basal/__init__.py has "
                   f"{want}")
    date = RELEASED.search(top)
    if not date:
        out.append("docs/WHATS_NEW.md: the top section has no \"Released <day> <month> <year>\"")
        return out
    released = iso(date)
    if release_date(root) != released:
        out.append(f"basal/server.py: RELEASE_DATE is {release_date(root)}, docs/WHATS_NEW.md says {released}")
    if want and re.fullmatch(r"\d{4}-\d{2}-\d{2}", released):
        readme_re = re.compile(rf"\b{re.escape(want)}(?: was released)? on (\d{{1,2}}) ({'|'.join(MONTHS)}) (\d{{4}})\b")
        for m in readme_re.finditer(texts["README.md"]):
            if iso(m) != released:
                out.append(f"README.md: {want} on {iso(m)}, docs/WHATS_NEW.md says {released}")
        for m in RELEASED.finditer(texts["README.md"]):
            if iso(m) != released:
                out.append(f"README.md: released {iso(m)}, docs/WHATS_NEW.md says {released}")
    if f"docs/{notes.name}" in texts:
        note_dates = list(RELEASED.finditer(texts[f"docs/{notes.name}"]))
        if not note_dates:
            out.append(f"docs/{notes.name}: no \"Released <day> <month> <year>\"")
        else:
            out += [f"docs/{notes.name}: released {iso(m)}, docs/WHATS_NEW.md says {released}"
                    for m in note_dates if iso(m) != released]
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) > 1 or any(a.startswith("-") for a in argv):
        raise SystemExit(__doc__)
    found = problems(Path(argv[0]) if argv else ROOT)
    for p in found:
        print(p)
    if not found:
        print("release text: ok")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
