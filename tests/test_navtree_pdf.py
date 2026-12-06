"""basal-navigate build with PDF documents (basal-engine[pdf], pypdf): each PDF page is a navigate page ("<file>/p<n>") under
its outline headings, its text the page's passages, the PDF a topic with --group-dirs; the text is read in a child
process within limits, so a hostile PDF (too large, a page tree claiming a billion pages, too many pages, too much
text, content that decompresses to gigabytes) is refused within them; encrypted and broken files are refused with
their reason; without the extra a PDF says what to install."""
import json
import re
import subprocess
import sys
import time
import zlib

import pytest

pytest.importorskip("pypdf")

from basal import navtree  # noqa: E402
from basal import pdf as P  # noqa: E402
from basal.navigate import Navigator, Tree, main  # noqa: E402
from tests.pdfs import make_pdf  # noqa: E402
from tests.test_navigate import Client  # noqa: E402

MANUAL = [["Printer manual", "", "Install the driver first.", "Then connect the cable."], [],
          ["Fees", "", "A repair costs 30 EUR.", "", "Warranty is two years."]]
OUTLINE = [("Setup", 0, None), ("Money", 2, None), ("Repairs", 2, "Money")]


def manual(tmp_path, name="manual.pdf"):
    return make_pdf(tmp_path / name, MANUAL, OUTLINE)


def test_read_gives_each_page_and_the_outline(tmp_path):
    r = P.read(manual(tmp_path))
    assert r["pages"][0].splitlines() == ["Printer manual", "Install the driver first.", "Then connect the cable."]
    assert r["pages"][1] == "" and "A repair costs 30 EUR." in r["pages"][2]
    assert r["outline"] == [(0, 0, "Setup"), (2, 0, "Money"), (2, 1, "Repairs")] and r["unreadable"] == 0


def test_pdf_pages_are_navigate_pages(tmp_path, capsys):
    nodes = {n["id"]: n for n in navtree.build([manual(tmp_path)])}
    assert [i for i, n in nodes.items() if n["kind"] == "page"] == ["manual/p1", "manual/p3"]  # p2 has no text
    assert "1 of 3 pages without text (scanned pages need OCR first)" in capsys.readouterr().err
    p1, p3 = nodes["manual/p1"], nodes["manual/p3"]
    assert p1["title"] == "manual (p. 1)" and p1["parent"] is None
    assert p1["text"] == "manual (p. 1): Setup. Printer manual Install the driver first. Then connect the cable."
    assert p3["text"].startswith("manual (p. 3): Money; Repairs. Fees A repair costs 30 EUR.")
    assert nodes["manual/p3#1"] == {"id": "manual/p3#1", "parent": "manual/p3", "kind": "passage",
                                    "text": "Fees A repair costs 30 EUR. Warranty is two years.",
                                    "path": "Money > Repairs"}


def test_with_group_dirs_a_pdf_is_the_topic_of_its_pages_next_to_folders(tmp_path):
    docs = tmp_path / "docs"
    (docs / "guides").mkdir(parents=True)
    (docs / "guides" / "start.md").write_text("# Start\n\nRead the manual.\n", encoding="utf-8")
    manual(docs, "manual.pdf")
    nodes = {n["id"]: n for n in navtree.build([str(docs)], group_dirs=True)}
    assert nodes["dir:manual"]["text"] == "Document manual: Setup; Money" and nodes["manual/p3"]["parent"] == "dir:manual"
    assert nodes["dir:guides"]["text"] == "Folder guides: Start" and nodes["guides/start"]["parent"] == "dir:guides"


def test_a_search_reaches_a_pdf_passage(tmp_path):
    out = tmp_path / "tree.jsonl"
    main(["build", str(manual(tmp_path)), "-o", str(out)])
    nav = Navigator(Client(lambda t: 1 + 9 * ("repair" in t.lower())), Tree.load(out), levels=[{"keep": 1}],
                    final={"top": 2})
    hits = nav.search("How much does a repair cost?", k=1)["passages"]
    assert hits[0]["id"] == "manual/p3#1"


def refused(path, match, **limits):
    t = time.perf_counter()
    with pytest.raises(P.PDFError, match=match) as e:
        P.read(path, **limits)
    assert str(path) in str(e.value)
    return time.perf_counter() - t


def test_a_file_over_max_mb_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    p = manual(tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("the reader must not start"))
    refused(p, r"MB, more than the 0.001 MB a PDF may have \(--pdf-max-mb\)", max_mb=0.001)


def test_thousands_of_cheap_pages_are_refused_before_any_is_read(tmp_path):
    """3,000 blank pages (a small file; pypdf counts the page tree's real pages, not its /Count): over the default
    2,000, refused at once."""
    from pypdf import PdfWriter
    w = PdfWriter()
    for _ in range(3000):
        w.add_blank_page(10, 10)
    p = tmp_path / "many.pdf"
    with open(p, "wb") as f:
        w.write(f)
    assert p.stat().st_size < 2 ** 20
    assert refused(p, r"3000 pages, more than the 2000 a PDF may have \(--pdf-max-pages\)") < 30


def test_more_pages_than_max_pages_and_more_text_than_max_chars_are_refused(tmp_path):
    p = make_pdf(tmp_path / "long.pdf", [[f"Page {i} text."] for i in range(12)])
    refused(p, r"12 pages, more than the 10 a PDF may have", max_pages=10)
    refused(p, r"more than 50 characters of text by page 5", max_chars=50)
    assert P.read(p, page_chars=4)["pages"][:2] == ["Page", "Page"]  # a page's text is cut, the file read


@pytest.mark.parametrize("answer, message", [
    ('{"error": "chars", "page": 5}', r"more than 10,000,000 characters of text by page 5 \(a fixed limit: split the "
                                      r"PDF\)$"),
    ('{"error": "memory"}', r"it needs more than the 2048 MB of memory its reader may use \(a fixed limit\)$")])
def test_a_limit_without_an_option_says_it_is_fixed(tmp_path, monkeypatch, answer, message):
    """basal-navigate build has --pdf-max-mb, --pdf-max-pages and --pdf-seconds; the text and memory limits have no
    option, and their messages say so instead of leaving the reader to look for one."""
    p = manual(tmp_path)
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, answer, ""))
    refused(p, message)


def heavy(tmp_path, pages=6, mb=10):
    """`pages` pages, each one Flate stream of `mb` MB of text operators (BT (a) Tj ET, half a million of them):
    under pypdf's 75 MB a stream, 25 KB a page on disk, about 2 s and 350 MB of objects a page to extract."""
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, StreamObject
    w = PdfWriter()
    font = w._add_object(DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                           NameObject("/Subtype"): NameObject("/Type1"),
                                           NameObject("/BaseFont"): NameObject("/Helvetica")}))
    op = b"BT /F1 9 Tf (a) Tj ET\n"
    body = zlib.compress(op * (mb * 2 ** 20 // len(op)), 9)
    for _ in range(pages):
        page = w.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        s = StreamObject()
        s._data = body
        s[NameObject("/Filter")] = NameObject("/FlateDecode")
        page[NameObject("/Contents")] = w._add_object(s)
    path = tmp_path / "heavy.pdf"
    with open(path, "wb") as f:
        w.write(f)
    return path


def test_content_that_takes_long_to_extract_is_refused_within_its_time(tmp_path):
    p = heavy(tmp_path)  # about 12 s of extraction
    assert p.stat().st_size < 2 ** 20  # a small file
    took = refused(p, r"not read in 3 s \(--pdf-seconds\)|its CPU time ran out", seconds=3)
    assert took < 10  # the reader is stopped at its limit, not when it is done


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the address-space limit is enforced on Linux")
def test_content_that_needs_more_memory_than_its_limit_is_not_given_it(tmp_path):
    """A page that needs about 350 MB of objects, read with 250 MB: the file is refused, or that page is given up
    (pypdf turns some MemoryErrors into a failed page); either way the reader stays within its memory."""
    p = heavy(tmp_path, pages=1)
    try:
        r = P.read(p, memory_mb=250, seconds=600)
    except P.PDFError as e:
        assert re.search(r"more than the 250 MB of memory|the reader stopped", str(e)), str(e)
    else:
        assert r["unreadable"] == 1 and r["pages"] == [""]


def test_a_stream_past_pypdfs_limit_leaves_its_page_unreadable_and_the_others_read(tmp_path):
    p = make_pdf(tmp_path / "bomb.pdf", [["x"], ["Second page."]], bomb_page=0)
    t = time.perf_counter()
    r = P.read(p)
    assert r["unreadable"] == 1 and r["pages"] == ["", "Second page."] and time.perf_counter() - t < 30


def test_encrypted_and_broken_files(tmp_path):
    secret = make_pdf(tmp_path / "secret.pdf", MANUAL, user_password="u", owner_password="o")
    refused(secret, r"encrypted with a password: give an unencrypted copy")
    owner_only = make_pdf(tmp_path / "owner.pdf", MANUAL, user_password="", owner_password="o")
    assert "A repair costs 30 EUR." in P.read(owner_only)["pages"][2]  # the empty password opens it
    (tmp_path / "fake.pdf").write_bytes(b"<html>not a pdf</html>")
    refused(tmp_path / "fake.pdf", r"not a PDF pypdf can read \(")


@pytest.mark.parametrize("code, why", [(-9, "its CPU time ran out"), (3221225477, r"the reader stopped \(exit "
                                                                           r"3221225477\)")])
def test_a_reader_that_dies_without_an_answer_is_named_on_windows_too(tmp_path, monkeypatch, code, why):
    """A reader child killed or crashed (no JSON on its stdout) is a PDFError that names the file, also where the
    signal module has no SIGKILL or SIGXCPU (Windows; there a crash is an exit code such as 0xC0000005): reading
    signal.SIGKILL raised AttributeError there."""
    p = manual(tmp_path)
    monkeypatch.setattr(P, "signal", type(sys)("signal"))  # (Windows' has neither name)
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], code, "", "boom\n"))
    refused(p, rf"manual\.pdf: {why}: boom$")


def test_without_the_extra_a_pdf_says_what_to_install(tmp_path, monkeypatch):
    p = manual(tmp_path)
    monkeypatch.setattr(P.importlib.util, "find_spec", lambda name: None)
    refused(p, re.escape('PDF input needs the pdf extra: uv pip install "basal-engine[pdf]" (pypdf)'))
    out = tmp_path / "tree.jsonl"
    with pytest.raises(SystemExit, match=r'^basal-navigate build: .*manual.pdf: PDF input needs the pdf extra'):
        main(["build", str(p), "-o", str(out)])
    assert not out.exists()


def test_a_pypdf_the_isolated_reader_does_not_see_is_named_not_the_install_line(tmp_path, monkeypatch):
    """pypdf found here only through PYTHONPATH or the user site: the reader child (python -I) answers "no pypdf",
    and the message says where this process found it and where the reader needs it, not "install the extra"."""
    p = manual(tmp_path)
    monkeypatch.setattr(P.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, '{"error": "nopypdf"}',
                                                                                          ""))
    import pypdf
    with pytest.raises(P.PDFError, match=r"manual\.pdf: the PDF reader runs isolated \(python -I: no PYTHONPATH, no "
                                         r"user site\) and has no pypdf, which this process finds in ") as e:
        P.read(p)
    assert str(P.Path(pypdf.__file__).parent.parent) in str(e.value) and sys.prefix in str(e.value)
    assert "PDF input needs the pdf extra" not in str(e.value)


def test_the_cli_takes_the_limits(tmp_path):
    p = make_pdf(tmp_path / "long.pdf", [[f"Page {i}."] for i in range(3)])
    out = tmp_path / "tree.jsonl"
    with pytest.raises(SystemExit, match=r"3 pages, more than the 2 a PDF may have \(--pdf-max-pages\)"):
        main(["build", str(p), "-o", str(out), "--pdf-max-pages", "2"])
    with pytest.raises(SystemExit, match=r"--pdf-max-mb"):
        main(["build", str(p), "-o", str(out), "--pdf-max-mb", "0.0001"])
    assert not out.exists()
    main(["build", str(p), "-o", str(out), "--pdf-max-pages", "3", "--pdf-seconds", "60"])
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()][:2] == ["long/p1", "long/p1#1"]


def test_an_unknown_limit_is_refused(tmp_path):
    with pytest.raises(TypeError, match="unknown PDF limit"):
        P.read(manual(tmp_path), max_pagez=3)


def test_a_lone_surrogate_in_a_pdfs_text_is_read_as_a_replacement_character(tmp_path):
    """pypdf decodes a ToUnicode CMap with surrogatepass, so <41> <D800> gives a lone U+D800 in the page text (and in
    an outline title), which UTF-8 cannot hold: the build stopped with a traceback naming the tree's record 1 and
    wrote nothing. The reader gives U+FFFD for it; a surrogate pair stays its character."""
    cmap = {f"{ord(c):02X}": f"{ord(c):04X}" for c in "Helo wrd.Scnthi"}
    p = make_pdf(tmp_path / "odd.pdf", [["Hello A world P.", "", "Second sentence here."]],
                 to_unicode={**cmap, "41": "D800", "50": "D83DDE00"})  # (A: a lone surrogate, P: a pair)
    r = P.read(p)
    assert r["pages"][0].splitlines() == ["Hello � world \U0001f600.", "Second sentence here."]
    out = tmp_path / "tree.jsonl"
    main(["build", str(p), "-o", str(out)])
    assert "Hello � world \U0001f600." in out.read_text(encoding="utf-8")


def test_a_text_the_tree_file_cannot_hold_stops_the_build_with_a_message(tmp_path):
    """A JSONL document whose text is "\\ud800" (valid JSON, not valid UTF-8): a SystemExit naming the tree file, not
    a traceback; the tree that was there is left."""
    docs = tmp_path / "docs.jsonl"
    docs.write_text(json.dumps({"id": "a", "text": "x \ud800 y"}) + "\n", encoding="utf-8")
    out = tmp_path / "tree.jsonl"
    out.write_text("old\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"^basal-navigate build: .*tree\.jsonl: record \d+: .*surrogates not allowed"):
        main(["build", str(docs), "-o", str(out)])
    assert out.read_text(encoding="utf-8") == "old\n"


def test_a_reader_whose_message_is_not_in_the_locales_encoding_is_named_not_a_traceback(tmp_path, monkeypatch):
    """The reader child's output was decoded strictly with the locale's codec: a crash message in another encoding
    (the child, started with -I, ignores PYTHONUTF8 / PYTHONIOENCODING the parent may have) raised UnicodeDecodeError
    instead of a PDFError; undecodable bytes read as replacement characters."""
    p = manual(tmp_path)
    monkeypatch.setattr(P, "_CHILD", "import sys; sys.stderr.buffer.write(b'Fehler: \\xff\\xfe\\n'); sys.exit(1)")
    with pytest.raises(P.PDFError, match=r"manual\.pdf: the reader stopped \(exit 1\): Fehler: ��$"):
        P.read(p)
