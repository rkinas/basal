"""Trees for basal-navigate (experimental, 2.5): documents -> pages -> passages, optionally sections under long
pages, folders as topics, or topics found by k-means (basal-engine[navigate]: scikit-learn).

  build(["docs/"], split_long=60)        -> the nodes, for basal.navigate.Tree (basal-navigate build writes them)
  cluster(texts, 100, embed=None)        -> topic assignments (recursive with max_children)

Documents: Markdown (# headings; paragraphs, list items and table rows are passages), HTML (h1-h6 headings; p, li, tr,
dt, dd, pre, blockquote are passages), plain text (blank-line paragraphs), JSONL ({"id"?, "title"?, "text" |
"markdown" | "html", "group"?} per line) and PDF (basal-engine[pdf]: a page per PDF page with text, under the outline's
headings; read within the limits of basal/pdf.py). A page's description is its title and its top headings; a passage keeps its
heading path. Passages longer than max_chars are split at sentence ends, and a sentence longer than max_chars at
whitespace (3.0.5); with min_chars, short neighbours under one heading are merged. Text documents are read as UTF-8
with or without a BOM, or UTF-16 with its BOM; bytes that are not are read as U+FFFD, and the file is named on stderr.
A cluster is described without generation: its most central titles and its top terms.
"""
import html.parser
import io
import re
import sys
from pathlib import Path

from .derive import same_destination
from .jsonl import records

SUFFIXES = {".md": "markdown", ".markdown": "markdown", ".html": "html", ".htm": "html", ".txt": "text",
            ".jsonl": "jsonl", ".pdf": "pdf"}
PAGE_CHARS = 300
CENTRAL, TERMS = 6, 6
DESCRIBE = {"en": ("Pages such as: {titles}. Key terms: {terms}.", "Folder {name}: {titles}", "Document {name}: {titles}"),
            "pl": ("Strony takie jak: {titles}. Kluczowe słowa: {terms}.", "Folder {name}: {titles}",
                   "Dokument {name}: {titles}")}
STOP_PL = ("a", "aby", "albo", "ale", "bez", "być", "był", "była", "było", "były", "bo", "co", "czy", "dla", "do", "gdy",
           "go", "i", "ich", "jak", "jako", "jest", "jego", "jej", "już", "lub", "ma", "może", "na", "nad", "nie", "o",
           "od", "oraz", "po", "pod", "przez", "przy", "się", "są", "ta", "tak", "te", "tego", "też", "to", "tu", "w",
           "we", "z", "za", "ze", "że")  # key terms of a topic: not these
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")  # (the closing #s and spaces are cut by heading(): no backtracking)
ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
ABBREV = {"np", "itd", "itp", "tzw", "ul", "nr", "sp", "o.o", "tj", "ok", "godz", "pkt", "art", "ust", "zł", "e.g",
          "i.e", "etc", "mr", "mrs", "dr", "prof", "inc", "ltd", "co", "no", "vs", "st", "jr", "fig", "al"}
# A match starts where a run of sentence punctuation starts. Tried inside a run, it rescanned the rest of the run
# from every position (quadratic in a long run), and it never matches there when it does not at the run's start.
SENT_END = re.compile(r"(?<![.!?…])[.!?…]+[\"”»)\]]*\s+(?=[\"„«(\[]?[A-ZĄĆĘŁŃÓŚŹŻ0-9])")
WORD_BEFORE = re.compile(r"[.!?…]*(\w[\w.]*)")  # matched on the reversed text before a sentence end


def units(text, unit="sentence"):
    """The text's units as (start, end) character spans, whitespace trimmed: lines, paragraphs (blank-line separated) or
    sentences (sentence ends, blank lines and line breaks before a capital, digit or bullet; common abbreviations and
    single letters do not end a sentence)."""
    if unit not in ("sentence", "line", "paragraph"):
        raise ValueError('unit must be "sentence", "line" or "paragraph"')
    if unit == "line":
        cuts = [m.end() for m in re.finditer(r"\n", text)]
    elif unit == "paragraph":
        cuts = [m.end() for m in re.finditer(r"\r?\n[ \t]*\r?\n", text)]
    else:
        cuts, prev = [], 0
        for m in SENT_END.finditer(text):
            # The word before the sentence end: the window starts after the previous match (no word spans its
            # whitespace) and is read backwards from the end, so every character is scanned once (O(n) per document).
            word = WORD_BEFORE.match(text[prev:m.start() + 1][::-1])
            prev = m.end()
            w = word.group(1)[::-1].lower() if word else ""
            if m.group(0)[0] == "." and (w in ABBREV or len(w) == 1 and w.isalpha()):
                continue
            cuts.append(m.end())
        cuts += [m.end() for m in re.finditer(r"\r?\n[ \t]*\r?\n|\r?\n(?=[ \t]*[A-ZĄĆĘŁŃÓŚŹŻ0-9•\-*–])", text)]
    out, s = [], 0
    for c in sorted(set(cuts)) + [len(text)]:
        a, b = s, c
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b))
        s = c
    return out


def _clean(s):
    return re.sub(r"\s+", " ", s).strip()


def heading(m):
    """A HEADING match -> (level, text): the text without its closing #s and the spaces around them, in time linear in
    the line (the lazy group of the pattern before 3.0.5 took seconds on a line of a few thousand spaces). The #s close
    the heading only after a space or a tab, or as its whole text (CommonMark): "Intro to C#" keeps its #."""
    text = m.group(2).rstrip()
    bare = text.rstrip("#")
    if not bare or bare[-1] in " \t":
        text = bare
    return len(m.group(1)), _clean(text)


def parse_markdown(text, keep_h1=False):
    """(title or None, [(heading path, passage text)]): ATX headings; paragraphs, list items and table rows. The first
    level-1 heading is the title, unless keep_h1 (the title is given elsewhere): then it is a heading like the others."""
    title, path, out, buf, fence = None, [], [], [], None

    def flush():
        t = _clean(" ".join(buf)) if fence is None else "\n".join(buf).strip()
        if t:
            out.append((tuple(h for _, h in path), t))
        buf.clear()
    for line in text.splitlines():
        if fence is not None:
            if line.strip().startswith(fence):
                flush()
                fence = None
            else:
                buf.append(line)
            continue
        if line.strip().startswith(("```", "~~~")):
            flush()
            fence = line.strip()[:3]
            continue
        m = HEADING.match(line)
        if m:
            flush()
            level, h = heading(m)
            if level == 1 and title is None and not out and not keep_h1:
                title = h
                continue
            path = [x for x in path if x[0] < level] + [(level, h)]
        elif not line.strip():
            flush()
        elif ITEM.match(line) or line.lstrip().startswith("|"):
            flush()
            if not re.fullmatch(r"[\s:|-]+", line):  # a table's separator row (only spaces, :, | and -)
                buf.append(ITEM.sub("", line, count=1).strip().strip("|").replace("|", " | "))
            flush()
        else:
            buf.append(line)
    flush()
    return title, out


class _HTML(html.parser.HTMLParser):
    UNITS = {"p", "li", "tr", "dt", "dd", "pre", "blockquote", "caption", "figcaption"}
    SKIP = {"script", "style", "noscript", "template"}

    def __init__(self, keep_h1=False):
        super().__init__(convert_charrefs=True)
        self.keep_h1 = keep_h1
        self.title, self.path, self.out, self.buf, self.where, self.skip, self.cells = None, [], [], [], None, 0, []

    def flush(self):
        if self.where == "tr" and self.cells:
            self.cells.append(_clean("".join(self.buf)))
            t = " | ".join(c for c in self.cells if c)
        else:
            t = _clean("".join(self.buf))
        if t and self.where not in (None, "title") and not self.where.startswith("h"):
            self.out.append((tuple(h for _, h in self.path), t))
        elif t and self.where == "title" and self.title is None:
            self.title = t
        elif t and self.where and self.where[0] == "h" and self.where[1:].isdigit():
            level = int(self.where[1:])
            if level == 1 and not self.out and self.title in (None, t) and not self.keep_h1:  # the title (or <title>)
                self.title = t
            else:
                self.path = [x for x in self.path if x[0] < level] + [(level, t)]
        self.buf, self.cells = [], []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.UNITS or tag == "title" or re.fullmatch(r"h[1-6]", tag):
            if self.where != "tr" or tag not in ("p",):
                self.flush()
                self.where = tag
        elif tag in ("td", "th") and self.where == "tr":
            self.cells.append(_clean("".join(self.buf)))
            self.buf = []
        elif tag == "br":
            self.buf.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == self.where:
            self.flush()
            self.where = None

    def handle_data(self, data):
        if not self.skip and self.where is not None:
            self.buf.append(data)


def parse_html(text, keep_h1=False):
    """(title or None, [(heading path, passage text)]): h1-h6 headings; text outside the unit tags is left out. The
    <title> or the first h1 is the title; with keep_h1 (the title is given elsewhere) every h1 is a heading."""
    p = _HTML(keep_h1)
    p.feed(text)
    p.close()
    p.flush()
    return p.title, p.out


def parse_text(text, keep_h1=False):
    return None, [((), _clean(b)) for b in re.split(r"\r?\n[ \t]*\r?\n", text) if b.strip()]


def split_long(text, max_chars):
    """Pieces of at most about max_chars, cut at sentence ends; a longer sentence is cut at whitespace (hard_split), so
    a page without sentence ends is not one passage too long for any request."""
    if not max_chars or len(text) <= max_chars:
        return [text]
    out, cur = [], ""
    for a, b in units(text, "sentence"):
        s = text[a:b]
        if max_chars > 0 and len(s) > max_chars:
            out += ([cur] if cur else []) + hard_split(s, max_chars)
            cur = ""
        elif cur and len(cur) + 1 + len(s) > max_chars:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    return out + ([cur] if cur else [])


def hard_split(s, max_chars):
    """Pieces of at most max_chars characters, cut at the last whitespace within the limit (at the limit where a
    stretch has none)."""
    out, pos, n = [], 0, len(s)
    while n - pos > max_chars:
        end = pos + max_chars
        cut = next((i for i in range(end, pos, -1) if s[i].isspace()), end)
        piece = s[pos:cut].rstrip()
        if piece:
            out.append(piece)
        pos = cut
        while pos < n and s[pos].isspace():
            pos += 1
    if pos < n:
        out.append(s[pos:])
    return out


def passages(blocks, max_chars=2000, min_chars=0):
    """Blocks -> passages: long ones split, short neighbours under one heading merged (min_chars)."""
    out = []
    for path, t in blocks:
        for piece in split_long(t, max_chars):
            if min_chars and out and out[-1][0] == path and len(out[-1][1]) < min_chars:
                out[-1] = (path, out[-1][1] + "\n" + piece)
            else:
                out.append((path, piece))
    return out


def pdf_pages(f, name, pdf=None):
    """(id, title, group, "pdf", {"path", "starts", "text"}) of each page with text of the PDF f (basal/pdf.py: read in
    a child process within its limits, `pdf` overriding them): page n is the page "<name>/p<n>", titled "<file name>
    (p. n)", in the group <name> (a topic of its own with group_dirs); its heading path is the outline's at that page
    (an entry names the page it starts on), "starts" the entries that start there. Pages without text (scanned) and
    those pypdf cannot read are left out, and said on stderr."""
    from .pdf import read
    doc = read(f, **(pdf or {}))
    marks, path, kept = {}, [], 0
    for page, depth, title in doc["outline"]:
        marks.setdefault(page, []).append((depth, _clean(title)))
    for n, text in enumerate(doc["pages"]):
        starts = []
        for depth, title in marks.get(n, ()):
            del path[depth:]
            path.append(title)
            starts.append(title)
        if text.strip():
            kept += 1
            yield f"{name}/p{n + 1}", f"{f.stem} (p. {n + 1})", name, "pdf", \
                {"path": tuple(path), "starts": starts, "text": text}
    empty = len(doc["pages"]) - kept - doc["unreadable"]
    if empty or doc["unreadable"]:
        print(f"basal-navigate build: {f}: " + ", ".join(
            x for x in (f"{empty} of {len(doc['pages'])} pages without text (scanned pages need OCR first)" if empty
                        else "", f"{doc['unreadable']} pages pypdf could not read" if doc["unreadable"] else "") if x),
              file=sys.stderr)


def parse_pdf(page, keep_h1=False):
    """A PDF page's text -> (None, blocks): blank-line paragraphs (a page with none is one block, split at sentence ends
    later), each under the page's heading path."""
    return None, [(page["path"], _clean(b)) for b in re.split(r"\r?\n[ \t]*\r?\n", page["text"]) if b.strip()]


def pdf_description(title, page):
    """What the model reads of a PDF page: its title, the outline headings that start on it (or the one it is under),
    and the start of its text."""
    heads = page["starts"] or list(page["path"][-1:])
    s = title + (": " + "; ".join(heads) if heads else "") + ". " + _clean(page["text"])
    return s if len(s) <= PAGE_CHARS else s[: PAGE_CHARS - 1].rstrip() + "…"


def documents(inputs, skip=(), pdf=None):
    """(id, title, group, kind, text) of every document under the inputs (folders: in sorted order); skip: files to
    leave out (the tree being written, which a second build in the same folder would read as documents); a PDF gives
    one document per page (pdf_pages; pdf: its limits)."""
    skip = tuple(Path(x) for x in skip)
    for inp in inputs:
        root = Path(inp)
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES) \
            if root.is_dir() else [root]
        for f in files:
            if skip and any(same_destination(f, s) for s in skip):
                continue
            kind = SUFFIXES.get(f.suffix.lower())
            if kind is None:
                raise ValueError(f"{f}: unknown document type (one of {', '.join(SUFFIXES)})")
            rel = f.relative_to(root) if root.is_dir() else Path(f.name)
            if kind == "jsonl":  # a BOM (Notepad) or UTF-16 (PowerShell 5) too; a line not a JSON object: its place
                for n, d in records(f, objects=True):
                    k = next((x for x in ("markdown", "html", "text") if isinstance(d.get(x), str)), None)
                    if k is None:
                        raise ValueError(f"{f}:{n}: a document needs text, markdown or html")
                    if d.get("title") is not None and not isinstance(d["title"], str):
                        raise ValueError(f"{f}:{n}: title must be a string, got {type(d['title']).__name__}")
                    if d.get("group") is not None and not isinstance(d["group"], str):
                        raise ValueError(f"{f}:{n}: group must be a string, got {type(d['group']).__name__}")
                    yield str(d.get("id", f"{rel.with_suffix('').as_posix()}:{n}")), d.get("title"), \
                        d.get("group"), k, d[k]
            elif kind == "pdf":
                yield from pdf_pages(f, rel.with_suffix("").as_posix(), pdf)
            else:
                yield rel.with_suffix("").as_posix(), None, \
                    rel.parent.as_posix() if rel.parent != Path(".") else None, kind, read_document(f)


def read_document(f):
    """A text document's text (Markdown, HTML, plain text) with universal newlines: UTF-16 when it starts with a UTF-16
    BOM, else UTF-8 with or without a BOM (textio.open_text's rule). Bytes that are not text in that encoding are read
    as U+FFFD, and the file is named on stderr (they used to become U+FFFD in silence, and a BOM hid the title)."""
    raw = f.read_bytes()
    codec, errors = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "strict"
    try:
        raw.decode(codec)
    except UnicodeDecodeError as e:
        print(f"basal-navigate build: {f}: not {'UTF-16' if codec == 'utf-16' else 'UTF-8'} text (byte {e.start}: "
              f"{e.reason}); such bytes are read as U+FFFD: save it as UTF-8", file=sys.stderr)
        errors = "replace"
    return io.TextIOWrapper(io.BytesIO(raw), encoding=codec, errors=errors, newline=None).read()


def page_description(title, blocks):
    tops = list(dict.fromkeys(p[0] for p, _ in blocks if p))
    s = title + (": " + "; ".join(tops) if tops else "")
    return s if len(s) <= PAGE_CHARS else s[: PAGE_CHARS - 1].rstrip() + "…"


def _prefix(inp):
    """The id prefix of an input's documents when two inputs give the same id: the folder as given, or a file's
    folder (so docs/a.md and docs/ give the same ids)."""
    p = Path(inp)
    return (p if p.is_dir() else p.parent).as_posix()


def build(inputs, split_long=0, group_dirs=False, clusters=0, max_children=0, max_chars=2000, min_chars=0, lang=None,
          embed=None, seed=0, skip=(), pdf=None):
    """The nodes of a tree (dicts for basal.navigate.Tree) from documents: [topics ->] pages [-> sections] ->
    passages. split_long: a section level under pages with more than this many passages; group_dirs: folders (or
    JSONL "group", or a PDF for its pages) as topics; clusters: k-means topics (cluster(); embed: your embedding
    function); skip: files under the inputs to leave out (the output); pdf: the limits of reading a PDF (basal/pdf.py
    LIMITS). Page ids are paths relative to their input (a PDF's pages: "<path>/p<n>"); when two inputs give the same
    id (docs1/index.md and docs2/index.md), every page id gets its input's folder in front (docs1/index,
    docs2/index)."""
    if group_dirs and clusters:
        raise ValueError("give group_dirs or clusters, not both")
    pages, nodes = [], []
    parse = {"markdown": parse_markdown, "html": parse_html, "text": parse_text, "pdf": parse_pdf}
    for k, inp in enumerate(inputs):
        for doc_id, title, group, kind, text in documents([inp], skip, pdf):
            t, blocks = parse[kind](text, title is not None)
            title = _clean(title or t or doc_id.rsplit("/", 1)[-1])
            ps = passages(blocks, max_chars, min_chars)
            if ps:
                pages.append(dict(id=doc_id, title=title, group=group, passages=ps, input=k, pdf=kind == "pdf",
                                  text=pdf_description(title, text) if kind == "pdf" else page_description(title, blocks),
                                  heads=text["path"][:1] if kind == "pdf" else ()))
    if not pages:
        raise ValueError("no passages found in the inputs")
    first = {}
    if any(first.setdefault(p["id"], p["input"]) != p["input"] for p in pages):  # the same id from two inputs
        for p in pages:
            p["id"] = f"{_prefix(inputs[p['input']])}/{p['id']}"
    seen = {}
    for p in pages:
        if p["id"] in seen:
            where = sorted({str(inputs[seen[p["id"]]]), str(inputs[p["input"]])})
            raise ValueError(f"two documents give the page id {p['id']!r} ({' and '.join(where)}): x.md and x.txt in "
                             "one folder, a JSONL id used twice, or one input given twice")
        seen[p["id"]] = p["input"]
    lang = lang or _majority_lang(p["title"] for p in pages)
    parent = {}
    if group_dirs:
        for g in dict.fromkeys(p["group"] for p in pages if p["group"]):
            members = [p for p in pages if p["group"] == g]
            if all(p["pdf"] for p in members):  # a PDF: its top headings, else the start of its first page
                heads = list(dict.fromkeys(h for p in members for h in p["heads"]))
                lead = members[0]["text"].split(". ", 1)[-1]
                text = DESCRIBE[lang][2].format(name=g, titles="; ".join(heads[:CENTRAL]) if heads else lead)
                text = text if len(text) <= PAGE_CHARS else text[: PAGE_CHARS - 1].rstrip() + "…"
            else:
                text = DESCRIBE[lang][1].format(name=g, titles="; ".join(p["title"] for p in members[:CENTRAL]))
            nodes.append({"id": f"dir:{g}", "parent": None, "kind": "topic", "title": g, "text": text})
        parent = {p["id"]: f"dir:{p['group']}" for p in pages if p["group"]}
    elif clusters:
        if len(pages) < 2:  # (scikit-learn's own message on one page: "max_df corresponds to < documents than min_df")
            raise ValueError(f"--clusters {clusters}: topics group pages, and the documents give {len(pages)} page: "
                             "build without --clusters")
        texts = [p["title"] + ". " + (p["passages"][0][1][:300] if p["passages"] else "") for p in pages]
        for topic in cluster(texts, clusters, embed=embed, max_children=max_children, lang=lang, seed=seed,
                             titles=[p["title"] for p in pages]):
            nodes.append({"id": topic["id"], "parent": topic["parent"], "kind": "topic", "text": topic["text"]})
            for m in topic["members"]:
                parent[pages[m]["id"]] = topic["id"]
    for p in pages:
        nodes.append({"id": p["id"], "parent": parent.get(p["id"]), "kind": "page", "title": p["title"],
                      "text": p["text"]})
        sections = {}
        if split_long and len(p["passages"]) > split_long:
            for path, _ in p["passages"]:
                if path and path[0] not in sections:
                    sections[path[0]] = f"{p['id']}#s{len(sections) + 1}"
                    subs = list(dict.fromkeys(q[1] for q, _ in p["passages"] if len(q) > 1 and q[0] == path[0]))
                    nodes.append({"id": sections[path[0]], "parent": p["id"], "kind": "section", "title": path[0],
                                  "text": page_description(path[0], [((s,), "") for s in subs])})
        for n, (path, t) in enumerate(p["passages"], 1):
            x = {"id": f"{p['id']}#{n}", "parent": sections.get(path[0], p["id"]) if path else p["id"],
                 "kind": "passage", "text": t}
            if path:
                x["path"] = " > ".join(path)
            nodes.append(x)
    return nodes


def _majority_lang(titles):
    from .prompt import lang_of
    titles = list(titles)
    return "pl" if sum(lang_of(t) == "pl" for t in titles) * 2 > len(titles) else "en"


def cluster(texts, k, embed=None, max_children=0, lang="en", seed=0, titles=None):
    """Topics over texts by k-means: [{"id", "parent", "text", "members"}] (members: indices of texts, only on the
    deepest topics). Vectors: embed(texts) when given (rows are normalised), else TF-IDF reduced by SVD. A topic of
    more than max_children texts is split again (recursive k-means), into ceil(n / max_children) or k topics, the
    smaller. Described by its most central titles and top TF-IDF terms."""
    try:
        import numpy as np
        from sklearn.cluster import KMeans, MiniBatchKMeans
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
    except ImportError as e:
        raise SystemExit("topics by k-means need scikit-learn: pip install 'basal-engine[navigate]'") from e
    titles = titles or texts
    tfidf = TfidfVectorizer(sublinear_tf=True, max_df=0.5, min_df=1, max_features=1 << 18,
                            token_pattern=r"(?u)\b\w\w+\b", stop_words="english" if lang == "en" else list(STOP_PL))
    try:
        T = tfidf.fit_transform(texts)
    except ValueError as e:  # no term left (pages whose words all appear in more than half of them)
        raise ValueError(f"the pages give no terms to tell topics apart (scikit-learn: {e}): build without --clusters, "
                         "or with more pages") from None
    vocab = tfidf.get_feature_names_out()
    if embed is not None:
        X = normalize(np.asarray(embed(texts), dtype=np.float32))
    else:
        dims = min(256, T.shape[1] - 1, T.shape[0] - 1)
        X = normalize(TruncatedSVD(dims, random_state=seed).fit_transform(T)) if dims >= 2 else T.toarray()
    out = []

    def split(idx, n, parent, prefix):
        n = max(1, min(n, len(idx)))
        km = (MiniBatchKMeans(n, random_state=seed, n_init=3, batch_size=4096) if len(idx) > 20000 else
              KMeans(n, random_state=seed, n_init=3)).fit(X[idx])
        for c in range(n):
            members = idx[km.labels_ == c]
            if not len(members):
                continue
            tid = f"{prefix}{len([o for o in out if o['parent'] == parent]) + 1}"
            centre = km.cluster_centers_[c]
            near = members[np.argsort(-(X[members] @ centre))][:CENTRAL]
            w = np.asarray(T[members].mean(axis=0)).ravel()
            terms = [vocab[j] for j in np.argsort(-w)[:TERMS] if w[j] > 0]
            topic = {"id": tid, "parent": parent, "text": DESCRIBE[lang][0].format(
                titles="; ".join(titles[j] for j in near), terms=", ".join(terms))}
            out.append(topic)
            if max_children and len(members) > max_children and len(members) < len(idx):
                split(members, min(k, -(-len(members) // max_children)), tid, tid + ".")
            else:
                topic["members"] = [int(j) for j in members]
    split(np.arange(len(texts)), k, None, "topic:")
    for t in out:
        t.setdefault("members", [])
    return out
