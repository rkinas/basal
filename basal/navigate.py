"""basal-navigate (experimental, 2.5): retrieval by navigating a document tree with typed decisions, no index.

The corpus is a tree: topics, pages (and sections) down to passages. At each level the candidates are judged together:
one shared state holds the query and every candidate's description, and one yes / no question per candidate asks
whether its branch is worth opening (a `rank` question, basal/rank.py: one request to basal-serve per level, split into
requests of about 50 candidates when a level is larger). The best branches within the level's budget are opened, the
others pruned. The passages reached are judged the same way in one shared context, grouped under their pages in reading
order, and a final choice question reorders the top 20. Every request reads its state once, and the final choice
reads the same state again, which basal-serve --state-cache-gb keeps.

  basal-navigate build docs/ -o tree.jsonl                 (basal/navtree.py; Markdown, HTML, text or JSONL documents)
  basal-navigate search tree.jsonl "How do I renew my licence?" --url http://127.0.0.1:8000
  basal-navigate calibrate tree.jsonl labels.jsonl -o cutoff.json   (basal/navcut.py: how many pages to open, from your
                                                                     labelled queries; then search --levels @cutoff.json)

  from basal_sdk import Basal
  from basal.navigate import Navigator, Tree
  nav = Navigator(Basal("http://127.0.0.1:8000", timeout=600), Tree.load("tree.jsonl"), levels=[{"keep": 10}])
  hits = nav.search("How do I renew my licence?")["passages"]       # [{"id", "score", "choice"?, "text"}, ...]

Tree file (JSONL, one node per line, children in reading order): {"id", "parent" (null at the top), "kind" ("topic",
"page", "section", "passage" or your own), "text" (what the model reads: a description, a title, the passage itself),
"title" (optional: the heading its children are listed under), "path" (optional: a passage's heading path)}.
A node without children is a passage.

Budgets (`levels`, one per depth, the last one repeats): "keep" (at most this many branches), "min_p" (only those
with at least this probability, always at least one), "sure" (only the top branch when its probability is at least
this), "chunk" (candidates per request). `pin`: node ids always kept at their level, also when a branch above them
was pruned (a conversation's recently used pages, or its help center); `extra`: passage ids added to the last stage
(e.g. a dense retriever's top passages). `final`: "top" (the choice shortlist, 0 = none), "chunk" (0 = one shared context when its
state has at most rank.SHARED_TOKENS tokens and it fits the model's context and --max-prompt-mb), "multiply" (a passage's score times its page's), "choice_context" (basal/rank.py), "per_page"
(passages per page by the page's rank, e.g. [[3, 0], [10, 10], [30, 3]]: every passage of the top 3 pages, the first
10 of pages 4-10, the first 3 of pages 11-30).

Very large collections (experimental, off by default): a level goes out as one request, which basal-serve refuses
above its --rank-max-candidates (10,000 by default). `split_at` (CLI --split-at N) sends a level with more than N
candidates as several requests of at most N, cut where the server's requests of `chunk` end, so every candidate reads
the same prompt as in one request; the engine batches the requests differently, so scores can differ slightly from a
one-request run. The last stage with a choice (top > 0) or one shared context (chunk 0) must still fit one request.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from .cli import add_api_key
from .derive import same_destination
from .jsonl import JSONLError, records, write
from .prompt import lang_of
from .rank import chunks

LABELS = {
    "en": {"topic": ("Topic", "Topics"), "page": ("Page", "Pages"), "section": ("Section", "Sections"),
           "passage": ("Passage", "Passages"), None: ("Item", "Items")},
    "pl": {"topic": ("Temat", "Tematy"), "page": ("Strona", "Strony"), "section": ("Sekcja", "Sekcje"),
           "passage": ("Fragment", "Fragmenty"), None: ("Pozycja", "Pozycje")},
}
WORDS = {  # the questions of each kind; "dialog": the query is a conversation and the agent replies next
    "en": {
        "question": {
            "topic": "Is the page with the information needed to answer the user's question likely in {candidate}?",
            "page": "Is the information needed to answer the user's question on {candidate}?",
            "section": "Is the information needed to answer the user's question in {candidate}?",
            "passage": "Does {candidate} contain information needed to answer the user's question?",
            "choice": "Which passage contains the information needed to answer the user's question?"},
        "dialog": {
            "topic": "Is the page with the information the agent needs for its next reply likely in {candidate}?",
            "page": "Is the information the agent needs for its next reply on {candidate}?",
            "section": "Is the information the agent needs for its next reply in {candidate}?",
            "passage": "Should the agent's next reply be based on {candidate}?",
            "choice": "Which passage should the agent's next reply be based on?"}},
    "pl": {
        "question": {
            "topic": "Czy {candidate} obejmuje stronę z informacją potrzebną do odpowiedzi na pytanie użytkownika?",
            "page": "Czy {candidate} zawiera informację potrzebną do odpowiedzi na pytanie użytkownika?",
            "section": "Czy {candidate} zawiera informację potrzebną do odpowiedzi na pytanie użytkownika?",
            "passage": "Czy {candidate} zawiera informację potrzebną do odpowiedzi na pytanie użytkownika?",
            "choice": "Który fragment zawiera informację potrzebną do odpowiedzi na pytanie użytkownika?"},
        "dialog": {
            "topic": "Czy {candidate} obejmuje stronę z informacją, której agent potrzebuje do następnej odpowiedzi?",
            "page": "Czy {candidate} zawiera informację, której agent potrzebuje do następnej odpowiedzi?",
            "section": "Czy {candidate} zawiera informację, której agent potrzebuje do następnej odpowiedzi?",
            "passage": "Czy {candidate} powinien być podstawą następnej odpowiedzi agenta?",
            "choice": "Na którym fragmencie powinna się opierać następna odpowiedź agenta?"}},
}
QUERY = {"en": ("User's question", "Dialogue (the latest turn last)", {"user": "User", "agent": "Agent"}),
         "pl": ("Pytanie użytkownika", "Rozmowa (ostatnia wypowiedź na końcu)", {"user": "Użytkownik", "agent": "Agent"})}
LEVEL = {"keep": 10}
FINAL = {"top": 20, "chunk": 0, "multiply": False, "choice_context": "auto"}
TITLE_CHARS = 200


class Tree:
    """The corpus tree: nodes by id, children in reading order."""

    def __init__(self, nodes):
        self.nodes, self.children, self.pos = {}, {None: []}, {}
        nodes = list(nodes)
        for n, x in enumerate(nodes):
            if not isinstance(x, dict) or not isinstance(x.get("id"), str) or not isinstance(x.get("text"), str):
                raise ValueError(f"node {n}: needs a string id and a string text")
            if not isinstance(x.get("parent"), (str, type(None))):  # ([] or {} cannot be looked up as an id)
                raise ValueError(f"node {n}: parent must be a node id (a string) or null, not "
                                 f"{type(x['parent']).__name__}")
            if x["id"] in self.nodes:
                raise ValueError(f"node {n}: duplicate id {x['id']!r}")
            self.nodes[x["id"]] = x
        for x in nodes:
            p = x.get("parent")
            if p is not None and p not in self.nodes:
                raise ValueError(f"node {x['id']!r}: unknown parent {p!r}")
            self.children.setdefault(p, []).append(x["id"])
        seen, stack = 0, [(i, 0) for i in reversed(self.children[None])]
        while stack:  # reading order: depth first, children in file order
            i, _ = stack.pop()
            self.pos[i] = seen
            seen += 1
            stack += [(c, 0) for c in reversed(self.children.get(i, ()))]
        if seen != len(self.nodes):
            raise ValueError("the tree has a cycle (a node is its own ancestor)")

    @classmethod
    def load(cls, path):
        """A BOM (Notepad) or UTF-16 (PowerShell 5) too; a line that is not JSON: a JSONLError with its place."""
        return cls(rec for _, rec in records(path))

    def save(self, path):
        """The nodes in reading order, the file whole or not at all (an interrupted build leaves the old tree)."""
        write(path, (self.nodes[i] for i in sorted(self.nodes, key=self.pos.get)))

    @property
    def roots(self):
        return self.children[None]

    def leaf(self, i):
        return not self.children.get(i)

    def leaves(self, i):
        """The passages under node i (or i itself), in reading order."""
        return list(self.iter_leaves(i))

    def iter_leaves(self, i):
        """leaves(i) one at a time: a reader that stops early does not walk the rest of the subtree."""
        stack = [i]
        while stack:
            j = stack.pop()
            kids = self.children.get(j)
            if kids:
                stack += reversed(kids)
            else:
                yield j

    def title(self, i):
        x = self.nodes[i]
        return (x.get("title") or x["text"])[:TITLE_CHARS]

    def group(self, i):
        """The heading a node is listed under: its parent's title, from the nearest page down (None at the top)."""
        parts, p = [], self.nodes[i].get("parent")
        while p is not None:
            parts.append(self.title(p))
            if self.nodes[p].get("kind") == "page":
                break
            p = self.nodes[p].get("parent")
        return " > ".join(reversed(parts)) or None

    def shown(self, i):
        x = self.nodes[i]
        return f"[{x['path']}] {x['text']}" if x.get("path") else x["text"]


def check_level(n, b):
    """Level n's budget, before a search uses it: keep a whole number of at least 1, min_p and sure numbers from 0 to 1
    (or null), chunk a whole number of at least 0; ValueError naming the level and the field (other keys are left)."""
    def whole(v):
        return isinstance(v, int) and not isinstance(v, bool)
    if "keep" in b and not (whole(b["keep"]) and b["keep"] >= 1):
        raise ValueError(f"level {n}: keep must be a whole number of at least 1, not {b['keep']!r}")
    for k in ("min_p", "sure"):
        v = b.get(k)
        if v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool)
                                  and math.isfinite(v) and 0 <= v <= 1):
            raise ValueError(f"level {n}: {k} must be a number from 0 to 1 (or null), not {v!r}")
    if "chunk" in b and not (whole(b["chunk"]) and b["chunk"] >= 0):
        raise ValueError(f"level {n}: chunk must be a whole number of at least 0, not {b['chunk']!r}")


def select(ranking, budget):
    """The kept (id, score) of a level's ranking (best first) under a budget {"keep", "min_p", "sure"}."""
    out = ranking[: budget.get("keep", LEVEL["keep"])]
    if budget.get("min_p") is not None:
        out = [x for x in out if x[1] >= budget["min_p"]] or ranking[:1]
    if budget.get("sure") is not None and ranking and ranking[0][1] >= budget["sure"]:
        out = ranking[:1]
    return out


def query_state(query, lang, turns=6):
    """The query as the state's head: a question, or the last `turns` turns of a conversation."""
    head, conv, roles = QUERY[lang]
    if isinstance(query, str):
        return f"{head}: {query}"
    lines = []
    for t in (list(query)[-turns:] if turns > 0 else []):
        if isinstance(t, str):
            lines.append(t)
        else:
            raw_role = t.get("role")
            if not isinstance(raw_role, str) or not raw_role.strip():
                lines.append(t["text"])
            else:
                raw = raw_role.strip()
                role = roles.get(raw, roles["agent"] if raw == "assistant" else raw)
                lines.append(f"{role}: {t['text']}")
    return conv + ":\n" + "\n".join(lines)


def _text_of(query):
    return query if isinstance(query, str) else " ".join(t if isinstance(t, str) else t.get("text", "") for t in query)


class SplitError(ValueError):
    """split_at: a last stage of more passages than split_at (it must fit one request)."""


class Navigator:
    """Search a Tree through a basal-serve (client: basal_sdk.Basal, or any object with request(body) -> the
    response). levels: budgets per depth (the last one repeats); final: the last stage's settings; style "question" or
    "dialog" (default: dialog for a list of turns); lang "en" / "pl" (default: from the query); wording: your own
    question templates {kind: "... {candidate} ...", "choice": "..."}; order: "state_first" or "candidates_first";
    split_at (experimental, 0 = off): a level with more candidates goes out as several requests (set it to basal-serve's
    --rank-max-candidates)."""

    def __init__(self, client, tree, levels=None, final=None, style=None, lang=None, wording=None, chunk=50,
                 order="state_first", turns=6, split_at=0):
        self.client, self.tree, self.split_at = client, tree, split_at
        if levels is not None:
            if not isinstance(levels, (list, tuple)) or not all(isinstance(b, dict) for b in levels):
                raise ValueError(f"levels must be a list of budget objects, not {levels!r}")
        self.levels = [dict(b) for b in (levels or [LEVEL])]
        for n, b in enumerate(self.levels):
            check_level(n, b)
        if final is not None and not isinstance(final, dict):
            raise ValueError(f"final must be an object, not {type(final).__name__}")
        self.final = {**FINAL, **(final or {})}
        for k, v in (("chunk", chunk), ("split_at", split_at), ("turns", turns),
                     ("final.top", self.final["top"]), ("final.chunk", self.final["chunk"])):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{k} must be a whole number of at least 0, not {v!r}")
        if not isinstance(self.final["multiply"], bool):
            raise ValueError(f"final.multiply must be a boolean (true or false), not {self.final['multiply']!r}")
        per_page = self.final.get("per_page")
        if per_page is not None:
            if not isinstance(per_page, (list, tuple)) or not all(
                isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in pair)
                for pair in per_page
            ):
                raise ValueError(
                    "final.per_page must be a list of [up_to_rank, at_most_n] pairs of whole numbers >= 0, "
                    f"not {per_page!r}"
                )
        if lang is not None and (not isinstance(lang, str) or lang not in QUERY):
            raise ValueError(f"lang must be one of {', '.join(QUERY)} (or null), not {lang!r}")
        valid_styles = WORDS[lang or "en"]
        if style is not None and (not isinstance(style, str) or style not in valid_styles):
            raise ValueError(f"style must be one of {', '.join(valid_styles)} (or null), not {style!r}")
        if wording is not None:
            if not isinstance(wording, dict):
                raise ValueError(f"wording must be an object {{kind: template}}, not {type(wording).__name__}")
            for k, v in wording.items():
                if k is not None and not isinstance(k, str):
                    raise ValueError(f"wording key must be a string (or null), not {k!r}")
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(f"wording[{k!r}] must be a non-empty string, not {v!r}")
                if k != "choice" and "{candidate}" not in v:
                    raise ValueError(f"wording[{k!r}] must contain '{{candidate}}', got {v!r}")
        if order not in ("state_first", "candidates_first"):
            raise ValueError(f'order must be "state_first" or "candidates_first", not {order!r}')
        if self.final.get("choice_context") not in ("auto", "screen", "shortlist"):
            raise ValueError(f'final.choice_context must be "auto", "screen" or "shortlist", '
                             f'not {self.final.get("choice_context")!r}')
        self.style, self.lang, self.wording, self.chunk, self.order, self.turns = style, lang, wording or {}, chunk, \
            order, turns

    def words(self, lang, style, kind):
        return self.wording.get(kind) or WORDS[lang][style].get(kind) or WORDS[lang][style]["section"]

    def label(self, lang, kind):
        return LABELS[lang].get(kind) or LABELS[lang][None]

    def ask(self, state, lang, style, groups, chunk, top=0, prior=None, context="auto"):
        """A rank question per kind of candidate, in one request (or several with split_at) -> ([(id, score, choice)]
        best first, the server's requests)."""
        qs = {}
        for kind, ids in groups.items():
            lab, title = self.label(lang, kind)
            cands = []
            for i in ids:
                g = self.tree.group(i)
                cands.append({"key": i, "text": self.tree.shown(i) if self.tree.leaf(i) else self.tree.nodes[i]["text"],
                              **({"group": g} if g else {})})
            q = {"type": "rank", "instructions": self.words(lang, style, kind), "candidates": cands, "label": lab,
                 "list_title": title, "chunk": chunk, "top": top, "order": self.order, "choice_context": context}
            if top:
                q["choice_instructions"] = self.words(lang, style, "choice")
            if prior:
                q["prior"] = {i: prior[i] for i in ids if i in prior}
            base = kind or "item"
            name, suffix = base, len(qs) + 1
            while name in qs:  # avoid collisions across kind None, "item", and explicit "<kind>-N" kinds
                name = f"{base}-{suffix}"
                suffix += 1
            qs[name] = q
        parts = self.parts(qs, chunk, top) if self.split_at else [qs]
        if len(parts) == 1:  # one request per level (the default)
            out = self.client.request({"state": state, "questions": qs, "lang": lang})
            ranks = [[(e["key"], e["score"], e.get("choice")) for e in a["ranking"]]
                     for a in out["answers"].values()]
            # Compare the current head of each group so the server's within-group choice order survives.
            import heapq
            ranking = list(heapq.merge(*ranks, key=lambda e: -e[1]))
            return ranking, out["usage"].get("requests", 1)
        rankings, n_req = {name: [] for name in qs}, 0
        for part in parts:
            out = self.client.request({"state": state, "questions": part, "lang": lang})
            n_req += out["usage"].get("requests", 1)
            for name, a in out["answers"].items():
                rankings[name] += [(e["key"], e["score"], e.get("choice")) for e in a["ranking"]]
        # stable: equal scores keep the candidates' order, as in one request
        rankings = {name: sorted(r, key=lambda x: -x[1]) for name, r in rankings.items()}
        ranking = [x for r in rankings.values() for x in r]
        return (sorted(ranking, key=lambda x: -x[1]) if len(qs) > 1 else ranking), n_req

    def parts(self, qs, chunk, top):
        """split_at: the rank questions of a level as requests of at most split_at candidates in all: whole requests
        of `chunk` (rank.chunks) per part, so each candidate is judged in the same request as without parts. A last
        stage (a choice, or one shared context) must fit one request."""
        n = sum(len(q["candidates"]) for q in qs.values())
        if n <= self.split_at:
            return [qs]
        if top or not chunk:
            raise SplitError(f"the last stage has {n} passages, more than split_at ({self.split_at}): lower keep or "
                             "per_page, or raise --split-at and basal-serve --rank-max-candidates")
        if chunk > self.split_at:
            raise SplitError(f"chunk ({chunk}) is more than split_at ({self.split_at}): lower chunk or raise "
                             "--split-at and basal-serve --rank-max-candidates")
        out, cur, size = [], {}, 0
        for name, q in qs.items():
            cands = q["candidates"]
            for idx in chunks([(c["key"], c["text"], c.get("group")) for c in cands], chunk):
                if size and size + len(idx) > self.split_at:
                    out.append(cur)
                    cur, size = {}, 0
                cur.setdefault(name, dict(q, candidates=[]))["candidates"] += [cands[i] for i in idx]
                size += len(idx)
        out.append(cur)
        for part in out:  # each part's prior names only its own candidates
            for q in part.values():
                if "prior" in q:
                    q["prior"] = {c["key"]: q["prior"][c["key"]] for c in q["candidates"] if c["key"] in q["prior"]}
        return out

    def depth(self, i):
        d, p = 0, self.tree.nodes[i].get("parent")
        while p is not None:
            d, p = d + 1, self.tree.nodes[p].get("parent")
        return d

    def cap(self, pool, rank_of, keep=()):
        """The passages of each judged page within its rank's allowance (final "per_page"); a page ranked beyond the
        last bound adds none; passages without a judged ancestor and pinned passages (keep) are kept. The page is the
        passage's page (kind "page") when it was judged; else (a tree without pages, a page level that needed no
        request) its nearest judged ancestor stands for it. (A judged section stood for its page: per_page counted per
        section, by its rank among the sections.)"""
        keep = {leaf for pinned in keep for leaf in self.tree.iter_leaves(pinned)}
        nodes, out, used = self.tree.nodes, [], {}
        for x in pool:
            if x in keep:
                out.append(x)
                continue
            p = nodes[x].get("parent")
            while p is not None and nodes[p].get("kind") != "page":
                p = nodes[p].get("parent")
            if p is None or p not in rank_of:
                p = nodes[x].get("parent")
                while p is not None and p not in rank_of:
                    p = nodes[p].get("parent")
            if p is None:
                out.append(x)
                continue
            n = next((m for upto, m in self.final["per_page"] if rank_of[p] < upto), -1)
            if n == 0 or used.get(p, 0) < n:
                out.append(x)
                used[p] = used.get(p, 0) + 1
        return out

    def search(self, query, k=10, pin=(), extra=(), trace=None, depth_limit=None):
        """The best passages for a query (a question, or a conversation: a list of turns {"role", "text"} or strings)
        -> {"passages": [{"id", "score", "choice"?, "text"}], "stages": [...], "latency_ms"}. trace: a list that gets
        each level's {"depth", "ranking": [(id, score)] best first (None when the level fitted its budget, unasked),
        "kept"}; depth_limit: stop after that depth's level, with no last stage (no passages): basal/navcut.py's
        calibration reads the levels as a search makes them."""
        t0 = time.perf_counter()
        tree = self.tree
        lang = self.lang or lang_of(_text_of(query))
        style = self.style or ("question" if isinstance(query, str) else "dialog")
        state = query_state(query, lang, self.turns)
        pin = [p for p in dict.fromkeys(pin) if p in tree.nodes]
        pin_depth = {p: self.depth(p) for p in pin}
        frontier, pool, score, rank_of, stages, depth = list(tree.roots), [], {}, {}, [], 0
        seen = set()
        while True:
            pruned = [p for p in pin if pin_depth[p] == depth and p not in set(frontier)]  # a pruned branch's pin
            frontier = sorted(frontier + pruned, key=tree.pos.get) if pruned else frontier
            seen.update(frontier)
            pool += [i for i in frontier if tree.leaf(i)]
            inner = [i for i in frontier if not tree.leaf(i)]
            if not inner:
                break
            b = self.levels[min(depth, len(self.levels) - 1)]
            t1, n_req = time.perf_counter(), 0
            ranking = None
            if len(inner) <= b.get("keep", LEVEL["keep"]) and b.get("min_p") is None and b.get("sure") is None:
                kept = inner  # the whole level fits the budget: no request
            else:
                groups = {}
                for i in inner:
                    groups.setdefault(tree.nodes[i].get("kind"), []).append(i)
                ranking, n_req = self.ask(state, lang, style, groups, b.get("chunk", self.chunk))
                score.update((i, s) for i, s, _ in ranking)
                rank_of.update((i, r) for r, (i, _, _) in enumerate(ranking))
                kept = [i for i, _ in select([(i, s) for i, s, _ in ranking], b)]
            kept = sorted(set(kept) | (set(pin) & set(inner)), key=tree.pos.get)
            stages.append({"depth": depth, "candidates": len(inner), "kept": kept, "requests": n_req,
                           "ms": round((time.perf_counter() - t1) * 1000, 2)})
            if trace is not None:
                trace.append({"depth": depth, "ranking": None if ranking is None else [(i, s) for i, s, _ in ranking],
                              "kept": kept})
            if depth_limit is not None and depth >= depth_limit:
                return {"passages": [], "stages": stages, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
            frontier = [c for i in kept for c in tree.children[i]]
            depth += 1
        if self.final.get("per_page"):  # passages per page by the page's rank: [[up to rank, at most n (0 = all)]]
            pool = self.cap(pool, rank_of, set(pin))
        reached = set(pool)
        for p in pin:  # a pin deeper than the search went: its passages join the last stage
            if p not in seen:
                pool += [x for x in tree.leaves(p) if x not in reached and not reached.add(x)]
        pool += [x for x in dict.fromkeys(extra) if x in tree.nodes and tree.leaf(x) and x not in reached
                 and not reached.add(x)]
        pool.sort(key=tree.pos.get)
        if not pool:
            return {"passages": [], "stages": stages, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        f, prior = self.final, None
        if f["multiply"]:
            prior = {}
            for x in pool:
                p = tree.nodes[x].get("parent")
                while p is not None and p not in score:
                    p = tree.nodes[p].get("parent")
                prior[x] = score.get(p, 1.0)
        t1 = time.perf_counter()
        groups = {}
        for x in pool:
            groups.setdefault("passage", []).append(x)
        ranking, n_req = self.ask(state, lang, style, groups, f["chunk"], f["top"], prior, f["choice_context"])
        stages.append({"depth": depth, "candidates": len(pool), "kept": [], "requests": n_req,
                       "ms": round((time.perf_counter() - t1) * 1000, 2)})
        hits = []
        for i, s, c in ranking[:k]:
            hits.append({"id": i, "score": s, **({"choice": c} if c is not None else {}), "text": tree.nodes[i]["text"]})
        return {"passages": hits, "stages": stages, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


def parser():
    ap = argparse.ArgumentParser(prog="basal-navigate", description="Retrieval by navigating a document tree with "
                                 "typed decisions (experimental): build a tree, then search it through basal-serve")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="a tree (JSONL) from Markdown, HTML, text, JSONL or PDF documents "
                                     "(basal/navtree.py)")
    b.add_argument("inputs", nargs="+", help="files or folders (.md, .markdown, .html, .htm, .txt, .jsonl, .pdf: "
                                             "needs basal-engine[pdf])")
    b.add_argument("-o", "--out", required=True, help="the tree file to write (JSONL)")
    b.add_argument("--split-long", type=int, default=0, metavar="N",
                   help="a section level under pages with more than N passages (default: none)")
    b.add_argument("--group-dirs", action="store_true",
                   help="folders become topics above their pages (a PDF: a topic above its pages)")
    from .pdf import LIMITS
    b.add_argument("--pdf-max-mb", dest="pdf_max_mb", type=float, default=LIMITS["max_mb"], metavar="MB",
                   help="a larger PDF is refused before it is read (default %(default)s)")
    b.add_argument("--pdf-max-pages", dest="pdf_max_pages", type=int, default=LIMITS["max_pages"], metavar="N",
                   help="a PDF with more pages is refused (default %(default)s)")
    b.add_argument("--pdf-seconds", dest="pdf_seconds", type=float, default=LIMITS["seconds"], metavar="S",
                   help="the time a PDF may take to read, else it is refused (default %(default)s)")
    b.add_argument("--clusters", type=int, default=0, metavar="K",
                   help="topics by k-means over the pages (needs basal-engine[navigate]); 0 = none")
    b.add_argument("--max-children", type=int, default=0, metavar="M",
                   help="with --clusters: split a topic of more than M pages again (recursive k-means)")
    b.add_argument("--max-chars", type=int, default=2000, help="split longer passages (default 2000 characters)")
    b.add_argument("--min-chars", type=int, default=0, help="merge shorter passages under one heading (default off)")
    b.add_argument("--lang", choices=["en", "pl"], default=None, help="the language of generated descriptions")
    s = sub.add_parser("search", help="the best passages for a query (or a JSONL file of queries)")
    s.add_argument("tree", help="the tree file (JSONL)")
    s.add_argument("query", nargs="?", help="the question (or give --queries)")
    s.add_argument("--queries", help='JSONL: {"id", "query" | "turns", "pin"?, "extra"?} per line; writes JSONL')
    s.add_argument("--url", default="http://127.0.0.1:8000", help="basal-serve (default %(default)s)")
    add_api_key(s)
    s.add_argument("--timeout", type=float, default=600)
    s.add_argument("--k", type=int, default=10, help="passages returned (default 10)")
    s.add_argument("--keep", type=int, default=None, help="branches kept at every level (default 10)")
    s.add_argument("--levels", default=None, help='budgets per depth as JSON, e.g. \'[{"keep": 2, "sure": 0.8}, '
                   '{"keep": 10}]\', or @FILE: such a list, or the cut-off of basal-navigate calibrate')
    s.add_argument("--force", action="store_true",
                   help="use a --levels @FILE cut-off fitted on another model (its scores are that model's)")
    s.add_argument("--top", type=int, default=FINAL["top"], help="the final choice shortlist (0 = none)")
    s.add_argument("--final-chunk", type=int, default=FINAL["chunk"],
                   help="passages per request in the last stage (0 = one shared context when it fits)")
    s.add_argument("--chunk", type=int, default=50, help="candidates per request at the other levels")
    s.add_argument("--split-at", type=int, default=0, metavar="N",
                   help="experimental: send a level with more than N candidates as several requests of at most N (set N "
                   "to basal-serve's --rank-max-candidates, 10000 by default); scores can differ slightly from one "
                   "request. Default: off (one request per level)")
    s.add_argument("--multiply", action="store_true",
                   help="a passage's score times its nearest scored ancestor's score (page or section)")
    s.add_argument("--per-page", default=None, help="passages per page by the page's rank as JSON, e.g. "
                   "'[[3, 0], [10, 10], [30, 3]]' (every passage of the top 3 pages, 10 of pages 4-10, 3 of 11-30)")
    s.add_argument("--choice-context", choices=["auto", "screen", "shortlist"], default="auto")
    s.add_argument("--order", choices=["state_first", "candidates_first"], default="state_first")
    s.add_argument("--style", choices=["question", "dialog"], default=None)
    s.add_argument("--lang", choices=["en", "pl"], default=None)
    s.add_argument("--json", action="store_true", help="print the whole result as JSON")
    c = sub.add_parser("calibrate", help="a cut-off for how many pages a search opens, fitted on labelled queries so "
                       "that the answer's page is opened with a stated probability (basal/navcut.py)")
    c.add_argument("tree", help="the tree file (JSONL)")
    c.add_argument("labels", help='JSONL: {"id"?, "query" | "turns", "pages": [page ids] | "passages": [ids]} per line')
    c.add_argument("-o", "--out", required=True, help="the cut-off file to write (for search --levels @FILE)")
    c.add_argument("--coverage", type=float, default=0.9,
                   help="the probability that a query's answer page is opened (default %(default)s)")
    c.add_argument("--max-keep", dest="max_keep", type=int, default=50,
                   help="at most this many branches opened at a calibrated level (default %(default)s)")
    c.add_argument("--cert-share", dest="cert_share", type=float, default=0.5,
                   help="the share of the labelled queries kept out of the fit to measure it (default %(default)s)")
    c.add_argument("--seed", type=int, default=0, help="of the FIT / CERT split")
    c.add_argument("--levels", default=None,
                   help="the levels below the answer pages, and the budget the report compares with, as JSON "
                        "(default: keep 10)")
    for p in (c,):
        p.add_argument("--url", default="http://127.0.0.1:8000", help="basal-serve (default %(default)s)")
        add_api_key(p)
        p.add_argument("--timeout", type=float, default=600)
        p.add_argument("--chunk", type=int, default=50, help="candidates per request at the levels")
        p.add_argument("--order", choices=["state_first", "candidates_first"], default="state_first")
        p.add_argument("--style", choices=["question", "dialog"], default=None)
        p.add_argument("--lang", choices=["en", "pl"], default=None)
    return ap


def _tree(path):
    """The tree file, or SystemExit with what is wrong in it."""
    try:
        return Tree.load(path)
    except JSONLError as e:
        raise SystemExit(f"basal-navigate: {e}") from None
    except ValueError as e:  # a node without an id or a text, a duplicate id, a cycle
        raise SystemExit(f"basal-navigate: {path}: {e}") from None
    except OSError as e:  # (no such file, a folder, no permission)
        raise SystemExit(f"basal-navigate: the tree file {path}: {e.strerror or e}") from None


def _out_folder(path, cmd):
    """-o / --out before the work (a build, a calibration's requests): SystemExit when -o is an existing directory or
    its folder does not exist, so the work is not lost at the final write."""
    p = Path(path)
    if p.exists() and p.is_dir():
        raise SystemExit(f"basal-navigate {cmd}: -o {path}: is a directory; give a file path")
    folder = p.absolute().parent
    if not folder.is_dir():
        raise SystemExit(f"basal-navigate {cmd}: -o {path}: the folder {folder} does not exist: create it first, or "
                         "give another path")


ORDER_WARNING = ("basal-navigate: the server keeps its states on disk (--state-cache-dir), but --order state_first "
                 "puts the query before each list, so no list is shared between queries or read back for a later "
                 "one; --order candidates_first shares them (docs/NAVIGATE.md)")


def _warn_order(client):
    """search --order state_first against a server with a disk tier (GET /v1/capabilities, 3.0): one line on stderr.
    A server that does not say (before 3.0), or a client without capabilities(), is not warned about."""
    import httpx

    from basal_sdk.client import BasalError
    ask = getattr(client, "capabilities", None)
    if ask is None:
        return
    try:
        caps = ask()
    except (BasalError, httpx.HTTPError, ValueError):
        return
    if ((caps.get("state_cache") if isinstance(caps, dict) else None) or {}).get("disk"):
        print(ORDER_WARNING, file=sys.stderr)


def _per_page(text):
    """--per-page: [[up to rank, at most n passages (0: all)], ...], or SystemExit saying what is wrong."""
    try:
        pp = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"basal-navigate: --per-page: not JSON: {e}") from None
    if not isinstance(pp, list) or not all(
            isinstance(x, list) and len(x) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                                                        for v in x) for x in pp):
        raise SystemExit(f"basal-navigate: --per-page: a list of [up to rank, at most n] pairs of whole numbers "
                         f"([[3, 0], [10, 10]]), not {text}")
    return pp


def _query_line(q, where):
    """A --queries line -> (its query or turns, pin, extra), or SystemExit naming the line and what is wrong: "query"
    a text or "turns" a list of texts or {"role", "text"}; "pin" and "extra" lists of node ids (null: none)."""
    if "turns" in q and q["turns"] is not None:
        query = q["turns"]
        if not isinstance(query, list) or not query or not all(
                isinstance(t, str) or isinstance(t, dict) and isinstance(t.get("text"), str)
                and (t.get("role") is None or isinstance(t.get("role"), str)) for t in query):
            raise SystemExit(f'basal-navigate: {where}: "turns" must be a non-empty list of texts or '
                             '{"role", "text"} objects')
    else:
        query = q.get("query")
        if not isinstance(query, str) or not query:
            raise SystemExit(f'basal-navigate: {where}: needs a "query" (a text) or "turns" (a list)')
    ids = []
    for k in ("pin", "extra"):
        v = q.get(k) or []
        if not isinstance(v, list) or not all(isinstance(i, str) for i in v):
            raise SystemExit(f'basal-navigate: {where}: "{k}" must be a list of node ids')
        ids.append(v)
    return query, *ids


def _calibrate(a):
    import httpx

    from basal_sdk.client import Basal, BasalError
    from .navcut import CutoffError, calibrate, load_levels, model_entry, read_labels, write_file
    if not (math.isfinite(a.timeout) and a.timeout > 0):
        raise SystemExit(f"basal-navigate calibrate: --timeout must be a positive number, not {a.timeout}")
    if a.chunk < 0:
        raise SystemExit(f"basal-navigate calibrate: --chunk must be at least 0, not {a.chunk}")
    _out_folder(a.out, "calibrate")
    for what, src in (("the tree file", a.tree), ("the labels file", a.labels)):
        if same_destination(a.out, src):
            raise SystemExit(f"basal-navigate calibrate: -o {a.out} points to {what} {src}: give another output path")
    if a.levels and a.levels.startswith("@") and same_destination(a.out, a.levels[1:]):
        raise SystemExit(f"basal-navigate calibrate: -o {a.out} points to --levels file {a.levels[1:]}: give another "
                         "output path")
    tree = _tree(a.tree)
    settings = {"style": a.style, "lang": a.lang, "chunk": a.chunk, "order": a.order}
    try:
        labels = read_labels(a.labels, tree)
        base = load_levels(a.levels) if a.levels else None
        with Basal(a.url, timeout=a.timeout, api_key=a.api_key) as client:
            model = model_entry(client)
            result = calibrate(client, tree, labels, a.coverage, a.max_keep, base, settings, a.cert_share, a.seed)
    except (CutoffError, ValueError) as e:
        raise SystemExit(f"basal-navigate calibrate: {e}") from None
    except OSError as e:  # (the labels file)
        raise SystemExit(f"basal-navigate calibrate: {e.filename or a.labels}: {e.strerror or e}") from None
    except (BasalError, httpx.HTTPError) as e:
        raise SystemExit(f"basal-navigate calibrate: {a.url}: {e}") from None
    write_file(a.out, result, a.coverage, a.labels, a.tree, model, settings, a.seed, a.cert_share)
    for f in result["fitted"]:
        lost = (f"; {f['lost']} lost at the levels above, the server's scores having moved since the last pass"
                if f.get("lost") else "")
        print(f"depth {f['depth']}: {f['n']} FIT queries, cut-off {f['threshold']:.4f} (the {f['k']}-th smallest "
              f"answer score, miscoverage {f['alpha']:.4g}{lost})", file=sys.stderr)
    r = result["report"]
    for name in ("cert_cutoff", "cert_given_levels"):
        if name in r:
            x = r[name]
            print(f"{'CERT, cut-off' if name == 'cert_cutoff' else 'CERT, the given levels'}: coverage "
                  f"{x['coverage']:.3f} over {x['queries']} queries, pages opened mean {x['pages_mean']}, p90 "
                  f"{x['pages_p90']}, max {x['pages_max']}", file=sys.stderr)
    print(f"{a.out}: levels {json.dumps(result['levels'])}", file=sys.stderr)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "build":
        from .navtree import build
        _out_folder(a.out, "build")
        for inp in a.inputs:
            if same_destination(a.out, inp):
                raise SystemExit(f"basal-navigate build: -o {a.out} points to input {inp}: give another output path")
        if a.max_chars < 0 or a.min_chars < 0:
            raise SystemExit("basal-navigate build: --max-chars and --min-chars: 0 (off) or more characters")
        for flag, v in (("--split-long", a.split_long), ("--clusters", a.clusters), ("--max-children", a.max_children)):
            if v < 0:
                raise SystemExit(f"basal-navigate build: {flag} must be at least 0, not {v}")
        if a.pdf_max_pages < 1:
            raise SystemExit(f"basal-navigate build: --pdf-max-pages must be at least 1, not {a.pdf_max_pages}")
        for flag, v in (("--pdf-max-mb", a.pdf_max_mb), ("--pdf-seconds", a.pdf_seconds)):
            if not (math.isfinite(v) and v > 0):
                raise SystemExit(f"basal-navigate build: {flag} must be a positive number, not {v}")
        missing = [x for x in a.inputs if not Path(x).exists()]
        if missing:
            raise SystemExit(f"basal-navigate build: no such file or folder: {', '.join(missing)}")
        try:  # a document that cannot be read (its file and line); nothing is written then
            nodes = build(a.inputs, split_long=a.split_long, group_dirs=a.group_dirs, clusters=a.clusters,
                          max_children=a.max_children, max_chars=a.max_chars, min_chars=a.min_chars, lang=a.lang,
                          skip=[a.out], pdf={"max_mb": a.pdf_max_mb, "max_pages": a.pdf_max_pages,
                                             "seconds": a.pdf_seconds})
        except ValueError as e:
            raise SystemExit(f"basal-navigate build: {e}") from None
        except OSError as e:
            raise SystemExit(f"basal-navigate build: {e.filename}: {e.strerror or e}") from None
        try:
            tree = Tree(nodes)
        except ValueError as e:  # (a JSONL document "a#1" and the first passage of the document "a")
            raise SystemExit(f"basal-navigate build: {e}: a JSONL document's id is the id of another node (a passage "
                             "\"<page>#<n>\", a section \"<page>#s<n>\" or a topic \"dir:<folder>\", \"topic:<n>\"): give it another "
                             "id") from None
        try:  # (a text the file cannot hold, such as a lone surrogate from a JSONL document's "\ud800")
            tree.save(a.out)
        except ValueError as e:
            raise SystemExit(f"basal-navigate build: {e}") from None
        kinds = {}
        for x in tree.nodes.values():
            kinds[x.get("kind")] = kinds.get(x.get("kind"), 0) + 1
        print(f"{a.out}: " + ", ".join(f"{n} {k}" for k, n in kinds.items()), file=sys.stderr)
        return
    if a.cmd == "calibrate":
        return _calibrate(a)
    import httpx

    from basal_sdk.client import BasalError
    if (a.query is None) == (a.queries is None):
        raise SystemExit("give a query or --queries")
    try:
        return _search(a)
    except (BasalError, httpx.HTTPError) as e:  # (the server: down, refused the key, a request it refused)
        raise SystemExit(f"basal-navigate: {a.url}: {e}") from None


def _search(a):
    """basal-navigate search (main ends it with a message on a server error)."""
    from basal_sdk.client import Basal
    from .navcut import CutoffError, load_levels
    if not (math.isfinite(a.timeout) and a.timeout > 0):
        raise SystemExit(f"basal-navigate: --timeout must be a positive number, not {a.timeout}")
    if a.k < 1:
        raise SystemExit(f"basal-navigate: --k must be at least 1, not {a.k}")
    final = {"top": a.top, "chunk": a.final_chunk, "multiply": a.multiply, "choice_context": a.choice_context,
             **({"per_page": _per_page(a.per_page)} if a.per_page else {})}
    tree = _tree(a.tree)
    with Basal(a.url, timeout=a.timeout, api_key=a.api_key) as client:
        if a.order == "state_first":
            _warn_order(client)
        try:  # (a cut-off file is checked against the served model, the tree and these settings)
            levels = load_levels(a.levels, client, a.tree, {"style": a.style, "lang": a.lang, "chunk": a.chunk,
                                                            "order": a.order}, a.force,
                                 warn=lambda m: print(m, file=sys.stderr)) if a.levels else \
                [{"keep": LEVEL["keep"] if a.keep is None else a.keep}]
            nav = Navigator(client, tree, levels, final, a.style, a.lang, chunk=a.chunk, order=a.order,
                            split_at=a.split_at)  # (a budget that is not one: --keep 0 or -1)
        except (CutoffError, ValueError) as e:
            raise SystemExit(f"basal-navigate: {e}") from None
        if a.query is not None:
            try:
                r = nav.search(a.query, k=a.k)
            except SplitError as e:
                raise SystemExit(f"basal-navigate: {e}") from None
            if a.json:
                print(json.dumps(r, ensure_ascii=False, indent=1))
                return
            for n, h in enumerate(r["passages"], 1):
                print(f"{n:>3}  {h['score']:.3f}  {h['id']}  {h['text'][:100]}")
            print(f"{r['latency_ms']:.0f} ms, {sum(s['requests'] for s in r['stages'])} requests", file=sys.stderr)
            return
        try:  # read as they go (a pipe too); a line that is not a JSON object stops it with its place
            for n, q in records(a.queries, objects=True):
                query, pin, extra = _query_line(q, f"--queries {a.queries}:{n}")
                try:
                    r = nav.search(query, k=a.k, pin=pin, extra=extra)
                except SplitError as e:
                    raise SystemExit(f"basal-navigate: --queries {a.queries}:{n}: {e}") from None
                print(json.dumps({"id": q.get("id"), "passages": [h["id"] for h in r["passages"]],
                                  "scores": [h["score"] for h in r["passages"]], "latency_ms": r["latency_ms"],
                                  "stages": [{k: v for k, v in s.items() if k != "kept"} for s in r["stages"]]},
                                 ensure_ascii=False), flush=True)
        except JSONLError as e:
            raise SystemExit(f"basal-navigate: --queries {e}") from None
        except OSError as e:
            raise SystemExit(f"basal-navigate: --queries {a.queries}: {e.strerror or e}") from None


if __name__ == "__main__":
    main()
