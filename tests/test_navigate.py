"""basal-navigate (basal/navigate.py, basal/navtree.py) without a model: a tree navigated through the rank question of
a stub server (Server.decide with position probabilities from the candidates' texts), budgets, pins, extra passages,
the last stage and its prior, dialog and Polish wording; the tree file; documents parsed into trees."""
import asyncio

import pytest

from basal import navigate
from basal.navigate import Navigator, Tree, select

from test_rank import relevance
from test_server import FakeServer


class Client:
    """The request(body) of basal.client.Basal, answered by a stub server in process."""

    def __init__(self, weight):
        self.srv, self.bodies = FakeServer(relevance(weight)), []

    def request(self, body):
        self.bodies.append(body)
        return asyncio.run(self.srv._run(body))


def passport(text):
    t = text.lower()
    return 1 + 8 * ("passport" in t) + 2 * ("travel" in t)


NODES = [
    {"id": "t1", "parent": None, "kind": "topic", "text": "Taxes: paying and filing"},
    {"id": "t2", "parent": None, "kind": "topic", "text": "Travel: passport and visas"},
    {"id": "t3", "parent": None, "kind": "topic", "text": "Health: doctors"},
    {"id": "p1", "parent": "t1", "kind": "page", "title": "Pay tax", "text": "Pay tax online"},
    {"id": "p1#1", "parent": "p1", "kind": "passage", "text": "Pay your tax online with a card."},
    {"id": "p1#2", "parent": "p1", "kind": "passage", "text": "Deadlines are in January."},
    {"id": "p2", "parent": "t1", "kind": "page", "title": "File", "text": "File a return"},
    {"id": "p2#1", "parent": "p2", "kind": "passage", "text": "File the return by April."},
    {"id": "p3", "parent": "t2", "kind": "page", "title": "Passport", "text": "Renew a passport"},
    {"id": "p3#s1", "parent": "p3", "kind": "section", "title": "Fees", "text": "Fees: card, cash"},
    {"id": "p3#1", "parent": "p3#s1", "kind": "passage", "text": "A passport costs 30.", "path": "Fees"},
    {"id": "p3#2", "parent": "p3", "kind": "passage", "text": "Renew your passport at the office."},
    {"id": "p4", "parent": "t2", "kind": "page", "title": "Visa", "text": "Visas for travel"},
    {"id": "p4#1", "parent": "p4", "kind": "passage", "text": "Visas take two weeks."},
    {"id": "p5", "parent": "t3", "kind": "page", "title": "Doctors", "text": "Find a doctor"},
    {"id": "p5#1", "parent": "p5", "kind": "passage", "text": "Call the clinic."},
]


def test_navigate_prunes_by_level_and_ranks_the_passages_reached():
    c = Client(passport)
    nav = Navigator(c, Tree(NODES), levels=[{"keep": 1}], final={"top": 3})
    r = nav.search("How do I renew my passport?", k=5)
    assert [s["kept"] for s in r["stages"][:-1]] == [["t2"], ["p3"], ["p3#s1"]]
    assert [s["requests"] for s in r["stages"]] == [1, 1, 0, 2]  # one section: no request; passages: screen + choice
    ids = [h["id"] for h in r["passages"]]
    assert set(ids) == {"p3#1", "p3#2"} and all("choice" in h for h in r["passages"])
    first = c.bodies[0]
    assert first["state"] == "User's question: How do I renew my passport?" and first["lang"] == "en"
    q = first["questions"]["topic"]
    assert q["instructions"].startswith("Is the page with the information") and q["label"] == "Topic"
    last = c.bodies[-1]["questions"]["passage"]
    assert [x["key"] for x in last["candidates"]] == ["p3#1", "p3#2"]  # reading order
    assert last["candidates"][0] == {"key": "p3#1", "text": "[Fees] A passport costs 30.",
                                     "group": "Passport > Fees"}
    assert last["candidates"][1]["group"] == "Passport" and last["top"] == 3 and last["chunk"] == 0
    assert last["choice_instructions"] == navigate.WORDS["en"]["question"]["choice"]
    pages = c.bodies[1]["questions"]["page"]["candidates"]
    assert pages == [{"key": "p3", "text": "Renew a passport", "group": "Travel: passport and visas"},
                     {"key": "p4", "text": "Visas for travel", "group": "Travel: passport and visas"}]


def test_navigate_pin_extra_multiply_and_sure():
    c = Client(passport)
    nav = Navigator(c, Tree(NODES), levels=[{"keep": 3, "sure": 0.8}, {"keep": 1}], final={"top": 0, "multiply": True})
    r = nav.search("passport renewal", k=10, pin=["p1", "nope"], extra=["p5#1", "p3"])
    assert r["stages"][0]["kept"] == ["t2"]  # the top topic is sure (9 / 10 + travel): only it
    last = c.bodies[-1]["questions"]["passage"]
    keys = [x["key"] for x in last["candidates"]]
    assert keys == ["p1#1", "p1#2", "p3#1", "p3#2", "p5#1"]  # pinned page p1, extra p5#1 (p3 is no passage)
    prior = last["prior"]
    # the nearest judged ancestor: pages p1 and p5 were not judged, their topics were (1 / 2 each); p3 was (9 / 10)
    assert prior["p1#1"] == prior["p5#1"] == pytest.approx(0.5) and prior["p3#2"] == pytest.approx(0.9)
    assert "choice" not in last.get("choice_instructions", "") and last["top"] == 0
    assert {h["id"] for h in r["passages"]} == set(keys)


def test_navigate_whole_level_within_budget_needs_no_request():
    c = Client(passport)
    nav = Navigator(c, Tree(NODES), levels=[{"keep": 10}], final={"top": 2})
    r = nav.search("passport")
    assert [s["requests"] for s in r["stages"][:-1]] == [0, 0, 0] and len(c.bodies) == 1
    assert len(c.bodies[0]["questions"]["passage"]["candidates"]) == 7


def test_navigate_dialog_and_polish_wording():
    c = Client(passport)
    nav = Navigator(c, Tree(NODES), levels=[{"keep": 1}], final={"top": 2})
    nav.search([{"role": "user", "text": "My passport expired."}, {"role": "assistant", "text": "Which one?"},
                "User: the blue one"])
    assert c.bodies[0]["state"] == ("Dialogue (the latest turn last):\nUser: My passport expired.\nAgent: Which one?\n"
                                    "User: the blue one")
    assert c.bodies[-1]["questions"]["passage"]["instructions"] == "Should the agent's next reply be based on {candidate}?"
    c = Client(passport)
    Navigator(c, Tree(NODES), levels=[{"keep": 1}], final={"top": 2}).search("Jak odnowić paszport?")
    q = c.bodies[0]["questions"]["topic"]
    assert c.bodies[0]["lang"] == "pl" and q["label"] == "Temat" and q["list_title"] == "Tematy"
    assert c.bodies[0]["state"] == "Pytanie użytkownika: Jak odnowić paszport?"
    assert c.bodies[-1]["questions"]["passage"]["choice_instructions"].startswith("Który fragment")


def test_select_budgets():
    r = [("a", 0.9), ("b", 0.5), ("c", 0.2)]
    assert select(r, {"keep": 2}) == r[:2]
    assert select(r, {"keep": 3, "min_p": 0.4}) == r[:2]
    assert select(r, {"keep": 3, "min_p": 0.95}) == r[:1]
    assert select(r, {"keep": 2, "sure": 0.8}) == r[:1] and select(r, {"keep": 2, "sure": 0.95}) == r[:2]


def test_tree_file_and_errors(tmp_path):
    t = Tree(reversed(NODES))  # children may come before their parents in the file
    assert t.roots == ["t3", "t2", "t1"] and t.leaves("t2") == ["p4#1", "p3#2", "p3#1"]  # file order is reading order
    t = Tree(NODES)
    assert t.leaves("t2") == ["p3#1", "p3#2", "p4#1"] and t.leaf("p3#2") and not t.leaf("p3")
    t.save(tmp_path / "t.jsonl")
    assert Tree.load(tmp_path / "t.jsonl").nodes == t.nodes
    with pytest.raises(ValueError, match="duplicate"):
        Tree(NODES + [NODES[0]])
    with pytest.raises(ValueError, match="unknown parent"):
        Tree([{"id": "a", "parent": "x", "text": "a"}])
    with pytest.raises(ValueError, match="cycle"):
        Tree([{"id": "a", "parent": "b", "text": "a"}, {"id": "b", "parent": "a", "text": "b"}])


def test_navigate_passages_per_page_by_rank():
    nodes = [{"id": "root", "parent": None, "kind": "topic", "text": "All"}]
    for g, w in enumerate((1, 9, 5)):
        nodes.append({"id": f"p{g}", "parent": "root", "kind": "page", "text": f"page {w}"})
        nodes += [{"id": f"p{g}#{i}", "parent": f"p{g}", "kind": "passage", "text": f"text {i}"} for i in range(4)]
    c = Client(lambda t: float(t.split()[-1]) if t.startswith("page") else 1.0)
    nav = Navigator(c, Tree(nodes), levels=[{"keep": 1}, {"keep": 3, "min_p": 0}],
                    final={"top": 0, "per_page": [[1, 0], [2, 2]]})
    nav.search("q", pin=["p0#3"])
    keys = [x["key"] for x in c.bodies[-1]["questions"]["passage"]["candidates"]]
    # p1 ranked first: all 4; p2 second: its first 2; p0 third: none, but its pinned passage p0#3 still comes
    assert keys == ["p0#3", "p1#0", "p1#1", "p1#2", "p1#3", "p2#0", "p2#1"]


def test_navigate_pins_kept_at_their_level():
    """A pinned topic is kept and its pages compete within the page budget (not all its passages); a pinned page under
    a pruned topic still comes up at the page level."""
    c = Client(passport)
    nav = Navigator(c, Tree(NODES), levels=[{"keep": 1}, {"keep": 1}], final={"top": 0})
    r = nav.search("passport", pin=["t1", "p5"])
    assert r["stages"][0]["kept"] == ["t1", "t2"] and r["stages"][1]["kept"] == ["p3", "p5"]
    assert [x["key"] for x in c.bodies[1]["questions"]["page"]["candidates"]] == ["p1", "p2", "p3", "p4", "p5"]
    assert [x["key"] for x in c.bodies[-1]["questions"]["passage"]["candidates"]] == ["p3#1", "p3#2", "p5#1"]


def _items_tree():
    nodes = [{"id": f"t{t}", "parent": None, "kind": "topic", "text": f"Topic {t}", "title": f"Topic {t}"}
             for t in range(3)]
    for i in range(230):
        nodes += [{"id": f"p{i}", "parent": f"t{i % 3}", "kind": "page", "text": f"Page about item {i * 7 % 101}"},
                  {"id": f"p{i}#1", "parent": f"p{i}", "kind": "passage", "text": f"Item {i} costs {i % 13}."}]
    return Tree(nodes)


def _prompt_hash(prompt, ids):
    import hashlib
    p = int(hashlib.sha256("".join(map(chr, prompt)).encode()).hexdigest()[:8], 16) / 16 ** 8
    return [p, 1 - p][: len(ids)]


def test_navigate_split_at_off_by_default_one_request_per_level():
    """Default (split_at 0): every level goes out as one request whatever its size, so a server refuses a level above
    its --rank-max-candidates; split_at at or above a level's size sends the very same requests."""
    import json

    from basal.prompt import RequestError
    tree, runs = _items_tree(), []
    for kw in ({}, {"split_at": 0}, {"split_at": 230}, {"split_at": 10_000}):
        c = Client(lambda t: 1.0)
        c.srv.pos_probs = _prompt_hash
        r = Navigator(c, tree, levels=[{"keep": 3}, {"keep": 5}], final={"top": 0}, **kw).search("Which item costs 4?")
        runs.append((json.dumps(c.bodies), json.dumps(r["passages"]), [s["requests"] for s in r["stages"]]))
        assert [len(q["candidates"]) for b in c.bodies for q in b["questions"].values()] == [230, 5]
    assert all(x == runs[0] for x in runs)
    c = Client(lambda t: 1.0)
    c.srv.rank_max = 100
    with pytest.raises(RequestError, match="230 candidates, more than the 100 this server takes per request"):
        Navigator(c, tree, levels=[{"keep": 3}, {"keep": 5}], final={"top": 0}).search("Which item costs 4?")
    assert len(c.bodies) == 1
    c = Client(lambda t: 1.0)
    c.srv.rank_max = 100
    r = Navigator(c, tree, levels=[{"keep": 3}, {"keep": 5}], final={"top": 0}, split_at=100).search("Which item costs 4?")
    assert r["passages"] and [len(q["candidates"]) for b in c.bodies for q in b["questions"].values()] == [77, 77, 76, 5]


def test_navigate_split_at_level_in_parts_with_the_same_decisions():
    """split_at (experimental): a level with more candidates goes out as several requests, cut where the server's
    requests of `chunk` end: each candidate reads the same prompt (here every probability depends on the whole prompt),
    so the ranking is the one of a single request. A last stage that does not fit is refused, client side."""
    tree, runs = _items_tree(), []
    for split_at in (0, 120):
        c = Client(lambda t: 1.0)
        c.srv.pos_probs = _prompt_hash
        nav = Navigator(c, tree, levels=[{"keep": 3}, {"keep": 5}], final={"top": 0}, split_at=split_at)
        r = nav.search("Which item costs 4?", k=5)
        runs.append((r["passages"], [s["kept"] for s in r["stages"]],
                     [len(q["candidates"]) for b in c.bodies for q in b["questions"].values()]))
    assert runs[0][:2] == runs[1][:2]
    # 77 pages per topic (group): chunks of 50 + 27, 50 + 27, 50 + 26; parts of at most 120 candidates
    assert runs[0][2] == [230, 5] and runs[1][2] == [77, 77, 76, 5]
    nav = Navigator(Client(lambda t: 1.0), tree, levels=[{"keep": 3}, {"keep": 200}], final={"top": 0}, split_at=120)
    with pytest.raises(ValueError, match="last stage has 200 passages, more than split_at"):
        nav.search("Which item costs 4?")


def test_navigate_search_cli_settings_for_large_collections(tmp_path, monkeypatch, capsys):
    """basal-navigate search takes every setting of a large collection: levels, the last stage's per_page and
    multiply, and the experimental --split-at (off by default: one request per level)."""
    import json

    import basal.client
    clients = []

    class Stub(Client):
        def __init__(self, *_, **__):
            super().__init__(passport)
            clients.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False
    monkeypatch.setattr(basal.client, "Basal", Stub)
    tree = tmp_path / "tree.jsonl"
    Tree(NODES).save(tree)
    args = ["search", str(tree), "How do I renew my passport?", "--levels", '[{"keep": 2}, {"keep": 3}]', "--per-page",
            "[[1, 0], [2, 1]]", "--multiply", "--top", "0", "--final-chunk", "1", "--chunk", "1", "--json"]
    for extra, sizes in (([], [3]), (["--split-at", "2"], [2, 1])):
        clients.clear()
        navigate.main(args + extra)
        r = json.loads(capsys.readouterr().out)
        assert r["passages"] and r["stages"][0]["requests"] == 3  # 3 topics, the server's requests of 1
        assert [len(q["candidates"]) for b in clients[0].bodies[: len(sizes)] for q in b["questions"].values()][
            : len(sizes)] == sizes
        assert "prior" in clients[0].bodies[-1]["questions"]["passage"]
    assert navigate.parser().parse_args(["search", "t.jsonl", "q"]).split_at == 0
    sub = navigate.parser()._subparsers._group_actions[0].choices["search"]
    assert next(x for x in sub._actions if x.dest == "split_at").help.startswith("experimental")


def test_nodes_without_a_kind_and_of_kind_item_are_both_asked():
    """Both groups were sent as the question "item", the second replacing the first: the nodes without a kind were
    never ranked and so always pruned (hand-made trees). Each group is its own question now."""
    nodes = [{"id": "a", "parent": None, "text": "Travel: passport renewal"},
             {"id": "b", "parent": None, "kind": "item", "text": "Taxes: paying"},
             {"id": "c", "parent": None, "kind": "item", "text": "Health: doctors"},
             {"id": "a#1", "parent": "a", "kind": "passage", "text": "Renew your passport at the office."},
             {"id": "b#1", "parent": "b", "kind": "passage", "text": "Pay your tax online."},
             {"id": "c#1", "parent": "c", "kind": "passage", "text": "Call the clinic."}]
    c = Client(passport)
    r = Navigator(c, Tree(nodes), levels=[{"keep": 1}], final={"top": 0}).search("How do I renew my passport?", k=1)
    assert r["stages"][0]["kept"] == ["a"] and [h["id"] for h in r["passages"]] == ["a#1"]
    assert sorted(len(q["candidates"]) for q in c.bodies[0]["questions"].values()) == [1, 2]


def test_per_page_follows_the_pages_rank_when_sections_are_judged():
    """per_page bounds a page's passages by the page's rank (docs/NAVIGATE.md). When the sections were judged too, it
    counted per section by the section's rank among all sections: the top page lost the passages of its low-ranked
    section, and the second page kept one passage per section."""
    nodes = [{"id": "p1", "parent": None, "kind": "page", "title": "Passport", "text": "Passport renewal"},
             {"id": "p2", "parent": None, "kind": "page", "title": "Visa", "text": "Visa for travel"},
             {"id": "s1", "parent": "p1", "kind": "section", "title": "Fees", "text": "Passport fees"},
             {"id": "s2", "parent": "p1", "kind": "section", "title": "Hours", "text": "Opening hours"},
             {"id": "s3", "parent": "p2", "kind": "section", "title": "Rules", "text": "Visa passport rules"},
             {"id": "s4", "parent": "p2", "kind": "section", "title": "Contact", "text": "Contact"}]
    nodes += [{"id": f"{s}#{n}", "parent": s, "kind": "passage", "text": f"{t} {n}."}
              for s, t in (("s1", "Fees"), ("s2", "Hours"), ("s3", "Rules"), ("s4", "Contact")) for n in (1, 2)]
    nav = Navigator(Client(passport), Tree(nodes), levels=[{"keep": 10, "min_p": 0.0}],  # (min_p: every level judged)
                    final={"top": 0, "per_page": [[1, 0], [2, 1]]})
    r = nav.search("How do I renew my passport?", k=20)
    assert r["stages"][0]["requests"] and r["stages"][1]["requests"]  # pages and sections were judged
    got = sorted(h["id"] for h in r["passages"])
    assert got == ["s1#1", "s1#2", "s2#1", "s2#2", "s3#1"]  # every passage of the top page, the first of the second


def test_a_last_stage_over_split_at_ends_with_a_message(tmp_path, monkeypatch):
    """search --split-at N with a last stage over N passages (the default last stage, a choice, takes this path) was a
    ValueError traceback; it ends with the refusal's message, for one query and for --queries (naming the line)."""
    import basal.client

    class Stub(Client):
        def __init__(self, *_, **__):
            super().__init__(passport)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False
    monkeypatch.setattr(basal.client, "Basal", Stub)
    tree, queries = tmp_path / "tree.jsonl", tmp_path / "q.jsonl"
    Tree(NODES).save(tree)
    queries.write_text('{"id": "a", "query": "How do I renew my passport?"}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"basal-navigate: the last stage has \d+ passages, more than split_at \(1\)"):
        navigate.main(["search", str(tree), "How do I renew my passport?", "--split-at", "1"])
    with pytest.raises(SystemExit, match=r"--queries .*q.jsonl:1: the last stage has \d+ passages"):
        navigate.main(["search", str(tree), "--queries", str(queries), "--split-at", "1"])


@pytest.mark.parametrize("state_cache, order, warned", [
    ({"budget_bytes": 1, "disk": {"budget_bytes": 2}}, "state_first", True),
    ({"budget_bytes": 1, "disk": {"budget_bytes": 2}}, "candidates_first", False),
    ({"budget_bytes": 1, "disk": None}, "state_first", False),
    (None, "state_first", False),
    ("old server", "state_first", False),
])
def test_search_warns_when_its_order_shares_no_state_a_disk_tier_keeps(tmp_path, monkeypatch, capsys, state_cache,
                                                                         order, warned):
    """search --order state_first (the default) against a server that keeps its states on disk: one line on stderr
    (each list follows its query, so no list is shared between queries); nothing with candidates_first, without a
    disk tier, or from a server without GET /v1/capabilities (before 3.0). The search itself is unchanged."""
    import basal.client
    from basal.client import BasalError

    class Stub(Client):
        def __init__(self, *_, **__):
            super().__init__(passport)

        def capabilities(self):
            if state_cache == "old server":
                raise BasalError(404, "Not Found")
            return {"model": "m", "state_cache": state_cache}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False
    monkeypatch.setattr(basal.client, "Basal", Stub)
    tree = tmp_path / "tree.jsonl"
    Tree(NODES).save(tree)
    navigate.main(["search", str(tree), "How do I renew my passport?", "--order", order, "--top", "3", "--json"])
    out = capsys.readouterr()
    assert (navigate.ORDER_WARNING in out.err) == warned and "--order candidates_first" in navigate.ORDER_WARNING
    assert '"passages"' in out.out


def test_pinned_page_keeps_all_its_passages_past_page_cap():
    nav = Navigator(Client(passport), Tree(NODES), final={"per_page": [[1, 1]]})
    assert nav.cap(["p3#1", "p3#2"], {"p3": 0}, keep=["p3"]) == ["p3#1", "p3#2"]


def test_multiple_kinds_preserve_each_choice_order_when_screen_scores_disagree():
    class Judged:
        def request(self, body):
            ranks = {"topic": [("t2", .1, .9), ("t1", .99, .1)], "page": [("p1", .7, .8)]}
            assert set(body["questions"]) == set(ranks)
            return {"answers": {kind: {"ranking": [{"key": key, "score": score, "choice": choice}
                                                   for key, score, choice in rows]}
                                for kind, rows in ranks.items()}, "usage": {"requests": 1}}

    nav = Navigator(Judged(), Tree(NODES))
    ranked, count = nav.ask("query", "en", "question", {"topic": ["t1", "t2"], "page": ["p1"]}, 8, top=2)
    assert [key for key, _, _ in ranked] == ["p1", "t2", "t1"] and count == 1


# -- errors end with a message, and the API key from the environment (3.0.5) ---------------------------------------------
def _stub_basal(monkeypatch, seen, fail=None):
    import basal.client

    class Stub(Client):
        def __init__(self, *_, **kw):
            super().__init__(passport)
            seen.append(kw)

        def request(self, body):
            if fail is not None:
                raise fail
            return super().request(body)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False
    monkeypatch.setattr(basal.client, "Basal", Stub)


def test_build_errors_end_with_a_message_and_write_nothing(tmp_path):
    """A JSONL document whose id is another node's ("a#1", the first passage of "a"), a missing input, a missing
    output folder (checked before the build, which a PDF collection can take minutes over) and a negative --max-chars
    end with a message, not a traceback."""
    docs = tmp_path / "d.jsonl"
    docs.write_text('{"id": "a", "text": "Hello world."}\n{"id": "a#1", "text": "Other."}\n', encoding="utf-8")
    cases = [([str(docs), "-o", str(tmp_path / "t.jsonl")], "duplicate id 'a#1'.*give it another id"),
             ([str(tmp_path / "missing.md"), "-o", str(tmp_path / "t.jsonl")], "no such file or folder: .*missing.md"),
             ([str(docs), "-o", str(tmp_path / "nodir" / "t.jsonl")], "the folder .*nodir does not exist"),
             ([str(docs), "-o", str(tmp_path / "t.jsonl"), "--max-chars", "-5"], "0 \\(off\\) or more")]
    for argv, said in cases:
        with pytest.raises(SystemExit, match=said):
            navigate.main(["build"] + argv)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.jsonl"]


def test_search_errors_end_with_a_message(tmp_path, monkeypatch):
    import httpx

    from basal.client import BasalError
    tree = tmp_path / "tree.jsonl"
    Tree(NODES).save(tree)
    seen = []
    _stub_basal(monkeypatch, seen)
    with pytest.raises(SystemExit, match="keep must be a whole number of at least 1, not -1"):
        navigate.main(["search", str(tree), "passport?", "--keep", "-1"])
    with pytest.raises(SystemExit, match="keep must be a whole number of at least 1, not 0"):  # was run with 10
        navigate.main(["search", str(tree), "passport?", "--keep", "0"])
    with pytest.raises(SystemExit, match="the levels must be a list of objects"):  # was run with the default
        navigate.main(["search", str(tree), "passport?", "--levels", "[]"])
    with pytest.raises(SystemExit, match="the tree file .*missing.jsonl"):
        navigate.main(["search", str(tmp_path / "missing.jsonl"), "passport?"])
    with pytest.raises(SystemExit, match="--queries .*nofile.jsonl"):
        navigate.main(["search", str(tree), "--queries", str(tmp_path / "nofile.jsonl")])
    for fail, said in ((httpx.ConnectError("connection refused"), "connection refused"),
                       (BasalError(422, "chunk must be an integer"), "chunk must be an integer")):
        _stub_basal(monkeypatch, seen, fail)
        with pytest.raises(SystemExit, match=f"basal-navigate: http://127.0.0.1:8000: {said}"):
            navigate.main(["search", str(tree), "passport?"])


def test_calibrate_checks_its_output_folder_before_any_request(tmp_path, monkeypatch):
    tree = tmp_path / "tree.jsonl"
    Tree(NODES).save(tree)
    seen = []
    _stub_basal(monkeypatch, seen)
    with pytest.raises(SystemExit, match="the folder .*nodir does not exist"):
        navigate.main(["calibrate", str(tree), str(tmp_path / "labels.jsonl"), "-o", str(tmp_path / "nodir" / "c.json")])
    assert seen == []


@pytest.mark.parametrize("cmd", ["search", "calibrate"])
def test_navigate_reads_the_api_key_from_the_environment(tmp_path, monkeypatch, cmd):
    """basal-navigate took the key only from --api-key (the process list); like basal-run, basal-loadtest and
    basal-calibrate it reads $BASAL_API_KEY, and --api-key still wins."""
    tree = tmp_path / "tree.jsonl"
    Tree(NODES).save(tree)
    (tmp_path / "labels.jsonl").write_text('{"query": "passport?", "pages": ["p3"]}\n', encoding="utf-8")
    monkeypatch.setenv("BASAL_API_KEY", "from-env")
    for extra, want in (([], "from-env"), (["--api-key", "given"], "given")):
        seen = []
        _stub_basal(monkeypatch, seen, fail=RuntimeError("stop here"))
        argv = ["search", str(tree), "passport?"] if cmd == "search" else \
            ["calibrate", str(tree), str(tmp_path / "labels.jsonl"), "-o", str(tmp_path / "c.json")]
        with pytest.raises((RuntimeError, SystemExit)):
            navigate.main(argv + extra)
        assert seen and seen[0]["api_key"] == want
