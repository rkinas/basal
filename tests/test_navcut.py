"""basal-navigate calibrate (basal/navcut.py): the split-conformal cut-off of each level, exact (the floor((n + 1)
alpha)-th smallest, refused when n < 1 / alpha - 1), its coverage on CERT across many seeds of exchangeable synthetic
queries on a stub tree (the stub server scores a branch from a hash of the query and the branch: high when the
answer is below it, low otherwise), the search's own levels (the trace the calibration reads is the search's), the
labels, and the cut-off file under search --levels @file (another model stops, another tree or settings warn)."""
import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import sys
from fractions import Fraction

import pytest

from basal import navcut
from basal.navcut import CutoffError, calibrate, cutoff, needed, read_labels
from basal.navigate import Navigator, Tree, main
from tests.test_server import FakeServer

TOPICS, PAGES = 6, 5


def stub_tree():
    """6 topics of 5 pages of 2 passages: ids t<i>, t<i>p<j>, t<i>p<j>#<n>; every text carries its id."""
    nodes = []
    for t in range(TOPICS):
        nodes.append({"id": f"t{t}", "parent": None, "kind": "topic", "text": f"Topic t{t}"})
        for p in range(PAGES):
            page = f"t{t}p{p}"
            nodes.append({"id": page, "parent": f"t{t}", "kind": "page", "text": f"Page {page}"})
            nodes += [{"id": f"{page}#{n}", "parent": page, "kind": "passage", "text": f"Passage {page}#{n}"}
                      for n in (1, 2)]
    return Tree(nodes)


def unit(*parts):
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "big") / 2 ** 64


def score(query, text):
    """P(yes) for a candidate: on the answer's path (the query names its page "[t3p2]"), 0.15 + 0.85 u^0.4; else
    0.7 u^3, with u uniform from a hash of the query and the candidate."""
    target = re.search(r"\[(t\d+p\d+)\]", query).group(1)
    node = re.search(r"(t\d+(?:p\d+)?(?:#\d)?)$", text).group(1)
    u = unit(query, node)
    return 0.15 + 0.85 * u ** 0.4 if target.startswith(node) and (node == target or "p" not in node) else 0.7 * u ** 3


def answers(prompt, ids):
    s = "".join(map(chr, prompt))
    state = re.split(r"(?:State|Stan):\n", s, maxsplit=1)[1]
    query = state.split("\n", 1)[0]
    texts = dict(re.findall(r"^(\w+ \d+): (.*)$", state, re.M))
    q = re.split(r"(?:Question|Pytanie): ", s)[-1].split("\nOp", 1)[0]
    opts = re.findall(r"^[A-J]\. (.*)$", s, re.M)[-len(ids):]
    name = re.search(r"(\w+ \d+)", q)
    p = score(query, texts[name.group(1)]) if name else 0.5
    return [p if o in ("Yes", "Tak") else 1 - p for o in opts]


class Client:
    """basal.client.Basal's request(body) and models(), answered in process by the stub server."""

    def __init__(self, name="basal-test", revision="r1"):
        self.srv, self.n, self.entry = FakeServer(answers), 0, {"name": name, "revision": revision, "mode": "fast",
                                                                  "temperature_per_prim": {"noul": 1.0}}

    def request(self, body):
        self.n += 1
        return asyncio.run(self.srv._run(body))

    def models(self):
        return [self.entry]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def labels_for(n, seed):
    """n exchangeable queries: an answer page drawn at random, a query text unique to the seed and the query."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        page = f"t{rnd.randrange(TOPICS)}p{rnd.randrange(PAGES)}"
        out.append({"line": i + 1, "id": i, "query": f"Question {seed}-{i} [{page}]", "gold": {page}})
    return out


# the cut-off

def test_the_cutoff_is_the_conformal_quantile_and_too_few_are_refused():
    alpha = (1 - Fraction("0.9")) / 2  # 0.9 over 2 levels: 1/20 exactly
    assert alpha == Fraction(1, 20) and needed(alpha) == 19
    scores = [i / 100 for i in range(1, 20)]  # n = 19: k = floor(20 / 20) = 1, the smallest
    assert cutoff(scores, alpha) == 0.01
    assert cutoff([i / 100 for i in range(1, 39)], alpha) == 0.01  # n = 38: floor(39 / 20) = 1
    assert cutoff([i / 100 for i in range(1, 40)], alpha) == 0.02  # n = 39: floor(40 / 20) = 2
    with pytest.raises(CutoffError, match="18 queries, fewer than the 19 that miscoverage 0.05 needs"):
        cutoff(scores[:18], alpha)
    assert needed(Fraction(1, 10)) == 9 and needed(Fraction(1, 3)) == 2


def test_the_cutoff_covers_new_scores_at_the_stated_level_over_many_seeds():
    """The quantile alone, on i.i.d. scores: P(new score >= cut-off) >= 1 - alpha, averaged over 2,000 seeds of n=40
    (its exact mean is 1 - k/(n+1) = 1 - 2/41)."""
    alpha, held = Fraction(1, 20), []
    for seed in range(2000):
        rnd = random.Random(seed)
        t = cutoff([rnd.random() for _ in range(40)], alpha)
        held.append(sum(rnd.random() >= t for _ in range(50)) / 50)
    mean = statistics.fmean(held)
    assert mean >= 1 - 2 / 41 - 3 * statistics.stdev(held) / math.sqrt(len(held)) and mean >= 0.95 - 0.005, mean


def test_coverage_on_cert_holds_across_seeds_of_exchangeable_queries():
    """The whole calibration on the stub tree, 8 seeds of 120 queries (60 FIT, 60 CERT): CERT coverage at least the
    stated 0.8 within binomial noise, every seed, and on average; fewer pages opened than keep 10 would open."""
    tree, cov, results = stub_tree(), [], []
    for seed in range(8):
        r = calibrate(Client(), tree, labels_for(120, seed), coverage=0.8, max_keep=30, seed=seed)
        c = r["report"]["cert_cutoff"]
        sd = math.sqrt(0.8 * 0.2 / c["queries"])
        assert c["coverage"] >= 0.8 - 3 * sd, (seed, c)
        cov.append(c["coverage"])
        results.append(r)
    assert statistics.fmean(cov) >= 0.8 - 3 * math.sqrt(0.8 * 0.2 / (60 * 8)), cov
    r = results[0]
    assert [f["depth"] for f in r["fitted"]] == [0, 1] and all(f["alpha"] == 0.1 for f in r["fitted"])
    assert r["levels"][:2] == [{"min_p": f["threshold"], "keep": 30} for f in r["fitted"]] and r["levels"][2] == {"keep": 10}
    given = r["report"]["cert_given_levels"]  # keep 10 opens up to 10 pages; the cut-off fewer, as covered
    assert given["pages_mean"] > r["report"]["cert_cutoff"]["pages_mean"]


def test_the_search_with_the_cutoff_keeps_what_the_calibration_measured():
    """The levels in a search: the branches kept are those at or above each level's cut-off (at least one, at most
    keep), and a query's answer page is opened exactly when the report counts it."""
    tree, client = stub_tree(), Client()
    r = calibrate(client, tree, labels_for(80, 3), coverage=0.8, max_keep=30, seed=3, cert_share=0.5)
    nav = Navigator(client, tree, levels=r["levels"])
    hits, cert = 0, [q for q in labels_for(80, 3)]
    order = list(range(80))
    random.Random(3).shuffle(order)
    cert = [cert[i] for i in sorted(order[:40])]
    for q in cert:
        trace = []
        nav.search(q["query"], trace=trace, depth_limit=1)
        for level, t in zip(trace, r["fitted"]):
            assert all(s >= t["threshold"] for i, s in level["ranking"] if i in level["kept"]) or len(level["kept"]) == 1
            assert len(level["kept"]) <= 30
        hits += bool(navcut.reached(tree, trace, q["gold"]))
    assert hits / len(cert) == r["report"]["cert_cutoff"]["coverage"]


def test_scores_that_move_between_passes_lose_a_query_instead_of_stopping(monkeypatch):
    """calibrate searches each FIT query again from the top at every level. When the server's scores move between
    passes (a warm --state-cache-gb server: up to 0.036 in NAVIGATE.md), the answer branch that sat at a level's
    cut-off can fall below it in the next pass. That query's answer page is then lost at the level above, as it would be
    for a new query, and the level below is fitted on the others, counting it as lost, instead of the run stopping
    with "cannot happen" after hundreds of requests."""
    drift, cut = [0.0], navcut.cutoff
    here = sys.modules[__name__]
    exact = here.score

    def moved(scores, alpha):  # after the first level's pass every score is 0.003 lower
        drift[0] = 0.003
        return cut(scores, alpha)
    monkeypatch.setattr(navcut, "cutoff", moved)
    monkeypatch.setattr(here, "score", lambda query, text: max(1e-6, exact(query, text) - drift[0]))
    lost = []
    for seed in range(4):
        drift[0] = 0.0
        r = calibrate(Client(), stub_tree(), labels_for(120, seed), coverage=0.8, max_keep=30, seed=seed)
        assert [f["depth"] for f in r["fitted"]] == [0, 1] and r["fitted"][0]["lost"] == 0
        f = r["fitted"][1]
        lost.append(f["lost"])
        assert f["n"] + f["lost"] <= 60 and r["report"]["cert_cutoff"]["queries"] == 60
    assert lost == [1, 0, 0, 1], lost  # (seeds 0 and 3 put an answer branch at the cut-off below its level's top one)


def test_too_few_queries_for_the_coverage_are_refused():
    with pytest.raises(CutoffError, match=r"depth 0 \(level 1 of 2\): 10 queries, fewer than the 19 that miscoverage "
                                          r"0.05 needs: coverage 0.9 over 2 levels needs at least 19 FIT queries"):
        calibrate(Client(), stub_tree(), labels_for(20, 0), coverage=0.9)  # 10 FIT
    with pytest.raises(CutoffError, match="--coverage"):
        calibrate(Client(), stub_tree(), labels_for(20, 0), coverage=1.0)


# labels

def test_labels_name_pages_or_passages(tmp_path):
    tree = stub_tree()
    f = tmp_path / "labels.jsonl"
    f.write_text("\n".join(json.dumps(x) for x in [
        {"id": "a", "query": "q1", "pages": ["t1p2"]}, {"turns": [{"role": "user", "text": "q2"}], "passages": ["t3p0#2"]},
        {"query": "q3", "pages": ["t0p0"], "passages": ["t0p1#1"]}]) + "\n", encoding="utf-8")
    got = read_labels(f, tree)
    assert [x["gold"] for x in got] == [{"t1p2"}, {"t3p0"}, {"t0p0", "t0p1"}] and got[0]["id"] == "a"
    for line, why in [({"query": "q"}, 'needs "pages" or "passages"'), ({"pages": ["t0p0"]}, 'needs a "query"'),
                      ({"query": "q", "pages": ["nope"]}, "'nope' is not a node of the tree"),
                      ({"query": "q", "passages": ["t0p0"]}, "is not a passage")]:
        f.write_text(json.dumps(line) + "\n", encoding="utf-8")
        with pytest.raises(CutoffError, match=re.escape(why)):
            read_labels(f, tree)
    f.write_text('{"query": \n', encoding="utf-8")
    with pytest.raises(CutoffError, match=r"labels.jsonl:1: not JSON"):
        read_labels(f, tree)


# the file and search --levels @file

@pytest.fixture
def served(monkeypatch):
    """basal.client.Basal replaced by the stub (the CLI's client), its model settable."""
    import basal.client
    made = {"name": "basal-test"}
    monkeypatch.setattr(basal.client, "Basal", lambda *a, **k: Client(made["name"]))
    return made


def test_the_cli_writes_the_cutoff_and_search_reads_it(tmp_path, served, capsys):
    tree_file, labels, out = tmp_path / "tree.jsonl", tmp_path / "labels.jsonl", tmp_path / "cutoff.json"
    stub_tree().save(tree_file)
    labels.write_text("".join(json.dumps({"query": q["query"], "pages": sorted(q["gold"])}) + "\n"
                              for q in labels_for(100, 5)), encoding="utf-8")
    main(["calibrate", str(tree_file), str(labels), "-o", str(out), "--coverage", "0.8", "--max-keep", "20"])
    err = capsys.readouterr().err
    assert "depth 0: 50 FIT queries, cut-off" in err and "CERT, cut-off: coverage" in err
    f = json.loads(out.read_text(encoding="utf-8"))
    assert f["basal_navigate_cutoff"] == 1 and f["coverage"] == 0.8 and len(f["levels"]) == 3
    assert f["model"]["name"] == "basal-test" and f["tree"]["sha256"] == navcut.tree_sha(tree_file)
    assert f["settings"] == {"style": None, "lang": None, "chunk": 50, "order": "state_first", "turns": None,
                             "wording": None}
    assert f["report"]["cert_cutoff"]["queries"] == 50 and f["fitted_on"]["levels"][0]["n"] == 50

    main(["search", str(tree_file), "Question 5-0 [t2p1]", "--levels", f"@{out}", "--top", "0"])
    assert "warning" not in capsys.readouterr().err

    served["name"] = "another-model"
    with pytest.raises(SystemExit, match=r"fitted on basal-test \(revision r1\), the server serves another-model.*--force"):
        main(["search", str(tree_file), "q [t0p0]", "--levels", f"@{out}"])
    main(["search", str(tree_file), "q [t0p0]", "--levels", f"@{out}", "--force", "--top", "0"])
    err = capsys.readouterr().err
    assert "warning: --levels" in err and "another-model" in err and "(--force)" in err
    served["name"] = "basal-test"
    main(["search", str(tree_file), "q [t0p0]", "--levels", f"@{out}", "--chunk", "20", "--top", "0"])
    assert "was fitted with other settings: chunk" in capsys.readouterr().err
    tree_file.write_text(tree_file.read_text(encoding="utf-8") + json.dumps(
        {"id": "t9", "parent": None, "kind": "topic", "text": "Topic t9"}) + "\n", encoding="utf-8")
    main(["search", str(tree_file), "q [t0p0]", "--levels", f"@{out}", "--top", "0"])
    assert "was fitted on another tree" in capsys.readouterr().err


def test_levels_from_a_file_of_levels_and_bad_files(tmp_path):
    f = tmp_path / "levels.json"
    f.write_text('[{"keep": 3}]', encoding="utf-8")
    assert navcut.load_levels(f"@{f}") == [{"keep": 3}]
    assert navcut.load_levels('[{"keep": 2}]') == [{"keep": 2}]
    f.write_text('{"something": 1}', encoding="utf-8")
    with pytest.raises(CutoffError, match="not a list of levels or a basal-navigate calibrate file"):
        navcut.load_levels(f"@{f}")
    with pytest.raises(CutoffError, match="No such file"):
        navcut.load_levels(f"@{tmp_path / 'missing.json'}")
    for empty in ([], {"basal_navigate_cutoff": navcut.FORMAT, "levels": []}):  # no level at all: refused (IndexError
        f.write_text(json.dumps(empty), encoding="utf-8")  # later, or the default budget)
        with pytest.raises(CutoffError, match="the levels must be a list of objects"):
            navcut.load_levels(f"@{f}")
    with pytest.raises(CutoffError, match="--levels: the levels must be a list of objects"):
        navcut.load_levels("[]")


def test_a_levels_file_saved_on_windows_is_read(tmp_path):
    """--levels @FILE as Notepad (a UTF-8 BOM) and PowerShell 5's > (UTF-16 with its BOM) save it, as the tree and the
    labels next to it are read."""
    f = tmp_path / "levels.json"
    f.write_bytes(b"\xef\xbb\xbf" + b'[{"keep": 3}]')
    assert navcut.load_levels(f"@{f}") == [{"keep": 3}]
    f.write_bytes('[{"keep": 4}]\r\n'.encode("utf-16"))
    assert navcut.load_levels(f"@{f}") == [{"keep": 4}]


def test_search_inputs_that_are_wrong_stop_with_a_message(tmp_path, served):
    """A wrong --levels, --per-page or --queries line stops basal-navigate search with what is wrong (SystemExit), as
    the other inputs do, not a traceback; "pin": null is no pin."""
    tree_file = tmp_path / "tree.jsonl"
    stub_tree().save(tree_file)
    search = ["search", str(tree_file), "Question 0-0 [t2p1]", "--top", "0"]
    for levels, said in [('{"keep": 3}', "must be a list of objects"), ("[3]", "must be a list of objects"),
                         ('[{"keep": "3"}]', 'level 1: keep must be a whole number of at least 1, not "3"'),
                         ('[{"keep": 2}, {"min_p": "x"}]', "level 2: min_p must be a number"),
                         ('[{"keep": 2', "--levels: not JSON")]:
        with pytest.raises(SystemExit, match=re.escape(said)):
            main(search + ["--levels", levels])
    for per_page, said in [("[[3", "--per-page: not JSON"), ('{"a": 1}', "pairs of whole numbers"),
                           ("[[3, -1]]", "pairs of whole numbers")]:
        with pytest.raises(SystemExit, match=re.escape(said)):
            main(search + ["--per-page", per_page])
    f = tmp_path / "cut.json"
    f.write_text(json.dumps({"basal_navigate_cutoff": navcut.FORMAT, "coverage": 0.9}), encoding="utf-8")
    with pytest.raises(CutoffError, match='a basal-navigate calibrate file without its "levels"'):
        navcut.load_levels(f"@{f}")
    queries = tmp_path / "queries.jsonl"
    for line, said in [({"id": 1}, 'queries.jsonl:2: needs a "query"'), ({"turns": [{"role": "user"}]}, '"turns"'),
                       ({"query": "q [t0p0]", "pin": "t0"}, '"pin" must be a list of node ids')]:
        queries.write_text(json.dumps({"query": "q [t0p0]"}) + "\n" + json.dumps(line) + "\n", encoding="utf-8")
        with pytest.raises(SystemExit, match=re.escape(said)):
            main(["search", str(tree_file), "--queries", str(queries), "--top", "0"])
    queries.write_text(json.dumps({"id": "a", "query": "q [t0p0]", "pin": None, "extra": None}) + "\n", encoding="utf-8")
    main(["search", str(tree_file), "--queries", str(queries), "--top", "0"])


def test_the_calibration_needs_labels_too_few_for_the_coverage_say_so(tmp_path, served):
    tree_file, labels = tmp_path / "tree.jsonl", tmp_path / "labels.jsonl"
    stub_tree().save(tree_file)
    labels.write_text("".join(json.dumps({"query": q["query"], "pages": sorted(q["gold"])}) + "\n"
                              for q in labels_for(30, 1)), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"^basal-navigate calibrate: depth 0 .* needs at least 19 FIT queries"):
        main(["calibrate", str(tree_file), str(labels), "-o", str(tmp_path / "c.json")])
    assert not (tmp_path / "c.json").exists()
