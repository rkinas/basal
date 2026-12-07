"""A calibrated cut-off for how many pages basal-navigate opens (3.0): per level of the tree, the smallest score a branch
needs to be opened, fitted on your labelled queries so that the page that holds the answer survives every level with
probability at least `coverage` on queries like them (split conformal, a union bound over the levels).

  basal-navigate calibrate tree.jsonl labels.jsonl --url http://127.0.0.1:8000 --coverage 0.9 -o cutoff.json
  basal-navigate search tree.jsonl "How long does a visa take?" --levels @cutoff.json

Labels (JSONL): {"id"?, "query" | "turns", "pages": [page ids] | "passages": [passage ids]}: the pages that hold the
answer (a passage counts its page). The queries must be like those the search will get: the guarantee is over
queries drawn the same way (exchangeable), for this tree, this model and these settings.

Method. The labelled queries are split at random into FIT and CERT (--cert-share). Level by level from the top, every
FIT query whose answer pages are still reachable is searched down to that level, with the levels above it already
cut, as the search will be, and the score of its best answer branch there (the page itself, or the topic or section
above it) is kept. With n such scores and alpha_d = (1 - coverage) / L for the L levels down to the deepest answer
page, the level's cut-off is the k-th smallest, k = floor((n + 1) * alpha_d): a new query's answer branch scores at
least that with probability at least 1 - alpha_d, so all L levels keep it with probability at least `coverage`. When
n < 1 / alpha_d - 1 there is no such quantile: the calibration stops and says how many queries the level needs. Each
level keeps the branches at or above its cut-off ("min_p"), at least one, at most --max-keep ("keep"; the cap can only
cost coverage, and CERT measures it with the cap). Deeper levels (inside a page) keep the given --levels.

The file holds the levels for `--levels @cutoff.json`, the model it was fitted with (GET /v1/models), the tree's
sha256, the settings, and a report on CERT: coverage, pages opened, and the same for the given --levels. A search with
it on another model stops unless --force (the scores are that model's); another tree or other settings warn.
"""
import datetime
import hashlib
import json
import math
import random
import statistics
from fractions import Fraction

from .jsonl import JSONLError, records
from .navigate import Navigator, select
from .textio import open_text

FORMAT = 1
SETTINGS = ("style", "lang", "chunk", "order", "turns", "wording")


class CutoffError(ValueError):
    """Labels or a calibration that cannot give a cut-off: what is wrong and what to change."""


def page_of(tree, i):
    """The page a node is on: itself or its nearest ancestor of kind "page" (a tree without pages: the node's parent,
    or the node at the top)."""
    j = i
    while j is not None:
        if tree.nodes[j].get("kind") == "page":
            return j
        j = tree.nodes[j].get("parent")
    return tree.nodes[i].get("parent") if tree.leaf(i) and tree.nodes[i].get("parent") is not None else i


def path_of(tree, i):
    """The ids from the top of the tree down to node i."""
    out = []
    while i is not None:
        out.append(i)
        i = tree.nodes[i].get("parent")
    return out[::-1]


def read_labels(path, tree):
    """[{"line", "id", "query", "gold": {page ids}}] of a labels file; CutoffError naming the line of a bad one."""
    out = []
    try:
        for n, rec in records(path, objects=True):
            if "turns" in rec and rec["turns"] is not None:
                query = rec["turns"]
                if not isinstance(query, list) or not query or not all(
                        isinstance(t, str) or isinstance(t, dict) and isinstance(t.get("text"), str)
                        and (t.get("role") is None or isinstance(t.get("role"), str)) for t in query):
                    raise CutoffError(f'{path}:{n}: "turns" must be a non-empty list of texts or '
                                      '{"role", "text"} objects')
            else:
                query = rec.get("query")
                if not isinstance(query, str) or not query:
                    raise CutoffError(f"{path}:{n}: a label needs a \"query\" (or \"turns\")")
            given = []
            for field in ("pages", "passages"):
                val = rec.get(field)
                if val is not None:
                    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                        raise CutoffError(f'{path}:{n}: "{field}" must be a list of node ids')
                    given += [(field, x) for x in val]
            if not given:
                raise CutoffError(f"{path}:{n}: a label needs \"pages\" or \"passages\" (the pages with the answer)")
            gold = set()
            for field, x in given:
                if x not in tree.nodes:
                    raise CutoffError(f"{path}:{n}: {field}: {x!r} is not a node of the tree")
                if field == "passages" and not tree.leaf(x):
                    raise CutoffError(f"{path}:{n}: passages: {x!r} is not a passage (it has children)")
                gold.add(page_of(tree, x))
            if any(tree.leaf(g) for g in gold):
                raise CutoffError(f"{path}:{n}: an answer page must have passages under it, as the tree's pages do")
            out.append({"line": n, "id": rec.get("id", n), "query": query, "gold": gold})
    except JSONLError as e:
        raise CutoffError(str(e)) from None
    if not out:
        raise CutoffError(f"{path}: no labelled queries")
    return out


def needed(alpha):
    """The fewest scores whose floor((n + 1) * alpha)-th smallest exists: n >= 1 / alpha - 1."""
    return math.ceil(1 / alpha - 1)


def cutoff(scores, alpha):
    """The split-conformal cut-off of answer-branch scores at miscoverage alpha (a Fraction): the
    floor((n + 1) * alpha)-th smallest; CutoffError when n is too small for it to exist."""
    n = len(scores)
    k = math.floor((n + 1) * alpha)
    if k < 1:
        raise CutoffError(f"{n} queries, fewer than the {needed(alpha)} that miscoverage {float(alpha):.4g} needs")
    return sorted(scores)[k - 1]


def tree_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _base(levels, depth):
    return dict(levels[min(depth, len(levels) - 1)])


def reached(tree, trace, gold):
    """The answer pages a traced search opened (kept at their own level)."""
    kept = {i for t in trace for i in t["kept"]}
    return {g for g in gold if g in kept}


def calibrate(client, tree, labels, coverage=0.9, max_keep=50, levels=None, settings=None, cert_share=0.5, seed=0):
    """The cut-off levels and the report (module docstring) -> {"levels", "fitted", "report"}; CutoffError when the
    labels are too few for `coverage` at a level."""
    if not 0 < coverage < 1:
        raise CutoffError(f"--coverage must be between 0 and 1, not {coverage}")
    if not 0 <= cert_share < 1:
        raise CutoffError(f"--cert-share must be at least 0 and below 1, not {cert_share}")
    if max_keep < 1:
        raise CutoffError(f"--max-keep must be at least 1, not {max_keep}")
    base = [dict(b) for b in (levels or [{"keep": 10}])]
    settings = {k: v for k, v in (settings or {}).items() if v is not None}  # (unset: Navigator's defaults)
    order = list(range(len(labels)))
    random.Random(seed).shuffle(order)
    n_cert = round(len(labels) * cert_share)
    cert, fit = [labels[i] for i in sorted(order[:n_cert])], [labels[i] for i in sorted(order[n_cert:])]
    paths = {g: path_of(tree, g) for q in labels for g in q["gold"]}
    depth = max(len(paths[g]) for q in labels for g in q["gold"])  # levels down to the deepest answer page
    alpha = (1 - Fraction(str(coverage))) / depth
    cut, fitted, alive, requests = [], [], {q["line"]: set(q["gold"]) for q in fit}, 0
    for d in range(depth):
        nav = Navigator(client, tree, levels=cut + [{"keep": max_keep, "min_p": 0.0}], **settings)
        scores, rankings, lost = [], {}, 0
        for q in fit:
            pages = {g for g in alive[q["line"]] if len(paths[g]) > d}  # (an answer page above this level is reached)
            if not pages:
                continue
            trace = []
            r = nav.search(q["query"], trace=trace, depth_limit=d)
            requests += sum(s["requests"] for s in r["stages"])
            level = trace[-1] if trace and trace[-1]["depth"] == d else None
            ranking = dict(level["ranking"] or []) if level else {}
            branches = {paths[g][d] for g in pages}
            score = max((ranking[b] for b in branches if b in ranking), default=None)
            if score is None:  # the levels above pruned its answer pages in this pass, though they kept them in the
                # last: the server's scores moved between the passes (a warm state cache, other queries in between).
                # Lost at a level above, as for a new query; this level is fitted on the others.
                alive[q["line"]] = {g for g in alive[q["line"]] if len(paths[g]) <= d}
                lost += 1
                continue
            scores.append(score)
            rankings[q["line"]] = (level["ranking"], pages)
        try:
            t = cutoff(scores, alpha)
        except CutoffError as e:
            raise CutoffError(f"depth {d} (level {d + 1} of {depth}): {e}: coverage {coverage} over {depth} levels "
                              f"needs at least {needed(alpha)} FIT queries whose answer is at or below this level; give "
                              "more labelled queries, a lower --coverage, or a lower --cert-share") from None
        level = {"min_p": float(t), "keep": max_keep}
        cut.append(level)
        fitted.append({"depth": d, "n": len(scores), "alpha": float(alpha), "k": math.floor((len(scores) + 1) * alpha),
                       "threshold": float(t), "lost": lost})
        for line, (ranking, pages) in rankings.items():  # the answer pages still reachable below the cut
            kept = {i for i, _ in select(ranking, level)}
            alive[line] = {g for g in alive[line] if len(paths[g]) <= d or paths[g][d] in kept}
    out_levels = cut + [_base(base, d) for d in range(depth, max(depth + 1, len(base)))]
    report = {"fit": len(fit), "cert": len(cert), "calibration_requests": requests}
    if cert:
        report["cert_cutoff"] = evaluate(client, tree, cert, out_levels, depth, settings)
        report["cert_given_levels"] = evaluate(client, tree, cert, base, depth, settings)
    return {"levels": out_levels, "fitted": fitted, "report": report}


def evaluate(client, tree, queries, levels, depth, settings):
    """A search of each query with `levels`, down to the answer pages' level: the share that opens an answer page,
    and the pages opened per query."""
    nav = Navigator(client, tree, levels=levels, **settings)
    hits, opened, requests = 0, [], 0
    for q in queries:
        trace = []
        r = nav.search(q["query"], trace=trace, depth_limit=depth - 1)
        requests += sum(s["requests"] for s in r["stages"])
        hits += bool(reached(tree, trace, q["gold"]))
        opened.append(sum(tree.nodes[i].get("kind") == "page" for t in trace for i in t["kept"]))
    q90 = sorted(opened)[min(len(opened) - 1, math.ceil(0.9 * len(opened)) - 1)]
    return {"coverage": round(hits / len(queries), 4), "queries": len(queries), "pages_mean": round(
        statistics.fmean(opened), 2), "pages_p90": q90, "pages_max": max(opened), "requests": requests}


def model_entry(client):
    """The served model's identity (GET /v1/models): name, revision, mode and its noul temperature."""
    try:
        m = (client.models() or [{}])[0]
    except Exception:  # noqa: BLE001  (another server, an old one)
        return None
    return {"name": m.get("name"), "revision": m.get("revision"), "mode": m.get("mode"),
            "noul_temperature": (m.get("temperature_per_prim") or {}).get("noul")}


def write_file(path, result, coverage, labels_path, tree_path, model, settings, seed, cert_share):
    from .jsonl import write_json
    write_json(path, {"basal_navigate_cutoff": FORMAT, "coverage": coverage, "levels": result["levels"],
                      "model": model, "tree": {"file": str(tree_path), "sha256": tree_sha(tree_path)},
                      "settings": {k: settings.get(k) for k in SETTINGS},
                      "fitted_on": {"labels": str(labels_path), "seed": seed, "cert_share": cert_share,
                                    "date": datetime.date.today().isoformat(), "levels": result["fitted"]},
                      "report": result["report"]}, indent=1)


LEVEL_KEYS = {"keep": 1, "chunk": 0, "min_p": None, "sure": None}  # a level's budget: whole numbers from 1 / 0, numbers


def check_levels(levels, where):
    """Levels given to --levels -> themselves, or CutoffError naming what is wrong: a list of at least one object (an
    empty list searched with the default budget, or failed later), whose keep and chunk are whole numbers (keep at
    least 1) and min_p and sure numbers."""
    if not isinstance(levels, list) or not levels or not all(isinstance(b, dict) for b in levels):
        raise CutoffError(f'{where}: the levels must be a list of objects, one per depth ([{{"keep": 10}}, ...])')
    for i, b in enumerate(levels):
        for k, low in LEVEL_KEYS.items():
            if k not in b:
                continue
            v = b[k]
            if v is None and low is None:
                continue
            if low is not None:
                ok = not isinstance(v, bool) and isinstance(v, int) and v >= low
                want = f"a whole number of at least {low}"
            else:
                ok = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
                want = "a number from 0 to 1"
            if not ok:
                raise CutoffError(f"{where}: level {i + 1}: {k} must be {want}, not {json.dumps(v)}")
    return levels


def load_levels(spec, client=None, tree_path=None, settings=None, force=False, warn=print):
    """--levels: JSON, or "@file": a list of levels or a cutoff file (checked against the served model, the tree and
    the settings: another model stops unless force; another tree or other settings warn)."""
    if not spec.startswith("@"):
        try:
            return check_levels(json.loads(spec), "--levels")
        except json.JSONDecodeError as e:
            raise CutoffError(f"--levels: not JSON: {e}") from None
    path = spec[1:]
    try:  # (saved on Windows too: Notepad's BOM, PowerShell 5's UTF-16)
        with open_text(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise CutoffError(f"--levels {spec}: {e}") from None
    if isinstance(data, list):
        return check_levels(data, f"--levels {spec}")
    if not isinstance(data, dict) or data.get("basal_navigate_cutoff") != FORMAT:
        raise CutoffError(f"--levels {spec}: not a list of levels or a basal-navigate calibrate file")
    if "levels" not in data:  # (a cut-off file edited by hand)
        raise CutoffError(f"--levels {spec}: a basal-navigate calibrate file without its \"levels\"")
    check_levels(data["levels"], f"--levels {spec}")
    want, have = data.get("model") or {}, model_entry(client) if client is not None else None
    if have is not None and want and (have["name"], have["revision"]) != (want.get("name"), want.get("revision")):
        msg = (f"--levels {spec} was fitted on {want.get('name')} (revision {want.get('revision')}), the server "
               f"serves {have['name']} (revision {have['revision']}): its cut-offs are scores of that model")
        if not force:
            raise CutoffError(msg + "; refit it, or --force")
        warn(f"warning: {msg} (--force)")
    elif have is not None and want and (have["mode"], have["noul_temperature"]) != (want.get("mode"),
                                                                                     want.get("noul_temperature")):
        warn(f"warning: --levels {spec}: fitted with mode {want.get('mode')} and noul temperature "
             f"{want.get('noul_temperature')}, the server has {have['mode']} and {have['noul_temperature']}: its "
             "scores may differ")
    if tree_path is not None and (data.get("tree") or {}).get("sha256") not in (None, tree_sha(tree_path)):
        warn(f"warning: --levels {spec} was fitted on another tree ({data['tree'].get('file')}); refit it for this one")
    other = [k for k in SETTINGS if (data.get("settings") or {}).get(k) != (settings or {}).get(k)]
    if other:
        warn(f"warning: --levels {spec} was fitted with other settings: {', '.join(other)}")
    return data["levels"]
