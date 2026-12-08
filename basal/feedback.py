"""basal-feedback (3.0): the decisions people reviewed in production, as basal-calibrate input.

  basal-feedback decisions.jsonl labels.jsonl -o labelled.jsonl     # then: basal-calibrate labelled.jsonl ...

It joins basal-serve's decision log (--log-decisions with --log-requests and --review-sample, basal/decision_log.py)
with your reviewers' labels and writes the standard labelled input of basal-calibrate (docs/CALIBRATION.md): one
request per line, each labelled question with its "gold". The fit and the certification are basal-calibrate's,
unchanged.

Labels (JSONL): {"id": <the request's id: its X-Request-Id / request_id, or the body's "id">, "gold": {<question>:
<answer>, ...}} per line, the answers as basal-calibrate takes them (an option key, "yes" / "no", a level, labels);
other fields (a reviewer's name) are ignored.

What it keeps, and why:
- only the requests of the audit sample (their line's "review_sample" says "in"): a uniform sample of requests,
  automated and deferred decisions alike. Labels of the decisions basal deferred alone describe the uncertain tail
  and say nothing about the errors among the accepted ones, which is what a threshold certifies;
- one serving configuration (the line's "serving": model, revision, adapter, mode, layout, orders, calibration file,
  and from 3.0.5 the local model folder's content and the whole inference signature, decision_log.serving): by
  default the one of the log's last line (--serving all lists them), since another model, setting or calibration
  answered other probabilities. A line of an earlier release, without those fields, is of another configuration;
- one line per request: a "cache": "hit" line repeats a decision computed once, and a request logged twice (the same
  request_key: the request as sent, in its order, with its reading settings, its ids aside) is kept once. A line of an
  earlier release, without a request_key, is keyed from the request it stored (decision_log.request_key), and one
  that stored none is not joined: its request_sha256 sorted a question's levels and left out facts, think and
  early_exit, so it could name a request of another schema;
- the logged request as it was sent (its "request": the server needs --log-requests), with its "group" when it has
  one, its questions reduced to the labelled ones. A request with images or audio is left out: the log keeps them as
  their sha256 and size only, so basal-calibrate could not read it again.
Every line or label left out is counted and said; a label whose id names no kept request, or several, is named.
A label names a request by either of its ids: the labels of one request are merged, so it is written once, and a
question they answer differently is left out and named (by the request's id as written: the body's, else its
request id).
"""
import argparse
import json
import os
import secrets
import sys
from collections import Counter, OrderedDict
from pathlib import Path

from .decision_log import has_media, request_key
from .jsonl import JSONLError, records, write

REASONS = {
    "no_request": "logged without the request (start basal-serve with --log-requests)",
    "media": "with images or audio, which the log keeps as their sha256 and size only",
    "not_sampled": "not in the audit sample (or logged without --review-sample)",
    "other_serving": "served by another configuration",
    "cache_hit": "a response-cache hit (the decision repeated)",
    "repeat": "the same request logged again",
}


def serving_key(line):
    return json.dumps(line.get("serving") or {}, sort_keys=True)


def key_of(line):
    """A decision line's request identity: its request_key (3.0.5), else the key of the request it stored (a log of an
    earlier release), else None (an earlier line without its request: never joined)."""
    key = line.get("request_key")
    return key if isinstance(key, str) else request_key(line.get("request"))


def read_log(path):
    """The log's lines that are decision lines (a "request_sha256"), in order; JSONLError at a line that is not JSON."""
    out = []
    for n, rec in records(path, objects=True):
        if "request_sha256" in rec:
            out.append((n, rec))
    return out


def choose_serving(lines, which="latest"):
    """The serving configuration the join keeps: the log's last line's ("latest"), or the most frequent ("most")."""
    if not lines:
        return None
    if which == "most":
        return Counter(serving_key(r) for _, r in lines).most_common(1)[0][0]
    return serving_key(lines[-1][1])


def kept_lines(lines, serving):
    """The lines the join can use, one per request, and the count of each left out (REASONS)."""
    kept, dropped, seen = [], Counter(), set()
    for n, r in lines:
        if r.get("cache") == "hit":
            dropped["cache_hit"] += 1
        elif serving_key(r) != serving:
            dropped["other_serving"] += 1
        elif not (r.get("review_sample") or {}).get("in"):
            dropped["not_sampled"] += 1
        elif not isinstance(r.get("request"), dict):
            dropped["no_request"] += 1
        elif has_media(r["request"]):
            dropped["media"] += 1
        elif (key := key_of(r)) in seen:
            dropped["repeat"] += 1
        else:
            seen.add(key)
            kept.append((n, r))
    return kept, dropped


def read_labels(path):
    """{id: (line, gold)}; a label with no id or no gold object is an error with its line; a question whose gold is
    null is not labelled; two labels of one id are merged when they agree, and a question they disagree on is left
    out (returned in the conflicts)."""
    labels, conflicts = OrderedDict(), set()
    for n, rec in records(path, objects=True):
        ident, gold = rec.get("id"), rec.get("gold")
        if not isinstance(ident, (str, int)) or isinstance(ident, bool):
            raise JSONLError(f"{path}:{n}: a label needs an \"id\" (the request id or the body's id)")
        if not isinstance(gold, dict) or not gold:
            raise JSONLError(f"{path}:{n}: a label needs \"gold\": {{question: answer, ...}}")
        key = str(ident)
        gold = {q: v for q, v in gold.items() if v is not None}  # null: not labelled (labelled() leaves it out), so
        # it neither conflicts with another label of the question nor takes its place
        if key not in labels:
            labels[key] = (n, gold)
            continue
        first = labels[key][1]
        for q, v in gold.items():
            if q in first and first[q] != v:
                conflicts.add((key, q))
            first.setdefault(q, v)
    for key, (n, gold) in labels.items():
        labels[key] = (n, {q: v for q, v in gold.items() if (key, q) not in conflicts})
    return labels, sorted(conflicts)


def labelled(line, gold, ident=None):
    """The labelled request of a kept line: its request as sent, its id (the body's, else the request id, else ident:
    the id of the label that named it), its group as logged, only the labelled questions with their gold (without
    decision_rule, which never changes probabilities) -> (request, the label's questions it has not)."""
    req = json.loads(json.dumps(line["request"]))  # (a copy)
    raw_questions = req.get("questions") if isinstance(req.get("questions"), dict) else {}
    questions = {q: v for q, v in raw_questions.items() if isinstance(v, dict)}
    unknown = sorted(q for q in gold if q not in questions)
    req["questions"] = {
        q: {**{k: v for k, v in questions[q].items() if k != "decision_rule"}, "gold": gold[q]}
        for q in questions if gold.get(q) is not None
    }
    req["id"] = next((x for x in (line.get("id"), line.get("request_id"), ident) if x is not None), None)
    if line.get("group") is not None:
        req["group"] = line["group"]
    else:
        req.pop("group", None)
    return req, unknown


def join(log_path, labels_path, serving="latest"):
    """-> (labelled requests, report)."""
    lines = read_log(log_path)
    labels, conflicts = read_labels(labels_path)
    chosen = choose_serving(lines, serving)
    kept, dropped = kept_lines(lines, chosen)
    by_id = {}
    canonical = {key_of(r): r for _, r in kept}
    for _, r in lines:
        original = canonical.get(key_of(r))
        if original is None or serving_key(r) != serving_key(original):
            continue
        if not (r.get("review_sample") or {}).get("in") and r.get("cache") != "hit":
            continue
        # (a line without a request_id, as an older log or another writer has: matched by its body's id)
        for ident in {str(x) for x in (r.get("request_id"), r.get("id")) if x is not None}:
            by_id.setdefault(ident, []).append(original)
    # each label resolved to the kept request it names (kept lines are one per request key), by either of its ids,
    # so that the labels of one request are merged, and checked against each other, whichever id they used
    named, unmatched, ambiguous = OrderedDict(), [], []
    for ident, (n, gold) in labels.items():
        hits = by_id.get(ident, [])
        if not hits:
            unmatched.append(ident)
        elif len({key_of(r) for r in hits}) > 1:
            ambiguous.append(ident)
        else:
            named.setdefault(key_of(hits[0]), (hits[0], []))[1].append((ident, gold))
    out, unknown, clashes = [], [], set()
    for line, golds in named.values():
        first = golds[0][0]  # (the id of a label that named it)
        name = str(next(x for x in (line.get("id"), line.get("request_id"), first) if x is not None))  # (as labelled)
        gold, bad = {}, {q for ident, _ in golds for i, q in conflicts if i == ident}  # (two labels of one id)
        for _, g in golds:
            for q, v in g.items():
                if q in gold and gold[q] != v:
                    bad.add(q)
                gold.setdefault(q, v)
        clashes |= {(name, q) for q in bad}
        req, extra = labelled(line, {q: v for q, v in gold.items() if q not in bad}, first)
        unknown += [(name, q) for q in extra]
        if req["questions"]:
            out.append(req)
    report = {"log_lines": len(lines), "kept_lines": len(kept), "dropped": dict(dropped), "labels": len(labels),
              "labelled_requests": len(out), "labelled_decisions": sum(len(r["questions"]) for r in out),
              "unmatched": unmatched, "ambiguous": ambiguous, "unknown_questions": unknown,
              "conflicts": sorted(clashes),
              "serving": json.loads(chosen) if chosen else None,
              "servings": dict(Counter(serving_key(r) for _, r in lines))}
    return out, report


def summary(report, out):
    s = report["serving"] or {}
    lines = [f"basal-feedback: {report['labelled_requests']} labelled requests ({report['labelled_decisions']} "
             f"decisions) from {report['kept_lines']} of the log's {report['log_lines']} lines and "
             f"{report['labels']} labels -> {out}",
             f"  serving: {s.get('model')} (revision {s.get('revision')}, mode {s.get('mode')}, calibration "
             f"{(s.get('calibration_sha256') or 'none')[:12]}): calibrate with that model and mode"]
    for k, n in report["dropped"].items():
        lines.append(f"  left out: {n} lines {REASONS[k]}")
    for name, what in (("unmatched", "labels whose id names no kept request"),
                       ("ambiguous", "labels whose id names several requests")):
        if report[name]:
            lines.append(f"  {len(report[name])} {what}: {', '.join(report[name][:10])}"
                         + (" ..." if len(report[name]) > 10 else ""))
    if report["unknown_questions"]:
        lines.append(f"  {len(report['unknown_questions'])} labelled questions the request does not have: "
                     + ", ".join(f"{i}/{q}" for i, q in report["unknown_questions"][:10]))
    if report["conflicts"]:
        lines.append(f"  {len(report['conflicts'])} questions labelled differently by two labels, left out: "
                     + ", ".join(f"{i}/{q}" for i, q in report["conflicts"][:10]))
    return "\n".join(lines)


def _swap_ascii(name):
    return "".join(ch.swapcase() if ch.isascii() and ch.isalpha() else ch for ch in name)


def _dir_case_insensitive_readonly(parent):
    """Read-only fallback: probe case-insensitivity via existing entries or same-device ancestors without writing."""
    def _probe_entries(d):
        try:
            with os.scandir(d) as it:
                for e in it:
                    swapped = _swap_ascii(e.name)
                    if swapped == e.name:
                        continue
                    p = d / e.name
                    try:
                        os.stat(p)
                    except OSError:
                        continue
                    try:
                        return os.path.samefile(p, d / swapped)
                    except OSError:
                        return False
        except OSError:
            pass
        return None

    res = _probe_entries(parent)
    if res is not None:
        return res
    try:
        dev = os.stat(parent).st_dev
    except OSError:
        return False
    cur = parent
    while cur.parent != cur:
        try:
            p_st = os.stat(cur.parent)
        except OSError:
            break
        if p_st.st_dev != dev:
            break
        swapped = _swap_ascii(cur.name)
        if swapped != cur.name:
            try:
                return os.path.samefile(cur, cur.parent / swapped)
            except OSError:
                return False
        cur = cur.parent
    if cur != parent:
        res = _probe_entries(cur)
        if res is not None:
            return res
    return False


def _dir_case_insensitive(parent):
    """Probe whether an existing directory treats ASCII filename case identically."""
    parent = Path(parent)
    for _ in range(16):
        token = f".{os.getpid()}.{secrets.token_hex(8)}"
        lo = parent / (token + "a")
        hi = parent / (token + "A")
        try:
            fd_num = os.open(lo, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        except OSError:
            return _dir_case_insensitive_readonly(parent)
        try:
            os.close(fd_num)
            try:
                return hi.exists() and os.path.samefile(lo, hi)
            except OSError:
                return False
        finally:
            try:
                lo.unlink()
            except OSError:
                pass
    return _dir_case_insensitive_readonly(parent)


def _ci_equal(a, b):
    """Simple 1-to-1 case-insensitive name equality (avoids full Unicode casefold expansions like 'ß' -> 'ss')."""
    return len(a) == len(b) and a.lower() == b.lower()


def _split_existing(p):
    """Split a path into (deepest existing ancestor Path, tuple of trailing non-existent path parts)."""
    cur = Path(p)
    rel = []
    while True:
        try:
            if cur.exists():
                return cur, tuple(reversed(rel))
        except OSError:
            pass
        parent = cur.parent
        if parent == cur:
            return None, tuple(reversed(rel))
        rel.append(cur.name)
        cur = parent


def _common_existing(ra, rb):
    """Return (deepest common existing ancestor, tail_a, tail_b) for two resolved paths, or (None, (), ())."""
    def _chain(p):
        anc, rel = _split_existing(p)
        if anc is None:
            return []
        chain = []
        tail = list(rel)
        cur = anc
        while True:
            chain.append((cur, tuple(tail)))
            parent = cur.parent
            if parent == cur:
                break
            tail.insert(0, cur.name)
            cur = parent
        return chain

    chain_a = _chain(ra)
    chain_b = _chain(rb)
    for anc_a, tail_a in chain_a:
        for anc_b, tail_b in chain_b:
            try:
                if anc_a == anc_b or os.path.samefile(anc_a, anc_b):
                    return anc_a, tail_a, tail_b
            except OSError:
                continue
    return None, (), ()


def same_destination(a, b):
    """Whether two paths resolve to the same file (including symlinks, hard-link aliases, and case-insensitive
    directory aliases even when files or intermediate subdirectories do not exist yet)."""
    pa, pb = Path(a), Path(b)
    try:
        ra, rb = pa.resolve(), pb.resolve()
    except (OSError, RuntimeError):
        ra, rb = Path(os.path.abspath(pa)), Path(os.path.abspath(pb))
    if ra == rb:
        return True
    try:
        if pa.exists() and pb.exists() and os.path.samefile(pa, pb):
            return True
    except OSError:
        pass
    anc, tail_a, tail_b = _common_existing(ra, rb)
    if anc is not None:
        if tail_a == tail_b:
            return True
        if len(tail_a) == len(tail_b) and all(_ci_equal(x, y) for x, y in zip(tail_a, tail_b)):
            try:
                if anc.is_dir():
                    return _dir_case_insensitive(anc)
            except OSError:
                pass
    return False


def check_destinations(inputs, outputs):
    """Refuse colliding output paths or outputs colliding with inputs before reading or writing."""
    present_out = [(flag, path) for flag, path in outputs if path]
    for i, (f1, p1) in enumerate(present_out):
        for f2, p2 in present_out[i + 1:]:
            if same_destination(p1, p2):
                raise SystemExit(f"basal-feedback: {f1} {p1} and {f2} {p2} point to the same file: give two different paths")
    present_in = [(flag, path) for flag, path in inputs if path]
    for in_flag, in_p in present_in:
        for out_flag, out_p in present_out:
            if same_destination(in_p, out_p):
                raise SystemExit(f"basal-feedback: {out_flag} {out_p} and {in_flag} {in_p} point to the same file: give "
                                 "another output path")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="basal-feedback", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("log", help="basal-serve's --log-decisions file (with --log-requests and --review-sample)")
    ap.add_argument("labels", help='JSONL: {"id", "gold": {question: answer}} per line')
    ap.add_argument("-o", "--out", required=True, help="the labelled requests for basal-calibrate (JSONL)")
    ap.add_argument("--serving", choices=["latest", "most", "all"], default="latest",
                    help="the serving configuration to keep: that of the log's last line (default) or its most "
                         "frequent; all: list the configurations in the log and write nothing")
    ap.add_argument("--report", default=None, help="also write the counts as JSON to this file")
    a = ap.parse_args(argv)
    try:
        if a.serving == "all":
            for key, n in Counter(serving_key(r) for _, r in read_log(a.log)).most_common():
                print(f"{n:>8}  {key}")
            return 0
        check_destinations([("log", a.log), ("labels", a.labels)], [("--out", a.out), ("--report", a.report)])
        out, report = join(a.log, a.labels, a.serving)
    except (JSONLError, OSError) as e:
        raise SystemExit(f"basal-feedback: {e}") from None
    if not out:
        print(summary(report, a.out), file=sys.stderr)
        raise SystemExit("basal-feedback: no labelled request to write")
    try:
        write(a.out, out)
        if a.report:
            from .jsonl import write_json
            write_json(a.report, report, indent=1)
    except (JSONLError, OSError) as e:
        raise SystemExit(f"basal-feedback: {e}") from None
    print(summary(report, a.out), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
