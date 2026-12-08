"""basal-fit-decisions: the exact threshold sweep, the grouped deterministic split without label leaks, the clustered
bootstrap and Holm's retention, the refusals, and the whole fit / evaluate through a stub HTTP server and from saved
rows (CPU, no network beyond the local stub)."""
import itertools
import json
import math
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from basal import decision_rules as dr
from basal import fit_decisions as fd
from basal.server import to_items

COND = {"early_exit": None, "media": False, "reading": None}
SIG = dr.inference_signature({"mode": "eager", "engine_version": "3.0.0", "temperature_per_prim": {"noul": 1.1}})
HEADER = {"format": fd.ROWS_FORMAT, "experimental": True, "basal_version": "3.0.0", "inference_signature": SIG,
          "deterministic": True}


def row(space="late", p=0.5, gold=0, group="g0", part="train", line=1, rid=None, explicit=True, **over):
    t = over.pop("type", "noul")
    keys = over.pop("keys", ["true", "false"] if t == "noul" else ["0", "1", "2"])
    probs = [p, 1 - p] if t == "noul" else p
    r = dict(part=part, line=line, id=rid, question="q", answer_space=space, type=t,
             schema_hash=over.pop("schema_hash", ("a" if t == "noul" else "b") * 64), keys=keys, gold=gold,
             group=group, explicit_group=explicit, request=dict(COND), p=probs)
    r.update(over)
    assert fd.row_problem(r) is None, fd.row_problem(r)
    return r


def noul_rows(n=400, cut=0.7, seed=1, space="late", part="train", noise=0.1, **over):
    """P(true) uniform; the gold is true above `cut` (with `noise` flips): the best threshold is near `cut`."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        p = rng.random()
        gold = 0 if (p >= cut) != (rng.random() < noise) else 1
        out.append(row(space, p, gold, f"{space}-{part}-{i}", part, i + 1, **over))
    return out


def score_rows(n=400, seed=2, space="urg", part="train", by_round=True):
    """Three levels; the gold is the expected level rounded (round wins) or the argmax level (argmax wins)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        w = [rng.random() for _ in range(3)]
        p = [x / sum(w) for x in w]
        mu = sum(k * x for k, x in enumerate(p))
        gold = dr.round_level(mu, 3) if by_round else max(range(3), key=lambda k: p[k])
        out.append(row(space, p, gold, f"{space}-{part}-{i}", part, i + 1, type="score"))
    return out


def args(**over):
    a = dict(retention="bundle", alpha=0.05, draws=2000, seed=0, id=None)
    a.update(over)
    return SimpleNamespace(**a)


def write_rows(path, rows, header=HEADER):
    fd.save_rows(path, header, rows)
    return str(path)


# -- the sweep -------------------------------------------------------------------------------------------------------
def brute_force(rows):
    """Every partition "true iff p >= v" (and all false, when a threshold <= 1 can give it) -> the best accuracy."""
    ps = sorted({r["p"][0] for r in rows})
    best = 0
    for t in ps + ([math.inf] if ps[-1] < 1.0 else []):
        best = max(best, sum((r["p"][0] >= t) == (r["gold"] == 0) for r in rows))
    return best


def test_the_sweep_finds_the_most_accurate_threshold_exactly():
    rng = random.Random(3)
    for trial in range(60):
        n = rng.randint(1, 40)
        vals = [round(rng.random(), rng.choice([1, 2, 6]))] * 3 + [rng.random() for _ in range(n)]
        rows = [row(p=p, gold=rng.randint(0, 1)) for p in vals]
        t = fd.sweep(rows)
        assert 0.0 <= t <= 1.0
        got = sum((r["p"][0] >= t) == (r["gold"] == 0) for r in rows)
        assert got == brute_force(rows), trial
        rule = dr.Rule("s", "noul", "threshold", t)  # the served rule decides as the sweep counted
        assert sum(fd.correct(rule, r) for r in rows) == got


def test_the_sweep_splits_adjacent_floats_and_prefers_thresholds_near_one_half():
    a = 0.3
    b = math.nextafter(a, 1)
    rows = [row(p=a, gold=1), row(p=b, gold=0)]  # only a threshold in (a, b] is right on both
    t = fd.sweep(rows)
    assert a < t <= b and fd.midpoint(a, b) == b
    assert fd.midpoint(0.2, 0.4) == pytest.approx(0.3) and 0.2 < fd.midpoint(0.2, 0.4) <= 0.4
    # every threshold in (0.2, 0.8] is equally right: the one nearest 0.5 is the midpoint-free 0.5 region's
    rows = [row(p=0.2, gold=1), row(p=0.8, gold=0)]
    assert fd.sweep(rows) == fd.midpoint(0.2, 0.8)
    rows = [row(p=0.1, gold=1), row(p=0.2, gold=1), row(p=0.9, gold=0)]
    assert fd.sweep(rows) == fd.midpoint(0.2, 0.9)
    assert fd.sweep([row(p=1.0, gold=0), row(p=1.0, gold=1)]) <= 1.0  # no "all false" above 1


def test_thresholds_of_a_monotone_signal_follow_its_cut():
    for cut in (0.2, 0.5, 0.8):
        t = fd.sweep(noul_rows(800, cut, noise=0.0))
        assert abs(t - cut) < 0.01


# -- split -----------------------------------------------------------------------------------------------------------
def test_the_split_is_grouped_deterministic_and_reads_no_label():
    rows = noul_rows(3000)
    parts = [fd.split_of(r, False) for r in rows]
    again = [fd.split_of(dict(r, gold=1 - r["gold"], p=[0.5, 0.5], line=99), False) for r in rows]
    assert parts == again  # the group alone decides
    share = {p: parts.count(p) / len(parts) for p in ("fit", "gate", "final")}
    assert abs(share["fit"] - 0.6) < 0.04 and abs(share["gate"] - 0.2) < 0.04 and abs(share["final"] - 0.2) < 0.04
    same_group = [dict(r, group="one", line=i) for i, r in enumerate(rows[:50])]
    assert len({fd.split_of(r, False) for r in same_group}) == 1 and len({fd.fold_of(r) for r in same_group}) == 1
    with_test = [fd.split_of(r, True) for r in rows]
    assert set(with_test) == {"fit", "gate"} and abs(with_test.count("fit") / len(rows) - 0.8) < 0.04
    assert fd.split_of(dict(rows[0], part="test"), True) == "final"
    # a line without a given group is its own group, apart from a given group of the same text
    assert fd.group_key(row(group="7", explicit=False)) != fd.group_key(row(group="7"))


def test_no_label_leaks_across_fit_gate_and_final(tmp_path):
    rows = noul_rows(600) + score_rows(600)
    base = fd.fit_spaces(rows, args())[0]
    flip_final = [dict(r, gold=(r["gold"] + 1) % len(r["keys"])) if fd.split_of(r, False) == "final" else r
                  for r in rows]
    flipped = fd.fit_spaces(flip_final, args())[0]
    for s in base:  # FINAL labels change nothing that is fitted or retained
        for k in ("status", "method", "reason", "fit", "cv", "gate"):
            assert base[s].get(k) == flipped[s].get(k), (s, k)
        assert base[s]["candidate"] == flipped[s]["candidate"]
    flip_gate = [dict(r, gold=(r["gold"] + 1) % len(r["keys"])) if fd.split_of(r, False) == "gate" else r
                 for r in rows]
    gated = fd.fit_spaces(flip_gate, args())[0]
    for s in base:  # GATE labels change only the retention
        assert base[s]["cv"] == gated[s]["cv"] and base[s]["candidate"] == gated[s]["candidate"]
        assert base[s]["status"] == "kept" and gated[s]["status"] == "refused"


def test_each_folds_threshold_is_fitted_without_its_own_labels():
    """Cross-validation sweeps each fold's threshold on the other four folds: the held-out fold's labels never move
    it (and the same flips do move thresholds of folds that train on them, so the check can see a leak)."""
    rows = [r for r in noul_rows(600) if fd.split_of(r, False) == "fit"]
    per_fold = {x["fold"]: x["candidate"] for x in fd.cross_validate("noul", rows)[2]}
    assert len(per_fold) == fd.FOLDS and all("threshold" in c for c in per_fold.values())
    moved = 0
    for f in range(fd.FOLDS):
        flipped = [dict(r, gold=1 - r["gold"]) if fd.fold_of(r) == f else r for r in rows]
        again = {x["fold"]: x["candidate"] for x in fd.cross_validate("noul", flipped)[2]}
        assert again[f] == per_fold[f], f
        moved += sum(again[g] != per_fold[g] for g in per_fold if g != f)
    assert moved >= fd.FOLDS


# -- bootstrap and Holm ----------------------------------------------------------------------------------------------
def test_identical_outputs_give_an_exact_zero_gain_and_no_retention():
    s = fd.summary_of([0] * 50, [f"g{i % 7}" for i in range(50)], 1000, 0, "x")
    assert s["gain"] == 0.0 and s["ci95"] == [0.0, 0.0] and s["p"] == 1.0
    rows = noul_rows(600)
    base = dr.Rule("b", "noul", "baseline")
    delta, groups = fd.gains(base, rows)
    assert set(delta) == {0}
    m = fd.measure(rows, lambda r: base, 500, 0, "x")
    assert m["gain"] == 0.0 and m["wins"] == m["losses"] == 0 and m["baseline"] == m["rules"]


def test_the_bootstrap_resamples_whole_groups():
    # 10 groups of 10 decisions: a group's gains move together, so the spread is that of 10 values, not 100
    delta = [1 if g < 5 else -1 for g in range(10) for _ in range(10)]
    grouped = [f"g{g}" for g in range(10) for _ in range(10)]
    single = [f"d{i}" for i in range(100)]
    _, boot_g = fd.bootstrap(delta, grouped, 4000, 0, "x")
    _, boot_s = fd.bootstrap(delta, single, 4000, 0, "x")
    assert boot_g.std() > 2.5 * boot_s.std()
    assert set((boot_g * 10).round(9)) <= {float(k) for k in range(-10, 11, 2)}  # whole groups: steps of 2/10
    one = fd.bootstrap([1, 0, 1], ["a", "a", "a"], 100, 0, "x")[1]
    assert set(one) == {2 / 3}
    a, b = fd.bootstrap(delta, grouped, 500, 3, "x")[1], fd.bootstrap(delta, grouped, 500, 3, "x")[1]
    assert (a == b).all()  # seeded


def test_the_one_sided_p_and_holm():
    s = fd.summary_of([1] * 40, [f"g{i}" for i in range(40)], 999, 0, "x")
    assert s["gain"] == 1.0 and s["p"] == 1 / 1000  # no resample at or below 0
    assert fd.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert fd.holm([0.5, 0.001]) == pytest.approx([0.5, 0.002])
    assert fd.holm([0.9, 0.8]) == [1.0, 1.0] and fd.holm([0.04, 0.3]) == pytest.approx([0.08, 0.3])
    assert fd.holm([]) == []


# -- fitting and retention -------------------------------------------------------------------------------------------
def test_a_real_gain_is_kept_and_no_gain_keeps_the_baseline():
    rows = noul_rows(600) + score_rows(600) + noul_rows(600, cut=0.5, space="plain", seed=5) \
        + score_rows(600, space="levels", by_round=False)
    records, tests, refused, _ = fd.fit_spaces(rows, args())
    assert records["late"]["status"] == "kept" and abs(records["late"]["candidate"].threshold - 0.7) < 0.05
    assert records["urg"]["status"] == "kept" and records["urg"]["method"] == "round"
    # a calibrated space: the threshold does no better out of fold than 0.5; argmax golds: round never wins
    assert records["plain"]["status"] in ("unchanged", "refused") and records["plain"]["method"] == "baseline"
    assert records["levels"]["status"] == "unchanged" and records["levels"]["method"] == "argmax"
    assert {t["name"] for t in tests} <= {"bundle:noul", "bundle:score"} and refused == {}


def bundle_rows():
    """Two noul spaces whose change wins on FIT: "good" holds on GATE, "bad" loses there (its GATE golds flipped); and
    a score space."""
    good = noul_rows(800, space="good")
    bad = [dict(r, gold=1 - r["gold"]) if fd.split_of(r, False) == "gate" else r
           for r in noul_rows(1600, space="bad", seed=3)]
    return good + bad + score_rows(600)


def test_bundles_are_per_type_and_all_or_nothing():
    rows = bundle_rows()
    records, tests, _, _ = fd.fit_spaces(rows, args())
    assert [t["name"] for t in tests] == ["bundle:noul", "bundle:score"]
    assert tests[0]["spaces"] == ["bad", "good"] and tests[1]["spaces"] == ["urg"]
    assert records["good"]["status"] == records["bad"]["status"] == "refused"  # all or nothing: the pooled gain
    assert records["good"]["gate"]["space"]["gain"] > 0 > records["bad"]["gate"]["space"]["gain"]
    assert records["urg"]["status"] == "kept"  # the score bundle is tested on its own
    assert [t["p_holm"] for t in tests] == pytest.approx(fd.holm([t["p"] for t in tests]))
    records, tests, _, _ = fd.fit_spaces(rows, args(retention="per-space"))
    assert [t["name"] for t in tests] == ["bad", "good", "urg"] and all(t["spaces"] == [t["name"]] for t in tests)
    assert (records["good"]["status"], records["bad"]["status"]) == ("kept", "refused")
    assert "space" not in records["good"]["gate"]


FITTED = ("status", "method", "reason", "fit", "cv", "gate", "candidate", "request")


def test_final_rows_never_change_the_fit_and_a_final_row_asked_otherwise_fails(tmp_path):
    dual_cond = dict(COND, reading="two-way")
    dual_hdr = dict(HEADER, inference_signature=dict(SIG, dual_reading="auto"))
    rows = [dict(r, request=dict(dual_cond)) for r in bundle_rows()]
    one = next(r for r in rows if r["answer_space"] == "good" and fd.split_of(r, False) == "final")
    changed = [dict(r, request=dict(dual_cond, reading="prefix")) if r is one else r for r in rows]
    base, tests, refused, _ = fd.fit_spaces(rows, args())
    got, tests2, refused2, _ = fd.fit_spaces(changed, args())
    assert refused2 == refused == {} and tests2 == tests
    for s in base:  # the same FIT / GATE choices and retention: FINAL is never read before the file is frozen
        assert {k: base[s].get(k) for k in FITTED} == {k: got[s].get(k) for k in FITTED}, s
    fd.check_final(base)
    with pytest.raises(fd.FitError, match="1 problem") as e:  # a FINAL row its rule could never be served on
        fd.check_final(got)
    assert f"line {one['line']}, question 'q'" in str(e.value) and "reading" in str(e.value)
    out = tmp_path / "R.json"
    with pytest.raises(SystemExit, match="could never be served"):
        fd.main(["fit", "--from-rows", write_rows(tmp_path / "rows.jsonl", changed, dual_hdr), "--out", str(out),
                 "--report", str(tmp_path / "P.json"), "--draws", "500"])
    assert not out.exists()


def test_holm_counts_every_tested_space():
    rows = noul_rows(600) + score_rows(600)
    _, tests, _, _ = fd.fit_spaces(rows, args(retention="per-space"))
    assert len(tests) == 2
    assert [t["p_holm"] for t in tests] == pytest.approx(fd.holm([t["p"] for t in tests]))


def fit_groups(k, prefix):
    """k group names the split puts on FIT."""
    names = (f"{prefix}{i}" for i in itertools.count())
    return list(itertools.islice((g for g in names if fd.split_of(row(group=g), False) == "fit"), k))


def grouped_space(space, n_groups, per_group=20, **kw):
    """A noul space with n_groups FIT groups of per_group decisions each (P(true) spread, golds of a cut at 0.7)."""
    rng, out = random.Random(n_groups), []
    for g in fit_groups(n_groups, space):
        for _ in range(per_group):
            p = rng.random()
            out.append(row(space, p, 0 if p >= 0.7 else 1, g, line=len(out) + 1, **kw))
    return out


def test_small_spaces_and_one_label_spaces_keep_the_baseline():
    rows = grouped_space("nineteen", 19) + grouped_space("twenty", 20)  # 380 and 400 decisions
    rows += [dict(r, gold=0) for r in grouped_space("yes-only", 40)]
    rows += [row("tiny", [0.2, 0.3, 0.5], 1, g, type="score") for g in fit_groups(19, "tiny")]
    records = fd.fit_spaces(rows, args())[0]
    assert records["nineteen"]["fit"] == {"n": 380, "groups": 19} and records["nineteen"]["status"] == "too_small"
    assert records["nineteen"]["reason"] == ("needs at least 20 FIT groups with both answers among the golds: has 19 "
                                             "group(s), golds ['false', 'true']")
    assert records["twenty"]["fit"] == {"n": 400, "groups": 20} and records["twenty"]["status"] != "too_small"
    assert records["yes-only"]["status"] == "too_small" and "golds ['true']" in records["yes-only"]["reason"]
    assert records["tiny"]["status"] == "too_small" and records["tiny"]["method"] == "baseline"
    assert records["tiny"]["reason"] == "needs at least 20 FIT groups: has 19 group(s)"


def test_a_cv_tie_keeps_the_baseline():
    # P(true) never in (0.4, 0.6): every swept threshold there decides as the baseline, so no fold can win
    rng = random.Random(4)
    rows = []
    for i in range(300):
        p = rng.choice([rng.uniform(0, 0.4), rng.uniform(0.6, 1)])
        rows.append(row(p=p, gold=0 if p > 0.5 else 1, group=f"t{i}", line=i))
    rec = fd.fit_spaces(rows, args())[0]["late"]
    assert rec["cv"]["baseline_correct"] == rec["cv"]["changed_correct"] and rec["status"] == "unchanged"


def test_spaces_with_two_schemas_or_two_request_kinds():
    two = noul_rows(100) + [row(p=0.4, gold=1, schema_hash="c" * 64, line=500)]
    with pytest.raises(fd.FitError, match="answer space 'late' holds 2 different questions"):
        fd.fit_spaces(two, args())
    mixed = ([dict(r, request=dict(COND, reading="two-way")) for r in noul_rows(300)]
             + [dict(r, request=dict(COND, reading="prefix")) for r in noul_rows(50, seed=8, part="train")])
    records, _, refused, _ = fd.fit_spaces(mixed + score_rows(300), args())
    assert "late" not in records and "differ in reading" in refused["late"] and "urg" in records


def test_spaces_without_a_rule_stay_in_final_and_every_row_is_counted(tmp_path, capsys):
    # "late": half its requests asked with reading "prefix", half "two-way", so it gets no rule; its decisions still count
    dual_hdr = dict(HEADER, inference_signature=dict(SIG, dual_reading="auto"))
    tw, pf = dict(COND, reading="two-way"), dict(COND, reading="prefix")
    late = [dict(r, request=pf if i % 2 else tw) for i, r in enumerate(noul_rows(400))]
    rows = late + [dict(r, request=tw) for r in score_rows(600)]
    report = fd.run(["fit", "--from-rows", write_rows(tmp_path / "rows.jsonl", rows, dual_hdr), "--out",
                     str(tmp_path / "R.json"), "--report", str(tmp_path / "P.json"), "--draws", "500"])
    parts = [fd.split_of(r, False) for r in rows]
    assert {p: report["split"][p]["n"] for p in ("fit", "gate", "final")} == \
        {p: parts.count(p) for p in ("fit", "gate", "final")}
    assert sum(report["split"][p]["n"] for p in ("fit", "gate", "final")) == len(rows) == 1000
    assert report["total"]["n"] == parts.count("final")
    sp = report["spaces"]["late"]
    n_late = sum(p == "final" for p, r in zip(parts, rows) if r["answer_space"] == "late")
    assert sp["status"] == "no_rule" and sp["method"] is None and "differ in reading" in sp["reason"]
    assert sp["final"]["n"] == n_late > 0 and sp["final"]["gain"] == 0.0 and sp["final"]["wins"] == 0
    assert sp["final"]["baseline"] == sp["final"]["rules"]
    assert report["total"]["n"] == sum(x["final"]["n"] for x in report["spaces"].values())
    assert report["total"]["wins"] == sum(x["final"]["wins"] for x in report["spaces"].values())
    assert "late" not in dr.load(tmp_path / "R.json").rules
    assert "no rule" in capsys.readouterr().out


def test_overlap_and_test_only_spaces_are_refused():
    train, test = noul_rows(300), noul_rows(100, part="test", seed=6)
    fd.fit_spaces(train + test, args())  # groups "late-train-*" / "late-test-*": no overlap
    with pytest.raises(fd.FitError, match="share 1 group"):
        fd.fit_spaces(train + [dict(test[0], group=train[0]["group"])] + test[1:], args())
    with pytest.raises(fd.FitError, match="share 1 id"):
        fd.fit_spaces([dict(train[0], id="x")] + train[1:] + [dict(test[0], id="x")], args())
    # lines without a group are not compared across files (line 3 of each is not one group)
    fd.fit_spaces([dict(r, explicit_group=False) for r in train] + [dict(r, explicit_group=False) for r in test],
                  args())
    with pytest.raises(fd.FitError, match="'other' are in the test data only"):
        fd.fit_spaces(train + test + noul_rows(10, part="test", space="other"), args())


# -- the CLI from rows -----------------------------------------------------------------------------------------------
def test_fit_from_rows_writes_rules_and_reports_final_on_the_frozen_file(tmp_path, capsys):
    rows_path = write_rows(tmp_path / "rows.jsonl", noul_rows(600) + score_rows(600))
    out, rep = tmp_path / "RULES.json", tmp_path / "REPORT.json"
    report = fd.run(["fit", "--from-rows", rows_path, "--out", str(out), "--report", str(rep), "--draws", "2000"])
    rules = dr.load(out)
    assert report["rules_sha256"] == rules.sha256 and report["rules_id"] == rules.id
    assert json.loads(rep.read_text(encoding="utf-8")) == report
    assert rules.signature == SIG and rules.rules["late"].method == "threshold" and rules.rules["urg"].method == "round"
    assert rules.rules["late"].request == COND and rules.data["provenance"]["deterministic"] is True
    final = report["spaces"]["late"]["final"]
    assert final["n"] > 50 and final["rules"] > final["baseline"] and final["ci95"][0] <= final["gain"]
    assert set(report["spaces"]["urg"]["final"]["mae"]) == {"baseline", "rules", "expected_level"}
    assert report["total"]["n"] == report["split"]["final"]["n"]
    text = capsys.readouterr().out
    assert "late" in text and "threshold" in text and "total" in text and "experimental" in text
    again = fd.run(["fit", "--from-rows", rows_path, "--out", str(tmp_path / "R2.json"), "--report",
                     str(tmp_path / "P2.json"), "--draws", "2000"])
    assert again["rules_id"] == report["rules_id"]  # the id is a hash of the rules: the same fit, the same id
    assert dr.load(tmp_path / "R2.json").data["rules"] == rules.data["rules"]


def test_fit_with_a_test_part_reports_on_it(tmp_path):
    rows = noul_rows(500) + noul_rows(200, part="test", seed=12)
    report = fd.run(["fit", "--from-rows", write_rows(tmp_path / "rows.jsonl", rows), "--out",
                      str(tmp_path / "R.json"), "--report", str(tmp_path / "P.json"), "--draws", "1000"])
    assert report["split"]["final"]["n"] == 200 and report["spaces"]["late"]["final"]["n"] == 200
    assert report["split"]["fit"]["n"] + report["split"]["gate"]["n"] == 500
    assert "80 / 20" in dr.load(tmp_path / "R.json").data["provenance"]["split"]


def test_evaluate_from_rows_and_its_refusals(tmp_path, capsys):
    out = tmp_path / "R.json"
    fd.main(["fit", "--from-rows", write_rows(tmp_path / "rows.jsonl", noul_rows(600)), "--out", str(out),
             "--report", str(tmp_path / "P.json"), "--draws", "1000"])
    new = noul_rows(300, part="test", seed=21)
    report = fd.run(["evaluate", str(out), "--from-rows", write_rows(tmp_path / "new.jsonl", new), "--draws", "1000",
                      "--report", str(tmp_path / "E.json")])
    assert report["total"]["n"] == 300 and report["spaces"]["late"]["method"] == "threshold"
    other = dict(HEADER, inference_signature=dict(SIG, orders=2))
    with pytest.raises(SystemExit, match="fitted with another inference setup .*orders"):
        fd.main(["evaluate", str(out), "--from-rows", write_rows(tmp_path / "o.jsonl", new, other)])
    with pytest.raises(SystemExit, match="answer space 'nope' has no rule"):
        fd.main(["evaluate", str(out), "--from-rows", write_rows(tmp_path / "u.jsonl", noul_rows(5, space="nope"))])
    with pytest.raises(SystemExit, match="fitted on requests with early_exit"):
        fd.main(["evaluate", str(out), "--from-rows",
                 write_rows(tmp_path / "f.jsonl", [dict(r, request=dict(COND, early_exit="off")) for r in new])])
    dual_hdr = dict(HEADER, inference_signature=dict(SIG, dual_reading="auto"))
    dual_out = tmp_path / "R_dual.json"
    tw_train = [dict(r, request=dict(COND, reading="two-way")) for r in noul_rows(600)]
    pf_test = [dict(r, request=dict(COND, reading="prefix")) for r in new]
    fd.main(["fit", "--from-rows", write_rows(tmp_path / "tw.jsonl", tw_train, dual_hdr), "--out", str(dual_out),
             "--report", str(tmp_path / "P_dual.json"), "--draws", "1000"])
    with pytest.raises(SystemExit, match="fitted on requests with reading"):
        fd.main(["evaluate", str(dual_out), "--from-rows", write_rows(tmp_path / "pf.jsonl", pf_test, dual_hdr)])
    with pytest.raises(SystemExit, match="fitted on another question"):
        fd.main(["evaluate", str(out), "--from-rows",
                 write_rows(tmp_path / "s.jsonl", [dict(r, schema_hash="d" * 64) for r in new])])
    with pytest.raises(SystemExit, match="no training rows"):
        fd.main(["fit", "--from-rows", str(tmp_path / "new.jsonl"), "--out", str(tmp_path / "x.json"),
                 "--report", str(tmp_path / "x-report.json")])


def test_a_rows_file_from_before_varloop_contrast_omega_loads(tmp_path):
    """--save-rows files of 3.0.3 lack varloop_contrast_omega (added in 3.0.5): it reads as null, not as "not a rows
    file"."""
    old = dict(HEADER, inference_signature={k: v for k, v in SIG.items() if k != "varloop_contrast_omega"})
    write_rows(tmp_path / "rows.jsonl", noul_rows(30), header=old)
    header, rows = fd.load_rows(tmp_path / "rows.jsonl")
    assert header["inference_signature"]["varloop_contrast_omega"] is None and len(rows) == 30


def test_bad_rows_files_are_refused(tmp_path):
    good = noul_rows(30)
    cases = [("", "empty"), ("{}\n", "not a rows file"),
             (json.dumps(HEADER) + "\n", "no rows"),
             (json.dumps(HEADER) + "\n{bad\n", "line 2: not JSON"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], p=[0.5])) + "\n", "line 2: p"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], p=[1.2, -0.2])) + "\n", "line 2: p"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], gold=2)) + "\n", "line 2: gold"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], gold=True)) + "\n", "line 2: gold"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], answer_space="builtin:x")) + "\n", "answer_space"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], keys=["yes", "no"])) + "\n", "keys"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], request={"facts": "off"})) + "\n", "request"),
             (json.dumps(HEADER) + "\n" + json.dumps(dict(good[0], extra=1)) + "\n", "a row has the fields"),
             (json.dumps(dict(HEADER, inference_signature={"mode": "eager"})) + "\n" + json.dumps(good[0]) + "\n",
              "not a rows file")]
    for i, (text, why) in enumerate(cases):
        p = tmp_path / f"r{i}.jsonl"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit, match=why):
            fd.main(["fit", "--from-rows", str(p), "--out", str(tmp_path / "x.json"),
                     "--report", str(tmp_path / "x-report.json")])


def test_argument_refusals(tmp_path):
    rows = write_rows(tmp_path / "rows.jsonl", noul_rows(30))
    for argv, why in ((["fit", "data.jsonl", "--from-rows", rows], "--from-rows replaces"),
                      (["fit", "--from-rows", rows, "--url", "http://h"], "--from-rows replaces"),
                      (["fit", "data.jsonl"], "give --url"), (["fit", "--url", "http://h"], "give the labelled")):
        with pytest.raises(SystemExit, match=why):
            fd.main(argv)


# -- labelled input --------------------------------------------------------------------------------------------------
def labelled_line(i, p, extra_q=None, **line):
    """A labelled request whose state carries the P(true) a stub server answers with."""
    qs = {"late": {"type": "noul", "instructions": "Is the payment late?", "answer_space": "late-pay",
                   "gold": "yes" if p >= 0.7 else "no"},
          "urg": {"type": "score", "instructions": "How urgent is it?", "criteria": ["low", "mid", "high"],
                  "answer_space": "urgency", "gold": dr.round_level(2 * p, 3)}}
    qs.update(extra_q or {})
    return dict({"id": f"c{i}", "state": f"Case {i}. Signal {p!r}.", "group": f"cust-{i}", "questions": qs}, **line)


def write_jsonl(path, recs):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    return str(path)


def test_labelled_input_refusals(tmp_path):
    q = {"type": "noul", "instructions": "?", "answer_space": "s", "gold": "yes"}
    bad = [({"state": "s", "questions": {"a": dict(q, type="choice", criteria=["x", "y"])}}, "type 'choice'"),
           ({"state": "s", "questions": {"a": dict(q, ask_if={"b": "yes"})}}, "ask_if / depends_on"),
           ({"state": "s", "questions": {"a": dict(q, depends_on=["b"])}}, "ask_if / depends_on"),
           ({"state": "s", "questions": {"a": {k: v for k, v in q.items() if k != "answer_space"}}}, "answer_space"),
           ({"state": "s", "questions": {"a": dict(q, answer_space="builtin:argmax-v1")}}, "answer_space"),
           ({"state": "s", "questions": {"a": dict(q, answer_space=" x")}}, "answer_space"),
           ({"state": "s", "questions": {"a": {k: v for k, v in q.items() if k != "gold"}}}, 'no "gold"'),
           ({"state": "s", "questions": {"a": dict(q, gold="maybe")}}, "gold must be"),
           ({"state": "s", "media": [{"type": "image", "data": "x"}], "questions": {"a": q}}, "media"),
           ({"state": "s", "images": ["data:image/png;base64,x"], "questions": {"a": q}}, "media"),
           ({"state": "s", "think": "auto", "questions": {"a": q}}, "think"),
           ({"state": "s", "facts": "on", "questions": {"a": q}}, "removed in basal 3.0.5"),
           ({"state": "s", "questions": {}}, "non-empty"),
           ({"state": "s", "questions": {"a": dict(q, type="score", criteria=["x"])}}, "options")]
    for i, (rec, why) in enumerate(bad):
        path = write_jsonl(tmp_path / f"b{i}.jsonl", [rec])
        with pytest.raises(fd.FitError, match=why) as e:
            fd.read_labelled(path, "train")
        assert "line 1" in str(e.value) or why == "non-empty"
    ok = write_jsonl(tmp_path / "ok.jsonl", [{"state": "s", "questions": {"a": q}}] * 2 + [
        {"state": "s", "questions": {"a": dict(q, type="multi")}}])
    with pytest.raises(fd.FitError, match="1 problem") as e:  # every problem at once, with its line
        fd.read_labelled(ok, "train")
    assert "line 3" in str(e.value)


def test_duplicate_json_keys_are_refused_in_labelled_input_and_rows(tmp_path):
    q = json.dumps({"type": "noul", "instructions": "?", "answer_space": "s", "gold": "yes"})
    lines = ['{"state": "s", "questions": {"a": %s, "a": %s}}' % (q, q),  # a decision would be dropped
             '{"state": "s", "state": "t", "questions": {"a": %s}}' % q,
             '{"state": "s", "questions": {"a": {"type": "noul", "gold": "yes", "gold": "no", "answer_space": "s"}}}']
    for i, line in enumerate(lines):
        path = tmp_path / f"d{i}.jsonl"
        path.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(fd.FitError, match="line 1: not JSON \\(duplicate key") as e:
            fd.read_labelled(str(path), "train")
        assert "1 problem" in str(e.value)
    good = noul_rows(30)
    row_text = json.dumps(good[0])
    for i, bad in enumerate([row_text.replace('"gold": ', '"gold": 1, "gold": ', 1),
                             json.dumps(HEADER).replace('"deterministic"', '"format": "x", "deterministic"', 1)]):
        text = (json.dumps(HEADER) + "\n" + bad + "\n") if i == 0 else (bad + "\n" + row_text + "\n")
        path = tmp_path / f"rows{i}.jsonl"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit, match="duplicate key"):
            fd.main(["fit", "--from-rows", str(path), "--out", str(tmp_path / "x.json"),
                     "--report", str(tmp_path / "x-report.json")])


def test_labelled_decisions_carry_the_servers_schema_and_send_no_labels(tmp_path):
    recs = [labelled_line(0, 0.8), labelled_line(1, 0.2, lang="en"), {"state": "Termin minął.",
            "questions": {"late": {"type": "noul", "instructions": "Czy płatność jest spóźniona?",
                                   "answer_space": "pl-late", "gold": "tak", "family": "f"}}}]
    bodies, decisions = fd.read_labelled(write_jsonl(tmp_path / "l.jsonl", recs), "train")
    for b in bodies:
        assert not {"id", "group", "family"} & set(b)
        for q in b["questions"].values():
            assert not set(fd.LABELLED) & set(q)
    late = decisions[0]
    item = to_items(recs[0]["state"], {"late": bodies[0]["questions"]["late"]})[0]
    assert late["schema_hash"] == dr.schema_hash(item) and late["gold"] == 0 and late["group"] == "cust-0"
    assert decisions[1]["gold"] == 2 and decisions[1]["keys"] == ["0", "1", "2"]
    pl = decisions[-1]
    assert pl["group"] == "3" and pl["explicit_group"] is False and pl["gold"] == 0 and pl["id"] is None


# -- through a stub server -------------------------------------------------------------------------------------------
class Stub:
    """A local HTTP server with GET /v1/models and POST /v1/systemone: P(true) is the "Signal" of the state, a score
    question's levels follow it."""

    def __init__(self, entry, fail=(), drop_key=False, change_after=None):
        self.entry, self.fail, self.drop_key, self.change_after = entry, set(fail), drop_key, change_after
        self.bodies, self.models_calls = [], 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path != "/v1/models":
                    return self.send(404, {"error": "not found"})
                stub.models_calls += 1
                entry = dict(stub.entry)
                if stub.change_after is not None and stub.models_calls > 1:
                    entry.update(stub.change_after)
                self.send(200, {"models": [entry]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append(body)
                p = float(body["state"].split("Signal ")[1].rstrip("."))
                if any(f"Case {i}." in body["state"] for i in stub.fail):
                    return self.send(500, {"error": "boom"})
                answers = {}
                for name, q in body["questions"].items():
                    if q["type"] == "noul":
                        probs = {"true": p, "false": 1 - p}
                    else:
                        w = [max(0.0, 1 - abs(2 * p - k)) + 0.01 for k in range(3)]
                        probs = {str(k): x / sum(w) for k, x in enumerate(w)}
                    if stub.drop_key:
                        probs.pop(next(iter(probs)))
                    answers[name] = {"type": q["type"], "probabilities": probs}
                self.send(200, {"model": "m", "answers": answers})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stub():
    made = []

    def make(**kw):
        entry = kw.pop("entry", {"name": "m", "mode": "eager", "engine_version": "3.0.0", "deterministic": True,
                                 "temperature_per_prim": {"noul": 1.2}, "early_exit_default": "off"})
        s = Stub(entry, **kw)
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


def labelled_file(tmp_path, n=150, name="l.jsonl", start=0):
    rng = random.Random(start)
    return write_jsonl(tmp_path / name, [labelled_line(i, rng.random()) for i in range(start, start + n)])


def test_fit_through_a_server_then_again_from_its_rows(tmp_path, stub, capsys):
    s = stub()
    data, rows = labelled_file(tmp_path), tmp_path / "rows.jsonl"
    out = tmp_path / "RULES.json"
    report = fd.run(["fit", data, "--url", s.url, "--save-rows", str(rows), "--out", str(out), "--report",
                      str(tmp_path / "REPORT.json"), "--draws", "1000"])
    assert s.models_calls == 2 and len(s.bodies) == 150  # the signature before and after; one request per line
    assert all(not set(fd.LABELLED) & set(q) for b in s.bodies for q in b["questions"].values())
    rules = dr.load(out)
    assert rules.signature["engine_version"] == "3.0.0" and rules.signature["temperature_per_prim"] == {"noul": 1.2}
    assert rules.rules["late-pay"].request == {"early_exit": "off", "media": False, "reading": None}
    assert set(report["spaces"]) == {"late-pay", "urgency"}
    item = to_items("Any state.", {"x": {"type": "noul", "instructions": "Is the payment late?"}})[0]
    cond = dr.request_conditions({"state": "Any state."}, "off")
    assert dr.resolve(rules, "late-pay", item, cond) is rules.rules["late-pay"]  # served as the server will resolve
    header, saved = fd.load_rows(rows)
    assert header["deterministic"] is True and len(saved) == 300
    offline = fd.run(["fit", "--from-rows", str(rows), "--out", str(tmp_path / "R2.json"), "--report",
                       str(tmp_path / "P2.json"), "--draws", "1000"])
    assert offline["rules_id"] == report["rules_id"] and dr.load(tmp_path / "R2.json").data["rules"] == \
        rules.data["rules"]
    assert "warning" not in capsys.readouterr().err


def test_fit_through_a_server_with_a_test_file_and_evaluate(tmp_path, stub):
    s = stub()
    train, test = labelled_file(tmp_path, 150), labelled_file(tmp_path, 60, "t.jsonl", start=1000)
    out = tmp_path / "R.json"
    report = fd.run(["fit", train, "--test", test, "--url", s.url, "--out", str(out), "--report",
                      str(tmp_path / "P.json"), "--draws", "500"])
    assert report["split"]["final"]["n"] == 120 and len(s.bodies) == 210
    ev = fd.run(["evaluate", str(out), test, "--url", s.url, "--draws", "500"])
    assert ev["total"]["n"] == 120 and ev["total"]["rules"] == report["total"]["rules"]
    overlap = write_jsonl(tmp_path / "o.jsonl", [labelled_line(5, 0.3)])  # group cust-5 is in the training file
    with pytest.raises(SystemExit, match="share 1 id.*and 1 group"):
        fd.main(["fit", train, "--test", overlap, "--url", s.url, "--out", str(tmp_path / "x.json"),
                 "--report", str(tmp_path / "x-report.json")])


def test_server_failures_stop_the_run(tmp_path, stub, capsys):
    data = labelled_file(tmp_path, 40)
    for kw, why in (({"fail": {3}}, r"line 4: HTTP 500"), ({"drop_key": True}, "no probabilities over its keys"),
                    ({"change_after": {"temperature_per_prim": {"noul": 1.0}}},
                     r"signature changed during the collection \(temperature_per_prim\)")):
        s = stub(**kw)
        with pytest.raises(SystemExit, match=why):
            fd.main(["fit", data, "--url", s.url, "--out", str(tmp_path / "x.json"),
                     "--report", str(tmp_path / "x-report.json")])
        assert not (tmp_path / "x.json").exists()
    s = stub(entry={"name": "m", "mode": "eager"})
    fd.main(["fit", data, "--url", s.url, "--out", str(tmp_path / "y.json"), "--report", str(tmp_path / "y2.json"),
             "--draws", "200"])
    err = capsys.readouterr().err
    assert "does not say whether it runs --deterministic" in err
    assert dr.load(tmp_path / "y.json").data["provenance"]["deterministic"] is None
    with pytest.raises(SystemExit, match="no basal server answers"):
        fd.main(["fit", data, "--url", "http://127.0.0.1:9", "--out", str(tmp_path / "z.json")])


def test_the_entry_point_is_declared():
    from scripts import check_wheel
    assert check_wheel.scripts()["basal-fit-decisions"] == "basal.fit_decisions:main"


def test_the_cli_exits_0_on_success_and_writes_only_progress_to_stderr(tmp_path):
    """The console script runs sys.exit(main()): main must return None on success (a report dict exits 1)."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    rows = write_rows(tmp_path / "rows.jsonl", noul_rows(300))
    argv = ["fit", "--from-rows", rows, "--out", str(tmp_path / "R.json"), "--report", str(tmp_path / "P.json"),
            "--draws", "200"]
    script = "import sys; from basal.fit_decisions import main; sys.exit(main())"
    for cmd in ([sys.executable, "-c", script, *argv], [sys.executable, "-m", "basal.fit_decisions", *argv]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        assert r.returncode == 0 and r.stderr == "", (cmd[:3], r.returncode, r.stderr[-500:])
        assert "decision rules" in r.stdout and (tmp_path / "R.json").exists()
    assert fd.main(argv) is None


def test_a_server_that_thinks_by_default_is_refused(tmp_path, stub):
    """--think auto makes every request without "think" reason before its answer: not the answers rules are fitted
    on."""
    s = stub(entry={"name": "m", "mode": "eager", "deterministic": True, "think": {"mode": "auto", "tokens": 256}})
    with pytest.raises(SystemExit, match="--think"):
        fd.main(["fit", labelled_file(tmp_path, 40), "--url", s.url, "--out", str(tmp_path / "x.json"),
                 "--report", str(tmp_path / "x-report.json")])
    assert s.bodies == [] and not (tmp_path / "x.json").exists()


def test_remote_backends_are_refused_before_any_request(tmp_path, stub):
    data = labelled_file(tmp_path, 40)
    for entry, why in (({"mode": "ollama", "ollama_model": "basal:latest"}, "--mode ollama"),
                       ({"mode": "llamacpp"}, "--mode llamacpp"),
                       ({"mode": "gguf", "gguf": "/models/basal-Q8_0.gguf"}, "gguf")):
        s = stub(entry=dict({"name": "m", "deterministic": True}, **entry))
        with pytest.raises(SystemExit, match=why):
            fd.main(["fit", data, "--url", s.url, "--out", str(tmp_path / "x.json"),
                     "--report", str(tmp_path / "x-report.json")])
        assert s.bodies == [] and not (tmp_path / "x.json").exists()
    s = stub(entry={"name": "m", "mode": "gguf", "gguf": "0123456789abcdef", "deterministic": True})
    fd.main(["fit", data, "--url", s.url, "--out", str(tmp_path / "g.json"), "--report", str(tmp_path / "g2.json"),
             "--draws", "200"])
    assert dr.load(tmp_path / "g.json").signature["gguf"] == "0123456789abcdef"
    remote = dict(HEADER, inference_signature=dict(SIG, mode="llamacpp"))
    with pytest.raises(SystemExit, match="--mode llamacpp"):
        fd.main(["fit", "--from-rows", write_rows(tmp_path / "r.jsonl", noul_rows(300), remote), "--out",
                 str(tmp_path / "x.json"), "--report", str(tmp_path / "x-report.json")])


NUMERICS = {"gpu": "GPU A", "graph_memory_gb": None, "graph_shapes": {"token_budget": 8192, "plain": 2048,
                                                                       "one_forward": 32768, "hash": "abc"}}


def test_serving_numerics_are_recorded_and_evaluate_warns_when_they_differ(tmp_path, stub, capsys):
    """Graph shapes and the GPU are not in the signature (numeric noise, as batching under load): the rules file
    records them, and evaluate warns on a server whose numerics differ."""
    base = {"name": "m", "mode": "eager", "deterministic": True}
    s = stub(entry=dict(base, serving_numerics=NUMERICS))
    data, out = labelled_file(tmp_path, 150), tmp_path / "R.json"
    report = fd.run(["fit", data, "--url", s.url, "--out", str(out), "--report", str(tmp_path / "P.json"),
                     "--draws", "200", "--save-rows", str(tmp_path / "rows.jsonl")])
    assert dr.load(out).data["provenance"]["serving_numerics"] == NUMERICS == report["serving_numerics"]
    assert fd.load_rows(tmp_path / "rows.jsonl")[0]["serving_numerics"] == NUMERICS
    capsys.readouterr()
    same = fd.run(["evaluate", str(out), data, "--url", s.url, "--draws", "200"])
    assert "serving numerics" not in capsys.readouterr().err and same["serving_numerics"]["differ"] == []
    other = dict(NUMERICS, gpu="GPU B", graph_shapes=dict(NUMERICS["graph_shapes"], token_budget=4096))
    s2 = stub(entry=dict(base, serving_numerics=other))
    ev = fd.run(["evaluate", str(out), data, "--url", s2.url, "--draws", "200"])  # a warning, not a refusal
    err = capsys.readouterr().err
    assert "warning: the evaluating server's serving numerics differ from the fit's (gpu, graph_shapes)" in err
    assert ev["serving_numerics"] == {"fitted": NUMERICS, "evaluated": other, "differ": ["gpu", "graph_shapes"]}
    unknown = stub(entry=base)  # a server that does not report them
    fd.run(["evaluate", str(out), data, "--url", unknown.url, "--draws", "200"])
    assert "serving numerics differ from the fit's (unknown)" in capsys.readouterr().err
    assert "graph" in dr.NOT_IN_SIGNATURE["graph_memory_gb"] and "serving_numerics" in \
        dr.NOT_IN_SIGNATURE["graph_memory_gb"]


def test_a_negative_seed_is_refused_with_the_command_line(capsys):
    """--seed -1 reached numpy's generator after the rows were read (ValueError: expected non-negative integer, a
    traceback); it is refused by the argument parser."""
    for command in (["fit", "--from-rows", "r.jsonl", "--out", "x.json"], ["evaluate", "x.json", "--from-rows", "r.jsonl"]):
        with pytest.raises(SystemExit):
            fd.main(command + ["--seed", "-1"])
        assert "--seed: -1: must be 0 or more" in capsys.readouterr().err
    assert fd.parser().parse_args(["evaluate", "x.json", "--seed", "0"]).seed == 0


def test_a_gate_of_few_groups_cannot_keep_a_rule_on_noise():
    """The bootstrap p of a GATE whose groups all gained was 1 / (draws + 1) whatever their number: one or two groups
    kept a rule on noise (about 40% / 16% of the time at alpha 0.05, measured). The group-level sign-flip test sets a
    floor of 2^-G (exact up to FLIP_EXACT groups); with many groups the bootstrap's p stands."""
    for G in (1, 2, 3, 4):
        s = fd.summary_of([1] * (5 * G), [f"g{i // 5}" for i in range(5 * G)], 999, 0, "x")
        assert s["gain"] == 1.0 and s["p"] == 2.0 ** -G > 0.05
    assert fd.summary_of([1] * 30, [f"g{i // 5}" for i in range(30)], 999, 0, "x")["p"] == 2.0 ** -6
    assert fd.sign_flip_p([1, -1, 2, 0], ["a", "b", "c", "d"], 99, 0, "x") == 6 / 16  # 3 of 8 sign patterns, x2 for d
    assert fd.summary_of([1] * 40, [f"g{i}" for i in range(40)], 999, 0, "x")["p"] == 1 / 1000  # random patterns
    noise = [(1, 0, 0, -1, 0)[i % 5] for i in range(200)]
    s = fd.summary_of(noise, [f"g{i // 20}" for i in range(200)], 999, 0, "x")
    assert s["p"] >= fd.sign_flip_p(noise, [f"g{i // 20}" for i in range(200)], 999, 0, "x")
