"""The bound of a threshold counts decisions as independent: basal-calibrate warns when a type or task has more FIT
decisions than groups (claims or fields of one document share their errors), and stays quiet with one per group."""
import numpy as np
import pytest

from basal import calibrate
from basal.calibrate import fit, fit_tasks, is_cert, task_warnings, threshold, warnings


def test_a_task_with_many_decisions_per_group_is_warned():
    rows = [dict(task="verify", group=f"doc{i // 30}", c=0.99, ok=True) for i in range(3000)]
    _, rep = fit_tasks(rows, [0.05])
    groups = len({r["group"] for r in rows if not is_cert(r["group"])})
    assert rep["verify"]["fit_groups"] == groups and rep["verify"]["n_fit"] == 30 * groups
    w = [x for x in task_warnings(rep) if "per group" in x]
    assert len(w) == 1 and w[0].startswith(f"verify: {30 * groups} FIT decisions in {groups} groups (30.0 per group)")
    single = [dict(r, group=f"c{i}") for i, r in enumerate(rows)]
    assert not [x for x in task_warnings(fit_tasks(single, [0.05])[1]) if "per group" in x]


def test_a_decision_type_with_shared_groups_is_warned():
    rows = [dict(prim="noul", p=[0.99, 0.01], gold=0, group=f"g{i // 3}", family="f") for i in range(900)]
    _, rep = fit(rows, {}, [0.05], min_per_type=10)
    assert rep["types"]["noul"]["fit_groups"] * 3 == rep["types"]["noul"]["n_fit"]
    assert rep["types"]["noul"]["design_effect"] == 3.0 and rep["types"]["noul"]["icc_use"].startswith("reported only")
    assert any(x.startswith("noul: ") and "(3.0 per group)" in x for x in warnings(rep, [0.05]))
    alone = [dict(r, group=f"g{i}") for i, r in enumerate(rows)]
    assert not [x for x in warnings(fit(alone, {}, [0.05], min_per_type=10)[1], [0.05]) if "per group" in x]


def documents(rng, docs, per, mean, conc=2.0):
    """docs x per decisions; each document has its own error rate (beta, mean `mean`): its claims share their errors.
    Confidence is unrelated to the errors, so every set of accepted decisions has the error `mean` on average."""
    q = rng.beta(mean * conc, (1 - mean) * conc, docs)
    wrong = rng.random((docs, per)) < q[:, None]
    conf = rng.uniform(0.5, 1.0, (docs, per)).round(6)
    return list(zip(conf.ravel().tolist(), (~wrong).ravel().tolist())), [f"d{i}" for i in range(docs) for _ in range(per)]


def test_clustered_errors_are_certified_far_less_often():
    """100 documents x 30 claims (70 in FIT) whose error rate varies by document, mean 1.2%, target 1%: counting the
    claims as independent certified the target in about 15% of runs; the design effect brings it near 5% (the ICC is
    estimated from the same 70 documents, so it is an approximation, not an exact bound)."""
    rng = np.random.default_rng(2026)
    trials, naive, clus = 300, 0, 0
    for _ in range(trials):
        cs, groups = documents(rng, 100, 30, 0.012)
        rows = [dict(task="verify", group=g, c=c, ok=ok) for (c, ok), g in zip(cs, groups)]
        naive += threshold([(r["c"], r["ok"]) for r in rows if not is_cert(r["group"])], 0.01) is not None
        clus += "verify" in fit_tasks(rows, [0.01])[0]
    assert naive / trials >= 0.1 and clus / trials <= min(0.08, naive / trials / 2)


def test_one_decision_per_group_or_unshared_errors_change_nothing():
    rng = np.random.default_rng(3)
    cs = [(round(float(c), 6), bool(rng.random() > 0.004)) for c in rng.uniform(0.5, 1.0, 3000)]
    alone = [f"g{i}" for i in range(3000)]
    assert calibrate.design_effect(cs, alone) == (0.0, 1.0)
    assert threshold(cs, 0.01, deff=1.0) == threshold(cs, 0.01)
    assert calibrate.effective(300, 3, 2.0) == (150, 2) and calibrate.effective(300, 3) == (300, 3)
    assert calibrate.design_effect_of([f"d{i // 3}" for i in range(300)], 0.5) == 2.0     # groups of 3, rho 0.5
    same = [(0.9, i % 30 != 0) for i in range(300)]                        # every error alone in its group of 10
    assert calibrate.icc([(c, (i // 10) % 3 != 0) for i, (c, _) in enumerate(same)],
                         [f"d{i // 10}" for i in range(300)]) == 1.0    # whole groups wrong together


def test_the_report_names_the_correlation_and_the_independent_count():
    rng = np.random.default_rng(4)
    cs, groups = documents(rng, 300, 20, 0.002, conc=0.5)
    rows = [dict(task="verify", group=g, c=c, ok=ok) for (c, ok), g in zip(cs, groups)]
    _, rep = fit_tasks(rows, [0.05])
    v = rep["verify"]
    assert v["icc"] > 0.2
    w = [x for x in task_warnings(rep) if "per group" in x][0]
    assert "20.00 times fewer independent decisions" in w and f"reported only: ICC {v['icc']:.2f})" in w
    assert v["icc_use"].startswith("reported only")
    assert v["design_effect"] == 20.0          # groups of 20: the groups' count, whatever the errors (rho 1)


def certified(cs, groups, risk):
    t = threshold(cs, risk, deff=calibrate.design_effect(cs, groups)[1])
    return 0 if t is None else sum(c >= t for c, _ in cs)


def test_a_second_error_no_longer_certifies_what_none_did_not():
    """700 decisions in groups of 5, a 1% target, errors at the lowest confidences, each in its own group: no error or
    one certified nothing (the groups count as 140 independent decisions), two errors all 700 (the ICC estimated from
    them fell from 1 to 0). The discount now depends on the groups alone."""
    groups = [f"d{i // 5}" for i in range(700)]
    conf = [round(1 - i / 700, 6) for i in range(700)]
    got = []
    for errors in range(6):
        wrong = {699 - 5 * j for j in range(errors)}
        got.append(certified([(c, i not in wrong) for i, c in enumerate(conf)], groups, 0.01))
    assert got == [0] * 6


@pytest.mark.parametrize("n, m", [(700, 5), (2000, 10), (3000, 3), (600, 2)])
def test_one_more_error_never_certifies_more(n, m):
    """For given confidences, adding an error never raises the count of certified decisions (one error at a time in
    another group, at a random confidence, up to 24)."""
    rng = np.random.default_rng(n + m)
    groups = [f"d{i // m}" for i in range(n)]
    conf = rng.uniform(0.5, 1.0, n).round(6).tolist()
    for risk in (0.01, 0.02, 0.05):
        ok, prev = [True] * n, None
        for g in rng.permutation(n // m)[:24].tolist():
            ok[g * m + int(rng.integers(m))] = False
            got = certified(list(zip(conf, ok)), groups, risk)
            assert prev is None or got <= prev, (risk, sum(not x for x in ok), prev, got)
            prev = got


def test_one_error_cannot_show_that_errors_go_apart():
    """A single error says nothing on whether errors go together: the ANOVA value depended only on the size of its
    group (0 in a group of the mean size, 1 in a singleton). Fewer than two errors in grouped decisions: rho 1, as
    with none (3.0.5)."""
    docs = [f"d{i // 10}" for i in range(300)]
    one = [(0.9, i != 57) for i in range(300)]
    assert calibrate.icc(one, docs) == 1.0
    assert calibrate.icc([(0.9, True)] * 300, docs) == 1.0
    assert calibrate.icc(one, [f"g{i}" for i in range(300)]) == 0.0  # (one decision per group: independent)
    two_apart = [(0.9, i not in (5, 157)) for i in range(300)]
    assert calibrate.icc(two_apart, docs) == 0.0  # (two errors in two documents: estimated, as before)


def test_one_error_no_longer_certifies_where_none_did_not():
    """300 fields of 30 documents: with no error the bound counts 30 independent decisions and does not certify a 5%
    target; one error counted all 300 as independent and certified it."""
    from basal.calibrate import design_effect, effective, within
    docs = [f"d{i // 10}" for i in range(300)]
    for errors in (0, 1):
        cs = [(0.9, i >= errors) for i in range(300)]
        n, e = effective(300, errors, design_effect(cs, docs)[1])
        assert n == 30 and not within(e, n, 0.05)


def test_documents_with_few_errors_are_not_certified_more_often_than_alpha():
    """Few errors in clustered documents (60 documents x 10 fields, a mean error of 1.2% that varies strongly by
    document, a 1% target): a single error certified 9.3% of 1,000 runs, every one of them wrong (above the 5% the bound
    allows); now none."""
    from basal.calibrate import design_effect, effective, within
    rng = np.random.default_rng(7)
    trials, wrong = 1000, 0
    for _ in range(trials):
        cs, groups = documents(rng, 60, 10, 0.012, conc=0.5)
        n, e = effective(len(cs), sum(not ok for _, ok in cs), design_effect(cs, groups)[1])
        wrong += within(e, n, 0.01)
    assert wrong / trials <= 0.05


def test_icc_reads_each_group_mean_once_and_gives_the_same_bits(monkeypatch):
    """The within-group sum of squares summed each group again for every decision in it (quadratic: 8000 decisions in
    two groups took about 0.1 s per call, and a fit calls it many times); each mean is read once now, and the result is
    the same float as the per-decision formula's, at the boundaries too."""
    import builtins
    import random

    import basal.calibrate as cal

    def reference(cs, groups):  # (the formula as it was, every mean recomputed per decision)
        from collections import defaultdict
        by = defaultdict(list)
        for (_, ok), g in zip(cs, groups):
            by[g].append(0.0 if ok else 1.0)
        N, k = len(cs), len(by)
        if N == k:
            return 0.0
        if k < 2 or sum(sum(v) for v in by.values()) < 2:
            return 1.0
        y = sum(sum(v) for v in by.values()) / N
        ssb = sum(len(v) * (sum(v) / len(v) - y) ** 2 for v in by.values())
        ssw = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) for v in by.values())
        msb, msw = ssb / (k - 1), ssw / (N - k)
        n0 = (N - sum(len(v) ** 2 for v in by.values()) / N) / (k - 1)
        den = msb + (n0 - 1) * msw
        return min(1.0, max(0.0, (msb - msw) / den)) if den > 0 else 1.0
    rng = random.Random(3)
    cases = [([(0.5, True)] * 9, list(range(9))), ([(0.5, False)] * 9, [i % 3 for i in range(9)]),
             ([(0.5, i != 4) for i in range(9)], [min(i, 4) for i in range(9)]),
             ([(0.5, i % 2 == 0) for i in range(12)], [0] * 5 + [1] * 4 + [2, 3, 4])]
    for n in range(2, 40):
        k = rng.randint(1, n)
        cases.append(([(0.5, rng.random() > rng.choice([0.05, 0.3, 0.9])) for _ in range(n)],
                      [rng.randrange(k) for _ in range(n)]))
    for cs, groups in cases:
        assert cal.icc(cs, groups) == reference(cs, groups)
    calls = [0]

    def counted(*a, **k):
        calls[0] += 1
        return builtins.sum(*a, **k)
    monkeypatch.setattr(cal, "sum", counted, raising=False)
    cs = [(0.5, i % 7 != 0) for i in range(2000)]
    cal.icc(cs, [i % 2 for i in range(2000)])
    assert calls[0] < 40, calls[0]  # (a few per group, not one per decision)
