"""fit_temperature's memo (#92): the per-row NLLs computed once and reused by the leave-one-family-out fits give the
mean NLLs of the per-temperature loop bit for bit, so the same temperatures, ties included (the first minimum)."""
import numpy as np

import basal.calibrate as calibrate_module
from basal.calibrate import T_GRID, T_POINTS, fit_temperature, is_cert, lofo, row_nll


def loop_nll(rows):
    """The mean NLLs of the loop fit_temperature ran before the memo (basal 2.8)."""
    K = max(len(r["p"]) for r in rows)
    L = np.full((len(rows), K), -np.inf)
    for i, r in enumerate(rows):
        L[i, : len(r["p"])] = np.log(np.clip(r["p"], 1e-12, 1))
    gold = np.array([r["gold"] for r in rows])
    grid = np.exp(np.linspace(np.log(T_GRID[0]), np.log(T_GRID[1]), 241))
    nll = []
    for t in grid:
        z = L / t
        m = z.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
        nll.append(float(np.mean(lse - z[np.arange(len(rows)), gold])))
    return np.array(nll)


def rows(n, family, k_max=255, seed=0):
    """Choice rows with 2..k_max options, over-confident, the gold drawn from the calibrated distribution."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        k = int(rng.integers(2, k_max + 1)) if rng.random() < 0.2 else int(rng.integers(2, 11))
        q = rng.dirichlet([0.5] * k)
        p = np.maximum(q ** 1.7, 1e-12)
        out.append(dict(prim="choice", p=list(p / p.sum()), gold=int(rng.choice(k, p=q)), group=f"{family}-{i}",
                        family=family))
    return out


def same_bits(a, b):
    return np.array_equal(np.asarray(a, dtype=np.float64).view(np.int64), np.asarray(b, dtype=np.float64).view(np.int64))


def test_same_nll_and_temperature_as_the_loop():
    rs = rows(400, "a")
    nll = row_nll(rs, max(len(r["p"]) for r in rs)).mean(1)
    assert same_bits(nll, loop_nll(rs))
    assert same_bits(T_POINTS, np.exp(np.linspace(np.log(T_GRID[0]), np.log(T_GRID[1]), 241)))
    assert fit_temperature(rs) == float(T_POINTS[int(np.argmin(loop_nll(rs)))])


def test_memo_across_overlapping_fits():
    """One memo over every family left out (the padding K changes where the widest rows are left out) gives each fit
    the loop's means bit for bit."""
    data = rows(150, "a", seed=1) + rows(150, "b", k_max=40, seed=2) + rows(150, "c", k_max=12, seed=3)
    memo = {}
    for f in ("a", "b", "c", None):
        rs = [r for r in data if r["family"] != f]
        T = fit_temperature(rs, memo)
        assert T == fit_temperature(rs) == float(T_POINTS[int(np.argmin(loop_nll(rs)))])
        K = max(len(r["p"]) for r in rs)
        assert same_bits(np.stack([memo[id(r), K] for r in rs], axis=1).mean(1), loop_nll(rs))
    assert len({K for _, K in memo}) == 2  # family a holds the widest rows: K without it is b's widest


def test_tied_minima_take_the_first_temperature():
    """Decisions certain and right: the NLL is 0.0 at every low temperature, the loop took the first of them."""
    rs = [dict(prim="choice", p=[1.0, 0.0, 0.0], gold=0, group=str(i), family="a") for i in range(20)]
    nll = loop_nll(rs)
    assert (nll == nll.min()).sum() > 1
    assert fit_temperature(rs) == float(T_POINTS[0]) == float(T_POINTS[int(np.argmin(nll))])


def test_lofo_unchanged_by_the_memo(monkeypatch):
    data = rows(300, "a", seed=4) + rows(300, "b", k_max=30, seed=5) + rows(300, "c", seed=6)
    split = [r for r in data if not is_cert(r["group"])], [r for r in data if is_cert(r["group"])]
    with_memo = lofo(*split, {}, {}, 50, 2)
    plain = calibrate_module.fit_temperature
    monkeypatch.setattr(calibrate_module, "fit_temperature", lambda rs, memo=None: plain(rs))
    assert lofo(*split, {}, {}, 50, 2) == with_memo
