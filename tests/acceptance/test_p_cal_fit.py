"""Acceptance tests for basal-calibrate: a fit through a running server (--url) keeps a compared file's certificate
only when the file was fitted on the weights that server serves, the quantisation a server reports names the fitted
file's engine, and the within-group variance of the design effect grows linearly with the group size."""
import json
import random
import time
from types import SimpleNamespace

import httpx
import pytest

import basal.calibrate as calibrate_module
from basal.calibrate import icc, main

NAME = "m"  # the display name both checkpoints are served under
SERVED = {"model_content": "c" * 64, "model_weights": "w" * 64}


def entry(**over):
    """GET /v1/models of a basal-serve started with --no-calibration: the temperatures are all 1.0."""
    e = {"name": NAME, "mode": "eager", "early_exit": [], "prompt_format": 1,
         "temperature_per_prim": {"choice": 1.0, "noul": 1.0, "score": 1.0}, **SERVED}
    e.update(over)
    return {k: v for k, v in e.items() if v is not None}


def noul_labels(path, n=40):
    """Labelled noul questions only: no choice question, so --keep-shipped choice keeps the compared file's choice
    temperature and threshold."""
    path.write_text("".join(json.dumps({"state": f"s{i}", "group": f"g{i}", "questions": {"q": {
        "type": "noul", "instructions": "?", "gold": "yes" if i % 3 else "no"}}}) + "\n" for i in range(n)),
        encoding="utf-8")
    return path


def fit_through(monkeypatch, tmp_path, served, *argv):
    """basal-calibrate LABELS --url http://h ARGV against a server whose GET /v1/models is `served` -> the fitted
    calibration (dict), or the SystemExit it refused with."""
    labels = noul_labels(tmp_path / "labels.jsonl")
    reply = SimpleNamespace(status_code=200, json=lambda: {"models": [served]})
    monkeypatch.setattr(httpx, "get", lambda *a, **k: reply)

    async def readouts(endpoint, bodies, *rest, **kw):
        return [{"answers": {"q": {"probabilities": {"true": 0.8, "false": 0.2}}}} for _ in bodies]
    monkeypatch.setattr(calibrate_module, "over_http", readouts)
    out = tmp_path / "out.json"
    out.unlink(missing_ok=True)
    try:
        main([str(labels), "--url", "http://h", "--min-per-type", "1", "--out", str(out), *argv])
    except SystemExit as e:
        return e
    return json.loads(out.read_text(encoding="utf-8"))


def compared_file(tmp_path, **fitted):
    """A calibration fitted by basal-calibrate on a checkpoint served as NAME, with a certified choice threshold of
    0.9 at max_error 0.05."""
    cal = {"prompt": 1, "engine": "eager",
           "temperature_per_prim": {"choice": 1.3, "noul": 1.2, "score": 1.1},
           "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9},
                                                                   "noul": {"confidence": 0.9}}}},
           "fitted_on": {"model": NAME, "tool": "basal-calibrate 3.0.5", "date": "2026-12-01", **fitted}}
    path = tmp_path / "compared.json"
    path.write_text(json.dumps(cal), encoding="utf-8")
    return path


def kept_choice(result):
    """The choice threshold at max_error 0.05 the fitted file carries over from the compared file, None when none."""
    if isinstance(result, SystemExit):
        return None
    if "choice" not in (result.get("fitted_on") or {}).get("kept_shipped", []):
        return None
    return ((result.get("thresholds") or {}).get("0.05", {}).get("per_type", {}).get("choice") or {}).get("confidence")


def test_p_h01__the_matching_weights_control_keeps_its_certificate(monkeypatch, tmp_path):
    """Control: a file fitted on the very weights the server serves keeps its choice threshold under --keep-shipped
    choice when --url is given without --model."""
    path = compared_file(tmp_path, **SERVED)
    cal = fit_through(monkeypatch, tmp_path, entry(), "--calibration", str(path), "--keep-shipped", "choice")
    assert not isinstance(cal, SystemExit), cal
    assert kept_choice(cal) == 0.9
    assert cal["fitted_on"]["model_weights"] == SERVED["model_weights"]


@pytest.mark.parametrize("served, fitted", [
    # the reviewer's case: the same display name, other content and weights digests
    (entry(), dict(model_content="d" * 64, model_weights="v" * 64)),
    # the same files but one tensor differs (model_weights reads every tensor)
    (entry(), dict(model_content=SERVED["model_content"], model_weights="v" * 64)),
    # the same weights read with another adapter
    (entry(adapter="lora@sha256:" + "a" * 64), dict(SERVED)),
    # another revision of the same repo with other model files, from a file that records the revision and model files
    # but no content digest (an older basal-calibrate)
    pytest.param(entry(revision="3" * 40, model_files="f3" * 8),
                 dict(revision="1" * 40, model_files="f1" * 8, tool="basal-calibrate 2.9.0"),
                 marks=pytest.mark.xfail(strict=True, reason="H01: not fixed: --url without --model compares the "
                                         "content/weights digests and the adapter only, not the served revision and "
                                         "model_files")),
], ids=["digests", "weights", "adapter", "revision"])
def test_p_h01__url_without_model_does_not_keep_a_foreign_certificate(monkeypatch, tmp_path, served, fitted):
    """basal-calibrate --url --calibration FILE (no --model): a compared file fitted on other weights, revision or
    adapter must not hand its certified choice threshold to a file that names the served weights. Either the fit
    refuses --keep-shipped choice (the file has no threshold left to keep) or the written file keeps none."""
    path = compared_file(tmp_path, **fitted)
    cal = fit_through(monkeypatch, tmp_path, served, "--calibration", str(path), "--keep-shipped", "choice")
    assert kept_choice(cal) is None, (
        "a certificate fitted on other weights was carried over into a file that names the served weights: "
        f"{cal['thresholds'] if isinstance(cal, dict) else cal}")
    if isinstance(cal, SystemExit):  # refused: for the threshold, not for an unrelated reason
        assert "threshold" in str(cal) or "keep" in str(cal), cal


def test_p_h01__url_without_model_does_not_compare_with_foreign_thresholds(monkeypatch, tmp_path, capsys):
    """Without --keep-shipped too: the compared file's thresholds, fitted on other weights, are left out (basal-serve
    leaves them out for the served weights), and the fit says so, as it does with --model."""
    path = compared_file(tmp_path, model_content="d" * 64, model_weights="v" * 64)
    capsys.readouterr()
    cal = fit_through(monkeypatch, tmp_path, entry(), "--calibration", str(path))
    err = capsys.readouterr().err
    if isinstance(cal, SystemExit):  # refusing the foreign file outright is safe too
        assert "fitted on" in str(cal) or "weights" in str(cal), cal
        return
    assert "not compared or kept" in err, err


# -- the quantisation a server reports -------------------------------------------------------------------------------
@pytest.mark.parametrize("mode, quant, engine", [
    ("fast", "int8", "int8"),  # the reviewer's case: mode fast run with --quant int8
    ("fp8", "fp8", "fp8"),     # the quantisation implied by the mode name
    ("fp8", None, "fp8"),      # a server that does not report quant: the mode name decides
    ("fast", None, "fast"),    # unquantised control
], ids=["explicit-int8", "implicit-fp8", "legacy-fp8", "unquantised"])
def test_p_m09__http_fit_records_the_servers_quantisation(monkeypatch, tmp_path, mode, quant, engine):
    """basal-calibrate --url against a server that reports mode and quant: the written file's engine is the one an
    in-process fit with --mode MODE --quant QUANT writes (int8 for fast + int8), so basal-serve picks the matching
    CALIBRATION.<engine>.json."""
    cal = fit_through(monkeypatch, tmp_path, entry(mode=mode, quant=quant), "--no-calibration")
    assert not isinstance(cal, SystemExit), cal
    assert cal["engine"] == engine


# -- the within-group variance of the ICC estimator ------------------------------------------------------------------
def reference_icc(cs, groups):
    """One-way ANOVA ICC as the docstring states it, with each group's count and error sum computed once (binary
    errors: within-group sum of squares s - s * s / n), and the same edge rules."""
    count, err = {}, {}
    for (_, ok), g in zip(cs, groups):
        count[g] = count.get(g, 0) + 1
        err[g] = err.get(g, 0) + (0 if ok else 1)
    N, k = len(cs), len(count)
    if N == k:
        return 0.0
    if k < 2:
        return 1.0
    total = sum(err.values())
    if total < 2:
        return 1.0
    y = total / N
    ssb = sum(count[g] * (err[g] / count[g] - y) ** 2 for g in count)
    ssw = sum(err[g] - err[g] * err[g] / count[g] for g in count)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - sum(n * n for n in count.values()) / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return min(1.0, max(0.0, (msb - msw) / den)) if den > 0 else 1.0


def boundary_cases():
    rng = random.Random(7)
    singleton = ([(0.9, i % 4 != 0) for i in range(12)], [f"g{i}" for i in range(12)])
    sizes = [1, 2, 3, 5, 8, 13]
    groups = [f"g{j}" for j, s in enumerate(sizes) for _ in range(s)]
    mixed = ([(0.9, rng.random() > 0.3) for _ in groups], groups)
    correlated = ([(0.9, g not in ("g3", "g5")) for g in groups], groups)
    zero = ([(0.9, True) for _ in groups], groups)
    allerr = ([(0.9, False) for _ in groups], groups)
    one = ([(0.9, i != 4) for i in range(len(groups))], groups)
    return {"singleton": singleton, "mixed": mixed, "correlated": correlated, "zero-error": zero,
            "all-error": allerr, "one-error": one}


@pytest.mark.parametrize("case", list(boundary_cases()))
def test_p_m15__icc_matches_the_count_and_sum_estimator(case):
    cs, groups = boundary_cases()[case]
    assert icc(cs, groups) == pytest.approx(reference_icc(cs, groups), abs=1e-12)


def test_p_m15__icc_is_linear_in_the_group_size():
    """Two equal groups of 16,000 decisions each: a loop that recomputes each group's sum for every element does
    2 x 16,000^2 additions (seconds); one pass over the decisions takes milliseconds. The bound leaves a wide margin
    for a slow or busy machine."""
    rng = random.Random(3)
    n = 32_000
    groups = ["a" if i % 2 else "b" for i in range(n)]
    cs = [(0.9, rng.random() > (0.2 if g == "a" else 0.4)) for g in groups]
    best = float("inf")
    for _ in range(2):
        t0 = time.perf_counter()
        rho = icc(cs, groups)
        best = min(best, time.perf_counter() - t0)
    assert rho == pytest.approx(reference_icc(cs, groups), abs=1e-9)
    assert best < 0.6, f"icc of {n} decisions in two groups took {best:.2f} s (quadratic in the group size)"
