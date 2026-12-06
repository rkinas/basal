"""Acceptance tests for review findings on the server's decision logic, calibration and decision tools, written from
the findings' scenarios: the engine a calibration file was fitted on (H1), think mode with rank questions (M7, M8),
facts on long amounts and capitalised budget words (M10, M12), task names (M11), basal-fit-decisions' retention test
(M27), basal-calibrate's option-order branches (M28), the cluster discount (M29) and basal-fold-temperature (M30).
CPU only, stub engines, no network."""
import asyncio
import hashlib
import io
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal, localcontext
from types import SimpleNamespace

import pytest
import torch

import basal.server as S
from basal import calibrate as C
from basal import fit_decisions as fd
from basal import fold
from basal import think as T
from basal.facts import inject
from tests.test_calibrate import WEIGHT, StubBackend, synthetic
from tests.test_http_status import AppServer, Engine, post
from tests.test_server import FakeServer, Tok

NOUL = {"type": "noul", "instructions": "Covered?", "criteria": {"true": "Yes ~0.95", "false": "No ~0.05"},
        "max_error": 0.05}


def ask(srv, body):
    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return await srv.decide(body)
        finally:
            w.cancel()
    return asyncio.run(go())


# -- H1: the engine a --calibration file was fitted on ---------------------------------------------------------------
@pytest.fixture
def stub_model(tmp_path, monkeypatch):
    """A model folder without weights; the eager, MLX and GGUF engines replaced by the stub engine."""
    md = tmp_path / "model"
    md.mkdir()
    monkeypatch.setattr(S, "resolve", lambda *_, **__: md)
    for name in ("EagerBackend", "MLXBackend", "GGUFBackend"):
        monkeypatch.setattr(S, name, StubBackend)
    return md


def h1_file(engine=None):
    cal = {"prompt": 1, "temperature_per_prim": {"choice": 1.0, "noul": 1.0, "score": 1.0},
           "thresholds": {"0.05": {"confidence": 0.6, "per_type": {"noul": {"confidence": 0.6}}}},
           "fitted_on": {"model": "basal-x"}}
    if engine is not None:  # (basal-calibrate writes "engine" at the top and its run's engine in fitted_on)
        cal["engine"] = engine
        cal["fitted_on"]["engine"] = engine
    return cal


def h1_serve(tmp_path, cal, mode, *extra):
    f = tmp_path / f"C-{mode}.json"
    f.write_text(json.dumps(cal), encoding="utf-8")
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    args = ["--mode", mode] + (["--gguf", str(gguf)] if mode == "gguf" else []) + \
        ["--model", "basal-x", "--calibration", str(f), *extra]
    return S.Server(S.parser().parse_args(args))


@pytest.mark.parametrize("fitted, mode", [("fast", "mlx"), ("fast", "gguf"), ("nvfp4", "eager"), ("mlx", "gguf")])
def test_mk_h1__a_file_fitted_on_another_engine_certifies_nothing(tmp_path, stub_model, fitted, mode):
    """basal-calibrate --mode fast, then basal-serve --mode mlx|gguf --calibration that.json (and the other way round):
    the thresholds were certified on another engine's probabilities, so they are not applied, the answers are marked
    unvalidated, the temperatures are kept, and --strict-calibration refuses the file."""
    cal = h1_file(fitted)
    srv = h1_serve(tmp_path, cal, mode)
    assert S.certified_table(srv.cal) == {}, f"{fitted} file served with --mode {mode}: its thresholds are applied"
    assert srv.temps == cal["temperature_per_prim"]
    a = ask(srv, {"state": "x", "questions": {"q": NOUL}})["answers"]["q"]
    assert a["abstain"] is True and a.get("calibration") == "unvalidated"
    with pytest.raises(SystemExit):
        h1_serve(tmp_path, cal, mode, "--strict-calibration")
    # the same file on an engine of its own family, and a file that does not say its engine: as before
    if fitted == "fast":
        own = h1_serve(tmp_path, cal, "eager")
        assert S.certified_table(own.cal) != {}
    plain = h1_serve(tmp_path, h1_file(None), mode)
    assert S.certified_table(plain.cal) != {}
    a = ask(plain, {"state": "x", "questions": {"q": NOUL}})["answers"]["q"]
    assert a["abstain"] is False and "calibration" not in a


# -- M7 / M8: think mode and rank questions --------------------------------------------------------------------------
class ThinkProbe(T.ThinkServer, FakeServer):
    """A --think auto server over the stub engine of FakeServer (equal probabilities, so no type is certified and
    every plain question routes to readout 2); readout 2 is a stub that spends 7 reasoning tokens per question."""

    def __init__(self):
        FakeServer.__init__(self, lambda p, ids: [1 / len(ids)] * len(ids))
        self.think, self.think_cal, self.think_cal_name, self.think_log = "auto", {}, "off", None
        self.thought = []

    async def think_one(self, q):
        self.thought.append(q["name"])
        n = len(q["options"])
        return ([0.9] + [0.1 / (n - 1)] * (n - 1), "note", 7, 0), None


RANK = {"type": "rank", "instructions": "Does {candidate} mention cats?",
        "candidates": [f"passage number {i}" for i in range(12)], "chunk": 4, "top": 3}
PLAIN = {"type": "choice", "instructions": "Which?", "criteria": ["a", "b"]}


def test_mk_m7__rank_questions_never_think_on_a_think_auto_server():
    """docs/THINKING.md: rank questions never think. Without a certified threshold every candidate's yes / no question
    would reason (one generation per candidate) while usage said output_tokens 0. The request's plain question still
    thinks."""
    s = ThinkProbe()
    out = asyncio.run(s._run({"state": "Which passage mentions cats?", "questions": {"r": RANK, "q": PLAIN}}))
    assert out["answers"]["r"]["type"] == "rank"
    assert s.thought == ["q"], f"{len(s.thought)} think calls for one rank question and one plain question"
    assert out["answers"]["q"]["think"]["tokens"] == 7


def test_mk_m7__usage_counts_the_reasoning_tokens_a_rank_request_spent():
    s = ThinkProbe()
    out = asyncio.run(s._run({"state": "Which passage mentions cats?", "questions": {"r": RANK}}))
    assert out["usage"]["output_tokens"] == 7 * len(s.thought)
    assert s.thought == []


def read_lines(buf, start):
    return [json.loads(x) for x in buf.getvalue().splitlines()[start:]]


def test_mk_m8__a_rank_requests_log_lines_keep_their_rank_part_and_the_requests_draw():
    """--think auto --log-decisions --review-sample: every line a rank request writes names its part ("rank": {...}),
    carries the client request's id and its audit draw, which the response's "review" mark agrees with."""
    s = ThinkProbe()
    s.think_log = io.StringIO()
    s.review_rate, s.review_key = 0.5, b"k" * 32
    seen = 0
    for i in range(16):
        out = asyncio.run(s._run({"state": "Which passage mentions cats?", "questions": {"r": RANK}, "id": f"c{i}"}))
        lines = read_lines(s.think_log, seen)
        seen += len(lines)
        assert lines, "a rank request on a think server wrote no line"
        assert all(isinstance(x.get("rank"), dict) for x in lines), "a rank request's line lost its \"rank\" part"
        assert len({x["request_id"] for x in lines}) == 1, "one client request, several request ids"
        drawn = out["answers"]["r"].get("review") is True
        assert all(x["review_sample"]["in"] is drawn for x in lines), f"request c{i}: the log's draw contradicts it"


class FlakyLog(io.StringIO):
    """A decision log whose first write fails (a full disk)."""

    def __init__(self):
        super().__init__()
        self.fail = 1

    def write(self, s):
        if self.fail:
            self.fail -= 1
            raise OSError("no space left on device")
        return super().write(s)


def test_mk_m8__a_failed_log_write_does_not_log_every_later_request_twice():
    s = ThinkProbe()
    s.think_log = FlakyLog()
    try:
        asyncio.run(s._run({"state": "text", "questions": {"q": PLAIN}}))
    except OSError:
        pass
    asyncio.run(s._run({"state": "other text", "questions": {"q": PLAIN}}))
    lines = read_lines(s.think_log, 0)
    assert len(lines) == 1, f"one request after a failed write, {len(lines)} log lines"


# -- M10: facts on a very long zloty amount --------------------------------------------------------------------------
@pytest.mark.parametrize("state, digits", [("Cena netto {} zł, VAT 23%.", 58), ("Cena netto {} zł, VAT 23%.", 90),
                                           ("Budżet projektu {} zł. Wydano 2 000 zł.", 60)])
def test_mk_m10__facts_auto_on_a_very_long_amount_is_no_server_error(state, digits):
    body = {"state": state.format("9" * digits), "facts": "auto",
            "questions": {"q": {"type": "noul", "instructions": "Is the amount right?"}}}
    r = post(AppServer(Engine()), body)
    assert r.status_code in (200, 422), f"{digits} digits: HTTP {r.status_code} {r.text[:200]}"


def _exact(x, k, op):
    with localcontext() as c:
        c.prec = 300
        v = x * k if op == "×" else x / k
        return v.quantize(Decimal("0.01"), ROUND_HALF_UP)


def test_mk_m10__facts_never_state_a_rounded_vat_amount():
    """Between 29 and 57 digits the VAT lines were rounded to 28 significant digits (999...9 × 1,23 printed as
    1 230 000 ... 000,00 zł): a stated amount is exact, or none is stated."""
    num = r"(\d{1,3}(?: \d{3})*,\d{2})"
    for n in (29, 30, 40, 57):
        text = inject(f"Cena netto {'9' * n} zł, VAT 23%.")
        for a, op, k, b in re.findall(num + r" zł ([×÷]) (\d+,\d+) = " + num + " zł", text):
            x, kk = Decimal(a.replace(" ", "").replace(",", ".")), Decimal(k.replace(",", "."))
            got = Decimal(b.replace(" ", "").replace(",", "."))
            assert got == _exact(x, kk, op), f"{n} digits: {a} {op} {k} = {b}, exactly {_exact(x, kk, op)}"


# -- M11: task questions named X and X: ------------------------------------------------------------------------------
def test_mk_m11__task_questions_named_x_and_x_colon_are_no_server_error():
    cls = {"type": "classify", "labels": {"a": "Alpha", "b": "Beta"}}
    for qs in ({"X": cls, "X:": cls}, {"X:": cls, "X": cls}):
        r = post(AppServer(Engine()), {"state": "Invoice 1240 PLN.", "questions": qs})
        assert r.status_code in (200, 422), f"{list(qs)}: HTTP {r.status_code} {r.text[:200]}"
        if r.status_code == 200:
            ans = r.json()["answers"]
            assert set(ans) == {"X", "X:"} and all(a["type"] == "classify" and "label" in a for a in ans.values())


# -- M12: the budget fact with a sentence-initial "Wykorzystano" / "Wydano" (decided: the right remainder or none) --
def test_mk_m12__the_budget_fact_reads_capitalised_spending_words():
    """A sentence-initial "Wykorzystano" / "Wydano" was missed: the subtraction skipped, or a misleading remainder
    printed (10 000 - 2 000 = 8 000 where the real remainder is 5 000). The plain forms give the right remainder.
    For spending spread over several sentences the right remainder, or none, is accepted (the decision: where a fact
    cannot be read right, none is given), never a wrong one."""
    text = inject("Budżet projektu wynosi 10 000 zł. Wykorzystano 3 000 zł.")
    assert "= 7 000,00 zł" in text, text
    text = inject("Budżet projektu wynosi 10 000 zł. Wydano 4 000 zł.")
    assert "= 6 000,00 zł" in text, text
    text = inject("Budżet projektu wynosi 10 000 zł. Na sprzęt wydano 2 000 zł. Wydano też 3 000 zł na szkolenia.")
    remainders = re.findall(r"budżet [\d ]+,\d{2} zł − .* = ([\d ]+,\d{2}) zł", text)
    assert "8 000,00 zł" not in text and all(x == "5 000,00" for x in remainders), text


# -- M27: basal-fit-decisions with few GATE groups -------------------------------------------------------------------
COND = {"facts": "off", "early_exit": None, "media": False}


def fd_row(space, p, gold, group, line):
    r = dict(part="train", line=line, id=None, question="q", answer_space=space, type="noul", schema_hash="a" * 64,
             keys=["true", "false"], gold=gold, group=group, explicit_group=True, request=dict(COND), p=[p, 1 - p])
    assert fd.row_problem(r) is None, fd.row_problem(r)
    return r


def groups_in(part, k, prefix):
    out, i = [], 0
    while len(out) < k:
        g = f"{prefix}{i}"
        if fd.split_of(fd_row("s", 0.5, 0, g, 1), False) == part:
            out.append(g)
        i += 1
    return out


@pytest.mark.parametrize("gate_groups", [1, 2, 3, 4])
def test_mk_m27__a_rule_is_not_kept_on_a_handful_of_gate_groups(gate_groups):
    """A threshold that wins on FIT, then a GATE of 1-4 groups whose every decision gains: the bootstrap gave
    p = 1 / (draws + 1) and kept the rule, whatever the evidence; no test can tell signal from noise on so few groups
    (an exact group-level sign-flip test cannot go below 2^-G)."""
    rows, line = [], 0
    for g in groups_in("fit", 30, "fit-"):
        for j in range(20):
            line += 1
            p = (j + 0.5) / 20
            rows.append(fd_row("late", p, 0 if p >= 0.7 else 1, g, line))
    for g in groups_in("gate", gate_groups, "gate-"):
        for j in range(10):
            line += 1
            rows.append(fd_row("late", 0.55 + j * 0.01, 1, g, line))  # the baseline says true, the rule false: a gain
    records, tests, _, _ = fd.fit_spaces(rows, SimpleNamespace(retention="bundle", alpha=0.05, draws=2000, seed=0,
                                                               id=None))
    rec = records["late"]
    assert rec.get("candidate") is not None, rec  # (the change won on FIT: the retention test decides)
    assert rec["status"] != "kept", f"kept on {gate_groups} GATE group(s): {rec['reason']}"


# -- M28: basal-calibrate --orders auto picks the branches as basal-serve does ---------------------------------------
class OrderBiased:
    """Stub engine with a position bias: the option shown first gets three times its weight, so a second option
    order moves the canonical probabilities and --orders auto's choice of branches matters."""
    policies = {}

    def __init__(self, *_, **__):
        self.tok = Tok()

    def run_shared(self, groups, policy=None):
        out = []
        for prompts, lids in groups:
            res = []
            for p, ids in zip(prompts, lids):
                w = [float(x) for x in WEIGHT.findall("".join(map(chr, p)))][: len(ids)]
                w[0] *= 3.0
                res.append([x / sum(w) for x in w])
            out.append(res)
        return out


def certified_vs_served(tmp_path, monkeypatch, orders):
    """basal-calibrate in process with --orders <orders> on the biased stub, then basal-serve with the written file:
    -> None when basal-calibrate refuses, else the decisions whose served probabilities are not the ones the file was
    fitted and certified on (its saved rows at the fitted temperature)."""
    md = tmp_path / "model"
    md.mkdir()
    monkeypatch.setattr(S, "resolve", lambda *_, **__: md)
    monkeypatch.setattr(S, "EagerBackend", OrderBiased)
    labelled, out, rows_f = tmp_path / "l.jsonl", tmp_path / "C.json", tmp_path / "rows.jsonl"
    synthetic(labelled, n=600)
    try:
        C.main([str(labelled), "--mode", "eager", "--model", "stub", "--orders", orders, "--out", str(out),
                "--save-rows", str(rows_f)])
    except SystemExit as e:
        if e.code in (0, None):
            raise
        return None
    cal = json.loads(out.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in rows_f.read_text(encoding="utf-8").splitlines()][1:]
    srv = S.Server(S.parser().parse_args(["--mode", "eager", "--model", "stub", "--orders", orders,
                                          "--calibration", str(out)]))
    lines = [json.loads(x) for x in labelled.read_text(encoding="utf-8").splitlines()]

    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return [await srv.decide({"state": rec["state"], "questions": {
                n: {k: v for k, v in q.items() if k != "gold"} for n, q in rec["questions"].items()}})
                for rec in lines]
        finally:
            w.cancel()
    outs = asyncio.run(go())
    bad = []
    for r in rows:
        got = [outs[r["line"] - 1]["answers"][r["name"]]["probabilities"][k] for k in r["keys"]]
        want = S.temper(torch.tensor(r["p"]), S.temperature(cal, r["prim"], len(r["p"]))).tolist()
        if max(abs(x - y) for x, y in zip(got, want)) > 1e-4:
            bad.append(r["line"])
    return bad


def test_mk_m28__orders_auto_is_refused_or_certified_on_the_served_branches(tmp_path, monkeypatch):
    """basal-calibrate chose --orders auto's second-order branches at T = 1, basal-serve with the fitted temperature:
    for decisions near the band the certified probabilities were not the served ones. Refusing --orders auto in
    basal-calibrate, or a second pass with the fitted temperatures, both close it."""
    bad = certified_vs_served(tmp_path, monkeypatch, "auto")
    assert not bad, f"{len(bad)} of 600 decisions are served with other probabilities than certified"


# -- M29: the cluster discount and the number of errors --------------------------------------------------------------
def m29_rows(errors, n=700):
    """700 yes / no decisions in groups of 5, confidences falling from 1, the `errors` least confident ones wrong, each
    in its own group."""
    wrong = {n - 1 - 5 * j for j in range(errors)}
    return [dict(prim="noul", group=f"g{i // 5}", gold=1 if i in wrong else 0, p=[1 - i * 1e-4, i * 1e-4],
                 keys=["true", "false"], line=i + 1, name="q", family="f", req=i) for i in range(n)]


def test_mk_m29__fewer_errors_never_certify_fewer_decisions():
    """0 or 1 error certified nothing at 1% while 2 errors certified all 700: the discount jumped from rho = 1 to 0."""
    accepted = []
    for e in range(6):
        rows = m29_rows(e)
        thr = C.per_type_thresholds(rows, [], {"noul": 1.0}, {}, 0.01)["noul"].get("confidence")
        accepted.append(0 if thr is None else sum(r["p"][0] >= thr - 1e-6 for r in rows))
    assert all(a >= b for a, b in zip(accepted, accepted[1:])), f"accepted at 0..5 errors: {accepted}"


# -- M30: basal-fold-temperature -------------------------------------------------------------------------------------
def tiny_llama_files():
    from safetensors.torch import save
    return {"model.safetensors": save({"model.norm.weight": torch.ones(8), "model.layers.0.mlp.weight": torch.ones(8, 8),
                                       "lm_head.weight": torch.ones(16, 8)}),
            "config.json": json.dumps({"model_type": "llama"}).encode()}


def tiny_llama(d):
    d.mkdir()
    for name, content in tiny_llama_files().items():
        (d / name).write_bytes(content)
    return d


def hub_snapshot(root, repo, rev, files):
    """A snapshot of `repo` at `rev` in a Hugging Face cache: each file a link into blobs/, named by its sha256."""
    base = root / f"models--{repo.replace('/', '--')}"
    snap = base / "snapshots" / rev
    for name, content in files.items():
        blob = base / "blobs" / hashlib.sha256(content).hexdigest()
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(content)
        f = snap / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.symlink_to(os.path.relpath(blob, f.parent))
    return snap


SHIPPED_STYLE = {"orders": 1, "temperature_per_prim": {"choice": 2.0, "noul": 1.5, "score": 1.2},
                 "thresholds": {"0.05": {"confidence": 0.7}}, "source_tag": "shipped"}


def test_mk_m30__thresholds_of_a_shipped_style_file_carry_forward_to_the_folded_model(tmp_path, monkeypatch):
    """(a) The docstring: thresholds carry forward for a known single order. A model downloaded from the Hub with a
    shipped-style CALIBRATION.json (no fitted_on), whose thresholds basal-serve applies, folded: the folded (local)
    model lost them at serve, because no content binding was written."""
    files = dict(tiny_llama_files(), **{"CALIBRATION.json": json.dumps(SHIPPED_STYLE).encode()})
    snap = hub_snapshot(tmp_path / "hub", "Org/m", "1" * 40, files)
    assert S.foreign_calibration(SHIPPED_STYLE, "Org/m", snap, kind="eager") is None  # (it holds for the source)
    out = tmp_path / "folded"
    fold.main(["--model", str(snap), "--out", str(out)])
    folded = json.loads((out / "CALIBRATION.json").read_text(encoding="utf-8"))
    assert folded["thresholds"] == SHIPPED_STYLE["thresholds"]
    monkeypatch.setattr(S, "resolve", lambda *_, **__: out)
    monkeypatch.setattr(S, "EagerBackend", StubBackend)
    srv = S.Server(S.parser().parse_args(["--mode", "eager", "--model", str(out), "--orders", "1"]))
    assert srv.cal_unvalidated is None and getattr(srv, "cal_foreign", None) is None, srv.cal_unvalidated
    assert S.certified_table(srv.cal) == {"0.05": {"choice": 0.7, "noul": 0.7, "score": 0.7}}


def test_mk_m30__a_calibration_given_to_pick_t_is_not_applied_twice_to_the_folded_model(tmp_path, monkeypatch):
    """(b) --calibration mine.json picks T but was not written rescaled into the output: serving the folded model with
    mine.json tempers twice. The given file is written rescaled, or such a file is refused on a folded model."""
    md = tiny_llama(tmp_path / "src")
    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps(dict(SHIPPED_STYLE, fitted_on={"model": "src", "orders": 1})), encoding="utf-8")
    out = tmp_path / "folded"
    fold.main(["--model", str(md), "--out", str(out), "--calibration", str(mine)])
    written = []
    for f in out.glob("*.json"):
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("temperature_folded") == 2.0 and "temperature_per_prim" in data:
            written.append(data)
    if written:
        assert all(d["temperature_per_prim"]["choice"] == pytest.approx(1.0) for d in written)
        return
    monkeypatch.setattr(S, "resolve", lambda *_, **__: out)
    monkeypatch.setattr(S, "EagerBackend", StubBackend)
    try:
        srv = S.Server(S.parser().parse_args(["--mode", "eager", "--model", str(out), "--orders", "1",
                                              "--calibration", str(mine)]))
    except SystemExit:
        return
    assert srv.temps.get("choice") != 2.0, "the folded model (T = 2 in its weights) is tempered again by T = 2"
