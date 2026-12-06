"""Acceptance tests for the round-1 review findings SRV-08 to SRV-16 (server core: calibration keys, multi
validation, the ask_if cycle check, the model digests, GET /v1/models hashing, think mode, server minors and the
release date). Each test follows the reviewer's scenario through the server's public surface: the HTTP app over a
stub engine, the real Server on the stub engine of tests/test_calibrate.py, the parser and the documented helpers."""
import asyncio
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import httpx
import pytest
import torch
from starlette.testclient import TestClient

import basal
import basal.server as server_module
from basal.server import Server, http_app, parser, to_items
from tests.test_calibrate import StubBackend
from tests.test_server import FakeServer

ROOT = Path(__file__).resolve().parents[2]


# -- helpers ---------------------------------------------------------------------------------------------------------
class AppServer(FakeServer):
    """The stub server behind the whole HTTP app (as tests/test_server_validation.py builds it)."""
    async def serve(self, body):
        return await self._run(body)


def app_client(probs=(0.5, 0.5), srv=None):
    return TestClient(http_app(srv or AppServer(list(probs)), "fast"), raise_server_exceptions=False)


def post(client, path, body):
    return client.post(path, content=json.dumps(body, allow_nan=True).encode(),
                       headers={"content-type": "application/json"})


def one(q, name="q"):
    return {"state": "Customer asked about the parcel.", "questions": {name: q}}


@pytest.fixture
def stub_engine(tmp_path, monkeypatch):
    """A model folder served by the stub engine behind --mode eager (its probabilities: the "~p" written at the end of
    each option)."""
    md = tmp_path / "model"
    md.mkdir()
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: md)
    monkeypatch.setattr(server_module, "EagerBackend", StubBackend)
    return md


def serve(*argv, model="stub"):
    return Server(parser().parse_args(["--mode", "eager", "--model", str(model), *argv]))


def ask(srv, body, timeout=None):
    async def go():
        w = asyncio.get_running_loop().create_task(srv.worker())
        try:
            return await (srv.decide(body) if timeout is None else asyncio.wait_for(srv.decide(body), timeout))
        finally:
            w.cancel()
    return asyncio.run(go())


NOUL = {"type": "noul", "instructions": "Covered?", "criteria": {"true": "Yes ~0.95", "false": "No ~0.05"}}


def write_cal(tmp_path, cal, name="C.json"):
    f = tmp_path / name
    f.write_text(cal if isinstance(cal, str) else json.dumps(cal), encoding="utf-8")
    return f


# -- SRV-08: calibration keys looked up as exact strings -------------------------------------------------------------
CAL_010 = {"prompt": 1, "temperature_per_prim": {"choice": 1.0, "noul": 1.0, "score": 1.0},
           "thresholds": {"0.10": {"confidence": 0.6, "per_type": {"noul": {"confidence": 0.6},
                                                                   "choice": {"confidence": 0.6}}}},
           "conformal": {"levels": {"0.90": {"per_type": {"noul": {"p_min": 0.2}}}}}}


def test_r1_srv_08__a_file_keyed_0_10_certifies_max_error_0_1(tmp_path, stub_engine):
    """The reviewer's file: thresholds keyed "0.10" load, then every max_error 0.1 decision was deferred (looked up
    as "0.1")."""
    srv = serve("--calibration", str(write_cal(tmp_path, CAL_010)))
    act = dict(NOUL, type="act", costs={"wrong": 2, "defer": 1}, max_error=0.1)
    ans = ask(srv, {"state": "x", "questions": {"q": dict(NOUL, max_error=0.1), "a": act}})["answers"]
    assert ans["q"]["abstain"] is False and "max_error" not in ans["q"]     # 0.95 >= the certified 0.6
    assert ans["a"]["deferred"] is False and ans["a"]["action"] == "true"


def test_r1_srv_08__a_conformal_level_keyed_0_90_holds_for_coverage_0_9(tmp_path, stub_engine):
    srv = serve("--calibration", str(write_cal(tmp_path, CAL_010)))
    ans = ask(srv, {"state": "x", "questions": {"s": dict(NOUL, coverage=0.9)}})["answers"]["s"]
    assert ans["answer_set"] == ["true"] and "coverage_note" not in ans     # p_min 0.2 leaves out "false" (0.05)


def test_r1_srv_08__models_reports_the_certificate_of_a_0_10_key(tmp_path, stub_engine):
    srv = serve("--calibration", str(write_cal(tmp_path, CAL_010)))
    entry = TestClient(http_app(srv, "eager")).get("/v1/models").json()["models"][0]
    certified = {float(k): v for k, v in (entry.get("certified") or {}).items()}
    assert certified.get(0.1, {}).get("noul") == 0.6


def test_r1_srv_08__two_keys_of_one_target_are_refused(tmp_path, stub_engine):
    """"0.1" and "0.10" name the same target with two thresholds: the file is refused at start-up, not one of the two
    applied silently (the reviewer's fix: re-key at load and refuse collisions)."""
    cal = dict(CAL_010, thresholds={"0.1": {"per_type": {"noul": {"confidence": 0.6}}},
                                    "0.10": {"per_type": {"noul": {"confidence": 0.99}}}})
    with pytest.raises(SystemExit):
        serve("--calibration", str(write_cal(tmp_path, cal)))


# -- SRV-09: multi validation under the default objective ------------------------------------------------------------
MULTI = {"type": "multi", "instructions": "Which apply?", "criteria": {"a": "A", "b": "B", "c": "C"}}


@pytest.mark.parametrize("field, value", [("max", -1), ("threshold", -5), ("min", 1.5)],
                         ids=["max-minus-1", "threshold-minus-5", "min-1.5"])
def test_r1_srv_09__multi_bounds_out_of_range_are_refused(field, value):
    r = post(app_client((0.9, 0.9, 0.1)), "/v1/systemone", one(dict(MULTI, **{field: value}), "colours"))
    assert r.status_code == 422, r.text
    assert "colours" in r.json()["error"]


def test_r1_srv_09__max_minus_1_never_drops_a_selected_label():
    """max: -1 sliced the selection (sel[:-1]): a label the model selected went missing from the answer."""
    r = post(app_client((0.9, 0.1)), "/v1/systemone", one(dict(MULTI, max=-1)))
    if r.status_code != 422:
        ans = r.json()["answers"]["q"]
        assert set(ans["selected"]) == {k for k, p in ans["probabilities"].items() if p >= ans["threshold"]}


def test_r1_srv_09__threshold_null_names_the_question():
    r = post(app_client((0.9, 0.9, 0.1)), "/v1/systemone", one(dict(MULTI, threshold=None), "colours"))
    assert r.status_code == 200 or (r.status_code == 422 and "colours" in r.json()["error"]), r.text


# -- SRV-10: the ask_if cycle check -----------------------------------------------------------------------------------
def chain(n):
    qs = {"q0": {"type": "noul", "instructions": "First?"}}
    for i in range(1, n):
        qs[f"q{i}"] = {"type": "noul", "instructions": f"Step {i}?", "ask_if": {f"q{i - 1}": ["yes"]}}
    return qs


def gate_time(n):
    qs = chain(n)
    items = to_items("", qs, 10, force_lang="en")
    best = float("inf")
    for _ in range(5):
        t = time.perf_counter()
        server_module.ask_gates(qs, items)
        best = min(best, time.perf_counter() - t)
    return best


def test_r1_srv_10__cycle_check_of_a_4096_chain_is_linear():
    """The reviewer's 4,096-question ask_if chain: four times the questions must cost about four times as long, not
    sixteen (the check rescanned every question once per level)."""
    gate_time(256)  # (warm-up)
    small, big = gate_time(1024), gate_time(4096)
    assert big / small < 8, (small, big)


def test_r1_srv_10__cycle_check_runs_once_per_request(monkeypatch):
    calls = []
    real = server_module.ask_gates

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(server_module, "ask_gates", counted)
    out = asyncio.run(FakeServer([0.7, 0.3])._run({"state": "s", "questions": chain(30)}))
    assert len(out["answers"]) == 30
    assert len(calls) == 1


# -- SRV-11: model digests ------------------------------------------------------------------------------------------
def basal_sources():
    return "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "basal").rglob("*.py"))


@pytest.mark.parametrize("name", ["whole_sha256", "tensors_sampled"])
def test_r1_srv_11__no_dead_digest_helpers(name):
    """whole_sha256 (and its _WHOLE memo) and tensors_sampled had no caller left in basal/ once model_weights became
    model_content: delete them, or call them."""
    if not hasattr(server_module, name):
        return
    calls = [m for m in re.finditer(rf"(?<![\w.]){name}\(|\.{name}\(", basal_sources())]
    defs = len(re.findall(rf"def {name}\(", basal_sources()))
    assert len(calls) > defs, f"{name} is defined but never called"


def test_r1_srv_11__docs_describe_one_full_content_digest():
    """docs/CALIBRATION.md described model_content as the first, middle and last MiB of a file and model_weights as
    every tensor's first, middle and last 4 KiB; both are the full content now."""
    text = (ROOT / "docs" / "CALIBRATION.md").read_text(encoding="utf-8")
    assert "4 KiB" not in text                                  # (the tensor sampling of model_weights)
    for m in re.finditer(r"first, middle and last", text):     # only as the scheme of older files
        sentence = text[text.rfind(". ", 0, m.start()) + 2: text.find(". ", m.end())]
        assert re.search(r"before 3\.0|older|earlier", sentence), sentence


def test_r1_srv_11__model_weights_tests_do_not_target_the_sampling_path():
    text = (ROOT / "tests" / "test_model_weights.py").read_text(encoding="utf-8")
    assert "tensors_sampled" not in text and "TENSOR_SAMPLE" not in text


def old_sampled_content(md):
    """fitted_on.model_content as basal-calibrate wrote it before full digests: each file whole up to 3 MiB, a larger
    one by its first, middle and last MiB."""
    mib, out = 2**20, {}
    for f in sorted(md.rglob("*")):
        if not f.is_file():
            continue
        size, h = f.stat().st_size, hashlib.sha256()
        with open(f, "rb") as fh:
            if size <= 3 * mib:
                h.update(fh.read())
            else:
                for at in (0, size // 2 - mib // 2, size - mib):
                    fh.seek(at)
                    h.update(fh.read(mib))
        out[f.relative_to(md).as_posix()] = (size, h.hexdigest())
    return server_module.files_digest(out)


def test_r1_srv_11__a_file_of_the_older_digest_scheme_says_refit(tmp_path):
    """A calibration fitted on these very weights with the older sampled digest was dropped as fitted on "other model
    files (weights, tokenizer or configuration)": the message must say the digest scheme changed and to refit."""
    md = tmp_path / "final"
    md.mkdir()
    (md / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (md / "model.safetensors").write_bytes(os.urandom(4 * 2**20 + 123))
    cal = {"thresholds": {"0.05": {"confidence": 0.7}},
           "fitted_on": {"model": str(md), "model_content": old_sampled_content(md),
                         "tool": "basal-calibrate 2.8.1"}}  # (every file basal-calibrate writes names its version)
    why = server_module.calibration_mismatch(cal, str(md), md)
    assert why is not None
    assert re.search(r"refit|re-fit|fit it again", why, re.I), why
    assert re.search(r"digest|scheme|older|earlier", why, re.I), why


# -- SRV-12: concurrent first GET /v1/models calls ---------------------------------------------------------------------
def test_r1_srv_12__concurrent_first_models_calls_hash_each_file_once(tmp_path, monkeypatch):
    """A Hugging Face snapshot (its model_content is not read at start-up): eight concurrent first GET /v1/models
    calls each hashed the whole model in the default executor. The hash is counted per file (a slow hash, cached as
    file_identity caches it), so concurrent misses show."""
    from basal import file_identity
    from tests.test_calibration_mismatch import snapshot
    snap = snapshot(tmp_path / "hub", "Org/m", "1" * 40, {"config.json": b'{"layers": 2}',
                                                          "model.safetensors": b"weights " * 1000})
    monkeypatch.setattr(server_module, "resolve", lambda name, *_, **__: Path(name))
    monkeypatch.setattr(server_module, "EagerBackend", StubBackend)
    srv = Server(parser().parse_args(["--mode", "eager", "--model", str(snap), "--no-calibration"]))
    misses, cache, lock = {}, {}, threading.Lock()

    def slow_digest(path, identity):
        key = (path, identity)
        if key in cache:
            return cache[key]
        with lock:
            misses[os.path.basename(path)] = misses.get(os.path.basename(path), 0) + 1
        time.sleep(0.2)
        cache[key] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return cache[key]
    monkeypatch.setattr(file_identity, "_digest", slow_digest)

    async def go():
        app = http_app(srv, "eager")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            return await asyncio.gather(*(c.get("/v1/models") for _ in range(8)))
    replies = asyncio.run(go())
    assert all(r.status_code == 200 for r in replies)
    digests = {r.json()["models"][0]["model_weights"] for r in replies}
    assert len(digests) == 1 and None not in digests
    assert misses and max(misses.values()) == 1, misses


# -- SRV-13: think mode --------------------------------------------------------------------------------------------
class FakeSidecar:
    """The think server's vLLM stand-in: reasoning fails for the prompts holding `fail`, and counts the reasoning
    calls in flight."""
    max_len = 8192
    lock = None

    def __init__(self, fail=None, pause=0.0):
        self.fail, self.pause, self.now, self.peak = fail, pause, 0, 0

    async def reason(self, ids, n):
        self.now += 1
        self.peak = max(self.peak, self.now)
        try:
            await asyncio.sleep(self.pause)
            if self.fail and self.fail in "".join(map(chr, ids)):
                raise httpx.ConnectError("think server unreachable")
            return "some notes", 3
        finally:
            self.now -= 1

    async def readout(self, ids, codes):  # (a float32 tensor, as vLLM's readout)
        return torch.tensor([0.9] + [0.1 / (len(codes) - 1)] * (len(codes) - 1), dtype=torch.float32)


def think_server(sidecar):
    from basal.think import ThinkServer

    class FakeThink(FakeServer, ThinkServer):
        pass
    srv = FakeThink([0.6, 0.4])
    srv.think, srv.think_cal, srv.think_cal_name, srv.think_tokens, srv.think_log = "auto", {}, "C.think.json", 8, None
    srv.sidecar = sidecar
    return srv


def test_r1_srv_13__one_failed_think_call_keeps_the_answered_request():
    srv = think_server(FakeSidecar(fail="Is it late"))
    body = {"state": "Order 1240 arrived damaged.",
            "questions": {"late": {"type": "choice", "instructions": "Is it late?", "criteria": ["yes", "no"]},
                          "dept": {"type": "choice", "instructions": "Which department?",
                                   "criteria": ["billing", "tech"]}}}
    first = asyncio.run(FakeServer([0.6, 0.4])._run(body))["answers"]   # readout 1 (no think)
    out = asyncio.run(srv._run(body))                       # (raised: HTTP 500 for an answered request)
    late, dept = out["answers"]["late"], out["answers"]["dept"]
    assert late["probabilities"] == first["late"]["probabilities"]  # readout 1 kept
    assert "tokens" not in late.get("think", {}) and late["meta"]["think"]["used"] is False
    assert dept["think"]["tokens"] == 3 and dept["meta"]["think"]["used"] is True


def test_r1_srv_13__think_fan_out_is_bounded():
    n = 300
    car = FakeSidecar(pause=0.01)
    srv = think_server(car)
    qs = {f"q{i}": {"type": "choice", "instructions": f"Question {i}?", "criteria": ["a", "b"]} for i in range(n)}
    out = asyncio.run(srv._run({"state": "s", "questions": qs}))
    assert out["usage"]["think_questions"] == n
    assert car.peak < n, car.peak


# -- SRV-14: server minors -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("crit", [[1, "1"], ["a", "a", "b"], [True, 1, "x"]], ids=["1-and-'1'", "a-a-b", "true-1-x"])
def test_r1_srv_14__criteria_duplicates(crit):
    """criteria [1, "1"] gave two options whose answer keys were the same JSON key; duplicates and a bool equal to 1
    collapsed silently. Either refused, or every listed option is its own key in the answer."""
    r = post(app_client((0.4, 0.3, 0.3)), "/v1/systemone", one({"type": "choice", "instructions": "Which?",
                                                                "criteria": crit}))
    assert r.status_code == 422 or len(r.json()["answers"]["q"]["probabilities"]) == len(crit), r.text


def test_r1_srv_14__criteria_score_string_is_not_one_level_per_character():
    r = post(app_client((0.4, 0.3, 0.3)), "/v1/systemone", one({"type": "score", "instructions": "How bad?",
                                                                "criteria": "low"}))
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("max_error", ["nan", 5, True, -0.1], ids=["nan", "5", "true", "negative"])
def test_r1_srv_14__act_max_error_range(max_error):
    q = {"type": "act", "instructions": "What?", "criteria": {"a": "A", "b": "B"},
         "costs": {"wrong": 1, "defer": 0.2}, "max_error": max_error}
    r = post(app_client(), "/v1/systemone", one(q))
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", json.dumps({"orders": "abc"})],
                         ids=["invalid-json", "a-list", "orders-text"])
def test_r1_srv_14__malformed_calibration_is_refused_without_a_traceback(tmp_path, stub_engine, content):
    with pytest.raises(SystemExit):
        serve("--calibration", str(write_cal(tmp_path, content)))


@pytest.mark.parametrize("argv", [["--wait-ms", "inf"], ["--wait-ms", "nan"], ["--wait-ms", "-1"],
                                  ["--batch-window-ms", "nan"], ["--batch-window-ms", "-5"],
                                  ["--long-slice-ms", "inf"], ["--long-share", "nan"], ["--long-tokens", "-5"]],
                         ids=lambda a: "".join(a))
def test_r1_srv_14__numeric_flags_refuse_nan_inf_and_negatives(argv):
    with pytest.raises(SystemExit):
        parser().parse_args(argv)
    a = parser().parse_args(["--wait-ms", "0", "--batch-window-ms", "0", "--long-share", "0"])  # (documented zeros)
    assert (a.wait_ms, a.batch_window_ms, a.long_share) == (0, 0, 0)


def test_r1_srv_14__an_error_before_the_engine_call_fails_the_request(stub_engine, monkeypatch):
    """forward() ran self.started(batch) before its try: an exception there left the request's future unresolved and
    the client waiting forever (a fire-and-forget task)."""
    srv = serve()

    def broken(entries):
        raise RuntimeError("bookkeeping failed")
    monkeypatch.setattr(srv, "started", broken)
    try:
        ask(srv, {"state": "x", "questions": {"q": NOUL}}, timeout=5)
    except asyncio.TimeoutError:
        pytest.fail("the request never got an answer or an error")
    except RuntimeError:
        pass


def test_r1_srv_14__500_bodies_carry_no_raw_exception_text():
    class Broken(AppServer):
        async def serve(self, body):
            raise RuntimeError("cannot read /home/alice/models/secret-run/model.safetensors: CUDA driver error 700")
    r = post(app_client(srv=Broken([0.5, 0.5])), "/v1/systemone", one(NOUL))
    assert r.status_code == 500
    assert "/home/alice" not in r.text and "CUDA driver error" not in r.text


def test_r1_srv_14__failed_requests_do_not_print_a_line_each(capsys):
    client = app_client()
    capsys.readouterr()
    n = 200
    for _ in range(n):
        assert post(client, "/v1/systemone", {"state": "s", "questions": {"q": {"type": "banana"}}}).status_code == 422
    lines = [x for x in capsys.readouterr().err.splitlines() if "request failed" in x]
    assert len(lines) < n


def test_r1_srv_14__calibration_warning_names_no_local_paths(tmp_path, stub_engine):
    cal = {"thresholds": {"0.05": {"confidence": 0.7}}, "fitted_on": {"model": "/home/alice/private/run1/final"}}
    srv = serve("--calibration", str(write_cal(tmp_path, cal)), model=stub_engine)  # (a local folder)
    entry = TestClient(http_app(srv, "eager")).get("/v1/models").json()["models"][0]
    warning = entry.get("calibration_warning") or ""
    assert warning  # (a file of another model is reported)
    assert "/home/alice" not in warning and str(tmp_path) not in warning, warning


def free_port(family=socket.AF_INET, host="127.0.0.1"):
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def test_r1_srv_14__starting_leaves_the_stdlib_server_class_alone(monkeypatch):
    from http.server import ThreadingHTTPServer
    if "allow_reuse_address" in vars(ThreadingHTTPServer):  # (set by an earlier start in this process)
        monkeypatch.delattr(ThreadingHTTPServer, "allow_reuse_address")
    before = dict(vars(ThreadingHTTPServer))
    st = server_module.Starting("127.0.0.1", free_port())
    try:
        assert st.httpd is not None
    finally:
        st.stop()
    assert dict(vars(ThreadingHTTPServer)) == before


def test_r1_srv_14__starting_answers_503_on_an_ipv6_host():
    try:
        port = free_port(socket.AF_INET6, "::1")
    except OSError:
        pytest.skip("no IPv6 loopback here")
    st = server_module.Starting("::1", port)
    try:
        assert st.httpd is not None
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://[::1]:{port}/health", timeout=5)
        assert e.value.code == 503
    finally:
        st.stop()


# -- SRV-15: decisions null description, selfcheck null probability, feedback line without request_id ---------------
def test_r1_srv_15__decisions_accepts_a_null_description():
    body = {"input": "Order 1240 arrived damaged.", "questions": [
        {"name": "dept", "type": "choice", "instructions": "Which department?",
         "choices": [{"value": "billing", "description": None}, {"value": "tech", "description": "Technical"}]},
        {"name": "sev", "type": "score", "instructions": "How bad?",
         "levels": [{"label": "low", "description": None}, {"label": "high"}]}]}
    r = post(app_client(), "/v1/decisions", body)
    assert r.status_code == 200, r.text


def test_r1_srv_15__selfcheck_compares_a_null_probability_as_a_disagreement():
    from basal.selfcheck import compare
    top, near, dmax, _, n = compare({"a": 0.7, "b": 0.3}, {"a": None, "b": 0.3})
    assert (top, near, n) == (False, False, 2) and dmax == 1.0


def test_r1_srv_15__feedback_line_without_request_id(tmp_path, capsys):
    from basal import feedback as F
    serving = {"model": "m", "revision": "r1", "mode": "eager"}
    rec = {"ts": 1.0, "model": "m", "request_sha256": "a", "answers": {}, "id": "t-1", "serving": serving,
           "review_sample": {"p": 0.5, "in": True},
           "request": {"id": "t-1", "state": "s", "questions": {"late": {"type": "noul", "instructions": "Late?"}}}}
    log, labels, out = tmp_path / "log.jsonl", tmp_path / "labels.jsonl", tmp_path / "out.jsonl"
    log.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    labels.write_text(json.dumps({"id": "t-1", "gold": {"late": "yes"}}) + "\n", encoding="utf-8")
    try:
        rc = F.main([str(log), str(labels), "-o", str(out)])
    except SystemExit as e:  # refused with a message is fine; a KeyError traceback is not
        assert e.code not in (None, 0) and isinstance(e.code, (str, int))
        return
    assert rc == 0 and [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["t-1"]


# -- SRV-16: the engine's release date ---------------------------------------------------------------------------------
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}


# The day is filled in the release commit (the release process): while the top section still says [[DAY]] this is an
# expected failure; once the day is filled, it runs as a plain test, so the release commit does not trip on it.
@pytest.mark.xfail("[[DAY]]" in (ROOT / "docs" / "WHATS_NEW.md").read_text(encoding="utf-8").split("\n# ", 1)[0],
                   strict=True, reason="SRV-16: the release day is filled on launch day: the top section of WHATS_NEW "
                                       "still says [[DAY]] and RELEASE_DATE is 2026-12-03")
def test_r1_srv_16__release_date_is_the_date_of_the_top_whats_new_section():
    """GET /v1/models reports RELEASE_DATE: it must be the release day the top section of docs/WHATS_NEW.md gives (an
    unfilled [[DAY]] gives none, so a stale RELEASE_DATE cannot pass)."""
    text = (ROOT / "docs" / "WHATS_NEW.md").read_text(encoding="utf-8")
    m = re.search(r"Released\s+(\S+)\s+(\w+)\s+(\d{4})", text)
    assert m, "no release line in docs/WHATS_NEW.md"
    day, month, year = m.groups()
    assert day.isdigit(), f"the top section's release day is {day!r}"
    assert server_module.RELEASE_DATE == f"{year}-{MONTHS[month]:02d}-{int(day):02d}"


RELEASE_TEXT = ["README.md", "docs/WHATS_NEW.md", "docs/RELEASE_NOTES_3_0_5.md", "basal/__init__.py", "basal/server.py"]


def unfilled(text):
    """The text as it is before launch day: this version's release day (the first "Released <day> <Month> <year>",
    or README's "<version> on <day> ...") reset to [[DAY]], so the check is exercised the same way before and after
    the release commit fills the day."""
    v = re.escape(basal.__version__)
    return re.sub(rf"(\bReleased |\b{v} on )\d{{1,2}}( [A-Z][a-z]+ \d{{4}})", r"\1[[DAY]]\2", text, count=1)


def release_check(tmp_path, day):
    """The release workflow's check of the release text, run on a copy of this tree's release text with the release
    day as [[DAY]] filled in as `day` (None: left as [[DAY]]) -> (exit code, output)."""
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    scripts = re.findall(r"python (scripts/[\w-]*release[\w-]*\.py)", workflow)
    assert scripts, "the release workflow runs no check of the release text"
    root = tmp_path / f"tree-{day}"
    for rel in RELEASE_TEXT:
        if (ROOT / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            text = unfilled((ROOT / rel).read_text(encoding="utf-8"))
            (root / rel).write_text(text if day is None else text.replace("[[DAY]]", str(day)), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / scripts[0]), str(root)], capture_output=True, text=True,
                       cwd=root, timeout=60)
    return r.returncode, r.stdout + r.stderr


def test_r1_srv_16__the_release_workflow_refuses_an_unfilled_or_stale_date(tmp_path):
    """Nothing filled or checked the date: the release workflow must refuse the tree with [[DAY]], refuse a filled
    date that RELEASE_DATE does not match, and accept the tree once both say the same day."""
    code, out = release_check(tmp_path, None)
    assert code != 0 and "[[" in out, out
    day = int(server_module.RELEASE_DATE.rsplit("-", 1)[1])
    code, out = release_check(tmp_path, 9 if day != 9 else 10)
    assert code != 0 and "RELEASE_DATE" in out, out
    code, out = release_check(tmp_path, day)
    assert code == 0, out
