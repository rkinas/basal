"""Acceptance tests (third review, L-05 and L-06): offline CLI and SDK polish (count flags checked before a model
downloads, basal-loadtest --determinism on a failing server, the agent adapters with a preset, the TypeScript client
with a JSON state) and CI / scripts (the release image job's permissions, the interpolation analysis with no common
items, the triage example's input reading and empty input)."""
import argparse
import asyncio
import importlib.util
import json
import re
import shutil
import subprocess
import warnings
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- L-05.1: count flags checked before the model downloads ----------------------------------------------------------
class _Download(Exception):
    """The weights of the model started to download."""


def no_download(monkeypatch, tmp_path):
    """resolve() answers a metadata request with an empty local folder and stops at a weights download."""
    def resolve(name, revision=None, metadata_only=False):
        if metadata_only:
            return tmp_path
        raise _Download(name)
    for mod in ("basal.engine", "basal.identity", "basal.ordercheck", "basal.finetune"):
        monkeypatch.setattr(f"{mod}.resolve", resolve, raising=False)


def _main(prog):
    import importlib
    return importlib.import_module(f"basal.{prog}").main


CASES = [
    ("agree", ["--model", "org/m", "--backends", "eager"], "--n-single", "-1"),
    ("agree", ["--model", "org/m", "--backends", "eager"], "--n-multi", "-1"),
    ("agree", ["--model", "org/m", "--backends", "eager"], "--n-long", "-1"),
    ("identity", ["--model", "org/m"], "--n-single", "-1"),
    ("identity", ["--model", "org/m"], "--n-multi", "-1"),
    ("identity", ["--model", "org/m"], "--n-long", "-1"),
    ("finetune", ["LABELLED", "--model", "org/m", "--out", "OUT"], "--batch", "0"),
    ("finetune", ["LABELLED", "--model", "org/m", "--out", "OUT"], "--rank", "0"),
    ("finetune", ["LABELLED", "--model", "org/m", "--out", "OUT"], "--max-len", "0"),
    ("ordercheck", ["--model", "org/m", "--mode", "eager"], "--n", "0"),
    ("ordercheck", ["--model", "org/m", "--mode", "eager"], "--lat-n", "-1"),
]


@pytest.mark.parametrize("prog, argv, flag, value", CASES)
def test_sf_l_05_1__count_flags_below_one_are_refused_before_the_model_downloads(monkeypatch, tmp_path, capsys, prog,
                                                                                  argv, flag, value):
    """basal-agree, the identity gate, basal-finetune and the order check took 0 or negative counts and only failed
    after downloading the model (or ran on nothing): the flag must be refused, by name, before the weights download."""
    no_download(monkeypatch, tmp_path / "meta")
    (tmp_path / "meta").mkdir()
    (tmp_path / "labelled.jsonl").write_text("", encoding="utf-8")
    argv = [str(tmp_path / "labelled.jsonl") if x == "LABELLED" else str(tmp_path / "out") if x == "OUT" else x
            for x in argv]
    try:
        with pytest.raises(SystemExit) as e:
            _main(prog)(argv + [flag, value])
    except _Download:
        pytest.fail(f"basal {prog} {flag} {value}: the model download started before the flag was checked")
    assert flag in f"{e.value.code} {capsys.readouterr().err}"


# -- L-05.2: basal-loadtest --determinism on a server that fails ---------------------------------------------------
def _determinism(monkeypatch, tmp_path, handler):
    from basal import loadtest
    real = httpx.AsyncClient
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    bodies = [{"state": s, "questions": {}} for s in ("a", "b", "c", "d")]
    a = argparse.Namespace(determinism=2, url="http://test/v1/systemone", concurrency=2, out=str(tmp_path / "d.json"))
    try:
        asyncio.run(loadtest.determinism(a, bodies))
    except SystemExit as e:
        assert str(e.code).strip(), "a SystemExit without a message"
    except httpx.HTTPError as e:
        pytest.fail(f"--determinism ended with a raw {type(e).__name__}: {e}")


def _ok(p=0.6):
    return httpx.Response(200, json={"answers": {"q": {"probabilities": {"x": p, "y": 1 - p}}}})


def test_sf_l_05_2__a_server_error_in_the_probe_is_not_a_raw_http_error(monkeypatch, tmp_path):
    """--determinism: a probe request answered HTTP 500 raised httpx.HTTPStatusError out of determinism(); the run must
    end with a message (or count it), not a traceback."""
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(500, json={"error": "INTERNAL_ERROR"}) if calls["n"] == 2 else _ok()
    _determinism(monkeypatch, tmp_path, handler)


def test_sf_l_05_2__a_connection_error_under_load_is_not_a_raw_http_error(monkeypatch, tmp_path):
    """--determinism: a request of the load pass that loses its connection raised httpx.ConnectError out of
    determinism(); the run must end with a message (or count it as a load error), not a traceback."""
    def handler(request):
        if json.loads(request.content)["state"] == "d":  # (a mixed-in request of the load pass)
            raise httpx.ConnectError("connection reset by the server")
        return _ok()
    _determinism(monkeypatch, tmp_path, handler)


# -- L-05.3: the agent adapters with a preset ------------------------------------------------------------------------
def test_sf_l_05_3__a_preset_tool_ignores_questions_text_that_is_not_json():
    """A tool made with a preset takes the state only; an agent that still passes questions as text that is not JSON
    got a JSONDecodeError, because json.loads ran before the preset was checked."""
    from basal_sdk.adapters import decide_fn

    class Client:
        def preset(self, state, name, lang=None):
            return {"preset": name, "state": state}

        def decide(self, state, questions):
            raise AssertionError("a preset tool must ask the preset")
    fn = decide_fn(preset="triage", client=Client())
    assert fn("Nie działa logowanie", "{not json, just the agent's words") == {"preset": "triage",
                                                                               "state": "Nie działa logowanie"}


# -- L-05.4: the TypeScript client with a JSON state -----------------------------------------------------------------
TS_SCRIPT = r"""
import { Basal, langOf } from "./client.ts";
const sent = [];
const fakeFetch = async (url, init) => {
  const body = JSON.parse(init.body);
  sent.push(body);
  const answers = {};
  for (const [k, q] of Object.entries(body.questions)) {
    const keys = Array.isArray(q.criteria) ? q.criteria.map((_, i) => String(i)) : Object.keys(q.criteria ?? {});
    if (q.type === "noul") answers[k] = { type: "noul", noul: 0.1, probabilities: { true: 0.1, false: 0.9 }, confidence: 0.9 };
    else if (q.type === "score") answers[k] = { type: "score", score: 0, confidence: 1, legend: { "0": "low" },
      probabilities: Object.fromEntries(keys.map((x, i) => [x, i === 0 ? 1 : 0])) };
    else answers[k] = { type: "choice", choice: keys[0], confidence: 1,
      probabilities: Object.fromEntries(keys.map((x, i) => [x, i === 0 ? 1 : 0])) };
  }
  return new Response(JSON.stringify({ answers, usage: {} }), { status: 200, headers: { "content-type": "application/json" } });
};
const state = { zgloszenie: "Nie działa logowanie do konta, proszę o pomoc", klient: 7 };
const out = {};
try { out.langOf = langOf(state); } catch (e) { out.langOf = "ERR " + e.message; }
const b = new Basal({ url: "http://basal.test", fetch: fakeFetch });
for (const [name, call] of [["preset", () => b.preset(state, "triage")], ["guard", () => b.guard(state)],
                            ["route", () => b.route(state)]]) {
  try { await call(); const s = sent[sent.length - 1]; out[name] = { lang: s.lang, state: s.state }; }
  catch (e) { out[name] = "ERR " + e.message; }
}
console.log(JSON.stringify(out));
"""


def _ts_sources(dst):
    """The TypeScript client's sources as Node runs them without a build: imports of ./x.js read ./x.ts, and parameter
    properties (which Node's type stripping does not take) become plain parameters assigned in the constructor."""
    for p in (ROOT / "clients" / "typescript" / "src").glob("*.ts"):
        s = re.sub(r'(from\s+"\./[\w.-]+)\.js"', r'\1.ts"', p.read_text(encoding="utf-8"))

        def fix(m):
            params = m.group(1)
            names = re.findall(r"\b(?:public|private|protected|readonly)\s+(?:readonly\s+)?(\w+)\s*[:?]", params)
            if not names:
                return m.group(0)
            params = re.sub(r"\b(?:public|private|protected|readonly)\s+(?:readonly\s+)?(?=\w+\s*[:?])", "", params)
            return "constructor(" + params + ") {" + "".join(f" this.{n} = {n};" for n in names)
        (dst / p.name).write_text(re.sub(r"constructor\(([^)]*)\)\s*\{", fix, s), encoding="utf-8")


def _node_strips_types():
    node = shutil.which("node")
    if not node:
        return None
    r = subprocess.run([node, "-e", "process.exit(process.features.typescript ? 0 : 1)"], capture_output=True)
    return node if r.returncode == 0 else None


@pytest.mark.skipif(_node_strips_types() is None, reason="needs Node with TypeScript type stripping (>= 22.18)")
def test_sf_l_05_4__the_typescript_client_takes_a_json_state_in_preset_guard_and_route(tmp_path):
    """langOf, preset, guard and route read state as a string: a JSON state (an object, as decide() takes) crashed with
    "text.matchAll is not a function". It must be read as JSON text, as basal_sdk's lang_of reads it (here Polish)."""
    _ts_sources(tmp_path)
    (tmp_path / "run.mjs").write_text(TS_SCRIPT, encoding="utf-8")
    r = subprocess.run([_node_strips_types(), "--no-warnings", "run.mjs"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-1500:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    state = {"zgloszenie": "Nie działa logowanie do konta, proszę o pomoc", "klient": 7}
    assert out["langOf"] == "pl", out
    for name in ("preset", "guard", "route"):
        assert isinstance(out[name], dict), f"{name}: {out[name]}"
        assert out[name] == {"lang": "pl", "state": state}, f"{name}: {out[name]}"


# -- L-06.1: the release workflow's image job ------------------------------------------------------------------------
UPLOAD = re.compile(r"needs\.check\.outputs\.upload\s*==\s*'true'")


def test_sf_l_06_1__only_an_upload_run_holds_packages_write():
    """release.yml's `image` job holds packages: write on every run, dry runs included, though it pushes only when
    upload is true: the build must run without it, and a job with packages: write must run only on an upload."""
    import yaml
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))["jobs"]
    for name, job in jobs.items():
        if (job.get("permissions") or {}).get("packages") == "write":
            assert UPLOAD.search(str(job.get("if", ""))), f"job {name!r} has packages: write on dry runs too"
    builds = [n for n, j in jobs.items()
              if any("build-release-image.sh" in str(s.get("run", "")) for s in j.get("steps") or [])]
    assert builds, "no job builds the image"
    assert any((jobs[n].get("permissions") or {}).get("packages") != "write" and not UPLOAD.search(str(jobs[n].get("if", "")))
               for n in builds), "a dry run no longer builds and checks the image"


# -- L-06.2: tools/interpolation/analyze.py with no common items -----------------------------------------------------
def _rows(path, group, line):
    head = {"basal_calibrate_rows": 1, "fmt": 1, "kind": "eager", "model": "m"}
    row = {"line": line, "req": 0, "name": "q", "prim": "choice", "gold": 0, "keys": ["x", "y"], "group": group,
           "p": [0.8, 0.2]}
    path.write_text(json.dumps(head) + "\n" + json.dumps(row) + "\n", encoding="utf-8")


def test_sf_l_06_2__candidates_with_no_common_items_give_no_nan(tmp_path, capsys):
    """Two candidates whose rows share no panel item: the paired bootstrap ran on an empty list (mean of an empty
    slice), printing NaN deltas; it must be guarded (a dash or a clear message, no NaN, no RuntimeWarning)."""
    an = load("tools/interpolation/analyze.py", "acc_interpolation_analyze")
    panel = tmp_path / "panel.jsonl"
    panel.write_text(json.dumps({"id": "a", "family": "f"}) + "\n" + json.dumps({"id": "b", "family": "f"}) + "\n",
                     encoding="utf-8")
    _rows(tmp_path / "a.jsonl", "a", 1)
    _rows(tmp_path / "b.jsonl", "b", 2)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        try:
            an.main([f"A={tmp_path / 'a.jsonl'}", f"B={tmp_path / 'b.jsonl'}", "--panel", str(panel), "--reps", "20"])
        except SystemExit as e:
            assert str(e.code).strip()
            return
    out = capsys.readouterr().out
    runtime = [str(w.message) for w in got if issubclass(w.category, RuntimeWarning)]
    assert not runtime, runtime
    assert "nan" not in out.lower(), out


# -- L-06.3: examples/triage/run.py ----------------------------------------------------------------------------------
GOLD = {"category": "account", "urgency": 1, "needs_human": "no"}


def test_sf_l_06_3__a_ticket_with_a_line_separator_in_its_text_is_read(tmp_path):
    """A ticket whose state holds U+2028 (raw in a JSON string, as json.dumps(ensure_ascii=False) writes it) was split
    by str.splitlines into two broken JSON lines; the input must be split on newlines only."""
    run = load("examples/triage/run.py", "acc_triage_run")
    src = tmp_path / "tickets.jsonl"
    src.write_text(json.dumps({"id": "t1", "state": "Pierwsza linia nie działa logowanie", "gold": GOLD},
                              ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "labelled.jsonl"
    run.main(["--input", str(src), "--calibration-input", str(out)])
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").split("\n") if x.strip()]
    assert len(lines) == 1 and lines[0]["state"] == "Pierwsza linia nie działa logowanie"


def test_sf_l_06_3__an_empty_ticket_file_is_not_an_index_error(tmp_path):
    """No tickets in --input: report() read rows[0] and crashed with IndexError; an empty run must end cleanly."""
    run = load("examples/triage/run.py", "acc_triage_run_empty")
    src = tmp_path / "tickets.jsonl"
    src.write_text("", encoding="utf-8")
    try:
        run.main(["--input", str(src), "--url", "http://127.0.0.1:9"])
    except SystemExit as e:
        assert e.code in (0, None) or str(e.code).strip()
