"""Acceptance tests for the clients, packaging, docs and CI findings of the pre-release review (round-1 list, CL-01 to
CL-08), written from the reviewers' descriptions: each test states the reviewer's scenario and fails while it holds.

- The Python client (basal_sdk) is driven through its public classes over an httpx MockTransport.
- The TypeScript client is run from its source (clients/typescript/src) by Node's built-in type stripping, with a fake
  fetch that records each request; a resolve hook maps the source's "./x.js" imports to "./x.ts", and a load hook
  turns constructor parameter properties (which type stripping does not take) into assignments.
- Docs, manifests and workflows are read as files; the SDK wheel is built offline with the environment's setuptools
  and the npm package is listed with `npm pack --dry-run`.
- The release-date check (CL-01) runs the Python and pytest commands of the jobs the release's uploads wait for, on a
  copy of the tree, as a tag push would."""
import asyncio
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the two pyproject checks below need 3.11's tomllib
    tomllib = None
from pathlib import Path

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
TS = ROOT / "clients" / "typescript"
PY_SDK = ROOT / "clients" / "python"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def version():
    return re.search(r'^__version__ = "([^"]+)"', read("basal/__init__.py"), re.M).group(1)


def workflow(name):
    return yaml.safe_load(read(f".github/workflows/{name}"))


def needs(spec):
    n = spec.get("needs", [])
    return [n] if isinstance(n, str) else list(n)


def closure(jobs, start):
    """The job and every job it waits for (needs), transitively."""
    seen, todo = set(), [start]
    while todo:
        j = todo.pop()
        if j in seen or j not in jobs:
            continue
        seen.add(j)
        todo += needs(jobs[j])
    return seen


def publishing_jobs(jobs):
    """The release's upload jobs: PyPI, npm and the image push."""
    out = []
    for name, spec in jobs.items():
        steps = spec.get("steps", []) or []
        text = " ".join(str(s.get("uses", "")) + " " + str(s.get("run", "")) for s in steps)
        if "gh-action-pypi-publish" in text or "npm publish" in text or "docker push" in text:
            out.append(name)
    return out


# ------------------------------------------------------------------------------------------------------------------
# CL-01: the [[DAY]] placeholder and RELEASE_DATE (filled on launch day; a release-time check must refuse a release
# that still has it, and tie RELEASE_DATE to the notes)

DOCS_WITH_DATE = ("README.md", "docs/WHATS_NEW.md")
MONTHS = ("January February March April May June July August September October November December").split()


def release_date(root):
    for p in sorted((root / "basal").glob("*.py")):
        m = re.search(r'^RELEASE_DATE\s*=\s*"(\d{4})-(\d{2})-(\d{2})"', p.read_text(encoding="utf-8"), re.M)
        if m:
            return tuple(int(x) for x in m.groups())
    raise AssertionError("RELEASE_DATE not found under basal/")


def copy_tree(dst):
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.split(b"\0")
    for f in files:
        if not f:
            continue
        src = ROOT / f.decode()
        if src.is_file():
            (dst / f.decode()).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / f.decode())
    return dst


def set_release_day(root, day):
    """The 3.0.x release-date phrases of README, WHATS_NEW and the release notes, set to `day` (None: "[[DAY]]")."""
    v = version()
    notes = f"docs/RELEASE_NOTES_{v.replace('.', '_')}.md"
    pats = {"README.md": rf"({re.escape(v)} on )(\[\[DAY\]\]|\d{{1,2}})( [A-Z][a-z]+ \d{{4}})",
            "docs/WHATS_NEW.md": r"(Released )(\[\[DAY\]\]|\d{1,2})( [A-Z][a-z]+ \d{4})",
            notes: r"(Released )(\[\[DAY\]\]|\d{1,2})( [A-Z][a-z]+ \d{4})"}
    for rel, pat in pats.items():
        p = root / rel
        text = p.read_text(encoding="utf-8")
        new, n = re.subn(pat, lambda m: m.group(1) + ("[[DAY]]" if day is None else str(day)) + m.group(3), text, count=1)
        assert n == 1, f"{rel}: no release-date phrase for {v}"
        p.write_text(new, encoding="utf-8")


def gate_commands(root):
    """(command line, step env) of every python / pytest command in the jobs the release's uploads wait for, except
    those that read the built artifacts (dist/)."""
    jobs = yaml.safe_load((root / ".github/workflows/release.yml").read_text(encoding="utf-8"))["jobs"]
    gate = set()
    for j in publishing_jobs(jobs):
        gate |= closure(jobs, j)
    out = []
    for name in jobs:
        if name not in gate:
            continue
        for step in jobs[name].get("steps", []) or []:
            script = step.get("run")
            if not script:
                continue
            env = {**(jobs[name].get("env") or {}), **(step.get("env") or {})}
            for line in script.replace("\\\n", " ").splitlines():
                try:
                    words = shlex.split(line, comments=True)
                except ValueError:
                    continue
                if words[:2] == ["uv", "run"]:
                    words = words[2:]
                    while words and words[0].startswith("-"):
                        words = words[1:]
                if words and words[0] in ("python", "python3", "pytest") and not any("dist/" in w for w in words):
                    if "pytest" in words:
                        words = narrowed(words, root)
                        if not words:
                            continue
                        out.append((shlex.join(words), env))
                    else:
                        out.append((line.strip(), env))
    return out


def named_tests(args, root):
    """The arguments of a pytest command that name tests (files, node ids, folders), not flag values."""
    return [a for a in args if a.endswith(".py") or "::" in a or (root / a).exists()]


def whole_suite(args, root):
    paths = named_tests(args, root)
    return not paths or any(a.rstrip("/") in ("tests", ".") for a in paths)


def narrowed(words, root):
    """A pytest run of the whole suite narrowed to the test files that read the release date or its placeholder (the
    suite itself is CL-07's: run here it takes minutes, and runs this file again); a run of named files as it is."""
    i = words.index("pytest")
    flags, args, skip = [], [], False
    for w in words[i + 1:]:
        if skip:
            skip = False
        elif w in ("-n", "--numprocesses", "--dist", "--maxprocesses"):
            skip = True
        elif re.match(r"-n\d|--(numprocesses|dist|maxprocesses)=", w):
            pass
        else:
            (flags if w.startswith("-") else args).append(w)
    if not whole_suite(args, root):
        return words
    files = sorted(str(f.relative_to(root)) for f in (root / "tests").rglob("test_*.py")
                   if "acceptance" not in f.parts and re.search(r"\[\[DAY|RELEASE_DATE", f.read_text(encoding="utf-8")))
    return words[:i + 1] + flags + files if files else []


def expr(text, v):
    def one(m):
        e = m.group(1)
        return f"v{v}" if "ref_name" in e else v if "version" in e else ""
    return re.sub(r"\$\{\{\s*(.*?)\s*\}\}", one, str(text))


def run_gate(root, tmp):
    """Runs the release gate's commands in `root` as a tag push of this version would: -> [(line, rc, output)]."""
    v = version()
    shims = tmp / "shims"
    shims.mkdir(exist_ok=True)
    py = sys.executable
    for name, body in (("python", f'exec "{py}" "$@"'), ("python3", f'exec "{py}" "$@"'),
                       ("pytest", f'exec "{py}" -m pytest -p no:cacheprovider "$@"'),
                       ("uv", 'if [ "$1" = run ]; then shift; while [ "${1#-}" != "$1" ]; do shift; done; exec "$@"; fi; exit 0')):
        (shims / name).write_text(f"#!/bin/sh\n{body}\n")
        (shims / name).chmod(0o755)
    out = []
    for line, env in gate_commands(root):
        e = {**os.environ, **{k: expr(x, v) for k, x in env.items()},
             "PATH": f"{shims}{os.pathsep}{os.environ.get('PATH', '')}",
             "PYTHONPATH": os.pathsep.join([str(root), str(root / "clients" / "python")]),
             "GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": f"v{v}", "GITHUB_REF": f"refs/tags/v{v}",
             "GITHUB_EVENT_NAME": "push", "GITHUB_WORKSPACE": str(root), "GITHUB_OUTPUT": str(tmp / "out.txt"),
             "VERSION": v}
        r = subprocess.run(["bash", "-c", expr(line, v)], cwd=root, env=e, capture_output=True, text=True, timeout=300)
        out.append((line, r.returncode, r.stdout[-3000:] + r.stderr[-3000:]))
    return out


@pytest.fixture(scope="module")
def release_gate(tmp_path_factory):
    """The release gate's results on three copies of the tree: the 3.0.x date left as [[DAY]], filled with a day
    other than RELEASE_DATE's, and filled with RELEASE_DATE's day."""
    if not gate_commands(ROOT):
        pytest.fail("the release workflow's upload jobs wait for no python or pytest command")
    _, _, day = release_date(ROOT)
    results = {}
    for name, fill in (("placeholder", None), ("other_day", 9 if day != 9 else 10), ("release_day", day)):
        tmp = tmp_path_factory.mktemp(f"release_{name}")
        root = copy_tree(tmp / "tree")
        set_release_day(root, fill)
        results[name] = run_gate(root, tmp)
    return results


def _refused(results):
    return [(line, out) for line, rc, out in results if rc != 0]


def test_r1_cl_01__release_gate_refuses_a_tree_that_still_says_day_placeholder(release_gate):
    """The reviewers' scenario: tagging the release with "[[DAY]] December 2026" in README (the PyPI long description),
    WHATS_NEW and the release notes publishes the placeholder; a release-time check must refuse it."""
    refused = _refused(release_gate["placeholder"])
    assert refused, ("the release gate passes a tree whose README / WHATS_NEW / release notes still say [[DAY]]:\n"
                     + "\n".join(line for line, _, _ in release_gate["placeholder"]))
    assert not _refused(release_gate["release_day"]), (
        "the release gate also refuses the tree with the date filled in (so it does not tell [[DAY]] apart):\n"
        + "\n".join(f"{line}\n{out}" for line, out in _refused(release_gate["release_day"])))


def test_r1_cl_01__release_gate_ties_release_date_to_the_notes(release_gate):
    """RELEASE_DATE (GET /v1/models' release_date) must agree with the date the release notes give: a tree whose notes
    name another day than RELEASE_DATE is refused, the same tree with RELEASE_DATE's day passes."""
    assert _refused(release_gate["other_day"]), "the release gate passes notes dated another day than RELEASE_DATE"
    assert not _refused(release_gate["release_day"]), "\n".join(
        f"{line}\n{out}" for line, out in _refused(release_gate["release_day"]))


# ------------------------------------------------------------------------------------------------------------------
# The TypeScript client, run from its source

HOOK = r"""
import { registerHooks } from "node:module";
const PARAM = /\b(?:public|private|protected|readonly)\s+(?:readonly\s+)?(\w+)(\??\s*:)/g;
function props(src) {
  return src.replace(/constructor\s*\(([^)]*)\)\s*\{/g, (all, params) => {
    const names = [];
    const cleaned = params.replace(PARAM, (_, name, colon) => { names.push(name); return name + colon; });
    if (!names.length) return all;
    return `constructor(${cleaned}) {` + names.map((n) => ` this.${n} = ${n};`).join("");
  });
}
registerHooks({
  resolve(spec, ctx, next) {
    try { return next(spec, ctx); } catch (e) {
      if (/^\.\.?\//.test(spec) && spec.endsWith(".js")) return next(spec.slice(0, -3) + ".ts", ctx);
      throw e;
    }
  },
  load(url, ctx, next) {
    const r = next(url, ctx);
    return url.endsWith(".ts") ? { ...r, source: props(String(r.source)) } : r;
  },
});
"""

RUNNER = r"""
import { pathToFileURL } from "node:url";
const [src, scenario] = process.argv.slice(2);
const m = await import(pathToFileURL(src + "/index.ts").href);
const calls = [];
let reply = (body) => Response.json({ answers: Object.fromEntries(Object.keys(body?.questions ?? {}).map((k) => [k, null])) });
const fetch = async (url, init = {}) => {
  const headers = {};
  new Headers(init.headers).forEach((v, k) => { headers[k] = v; });
  let body = null;
  if (typeof init.body === "string") body = JSON.parse(init.body);
  else if (init.body instanceof FormData) body = JSON.parse(await init.body.get("request").text());
  calls.push({ url: String(url), method: init.method, headers, body, multipart: init.body instanceof FormData });
  return reply(body);
};
const q = { q: { type: "noul", instructions: "Is it urgent?" } };
const out = {};
async function caught(f) {
  try { out.value = await f(); out.threw = false; }
  catch (e) { out.threw = true; out.name = e?.name; out.kind = e?.kind; out.status = e?.status; out.code = e?.code ?? null;
              out.isBasalError = e instanceof m.BasalError; out.message = String(e?.message ?? e); }
}
const PL = "nie dziala logowanie, prosze o pomoc";
switch (scenario) {
  case "headers": {
    const b = new m.Basal({ url: "http://basal.test", apiKey: "k1", fetch,
      headers: { Authorization: "Bearer other", "Content-Type": "application/json", "X-Trace": "t" } });
    await b.decide("state", q);
    await b.decide("state", q, { files: [new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], { type: "image/png" })] });
    break;
  }
  case "lang": {
    const b = new m.Basal({ url: "http://basal.test", fetch });
    await b.preset(PL, "triage");
    await b.preset(PL, "triage", "en");
    await b.guard(PL);
    await b.route(PL);
    out.langs = calls.map((c) => c.body?.lang ?? null);
    break;
  }
  case "yesno": {
    const b = new m.Basal({ url: "http://basal.test", fetch });
    await b.yesNo("state", "Is it urgent?");
    await b.yesNo("state", "Is it urgent?", { yes: "urgent" });
    break;
  }
  case "models_missing": {
    reply = () => Response.json({});
    await caught(() => new m.Basal({ url: "http://basal.test", fetch }).models());
    break;
  }
  case "models_list": {
    reply = () => Response.json([]);
    await caught(() => new m.Basal({ url: "http://basal.test", fetch }).models());
    break;
  }
  case "code": {
    reply = () => Response.json({ error: "an engine call stalled", code: "ENGINE_STALLED" }, { status: 503 });
    await caught(() => new m.Basal({ url: "http://basal.test", fetch }).decide("state", q));
    break;
  }
  case "redirect": {
    reply = () => new Response("", { status: 302, headers: { location: "https://elsewhere.test/v1/systemone" } });
    let called = false;
    const b = new m.Basal({ url: "http://basal.test", fetch, failOpen: () => { called = true; return {}; } });
    await caught(() => b.decide("state", q));
    out.failOpenCalled = called;
    break;
  }
  default:
    throw new Error("unknown scenario " + scenario);
}
out.calls = calls;
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def ts(tmp_path_factory):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    probe = subprocess.run([node, "-e", "const m = require('node:module');"
                            "process.exit(typeof m.registerHooks === 'function' && typeof m.stripTypeScriptTypes === 'function' ? 0 : 1)"],
                           capture_output=True)
    if probe.returncode:
        pytest.skip("this node has no TypeScript type stripping or module.registerHooks")
    d = tmp_path_factory.mktemp("ts")
    (d / "hook.mjs").write_text(HOOK, encoding="utf-8")
    (d / "runner.mjs").write_text(RUNNER, encoding="utf-8")

    def run(scenario):
        r = subprocess.run([node, "--no-warnings", "--import", str(d / "hook.mjs"), str(d / "runner.mjs"),
                            str(TS / "src"), scenario], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr[-3000:]
        return json.loads(r.stdout.strip().splitlines()[-1])
    return run


# ------------------------------------------------------------------------------------------------------------------
# CL-02: the TypeScript client

def test_r1_cl_02__ts_custom_headers_merge_case_insensitively(ts):
    """Passing `Authorization` beside `apiKey` gave two comma-joined bearer values, and `Content-Type` gave
    "application/json, application/json" (Fetch's normalized headers). One value each; the explicit apiKey wins."""
    calls = ts("headers")["calls"]
    assert len(calls) == 2
    for c in calls:
        assert c["headers"].get("authorization") == "Bearer k1", c["headers"]
        assert c["headers"].get("x-trace") == "t"
    assert calls[0]["headers"].get("content-type") == "application/json", calls[0]["headers"]
    assert "application/json" not in calls[1]["headers"].get("content-type", ""), calls[1]["headers"]  # multipart: fetch's


def test_r1_cl_02__ts_preset_guard_route_send_the_resolved_lang(ts):
    """preset()/guard()/route() never sent `lang`, which the Python client sends (the wording's language, else the
    state's): Polish text typed without diacritics was read as another language by the server."""
    assert ts("lang")["langs"] == ["pl", "en", "pl", "pl"]


def test_r1_cl_02__ts_yes_no_without_sides_sends_no_criteria(ts):
    """yesNo() sent "criteria": {} without sides; the Python client leaves criteria out."""
    calls = ts("yesno")["calls"]
    assert "criteria" not in calls[0]["body"]["questions"]["q"], calls[0]["body"]
    assert calls[1]["body"]["questions"]["q"]["criteria"] == {"true": "urgent"}


@pytest.mark.parametrize("scenario", ["models_missing", "models_list"])
def test_r1_cl_02__ts_models_reply_without_models_is_a_basal_error(ts, scenario):
    """models() on a 200 without a "models" list (a proxy's or gateway's JSON) returned undefined or crashed instead
    of raising the client's own error."""
    out = ts(scenario)
    assert out["threw"] and out["isBasalError"], out


def test_r1_cl_02__ts_errors_keep_the_server_code(ts):
    """Client errors dropped the server's `code` (here a 503 ENGINE_STALLED)."""
    out = ts("code")
    assert out["threw"] and out["isBasalError"] and out["code"] == "ENGINE_STALLED", out


def test_r1_cl_02__ts_fail_open_does_not_answer_a_redirect(ts):
    """failOpen also answered a 3xx, so a redirecting base URL failed open forever instead of throwing."""
    out = ts("redirect")
    assert out["threw"] and out["status"] == 302 and not out["failOpenCalled"], out


def test_r1_cl_02__ts_types_name_router_and_server_answer_fields():
    """types.ts: `answered_by?: undefined` disagreed with the router's "first" | "escalated", and the answer fields
    `review`, `reread`, `blend` and `calibrated` were missing."""
    src = (TS / "src" / "types.ts").read_text(encoding="utf-8")
    decl = re.findall(r"answered_by\??\s*:\s*([^;]+);", src)
    assert any('"first"' in d and '"escalated"' in d for d in decl), decl
    for field in ("review", "reread", "blend"):
        assert re.search(rf"^\s*{field}\??\s*:", src, re.M), f"types.ts declares no `{field}`"
    assert re.search(r"^\s*calibrated\?\s*:", src, re.M), "types.ts declares `calibrated` only on fallback answers"


def test_r1_cl_02__ts_model_info_types_carry_the_3_0_5_fields():
    """The model list's 3.0.5 fields (the looped models' settings and the weights digest) are missing from the types."""
    src = (TS / "src" / "types.ts").read_text(encoding="utf-8")
    for field in ("model_weights", "varloop_passes", "varloop_contrast_omega", "varloop_options"):
        assert re.search(rf"\b{field}\??\s*:", src), f"types.ts declares no `{field}`"


def test_r1_cl_02__ts_package_has_a_default_export_condition_and_prepack_build():
    """No `default` export condition (a CommonJS require fails) and no prepack build (npm pack of a clean checkout
    ships no dist)."""
    pkg = json.loads((TS / "package.json").read_text(encoding="utf-8"))
    exports = pkg["exports"]
    root = exports.get(".", exports) if isinstance(exports, dict) else exports
    assert isinstance(root, dict) and ("default" in root or "require" in root), root
    scripts = pkg.get("scripts", {})
    assert "prepack" in scripts or "prepare" in scripts, scripts


# ------------------------------------------------------------------------------------------------------------------
# CL-03: the Python client

def answer(q):
    return {"type": "noul", "noul": 0.2, "probabilities": {"true": 0.2, "false": 0.8}, "confidence": 0.8}


def ok_handler(seen=None):
    def handler(request):
        if request.url.path.endswith("/v1/systemone"):
            ctype = request.headers.get("content-type", "")
            if ctype.startswith("application/json"):
                body = json.loads(request.content)
            else:
                body = {"questions": {"q": {}}}
            if seen is not None:
                seen.append(body)
            return httpx.Response(200, json={"answers": {k: None for k in body["questions"]}})
        return httpx.Response(404, json={"error": "no such route"})
    return handler


@pytest.mark.parametrize("cls", ["Basal", "AsyncBasal"])
@pytest.mark.parametrize("bad", [-1, 0, float("nan"), float("inf")])
def test_r1_cl_03__constructor_timeout_is_validated(cls, bad):
    """Basal(timeout=-1) / NaN bypassed the timeout check that every call's own timeout= gets."""
    import basal_sdk
    with pytest.raises((ValueError, TypeError)):
        getattr(basal_sdk, cls)("http://basal.test", timeout=bad)


def test_r1_cl_03__close_leaves_a_caller_supplied_http_client_open():
    """close() (and leaving the with block) closed the caller's own httpx client, against the client's comment."""
    from basal_sdk import Basal
    http = httpx.Client(transport=httpx.MockTransport(ok_handler()))
    with Basal("http://basal.test", http=http) as b:
        b.yes_no("state", "Is it urgent?")
    assert not http.is_closed
    Basal("http://basal.test", http=http).close()
    assert not http.is_closed
    http.close()
    own = Basal("http://basal.test", transport=httpx.MockTransport(ok_handler()))
    own.close()
    assert own.http.is_closed  # its own client is still closed


def test_r1_cl_03__async_close_leaves_a_caller_supplied_http_client_open():
    from basal_sdk import AsyncBasal

    async def main():
        http = httpx.AsyncClient(transport=httpx.MockTransport(ok_handler()))
        async with AsyncBasal("http://basal.test", http=http) as b:
            await b.yes_no("state", "Is it urgent?")
        closed = http.is_closed
        await http.aclose()
        return closed
    assert asyncio.run(main()) is False


@pytest.mark.parametrize("state", [{"ticket": "nie dziala logowanie, prosze o pomoc"},
                                   [{"role": "user", "content": "nie dziala logowanie"}]])
def test_r1_cl_03__presets_take_a_json_state(state):
    """preset()/guard()/route() raised TypeError on a dict or list state (the API takes JSON states)."""
    from basal_sdk import Basal
    seen = []
    b = Basal("http://basal.test", transport=httpx.MockTransport(ok_handler(seen)))
    b.preset(state, "triage")
    b.guard(state)
    b.route(state)
    assert len(seen) == 3 and all(s["state"] == state for s in seen)
    assert all(s.get("lang") in ("pl", "en") for s in seen)


def test_r1_cl_03__fail_open_does_not_answer_a_redirect():
    """fail_open also answered a 3xx, so a redirecting base URL failed open forever instead of raising."""
    from basal_sdk import Basal, BasalError
    called = []

    def handler(request):
        return httpx.Response(302, headers={"location": "https://elsewhere.test/v1/systemone"})
    b = Basal("http://basal.test", transport=httpx.MockTransport(handler),
              fail_open=lambda e, qs: called.append(e) or {})
    with pytest.raises(BasalError) as e:
        b.yes_no("state", "Is it urgent?")
    assert e.value.status == 302 and not called


def test_r1_cl_03__errors_keep_the_server_code():
    """Client errors dropped the server's `code` (ENGINE_STALLED, OVERLOADED, ...)."""
    from basal_sdk import Basal, BasalError

    def handler(request):
        return httpx.Response(503, json={"error": "an engine call stalled", "code": "ENGINE_STALLED"},
                              headers={"retry-after": "1"})
    with pytest.raises(BasalError) as e:
        Basal("http://basal.test", transport=httpx.MockTransport(handler)).yes_no("state", "Is it urgent?")
    assert getattr(e.value, "code", None) == "ENGINE_STALLED"


def test_r1_cl_03__a_stalled_engine_503_is_not_called_out_of_memory():
    """The Python client called every 503 OutOfMemory: a 503 ENGINE_STALLED is not a GPU out of memory."""
    from basal_sdk import Basal, BasalError, OutOfMemory

    def handler(request):
        return httpx.Response(503, json={"error": "an engine call stalled", "code": "ENGINE_STALLED"})
    with pytest.raises(BasalError) as e:
        Basal("http://basal.test", transport=httpx.MockTransport(handler)).yes_no("state", "Is it urgent?")
    assert type(e.value) is not OutOfMemory, type(e.value)


@pytest.mark.parametrize("reply", [{}, [], {"models": None}])
def test_r1_cl_03__models_reply_without_models_is_a_basal_error(reply):
    """models() raised KeyError / TypeError on a 200 without a "models" list instead of the client's own error."""
    from basal_sdk import Basal, BasalError

    def handler(request):
        return httpx.Response(200, json=reply)
    with pytest.raises(BasalError):
        Basal("http://basal.test", transport=httpx.MockTransport(handler)).models()


def test_r1_cl_03__async_media_files_are_read_off_the_event_loop():
    """AsyncBasal read media files (paths, file objects) on the event loop while building the multipart request: a
    slow file stalled every other task of the loop."""
    from basal_sdk import AsyncBasal, yes_no

    class SlowFile:
        name = "scan.png"

        def read(self, *a):
            time.sleep(0.4)
            return PNG

    async def main():
        gaps, stop = [], asyncio.Event()

        async def beat():
            last = time.perf_counter()
            while not stop.is_set():
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now
        t = asyncio.create_task(beat())
        await asyncio.sleep(0.03)
        async with AsyncBasal("http://basal.test", transport=httpx.MockTransport(ok_handler())) as b:
            await b.decide("state", {"q": yes_no("Is it urgent?")}, files=[SlowFile()])
        stop.set()
        await t
        return max(gaps)
    assert asyncio.run(main()) < 0.2


# ------------------------------------------------------------------------------------------------------------------
# CL-04: packaging of the clients

@pytest.fixture(scope="module")
def sdk_wheel(tmp_path_factory):
    """basal-sdk's wheel, built offline from a copy of clients/python with this environment's setuptools."""
    pytest.importorskip("setuptools")
    tmp = tmp_path_factory.mktemp("sdk")
    src = tmp / "src"
    shutil.copytree(PY_SDK, src, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__", "tests"))
    out = tmp / "dist"
    r = subprocess.run([sys.executable, "-c", f"import setuptools.build_meta as b; print(b.build_wheel({str(out)!r}))"],
                       cwd=src, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-3000:]
    import zipfile
    whl = out / r.stdout.strip().splitlines()[-1]
    with zipfile.ZipFile(whl) as z:
        return z.namelist(), z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode()


def test_r1_cl_04__sdk_wheel_ships_license_and_notice(sdk_wheel):
    """basal-sdk shipped without a LICENSE file (Apache-2.0 section 4(a)) and without NOTICE."""
    names, _ = sdk_wheel
    base = [n.rsplit("/", 1)[-1] for n in names]
    assert any(n.startswith(("LICENSE", "LICENCE")) for n in base), names
    assert any(n.startswith("NOTICE") for n in base), names


def test_r1_cl_04__sdk_wheel_ships_py_typed(sdk_wheel):
    """No py.typed marker (PEP 561): type checkers ignore basal_sdk's annotations."""
    names, _ = sdk_wheel
    assert "basal_sdk/py.typed" in names, names


def test_r1_cl_04__npm_package_ships_license_and_notice():
    """basal-client's npm package shipped without LICENSE and NOTICE."""
    npm = shutil.which("npm")
    if not npm:
        pytest.skip("npm is not installed")
    r = subprocess.run([npm, "pack", "--dry-run", "--json", "--ignore-scripts", "--offline"], cwd=TS,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    files = [f["path"] for f in json.loads(r.stdout)[0]["files"]]
    assert any(f.startswith(("LICENSE", "LICENCE")) for f in files), files
    assert any(f.startswith("NOTICE") for f in files), files


@pytest.mark.parametrize("pyproject", ["pyproject.toml", "clients/python/pyproject.toml"])
def test_r1_cl_04__python_distributions_have_project_urls(pyproject):
    if tomllib is None:
        pytest.skip("tomllib needs Python 3.11")
    """basal-engine and basal-sdk had no [project.urls] (no links on their PyPI pages)."""
    assert tomllib.loads(read(pyproject))["project"].get("urls"), f"{pyproject}: no [project.urls]"


@pytest.mark.parametrize("pyproject", ["pyproject.toml", "clients/python/pyproject.toml"])
def test_r1_cl_04__python_distributions_have_classifiers(pyproject):
    if tomllib is None:
        pytest.skip("tomllib needs Python 3.11")
    """basal-engine and basal-sdk had no classifiers (Python versions, OS, topic)."""
    assert tomllib.loads(read(pyproject))["project"].get("classifiers"), f"{pyproject}: no classifiers"


# ------------------------------------------------------------------------------------------------------------------
# CL-05: README, INSTALL, NOTICE, Dockerfile and entry-point defaults

def section(text, heading):
    m = re.search(rf"^(#+) {re.escape(heading)}\s*$", text, re.M)
    assert m, f"no section {heading!r}"
    level = len(m.group(1))
    rest = text[m.end():]
    end = re.search(rf"^#{{1,{level}}} ", rest, re.M)
    return rest[:end.start()] if end else rest


def test_r1_cl_05__readme_apple_silicon_names_the_mlx_python_floor():
    """The README promised Python 3.10 for Apple Silicon; the mlx extra needs 3.11+ and installs nothing on 3.10."""
    floor = re.search(r"mlx>=[^\"]*python_version >= '(3\.\d+)'", read("pyproject.toml")).group(1)
    line = next(ln for ln in read("README.md").splitlines() if ln.startswith("**Apple Silicon**"))
    assert "3.10" not in line, line
    assert re.search(rf"Python {re.escape(floor)}\b", line), line


def test_r1_cl_05__readme_model_table_lists_basal_cortex():
    """The README's model table omitted basal-cortex-1.0, announced in its own "What's new"."""
    models = section(read("README.md"), "Models")
    rows = [ln for ln in models.splitlines() if ln.startswith("|")]
    assert any("basal-cortex" in r for r in rows), "no basal-cortex row in the README's model tables"


def test_r1_cl_05__install_guide_describes_the_3_0_models():
    """docs/INSTALL.md still described the 2.x models and said basal-omni runs in eager mode only."""
    text = read("docs/INSTALL.md")
    repos = section(text, "What the model repositories contain")
    for name in ("basal-3.0", "basal-omni-2.0", "basal-cortex"):
        assert name in repos, f"INSTALL's model repositories section does not describe {name}"
    one_line = re.sub(r"\s+", " ", text)
    assert not re.search(r"basal-omni models \(Gemma 4\) run in the basal engine's `eager` mode only", one_line)


def _parser_default(module, argv0):
    """The --model default of an entry point's argument parser, read when main() parses its arguments."""
    import argparse
    import importlib

    class Seen(Exception):
        pass
    got = {}

    def capture(self, args=None, namespace=None):
        got["model"] = self.get_default("model")
        raise Seen
    mod = importlib.import_module(module)
    old_argv, old = sys.argv, argparse.ArgumentParser.parse_args
    sys.argv, argparse.ArgumentParser.parse_args = [argv0], capture
    try:
        if hasattr(mod, "parser") and module == "basal.server":
            return mod.parser().get_default("model")
        try:
            mod.main()
        except Seen:
            pass
    finally:
        sys.argv, argparse.ArgumentParser.parse_args = old_argv, old
    return got.get("model")


def test_r1_cl_05__docker_and_entry_points_default_to_the_launch_model():
    """The Dockerfile defaulted to basal-2.0-4.5B and basal-serve / basal-bench / basal-viz to three other old models;
    each default is now the README's quick-start model, or none (the model must be given)."""
    launch = re.search(r"basal-serve --model (\S+)", read("README.md")).group(1)
    docker = read("Dockerfile")
    cmd = json.loads(re.search(r"^CMD (\[.*\])\s*$", docker, re.M).group(1))
    given = [cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--model"]
    defaults = {"Dockerfile CMD": given[0] if given else None,
                "basal-serve": _parser_default("basal.server", "basal-serve"),
                "basal-bench": _parser_default("basal.bench", "basal-bench"),
                "basal-viz": _parser_default("basal.viz", "basal-viz")}
    wrong = {k: v for k, v in defaults.items() if v not in (None, launch)}
    assert not wrong, f"defaults other than {launch}: {wrong}"
    old = re.findall(r"--model\s+(\S*basal-(?:1|2)\.\d\S*)", docker)
    assert not old, f"the Dockerfile still names {old}"


def test_r1_cl_05__notice_names_the_launch_models():
    """NOTICE omitted the launch models (basal-3.0, basal-omni-2.0, basal-cortex-1.0)."""
    notice = read("NOTICE")
    for name in ("basal-3.0-mini", "basal-3.0-max", "basal-omni-2.0", "basal-cortex-1.0"):
        assert name in notice, f"NOTICE does not name {name}"


LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)")


@pytest.mark.parametrize("readme", ["README.md", "clients/typescript/README.md"])
def test_r1_cl_05__published_readmes_have_no_relative_links(readme):
    """The README is PyPI's long description and the TypeScript client's README npm's: relative links are dead there
    (about 70 of them)."""
    text = read(readme)
    rel = [t for t in LINK.findall(text) if not re.match(r"(https?:|mailto:|#)", t)]
    rel += [t for t in re.findall(r"""(?:src|href)=["']([^"']+)["']""", text) if not re.match(r"(https?:|mailto:|#|data:)", t)]
    assert not rel, f"{readme}: {len(rel)} relative links, e.g. {rel[:5]}"


def test_r1_cl_05__typescript_readme_claims_only_what_the_client_covers():
    """The TypeScript README says it sends the same requests as the Python client; the client covers less (no
    multi/act/tool/rank/... methods, no decision()). Either the claim goes or the client covers it."""
    readme = re.sub(r"\s+", " ", (TS / "README.md").read_text(encoding="utf-8"))
    if not re.search(r"same requests[^.]*as the Python client", readme):
        return
    from basal_sdk import Basal
    src = (TS / "src" / "client.ts").read_text(encoding="utf-8")
    camel = lambda s: re.sub(r"_(\w)", lambda m: m.group(1).upper(), s)  # noqa: E731
    py = [n for n in vars(Basal) | vars(Basal.__mro__[1]) if not n.startswith("_") and callable(getattr(Basal, n))]
    missing = sorted(n for n in py if n not in ("close",) and not re.search(rf"^\s+async {camel(n)}\b", src, re.M))
    assert not missing, f"the README claims parity, the TypeScript client has no {missing}"


# ------------------------------------------------------------------------------------------------------------------
# CL-06: --varloop-auto off

def paragraphs_with(text, needle):
    return [re.sub(r"\s+", " ", p) for p in re.split(r"\n\s*\n", text) if needle in p]


def controllers_stay(paragraph):
    """A sentence (or clause) of the paragraph says the learned controllers stay applied."""
    return any(re.search(r"controller", c, re.I) and re.search(r"\b(still|remain|remains|stay|stays|kept|keep|keeps|unchanged)\b", c)
               for c in re.split(r"(?<=\.)\s+(?=[A-Z`])", paragraph))


def test_r1_cl_06__varloop_auto_off_docs_say_learned_controllers_stay():
    """The guide said `--varloop-auto off` turns off all the listed features, learned controller changes included;
    it turns off the automatic defaults while the learned controller weights still load and apply. WHATS_NEW and the
    release notes must say which stay."""
    texts = {"WHATS_NEW": paragraphs_with(read("docs/WHATS_NEW.md"), "--varloop-auto off"),
             "release notes": paragraphs_with(read("docs/RELEASE_NOTES_3_0_5.md"),  # (3.0.5's, where it came in)
                                              "--varloop-auto off")}
    for where, paras in texts.items():
        assert paras, f"{where}: no text on --varloop-auto off"
        for p in paras:
            assert "turns all of them off" not in p, f"{where}: {p}"
            assert controllers_stay(p), f"{where}: {p}"


def test_r1_cl_06__varloop_auto_help_says_learned_controllers_stay():
    """The reviewer asked to align the guide and the CLI help on which learned weights stay active with
    `--varloop-auto off`."""
    from basal.server import parser
    help_text = next(a.help for a in parser()._actions if "--varloop-auto" in a.option_strings)
    assert controllers_stay(re.sub(r"\s+", " ", help_text)), help_text


# ------------------------------------------------------------------------------------------------------------------
# CL-07: the release workflow

def suite_gate(jobs, names, on):
    if isinstance(on, dict) and "workflow_run" in on:
        return True
    for j in names:
        spec = jobs[j]
        if re.search(r"workflows/ci\.ya?ml", str(spec.get("uses", ""))):
            return True
        for step in spec.get("steps", []) or []:
            uses, run = str(step.get("uses", "")), str(step.get("run", ""))
            if "wait-on-check" in uses or re.search(r"workflows/ci\.ya?ml", uses):
                return True
            if re.search(r"check-runs|check-suites|commits/[^ ]+/status|gh run (list|view|watch)", run):
                return True
            for line in run.replace("\\\n", " ").splitlines():
                try:
                    words = shlex.split(line, comments=True)
                except ValueError:
                    continue
                if "pytest" not in words:
                    continue
                if whole_suite([w for w in words[words.index("pytest") + 1:] if not w.startswith("-")], ROOT):
                    return True
    return False


def test_r1_cl_07__every_upload_waits_for_the_test_suite():
    """The release workflow published a v3.* tag after running two test files: nothing required the suite (or a green
    CI for the tagged commit) before the PyPI, npm and image uploads."""
    wf = workflow("release.yml")
    jobs, on = wf["jobs"], wf.get("on", wf.get(True))
    pubs = publishing_jobs(jobs)
    assert pubs
    missing = [j for j in pubs if not suite_gate(jobs, closure(jobs, j), on)]
    assert not missing, f"uploads that wait for no test-suite run or CI result: {missing}"


def test_r1_cl_07__every_upload_waits_for_a_main_ancestry_check():
    """Nothing checked that the tagged commit is on main before uploading."""
    wf = workflow("release.yml")
    jobs = wf["jobs"]
    pubs = publishing_jobs(jobs)

    def checked(names):
        runs = [str(s.get("run", "")) for j in names for s in jobs[j].get("steps", []) or []]
        return any(("is-ancestor" in r or "--contains" in r) and "main" in r for r in runs)
    missing = [j for j in pubs if not checked(closure(jobs, j))]
    assert not missing, f"uploads without a check that the tag is on main: {missing}"


# ------------------------------------------------------------------------------------------------------------------
# CL-08: the image's dependencies, pins, CI floors, security policy

def test_r1_cl_08__docker_image_installs_from_the_lock():
    """The image was built from floating, unhashed dependencies instead of the versions uv.lock (and CI) test."""
    docker = read("Dockerfile")
    assert re.search(r"uv\.lock|uv export|--constraints?\b|(?<!\w)-c\s+\S*\.txt|--require-hashes|UV_CONSTRAINT|PIP_CONSTRAINT",
                     docker), (
        "the Dockerfile installs without the lock's versions")


def test_r1_cl_08__docker_torch_is_a_tested_torch():
    """The image installs torch 2.11.0 while CI tests uv.lock's 2.13.0, and no CI job runs 2.11."""
    docker = read("Dockerfile")
    image = re.search(r"torch==([\d.]+)", docker).group(1)
    lock = re.search(r'^name = "torch"\nversion = "([^"]+)"', read("uv.lock"), re.M).group(1)
    wf = "\n".join(read(f".github/workflows/{n}") for n in ("ci.yml", "nightly.yml"))
    tested = image == lock or any("torch" in ln and image in ln for ln in wf.splitlines())
    assert tested, f"image torch {image}, uv.lock torch {lock}, and no CI job installs torch {image}"


def workflows():
    return "\n".join(read(f".github/workflows/{n}") for n in ("ci.yml", "nightly.yml", "release.yml"))


def test_r1_cl_08__ci_runs_the_node_floor():
    """CI never ran the documented Node floor (package.json engines): a job must set up that Node major (a comment
    naming the floor is not a job)."""
    node_floor = re.search(r">=\s*(\d+)", json.loads((TS / "package.json").read_text())["engines"]["node"]).group(1)
    node_lines = re.findall(rf"^\s*node-version:\s*[\"']?{node_floor}(?:[.\"'\s]|$).*$", workflows(), re.M)
    assert node_lines, f"no CI job runs Node {node_floor} (engines floor)"


def test_r1_cl_08__ci_runs_the_torch_floor():
    """CI never ran the documented torch floor (pyproject.toml)."""
    torch_floor = re.search(r'"torch>=([\d.]+)', read("pyproject.toml")).group(1)
    torch_lines = [ln for ln in workflows().splitlines()
                   if "torch" in ln and re.search(rf"\b{re.escape(torch_floor)}(\.|\b)", ln)]
    assert torch_lines, f"no CI job installs torch {torch_floor} (pyproject floor)"


def test_r1_cl_08__docs_name_the_locked_vllm_version():
    """uv.lock resolves vLLM to 0.30.0 while docs/INSTALL.md describes 0.31."""
    lock = re.search(r'^name = "vllm"\nversion = "(\d+\.\d+)', read("uv.lock"), re.M)
    pinned = re.search(r'"vllm==(\d+\.\d+)', read("pyproject.toml"))
    want = (pinned or lock).group(1)
    named = set(re.findall(r"vLLM (\d+\.\d+)", read("docs/INSTALL.md")))
    assert named <= {want}, f"docs/INSTALL.md names vLLM {sorted(named)}, the lock / pin is {want}"


def test_r1_cl_08__docs_explain_the_exact_transformers_pin():
    """transformers is pinned exactly, so basal-engine cannot share an environment with anything that needs another
    transformers: the install docs must say so (a dedicated environment)."""
    pin = re.search(r'"transformers==([\d.]+)"', read("pyproject.toml")).group(1)
    paras = [p for f in ("README.md", "docs/INSTALL.md") for p in paragraphs_with(read(f), "transformers")]
    assert any(pin in p and re.search(r"\b(dedicated|separate|own|fresh)\b[^.]*\benvironment", p) for p in paras), (
        f"no install text names the transformers=={pin} pin with a dedicated environment")


def test_r1_cl_08__security_policy_and_dependabot_exist():
    """No SECURITY.md and no Dependabot configuration."""
    assert any((ROOT / p).is_file() for p in ("SECURITY.md", ".github/SECURITY.md", "docs/SECURITY.md"))
    assert any((ROOT / ".github" / p).is_file() for p in ("dependabot.yml", "dependabot.yaml"))

