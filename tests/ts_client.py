"""The TypeScript client (clients/typescript/src) from a Python test: compiled once per session with tsc into a
temporary folder, then a small ES module run with node against it (run), or a TypeScript snippet type-checked against
the sources (typecheck). tsc is BASAL_TSC, else clients/typescript/node_modules/.bin/tsc (after `npm ci`), else tsc on
PATH; without node or tsc the test is skipped (nothing is downloaded). clients/typescript's own `npm test` stays the
client's full suite; these tests reproduce single findings in the Python suite."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

TS = Path(__file__).resolve().parents[1] / "clients" / "typescript"
_DIST = {}


def _tools():
    tsc = next((str(c) for c in (os.environ.get("BASAL_TSC"), TS / "node_modules" / ".bin" / "tsc", shutil.which("tsc"))
                if c and Path(c).exists()), None)
    node = shutil.which("node")
    if not node or not tsc:
        pytest.skip("node or tsc not available (set BASAL_TSC or run npm ci in clients/typescript)")
    return node, tsc


def run(script):
    """Runs `script`, an ES module body where `C` is the compiled index.js, `E` the compiled errors.js and `out(x)`
    prints x as JSON -> the last value printed."""
    node, tsc = _tools()
    if "dist" not in _DIST:
        out = Path(tempfile.mkdtemp(prefix="basal-ts-"))
        r = subprocess.run([tsc, "-p", str(TS / "tsconfig.json"), "--outDir", str(out), "--declaration", "false"],
                           capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, f"tsc failed:\n{r.stdout}\n{r.stderr}"
        (out / "package.json").write_text('{"type": "module"}', encoding="utf-8")
        _DIST["dist"] = out
    dist = _DIST["dist"]
    head = (f'import * as C from "{(dist / "index.js").as_uri()}";\n'
            f'import * as E from "{(dist / "errors.js").as_uri()}";\n'
            "const out = (x) => console.log(JSON.stringify(x));\n")
    path = Path(tempfile.mkdtemp(prefix="basal-ts-run-")) / "script.mjs"
    path.write_text(head + script, encoding="utf-8")
    r = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"node failed ({r.returncode}):\n{r.stdout}\n{r.stderr}"
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    return json.loads(lines[-1]) if lines else None


def typecheck(source):
    """Type-checks `source` (TypeScript; SRC stands for the path of clients/typescript/src) with the client's compiler
    options -> (ok, tsc's output)."""
    _, tsc = _tools()
    tmp = Path(tempfile.mkdtemp(prefix="basal-ts-check-"))
    src = Path(os.path.relpath(TS / "src", tmp)).as_posix()
    (tmp / "check.ts").write_text(source.replace("SRC", src if src.startswith(".") else "./" + src), encoding="utf-8")
    opts = json.loads((TS / "tsconfig.json").read_text(encoding="utf-8"))["compilerOptions"]
    opts.update(noEmit=True, declaration=False)
    for k in ("outDir", "rootDir"):
        opts.pop(k, None)
    (tmp / "tsconfig.json").write_text(json.dumps({"compilerOptions": opts, "files": ["check.ts"]}), encoding="utf-8")
    r = subprocess.run([tsc, "-p", str(tmp / "tsconfig.json")], capture_output=True, text=True, timeout=180)
    return r.returncode == 0, r.stdout + r.stderr
