"""Runs the TypeScript client (clients/typescript/src) from a Python test: the sources are compiled once per session with
tsc into a temporary folder, and a small ES module script is run with node against the compiled index.js.

tsc is looked up as BASAL_TSC, then clients/typescript/node_modules/.bin/tsc (after `npm ci`), then tsc on PATH. A test
that needs it is skipped when node or tsc is missing: nothing is downloaded."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TS = REPO / "clients" / "typescript"
_BUILT: dict = {}


def _tsc():
    for c in (os.environ.get("BASAL_TSC"), TS / "node_modules" / ".bin" / "tsc", shutil.which("tsc")):
        if c and Path(c).exists():
            return str(c)
    return None


def built():
    """-> the folder holding the compiled client (index.js); skips the test without node or tsc."""
    if "dist" in _BUILT:
        return _BUILT["dist"]
    node, tsc = shutil.which("node"), _tsc()
    if not node or not tsc:
        pytest.skip("node or tsc not available (set BASAL_TSC or run npm ci in clients/typescript)")
    out = Path(tempfile.mkdtemp(prefix="basal-ts-"))
    r = subprocess.run([tsc, "-p", str(TS / "tsconfig.json"), "--outDir", str(out), "--declaration", "false"],
                       capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise AssertionError(f"tsc failed:\n{r.stdout}\n{r.stderr}")
    (out / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    _BUILT["dist"] = out
    return out


def run(script, timeout=30):
    """Runs `script` (an ES module body; `C` is the compiled client module, `out(x)` prints x as JSON) -> the value
    given to out()."""
    dist = built()
    body = f'import * as C from "{(dist / "index.js").as_uri()}";\nconst out = (x) => console.log(JSON.stringify(x));\n'
    path = dist / f"script_{abs(hash(script))}.mjs"
    path.write_text(body + script, encoding="utf-8")
    r = subprocess.run([shutil.which("node"), str(path)], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise AssertionError(f"node failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    return json.loads(lines[-1]) if lines else None


def typecheck(source):
    """Type-checks `source` (TypeScript; `SRC` in it is replaced by the import path of clients/typescript/src, e.g.
    `import type { Capabilities } from "SRC/types.js"`) with the client's own compiler options -> (ok, tsc output)."""
    tsc = _tsc()
    if not shutil.which("node") or not tsc:
        pytest.skip("node or tsc not available (set BASAL_TSC or run npm ci in clients/typescript)")
    tmp = Path(tempfile.mkdtemp(prefix="basal-ts-check-"))
    src = os.path.relpath(TS / "src", tmp).replace(os.sep, "/")
    (tmp / "check.ts").write_text(source.replace("SRC", src if src.startswith(".") else "./" + src), encoding="utf-8")
    opts = json.loads((TS / "tsconfig.json").read_text(encoding="utf-8"))["compilerOptions"]
    opts.update(noEmit=True, declaration=False)
    for k in ("outDir", "rootDir"):
        opts.pop(k, None)
    (tmp / "tsconfig.json").write_text(json.dumps({"compilerOptions": opts, "files": ["check.ts"]}), encoding="utf-8")
    r = subprocess.run([tsc, "-p", str(tmp / "tsconfig.json")], capture_output=True, text=True, timeout=120)
    return r.returncode == 0, r.stdout + r.stderr
