"""Acceptance tests, written from the third review's descriptions alone: the TypeScript client's answer types and
per-question options, AVIF / HEIF detection and Retry-After parsing in both clients, and scripts/ts_presets.py's
import path. The TypeScript sources run under node's type stripping (no compiler, no packages, no network)."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TS_SRC = ROOT / "clients" / "typescript" / "src"
AVIF = b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1miaf\x00\x00\x00\x00"
HEIC = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic\x00\x00\x00\x00"


def _node_strips_types():
    node = shutil.which("node")
    if node is None:
        return None
    r = subprocess.run([node, "-e", "process.exit(process.features.typescript ? 0 : 1)"], capture_output=True)
    return node if r.returncode == 0 else None


NODE = _node_strips_types()
needs_node = pytest.mark.skipif(NODE is None, reason="needs node with TypeScript type stripping (22.18+)")


def _param_properties(src):
    """Constructor parameter properties ("readonly files: T") as plain parameters assigned in the body: node's type
    stripping does not take them."""
    def fix(m):
        names = re.findall(r"(?:public |private |protected )?readonly (\w+)\s*:", m.group(1))
        params = re.sub(r"(?:public |private |protected )?readonly (\w+)\s*:", r"\1:", m.group(1))
        return f"constructor({params}) {{" + "".join(f" this.{n} = {n};" for n in names)
    return re.sub(r"constructor\(([^)]*)\)\s*\{", fix, src)


def run_ts(tmp_path, script):
    """Runs `script` (TypeScript, an ES module) next to a copy of clients/typescript/src; returns its stdout."""
    d = tmp_path / "ts"
    d.mkdir()
    for f in TS_SRC.glob("*.ts"):
        text = re.sub(r'(from\s+"\./[\w.-]+)\.js"', r'\1.ts"', f.read_text(encoding="utf-8"))
        (d / f.name).write_text(_param_properties(text), encoding="utf-8")
    (d / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    (d / "run.ts").write_text(script, encoding="utf-8")
    r = subprocess.run([NODE, "--no-warnings", str(d / "run.ts")], capture_output=True, text=True, timeout=30,
                       cwd=d)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


# ---------------------------------------------------------------- SF-H-17.3 TypeScript answer types, question fields

FIELDS = """
import { Basal } from "./client.ts";
const bodies: unknown[] = [];
const answer = { type: "choice", answer: "a", probabilities: { a: 0.9, b: 0.1 }, confidence: 0.9 };
const fetch = async (_url: unknown, init: { body: string }) => {
  bodies.push(JSON.parse(init.body));
  return new Response(JSON.stringify({ answers: { q: answer } }), { status: 200,
    headers: { "content-type": "application/json" } });
};
const b = new Basal({ url: "http://127.0.0.1:9", fetch: fetch as never });
const extra = { evidence: true, ask_if: { other: ["yes"] }, depends_on: ["other"] } as never;
await b.choice("state", "Which?", ["a", "b"], extra);
await b.yesNo("state", "Late?", {}, extra);
await b.score("state", "How urgent?", ["low", "high"], extra);
console.log(JSON.stringify(bodies));
"""


@needs_node
def test_sf_h_17_3__choice_yes_no_score_send_question_fields_in_the_question(tmp_path):
    """Basal.choice / yesNo / score with evidence, ask_if and depends_on put them on the question, not at the top of
    the request body (where basal-serve ignores them)."""
    bodies = json.loads(run_ts(tmp_path, FIELDS))
    assert len(bodies) == 3
    for body, kind in zip(bodies, ("choice", "noul", "score")):
        q = body["questions"]["q"]
        assert q["type"] == kind
        assert q.get("evidence") is True and q.get("ask_if") == {"other": ["yes"]} \
            and q.get("depends_on") == ["other"], body
        assert not {"evidence", "ask_if", "depends_on"} & set(body), body


def _declarations(name_rx):
    """The text of every interface / type alias in types.ts whose name matches name_rx (interfaces to their closing
    brace at column 0, type aliases to the first line ending in ';')."""
    text = (TS_SRC / "types.ts").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"^export (interface|type) (\w+)", text, re.M):
        if not re.fullmatch(name_rx, m.group(2)):
            continue
        end = text.index("\n}\n", m.start()) + 3 if m.group(1) == "interface" else text.index(";\n", m.start()) + 2
        out.append(text[m.start():end])
    return "\n".join(out)


def test_sf_h_17_3__tool_answer_type_has_the_multi_shape():
    """ToolAnswer (types.ts) describes the multi: true answer (tools, set_confidence) without requiring the single
    answer's tool and confidence. Checked on the source text: no TypeScript compiler runs here."""
    decl = _declarations(r"\w*ToolAnswer\w*")
    assert decl, "no ToolAnswer declaration in types.ts"
    assert "set_confidence" in decl, decl
    multi_union = re.search(r"multi\??\s*:\s*(true|false)", decl) is not None
    optional = re.search(r"\btool\?\s*:", decl) is not None and re.search(r"\bconfidence\?\s*:", decl) is not None
    assert multi_union or optional, decl


@pytest.mark.parametrize("name", ["MultiQuestion", "ToolQuestion"])
def test_sf_h_17_3__multi_and_tool_questions_take_the_threshold_objective(name):
    """MultiQuestion and ToolQuestion (types.ts) list "threshold" among their objectives, as basal-serve takes it."""
    decl = _declarations(name)
    objective = re.search(r"objective\??\s*:\s*([^;]+);", decl)
    assert objective and '"threshold"' in objective.group(1), decl


# ------------------------------------------------------------------- SF-M-06.9 AVIF / HEIF, Retry-After, ts_presets

def test_sf_m_06_9__python_sdk_detects_avif_and_heif_bytes():
    """basal_sdk's media_type tells AVIF and HEIF files from their ftyp box when the name does not say."""
    from basal_sdk.client import media_type
    assert media_type(None, AVIF) == "image/avif"
    assert media_type(None, HEIC) in ("image/heic", "image/heif")


MEDIA = f"""
import {{ mediaTypeOf }} from "./client.ts";
console.log(JSON.stringify([mediaTypeOf(new Uint8Array({list(AVIF)})), mediaTypeOf(new Uint8Array({list(HEIC)}))]));
"""


@needs_node
def test_sf_m_06_9__typescript_detects_avif_and_heif_bytes(tmp_path):
    """The TypeScript client's mediaTypeOf tells AVIF and HEIF bytes from their ftyp box."""
    avif, heic = json.loads(run_ts(tmp_path, MEDIA))
    assert avif == "image/avif" and heic in ("image/heic", "image/heif")


RETRY = """
import { retryAfterOf } from "./errors.ts";
console.log(JSON.stringify([retryAfterOf("foo 2099") ?? null, retryAfterOf("Wed, 21 Oct 2099 07:28:00 GMT") ?? null,
                            retryAfterOf("5") ?? null]));
"""


@needs_node
def test_sf_m_06_9__retry_after_text_that_is_not_a_date_is_ignored(tmp_path):
    """retryAfterOf("foo 2099") is no value (V8's Date.parse reads it as the year 2099 and the retry waited 70
    years), while an HTTP date and a number of seconds still parse."""
    junk, date, secs = json.loads(run_ts(tmp_path, RETRY))
    assert junk is None
    assert date is not None and date > 0 and secs == 5


def test_sf_m_06_9__ts_presets_imports_this_trees_python_client(tmp_path):
    """python scripts/ts_presets.py, run without PYTHONPATH, imports basal_sdk from this tree's clients/python."""
    script = ROOT / "scripts" / "ts_presets.py"
    probe = ("import runpy, sys\n"
             f"sys.argv = [{str(script)!r}, '--check']\n"
             "try:\n"
             f"    runpy.run_path({str(script)!r}, run_name='__main__')\n"
             "except SystemExit:\n"
             "    pass\n"
             "import basal_sdk\n"
             "print(basal_sdk.__file__)\n")
    r = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    got = Path(r.stdout.strip().splitlines()[-1]).resolve()
    assert got.is_relative_to((ROOT / "clients" / "python").resolve()), got
