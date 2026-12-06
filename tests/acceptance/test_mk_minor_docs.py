"""Acceptance tests of the minor docs and packaging findings of the second 3.0.5 review (MK-L59 to MK-L69): what the
docs, docstrings, type declarations and packaging say must match what the code does. Each test reads the text the
finding names and, where the code decides what is true, checks the code first: a fix may change either side."""
import ast
import asyncio
import io
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def toml(rel):
    """[project] of a pyproject.toml (tomllib: Python 3.11+; skipped on 3.10)."""
    return pytest.importorskip("tomllib").loads(text(rel))["project"]


def yaml_of(path):
    return pytest.importorskip("yaml").safe_load(Path(path).read_text(encoding="utf-8"))


def flat(s):
    """Markdown or a docstring as one line: line breaks and runs of spaces become one space."""
    return re.sub(r"\s+", " ", s)


def sentences(s):
    return [x for x in re.split(r"(?<=[.;:])\s+", flat(s)) if x]


def module_doc(rel):
    return ast.get_docstring(ast.parse(text(rel))) or ""


def function_source(rel, cls, name):
    tree = ast.parse(text(rel))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == name:
                    return ast.get_docstring(f) or "", ast.get_source_segment(text(rel), f)
    raise AssertionError(f"{rel}: {cls}.{name} not found")


# -- MK-L59: one default model on every launch surface -----------------------------------------------------------------

def _model_after(args):
    return args[args.index("--model") + 1]


def test_mk_l59__every_launch_surface_starts_the_same_default_model():
    """README's quick start, the image's CMD, INSTALL's first commands and `basal-serve` without --model (what
    `make serve` runs) start one and the same model."""
    from basal.server import parser
    found = {"basal-serve without --model": parser().parse_args([]).model}
    cmd = re.search(r"^CMD (\[.*\])$", text("Dockerfile"), re.M)
    found["Dockerfile CMD"] = _model_after(json.loads(cmd.group(1)))
    found["Dockerfile header"] = re.search(r"--model (\S+)", text("Dockerfile")).group(1)
    readme = text("README.md")
    found["README basal-serve"] = re.search(r"basal-serve --model (\S+)", readme).group(1)
    found["README docker run"] = re.search(r"docker run [^\n]*\\\n\s*--model (\S+)", readme).group(1)
    install = text("docs/INSTALL.md")
    found["INSTALL basal-serve"] = re.search(r"^basal-serve --model (\S+)", install, re.M).group(1)
    found["INSTALL docker run"] = re.search(r"docker run [^\n]*\\\n\s*--model (\S+)", install).group(1)
    assert len(set(found.values())) == 1, found


# -- MK-L60: the disk tier's docs say what its signature hashes --------------------------------------------------------

def _disk_tier_not_read_bullet():
    doc = text("docs/SERVING.md")
    start = doc.index("**What is not read.**")
    end = doc.index("\n- **", start)
    return flat(doc[start:end])


def _edit_in_place(path):
    """Changes one byte of path in place, then puts its modification time back."""
    st = os.stat(path)
    with open(path, "r+b") as f:
        f.seek(1 << 20)
        b = f.read(1)
        f.seek(1 << 20)
        f.write(bytes([b[0] ^ 0xFF]))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def _noticed(tmp_path, snapshot):
    """Whether an in-place edit of a weight file (mtime kept) changes the disk tier's weights identity: a plain local
    file, or (snapshot) a Hugging Face snapshot's symlink to its blob."""
    from basal.state_disk import weights_identity
    model = tmp_path / ("snap" if snapshot else "local")
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    data = bytes(range(256)) * (3 << 12)  # 3 MiB
    if snapshot:
        blobs = tmp_path / "blobs"
        blobs.mkdir()
        (blobs / "0123abcd").write_bytes(data)
        (model / "model.safetensors").symlink_to(blobs / "0123abcd")
        target = blobs / "0123abcd"
    else:
        (model / "model.safetensors").write_bytes(data)
        target = model / "model.safetensors"
    before = weights_identity(model)
    _edit_in_place(target)
    return weights_identity(model) != before


@pytest.mark.parametrize("snapshot", [False, True], ids=["local file", "snapshot blob"])
def test_mk_l60__disk_tier_docs_match_what_an_in_place_edit_does(tmp_path, snapshot):
    """SERVING.md's "What is not read" says weights changed in place (mtime kept) are not noticed and that each weight
    file's bytes are sampled; the signature hashes every weight file whole. The docs must say what the code does."""
    noticed = _noticed(tmp_path, snapshot)
    doc = _disk_tier_not_read_bullet()
    if snapshot:
        says_unnoticed = bool(re.search(r"snapshot[^.]*edited in place is not noticed", doc))
    else:
        says_unnoticed = bool(re.search(r"changed in place without a new modification time[^.]*not noticed", doc))
    assert says_unnoticed != noticed, (noticed, doc)


def test_mk_l60__disk_tier_docs_do_not_say_weight_files_are_sampled():
    """The weights identity reads every byte of a weight file (an edit in the middle of a 3 MiB file between any
    16 x 64 KiB slices is seen above); the docs must not call it sampled."""
    doc = _disk_tier_not_read_bullet()
    assert "sampled" not in doc.lower(), doc


def test_mk_l60__no_dead_sampling_constants_in_the_disk_tier():
    """state_disk.SAMPLES / SAMPLE say 16 slices of 64 KiB are hashed; nothing uses them."""
    src = text("basal/state_disk.py")
    for name in ("SAMPLES", "SAMPLE"):
        lines = [line for line in src.splitlines() if re.search(rf"\b{name}\b", line)]
        defined_only = bool(lines) and all(re.match(rf"^\s*(SAMPLES, SAMPLE|{name})\s*=", line) for line in lines)
        assert not defined_only, f"{name} is defined and never used"


def test_mk_l60__disk_tier_docs_say_the_start_up_reads_every_weight_file():
    """Hashing every weight file whole costs a read of the whole model at start-up (seconds to minutes for tens of
    GB): SERVING.md's disk-tier section must say so."""
    doc = text("docs/SERVING.md")
    start = doc.index("## The state cache's disk tier")
    end = doc.index("\n## ", start + 10)
    hits = [s for s in sentences(doc[start:end])
            if re.search(r"start(-| )?up|at start|starting", s, re.I)
            and re.search(r"hash|read", s, re.I) and re.search(r"weight|model'?s files", s, re.I)
            and re.search(r"whole|every|all|full", s, re.I)]
    assert hits, "no sentence of the disk-tier section says the start-up reads every weight file"


# -- MK-L61: no unreleased branch names, no import of a module that is not in the tree ---------------------------------

@pytest.mark.parametrize("rel", ["basal/llama_attn.py", "basal/llama_attn_kernels.py", "basal/llama_kernels.py"])
def test_mk_l61__docstrings_and_comments_name_no_unreleased_branch(rel):
    hits = [line.strip() for line in text(rel).splitlines() if re.search(r"release/3\.[1-9]|\b3\.[1-9]\+", line)]
    assert not hits, hits


def test_mk_l61__every_relative_import_names_a_module_in_the_tree():
    """`from . import fp8rows` in llama_kernels.py names a module the package does not hold."""
    pkg = ROOT / "basal"
    missing = []
    for path in sorted(pkg.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            if node.module:
                target = base.joinpath(*node.module.split("."))
                if not (target.with_suffix(".py").exists() or (target / "__init__.py").exists()):
                    missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.module}")
                continue
            init = (base / "__init__.py").read_text(encoding="utf-8") if (base / "__init__.py").exists() else ""
            for alias in node.names:
                if not ((base / f"{alias.name}.py").exists() or (base / alias.name / "__init__.py").exists()
                        or re.search(rf"\b{alias.name}\b", init)):
                    missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {alias.name}")
    assert not missing, missing


# -- MK-L62: llama_graph's docstring and its pass 2 --------------------------------------------------------------------

def test_mk_l62__llama_graph_docstring_does_not_deny_the_concatenation_pass_2_does():
    """The module docstring claims zero transpose copies and a Pass 2 without KV concat; pass 2 concatenates the root
    K/V (a transposed view of the prefix) in every layer."""
    src = text("basal/llama_graph.py")
    doc = flat(module_doc("basal/llama_graph.py"))
    body = src.replace(ast.get_docstring(ast.parse(src), clean=False), "", 1)
    concatenates = bool(re.search(r"torch\.cat\(\[\s*pk\.transpose", body))
    if concatenates:
        assert "zero transpose copies" not in doc, doc
        assert not re.search(r"without KV concat", doc), doc


# -- MK-L63: the --state-cache-bits values of the CLI and of the engine ------------------------------------------------

_FOUR = r"(?<![\d.~/])4(?![\d.\-])"  # the bit depth 4, not a digit of another number


def test_mk_l63__state_cache_text_names_only_16_and_8_as_basal_serves_choices():
    """basal-serve offers --state-cache-bits 16 and 8 (4-bit states failed its accuracy check); StateCache keeps 4 for
    library callers. The finding: its docstring and its error named --state-cache-bits 4 as a command-line value."""
    from basal.engine import StateCache
    with pytest.raises(ValueError) as e:
        StateCache(1 << 20, bits=3)
    msg = str(e.value)
    for clause in re.findall(r"--state-cache-bits[^()]*", msg):
        assert not re.search(_FOUR, clause), f"the error offers --state-cache-bits 4: {msg}"
    doc = flat(StateCache.__doc__)
    assert re.search(r"--state-cache-bits\s+16\s+or\s+8", doc), "the docstring does not name basal-serve's 16 or 8"
    bad = [x for x in sentences(doc) if re.search(_FOUR, x) and not re.search(r"library|does not offer|not offered", x)]
    assert not bad, bad


def test_mk_l63__whats_new_does_not_offer_state_cache_bits_4_on_the_command_line():
    """The 3.0.5 notes must not offer `--state-cache-bits 4`: basal-serve takes 16 or 8."""
    notes = text("docs/WHATS_NEW.md")
    current = notes[:notes.index("\n# What is new in basal", 1)]
    hits = [line for line in current.splitlines()
            if re.search(r"--state-cache-bits\s*(?:`?\s*(?:\d+`?\s*(?:,|or|/)\s*`?)*)4\b", line)]
    assert not hits, hits


# -- MK-L64: the clients' Capabilities and what the server returns -----------------------------------------------------

def _capability_keys():
    from basal.server import capabilities_payload
    from tests.test_server import FakeServer
    return sorted(capabilities_payload(FakeServer([0.5, 0.5]), "fast"))


def test_mk_l64__typescript_capabilities_declares_every_field_the_server_returns():
    """GET /v1/capabilities returns "state_cache"; the TypeScript Capabilities interface must declare it (the index
    signature alone types it unknown), with its budget readable as a number."""
    from mk_minor_ts import typecheck
    keys = _capability_keys()
    assert "state_cache" in keys
    checks = "\n".join(f'const k_{k}: Declared = "{k}";' for k in keys)
    ok, out = typecheck(f"""
import type {{ Capabilities }} from "SRC/types.js";
type Declared = keyof {{ [K in keyof Capabilities as string extends K ? never : K]: 0 }};
{checks}
export function budget(c: Capabilities): number | undefined {{
  const disk: number | undefined = c.state_cache?.disk?.budget_bytes;
  return disk ?? c.state_cache?.budget_bytes;
}}
""")
    assert ok, out


def test_mk_l64__python_capabilities_docstring_names_every_field_the_server_returns():
    from basal_sdk.client import Basal
    doc = Basal.capabilities.__doc__
    missing = [k for k in _capability_keys() if f'"{k}"' not in doc]
    assert not missing, missing


# -- MK-L65: request_sha256 of a task request ---------------------------------------------------------------------------

def test_mk_l65__request_sha256_of_a_task_request_is_what_the_docs_say():
    """SERVING.md: `request_sha256` is the sha256 of the request's state and questions. For a task question the
    server logs the hash of the body it expanded the task into, not of what was sent. Either the logged hash is the
    sent request's, or the docs say a task request is keyed by its expanded decisions."""
    from basal.server import Server
    from tests.test_server import FakeServer
    srv = FakeServer([0.6, 0.4])
    srv.log = io.StringIO()
    sent = {"state": "Order 1240 arrived damaged.", "questions": {
        "t": {"type": "classify", "instructions": "What is it about?", "labels": {"a": "Damage", "b": "Billing"}}}}
    asyncio.run(srv._run(json.loads(json.dumps(sent))))
    lines = [json.loads(x) for x in srv.log.getvalue().splitlines() if x.strip()]
    assert len(lines) == 1, lines
    if lines[0]["request_sha256"] == Server.request_sha256(sent):
        return
    doc = text("docs/SERVING.md")
    start = doc.index("`--log-decisions file.jsonl`")
    bullet = doc[start:doc.index("\n- `", start)]
    said = [s for s in sentences(bullet) if "request_sha256" in s and re.search(r"\btask", s)
            and re.search(r"expand|decisions it is answered|as answered|not of the request|not what", s)]
    assert said, "the logged request_sha256 of a task request is not the sent request's, and SERVING.md does not say so"


# -- MK-L66: basal-finetune and task questions --------------------------------------------------------------------------

def test_mk_l66__task_questions_are_counted_as_skipped_or_the_docstring_does_not_say_so(tmp_path):
    """basal-finetune's docstring: "multi questions and task types are skipped (counted)". A line holding only task
    questions is in neither the training nor the held-out part, and appears in no count."""
    from basal import finetune
    lines = [{"state": f"Ticket {i}: the parcel arrived damaged.", "group": f"g{i}", "questions": {
        "q": {"type": "choice", "instructions": "What next?", "criteria": {"r": "Refund", "w": "Wait"}, "gold": "r"}}}
        for i in range(6)]
    lines += [{"state": f"Ticket {i}: I was charged twice.", "group": f"t{i}", "questions": {
        "t": {"type": "classify", "instructions": "Topic?", "labels": {"d": "Damage", "b": "Billing"}, "gold": "b"}}}
        for i in range(6, 9)]
    path = tmp_path / "labelled.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    train, held, skipped = finetune.split(path, holdout=0.0, seed=0)
    counted = sum(v for k, v in skipped.items() if k != "multi")
    doc = flat(module_doc("basal/finetune.py"))
    claim = [s for s in sentences(doc) if re.search(r"task", s) and "(counted)" in s]
    assert counted >= 3 or not claim, (skipped, claim)


# -- MK-L67: MLX Metal docstrings and the paths serving takes -----------------------------------------------------------

QUALIFIED = (r"experimental|not reached|never reached|unreachable|not served|unused|above|longer than|beyond|over \d"
             r"|direct callers|serving never|never sen[dt]s?")


def test_mk_l67__packed_docstring_does_not_promise_a_zero_dense_mask_serving_never_gets():
    """MLXBackend._packed says groups are packed "with zero padding and zero dense mask under --mlx-forward metal";
    a group up to STEEL_FLAT_TOKENS (every group serving packs) goes through MLX's attention with a dense mask."""
    doc, src = function_source("basal/engine.py", "MLXBackend", "_packed")
    if "STEEL_FLAT_TOKENS" in src:
        bad = [s for s in sentences(doc) if "zero dense mask" in s and not re.search(QUALIFIED, s)]
        assert not bad, bad


def test_mk_l67__mlx_metal_docstring_does_not_list_the_hybrid_path_as_served():
    """mlx_metal's docstring lists "single-group hybrid Steel+Metal SOAM" among the forward's paths; serving never
    reaches it (a packed group stays under STEEL_FLAT_TOKENS)."""
    src = text("basal/mlx_metal.py")
    doc = flat(module_doc("basal/mlx_metal.py"))
    if "use_hybrid" in src or "suffix_soam_attn" in src:
        bad = [s for s in sentences(doc) if re.search(r"hybrid", s, re.I) and not re.search(QUALIFIED, s)]
        assert not bad, bad


# -- MK-L68: packaging metadata -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rel", ["pyproject.toml", "clients/python/pyproject.toml"])
def test_mk_l68__python_packages_have_classifiers_and_keywords(rel):
    project = toml(rel)
    missing = [k for k in ("classifiers", "keywords") if not project.get(k)]
    assert not missing, missing


def test_mk_l68__npm_package_has_keywords():
    assert json.loads(text("clients/typescript/package.json")).get("keywords")


@pytest.mark.parametrize("rel", ["pyproject.toml", "clients/python/pyproject.toml", "clients/typescript/package.json"])
def test_mk_l68__packages_name_their_authors(rel):
    if rel.endswith(".json"):
        pkg = json.loads(text(rel))
        assert pkg.get("author") or pkg.get("contributors")
    else:
        assert toml(rel).get("authors")


def _ci_node_majors():
    """The Node majors the workflows run: every node-version value, and a matrix's node list."""
    majors = set()
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        for m in re.finditer(r"node-version:\s*(\[[^\]]*\]|\S+)", wf.read_text(encoding="utf-8")):
            majors |= {int(v.split(".")[0]) for v in re.findall(r"\d+(?:\.\d+)*", m.group(1))}
        for job in (yaml_of(wf).get("jobs") or {}).values():
            for v in ((job.get("strategy") or {}).get("matrix") or {}).get("node", []) or []:
                majors.add(int(str(v).split(".")[0]))
    return majors


def test_mk_l68__the_lowest_node_the_package_takes_is_one_ci_runs():
    """engines: node >=18.17, but CI runs Node 22 only (and Node 18 is past its end of life)."""
    engines = json.loads(text("clients/typescript/package.json"))["engines"]["node"]
    low = int(re.search(r">=?\s*v?(\d+)", engines).group(1))
    assert low in _ci_node_majors(), (engines, sorted(_ci_node_majors()))


def test_mk_l68__typescript_version_the_declarations_need_is_documented():
    """The shipped .d.ts needs TypeScript 5.0 or newer: the package's README (or a peer dependency) must say so."""
    pkg = json.loads(text("clients/typescript/package.json"))
    peer = (pkg.get("peerDependencies") or {}).get("typescript")
    readme = flat(text("clients/typescript/README.md"))
    assert peer or re.search(r"TypeScript\s*(>=|≥|\d|version|[^.]{0,40}\b5(\.\d+)?\b)", readme), \
        "no TypeScript version documented"


# -- MK-L69: the release workflow's credentials ------------------------------------------------------------------------

def _release():
    return yaml_of(ROOT / ".github" / "workflows" / "release.yml")


def test_mk_l69__npm_publishes_with_trusted_publishing():
    """PyPI publishes with OIDC trusted publishing; npm used the long-lived NPM_TOKEN secret. Decided: npm trusted
    publishing (OIDC), with the token kept only as npm's fallback until the first publish without it. Trusted
    publishing needs the job's id-token and npm 11.5.1 or later (Node 22 ships npm 10)."""
    job = _release()["jobs"]["npm"]
    assert (job.get("permissions") or {}).get("id-token") == "write"
    runs = " ".join(str(step.get("run", "")) for step in job.get("steps", []))
    m = re.search(r"npm (?:install|i) -g npm@(\d+)\.(\d+)\.(\d+)", runs)
    assert m and tuple(map(int, m.groups())) >= (11, 5, 1), "the npm job does not install npm 11.5.1 or later"
    assert "npm publish" in runs


def test_mk_l69__packages_write_only_in_a_job_that_runs_for_an_upload():
    """The image job held `packages: write` on dry runs and on pull_request; a job holding it must run only for an
    upload (its `if:` requires the check job's upload output)."""
    bad = []
    for name, job in _release()["jobs"].items():
        if (job.get("permissions") or {}).get("packages") == "write":
            cond = str(job.get("if", ""))
            if not re.search(r"upload\s*==\s*'true'", cond):
                bad.append(name)
    assert not bad, bad
