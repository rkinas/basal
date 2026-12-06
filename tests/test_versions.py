"""One version everywhere: the package, the Python client (basal-sdk), the Claude Code plugin and the TypeScript client
are released together, so a release that bumps basal/__init__.py and pyproject.toml must bump the others too (they
lagged at 2.5.0 in 2.5.3, and the plugin's marketplace entry until 3.0.5). basal-engine requires basal-sdk at exactly its own version, and in this tree nothing else
checks that pin: uv takes the workspace member clients/python whatever its version, while an install from PyPI would
look for basal-sdk of the pinned one."""
import json
import re
from pathlib import Path

import basal_sdk
import pytest
import yaml
from basal import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_every_manifest_has_the_package_version():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject = re.search(r'^version = "([^"]+)"$', text, re.M)[1]
    pin = re.findall(r'^  "basal-sdk==([^"]+)",$', text, re.M)
    sdk = re.search(r'^version = "([^"]+)"', (ROOT / "clients" / "python" / "pyproject.toml").read_text(encoding="utf-8"),
                    re.M)[1]
    uvlock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    locked = dict(re.findall(r'^name = "(basal-engine|basal-sdk)"\nversion = "([^"]+)"$', uvlock, re.M))
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]
    market = [e["version"] for e in json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
              ["plugins"] if e["name"] == "basal"]
    ts = ROOT / "clients" / "typescript"
    package = json.loads((ts / "package.json").read_text(encoding="utf-8"))["version"]
    lock = json.loads((ts / "package-lock.json").read_text(encoding="utf-8"))
    found = {"pyproject.toml": pyproject, "pyproject.toml (basal-sdk==)": pin[0] if len(pin) == 1 else pin,
             "clients/python/pyproject.toml": sdk, "clients/python/basal_sdk/__init__.py": basal_sdk.__version__,
             "uv.lock (basal-engine)": locked.get("basal-engine"), "uv.lock (basal-sdk)": locked.get("basal-sdk"),
             ".claude-plugin/plugin.json": plugin, ".claude-plugin/marketplace.json": market[0] if len(market) == 1 else market,
             "clients/typescript/package.json": package,
             "clients/typescript/package-lock.json": lock["version"],
             "clients/typescript/package-lock.json (packages)": lock["packages"][""]["version"]}
    assert {k: v for k, v in found.items() if v != __version__} == {}, f"basal {__version__}"


def released_name(version, name):
    """The distribution name of a release's own archive: basal up to 2.x, pyproject.toml's (basal-engine) from 3.0.0.
    A requirement must give the name the archive has (uv and pip refuse another)."""
    return "basal" if int(version.split(".")[0]) < 3 else name


def test_the_container_image_installs_this_release():
    """The Dockerfile installs this release from its archive, under that archive's own name, with the image's extras:
    the release script moves the tag with the install lines of the docs, and at 3.0.0 the name with it."""
    name = re.search(r'^name = "([^"]+)"$', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    assert name == "basal-engine"
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    url = r"https://github\.com/rkinas/basal/archive/refs/tags/v([^\"/]+)\.tar\.gz"
    assert re.findall(rf'^ARG BASAL="([\w.-]+)\[([\w,]+)\] @ {url}"$', docker, re.M) == [
        (released_name(__version__, name), "fp8,media", __version__)]


def test_the_container_image_installs_this_release_s_client_from_its_archive():
    """From 3.0.0 basal-engine requires basal-sdk at its own version: the image installs it from the same archive
    (clients/python) in the same uv pip install, not from PyPI, so a release's image never waits for the upload of
    basal-sdk (an archive install ignores the workspace's sources). Up to 2.x there is no basal-sdk: the ARG is
    empty. The release script moves it with the tag."""
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    sdk = ("" if int(__version__.split(".")[0]) < 3 else "basal-sdk @ https://github.com/rkinas/basal/archive/refs/"
           f"tags/v{__version__}.tar.gz#subdirectory=clients/python")
    assert re.findall(r'^ARG BASAL_SDK="([^"]*)"$', docker, re.M) == [sdk]
    assert '${BASAL_SDK:+"$BASAL_SDK"} "$BASAL"' in docker  # (installed together; nothing when empty)


def test_a_release_s_archive_is_named_as_it_was_built():
    assert released_name("2.8.0", "basal-engine") == "basal" and released_name("3.0.0", "basal-engine") == "basal-engine"
    assert released_name("3.1.2", "basal-engine") == "basal-engine"


def test_the_container_image_s_flags_are_this_release_s():
    """Every flag of the Dockerfile's ENTRYPOINT and CMD is one this tree's basal-serve takes, with a value it accepts.
    On the release commit the image installs this tree's version (test above), so a flag the parser refuses would make
    every start of the release's image fail ("unrecognized arguments"). In 3.0 the ENTRYPOINT gained --stall-exit
    while the ARG still installed 2.8.0, which has no such flag."""
    import contextlib
    import io

    import pytest

    from basal.server import parser
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entry = json.loads(re.search(r"^ENTRYPOINT (\[.*\])$", docker, re.M)[1])
    cmd = json.loads(re.search(r"^CMD (\[.*\])$", docker, re.M)[1])
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert entry[0] == "basal-serve" and re.search(r'^basal-serve = "basal\.server:main"$', pyproject, re.M)
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            a = parser().parse_args(entry[1:] + cmd)  # (basal.server.main parses its arguments with this parser)
    except SystemExit:
        pytest.fail(f"basal-serve refuses the image's arguments {entry[1:] + cmd}: {err.getvalue().strip()}")
    assert (a.host, a.port, a.prepared, a.stall_exit) == ("0.0.0.0", 8000, "auto", "on")


def test_the_docs_pull_the_image_the_release_workflow_pushes():
    """From 3.0.0 the release workflow pushes ghcr.io/rkinas/basal-serve:<version>, so INSTALL.md pulls that tag and no
    doc or fragment says that no image is published (INSTALL.md and a 3.0 fragment did, while README, UPGRADING and
    another fragment named the image). Before 3.0.0 the docs pull 3.0.0, the first published image; on a release
    commit they pull its own (the release script moves the tag)."""
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert re.search(r"^ +IMAGE: ghcr\.io/rkinas/basal-serve$", workflow, re.M)
    docs = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "docs" / "changes").glob("*.md"))]
    said = [p.name for p in docs if p.name != "WHATS_NEW.md" and "No image is published" in p.read_text(encoding="utf-8")]
    assert said == []
    install = (ROOT / "docs" / "INSTALL.md").read_text(encoding="utf-8")
    want = __version__ if int(__version__.split(".")[0]) >= 3 else "3.0.0"
    assert set(re.findall(r"ghcr\.io/rkinas/basal-serve:([0-9][\w.]*)", install)) == {want}
    assert f"docker pull ghcr.io/rkinas/basal-serve:{want}\n" in install


def test_the_clients_ship_the_repository_s_license_and_notice():
    """basal-sdk and basal-client are packed from their own directories, so each holds copies of the repository's
    LICENSE and NOTICE (Apache-2.0 asks that the license go with the work): basal-sdk's wheel and sdist take them
    (license-files), and npm packs them (files). A change to NOTICE is copied to both."""
    for client in ("python", "typescript"):
        for name in ("LICENSE", "NOTICE"):
            copy = ROOT / "clients" / client / name
            assert copy.read_bytes() == (ROOT / name).read_bytes(), f"clients/{client}/{name} differs from {name}"
    sdk = (ROOT / "clients" / "python" / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^license-files = \["LICENSE", "NOTICE"\]', sdk, re.M)
    files = json.loads((ROOT / "clients" / "typescript" / "package.json").read_text(encoding="utf-8"))["files"]
    assert {"LICENSE", "NOTICE"} <= set(files)


def test_the_python_client_s_wheel_says_it_has_type_hints(tmp_path):
    """basal-sdk shipped no py.typed (PEP 561), so type checkers ignored its hints: the wheel built from
    clients/python holds basal_sdk/py.typed."""
    import shutil
    import subprocess
    import sys
    import zipfile
    src = tmp_path / "src"
    shutil.copytree(ROOT / "clients" / "python", src, ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__",
                                                                                   "tests"))
    r = subprocess.run([sys.executable, "-c", f"import setuptools.build_meta as b; print(b.build_wheel({str(tmp_path)!r}))"],
                       cwd=src, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    with zipfile.ZipFile(tmp_path / r.stdout.strip().splitlines()[-1]) as z:
        assert "basal_sdk/py.typed" in z.namelist()


def test_npm_pack_builds_the_typescript_client_first():
    """basal-client's package is its dist/ folder, which is not in the repository: npm pack and npm publish build it
    first (prepack), so a package packed from a fresh clone is not empty (the release workflow builds it too)."""
    package = json.loads((ROOT / "clients" / "typescript" / "package.json").read_text(encoding="utf-8"))
    assert package["scripts"]["prepack"] == "npm run build" and "dist" in package["files"]


def test_the_typescript_client_s_node_floor_is_the_one_ci_runs():
    """package.json's engines floor (Node >= 18.17) is a claim CI checks: the test-typescript job runs the client's
    edge checks on exactly that Node, and the README names it, with the TypeScript its types need."""
    package = json.loads((ROOT / "clients" / "typescript" / "package.json").read_text(encoding="utf-8"))
    floor = re.fullmatch(r">=(\d+\.\d+)", package["engines"]["node"])[1]
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = ci[ci.index("\n  test-typescript:"):]
    job = job[:job.find("\n  test-", 1) if job.find("\n  test-", 1) > 0 else len(job)]
    m = re.search(r'node-version: "(\d+\.\d+)\.0"\n\s+- run: node --version && node test/edge_smoke\.mjs', job)
    assert m and m[1] == floor, (floor, m and m[1])
    readme = (ROOT / "clients" / "typescript" / "README.md").read_text(encoding="utf-8")
    assert f"Node >= {floor}" in readme and "TypeScript 5.0 or newer" in readme


def test_only_the_release_s_upload_holds_the_package_write_token():
    """release.yml builds and checks the image in one of two jobs with the same steps: image, read-only, when nothing
    uploads (a pull request, a dry run), and image-publish, which alone holds packages: write and logs in and pushes,
    when the release uploads. The two conditions are complementary, so the image is built once on every run."""
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))["jobs"]
    check, publish = jobs["image"], jobs["image-publish"]
    assert check["if"] == "needs.check.outputs.upload != 'true'" and check["permissions"] == {"contents": "read"}
    assert "environment" not in check
    assert publish["if"] == "needs.check.outputs.upload == 'true'" and publish["environment"] == "pypi"
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert {k: v for k, v in check.items() if k not in ("if", "permissions")} == {
        k: v for k, v in publish.items() if k not in ("if", "permissions", "environment", "steps")} | {
        "steps": publish["steps"][:len(check["steps"])]}
    pushed = publish["steps"][len(check["steps"]):]
    assert [s.get("uses", "").split("@")[0] for s in pushed] == ["docker/login-action", ""]
    assert 'docker push "$IMAGE:$VERSION"' in pushed[1]["run"]
    assert not any("docker push" in s.get("run", "") or "login" in s.get("uses", "") for s in check["steps"])
    assert [n for n, j in jobs.items() if "packages" in j.get("permissions", {})] == ["image-publish"]


def test_the_release_publishes_only_a_checked_tag_on_main():
    """release.yml's check job, which every upload job needs: an upload's commit must be on main (the whole history is
    fetched for the check), a final tag's release text must be final (check_release_text.py), and the whole CPU suite
    runs on the tagged commit, not two test files."""
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))["jobs"]
    steps = jobs["check"]["steps"]
    on_main = [s for s in steps if 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main' in s.get("run", "")]
    assert len(on_main) == 1 and on_main[0]["if"] == "steps.v.outputs.upload == 'true'"
    assert steps[0]["uses"].startswith("actions/checkout@") and steps[0]["with"]["fetch-depth"] == 0
    text = [s for s in steps if "scripts/check_release_text.py" in s.get("run", "")]
    assert len(text) == 1 and text[0]["if"] == "github.ref_type == 'tag' && steps.v.outputs.prerelease == 'false'"
    suite = [s["run"] for s in steps if re.match(r"uv run --no-sync pytest\b", s.get("run", ""))]
    assert len(suite) == 1 and not re.search(r"\btests/\S+\.py\b", suite[0]), suite  # (no file list: the whole suite)
    uploads = [n for n, j in jobs.items() if "needs.check.outputs.upload == 'true'" in str(j.get("if", ""))]
    assert {"pypi", "npm"} <= set(uploads)
    for name in uploads:
        needs = jobs[name]["needs"]
        assert "check" in ([needs] if isinstance(needs, str) else needs), name



def test_npm_publishes_by_trusted_publishing_with_the_token_as_its_fallback():
    """release.yml's npm job: trusted publishing (OIDC) needs npm 11.5.1 or later on Node 22.14 or later, and Node 22
    ships npm 10, so the job installs an exact npm after setup-node and before it publishes. It keeps id-token: write
    (the OIDC token), the pypi environment (the trusted publisher names it), --provenance, and the NPM_TOKEN secret as
    NODE_AUTH_TOKEN, which npm falls back to while no trusted publisher is set up on npmjs.com."""
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))["jobs"]
    npm = jobs["npm"]
    assert npm["permissions"] == {"id-token": "write"} and npm["environment"]["name"] == "pypi"
    steps = npm["steps"]
    setup = [i for i, s in enumerate(steps) if s.get("uses", "").startswith("actions/setup-node@")]
    pin = [(i, m) for i, s in enumerate(steps) if (m := re.fullmatch(r"npm install -g npm@(\d+)\.(\d+)\.(\d+)",
                                                                     s.get("run", "")))]
    publish = [i for i, s in enumerate(steps) if "npm publish " in s.get("run", "")]
    assert len(setup) == len(pin) == len(publish) == 1, (setup, pin, publish)
    assert setup[0] < pin[0][0] < publish[0]
    assert tuple(int(x) for x in pin[0][1].groups()) >= (11, 5, 1)
    assert steps[setup[0]]["with"]["node-version"] == "22"  # (the latest 22.x: 22.14 or later)
    run = steps[publish[0]]
    assert "--provenance" in run["run"] and run["env"]["NODE_AUTH_TOKEN"] == "${{ secrets.NPM_TOKEN }}"


def _docker_constraints():
    import importlib.util
    spec = importlib.util.spec_from_file_location("docker_constraints", ROOT / "scripts" / "docker_constraints.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_image_installs_basal_with_the_lock_s_versions():
    """The Dockerfile installs basal-engine and basal-sdk with docker/constraints.txt as constraints: uv.lock's versions
    of their dependencies, so a tag's image runs what CI tested, apart from torch, torchvision, triton and the nvidia-*
    and cuda-* libraries, which the image installs from the CUDA 12.8 index and the file leaves out. Both builds read the
    committed file: build-release-image.sh puts it in its context, and .dockerignore lets a build of the repository
    (docker build https://github.com/rkinas/basal.git) see it; image.yml builds the image when it changes."""
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r'uv pip install --constraints /run/basal-input/docker/constraints\.txt \\\n\s+'
                     r'flash-linear-attention==\S+ \$\{BASAL_SDK:\+"\$BASAL_SDK"\} "\$BASAL"', docker)
    script = (ROOT / ".github" / "scripts" / "build-release-image.sh").read_text(encoding="utf-8")
    assert 'git show HEAD:docker/constraints.txt > "$context/docker/constraints.txt"' in script
    assert "!docker/constraints.txt" in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    image = yaml.safe_load((ROOT / ".github" / "workflows" / "image.yml").read_text(encoding="utf-8"))
    assert "docker/constraints.txt" in image[True]["pull_request"]["paths"]  # (YAML 1.1 reads `on` as true)
    lines = (ROOT / "docker" / "constraints.txt").read_text(encoding="utf-8").splitlines()
    names = {re.match(r"[A-Za-z0-9._-]+", ln)[0].lower() for ln in lines if ln and not ln.startswith("#")}
    assert {"transformers", "torchao", "pillow"} <= names
    own = {n for n in names if n in ("torch", "torchvision", "triton") or n.startswith(("nvidia-", "cuda-"))}
    assert not own, own


def test_the_image_s_constraints_are_the_lock_s_export():
    """docker/constraints.txt is uv.lock's export for the image (scripts/docker_constraints.py: uv export --locked
    --extra fp8 --extra media --no-emit-workspace --no-hashes, less the image's own CUDA packages). When uv.lock moves,
    regenerate it: python scripts/docker_constraints.py"""
    import shutil
    if shutil.which("uv") is None:
        pytest.skip("uv is not on PATH")
    fresh = _docker_constraints().render()
    assert (ROOT / "docker" / "constraints.txt").read_text(encoding="utf-8") == fresh, (
        "docker/constraints.txt is not uv.lock's export: run python scripts/docker_constraints.py")

def test_the_image_installs_the_measured_torch_within_the_package_s_range():
    """The image pins torch (and torchvision) to the version the release was measured on, from the CUDA 12.8 index,
    before basal, and checks after basal's install that nothing replaced it; that version is inside the range the
    package itself accepts (pyproject.toml). transformers is pinned exactly in the package. Deliberate, so the image
    serves what was measured whatever PyPI's newest torch is."""
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    torch, vision = re.search(r"uv pip install torch==(\d+\.\d+\.\d+) torchvision==(\d+\.\d+\.\d+) --index-url "
                              r"https://download\.pytorch\.org/whl/cu128", docker).groups()
    assert docker.index(f"torch=={torch}") < docker.index('"$BASAL"')
    assert f"assert v == ('{torch}+cu128', '{vision}+cu128')" in docker
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lo, hi = re.search(r'^  "torch>=(\d+\.\d+),<(\d+\.\d+)",', pyproject, re.M).groups()
    as_tuple = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
    assert as_tuple(lo) <= as_tuple(torch)[:2] < as_tuple(hi)
    assert re.search(r'^  "transformers==\d+\.\d+\.\d+",', pyproject, re.M)


def test_the_packages_carry_keywords_and_classifiers():
    """basal-engine and basal-sdk carry keywords and classifiers on PyPI (the Python versions from requires-python's
    floor, CI's 3.10 and 3.13 among them; no license classifier, which PEP 639 forbids next to the SPDX expression),
    and basal-client keywords on npm."""
    for path in (ROOT / "pyproject.toml", ROOT / "clients" / "python" / "pyproject.toml"):
        text = path.read_text(encoding="utf-8")
        project = text[text.index("[project]"):]
        project = project[:project.index("\n[", 1)]
        assert re.search(r'^keywords = \["[^"]+"(, "[^"]+")*\]$', project, re.M), path
        classifiers = re.findall(r'^  "([^"]+)",$', project[project.index("classifiers = ["):], re.M)
        assert classifiers and not any(c.startswith("License ::") for c in classifiers), path
        floor = re.search(r'^requires-python = ">=(3\.\d+)"$', project, re.M)[1]
        python = r"Programming Language :: Python :: (3\.\d+)"
        versions = {re.fullmatch(python, c)[1] for c in classifiers if re.fullmatch(python, c)}
        assert {floor, "3.10", "3.13"} <= versions, (path, versions)
    package = json.loads((ROOT / "clients" / "typescript" / "package.json").read_text(encoding="utf-8"))
    assert package["keywords"] and all(isinstance(k, str) and k for k in package["keywords"])


def test_ci_runs_the_suite_on_the_torch_floor_the_image_installs():
    """pyproject.toml accepts torch from 2.11 and the image installs 2.11.0, while test-linux runs uv.lock's torch only.
    A CI job runs the whole CPU suite on that floor: the CPU build of the image's torch, on the image's Python, with
    uv.lock's other versions, and checks before the suite that no later install replaced it."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    floor = re.search(r'^  "torch>=(\d+\.\d+),', pyproject, re.M)[1]
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    image = re.search(r"uv pip install torch==(\d+\.\d+\.\d+) ", docker)[1]
    image_python = re.search(r"uv venv --python (3\.\d+) ", docker)[1]
    assert image == f"{floor}.0", (floor, image)
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]["test-torch-floor"]
    steps = job["steps"]
    setup = next(s for s in steps if str(s.get("uses", "")).startswith("astral-sh/setup-uv@"))
    assert setup["with"]["python-version"] == image_python
    runs = [str(s.get("run", "")) for s in steps]
    at = lambda needle: next(i for i, r in enumerate(runs) if needle in r)  # noqa: E731
    install = at(f"uv pip install torch=={image} ")
    assert "--index-url https://download.pytorch.org/whl/cpu" in runs[install]
    assert at("uv export --locked --extra test") < install < at("uv pip install -r deps.txt") < at("pytest")
    assert at("uv pip install -r deps.txt") < at(f"assert v == '{image}+cpu'") < at("pytest")
    assert "torch==" in runs[at("deps.txt")]  # (the grep that leaves uv.lock's torch out of the other versions)


def test_the_install_guide_names_the_locked_vllm():
    """docs/INSTALL.md said vLLM 0.31 while uv.lock held vLLM 0.30.0; the GPU runs used vLLM 0.31.0, which uv.lock now
    holds. Every vLLM version the install guide names is uv.lock's."""
    lock = re.search(r'^name = "vllm"\nversion = "(\d+\.\d+)\.', (ROOT / "uv.lock").read_text(encoding="utf-8"), re.M)[1]
    named = set(re.findall(r"vLLM (\d+\.\d+)", (ROOT / "docs" / "INSTALL.md").read_text(encoding="utf-8")))
    assert named == {lock}, (named, lock)


def test_the_install_guide_names_the_exact_transformers_pin_and_an_environment_of_its_own():
    """transformers is pinned exactly (pyproject.toml), so basal-engine cannot share an environment with a package that
    needs another transformers. The install guide names the pin and says to install basal-engine in a fresh
    environment."""
    pin = re.search(r'^  "transformers==(\d+\.\d+\.\d+)",', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    install = (ROOT / "docs" / "INSTALL.md").read_text(encoding="utf-8")
    item = next((p for p in install.split("\n- ") if f"`transformers=={pin}`" in p), "")
    assert re.search(r"\bfresh environment\b", " ".join(item.split())), item[:200]


def test_the_three_packages_name_the_author_of_notice_without_an_email():
    """basal-engine, basal-sdk and basal-client name their author as NOTICE does, with the name only (no e-mail
    address in the metadata PyPI and npm publish)."""
    name = re.search(r"^Copyright \d{4} (.+)$", (ROOT / "NOTICE").read_text(encoding="utf-8"), re.M)[1].strip()
    assert name == "Remigiusz Kinas"
    for path in (ROOT / "pyproject.toml", ROOT / "clients" / "python" / "pyproject.toml"):
        text = path.read_text(encoding="utf-8")
        project = text[text.index("[project]"):]
        project = project[:project.index("\n[", 1)]
        authors = re.findall(r"^authors = (.+?)(?:\s+#.*)?$", project, re.M)
        assert authors == [f'[{{name = "{name}"}}]'], (path, authors)
        assert "email" not in project and "maintainers" not in project, path
    package = json.loads((ROOT / "clients" / "typescript" / "package.json").read_text(encoding="utf-8"))
    assert package["author"] == name
    assert not {"contributors", "maintainers"} & set(package) and "@" not in json.dumps(package.get("author"))


def test_the_security_policy_names_private_reporting_and_no_email_address():
    """SECURITY.md (the repository's security policy): the Security tab's private report is the contact, never an
    e-mail address; the README, CONTRIBUTING and the release workflow's by-hand check point to it."""
    policy = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "https://github.com/rkinas/basal/security/advisories/new" in policy
    assert "Report a vulnerability" in policy and "public issue" in policy
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+|mailto:", policy, re.I)
    assert "3.0.x" in policy  # (the supported line)
    assert "SECURITY.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(SECURITY.md)" in (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "Private vulnerability reporting is on (Settings → Code security)" in release


def test_dependabot_updates_the_actions_and_the_typescript_client_and_uv_lock_for_security_only():
    """.github/dependabot.yml: the workflows' actions (pinned by SHA with a version comment) and the TypeScript client's
    dependencies weekly, each ecosystem in one group; uv.lock with open-pull-requests-limit 0, so only security updates
    (their own limit) open pull requests. The release workflow lists the by-hand check that security updates are on."""
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    assert config["version"] == 2
    updates = {u["package-ecosystem"]: u for u in config["updates"]}
    assert set(updates) == {"github-actions", "npm", "uv"} and len(config["updates"]) == 3
    assert updates["github-actions"]["directory"] == "/" and updates["uv"]["directory"] == "/"
    assert updates["npm"]["directory"] == "/clients/typescript"
    assert (ROOT / "clients" / "typescript" / "package-lock.json").is_file() and (ROOT / "uv.lock").is_file()
    for name in ("github-actions", "npm"):
        u = updates[name]
        assert u["schedule"]["interval"] == "weekly" and "open-pull-requests-limit" not in u, name
        assert [g["patterns"] for g in u["groups"].values()] == [["*"]], name
    assert updates["uv"]["open-pull-requests-limit"] == 0
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "Dependabot security updates are on (Settings → Code security)" in release
