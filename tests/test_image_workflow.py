""".github/workflows/image.yml, the pull-request check of the container image. Its step "the image's basal-serve takes
the image's arguments" fails the job when the image's basal-serve refuses the Dockerfile's ENTRYPOINT and CMD: the
image installs this checkout (.github/scripts/build-release-image.sh), so there is no older release to excuse, and a
warning let the next step's --help pass. The step runs here as the runner runs it (bash -eo pipefail), with a docker
that answers `inspect` with fixture arguments and runs `run ... python -c` in this tree. The workflow builds the image
(about 45 minutes) only when a file that builds it changes; a change to basal-serve's source is checked on every pull
request by tests/test_image_args.py, on the CPU, which the workflow names."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "image.yml"
SCRIPT = ROOT / ".github" / "scripts" / "build-release-image.sh"
STEP = "the image's basal-serve takes the image's arguments"

FAKE_DOCKER = """#!{python}
import os, sys
a = sys.argv[1:]
if a[0] == "inspect":  # docker inspect -f '{{{{json .Config.Entrypoint}}}}|{{{{json .Config.Cmd}}}}' IMAGE
    print(os.environ["FAKE_IMAGE_ARGS"])
    sys.exit(0)
assert a[0] == "run", a
i = 1
while a[i].startswith("-"):  # --rm, --entrypoint python, -e NAME=VALUE
    i += 2 if a[i] in ("--entrypoint", "-e") else 1
os.execv(sys.executable, [sys.executable] + a[i + 1:])  # the image's python: this tree's
"""


def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def image_args():
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    entry = json.loads(re.search(r"^ENTRYPOINT (\[.*\])$", docker, re.M)[1])
    cmd = json.loads(re.search(r"^CMD (\[.*\])$", docker, re.M)[1])
    return entry, cmd


def run_step(tmp_path, entry, cmd):
    """The step's script in bash -eo pipefail (GitHub's shell for `run:` on Linux) -> CompletedProcess."""
    (step,) = [s for s in workflow()["jobs"]["build"]["steps"] if s.get("name") == STEP]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER.format(python=sys.executable), encoding="utf-8")
    docker.chmod(0o755)
    script = tmp_path / "step.sh"
    script.write_text(step["run"], encoding="utf-8")
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": str(ROOT),
           "FAKE_IMAGE_ARGS": f"{json.dumps(entry)}|{json.dumps(cmd)}"}
    return subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)


POSIX = pytest.mark.skipif(os.name == "nt", reason="the step runs in bash with an executable script as docker")


@POSIX
def test_the_image_s_own_arguments_pass(tmp_path):
    entry, cmd = image_args()
    r = run_step(tmp_path, entry, cmd)
    assert r.returncode == 0, r.stderr
    assert "basal-serve takes" in r.stdout


@POSIX
@pytest.mark.parametrize("change", ["a flag basal-serve no longer has", "a value it refuses"])
def test_arguments_the_image_s_basal_serve_refuses_fail_the_job(tmp_path, change):
    """A default flag the installed basal-serve no longer takes (or a value it refuses) fails the step: before, it
    printed a warning and passed."""
    entry, cmd = image_args()
    if change == "a flag basal-serve no longer has":
        entry = [entry[0], "--stall-exit-removed" if "--stall-exit" in entry else "--removed-flag"] + entry[2:]
    else:
        cmd = cmd + ["--mode", "no-such-mode"]
    r = run_step(tmp_path, entry, cmd)
    assert r.returncode != 0, (r.stdout, r.stderr)
    assert "::warning::" not in r.stdout and "basal-serve takes" not in r.stdout
    assert "error:" in r.stderr  # argparse names what it refused


def packed():
    """The paths the build script's engine archive packs (git archive ... HEAD -- PATH...)."""
    text = SCRIPT.read_text(encoding="utf-8").replace("\\\n", " ")
    m = re.search(r'git archive [^\n]*?basal-engine\.tar\.gz"? HEAD -- ([^\n]+)', text)
    assert m, "the build script's engine archive"
    return m[1].split()


def test_the_image_builds_when_a_file_that_builds_it_changes():
    on = workflow().get("on", workflow().get(True))  # (YAML 1.1 reads the key `on` as true)
    paths = on["pull_request"]["paths"]
    files = [p for p in packed() if (ROOT / p).is_file() and p != "README.md"]  # (README.md: the description only)
    assert {"pyproject.toml", "LICENSE", "NOTICE"} <= set(files)
    for wanted in ["Dockerfile", ".dockerignore", ".github/workflows/image.yml", ".github/scripts/build-release-image.sh",
                   "clients/python/pyproject.toml", *files]:
        assert wanted in paths, f"image.yml's pull_request paths miss {wanted}"
    sources = [p for p in packed() if (ROOT / p).is_dir()]
    assert {"basal", "clients/python"} <= set(sources)
    assert [p for p in paths if p.split("/")[0] in sources or p.startswith("clients/python/**")] == []


def test_the_per_pull_request_guard_is_named_and_exists():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "tests/test_image_args.py" in text and (ROOT / "tests" / "test_image_args.py").is_file()
