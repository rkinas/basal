"""One version everywhere: the package, the Claude Code plugin and the TypeScript client are released together, so a
release that bumps basal/__init__.py and pyproject.toml must bump the others too (they lagged at 2.5.0 in 2.5.3)."""
import json
import re
from pathlib import Path

from basal import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_every_manifest_has_the_package_version():
    pyproject = re.search(r'^version = "([^"]+)"$', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]
    ts = ROOT / "clients" / "typescript"
    package = json.loads((ts / "package.json").read_text(encoding="utf-8"))["version"]
    lock = json.loads((ts / "package-lock.json").read_text(encoding="utf-8"))
    found = {"pyproject.toml": pyproject, ".claude-plugin/plugin.json": plugin, "clients/typescript/package.json": package,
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


def test_a_release_s_archive_is_named_as_it_was_built():
    assert released_name("2.8.0", "basal-engine") == "basal" and released_name("3.0.0", "basal-engine") == "basal-engine"
    assert released_name("3.1.2", "basal-engine") == "basal-engine"
