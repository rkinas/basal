"""The built wheel holds the package as the tree has it (CI: the wheel job, and the Windows job before it installs it).

  python scripts/check_wheel.py dist/basal_engine-<version>-py3-none-any.whl
  python scripts/check_wheel.py --installed      (the Python of the environment that installed the wheel)

A wheel must hold every file git tracks under basal/ (the modules, the web pages and their fonts, the examples, the
fla kernel configs) and nothing else besides its .dist-info, with the distribution name of pyproject.toml (basal-engine;
the import name is basal), the version of basal/__init__.py and one console script per [project.scripts] entry of
pyproject.toml. A data file that pyproject.toml's package-data does not name is
left out of the wheel without a word, and an installed basal then fails only where it reads that file (GET /ui,
basal-selfcheck's examples).

--installed: basal imports from the environment, not from a tree; every file the wheel recorded is in place; every
console script's function loads, and basal-serve --help runs through its launcher. Run it as a script (python
scripts/check_wheel.py), never with the tree on PYTHONPATH: the script's own directory is first on sys.path, not the
tree. Standard library only."""
import configparser
import re
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def dist_name(root=ROOT):
    """pyproject.toml's [project] name (the distribution: basal-engine; the package it installs is basal/)."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^name = "([^"]+)"$', text, re.M)[1]


def escaped(name):
    """A distribution name as wheel and .dist-info names spell it (basal-engine -> basal_engine)."""
    return re.sub(r"[-_.]+", "_", name)


def dist_info(name):
    return re.compile(rf"^{re.escape(escaped(name))}-[^/]+\.dist-info/")


def tracked(root=ROOT):
    """The files git tracks under basal/, as paths inside a wheel (basal/ui.html)."""
    out = subprocess.run(["git", "ls-files", "-z", "basal"], cwd=root, capture_output=True, check=True).stdout
    return {p for p in out.decode("utf-8").split("\0") if p}


def scripts(root=ROOT):
    """pyproject.toml's [project.scripts] -> {name: "module:function"} (read without tomllib, which Python 3.10 lacks)."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    section = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.M | re.S)[1]
    return dict(re.findall(r'^([\w.-]+) = "([^"]+)"$', section, re.M))


def version(root=ROOT):
    """basal/__init__.py's __version__."""
    text = (root / "basal" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__ = "([^"]+)"$', text, re.M)[1]


def problems(wheel, files, entry_points, want, dist="basal-engine"):
    """What the wheel at path wheel gets wrong -> messages ([] = none): files = the paths it must hold (and the only ones
    outside its .dist-info), entry_points = {name: "module:function"} of its console scripts, want = its version,
    dist = its distribution name."""
    pattern = dist_info(dist)
    with zipfile.ZipFile(wheel) as z:
        names = {n for n in z.namelist() if not n.endswith("/")}
        out = [f"missing: {p}" for p in sorted(files - names)]
        out += [f"not in the tree: {p}" for p in sorted(names - files) if not pattern.match(p)]
        info = sorted({pattern.match(n)[0] for n in names if pattern.match(n)})
        if len(info) != 1:
            return out + [f"one {escaped(dist)}-<version>.dist-info expected, found {info or 'none'}"]
        info = info[0]
        meta = z.read(info + "METADATA").decode("utf-8") if info + "METADATA" in names else ""
        got = re.search(r"^Name: (\S+)\r?$", meta, re.M)  # setuptools on Windows writes CRLF lines
        if not got or escaped(got[1]).lower() != escaped(dist).lower():
            out.append(f"distribution {got[1] if got else None}, pyproject.toml has {dist}")
        got = re.search(r"^Version: (\S+)\r?$", meta, re.M)
        if not got or got[1] != want:
            out.append(f"version {got[1] if got else None}, basal/__init__.py has {want}")
        ini = configparser.ConfigParser(interpolation=None)
        ini.optionxform = str  # names as written
        if info + "entry_points.txt" in names:
            ini.read_string(z.read(info + "entry_points.txt").decode("utf-8"))
        shipped = dict(ini["console_scripts"]) if ini.has_section("console_scripts") else {}
        for name in sorted(entry_points.keys() | shipped.keys()):
            if shipped.get(name) != entry_points.get(name):
                out.append(f"console script {name}: {shipped.get(name)} in the wheel, {entry_points.get(name)} in "
                           f"pyproject.toml")
    return out


def installed(name=None):
    """The installed distribution (--installed) -> messages ([] = none). Also names any other installed distribution
    with files under basal/ (basal 2.x, whose distribution was "basal": the two share the import path, so the tree is
    a mix of both and uninstalling either one removes files of the other)."""
    from importlib import metadata

    import basal
    name = name or dist_name()
    out = []
    lib = Path(sysconfig.get_paths()["purelib"]).resolve()
    here = Path(basal.__file__).resolve()
    if not here.is_relative_to(lib):
        return [f"basal imports from {here.parent}, not from the environment's {lib}"]
    dist = metadata.distribution(name)
    if dist.version != basal.__version__:
        out.append(f"installed {dist.version}, but basal.__version__ is {basal.__version__}")
    for other in metadata.distributions():
        if escaped(other.metadata["Name"]).lower() != escaped(name).lower() and any(
                str(f).replace("\\", "/").startswith("basal/") for f in other.files or []):
            out.append(f"{other.metadata['Name']} {other.version} also owns files under basal/: uninstall it")
    out += [f"missing: {f}" for f in dist.files or [] if not Path(dist.locate_file(f)).exists()]
    bin_dir = Path(sysconfig.get_paths()["scripts"])
    launchers = {}
    for ep in dist.entry_points.select(group="console_scripts"):
        try:
            ep.load()
        except Exception as e:
            out.append(f"console script {ep.name} ({ep.value}): {type(e).__name__}: {e}")
        found = [p for p in (bin_dir / ep.name, bin_dir / f"{ep.name}.exe") if p.is_file()]
        if found:
            launchers[ep.name] = found[0]
        else:
            out.append(f"console script {ep.name}: no launcher in {bin_dir}")
    if "basal-serve" in launchers:
        r = subprocess.run([str(launchers["basal-serve"]), "--help"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0 or "--model" not in r.stdout:
            out.append(f"basal-serve --help exited {r.returncode}: {r.stderr[-2000:]}")
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--installed"]:
        found, what = installed(), "the installed basal"
    elif len(argv) == 1:
        found, what = problems(argv[0], tracked(), scripts(), version(), dist_name()), argv[0]
    else:
        raise SystemExit(__doc__)
    for p in found:
        print(f"{what}: {p}")
    if not found:
        print(f"{what}: ok")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
