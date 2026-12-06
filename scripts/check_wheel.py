"""The built wheels hold the packages as the tree has them (CI: the wheel job, the Windows job before it installs them,
the client-only job).

  python scripts/check_wheel.py dist/basal_engine-<version>-py3-none-any.whl dist/basal_sdk-<version>-py3-none-any.whl
  python scripts/check_wheel.py --installed              (the Python of the environment that installed both)
  python scripts/check_wheel.py --installed basal-sdk    (an environment with the client only)

The tree builds two distributions: basal-engine (pyproject.toml, the package basal/) and basal-sdk (the Python client,
clients/python/pyproject.toml, the package basal_sdk/); a wheel is checked against the one its file name names. A
wheel must hold every file git tracks under its package (for basal/: the modules, the web pages and their fonts, the
examples, the fla kernel configs) and nothing else besides its .dist-info, with the distribution name of its
pyproject.toml, the version of its package's __init__.py and one console script per [project.scripts] entry of its
pyproject.toml, and LICENSE and NOTICE in its .dist-info/licenses/ (Apache-2.0 asks that the license go with the work);
basal-engine's must require basal-sdk at exactly its own version (the two are released together). A
data file that pyproject.toml's package-data does not name is left out of the wheel without a word, and an installed
basal then fails only where it reads that file (GET /ui, basal-selfcheck's examples).

--installed: the package imports from the environment, not from a tree; the installed version is the package's;
every file the wheel recorded is in place; every console script's function loads, and basal-serve --help runs
through its launcher; basal.client is basal_sdk.client, of basal-engine's version. Run it as a script (python
scripts/check_wheel.py), never with the tree on PYTHONPATH: the script's own directory is first on sys.path, not the
tree. Standard library only."""
import configparser
import importlib
import re
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SDK = ROOT / "clients" / "python"
PROJECTS = {"basal-engine": (ROOT, "basal"), "basal-sdk": (SDK, "basal_sdk")}  # distribution -> (its pyproject's
# directory, its package)
LICENSES = ("LICENSE", "NOTICE")  # in every wheel's .dist-info/licenses/ (setuptools 77+: pyproject's license-files)


def dist_name(root=ROOT):
    """pyproject.toml's [project] name (the distribution: basal-engine, whose package is basal/; basal-sdk, basal_sdk/)."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^name = "([^"]+)"$', text, re.M)[1]


def escaped(name):
    """A distribution name as wheel and .dist-info names spell it (basal-engine -> basal_engine)."""
    return re.sub(r"[-_.]+", "_", name)


def dist_info(name):
    return re.compile(rf"^{re.escape(escaped(name))}-[^/]+\.dist-info/")


def tracked(root=ROOT, package="basal"):
    """The files git tracks under root/package, as paths inside a wheel (basal/ui.html, basal_sdk/client.py)."""
    out = subprocess.run(["git", "ls-files", "-z", package], cwd=root, capture_output=True, check=True).stdout
    return {p for p in out.decode("utf-8").split("\0") if p}


def scripts(root=ROOT):
    """pyproject.toml's [project.scripts] -> {name: "module:function"} ({} without one; read without tomllib, which
    Python 3.10 lacks)."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    section = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.M | re.S)
    return dict(re.findall(r'^([\w.-]+) = "([^"]+)"$', section[1], re.M)) if section else {}


def version(root=ROOT, package="basal"):
    """The package's __version__ (basal/__init__.py)."""
    text = (root / package / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__ = "([^"]+)"$', text, re.M)[1]


def requires(dist, want):
    """The requirements the wheel of dist must have, exactly: basal-engine's of basal-sdk at its own version."""
    return [f"basal-sdk=={want}"] if dist == "basal-engine" else []


def project(wheel):
    """The distribution a wheel's file name names (basal_sdk-2.8.0-py3-none-any.whl -> basal-sdk), else None."""
    head = Path(wheel).name.split("-")[0].lower()
    return next((d for d in PROJECTS if escaped(d) == head), None)


def problems(wheel, files, entry_points, want, dist="basal-engine", required=None):
    """What the wheel at path wheel gets wrong -> messages ([] = none): files = the paths it must hold (and the only ones
    outside its .dist-info), entry_points = {name: "module:function"} of its console scripts, want = its version,
    dist = its distribution name, required = the requirements its METADATA must list as written (default: requires)."""
    pattern = dist_info(dist)
    required = requires(dist, want) if required is None else required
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
            out.append(f"version {got[1] if got else None}, its __init__.py has {want}")
        listed = set(re.findall(r"^Requires-Dist: ([^\r\n]+?)\r?$", meta, re.M))
        out += [f"Requires-Dist {r} missing" for r in required if r not in listed]
        out += [f"missing: {info}licenses/{f}" for f in LICENSES if f"{info}licenses/{f}" not in names]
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


def checked(wheel):
    """problems() of a wheel against the tree's project of the distribution its file name names."""
    dist = project(wheel)
    if dist is None:
        return [f"not a wheel of {' or '.join(PROJECTS)}"]
    root, package = PROJECTS[dist]
    return problems(wheel, tracked(root, package), scripts(root), version(root, package), dist_name(root))


def installed(name=None):
    """The installed distribution (--installed) -> messages ([] = none). For basal-engine it also names any other
    installed distribution with files under basal/ (basal 2.x, whose distribution was "basal": the two share the import
    path, so the tree is a mix of both and uninstalling either one removes files of the other)."""
    from importlib import metadata

    name = name or dist_name()
    package = PROJECTS[name][1]
    mod = importlib.import_module(package)
    out = []
    lib = Path(sysconfig.get_paths()["purelib"]).resolve()
    here = Path(mod.__file__).resolve()
    if not here.is_relative_to(lib):
        return [f"{package} imports from {here.parent}, not from the environment's {lib}"]
    dist = metadata.distribution(name)
    if dist.version != mod.__version__:
        out.append(f"installed {dist.version}, but {package}.__version__ is {mod.__version__}")
    if package == "basal":
        for other in metadata.distributions():
            if escaped(other.metadata["Name"]).lower() != escaped(name).lower() and any(
                    str(f).replace("\\", "/").startswith("basal/") for f in other.files or []):
                out.append(f"{other.metadata['Name']} {other.version} also owns files under basal/: uninstall it")
        import basal.client
        import basal_sdk.client
        if basal.client is not basal_sdk.client:
            out.append(f"basal.client is {basal.client.__file__}, not basal_sdk.client")
        if metadata.version("basal-sdk") != dist.version:
            out.append(f"basal-sdk {metadata.version('basal-sdk')} installed, basal-engine {dist.version}")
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
    if argv[:1] == ["--installed"] and len(argv) <= 2 and set(argv[1:]) <= set(PROJECTS):
        found = [(f"the installed {d}", installed(d)) for d in (argv[1:] or PROJECTS)]
    elif argv and not any(a.startswith("-") for a in argv):
        found = [(w, checked(w)) for w in argv]
    else:
        raise SystemExit(__doc__)
    for what, messages in found:
        for p in messages:
            print(f"{what}: {p}")
        if not messages:
            print(f"{what}: ok")
    return int(any(messages for _, messages in found))


if __name__ == "__main__":
    raise SystemExit(main())
