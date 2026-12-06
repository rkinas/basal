"""scripts/check_wheel.py, CI's check of the built wheels (basal-engine's and basal-sdk's), on wheels written here: the
tree's own files pass; a file that package-data leaves out, a file from outside the package, another distribution
name, another version, a changed console script, an engine without its client's pin and a wheel without LICENSE and
NOTICE are named."""
import subprocess
import zipfile

import pytest

import basal
from scripts import check_wheel

SDK = check_wheel.SDK


def write_wheel(path, files, version, scripts, eol="\n", dist="basal-engine", requires=None,
                licenses=check_wheel.LICENSES):
    requires = check_wheel.requires(dist, version) if requires is None else requires
    with zipfile.ZipFile(path, "w") as z:
        for name in sorted(files):
            z.writestr(name, b"")
        info = f"{check_wheel.escaped(dist)}-{version}.dist-info/"
        for name in licenses:
            z.writestr(f"{info}licenses/{name}", b"")
        z.writestr(info + "METADATA",
                   (f"Metadata-Version: 2.4\nName: {dist}\nVersion: {version}\n"
                    + "".join(f"Requires-Dist: {r}\n" for r in ["torch>=2.11", *requires])).replace("\n", eol))
        z.writestr(info + "entry_points.txt", ("[console_scripts]\n" + "".join(
            f"{k} = {v}\n" for k, v in sorted(scripts.items()))).replace("\n", eol))
        z.writestr(info + "RECORD", "")
    return path


def test_a_wheel_of_the_tree_s_files_passes(tmp_path, capsys):
    try:
        files = check_wheel.tracked()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    assert {"basal/__init__.py", "basal/server.py", "basal/ui.html", "basal/fonts/OFL-DMSans.txt",
            "basal/fla_configs.json", "basal/examples/choice.jsonl"} <= files
    whl = write_wheel(tmp_path / f"basal_engine-{basal.__version__}-py3-none-any.whl", files, basal.__version__,
                      check_wheel.scripts())
    assert check_wheel.problems(whl, files, check_wheel.scripts(), basal.__version__) == []
    assert check_wheel.main([str(whl)]) == 0 and capsys.readouterr().out == f"{whl}: ok\n"
    sdk_files = check_wheel.tracked(SDK, "basal_sdk")
    assert {"basal_sdk/__init__.py", "basal_sdk/client.py", "basal_sdk/presets.py", "basal_sdk/adapters.py",
            "basal_sdk/py.typed"} == sdk_files  # (py.typed: type checkers read the SDK's hints)
    sdk = write_wheel(tmp_path / f"basal_sdk-{basal.__version__}-py3-none-any.whl", sdk_files, basal.__version__, {},
                      dist="basal-sdk")
    assert check_wheel.main([str(whl), str(sdk)]) == 0 and capsys.readouterr().out == f"{whl}: ok\n{sdk}: ok\n"


def test_a_wheel_built_on_windows_passes(tmp_path):
    """setuptools on Windows writes METADATA and entry_points.txt with CRLF line ends."""
    files, scripts = {"basal/__init__.py", "basal/ui.html"}, {"basal-serve": "basal.server:main"}
    whl = write_wheel(tmp_path / "basal.whl", files, "2.8.0", scripts, eol="\r\n")
    assert check_wheel.problems(whl, files, scripts, "2.8.0") == []


def test_what_a_wheel_gets_wrong_is_named(tmp_path):
    want = {"basal/__init__.py", "basal/ui.html", "basal/fonts/OFL-DMSans.txt"}
    scripts = {"basal-serve": "basal.server:main", "basal-run": "basal.run:main"}
    whl = write_wheel(tmp_path / "basal.whl", {"basal/__init__.py", "tests/test_x.py"}, "9.9.9",
                      {"basal-serve": "basal.server:other", "basal-old": "basal.old:main"})
    assert check_wheel.problems(whl, want, scripts, "2.8.0") == [
        "missing: basal/fonts/OFL-DMSans.txt", "missing: basal/ui.html", "not in the tree: tests/test_x.py",
        "version 9.9.9, its __init__.py has 2.8.0", "Requires-Dist basal-sdk==2.8.0 missing",
        "console script basal-old: basal.old:main in the wheel, None in pyproject.toml",
        "console script basal-run: None in the wheel, basal.run:main in pyproject.toml",
        "console script basal-serve: basal.server:other in the wheel, basal.server:main in pyproject.toml"]


def test_a_wheel_of_the_2x_distribution_name_is_named(tmp_path):
    """basal 2.x built the distribution "basal" (basal-<version>.dist-info); 3.0's is basal-engine."""
    files, scripts = {"basal/__init__.py"}, {"basal-serve": "basal.server:main"}
    old = write_wheel(tmp_path / "old.whl", files, "2.8.0", scripts, dist="basal", licenses=())
    assert check_wheel.problems(old, files, scripts, "2.8.0") == [
        "not in the tree: basal-2.8.0.dist-info/METADATA", "not in the tree: basal-2.8.0.dist-info/RECORD",
        "not in the tree: basal-2.8.0.dist-info/entry_points.txt",
        "one basal_engine-<version>.dist-info expected, found none"]
    wrong = tmp_path / "wrong.whl"  # the right .dist-info, another name in its METADATA
    with zipfile.ZipFile(wrong, "w") as z:
        z.writestr("basal/__init__.py", b"")
        z.writestr("basal_engine-2.8.0.dist-info/METADATA", "Metadata-Version: 2.4\nName: basal\nVersion: 2.8.0\n"
                   "Requires-Dist: basal-sdk==2.8.0\n")
        z.writestr("basal_engine-2.8.0.dist-info/entry_points.txt", "[console_scripts]\nbasal-serve = basal.server:main\n")
    assert check_wheel.problems(wrong, files, scripts, "2.8.0") == [
        "distribution basal, pyproject.toml has basal-engine", "missing: basal_engine-2.8.0.dist-info/licenses/LICENSE",
        "missing: basal_engine-2.8.0.dist-info/licenses/NOTICE"]


def test_name_console_scripts_and_version_come_from_pyproject_and_the_package():
    assert check_wheel.dist_name() == "basal-engine" and check_wheel.escaped("basal-engine") == "basal_engine"
    scripts = check_wheel.scripts()
    assert scripts["basal-serve"] == "basal.server:main" and scripts["basal-fold-temperature"] == "basal.fold:main"
    assert all(v.startswith("basal.") and v.endswith(":main") for v in scripts.values()) and len(scripts) >= 18
    assert check_wheel.version() == basal.__version__
    assert check_wheel.dist_name(SDK) == "basal-sdk" and check_wheel.scripts(SDK) == {}
    assert check_wheel.version(SDK, "basal_sdk") == basal.__version__


def test_each_wheel_is_checked_against_its_own_project(tmp_path, capsys):
    """The file name says which: an engine module in the client's wheel, or the client in the engine's, is not of that
    tree; a wheel of neither distribution is named."""
    try:
        engine, sdk = check_wheel.tracked(), check_wheel.tracked(SDK, "basal_sdk")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    v = basal.__version__
    assert not engine & sdk and "basal/client.py" in engine  # basal.client: the alias module
    mixed = write_wheel(tmp_path / f"basal_sdk-{v}-py3-none-any.whl", sdk | {"basal/server.py"}, v, {}, dist="basal-sdk")
    other = write_wheel(tmp_path / f"basal_other-{v}-py3-none-any.whl", sdk, v, {}, dist="basal-other")
    assert check_wheel.main([str(mixed), str(other)]) == 1
    assert capsys.readouterr().out == (f"{mixed}: not in the tree: basal/server.py\n"
                                       f"{other}: not a wheel of basal-engine or basal-sdk\n")
    assert [check_wheel.project(n) for n in ("basal_engine-3.0.0-py3-none-any.whl", "basal_sdk-3.0.0-py3-none-any.whl",
                                             "basal-2.8.0-py3-none-any.whl")] == ["basal-engine", "basal-sdk", None]


def test_the_engine_requires_the_client_of_its_own_version(tmp_path):
    """basal-engine and basal-sdk are released together: an engine wheel that requires another basal-sdk (a release that
    moved one version and not the pin), or none, is named."""
    files, scripts = {"basal/__init__.py"}, {"basal-serve": "basal.server:main"}
    for requires in ([], ["basal-sdk==2.8.0"], ["basal-sdk>=3.0.0"]):
        whl = write_wheel(tmp_path / "e.whl", files, "3.0.0", scripts, requires=requires)
        assert check_wheel.problems(whl, files, scripts, "3.0.0") == ["Requires-Dist basal-sdk==3.0.0 missing"]
    whl = write_wheel(tmp_path / "e.whl", files, "3.0.0", scripts, eol="\r\n")
    assert check_wheel.problems(whl, files, scripts, "3.0.0") == []
    sdk = write_wheel(tmp_path / "s.whl", {"basal_sdk/__init__.py"}, "3.0.0", {}, dist="basal-sdk")
    assert check_wheel.problems(sdk, {"basal_sdk/__init__.py"}, {}, "3.0.0", "basal-sdk") == []


def test_a_wheel_without_license_or_notice_is_named(tmp_path):
    """Both wheels carry the repository's LICENSE and NOTICE (pyproject.toml's license-files; basal-sdk's are copies in
    clients/python): basal-sdk 3.0.5 was built without them."""
    files = {"basal_sdk/__init__.py"}
    for licenses, missing in ((), ["LICENSE", "NOTICE"]), (("LICENSE",), ["NOTICE"]):
        sdk = write_wheel(tmp_path / "s.whl", files, "3.0.0", {}, dist="basal-sdk", licenses=licenses)
        assert check_wheel.problems(sdk, files, {}, "3.0.0", "basal-sdk") == [
            f"missing: basal_sdk-3.0.0.dist-info/licenses/{f}" for f in missing]
