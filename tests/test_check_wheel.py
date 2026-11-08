"""scripts/check_wheel.py, CI's check of the built wheel, on wheels written here: the tree's own files pass; a file that
package-data leaves out, a file from outside the package, another version and a changed console script are named."""
import subprocess
import zipfile

import pytest

import basal
from scripts import check_wheel


def write_wheel(path, files, version, scripts, eol="\n"):
    with zipfile.ZipFile(path, "w") as z:
        for name in sorted(files):
            z.writestr(name, b"")
        info = f"basal-{version}.dist-info/"
        z.writestr(info + "METADATA", f"Metadata-Version: 2.4\nName: basal\nVersion: {version}\n".replace("\n", eol))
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
    whl = write_wheel(tmp_path / "basal.whl", files, basal.__version__, check_wheel.scripts())
    assert check_wheel.problems(whl, files, check_wheel.scripts(), basal.__version__) == []
    assert check_wheel.main([str(whl)]) == 0 and capsys.readouterr().out == f"{whl}: ok\n"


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
        "version 9.9.9, basal/__init__.py has 2.8.0",
        "console script basal-old: basal.old:main in the wheel, None in pyproject.toml",
        "console script basal-run: None in the wheel, basal.run:main in pyproject.toml",
        "console script basal-serve: basal.server:other in the wheel, basal.server:main in pyproject.toml"]


def test_console_scripts_and_version_come_from_pyproject_and_the_package():
    scripts = check_wheel.scripts()
    assert scripts["basal-serve"] == "basal.server:main" and scripts["basal-fold-temperature"] == "basal.fold:main"
    assert all(v.startswith("basal.") and v.endswith(":main") for v in scripts.values()) and len(scripts) >= 18
    assert check_wheel.version() == basal.__version__
