"""basal 2.x's distribution ("basal") installed next to basal-engine: both hold basal/, so uninstalling one deletes the
other's files. basal-serve, basal-router and basal-calibrate say so in one line at start (basal/cli.py), with the
metadata lookup faked here; importing basal says nothing."""
import io
import subprocess
import sys

import pytest

from basal import cli


class Dist:
    def __init__(self, version, top_level="basal\n", files=("basal/__init__.py",)):
        self.version, self._top, self.files = version, top_level, list(files)

    def read_text(self, name):
        return self._top if name == "top_level.txt" else None


def fake(monkeypatch, **dists):
    """importlib.metadata.distribution as cli sees it: the given distributions, by name, and no others."""
    def distribution(name):
        if name not in dists:
            raise cli.metadata.PackageNotFoundError(name)
        return dists[name]
    monkeypatch.setattr(cli.metadata, "distribution", distribution)
    monkeypatch.delenv(cli.WARNED_ENV, raising=False)


def warned():
    out = io.StringIO()
    cli.warn_mixed_install(out)
    return out.getvalue()


def test_basal_2x_next_to_basal_engine_is_named_once(monkeypatch):
    fake(monkeypatch, **{"basal": Dist("2.8.0"), "basal-engine": Dist("3.0.0")})
    assert cli.mixed_install() == "2.8.0"
    line = warned()
    assert line == ("basal: warning: basal 2.8.0 is also installed and shares basal/ with basal-engine: run `pip "
                    "uninstall basal basal-engine` (uv: `uv pip uninstall basal basal-engine`) and then reinstall "
                    "basal-engine\n")
    assert warned() == ""  # once per process tree: basal-router's replicas inherit the mark


@pytest.mark.parametrize("dists", [{"basal-engine": Dist("3.0.0")}, {"basal": Dist("2.8.0")}, {}])
def test_one_distribution_or_none_is_quiet(monkeypatch, dists):
    fake(monkeypatch, **dists)
    assert cli.mixed_install() is None and warned() == ""


def test_an_unrelated_basal_distribution_does_not_count(monkeypatch):
    """PyPI's "basal" (another project) does not hold basal/: nothing to say."""
    fake(monkeypatch, **{"basal": Dist("0.0.15", top_level="other\n", files=["other/__init__.py"]),
                         "basal-engine": Dist("3.0.0")})
    assert cli.mixed_install() is None and warned() == ""
    fake(monkeypatch, **{"basal": Dist("2.8.0", top_level=None, files=["basal/server.py"]), "basal-engine": Dist("3")})
    assert cli.mixed_install() == "2.8.0"  # no top_level.txt: its files say it


@pytest.mark.parametrize("module", ["server", "router", "calibrate"])
def test_the_commands_warn_before_anything_else(monkeypatch, module):
    import importlib
    mod = importlib.import_module(f"basal.{module}")

    class Called(Exception):
        pass

    def first(out=None):
        raise Called
    monkeypatch.setattr(cli, "warn_mixed_install", first)
    monkeypatch.setattr(sys, "argv", ["basal-x", "--help"])
    with pytest.raises(Called):
        mod.main() if module == "server" else mod.main(["--help"])


def test_import_basal_says_nothing():
    """A library user is not told: the check runs in the commands' main(), not on import."""
    code = ("import sys, basal.cli\n"
            "basal.cli.mixed_install = lambda: '2.8.0'\n"
            "import basal, basal.client, basal.presets\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stderr == "" and r.stdout == ""
