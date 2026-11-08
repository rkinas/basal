"""basal.client, basal.presets and basal.adapters are the modules of basal_sdk (the basal-sdk distribution, which
basal-engine requires at its own version), not copies: code written for 2.x imports the same classes, a monkeypatch of
basal.client patches basal_sdk.client, and an error raised by one is caught as the other's."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import basal_sdk
from basal_sdk import adapters, client, presets

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name, module", [("client", client), ("presets", presets), ("adapters", adapters)])
def test_the_old_module_is_the_sdk_s(name, module):
    import importlib
    old = importlib.import_module(f"basal.{name}")
    assert old is module and old.__name__ == f"basal_sdk.{name}"
    import basal
    assert getattr(basal, name) is module


def test_old_imports_give_the_sdk_s_names(monkeypatch):
    from basal.client import AsyncBasal, Basal, BasalError, ServerError, yes_no
    from basal.presets import PRESETS, guard
    assert (Basal, AsyncBasal, yes_no) == (basal_sdk.Basal, basal_sdk.AsyncBasal, basal_sdk.yes_no)
    assert PRESETS is presets.PRESETS and guard is presets.guard
    with pytest.raises(BasalError):
        raise client.ServerError(500, "x")
    assert issubclass(ServerError, basal_sdk.BasalError)
    import basal.client
    monkeypatch.setattr(basal.client, "Basal", "patched")
    assert client.Basal == "patched"


def test_the_old_import_in_a_fresh_process(tmp_path):
    """Imported first, before anything named basal_sdk, and without torch: basal.client is as light as it was."""
    code = ("import sys\nfrom basal.client import Basal\nimport basal.presets, basal_sdk.client\n"
            "assert Basal is basal_sdk.client.Basal and sys.modules['basal.presets'] is sys.modules['basal_sdk.presets']\n"
            "print(' '.join(sorted({m.split('.')[0] for m in sys.modules})))\n")
    path = os.pathsep.join([str(ROOT), str(Path(basal_sdk.__file__).resolve().parents[1])])
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": path},
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert {"basal", "basal_sdk"} <= set(r.stdout.split()) and not {"torch", "numpy"} & set(r.stdout.split())
