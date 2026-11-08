"""basal-sdk stands alone: importing the client, its presets and adapters loads nothing of the engine (no torch, no
numpy, no basal), the distribution depends on httpx only, and its version is the package's. CI runs these tests (and
the client's others here) in an environment with basal-sdk and pytest only."""
import os
import re
import subprocess
import sys
from pathlib import Path

import basal_sdk

HERE = Path(__file__).resolve().parents[1]
ENGINE = {"torch", "numpy", "basal", "transformers", "safetensors", "starlette", "uvicorn"}


def test_importing_the_sdk_loads_nothing_of_the_engine(tmp_path):
    """A fresh process, started in an empty directory with PYTHONPATH the directory this basal_sdk comes from (the
    environment's packages, or clients/python): an engine module in its sys.modules was imported by the client."""
    code = ("import sys\nimport basal_sdk, basal_sdk.client, basal_sdk.presets, basal_sdk.adapters\n"
            "print(' '.join(sorted({m.split('.')[0] for m in sys.modules})))\n")
    env = {**os.environ, "PYTHONPATH": str(Path(basal_sdk.__file__).resolve().parents[1])}
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    loaded = set(r.stdout.split())
    assert {"basal_sdk", "httpx"} <= loaded and loaded & ENGINE == set()


def test_the_distribution_needs_httpx_only():
    text = (HERE / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^name = "([^"]+)"$', text, re.M)[1] == "basal-sdk"
    assert re.search(r"^dependencies = (\[.*\])$", text, re.M)[1] == '["httpx>=0.28"]'
    assert re.search(r'^version = "([^"]+)"', text, re.M)[1] == basal_sdk.__version__


def test_the_package_exports_the_client():
    from basal_sdk import client
    assert basal_sdk.Basal is client.Basal and basal_sdk.AsyncBasal is client.AsyncBasal
    assert set(basal_sdk.__all__) <= set(dir(client)) and {"Basal", "BasalError", "choice", "yes_no"} <= set(
        basal_sdk.__all__)
