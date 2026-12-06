"""GPU run: basal-serve --think auto with the CUDA graph engine and no --graph-memory-gb. The think vLLM server starts
first and is ready, its --think-memory share taken, before the engine loads; the engine then sizes its graph shapes from
the GPU memory left (tests/test_think_startup.py). Whether vLLM needs more memory after it is ready (prompts longer than
those of its own start-up runs) cannot be read from basal's code: any such memory comes out of what the engine leaves
free. Here each side runs its longest inputs, one after the other, then again: every think must still run (no
"skipped": "error") and neither log may show an out-of-memory error.

BASAL_THINK_MODEL: a basal-2.0 (4.5B) model with think weights (a folder, or a Hugging Face id already downloaded)."""
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

MODEL = os.environ.get("BASAL_THINK_MODEL")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("vllm") and MODEL),
                                reason="needs CUDA, vLLM and BASAL_THINK_MODEL (basal-2.0 4.5B with think weights)")
ROOT = Path(__file__).resolve().parent.parent
SENTENCE = "Klient pisze, że od wczoraj nie może zalogować się do bankowości internetowej, i prosi o pomoc. "
QUESTIONS = {"dept": {"type": "choice", "instructions": "Do którego działu skierować zgłoszenie?",
                      "criteria": {"cards": "Reklamacje kart", "online": "Wsparcie bankowości elektronicznej",
                                   "loans": "Kredyty"}}}
OOM = ("out of memory", "outofmemoryerror")


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _health(url):
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError:
        return None


def _ask(url, sentences, think):
    body = {"state": SENTENCE * sentences, "questions": QUESTIONS, "think": think}
    req = urllib.request.Request(f"{url}/v1/systemone", data=json.dumps(body).encode("utf-8"),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))["answers"]["dept"]


def test_think_auto_and_the_cuda_graph_engine_both_run_their_longest_inputs_without_graph_memory_gb_cuda(tmp_path):
    port = _port()
    url = f"http://127.0.0.1:{port}"
    log, think_log = tmp_path / "serve.log", tmp_path / "think.log"
    cmd = [sys.executable, "-c", "from basal.server import main; main()", "--model", MODEL, "--mode", "fast",
           "--template-prefix", "off", "--think", "auto", "--host", "127.0.0.1", "--port", str(port),
           "--think-log", str(think_log)]
    with open(log, "wb") as out:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 2400  # (vLLM's start, then the engine's weights and graph capture)
            while time.monotonic() < deadline and p.poll() is None and _health(url) != 200:
                time.sleep(2)
            assert _health(url) == 200, log.read_text(errors="replace")[-3000:]
            thought = 0
            n = 25
            while n <= 3200:  # the think prompt grows until it no longer fits --think-max-len ("context")
                why = _ask(url, n, "force").get("think") or {}
                assert why.get("skipped") != "error", f"{n} sentences: {why}\n{think_log.read_text(errors='replace')[-3000:]}"
                if "tokens" not in why:  # ("context", or a state truncated by the engine: no think)
                    break
                thought = n
                n *= 2
            assert thought, "no question thought"
            _ask(url, 12800, "off")  # the engine's longest state (truncated at the model's context if longer)
            again = _ask(url, thought, "force").get("think") or {}  # vLLM's longest prompt again, after the engine's
            assert "tokens" in again, f"{again}\n{think_log.read_text(errors='replace')[-3000:]}"
            _ask(url, 12800, "off")
        finally:
            p.terminate()
            p.wait(timeout=120)
    for f in (log, think_log):
        text = f.read_text(errors="replace").lower() if f.exists() else ""
        assert not any(k in text for k in OOM), f"{f.name}:\n{text[-3000:]}"
