"""basal-serve started as a user starts it: main() in a fresh process (the real argument parser, the placeholder that
answers 503 on the port while the model loads, uvicorn), on the stub engine of tests/test_calibrate.py, then one
request of the README's shape over HTTP. CI also runs it on Windows, where start-up broke before (a POSIX-only call in
the placeholder)."""
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from tests.test_calibrate import SHIPPED

ROOT = Path(__file__).resolve().parent.parent
SERVE = """
import sys
from pathlib import Path
from basal import server
from tests.test_calibrate import StubBackend
model = Path(sys.argv[1])
server.resolve = lambda *_, **__: model
server.EagerBackend = StubBackend
sys.argv = ["basal-serve", "--mode", "eager", "--model", "basal-stub", "--host", "127.0.0.1", "--port", sys.argv[2]]
server.main()
"""
REQUEST = {
    "state": "Klient: od wczoraj nie mogę zalogować się do bankowości internetowej, system pokazuje błąd hasła.",
    "questions": {"dept": {"type": "choice", "instructions": "Do którego działu skierować zgłoszenie?",
                           "criteria": {"cards": "Reklamacje kart ~0.1", "online": "Wsparcie bankowości elektronicznej ~0.8",
                                        "loans": "Kredyty ~0.1"}}}}  # the stub engine reads the weights after "~"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _health(url):
    """GET /health -> its status, None while nothing listens."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError:
        return None


def test_basal_serve_starts_and_answers_a_request(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "CALIBRATION.json").write_text(json.dumps(SHIPPED), encoding="utf-8")
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    log = tmp_path / "serve.log"
    with open(log, "wb") as out:
        p = subprocess.Popen([sys.executable, "-c", SERVE, str(model), str(port)], cwd=ROOT, stdout=out,
                             stderr=subprocess.STDOUT)
        try:
            seen = []
            deadline = time.monotonic() + 180  # a cold import of torch on a CI runner
            while time.monotonic() < deadline and p.poll() is None:
                seen.append(_health(url))
                if seen[-1] == 200:
                    break
                time.sleep(0.2)
            assert seen and seen[-1] == 200, log.read_text(encoding="utf-8", errors="replace")
            assert set(seen) <= {None, 503, 200}  # nothing listening, the placeholder, the server
            req = urllib.request.Request(f"{url}/v1/systemone", data=json.dumps(REQUEST).encode("utf-8"),
                                         headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.loads(r.read().decode("utf-8"))
        finally:
            p.terminate()
            p.wait(timeout=60)
    dept = body["answers"]["dept"]
    assert body["model"] == "basal-stub" and dept["choice"] == "online"
    assert set(dept["probabilities"]) == {"cards", "online", "loans"} and dept["probabilities"]["online"] > 0.7
    assert abs(sum(dept["probabilities"].values()) - 1) < 1e-6
