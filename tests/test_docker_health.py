"""The image's HEALTHCHECK asks basal-serve's /health on 127.0.0.1 directly. It went through HTTP_PROXY, which a
container gets so that the model can download: a proxy that cannot reach the container's own 127.0.0.1 kept a
container that served correctly unhealthy forever. The check runs here as the image runs it, against a stub
/health, with the proxy variables set to a proxy that answers 502."""
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stub(status):
    """A threaded server on 127.0.0.1 answering every GET with status -> (the server, its port, its log of paths)."""
    log = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            log.append(self.path)
            self.send_response(status)
            self.send_header("content-length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1], log


def check(status):
    """The image's HEALTHCHECK command against a /health answering status, with the proxy variables set -> (its exit
    status, its stderr, /health's log, the proxy's log)."""
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    cmd = json.loads(re.search(r"HEALTHCHECK [^\n]*\\\n\s*CMD (\[.*\])", docker).group(1))
    assert cmd[:2] == ["python", "-c"] and "127.0.0.1:8000/health" in cmd[2]
    health, hport, hlog = stub(status)
    proxy, pport, plog = stub(502)
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("no_proxy", "http_proxy", "https_proxy",
                                                                      "all_proxy")}
    env.update(HTTP_PROXY=f"http://127.0.0.1:{pport}", http_proxy=f"http://127.0.0.1:{pport}",
               ALL_PROXY=f"http://127.0.0.1:{pport}")
    try:
        code = cmd[2].replace("127.0.0.1:8000", f"127.0.0.1:{hport}")
        done = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, timeout=30)
    finally:
        health.shutdown()
        proxy.shutdown()
    return done.returncode, done.stderr.decode()[-300:], hlog, plog


def test_the_healthcheck_skips_the_proxy():
    code, err, hlog, plog = check(200)
    assert code == 0, err
    assert hlog == ["/health"] and plog == []


def test_a_server_still_loading_still_fails_the_healthcheck():
    code, _, hlog, plog = check(503)
    assert code != 0 and hlog == ["/health"] and plog == []
