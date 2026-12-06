"""Acceptance tests, written from the review's description alone, for client and proxy details: a server on this
machine is reached without the proxy but still verified with SSL_CERT_FILE; 0.0.0.0, "localhost." and 127.1 are this
machine; the bundled examples do not send 127.0.0.1 through HTTP_PROXY; scripts/ts_presets.py --check works without an
editable install; the TypeScript client sends no Content-Type on GET; the CORS replies expose Retry-After and
X-Basal-Cache."""
import datetime
import importlib.util
import ipaddress
import json
import os
import ssl
import subprocess
import sys
import sysconfig
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy",
              "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "NETRC")
MODELS = {"models": [{"name": "basal-test", "mode": "eager"}]}


class _Server:
    """A small HTTP(S) server on 127.0.0.1 in a thread: answers every GET and POST with `reply` (JSON, 200) and counts
    the requests; with status 502 it plays a proxy that records that it was used (CONNECT included)."""

    def __init__(self, reply=None, status=200, tls=None):
        self.hits, self.reply, self.status = [], reply if reply is not None else MODELS, status
        outer = self

        class H(BaseHTTPRequestHandler):
            def _answer(self):
                n = int(self.headers.get("content-length") or 0)
                if n:
                    self.rfile.read(n)
                outer.hits.append((self.command, self.path))
                data = json.dumps(outer.reply).encode()
                self.send_response(outer.status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_CONNECT = _answer

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        if tls is not None:
            self.httpd.socket = tls.wrap_socket(self.httpd.socket, server_side=True)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def clean_env(monkeypatch):
    for k in PROXY_VARS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


@pytest.fixture
def server():
    s = _Server()
    yield s
    s.close()


@pytest.fixture
def proxy(clean_env):
    """A proxy that answers 502 to everything, named by HTTP_PROXY / HTTPS_PROXY / ALL_PROXY."""
    p = _Server(reply={"error": "proxy"}, status=502)
    url = f"http://127.0.0.1:{p.port}"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        clean_env.setenv(k, url)
    yield p
    p.close()


def _self_signed(tmp_path):
    """-> (certificate file, key file) of a self-signed certificate for localhost and 127.0.0.1."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    ski = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=True,
                                         crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(ski, critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski), critical=False)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                        x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                           critical=False)
            .sign(key, hashes.SHA256()))
    cf, kf = tmp_path / "cert.pem", tmp_path / "key.pem"
    cf.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    kf.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))
    return cf, kf


# -- L46: a local TLS terminator verified with SSL_CERT_FILE, without the proxy ----------------------------------------

@pytest.mark.parametrize("client", ["sync", "async"])
def test_mk_l46__https_localhost_is_verified_with_ssl_cert_file_and_skips_the_proxy(proxy, monkeypatch, tmp_path,
                                                                                    client):
    """https://localhost:<port> behind a local TLS terminator whose certificate is trusted through SSL_CERT_FILE (as in
    3.0.3): the call succeeds, verified, and the proxy of HTTPS_PROXY is not used. Without SSL_CERT_FILE the same
    server still fails verification: verification is not simply switched off for this machine."""
    import asyncio

    import httpx

    from basal_sdk import AsyncBasal, Basal
    cf, kf = _self_signed(tmp_path)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cf, kf)
    s = _Server(tls=tls)
    url = f"https://localhost:{s.port}"

    def models():
        if client == "sync":
            with Basal(url, timeout=10) as b:
                return b.models()

        async def go():
            async with AsyncBasal(url, timeout=10) as b:
                return await b.models()
        return asyncio.run(go())
    try:
        monkeypatch.setenv("SSL_CERT_FILE", str(cf))
        got = models()
        monkeypatch.delenv("SSL_CERT_FILE")
        with pytest.raises(httpx.ConnectError):
            models()
    finally:
        s.close()
    assert got and got[0]["name"] == "basal-test"
    assert ("GET", "/v1/models") in s.hits and proxy.hits == []


# -- L47: 0.0.0.0, localhost. and 127.1 are this machine ---------------------------------------------------------------

HOSTS = ["0.0.0.0", "localhost.", "127.1"]


@pytest.mark.parametrize("host", HOSTS)
def test_mk_l47__sdk_reaches_this_machine_without_the_proxy(proxy, server, host):
    """A URL copied from basal-serve's --host 0.0.0.0, or written as localhost. / 127.1, reaches the server on this
    machine directly: the proxy of HTTP_PROXY never sees the call."""
    from basal_sdk import Basal
    with Basal(f"http://{host}:{server.port}", timeout=10) as b:
        models = b.models()
    assert models[0]["name"] == "basal-test"
    assert proxy.hits == [] and server.hits


@pytest.mark.parametrize("host", HOSTS)
def test_mk_l47__basal_clients_treat_the_host_as_this_machine(host):
    """basal's own clients (basal.auth.proxied: the engine's HTTP backends, calibrate, loadtest, the sidecars) skip the
    proxy for the same hosts."""
    from basal.auth import proxied
    assert proxied(f"http://{host}:8000/v1/systemone") is False
    assert proxied("http://example.com:8000/v1/systemone") is True


# -- L48: the examples do not send 127.0.0.1 through HTTP_PROXY --------------------------------------------------------

def _example(name):
    spec = importlib.util.spec_from_file_location(f"basal_example_{name}", REPO / "basal" / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mk_l48__local_backend_example_reaches_127_0_0_1_directly(proxy):
    s = _Server(reply={"answers": {"q": {"choice": "refund", "confidence": 0.9}}})
    try:
        got = _example("local_backend").ask_choice(f"http://127.0.0.1:{s.port}", "Order arrived damaged",
                                                   "What does the customer want?", {"refund": "money back"})
    finally:
        s.close()
    assert got == ("refund", 0.9)
    assert proxy.hits == []


def test_mk_l48__types_demo_example_reaches_127_0_0_1_directly(proxy, monkeypatch, capsys):
    s = _Server(reply={"answers": {}})
    try:
        monkeypatch.setattr(sys, "argv", ["types_demo.py", "--url", f"http://127.0.0.1:{s.port}/v1/systemone"])
        try:
            _example("types_demo").main()
        except Exception:  # noqa: BLE001  (a proxy's reply may not be what the example reads)
            pass
    finally:
        s.close()
    assert s.hits, "the example never reached the server"
    assert proxy.hits == []


# -- L49: scripts/ts_presets.py --check without an editable install ----------------------------------------------------

def test_mk_l49__ts_presets_check_runs_without_an_editable_install(tmp_path):
    """The venv's packages are on the path as plain folders (python -S: no .pth files, so no editable install of
    basal-sdk or basal-engine), the working folder is elsewhere: the script finds basal_sdk in this tree itself."""
    site = sysconfig.get_paths()["purelib"]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONPATH"] = site
    r = subprocess.run([sys.executable, "-S", str(REPO / "scripts" / "ts_presets.py"), "--check"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=120)
    assert "ModuleNotFoundError" not in r.stderr, r.stderr[-2000:]
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]


# -- L50: no Content-Type on GET (no CORS preflight); CORS exposes Retry-After and X-Basal-Cache -----------------------

def test_mk_l50__typescript_client_sends_no_content_type_on_get():
    from mk_minor_ts import run
    got = run("""
const seen = [];
const fetchStub = async (url, init) => {
  const h = new Headers(init.headers ?? {});
  seen.push({ method: init.method, ct: h.get("content-type") });
  const body = url.endsWith("/v1/models") ? {models: [{name: "m"}]} : url.endsWith("/health") ? {status: "ok"} :
    url.endsWith("/v1/capabilities") ? {api: 1} :
    {answers: {q: {type: "yes_no", noul: 0.9, probabilities: {yes: 0.9, no: 0.1}}}};
  return new Response(JSON.stringify(body), {status: 200, headers: {"content-type": "application/json"}});
};
const b = new C.Basal({ url: "http://127.0.0.1:9", fetch: fetchStub });
await b.models();
await b.health();
await b.capabilities();
await b.request({ state: "s", questions: { q: { type: "yes_no", instructions: "?" } } });
out(seen);
""")
    gets = [x for x in got if x["method"] == "GET"]
    posts = [x for x in got if x["method"] == "POST"]
    assert len(gets) == 3 and all(x["ct"] is None for x in gets), got
    assert posts and posts[0]["ct"] == "application/json", got


def test_mk_l50__cors_exposes_retry_after_and_x_basal_cache():
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from basal.auth import protect

    async def busy(_request):
        return JSONResponse({"error": "busy"}, status_code=503, headers={"retry-after": "1", "x-basal-cache": "hit"})
    app = protect(Starlette(routes=[Route("/v1/systemone", busy, methods=["POST"])]), None,
                  cors_origins=["https://app.example"])
    r = TestClient(app).post("/v1/systemone", json={}, headers={"origin": "https://app.example"})
    exposed = {x.strip().lower() for x in r.headers.get("access-control-expose-headers", "").split(",")}
    assert {"retry-after", "x-basal-cache"} <= exposed, r.headers
