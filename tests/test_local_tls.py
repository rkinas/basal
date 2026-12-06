"""The clients of a server on this machine skip the proxy of HTTP_PROXY / ALL_PROXY, and still verify an https server
with the certificates of the environment (SSL_CERT_FILE), as in 3.0.3: a local TLS terminator with its own CA. They
ran with trust_env=False, which also dropped SSL_CERT_FILE, so such a server failed verification. Real sockets: an
https stub on 127.0.0.1 whose CA only SSL_CERT_FILE names, and a proxy that answers nothing."""
import argparse
import asyncio
import datetime
import ipaddress
import json
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from basal import calibrate, fit_decisions, mcp_server, think
from basal import chat_sidecar as cs
from basal import engine as E
from basal import router as R

ANSWER = {"type": "choice", "choice": "a", "probabilities": {"a": 0.55, "b": 0.45}, "confidence": 0.55}


def tls_files(tmp_path):
    """A CA and a server certificate for localhost and 127.0.0.1 signed by it -> (CA file, certificate, key)."""
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    now = datetime.datetime.now(datetime.timezone.utc)
    when = dict(not_valid_before=now - datetime.timedelta(days=1), not_valid_after=now + datetime.timedelta(days=1))

    def usage(**on):
        flags = ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment", "key_agreement",
                 "key_cert_sign", "crl_sign", "encipher_only", "decipher_only")
        return x509.KeyUsage(**{f: on.get(f, False) for f in flags})
    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "basal test CA")])
    ca = (x509.CertificateBuilder(subject_name=ca_name, issuer_name=ca_name, public_key=ca_key.public_key(),
                                  serial_number=x509.random_serial_number(), **when)
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(usage(key_cert_sign=True, crl_sign=True), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    leaf = (x509.CertificateBuilder(subject_name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]),
                                    issuer_name=ca_name, public_key=key.public_key(),
                                    serial_number=x509.random_serial_number(), **when)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(usage(digital_signature=True), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                                                        x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                           critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    files = tmp_path / "ca.pem", tmp_path / "cert.pem", tmp_path / "key.pem"
    files[0].write_bytes(ca.public_bytes(pem))
    files[1].write_bytes(leaf.public_bytes(pem))
    files[2].write_bytes(key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return files


def serve(handle, tls=None):
    """A threaded server on 127.0.0.1 answering handle(path, body) -> (status, JSON); tls: (certificate, key) for
    https -> (the server, its URL, its log of paths)."""
    log = []

    class H(BaseHTTPRequestHandler):
        def reply(self):
            n = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(n) if n else b""
            log.append(self.path)
            status, out = handle(self.path, body)
            data = json.dumps(out).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = reply

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    if tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*tls)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"{'https' if tls else 'http'}://127.0.0.1:{srv.server_address[1]}", log


@pytest.fixture
def local_tls(tmp_path, monkeypatch):
    """An https replica on 127.0.0.1 whose CA only SSL_CERT_FILE names, with HTTP_PROXY / ALL_PROXY set to a proxy
    that answers 502 -> (its URL, its log, the proxy's log)."""
    ca, cert, key = tls_files(tmp_path)

    def replica(path, body):
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/v1/models":
            return 200, {"models": [{"name": "basal-stub", "temperature_per_prim": {}}]}
        if path == "/v1/completions":  # (think mode's vLLM server)
            return 200, {"choices": [{"text": "x"}], "usage": {"completion_tokens": 1}}
        return 200, {"model": "basal-stub", "answers": {q: ANSWER for q in json.loads(body)["questions"]}}
    rs, rurl, rlog = serve(replica, (cert, key))
    ps, purl, plog = serve(lambda path, body: (502, {"error": "the proxy cannot reach " + path}))
    for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(k, purl)
    for k in ("NO_PROXY", "no_proxy", "SSL_CERT_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    yield rurl, rlog, plog
    rs.shutdown()
    ps.shutdown()


def test_the_basal_clients_verify_a_local_https_server_with_the_environments_certificates(local_tls, monkeypatch):
    """basal-calibrate and basal-fit-decisions --url, the Ollama / llama.cpp server backends, the basal-mcp bridge,
    think mode's and the chat sidecar's --think-url / --chat-url: each reaches the https server directly and verifies
    it with SSL_CERT_FILE's CA."""
    rurl, rlog, plog = local_tls
    assert fit_decisions.model_entry(rurl, None)["name"] == "basal-stub"
    out = asyncio.run(calibrate.over_http(rurl + "/v1/systemone", [{"state": "Doc", "questions": {"q": {}}}], 1))
    assert out[0]["answers"]["q"]["choice"] == "a"
    a = argparse.Namespace(url=rurl, model=None, calibration=None, no_calibration=True, api_key=None, mode=None,
                           revision=None)
    assert calibrate.http_context(a).base == rurl
    assert mcp_server.model_name(rurl) == "basal-stub"
    out = asyncio.run(mcp_server.remote(rurl)({"state": "Doc", "questions": {"q": {}}}))
    assert out["answers"]["q"]["choice"] == "a"
    monkeypatch.setattr(E, "AutoTokenizer", type("T", (), {"from_pretrained": staticmethod(lambda d: None)}))
    backend = E._HTTPLetters("model-dir", rurl)
    try:
        assert backend.http.get("/v1/models").status_code == 200
    finally:
        backend.http.close()
    car = think.Sidecar("model", url=rurl)
    car.wait_ready(timeout=5)
    assert asyncio.run(car.complete({"prompt": [1, 2], "max_tokens": 1}))[0] == {"text": "x"}
    chat = cs.ChatSidecar("m", "n", url=rurl)
    chat.wait_ready(timeout=5)

    async def relayed():
        try:
            return (await chat.client().get(rurl + "/v1/models")).status_code
        finally:
            await chat.client().aclose()
    assert asyncio.run(relayed()) == 200
    assert plog == [] and rlog.count("/health") == 2


def test_the_router_verifies_its_https_replicas_and_fallback_with_the_environments_certificates(local_tls):
    """basal-router's replicas are never reached through the proxy; an https replica, or a --fallback LLM on this
    machine, is still verified with SSL_CERT_FILE's CA."""
    rurl, rlog, plog = local_tls
    rt = R.Router([rurl], fallback={"url": rurl + "/v1", "model": "llm-x", "below": 0.6, "timeout": 5.0,
                                    "max_tokens": 64, "extra": {}})

    async def go():
        try:
            await rt.poll()
            fallback = await rt.fallback_client.get(rurl + "/v1/models")
            return set(rt.ready), fallback.status_code
        finally:
            await rt.client.aclose()
            await rt.fallback_client.aclose()
    assert asyncio.run(go()) == ({rurl}, 200) and plog == []


@pytest.mark.parametrize("module", ["loadtest", "run"])
def test_loadtest_and_run_verify_a_local_https_server_with_the_environments_certificates(module, local_tls,
                                                                                         monkeypatch, tmp_path):
    """Their client of an https --url on this machine: no proxy, SSL_CERT_FILE's CA."""
    import argparse
    import importlib
    mod = importlib.import_module(f"basal.{module}")
    rurl, rlog, plog = local_tls
    real, made = mod.httpx.AsyncClient, []

    class Made(Exception):
        pass

    def client(*a, **k):
        made.append(k)
        raise Made
    monkeypatch.setattr(mod.httpx, "AsyncClient", client)
    if module == "loadtest":
        monkeypatch.setattr(mod, "questions_or_exit", lambda p, n: [dict(state="s", question="q", options=["a", "b"])] * n)
    a = argparse.Namespace(url=rurl + "/v1/systemone", questions=[], synthetic=None, long_frac=0.0, seed=0,
                           questions_per_request=1, n_seq=1, n_conc=1, concurrency=1, early_exit=None, out=None,
                           determinism=0, input=str(tmp_path / "in.jsonl"), output=str(tmp_path / "out.jsonl"),
                           preset=None, lang=None)
    (tmp_path / "in.jsonl").write_text("")
    with pytest.raises(Made):
        asyncio.run(mod.run(a))

    async def get():  # (a client made with the same options)
        async with real(**made[0]) as c:
            return (await c.get(rurl + "/v1/models")).status_code
    assert asyncio.run(get()) == 200 and plog == []


def test_the_python_sdk_verifies_a_local_https_server_with_the_environments_certificates(local_tls):
    """basal-sdk's own http client (sync and async) of an https server on this machine: no proxy, SSL_CERT_FILE's CA."""
    from basal_sdk.client import AsyncBasal, Basal
    rurl, rlog, plog = local_tls
    with Basal(rurl) as c:
        assert c.health() == {"status": "ok"}

    async def go():
        async with AsyncBasal(rurl) as c:
            return await c.health()
    assert asyncio.run(go()) == {"status": "ok"} and plog == [] and rlog == ["/health", "/health"]
