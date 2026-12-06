import hashlib
import json
import os

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from basal.auth import ApiKeys, protect


def fixture(tmp_path, keys=True, cors=()):
    secret, admin = "bsl_test-secret", "bsl_admin-secret"
    path = tmp_path / "keys.json"
    if keys:
        path.write_text(json.dumps({"keys": [{"name": "user", "sha256": hashlib.sha256(secret.encode()).hexdigest(),
                                              "admin": False},
                                             {"name": "admin", "sha256": hashlib.sha256(admin.encode()).hexdigest(),
                                              "admin": True}]}))

    async def endpoint(_):
        return JSONResponse({"ok": True})

    async def stream(_):
        async def chunks():
            yield b"a"
            yield b"b"
        return StreamingResponse(chunks())

    app = Starlette(routes=[Route("/data", endpoint), Route("/stream", stream), Route("/mcp", stream),
                            Route("/health", endpoint)])
    return TestClient(protect(app, ApiKeys(path) if keys else None, cors)), path, secret, admin


def test_open_and_health(tmp_path):
    client, _, _, _ = fixture(tmp_path, keys=False)
    assert client.get("/data").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/v1/keys").status_code == 404  # served only with --api-keys, as in 2.4.1


def test_keys_authenticate_health_and_stream(tmp_path):
    client, _, key, _ = fixture(tmp_path)
    assert client.get("/data").json() == {"error": "missing or invalid API key", "code": "UNAUTHORIZED"}
    assert client.get("/data", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/data", headers={"Authorization": f"Bearer {key}"}).status_code == 200
    assert client.get("/data", headers={"X-API-Key": key}).status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/stream", headers={"X-API-Key": key}).content == b"ab"
    assert client.get("/mcp", headers={"X-API-Key": key}).content == b"ab"


def test_revocation_live_and_admin_usage(tmp_path, monkeypatch):
    import basal.auth as auth
    now = [100.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: now[0])
    client, path, key, admin = fixture(tmp_path)
    assert client.get("/v1/keys", headers={"X-API-Key": key}).status_code == 403
    assert client.get("/v1/keys", headers={"X-API-Key": key}).json()["code"] == "FORBIDDEN"
    usage = client.get("/v1/keys", headers={"X-API-Key": admin}).json()["keys"]
    assert next(item for item in usage if item["name"] == "user")["last_used"] is not None
    path.write_text('{"keys": []}')
    now[0] += auth.STAT_S  # (the file is looked at once a second at most: the change takes effect within it)
    assert client.get("/data", headers={"X-API-Key": key}).status_code == 401


def test_an_unchanged_key_file_is_neither_looked_at_on_every_request_nor_parsed_again(tmp_path, monkeypatch):
    """Each key check stat'ed the key file, and an unchanged one was read and parsed again every 2 s. Now: one stat a
    second at most, and the text is read again only while the file is within COARSE_S of its mtime (a filesystem
    with coarse mtimes could hide a second write), parsed again only if it changed; once older, not read at all."""
    import basal.auth as auth
    now, wall = [100.0], [5000.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(auth.time, "time", lambda: wall[0])
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "user", "sha256": hashlib.sha256(b"k").hexdigest()}]}))
    os.utime(path, (wall[0], wall[0]))
    keys = ApiKeys(path)
    import basal.textio as textio
    stats, reads, parses = [], [], []
    real_stat, real_read, real_loads = os.stat, textio.read_text, json.loads
    monkeypatch.setattr(auth.os, "stat", lambda p, *a, **k: stats.append(1) or real_stat(p, *a, **k))
    monkeypatch.setattr(textio, "read_text", lambda *a, **k: reads.append(1) or real_read(*a, **k))
    monkeypatch.setattr(auth.json, "loads", lambda t, *a, **k: parses.append(1) or real_loads(t, *a, **k))
    assert keys.check("k")["name"] == "user" and (len(stats), len(reads), len(parses)) == (1, 1, 1)
    for _ in range(100):
        assert keys.check("k")["name"] == "user"
    assert (len(stats), len(reads), len(parses)) == (1, 1, 1)  # (within the second: not looked at)
    now[0] += 1.0
    assert keys.check("k")["name"] == "user" and (len(stats), len(reads), len(parses)) == (2, 2, 1)  # (still near its
    wall[0] += 3.0  # mtime: read again, the same text, not parsed)
    now[0] += 1.0
    assert keys.check("k")["name"] == "user" and (len(stats), len(reads), len(parses)) == (3, 3, 1)
    for _ in range(5):  # (read once older than COARSE_S: the signature now says it all)
        now[0] += 3.0
        assert keys.check("k")["name"] == "user"
    assert (len(stats), len(reads), len(parses)) == (8, 3, 1)


def test_key_file_reloads_after_two_seconds_even_with_same_signature(tmp_path, monkeypatch):
    import basal.auth as auth

    path = tmp_path / "keys.json"
    old_key, new_key = "old-secret", "new-secret"
    def contents(key):
        return json.dumps({"keys": [{"name": "user", "sha256": hashlib.sha256(key.encode()).hexdigest()}]})

    path.write_text(contents(old_key))
    keys = ApiKeys(path)
    now = 100.0
    monkeypatch.setattr(auth.time, "monotonic", lambda: now)
    stat = path.stat()
    assert keys.check(old_key)["name"] == "user"

    path.write_text(contents(new_key))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    assert path.stat().st_ino == stat.st_ino
    now += 2.1
    assert keys.check(old_key) is None
    assert keys.check(new_key)["name"] == "user"


def test_invalid_file_fails_closed(tmp_path):
    client, path, _, _ = fixture(tmp_path)
    path.write_text("invalid")
    assert client.get("/data").status_code == 401
    assert client.get("/health").status_code == 200


def test_a_key_record_needs_a_name_of_its_own_and_the_key_itself_is_never_kept(tmp_path):
    """Not a bug (NET-02): the claim was that a record without a name is named by its key, so the raw key would show
    on the UI and in the decision log. A record's "name" must be a string or the whole file is invalid (every key
    refused), and a key is stored and matched only as its sha256 digest (auth.py, ApiKeys._load and check)."""
    key = "bsl_test-secret-of-a-client"
    digest = hashlib.sha256(key.encode()).hexdigest()
    path = tmp_path / "keys.json"
    for record in ({"sha256": digest}, {"name": None, "sha256": digest}, {"name": 5, "sha256": digest}):
        path.write_text(json.dumps({"keys": [record]}))
        assert ApiKeys(path).check(key) is None
    path.write_text(json.dumps({"keys": [{"name": "svc", "sha256": digest}]}))
    record = ApiKeys(path).check(key)
    assert record["name"] == "svc" and key not in json.dumps(record)


def test_cors_preflight_only_allowed_origin(tmp_path):
    client, _, _, _ = fixture(tmp_path, cors=("https://allowed.example",))
    headers = {"Origin": "https://allowed.example", "Access-Control-Request-Method": "POST"}
    response = client.options("/data", headers=headers)
    assert response.headers["access-control-allow-origin"] == "https://allowed.example"
    request_id = client.options("/data", headers={**headers, "Access-Control-Request-Headers": "X-Request-Id"})
    assert "x-request-id" in request_id.headers["access-control-allow-headers"].lower()
    response = client.options("/data", headers={**headers, "Origin": "https://other.example"})
    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_allows_delete_for_an_mcp_session(tmp_path):
    """An MCP client ends its session with DELETE /mcp (with Mcp-Session-Id): the preflight allowed GET, POST and
    OPTIONS only, so a browser client of an allowed origin could not even send it."""
    client, _, _, _ = fixture(tmp_path, cors=("https://allowed.example",))
    r = client.options("/mcp", headers={"Origin": "https://allowed.example", "Access-Control-Request-Method": "DELETE",
                                        "Access-Control-Request-Headers": "mcp-session-id"})
    assert r.status_code == 200 and "DELETE" in r.headers["access-control-allow-methods"]


def test_a_browser_client_may_read_retry_after_and_the_cache_header(tmp_path):
    """A browser's fetch hides every response header CORS does not expose: the TypeScript client could not read the
    Retry-After of a 429 / 503 or x-basal-cache cross-origin."""
    client, _, key, _ = fixture(tmp_path, cors=("https://allowed.example",))
    r = client.get("/data", headers={"Origin": "https://allowed.example", "X-API-Key": key})
    exposed = {h.strip().lower() for h in r.headers["access-control-expose-headers"].split(",")}
    assert {"retry-after", "x-basal-cache", "x-request-id"} <= exposed


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_api_key_file_with_or_without_a_bom(tmp_path, encoding):
    secret = "s3cret-key"
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "ci", "sha256": hashlib.sha256(secret.encode()).hexdigest()}]}),
                    encoding=encoding)
    assert ApiKeys(path).check(secret) is not None


@pytest.mark.parametrize("rewrite", ["truncated", "removed"])
def test_a_key_file_being_rewritten_keeps_its_keys_for_two_seconds(tmp_path, monkeypatch, capsys, rewrite):
    """A file rewritten in place is empty for a moment (and one replaced is missing): every key was refused (401)
    until it was read again. Its last keys now stay for auth.GRACE_S; a file that stays unreadable longer revokes
    them, and says so once."""
    import basal.auth as auth

    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "user", "sha256": hashlib.sha256(b"bsl_k").hexdigest()}]}))
    now = [100.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: now[0])
    keys = ApiKeys(path)
    assert keys.check("bsl_k")["name"] == "user"
    path.write_text("") if rewrite == "truncated" else path.unlink()
    now[0] += 2.5  # (read again: the 2 s of an unchanged signature are over)
    assert keys.check("bsl_k")["name"] == "user" and capsys.readouterr().err == ""
    now[0] += auth.GRACE_S / 2
    assert keys.check("bsl_k")["name"] == "user"
    now[0] += auth.GRACE_S
    assert keys.check("bsl_k") is None and keys.check("bsl_k") is None
    assert capsys.readouterr().err.count("cannot read API key file") == 1
    path.write_text(json.dumps({"keys": [{"name": "user", "sha256": hashlib.sha256(b"bsl_k").hexdigest()}]}))
    assert keys.check("bsl_k")["name"] == "user"


def test_a_key_beyond_ascii_authenticates_as_its_utf8_bytes(tmp_path):
    """A key with a character beyond ASCII never authenticated: the header was decoded as latin-1, then hashed as
    UTF-8, so its digest was never the file's (the sha256 of the key's UTF-8 bytes, as `printf %s KEY | sha256sum`
    gives it). The header's bytes are now hashed as they came."""
    secret = "zażółć-gęślą-jaźń"
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "pl", "sha256": hashlib.sha256(secret.encode()).hexdigest()}]}))

    async def endpoint(_):
        return JSONResponse({"ok": True})
    client = TestClient(protect(Starlette(routes=[Route("/data", endpoint)]), ApiKeys(path)))
    assert client.get("/data", headers={"X-API-Key": secret.encode()}).status_code == 200
    assert client.get("/data", headers={"Authorization": b"Bearer " + secret.encode()}).status_code == 200
    assert client.get("/data", headers={"X-API-Key": secret.encode("latin-1", "replace")}).status_code == 401

