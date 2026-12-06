"""basal-serve --ui full with --api-keys: a kept request (its text and answer, GET /ui/request/<id>) is read by the key
that made it or by an admin key, never by another client's key; without --api-keys the page stays open as before."""
import asyncio
import hashlib
import json

import pytest
from test_ui import app_of, on

from tests.test_http_status import BODY

KEYS = {"alice": ("bsl_alice-secret", False), "bob": ("bsl_bob-secret", False), "ops": ("bsl_ops-secret", True)}


def keyfile(tmp_path):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": n, "sha256": hashlib.sha256(s.encode()).hexdigest(), "admin": a}
                                         for n, (s, a) in KEYS.items()]}))
    return path


@pytest.mark.parametrize("form", ["bearer", "x-api-key"])
def test_another_clients_key_cannot_read_a_kept_request(tmp_path, form):
    keys = keyfile(tmp_path)
    srv, u, app = app_of(["--api-keys", str(keys)], keys=keys, full=True)

    def auth(name):
        secret = KEYS[name][0]
        return {"Authorization": f"Bearer {secret}"} if form == "bearer" else {"X-API-Key": secret}

    async def go(c):
        await c.post("/v1/systemone", json=BODY, headers=auth("alice"))
        return {n: await c.get("/ui/request/1", headers=auth(n)) for n in KEYS}
    got = asyncio.run(on(srv, app, go))
    assert got["bob"].status_code == 403 and BODY["state"] not in got["bob"].text
    assert got["alice"].status_code == 200 and got["alice"].json()["request"] == BODY
    assert got["ops"].status_code == 200 and got["ops"].json()["request"] == BODY


def test_without_api_keys_the_kept_requests_stay_open():
    srv, u, app = app_of(full=True)

    async def go(c):
        await c.post("/v1/systemone", json=BODY)
        return await c.get("/ui/request/1")
    r = asyncio.run(on(srv, app, go))
    assert r.status_code == 200 and r.json()["request"] == BODY


@pytest.mark.parametrize("full", [False, True])
def test_a_client_key_sees_only_its_own_recent_requests(tmp_path, full):
    """GET /ui/state listed every key's recent requests (endpoint, status, latency, sizes) to any client key. Now a key
    that is not an admin key sees only the requests made with it; an admin key sees them all. The configuration
    (secrets hidden) and the telemetry stay open to every key, as SERVING.md says."""
    keys = keyfile(tmp_path)
    srv, u, app = app_of(["--api-keys", str(keys)], keys=keys, full=full)

    def auth(name):
        return {"Authorization": f"Bearer {KEYS[name][0]}"}

    async def go(c):
        for name, n in (("alice", 2), ("bob", 1)):
            for _ in range(n):
                assert (await c.post("/v1/systemone", json=BODY, headers=auth(name))).status_code == 200
        return {n: (await c.get("/ui/state", headers=auth(n))).json() for n in KEYS}
    got = asyncio.run(on(srv, app, go))
    assert [len(got[n]["recent"]) for n in ("alice", "bob", "ops")] == [2, 1, 3]
    if full:  # (the request ids: alice's are 1 and 2, bob's 3)
        assert [r[-1] for r in got["alice"]["recent"]] == [2, 1] and [r[-1] for r in got["bob"]["recent"]] == [3]
    for n in KEYS:
        assert got[n]["config"]["options"] and "telemetry" in got[n]
        assert all(KEYS[k][0] not in json.dumps(got[n]) for k in KEYS)


def test_free_text_handed_to_the_chat_server_is_shown_only_to_an_admin_key(tmp_path):
    """--chat-vllm-args is free text handed to vllm serve, which takes secrets of its own (--hf-token for a gated chat
    model); /ui/state showed it in full to every client key. Now a key that is not an admin key reads "(set)", an admin
    key the value; an option left empty stays empty, and without --api-keys the page shows it as before."""
    token = "hf_aBcDeF0123456789secret"
    keys = keyfile(tmp_path)
    given = f"--enable-prefix-caching --hf-token {token}"

    def options(argv, **kw):
        srv, u, app = app_of(argv, **kw)

        async def go(c):
            return {n: (await c.get("/ui/state", headers={"Authorization": f"Bearer {KEYS[n][0]}"})).json()
                    for n in KEYS}
        return {n: dict((o[0], o[1]) for o in st["config"]["options"]) for n, st in asyncio.run(on(srv, app, go)).items()}
    got = options(["--api-keys", str(keys), "--chat", "sidecar", "--chat-vllm-args", given], keys=keys)
    assert got["alice"]["chat_vllm_args"] == got["bob"]["chat_vllm_args"] == "(set)"
    assert got["ops"]["chat_vllm_args"] == given
    assert got["alice"]["chat"] == got["ops"]["chat"] == "sidecar"  # (the other options as before)
    assert options(["--api-keys", str(keys)], keys=keys)["alice"]["chat_vllm_args"] == ""
    assert options(["--chat", "sidecar", "--chat-vllm-args", given])["alice"]["chat_vllm_args"] == given


def test_two_keys_with_one_name_do_not_read_each_others_requests(tmp_path):
    """--ui full checked a kept request's owner by its key's name: two keys under one name (a rotation, or "") read
    each other's requests. The owner is now the key itself (its digest)."""
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "prod", "sha256": hashlib.sha256(s.encode()).hexdigest()}
                                         for s in ("bsl_old", "bsl_new")]}))
    srv, u, app = app_of(["--api-keys", str(path)], keys=path, full=True)

    async def go(c):
        await c.post("/v1/systemone", json=BODY, headers={"Authorization": "Bearer bsl_old"})
        return [await c.get("/ui/request/1", headers={"Authorization": f"Bearer {s}"}) for s in ("bsl_old", "bsl_new")]
    old, new = asyncio.run(on(srv, app, go))
    assert old.status_code == 200 and new.status_code == 403 and BODY["state"] not in new.text


def test_a_kept_multipart_request_keeps_its_json_and_each_files_size_not_its_bytes():
    """--ui full kept a multipart request's raw bytes, and GET /ui/request/<id> decoded its binary files as text on
    the event loop (a ~160 MB upload froze the server and answered ~350 MB of JSON). It now keeps the request's JSON
    with each file's type and size."""
    srv, u, app = app_of(full=True)
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 40

    async def go(c):
        await c.post("/v1/systemone", files=[("request", (None, json.dumps(BODY), "application/json")),
                                             ("media", ("a.png", png, "image/png"))])
        return await c.get("/ui/request/1")
    r = asyncio.run(on(srv, app, go))
    assert r.status_code == 200
    got = r.json()["request"]
    assert got["state"] == BODY["state"] and got["media"] == [{"type": "image", "bytes": len(png)}]
    assert len(r.content) < 4096 and "�" not in r.text and u.kept_bytes < 4096
