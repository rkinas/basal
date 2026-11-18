"""--response-cache-mb: a request answered before gets the same response bytes again without the engine (x-basal-cache:
hit), under its own key (path, body bytes, the server's identity); errors are not kept; --response-cache-ttl and the
size bound drop entries; /metrics counts it; a hit writes the request's decision-log lines again. Through basal-serve's
app on the stub engine."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from test_calibrate import StubBackend
from test_http_status import AppServer, on_app

from basal import server as S
from basal.response_cache import ResponseCache

Q = {"type": "choice", "instructions": "Which team?", "criteria": {"a": "billing ~0.6", "b": "shipping ~0.3",
                                                                  "c": "other ~0.1"}}
BODY = {"state": "I was charged twice.", "questions": {"team": Q,
                                                        "urgent": {"type": "noul", "criteria": {"true": "Yes ~0.8",
                                                                                                "false": "No ~0.2"}}}}


class Counting(StubBackend):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def run_shared(self, groups, policy=None):
        self.calls += 1
        return super().run_shared(groups, policy)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def server(mb=1.0, ttl=600.0, clock=None):
    srv = AppServer(Counting())
    srv.response_cache = None if mb is None else ResponseCache(int(mb * 2**20), ttl, "test", clock or Clock())
    return srv


def send(srv, *calls):
    """Each call: (path, body as bytes or a JSON value) -> the responses, in order, on one app."""
    async def go(c):
        out = []
        for path, body in calls:
            content = body if isinstance(body, bytes) else json.dumps(body).encode()
            out.append(await c.post(path, content=content, headers={"content-type": "application/json"}))
        return out
    return asyncio.run(on_app(srv, go))


def latency_free(r):
    d = r.json()
    d["usage"].pop("latency_ms", None)
    return d


def test_a_hit_is_the_same_bytes_without_the_engine():
    srv = server()
    miss, hit = send(srv, ("/v1/systemone", BODY), ("/v1/systemone", BODY))
    assert miss.status_code == hit.status_code == 200
    assert hit.content == miss.content  # byte for byte, usage included
    assert miss.headers["x-basal-cache"] == "miss" and hit.headers["x-basal-cache"] == "hit"
    assert hit.headers["content-type"] == miss.headers["content-type"] == "application/json"
    assert srv.backend.calls == 1 and srv.response_cache.hits == 1 and srv.response_cache.misses == 1


def test_the_cache_does_not_change_what_is_computed():
    """The response a server with the cache computes is the one a server without it computes (the stub engine is
    deterministic; usage.latency_ms is the time of each run)."""
    off = send(server(mb=None), ("/v1/systemone", BODY))[0]
    on = send(server(), ("/v1/systemone", BODY))[0]
    assert "x-basal-cache" not in off.headers and latency_free(on) == latency_free(off)
    assert json.dumps(on.json()["answers"]) == json.dumps(off.json()["answers"])


@pytest.mark.parametrize("other", [
    dict(BODY, lang="en"), dict(BODY, state="I was charged twice!"), dict(BODY, questions={"team": Q}),
    dict(BODY, trace=True), json.dumps(BODY, indent=1).encode()])
def test_another_body_is_another_key(other):
    srv = server()
    a, b = send(srv, ("/v1/systemone", BODY), ("/v1/systemone", other))
    assert b.headers["x-basal-cache"] == "miss" and srv.backend.calls == 2


def test_paths_have_keys_of_their_own():
    srv = server()
    dec = {"input": "I was charged twice.", "questions": [{"type": "choice", "instructions": "Team?", "choices": [
        {"value": "a", "description": "billing ~0.6"}, {"value": "b", "description": "other ~0.4"}]}]}
    r = send(srv, ("/v1/systemone", BODY), ("/v1/basal", BODY), ("/v1/decisions", dec), ("/v1/decisions", dec))
    assert [x.headers["x-basal-cache"] for x in r] == ["miss", "miss", "miss", "hit"]
    assert r[3].content == r[2].content and "answers" in r[3].json()


def test_errors_are_not_kept():
    srv = server()
    bad = {"state": "x", "questions": {"q": {"type": "colour"}}}
    r = send(srv, ("/v1/systemone", bad), ("/v1/systemone", bad))
    assert [x.status_code for x in r] == [422, 422] and len(srv.response_cache.entries) == 0
    assert srv.response_cache.misses == 2 and srv.response_cache.hits == 0


def test_ttl_and_size_drop_entries():
    clock = Clock()
    srv = server(ttl=10, clock=clock)
    send(srv, ("/v1/systemone", BODY))
    clock.t = 9.9
    assert send(srv, ("/v1/systemone", BODY))[0].headers["x-basal-cache"] == "hit"
    clock.t = 10.0
    assert send(srv, ("/v1/systemone", BODY))[0].headers["x-basal-cache"] == "miss"
    assert srv.response_cache.evicted["ttl"] == 1
    cache = ResponseCache(3 * 1000, 600, "t", Clock())  # (room for two of the responses below)
    for k in (b"a", b"b", b"c"):
        cache.put(k, b"x" * 1000)
    assert list(cache.entries) == [b"b", b"c"] and cache.evicted["size"] >= 1 and cache.bytes <= cache.max_bytes
    cache.get(b"b")  # (used: the least recently used is now c)
    cache.put(b"d", b"x" * 1000)
    assert list(cache.entries) == [b"b", b"d"]
    cache.put(b"big", b"x" * 5000)  # (larger than the whole cache: not kept, nothing dropped for it)
    assert b"big" not in cache.entries and list(cache.entries) == [b"b", b"d"]


def test_metrics_count_the_cache():
    srv = server()
    send(srv, ("/v1/systemone", BODY), ("/v1/systemone", BODY))

    async def go(c):
        return (await c.get("/metrics")).text
    m = asyncio.run(on_app(srv, go))
    assert "basal_response_cache_hits_total 1" in m and "basal_response_cache_misses_total 1" in m
    assert "basal_response_cache_entries 1" in m and 'basal_response_cache_evictions_total{reason="ttl"} 0' in m
    off = server(mb=None)
    assert "basal_response_cache" not in asyncio.run(on_app(off, go))


class Log:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text)


def test_a_hit_writes_the_requests_log_line_again():
    srv = server()
    srv.log = Log()
    send(srv, ("/v1/systemone", BODY), ("/v1/systemone", BODY))
    first, again = (json.loads(x) for x in srv.log.lines)
    assert len(srv.log.lines) == 2 and list(first) + ["cache"] == list(again) and again["cache"] == "hit"
    assert {k: v for k, v in first.items() if k != "ts"} == {k: v for k, v in again.items() if k not in ("ts", "cache")}


def test_the_key_holds_the_servers_identity():
    a = SimpleNamespace(response_cache_mb=1.0, response_cache_ttl=None, mode="fast", orders=None)

    def built(**kw):
        srv = SimpleNamespace(name="m", revision="r1", model_files="f1", adapter=None, cal={"thresholds": {}})
        for k, v in kw.items():
            setattr(srv, k, v)
        return S.response_cache(srv, a).key("/v1/systemone", b"{}")
    assert built() == built()
    assert built(cal={"thresholds": {"0.05": {}}}) != built() and built(model_files="f2") != built()
    assert S.response_cache(SimpleNamespace(), SimpleNamespace(response_cache_mb=None)) is None


def test_clients_of_different_api_keys_never_share_an_entry(tmp_path):
    """With --api-keys the key a client presented is part of the entry's key: the same body sent with another key is
    a miss (computed again), and with the same key a hit; X-API-Key and Authorization name one key alike."""
    import hashlib

    from basal.auth import ApiKeys, protect
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": n, "sha256": hashlib.sha256(s.encode()).hexdigest()}
                                         for n, s in (("a", "secret-a"), ("b", "secret-b"))]}))
    srv = server()

    async def go(c):
        out = []
        for headers in ({"Authorization": "Bearer secret-a"}, {"Authorization": "Bearer secret-b"},
                        {"X-API-Key": "secret-a"}, {"Authorization": "Bearer secret-b"}):
            out.append(await c.post("/v1/systemone", json=BODY, headers=headers))
        return out
    r = asyncio.run(on_app(srv, go, decorate=lambda app: protect(app, ApiKeys(path))))
    assert [x.status_code for x in r] == [200] * 4
    assert [x.headers["x-basal-cache"] for x in r] == ["miss", "miss", "hit", "hit"]
    assert srv.backend.calls == 2 and len(srv.response_cache.entries) == 2


def test_options():
    a = S.parser().parse_args(["--response-cache-mb", "64"])
    assert a.response_cache_mb == 64 and a.response_cache_ttl is None
    with pytest.raises(SystemExit):
        S.parser().parse_args(["--response-cache-mb", "0"])
    a = S.parser().parse_args(["--mode", "eager", "--response-cache-ttl", "5"])
    with pytest.raises(SystemExit, match="--response-cache-ttl needs --response-cache-mb"):
        S.serve_options(a)


# multipart/form-data (3.0): keyed by its parts as the server reads them, not by its boundary

def form(boundary, request, image, name="photo.png"):
    """A multipart body with this boundary: the request part, then one image part."""
    b = boundary.encode()
    return (b"--" + b + b'\r\nContent-Disposition: form-data; name="request"\r\nContent-Type: application/json\r\n\r\n'
            + json.dumps(request).encode() + b"\r\n--" + b
            + f'\r\nContent-Disposition: form-data; name="media"; filename="{name}"\r\nContent-Type: image/png\r\n\r\n'
            .encode() + image + b"\r\n--" + b + b"--\r\n")


def test_the_same_multipart_request_with_another_boundary_is_a_hit():
    import base64

    import httpx
    from test_media import png
    from test_multipart import MediaApp
    image = base64.b64decode(png())
    request = {"state": "", "lang": "en", "questions": {"q": {"type": "noul", "instructions": "A receipt?"}}}
    srv = MediaApp()
    srv.response_cache = ResponseCache(2**20, 600.0, "test", Clock())
    sent = [("b1", request, image, "photo.png"), ("b2", request, image, "photo.png"),
            ("b3", request, image, "other-name.png"),                       # (a file name does not count)
            ("b4", dict(request, lang="pl"), image, "photo.png"),           # another request part: another key
            ("b5", request, base64.b64decode(png(w=12)), "photo.png")]      # another image: another key

    async def go():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.http_app(srv, "eager")),
                                         base_url="http://basal") as c:
                return [await c.post("/v1/systemone", content=form(*s),
                                     headers={"content-type": f"multipart/form-data; boundary={s[0]}"}) for s in sent]
        finally:
            worker.cancel()
    r = asyncio.run(go())
    assert [x.status_code for x in r] == [200] * 5, [x.text for x in r]
    assert [x.headers["x-basal-cache"] for x in r] == ["miss", "hit", "hit", "miss", "miss"]
    assert r[1].content == r[2].content == r[0].content and len(srv.calls) == 3


def test_unicode_log_bytes_count_towards_response_cache_budget():
    cache = ResponseCache(2000)
    cache.put(b"long", b"{}", [{"text": "🚀" * 1000}])
    assert cache.get(b"long") is None
    cache.put(b"short", b"{}", [{"text": "łódź"}])
    assert json.loads(cache.get(b"short")[1][0])["text"] == "łódź"
