"""GET /v1/capabilities (and /capabilities): what a server takes, from its own settings, with no path, key or host
name in it; the Python clients read it, and basal-router answers it from a ready replica."""
import asyncio
import json
from types import SimpleNamespace

import httpx
from starlette.testclient import TestClient
from test_http_status import AppServer, Engine, on_app

from basal import router as R
from basal.client import AsyncBasal, Basal
from basal.server import MAX_BRANCHES, MAX_REQUESTS, SERVED_TYPES, capabilities_payload


def get(srv, path="/v1/capabilities"):
    async def go(c):
        return await c.get(path)
    return asyncio.run(on_app(srv, go))


def test_a_default_server_says_what_it_takes():
    srv = AppServer(Engine())
    r = get(srv)
    assert r.status_code == 200
    c = r.json()
    assert c["model"] == "basal-test" and c["mode"] == "fast" and c["question_types"] == list(SERVED_TYPES)
    assert {"/v1/systemone", "/v1/decisions", "/v1/capabilities"} <= set(c["endpoints"]) and "/mcp" not in c["endpoints"]
    assert c["options"] == {"min": 2, "max": 10}  # (prompt format 1)
    req = c["request"]
    assert req["media"] == [] and req["detail"] == [] and req["think"] == [] and req["early_exit"] == []
    assert req["evidence"] is False and req["coverage"] == [] and req["max_error"] == []
    lim = c["limits"]
    assert lim["max_branches"] == MAX_BRANCHES and lim["max_requests"] == MAX_REQUESTS
    assert lim["context_tokens"] == 8192 and lim["request_timeout_s"] is None and lim["decisions_max_questions"] == 400
    assert get(srv, "/capabilities").json() == c


def test_the_served_features_and_limits_are_listed():
    srv = AppServer(Engine())
    srv.backend.policies = {"0.99": None, "0.999": None}
    srv.backend.media_kinds = ("image", "audio")
    srv.backend.max_codes = 20  # (an engine that reads fewer option codes than the model's format)
    srv.fmt, srv.max_options = 2, 255
    srv.think, srv.evidence = "auto", SimpleNamespace(available=True)
    srv.max_branches, srv.max_requests, srv.request_timeout = 64, 8, 30.0
    srv.cal = {"thresholds": {"0.05": {"per_type": {"choice": {"confidence": 0.9}}}, "0.01": {}},
               "conformal": {"levels": {"0.95": {}, "0.9": {}}}}
    c = capabilities_payload(srv, "eager", mcp=True, ui=True)
    assert c["options"]["max"] == 20 and {"/mcp", "/ui"} <= set(c["endpoints"])
    req = c["request"]
    assert req["media"] == ["image", "audio"] and req["detail"] == ["default", "high"]
    assert req["early_exit"] == ["0.99", "0.999"] and req["think"] == ["off", "auto", "force"]
    assert req["evidence"] is True and req["coverage"] == [0.9, 0.95] and req["max_error"] == [0.05]
    assert c["limits"]["max_branches"] == 64 and c["limits"]["max_requests"] == 8
    assert c["limits"]["request_timeout_s"] == 30.0
    srv.cal_mismatch = "the calibration was fitted on another model"  # (its thresholds do not hold here)
    assert capabilities_payload(srv, "eager")["request"]["max_error"] == []
    assert capabilities_payload(srv, "eager")["request"]["coverage"] == []


def test_the_3_0_request_fields_and_the_response_cache_are_reported():
    """trace, errors (per_question), media as multipart parts (with media) and the response cache: a client finds
    each in the payload, and the server takes every value it lists."""
    from basal.response_cache import ResponseCache
    srv = AppServer(Engine())
    c = capabilities_payload(srv, "fast")
    req = c["request"]
    assert req["trace"] == [False, True] and req["errors"] == ["request", "per_question"]
    assert req["media_upload"] == [] and c["limits"]["response_cache"] is None
    srv.backend.media_kinds = ("image",)
    srv.response_cache = ResponseCache(64 * 2**20, 30.0, "x")
    c = capabilities_payload(srv, "fast")
    assert c["request"]["media_upload"] == ["base64", "multipart"]
    assert c["limits"]["response_cache"] == {"max_bytes": 64 * 2**20, "ttl_s": 30.0}
    srv = AppServer(Engine())
    q = {"q": {"type": "choice", "instructions": "Which?", "criteria": ["a", "b"]}}

    async def go(cl):
        out = []
        for trace in req["trace"]:
            for errors in req["errors"]:
                out.append(await cl.post("/v1/systemone", json={"state": "s", "questions": q, "trace": trace,
                                                                "errors": errors}))
        return out
    rs = asyncio.run(on_app(srv, go))
    assert [r.status_code for r in rs] == [200] * 4 and ["trace" in r.json() for r in rs] == [False, False, True, True]


def test_no_path_key_or_host_is_given(tmp_path):
    srv = AppServer(Engine())
    srv.name = "basal-2.0-mini"
    srv.api_keys, srv.model_path = str(tmp_path / "keys.json"), str(tmp_path / "model")
    text = json.dumps(capabilities_payload(srv, "fast"))
    assert str(tmp_path) not in text and "keys.json" not in text and "127.0.0.1" not in text


def test_the_python_clients_read_it():
    body = {"model": "m", "question_types": ["choice"]}

    def handler(req):
        assert req.url.path == "/v1/capabilities"
        return httpx.Response(200, json=body)
    assert Basal("http://basal", transport=httpx.MockTransport(handler)).capabilities() == body

    async def go():
        async with AsyncBasal("http://basal", transport=httpx.MockTransport(handler)) as c:
            return await c.capabilities()
    assert asyncio.run(go()) == body


def test_the_router_answers_it_from_a_ready_replica():
    seen = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append((req.url.path, req.headers.get("x-api-key")))
        return httpx.Response(200, json={"model": "m", "question_types": ["choice"]})
    rt = R.Router(["http://a"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(rt, poll_s=60)) as c:
        asyncio.run(rt.poll())
        a = c.get("/v1/capabilities", headers={"X-API-Key": "k"})
        b = c.get("/capabilities")
    assert a.status_code == b.status_code == 200 and a.json()["model"] == "m"
    assert seen == [("/v1/capabilities", "k"), ("/capabilities", None)]  # (the client's key passed on, as for models)


def test_the_router_adds_its_own_limits_and_options(tmp_path):
    """Through basal-router the replica's capabilities gain "router": the router's limits (which apply first) and its
    options, with no URL, path or key; /v1/models stays the replica's as it came."""
    import hashlib

    from basal.auth import ApiKeys

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/models":
            return httpx.Response(200, content=b'{"models": [{"name": "m"}]}')
        return httpx.Response(200, json={"model": "m", "limits": {"max_requests": 1024}})
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"name": "a", "sha256": hashlib.sha256(b"ka").hexdigest()}]}))
    rt = R.Router(["http://a", "http://b"], transport=httpx.MockTransport(handler), max_requests=7, max_per_key=2,
                  prefix_affinity=True, escalate=["http://big"], below=0.8, timeout=30.0)
    with TestClient(R.app(rt, poll_s=60, max_body=1000, keys=ApiKeys(path))) as c:
        asyncio.run(rt.poll())
        caps = c.get("/v1/capabilities", headers={"X-API-Key": "ka"}).json()
        models = c.get("/v1/models", headers={"X-API-Key": "ka"})
    assert caps["model"] == "m" and caps["limits"] == {"max_requests": 1024}  # (the replica's, kept)
    assert caps["router"] == {"replicas": 2, "ready": 2, "homogeneous": True, "max_requests": 7,
                              "max_requests_per_key": 2, "max_body_bytes": 1000, "api_keys": True,
                              "replica_timeout_s": 30.0, "load_factor": 1.25, "prefix_affinity": True,
                              "state_holders": False, "cascade_levels": 2, "blend_models": None,
                              "fallback": False, "routes": []}
    assert "http" not in json.dumps(caps["router"]) and models.content == b'{"models": [{"name": "m"}]}'
    plain = R.Router(["http://a"], transport=httpx.MockTransport(handler))
    with TestClient(R.app(plain, poll_s=60)) as c:
        asyncio.run(plain.poll())
        r = c.get("/capabilities").json()["router"]
    assert r["api_keys"] is False and r["prefix_affinity"] is False and r["cascade_levels"] is None
    assert r["max_requests"] == 1024 and r["max_requests_per_key"] is None


def test_the_state_cache_and_its_disk_tier_are_reported():
    """"state_cache": null without one (or one the engine leaves off); its budget, and its disk tier's or null
    (--state-cache-dir; also null while another server holds DIR, as the cache then has no disk tier)."""
    from basal.engine import StateCache
    srv = AppServer(Engine())
    assert get(srv).json()["state_cache"] is None
    srv.backend.state_cache = StateCache(3 * 2**30)
    assert get(srv).json()["state_cache"] == {"budget_bytes": 3 * 2**30, "disk": None}
    srv.backend.state_cache.disk = SimpleNamespace(budget=20 * 2**30)
    assert capabilities_payload(srv, "fast")["state_cache"] == {"budget_bytes": 3 * 2**30,
                                                                 "disk": {"budget_bytes": 20 * 2**30}}
    srv.backend.state_cache_off = True  # (--state-cache-gb given, the engine's request path without a cache)
    assert capabilities_payload(srv, "fast")["state_cache"] is None
