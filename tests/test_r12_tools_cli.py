"""Regression tests for CLI URL handling, selfcheck validation, identity/ordercheck preflight, and checkpoint tools."""
import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from basal import (attach, bench, chat_sidecar, finetune, fit_decisions as fd, fold, identity, ordercheck,
                   run as run_mod, selfcheck)
from tests.test_attach import TEMPLATE, qwen, tokenizer
from tests.test_run_batch import SIMPLE, args as run_args, read as read_jsonl, write as write_jsonl


# -- 1. basal-run query preservation on /v1/models and /v1/capabilities, and fragment rejection ------------------------

def test_run_resume_preserves_query_on_probes_and_refuses_different_deployment(tmp_path):
    """Probing /v1/models and /v1/capabilities preserves ?query so resuming against another query-selected deployment
    is refused rather than mixing answers from two deployments."""
    write_jsonl(tmp_path / "in.jsonl", [dict(SIMPLE, id=0, state="row 0"), dict(SIMPLE, id=1, state="row 1")])
    probe_urls = []
    first_posts = [0]

    def handler(req):
        u = urlsplit(str(req.url))
        dep = parse_qs(u.query).get("deployment", ["default"])[0]
        if req.method == "GET":
            probe_urls.append(str(req.url))
            if u.path == "/v1/models":
                return httpx.Response(200, json={"models": [{"name": dep, "mode": "eager"}]})
            if u.path == "/v1/capabilities":
                return httpx.Response(200, json={"version": "3.0.5"})
            return httpx.Response(404)
        if dep == "first":
            first_posts[0] += 1
            if first_posts[0] == 2:
                return httpx.Response(503, text="Starting")
        return httpx.Response(200, json={
            "model": dep,
            "usage": {"latency_ms": 1.0},
            "answers": {"q": {"type": "choice", "choice": "0", "confidence": 0.9,
                              "probabilities": {"0": 0.9, "1": 0.1}}},
        })

    a1 = run_args(tmp_path, concurrency=1, stop_after=1)
    a1.url = "http://127.0.0.1:8000/v1/systemone?deployment=first"
    with pytest.raises(run_mod.ServerGone):
        asyncio.run(run_mod.run(a1, transport=httpx.MockTransport(handler)))

    assert "http://127.0.0.1:8000/v1/models?deployment=first" in probe_urls
    assert "http://127.0.0.1:8000/v1/capabilities?deployment=first" in probe_urls
    assert [r["id"] for r in read_jsonl(tmp_path / "out.jsonl.part")] == [0]

    a2 = run_args(tmp_path, concurrency=1, stop_after=1)
    a2.url = "http://127.0.0.1:8000/v1/systemone?deployment=second"
    with pytest.raises(SystemExit, match="another server"):
        asyncio.run(run_mod.run(a2, transport=httpx.MockTransport(handler)))

    assert "http://127.0.0.1:8000/v1/models?deployment=second" in probe_urls
    assert "http://127.0.0.1:8000/v1/capabilities?deployment=second" in probe_urls
    assert not (tmp_path / "out.jsonl").exists()


def test_run_preserves_trailing_slash_in_query_and_rejects_fragments(tmp_path):
    """basal-run preserves trailing '/' inside query values and rejects '#' fragments before locking or writing."""
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if req.url.path == "/api/v1/models":
            return httpx.Response(200, json={"models": [{"name": "m"}]})
        if req.url.path == "/api/v1/capabilities":
            return httpx.Response(200, json={"version": "3.0.5"})
        return httpx.Response(404)

    async def probe():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await run_mod.served_models(c, "http://127.0.0.1:8000/api/v1/decide/?tenant=a/")

    res = asyncio.run(probe())
    assert res == {"models": [{"name": "m"}]}
    assert seen == [
        "http://127.0.0.1:8000/api/v1/models?tenant=a/",
        "http://127.0.0.1:8000/api/v1/capabilities?tenant=a/",
    ]

    write_jsonl(tmp_path / "in.jsonl", [SIMPLE])
    for bad in ("http://127.0.0.1:8000/v1/systemone#frag", "http://127.0.0.1:8000/v1/systemone?k=1#"):
        a = run_args(tmp_path, concurrency=1)
        a.url = bad
        with pytest.raises(SystemExit, match="fragment"):
            asyncio.run(run_mod.run(a, transport=httpx.MockTransport(handler)))
        assert not (tmp_path / "out.jsonl.lock").exists()
        assert not (tmp_path / "out.jsonl.part").exists()


def test_run_served_models_preserves_reverse_proxy_v1_prefix_for_decisions():
    """A reverse-proxy path containing an earlier '/v1/' segment preserves that prefix when probing /v1/models."""
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if req.url.path == "/v1/proxy/v1/models":
            return httpx.Response(200, json={"models": [{"name": "m"}]})
        if req.url.path == "/v1/proxy/v1/capabilities":
            return httpx.Response(200, json={"version": "3.0.5"})
        return httpx.Response(404)

    async def probe(target):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await run_mod.served_models(c, target)

    for target in (
        "http://127.0.0.1:8000/v1/proxy/v1/decisions?deployment=first",
        "http://127.0.0.1:8000/v1/proxy/v1/custom?deployment=first",
    ):
        seen.clear()
        res = asyncio.run(probe(target))
        assert res == {"models": [{"name": "m"}]}
        assert seen == [
            "http://127.0.0.1:8000/v1/proxy/v1/models?deployment=first",
            "http://127.0.0.1:8000/v1/proxy/v1/capabilities?deployment=first",
        ]


# -- 2. basal-fit-decisions URL query preservation and fragment rejection --------------------------------------------

def test_fit_decisions_preserves_query_and_rejects_fragments(monkeypatch):
    """base_url, model_entry, check_no_blend, and collect join endpoint paths before '?query' and reject '#frag'."""
    assert fd.base_url("http://127.0.0.1:8000?deployment=blue") == "http://127.0.0.1:8000?deployment=blue"
    assert fd.base_url("http://127.0.0.1:8000/api/v1/systemone/?tenant=a/") == "http://127.0.0.1:8000/api?tenant=a/"
    assert fd.base_url("http://127.0.0.1:8000/v1/basal?k=1") == "http://127.0.0.1:8000?k=1"

    for bad in ("http://127.0.0.1:8000#frag", "http://127.0.0.1:8000/v1/systemone?k=1#top"):
        with pytest.raises(fd.FitError, match="fragment"):
            fd.base_url(bad)
        with pytest.raises(fd.FitError, match="fragment"):
            fd.model_entry(bad, None)
        with pytest.raises(fd.FitError, match="fragment"):
            fd.check_no_blend(bad, None)

    seen_get = []
    seen_post = []

    def fake_get(url, **kw):
        seen_get.append(url)
        req = httpx.Request("GET", url)
        if urlsplit(url).path.endswith("/v1/models"):
            return httpx.Response(200, request=req, json={
                "models": [{
                    "name": "m", "mode": "eager", "weights_sha256": "a" * 64, "model_weights": "a" * 64,
                    "prompt": 2, "layout": "canonical", "orders": 1, "deterministic": True,
                }]
            })
        return httpx.Response(200, request=req, json={"version": "3.0.5"})

    async def fake_post_all(endpoint, bodies, concurrency, api_key):
        seen_post.append(endpoint)
        return [{"model": "m", "answers": {"q": {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}}}}
                for _ in bodies]

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(fd, "post_all", fake_post_all)

    body = {"state": "S", "questions": {"q": {"type": "noul", "instructions": "?"}}}
    dec = {
        "part": "train", "line": 1, "id": "1", "question": "q", "answer_space": "s", "type": "noul",
        "schema_hash": "0" * 64, "keys": ["true", "false"], "gold": 0, "group": "1", "explicit_group": True, "req": 0,
    }
    _, rows = fd.collect("http://127.0.0.1:8000/api/?deployment=blue/", {"train": ([body], [dec])}, 1, None)
    assert len(rows) == 1
    assert seen_get == [
        "http://127.0.0.1:8000/api/v1/models?deployment=blue/",
        "http://127.0.0.1:8000/api/v1/capabilities?deployment=blue/",
        "http://127.0.0.1:8000/api/v1/models?deployment=blue/",
        "http://127.0.0.1:8000/api/v1/capabilities?deployment=blue/",
    ]
    assert seen_post == ["http://127.0.0.1:8000/api/v1/systemone?deployment=blue/"]


def test_fit_decisions_redacts_credentials_and_query_secrets_in_errors(monkeypatch):
    """FitError messages from model_entry, check_no_blend, and collect never expose URL credentials or query params."""
    secret_url = "http://alice:supersecret@127.0.0.1:8000/api?token=tok123"
    body = {"state": "S", "questions": {"q": {"type": "noul", "instructions": "?"}}}
    dec = {
        "part": "train", "line": 1, "id": "1", "question": "q", "answer_space": "s", "type": "noul",
        "schema_hash": "0" * 64, "keys": ["true", "false"], "gold": 0, "group": "1", "explicit_group": True, "req": 0,
    }

    def assert_redacted(msg):
        assert "alice" not in msg and "supersecret" not in msg and "tok123" not in msg, msg
        assert "http://127.0.0.1:8000/api" in msg, msg

    # 1. HTTP 401 refused
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: httpx.Response(401, request=httpx.Request("GET", url), text="denied"),
    )
    with pytest.raises(fd.FitError) as exc:
        fd.model_entry(secret_url, None)
    assert_redacted(str(exc.value))

    # 2. HTTP 500 (httpx.HTTPStatusError embeds the request URL)
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: httpx.Response(500, request=httpx.Request("GET", url), text="boom"),
    )
    with pytest.raises(fd.FitError) as exc:
        fd.model_entry(secret_url, None)
    assert_redacted(str(exc.value))

    # 3. Router blend refusal in model_entry
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: httpx.Response(200, request=httpx.Request("GET", url), json={"blend": True, "models": [{}]}),
    )
    with pytest.raises(fd.FitError) as exc:
        fd.model_entry(secret_url, None)
    assert_redacted(str(exc.value))

    # 4. Active routing refusal in check_no_blend
    monkeypatch.setattr(
        httpx, "get",
        lambda url, **kw: httpx.Response(
            200, request=httpx.Request("GET", url), json={"router": {"cascade_levels": 2}}
        ),
    )
    with pytest.raises(fd.FitError) as exc:
        fd.check_no_blend(secret_url, None)
    assert_redacted(str(exc.value))

    # 5. collect(): unsupported backend, --think, signature change, and failed POST exception
    def fake_get_entry(entry_before, entry_after=None):
        calls = [0]

        def _get(url, **kw):
            req = httpx.Request("GET", url)
            if urlsplit(url).path.endswith("/v1/models"):
                calls[0] += 1
                ent = entry_after if (entry_after is not None and calls[0] > 1) else entry_before
                return httpx.Response(200, request=req, json={"models": [ent]})
            return httpx.Response(200, request=req, json={"version": "3.0.5"})

        return _get

    base_entry = {
        "name": "m", "mode": "eager", "weights_sha256": "a" * 64, "model_weights": "a" * 64,
        "prompt": 2, "layout": "canonical", "orders": 1, "deterministic": True,
    }

    # Unsupported backend
    monkeypatch.setattr(httpx, "get", fake_get_entry(dict(base_entry, mode="ollama", ollama_model="m:latest")))
    with pytest.raises(fd.FitError) as exc:
        fd.collect(secret_url, {"train": ([body], [dec])}, 1, None)
    assert_redacted(str(exc.value))

    # --think enabled
    monkeypatch.setattr(httpx, "get", fake_get_entry(dict(base_entry, think={"mode": "auto"})))
    with pytest.raises(fd.FitError) as exc:
        fd.collect(secret_url, {"train": ([body], [dec])}, 1, None)
    assert_redacted(str(exc.value))

    # Signature changed during collection
    monkeypatch.setattr(httpx, "get", fake_get_entry(base_entry, dict(base_entry, orders=2)))

    async def ok_post(endpoint, bodies, concurrency, api_key):
        return [{"model": "m", "answers": {"q": {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}}}}]

    monkeypatch.setattr(fd, "post_all", ok_post)
    with pytest.raises(fd.FitError) as exc:
        fd.collect(secret_url, {"train": ([body], [dec])}, 1, None)
    assert_redacted(str(exc.value))

    # Failed POST request embedding secret URL in exception text
    monkeypatch.setattr(httpx, "get", fake_get_entry(base_entry))

    async def err_post(endpoint, bodies, concurrency, api_key):
        return [RuntimeError(f"failed posting to {endpoint}")]

    monkeypatch.setattr(fd, "post_all", err_post)
    with pytest.raises(fd.FitError) as exc:
        fd.collect(secret_url, {"train": ([body], [dec])}, 1, None)
    assert_redacted(str(exc.value))


# -- 3. basal-selfcheck URL query/fragment handling and question-vs-answer validation --------------------------------

def test_selfcheck_url_preserves_query_and_rejects_fragments(monkeypatch):
    """selfcheck.call joins endpoint paths before '?query', strips trailing /v1/systemone, and rejects '#frag'."""
    seen = []

    def fake_urlopen(req, timeout=None):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps({"models": [{"name": "m", "mode": "eager"}]}).encode())

    monkeypatch.setattr(selfcheck.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(selfcheck, "proxied", lambda url: True)

    info = selfcheck.server_info("http://127.0.0.1:8000/api?deployment=blue")
    assert info["name"] == "m"
    info2 = selfcheck.server_info("http://127.0.0.1:8000/api/v1/systemone/?tenant=a/")
    assert info2["name"] == "m"
    assert seen == [
        "http://127.0.0.1:8000/api/v1/models?deployment=blue",
        "http://127.0.0.1:8000/api/v1/models?tenant=a/",
    ]

    for bad in ("http://127.0.0.1:8000#frag", "http://127.0.0.1:8000?deployment=blue#frag"):
        with pytest.raises(SystemExit, match="fragment"):
            selfcheck.call(bad, "/v1/models")
        with pytest.raises(SystemExit, match="fragment"):
            selfcheck.make_reference(bad, "/tmp/unused_ref.json")


def test_selfcheck_make_reference_rejects_bogus_keys_and_mismatched_type(tmp_path, monkeypatch):
    """make_reference rejects replies whose probability keys or answer type do not match the requested question."""
    monkeypatch.setattr(selfcheck, "server_info", lambda *a: {"uncalibrated": True, "name": "m", "mode": "eager"})

    # 1. Bogus option keys despite matching type
    monkeypatch.setattr(
        selfcheck,
        "call",
        lambda url, path, body, key=None: {
            "answers": {
                k: {"type": q.get("type", "choice"), "probabilities": {"bogus": 1.0}}
                for k, q in body["questions"].items()
            }
        },
    )
    out = tmp_path / "ref.json"
    with pytest.raises(SystemExit, match=r"malformed answer in reply.*missing keys.*extra keys"):
        selfcheck.make_reference("http://x", str(out))
    assert not out.exists()

    # 2. Wrong answer type despite valid-looking option keys
    def wrong_type_call(url, path, body, key=None):
        answers = {}
        for k, q in body["questions"].items():
            t = q.get("type", "choice")
            if t == "noul":
                answers[k] = {"type": "choice", "probabilities": {"true": 0.6, "false": 0.4}}
            elif t == "score":
                answers[k] = {"type": "score", "probabilities": {str(i): 1.0 / len(q["criteria"]) for i in range(len(q["criteria"]))}}
            else:
                answers[k] = {"type": "choice", "probabilities": {ck: 1.0 / len(q["criteria"]) for ck in q["criteria"]}}
        return {"answers": answers}

    monkeypatch.setattr(selfcheck, "call", wrong_type_call)
    with pytest.raises(SystemExit, match=r"malformed answer in reply.*expected type 'noul', got 'choice'"):
        selfcheck.make_reference("http://x", str(out))
    assert not out.exists()


def test_selfcheck_check_rejects_bogus_reference_and_validates_all_question_types(tmp_path, monkeypatch):
    """check() rejects bogus reference/reply keys and mismatched types across choice, noul, score, multi, act, tool."""
    # 1. Pre-built bogus reference echoing {"bogus": 1.0} against identical bogus live server must NOT pass
    reqs = selfcheck.build_requests()[:2]
    bogus_items = [
        {
            **req,
            "answers": {
                k: {"type": q.get("type", "choice"), "probabilities": {"bogus": 1.0}}
                for k, q in req["questions"].items()
            },
        }
        for req in reqs
    ]
    bogus_path = tmp_path / "bogus_ref.json"
    bogus_path.write_text(
        json.dumps({"format": 1, "model": "m", "engine": "eager", "basal": "3.0.5", "note": "", "items": bogus_items}),
        encoding="utf-8",
    )

    def bogus_server(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        return {
            "answers": {
                k: {"type": q.get("type", "choice"), "probabilities": {"bogus": 1.0}}
                for k, q in body["questions"].items()
            }
        }

    monkeypatch.setattr(selfcheck, "call", bogus_server)
    with pytest.raises(SystemExit, match="malformed"):
        selfcheck.check("http://x", str(bogus_path), 0.98, "")

    # 2. All probability-bearing question types pass when keys & types match, and fail on mismatch
    rich_qs = {
        "ch": {"type": "choice", "instructions": "Pick?", "criteria": {"a": "A", "b": "B"}},
        "yn": {"type": "noul", "instructions": "Yes?"},
        "sc": {"type": "score", "instructions": "Rate?", "criteria": ["low", "high"]},
        "ml": {"type": "multi", "instructions": "Tags?", "criteria": ["x", "y"]},
        "ac_noul": {"type": "act", "instructions": "Act?", "criteria": {"true": "yes", "false": "no"},
                    "costs": {"wrong": 10, "defer": 1}},
        "ac_ch": {"type": "act", "instructions": "Route?", "criteria": {"left": "L", "right": "R"},
                  "costs": {"wrong": 10, "defer": 1}},
        "tl_one": {"type": "tool", "tools": [{"name": "search", "description": "Search docs"}], "extra": ["none"]},
        "tl_multi": {"type": "tool", "tools": [{"name": "search", "description": "Search"},
                                               {"name": "calc", "description": "Calc"}], "multi": True},
    }
    rich_ans = {
        "ch": {"type": "choice", "probabilities": {"a": 0.7, "b": 0.3}},
        "yn": {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}},
        "sc": {"type": "score", "probabilities": {"0": 0.2, "1": 0.8}},
        "ml": {"type": "multi", "probabilities": {"x": 0.9, "y": 0.1}},
        "ac_noul": {"type": "act", "probabilities": {"true": 0.6, "false": 0.4}},
        "ac_ch": {"type": "act", "probabilities": {"left": 0.7, "right": 0.3}},
        "tl_one": {"type": "tool", "probabilities": {"search": 0.85, "none": 0.15}},
        "tl_multi": {"type": "tool", "probabilities": {"search": 0.75, "calc": 0.25}},
    }
    rich_path = tmp_path / "rich_ref.json"
    rich_path.write_text(
        json.dumps({
            "format": 1, "model": "m", "engine": "eager", "basal": "3.0.5", "note": "",
            "items": [{"id": "00", "state": "S", "questions": rich_qs, "answers": rich_ans}],
        }),
        encoding="utf-8",
    )

    def matching_server(url, path, body=None, timeout=300, key=None):
        if path == "/v1/models":
            return {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
        return {"answers": rich_ans}

    monkeypatch.setattr(selfcheck, "call", matching_server)
    assert selfcheck.check("http://x", str(rich_path), 0.98, "") == 0

    # Live reply with mismatched type on one question fails
    bad_live = dict(rich_ans, yn={"type": "choice", "probabilities": {"true": 0.8, "false": 0.2}})
    monkeypatch.setattr(
        selfcheck,
        "call",
        lambda url, path, body=None, timeout=300, key=None: (
            {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
            if path == "/v1/models"
            else {"answers": bad_live}
        ),
    )
    assert selfcheck.check("http://x", str(rich_path), 0.98, "") == 1


def test_selfcheck_corrupted_references_and_score_levels_fallback(tmp_path, monkeypatch):
    """check() raises clean SystemExit on corrupted/incomplete reference JSON, and score questions with empty criteria
    fall back to levels (matching basal.server)."""
    # 1. Score question with criteria={} or criteria=[] falls back to levels
    assert selfcheck._question_spec("sc", {"type": "score", "criteria": {}, "levels": ["bad", "ok"]}) == (
        "score", {"0", "1"}
    )
    assert selfcheck._question_spec("sc", {"type": "score", "criteria": [], "levels": {"a": "bad", "b": "ok"}}) == (
        "score", {"a", "b"}
    )

    score_ref = tmp_path / "score_levels_ref.json"
    score_ref.write_text(json.dumps({
        "format": 1, "model": "m", "engine": "eager", "basal": "3.0.5", "note": "",
        "items": [{
            "id": "00", "state": "S",
            "questions": {"sc": {"type": "score", "instructions": "Rate?", "criteria": {}, "levels": ["bad", "ok"]}},
            "answers": {"sc": {"type": "score", "probabilities": {"0": 0.3, "1": 0.7}}},
        }],
    }), encoding="utf-8")

    monkeypatch.setattr(
        selfcheck, "call",
        lambda url, path, body=None, timeout=300, key=None: (
            {"models": [{"name": "m", "mode": "eager", "temperature_per_prim": {}}]}
            if path == "/v1/models"
            else {"answers": {"sc": {"type": "score", "probabilities": {"0": 0.3, "1": 0.7}}}}
        ),
    )
    assert selfcheck.check("http://x", str(score_ref), 0.98, "") == 0

    # 2. Corrupted JSON and invalid reference shapes raise SystemExit (never JSONDecodeError / KeyError / TypeError)
    bad_payloads = [
        "{not valid json",
        "[]",
        "null",
        json.dumps({"basal": "3.0.5", "items": []}),
        json.dumps({"model": "m", "items": []}),
        json.dumps({"model": "m", "basal": "3.0.5"}),
        json.dumps({"model": "m", "basal": "3.0.5", "items": "not-a-list"}),
        json.dumps({"model": "m", "basal": "3.0.5", "items": [None]}),
        json.dumps({"model": "m", "basal": "3.0.5", "items": [{"state": "s", "questions": {}, "answers": {}}]}),
        json.dumps({"model": "m", "basal": "3.0.5", "items": [{"id": "0", "questions": {}, "answers": {}}]}),
        json.dumps({"model": "m", "basal": "3.0.5", "items": [{"id": "0", "state": "s", "questions": [], "answers": {}}]}),
        json.dumps({"model": "m", "basal": "3.0.5", "items": [{"id": "0", "state": "s", "questions": {}, "answers": []}]}),
    ]
    for i, raw in enumerate(bad_payloads):
        p = tmp_path / f"bad_ref_{i}.json"
        p.write_text(raw, encoding="utf-8")
        with pytest.raises(SystemExit, match="invalid reference file"):
            selfcheck.check("http://x", str(p), 0.98, "")


def test_selfcheck_redacts_credentials_and_query_secrets_in_errors(monkeypatch):
    """selfcheck.call and selfcheck.server_info redact URL credentials and query secrets from error messages."""
    import urllib.error

    secret_url = "http://alice:supersecret@127.0.0.1:8000/api?token=tok123"
    monkeypatch.setattr(selfcheck, "proxied", lambda url: True)

    def assert_redacted(msg):
        assert "alice" not in msg and "supersecret" not in msg and "tok123" not in msg, msg
        assert "http://127.0.0.1:8000/api/v1/models" in msg, msg

    # HTTP 401 refused
    def raise_401(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"denied"))

    monkeypatch.setattr(selfcheck.urllib.request, "urlopen", raise_401)
    with pytest.raises(SystemExit) as exc:
        selfcheck.call(secret_url, "/v1/models")
    assert_redacted(str(exc.value))

    # HTTP 500
    def raise_500(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, io.BytesIO(b"boom"))

    monkeypatch.setattr(selfcheck.urllib.request, "urlopen", raise_500)
    with pytest.raises(SystemExit) as exc:
        selfcheck.call(secret_url, "/v1/models")
    assert_redacted(str(exc.value))

    # OSError / URLError embedding URL
    def raise_os(req, timeout=None):
        raise OSError(f"cannot reach {req.full_url}")

    monkeypatch.setattr(selfcheck.urllib.request, "urlopen", raise_os)
    with pytest.raises(SystemExit) as exc:
        selfcheck.call(secret_url, "/v1/models")
    assert_redacted(str(exc.value))

    # Non-JSON 200
    monkeypatch.setattr(selfcheck.urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(b"<html>bad</html>"))
    with pytest.raises(SystemExit) as exc:
        selfcheck.call(secret_url, "/v1/models")
    assert_redacted(str(exc.value))

    # server_info missing models list
    monkeypatch.setattr(selfcheck.urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(b'{"ok": true}'))
    with pytest.raises(SystemExit) as exc:
        selfcheck.server_info(secret_url)
    assert_redacted(str(exc.value))


# -- 4. basal/chat_sidecar.py trailing slash in query value & fragment rejection -------------------------------------

def test_chat_sidecar_preserves_trailing_slash_in_query_and_rejects_fragments():
    """ChatSidecar normalizes only the URL path, preserving trailing '/' in query values, and rejects '#' fragments."""
    sc = chat_sidecar.ChatSidecar(None, "chat-m", url="http://127.0.0.1:8001/v1/?prefix=team/")
    assert sc.url == "http://127.0.0.1:8001/v1?prefix=team/"
    assert chat_sidecar._join_url(sc.url, "/health") == "http://127.0.0.1:8001/health?prefix=team/"
    assert chat_sidecar._join_url(sc.url, "/v1/models") == "http://127.0.0.1:8001/v1/models?prefix=team/"
    assert chat_sidecar._join_url(sc.url, "/v1/chat/completions") == (
        "http://127.0.0.1:8001/v1/chat/completions?prefix=team/"
    )

    for bad in ("http://127.0.0.1:8001/v1#frag", "http://127.0.0.1:8001/?prefix=team/#top"):
        with pytest.raises(ValueError, match="fragment"):
            chat_sidecar.ChatSidecar(None, "chat-m", url=bad)
        with pytest.raises(ValueError, match="fragment"):
            chat_sidecar._join_url(bad, "/health")
        args = SimpleNamespace(
            chat="sidecar", chat_classify="off", think="off", graph_memory_gb=10.0,
            chat_gpu_memory=0.3, chat_max_requests=8, chat_url=bad, chat_name="m",
            chat_model=None, chat_vllm_args="",
        )
        msg = chat_sidecar.refused(args, "eager")
        assert msg and "fragment" in msg


# -- 5. basal/identity.py offline reading checks, --against checks, and layout forwarding ----------------------------

@pytest.mark.parametrize(
    "basal_text,expected",
    [
        (json.dumps({"prompt": 2, "layout": "header"}), "header"),
        (json.dumps({"prompt": 2, "prefix_bidir": True}), "prefix_bidir"),
        (json.dumps({"prompt": 2, "option_isolation": True}), "option_isolation"),
        (json.dumps({"prompt": 2, "two_way": True, "dual": {"modes": {"prefix_header": {"prefix_bidir": True}}}}),
         "prefix_bidir"),
        (json.dumps({"prompt": 2, "two_way": True}), "two-way"),
        (json.dumps({"prompt": 2, "layout": "unknown_layout"}), "unknown prompt layout"),
        ("{bad json", "basal-bench --identity"),
        ("[]", "basal-bench --identity"),
    ],
)
def test_identity_refuses_unsupported_readings_layouts_and_malformed_metadata_on_model_and_against(
    tmp_path, monkeypatch, basal_text, expected
):
    """identity_refused and identity.main enforce offline reading/layout checks on both --model and --against before
    downloading full weights."""
    good = tmp_path / "good"
    good.mkdir()
    (good / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "canonical"}), encoding="utf-8")

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "basal.json").write_text(basal_text, encoding="utf-8")

    why = identity.identity_refused(bad, "bad-model")
    assert why is not None and expected in why

    def meta_only_resolve(name, revision=None, metadata_only=False):
        if not metadata_only:
            pytest.fail(f"full weight download triggered for {name}")
        return bad if name == "bad-model" else good

    monkeypatch.setattr(identity, "resolve", meta_only_resolve)
    monkeypatch.setattr(identity, "GraphBackend", lambda *a, **k: pytest.fail("GraphBackend constructed"))

    with pytest.raises(SystemExit, match=expected):
        identity.main(["--model", "bad-model"])

    with pytest.raises(SystemExit, match=expected):
        identity.main(["--model", "good-model", "--against", "bad-model"])


def test_identity_forwards_model_layout_to_build_and_refuses_against_layout_mismatch(tmp_path, monkeypatch):
    """identity.main passes layout=model_layout(md) (e.g. qfirst) to agree.build and refuses --against layout mismatch."""
    qfirst = tmp_path / "qfirst"
    qfirst.mkdir()
    (qfirst / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "qfirst"}), encoding="utf-8")

    canon = tmp_path / "canon"
    canon.mkdir()
    (canon / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "canonical"}), encoding="utf-8")

    # 1. Mismatched --against layout refused before full resolve
    def meta_only(name, revision=None, metadata_only=False):
        if not metadata_only:
            pytest.fail("full weights resolved despite layout mismatch")
        return qfirst if name == "m-qfirst" else canon

    monkeypatch.setattr(identity, "resolve", meta_only)
    with pytest.raises(SystemExit, match="prompt format/layout"):
        identity.main(["--model", "m-qfirst", "--against", "m-canon"])

    # 2. qfirst model passes layout="qfirst" to agree.build and renders question-first prompts
    tok = tokenizer(two_char_codes=True)
    qfile = tmp_path / "qs.jsonl"
    qfile.write_text(json.dumps({"state": "Ticket 123", "question": "Which team?",
                                 "options": ["Billing", "Sales"]}) + "\n", encoding="utf-8")
    seen_build = {}
    real_build = identity.build

    def spy_build(*args, **kwargs):
        seen_build["kwargs"] = dict(kwargs)
        out = real_build(*args, **kwargs)
        seen_build["single"] = out[0]
        return out

    monkeypatch.setattr(identity, "resolve", lambda name, revision=None, metadata_only=False: qfirst)
    monkeypatch.setattr(identity, "build", spy_build)
    monkeypatch.setattr(
        identity,
        "GraphBackend",
        lambda *a, **k: SimpleNamespace(tok=tok, attn="math", graphs=[], fp8_checkpoint=False, merged=False,
                                        lean=None, flex=False, gemma=None),
    )
    monkeypatch.setattr(identity, "reference", lambda be, toks, ids: [0.5] * len(ids))
    monkeypatch.setattr(identity, "run_path", lambda be, groups, per_call: [[0.5] * len(x) for _, ids in groups for x in ids])

    identity.main(["--model", str(qfirst), "--n-single", "0", "--n-multi", "0", "--n-long", "0",
                   "--questions", str(qfile)])

    assert seen_build["kwargs"].get("layout") == "qfirst"
    qfirst_ids = seen_build["single"][0][0][0]
    canon_ids = real_build(tok, 2, 0, 0, 0, 0, [{"state": "Ticket 123", "question": "Which team?",
                                                "options": ["Billing", "Sales"]}], layout="canonical")[0][0][0][0]
    assert qfirst_ids != canon_ids
    assert len(qfirst_ids) == 228 and len(canon_ids) == 208
    rendered_qf = "".join(tok.convert_ids_to_tokens(qfirst_ids))
    rendered_cn = "".join(tok.convert_ids_to_tokens(canon_ids))
    assert rendered_qf.index("Which team?") < rendered_qf.index("Ticket 123")
    assert rendered_cn.index("Ticket 123") < rendered_cn.index("Which team?")


# -- 6. basal/ordercheck.py upfront mode and metadata_only validation ------------------------------------------------

def test_ordercheck_validates_mode_and_offline_reading_before_downloading_weights(tmp_path, monkeypatch):
    """ordercheck.main rejects unknown --mode before calling resolve, and checks offline_reading_refused on
    metadata_only=True before full weight download."""
    monkeypatch.setattr(ordercheck, "resolve", lambda *a, **k: pytest.fail("resolve called on unknown mode"))
    with pytest.raises(SystemExit, match="unknown --mode 'no-such-mode'"):
        ordercheck.main(["--model", "org/model", "--mode", "no-such-mode"])

    hdr = tmp_path / "header_model"
    hdr.mkdir()
    (hdr / "basal.json").write_text(json.dumps({"prompt": 2, "layout": "header"}), encoding="utf-8")

    def meta_only_resolve(name, revision=None, metadata_only=False):
        if not metadata_only:
            pytest.fail("full weights resolved before offline_reading_refused check")
        return hdr

    monkeypatch.setattr(ordercheck, "resolve", meta_only_resolve)
    monkeypatch.setattr(bench, "build", lambda *a, **k: pytest.fail("backend built"))
    with pytest.raises(SystemExit, match="header"):
        ordercheck.main(["--model", "org/header-model", "--mode", "eager"])


# -- 7. basal-finetune --force lora/ cleanup and dangling symlink --out rejection across tools -----------------------

def test_finetune_force_removes_stale_lora_files_without_touching_external_symlink_targets(tmp_path, monkeypatch):
    """basal-finetune --force removes stale calibrations and adapter files inside out/lora/ while leaving targets of
    symlinks inside out/lora/ untouched."""
    import torch

    from tests.test_server import Tok

    src = tmp_path / "src"
    src.mkdir()
    (src / "basal.json").write_text(json.dumps({"prompt": 1}), encoding="utf-8")
    (src / "tokenizer.json").write_text('{"tok": 1}', encoding="utf-8")

    out = tmp_path / "out"
    lora = out / "lora"
    (lora / "nested").mkdir(parents=True)
    (lora / "CALIBRATION.json").write_text('{"temperature_per_prim": {"choice": 2.5}}', encoding="utf-8")
    (lora / "old_adapter.safetensors").write_bytes(b"stale")
    (lora / "nested" / "leftover.txt").write_text("stale", encoding="utf-8")

    external_dir = tmp_path / "external_dir"
    external_dir.mkdir()
    (external_dir / "keep.txt").write_text("precious", encoding="utf-8")
    (lora / "ext_link").symlink_to(external_dir, target_is_directory=True)

    q = {"type": "choice", "instructions": "Pick?", "criteria": {"a": "Alpha", "b": "Beta"}, "gold": "a"}
    labelled = tmp_path / "labelled.jsonl"
    labelled.write_text(
        "\n".join(json.dumps({"state": f"case {i}", "group": f"g{i}", "questions": {"q": q}}) for i in range(20))
        + "\n",
        encoding="utf-8",
    )

    class FakeMerged:
        def save_pretrained(self, path, safe_serialization=True):
            p = Path(path)
            (p / "config.json").write_text('{"merged": true}', encoding="utf-8")
            (p / "model.safetensors").write_bytes(b"weights")

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(4, 2))
            self.config = SimpleNamespace(final_logit_softcapping=None)
            self.head = torch.nn.Linear(2, 128, bias=False)

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, logits_to_keep=None):
            h = self.w[:1, :].unsqueeze(0)
            return SimpleNamespace(logits=self.head(h))

        def save_pretrained(self, path):
            p = Path(path)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text('{"r": 2}', encoding="utf-8")

        def merge_and_unload(self):
            return FakeMerged()

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=lambda **kw: kw, get_peft_model=lambda m, c: m))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *a, **k: FakeModel())
    monkeypatch.setattr(finetune, "lora_targets", lambda m: ["w"])

    finetune.main([
        str(labelled), "--model", str(src), "--out", str(out), "--force",
        "--device", "cpu", "--dtype", "float32", "--epochs", "1", "--max-steps", "1", "--batch", "1",
    ])

    assert sorted(p.name for p in (out / "lora").iterdir()) == ["adapter_config.json"]
    assert not (out / "lora" / "CALIBRATION.json").exists()
    assert not (out / "lora" / "old_adapter.safetensors").exists()
    assert not (out / "lora" / "nested").exists()
    assert (external_dir / "keep.txt").read_text(encoding="utf-8") == "precious"


def test_dangling_symlink_out_rejected_cleanly_in_attach_fold_and_finetune(tmp_path, monkeypatch):
    """Dangling symlink --out raises SystemExit (not FileExistsError) before loading weights or creating the target."""
    dangling_target = tmp_path / "missing_target"
    dangling = tmp_path / "dangling_out"
    dangling.symlink_to(dangling_target)

    base = qwen(tmp_path / "base", tokenizer(template=TEMPLATE))

    # basal-attach
    with pytest.raises(SystemExit, match="not a directory"):
        attach.attach(base, dangling)
    assert not dangling_target.exists()

    # basal-fold-temperature main & fold_checkpoint (dangling symlink and regular file)
    with pytest.raises(SystemExit, match="not a directory"):
        fold.main(["--model", str(base), "--out", str(dangling)])
    with pytest.raises(SystemExit, match="not a directory"):
        fold.fold_checkpoint(base, dangling, 1.5)
    assert not dangling_target.exists()

    regular_file = tmp_path / "existing_file"
    regular_file.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a directory"):
        fold.fold_checkpoint(base, regular_file, 1.5)
    assert regular_file.read_text(encoding="utf-8") == "keep"

    # basal-finetune
    labelled = tmp_path / "labelled.jsonl"
    labelled.write_text("", encoding="utf-8")
    monkeypatch.setattr(finetune, "resolve", lambda *a, **k: pytest.fail("resolve called on dangling --out"))
    with pytest.raises(SystemExit, match="not a directory"):
        finetune.main([str(labelled), "--model", str(base), "--out", str(dangling)])
    assert not dangling_target.exists()
