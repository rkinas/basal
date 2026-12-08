"""Regression tests for Python SDK URL query/fragment handling and NFC Polish detection."""
import asyncio
import unicodedata

import httpx
import pytest

from basal_sdk import AsyncBasal, Basal
from basal_sdk.presets import lang_of, questions


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:8000#section",
        "http://127.0.0.1:8000#",
        "http://127.0.0.1:8000/api?tenant=blue#frag",
        "https://basal.example/v1#top",
    ],
)
def test_sdk_rejects_url_fragments_at_construction(bad_url):
    """Both Basal and AsyncBasal reject base URLs containing '#' fragments."""
    for cls in (Basal, AsyncBasal):
        with pytest.raises(ValueError, match="fragment"):
            cls(bad_url)


def test_sdk_rejects_credential_url_with_fragment_without_leaking_secret():
    """Credential URLs that also contain a fragment still report embedded credentials without echoing the secret."""
    bad = "http://user:SUPERSECRET@127.0.0.1:8000#frag"
    for cls in (Basal, AsyncBasal):
        with pytest.raises(ValueError) as exc:
            cls(bad)
        msg = str(exc.value)
        assert "credentials" in msg
        assert "SUPERSECRET" not in msg
        assert "@" not in msg


@pytest.mark.parametrize(
    "base_url,expected_prefix,expected_query",
    [
        ("http://127.0.0.1:8000/api?tenant=blue", "http://127.0.0.1:8000/api", "?tenant=blue"),
        ("http://127.0.0.1:8000/api/?tenant=blue", "http://127.0.0.1:8000/api", "?tenant=blue"),
        ("http://127.0.0.1:8000/?tenant=blue", "http://127.0.0.1:8000", "?tenant=blue"),
        ("http://127.0.0.1:8000?tenant=blue&k=1", "http://127.0.0.1:8000", "?tenant=blue&k=1"),
    ],
)
def test_sdk_joins_paths_before_query_and_preserves_query_on_all_endpoints(base_url, expected_prefix, expected_query):
    """Basal and AsyncBasal insert endpoint paths before '?query' and preserve '?query' on every endpoint."""
    seen_sync = []

    def make_handler(bucket):
        def handler(req):
            bucket.append((req.method, str(req.url)))
            if req.url.path.endswith("/health"):
                return httpx.Response(200, json={"status": "ok", "running": 0, "queued": 0})
            if req.url.path.endswith("/v1/models"):
                return httpx.Response(200, json={"models": [{"name": "m"}]})
            if req.url.path.endswith("/v1/capabilities"):
                return httpx.Response(200, json={"version": "3.0.5"})
            if req.url.path.endswith("/v1/systemone"):
                return httpx.Response(200, json={"model": "m", "answers": {"q": {"type": "noul", "noul": 0.8}}})
            return httpx.Response(404)

        return handler

    expected_calls = [
        ("GET", f"{expected_prefix}/health{expected_query}"),
        ("GET", f"{expected_prefix}/v1/models{expected_query}"),
        ("GET", f"{expected_prefix}/v1/capabilities{expected_query}"),
        ("POST", f"{expected_prefix}/v1/systemone{expected_query}"),
    ]

    with Basal(base_url, transport=httpx.MockTransport(make_handler(seen_sync))) as b:
        assert b.url == f"{expected_prefix}/v1/systemone{expected_query}"
        assert b.health()["status"] == "ok"
        assert b.models() == [{"name": "m"}]
        assert b.capabilities()["version"] == "3.0.5"
        assert b.yes_no("state", "Ok?")["noul"] == 0.8
    assert seen_sync == expected_calls

    seen_async = []

    async def go():
        async with AsyncBasal(base_url, transport=httpx.MockTransport(make_handler(seen_async))) as a:
            assert a.url == f"{expected_prefix}/v1/systemone{expected_query}"
            assert (await a.health())["status"] == "ok"
            assert await a.models() == [{"name": "m"}]
            assert (await a.capabilities())["version"] == "3.0.5"
            assert (await a.yes_no("state", "Ok?"))["noul"] == 0.8

    asyncio.run(go())
    assert seen_async == expected_calls


def test_presets_lang_of_normalizes_nfd_polish_text():
    """NFD-decomposed Polish diacritics (e.g. macOS text) are NFC-normalized before language detection."""
    nfd = unicodedata.normalize("NFD", "Zgubiono gęś")
    assert nfd != "Zgubiono gęś"
    assert lang_of(nfd) == "pl"
    assert lang_of({"note": nfd}) == "pl"
    qs = questions("triage", state=nfd)
    assert "pilna" in qs["urgency"]["instructions"].lower()
