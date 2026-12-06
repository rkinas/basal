"""basal/examples/local_backend.py: the request it sends and how it reads answers and abstain, against a stub server."""
import importlib.util
from pathlib import Path

import httpx

spec = importlib.util.spec_from_file_location("local_backend", Path(__file__).parents[1] / "basal/examples/local_backend.py")
lb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lb)


def stub(monkeypatch, answer):
    seen = {}

    def post(url, json=None, timeout=None, **_):
        seen.update(url=url, body=json)
        return httpx.Response(200, json={"answers": {"q": answer}}, request=httpx.Request("POST", url))
    monkeypatch.setattr(lb.httpx, "post", post)
    return seen


def test_ask_choice_returns_the_key_and_confidence(monkeypatch):
    seen = stub(monkeypatch, {"type": "choice", "choice": "refund", "probabilities": {"refund": 0.9}, "confidence": 0.9})
    assert lb.ask_choice("http://h:1/", "s", "?", {"refund": "r"}) == ("refund", 0.9)
    assert seen["url"] == "http://h:1/v1/systemone"
    assert "max_error" not in seen["body"]["questions"]["q"]


def test_abstain_gives_none(monkeypatch):
    seen = stub(monkeypatch, {"type": "choice", "choice": "refund", "confidence": 0.4, "abstain": True})
    assert lb.ask_choice("http://h:1", "s", "?", {"refund": "r"}, max_error=0.05) == (None, 0.4)
    assert seen["body"]["questions"]["q"]["max_error"] == 0.05


def test_the_examples_reach_a_server_on_this_machine_without_the_proxy(monkeypatch, tmp_path):
    """local_backend.py and types_demo.py used httpx's default, which reads HTTP_PROXY: with it set, a basal-serve on
    127.0.0.1 was asked through the proxy (which saw the state, or could not reach this machine)."""
    import json
    import sys

    from tests.test_local_tls import serve
    spec2 = importlib.util.spec_from_file_location("types_demo",
                                                   Path(__file__).parents[1] / "basal/examples/types_demo.py")
    demo = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(demo)
    answer = {"type": "choice", "choice": "refund", "probabilities": {"refund": 0.9}, "confidence": 0.9}
    srv, url, log = serve(lambda path, body: (200, {"answers": {q: answer for q in json.loads(body)["questions"]}}))
    proxy, purl, plog = serve(lambda path, body: (502, {"error": "the proxy cannot reach " + path}))
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(k, purl)
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sys, "argv", ["types_demo.py", "--url", url + "/v1/systemone"])
    try:
        assert lb.ask_choice(url, "s", "?", {"refund": "r"}) == ("refund", 0.9)
        demo.main()
    finally:
        srv.shutdown()
        proxy.shutdown()
    assert plog == [] and len(log) == 2 * len(demo.REQUESTS) + 2

