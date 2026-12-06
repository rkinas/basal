"""An explanation and its served comparison must share the model without overlapping the next request; the page's
server refuses other sites' pages, other hosts on its loopback bind, and bodies over basal-serve's limit."""
import asyncio
import sys
import threading
from types import SimpleNamespace

import httpx
import uvicorn

from basal import viz


def test_concurrent_http_requests_do_not_overlap_model_work(monkeypatch):
    comparing = threading.Event()
    comparison_started, release = asyncio.Event(), asyncio.Event()
    apps = []

    async def decide(body):
        comparing.set()
        comparison_started.set()
        await release.wait()
        comparing.clear()
        return {"answers": {}}

    class Explainer:
        name, dev, info = "stub", "cpu", {}
        srv = SimpleNamespace(decide=decide)

        def __init__(self, _args):
            pass

        def explain(self, body):
            assert not comparing.is_set(), "explanation overlapped a served forward on the shared model"
            return {"questions": []}

    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--device", "cpu"])
    viz.main()

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[0]),
                                     base_url="http://127.0.0.1:8080") as client:
            first = asyncio.create_task(client.post("/api/explain", json={}))
            await asyncio.wait_for(comparison_started.wait(), 5)
            second = asyncio.create_task(client.post("/api/explain", json={}))
            try:
                await asyncio.sleep(0.05)  # let the second request reach the model while the comparison is paused
            finally:
                release.set()
            responses = await asyncio.wait_for(asyncio.gather(first, second), 5)
            assert [r.status_code for r in responses] == [200, 200]

    asyncio.run(requests())


def test_the_page_server_checks_host_origin_and_body_size(monkeypatch):
    """basal-viz on 127.0.0.1 (its default): a page of another site, or one that reached it through DNS rebinding
    (another Host), cannot start a forward; a body over basal-serve's limit answers 413 before it is read."""
    explained, apps = [], []

    class Explainer:
        name, dev, info = "stub", "cpu", {}

        def __init__(self, _args):
            async def decide(body):
                return {"answers": {}}
            self.srv = SimpleNamespace(decide=decide)

        def explain(self, body):
            explained.append(body)
            return {"questions": []}

    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--device", "cpu"])
    viz.main()

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[0]),
                                     base_url="http://127.0.0.1:8080") as c:
            page = await c.get("/")
            return page, [(await c.post("/api/explain", json={}, headers=h)).status_code for h in
                          ({}, {"host": "attacker.example:8080"}, {"origin": "http://attacker.example"},
                           {"origin": "http://127.0.0.1:8080"}, {"content-length": str(2**30)})]
    page, statuses = asyncio.run(requests())
    assert statuses == [200, 403, 403, 200, 413]
    assert len(explained) == 2
    # the page was served with no Content-Security-Policy, nosniff or no-referrer (basal-serve's UI page has them)
    assert page.status_code == 200 and "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff" and page.headers["referrer-policy"] == "no-referrer"


def test_a_question_skipped_by_ask_if_is_compared_as_unanswered():
    """basal-serve answers null for a question its ask_if skips: basal-viz's comparison raised AttributeError on it."""
    from basal.viz import compare_served
    res = {"questions": [{"qname": "dept", "label_key": None, "keys": ["it", "hr"], "calibrated": [0.75, 0.25]},
                         {"qname": "why", "label_key": None, "keys": ["a", "b"], "calibrated": [0.5, 0.5]}]}
    out = compare_served(res, {"answers": {"dept": {"probabilities": {"it": 0.7, "hr": 0.3}}, "why": None}})
    assert abs(out["questions"][0]["served_max_diff"] - 0.05) < 1e-9 and out["questions"][1]["served_max_diff"] is None
