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
            return [(await c.post("/api/explain", json={}, headers=h)).status_code for h in
                    ({}, {"host": "attacker.example:8080"}, {"origin": "http://attacker.example"},
                     {"origin": "http://127.0.0.1:8080"}, {"content-length": str(2**30)})]
    assert asyncio.run(requests()) == [200, 403, 403, 200, 413]
    assert len(explained) == 2
