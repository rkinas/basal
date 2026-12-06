"""An explanation and its served comparison must share the model without overlapping the next request; the page's
server refuses other sites' pages, other hosts on its loopback bind, and bodies over basal-serve's limit."""
import asyncio
import json
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

from basal import viz

EXPLAINER = viz.Explainer  # (the tests below replace it with a stub)
BODY = {"state": "Doc", "questions": {"q": {"type": "noul", "instructions": "Refund?"}}}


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
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "Remek/basal-2.0-mini", "--device", "cpu"])
    viz.main()

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[0]),
                                     base_url="http://127.0.0.1:8080") as client:
            first = asyncio.create_task(client.post("/api/explain", json=BODY))
            await asyncio.wait_for(comparison_started.wait(), 5)
            second = asyncio.create_task(client.post("/api/explain", json=BODY))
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
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "Remek/basal-2.0-mini", "--device", "cpu"])
    viz.main()

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps[0]),
                                     base_url="http://127.0.0.1:8080") as c:
            page = await c.get("/")
            return page, [(await c.post("/api/explain", json=BODY, headers=h)).status_code for h in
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


def explain_app(monkeypatch, explained, answers):
    """basal-viz's app over a stub explainer whose served answers are `answers`."""
    apps = []

    class Explainer:
        name, dev, info = "stub", "cpu", {}

        def __init__(self, _args):
            async def decide(body):
                return {"answers": answers}
            self.srv = SimpleNamespace(decide=decide)

        def explain(self, body):
            explained.append(body)
            if body["state"] == "boom":
                raise RuntimeError("CUDA error at /home/someone/basal/kernels.cu:12")
            return {"questions": [{"qname": "q", "label_key": None, "keys": ["true", "false"], "calibrated": [0.7, 0.3]},
                                  {"qname": "c", "label_key": None, "keys": ["true", "false"], "calibrated": [0.6, 0.4]}]}

    monkeypatch.setattr(viz, "Explainer", Explainer)
    monkeypatch.setattr(viz, "examples", lambda: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    monkeypatch.setattr(sys, "argv", ["basal-viz", "--model", "Remek/basal-2.0-mini", "--device", "cpu"])
    viz.main()
    return apps[0]


def post_all(app, bodies):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as c:
            return [await c.post("/api/explain", **b) for b in bodies]
    return asyncio.run(go())


def test_a_question_its_ask_if_skipped_is_compared_as_unserved_not_a_500(monkeypatch):
    """SF-M-05: compare_served read a skipped question's null answer as a dict: 500 for every request with ask_if."""
    app = explain_app(monkeypatch, [], {"q": {"probabilities": {"true": 0.7, "false": 0.3}}, "c": None})
    r, = post_all(app, [{"json": BODY}])
    assert r.status_code == 200
    got = {q["qname"]: q["served_max_diff"] for q in r.json()["questions"]}
    assert got["c"] is None and abs(got["q"]) < 1e-9


def test_a_body_basal_serve_refuses_is_refused_and_a_server_error_names_no_local_path(monkeypatch, capsys):
    """SF-M-05: POST /api/explain read any JSON: a list or an object without questions failed in the explainer with a
    500 naming Python's error, and a server error sent its text (local paths, a driver's message) to the page. A body
    is checked as basal-serve checks it (422), and a server error's text goes to the terminal only."""
    explained = []
    app = explain_app(monkeypatch, explained, {})
    from basal.request import MAX_DEPTH
    deep = dict(BODY, x=json.loads("[" * (MAX_DEPTH + 1) + "]" * (MAX_DEPTH + 1)))
    rs = post_all(app, [{"json": [1, 2]}, {"json": {"state": "Doc"}}, {"content": b"{not json"},
                        {"json": deep}, {"json": dict(BODY, state="boom")}])
    assert [r.status_code for r in rs] == [422, 422, 422, 422, 500]
    assert "/home/someone" not in rs[-1].text and "RuntimeError" in rs[-1].json()["error"]
    assert "/home/someone" in capsys.readouterr().err
    assert [b["state"] for b in explained] == ["boom"]
    # a request with media is the client's to change: 422, not a server error whose text the page no longer shows
    with pytest.raises(viz.RequestError, match="reads text only") as e:
        EXPLAINER.__new__(EXPLAINER).explain(dict(BODY, media=[{"type": "image", "data": "x"}]))
    assert viz.http_status(e.value) == 422
