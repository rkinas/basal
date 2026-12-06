"""MCP navigate / read_page (basal-serve --mcp-tree, basal-mcp --tree): with a basal-navigate tree the MCP server adds
`navigate` (Navigator.search through the server's decisions, the fields of a --queries line and k) and `read_page` (a
node and the passages under it), checked before anything loads; a cancelled search sends no more requests. Through
the stub server of the navigate tests (rank answers from the candidates' texts)."""
import asyncio
import concurrent.futures
import json
import sys
import threading
import time
from contextlib import asynccontextmanager

import pytest

pytest.importorskip("mcp")

import basal.server as server_module  # noqa: E402
from basal import mcp_server  # noqa: E402
from basal.navigate import Navigator, Tree  # noqa: E402
from mcp.client.client import Client  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from tests.test_mcp import free_port, serve  # noqa: E402
from tests.test_navigate import NODES, passport  # noqa: E402
from tests.test_rank import relevance  # noqa: E402
from tests.test_server import FakeServer  # noqa: E402

SETTINGS = {"levels": [{"keep": 1}], "final": {"top": 3}}


class Engine:
    """Server.decide over the stub server whose rank answers follow passport(text)."""

    def __init__(self):
        self.srv, self.bodies = FakeServer(relevance(passport)), []

    async def decide(self, body):
        self.bodies.append(body)
        return await self.srv._run(body)


class Sync:
    """The same answers to Navigator directly, for the expected results."""

    def __init__(self):
        self.srv, self.bodies = FakeServer(relevance(passport)), []

    def request(self, body):
        self.bodies.append(body)
        return asyncio.run(self.srv._run(body))


def session(server, *calls):
    async def go():
        async with Client(server) as c:
            return [await c.call_tool(name, args) if name != "list" else (await c.list_tools()).tools
                    for name, args in calls]
    return asyncio.run(go())


def built(eng=None, models=None, settings=SETTINGS):
    eng = eng or Engine()
    return eng, mcp_server.build(eng.decide, "basal-test", models, navigate=(Tree(NODES), dict(settings)))


def test_the_tools_and_their_schemas():
    _, srv = built()
    tools = {t.name: t for t in session(srv, ("list", None))[0]}
    assert set(tools) == {"decide", "decide_many", "navigate", "read_page"}
    nav, page = tools["navigate"].input_schema, tools["read_page"].input_schema
    assert set(nav["properties"]) == {"query", "turns", "k", "pin", "extra"} and not nav.get("required")
    assert page["required"] == ["id"] and set(page["properties"]) == {"id", "max_chars"}
    assert all(t.annotations.read_only_hint for t in tools.values())
    without = {t.name for t in session(mcp_server.build(Engine().decide), ("list", None))[0]}
    assert without == {"decide", "decide_many"}  # no tree: as before


def test_navigate_answers_as_the_navigator_does():
    eng, srv = built()
    [r] = session(srv, ("navigate", {"query": "How do I renew my passport?", "k": 5}))
    assert not r.is_error
    sync = Sync()
    want = Navigator(sync, Tree(NODES), **SETTINGS).search("How do I renew my passport?", k=5)
    got = r.structured_content
    assert [(h["id"], h["score"]) for h in got["passages"]] == [(h["id"], h["score"]) for h in want["passages"]]
    assert eng.bodies == sync.bodies  # the same requests, in the same order
    assert got["requests"] == sum(s["requests"] for s in want["stages"]) == 4  # (rank requests, as the CLI counts)
    hit = {h["id"]: h for h in got["passages"]}["p3#1"]
    assert hit["page"] == "p3" and hit["group"] == "Passport > Fees" and hit["path"] == "Fees"
    assert hit["text"] == "A passport costs 30." and "choice" in hit


def test_navigate_takes_turns_pins_and_extra_passages():
    eng, srv = built()
    turns = [{"role": "user", "text": "I want to travel."}, {"role": "agent", "text": "Where to?"},
             {"role": "user", "text": "How do I renew my passport?"}]
    [r] = session(srv, ("navigate", {"turns": turns, "k": 10, "pin": ["p1"], "extra": ["p5#1"]}))
    assert not r.is_error
    ids = {h["id"] for h in r.structured_content["passages"]}
    assert {"p1#1", "p1#2", "p5#1"} <= ids  # the pinned page's passages and the extra one reach the last stage
    assert eng.bodies[0]["state"].startswith("Dialogue (the latest turn last):\nUser: I want to travel.")


@pytest.mark.parametrize("args,why", [({}, "give a query or turns"), ({"query": " "}, "give a query or turns"),
                                      ({"query": "q", "turns": ["t"]}, "give a query or turns"),
                                      ({"turns": []}, "give a query or turns"),
                                      ({"turns": [{"role": "user"}]}, "navigate: 'text'")])
def test_navigate_refuses_a_call_without_one_query(args, why):
    _, srv = built()
    [r] = session(srv, ("navigate", args))
    assert r.is_error and why in r.content[0].text


def test_a_server_error_reaches_the_agent():
    async def decide(body):
        raise ValueError("basal server 503: this server has 1024 requests in flight")
    srv = mcp_server.build(decide, navigate=(Tree(NODES), SETTINGS))
    [r] = session(srv, ("navigate", {"query": "passport"}))
    assert r.is_error and "1024 requests in flight" in r.content[0].text


def test_several_models_name_the_model_in_every_request():
    eng, srv = built(models=lambda: ["a", "b"])
    tools, r = session(srv, ("list", None), ("navigate", {"query": "passport renewal", "model": "b"}))
    assert "model" in {t.name: t for t in tools}["navigate"].input_schema["properties"]
    assert "model" not in {t.name: t for t in tools}["read_page"].input_schema["properties"]
    assert not r.is_error and eng.bodies and all(b["model"] == "b" for b in eng.bodies)


def test_read_page_gives_the_node_its_children_and_its_passages():
    eng, srv = built()
    page, passage, top, missing = session(srv, ("read_page", {"id": "p3"}), ("read_page", {"id": "p3#1"}),
                                          ("read_page", {"id": "t2"}), ("read_page", {"id": "nope"}))
    p = page.structured_content
    assert p["kind"] == "page" and p["title"] == "Passport" and p["page"] == "p3" and p["parent"] == "t2"
    assert p["group"] == "Travel: passport and visas"
    assert [c["id"] for c in p["children"]] == ["p3#s1", "p3#2"]
    assert p["passages"] == [{"id": "p3#1", "text": "A passport costs 30.", "path": "Fees"},
                             {"id": "p3#2", "text": "Renew your passport at the office."}] and not p["truncated"]
    q = passage.structured_content
    assert q["page"] == "p3" and q["children"] == [] and [x["id"] for x in q["passages"]] == ["p3#1"]
    assert [x["id"] for x in top.structured_content["passages"]] == ["p3#1", "p3#2", "p4#1"]
    assert "page" not in top.structured_content  # a topic is under no page
    assert missing.is_error and "no node 'nope' in the tree" in missing.content[0].text
    assert eng.bodies == []  # read_page sends no request


def test_read_page_stops_at_max_chars():
    nodes = [{"id": "p", "kind": "page", "text": "Page"}] + [
        {"id": f"p#{i}", "parent": "p", "kind": "passage", "text": "x" * 60} for i in range(5)]
    srv = mcp_server.build(Engine().decide, navigate=(Tree(nodes), {}))
    cut, long = session(srv, ("read_page", {"id": "p", "max_chars": 150}), ("read_page", {"id": "p#0", "max_chars": 100}))
    assert [x["id"] for x in cut.structured_content["passages"]] == ["p#0", "p#1"] and cut.structured_content["truncated"]
    assert long.structured_content["passages"] == [{"id": "p#0", "text": "x" * 60}]
    one = [{"id": "p", "kind": "page", "text": "Page"}, {"id": "p#0", "parent": "p", "text": "y" * 500}]
    [r] = session(mcp_server.build(Engine().decide, navigate=(Tree(one), {})), ("read_page", {"id": "p", "max_chars": 100}))
    assert r.structured_content["passages"] == [{"id": "p#0", "text": "y" * 100}] and r.structured_content["truncated"]


class Counted(dict):
    """A Tree's children, counting the nodes whose children were read."""

    def __init__(self, *a):
        super().__init__(*a)
        self.reads = 0

    def get(self, *a):
        self.reads += 1
        return super().get(*a)


def test_read_page_keeps_a_large_node_within_max_chars():
    """A topic of 5,000 pages × 10 passages: read_page(topic, max_chars=100) listed all 5,000 children and walked all
    50,000 passages before the cut, on the event loop; a 10,000-character passage came back whole as `text` next to
    its 100-character cut. Now: the first 100 children and children_total, a walk that stops at the cut, and the
    node's own text within max_chars too."""
    nodes = [{"id": "t", "kind": "topic", "text": "Topic"}]
    for i in range(5000):
        nodes += [{"id": f"p{i}", "parent": "t", "kind": "page", "text": f"Page {i}"}]
        nodes += [{"id": f"p{i}#{j}", "parent": f"p{i}", "kind": "passage", "text": "z" * 50} for j in range(10)]
    nodes += [{"id": "long", "parent": "p0", "kind": "passage", "text": "X" * 10_000}]
    tree = Tree(nodes)
    tree.children = Counted(tree.children)
    srv = mcp_server.build(Engine().decide, navigate=(tree, {}))
    topic, leaf = session(srv, ("read_page", {"id": "t", "max_chars": 100}),
                          ("read_page", {"id": "long", "max_chars": 100}))
    t = topic.structured_content
    assert [c["id"] for c in t["children"]] == [f"p{i}" for i in range(100)] and t["children_total"] == 5000
    assert [x["id"] for x in t["passages"]] == ["p0#0", "p0#1"] and t["truncated"]
    assert tree.children.reads < 50  # (the walk stopped at the third passage, not after 55,000 nodes)
    x = leaf.structured_content
    assert x["text"] == "X" * 100 and x["passages"] == [{"id": "long", "text": "X" * 100}] and x["truncated"]
    assert "children_total" not in x
    [small] = session(srv, ("read_page", {"id": "p1", "max_chars": 1000}))
    assert "children_total" not in small.structured_content and not small.structured_content["truncated"]


def test_a_cancelled_search_sends_no_more_requests():
    """The search's thread: its request in flight is cancelled on the event loop, and the next one is refused."""
    async def go():
        gate, sent, outcome = asyncio.Event(), [], []

        async def ask(body):
            sent.append(body)
            await gate.wait()
            return {"answers": {}}
        asks = mcp_server._Asks(ask, asyncio.get_running_loop(), model="m")

        def search():  # as Navigator.search calls request(body), one after the other
            for state in ("1", "2"):
                try:
                    outcome.append(asks.request({"state": state}))
                except concurrent.futures.CancelledError as e:
                    outcome.append(type(e))
        thread = threading.Thread(target=search)
        thread.start()
        while not sent:
            await asyncio.sleep(0.01)
        asks.stop()  # as the tool does when its call is cancelled
        await asyncio.to_thread(thread.join, 10)
        return sent, outcome
    sent, outcome = asyncio.run(go())
    assert sent == [{"state": "1", "model": "m"}]
    assert outcome == [concurrent.futures.CancelledError, concurrent.futures.CancelledError]


def test_a_stop_between_the_check_and_the_send_still_cancels_that_request():
    """stop() right after request() found it not stopped, before it scheduled the send: stop() found no request to
    cancel, and the request went out uncancelled (the search's thread then waited for its answer). The check and the
    send are one step now: stop() waits for it, then cancels that request."""
    async def go():
        outcome, done = [], []

        async def ask(body):
            try:
                await asyncio.sleep(3)
            except asyncio.CancelledError:
                done.append("cancelled")
                raise
            done.append("answered")
            return {"answers": {}}
        asks = mcp_server._Asks(ask, asyncio.get_running_loop())

        class Racing(threading.Event):
            """is_set() answers what it read, after a stop() on another thread had its chance to run."""
            first = True

            def is_set(self):
                was = super().is_set()
                if Racing.first:
                    Racing.first = False
                    t = threading.Thread(target=asks.stop)
                    t.start()
                    t.join(0.5)  # (the lock: stop() waits until the request is scheduled)
                return was
        asks.stopped = Racing()

        def search():
            try:
                outcome.append(asks.request({"state": "1"}))
            except concurrent.futures.CancelledError as e:
                outcome.append(type(e))
        await asyncio.wait_for(asyncio.to_thread(search), 10)
        await asyncio.sleep(0.1)
        return outcome, done
    outcome, done = asyncio.run(go())
    assert outcome == [concurrent.futures.CancelledError] and "answered" not in done


def test_navigation_checks_the_tree_and_the_settings(tmp_path):
    t = tmp_path / "tree.jsonl"
    Tree(NODES).save(t)
    tree, kw = mcp_server.navigation(str(t), json.dumps(SETTINGS))
    assert set(tree.nodes) == {n["id"] for n in NODES} and kw == SETTINGS
    assert mcp_server.navigation(str(t))[1] == {}
    for settings, why in [("{not json", "not JSON"), ("[1]", "a JSON object"), ('{"keep": 3}', "keep"),
                          ('{"levels": [3]}', "navigate settings"), ('{"client": 1}', "a JSON object")]:
        with pytest.raises(SystemExit, match=why):
            mcp_server.navigation(str(t), settings)
    with pytest.raises(SystemExit, match="no-such.jsonl"):
        mcp_server.navigation(str(tmp_path / "no-such.jsonl"))
    t.write_text('{"id": "a", "text": "x"}\n{"id": \n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"tree.jsonl:2: not JSON"):
        mcp_server.navigation(str(t))


@pytest.mark.parametrize("level, why", [
    ({"keep": "10"}, r"keep must be a whole number of at least 1, not '10'"),
    ({"keep": 0}, r"keep must be a whole number of at least 1, not 0"),
    ({"keep": 2.5}, r"keep must be a whole number"), ({"keep": True}, r"keep must be a whole number"),
    ({"min_p": "0.5"}, r"min_p must be a number from 0 to 1 \(or null\), not '0.5'"),
    ({"sure": 1.5}, r"sure must be a number from 0 to 1"), ({"min_p": -0.1}, r"min_p must be a number"),
    ({"chunk": -1}, r"chunk must be a whole number of at least 0, not -1"), ({"chunk": "5"}, r"chunk must be")])
def test_a_level_a_search_cannot_use_stops_the_start(tmp_path, level, why):
    """--mcp-navigate '{"levels": [{"keep": "10"}]}' started, and every navigate call then failed with a TypeError
    ('<=' between int and str); MCP.md says the settings are checked when the server starts."""
    t = tmp_path / "tree.jsonl"
    Tree(NODES).save(t)
    with pytest.raises(SystemExit, match=r"^basal: the navigate settings: level 0: " + why):
        mcp_server.navigation(str(t), json.dumps({"levels": [level]}))
    with pytest.raises(ValueError, match="level 1: "):
        Navigator(None, Tree(NODES), levels=[{"keep": 2}, level])
    ok = [{"keep": 3, "min_p": 0, "sure": 1}, {"keep": 1, "min_p": None, "chunk": 0}, {"min_p": 0.25, "x": "kept"}]
    assert mcp_server.navigation(str(t), json.dumps({"levels": ok}))[1] == {"levels": ok}


@pytest.mark.parametrize("parent", [[], {}, 3, True])
def test_a_node_whose_parent_is_no_id_stops_the_start_with_a_message(tmp_path, parent):
    """"parent": [] made Tree's lookup raise TypeError (unhashable), which neither --mcp-tree's check nor
    basal-navigate's loader caught: a traceback at start-up. Now a ValueError naming the node, as for a missing id."""
    t = tmp_path / "tree.jsonl"
    t.write_text(json.dumps({"id": "a", "text": "x"}) + "\n" + json.dumps({"id": "b", "text": "y", "parent": parent})
                 + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"the navigate tree .*tree\.jsonl: node 1: parent must be a node id \(a "
                                         r"string\) or null, not " + type(parent).__name__):
        mcp_server.navigation(str(t))
    from basal.navigate import main
    with pytest.raises(SystemExit, match=r"^basal-navigate: .*tree\.jsonl: node 1: parent must be a node id"):
        main(["search", str(t), "a question"])


def test_basal_serve_checks_mcp_tree_before_a_model_loads(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "resolve", lambda *_, **__: pytest.fail("must reject before loading a model"))
    t = tmp_path / "tree.jsonl"
    t.write_text('{"id": "a"}\n', encoding="utf-8")  # no text
    for argv, why in [(["--mcp-tree", str(t)], "need --mcp on"), (["--mcp", "on", "--mcp-navigate", "{}"],
                                                                   "--mcp-navigate needs --mcp-tree"),
                      (["--mcp", "on", "--mcp-tree", str(t)], "needs a string id and a string text")]:
        monkeypatch.setattr(sys, "argv", ["basal-serve", "--mode", "eager", *argv])
        with pytest.raises(SystemExit, match=why):
            server_module.main()
    a = server_module.parser().parse_args(["--mcp", "on"])
    assert a.mcp_tree is None and a.mcp_navigate is None and server_module.mcp_navigation(a) is None


def test_basal_serve_mcp_on_serves_the_tree_tools(tmp_path):
    t = tmp_path / "tree.jsonl"
    Tree(NODES).save(t)
    a = server_module.parser().parse_args(["--mcp", "on", "--mcp-tree", str(t), "--mcp-navigate", json.dumps(SETTINGS)])
    nav = server_module.mcp_navigation(a)
    eng = Engine()
    routes, run = mcp_server.http(eng, "127.0.0.1", navigate=nav)  # as basal-serve mounts it at /mcp

    @asynccontextmanager
    async def lifespan(_app):
        async with run():
            yield
    port = free_port()
    srv = serve(Starlette(routes=routes, lifespan=lifespan), port)  # uvicorn's loop, the search in its threads
    try:
        url = f"http://127.0.0.1:{port}/mcp"
        tools, r, page = session(url, ("list", None), ("navigate", {"query": "How do I renew my passport?", "k": 2}),
                                 ("read_page", {"id": "p3"}))
    finally:
        srv.should_exit = True
    assert {"navigate", "read_page"} <= {t.name for t in tools}
    assert not r.is_error and [h["page"] for h in r.structured_content["passages"]] == ["p3", "p3"]
    assert eng.bodies and not page.is_error and page.structured_content["title"] == "Passport"


def test_the_bridge_takes_a_tree(monkeypatch, tmp_path):
    t = tmp_path / "tree.jsonl"
    Tree(NODES).save(t)
    seen = {}
    monkeypatch.setattr(mcp_server, "available", lambda: None)
    monkeypatch.setattr(mcp_server, "model_name", lambda url, api_key=None: "m")
    monkeypatch.setattr(mcp_server, "serve_stdio", lambda server: seen.setdefault("server", server))
    mcp_server.main(["--tree", str(t), "--navigate", '{"levels": [{"keep": 2}]}'])
    tools = {x.name for x in session(seen["server"], ("list", None))[0]}
    assert tools == {"decide", "decide_many", "navigate", "read_page"}
    with pytest.raises(SystemExit, match="--navigate needs --tree"):
        mcp_server.main(["--navigate", "{}"])


def test_navigate_searches_do_not_take_the_threads_the_engine_runs_in():
    """--mcp on with a tree: each navigate search waited in a thread of the loop's default executor for its requests,
    and Server.forward runs the engine in that same executor. As many searches as it has threads took them all, the
    engine call never started, and every request hung. Here the default executor has 2 threads, each request runs a
    part in it as the engine does, and 4 searches run at once: all are answered."""
    class Threaded(Engine):
        async def decide(self, body):  # (the engine's part in the default executor, as Server.forward runs it)
            await asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.001)
            return await super().decide(body)
    _, srv = built(Threaded())

    async def go():
        asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=2))
        async with Client(srv) as c:
            calls = [c.call_tool("navigate", {"query": "How do I renew my passport?", "k": 3}) for _ in range(4)]
            return await asyncio.wait_for(asyncio.gather(*calls), 10)
    out = asyncio.run(go())
    assert [r.is_error for r in out] == [False] * 4
    assert all(r.structured_content["passages"] for r in out)
