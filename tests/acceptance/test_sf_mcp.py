"""Acceptance test for the MCP navigate tool's thread use (review finding C-02), written from the reviewer's scenario:
it fails on the reviewed code and passes once the finding is fixed."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("mcp")

from basal import mcp_server  # noqa: E402
from basal.navigate import Tree  # noqa: E402
from mcp.client.client import Client  # noqa: E402
from tests.test_http_status import AppServer, Engine  # noqa: E402
from tests.test_navigate import NODES  # noqa: E402

SETTINGS = {"levels": [{"keep": 1}], "final": {"top": 3}}



def test_sf_c_02__concurrent_navigate_calls_do_not_starve_the_engine():
    """--mcp on: as many concurrent navigate calls as the default executor has threads (2 here, as on a small
    container) must still be answered; the searches must not hold every default-executor thread while the engine call
    they wait for (Server.forward: run_in_executor(None, ...)) queues behind them."""
    srv = AppServer(Engine())
    server = mcp_server.build(srv.decide, "basal-test", None, navigate=(Tree(NODES), dict(SETTINGS)))

    async def go():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(2))
        worker = loop.create_task(srv.worker())
        try:
            async with Client(server) as c:
                calls = [c.call_tool("navigate", {"query": "How do I renew my passport?", "k": 3}) for _ in range(3)]
                try:
                    return await asyncio.wait_for(asyncio.gather(*calls), 2.0)
                except asyncio.TimeoutError:
                    return None
        finally:
            worker.cancel()
    results = asyncio.run(go())
    assert results is not None, "navigate calls deadlocked on the default executor"
    assert all(not r.is_error for r in results)
