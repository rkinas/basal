"""facts=auto runs off the event loop."""
import asyncio
import threading

import pytest
from test_server import FakeServer

import basal.server as server_module


def test_facts_auto_runs_off_the_event_loop(monkeypatch):
    seen = {}

    def inject_facts(text):
        seen["worker"] = threading.get_ident()
        raise RuntimeError("stop")

    async def go():
        seen["loop"] = threading.get_ident()
        body = {"state": "Umowa z 31.12.2025 na 30 dni.", "facts": "auto",
                "questions": {"q": {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}}}}
        with pytest.raises(RuntimeError, match="stop"):
            await FakeServer([0.5, 0.5]).decide(body)

    monkeypatch.setattr(server_module, "inject_facts", inject_facts)
    asyncio.run(go())
    assert seen["worker"] != seen["loop"]


def test_facts_auto_runs_in_the_preparation_thread_not_beside_the_engine_calls(monkeypatch):
    """The facts pass ran in the default executor, which also runs the engine calls: 32 requests of 0.9 MB with
    "facts": "auto" held a small request for 10 s on the stub engine (0.2 s now). It runs in the preparation thread,
    as media decoding and the long requests' tokenization do, and the engine calls keep the default executor."""
    names = []

    def inject_facts(text):
        names.append(threading.current_thread().name)
        return text

    monkeypatch.setattr(server_module, "inject_facts", inject_facts)
    body = {"state": "Umowa z 31.12.2025 na 30 dni.", "facts": "auto",
            "questions": {"q": {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B"}}}}
    asyncio.run(FakeServer([0.5, 0.5])._run(body))
    assert names and all(n.startswith("basal-prep") for n in names), names
