"""--think reads the questions as the first readout read them (Server.decide hands them to second_readout)."""
import asyncio

from test_think_requests import Probe, Q


def test_think_reads_the_state_readout_1_saw():
    s, seen = Probe(), []

    async def think_one(q):
        seen.append((q["name"], q["state"]))
        return ([0.9, 0.1], "note", 1, 0), None
    s.think_one = think_one
    body = {"state": "Faktura z 15 marca 2024.", "think": "force", "questions": {"q": Q}}
    out = asyncio.run(s._run(body))
    assert seen == [("q", "Faktura z 15 marca 2024.")]
    assert out["answers"]["q"]["think"]["tokens"] == 1
