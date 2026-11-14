"""The requests and the stub engine of the decision rules' answer-identity tests (test_decision_rules_serving.py), and
the writer of their reference answers: tests/data/decision_rules_identity.json holds the bytes of every request's
"answers" as basal-serve answered it before decision rules existed, through its app (http_app) and batching worker,
with an engine whose position probabilities are a hash of each prompt (none of them uniform) and a calibration with
certified thresholds and conformal levels. Its temperatures are 1, so no answer goes through torch's float32 log and
softmax (server.temper), whose last digits differ between platforms (macOS arm64 and Linux x86): every float of the
answers is IEEE-exact Python arithmetic or a float32 conversion, the same bytes on every machine. This module uses
only what that server had, so

  python tests/decision_rules_cases.py tests/data/decision_rules_identity.json

run from a checkout of that server (the module copied into its tests/) writes the reference again."""
import asyncio
import hashlib
import json
import re
import sys

import httpx

from basal.server import http_app

try:
    from tests.test_http_status import AppServer
except ImportError:  # (run as a script from tests/)
    from test_http_status import AppServer

STATE = "Zamówienie 1240 PLN dotarło uszkodzone 3 marca; klient prosi o zwrot pieniędzy w ciągu 14 dni."
STATE_EN = "The parcel with order 1240 arrived damaged on 3 March; the customer asks for a refund within 14 days."

# the plain questions a decision rule may select (noul and score, in every form of criteria), and the others
NOUL = {"type": "noul", "instructions": "Czy klient prosi o zwrot pieniędzy?"}
NOUL_CRIT = {"type": "noul", "instructions": "Does the customer ask for money back?",
             "criteria": {"true": "a refund is asked for", "false": "no refund is asked for"}}
SCORE = {"type": "score", "instructions": "Jak pilna jest sprawa?", "criteria": ["niska", "średnia", "wysoka"]}
SCORE_KEYS = {"type": "score", "instructions": "How severe is the damage?",
              "criteria": {"none": "no damage", "minor": "cosmetic", "major": "unusable", "total": "destroyed"}}
CHOICE = {"type": "choice", "instructions": "Which department?",
          "criteria": {"billing": "Billing", "shipping": "Shipping", "support": "Support"}}
MULTI = {"type": "multi", "instructions": "Which issues apply?", "criteria": ["damage", "delay", "refund"]}
ACT = {"type": "act", "instructions": "Refund now?", "criteria": {"true": "yes", "false": "no"},
       "costs": {"wrong": 5, "defer": 1}}

REQUESTS = {
    "plain": {"state": STATE, "questions": {"noul": NOUL, "noul_crit": NOUL_CRIT, "score": SCORE,
                                            "score_keys": SCORE_KEYS, "choice": CHOICE, "multi": MULTI, "act": ACT}},
    "limits": {"state": STATE_EN, "questions": {
        "noul": dict(NOUL_CRIT, max_error=0.05), "score": dict(SCORE_KEYS, max_error=0.05, coverage=0.9),
        "score_none": dict(SCORE, max_error=0.01), "choice": dict(CHOICE, coverage=0.9)}},
    "gated": {"state": STATE, "questions": {
        "noul": NOUL, "score": SCORE, "after_yes": {"type": "noul", "instructions": "Is it urgent?",
                                                     "ask_if": {"noul": ["yes"]}},
        "after_no": {"type": "noul", "instructions": "Is it urgent?", "ask_if": {"noul": ["no"]}},
        "after_mid": {"type": "noul", "instructions": "Escalate?", "ask_if": {"score": ["1", "2"]}}}},
    "per_question": {"state": STATE_EN, "errors": "per_question", "questions": {
        "noul": NOUL_CRIT, "score": SCORE_KEYS, "bad": {"type": "score", "instructions": "One level?",
                                                        "criteria": ["only"]}}},
}

# the calibration served: temperatures of 1 (fitted ones, so act's answers are "validated"; temper leaves the
# probabilities as they are, the same bytes on every platform), certified thresholds at 0.05 (noul, score; none at
# 0.01) and conformal p_min
CAL = {"temperature_per_prim": {"noul": 1.0, "score": 1.0, "choice": 1.0},
       "thresholds": {"0.05": {"per_type": {"noul": {"confidence": 0.55}, "score": {"confidence": 0.35},
                                            "choice": {"confidence": 0.5}}}},
       "conformal": {"levels": {"0.9": {"per_type": {"score": {"p_min": 0.2}, "choice": {"p_min": 0.25}}}}}}

ORDERS = (1, 2, "auto")  # the option orders served: one, both (their mean), the second only when uncertain


class HashEngine:
    """run_shared of a backend: each prompt's position probabilities from the sha256 of its token ids, so every
    question, option order and state gets its own (and none is uniform)."""
    policies = {}

    def run_shared(self, groups, policy=None):
        out = []
        for g in groups:
            rows = []
            for prompt, ids in zip(g[0], g[1]):
                d = hashlib.sha256(json.dumps(list(prompt)).encode()).digest()
                w = [1 + d[k % 32] for k in range(len(ids))]
                rows.append([x / sum(w) for x in w])
            out.append(rows)
        return out


def server(orders=2):
    """basal-serve's app state with the hash engine and CAL, serving `orders` option orders."""
    srv = AppServer(HashEngine())
    srv.cal, srv.temps, srv.orders = json.loads(json.dumps(CAL)), dict(CAL["temperature_per_prim"]), orders
    return srv


ANSWERS = re.compile(rb'^\{"model":"[^"]*","answers":(.*),"usage":\{', re.S)


def answers_bytes(content):
    """The bytes of a response's "answers", as the server sent them."""
    m = ANSWERS.match(content)
    assert m, content[:200]
    return m.group(1)


def post_all(srv, bodies):
    """POST /v1/systemone of every body at once (the batching worker takes them together) -> [response bytes]."""
    async def run():
        worker = asyncio.get_running_loop().create_task(srv.worker())
        try:
            transport = httpx.ASGITransport(app=http_app(srv, "fast"))
            async with httpx.AsyncClient(transport=transport, base_url="http://basal") as c:
                rs = await asyncio.gather(*(c.post("/v1/systemone", json=b) for b in bodies))
        finally:
            worker.cancel()
        for r in rs:
            assert r.status_code == 200, r.text
        return [r.content for r in rs]
    return asyncio.run(run())


def reference():
    """{"<orders>/<request>": its answers' bytes as text}, each request sent alone."""
    return {f"{o}/{name}": answers_bytes(post_all(server(o), [body])[0]).decode()
            for o in ORDERS for name, body in REQUESTS.items()}


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(reference(), f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
