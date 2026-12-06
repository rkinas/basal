"""check_json (basal/request.py), the admission check every request body passes on the event loop: a body it takes
costs a walk without a location per element and memory that follows its nesting, not its breadth (the walk that named
a location for every element took 5.5 s and 45 times the body's size in memory on 32 MiB of [{}, ...], and held
/health that long). It refuses exactly what the naming walk refuses, with the same messages."""
import json
import math
import tracemalloc

import pytest
from test_http_fuzz_smoke import _cases

from basal.prompt import RequestError
from basal.request import MAX_DEPTH, _locate, _refused, check_json


@pytest.mark.parametrize("item", [b"{},", b"0,", b'"ab",', b'{"a": [1, "x"]},'])
def test_a_wide_body_is_checked_in_memory_that_does_not_grow_with_it(item):
    n = 2**21 // len(item)
    body = json.loads(b'{"state": [' + item * n + item[:-1] + b'], "questions": {"q": {"type": "noul"}}}')
    tracemalloc.start()
    try:
        check_json(body)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 64 * 1024, peak  # (the naming walk: 45 MiB for this 2 MiB body)


def deep(n, leaf=None):
    x = [] if leaf is None else [leaf]
    for _ in range(n - 1):
        x = [x]
    return x


EDGE = [{"questions": {"q": {"t": float("nan")}}}, {"state": float("nan")}, {"\ud800": 1}, ["\udead"], "\ud800", "é",
        float("inf"), 1e999, {"questions": [float("inf")]}, {"x": {"questions": float("nan")}}, [[]] * 3, {}, [],
        {"questions": {"q": {"criteria": ["a", -math.inf]}}}, {"questions": "\udfff"}, {"state": {"k\ud800": 1}},
        *(f(n) for n in (MAX_DEPTH - 1, MAX_DEPTH, MAX_DEPTH + 1, 300) for f in (
            deep, lambda n: {"questions": deep(n)}, lambda n: deep(n, "\ud800"), lambda n: {"questions": deep(n, 1e999)},
            lambda n: deep(n, {})))]


def bodies():
    yield from EDGE
    for _, data in _cases(3000, seed=11):
        try:
            yield json.loads(data)
        except (ValueError, RecursionError):
            pass


@pytest.mark.parametrize("finite", [("questions",), ()])
def test_it_refuses_what_the_naming_walk_refuses_and_with_its_message(finite):
    n = 0
    for body in bodies():
        try:
            _locate(body, MAX_DEPTH, finite)
            said = None
        except RequestError as e:
            said = str(e)
        assert _refused(body, MAX_DEPTH, finite) == (said is not None), (repr(body)[:200], said)
        try:
            check_json(body, finite=finite)
            got = None
        except RequestError as e:
            got = str(e)
        assert got == said
        n += 1
    assert n > 2000


def _said(f, *a, **k):
    try:
        f(*a, **k)
    except RequestError as e:
        return str(e)
    return None


MULTI = [{"state": ["\ud800"], "questions": {"q": {"t": float("nan")}}},  # (two refusals: the walk names one)
         {"a\ud800": 1, "state": deep(300), "questions": {"q": 1e999}},
         {"state": "ok", "x": ["\udead"], "questions": {"q": {"criteria": [-math.inf]}}, "y": deep(400)}]


@pytest.mark.parametrize("finite", [("questions",), ()])
def test_a_body_checked_field_by_field_before_is_refused_as_the_whole_walk_refuses_it(finite):
    """check_json(known=check_parts(body)) (a long body checked as it was read, off the event loop): every body the
    walk refuses is refused with the same message, every body it takes is taken, also one that shares only some of
    the fields (a request without "errors"), and one whose field was replaced is walked there again."""
    from basal.request import check_parts
    n = 0
    for body in [*bodies(), *MULTI]:
        if not isinstance(body, dict):
            continue
        said, parts = _said(check_json, body, finite=finite), check_parts(body, finite)
        assert _said(check_json, body, finite=finite, known=parts) == said, repr(body)[:200]
        some = {k: v for i, (k, v) in enumerate(body.items()) if i % 2 == 0}
        assert _said(check_json, some, finite=finite, known=parts) == _said(check_json, some, finite=finite)
        if body:
            k = next(iter(body))
            other = dict(body, **{k: ["\udfff"]})
            assert _said(check_json, other, finite=finite, known=parts) == _said(check_json, other, finite=finite)
        n += 1
    assert n > 1000


def test_a_long_body_is_parsed_and_checked_off_the_event_loop(monkeypatch):
    """Through basal-serve's app: a body over BIG_BODY is parsed and checked in the read threads (32 MiB of small
    objects held the event loop for about a second there), and admit does not walk its fields again; a short one
    is read as before. The answers and the refusals are the ones of a body read on the event loop."""
    import asyncio
    import threading

    import basal.request as request_module
    from test_calibrate import StubBackend
    from test_http_status import AppServer, on_app

    where, walked, real_read, real_refused = [], [], request_module.read_json, request_module._refused

    def read(raw):
        where.append(threading.current_thread().name)
        return real_read(raw)

    def refused(body, *a):
        walked.append(threading.current_thread().name)
        return real_refused(body, *a)
    monkeypatch.setattr(request_module, "read_json", read)
    monkeypatch.setattr(request_module, "_refused", refused)
    q = {"type": "noul", "instructions": "Ok?", "criteria": {"true": "Yes ~0.8", "false": "No ~0.2"}}
    long_state = [{"k": i} for i in range(2**20 // 8)]  # (about 1.5 MiB, over BIG_BODY)
    srv = AppServer(StubBackend())
    srv.context = (10**9, "test")  # (the stub's tokens: a character each)

    def post(body):
        async def go(c):
            return await c.post("/v1/systemone", content=json.dumps(body).encode(),
                                headers={"content-type": "application/json"})
        return asyncio.run(on_app(srv, go))
    r = post({"state": long_state, "questions": {"q": q}})
    assert r.status_code == 200, r.text
    assert where and all(n.startswith("basal-read") for n in where), where
    assert not [n for n in walked if n == threading.main_thread().name], walked  # (admit: not again, not on the loop)
    bad = post({"state": long_state + ["\udead"], "questions": {"q": q}})
    assert bad.status_code == 422 and bad.json()["error"] == _said(check_json, {"state": long_state + ["\udead"]})
    where.clear()
    assert post({"state": "short", "questions": {"q": q}}).status_code == 200 and not where


def test_a_long_body_of_many_small_values_is_refused_before_it_is_parsed(monkeypatch):
    """32 MiB of small containers ([[],[],...]) took 730-820 MiB to parse, 23 times the body. A long body whose JSON
    values (its commas, arrays and objects outside its strings) would take more than 8 times its size and more than
    64 MiB is refused (422) before json.loads builds them, with a message that says what to send instead. Commas and
    brackets inside strings do not count, and a body within the bound is read as before."""
    import asyncio

    import basal.request as request_module
    from basal.request import BIG_BODY, check_values
    from test_calibrate import StubBackend
    from test_http_status import AppServer, on_app

    parsed = []
    real_read = request_module.read_json
    monkeypatch.setattr(request_module, "read_json", lambda raw: parsed.append(len(raw)) or real_read(raw))
    srv = AppServer(StubBackend())
    srv.context = (10**9, "test")

    def post(raw):
        async def go(c):
            return await c.post("/v1/systemone", content=raw, headers={"content-type": "application/json"})
        return asyncio.run(on_app(srv, go))
    small = b"[" + b"[]," * ((16 * 2**20 - 3) // 3) + b"[]]"  # (16 MiB: about 5.6 million arrays)
    r = post(b'{"state": "x", "questions": {}, "extra": ' + small + b"}")
    assert r.status_code == 422 and "JSON values in 16 MiB" in r.json()["error"] and not parsed
    assert "send the values as fewer, longer ones" in r.json()["error"]
    q = {"type": "noul", "instructions": "Ok?", "criteria": {"true": "Yes ~0.8", "false": "No ~0.2"}}
    texty = json.dumps({"state": "a, [b], {c}, " * (BIG_BODY // 4), "questions": {"q": q}}).encode()
    check_values(texty)  # (its commas and brackets are inside a string)
    r = post(texty)
    assert r.status_code == 200, r.text[:200]
    within = json.dumps({"state": [{"k": i} for i in range(2**20 // 8)], "questions": {"q": q}}).encode()
    check_values(within)
    with pytest.raises(RequestError, match="JSON values"):
        check_values(b"[" + b"1," * (2**25) + b"1]")  # (64 MiB of numbers: more than 64 MiB of values)
