"""Regression tests for 3.0.5 server, HTTP framing, router, navigate, MCP, JSONL, and chat fixes."""
import asyncio
import importlib.util
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from basal import chat as chat_mod
from basal import decision_log as dl_mod
from basal import jsonl as jsonl_mod
from basal import mcp_server as mcp_mod
from basal import navigate as nav_mod
from basal import navtree as navtree_mod
from basal import request as req_mod
from basal import router as router_mod
from basal import server as srv_mod
from basal import think as think_mod
from tests.test_calibrate import StubBackend
from tests.test_http_status import AppServer
from tests.test_router import FB, LLM, MID, SMALL, _choice
from tests.test_server import FakeServer
from tests.test_trace import Backend as TraceBackend


# -- 1. Experimental task removal, navtree.units, HTTP 422, and legacy calibration compatibility ----------------------


def test_tasks_module_removed_and_served_types_clean():
    assert importlib.util.find_spec("basal.tasks") is None
    assert srv_mod.SERVED_TYPES == ("choice", "noul", "score", "act", "multi", "tool", "rank")
    for removed in ("classify", "verify", "compress", "extract"):
        assert removed not in srv_mod.SERVED_TYPES
        assert removed in srv_mod.REMOVED_TASK_TYPES


def test_navtree_units_and_crlf_paragraph_splitting(tmp_path):
    text = "First para line 1.\r\nFirst para line 2.\r\n\r\nSecond para.\r\n  \t \r\nThird para."
    paras = [text[a:b] for a, b in navtree_mod.units(text, "paragraph")]
    assert paras == [
        "First para line 1.\r\nFirst para line 2.",
        "Second para.",
        "Third para.",
    ]

    stext = "Dr. Smith arrived early. He left at 5 p.m.\r\n\r\nNext paragraph here!"
    sents = [stext[a:b] for a, b in navtree_mod.units(stext, "sentence")]
    assert sents == [
        "Dr. Smith arrived early.",
        "He left at 5 p.m.",
        "Next paragraph here!",
    ]

    ltext = "one\r\n\r\ntwo\n  \nthree"
    lines = [ltext[a:b] for a, b in navtree_mod.units(ltext, "line")]
    assert lines == ["one", "two", "three"]

    parsed = navtree_mod.parse_text("Alpha paragraph.\r\n\r\nBeta paragraph.\r\n \t \r\nGamma paragraph.")
    assert [sec[1] for sec in parsed[1]] == ["Alpha paragraph.", "Beta paragraph.", "Gamma paragraph."]


@pytest.mark.parametrize("endpoint", ["/v1/systemone", "/v1/basal"])
@pytest.mark.parametrize("task_q", [
    {"type": "classify", "labels": ["billing", "support"]},
    {"type": "verify", "source": "The invoice was paid."},
    {"type": "compress", "question": "What happened?"},
    {"type": "extract", "fields": {"vendor": "Vendor name"}},
])
def test_removed_task_types_return_422_and_per_question_error(endpoint, task_q):
    srv = AppServer(TraceBackend())
    with TestClient(srv_mod.http_app(srv, "eager")) as cl:
        r = cl.post(endpoint, json={"state": "Invoice from Acme Corp.", "questions": {"t": task_q}})
        assert r.status_code == 422, r.text
        err = r.json()
        assert err["code"] == "INVALID_REQUEST"
        assert "removed in basal 3.0.5" in err["error"]
        assert task_q["type"] in err["error"]

        r2 = cl.post(endpoint, json={
            "state": "Invoice from Acme Corp.",
            "errors": "per_question",
            "questions": {
                "bad_first": task_q,
                "good": {"type": "choice", "criteria": ["yes", "no"]},
                "bad_last": dict(task_q),
            },
        })
        assert r2.status_code == 200, r2.text
        d = r2.json()
        assert d["answers"]["bad_first"]["code"] == "INVALID_REQUEST"
        assert "removed in basal 3.0.5" in d["answers"]["bad_first"]["error"]
        assert d["answers"]["bad_last"]["code"] == "INVALID_REQUEST"
        assert "removed in basal 3.0.5" in d["answers"]["bad_last"]["error"]
        assert d["answers"]["good"]["type"] == "choice"
        assert d["usage"]["errors"] == ["bad_first", "bad_last"]


def test_legacy_calibration_with_task_thresholds_and_task_gates_loads_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(srv_mod, "resolve", lambda m, *_, **__: Path(m))
    monkeypatch.setattr(srv_mod, "EagerBackend", StubBackend)
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"weights-v1")
    cid = srv_mod.model_content_id(model_dir)
    wid = srv_mod.model_weights_id(model_dir)

    cal_payload = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.2, "noul": 1.1, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.88, "per_type": {"choice": {"confidence": 0.88}}}},
        "task_thresholds": {
            "classify": {"0.05": 0.9},
            "extract": {"0.05": 0.85},
            "verify": {"not_a_float": "legacy-junk"},
        },
        "task_gates": {"classify": {"0.05": 0.8}, "compress": "legacy"},
        "fitted_on": {
            "model": str(model_dir),
            "model_content": cid,
            "model_weights": wid,
            "orders": 1,
        },
    }
    cal_path = model_dir / "CALIBRATION.json"
    cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")

    raw = srv_mod.read_calibration(cal_path)
    assert "task_thresholds" not in raw
    assert "task_gates" not in raw
    assert raw["thresholds"]["0.05"]["confidence"] == pytest.approx(0.88)

    srv_mod.check_calibration(raw, 1, cal_path)
    assert srv_mod.calibration_mismatch(raw, str(model_dir), model_dir, content=cid, had_thresholds=True) is None

    loaded, path_out, why = srv_mod.load_calibration(model_dir, "eager", None, None, 1)
    assert path_out == cal_path and why is None
    assert loaded["temperature_per_prim"]["choice"] == pytest.approx(1.2)
    assert "task_thresholds" not in loaded
    assert "task_gates" not in loaded

    # End-to-end Server startup with --strict-calibration succeeds cleanly
    args = srv_mod.parser().parse_args([
        "--mode", "eager", "--model", str(model_dir), "--orders", "1", "--strict-calibration",
    ])
    srv = srv_mod.Server(args)
    assert srv.cal_mismatch is None and srv.cal_unvalidated is None
    assert "task_thresholds" not in srv.cal and "task_gates" not in srv.cal


def test_decision_log_deferred_and_think_without_tasks():
    assert dl_mod.deferred({"type": "choice", "choice": None, "abstain": True}) is True
    assert dl_mod.deferred({"type": "choice", "choice": "a", "abstain": False}) is False
    assert dl_mod.deferred({"type": "act", "action": "defer", "deferred": True}) is True
    assert dl_mod.deferred({"type": "act", "action": "review"},
                           {"type": "act", "costs": {"approve": {"a": 0, "b": 1}, "review": {"a": 0.5, "b": 0.5}},
                            "defer_action": "review"}) is True
    assert dl_mod.deferred({"type": "rank", "top": "p1", "ranking": []}) is False

    class ProbeThink(think_mod.ThinkServer, FakeServer):
        def __init__(self):
            FakeServer.__init__(self, lambda p, ids: [1 / len(ids)] * len(ids))
            self.think, self.think_cal, self.think_cal_name, self.think_log = "force", {}, "off", None
            self.thought = []

        async def think_one(self, q):
            self.thought.append(q["name"])
            return ([0.9, 0.1], "reason", 2, 0), None

    s = ProbeThink()
    out = asyncio.run(s._run({"state": "text", "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}}}))
    assert s.thought == ["q"]
    assert out["answers"]["q"]["choice"] == "a"


# -- 2. HTTP request framing security (unit + real uvicorn httptools sockets) -----------------------------------------


def test_parse_head_framing_edge_cases():
    # Proxy-Connection: Upgrade behaves like Connection: Upgrade on httptools
    proxy_h2c_cl = (
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Proxy-Connection: Upgrade\r\nUpgrade: h2c\r\nContent-Length: 100000\r\n\r\n"
    )
    assert req_mod._parse_head_framing(proxy_h2c_cl, ws_enabled=False, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)
    assert req_mod._parse_head_framing(proxy_h2c_cl, ws_enabled=True, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)

    # Proxy-Connection: Upgrade + Upgrade: websocket must NEVER enter passthrough even when ws_enabled=True
    proxy_ws = (
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Proxy-Connection: Upgrade\r\nUpgrade: websocket\r\n\r\n"
    )
    assert req_mod._parse_head_framing(proxy_ws, ws_enabled=True, is_httptools=True) == (req_mod._S_UPGRADE_DROP, 0)

    # HTAB in Transfer-Encoding / Connection / Proxy-Connection / Upgrade / Content-Length fails closed (400)
    tab_cases = [
        (
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\t\r\nTransfer-Encoding: chunked\r\n\r\n"
        ),
        (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Connection: upgrade\t\r\nUpgrade: h2c\r\n\r\n"
        ),
        (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Proxy-Connection: upgrade\t\r\nUpgrade: h2c\r\n\r\n"
        ),
        (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Connection: upgrade\r\nUpgrade: h2c\t\r\n\r\n"
        ),
        (
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Length: 5\t\r\n\r\n"
        ),
        # Duplicate chunked, trailing comma TE, TE + CL conflict on httptools
        (
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n"
        ),
        (
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked, \r\n\r\n"
        ),
        (
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n"
        ),
    ]
    for head in tab_cases:
        assert req_mod._parse_head_framing(head, ws_enabled=False, is_httptools=True) == (req_mod._S_REJECT_400, 0)
        assert req_mod._parse_head_framing(head, ws_enabled=True, is_httptools=True) == (req_mod._S_REJECT_400, 0)

    # Mid or trailing HTAB fails closed consistently on BOTH httptools and h11
    both_tab_reject = [
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: upgrade\t\r\n\r\n",
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: upgrade\t, keep-alive\r\n\r\n",
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nProxy-Connection: upgrade\t\r\nUpgrade: h2c\r\n\r\n",
        b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\t\r\n\r\n",
        b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\t\r\n\r\n",
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\t\r\n\r\n",
    ]
    for head in both_tab_reject:
        for is_ht in (True, False):
            for ws_en in (False, True):
                assert req_mod._parse_head_framing(head, ws_enabled=ws_en, is_httptools=is_ht) == (
                    req_mod._S_REJECT_400, 0
                )

    # RFC 9110 leading HTAB OWS succeeds cleanly on BOTH httptools and h11
    for is_ht in (True, False):
        assert req_mod._parse_head_framing(
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection:\tkeep-alive\r\n\r\n",
            ws_enabled=False, is_httptools=is_ht,
        ) == (req_mod._S_HEAD, 0)
        assert req_mod._parse_head_framing(
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding:\tchunked\r\n\r\n",
            ws_enabled=False, is_httptools=is_ht,
        ) == (req_mod._S_CHUNK_LINE, 0)
        assert req_mod._parse_head_framing(
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length:\t5\r\n\r\n",
            ws_enabled=False, is_httptools=is_ht,
        ) == (req_mod._S_BODY_CL, 5)
        assert req_mod._parse_head_framing(
            b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade:\twebsocket\r\n\r\n",
            ws_enabled=True, is_httptools=is_ht,
        ) == (req_mod._S_PASSTHROUGH, 0)

    # Trailing space on Upgrade: websocket stays synced with llhttp (False -> drop) vs h11 (True -> passthrough)
    ws_trailing_sp = b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket \r\n\r\n"
    assert req_mod._parse_head_framing(ws_trailing_sp, ws_enabled=True, is_httptools=True) == (
        req_mod._S_UPGRADE_DROP, 0
    )
    assert req_mod._parse_head_framing(ws_trailing_sp, ws_enabled=True, is_httptools=False) == (
        req_mod._S_PASSTHROUGH, 0
    )
    assert req_mod._parse_head_framing(ws_trailing_sp, ws_enabled=False, is_httptools=False) == (
        req_mod._S_HEAD, 0
    )

    # Proxy-Connection: Upgrade with leading HTAB still never enters passthrough
    proxy_ws_tab = b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nProxy-Connection:\tUpgrade\r\nUpgrade: websocket\r\n\r\n"
    assert req_mod._parse_head_framing(proxy_ws_tab, ws_enabled=True, is_httptools=True) == (
        req_mod._S_UPGRADE_DROP, 0
    )
    assert req_mod._parse_head_framing(proxy_ws_tab, ws_enabled=True, is_httptools=False) == (
        req_mod._S_HEAD, 0
    )

    # Clean legitimate requests still work
    assert req_mod._parse_head_framing(
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        ws_enabled=False, is_httptools=True,
    ) == (req_mod._S_HEAD, 0)
    assert req_mod._parse_head_framing(
        b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 42\r\n\r\n",
        ws_enabled=False, is_httptools=True,
    ) == (req_mod._S_BODY_CL, 42)
    assert req_mod._parse_head_framing(
        b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n",
        ws_enabled=False, is_httptools=True,
    ) == (req_mod._S_CHUNK_LINE, 0)
    assert req_mod._parse_head_framing(
        b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n",
        ws_enabled=True, is_httptools=True,
    ) == (req_mod._S_PASSTHROUGH, 0)


def _start_uvicorn_httptools(head_timeout=0.4):
    import uvicorn

    srv = AppServer(TraceBackend())
    asgi = srv_mod.http_app(srv, "eager")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(32)
    config = uvicorn.Config(
        asgi, host="127.0.0.1", port=port,
        http=req_mod.bounded_http_protocol(head_timeout=head_timeout),
        ws="none", log_level="error",
    )
    uv = uvicorn.Server(config)
    uv.install_signal_handlers = lambda: None
    th = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    th.start()
    deadline = time.monotonic() + 5.0
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert uv.started
    return uv, th, sock, port


def _recv_http_response(conn):
    conn.settimeout(5.0)
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buf += chunk
    head, _, rest = buf.partition(b"\r\n\r\n")
    cl = 0
    for line in head.split(b"\r\n")[1:]:
        if line.lower().startswith(b"content-length:"):
            cl = int(line.split(b":", 1)[1].strip())
    while len(rest) < cl:
        chunk = conn.recv(4096)
        if not chunk:
            break
        rest += chunk
    return head.decode("latin1"), rest[:cl]


def _assert_closed_after_400(conn):
    head, _ = _recv_http_response(conn)
    assert head.startswith("HTTP/1.1 400 "), head
    # Server must close connection (no pipelined bypass)
    conn.settimeout(2.0)
    try:
        more = conn.recv(4096)
    except (ConnectionResetError, BrokenPipeError):
        more = b""
    assert more == b""


def test_http_framing_bypass_triggers_blocked_on_real_httptools_socket():
    pytest.importorskip("httptools")
    uv, th, sock, port = _start_uvicorn_httptools(head_timeout=0.35)
    big = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + b"x" * 70000 + b"\r\n\r\n"
    slow = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: "
    try:
        # Trigger 1a: Proxy-Connection: Upgrade + Upgrade: h2c + Content-Length -> stays in sync, enforces 431
        proxy_cl = (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Proxy-Connection: Upgrade\r\nUpgrade: h2c\r\nContent-Length: 100000\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(proxy_cl)
            h1, b1 = _recv_http_response(conn)
            assert h1.startswith("HTTP/1.1 200 "), h1
            assert json.loads(b1)["status"] == "ok"
            conn.sendall(big)
            h2, _ = _recv_http_response(conn)
            assert h2.startswith("HTTP/1.1 431 "), h2

        # Trigger 1b: Proxy-Connection: Upgrade + Upgrade: h2c + TE: chunked -> enforces 408 on slowloris
        proxy_te = (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Proxy-Connection: Upgrade\r\nUpgrade: h2c\r\nTransfer-Encoding: chunked\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(proxy_te)
            h1, _ = _recv_http_response(conn)
            assert h1.startswith("HTTP/1.1 200 "), h1
            conn.sendall(slow)
            h2, _ = _recv_http_response(conn)
            assert h2.startswith("HTTP/1.1 408 "), h2

        # Trigger 2: Transfer-Encoding: chunked\t followed by Transfer-Encoding: chunked -> 400 + close
        te_tab = (
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Transfer-Encoding: chunked\t\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"0\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(te_tab + big)
            _assert_closed_after_400(conn)

        # Trigger 3a: Connection: upgrade\t + Upgrade: h2c with pipelined oversized header in same packet -> 400 + close
        conn_tab = (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Connection: upgrade\t\r\nUpgrade: h2c\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(conn_tab + big)
            _assert_closed_after_400(conn)

        # Trigger 3b: Proxy-Connection: upgrade\t + Upgrade: h2c with pipelined slowloris -> 400 + close
        pconn_tab = (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Proxy-Connection: upgrade\t\r\nUpgrade: h2c\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(pconn_tab + slow)
            _assert_closed_after_400(conn)

        # Extra fail-closed checks: duplicate chunked, TE+CL conflict, invalid chunk hex, invalid chunk CRLF
        for bad_wire in (
            (
                b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
            ),
            (
                b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n"
            ),
            (
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n\r\nZZ\r\n"
            ),
            (
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n1\r\naXX"
            ),
            # Strict CRLF in chunked framing: bare LF in chunk-size, double CR in chunk-size, bare LF after chunk data
            (
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n0\n\r\n"
            ),
            (
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n5\r\r\nhello\r\n0\r\n\r\n"
            ),
            (
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n5\r\nhello\n0\r\n\r\n"
            ),
            # Mid/trailing HTAB fail closed
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: upgrade\t, keep-alive\r\n\r\n",
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\t\r\n\r\n",
            b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\t\r\n\r\n",
        ):
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
                conn.sendall(bad_wire)
                _assert_closed_after_400(conn)

        # Sanity: valid keep-alive, RFC 9110 leading HTAB OWS, and valid chunked POST /v1/systemone succeed
        payload = json.dumps({
            "state": "Doc",
            "questions": {"q": {"type": "choice", "criteria": {"a": "opt a ~0.8", "b": "opt b ~0.2"}}},
        }).encode()
        chunked_req = (
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
            + f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection:\tkeep-alive\r\n\r\n")
            h1, b1 = _recv_http_response(conn)
            assert h1.startswith("HTTP/1.1 200 "), h1
            assert json.loads(b1)["status"] == "ok"

            conn.sendall(
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length:\t"
                + str(len(payload)).encode() + b"\r\n\r\n" + payload
            )
            h_cl, b_cl = _recv_http_response(conn)
            assert h_cl.startswith("HTTP/1.1 200 "), h_cl
            assert json.loads(b_cl)["answers"]["q"]["choice"] == "a"

            conn.sendall(
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nTransfer-Encoding:\tchunked\r\n\r\n"
                + f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n"
            )
            h_te, b_te = _recv_http_response(conn)
            assert h_te.startswith("HTTP/1.1 200 "), h_te
            assert json.loads(b_te)["answers"]["q"]["choice"] == "a"

            conn.sendall(chunked_req)
            h2, b2 = _recv_http_response(conn)
            assert h2.startswith("HTTP/1.1 200 "), h2
            assert json.loads(b2)["answers"]["q"]["choice"] == "a"
    finally:
        uv.should_exit = True
        th.join(5.0)
        sock.close()


def test_http_framing_leading_htab_and_strict_chunked_crlf_on_real_h11_socket(monkeypatch):
    import uvicorn

    monkeypatch.setitem(sys.modules, "uvicorn.protocols.http.httptools_impl", None)
    proto_cls = req_mod.bounded_http_protocol(head_timeout=0.35)
    srv = AppServer(TraceBackend())
    asgi = srv_mod.http_app(srv, "eager")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(32)
    uv = uvicorn.Server(uvicorn.Config(asgi, host="127.0.0.1", port=port, http=proto_cls, ws="none", log_level="error"))
    uv.install_signal_handlers = lambda: None
    th = threading.Thread(target=uv.run, kwargs={"sockets": [sock]}, daemon=True)
    th.start()
    deadline = time.monotonic() + 5.0
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert uv.started
    try:
        payload = json.dumps({
            "state": "Doc",
            "questions": {"q": {"type": "choice", "criteria": {"a": "opt a ~0.8", "b": "opt b ~0.2"}}},
        }).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
            conn.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection:\tkeep-alive\r\n\r\n")
            h1, b1 = _recv_http_response(conn)
            assert h1.startswith("HTTP/1.1 200 "), h1
            assert json.loads(b1)["status"] == "ok"

            conn.sendall(
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length:\t"
                + str(len(payload)).encode() + b"\r\n\r\n" + payload
            )
            h2, b2 = _recv_http_response(conn)
            assert h2.startswith("HTTP/1.1 200 "), h2
            assert json.loads(b2)["answers"]["q"]["choice"] == "a"

            conn.sendall(
                b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nTransfer-Encoding:\tchunked\r\n\r\n"
                + f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n"
            )
            h3, b3 = _recv_http_response(conn)
            assert h3.startswith("HTTP/1.1 200 "), h3
            assert json.loads(b3)["answers"]["q"]["choice"] == "a"

        for bad_wire in (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: upgrade\t\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: upgrade\t, keep-alive\r\n\r\n",
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\t\r\n\r\n0\r\n\r\n",
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\t\r\n\r\n",
            b"GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\t\r\n\r\n",
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\n\r\n",
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\r\nhello\r\n0\r\n\r\n",
            b"POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\n0\r\n\r\n",
        ):
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
                conn.sendall(bad_wire)
                _assert_closed_after_400(conn)
    finally:
        uv.should_exit = True
        th.join(5.0)
        sock.close()


# -- 3. act full-form cost matrix with typed keys ---------------------------------------------------------------------


@pytest.mark.parametrize("outcomes,full_costs,probs,expected_action", [
    (
        [1, 2],
        {"keep": {"1": 0, "2": 10}, "escalate": {"1": 2, "2": 1}},
        [0.2, 0.8],
        "escalate",
    ),
    (
        [None, "x"],
        {"skip": {"null": 0, "x": 10}, "handle": {"null": 1, "x": 0}},
        [0.1, 0.9],
        "handle",
    ),
    (
        [True, False],
        {"approve": {"true": 0, "false": 20}, "deny": {"true": 3, "false": 0}},
        [0.8, 0.2],
        "deny",
    ),
    (
        ["ok", "bad"],
        {"ship": {"ok": 0, "bad": 10}, "hold": {"ok": 1, "bad": 0}},
        [0.95, 0.05],
        "ship",
    ),
])
def test_act_full_form_and_short_form_costs_with_typed_outcomes(outcomes, full_costs, probs, expected_action):
    # Full-form cost matrix with JSON-stringified typed keys
    items = srv_mod.to_items("Event", {"a": {"type": "act", "criteria": outcomes, "costs": full_costs}})
    assert len(items) == 1
    act = items[0]["act"]
    assert set(act["costs"][next(iter(full_costs))]) == set(outcomes)

    srv = FakeServer(lambda p, ids, pr=probs: pr)
    srv.orders = 1
    out = asyncio.run(srv._run({
        "state": "Event",
        "questions": {"a": {"type": "act", "criteria": outcomes, "costs": full_costs}},
    }))
    ans = out["answers"]["a"]
    assert ans["action"] == expected_action
    assert set(ans["expected_costs"]) == set(full_costs)

    # Short-form costs with typed outcomes also work cleanly
    short_costs = {"wrong": 10, "defer": 3}
    items_s = srv_mod.to_items("Event", {"a": {"type": "act", "criteria": outcomes, "costs": short_costs}})
    assert items_s[0]["act"]["short"] == (10.0, 3.0)
    out_s = asyncio.run(srv._run({
        "state": "Event",
        "questions": {"a": {"type": "act", "criteria": outcomes, "costs": short_costs}},
    }))
    ans_s = out_s["answers"]["a"]
    expected_short = outcomes[0] if probs[0] >= 0.7 else outcomes[1] if probs[1] >= 0.7 else "defer"
    assert ans_s["action"] == expected_short


def test_act_full_form_costs_rejects_missing_or_extra_typed_keys():
    srv = AppServer(TraceBackend())
    with TestClient(srv_mod.http_app(srv, "eager")) as cl:
        # Missing "2" in full-form row (has extra "3")
        r = cl.post("/v1/systemone", json={
            "state": "Event",
            "questions": {
                "a": {
                    "type": "act",
                    "criteria": [1, 2],
                    "costs": {"keep": {"1": 0, "3": 5}, "drop": {"1": 1, "2": 0}},
                },
            },
        })
        assert r.status_code == 422, r.text
        assert "costs['keep']" in r.json()["error"]

        # Mixed full-form / invalid key on [None, "x"]
        r2 = cl.post("/v1/systemone", json={
            "state": "Event",
            "questions": {
                "a": {
                    "type": "act",
                    "criteria": [None, "x"],
                    "costs": {"a1": {"None": 0, "x": 5}, "a2": {"null": 1, "x": 0}},
                },
            },
        })
        assert r2.status_code == 422, r2.text


# -- 4. Attached shard directory digest -------------------------------------------------------------------------------


def _make_sharded_checkpoint(base: Path, shard1=b"shard-one-bytes", shard2=b"shard-two-bytes"):
    base.mkdir(parents=True, exist_ok=True)
    shards = base / "shards"
    shards.mkdir(exist_ok=True)
    (shards / "model-00001-of-00002.safetensors").write_bytes(shard1)
    (shards / "model-00002-of-00002.safetensors").write_bytes(shard2)
    index = {
        "metadata": {"total_size": len(shard1) + len(shard2)},
        "weight_map": {
            "layer.0.weight": "shards/model-00001-of-00002.safetensors",
            "layer.1.weight": "shards/model-00001-of-00002.safetensors",
            "layer.2.weight": "shards/model-00002-of-00002.safetensors",
        },
    }
    (base / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (base / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")


def test_attached_symlinked_shards_included_in_content_and_weights_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(srv_mod, "resolve", lambda m, *_, **__: Path(m))
    monkeypatch.setattr(srv_mod, "EagerBackend", StubBackend)
    base = tmp_path / "base"
    _make_sharded_checkpoint(base)

    attached = tmp_path / "attached"
    attached.mkdir()
    os.symlink(base / "shards", attached / "shards")
    os.symlink(base / "model.safetensors.index.json", attached / "model.safetensors.index.json")
    (attached / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")

    # Deduplicated content keys include both shards from the symlinked dir
    base_content = srv_mod.model_content(base)
    att_content = srv_mod.model_content(attached)
    assert set(att_content) == set(base_content)
    assert "shards/model-00001-of-00002.safetensors" in att_content
    assert "shards/model-00002-of-00002.safetensors" in att_content

    cid_before = srv_mod.model_content_id(attached)
    wid_before = srv_mod.model_weights_id(attached)
    assert cid_before is not None and wid_before is not None
    assert cid_before == srv_mod.model_content_id(base)
    assert wid_before == srv_mod.model_weights_id(base)

    # Write strict calibration bound to attached checkpoint
    cal = {
        "prompt": 1,
        "temperature_per_prim": {"choice": 1.1, "noul": 1.0, "score": 1.0},
        "thresholds": {"0.05": {"confidence": 0.9, "per_type": {"choice": {"confidence": 0.9}}}},
        "fitted_on": {
            "model": str(attached),
            "model_content": cid_before,
            "model_weights": wid_before,
            "orders": 1,
        },
    }
    (attached / "CALIBRATION.json").write_text(json.dumps(cal), encoding="utf-8")
    assert srv_mod.calibration_mismatch(cal, str(attached), attached, had_thresholds=True) is None
    srv_ok = srv_mod.Server(srv_mod.parser().parse_args([
        "--mode", "eager", "--model", str(attached), "--orders", "1", "--strict-calibration",
    ]))
    assert srv_ok.cal_mismatch is None and srv_ok.cal_unvalidated is None

    # Mutate a weight byte inside base/shards -> BOTH digests change and --strict-calibration fails
    (base / "shards" / "model-00001-of-00002.safetensors").write_bytes(b"shard-one-MUTED")
    cid_after = srv_mod.model_content_id(attached)
    wid_after = srv_mod.model_weights_id(attached)
    assert cid_after != cid_before
    assert wid_after != wid_before

    why = srv_mod.calibration_mismatch(cal, str(attached), attached, had_thresholds=True)
    assert why is not None and "holds other model files" in why
    with pytest.raises(SystemExit, match="holds other model files"):
        srv_mod.Server(srv_mod.parser().parse_args([
            "--mode", "eager", "--model", str(attached), "--orders", "1", "--strict-calibration",
        ]))


def test_indexed_shards_security_and_missing_shard_checks(tmp_path):
    # Path traversal with ..
    d1 = tmp_path / "escape"
    d1.mkdir()
    (d1 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes checkpoint"):
        srv_mod.model_content_id(d1)

    # Absolute path in weight_map
    d2 = tmp_path / "abs"
    d2.mkdir()
    (d2 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": str(tmp_path / "secret.safetensors")}}), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="relative checkpoint path"):
        srv_mod.model_content_id(d2)

    # Missing / broken-symlink indexed shard
    d3 = tmp_path / "missing"
    d3.mkdir()
    os.symlink(tmp_path / "nonexistent_shards", d3 / "shards")
    (d3 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "shards/model-00001.safetensors"}}), encoding="utf-8",
    )
    assert srv_mod._has_weight_files(d3) is False
    with pytest.raises(FileNotFoundError, match="missing or not a file"):
        srv_mod.model_content_id(d3)

    # Unreferenced non-weight file does not count as weight files, whereas an active indexed shard does
    d4 = tmp_path / "nonweight"
    d4.mkdir()
    (d4 / "notes.txt").write_text("not weights", encoding="utf-8")
    assert srv_mod._has_weight_files(d4) is False
    (d4 / ".head.safetensors").write_bytes(b"head-weights")
    (d4 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": ".head.safetensors"}}), encoding="utf-8",
    )
    assert srv_mod._has_weight_files(d4) is True

    # Existing symlinked indexed safetensors shard counts as weight files
    d5_src = tmp_path / "ext_w"
    d5_src.mkdir()
    (d5_src / "part1.safetensors").write_bytes(b"weights")
    d5 = tmp_path / "valid_symlink"
    d5.mkdir()
    os.symlink(d5_src, d5 / "shards")
    (d5 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "shards/part1.safetensors"}}), encoding="utf-8",
    )
    assert srv_mod._has_weight_files(d5) is True


def test_hf_snapshot_model_files_includes_symlinked_shard_directory(tmp_path):
    repo = tmp_path / "models--org--sharded"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    snap = repo / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)

    blob_shard = blobs / ("1" * 64)
    blob_shard.write_bytes(b"hf-shard-data")
    blob_idx = blobs / ("2" * 64)
    blob_idx.write_text(json.dumps({"weight_map": {"w": "shards/part1.safetensors"}}), encoding="utf-8")

    # External shard directory holding a symlink into blobs/, symlinked into snapshot
    ext_shards = tmp_path / "ext_shards"
    ext_shards.mkdir()
    os.symlink(os.path.relpath(blob_shard, ext_shards), ext_shards / "part1.safetensors")
    os.symlink(ext_shards, snap / "shards")
    os.symlink(os.path.relpath(blob_idx, snap), snap / "model.safetensors.index.json")

    mf = srv_mod.model_files(snap)
    assert mf is not None
    assert "shards/part1.safetensors" in mf
    assert mf["shards/part1.safetensors"][1] == "1" * 64


def test_dual_index_checkpoint_reads_only_safetensors_index(tmp_path):
    # Local checkpoint with both index files, only safetensors shard present (and broken/missing bin shard)
    d = tmp_path / "dual_local"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (d / "model-00001-of-00001.safetensors").write_bytes(b"st-weights")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8",
    )
    (d / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model-00001-of-00001.bin"}}), encoding="utf-8",
    )
    content = srv_mod.model_content(d)
    assert content is not None
    assert "model-00001-of-00001.safetensors" in content
    assert "pytorch_model-00001-of-00001.bin" not in content
    assert srv_mod._has_weight_files(d) is True

    # HF snapshot with both index files and only safetensors downloaded
    repo = tmp_path / "models--org--dual"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    snap = repo / "snapshots" / ("b" * 40)
    snap.mkdir(parents=True)
    for name, data, bname in (
        ("config.json", b'{"model_type": "qwen3"}', "a" * 64),
        ("model-00001.safetensors", b"st-blob", "b" * 64),
        ("model.safetensors.index.json", json.dumps({"weight_map": {"w": "model-00001.safetensors"}}).encode(), "c" * 64),
        ("pytorch_model.bin.index.json", json.dumps({"weight_map": {"w": "pytorch_model.bin"}}).encode(), "d" * 64),
    ):
        bp = blobs / bname
        bp.write_bytes(data)
        os.symlink(os.path.relpath(bp, snap), snap / name)
    mf = srv_mod.model_files(snap)
    assert mf is not None
    assert "model-00001.safetensors" in mf
    assert "pytorch_model.bin" not in mf

    # Fallback to pytorch_model.bin.index.json when model.safetensors.index.json is absent
    bin_only = tmp_path / "bin_only"
    bin_only.mkdir()
    bin_shards = tmp_path / "bin_shards"
    bin_shards.mkdir()
    (bin_shards / "pytorch_model-00001.bin").write_bytes(b"bin-weights")
    os.symlink(bin_shards, bin_only / "shards")
    (bin_only / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "shards/pytorch_model-00001.bin"}}), encoding="utf-8",
    )
    bin_content = srv_mod.model_content(bin_only)
    assert bin_content is not None and "shards/pytorch_model-00001.bin" in bin_content

    # Broken safetensors index symlink raises OSError instead of falling through to pytorch_model.bin.index.json
    broken = tmp_path / "broken_idx"
    broken.mkdir()
    os.symlink(tmp_path / "no_such_index.json", broken / "model.safetensors.index.json")
    (broken / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model.bin"}}), encoding="utf-8",
    )
    with pytest.raises(OSError, match="broken weight index symlink"):
        srv_mod.model_content(broken)


def test_indexed_shards_includes_every_active_shard_and_excludes_unreferenced_hidden_or_ignored(tmp_path):
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "model-00001.safetensors").write_bytes(b"real-weights")
    (ext / ".head.safetensors").write_bytes(b"hidden-head-weights")

    d = tmp_path / "filtered"
    d.mkdir()
    (d / "prepared").mkdir()
    (d / "prepared" / "kernel.safetensors").write_bytes(b"prepared-kernel")
    (d / ".unreferenced.safetensors").write_bytes(b"unreferenced-hidden")
    (d / "CALIBRATION.json").write_text('{"prompt": 2}', encoding="utf-8")
    (d / "README.md").write_text("# card", encoding="utf-8")
    os.symlink(ext, d / "shards")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "a": "shards/model-00001.safetensors",
                "b": "shards/.head.safetensors",
            },
        }),
        encoding="utf-8",
    )
    content = srv_mod.model_content(d)
    assert content is not None
    assert "shards/model-00001.safetensors" in content
    assert "shards/.head.safetensors" in content
    cid_before = srv_mod.model_content_id(d)
    wid_before = srv_mod.model_weights_id(d)
    for excluded in (".unreferenced.safetensors", "CALIBRATION.json", "README.md", "prepared/kernel.safetensors"):
        assert excluded not in content

    # Mutating the active hidden shard changes BOTH model_content_id and model_weights_id
    (ext / ".head.safetensors").write_bytes(b"hidden-head-MUTATED")
    assert srv_mod.model_content_id(d) != cid_before
    assert srv_mod.model_weights_id(d) != wid_before

    # HF snapshot model_files includes active hidden shards in weight_map while excluding unreferenced hidden/ignored files
    repo = tmp_path / "models--org--filtered"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    snap = repo / "snapshots" / ("c" * 40)
    snap.mkdir(parents=True)
    blob_w = blobs / ("3" * 64)
    blob_w.write_bytes(b"real-weights")
    blob_h = blobs / ("5" * 64)
    blob_h.write_bytes(b"hidden-head")
    blob_idx = blobs / ("4" * 64)
    blob_idx.write_text(
        json.dumps({
            "weight_map": {
                "a": "model-00001.safetensors",
                "b": ".hidden/x.safetensors",
            },
        }),
        encoding="utf-8",
    )
    (snap / ".hidden").mkdir()
    os.symlink(os.path.relpath(blob_w, snap), snap / "model-00001.safetensors")
    os.symlink(os.path.relpath(blob_h, snap / ".hidden"), snap / ".hidden" / "x.safetensors")
    os.symlink(os.path.relpath(blob_idx, snap), snap / "model.safetensors.index.json")
    (snap / ".secret").write_bytes(b"unreferenced-secret")
    (snap / "CALIBRATION.json").write_text('{"prompt": 2}', encoding="utf-8")
    mf = srv_mod.model_files(snap)
    assert mf is not None
    assert set(mf) == {"model-00001.safetensors", ".hidden/x.safetensors", "model.safetensors.index.json"}


def test_metadata_only_snapshot_and_corrupt_index_in_model_files(tmp_path):
    # Metadata-only HF snapshot (index present, zero weight files, no shard symlinks) returns None cleanly
    repo = tmp_path / "models--org--metaonly"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    snap = repo / "snapshots" / ("d" * 40)
    snap.mkdir(parents=True)
    blob_cfg = blobs / ("5" * 64)
    blob_cfg.write_text('{"model_type": "qwen3"}', encoding="utf-8")
    blob_idx = blobs / ("6" * 64)
    blob_idx.write_text(
        json.dumps({
            "weight_map": {
                "l0": "model-00001-of-00002.safetensors",
                "l1": "model-00002-of-00002.safetensors",
            },
        }),
        encoding="utf-8",
    )
    os.symlink(os.path.relpath(blob_cfg, snap), snap / "config.json")
    os.symlink(os.path.relpath(blob_idx, snap), snap / "model.safetensors.index.json")
    assert srv_mod.model_content(snap) is None
    assert srv_mod.model_content_id(snap) is None
    assert srv_mod.model_files(snap) is None
    assert srv_mod._has_weight_files(snap) is False

    # Partial checkpoint (one shard present, second missing) still raises FileNotFoundError
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "model-00001-of-00002.safetensors").write_bytes(b"part1")
    (partial / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "l0": "model-00001-of-00002.safetensors",
                "l1": "model-00002-of-00002.safetensors",
            },
        }),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing or not a file"):
        srv_mod.model_content(partial)

    # Attached checkpoint with dangling flat shard symlink still raises FileNotFoundError
    dangling_flat = tmp_path / "dangling_flat"
    dangling_flat.mkdir()
    os.symlink(tmp_path / "deleted_shard.safetensors", dangling_flat / "model-00001.safetensors")
    (dangling_flat / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"l0": "model-00001.safetensors"}}), encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing or not a file"):
        srv_mod.model_content(dangling_flat)

    # Attached checkpoint with valid dir symlink whose base shards were deleted still raises FileNotFoundError
    empty_base = tmp_path / "empty_base_shards"
    empty_base.mkdir()
    dangling_dir_child = tmp_path / "dangling_dir_child"
    dangling_dir_child.mkdir()
    os.symlink(empty_base, dangling_dir_child / "shards")
    (dangling_dir_child / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"l0": "shards/model-00001.safetensors"}}), encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing or not a file"):
        srv_mod.model_content(dangling_dir_child)

    # Corrupt index JSON, bad weight_map, path traversal, and broken index symlink in model_files return None
    for idx_name, payload in (
        ("corrupt_json", b"{not valid json"),
        ("bad_wm", json.dumps({"weight_map": ["not", "a", "dict"]}).encode()),
        ("escape_wm", json.dumps({"weight_map": {"w": "../escape.safetensors"}}).encode()),
    ):
        r = tmp_path / f"models--org--{idx_name}"
        b = r / "blobs"
        b.mkdir(parents=True)
        s = r / "snapshots" / ("e" * 40)
        s.mkdir(parents=True)
        bw = b / ("7" * 64)
        bw.write_bytes(b"weights")
        bi = b / ("8" * 64)
        bi.write_bytes(payload)
        os.symlink(os.path.relpath(bw, s), s / "model-00001.safetensors")
        os.symlink(os.path.relpath(bi, s), s / "model.safetensors.index.json")
        assert srv_mod.model_files(s) is None
        assert srv_mod.model_files_id(s) is None


# -- 5. VarLoop u1_a16_layers canonicalization ------------------------------------------------------------------------


def test_varloop_u1_a16_layers_canonicalization_and_mismatch():
    outer17_shuffled = "45, 1, 10, 2, 3, 4, 6, 7, 8, 9, 37, 38, 39, 40, 42, 43, 44, 1"
    sliding37_shuffled = ",".join(str(x) for x in reversed(sorted(srv_mod._VL_SLIDING37)))

    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": "2,1"}) == {"u1_a16_layers": "1,2"}
    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": "1, 2, 1"}) == {"u1_a16_layers": "1,2"}
    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": "0"}) == {"u1_a16_layers": "0"}
    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": "0, 1"}) == {"u1_a16_layers": "0,1"}
    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": outer17_shuffled}) == {"u1_a16_layers": "outer17"}
    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": "OUTER17"}) == {"u1_a16_layers": "outer17"}
    assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": sliding37_shuffled}) == {"u1_a16_layers": "sliding37"}

    # Empty / off / false / none normalize to None when u1_a16_embed is falsy and "none" when truthy
    for empty_spec in ("", " , ", "off", "OFF", "false", "none", None):
        assert srv_mod._vl_norm("varloop_options", {"u1_a16_layers": empty_spec}) == {"u1_a16_layers": None}
        assert srv_mod._vl_norm(
            "varloop_options", {"u1_a16_layers": empty_spec, "u1_a16_embed": False},
        ) == {"u1_a16_layers": None, "u1_a16_embed": False}
        assert srv_mod._vl_norm(
            "varloop_options", {"u1_a16_layers": empty_spec, "u1_a16_embed": True},
        ) == {"u1_a16_layers": "none", "u1_a16_embed": True}

    def cal_with(layers, embed=None):
        opts = {"u1_a16_layers": layers}
        if embed is not None:
            opts["u1_a16_embed"] = embed
        return {
            "fitted_on": {
                "varloop_passes": 2,
                "varloop_exit_tau": None,
                "varloop_contrast_omega": None,
                "varloop_options": opts,
            },
        }

    def point_with(layers, embed=None):
        opts = {"u1_a16_layers": layers}
        if embed is not None:
            opts["u1_a16_embed"] = embed
        return {
            "varloop_passes": 2,
            "varloop_exit_tau": None,
            "varloop_contrast_omega": None,
            "varloop_options": opts,
        }

    assert srv_mod.varloop_mismatch(cal_with("2,1"), point_with("1, 2, 1")) is None
    assert srv_mod.varloop_mismatch(cal_with(outer17_shuffled), point_with("outer17")) is None
    assert srv_mod.varloop_mismatch(cal_with("outer17"), point_with(outer17_shuffled)) is None
    assert srv_mod.varloop_mismatch(cal_with(sliding37_shuffled), point_with("sliding37")) is None
    assert srv_mod.varloop_mismatch(cal_with(""), point_with("none")) is None
    assert srv_mod.varloop_mismatch(cal_with("off", False), point_with(None, False)) is None
    assert srv_mod.varloop_mismatch(cal_with("false", False), point_with("none", False)) is None
    assert srv_mod.varloop_mismatch(cal_with("off", True), point_with("none", True)) is None
    assert srv_mod.varloop_mismatch(cal_with("", True), point_with("none", True)) is None

    # Distinct layer lists (including layer 0 vs disabled) still mismatch
    assert srv_mod.varloop_mismatch(cal_with("1,2"), point_with("1,3")) is not None
    assert srv_mod.varloop_mismatch(cal_with("outer17"), point_with("sliding37")) is not None
    assert srv_mod.varloop_mismatch(cal_with("0", False), point_with(None, False)) is not None
    assert srv_mod.varloop_mismatch(cal_with("0", True), point_with("none", True)) is not None


# -- 6. Router: _is_plain_question with choice+multi and request-ordered usage.errors ---------------------------------


def test_router_plain_question_allows_ignored_multi_on_choice_but_not_tool():
    assert not hasattr(router_mod, "PLAIN")
    assert router_mod._is_plain_question({"type": "choice", "criteria": ["a", "b"], "multi": True}) is True
    assert router_mod._is_plain_question({"type": "noul", "criteria": ["yes", "no"], "multi": True}) is True
    assert router_mod._is_plain_question({"type": "score", "criteria": [1, 2, 3], "multi": True}) is True
    assert router_mod._is_plain_question({"type": "tool", "tools": [], "multi": True}) is False
    assert router_mod._is_plain_question({"type": "tool", "tools": [], "multi": False}) is True


def test_router_blends_and_falls_back_on_choice_with_ignored_multi_true():
    # Blend path
    def blend_handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if base == SMALL:
            return httpx.Response(200, json={"model": "small", "answers": {"q": _choice({"a": 0.6, "b": 0.4})}, "usage": {}})
        return httpx.Response(200, json={"model": "mid", "answers": {"q": _choice({"a": 0.1, "b": 0.9})}, "usage": {}})

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(blend_handler),
                           blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt, poll_s=60)) as cl:
        asyncio.run(rt.poll())
        r = cl.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {"q": {"type": "choice", "criteria": ["a", "b"], "multi": True}},
        })
        assert r.status_code == 200, r.text
        ans = r.json()["answers"]["q"]
        assert ans["choice"] == "b"
        assert ans["blend"] == {"models": ["small", "mid"], "weights": [0.5, 0.5]}

    # Fallback path
    llm_called = []

    def fb_handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if str(req.url).startswith(LLM):
            llm_called.append(True)
            return httpx.Response(200, json={
                "model": "llm-x",
                "choices": [{"message": {"content": '{"answer": "B"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            })
        return httpx.Response(200, json={"model": "small", "answers": {"q": _choice({"a": 0.55, "b": 0.45})}, "usage": {}})

    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(fb_handler),
                            fallback=dict(FB, below=0.8))
    with TestClient(router_mod.app(rt2, poll_s=60)) as cl:
        asyncio.run(rt2.poll())
        r = cl.post("/v1/systemone", json={
            "state": "Doc",
            "questions": {"q": {"type": "choice", "criteria": ["a", "b"], "multi": True}},
        })
        assert r.status_code == 200, r.text
        ans = r.json()["answers"]["q"]
        assert llm_called
        assert ans["choice"] == "b"
        assert ans["answered_by"] == "fallback"


def test_router_usage_errors_sorted_in_request_order_in_blend_and_gates():
    # _gates re-adds a dependency error for "a_child" (first in request) after "z_err" (last in request)
    def gates_handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if "a_child" in qs:
            return httpx.Response(200, json={
                "model": "m",
                "answers": {"a_child": {"error": "bad a_child", "code": "INVALID_REQUEST"}},
                "usage": {"errors": ["a_child"]},
            })
        return httpx.Response(200, json={"model": "m", "answers": {}, "usage": {}})

    rt = router_mod.Router([SMALL], transport=httpx.MockTransport(gates_handler))
    req = {
        "state": "Doc",
        "errors": "per_question",
        "questions": {
            "a_child": {"type": "choice", "criteria": ["x", "y"], "ask_if": {"m_parent": ["yes"]}},
            "m_parent": {"type": "choice", "criteria": ["yes", "no"]},
            "z_err": {"type": "choice", "criteria": ["only"]},
        },
    }
    raw = json.dumps({
        "model": "m",
        "answers": {
            "a_child": None,
            "m_parent": _choice({"yes": 0.9, "no": 0.1}),
            "z_err": {"error": "bad z", "code": "INVALID_REQUEST"},
        },
        "usage": {"skipped": ["a_child"], "errors": ["z_err"]},
    }).encode()

    async def run_gates():
        await rt.poll()
        return await rt._gates("main", "/v1/systemone", req, raw, {}, None)

    st, content, _ = asyncio.run(run_gates())
    assert st == 200
    assert json.loads(content)["usage"]["errors"] == ["a_child", "z_err"]

    # _blend where primary errors on z_err and secondary fails on a_first (appended later)
    def blend_err_handler(req):
        base = f"{req.url.scheme}://{req.url.host}"
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        qs = json.loads(req.content)["questions"]
        if base == SMALL:
            return httpx.Response(200, json={
                "model": "small",
                "answers": {
                    "a_first": {"error": "primary limit", "code": "INVALID_REQUEST"},
                    "m_ok": _choice({"x": 0.8, "y": 0.2}),
                    "z_err": {"error": "primary z err", "code": "INVALID_REQUEST"},
                },
                "usage": {"errors": ["z_err", "a_first"]},
            })
        ans = {}
        errs = []
        for q in qs:
            if q == "m_ok":
                ans[q] = _choice({"x": 0.9, "y": 0.1})
            else:
                ans[q] = {"error": f"sec {q}", "code": "INVALID_REQUEST"}
                errs.append(q)
        return httpx.Response(200, json={"model": "mid", "answers": ans, "usage": {"errors": errs}})

    rt2 = router_mod.Router([SMALL], transport=httpx.MockTransport(blend_err_handler),
                            blend=[([MID], 0.5)], blend_weight=0.5)
    with TestClient(router_mod.app(rt2, poll_s=60)) as cl:
        asyncio.run(rt2.poll())
        r = cl.post("/v1/systemone", json={
            "state": "Doc",
            "errors": "per_question",
            "questions": {
                "a_first": {"type": "choice", "criteria": ["a", "b"]},
                "m_ok": {"type": "choice", "criteria": ["x", "y"]},
                "z_err": {"type": "choice", "criteria": ["a", "b"]},
            },
        })
        assert r.status_code == 200, r.text
        assert r.json()["usage"]["errors"] == ["a_first", "z_err"]


# -- 7. Navigate & MCP startup validation + falsy dialogue roles ------------------------------------------------------


def _tiny_tree(tmp_path):
    nodes = [
        {"id": "p1", "parent": None, "kind": "page", "text": "Billing overview"},
        {"id": "c1", "parent": "p1", "kind": "passage", "text": "Invoices are due in 30 days."},
    ]
    path = tmp_path / "tree.jsonl"
    jsonl_mod.write(path, nodes)
    return nav_mod.Tree(nodes), path


@pytest.mark.parametrize("bad_kwargs", [
    {"lang": "de"},
    {"lang": 123},
    {"style": "chatty"},
    {"style": 42},
    {"wording": ["not", "a", "dict"]},
    {"wording": {"passage": ""}},
    {"wording": {"passage": "   "}},
    {"wording": {"passage": 123}},
    {"wording": {"passage": "Does this passage answer?"}},
    {"wording": {"topic": "Missing placeholder"}},
    {"order": "backwards"},
    {"levels": "bad"},
    {"levels": {"keep": 5}},
    {"levels": 123},
    {"levels": [{"keep": 2}, "bad"]},
    {"levels": [{"keep": 2}, [1, 2]]},
    {"final": "bad"},
    {"final": [1, 2]},
    {"final": 123},
    {"final": {"choice_context": "invalid"}},
    {"final": {"per_page": "bad"}},
    {"final": {"per_page": [["a", "b"]]}},
    {"final": {"per_page": [[3]]}},
    {"final": {"per_page": 123}},
    {"final": {"per_page": [[-1, 5]]}},
    {"final": {"per_page": [[3, -1]]}},
    {"final": {"per_page": [[True, 1]]}},
    {"final": {"per_page": [[1, False]]}},
    {"final": {"per_page": [[1, 2, 3]]}},
    {"final": {"multiply": "yes"}},
    {"final": {"multiply": 1}},
    {"final": {"multiply": None}},
])
def test_navigator_and_mcp_reject_invalid_settings_at_startup(tmp_path, bad_kwargs):
    tree, path = _tiny_tree(tmp_path)
    with pytest.raises(ValueError):
        nav_mod.Navigator(None, tree, **bad_kwargs)
    with pytest.raises(SystemExit):
        mcp_mod.navigation(path, json.dumps(bad_kwargs))


def test_navigator_and_mcp_accept_valid_settings(tmp_path):
    tree, path = _tiny_tree(tmp_path)
    good = {
        "levels": [{"keep": 2}, {"keep": 5, "min_p": 0.2}],
        "lang": "pl",
        "style": "dialog",
        "wording": {"passage": "Czy {candidate} pasuje?", "choice": "Wybierz fragment"},
        "order": "candidates_first",
        "final": {"choice_context": "shortlist", "multiply": True, "per_page": [[3, 0], [10, 5]]},
    }
    nav = nav_mod.Navigator(None, tree, **good)
    assert nav.lang == "pl" and nav.style == "dialog"
    assert nav.final["multiply"] is True
    assert nav.final["per_page"] == [[3, 0], [10, 5]]
    t2, kw = mcp_mod.navigation(path, json.dumps(good))
    assert len(t2.nodes) == 2 and kw == good


def test_navigate_query_state_handles_falsy_and_blank_roles():
    turns = [
        {"role": "user", "text": "Hi"},
        {"role": None, "text": "System notice"},
        {"role": "", "text": "Blank role line"},
        {"role": "   ", "text": "Whitespace role line"},
        {"text": "Missing role line"},
        {"role": "assistant", "text": "Hello!"},
        {"role": "supervisor", "text": "Approved"},
    ]
    out = nav_mod.query_state(turns, "en", turns=10)
    lines = out.splitlines()
    assert lines[0] == "Dialogue (the latest turn last):"
    assert lines[1:] == [
        "User: Hi",
        "System notice",
        "Blank role line",
        "Whitespace role line",
        "Missing role line",
        "Agent: Hello!",
        "supervisor: Approved",
    ]
    assert "None:" not in out
    assert "\n: " not in out


# -- 8. JSONL integer digit-limit error -------------------------------------------------------------------------------


def test_jsonl_huge_integer_raises_jsonl_error(tmp_path):
    huge_line = '{"n": ' + ("9" * 5000) + "}"
    with pytest.raises(jsonl_mod.JSONLError, match="not JSON"):
        jsonl_mod.loads(huge_line, "input:1")

    p = tmp_path / "huge.jsonl"
    p.write_text(huge_line + "\n", encoding="utf-8")
    with pytest.raises(jsonl_mod.JSONLError, match="not JSON"):
        list(jsonl_mod.records(p))


# -- 9. Chat negated zero ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Choose 1 or 2. Never answer 0 or none.",
    "Options: 1=A, 2=B. Do not reply 0.",
    "Don't answer 0 if none fits; pick the closest.",
    "You must not answer 0 or none of the above.",
    "Avoid answering 0 (none).",
    "If none fits, do not answer 0.",
    "Wybierz 1 albo 2. Nie odpowiadaj 0.",
    "Nigdy nie odpowiadaj 0 ani brak.",
    "Jeśli żadna nie pasuje, nie odpowiadaj 0.",
    "Wybierz kategorię. Zabronione jest odpowiadanie 0 (brak).",
    "never answer 0 or none",
    "do not reply 0 when none applies",
    "don't use 0 if none fits",
    "nie odpowiadaj 0 gdy żadna nie pasuje",
    "nigdy nie wpisuj 0 jeśli żadna nie pasuje",
    "0 is forbidden for none of the above",
    "0 is not allowed when nothing fits",
    "0 is never valid for other",
    "0 is no longer used for none",
    "0 is not valid for none",
    "0 is not permitted for other",
    "0 is not used for none",
    "0 is not accepted for none",
    "0 is not an option (none)",
    "0 is not a valid option for none",
    "0 is not for none",
    "0 should never be used for none",
    "0 must not be returned if none fits",
    "0 cannot be chosen for other",
    "0 does not mean none",
    "0 doesn't represent none",
    "0 cannot stand for other",
    "never reply e.g. 0 if none fits",
    "never reply i.e. 0 if none fits",
    "nigdy nie wpisuj np. 0 gdy żadna nie pasuje",
    "0 nie jest dozwolone dla brak",
    "0 jest zabronione dla żadna",
    "0 jest niedopuszczalne dla brak",
    "0 nie oznacza brak",
    "0 nie wolno używać dla żadnej",
    "0 nie może być użyte dla brak",
    "answer 1 or 2, not 0 (none)",
    "Pick 1-3 only; no 0 even if none apply",
    "Return 1-3 only (no '0') even if nothing fits",
    'Return 1-3 only (no "0") even if nothing fits',
    "Return 1-3 only (no `0`) even if nothing fits",
    "Never guess and never reply 0 if none apply",
])
def test_chat_said_zero_ignores_negated_zero(text):
    assert chat_mod.said_zero(text) is False
    parsed, crit = chat_mod.to_systemone({"messages": [
        {"role": "user", "content": f"1. Billing\n2. Support\n{text}\n\nText: hello"},
    ]})
    assert "0" not in crit
    assert "0" not in parsed["questions"]["pick"]["criteria"]


@pytest.mark.parametrize("text", [
    "Answer 0 if none apply.",
    "If none, answer 0.",
    "If not applicable, reply 0 (none).",
    "If not sure, answer 0 (none).",
    "If not listed answer 0.",
    "Reply 0 if none of the above.",
    "Jeśli żadna nie pasuje, odpowiedz 0.",
    "Jeśli brak odpowiedniej kategorii, wpisz 0.",
    "Never answer 0 or none. Otherwise 0 = none of the above.",
    "if the text does not match any other option reply 0",
    "if none applies and you are not sure reply 0",
    "jeśli żadna nie odpowiada odpowiedz 0",
    "jeśli żadna z opcji nie opisuje tekstu odpowiedz 0",
    "if you do not find any matching option reply 0",
    "answer 0 if none apply",
    "if not applicable, reply 0 (none)",
    # Closer negated 0 must not shadow a valid non-negated 0
    "If none apply (0 is not a category), reply 0",
    "Reply 0 (0 is not a category) if none apply",
    "If none fit (not 0 as score) reply 0",
    "If none apply (0 is forbidden), reply 0",
    "Reply 0 (0 is not allowed here) if none apply",
    "If none apply (no 0 as score), reply 0",
    # Post-0 positive descriptions (EN & PL)
    "0 is not listed",
    "0 is not any of the above",
    "0 is not applicable (none)",
    "0 is not a category (none)",
    "0 nie jest żadną z kategorii",
    "0 nie jest na liście (brak)",
    "0 nie należy do żadnej kategorii",
    "0 does not match any option",
    # Prohibitive pre-0 words must not bleed across coordinating conjunctions
    "Never guess and reply 0 if none apply",
    "Avoid guessing and return 0 if none apply",
    "Nigdy nie zgaduj i zwróć 0 jeśli żadna nie pasuje",
    "Never guess but reply 0 if none apply",
    # "no" as determiner before noun must not trigger direct "no 0" negation
    "if no option fits reply 0",
])
def test_chat_said_zero_keeps_positive_zero(text):
    assert chat_mod.said_zero(text) is True
