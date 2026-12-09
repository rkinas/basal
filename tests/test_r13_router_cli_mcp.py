"""Regression tests for router optional question fields and spawn host handling, basal-run /dev/stdin & /dev/fd
handling, basal-fold-temperature external calibration naming, MCP decide_many & URL redaction, and navigate pin
deduplication."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from basal import fold as fold_mod
from basal import mcp_server
from basal import rank as rank_mod
from basal import router as router_mod
from basal import run as run_mod
from basal.navigate import Navigator, Tree
from tests.test_fold import CAL, save as save_fold_model
from tests.test_router import MID, SMALL, _choice, level_transport
from tests.test_run_batch import SIMPLE, answer as run_answer, read as read_jsonl, write as write_jsonl

try:
    from test_engine import tiny as tiny_llama
except ImportError:
    from tests.test_engine import tiny as tiny_llama


# -- 1. Router: falsy/null optional question fields -------------------------------------------------------------------

def test_plain_question_accepts_unset_optional_fields_and_rejects_active_or_invalid_ones():
    base = {"type": "choice", "instructions": "Pick one", "criteria": ["a", "b"]}
    ans = _choice({"a": 0.6, "b": 0.4})

    for extra in (
        {"coverage": None},
        {"max_error": None},
        {"evidence": False},
        {"evidence": None},
        {"multi": False},
        {"multi": None},
        {"multi": True},
        {"multi": 1},
        {"coverage": None, "max_error": None, "evidence": False, "multi": False},
    ):
        q = {**base, **extra}
        assert router_mod._is_plain_question(q) is True, extra
        assert router_mod.blendable(q, ans) is True, extra
        assert router_mod._blendable_question(q) is True, extra
        assert router_mod.fallback_options(q, ans) == [("a", "a"), ("b", "b")], extra

    for extra in (
        {"coverage": 0.9},
        {"coverage": 0},
        {"coverage": False},
        {"max_error": 0.05},
        {"max_error": 0},
        {"max_error": False},
        {"evidence": True},
        {"evidence": "yes"},
    ):
        q = {**base, **extra}
        assert router_mod._is_plain_question(q) is False, extra
        assert router_mod.blendable(q, ans) is False, extra
        assert router_mod._blendable_question(q) is False, extra
        assert router_mod.fallback_options(q, ans) is None, extra

    # multi applies only to tool questions (matching basal-serve)
    tool_q = {"type": "tool", "tools": [{"name": "a"}, {"name": "b"}]}
    assert router_mod._is_plain_question({**tool_q, "multi": False}) is True
    assert router_mod._is_plain_question({**tool_q, "multi": None}) is True
    assert router_mod._is_plain_question({**tool_q, "multi": True}) is False
    assert router_mod._is_plain_question({**tool_q, "multi": 1}) is False

    # decision_rule: null and type: null are rejected by basal-serve (422), so they stay non-blendable
    assert router_mod._blendable_question({**base, "decision_rule": None}) is False
    assert router_mod._blendable_question({**base, "type": None}) is False
    assert router_mod.fallback_options({**base, "type": None}, ans) is None

    # ask_if: null / depends_on: null are treated as unset by gated()
    assert router_mod.gated({"questions": {"q": {**base, "ask_if": None, "depends_on": None}}}) is False
    assert router_mod.gated({"questions": {"q": {**base, "ask_if": {"other": ["a"]}}}}) is True


def test_router_blend_failover_and_fallback_work_with_null_and_false_optional_fields():
    q_unset = {
        "type": "choice",
        "instructions": "Pick one",
        "criteria": ["a", "b"],
        "coverage": None,
        "max_error": None,
        "evidence": False,
        "multi": False,
    }
    conf = {
        SMALL: {"c": _choice({"a": 0.6, "b": 0.4})},
        MID: {"c": _choice({"a": 0.2, "b": 0.8})},
    }

    # (a) --blend averages probabilities when optional fields are null/false
    rt_blend = router_mod.Router(
        [SMALL],
        transport=level_transport(conf, {}),
        blend=[([MID], 3.0)],
        blend_weight=1.0,
    )
    with TestClient(router_mod.app(rt_blend, poll_s=0.05)) as client:
        asyncio.run(rt_blend.poll())
        r = client.post("/v1/systemone", json={"state": "Doc", "questions": {"c": q_unset}})
    assert r.status_code == 200, r.text
    body = r.json()["answers"]["c"]
    assert body["choice"] == "b" and body["calibrated"] is False
    assert body["probabilities"]["b"] == pytest.approx(0.7)
    assert body["blend"]["weights"] == [1.0, 3.0]

    # (b) --blend-weights 0 1 fails over on primary 503 when optional fields are null/false,
    #     but preserves 503 when a limit field is non-None (e.g. max_error: 0)
    rt_failover = router_mod.Router(
        [SMALL],
        transport=level_transport(conf, {}, post={SMALL: 503}),
        blend=[([MID], 1.0)],
        blend_weight=0.0,
    )
    with TestClient(router_mod.app(rt_failover, poll_s=0.05)) as client:
        asyncio.run(rt_failover.poll())
        ok = client.post("/v1/systemone", json={"state": "Doc", "questions": {"c": q_unset}})
        bad = client.post("/v1/systemone", json={"state": "Doc", "questions": {"c": {**q_unset, "max_error": 0}}})
    assert ok.status_code == 200 and ok.json()["answers"]["c"]["choice"] == "b"
    assert bad.status_code == 503

    # (c) --fallback routes low-confidence choice questions when optional fields are null/false
    fb_seen = []

    def handler(req):
        if str(req.url).startswith("http://fb.local/"):
            fb_seen.append(json.loads(req.content))
            return httpx.Response(200, json={
                "model": "fb-llm",
                "choices": [{"message": {"content": '{"answer": "B"}'}, "logprobs": None}],
            })
        return level_transport(conf, {}).handle_request(req)

    rt_fb = router_mod.Router(
        [SMALL],
        transport=httpx.MockTransport(handler),
        fallback={"url": "http://fb.local/v1", "model": "fb-llm", "below": 0.9},
    )
    with TestClient(router_mod.app(rt_fb, poll_s=0.05)) as client:
        asyncio.run(rt_fb.poll())
        r = client.post("/v1/systemone", json={"state": "Doc", "questions": {"c": q_unset}})
    assert r.status_code == 200 and len(fb_seen) == 1
    ans = r.json()["answers"]["c"]
    assert ans["answered_by"] == "fallback" and ans["choice"] == "b"


# -- 2. basal-run: /dev/stdin and /dev/fd/N backed by a regular file --------------------------------------------------

@pytest.mark.skipif(not Path("/dev/fd").exists(), reason="requires /dev/fd")
def test_fingerprint_returns_none_without_draining_dev_fd_or_proc_paths(tmp_path):
    q = tmp_path / "q.jsonl"
    write_jsonl(q, [dict(SIMPLE, id=i) for i in range(3)])
    assert run_mod.fingerprint("/dev/stdin") is None
    assert run_mod.fingerprint("/proc/self/fd/0") is None
    with open(q, "rb") as f:
        fd_path = f"/dev/fd/{f.fileno()}"
        assert run_mod.fingerprint(fd_path) is None
        # The underlying open file description must still be at offset 0 (not drained)
        assert os.lseek(f.fileno(), 0, os.SEEK_CUR) == 0
        assert len(f.read().splitlines()) == 3


@pytest.mark.skipif(not Path("/dev/fd").exists(), reason="requires /dev/fd")
def test_fingerprint_returns_none_for_symlinks_to_dev_fd_stdin_or_proc(tmp_path, monkeypatch):
    q = tmp_path / "q.jsonl"
    write_jsonl(q, [dict(SIMPLE, id=i) for i in range(3)])
    regular_fp = run_mod.fingerprint(q)
    assert regular_fp is not None

    # Control: symlink to a regular file still fingerprints normally
    reg_link = tmp_path / "reg_link.jsonl"
    reg_link.symlink_to(q)
    assert run_mod._is_special_device_path(reg_link) is False
    assert run_mod.fingerprint(reg_link) == regular_fp

    # Direct symlink, chained relative symlink, and directory symlink into /dev/fd/N
    stdin_link = tmp_path / "stdin_link"
    stdin_link.symlink_to("/dev/stdin")
    assert run_mod._is_special_device_path(stdin_link) is True
    assert run_mod.fingerprint(stdin_link) is None

    dev_dir_link = tmp_path / "dev_dir"
    dev_dir_link.symlink_to("/dev")

    with open(q, "rb") as f:
        fd_path = f"/dev/fd/{f.fileno()}"
        fd_link1 = tmp_path / "fd_link1"
        fd_link1.symlink_to(fd_path)
        fd_link2 = tmp_path / "fd_link2"
        fd_link2.symlink_to("fd_link1")
        for p in (fd_link1, fd_link2, dev_dir_link / "fd" / str(f.fileno())):
            assert run_mod._is_special_device_path(p) is True, p
            assert run_mod.fingerprint(p) is None, p
            assert os.lseek(f.fileno(), 0, os.SEEK_CUR) == 0

    # Linux-style chain where realpath(/tmp/link) resolves through /dev/stdin -> /proc/self/fd/0 -> regular file:
    # walking symlink hops still detects /dev/ or /proc/ before opening the file.
    linux_link = tmp_path / "linux_stdin_link"
    real_q = str(q.resolve())
    hop_map = {
        os.path.abspath(str(linux_link)): "hop_rel",
        os.path.abspath(str(tmp_path / "hop_rel")): "/dev/stdin",
        "/dev/stdin": "/proc/self/fd/0",
        "/proc/self/fd/0": real_q,
    }
    orig_islink = os.path.islink
    orig_readlink = os.readlink
    orig_realpath = os.path.realpath

    def fake_realpath(p):
        if os.path.abspath(str(p)) in hop_map:
            return real_q
        return orig_realpath(p)

    def fake_islink(p):
        if os.path.abspath(str(p)) in hop_map:
            return True
        return orig_islink(p)

    def fake_readlink(p):
        ap = os.path.abspath(str(p))
        if ap in hop_map:
            return hop_map[ap]
        return orig_readlink(p)

    monkeypatch.setattr(run_mod.os.path, "realpath", fake_realpath)
    monkeypatch.setattr(run_mod.os.path, "islink", fake_islink)
    monkeypatch.setattr(run_mod.os, "readlink", fake_readlink)
    assert run_mod._is_special_device_path(linux_link) is True
    assert run_mod.fingerprint(linux_link) is None

    # Symlink loop terminates cleanly without hanging
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    assert run_mod._is_special_device_path(loop_a) is False


@pytest.mark.skipif(not Path("/dev/fd").exists(), reason="requires /dev/fd")
def test_basal_run_dev_fd_fresh_processes_all_lines_and_resume_preserves_part(tmp_path):
    q = tmp_path / "q.jsonl"
    items = [dict(SIMPLE, id=i) for i in range(3)]
    write_jsonl(q, items)

    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "m"}]})
        return httpx.Response(200, json=run_answer(json.loads(req.content)))

    # Fresh run via /dev/fd/N backed by a regular file processes every line
    out_fresh = tmp_path / "fresh.jsonl"
    with open(q, "rb") as f:
        a = argparse.Namespace(
            input=f"/dev/fd/{f.fileno()}",
            output=str(out_fresh),
            url="http://basal/v1/systemone",
            concurrency=2,
            early_exit=None,
            preset=None,
            lang=None,
        )
        asyncio.run(run_mod.run(a, transport=httpx.MockTransport(handler)))
    assert [r["id"] for r in read_jsonl(out_fresh)] == [0, 1, 2]

    # Resume with /dev/fd/N when .part and .part.json exist: cleanly refuses without truncating .part or draining fd
    out_resume = tmp_path / "res.jsonl"
    part = Path(str(out_resume) + ".part")
    record = Path(str(part) + ".json")
    saved_part = json.dumps({"id": 0, "answers": {"q": {}}, "latency_ms": 1.0}) + "\n"
    part.write_text(saved_part, encoding="utf-8")
    record.write_text(json.dumps({
        "basal_run": 1,
        "input": run_mod.fingerprint(q),
        "options": {"preset": None, "lang": None, "early_exit": None},
        "models": {"models": [{"name": "m"}]},
    }), encoding="utf-8")
    with open(q, "rb") as f:
        a_res = argparse.Namespace(
            input=f"/dev/fd/{f.fileno()}",
            output=str(out_resume),
            url="http://basal/v1/systemone",
            concurrency=2,
            early_exit=None,
            preset=None,
            lang=None,
        )
        with pytest.raises(SystemExit, match="not a file"):
            asyncio.run(run_mod.run(a_res, transport=httpx.MockTransport(handler)))
        assert os.lseek(f.fileno(), 0, os.SEEK_CUR) == 0
    assert part.read_text(encoding="utf-8") == saved_part


@pytest.mark.skipif(not Path("/dev/stdin").exists(), reason="requires /dev/stdin")
def test_basal_run_dev_stdin_backed_by_file_in_subprocess(tmp_path):
    q = tmp_path / "q.jsonl"
    write_jsonl(q, [dict(SIMPLE, id=i) for i in range(3)])
    out_fresh = tmp_path / "fresh.jsonl"
    out_resume = tmp_path / "resume.jsonl"
    part = Path(str(out_resume) + ".part")
    record = Path(str(part) + ".json")
    saved_part = json.dumps({"id": 0, "answers": {"q": {}}, "latency_ms": 1.0}) + "\n"
    part.write_text(saved_part, encoding="utf-8")
    record.write_text(json.dumps({
        "basal_run": 1,
        "input": run_mod.fingerprint(q),
        "options": {"preset": None, "lang": None, "early_exit": None},
        "models": {"models": [{"name": "m"}]},
    }), encoding="utf-8")

    driver = "\n".join([
        "import argparse, asyncio, json, sys, httpx",
        "from basal import run as run_mod",
        "def h(req):",
        "    if req.method == 'GET':",
        "        return httpx.Response(200, json={'models': [{'name': 'm'}]})",
        "    return httpx.Response(200, json={'model': 'm', 'usage': {'latency_ms': 1.0},",
        "        'answers': {'q': {'type': 'choice', 'confidence': 0.9, 'probabilities': {'0': 0.9, '1': 0.1}}}})",
        "a = argparse.Namespace(input='/dev/stdin', output=sys.argv[1], url='http://basal/v1/systemone',",
        "    concurrency=2, early_exit=None, preset=None, lang=None)",
        "asyncio.run(run_mod.run(a, transport=httpx.MockTransport(h)))",
    ])
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root)}

    # Fresh run with redirected file on /dev/stdin processes all 3 lines
    with open(q, "rb") as stdin_f:
        proc = subprocess.run([sys.executable, "-c", driver, str(out_fresh)],
                              stdin=stdin_f, capture_output=True, text=True, env=env, cwd=root)
    assert proc.returncode == 0, proc.stderr
    assert [r["id"] for r in read_jsonl(out_fresh)] == [0, 1, 2]

    # Resume run with redirected file on /dev/stdin refuses without modifying .part
    with open(q, "rb") as stdin_f:
        proc_res = subprocess.run([sys.executable, "-c", driver, str(out_resume)],
                                  stdin=stdin_f, capture_output=True, text=True, env=env, cwd=root)
    assert proc_res.returncode != 0 and "not a file" in proc_res.stderr
    assert part.read_text(encoding="utf-8") == saved_part


# -- 3. basal-fold-temperature: external non-CALIBRATION*.json naming -------------------------------------------------

def test_fold_external_non_calibration_filename_preserves_model_digests(tmp_path, capsys):
    from basal.server import (
        calibration_file,
        calibration_mismatch,
        foreign_calibration,
        model_content_id,
        model_weights_id,
    )

    src = tmp_path / "src"
    save_fold_model(tiny_llama(), src)
    src_content, src_weights = model_content_id(src), model_weights_id(src)
    bound_shipped = dict(
        CAL,
        fitted_on=dict(CAL["fitted_on"], model_content=src_content, model_weights=src_weights),
    )
    (src / "CALIBRATION.json").write_text(json.dumps(bound_shipped), encoding="utf-8")

    ext_cal = dict(
        CAL,
        temperature_per_prim={"choice": 2.4, "noul": 1.2},
        temperature_per_bucket={},
        thresholds={"choice": 0.85},
        fitted_on=dict(CAL["fitted_on"], model_content=src_content, model_weights=src_weights),
    )

    # (a) External domain.json -> written as CALIBRATION.folded.domain.json, excluded from model_content/model_weights
    fits = tmp_path / "fits"
    fits.mkdir()
    domain = fits / "domain.json"
    domain.write_text(json.dumps(ext_cal), encoding="utf-8")
    out1 = tmp_path / "folded_domain"
    fold_mod.main(["--model", str(src), "--out", str(out1), "--calibration", str(domain)])
    stdout1 = capsys.readouterr().out

    dest1 = out1 / "CALIBRATION.folded.domain.json"
    assert dest1.is_file() and not (out1 / "domain.json").exists() and not (out1 / "CALIBRATION.domain.json").exists()
    assert str(dest1) in stdout1
    out1_content, out1_weights = model_content_id(out1), model_weights_id(out1)
    folded_shipped = json.loads((out1 / "CALIBRATION.json").read_text(encoding="utf-8"))
    folded_domain = json.loads(dest1.read_text(encoding="utf-8"))
    for data in (folded_shipped, folded_domain):
        assert data["fitted_on"]["model_content"] == out1_content
        assert data["fitted_on"]["model_weights"] == out1_weights
    assert foreign_calibration(folded_shipped, str(out1), out1) is None
    assert calibration_mismatch(folded_domain, str(out1), out1) is None
    assert folded_domain["thresholds"] == {"choice": 0.85} and folded_domain["temperature_folded"] == 2.4

    # (b) Lowercase calibration.json -> written as CALIBRATION.folded.calibration.json (no clash, no digest poisoning)
    lower = fits / "calibration.json"
    lower.write_text(json.dumps(ext_cal), encoding="utf-8")
    out2 = tmp_path / "folded_lower"
    fold_mod.main(["--model", str(src), "--out", str(out2), "--calibration", str(lower)])
    stdout2 = capsys.readouterr().out

    dest2 = out2 / "CALIBRATION.folded.calibration.json"
    assert dest2.is_file() and not (out2 / "CALIBRATION.calibration.json").exists()
    assert str(dest2) in stdout2
    folded_lower = json.loads(dest2.read_text(encoding="utf-8"))
    folded_shipped2 = json.loads((out2 / "CALIBRATION.json").read_text(encoding="utf-8"))
    assert calibration_mismatch(folded_lower, str(out2), out2) is None
    assert foreign_calibration(folded_shipped2, str(out2), out2) is None

    # (c) Reserved basal-serve auto-discovery stems (gguf, fp8, header, o1) NEVER write CALIBRATION.<stem>.json
    for stem, auto_kwargs in (
        ("gguf", {"kind": "gguf"}),
        ("fp8", {"kind": "eager", "quant": "fp8"}),
        ("header", {"kind": "eager", "layout": "header"}),
        ("o1", {"kind": "eager"}),
    ):
        ext_f = fits / f"{stem}.json"
        ext_f.write_text(json.dumps(ext_cal), encoding="utf-8")
        out_s = tmp_path / f"folded_{stem}"
        fold_mod.main(["--model", str(src), "--out", str(out_s), "--calibration", str(ext_f)])
        stdout_s = capsys.readouterr().out
        dest_s = out_s / f"CALIBRATION.folded.{stem}.json"
        assert dest_s.is_file() and not (out_s / f"CALIBRATION.{stem}.json").exists()
        assert str(dest_s) in stdout_s
        assert calibration_file(out_s, **auto_kwargs) == out_s / "CALIBRATION.json"
        assert calibration_mismatch(json.loads(dest_s.read_text(encoding="utf-8")), str(out_s), out_s) is None

    # (d) Collision with existing CALIBRATION.folded.<stem>.json disambiguates to .2.json, .3.json; empty stem uses
    #     CALIBRATION.folded.json
    (src / "CALIBRATION.header.json").write_text(json.dumps(bound_shipped), encoding="utf-8")
    (src / "CALIBRATION.folded.header.json").write_text(json.dumps(bound_shipped), encoding="utf-8")
    header = fits / "header.json"
    out4 = tmp_path / "folded_header2"
    fold_mod.main(["--model", str(src), "--out", str(out4), "--calibration", str(header)])
    dest4 = out4 / "CALIBRATION.folded.header.2.json"
    assert dest4.is_file() and (out4 / "CALIBRATION.header.json").is_file()
    assert calibration_mismatch(json.loads(dest4.read_text(encoding="utf-8")), str(out4), out4) is None
    assert foreign_calibration(json.loads((out4 / "CALIBRATION.header.json").read_text(encoding="utf-8")),
                               str(out4), out4) is None

    (src / "CALIBRATION.folded.header.2.json").write_text(json.dumps(bound_shipped), encoding="utf-8")
    out5 = tmp_path / "folded_header3"
    fold_mod.main(["--model", str(src), "--out", str(out5), "--calibration", str(header)])
    assert (out5 / "CALIBRATION.folded.header.3.json").is_file()

    empty_stem = fits / "..json"
    empty_stem.write_text(json.dumps(ext_cal), encoding="utf-8")
    out6 = tmp_path / "folded_empty_stem"
    fold_mod.main(["--model", str(src), "--out", str(out6), "--calibration", str(empty_stem)])
    assert (out6 / "CALIBRATION.folded.json").is_file()


# -- 4. MCP: decide_many removes facts AND remote() redacts URLs in errors --------------------------------------------

def test_mcp_decide_many_has_no_facts_and_remote_redacts_url_secrets():
    pytest.importorskip("mcp")
    from mcp.client.client import Client

    bodies = []

    async def fake_decide(body):
        bodies.append(body)
        return {"model": "m", "answers": {"q": {"type": "noul", "noul": 0.7}}, "usage": {"latency_ms": 1.0}}

    async def check_mcp():
        async with Client(mcp_server.build(fake_decide, "m")) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert "facts" not in tools["decide_many"].input_schema["properties"]
            ok = await c.call_tool("decide_many", {
                "state": "Invoice 100",
                "questions": {"q": {"type": "noul", "instructions": "Valid?"}},
            })
            bad = await c.call_tool("decide_many", {
                "state": "Invoice 100",
                "questions": {"q": {"type": "noul", "instructions": "Valid?"}},
                "facts": "auto",
            })
            return ok, bad

    ok, extra = asyncio.run(check_mcp())
    expected = {"state": "Invoice 100", "questions": {"q": {"type": "noul", "instructions": "Valid?"}}}
    assert not ok.is_error and bodies[0] == expected
    # Even if an old client passes "facts", MCP never exposes or forwards it
    assert all("facts" not in b for b in bodies)
    assert extra.is_error or bodies[-1] == expected

    secret_url = "https://alice:topsecret@basal.example:8443/prefix?api_key=tok123"

    def raise_timeout(request):
        raise httpx.ReadTimeout("", request=request)

    def raise_connect(request):
        raise httpx.ConnectError(f"failed dialing {request.url}", request=request)

    for handler, exc_name in ((raise_timeout, "ReadTimeout"), (raise_connect, "ConnectError")):
        decide = mcp_server.remote(secret_url, timeout=0.5, transport=httpx.MockTransport(handler))
        with pytest.raises(ValueError) as ei:
            asyncio.run(decide({"state": "s", "questions": {}}))
        msg = str(ei.value)
        assert "https://basal.example:8443/prefix" in msg and exc_name in msg
        for secret in ("alice", "topsecret", "tok123", "api_key"):
            assert secret not in msg, msg


# -- 5. basal-navigate: duplicate pin node IDs are deduplicated -------------------------------------------------------

def test_navigate_deduplicates_pinned_inner_and_leaf_nodes():
    nodes = [
        {"id": "t1", "parent": None, "kind": "topic", "text": "Taxes: paying and filing"},
        {"id": "t2", "parent": None, "kind": "topic", "text": "Travel: passport and visas"},
        {"id": "p1", "parent": "t1", "kind": "page", "title": "Pay tax", "text": "Pay tax online"},
        {"id": "p1#1", "parent": "p1", "kind": "passage", "text": "Pay your tax online with a card."},
        {"id": "p1#2", "parent": "p1", "kind": "passage", "text": "Deadlines are in January."},
        {"id": "p2", "parent": "t2", "kind": "page", "title": "Passport", "text": "Renew a passport"},
        {"id": "p2#1", "parent": "p2", "kind": "passage", "text": "Renew your passport at the office."},
        {"id": "p3", "parent": "t1", "kind": "page", "title": "Audit", "text": "Tax audit rules"},
        {"id": "p3#1", "parent": "p3", "kind": "passage", "text": "Keep receipts for five years."},
    ]

    class StrictRankClient:
        """Runs basal.rank.parse on every rank request (rejecting duplicate keys with RequestError) and scores text."""
        def __init__(self):
            self.bodies = []

        def request(self, body):
            self.bodies.append(body)
            answers = {}
            for name, q in body["questions"].items():
                spec = rank_mod.parse(name, q, 255, body.get("lang", "en"))
                scored = []
                for key, text, _ in spec["cands"]:
                    s = 0.9 if "passport" in text.lower() else 0.1
                    scored.append({"key": key, "score": s})
                scored.sort(key=lambda x: -x["score"])
                answers[name] = {"type": "rank", "ranking": scored, "top": scored[0]["key"],
                                 "candidates": len(scored), "requests": 1}
            return {"answers": answers, "usage": {"requests": 1}}

    # Prune aggressively (keep=1) so pinned nodes from the pruned topic are injected via `pruned`
    c = StrictRankClient()
    nav = Navigator(c, Tree(nodes), levels=[{"keep": 1}], final={"top": 2})
    res = nav.search("How do I renew my passport?", k=10, pin=["p1", "p1", "p3#1", "p3#1"])
    assert res["passages"]
    page_reqs = [b["questions"]["page"] for b in c.bodies if "page" in b["questions"]]
    assert page_reqs and [cand["key"] for cand in page_reqs[0]["candidates"]].count("p1") == 1
    passage_reqs = [b["questions"]["passage"] for b in c.bodies if "passage" in b["questions"]]
    assert passage_reqs and [cand["key"] for cand in passage_reqs[0]["candidates"]].count("p3#1") == 1
    for body in c.bodies:
        for q in body["questions"].values():
            keys = [cand["key"] for cand in q["candidates"]]
            assert len(keys) == len(set(keys)), f"duplicate candidate keys sent to server: {keys}"
    passage_ids = [h["id"] for h in res["passages"]]
    assert len(passage_ids) == len(set(passage_ids))
    assert {"p1#1", "p1#2", "p3#1"} <= set(passage_ids)


# -- 6. basal-router: spawn() respects user-supplied --host -----------------------------------------------------------

@pytest.mark.parametrize("serve_args, expected_host, injects_default_host", [
    (["--model", "m"], "127.0.0.1", True),
    (["--model", "m", "--http-parallel", "2"], "127.0.0.1", True),
    (["--model", "m", "--host", "127.0.0.2"], "127.0.0.2", False),
    (["--host=10.0.0.5", "--model", "m"], "10.0.0.5", False),
    (["--model", "m", "--ho", "127.0.0.2"], "127.0.0.2", False),
    (["--ho=10.0.0.5", "--model", "m"], "10.0.0.5", False),
    (["--model", "m", "--hos", "127.0.0.3"], "127.0.0.3", False),
    (["--hos=10.0.0.6", "--model", "m"], "10.0.0.6", False),
    (["--model", "m", "--host", "0.0.0.0"], "127.0.0.1", False),
    (["--host=0.0.0.0", "--model", "m"], "127.0.0.1", False),
    (["--model", "m", "--ho", "0.0.0.0"], "127.0.0.1", False),
    (["--hos=0.0.0.0", "--model", "m"], "127.0.0.1", False),
    (["--model", "m", "--host", "::"], "[::1]", False),
    (["--host=[::]", "--model", "m"], "[::1]", False),
    (["--model", "m", "--ho", "::"], "[::1]", False),
    (["--hos=[::]", "--model", "m"], "[::1]", False),
    (["--model", "m", "--host", "::0"], "[::1]", False),
    (["--model", "m", "--host", "::1"], "[::1]", False),
    (["--host=[::1]", "--model", "m"], "[::1]", False),
    (["--model", "m", "--ho", "::1"], "[::1]", False),
    (["--hos=[::1]", "--model", "m"], "[::1]", False),
    (["--model", "m", "--host", "2001:db8::1"], "[2001:db8::1]", False),
    (["--host=[2001:db8::1]", "--model", "m"], "[2001:db8::1]", False),
    (["--hos=2001:db8::1", "--model", "m"], "[2001:db8::1]", False),
    (["--host", "10.0.0.1", "--host=10.0.0.2", "--model", "m"], "10.0.0.2", False),
    (["--host", "10.0.0.1", "--ho", "10.0.0.2", "--model", "m"], "10.0.0.2", False),
    (["--ho=10.0.0.1", "--hos=::1", "--model", "m"], "[::1]", False),
    (["--host=::1", "--host", "0.0.0.0", "--model", "m"], "127.0.0.1", False),
    (["--host", "10.0.0.1", "--host", "::", "--model", "m"], "[::1]", False),
])
def test_router_spawn_connects_to_user_supplied_host(monkeypatch, serve_args, expected_host, injects_default_host):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    argvs = []

    class FakePopen:
        def __init__(self, argv, **_):
            argvs.append(argv)

    monkeypatch.setattr(router_mod.subprocess, "Popen", FakePopen)
    _, urls = router_mod.spawn(["0", "1"], 9100, serve_args)
    assert urls == [f"http://{expected_host}:9100", f"http://{expected_host}:9101"]
    router_mod.check_urls(urls)
    assert len(argvs) == 2
    for argv in argvs:
        prefix = argv[:-len(serve_args)]
        assert argv[-len(serve_args):] == serve_args
        if injects_default_host:
            assert "--host" in prefix and prefix[prefix.index("--host") + 1] == "127.0.0.1"
        else:
            assert "--host" not in prefix
